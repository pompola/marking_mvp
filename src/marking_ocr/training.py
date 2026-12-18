"""FR-05: обучение распознавателя строк (K1 - дообучение EasyOCR, K2 - CRNN с нуля)."""
from __future__ import annotations

import csv
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .augment import augment_line
from .config import rel_path, work_path
from .metrics import cer
from .recognizer import (Charset, CTCRecognizer, batch_tensor, build_model, ctc_greedy, prepare_crop,
                         save_checkpoint)
from .utils import imread, set_seed


class LineDataset(Dataset):
    def __init__(self, csv_path, root, charset: Charset, img_h: int, max_w: int, augment: bool, seed: int):
        import pandas as pd

        self.df = pd.read_csv(csv_path, dtype=str, keep_default_na=False) if csv_path.exists() else pd.DataFrame(
            columns=["crop", "text"])
        self.root, self.cs, self.h, self.w, self.aug = root, charset, img_h, max_w, augment
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        g = imread(self.root / r["crop"], cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((self.h, 64), 127, np.uint8)
        if self.aug:
            g = augment_line(g, self.rng)
        return prepare_crop(g, self.h, self.w), r["text"]


def collate(batch, charset: Charset):
    arrs, texts = zip(*batch)
    x, widths = batch_tensor(list(arrs))
    ids = [charset.encode(t) for t in texts]
    targets = torch.tensor([c for seq in ids for c in seq], dtype=torch.long)
    lens = torch.tensor([len(seq) for seq in ids], dtype=torch.long)
    return x, widths, targets, lens, list(texts)


def _input_lengths(T: int, widths: list[int], wmax: int) -> torch.Tensor:
    return torch.tensor([max(1, int(round(T * w / wmax))) for w in widths], dtype=torch.long)


@torch.no_grad()
def evaluate_cer(model: nn.Module, loader: DataLoader, charset: Charset, device: str) -> tuple[float, float]:
    model.eval()
    errs, exact, n = 0.0, 0, 0
    for x, widths, _, _, texts in loader:
        logits = model(x.to(device)).cpu().numpy()
        T, wmax = logits.shape[1], x.shape[3]
        for k, ref in enumerate(texts):
            t_i = max(1, int(round(T * widths[k] / wmax)))
            pred, _ = ctc_greedy(logits[k, :t_i], charset)
            errs += cer(pred, ref)
            exact += pred == ref
            n += 1
    return (errs / n, exact / n) if n else (float("nan"), float("nan"))


def train(cfg: dict, arch: str, device: str = "cpu", epochs: int | None = None) -> dict:
    rc = cfg["recognizer"]
    hp = rc[arch]
    epochs = epochs or hp["epochs"]
    set_seed(cfg["seed"])
    cs = Charset(rc["charset"])
    root = work_path(cfg, "lines")
    tr = LineDataset(root / "lines_train.csv", root, cs, rc["img_h"], rc["max_width"], True, cfg["seed"])
    va = LineDataset(root / "lines_val.csv", root, cs, rc["img_h"], rc["max_width"], False, cfg["seed"])
    if len(tr) == 0:
        raise RuntimeError("Нет обучающих строк. Выполните команду build-lines (и разметку, см. README).")
    mk = lambda ds, shuffle: DataLoader(ds, batch_size=hp["batch_size"], shuffle=shuffle, num_workers=0,  # noqa: E731
                                        collate_fn=lambda b: collate(b, cs),
                                        generator=torch.Generator().manual_seed(cfg["seed"]))
    tl, vl = mk(tr, True), mk(va, False)

    easy = None
    if arch == "k1":
        from .engines.easy import get_reader

        easy = get_reader(cfg).recognizer
    model = build_model(arch, len(cs), easy).to(device)
    if arch == "k1":
        opt = torch.optim.AdamW([{"params": model.head_parameters(), "lr": hp["lr_head"]},
                                 {"params": model.body_parameters(), "lr": hp["lr_body"]}],
                                weight_decay=hp["weight_decay"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    ckpt = rel_path(cfg, rc["weights"][arch])
    log_path = work_path(cfg, f"train_log_{arch}.csv")
    best = float("inf")
    rows = []
    for ep in range(1, epochs + 1):
        if arch == "k1":
            freeze = ep <= hp["freeze_epochs"]
            for p in model.body_parameters():
                p.requires_grad = not freeze
        model.train()
        t0, run, nb = time.time(), 0.0, 0
        for x, widths, targets, lens, _ in tl:
            logits = model(x.to(device))                                    # [B, T, C]
            logp = logits.log_softmax(2).permute(1, 0, 2)                   # [T, B, C]
            in_len = _input_lengths(logp.shape[0], widths, x.shape[3])
            loss = ctc(logp, targets, in_len, lens)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += float(loss)
            nb += 1
        sched.step()
        v_cer, v_acc = evaluate_cer(model, vl, cs, device) if len(va) else (float("nan"), float("nan"))
        rows.append({"epoch": ep, "train_loss": run / max(nb, 1), "val_cer": v_cer, "val_exact": v_acc,
                     "sec": round(time.time() - t0, 1)})
        print(f"[{arch}] epoch {ep}/{epochs}  loss={rows[-1]['train_loss']:.3f}  val_CER={v_cer:.3f}  "
              f"val_exact={v_acc:.3f}")
        score = v_cer if len(va) else -ep
        if score < best:
            best = score
            save_checkpoint(ckpt, model, arch, rc["charset"], rc["img_h"], rc["max_width"],
                            {"epoch": ep, "val_cer": v_cer, "seed": cfg["seed"], "torch": torch.__version__})
    with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _plot(rows, work_path(cfg, f"train_curve_{arch}.png"), arch)
    return {"best_val_cer": best, "weights": str(ckpt), "log": str(log_path)}


def _plot(rows, path, arch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([r["epoch"] for r in rows], [r["train_loss"] for r in rows], label="train loss")
    ax2 = ax.twinx()
    ax2.plot([r["epoch"] for r in rows], [r["val_cer"] for r in rows], "r", label="val CER")
    ax.set_xlabel("эпоха"); ax.set_title(f"Обучение {arch.upper()}")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
