"""Необязательный классификатор типа маркировки по изображению (малая CNN).

Нужен как страховка, когда текст не удалось разобрать. Тип "по картинке" никогда не приводит к
автоматическому принятию - только к статусу "требуется проверка".
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

from .config import rel_path, work_path
from .preprocess import mask_camera_overlay, to_gray
from .utils import imread, set_seed

CLASSES = ["severstal", "mmk", "ural"]
H, W = 96, 160


class SmallCNN(nn.Module):
    def __init__(self, n=len(CLASSES)):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2)]  # noqa: E731
        self.f = nn.Sequential(*c(1, 16), *c(16, 32), *c(32, 64), *c(64, 96), nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, n))

    def forward(self, x):
        return self.fc(self.f(x).flatten(1))


def _prep(img: np.ndarray, cfg: dict) -> np.ndarray:
    masked, _ = mask_camera_overlay(img, cfg["camera_overlay"])
    g = cv2.resize(to_gray(masked), (W, H), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g)
    return (g.astype(np.float32) / 255 - 0.5) / 0.5


class TypeClassifier:
    def __init__(self, cfg: dict, model: nn.Module):
        self.cfg, self.model = cfg, model.eval()

    @classmethod
    def load(cls, cfg: dict) -> "TypeClassifier | None":
        p = rel_path(cfg, cfg["recognizer"]["type_classifier"])
        if not p.exists():
            return None
        m = SmallCNN()
        m.load_state_dict(torch.load(p, map_location="cpu"))
        return cls(cfg, m)

    @torch.no_grad()
    def predict(self, img_bgr: np.ndarray) -> tuple[str, float]:
        x = torch.from_numpy(_prep(img_bgr, self.cfg))[None, None]
        p = self.model(x).softmax(1)[0].numpy()
        i = int(p.argmax())
        return CLASSES[i], float(p[i])


def train_type_classifier(cfg: dict, epochs: int = 15, device: str = "cpu") -> dict:
    import pandas as pd

    from .config import path_of

    set_seed(cfg["seed"])
    man = pd.read_csv(work_path(cfg, "manifest.csv"), dtype=str, keep_default_na=False)
    ann_p = path_of(cfg, "annotations_csv")
    manual = {}
    if ann_p.exists():
        a = pd.read_csv(ann_p, dtype=str, keep_default_na=False)
        manual = dict(zip(a["file"], a["type"]))
    images_dir = path_of(cfg, "images_dir")

    def load(split):
        X, y = [], []
        for _, r in man[man["split"] == split].iterrows():
            t = manual.get(r["file"], r["weak_type"])
            if t not in CLASSES:
                continue
            img = imread(images_dir / r["relpath"])
            if img is None:
                continue
            X.append(_prep(img, cfg)); y.append(CLASSES.index(t))
        return (torch.from_numpy(np.stack(X))[:, None], torch.tensor(y)) if X else (None, None)

    Xtr, ytr = load("train")
    Xva, yva = load("val")
    if Xtr is None:
        raise RuntimeError("Нет данных для классификатора типа (проверьте manifest.csv и метки).")
    model = SmallCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    counts = torch.bincount(ytr, minlength=len(CLASSES)).float().clamp(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / counts))
    g = torch.Generator().manual_seed(cfg["seed"])
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for s in range(0, len(perm), 32):
            idx = perm[s:s + 32]
            xb = Xtr[idx] * (1 + 0.2 * (torch.rand(len(idx), 1, 1, 1, generator=g) - 0.5))
            loss = loss_fn(model(xb.to(device)), ytr[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        acc = float("nan")
        if Xva is not None:
            with torch.no_grad():
                acc = float((model(Xva.to(device)).argmax(1).cpu() == yva).float().mean())
        score = acc if acc == acc else ep
        print(f"[type] epoch {ep + 1}/{epochs} val_acc={acc:.3f}")
        if score > best:
            best, best_state = score, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    out = rel_path(cfg, cfg["recognizer"]["type_classifier"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out)
    return {"val_acc": best, "weights": str(out)}
