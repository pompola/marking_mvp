"""Подготовка обучающих строк для распознавателя (K1/K2) из train/val.

Источники меток строк:
  * manual - ручная разметка lines.csv (рамка + текст), её делает приложение annotate_app.py;
  * weak   - псевдоразметка: строки, чьё первичное распознавание похоже на номер плавки / листа из
             имени файла, получают точный текст из имени. Используется ТОЛЬКО для обучения на
             train/val (на тесте и при распознавании имена файлов не применяются, FR-14).
Тестовая выборка в обучающие данные не попадает никогда.
"""
from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import pandas as pd

from .config import path_of, work_path
from .geometry import crop_polygon
from .labels import format_sheet
from .parsing import levenshtein
from .preprocess import prepare_for_ocr, to_gray
from .textnorm import canon_train, key
from .utils import imread, imwrite, progress

TRAIN_SPLITS = ("train", "val")


def _similarity(a: str, b: str) -> float:
    a, b = key(a), key(b)
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def weak_lines_for_image(img: np.ndarray, cfg: dict, reader, targets: list[str]) -> list[dict]:
    """Возвращает [{'polygon':..., 'rotation':..., 'text':...}] для строк, совпавших с целями."""
    from .engines.easy import detect_boxes

    prepared, _, _, _ = prepare_for_ocr(img, cfg)
    boxes = detect_boxes(reader, prepared, cfg["detector"])
    gray = to_gray(prepared)
    out, used = [], set()
    pad = cfg["crop"]["pad_ratio"]
    for box in boxes:
        best = (-1.0, "", 0)
        for rot in (0, 180, 90, 270):
            crop = to_gray(crop_polygon(gray, box, pad, rot))
            if crop.shape[1] < 8 or crop.shape[0] < 6:
                continue
            res = reader.recognize(crop, detail=1)
            if not res:
                continue
            _, text, conf = res[0]
            if conf > best[0]:
                best = (float(conf), str(text), rot)
        if best[0] < 0:
            continue
        sims = [(_similarity(best[1], t), t) for t in targets]
        s, tgt = max(sims)
        if s >= cfg["weak_labels"]["min_similarity"] and tgt not in used:
            used.add(tgt)
            out.append({"polygon": box.tolist(), "rotation": best[2], "text": tgt})
    return out


def build_line_dataset(cfg: dict, splits=TRAIN_SPLITS, use_weak: bool = True) -> dict:
    """Вырезает строки в data/processed/lines/<split>/ и пишет lines_<split>.csv."""
    manifest = pd.read_csv(work_path(cfg, "manifest.csv"), keep_default_na=False, dtype=str)
    labels = pd.read_csv(work_path(cfg, "labels.csv"), keep_default_na=False, dtype=str).set_index("file")
    images_dir = path_of(cfg, "images_dir")
    manual_path = path_of(cfg, "lines_csv")
    manual = pd.read_csv(manual_path, dtype=str, keep_default_na=False) if manual_path.exists() else pd.DataFrame(
        columns=["file", "polygon", "rotation", "text"])
    manual_by_file = {f: g for f, g in manual.groupby("file")}
    ann_path = path_of(cfg, "annotations_csv")
    unreadable = set()
    if ann_path.exists():
        a = pd.read_csv(ann_path, dtype=str, keep_default_na=False)
        unreadable = set(a.loc[a["readable"].str.lower().isin(["0", "false", "нет", "no"]), "file"])
    weak_cache_path = work_path(cfg, "lines_weak_cache.json")
    weak_cache = json.loads(weak_cache_path.read_text(encoding="utf-8")) if weak_cache_path.exists() else {}
    reader = None
    charset = cfg["recognizer"]["charset"]
    stats = {}
    for split in splits:
        sub = manifest[manifest["split"] == split]
        rows = []
        crop_dir = work_path(cfg, "lines", split)
        for _, r in progress(sub.iterrows(), f"Строки [{split}]", total=len(sub)):
            f = r["file"]
            if f in unreadable:
                continue
            items = []
            if f in manual_by_file:
                for _, m in manual_by_file[f].iterrows():
                    items.append({"polygon": json.loads(m["polygon"]), "rotation": int(m["rotation"] or 0),
                                  "text": m["text"], "source": "manual"})
            elif use_weak and split in TRAIN_SPLITS:
                if f not in weak_cache:
                    if reader is None:
                        from .engines.easy import get_reader

                        reader = get_reader(cfg)
                    img = imread(images_dir / r["relpath"])
                    if img is None:
                        continue
                    lab = labels.loc[f]
                    targets = [lab["melt_raw"], format_sheet(lab["weak_type"], lab["sheet_key"])]
                    weak_cache[f] = weak_lines_for_image(img, cfg, reader, [t for t in targets if t])
                for it in weak_cache[f]:
                    items.append({**it, "source": "weak"})
            if not items:
                continue
            img = imread(images_dir / r["relpath"])
            if img is None:
                continue
            gray = to_gray(prepare_for_ocr(img, cfg)[0])
            for i, it in enumerate(items):
                text = canon_train(it["text"], charset)
                if not text:
                    continue
                crop = to_gray(crop_polygon(gray, np.array(it["polygon"], np.float32), cfg["crop"]["pad_ratio"],
                                            it["rotation"]))
                name = f"{hashlib.md5(f.encode('utf-8')).hexdigest()[:12]}_{i}.png"
                imwrite(crop_dir / name, crop)
                rows.append({"crop": f"{split}/{name}", "text": text, "source": it["source"], "file": f})
        pd.DataFrame(rows, columns=["crop", "text", "source", "file"]).to_csv(
            work_path(cfg, "lines", f"lines_{split}.csv"), index=False, encoding="utf-8-sig")
        stats[split] = {"n": len(rows), "manual": sum(x["source"] == "manual" for x in rows),
                        "weak": sum(x["source"] == "weak" for x in rows)}
    weak_cache_path.write_text(json.dumps(weak_cache, ensure_ascii=False), encoding="utf-8")
    return stats
