"""EasyOCR: общий загрузчик, детектор строк (CRAFT) и базовый вариант B1."""
from __future__ import annotations

import inspect
from pathlib import Path

import cv2
import numpy as np

from ..config import rel_path
from ..datatypes import TextLine

_READER = None


def get_reader(cfg: dict):
    """Один экземпляр EasyOCR на процесс. Веса берутся из папки проекта (NFR-02)."""
    global _READER
    if _READER is not None:
        return _READER
    try:
        import easyocr
    except ImportError as e:  # pragma: no cover
        raise ImportError("Не установлен easyocr. Выполните: pip install -r requirements.txt") from e
    ecfg = cfg["easyocr"]
    model_dir = rel_path(cfg, ecfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    have_weights = (model_dir / "craft_mlt_25k.pth").exists() and (model_dir / "english_g2.pth").exists()
    if not have_weights:
        print("[marking-ocr] Весов EasyOCR нет в", model_dir,
              "- будут скачаны один раз (нужен интернет). Затем сеть не потребуется.")
    _READER = easyocr.Reader(ecfg["languages"], gpu=ecfg["gpu"], model_storage_directory=str(model_dir),
                             user_network_directory=str(model_dir / "user_network"),
                             download_enabled=not have_weights, verbose=False)
    return _READER


def fetch_models(cfg: dict) -> Path:
    """Скачать веса EasyOCR в папку проекта (единственная операция, требующая сети)."""
    global _READER
    _READER = None
    rel = rel_path(cfg, cfg["easyocr"]["model_dir"])
    for f in ("craft_mlt_25k.pth", "english_g2.pth"):
        if (rel / f).exists():
            (rel / f).unlink()
    get_reader(cfg)
    return rel


def _kwargs_for(fn, params: dict) -> dict:
    sig = inspect.signature(fn).parameters
    return {k: v for k, v in params.items() if k in sig}


def detect_boxes(reader, img_bgr: np.ndarray, dcfg: dict) -> list[np.ndarray]:
    """Рамки строк (4 точки) через CRAFT. Если строк мало - повтор на склеенном изображении
    (точечная маркировка распадается на отдельные точки)."""
    params = {k: dcfg[k] for k in ("canvas_size", "mag_ratio", "text_threshold", "low_text", "link_threshold",
                                   "width_ths", "slope_ths", "ycenter_ths", "height_ths", "add_margin", "min_size")
              if k in dcfg}
    kw = _kwargs_for(reader.detect, params)

    def run(im):
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h_list, f_list = reader.detect(rgb, **kw)
        boxes = []
        for x_min, x_max, y_min, y_max in h_list[0]:
            boxes.append(np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], np.float32))
        for poly in f_list[0]:
            boxes.append(np.array(poly, np.float32).reshape(4, 2))
        return boxes

    boxes = run(img_bgr)
    if dcfg.get("dotted_retry", True) and len(boxes) < dcfg.get("min_boxes_before_retry", 2):
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        closed = cv2.dilate(closed, np.ones((2, 2), np.uint8))
        alt = run(cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR))
        if len(alt) > len(boxes):
            boxes = alt
    return boxes


class B1Engine:
    """Базовый вариант: готовые детектор и распознаватель EasyOCR без дообучения."""
    name = "b1"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.reader = get_reader(cfg)

    def read(self, img_bgr: np.ndarray) -> list[TextLine]:
        b = self.cfg["b1"]
        d = self.cfg["detector"]
        params = {"detail": 1, "paragraph": False, "rotation_info": b.get("rotation_info"),
                  "allowlist": b.get("allowlist"), "batch_size": b.get("batch_size", 8),
                  **{k: d[k] for k in ("canvas_size", "mag_ratio", "text_threshold", "low_text", "link_threshold",
                                       "width_ths", "slope_ths", "ycenter_ths", "height_ths", "add_margin",
                                       "min_size") if k in d}}
        kw = _kwargs_for(self.reader.readtext, params)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        out = []
        for box, text, conf in self.reader.readtext(rgb, **kw):
            out.append(TextLine(np.array(box, np.float32).reshape(4, 2), str(text), float(conf)))
        return out
