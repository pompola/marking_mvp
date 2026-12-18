"""K1 / K2: детектор строк CRAFT (EasyOCR) + собственный CTC-распознаватель с подбором ориентации."""
from __future__ import annotations

import numpy as np

from ..config import rel_path
from ..datatypes import TextLine
from ..geometry import crop_polygon
from ..recognizer import CTCRecognizer
from .easy import detect_boxes, get_reader


class DetRecEngine:
    def __init__(self, cfg: dict, arch: str):
        self.cfg, self.name = cfg, arch
        self.reader = get_reader(cfg)
        ckpt = rel_path(cfg, cfg["recognizer"]["weights"][arch])
        # K1 строится поверх предобученной архитектуры EasyOCR; K2 от неё не зависит
        self.recognizer = CTCRecognizer.load(ckpt, easyocr_recognizer=self.reader.recognizer if arch == "k1" else None)
        self.rotations = cfg["orientation"]["rotations"]

    def _rotations_for(self, crop_shape) -> list[int]:
        h, w = crop_shape[:2]
        if w / max(h, 1) < self.cfg["crop"]["square_rotations_if_aspect_below"]:
            return [0, 90, 180, 270]
        return list(self.rotations)

    def read(self, img_bgr: np.ndarray) -> list[TextLine]:
        boxes = detect_boxes(self.reader, img_bgr, self.cfg["detector"])
        if not boxes:
            return []
        pad = self.cfg["crop"]["pad_ratio"]
        crops, owners, rots = [], [], []
        for bi, box in enumerate(boxes):
            base = crop_polygon(img_bgr, box, pad, 0)
            for r in self._rotations_for(base.shape):
                crops.append(crop_polygon(img_bgr, box, pad, r))
                owners.append(bi)
                rots.append(r)
        recs = self.recognizer.recognize(crops)
        best: dict[int, tuple[float, str, list[float], int]] = {}
        for (text, confs), bi, r in zip(recs, owners, rots):
            if not text:
                continue
            # выбираем ориентацию по средней уверенности, штрафуя за очень короткие результаты
            score = float(np.mean(confs)) * min(1.0, 0.6 + 0.1 * len(text))
            if bi not in best or score > best[bi][0]:
                best[bi] = (score, text, confs, r)
        lines = []
        for bi, (score, text, confs, r) in best.items():
            lines.append(TextLine(boxes[bi], text, float(np.mean(confs)), confs, r))
        return lines
