"""Движки OCR: B1 (EasyOCR без дообучения), K1 (дообученный распознаватель), K2 (CRNN с нуля)."""
from __future__ import annotations


def create_engine(name: str, cfg: dict):
    name = name.lower()
    if name == "b1":
        from .easy import B1Engine

        return B1Engine(cfg)
    if name in ("k1", "k2"):
        from .detrec import DetRecEngine

        return DetRecEngine(cfg, name)
    raise ValueError(f"Неизвестный движок '{name}'. Доступны: b1, k1, k2")
