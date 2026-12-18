"""Аугментации строк для обучения распознавателя (применяются ТОЛЬКО к обучающей выборке)."""
from __future__ import annotations

import cv2
import numpy as np


def _rot_shear(g: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    h, w = g.shape
    ang = rng.uniform(-3, 3)
    shear = rng.uniform(-0.15, 0.15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[0, 1] += shear
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _glare(g: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    h, w = g.shape
    overlay = np.zeros_like(g, dtype=np.float32)
    cx, cy = rng.randint(0, w), rng.randint(0, h)
    cv2.ellipse(overlay, (cx, cy), (rng.randint(w // 10 + 2, w // 3 + 3), rng.randint(h // 4 + 2, h)), 0, 0, 360,
                float(rng.uniform(40, 120)), -1)
    overlay = cv2.GaussianBlur(overlay, (0, 0), max(h / 6, 1.0))
    return np.clip(g.astype(np.float32) + overlay, 0, 255).astype(np.uint8)


def _dot_matrix(g: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Имитация точечной (матричной) маркировки: оставляем пиксели только на узлах решётки."""
    h, w = g.shape
    p = int(rng.randint(3, 6))
    d = max(1, p // 2)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx % p) < d) & ((yy % p) < d)
    bg = cv2.GaussianBlur(g, (0, 0), max(h / 4, 1.0))
    return np.where(mask, g, bg).astype(np.uint8)


def augment_line(g: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    g = g.copy()
    if rng.rand() < 0.5:
        g = _rot_shear(g, rng)
    if rng.rand() < 0.8:                       # яркость / контраст
        g = np.clip(g.astype(np.float32) * rng.uniform(0.55, 1.5) + rng.uniform(-45, 45), 0, 255).astype(np.uint8)
    if rng.rand() < 0.3:
        k = int(rng.choice([3, 5]))
        g = cv2.GaussianBlur(g, (k, k), 0)
    if rng.rand() < 0.2:
        g = _glare(g, rng)
    if rng.rand() < 0.15:
        g = _dot_matrix(g, rng)
    if rng.rand() < 0.4:
        g = np.clip(g.astype(np.float32) + rng.normal(0, rng.uniform(2, 12), g.shape), 0, 255).astype(np.uint8)
    if rng.rand() < 0.15:                      # инверсия полярности (светлый/тёмный текст)
        g = 255 - g
    return g
