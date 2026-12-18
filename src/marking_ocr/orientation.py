"""Оценка наклона надписи на кадре.

Маркировка нанесена светлой краской/точками на тёмный металл и на кадрах камеры ГД42 повёрнута на
десятки градусов. Детектор строк рвёт такой текст на отдельные символы, поэтому перед поиском строк
кадр поворачивают так, чтобы надпись стала горизонтальной.

Алгоритм: top-hat выделяет мелкие светлые штрихи -> оставляем компоненты размера символа/точки ->
сливаем соседние дилатацией в блоки -> для плотных вытянутых блоков берём угол длинной оси ->
взвешенное среднее углов (по числу штрихов в блоке). Угол определён по модулю 180°: «вверх ногами»
исправляет распознаватель строк (поворот кропа на 180°).
"""
from __future__ import annotations

import cv2
import numpy as np


def _blocks(img_bgr: np.ndarray, dcfg: dict) -> list[tuple[float, int]]:
    """Плотные вытянутые блоки светлых штрихов: [(угол, число штрихов)]."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = dcfg["tophat_kernel"]
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    t = max(float(th.mean() + dcfg["k_sigma"] * th.std()), dcfg["min_threshold"])
    m = (th > t).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        a, bw, bh = st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if 2 <= a <= 300 and max(bw, bh) <= 30 and a / (bw * bh) > 0.2:
            keep[lab == i] = 1
    d = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dcfg["dilate"], dcfg["dilate"])))
    n, lab, _, _ = cv2.connectedComponentsWithStats(d, connectivity=8)
    _, klab = cv2.connectedComponents(keep, connectivity=8)
    out = []
    for i in range(1, n):
        sel = lab == i
        dots = len(np.unique(klab[sel & (keep > 0)]))
        if dots < dcfg["min_dots"]:
            continue
        pts = np.column_stack(np.where(sel & (keep > 0)))[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), a = cv2.minAreaRect(pts)
        if max(rw, rh) / max(min(rw, rh), 1.0) < dcfg["min_aspect"]:
            continue
        ang = a if rw >= rh else a + 90
        out.append(((ang + 90) % 180 - 90, dots))
    return out


def _circ_diff(a: float, b: float) -> float:
    """Разность углов по модулю 180° в диапазоне [-90, 90)."""
    return (a - b + 90) % 180 - 90


def estimate_text_angles(img_bgr: np.ndarray, dcfg: dict) -> list[tuple[float, float]]:
    """Кандидаты угла надписи: [(угол, доля штрихов кластера)], по убыванию доли.

    Блоки с близкими углами (±15°) объединяются в кластер. Основная надпись - самый плотный кластер;
    второй кандидат нужен, когда рядом есть ложные блоки (кромки валков, края листа)."""
    blocks = sorted(_blocks(img_bgr, dcfg), key=lambda b: -b[1])
    clusters: list[dict] = []
    for ang, w in blocks:
        for c in clusters:
            if abs(_circ_diff(ang, c["mean"])) <= 15:
                c["items"].append((ang, w))
                th = np.radians(2 * np.array([x[0] for x in c["items"]]))
                ww = np.array([x[1] for x in c["items"]], float)
                c["mean"] = float(np.degrees(np.arctan2((ww * np.sin(th)).sum(), (ww * np.cos(th)).sum())) / 2)
                break
        else:
            clusters.append({"mean": ang, "items": [(ang, w)]})
    total = sum(w for _, w in blocks)
    res = [(c["mean"], sum(x[1] for x in c["items"]) / total) for c in clusters]
    return sorted(res, key=lambda r: -r[1])


def estimate_text_angle(img_bgr: np.ndarray, dcfg: dict) -> tuple[float | None, float]:
    """Лучший кандидат: (угол по часовой стрелке от горизонтали, доля штрихов кластера)."""
    c = estimate_text_angles(img_bgr, dcfg)
    return (c[0][0], c[0][1]) if c else (None, 0.0)
