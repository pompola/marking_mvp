"""Геометрия рамок строк: упорядочивание точек, перспективная вырезка, пересечения."""
from __future__ import annotations

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Порядок: левый-верхний, правый-верхний, правый-нижний, левый-нижний."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    dtype=np.float32)


def rect_from_polygon(poly: np.ndarray) -> np.ndarray:
    """Минимальный повёрнутый прямоугольник вокруг полигона (4 упорядоченные точки)."""
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(poly, dtype=np.float32).reshape(-1, 2)))
    return order_points(box)


def crop_polygon(img: np.ndarray, poly: np.ndarray, pad_ratio: float = 0.15,
                 rotation: int = 0) -> np.ndarray:
    """Вырезает строку как горизонтальную полосу (длинная сторона - по горизонтали).

    rotation - дополнительный поворот результата на 0/90/180/270 градусов (по часовой).
    """
    pts = rect_from_polygon(poly)
    tl, tr, br, bl = pts
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl), 2.0)
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr), 2.0)
    u = (tr - tl) / max(np.linalg.norm(tr - tl), 1e-6)
    v = (bl - tl) / max(np.linalg.norm(bl - tl), 1e-6)
    p = pad_ratio * min(w, h)
    src = np.array([tl - u * p - v * p, tr + u * p - v * p, br + u * p + v * p, bl - u * p + v * p],
                   dtype=np.float32)
    W, H = int(round(w + 2 * p)), int(round(h + 2 * p))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if H > W * 1.15:                      # вертикальная рамка -> делаем строку горизонтальной
        crop = np.rot90(crop, 1)
    k = (rotation // 90) % 4
    if k:
        crop = np.rot90(crop, -k)
    return np.ascontiguousarray(crop)


def polygon_angle(poly: np.ndarray) -> float:
    """Угол длинной стороны рамки в градусах, в диапазоне (-90, 90]."""
    pts = rect_from_polygon(poly)
    e1, e2 = pts[1] - pts[0], pts[3] - pts[0]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    a = np.degrees(np.arctan2(e[1], e[0]))
    if a <= -90:
        a += 180
    if a > 90:
        a -= 180
    return float(a)


def polygon_area(poly: np.ndarray) -> float:
    return float(abs(cv2.contourArea(np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2))))


def intersection_area_with_rect(poly: np.ndarray, rect: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = rect
    rpoly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    ok, inter = cv2.intersectConvexConvex(rect_from_polygon(poly), rpoly)
    return float(ok) if ok else 0.0


def distance_to_rect(poly: np.ndarray, rect: tuple[float, float, float, float]) -> float:
    """Расстояние (px) от рамки строки до прямоугольника; 0 - пересекаются."""
    xs, ys = poly[:, 0], poly[:, 1]
    x0, y0, x1, y1 = rect
    dx = max(x0 - xs.max(), 0.0, xs.min() - x1)
    dy = max(y0 - ys.max(), 0.0, ys.min() - y1)
    return float(np.hypot(dx, dy))


def touches_border(poly: np.ndarray, width: int, height: int, margin: float) -> bool:
    xs, ys = poly[:, 0], poly[:, 1]
    return bool(xs.min() <= margin or ys.min() <= margin
                or xs.max() >= width - 1 - margin or ys.max() >= height - 1 - margin)


def reading_order(lines: list, ) -> list[int]:
    """Порядок чтения строк в системе координат, повёрнутой по доминирующему углу текста."""
    if not lines:
        return []
    angles = np.array([polygon_angle(l.polygon) for l in lines])
    weights = np.array([max(np.linalg.norm(l.polygon[0] - l.polygon[2]), 1.0) for l in lines])
    dom = float(np.average(angles, weights=weights))
    th = np.radians(-dom)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    centers = np.array([l.polygon.mean(axis=0) for l in lines]) @ R.T
    heights = np.array([min(np.linalg.norm(l.polygon[1] - l.polygon[0]),
                            np.linalg.norm(l.polygon[3] - l.polygon[0])) for l in lines])
    row_h = max(float(np.median(heights)), 1.0)
    return sorted(range(len(lines)), key=lambda i: (round(centers[i, 1] / row_h), centers[i, 0]))
