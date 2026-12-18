"""Предобработка кадра: маскирование надписи камеры ГД42, нормализация контраста, оценка качества."""
from __future__ import annotations

import cv2
import numpy as np


def overlay_rect(shape: tuple[int, ...], roi: list[float]) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    return int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)


def mask_camera_overlay(img: np.ndarray, ccfg: dict) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Убирает служебную надпись "ГД42 чч:мм:сс" (верхний левый угол).

    Яркие пиксели внутри ROI (текст надписи) закрашиваются inpainting'ом; если ярких пикселей
    слишком много (под надписью светлая поверхность), весь ROI заливается медианным цветом.
    Исходный массив не изменяется. Возвращает (кадр, прямоугольник ROI в пикселях).
    """
    rect = overlay_rect(img.shape, ccfg["roi"])
    x0, y0, x1, y1 = rect
    out = img.copy()
    if x1 <= x0 or y1 <= y0:
        return out, rect
    region = out[y0:y1, x0:x1]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    bright = (gray >= ccfg["bright_threshold"]).astype(np.uint8)
    if bright.mean() <= ccfg["max_text_fraction"]:
        mask = cv2.dilate(bright, np.ones((3, 3), np.uint8), iterations=1) * 255
        if mask.any():
            out[y0:y1, x0:x1] = cv2.inpaint(region, mask, ccfg["inpaint_radius"], cv2.INPAINT_TELEA)
    else:
        out[y0:y1, x0:x1] = np.median(region.reshape(-1, 3), axis=0).astype(np.uint8)
    return out, rect


def quality_metrics(img: np.ndarray, exclude: tuple[int, int, int, int] | None = None) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if exclude:
        x0, y0, x1, y1 = exclude
        gray = gray.copy()
        med = float(np.median(gray))
        gray[y0:y1, x0:x1] = med
    return {"mean_brightness": float(gray.mean()), "contrast_std": float(gray.std()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var())}


def quality_flags(q: dict, qcfg: dict) -> list[str]:
    flags = []
    if q["mean_brightness"] < qcfg["min_mean_brightness"]:
        flags.append("too_dark")
    if q["contrast_std"] < qcfg["min_contrast_std"]:
        flags.append("low_contrast")
    if q["sharpness"] < qcfg["min_sharpness"]:
        flags.append("blurry")
    return flags


def enhance(img: np.ndarray, pcfg: dict) -> np.ndarray:
    """CLAHE по яркости; результат - 3-канальное изображение (детектору нужен цветной вход)."""
    if not pcfg.get("clahe", True):
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=pcfg["clahe_clip"],
                            tileGridSize=(pcfg["clahe_tile"], pcfg["clahe_tile"]))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def limit_size(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img, 1.0
    f = max_side / s
    return cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA), f


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def deskew(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Поворачивает кадр против часовой стрелки на angle градусов (текст под углом angle по часовой
    становится горизонтальным). Холст расширяется; поля заливаются медианным цветом.
    Возвращает (кадр, матрица 2x3 прямого преобразования)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    fill = tuple(int(v) for v in np.median(img.reshape(-1, 3), axis=0))
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=fill), M


def prepare_ex(img: np.ndarray, cfg: dict, use_deskew: bool = True, angle_override: float | None = None) -> dict:
    """Единая подготовка кадра: уменьшение -> закраска надписи камеры -> выравнивание -> CLAHE.

    Ключи результата: prepared (кадр для детектора), small, rect (надпись камеры, координаты small),
    scale, M (small -> prepared, 2x3), angle (применённый), angle_conf, candidates (остальные углы).
    """
    from .orientation import estimate_text_angles

    small, scale = limit_size(img, cfg["preprocess"]["max_side"])
    masked, rect = mask_camera_overlay(small, cfg["camera_overlay"])
    angle, conf, cands = 0.0, 0.0, []
    M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    work = masked
    dcfg = cfg.get("deskew", {})
    if use_deskew and dcfg.get("enabled", False):
        if angle_override is not None:
            angle, conf = angle_override, 1.0
        else:
            found = [c for c in estimate_text_angles(masked, dcfg) if c[1] >= dcfg["min_confidence"] / 2]
            cands = [c[0] for c in found[1: dcfg.get("max_candidates", 2)]]
            if found and found[0][1] >= dcfg["min_confidence"]:
                angle, conf = found[0]
            elif found:                               # уверенности мало, но кандидат есть - пробуем его позже
                cands = [c[0] for c in found[: dcfg.get("max_candidates", 2)]]
        if abs(angle) >= dcfg["min_angle_deg"]:
            work, M = deskew(masked, angle)
        else:
            angle = 0.0
    return {"prepared": enhance(work, cfg["preprocess"]), "small": small, "rect": rect, "scale": scale,
            "M": M, "angle": angle, "angle_conf": conf, "candidates": cands}


def prepare_for_ocr(img: np.ndarray, cfg: dict):
    """Совместимая обёртка: (подготовленный кадр, уменьшенный кадр, прямоугольник надписи, масштаб).
    Используется при построении обучающих строк и в приложении разметки - тот же кадр, что видит детектор."""
    ex = prepare_ex(img, cfg)
    return ex["prepared"], ex["small"], ex["rect"], ex["scale"]
