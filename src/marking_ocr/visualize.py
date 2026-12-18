"""FR-11: изображение с рамками и распознанным текстом, экспорт PNG."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pipeline import STATUS_RU, ReadResult
from .utils import imwrite

_COLORS = {"accepted": (46, 160, 67), "review": (230, 160, 20), "unreadable": (200, 50, 50)}


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        import matplotlib

        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default()


def render(img_bgr: np.ndarray, res: ReadResult) -> np.ndarray:
    """Возвращает BGR-изображение с рамками строк, прямоугольником надписи камеры и итоговой плашкой."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    d = ImageDraw.Draw(pil, "RGBA")
    f_small, f_big = _font(max(12, img_bgr.shape[0] // 45)), _font(max(14, img_bgr.shape[0] // 34))
    x0, y0, x1, y1 = res.overlay_box
    d.rectangle([x0, y0, x1, y1], outline=(120, 120, 255, 255), width=2)
    for l in res.lines:
        c = int(np.clip(l.conf, 0, 1) * 255)
        col = (255 - c, c, 40, 255)
        pts = [tuple(p) for p in l.polygon.tolist()]
        d.line(pts + [pts[0]], fill=col, width=3)
        label = f"{l.text}  {l.conf:.2f}"
        tx, ty = pts[0][0], max(pts[0][1] - f_small.size - 4, 0)
        w = d.textlength(label, font=f_small)
        d.rectangle([tx, ty, tx + w + 6, ty + f_small.size + 4], fill=(0, 0, 0, 170))
        d.text((tx + 3, ty), label, fill=(255, 255, 255, 255), font=f_small)
    banner = f"{STATUS_RU[res.status].upper()} | {res.type} | плавка {res.melt or '—'} | лист {res.sheet or '—'} | conf {res.record_conf:.2f}"
    h = f_big.size + 14
    d.rectangle([0, pil.height - h, pil.width, pil.height], fill=_COLORS[res.status] + (230,))
    d.text((8, pil.height - h + 6), banner, fill=(255, 255, 255, 255), font=f_big)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def save_png(img_bgr: np.ndarray, res: ReadResult, path: str | Path) -> None:
    imwrite(path, render(img_bgr, res))
