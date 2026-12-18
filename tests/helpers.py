import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marking_ocr.config import load_config  # noqa: E402
from marking_ocr.datatypes import TextLine  # noqa: E402


def make_cfg(tmp: Path) -> dict:
    """Конфиг, у которого все пути ведут во временную папку."""
    cfg = load_config(ROOT / "config.yaml")
    cfg["_root"] = tmp
    return cfg


def poly(x, y, w=200, h=30):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


class FakeEngine:
    """Движок-заглушка: возвращает заранее заданные строки (проверяем всё, кроме нейросети)."""
    name = "fake"

    def __init__(self, texts, conf=0.95, y0=200):
        self.texts, self.conf, self.y0 = texts, conf, y0
        self.calls = 0

    def read(self, img):
        self.calls += 1
        return [TextLine(poly(300, self.y0 + 50 * i), t, self.conf) for i, t in enumerate(self.texts)]


def synthetic_image(seed=0, w=1280, h=720, overlay=True):
    rng = np.random.RandomState(seed)
    img = rng.randint(60, 120, (h, w, 3), dtype=np.uint8)
    if overlay:
        cv2.putText(img, "GD42 22:24:14", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img


def tmpdir():
    d = Path(tempfile.mkdtemp(prefix="mocr_"))
    return d, lambda: shutil.rmtree(d, ignore_errors=True)
