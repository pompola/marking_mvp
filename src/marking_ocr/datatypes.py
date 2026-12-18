"""Общие структуры данных."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TextLine:
    """Одна найденная строка текста."""
    polygon: np.ndarray                      # (4, 2), координаты на исходном кадре
    text: str
    conf: float                              # средняя уверенность по строке, 0..1
    char_confs: list[float] = field(default_factory=list)   # по одному значению на символ text
    rotation: int = 0                        # какой поворот кропа выбран (0/90/180/270)

    def __post_init__(self):
        self.polygon = np.asarray(self.polygon, dtype=np.float32).reshape(4, 2)
        if len(self.char_confs) != len(self.text):
            self.char_confs = [float(self.conf)] * len(self.text)

    def to_dict(self) -> dict:
        return {"polygon": self.polygon.round(1).tolist(), "text": self.text,
                "conf": round(float(self.conf), 4), "rotation": self.rotation}
