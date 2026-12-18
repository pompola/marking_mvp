"""Распознаватели строк с CTC-декодированием.

K1 - предобученный распознаватель EasyOCR (VGG + BiLSTM + CTC): тело модели сохраняется, выходной
     слой заменяется под алфавит проекта, затем идёт дообучение на строках из архива.
K2 - компактная CRNN (CTC), обучаемая с нуля (контрольный эксперимент).

Индекс 0 - служебный "blank" CTC, символы алфавита занимают индексы 1..N.
"""
from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

BLANK = 0


class Charset:
    def __init__(self, chars: str):
        self.chars = chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}

    def __len__(self) -> int:
        return len(self.chars) + 1       # + blank

    def encode(self, text: str) -> list[int]:
        return [self.index[c] for c in text if c in self.index]


# --------------------------------------------------------------------------------------- модели
class CRNN(nn.Module):
    """K2: свёрточная часть -> двунаправленный LSTM -> линейный слой. Вход: [B, 1, 64, W]."""

    def __init__(self, n_classes: int, hidden: int = 128):
        super().__init__()

        def block(i, o, bn=True):
            layers = [nn.Conv2d(i, o, 3, padding=1)]
            if bn:
                layers.append(nn.BatchNorm2d(o))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.cnn = nn.Sequential(
            *block(1, 32, False), nn.MaxPool2d(2, 2),            # 32 x W/2
            *block(32, 64), nn.MaxPool2d(2, 2),                  # 16 x W/4
            *block(64, 128), *block(128, 128), nn.MaxPool2d((2, 1), (2, 1)),   # 8
            *block(128, 256), nn.MaxPool2d((2, 1), (2, 1)),      # 4
            *block(256, 256), nn.AdaptiveAvgPool2d((1, None)),   # 1
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)     # [B, T, C]
        out, _ = self.rnn(f)
        return self.fc(out)                              # [B, T, n_classes] (логиты)


class K1Net(nn.Module):
    """K1: тело предобученной модели EasyOCR + новый выходной слой."""

    REQUIRED = ("FeatureExtraction", "AdaptiveAvgPool", "SequenceModeling", "Prediction")

    def __init__(self, easyocr_recognizer: nn.Module, n_classes: int):
        super().__init__()
        base = easyocr_recognizer.module if hasattr(easyocr_recognizer, "module") else easyocr_recognizer
        missing = [a for a in self.REQUIRED if not hasattr(base, a)]
        if missing:
            raise RuntimeError(
                "Структура распознавателя EasyOCR отличается от ожидаемой (нет: " + ", ".join(missing) +
                "). Проект проверялся с easyocr==1.7.2; установите эту версию или используйте K2."
            )
        base = copy.deepcopy(base).cpu().float()          # не портим распознаватель, которым пользуется B1
        in_f = base.Prediction.in_features
        base.Prediction = nn.Linear(in_f, n_classes)
        self.fe, self.pool = base.FeatureExtraction, base.AdaptiveAvgPool
        self.seq, self.head = base.SequenceModeling, base.Prediction

    def body_parameters(self):
        return [p for m in (self.fe, self.pool, self.seq) for p in m.parameters()]

    def head_parameters(self):
        return list(self.head.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.fe(x)                                    # [B, C, H', W']
        f = self.pool(f.permute(0, 3, 1, 2)).squeeze(3)   # [B, W', C]
        f = self.seq(f)
        return self.head(f.contiguous())


def build_model(arch: str, n_classes: int, easyocr_recognizer: nn.Module | None = None) -> nn.Module:
    if arch == "k1":
        if easyocr_recognizer is None:
            raise ValueError("Для K1 нужен предобученный распознаватель EasyOCR (reader.recognizer)")
        return K1Net(easyocr_recognizer, n_classes)
    if arch == "k2":
        return CRNN(n_classes)
    raise ValueError(f"Неизвестная архитектура: {arch}")


# --------------------------------------------------------------------------------------- подготовка кропов
def prepare_crop(crop: np.ndarray, img_h: int = 64, max_width: int = 1280) -> np.ndarray:
    """Серое изображение -> float32 [H, W] в диапазоне [-1, 1] (как в EasyOCR)."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = g.shape[:2]
    new_w = max(int(round(w * img_h / max(h, 1))), 16)
    new_w = min(new_w, max_width)
    g = cv2.resize(g, (new_w, img_h), interpolation=cv2.INTER_CUBIC)
    return (g.astype(np.float32) / 255.0 - 0.5) / 0.5


def batch_tensor(arrs: list[np.ndarray]) -> tuple[torch.Tensor, list[int]]:
    widths = [a.shape[1] for a in arrs]
    wmax = max(widths)
    out = np.stack([np.pad(a, ((0, 0), (0, wmax - a.shape[1])), mode="edge") for a in arrs])
    return torch.from_numpy(out).unsqueeze(1), widths


def ctc_greedy(logits: np.ndarray, charset: Charset) -> tuple[str, list[float]]:
    """Жадное CTC-декодирование. Уверенность символа - максимум вероятности на его серии кадров."""
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    idx, pmax = probs.argmax(axis=1), probs.max(axis=1)
    chars, confs, prev = [], [], BLANK
    for i, p in zip(idx, pmax):
        if i != BLANK:
            if i != prev:
                chars.append(charset.chars[i - 1])
                confs.append(float(p))
            else:
                confs[-1] = max(confs[-1], float(p))
        prev = i
    return "".join(chars), confs


class CTCRecognizer:
    """Обёртка для инференса: список кропов -> [(текст, уверенности символов)]."""

    def __init__(self, model: nn.Module, charset: Charset, img_h: int = 64, max_width: int = 1280,
                 device: str = "cpu"):
        self.model = model.to(device).eval()
        self.charset, self.img_h, self.max_width, self.device = charset, img_h, max_width, device

    @classmethod
    def load(cls, ckpt_path: str | Path, easyocr_recognizer: nn.Module | None = None,
             device: str = "cpu") -> "CTCRecognizer":
        p = Path(ckpt_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Не найдены веса {p}. Сначала обучите модель: marking-ocr train --model "
                f"{'k1' if 'k1' in p.name else 'k2'} (см. README, шаг 7)."
            )
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cs = Charset(ck["charset"])
        model = build_model(ck["arch"], len(cs), easyocr_recognizer)
        model.load_state_dict(ck["state_dict"])
        return cls(model, cs, ck.get("img_h", 64), ck.get("max_width", 1280), device)

    @torch.no_grad()
    def recognize(self, crops: list[np.ndarray], batch_size: int = 16) -> list[tuple[str, list[float]]]:
        results: list[tuple[str, list[float]]] = [("", [])] * len(crops)
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / max(crops[i].shape[0], 1))
        for s in range(0, len(order), batch_size):
            ids = order[s:s + batch_size]
            arrs = [prepare_crop(crops[i], self.img_h, self.max_width) for i in ids]
            x, widths = batch_tensor(arrs)
            logits = self.model(x.to(self.device)).cpu().numpy()      # [B, T, C]
            T, wmax = logits.shape[1], x.shape[3]
            for k, i in enumerate(ids):
                t_i = max(1, int(round(T * widths[k] / wmax)))
                results[i] = ctc_greedy(logits[k, :t_i], self.charset)
        return results


def save_checkpoint(path: str | Path, model: nn.Module, arch: str, charset: str, img_h: int,
                    max_width: int, meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "charset": charset, "img_h": img_h, "max_width": max_width,
                "state_dict": model.state_dict(), "meta": meta or {}}, path)
