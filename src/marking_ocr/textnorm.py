"""Нормализация алфавита: В/B, К/K и другие визуально неразличимые символы (A5, п. 4.2 ТЗ).

Каноническая форма: верхний регистр, кириллические двойники латиницы -> латиница,
"Х"/"×" -> "X", все виды тире -> "-". Преобразование ПОСИМВОЛЬНОЕ (длина строки сохраняется),
чтобы позиции символов совпадали с массивом уверенностей распознавателя.
"""
from __future__ import annotations

import re

_LOOKALIKE = {
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X", "І": "I", "Ё": "E",
    "×": "X", "*": "X", "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
}
_TABLE = str.maketrans(_LOOKALIKE)

# Буквы, которые в числовых полях почти наверняка являются цифрами
_DIGITIFY = str.maketrans("OQDILSBG", "00011586")   # Z не заменяем: это буква номера плавки Уральской Стали


def canon(text: str) -> str:
    """Каноническая форма с сохранением длины и пробелов."""
    return text.upper().translate(_TABLE)


def digitify(text: str) -> str:
    return text.translate(_DIGITIFY)


def key(text: str | None) -> str:
    """Ключ для сравнения: каноническая форма без всего, кроме букв и цифр."""
    if text is None:
        return ""
    return re.sub(r"[^0-9A-ZА-Я]", "", canon(str(text)))


def digits(text: str | None) -> str:
    return re.sub(r"\D", "", str(text or ""))


def digit_share(text: str) -> float:
    chars = [c for c in text if c.isalnum()]
    return sum(c.isdigit() for c in chars) / len(chars) if chars else 0.0


def canon_train(text: str, charset: str) -> str:
    """Текст для обучения распознавателя: канон + схлопнутые пробелы, только символы из charset."""
    t = re.sub(r"\s+", " ", canon(text)).strip()
    return "".join(c for c in t if c in charset)
