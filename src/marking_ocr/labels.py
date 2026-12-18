"""FR-02: разбор имён файлов в таблицу меток.

Шаблон имени: Труба_<ID>_Плавка_<год>-<плавка>_Лист_<номер>.jpg
ВАЖНО (FR-14): этот модуль используется только при подготовке данных, обучении и оценке.
Пайплайн распознавания (pipeline.py, parsing.py, engines/) его НЕ импортирует.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import path_of
from .textnorm import canon, digits, key
from .utils import list_images


def parse_filename(name: str, cfg: dict) -> dict:
    """Возвращает словарь меток. parse_ok=False, если имя не соответствует шаблону."""
    rx = re.compile(cfg["filename"]["regex"], re.IGNORECASE | re.UNICODE)
    yr = re.compile(cfg["filename"]["year_prefix_regex"], re.UNICODE)
    out = {"file": name, "pipe_id": "", "melt_raw": "", "melt_year": "", "melt_key": "",
           "melt_number_key": "", "sheet_raw": "", "sheet_key": "", "weak_type": "unknown",
           "parse_ok": False, "problems": ""}
    m = rx.match(name)
    if not m:
        out["problems"] = "имя не соответствует шаблону"
        return out
    melt_raw = m.group("melt").strip()
    sheet_raw = m.group("sheet").strip()
    problems = []
    ym = yr.match(melt_raw)
    year, number = (ym.group("year"), ym.group("num")) if ym else ("", melt_raw)
    out.update(
        pipe_id=m.group("pipe_id").strip(),
        melt_raw=melt_raw,
        melt_year=year,
        melt_key=key(melt_raw),
        melt_number_key=key(number),
        sheet_raw=sheet_raw,
        sheet_key=digits(sheet_raw) if digits(sheet_raw) else key(sheet_raw),
    )
    if not out["melt_key"]:
        problems.append("пустой номер плавки")
    if not out["sheet_key"]:
        problems.append("пустой номер листа")
    if sheet_raw and not sheet_raw.isdigit():
        problems.append("номер листа содержит не только цифры")
    out["weak_type"] = weak_type(melt_raw, out["sheet_key"])
    out["parse_ok"] = not problems
    out["problems"] = "; ".join(problems)
    return out


def weak_type(melt_raw: str, sheet_key: str) -> str:
    """Предположение о типе маркировки ТОЛЬКО по формату меток из имени файла.

    Год перед плавкой отбрасывается (в имени он может быть у любого типа). Дальше:
    буква + 6-7 цифр -> ММК (например В303529); буква + 4-5 цифр -> Уральская Сталь (Z31397);
    только цифры -> Северсталь. Используется для стратификации разбиения и как запасная метка;
    это не ground truth: M3 в отчёте считается по ручной разметке (annotations.csv).
    """
    m = canon(melt_raw)
    m = re.sub(r"^(?:19|20)\d{2}-", "", m)
    if re.fullmatch(r"[A-Z]\d{6,7}", m):
        return "mmk"
    if re.fullmatch(r"[A-Z]\d{4,5}", m):
        return "ural"
    if re.fullmatch(r"\d{5,7}", m):
        return "severstal"
    return "unknown"


def format_sheet(type_name: str, sheet_key: str) -> str:
    """Отображаемый вид итогового номера: 190801001 -> 19080-1001, 452225 -> 4522-25."""
    if type_name == "mmk" and len(sheet_key) == 9:
        return f"{sheet_key[:5]}-{sheet_key[5:]}"
    if type_name == "severstal" and len(sheet_key) in (5, 6):
        return f"{sheet_key[:4]}-{sheet_key[4:]}"
    return sheet_key


def build_labels_table(cfg: dict, images_dir: Path | None = None) -> pd.DataFrame:
    images_dir = images_dir or path_of(cfg, "images_dir")
    rows = []
    for p in list_images(images_dir):
        r = parse_filename(p.name, cfg)
        r["relpath"] = str(p.relative_to(images_dir)).replace("\\", "/")
        rows.append(r)
    return pd.DataFrame(rows)


def melt_equal(pred: str | None, label_raw: str, label_year: str = "") -> bool:
    """M2: полное совпадение номера плавки после нормализации алфавита.

    Если в метке есть год, а на маркировке (у ряда поставщиков) его нет - допускаем совпадение
    номера без года.
    """
    p = key(pred)
    if not p:
        return False
    full = key(label_raw)
    if p == full:
        return True
    if label_year and full.startswith(label_year):
        return p == full[len(label_year):]
    return False
