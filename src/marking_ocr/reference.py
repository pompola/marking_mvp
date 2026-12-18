"""FR-16: сверка со справочником CSV, имитирующим учётную систему."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import path_of
from .textnorm import digits, key


def _norm_melt(m: str) -> str:
    return key(m)


class Reference:
    def __init__(self, df: pd.DataFrame):
        self.pairs = {(_norm_melt(m), digits(s) or key(s)) for m, s in zip(df["melt"], df["sheet"])}
        self.melts_only = {p[0] for p in self.pairs}
        # допускаем справочник без года в номере плавки
        self.melts_noyear = {p[0][4:] for p in self.pairs if p[0][:2] in ("19", "20") and len(p[0]) > 6}

    @classmethod
    def load(cls, path: str | Path) -> "Reference":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not {"melt", "sheet"} <= set(df.columns):
            raise ValueError("В справочнике должны быть колонки melt и sheet")
        return cls(df)

    def lookup(self, melt: str, sheet: str) -> str:
        """'in_system' / 'not_in_system'."""
        m, s = _norm_melt(melt), digits(sheet) or key(sheet)
        if (m, s) in self.pairs:
            return "in_system"
        if any((mm, s) in self.pairs for mm in self.melts_noyear if mm == m):
            return "in_system"
        return "not_in_system"


def make_reference(cfg: dict, seed: int | None = None) -> Path:
    """Имитация учётной системы: все листы из таблицы меток, кроме случайных ~20% (они 'не найдены')."""
    from .config import work_path

    lab = pd.read_csv(work_path(cfg, "labels.csv"), dtype=str, keep_default_na=False)
    lab = lab[lab["parse_ok"] == "True"].drop_duplicates(["melt_key", "sheet_key"])
    rng = np.random.RandomState(cfg["seed"] if seed is None else seed)
    keep = rng.rand(len(lab)) >= cfg["reference"]["not_found_share"]
    ref = pd.DataFrame({"melt": lab["melt_raw"][keep], "sheet": lab["sheet_key"][keep]})
    out = path_of(cfg, "reference_csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(out, index=False, encoding="utf-8-sig")
    return out
