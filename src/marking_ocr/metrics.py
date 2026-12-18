"""FR-12, FR-15: метрики M1-M6 (в том числе по типам маркировки), CER, калибровка порога (M5)."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from .labels import melt_equal
from .textnorm import digits, key

TYPES = ["severstal", "mmk", "ural"]


def levenshtein(a: str, b: str) -> int:
    from .parsing import levenshtein as _lev

    return _lev(a, b)


def cer(pred: str, ref: str) -> float:
    ref = ref or ""
    if not ref:
        return 0.0 if not pred else 1.0
    return levenshtein(pred or "", ref) / len(ref)


def align_ops(pred: str, ref: str) -> list[tuple[str, str]]:
    """Пары (символ эталона, символ предсказания) по оптимальному выравниванию; '' = пропуск."""
    n, m = len(ref), len(pred)
    D = np.zeros((n + 1, m + 1), dtype=int)
    D[:, 0] = range(n + 1)
    D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != pred[j - 1]))
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != pred[j - 1]):
            ops.append((ref[i - 1], pred[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append((ref[i - 1], "")); i -= 1
        else:
            ops.append(("", pred[j - 1])); j -= 1
    return ops[::-1]


def confusion_pairs(preds: list[str], refs: list[str]) -> Counter:
    c: Counter = Counter()
    for p, r in zip(preds, refs):
        for a, b in align_ops(key(p), key(r)):
            if a != b:
                c[(a or "∅", b or "∅")] += 1
    return c


# ----------------------------------------------------------------------------------------------
def load_annotations(path) -> pd.DataFrame:
    try:
        a = pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        return pd.DataFrame(columns=["file", "type", "readable"])
    return a


def prepare_eval_frame(pred: pd.DataFrame, labels: pd.DataFrame, manifest: pd.DataFrame,
                       ann: pd.DataFrame, split: str) -> pd.DataFrame:
    """Склейка предсказаний с метками, выборкой и ручной разметкой."""
    df = pred.copy()
    for c in ("melt", "sheet", "sheet_key", "type", "status", "grade", "order", "batch",
              "thickness", "width", "length"):
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    df = df.merge(labels[["file", "melt_raw", "melt_year", "sheet_key", "weak_type"]]
                  .rename(columns={"sheet_key": "true_sheet_key"}), on="file", how="left")
    df = df.merge(manifest[["file", "split"]], on="file", how="left")
    if split != "all":
        df = df[df["split"] == split]
    a = ann.copy()
    if len(a):
        a = a.rename(columns={c: f"true_{c}" for c in a.columns if c not in ("file", "readable")})
        df = df.merge(a, on="file", how="left")
        df = df.rename(columns={"true_type": "true_type_manual"})
        df["annotated"] = df["true_type_manual"].notna()
    else:
        df["annotated"] = False
        df["true_type_manual"] = np.nan
        df["readable"] = np.nan
    df["readable_flag"] = df["readable"].astype(str).str.lower().isin(["1", "true", "да", "yes"])
    df["true_type"] = df["true_type_manual"].where(df["annotated"], df["weak_type"])
    df["true_type"] = df["true_type"].fillna("unknown")
    df["status"] = df["status"].fillna("unreadable")
    return df


def _row_metrics(d: pd.DataFrame) -> dict:
    n = len(d)
    if n == 0:
        return {"n": 0}
    m1 = np.mean([digits(p) == digits(t) and digits(p) != "" for p, t in zip(d["sheet_key"], d["true_sheet_key"])])
    m2 = np.mean([melt_equal(p, r, y if isinstance(y, str) else "")
                  for p, r, y in zip(d["melt"], d["melt_raw"], d["melt_year"])])
    m3 = float(np.mean(d["type"] == d["true_type"]))
    cer_melt = float(np.mean([cer(key(p), key(r)) for p, r in zip(d["melt"], d["melt_raw"])]))
    cer_sheet = float(np.mean([cer(digits(p), digits(t)) for p, t in zip(d["sheet_key"], d["true_sheet_key"])]))
    acc = d[d["status"] == "accepted"]
    if len(acc):
        ok = np.array([(digits(p) == digits(t) and digits(p) != "") and melt_equal(pm, r, y if isinstance(y, str) else "")
                       for p, t, pm, r, y in zip(acc["sheet_key"], acc["true_sheet_key"], acc["melt"],
                                                 acc["melt_raw"], acc["melt_year"])])
        sel_acc = float(ok.mean())
    else:
        sel_acc = float("nan")
    t = d["time_s"].astype(float) if "time_s" in d else pd.Series([np.nan])
    return {
        "n": n, "M1_sheet_exact": float(m1), "M2_melt_exact": float(m2), "M3_type_acc": m3,
        "M4_CER_melt": cer_melt, "M4_CER_sheet": cer_sheet,
        "M5_selective_acc": sel_acc, "M5_coverage": float(len(acc) / n), "n_accepted": int(len(acc)),
        "share_review": float((d["status"] == "review").mean()),
        "share_unreadable": float((d["status"] == "unreadable").mean()),
        "M6_time_mean_s": float(t.mean()), "M6_time_p95_s": float(t.quantile(0.95)),
    }


def extra_field_accuracy(df: pd.DataFrame) -> dict:
    """M4 (доп. поля): точность на размеченной читаемой подвыборке (нормализованное сравнение строк)."""
    a = df[df["annotated"] & df["readable_flag"]]
    out = {}
    for name in ("grade", "thickness", "width", "length", "order", "batch"):
        tcol = f"true_{name}"
        if tcol not in a.columns or name not in a.columns:
            continue
        t = a[tcol].fillna("").astype(str)
        mask = t.str.strip() != ""
        if mask.sum() == 0:
            continue
        ok = [key(p.replace(",", ".")) == key(tt.replace(",", ".")) for p, tt in zip(a.loc[mask, name].astype(str), t[mask])]
        out[name] = {"n": int(mask.sum()), "acc": round(float(np.mean(ok)), 4)}
    return out


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица метрик: подвыборки (все / размеченные читаемые) x (всего / по типам)."""
    rows = []
    subsets = {"all": df, "annotated_readable": df[df["annotated"] & df["readable_flag"]]}
    for sname, sub in subsets.items():
        r = _row_metrics(sub); r.update(subset=sname, type="ALL"); rows.append(r)
        for t in TYPES:
            r = _row_metrics(sub[sub["true_type"] == t]); r.update(subset=sname, type=t); rows.append(r)
    cols = ["subset", "type", "n"] + [c for c in rows[0] if c not in ("subset", "type", "n")]
    return pd.DataFrame(rows).reindex(columns=cols)


def to_markdown(table: pd.DataFrame, title: str) -> str:
    t = table.copy()
    for c in t.columns:
        if t[c].dtype == float:
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    try:
        body = t.to_markdown(index=False)
    except ImportError:
        body = "```\n" + t.to_string(index=False) + "\n```"
    return f"# {title}\n\n{body}\n"


# ----------------------------------------------------------------------------------------------
def calibrate_threshold(df: pd.DataFrame, target_acc: float = 0.80, min_support: int = 10) -> dict:
    """Выбор порога уверенности на ВАЛИДАЦИИ (M5): минимальный порог, при котором точность принятых
    не ниже target_acc; из подходящих берём тот, что даёт наибольшую долю принятых."""
    cand = df[df["rule_ok"].astype(str) == "True"].copy()
    cand["ok"] = [(digits(p) == digits(t) and digits(p) != "") and melt_equal(pm, r, y if isinstance(y, str) else "")
                  for p, t, pm, r, y in zip(cand["sheet_key"], cand["true_sheet_key"], cand["melt"],
                                            cand["melt_raw"], cand["melt_year"])]
    cand = cand.sort_values("record_conf", ascending=False).reset_index(drop=True)
    best = None
    total = max(len(df), 1)
    cum_ok = cand["ok"].cumsum()
    for i in range(len(cand)):
        n = i + 1
        if n < min_support:
            continue
        acc = cum_ok.iloc[i] / n
        if acc >= target_acc:
            best = {"threshold": float(cand["record_conf"].iloc[i]), "val_accuracy": float(acc),
                    "val_coverage": float(n / total), "n_accepted": int(n)}
    if best is None:
        best = {"threshold": 1.01, "val_accuracy": float("nan"), "val_coverage": 0.0, "n_accepted": 0,
                "note": f"точность {target_acc:.0%} на валидации недостижима - автопринятие отключено"}
    best["target_accuracy"] = target_acc
    return best


def save_calibration(path, cal: dict) -> None:
    from .utils import dump_json

    dump_json(cal, path)


def load_json(path) -> dict:
    return json.loads(open(path, encoding="utf-8").read())
