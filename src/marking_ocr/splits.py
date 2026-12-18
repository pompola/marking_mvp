"""FR-03 и FR-14: групповое разбиение 70/15/15 (группа = плавка) и проверка отсутствия утечки."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, work_path


def group_stratified_split(df: pd.DataFrame, ratios: dict[str, float], seed: int,
                           group_col: str = "group", strat_col: str = "weak_type") -> dict[str, str]:
    """Жадное разбиение групп: все кадры одной плавки попадают в одну выборку,
    пропорции размеров и типов маркировки максимально близки к целевым."""
    rng = np.random.RandomState(seed)
    types = sorted(df[strat_col].unique())
    total_by_type = Counter(df[strat_col])
    n_total = len(df)
    target = {s: {t: total_by_type[t] * r for t in types} for s, r in ratios.items()}
    target_n = {s: n_total * r for s, r in ratios.items()}

    items = [(g, Counter(sub[strat_col])) for g, sub in df.groupby(group_col)]
    rng.shuffle(items)
    items.sort(key=lambda x: -sum(x[1].values()))  # крупные группы раскладываем первыми

    cur = {s: Counter() for s in ratios}
    cur_n = {s: 0 for s in ratios}
    assign: dict[str, str] = {}
    for g, cnt in items:
        size = sum(cnt.values())
        best, best_cost = None, float("inf")
        for s in ratios:
            cost = ((cur_n[s] + size - target_n[s]) ** 2 - (cur_n[s] - target_n[s]) ** 2) / max(n_total, 1)
            for t in types:
                a = cur[s][t] + cnt.get(t, 0)
                cost += ((a - target[s][t]) ** 2 - (cur[s][t] - target[s][t]) ** 2) / max(total_by_type[t], 1)
            cost += rng.rand() * 1e-9
            if cost < best_cost:
                best, best_cost = s, cost
        assign[g] = best  # type: ignore[assignment]
        cur_n[best] += size  # type: ignore[index]
        for t, c in cnt.items():
            cur[best][t] += c  # type: ignore[index]
    return assign


def make_manifest(cfg: dict) -> pd.DataFrame:
    inv_path = work_path(cfg, "inventory.csv")
    if not inv_path.exists():
        raise FileNotFoundError("Сначала выполните команду inventory (нет inventory.csv).")
    inv = pd.read_csv(inv_path, keep_default_na=False, dtype=str)
    inv["parse_ok"] = inv["parse_ok"] == "True"
    inv["opens"] = inv["opens"] == "True"
    inv["is_duplicate"] = inv["is_duplicate"] == "True"

    use = inv[inv["opens"] & ~inv["is_duplicate"]].copy()
    use["group"] = np.where(use["parse_ok"], use["melt_key"], "file:" + use["file"])
    ratios = {k: cfg["split"][k] for k in ("train", "val", "test")}
    assign = group_stratified_split(use, ratios, cfg["seed"])
    use["split"] = use["group"].map(assign)

    man = inv[["file", "relpath", "melt_key", "sheet_key", "weak_type"]].copy()
    man = man.merge(use[["file", "group", "split"]], on="file", how="left")
    man["split"] = man["split"].fillna("excluded")
    man.loc[inv["is_duplicate"].values, "split"] = "duplicate"
    man.loc[~inv["opens"].values, "split"] = "broken"
    man["group"] = man["group"].fillna("")
    man.to_csv(work_path(cfg, "manifest.csv"), index=False, encoding="utf-8-sig")
    write_split_report(cfg, man)
    return man


def write_split_report(cfg: dict, man: pd.DataFrame) -> None:
    used = man[man["split"].isin(["train", "val", "test"])]
    ct = pd.crosstab(used["split"], used["weak_type"], margins=True)
    lines = ["# Разбиение выборок (FR-03)", "",
             f"seed = {cfg['seed']}. Группа = плавка (все кадры плавки в одной выборке).", "",
             "```", ct.to_string(), "```", "",
             "Доли: " + ", ".join(f"{s} = {n / len(used):.1%} ({n})"
                                  for s, n in used["split"].value_counts().items()), "",
             f"Исключено как дубликаты: {int((man['split'] == 'duplicate').sum())}; "
             f"битых файлов: {int((man['split'] == 'broken').sum())}.", ""]
    leaks = check_manifest_leakage(man)
    lines += ["## Проверка утечки", "", "- " + ("\n- ".join(leaks) if leaks else "пересечений плавок между выборками нет")]
    work_path(cfg, "split_report.md").write_text("\n".join(lines), encoding="utf-8")


def check_manifest_leakage(man: pd.DataFrame) -> list[str]:
    """Возвращает список нарушений: плавки или листы, попавшие в несколько выборок."""
    problems = []
    used = man[man["split"].isin(["train", "val", "test"]) & (man["melt_key"] != "")]
    for col, title in (("melt_key", "плавка"), ("group", "группа")):
        multi = used.groupby(col)["split"].nunique()
        bad = multi[multi > 1]
        if len(bad):
            problems.append(f"{title} встречается в нескольких выборках: {', '.join(map(str, bad.index[:10]))}")
    sheets = used.assign(sk=used["melt_key"] + "|" + used["sheet_key"]).groupby("sk")["split"].nunique()
    if (sheets > 1).any():
        problems.append(f"лист (плавка+номер) в нескольких выборках: {int((sheets > 1).sum())} шт.")
    return problems


FORBIDDEN_IN_PIPELINE = re.compile(r"(from\s+\.+\s*labels\s+import|from\s+marking_ocr\.labels|import\s+marking_ocr\.labels|parse_filename)")


def check_pipeline_does_not_use_filenames() -> list[str]:
    """Статическая часть FR-14/AC-12: модули распознавания не должны разбирать имя файла."""
    src = PROJECT_ROOT / "src" / "marking_ocr"
    targets = [src / "pipeline.py", src / "parsing.py", src / "preprocess.py", src / "geometry.py"]
    targets += sorted((src / "engines").glob("*.py")) + [src / "recognizer.py"]
    problems = []
    for p in targets:
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().startswith("#"):
                continue
            if FORBIDDEN_IN_PIPELINE.search(line) and "FORBIDDEN_IN_PIPELINE" not in line:
                problems.append(f"{p.name}:{i}: {line.strip()}")
    return problems
