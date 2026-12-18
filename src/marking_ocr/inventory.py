"""FR-01: инвентаризация архива и отчёт о качестве данных."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .config import out_path, path_of, work_path
from .labels import build_labels_table
from .utils import file_hash, imread, progress


def dhash(gray: np.ndarray, size: int = 8) -> int:
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def run_inventory(cfg: dict) -> pd.DataFrame:
    images_dir = path_of(cfg, "images_dir")
    labels = build_labels_table(cfg, images_dir)
    if labels.empty:
        raise FileNotFoundError(
            f"В папке {images_dir} нет изображений. Распакуйте архив с фотографиями в эту папку."
        )
    recs = []
    for _, r in progress(labels.iterrows(), "Инвентаризация", total=len(labels)):
        p = images_dir / r["relpath"]
        info = {"size_bytes": p.stat().st_size, "sha256": file_hash(p), "opens": False,
                "width": 0, "height": 0, "mean_brightness": np.nan, "contrast_std": np.nan,
                "sharpness": np.nan, "dhash": 0}
        img = imread(p)
        if img is not None:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            info.update(opens=True, height=g.shape[0], width=g.shape[1],
                        mean_brightness=float(g.mean()), contrast_std=float(g.std()),
                        sharpness=float(cv2.Laplacian(g, cv2.CV_64F).var()), dhash=dhash(g))
        recs.append(info)
    inv = pd.concat([labels.reset_index(drop=True), pd.DataFrame(recs)], axis=1)

    # точные дубликаты: оставляем первый по имени, остальные помечаем
    inv = inv.sort_values("file").reset_index(drop=True)
    inv["is_duplicate"] = inv.duplicated("sha256", keep="first")
    inv["duplicate_of"] = inv.groupby("sha256")["file"].transform("first")
    inv.loc[~inv["is_duplicate"], "duplicate_of"] = ""

    # почти-дубликаты (dHash, расстояние <= 2) - только отчёт, без исключения
    hashes = inv.loc[inv["opens"] & ~inv["is_duplicate"], ["file", "dhash"]].values.tolist()
    near = []
    buckets: dict[int, list] = {}
    for f, h in hashes:
        buckets.setdefault(int(h) >> 48, []).append((f, int(h)))
    for items in buckets.values():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if hamming(items[i][1], items[j][1]) <= 2:
                    near.append((items[i][0], items[j][0]))
    inv.drop(columns=["dhash"]).to_csv(work_path(cfg, "inventory.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(near, columns=["file_a", "file_b"]).to_csv(
        work_path(cfg, "near_duplicates.csv"), index=False, encoding="utf-8-sig")
    labels_cols = ["file", "relpath", "pipe_id", "melt_raw", "melt_year", "melt_key", "melt_number_key",
                   "sheet_raw", "sheet_key", "weak_type", "parse_ok", "problems"]
    inv[labels_cols].to_csv(work_path(cfg, "labels.csv"), index=False, encoding="utf-8-sig")
    write_quality_report(cfg, inv, near)
    return inv


def write_quality_report(cfg: dict, inv: pd.DataFrame, near: list) -> None:
    n = len(inv)
    ok = inv[inv["opens"]]
    lines = ["# Отчёт о качестве данных (FR-01)", ""]
    lines += [f"- Файлов в архиве: **{n}** (ожидалось по ТЗ: 2 906)",
              f"- Открываются: {int(inv['opens'].sum())}; не открываются: {int((~inv['opens']).sum())}",
              f"- Имя файла разобрано по шаблону: {int(inv['parse_ok'].sum())}; "
              f"не разобрано/с замечаниями: {int((~inv['parse_ok']).sum())}",
              f"- Точных дубликатов (по SHA-256): {int(inv['is_duplicate'].sum())}",
              f"- Пар почти-дубликатов (dHash<=2): {len(near)} (см. near_duplicates.csv)",
              f"- Уникальных плавок: {inv.loc[inv['parse_ok'], 'melt_key'].nunique()}",
              f"- Уникальных листов (ключ плавка+лист): "
              f"{inv.loc[inv['parse_ok']].groupby(['melt_key', 'sheet_key']).ngroups}", ""]
    lines += ["## Размеры кадров", ""]
    sizes = ok.groupby(["width", "height"]).size().reset_index(name="n").sort_values("n", ascending=False)
    lines += [sizes.to_markdown(index=False) if _has_tabulate() else sizes.to_string(index=False), ""]
    lines += ["## Распределение по предполагаемому типу маркировки", "",
              "_Тип определён по формату меток из имени файла (weak_type); истинный тип задаёт "
              "ручная разметка._", ""]
    wt = inv.groupby("weak_type").size().reset_index(name="n")
    lines += [wt.to_markdown(index=False) if _has_tabulate() else wt.to_string(index=False), ""]
    lines += ["## Яркость / контраст / резкость", ""]
    desc = ok[["mean_brightness", "contrast_std", "sharpness"]].describe().round(1)
    lines += [desc.to_markdown() if _has_tabulate() else desc.to_string(), ""]
    if inv["parse_ok"].any():
        per = inv[inv["parse_ok"]].groupby("melt_key").size()
        lines += ["## Плавки: кадров на плавку", "",
                  f"- мин/медиана/макс: {per.min()} / {per.median():.0f} / {per.max()}",
                  f"- крупнейшая плавка: {per.idxmax()} ({per.max()} кадров) - "
                  f"при групповом разбиении она целиком попадёт в одну выборку", ""]
    else:
        lines += ["## ВНИМАНИЕ: ни одно имя файла не разобрано по шаблону", "",
                  "Проверьте `filename: regex` в config.yaml (колонки file и problems в inventory.csv).", ""]
    probs = inv[inv["problems"] != ""][["file", "problems"]].head(30)
    if len(probs):
        lines += ["## Замечания к именам файлов (первые 30)", "",
                  probs.to_markdown(index=False) if _has_tabulate() else probs.to_string(index=False), ""]
    if inv["parse_ok"].any():
        first_letters = inv[inv["parse_ok"]].assign(
            first=lambda d: d["melt_number_key"].str[:1]).groupby(["weak_type", "first"]).size()
        lines += ["## Первые символы номера плавки по типам (для настройки шаблонов в config.yaml)", "",
                  "```", first_letters.to_string(), "```", ""]
    work_path(cfg, "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    _plots(cfg, inv)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _plots(cfg: dict, inv: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    inv.groupby("weak_type").size().plot.bar(ax=ax[0], title="Типы маркировки (по меткам)")
    inv["mean_brightness"].plot.hist(ax=ax[1], bins=40, title="Средняя яркость кадра")
    if inv["parse_ok"].any():
        inv[inv["parse_ok"]].groupby("melt_key").size().plot.hist(ax=ax[2], bins=30, title="Кадров на плавку")
    plt.tight_layout()
    fig.savefig(work_path(cfg, "inventory_overview.png"), dpi=120)
    plt.close(fig)
