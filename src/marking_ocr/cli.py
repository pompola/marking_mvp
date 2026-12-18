"""Командная строка проекта.  python run.py <команда> --help"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT, load_config, out_path, path_of, rel_path, work_path
from .utils import dump_json, imread, list_images, progress, set_seed

ENGINES = ["b1", "k1", "k2"]


# ---------------------------------------------------------------------------------- подготовка данных
def cmd_inventory(cfg, a):
    from .inventory import run_inventory

    inv = run_inventory(cfg)
    print(f"Файлов: {len(inv)}; дубликатов: {int(inv['is_duplicate'].sum())}; "
          f"имён не по шаблону: {int((~inv['parse_ok']).sum())}")
    print("Отчёт:", work_path(cfg, "data_quality_report.md"))


def cmd_split(cfg, a):
    from .splits import make_manifest

    man = make_manifest(cfg)
    print(man[man["split"].isin(["train", "val", "test"])]["split"].value_counts().to_string())
    print("Manifest:", work_path(cfg, "manifest.csv"), "| отчёт:", work_path(cfg, "split_report.md"))


def cmd_sample_annotation(cfg, a):
    """Список кадров для ручной разметки: сначала test, затем val, затем train; внутри - поровну по типам."""
    import math

    import numpy as np

    man = pd.read_csv(work_path(cfg, "manifest.csv"), dtype=str, keep_default_na=False)
    rng = np.random.RandomState(cfg["seed"])
    sizes = dict(cfg["split"]["annotation_sample"])
    for k in ("test", "val", "train"):
        v = getattr(a, k, None)
        if v is not None:
            sizes[k] = v
    parts = []
    for split in ("test", "val", "train"):
        n = int(sizes.get(split, 0))
        sub = man[man["split"] == split]
        if n <= 0 or sub.empty:
            continue
        per = math.ceil(n / sub["weak_type"].nunique())
        pick = pd.concat([g.sample(min(len(g), per), random_state=rng) for _, g in sub.groupby("weak_type")])
        if len(pick) < n:
            rest = sub[~sub["file"].isin(pick["file"])]
            pick = pd.concat([pick, rest.sample(min(n - len(pick), len(rest)), random_state=rng)])
        parts.append(pick.sample(frac=1, random_state=rng).head(n))
    if not parts:
        raise ValueError("Нечего размечать: все размеры выборок равны 0.")
    out = pd.concat(parts)[["file", "split", "weak_type", "relpath"]]
    p = path_of(cfg, "annotations_csv").parent / "to_annotate.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"Предложено для разметки: {len(out)} (test: {(out['split'] == 'test').sum()}, "
          f"val: {(out['split'] == 'val').sum()}, train: {(out['split'] == 'train').sum()}). Список: {p}")


def cmd_check_leakage(cfg, a):
    from .splits import check_manifest_leakage, check_pipeline_does_not_use_filenames

    man = pd.read_csv(work_path(cfg, "manifest.csv"), dtype=str, keep_default_na=False)
    p1, p2 = check_manifest_leakage(man), check_pipeline_does_not_use_filenames()
    for p in p1 + p2:
        print("НАРУШЕНИЕ:", p)
    print("Проверка утечки:", "ПРОЙДЕНА" if not (p1 or p2) else "НЕ ПРОЙДЕНА")
    return 1 if (p1 or p2) else 0


def cmd_make_reference(cfg, a):
    from .reference import make_reference

    print("Справочник:", make_reference(cfg))


def cmd_fetch_models(cfg, a):
    from .engines.easy import fetch_models

    print("Веса EasyOCR сохранены в", fetch_models(cfg))


# ---------------------------------------------------------------------------------- обучение
def cmd_build_lines(cfg, a):
    from .lines import build_line_dataset

    st = build_line_dataset(cfg, use_weak=not a.no_weak)
    print(json.dumps(st, ensure_ascii=False, indent=2))


def cmd_train(cfg, a):
    if a.model == "type":
        from .type_classifier import train_type_classifier

        print(train_type_classifier(cfg, device=a.device))
    else:
        from .training import train

        print(train(cfg, a.model, device=a.device, epochs=a.epochs))


# ---------------------------------------------------------------------------------- распознавание
def _make_reader(cfg, a):
    from .pipeline import MarkingReader
    from .reference import Reference

    ref = None
    ref_path = Path(a.reference) if getattr(a, "reference", None) else None
    if ref_path:
        ref = Reference.load(ref_path)
    tc = None
    if getattr(a, "type_classifier", False):
        from .type_classifier import TypeClassifier

        tc = TypeClassifier.load(cfg)
    return MarkingReader(cfg, a.engine, threshold=getattr(a, "threshold", None), type_classifier=tc, reference=ref)


def cmd_predict(cfg, a):
    from . import visualize

    p = Path(a.image)
    if not p.exists():
        raise FileNotFoundError(f"Файл не найден: {p}")
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
        raise ValueError(f"Неподдерживаемый формат файла: {p.suffix}. Допустимы JPG, PNG, BMP.")
    img = imread(p)
    if img is None:
        raise ValueError(f"Не удалось открыть изображение: {p}")
    reader = _make_reader(cfg, a)
    res = reader.read_array(img, image_id=p.name)
    d = res.to_dict(with_lines=True)
    if not res.lines:
        print("Предупреждение: текст на изображении не найден.", file=sys.stderr)
    print(json.dumps(d, ensure_ascii=False, indent=2))
    if a.png:
        visualize.save_png(img, res, a.png)
        print("PNG:", a.png, file=sys.stderr)
    if a.save:
        dump_json(d, a.save)


def cmd_preview(cfg, a):
    """Показывает, какой кадр получает детектор (после закраски ГД42 и выравнивания надписи)."""
    from . import preprocess as pp

    img = imread(a.image)
    if img is None:
        raise ValueError(f"Не удалось открыть изображение: {a.image}")
    ex = pp.prepare_ex(img, cfg)
    from .utils import imwrite

    imwrite(a.out, ex["prepared"])
    print(f"Угол надписи: {ex['angle']:.1f} градусов (уверенность {ex['angle_conf']:.2f}). Файл: {a.out}")


def _run_params(cfg, a, n, secs) -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for m in ("numpy", "cv2", "pandas", "torch", "easyocr"):
        try:
            versions[m] = __import__(m).__version__
        except Exception:
            versions[m] = None
    return {"time": datetime.now().isoformat(timespec="seconds"), "command": " ".join(sys.argv), "engine": a.engine,
            "n_images": n, "total_seconds": round(secs, 2), "seed": cfg["seed"], "versions": versions,
            "config_file": cfg["_path"], "config": {k: v for k, v in cfg.items() if not k.startswith("_")}}


def cmd_batch(cfg, a):
    """FR-10, FR-18: пакетная обработка папки (или выборки из manifest) -> CSV + JSON + параметры запуска."""
    set_seed(cfg["seed"])
    images_dir = path_of(cfg, "images_dir")
    if a.input:
        root = Path(a.input)
        if not root.exists():
            raise FileNotFoundError(f"Папка/файл не найден: {root}")
        paths = list_images(root)
        tag = a.tag or root.name
    else:
        man = pd.read_csv(work_path(cfg, "manifest.csv"), dtype=str, keep_default_na=False)
        paths = [images_dir / r for r in man.loc[man["split"] == a.split, "relpath"]]
        tag = a.tag or a.split
    if a.limit:
        paths = paths[: a.limit]
    if not paths:
        raise FileNotFoundError("Нет изображений для обработки (проверьте путь или выборку).")
    reader = _make_reader(cfg, a)
    rows, full = [], []
    t0 = time.perf_counter()
    for p in progress(paths, f"Распознавание [{a.engine}]", total=len(paths)):
        try:
            res = reader.read_file(p)
        except Exception as e:          # одна плохая картинка не должна ронять пакет (NFR-08)
            from .pipeline import ReadResult

            res = ReadResult(image=p.name, status="unreadable", reasons=[f"error:{type(e).__name__}"],
                             engine=a.engine)
        rows.append(res.flat())
        full.append(res.to_dict())
    secs = time.perf_counter() - t0
    out_csv = out_path(cfg, f"predictions_{a.engine}_{tag}.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    dump_json(full, out_path(cfg, f"predictions_{a.engine}_{tag}.json"))
    dump_json(_run_params(cfg, a, len(paths), secs), out_path(cfg, f"run_params_{a.engine}_{tag}.json"))
    st = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
    print(f"Готово: {len(paths)} изображений за {secs:.1f} с ({secs / len(paths):.2f} с/изобр.). Статусы: {st}")
    print("CSV:", out_csv)


# ---------------------------------------------------------------------------------- оценка
def _eval_frame(cfg, engine, split, tag=None):
    from .metrics import load_annotations, prepare_eval_frame

    tag = tag or split
    pred = pd.read_csv(out_path(cfg, f"predictions_{engine}_{tag}.csv"), dtype=str, keep_default_na=False)
    for c in ("record_conf", "time_s", "n_lines"):
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    labels = pd.read_csv(work_path(cfg, "labels.csv"), dtype=str, keep_default_na=False)
    man = pd.read_csv(work_path(cfg, "manifest.csv"), dtype=str, keep_default_na=False)
    ann = load_annotations(path_of(cfg, "annotations_csv"))
    return prepare_eval_frame(pred, labels, man, ann, split)


def cmd_evaluate(cfg, a):
    from .metrics import evaluate, extra_field_accuracy, to_markdown

    df = _eval_frame(cfg, a.engine, a.split, a.tag)
    table = evaluate(df)
    extra = extra_field_accuracy(df)
    base = f"metrics_{a.engine}_{a.split}"
    table.to_csv(out_path(cfg, f"{base}.csv"), index=False, encoding="utf-8-sig")
    n_ann = int((df["annotated"] & df["readable_flag"]).sum())
    note = (f"\n\nВыборка: {a.split}; изображений: {len(df)}; размеченных читаемых: {n_ann}. "
            f"M3 на 'all' считается по меткам из имён файлов (weak), на 'annotated_readable' - по ручной разметке."
            f"\n\nДополнительные поля (M4, размеченная читаемая подвыборка): {json.dumps(extra, ensure_ascii=False)}\n")
    (out_path(cfg, f"{base}.md")).write_text(to_markdown(table, f"Метрики {a.engine.upper()} / {a.split}") + note,
                                             encoding="utf-8")
    dump_json({"table": table.to_dict(orient="records"), "extra_fields": extra}, out_path(cfg, f"{base}.json"))
    show = table[table["type"] == "ALL"][["subset", "n", "M1_sheet_exact", "M2_melt_exact", "M3_type_acc",
                                          "M4_CER_melt", "M5_selective_acc", "M5_coverage", "M6_time_mean_s"]]
    print(show.round(3).to_string(index=False))
    if n_ann < 100 and a.split == "test":
        print(f"\nВНИМАНИЕ: размеченных читаемых изображений в тесте {n_ann} (< 100, требование п. 4.4 ТЗ).")


def cmd_calibrate(cfg, a):
    from .metrics import calibrate_threshold, save_calibration

    df = _eval_frame(cfg, a.engine, "val", a.tag)
    cal = calibrate_threshold(df, cfg["status"]["target_selective_accuracy"])
    cal["engine"] = a.engine
    cal["calibrated_on"] = "val"
    cal["target_coverage"] = cfg["status"]["target_min_coverage"]
    save_calibration(rel_path(cfg, cfg["paths"]["models_dir"]) / f"calibration_{a.engine}.json", cal)
    print(json.dumps(cal, ensure_ascii=False, indent=2))
    print("Теперь заново запустите batch на нужной выборке: порог подхватится автоматически.")


def cmd_compare(cfg, a):
    """B1 vs K1 (vs K2) по типам маркировки: явно показываем, где модель не лучше базовой."""
    cols = ["M1_sheet_exact", "M2_melt_exact", "M3_type_acc", "M4_CER_melt", "M5_selective_acc", "M5_coverage"]
    tabs = {}
    for e in ENGINES:
        p = out_path(cfg, f"metrics_{e}_{a.split}.csv")
        if p.exists():
            tabs[e] = pd.read_csv(p)
    if "b1" not in tabs or len(tabs) < 2:
        raise FileNotFoundError("Нужны метрики B1 и хотя бы одной из K1/K2 (команда evaluate).")
    lines = [f"# Сравнение моделей на выборке {a.split}", ""]
    for subset in ("annotated_readable", "all"):
        lines += [f"## Подвыборка: {subset}", ""]
        rows = []
        for t in ["ALL", "severstal", "mmk", "ural"]:
            for e, tab in tabs.items():
                r = tab[(tab["subset"] == subset) & (tab["type"] == t)]
                if len(r) and r["n"].iloc[0] > 0:
                    rows.append({"тип": t, "модель": e.upper(), "n": int(r["n"].iloc[0]),
                                 **{c: round(float(r[c].iloc[0]), 3) for c in cols}})
        if not rows:
            lines += ["_нет данных (нет размеченных читаемых изображений в этой выборке)_", ""]
            continue
        df = pd.DataFrame(rows)
        lines += ["```", df.to_string(index=False), "```", ""]
        for t in ["ALL", "severstal", "mmk", "ural"]:
            b = df[(df["тип"] == t) & (df["модель"] == "B1")]
            for e in tabs:
                if e == "b1":
                    continue
                k = df[(df["тип"] == t) & (df["модель"] == e.upper())]
                if len(b) and len(k):
                    d = float(k["M1_sheet_exact"].iloc[0]) - float(b["M1_sheet_exact"].iloc[0])
                    verdict = "лучше B1" if d > 0 else ("не лучше B1" if d <= 0 else "")
                    lines.append(f"- {t}: {e.upper()} {verdict} по M1 (Δ = {d:+.3f})")
        lines.append("")
    p = out_path(cfg, f"comparison_{a.split}.md")
    p.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def cmd_errors(cfg, a):
    """FR-15: матрица путаниц символов и примеры ошибочных кадров."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from . import visualize
    from .datatypes import TextLine
    from .metrics import confusion_pairs
    from .pipeline import ReadResult
    from .textnorm import digits, key

    df = _eval_frame(cfg, a.engine, a.split, a.tag)
    wrong = df[[(digits(p) != digits(t)) or (key(m) != key(r)) for p, t, m, r in
                zip(df["sheet_key"], df["true_sheet_key"], df["melt"], df["melt_raw"])]]
    pairs = confusion_pairs(list(wrong["melt"]) + list(wrong["sheet_key"]),
                            list(wrong["melt_raw"]) + list(wrong["true_sheet_key"]))
    top = pairs.most_common(25)
    pd.DataFrame([{"эталон": a_, "предсказано": b_, "раз": c} for (a_, b_), c in top]).to_csv(
        out_path(cfg, f"confusions_{a.engine}_{a.split}.csv"), index=False, encoding="utf-8-sig")
    chars = sorted({c for (x, y), _ in pairs.items() for c in (x, y)})
    if chars:
        M = np.zeros((len(chars), len(chars)))
        for (x, y), c in pairs.items():
            M[chars.index(x), chars.index(y)] = c
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(M, cmap="Reds")
        ax.set_xticks(range(len(chars))); ax.set_xticklabels(chars)
        ax.set_yticks(range(len(chars))); ax.set_yticklabels(chars)
        ax.set_xlabel("предсказано"); ax.set_ylabel("эталон"); ax.set_title("Матрица путаниц символов (только ошибки)")
        fig.tight_layout(); fig.savefig(out_path(cfg, f"confusion_matrix_{a.engine}_{a.split}.png"), dpi=130)
        plt.close(fig)
    jpath = out_path(cfg, f"predictions_{a.engine}_{a.tag or a.split}.json")
    if jpath.exists():
        full = {d["image"]: d for d in json.loads(jpath.read_text(encoding="utf-8"))}
        images_dir = path_of(cfg, "images_dir")
        rel = dict(zip(pd.read_csv(work_path(cfg, "labels.csv"), dtype=str, keep_default_na=False)["file"],
                       pd.read_csv(work_path(cfg, "labels.csv"), dtype=str, keep_default_na=False)["relpath"]))
        out_dir = out_path(cfg, f"errors_{a.engine}_{a.split}")
        for f in list(wrong["file"])[: a.n]:
            d, img = full.get(f), imread(images_dir / rel.get(f, f))
            if d is None or img is None:
                continue
            res = ReadResult(image=f, status=d["status"], type=d["type"], melt=d["melt"]["value"],
                             sheet=d["sheet"]["value"], record_conf=d["record_conf"],
                             lines=[TextLine(np.array(l["polygon"]), l["text"], l["conf"]) for l in d["lines"]])
            visualize.save_png(img, res, out_dir / f"{Path(f).stem}.png")
    print(f"Ошибочных кадров: {len(wrong)} из {len(df)}. Топ путаниц:")
    for (x, y), c in top[:10]:
        print(f"  {x} -> {y}: {c}")


# ---------------------------------------------------------------------------------- приложения
def _launch(script: str, cfg: dict, extra=None):
    env = dict(os.environ, MARKING_OCR_CONFIG=cfg["_path"])
    cmd = [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app" / script)] + (extra or [])
    return subprocess.call(cmd, env=env)


def cmd_serve(cfg, a):
    return _launch("streamlit_app.py", cfg)


def cmd_annotate(cfg, a):
    return _launch("annotate_app.py", cfg)


def cmd_annotate_quick(cfg, a):
    return _launch("annotate_quick_app.py", cfg)


# ---------------------------------------------------------------------------------- разбор аргументов
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="marking-ocr", description="Считывание маркировки прокатных листов (MVP)")
    p.add_argument("--config", help="путь к config.yaml (по умолчанию - из текущей папки)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    add("inventory", cmd_inventory, "FR-01: инвентаризация архива, отчёт о качестве данных + FR-02 таблица меток")
    add("split", cmd_split, "FR-03: групповое разбиение 70/15/15, manifest.csv")
    sp = add("sample-annotation", cmd_sample_annotation, "список изображений для ручной разметки")
    for k in ("test", "val", "train"):
        sp.add_argument(f"--{k}", type=int, help=f"сколько кадров из выборки {k} (по умолчанию из config.yaml)")
    add("check-leakage", cmd_check_leakage, "FR-14: проверка отсутствия утечки")
    add("make-reference", cmd_make_reference, "FR-16: имитация учётной системы (CSV)")
    add("fetch-models", cmd_fetch_models, "скачать веса EasyOCR в папку проекта (нужна сеть один раз)")
    sp = add("build-lines", cmd_build_lines, "собрать обучающие строки (ручные + псевдоразметка по именам файлов)")
    sp.add_argument("--no-weak", action="store_true", help="только ручная разметка")
    sp = add("train", cmd_train, "FR-05: обучить K1 / K2 / классификатор типа")
    sp.add_argument("--model", choices=["k1", "k2", "type"], required=True)
    sp.add_argument("--device", default="cpu")
    sp.add_argument("--epochs", type=int)

    def common(sp, single=False):
        sp.add_argument("--engine", choices=ENGINES, default="k1")
        sp.add_argument("--reference", help="CSV-справочник для сверки (FR-16)")
        sp.add_argument("--threshold", type=float, help="порог уверенности (иначе из калибровки/конфига)")
        sp.add_argument("--type-classifier", action="store_true", help="использовать CNN-классификатор типа")

    sp = add("predict", cmd_predict, "FR-06: распознать одно изображение (JSON в stdout)")
    sp.add_argument("image")
    common(sp)
    sp.add_argument("--png", help="сохранить визуализацию (FR-11)")
    sp.add_argument("--save", help="сохранить JSON в файл")
    sp = add("preview", cmd_preview, "показать кадр после закраски ГД42 и выравнивания надписи")
    sp.add_argument("image")
    sp.add_argument("--out", default="preview.png")
    sp = add("batch", cmd_batch, "FR-10: пакетная обработка папки или выборки (CSV + JSON)")
    sp.add_argument("--input", help="папка с изображениями; без неё берётся выборка --split из manifest")
    sp.add_argument("--split", choices=["train", "val", "test"], default="test")
    sp.add_argument("--tag", help="суффикс имён выходных файлов")
    sp.add_argument("--limit", type=int)
    common(sp)
    for name, fn, h in (("evaluate", cmd_evaluate, "FR-12: метрики M1-M6, в том числе по типам"),
                        ("calibrate", cmd_calibrate, "подбор порога принятия на валидации (M5)"),
                        ("errors", cmd_errors, "FR-15: матрица путаниц и примеры ошибок")):
        sp = add(name, fn, h)
        sp.add_argument("--engine", choices=ENGINES, default="k1")
        sp.add_argument("--split", choices=["train", "val", "test"], default="test")
        sp.add_argument("--tag")
        if name == "errors":
            sp.add_argument("-n", type=int, default=30)
    sp = add("compare", cmd_compare, "сравнить B1 / K1 / K2 по типам")
    sp.add_argument("--split", choices=["val", "test"], default="test")
    add("serve", cmd_serve, "FR-17: веб-форма (Streamlit)")
    add("annotate", cmd_annotate, "полная разметка: строки + поля (медленно, ~3 мин на кадр)")
    add("annotate-quick", cmd_annotate_quick, "БЫСТРАЯ разметка: тип + читаемость (~15-20 с на кадр)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        rc = args.fn(cfg, args)
        return int(rc or 0)
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
