"""Быстрая разметка (~15-20 с на кадр). Запуск: marking-ocr annotate-quick

Для каждого кадра нужно только посмотреть на фото и подтвердить:
  1) тип маркировки (предзаполнен по формату номера плавки из имени файла - ПРОВЕРЬТЕ ПО КАРТИНКЕ),
  2) читаема ли надпись (целиком в кадре и человек её прочтёт),
  3) необязательно: совпадает ли надпись на фото с номером плавки/листа из имени файла.
Текст строк не вводится: номер плавки и листа берутся из имени файла, обучающие строки - из псевдоразметки.
Результат дописывается в data/annotations/annotations.csv после каждого кадра (можно закрыть в любой момент).
"""
import os
import sys
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marking_ocr.config import load_config, path_of, work_path  # noqa: E402
from marking_ocr.utils import imread  # noqa: E402

cfg = load_config(os.environ.get("MARKING_OCR_CONFIG"))
ann_p = path_of(cfg, "annotations_csv")
todo_p = ann_p.parent / "to_annotate.csv"
COLS = ["file", "type", "readable", "melt", "sheet", "grade", "thickness", "width", "length", "order",
        "batch", "text", "label_ok"]
TYPES = ["severstal", "mmk", "ural", "unknown"]
TYPE_RU = {"severstal": "Северсталь", "mmk": "ММК", "ural": "Уральская Сталь", "unknown": "Не определить"}

st.set_page_config(page_title="Быстрая разметка", layout="wide")
if not todo_p.exists():
    st.error("Нет списка кадров. Выполните: python run.py sample-annotation")
    st.stop()
todo = pd.read_csv(todo_p, dtype=str, keep_default_na=False)
ann = pd.read_csv(ann_p, dtype=str, keep_default_na=False) if ann_p.exists() else pd.DataFrame(columns=COLS)
ann = ann.reindex(columns=COLS, fill_value="")
labels = pd.read_csv(work_path(cfg, "labels.csv"), dtype=str, keep_default_na=False).set_index("file")
pool = todo[~todo["file"].isin(set(ann["file"]))]
st.sidebar.metric("Размечено", f"{len(ann)} из {len(todo)}")
st.sidebar.write("В тесте: ", int((todo[todo["file"].isin(set(ann["file"]))]["split"] == "test").sum()))
if pool.empty:
    st.success("Всё размечено.")
    st.stop()
row = pool.iloc[0]
lab = labels.loc[row["file"]]
st.subheader(f"{row['file']}   ({row['split']}, осталось {len(pool)})")
img = imread(path_of(cfg, "images_dir") / row["relpath"])
if img is None:
    st.error("Файл не открывается — помечаю как нечитаемый.")
    typ, readable, label_ok, save = "unknown", "Нет", "не проверял", st.button("Далее")
else:
    h, w = img.shape[:2]
    st.image(cv2.cvtColor(cv2.resize(img, (min(w, 1280), int(h * min(w, 1280) / w))), cv2.COLOR_BGR2RGB))
    st.caption(f"Из имени файла: плавка {lab['melt_raw']}, лист {lab['sheet_raw']}")
    with st.form(f"f_{row['file']}"):
        c = st.columns(3)
        default = lab["weak_type"] if lab["weak_type"] in TYPES else "unknown"
        typ = c[0].radio("Тип маркировки (по картинке)", TYPES, TYPES.index(default), format_func=TYPE_RU.get)
        readable = c[1].radio("Читаема надпись?", ["Да", "Нет"], 0,
                              help="Да: надпись целиком в кадре и человек её прочтёт")
        label_ok = c[2].radio("Совпадает с именем файла?", ["не проверял", "да", "нет"], 0,
                              help="Необязательно; нужно для проверки качества меток из имён")
        save = st.form_submit_button("Сохранить и следующее")
if save:
    new = {"file": row["file"], "type": typ, "readable": 1 if readable == "Да" else 0,
           "melt": lab["melt_raw"], "sheet": lab["sheet_key"], "label_ok": label_ok}
    ann = pd.concat([ann, pd.DataFrame([new]).reindex(columns=COLS, fill_value="")])
    ann_p.parent.mkdir(parents=True, exist_ok=True)
    ann[COLS].to_csv(ann_p, index=False, encoding="utf-8-sig")
    st.rerun()
