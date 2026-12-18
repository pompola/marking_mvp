"""Ручная разметка. Запуск: marking-ocr annotate
Для каждого кадра: рамки строк (подсказка - распознавание B1), тип, читаемость, значения полей.
Результат: data/annotations/annotations.csv (по кадрам) и lines.csv (рамка + текст строки)."""
import json
import os
import sys
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marking_ocr.config import load_config, path_of  # noqa: E402
from marking_ocr.engines.easy import detect_boxes, get_reader  # noqa: E402
from marking_ocr.geometry import crop_polygon  # noqa: E402
from marking_ocr.preprocess import prepare_for_ocr, to_gray  # noqa: E402
from marking_ocr.utils import imread  # noqa: E402

cfg = load_config(os.environ.get("MARKING_OCR_CONFIG"))
ann_p, lines_p = path_of(cfg, "annotations_csv"), path_of(cfg, "lines_csv")
todo_p = ann_p.parent / "to_annotate.csv"
ANN_COLS = ["file", "type", "readable", "melt", "sheet", "grade", "thickness", "width", "length",
            "order", "batch", "text"]
LINE_COLS = ["file", "polygon", "rotation", "text"]

st.set_page_config(page_title="Разметка", layout="wide")
if not todo_p.exists():
    st.error("Нет списка to_annotate.csv. Выполните: marking-ocr sample-annotation")
    st.stop()
todo = pd.read_csv(todo_p, dtype=str, keep_default_na=False)
ann = pd.read_csv(ann_p, dtype=str, keep_default_na=False) if ann_p.exists() else pd.DataFrame(columns=ANN_COLS)
lines = pd.read_csv(lines_p, dtype=str, keep_default_na=False) if lines_p.exists() else pd.DataFrame(columns=LINE_COLS)
done = set(ann["file"])
st.sidebar.write(f"Размечено: {len(done)} из {len(todo)}")
only_new = st.sidebar.checkbox("Только неразмеченные", True)
pool = todo[~todo["file"].isin(done)] if only_new else todo
if pool.empty:
    st.success("Всё размечено.")
    st.stop()
idx = st.sidebar.number_input("Номер в списке", 1, len(pool), 1) - 1
row = pool.iloc[int(idx)]
st.subheader(f"{row['file']}  ({row['split']})")

img = imread(path_of(cfg, "images_dir") / row["relpath"])
prepared, _, _, _ = prepare_for_ocr(img, cfg)
gray = to_gray(prepared)


@st.cache_data(show_spinner="Ищу строки...")
def detect(rel):
    reader = get_reader(cfg)
    out = []
    for b in detect_boxes(reader, prepared, cfg["detector"]):
        best = (-1.0, "", 0)
        for rot in (0, 180, 90, 270):
            crop = to_gray(crop_polygon(gray, b, cfg["crop"]["pad_ratio"], rot))
            res = reader.recognize(crop, detail=1) if crop.shape[0] > 5 and crop.shape[1] > 7 else []
            if res and res[0][2] > best[0]:
                best = (float(res[0][2]), str(res[0][1]), rot)
        out.append({"polygon": b.tolist(), "text": best[1], "rotation": best[2]})
    return out


boxes = detect(row["relpath"])
vis = prepared.copy()
for i, b in enumerate(boxes):
    pts = [[int(x), int(y)] for x, y in b["polygon"]]
    cv2.polylines(vis, [__import__("numpy").array(pts)], True, (0, 255, 0), 2)
    cv2.putText(vis, str(i), tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)

with st.form("f"):
    c = st.columns(3)
    typ = c[0].selectbox("Тип маркировки", ["severstal", "mmk", "ural", "unknown"])
    readable = c[1].checkbox("Читаемо (надпись целиком в кадре, человек прочтёт)", True)
    st.caption("Текст строк: пустое поле = строку не использовать. Поворот - если кроп перевёрнут.")
    texts, rots = [], []
    for i, b in enumerate(boxes):
        cc = st.columns([4, 1])
        texts.append(cc[0].text_input(f"Строка {i}", b["text"], key=f"t{i}{row['file']}"))
        rots.append(cc[1].selectbox("Поворот", [0, 90, 180, 270], [0, 90, 180, 270].index(b["rotation"]),
                                    key=f"r{i}{row['file']}"))
    extra = st.text_area("Строки без рамки (по одной в строке)", "")
    f1 = st.columns(6)
    melt, sheet, grade = f1[0].text_input("Плавка"), f1[1].text_input("Итоговый № листа"), f1[2].text_input("Марка")
    thick, width, length = f1[3].text_input("Толщина"), f1[4].text_input("Ширина"), f1[5].text_input("Длина")
    f2 = st.columns(2)
    order, batch = f2[0].text_input("Заказ"), f2[1].text_input("Партия")
    ok = st.form_submit_button("Сохранить и далее")

if ok:
    kept = [(b, t, r) for b, t, r in zip(boxes, texts, rots) if t.strip()]
    full = "\n".join([t for _, t, _ in kept] + [x for x in extra.splitlines() if x.strip()])
    ann = pd.concat([ann[ann["file"] != row["file"]], pd.DataFrame([{
        "file": row["file"], "type": typ, "readable": int(readable), "melt": melt, "sheet": sheet, "grade": grade,
        "thickness": thick, "width": width, "length": length, "order": order, "batch": batch, "text": full}])])
    lines = pd.concat([lines[lines["file"] != row["file"]], pd.DataFrame([{
        "file": row["file"], "polygon": json.dumps(b["polygon"]), "rotation": r, "text": t} for b, t, r in kept],
        columns=LINE_COLS)]) if readable else lines[lines["file"] != row["file"]]
    ann_p.parent.mkdir(parents=True, exist_ok=True)
    ann[ANN_COLS].to_csv(ann_p, index=False, encoding="utf-8-sig")
    lines[LINE_COLS].to_csv(lines_p, index=False, encoding="utf-8-sig")
    st.rerun()
