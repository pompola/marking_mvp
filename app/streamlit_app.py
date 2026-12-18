"""FR-17: веб-форма. Запуск: marking-ocr serve   (или: streamlit run app/streamlit_app.py)"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marking_ocr import visualize  # noqa: E402
from marking_ocr.config import load_config  # noqa: E402
from marking_ocr.pipeline import MarkingReader  # noqa: E402
from marking_ocr.reference import Reference  # noqa: E402

st.set_page_config(page_title="Считывание маркировки", layout="wide")
cfg = load_config(os.environ.get("MARKING_OCR_CONFIG"))


@st.cache_resource
def get_reader(engine: str, ref_path: str):
    ref = Reference.load(ref_path) if ref_path and Path(ref_path).exists() else None
    return MarkingReader(cfg, engine, reference=ref)


st.title("Считывание маркировки прокатных листов")
with st.sidebar:
    engine = st.selectbox("Модель", ["k1", "k2", "b1"], help="K1 - дообученная, B1 - базовая EasyOCR")
    ref_default = str((cfg["_root"] / cfg["paths"]["reference_csv"]))
    ref_path = st.text_input("Справочник CSV (необязательно)", ref_default)
    st.caption("Статусы: принято / требуется проверка / нечитаемо. Всё считается локально.")

up = st.file_uploader("Загрузите фотографию маркировки", type=["jpg", "jpeg", "png", "bmp"])
if up:
    img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Не удалось открыть файл как изображение.")
        st.stop()
    try:
        reader = get_reader(engine, ref_path)
        with st.spinner("Распознаю..."):
            res = reader.read_array(img, image_id=up.name)
    except Exception as e:  # понятное сообщение вместо трейсбека (NFR-08)
        st.error(f"Ошибка: {e}")
        st.stop()
    c1, c2 = st.columns([3, 2])
    c1.image(cv2.cvtColor(visualize.render(img, res), cv2.COLOR_BGR2RGB), use_container_width=True)
    d = res.to_dict()
    {"accepted": st.success, "review": st.warning, "unreadable": st.error}[res.status](
        f"{d['status_ru'].upper()}  (уверенность {res.record_conf:.2f}, порог {res.threshold:.2f})")
    if d["reasons_ru"]:
        c2.write("**Причины:** " + "; ".join(d["reasons_ru"]))
    c2.metric("Тип маркировки", res.type)
    c2.metric("Номер плавки", res.melt or "—")
    c2.metric("Итоговый номер листа", res.sheet or "—")
    if res.reference != "not_checked":
        c2.write("**Справочник:** " + {"in_system": "лист в системе", "not_in_system": "листа нет в системе"}[res.reference])
    c2.write(f"Время: {res.time_s:.2f} с")
    with st.expander("Все поля"):
        st.json(d["fields"])
    with st.expander("Найденные строки"):
        st.table([{"текст": l.text, "уверенность": round(l.conf, 3)} for l in res.lines])
    st.download_button("Скачать JSON", json.dumps(d, ensure_ascii=False, indent=2), f"{Path(up.name).stem}.json")
