"""FR-06, FR-08, FR-09: распознавание одного изображения -> структурированная запись со статусом.

ВАЖНО (FR-14): модуль не использует имя файла для распознавания. Путь нужен только для чтения
пикселей; в результат он попадает как идентификатор записи и ни на что не влияет.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import preprocess as pp
from .config import rel_path
from .datatypes import TextLine
from .geometry import (distance_to_rect, intersection_area_with_rect, polygon_area,
                       reading_order, touches_border)
from .parsing import MarkingParser, ParseResult, make_rows
from .textnorm import canon, digits, key
from .utils import imread

STATUS_ACCEPTED = "accepted"
STATUS_REVIEW = "review"
STATUS_UNREADABLE = "unreadable"
STATUS_RU = {STATUS_ACCEPTED: "принято", STATUS_REVIEW: "требуется проверка", STATUS_UNREADABLE: "нечитаемо"}

REASON_RU = {
    "type_unknown": "тип маркировки не определён",
    "type_ambiguous": "тип маркировки неоднозначен",
    "too_few_lines": "найдено слишком мало строк",
    "melt_year_out_of_range": "год плавки вне допустимого диапазона",
    "overlay_overlap": "надпись камеры ГД42 может перекрывать маркировку",
    "partial_in_frame": "надпись частично вне кадра",
    "low_confidence": "низкая уверенность распознавания",
    "image_too_dark": "кадр слишком тёмный",
    "low_contrast": "низкий контраст",
    "blurry": "кадр размыт",
    "no_text_found": "текст не найден",
    "type_conflict": "тип по тексту и по изображению не совпал",
    "read_error": "файл не удалось прочитать",
}


def reason_ru(code: str) -> str:
    if code in REASON_RU:
        return REASON_RU[code]
    if code.startswith("missing_"):
        return f"не найдено обязательное поле: {code[8:]}"
    if code.startswith("ambiguous_"):
        return f"поле неоднозначно: {code[10:]}"
    if code.startswith("dims_"):
        return "размеры вне допустимых диапазонов"
    return code


@dataclass
class ReadResult:
    image: str = ""
    status: str = STATUS_UNREADABLE
    reasons: list[str] = field(default_factory=list)
    type: str = "unknown"
    type_conf: float = 0.0
    type_source: str = "text"
    fields: dict = field(default_factory=dict)
    melt: str = ""
    melt_conf: float = 0.0
    sheet: str = ""
    sheet_conf: float = 0.0
    record_conf: float = 0.0
    rule_ok: bool = False
    lines: list[TextLine] = field(default_factory=list)
    overlay_box: tuple = (0, 0, 0, 0)
    quality: dict = field(default_factory=dict)
    time_s: float = 0.0
    engine: str = ""
    threshold: float = 0.0
    reference: str = "not_checked"

    @property
    def sheet_key(self) -> str:
        return digits(self.sheet) if digits(self.sheet) else key(self.sheet)

    @property
    def melt_key(self) -> str:
        return key(self.melt)

    def to_dict(self, with_lines: bool = True) -> dict:
        d = {
            "image": self.image,
            "status": self.status,
            "status_ru": STATUS_RU[self.status],
            "reasons": self.reasons,
            "reasons_ru": [reason_ru(r) for r in self.reasons],
            "type": self.type,
            "type_conf": round(self.type_conf, 4),
            "type_source": self.type_source,
            "melt": {"value": self.melt, "conf": round(self.melt_conf, 4)},
            "sheet": {"value": self.sheet, "conf": round(self.sheet_conf, 4)},
            "record_conf": round(self.record_conf, 4),
            "threshold": self.threshold,
            "fields": self.fields,
            "reference": self.reference,
            "quality": {k: round(v, 2) if isinstance(v, float) else v for k, v in self.quality.items()},
            "time_s": round(self.time_s, 3),
            "engine": self.engine,
        }
        if with_lines:
            d["lines"] = [l.to_dict() for l in self.lines]
        return d

    def flat(self) -> dict:
        """Плоская запись для CSV (FR-10)."""
        f = self.fields
        g = lambda name, sub="value": (f.get(name) or {}).get(sub, "")  # noqa: E731
        return {
            "file": self.image, "status": self.status, "reasons": ";".join(self.reasons),
            "type": self.type, "type_conf": round(self.type_conf, 4), "type_source": self.type_source,
            "melt": self.melt, "melt_conf": round(self.melt_conf, 4),
            "sheet": self.sheet, "sheet_key": self.sheet_key, "sheet_conf": round(self.sheet_conf, 4),
            "record_conf": round(self.record_conf, 4), "rule_ok": self.rule_ok,
            "grade": g("grade"), "thickness": g("dims", "thickness"), "width": g("dims", "width"),
            "length": g("dims", "length"), "order": g("order"), "batch": g("batch"),
            "extra": json.dumps({k: v["value"] for k, v in f.items()
                                 if k in ("code", "weight", "version", "ceq", "pcm")}, ensure_ascii=False),
            "n_lines": len(self.lines),
            "quality_mean": round(self.quality.get("mean_brightness", 0), 2),
            "quality_std": round(self.quality.get("contrast_std", 0), 2),
            "quality_sharp": round(self.quality.get("sharpness", 0), 2),
            "time_s": round(self.time_s, 3), "engine": self.engine, "reference": self.reference,
            "text": " | ".join(l.text for l in self.lines),
        }


def load_calibration(cfg: dict, engine: str) -> dict | None:
    p = rel_path(cfg, cfg["paths"]["models_dir"]) / f"calibration_{engine}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


class MarkingReader:
    """Полный конвейер: предобработка -> строки -> разбор -> проверки -> уверенность -> статус."""

    def __init__(self, cfg: dict, engine: str = "k1", engine_obj=None, threshold: float | None = None,
                 type_classifier=None, reference=None):
        self.cfg = cfg
        self.engine_name = engine
        self._engine = engine_obj
        self.parser = MarkingParser(cfg)
        self.type_classifier = type_classifier
        self.reference = reference
        cal = load_calibration(cfg, engine)
        self.threshold = float(threshold if threshold is not None
                               else (cal["threshold"] if cal else cfg["status"]["accept_threshold"]))
        self._overlay_re = re.compile(cfg["camera_overlay"]["line_regex"])

    @property
    def engine(self):
        if self._engine is None:
            from .engines import create_engine

            self._engine = create_engine(self.engine_name, self.cfg)
        return self._engine

    # ------------------------------------------------------------------
    def read_file(self, path: str | Path) -> ReadResult:
        img = imread(path)
        if img is None:
            return ReadResult(image=Path(path).name, status=STATUS_UNREADABLE, reasons=["read_error"],
                              engine=self.engine_name)
        return self.read_array(img, image_id=Path(path).name)

    def read_array(self, img: np.ndarray, image_id: str = "") -> ReadResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        res = ReadResult(image=image_id, engine=self.engine_name, threshold=self.threshold)

        ex = pp.prepare_ex(img, cfg)
        small, scale, rect = ex["small"], ex["scale"], ex["rect"]
        res.quality = pp.quality_metrics(small, exclude=rect)
        res.quality["text_angle"] = round(ex["angle"], 1)
        qflags = pp.quality_flags(res.quality, cfg["quality"])
        h, w = small.shape[:2]

        lines, rows, parse = self._attempt(ex)
        # не нашли плавку и лист - пробуем другие кандидаты угла, затем кадр без поворота
        tried = {round(ex["angle"])}
        for a in list(ex["candidates"]) + [0.0]:
            if parse.melt and parse.sheet_final:
                break
            if round(a) in tried:
                continue
            tried.add(round(a))
            ex2 = pp.prepare_ex(img, cfg, angle_override=a if abs(a) >= 1 else None, use_deskew=abs(a) >= 1)
            l2, r2, p2 = self._attempt(ex2)
            if self._score(p2, l2) > self._score(parse, lines):
                ex, lines, rows, parse = ex2, l2, r2, p2
        res.quality["text_angle"] = round(ex["angle"], 1)
        res.overlay_box = tuple(int(v / scale) for v in rect)
        res.lines = [self._to_original(l, scale) for l in lines]

        self._fill(res, parse)
        reasons = list(parse.blocking)

        # геометрические признаки неполной / перекрытой надписи (координаты кадра small)
        scfg = cfg["status"]
        if any(touches_border(l.polygon, w, h, scfg["border_margin_px"])
               and len(canon(l.text).strip()) >= scfg["min_text_len_for_border_flag"] for l in lines):
            reasons.append("partial_in_frame")
        if any(distance_to_rect(l.polygon, rect) <= cfg["camera_overlay"]["overlap_margin_px"] for l in lines):
            reasons.append("overlay_overlap")

        # тип по изображению (необязательный классификатор)
        if self.type_classifier is not None:
            ctype, cconf = self.type_classifier.predict(small)
            if parse.type == "unknown" and cconf >= 0.6:
                res.type, res.type_conf, res.type_source = ctype, cconf * 0.5, "image"
                reasons = [r for r in reasons if r != "type_unknown"]
                reasons.append("type_ambiguous")   # тип только по картинке - автопринятие запрещено
            elif parse.type != "unknown" and ctype != parse.type and cconf >= 0.8:
                reasons.append("type_conflict")

        for f in qflags:
            reasons.append("image_too_dark" if f == "too_dark" else f)

        res.rule_ok = not reasons
        res.record_conf = float(min(res.melt_conf, res.sheet_conf) * (0.5 + 0.5 * res.type_conf)) \
            if (res.melt and res.sheet) else 0.0

        # --- статус ---
        if not lines:
            res.status, reasons = STATUS_UNREADABLE, reasons + ["no_text_found"]
        elif "too_dark" in qflags and not (res.melt or res.sheet):
            res.status = STATUS_UNREADABLE
        elif res.type == "unknown" and not (res.melt or res.sheet):
            res.status = STATUS_UNREADABLE
        elif res.rule_ok and res.record_conf >= self.threshold:
            res.status = STATUS_ACCEPTED
        else:
            res.status = STATUS_REVIEW
            if res.rule_ok:
                reasons.append("low_confidence")
        res.reasons = sorted(set(reasons), key=reasons.index)

        if self.reference is not None and res.status == STATUS_ACCEPTED:
            res.reference = self.reference.lookup(res.melt, res.sheet)
        res.time_s = time.perf_counter() - t0
        return res

    def _attempt(self, ex: dict):
        lines, rows = self._read_lines(ex)
        return lines, rows, self.parser.parse(lines, rows)

    @staticmethod
    def _score(parse, lines) -> tuple:
        """Чем больше найдено полей и чем увереннее плавка/лист, тем лучше вариант поворота."""
        has = bool(parse.melt and parse.sheet_final)
        conf = min(parse.melt.conf, parse.sheet_final.conf) if has else 0.0
        return (has, len(parse.fields), conf, len(lines))

    def _read_lines(self, ex: dict):
        """Строки и склейки рядов в координатах кадра small (после обратного поворота)."""
        raw = self._filter_lines(self.engine.read(ex["prepared"]), ex["rect"], ex["M"])
        inv = cv2.invertAffineTransform(ex["M"])
        rows = make_rows(raw)                        # ряды определяем в выровненном кадре
        for l in raw + rows:
            l.polygon = cv2.transform(l.polygon.reshape(1, 4, 2).astype(np.float32), inv).reshape(4, 2)
        order = reading_order(raw)
        return [raw[i] for i in order], rows

    @staticmethod
    def _to_original(l: TextLine, scale: float) -> TextLine:
        return TextLine(l.polygon / scale, l.text, l.conf, l.char_confs, l.rotation)

    # ------------------------------------------------------------------
    def _filter_lines(self, lines: list[TextLine], rect, M) -> list[TextLine]:
        """Убирает пустые строки и надпись камеры (rect - в координатах small, строки - в prepared)."""
        out = []
        inv = cv2.invertAffineTransform(M)
        for l in lines:
            t = l.text.strip()
            if not t:
                continue
            poly_small = cv2.transform(l.polygon.reshape(1, 4, 2).astype(np.float32), inv).reshape(4, 2)
            area = max(polygon_area(poly_small), 1.0)
            inside = intersection_area_with_rect(poly_small, rect) / area
            if inside >= 0.6 and self._overlay_re.search(canon(t)):
                continue                      # это надпись камеры, а не маркировка
            out.append(l)
        return out

    @staticmethod
    def _fill(res: ReadResult, p: ParseResult) -> None:
        res.type, res.type_conf = p.type, p.type_conf
        res.fields = {k: v.to_dict() for k, v in p.fields.items()}
        if p.melt:
            res.melt, res.melt_conf = p.melt.value, p.melt.conf
        if p.sheet_final:
            res.sheet, res.sheet_conf = p.sheet_final.value, p.sheet_final.conf
