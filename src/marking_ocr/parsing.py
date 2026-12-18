"""FR-07, FR-08: определение типа маркировки, разбор полей по шаблонам, проверки значений.

Модуль работает только с текстом строк и их уверенностями. Имя файла не используется (FR-14).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .datatypes import TextLine
from .textnorm import canon, digit_share, digitify, key

DIMS_RE = re.compile(r"(\d{1,2}(?:[.,]\d{1,2})?)\s*X\s*(\d{3,4})\s*X\s*(\d{4,5})")
DIMS_SPACED_RE = re.compile(r"(?<![\d.,])(\d{1,2}(?:[.,]\d{1,2})?)\s+(\d{4})\s+(\d{5})(?!\d)")


@dataclass
class FieldValue:
    name: str
    value: str
    conf: float
    line_idx: int = -1
    source: str = "regex"                  # regex | dictionary | heuristic
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"value": self.value, "conf": round(float(self.conf), 4), "source": self.source}
        d.update(self.extra)
        return d


@dataclass
class ParseResult:
    type: str = "unknown"
    type_conf: float = 0.0
    type_scores: dict = field(default_factory=dict)
    fields: dict[str, FieldValue] = field(default_factory=dict)
    melt: FieldValue | None = None
    sheet_final: FieldValue | None = None
    blocking: list[str] = field(default_factory=list)     # причины, запрещающие автопринятие
    warnings: list[str] = field(default_factory=list)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _compile(pattern: str) -> re.Pattern:
    """{{слово}} в шаблоне заменяется на каноническую форму слова (кириллица -> латиница-двойники)."""
    pattern = re.sub(r"\{\{(.+?)\}\}", lambda m: re.escape(canon(m.group(1))), pattern)
    return re.compile(pattern)


def _span_conf(line: TextLine, start: int, end: int) -> float:
    c = line.char_confs[start:end] or [line.conf]
    return float(0.5 * np.mean(c) + 0.5 * np.min(c))


class MarkingParser:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.types = cfg["types"]
        self.grades = [(g, key(g)) for g in cfg["steel_grades"]]
        self.max_dist = cfg.get("grade_max_edit_distance", 1)
        self.min_type_score = cfg["type_detection"]["min_score"]
        self.checks = cfg["checks"]
        self._rx: dict[tuple[str, str], re.Pattern] = {}
        for t, spec in self.types.items():
            for fname, fs in spec["fields"].items():
                if "pattern" in fs:
                    self._rx[(t, fname)] = _compile(fs["pattern"])
        self._kw = {t: [canon(k) for k in spec.get("keywords", [])] for t, spec in self.types.items()}

    # ------------------------------------------------------------------ поиск полей
    @staticmethod
    def _variants(text: str) -> list[str]:
        """[канон, канон с заменой букв-двойников цифр, канон с заменой всех символов слова, кроме первого]."""
        c = canon(text)
        out = [c, c, c]
        if digit_share(c) >= 0.5:
            out[1] = digitify(c)
            out[2] = re.sub(r"\S+", lambda m: m.group(0)[0] + digitify(m.group(0)[1:]), c)
        return out

    def _find_regex(self, t: str, fname: str, fs: dict, lines: list[TextLine],
                    variants: list[list[str]], rx: re.Pattern | None = None) -> list[FieldValue]:
        rx = rx or self._rx[(t, fname)]
        cands: list[FieldValue] = []
        for i, line in enumerate(lines):
            mode = fs.get("digitify")
            for vi, text in enumerate(variants[i]):
                if vi == 1 and mode not in (True, "full"):
                    continue
                if vi == 2 and mode != "tail":
                    continue
                if vi > 0 and text == variants[i][0]:
                    continue
                found = False
                for m in rx.finditer(text):
                    groups = [g for g in m.groups() if g is not None]
                    if "format" in fs:
                        val = fs["format"].format(*[re.sub(r"\s+", "", g) for g in groups])
                    else:
                        val = re.sub(r"\s+", "", groups[0] if groups else m.group(0))
                    if m.groups():
                        s = min(m.start(k) for k in range(1, len(m.groups()) + 1) if m.group(k) is not None)
                        e = max(m.end(k) for k in range(1, len(m.groups()) + 1) if m.group(k) is not None)
                    else:
                        s, e = m.start(), m.end()
                    conf = _span_conf(line, s, e)
                    src = "heuristic" if fs.get("heuristic") else "regex"
                    if src == "heuristic":
                        conf *= 0.7
                    if vi > 0:
                        conf *= 0.95        # значение получено заменой букв-двойников цифр
                    cands.append(FieldValue(fname, val, conf, i, src, {"variant": "digit"} if vi > 0 else {}))
                    found = True
                if found:
                    break
        return cands

    def _find_dims(self, lines, variants, spaced: bool = False) -> list[FieldValue]:
        cands = []
        for i, line in enumerate(lines):
            for vi, text in enumerate(variants[i]):
                m = DIMS_RE.search(text) or (DIMS_SPACED_RE.search(text) if spaced else None)
                if m:
                    t_, w_, l_ = m.group(1).replace(",", "."), m.group(2), m.group(3)
                    conf = _span_conf(line, m.start(), m.end())
                    cands.append(FieldValue("dims", f"{t_}x{w_}x{l_}", conf, i, "regex",
                                            {"thickness": t_, "width": w_, "length": l_}))
                    break
        return cands

    def _find_grade(self, lines) -> list[FieldValue]:
        """Марка ищется в строке целиком, а также среди слов и пар соседних слов
        (например, в строке «ММК 17Г1С-У» или «К60 D»)."""
        cands = []
        for i, line in enumerate(lines):
            toks = canon(line.text).split()
            grams = [" ".join(toks)] + toks + [" ".join(toks[j:j + 2]) for j in range(len(toks) - 1)]
            for g in grams:
                k = key(g)
                if len(k) < 3:
                    continue
                best = min(self.grades, key=lambda x: levenshtein(k, x[1]))
                d = levenshtein(k, best[1])
                allowed = 0 if len(best[1]) <= 3 else self.max_dist
                if d <= allowed:
                    cands.append(FieldValue("grade", best[0], line.conf * (1.0 - 0.15 * d), i, "dictionary",
                                            {"edit_distance": d}))
        return cands

    def _pick(self, name: str, cands: list[FieldValue], required: bool,
              blocking: list[str]) -> FieldValue | None:
        if not cands:
            return None
        by_value: dict[str, FieldValue] = {}
        for c in cands:
            if c.value not in by_value or c.conf > by_value[c.value].conf:
                by_value[c.value] = c
        ranked = sorted(by_value.values(), key=lambda c: -c.conf)
        best = ranked[0]
        if len(ranked) > 1 and required and ranked[1].conf >= 0.8 * best.conf:
            blocking.append(f"ambiguous_{name}")
            best.extra["alternatives"] = [r.value for r in ranked[1:4]]
        return best

    # ------------------------------------------------------------------ основной метод
    def parse(self, lines: list[TextLine], rows: list[TextLine] | None = None) -> ParseResult:
        """lines - найденные строки; rows - необязательные склейки строк одного ряда
        (в маркировке число часто разбито детектором на отдельные куски: «Z32167 3402 26»)."""
        base_n = len(lines)
        lines = list(lines) + [r for r in (rows or []) if len(r.text.split()) > 1]
        stacked = [r for r in (rows or []) if len(r.text.split()) > 1]          # «4522 25» в одной строке
        stacked += [TextLine(a.polygon, a.text + " " + b.text, (a.conf + b.conf) / 2,
                             a.char_confs + [a.conf] + b.char_confs)
                    for a, b in zip(rows or [], (rows or [])[1:])]                 # «4522» над «25»
        variants = [self._variants(l.text) for l in lines]
        svariants = [self._variants(l.text) for l in stacked]
        per_type: dict[str, tuple[dict[str, FieldValue], list[str], float]] = {}
        scores: dict[str, float] = {}
        for t, spec in self.types.items():
            fields: dict[str, FieldValue] = {}
            blocking: list[str] = []
            score = 0.0
            for fname, fs in spec["fields"].items():
                kind = fs.get("kind", "regex")
                if kind == "dims":
                    cands = self._find_dims(lines, variants, fs.get("spaced", False))
                elif kind == "dictionary":
                    cands = self._find_grade(lines)
                else:
                    cands = self._find_regex(t, fname, fs, lines, variants)
                    if "stacked_pattern" in fs and stacked:
                        cands += self._find_regex(t, fname, {**fs, "pattern": fs["stacked_pattern"]}, stacked,
                                                  svariants, rx=_compile(fs["stacked_pattern"]))
                best = self._pick(fname, cands, fs.get("required", False), blocking)
                if best:
                    fields[fname] = best
                    if best.source != "heuristic":
                        w = fs.get("weight", 0.5)
                        score += w * (0.5 if best.extra.get("variant") == "digit" else 1.0)
            joined = " ".join(canon(l.text) for l in lines[:base_n])
            score += 3.0 * sum(1 for k in self._kw[t] if k and k in joined)
            per_type[t] = (fields, blocking, score)
            scores[t] = score

        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best_t, best_s = ranked[0]
        second_s = ranked[1][1] if len(ranked) > 1 else 0.0
        res = ParseResult(type_scores={k: round(v, 3) for k, v in scores.items()})
        if best_s < self.min_type_score:
            res.type, res.type_conf = "unknown", 0.0
            res.blocking.append("type_unknown")
            return res
        res.type = best_t
        res.type_conf = (min(1.0, 0.5 + best_s / 8.0) if second_s == 0
                         else best_s / (best_s + second_s))
        if second_s > 0 and second_s >= 0.8 * best_s:
            res.blocking.append("type_ambiguous")
        fields, blocking, _ = per_type[best_t]
        res.fields = fields
        res.blocking += blocking
        spec = self.types[best_t]
        for fname, fs in spec["fields"].items():
            if fs.get("required") and fname not in fields:
                res.blocking.append(f"missing_{fname}")
        if len([l for l in lines[:base_n] if l.text.strip()]) < spec.get("min_lines", 1):
            res.blocking.append("too_few_lines")
        res.melt = fields.get("melt")
        res.sheet_final = fields.get(spec["final_sheet"])
        self._check_values(res)
        return res

    # ------------------------------------------------------------------ проверки значений
    def _check_values(self, res: ParseResult) -> None:
        lo, hi = self.checks["melt_year"]
        if res.melt:
            m = re.match(r"^((?:19|20)\d{2})-", res.melt.value)
            if m and not (lo <= int(m.group(1)) <= hi):
                res.blocking.append("melt_year_out_of_range")
        d = res.fields.get("dims")
        if d:
            rng = self.checks["dims_range"]
            for k in ("thickness", "width", "length"):
                v = float(d.extra[k])
                if not (rng[k][0] <= v <= rng[k][1]):
                    res.blocking.append(f"dims_{k}_out_of_range")
        for name in ("melt", "roll_sheet", "sheet"):
            f = res.fields.get(name)
            if f and f.conf < 0.3:
                res.warnings.append(f"low_conf_{name}")
        if "grade" not in res.fields:
            res.warnings.append("grade_not_found")


def make_rows(lines: list[TextLine]) -> list[TextLine]:
    """Склейка строк, лежащих в одном горизонтальном ряду (кадр уже выровнен, текст горизонтален).

    Если большинство строк прочитано в повороте 180°, порядок чтения переворачивается."""
    if not lines:
        return []
    flip = np.median([l.rotation for l in lines]) == 180
    cy = np.array([l.polygon[:, 1].mean() for l in lines])
    hh = np.array([np.ptp(l.polygon[:, 1]) for l in lines])
    row_h = max(float(np.median(hh)), 1.0)
    order = np.argsort(cy * (-1 if flip else 1))
    rows: list[list[int]] = []
    for i in order:
        if rows and abs(cy[i] - np.mean([cy[j] for j in rows[-1]])) <= 0.6 * row_h:
            rows[-1].append(int(i))
        else:
            rows.append([int(i)])
    out = []
    for r in rows:
        r.sort(key=lambda j: (-1 if flip else 1) * lines[j].polygon[:, 0].mean())
        text, confs = "", []
        for j in r:
            if text:
                text += " "
                confs.append(float(np.mean(lines[j].char_confs or [lines[j].conf])))
            text += lines[j].text
            confs += lines[j].char_confs
        poly = np.concatenate([lines[j].polygon for j in r])
        x0, y0, x1, y1 = poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()
        out.append(TextLine(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), text,
                            float(np.mean([lines[j].conf for j in r])), confs))
    return out
