import unittest

import numpy as np
import pandas as pd

from helpers import FakeEngine, ROOT, make_cfg, synthetic_image, tmpdir
from marking_ocr import metrics, preprocess as pp
from marking_ocr.config import load_config
from marking_ocr.datatypes import TextLine
from marking_ocr.labels import format_sheet, melt_equal, parse_filename, weak_type
from marking_ocr.parsing import MarkingParser, make_rows
from marking_ocr.pipeline import MarkingReader
from marking_ocr.splits import check_manifest_leakage, check_pipeline_does_not_use_filenames, group_stratified_split
from marking_ocr.textnorm import canon, key

CFG = load_config(ROOT / "config.yaml")


def lines(*texts, conf=0.95):
    return [TextLine(np.array([[0, i * 30], [100, i * 30], [100, i * 30 + 20], [0, i * 30 + 20]]), t, conf)
            for i, t in enumerate(texts)]


class Labels(unittest.TestCase):
    def test_filename(self):
        r = parse_filename("Труба_123_Плавка_2023-В112021_Лист_190801001.jpg", CFG)
        self.assertTrue(r["parse_ok"])
        self.assertEqual((r["melt_year"], r["melt_key"], r["sheet_key"], r["weak_type"]),
                         ("2023", "2023B112021", "190801001", "mmk"))
        r = parse_filename("Труба_7_Плавка_327583_Лист_452225.jpg", CFG)
        self.assertEqual((r["weak_type"], r["melt_key"]), ("severstal", "327583"))
        r = parse_filename("Труба_9_Плавка_Z31397_Лист_40.jpg", CFG)
        self.assertEqual(r["weak_type"], "ural")
        self.assertFalse(parse_filename("photo.jpg", CFG)["parse_ok"])
        r = parse_filename("Труба №18986 Плавка №2023-В303529 Лист №192401002.jpg", CFG)
        self.assertEqual((r["pipe_id"], r["melt_key"], r["sheet_key"], r["weak_type"]),
                         ("18986", "2023B303529", "192401002", "mmk"))

    def test_alphabet_and_melt(self):
        self.assertEqual(key("2023-В112021"), key("2023-B112021"))
        self.assertTrue(melt_equal("2023-B112021", "2023-В112021", "2023"))
        self.assertTrue(melt_equal("B112021", "2023-В112021", "2023"))
        self.assertFalse(melt_equal("2023-B112022", "2023-В112021", "2023"))
        self.assertEqual(format_sheet("mmk", "190801001"), "19080-1001")
        self.assertEqual(format_sheet("severstal", "452225"), "4522-25")
        self.assertEqual(canon("Сэкв"), "CЭKB")


class Parsing(unittest.TestCase):
    P = MarkingParser(CFG)

    def test_three_types(self):
        r = self.P.parse(lines("14/3-2137", "К56", "327583", "4522-25", "12,00х2206х12020"))
        self.assertEqual((r.type, r.melt.value, r.sheet_final.value), ("severstal", "327583", "4522-25"))
        self.assertEqual(r.blocking, [])
        r = self.P.parse(lines("К60 D", "2023-В112021", "100", "19080-1001"))
        self.assertEqual((r.type, r.melt.value, r.sheet_final.value), ("mmk", "2023-B112021", "19080-1001"))
        r = self.P.parse(lines("4801190119 Z31397 3402 4", "К56-2"))
        self.assertEqual((r.type, r.melt.value, r.sheet_final.value), ("ural", "Z31397", "4"))

    def test_confusions_fixed_by_format(self):
        r = self.P.parse(lines("14/3-2137", "К56", "3275B3", "4522-2S"))
        self.assertEqual((r.melt.value, r.sheet_final.value), ("327583", "4522-25"))
        r = self.P.parse(lines("4801190119", "K56-2", "Z3I397 3402 4"))
        self.assertEqual(r.melt.value, "Z31397")

    def test_blocking(self):
        r = self.P.parse(lines("abc", "xyz"))
        self.assertIn("type_unknown", r.blocking)
        r = self.P.parse(lines("14/3-2137", "К56", "4522-25"))
        self.assertIn("missing_melt", r.blocking)
        r = self.P.parse(lines("К60", "1999-В112021", "100", "19080-1001"))
        self.assertIn("melt_year_out_of_range", r.blocking)
        r = self.P.parse(lines("14/3-2137", "327583", "4522-25", "12,00х2206х99999"))
        self.assertTrue(any(b.startswith("dims_") or b == "dims_length_out_of_range" for b in r.blocking) or "dims" not in r.fields)


def tl(x, y, t, w=120, h=24, conf=.9):
    return TextLine(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float), t, conf)


class RealLayouts(unittest.TestCase):
    """Раскладки надписей, снятые с реальных фото камеры ГД42."""
    P = MarkingParser(CFG)

    def test_mmk_photo(self):
        L = [tl(100, 50, "MMK 17Г1С-У"), tl(100, 100, "2023-B105965 100"), tl(100, 150, "19140-1001"),
             tl(100, 200, "12.00*3754*12040")]
        r = self.P.parse(L, make_rows(L))
        self.assertEqual((r.type, r.melt.value, r.sheet_final.value), ("mmk", "2023-B105965", "19140-1001"))
        self.assertEqual((r.fields["grade"].value, r.fields["dims"].value), ("17Г1С-У", "12.00x3754x12040"))
        self.assertEqual(r.blocking, [])

    def test_ural_photo_split_into_pieces(self):
        L = [tl(100, 50, "4801190119", 150), tl(300, 50, "Z32167"), tl(450, 50, "3402", 60), tl(550, 50, "26", 40),
             tl(100, 100, "09Г2С"), tl(260, 100, "10", 30), tl(320, 100, "2528", 60), tl(400, 100, "12020", 70)]
        r = self.P.parse(L, make_rows(L))
        self.assertEqual((r.type, r.melt.value, r.sheet_final.value), ("ural", "Z32167", "26"))
        self.assertEqual(r.fields["dims"].value, "10x2528x12020")

    def test_ural_photo_single_row(self):
        L = [tl(100, 50, "4801190119 Z32167 3402 26", 500), tl(100, 100, "09Г2С C.38 P.2 10 2528 12020", 500)]
        r = self.P.parse(L, make_rows(L))
        self.assertEqual((r.melt.value, r.sheet_final.value), ("Z32167", "26"))

    def test_severstal_photo_stacked_numbers(self):
        L = [tl(100, 50, "ПАО Северсталь"), tl(100, 90, "14/3-2137"), tl(100, 130, "К56"), tl(100, 170, "327583"),
             tl(100, 210, "4522", 50), tl(100, 250, "25", 30), tl(100, 290, "12.00*2206*12020 MM")]
        r = self.P.parse(L, make_rows(L))
        self.assertEqual((r.type, r.melt.value, r.sheet_final.value), ("severstal", "327583", "4522-25"))


    def test_severstal_same_row_without_dash(self):
        L = [tl(100, 50, "ПАО Северсталь"), tl(100, 90, "14/3-2137"), tl(100, 130, "К56"), tl(100, 170, "327583"),
             tl(100, 210, "4522", 50), tl(170, 212, "25", 30)]
        r = self.P.parse(L, make_rows(L))
        self.assertEqual((r.melt.value, r.sheet_final.value), ("327583", "4522-25"))


class Orientation(unittest.TestCase):
    def test_angle_of_rotated_dotted_text(self):
        import cv2
        from marking_ocr.orientation import estimate_text_angle
        rng = np.random.RandomState(0)
        for true in (-35, 25, 65):
            img = rng.randint(70, 110, (720, 1280, 3), dtype=np.uint8)
            big = np.zeros((300, 800, 3), np.uint8)
            for k, t in enumerate(["2023-B105965 100", "19140-1001", "12.00*3754*12040"]):
                cv2.putText(big, t, (20, 70 + 80 * k), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
            yy, xx = np.mgrid[0:300, 0:800]
            big[~(((xx % 4) < 2) & ((yy % 4) < 2))] = 0                  # точечный шрифт
            M = cv2.getRotationMatrix2D((400, 150), -true, 1.0)
            rot = cv2.warpAffine(big, M, (800, 300))
            img[200:500, 300:1100] = np.maximum(img[200:500, 300:1100], rot)
            a, conf = estimate_text_angle(img, CFG["deskew"])
            self.assertIsNotNone(a)
            self.assertLess(abs(((a - true) + 90) % 180 - 90), 8, (true, a))

    @staticmethod
    def _two_block_image():
        import cv2
        rng = np.random.RandomState(1)
        img = rng.randint(70, 110, (720, 1280, 3), dtype=np.uint8)

        def block(lines, ang, x, y, scale=2.0):
            big = np.zeros((300, 800, 3), np.uint8)
            for k, t in enumerate(lines):
                cv2.putText(big, t, (20, 70 + 80 * k), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3)
            yy, xx = np.mgrid[0:300, 0:800]
            big[~(((xx % 4) < 2) & ((yy % 4) < 2))] = 0
            rot = cv2.warpAffine(big, cv2.getRotationMatrix2D((400, 150), -ang, 1.0), (800, 300))
            img[y:y + 300, x:x + 800] = np.maximum(img[y:y + 300, x:x + 800], rot)

        block(["2023-B105965 100", "19140-1001", "12.00*3754*12040"], -35, 300, 380)   # основная надпись
        block(["XX 77", "YY 88"], 60, 20, 20, scale=1.4)                              # ложный блок
        return img

    def test_candidates_are_sorted_by_density(self):
        from marking_ocr.orientation import estimate_text_angles
        c = estimate_text_angles(self._two_block_image(), CFG["deskew"])
        self.assertGreaterEqual(len(c), 1)
        self.assertLess(abs(((c[0][0] + 35) + 90) % 180 - 90), 8)

    def test_pipeline_tries_next_angle_when_first_fails(self):
        eng = FakeEngine(["14/3-2137", "К56", "327583", "4522-25"])
        orig, state = eng.read, {"n": 0}

        def read(img):
            state["n"] += 1
            return [] if state["n"] == 1 else orig(img)
        eng.read = read
        res = MarkingReader(CFG, "fake", engine_obj=eng, threshold=0.5).read_array(self._two_block_image())
        self.assertGreaterEqual(state["n"], 2)
        self.assertEqual(res.melt, "327583")

    def test_deskew_roundtrip(self):
        from marking_ocr.preprocess import deskew
        img = synthetic_image(2)
        out, M = deskew(img, 30)
        self.assertEqual(M.shape, (2, 3))
        self.assertGreater(out.shape[1], img.shape[1] * 0.8)


class Splits(unittest.TestCase):
    def test_group_split(self):
        rng = np.random.RandomState(1)
        rows = []
        for g in range(300):
            t = ["severstal", "mmk", "ural"][g % 3 if g % 7 else 0]
            rows += [{"group": f"g{g}", "weak_type": t, "file": f"{g}_{k}"} for k in range(rng.randint(1, 20))]
        df = pd.DataFrame(rows)
        a = group_stratified_split(df, {"train": .7, "val": .15, "test": .15}, 42)
        df["split"] = df["group"].map(a)
        self.assertTrue((df.groupby("group")["split"].nunique() == 1).all())
        share = df["split"].value_counts(normalize=True)
        self.assertAlmostEqual(share["train"], .7, delta=.03)
        self.assertAlmostEqual(share["test"], .15, delta=.03)
        self.assertEqual(a, group_stratified_split(df.drop(columns="split"), {"train": .7, "val": .15, "test": .15}, 42))

    def test_leak_detection(self):
        man = pd.DataFrame({"split": ["train", "test"], "melt_key": ["A", "A"], "group": ["A", "A"],
                            "sheet_key": ["1", "2"]})
        self.assertTrue(check_manifest_leakage(man))

    def test_pipeline_has_no_filename_logic(self):
        self.assertEqual(check_pipeline_does_not_use_filenames(), [])


class Preprocess(unittest.TestCase):
    def test_overlay_masked_and_source_untouched(self):
        img = synthetic_image()
        before = img.copy()
        out, rect = pp.mask_camera_overlay(img, CFG["camera_overlay"])
        self.assertTrue((img == before).all())
        x0, y0, x1, y1 = rect
        self.assertLess(out[y0:y1, x0:x1].max(), 200)       # белый текст надписи убран
        self.assertTrue((out[300:, :] == img[300:, :]).all())  # остальное не тронуто


class PipelineTests(unittest.TestCase):
    def reader(self, texts, conf=0.95, **kw):
        return MarkingReader(CFG, "fake", engine_obj=FakeEngine(texts, conf), threshold=0.85, **kw)

    def test_accepted(self):
        res = self.reader(["14/3-2137", "К56", "327583", "4522-25", "12,00х2206х12020"]).read_array(synthetic_image())
        self.assertEqual(res.status, "accepted")
        self.assertEqual((res.melt, res.sheet, res.sheet_key), ("327583", "4522-25", "452225"))

    def test_low_conf_goes_to_review(self):
        res = self.reader(["14/3-2137", "К56", "327583", "4522-25"], conf=0.5).read_array(synthetic_image())
        self.assertEqual(res.status, "review")
        self.assertIn("low_confidence", res.reasons)

    def test_unreadable(self):
        self.assertEqual(self.reader([]).read_array(synthetic_image()).status, "unreadable")
        self.assertEqual(self.reader(["abc"]).read_array(synthetic_image()).status, "unreadable")

    def test_partial_in_frame_is_never_accepted(self):
        eng = FakeEngine(["14/3-2137", "К56", "327583", "4522-25"])
        eng.read = lambda img: [TextLine(np.array([[0, 300 + 50 * i], [200, 300 + 50 * i], [200, 330 + 50 * i],
                                                  [0, 330 + 50 * i]], np.float32), t, .95)
                                for i, t in enumerate(eng.texts)]
        res = MarkingReader(CFG, "fake", engine_obj=eng, threshold=0.5).read_array(synthetic_image())
        self.assertEqual(res.status, "review")
        self.assertIn("partial_in_frame", res.reasons)

    def test_overlay_overlap_flag_and_overlay_line_dropped(self):
        eng = FakeEngine(["14/3-2137", "К56", "327583", "4522-25"], y0=200)
        cam = TextLine(np.array([[10, 10], [200, 10], [200, 40], [10, 40]], np.float32), "ГД42 22:24:14", .9)
        near = TextLine(np.array([[150, 60], [400, 60], [400, 90], [150, 90]], np.float32), "12,00х2206х12020", .9)
        eng.read = lambda img, f=eng.read: [cam, near] + f(img)
        res = MarkingReader(CFG, "fake", engine_obj=eng, threshold=0.5).read_array(synthetic_image())
        self.assertNotIn("ГД42 22:24:14", [l.text for l in res.lines])
        self.assertIn("overlay_overlap", res.reasons)
        self.assertEqual(res.status, "review")

    def test_result_does_not_depend_on_file_name(self):
        from marking_ocr.utils import imwrite
        d, cleanup = tmpdir()
        try:
            img = synthetic_image(3)
            imwrite(d / "Труба_1_Плавка_999999_Лист_111.jpg", img)
            imwrite(d / "random.jpg", img)
            r = self.reader(["14/3-2137", "К56", "327583", "4522-25"])
            a, b = r.read_file(d / "Труба_1_Плавка_999999_Лист_111.jpg"), r.read_file(d / "random.jpg")
            self.assertEqual((a.melt, a.sheet, a.status, a.record_conf), (b.melt, b.sheet, b.status, b.record_conf))
            self.assertEqual(a.melt, "327583")
        finally:
            cleanup()

    def test_missing_file(self):
        res = self.reader(["x"]).read_file("/no/such/file.jpg")
        self.assertEqual((res.status, res.reasons), ("unreadable", ["read_error"]))

    def test_json_and_csv_records(self):
        res = self.reader(["14/3-2137", "К56", "327583", "4522-25"]).read_array(synthetic_image())
        d, f = res.to_dict(), res.flat()
        for k in ("status", "melt", "sheet", "record_conf", "fields", "lines"):
            self.assertIn(k, d)
        self.assertEqual(f["sheet_key"], "452225")


class Metrics(unittest.TestCase):
    def test_cer_and_confusions(self):
        self.assertAlmostEqual(metrics.cer("12345", "12845"), 0.2)
        self.assertEqual(metrics.cer("", ""), 0.0)
        self.assertEqual(metrics.confusion_pairs(["12345"], ["12845"])[("8", "3")], 1)

    def _frame(self):
        rows = []
        for i in range(60):
            ok = i % 5 != 0
            rows.append({"file": f"f{i}.jpg", "status": "accepted" if i < 40 else "review",
                         "type": "mmk", "melt": "2023-B1120%02d" % i if ok else "2023-B999999",
                         "sheet": "x", "sheet_key": "19080%04d" % i if ok else "1",
                         "record_conf": 1 - i / 100, "rule_ok": "True", "time_s": 1.0,
                         "melt_raw": "2023-В1120%02d" % i, "melt_year": "2023",
                         "true_sheet_key": "19080%04d" % i, "weak_type": "mmk", "true_type": "mmk",
                         "annotated": i < 30, "readable_flag": i < 25})
        return pd.DataFrame(rows)

    def test_evaluate_and_calibrate(self):
        df = self._frame()
        t = metrics.evaluate(df)
        r = t[(t["subset"] == "all") & (t["type"] == "ALL")].iloc[0]
        self.assertAlmostEqual(r["M1_sheet_exact"], 48 / 60)
        self.assertAlmostEqual(r["M3_type_acc"], 1.0)
        self.assertAlmostEqual(r["M5_coverage"], 40 / 60)
        cal = metrics.calibrate_threshold(df, 0.8, min_support=10)
        self.assertGreater(cal["val_accuracy"], 0.79)
        self.assertEqual(metrics.calibrate_threshold(df.assign(sheet_key="0"), 0.8)["n_accepted"], 0)


class E2E(unittest.TestCase):
    def test_inventory_does_not_crash_when_no_name_matches(self):
        from marking_ocr.inventory import run_inventory
        from marking_ocr.utils import imwrite
        d, cleanup = tmpdir()
        try:
            cfg = make_cfg(d)
            imwrite(d / cfg["paths"]["images_dir"] / "IMG_0001.jpg", synthetic_image(1, 320, 180))
            inv = run_inventory(cfg)
            self.assertFalse(inv["parse_ok"].any())
            self.assertTrue((d / cfg["paths"]["work_dir"] / "data_quality_report.md").exists())
        finally:
            cleanup()

    def test_inventory_split_with_cyrillic_names(self):
        from marking_ocr.inventory import run_inventory
        from marking_ocr.splits import make_manifest
        from marking_ocr.utils import imwrite
        d, cleanup = tmpdir()
        try:
            cfg = make_cfg(d)
            img_dir = d / cfg["paths"]["images_dir"]
            k = 0
            for melt in range(40):
                for sheet in range(6):
                    k += 1
                    imwrite(img_dir / f"Труба_{k}_Плавка_{300000 + melt}_Лист_{4500 + melt}{sheet:02d}.jpg",
                            synthetic_image(k, 320, 180))
            imwrite(img_dir / "Труба_dup_Плавка_300000_Лист_450000.jpg", synthetic_image(1, 320, 180))
            (img_dir / "broken.jpg").write_bytes(b"not an image")
            inv = run_inventory(cfg)
            self.assertEqual(len(inv), 242)
            self.assertGreaterEqual(int(inv["is_duplicate"].sum()), 1)
            man = make_manifest(cfg)
            used = man[man["split"].isin(["train", "val", "test"])]
            self.assertEqual(check_manifest_leakage(man), [])
            self.assertEqual(set(used["split"]), {"train", "val", "test"})
            self.assertTrue((man.loc[man["file"] == "broken.jpg", "split"] == "broken").all())
        finally:
            cleanup()


if __name__ == "__main__":
    unittest.main()
