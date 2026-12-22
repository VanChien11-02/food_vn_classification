"""Checks for the Streamlit entry point and its per-image prediction state."""

import csv
import math
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlparse

from food_vn_app.ui_state import ImageSession


class ImageSessionTests(unittest.TestCase):
    def test_reuses_current_image_and_prediction_until_input_or_model_changes(self):
        decode = Mock(side_effect=lambda data: data.upper())
        predict = Mock(side_effect=lambda model, image: (model, image))
        session = ImageSession()

        session.set_image(b"first", decode)
        self.assertEqual(session.predict("cnn", predict), ("cnn", b"FIRST"))
        self.assertEqual(session.predict("cnn", predict), ("cnn", b"FIRST"))
        self.assertEqual(session.predict("svm", predict), ("svm", b"FIRST"))
        session.set_image(b"first", decode)
        session.set_image(b"second", decode)
        self.assertEqual(session.predict("cnn", predict), ("cnn", b"SECOND"))

        self.assertEqual(decode.call_count, 2)
        self.assertEqual(predict.call_count, 3)

    def test_invalid_replacement_clears_previous_prediction(self):
        session = ImageSession()
        session.set_image(b"good", lambda data: data)
        session.predict("cnn", lambda model, image: "Banh xeo")
        with self.assertRaises(ValueError):
            session.set_image(b"bad", Mock(side_effect=ValueError("Ảnh hỏng")))
        self.assertIsNone(session.image)
        self.assertIsNone(session.predict("cnn", Mock()))


class AppEntryTests(unittest.TestCase):
    def test_default_tab_is_nutrition_and_no_analyze_button(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], ["Dinh dưỡng", "Xử lý ảnh", "So sánh mô hình"])
        self.assertIn("Thông tin dinh dưỡng", app.info[0].value)
        self.assertEqual(app.selectbox[0].value, "cnn")
        self.assertFalse(app.button)

    def test_upload_and_model_switch_refresh_top1_and_nutrition(self):
        from PIL import Image
        from streamlit.testing.v1 import AppTest

        from food_vn_app.inference import Prediction

        image = BytesIO()
        Image.new("RGB", (32, 32), "orange").save(image, format="PNG")
        load = Mock(return_value=object())
        infer = Mock(side_effect=[
            Prediction("Banh xeo", (("Banh xeo", 0.9), ("Banh can", 0.06), ("Banh beo", 0.04)), "Softmax"),
            Prediction("Bun bo Hue", (("Pho", 27.2), ("Bun bo Hue", 26.1), ("Banh canh", 25.1)), "OVR"),
        ])

        with patch("food_vn_app.inference.load_model", load), patch("food_vn_app.inference.predict", infer):
            app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run()
            app.file_uploader[0].upload("mon.png", image.getvalue(), "image/png").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "306 kcal")

            app.selectbox(key="model").select("svm_v2").run()
            self.assertFalse(app.exception)
            self.assertTrue(any(item.value == "Bún bò Huế" for item in app.subheader))
            self.assertEqual(app.metric[0].value, "478,8 kcal")
            self.assertEqual([call.args[0] for call in infer.call_args_list], ["cnn", "svm_v2"])

            app.file_uploader[0].upload("loi.png", b"not an image", "image/png").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.error), 1)
            self.assertFalse(app.metric)
            self.assertEqual(infer.call_count, 2)

    def test_task4b_compares_same_class_and_resets_for_new_image(self):
        from PIL import Image
        from streamlit.testing.v1 import AppTest
        from food_vn_app.inference import Prediction

        def png(color):
            data = BytesIO()
            Image.new("RGB", (30, 40), color).save(data, "PNG")
            return data.getvalue()

        def result(scores):
            ranking = tuple(scores.items())[:3]
            return Prediction(ranking[0][0], ranking, "Softmax", scores)

        main = result({"Banh xeo": .8, "Pho": .1, "Banh can": .1})
        rgb = result({"Pho": .6, "Com tam": .3, "Banh mi": .1})
        filtered = result({"Com tam": .5, "Banh mi": .3, "Banh xeo": .15, "Pho": .05})
        infer = Mock(side_effect=[main, rgb, filtered, filtered, main, rgb, filtered])
        with patch("food_vn_app.inference.load_model", return_value=object()), patch("food_vn_app.inference.predict", infer):
            app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run()
            app.file_uploader[0].upload("a.png", png("red"), "image/png").run()
            self.assertEqual(infer.call_count, 1)
            app.selectbox(key="task4b_method").select("gamma").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("60,00% → 5,00%" in m.value for m in app.markdown))
            self.assertTrue(any("73,51% → 73,27%" in m.value for m in app.markdown))
            app.selectbox[-1].select("Com tam").run()
            self.assertTrue(any("Sai → Đúng" in m.value for m in app.caption))
            self.assertTrue(any("30,00% → 50,00%" in m.value for m in app.markdown))
            app.selectbox(key="task4b_method").select("median").run()
            app.selectbox(key="task4b_method").select("gamma").run()
            self.assertEqual([c.args[0] for c in infer.call_args_list], ["cnn", "cnn_v2", "cnn_v2", "cnn_v2"])
            self.assertEqual(app.metric[0].value, "306 kcal")
            app.file_uploader[0].upload("b.png", png("green"), "image/png").run()
            self.assertFalse(app.exception)
            self.assertIsNone(app.selectbox[-1].value)
            self.assertEqual(infer.call_count, 7)

    def test_nutrition_has_one_complete_source_record_per_class(self):
        from food_vn_app.app import APP_DIR, DISH_NAMES

        with (APP_DIR / "data" / "nutrition.csv").open(encoding="utf-8", newline="") as file:
            records = list(csv.DictReader(file))
        self.assertCountEqual([row["class_name"] for row in records], DISH_NAMES.keys())
        for row in records:
            with self.subTest(dish=row["class_name"]):
                self.assertTrue(row["source_dish"] and row["serving"])
                url = urlparse(row["source_url"])
                self.assertEqual(url.scheme, "https")
                self.assertTrue(url.netloc)
                for key in ("kcal", "protein_g", "fat_g", "carbs_g"):
                    value = float(row[key])
                    self.assertTrue(math.isfinite(value) and value >= 0)

    def test_processing_stages_and_model_specs_match_registries(self):
        from food_vn_app.app import MODEL_NAMES, MODEL_SPECS, PROCESSING_STAGES, VIEW_LABELS

        stage_keys = [key for _, _, _, keys in PROCESSING_STAGES for key in keys]
        self.assertEqual(len(stage_keys), len(set(stage_keys)))
        self.assertCountEqual(stage_keys, VIEW_LABELS.keys())
        self.assertEqual(set(MODEL_SPECS.keys()), set(MODEL_NAMES.keys()))

    def test_ui_helpers_handle_macro_and_ovr_edge_cases(self):
        from food_vn_app.app import macro_energy_breakdown, top3_bar_widths

        breakdown = macro_energy_breakdown(20.0, 10.0, 50.0)
        self.assertIsNotNone(breakdown)
        self.assertAlmostEqual(sum(breakdown), 100.0, places=5)
        self.assertIsNone(macro_energy_breakdown(0.0, 0.0, 0.0))

        self.assertEqual(top3_bar_widths([("Pho", 1.2), ("Com tam", -0.1)], "Softmax"), [100.0, 0.0])
        ovr_widths = top3_bar_widths([("Pho", -1.5), ("Com tam", -2.5), ("Banh mi", -3.5)], "OVR")
        self.assertEqual(ovr_widths, [100.0, 65.0, 30.0])
        self.assertEqual(top3_bar_widths([("Pho", 5.0), ("Com tam", 5.0)], "OVR"), [100.0, 100.0])

    def test_altair_charts_serialize_cleanly(self):
        import numpy as np

        from food_vn_app.app import comparison_chart, histogram_chart

        hist_spec = histogram_chart(np.arange(256)).to_dict()
        self.assertIn("encoding", hist_spec)
        comp_spec = comparison_chart().to_dict()
        self.assertIn("layer", comp_spec)
        self.assertEqual(len(comp_spec["layer"]), 2)
