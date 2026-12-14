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
