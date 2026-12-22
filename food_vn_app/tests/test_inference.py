import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from food_vn_app import inference
import numpy as np


class InferenceTests(unittest.TestCase):
    def test_download_replaces_corrupt_cache_only_after_checksum_passes(self):
        payload = b"trusted artifact"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            cached = Path(directory) / "model.keras"
            cached.write_bytes(b"incomplete")
            with patch.object(inference, "urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(inference.ModelError, "SHA-256"):
                    inference._checked_artifact("pinned/path/model.keras", expected, cached)
            self.assertEqual(cached.read_bytes(), b"incomplete")
            self.assertEqual(list(Path(directory).iterdir()), [cached])
            with patch.object(inference, "urlopen", return_value=io.BytesIO(payload)) as download:
                self.assertEqual(inference._checked_artifact("pinned/path/model.keras", expected, cached), cached)
                inference._checked_artifact("pinned/path/model.keras", expected, cached)
                download.assert_called_once()
            self.assertEqual(cached.read_bytes(), payload)

    def test_svm_uses_predict_for_main_label_and_ovr_for_stable_ranking(self):
        class Svm:
            def predict(self, vector):
                np.testing.assert_array_equal(vector[0, [0, 32, 1796]], [1, 2, 3])
                return np.array([3])

            def decision_function(self, vector):
                self.predict(vector)
                scores = np.full((1, 30), -1.0)
                scores[0, [0, 2, 3]] = [9, 9, 8]
                return scores

        classes = tuple(f"lớp {i}" for i in range(30))
        inputs = {"hsv": np.ones(32), "hog": np.full(1764, 2), "fft": np.full(16, 3)}
        for model in ("svm", "svm_v2"):
            with self.subTest(model=model), patch.object(inference, "extract_rgb", return_value=inputs):
                result = inference.predict(model, inference.ModelBundle(Svm(), classes), np.zeros((1, 1, 3), np.uint8))
                self.assertEqual(result.class_name, classes[3])
                self.assertEqual(result.top3, ((classes[0], 9), (classes[2], 9), (classes[3], 8)))
                self.assertEqual(result.score_type, "OVR")

    def test_cnn_passes_unscaled_batch_to_checkpoint_and_checks_probabilities(self):
        class Cnn:
            def __call__(self, batch, *, training):
                self.batch = batch
                self.training = training
                return self

            def numpy(self):
                return self.scores

        classes = tuple(f"lớp {i}" for i in range(30))
        model = Cnn()
        model.scores = np.zeros((1, 30))
        bundle = inference.ModelBundle(model, classes)
        rgb = np.full((10, 11, 3), 231, np.uint8)
        for key in ("cnn", "cnn_v2"):
            with self.subTest(model=key):
                model.scores[0, 4] = 1
                result = inference.predict(key, bundle, rgb)
                self.assertEqual(result.top3[0], (classes[4], 1))
                self.assertEqual(result.class_name, classes[4])
                self.assertEqual(result.score_type, "Softmax")
                self.assertEqual(result.scores, dict(zip(classes, model.scores[0], strict=True)))
                self.assertEqual(model.batch.shape, (1, 224, 224, 3))
                self.assertEqual(model.batch.dtype, np.uint8)
                self.assertEqual(int(model.batch[0, 0, 0, 0]), 231)
                self.assertFalse(model.training)
                model.scores[0, 4] = 0.5
                with self.assertRaisesRegex(inference.ModelError, "Softmax"):
                    inference.predict(key, bundle, rgb)

    def test_backend_failure_is_a_user_facing_model_error(self):
        class Cnn:
            def __call__(self, batch, *, training):
                raise RuntimeError("backend failed")

        bundle = inference.ModelBundle(Cnn(), tuple(f"lớp {i}" for i in range(30)))
        with self.assertRaisesRegex(inference.ModelError, "Không thể suy luận"):
            inference.predict("cnn", bundle, np.zeros((4, 4, 3), np.uint8))
