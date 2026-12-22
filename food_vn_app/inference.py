"""Inference from the locked V1 and V2 checkpoints used for evaluation."""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.request import Request, urlopen

import numpy as np

from food_vn_app.pipeline import extract_rgb, resize_rgb


REPO = "https://huggingface.co/vchiendev/food_vn_classification/resolve"
V2_REPO = "https://huggingface.co/vchiendev/food_vn_classification_models_v2/resolve"
CACHE_DIR = Path(__file__).resolve().parent / ".model-cache"
CACHE_KEY = "dd1a08753f303050e45f"
CLASS_MAPPING = "7d762ce7d84d29075ff9130939fafb1972755163e7c4558abf222433277a54e4"
CLASS_COUNT = 30
FEATURE_COUNT = 1812
CNN_SIZE = 224
FEATURE_GROUPS = ("hsv", "hog", "fft")

@dataclass(frozen=True)
class ModelRelease:
    family: str
    repo: str
    revision: str
    folder: str
    checkpoint: str
    checkpoint_sha256: str
    config_sha256: str


# Checkpoint and config digests come from the locked releases' checksum files.
ARTIFACTS = {
    "cnn": ModelRelease(
        "cnn", REPO,
        "b341c0cfdc9dc233775605eba4581e42a90ab437",
        f"task6_outputs/{CACHE_KEY}/shuffle_ablation_v1/cadd6a035f32",
        "fine_tuned_best.keras",
        "7ec6a8ce8f541f4163d11cffe6fc3844fbbeafab5f2af212d94244a6cdffaa5b",
        "73a6d18187a85b19c14786a3b491d4b9d68cfa02da3d1da66aba09fe1c3d4094",
    ),
    "svm": ModelRelease(
        "svm", REPO,
        "331c6539a1c1cf84b4cb19594657cf7cd117fefe",
        f"task4_outputs/{CACHE_KEY}/models_v1/79b8f1ee0bf07b018212/067dd9af6c64286fa42e",
        "svm_pipeline.joblib",
        "d69ec0e54dc69ecb052adb62a0235e78614a6c4f4d0dfc19a77dcb18a1ea2203",
        "fb4072620171e90b66df2e8a0e8d98662ef443a540365714cdcb9979b1aa4097",
    ),
    "cnn_v2": ModelRelease(
        "cnn", V2_REPO,
        "45f471956721e0e171cb4e51a4b483fc53d78399",
        "task3_outputs/v2_final/cnn_extended/291273c0834b",
        "fine_tuned_15_best.keras",
        "f1a03d7a59f74f50a321082df3ea37b22b351b3a3780f9cca147e51bae987e0f",
        "297b656363e681f3f2932a1c617f18b1bd3984002b96b685b58f98dea7566ebc",
    ),
    "svm_v2": ModelRelease(
        "svm", V2_REPO,
        "a487d7a43c139dab2a840befe57dd0c64ae91517",
        "task3_outputs/v2_final/svm/776df2882cd8",
        "svm_pipeline.joblib",
        "fc56240b028e7bc1c2f881820441251b4968b49695cd79c3d89f7117bfda4136",
        "4f829279452dac83f1d31f42888167c788a81b18feecd2d4b12a51b10eca22db",
    ),
}


class ModelError(RuntimeError):
    """A model cannot be loaded or returned an invalid result."""


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class Prediction:
    class_name: str
    top3: tuple[tuple[str, float], ...]
    score_type: str
    # Keep the same class comparable even when it drops out of the Top 3.
    scores: dict[str, float] = field(default_factory=dict)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _checked_artifact(remote_path: str, expected: str, cached: Path, *, repo: str = REPO) -> Path:
    temp_path = None
    try:
        if cached.is_file() and _sha256(cached) == expected:
            return cached

        cached.parent.mkdir(parents=True, exist_ok=True)
        request = Request(f"{repo}/{remote_path}", headers={"User-Agent": "FoodVnStreamlit/1.0"})
        with NamedTemporaryFile(dir=cached.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            with urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, temp, length=1024 * 1024)

        if _sha256(temp_path) != expected:
            raise ModelError(f"SHA-256 của {cached.name} không khớp với bản phát hành đã chốt.")
        temp_path.replace(cached)
        return cached
    except OSError as error:
        raise ModelError(f"Không thể tải hoặc đọc {cached.name}. Kiểm tra kết nối Hugging Face và quyền ghi thư mục cache, rồi thử lại.") from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(model: str) -> ModelBundle:
    if model not in ARTIFACTS:
        raise ModelError("Mô hình không được hỗ trợ.")

    release = ARTIFACTS[model]

    def artifact(filename: str, digest: str) -> Path:
        return _checked_artifact(
            f"{release.revision}/{release.folder}/{filename}", digest,
            CACHE_DIR / release.revision / filename, repo=release.repo,
        )

    config = _read_json(artifact("model_config.json", release.config_sha256))
    mapping = _read_json(artifact("class_mapping.json", CLASS_MAPPING))
    if sorted(mapping.values()) != list(range(CLASS_COUNT)):
        raise ModelError("Danh sách nhãn mô hình không khớp với 30 lớp đã chốt.")
    class_names = tuple(sorted(mapping, key=mapping.__getitem__))

    if release.family == "cnn":
        try:
            from tensorflow import keras

            checkpoint = keras.models.load_model(
                artifact(release.checkpoint, release.checkpoint_sha256), compile=False, safe_mode=True,
            )
            checkpoint.get_layer("mobilenet_scale")
        except ModelError:
            raise
        except Exception as error:
            raise ModelError("Không thể nạp MobileNetV2. Kiểm tra phiên bản TensorFlow trong requirements.txt.") from error
        input_shape = tuple(config.get("input_shape", (config.get("size"), config.get("size"), 3)))
        if (
            input_shape != (CNN_SIZE, CNN_SIZE, 3)
            or tuple(checkpoint.input_shape[1:]) != input_shape
            or checkpoint.output_shape[-1] != CLASS_COUNT
        ):
            raise ModelError("Kích thước đầu vào hoặc đầu ra của MobileNetV2 không hợp lệ.")
    else:
        try:
            import joblib
            import sklearn
        except (ImportError, OSError) as error:
            raise ModelError("Không thể nạp thư viện SVM. Cài các gói trong requirements.txt.") from error
        sklearn_version = config.get("sklearn") or config["versions"]["sklearn"]
        if sklearn.__version__ != sklearn_version:
            raise ModelError(f"SVM cần scikit-learn {sklearn_version}. Phiên bản đã cài là {sklearn.__version__}.")
        try:
            checkpoint = joblib.load(artifact(release.checkpoint, release.checkpoint_sha256))
        except ModelError:
            raise
        except Exception as error:
            raise ModelError("Không thể đọc checkpoint SVM. Kiểm tra các phiên bản trong requirements.txt.") from error
        if (
            tuple(config.get("feature_order", config.get("groups", ()))) != FEATURE_GROUPS
            or checkpoint.n_features_in_ != FEATURE_COUNT
            or not np.array_equal(checkpoint.classes_, np.arange(CLASS_COUNT))
            or checkpoint.steps[-1][1].decision_function_shape != "ovr"
        ):
            raise ModelError("Checkpoint SVM không khớp với pipeline đặc trưng và thứ tự nhãn đã chốt.")

    return ModelBundle(checkpoint, class_names)


def predict(model: str, bundle: ModelBundle, rgb: np.ndarray) -> Prediction:
    if model not in ARTIFACTS:
        raise ModelError("Mô hình không được hỗ trợ.")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
        raise ModelError("Mô hình cần ảnh RGB uint8 hợp lệ.")

    is_cnn = ARTIFACTS[model].family == "cnn"
    try:
        if is_cnn:
            batch = resize_rgb(rgb, CNN_SIZE)[None, ...]
            scores = bundle.model(batch, training=False).numpy()
            predicted_id = None
            score_type = "Softmax"
        else:
            features = extract_rgb(rgb)
            vector = np.concatenate([features[group] for group in FEATURE_GROUPS])[None, :]
            if vector.shape != (1, FEATURE_COUNT) or not np.isfinite(vector).all():
                raise ModelError("Vector đặc trưng SVM không hợp lệ.")
            predicted_id = int(bundle.model.predict(vector)[0])
            scores = bundle.model.decision_function(vector)
            score_type = "OVR"
    except ModelError:
        raise
    except Exception as error:
        raise ModelError("Không thể suy luận với mô hình đang chọn. Hãy thử lại hoặc chọn ảnh khác.") from error

    if scores.shape != (1, CLASS_COUNT) or not np.isfinite(scores).all():
        raise ModelError("Mô hình trả điểm không hợp lệ.")
    scores = scores[0]
    if is_cnn:
        if np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, rtol=0, atol=1e-4):
            raise ModelError("MobileNetV2 trả tổng điểm Softmax không hợp lệ.")
        predicted_id = int(scores.argmax())
    if predicted_id is None or not 0 <= predicted_id < CLASS_COUNT:
        raise ModelError("Mô hình trả nhãn không hợp lệ.")

    ranking = np.argsort(-scores, kind="stable")[:3]
    return Prediction(
        class_name=bundle.class_names[predicted_id],
        top3=tuple((bundle.class_names[index], float(scores[index])) for index in ranking),
        score_type=score_type,
        scores=dict(zip(bundle.class_names, scores.tolist(), strict=True)),
    )
