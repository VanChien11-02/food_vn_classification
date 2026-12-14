"""Streamlit entry point for Vietnamese food recognition."""

import csv
import logging
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
# Streamlit runs app.py as a script, even when launched inside food_vn_app.
if not __package__ and str(APP_DIR.parent) not in sys.path:
    sys.path.insert(0, str(APP_DIR.parent))

from food_vn_app import image_tools, inference
from food_vn_app.ui_state import ImageSession


MODEL_NAMES = {
    "cnn": "MobileNetV2 V1",
    "cnn_v2": "MobileNetV2 V2 (Fine-tune 15)",
    "svm": "SVM A5 V1",
    "svm_v2": "SVM A5 V2",
}
DISH_NAMES = dict(zip(
    (
        "Banh beo", "Banh bot loc", "Banh can", "Banh canh", "Banh chung", "Banh cuon",
        "Banh duc", "Banh gio", "Banh khot", "Banh mi", "Banh pia", "Banh tet",
        "Banh trang nuong", "Banh xeo", "Bun bo Hue", "Bun dau mam tom", "Bun mam",
        "Bun rieu", "Bun thit nuong", "Ca kho to", "Canh chua", "Cao lau", "Chao long",
        "Com tam", "Goi cuon", "Hu tieu", "Mi quang", "Nem chua", "Pho", "Xoi xeo",
    ),
    (
        "Bánh bèo", "Bánh bột lọc", "Bánh căn", "Bánh canh", "Bánh chưng", "Bánh cuốn",
        "Bánh đúc", "Bánh giò", "Bánh khọt", "Bánh mì", "Bánh pía", "Bánh tét",
        "Bánh tráng nướng", "Bánh xèo", "Bún bò Huế", "Bún đậu mắm tôm", "Bún mắm",
        "Bún riêu", "Bún thịt nướng", "Cá kho tộ", "Canh chua", "Cao lầu", "Cháo lòng",
        "Cơm tấm", "Gỏi cuốn", "Hủ tiếu", "Mì Quảng", "Nem chua", "Phở", "Xôi xéo",
    ),
    strict=True,
))
VIEW_LABELS = {
    "resize": "Resize 224 × 224", "gray": "Grayscale", "hue": "H · Sắc độ",
    "saturation": "S · Độ bão hòa", "value": "V · Độ sáng",
    "histogram": "Histogram mức xám", "clahe": "CLAHE trên kênh V", "gaussian": "Gaussian",
    "sobel": "Sobel", "canny": "Canny", "fft": "FFT magnitude (log)", "hog": "HOG",
}
LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def model_bundle(model):
    return inference.load_model(model)


def predict(model, rgb):
    bundle = model_bundle(model)
    start = perf_counter()
    result = inference.predict(model, bundle, rgb)
    return result, perf_counter() - start


def dish_name(class_name):
    return DISH_NAMES.get(class_name, class_name)


def format_number(value, decimals):
    return f"{value:.{decimals}f}".replace(".", ",")


def show_result(prediction, elapsed):
    st.caption("Dự đoán chính · Top 1")
    st.subheader(dish_name(prediction.class_name))
    st.caption(f"Suy luận và tiền xử lý ảnh · {format_number(elapsed * 1000, 0)} ms")
    st.markdown(f"**Top 3 · Điểm {prediction.score_type}**")
    for label, value in prediction.top3:
        if prediction.score_type == "Softmax":
            score = f"{format_number(value * 100, 1)}%"
            st.progress(min(1.0, max(0.0, value)), text=f"{dish_name(label)} · {score}")
        else:
            item, score = st.columns([4, 1])
            item.text(dish_name(label))
            score.text(format_number(value, 2))
    if prediction.score_type == "OVR":
        st.caption("Dự đoán chính dùng predict(). Top 3 xếp theo điểm OVR, không phải xác suất.")
    else:
        st.caption("Điểm Softmax chưa hiệu chỉnh.")


def show_nutrition(prediction):
    if prediction is None:
        st.info("Thông tin dinh dưỡng sẽ hiện khi có dự đoán Top 1.")
        return
    st.subheader(dish_name(prediction.class_name))
    catalog = APP_DIR / "data" / "nutrition.csv"
    record = None
    if catalog.is_file():
        with catalog.open(encoding="utf-8-sig", newline="") as file:
            record = next((row for row in csv.DictReader(file) if row["class_name"] == prediction.class_name), None)
    if record is None:
        st.info("Chưa có dữ liệu dinh dưỡng và khẩu phần có nguồn cho món này.")
        return
    st.caption(f"{record['source_dish']} · Khẩu phần tham khảo: {record['serving']}")
    for column, label, key, unit in zip(
        st.columns(4),
        ("Năng lượng", "Chất đạm", "Chất béo", "Bột đường"),
        ("kcal", "protein_g", "fat_g", "carbs_g"),
        ("kcal", "g", "g", "g"),
        strict=True,
    ):
        amount = f"{float(record[key]):g}".replace(".", ",")
        column.metric(label, f"{amount} {unit}")
    st.caption("Số liệu theo khẩu phần của nguồn. Khẩu phần và thành phần trong ảnh có thể khác.")
    st.link_button("Mở nguồn dinh dưỡng", record["source_url"])


def show_processing(session):
    if session.image is None:
        st.info("Tải hoặc chụp ảnh để xem các phép xử lý.")
        return
    if session.views is None:
        session.views = image_tools.processing_views(session.image)
    views = list(VIEW_LABELS.items())
    for start in range(0, len(views), 4):
        for column, (key, label) in zip(st.columns(4), views[start:start + 4], strict=True):
            with column:
                st.caption(label)
                if key == "histogram":
                    st.bar_chart(
                        {"Mức xám": list(range(256)), "Số pixel": session.views[key]},
                        x="Mức xám", y="Số pixel", height=176,
                    )
                else:
                    st.image(session.views[key], width="stretch")
    st.caption("Ảnh trung gian dùng để minh họa từng phép biến đổi.")


def show_comparison():
    st.caption("Kết quả V1 (Task 7) và V2 (Task 4) trên cùng 5.006 ảnh Test.")
    st.table([
        {"Mô hình": MODEL_NAMES["cnn"], "Accuracy": "72,81%", "Macro-F1": "73,20%", "Top 3": "89,29%"},
        {"Mô hình": MODEL_NAMES["cnn_v2"], "Accuracy": "73,09%", "Macro-F1": "73,62%", "Top 3": "89,81%"},
        {"Mô hình": MODEL_NAMES["svm"], "Accuracy": "32,26%", "Macro-F1": "31,05%", "Top 3": "53,12%"},
        {"Mô hình": MODEL_NAMES["svm_v2"], "Accuracy": "32,32%", "Macro-F1": "31,28%", "Top 3": "53,52%"},
    ])


def main():
    st.set_page_config(page_title="Nhận dạng món Việt", page_icon="🍜", layout="wide")
    st.html(APP_DIR / "style.css")
    st.title("Nhận dạng món Việt")
    if "image_session" not in st.session_state:
        st.session_state.image_session = ImageSession()
    session = st.session_state.image_session

    settings, output = st.columns([1, 3], gap="medium")
    with settings, st.container(border=True, key="input-settings"):
        model = st.selectbox("Mô hình", tuple(MODEL_NAMES), format_func=MODEL_NAMES.__getitem__, key="model")
        source = st.radio("Nguồn ảnh", ("Tải ảnh", "Camera"), horizontal=True, key="source")
        if source == "Camera":
            upload = st.camera_input("Chụp ảnh món ăn", key="camera")
        else:
            upload = st.file_uploader("Ảnh món ăn", type=["jpg", "jpeg", "png"], max_upload_size=10, key="upload")
    prediction = None
    with output:
        try:
            session.set_image(upload.getvalue() if upload is not None else None, image_tools.read_rgb_image)
        except ValueError as error:
            st.error(str(error))

        if session.image is None:
            with st.container(border=True, key="empty-preview", vertical_alignment="center"):
                st.subheader("Thêm ảnh món ăn")
                st.caption("Tải ảnh JPG/PNG hoặc chuyển sang Camera để chụp. Ảnh hợp lệ được phân tích tự động.")
        else:
            with st.container(key="input-photo"):
                st.image(session.image, caption=upload.name, width="stretch")
            with st.container(border=True, key="main-prediction"):
                try:
                    spinner = (
                        st.spinner(f"Đang chạy {MODEL_NAMES[model]}…")
                        if model not in session.predictions else nullcontext()
                    )
                    with spinner:
                        prediction, elapsed = session.predict(model, predict)
                    show_result(prediction, elapsed)
                except inference.ModelError as error:
                    LOGGER.warning("Inference failed for %s", model, exc_info=True)
                    st.error(str(error))
                    st.button("Thử lại", key="retry")

    nutrition, processing, comparison = st.tabs(
        ["Dinh dưỡng", "Xử lý ảnh", "So sánh mô hình"], key="details", on_change="rerun",
    )
    if nutrition.open:
        with nutrition:
            show_nutrition(prediction)
    if processing.open:
        with processing:
            show_processing(session)
    if comparison.open:
        with comparison:
            show_comparison()
    st.caption("Ứng dụng nhận dạng trong phạm vi 30 món Việt.")


if __name__ == "__main__":
    main()
