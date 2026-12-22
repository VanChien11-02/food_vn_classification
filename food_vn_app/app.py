"""Streamlit entry point for Vietnamese food recognition."""

import csv
import html
import logging
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import altair as alt
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
# Streamlit runs app.py as a script, even when launched inside food_vn_app.
if not __package__ and str(APP_DIR.parent) not in sys.path:
    sys.path.insert(0, str(APP_DIR.parent))

from food_vn_app import image_tools, inference
from food_vn_app.pipeline import resize_rgb
from food_vn_app.ui_state import ImageSession


MODEL_NAMES = {
    "cnn": "MobileNetV2 V1",
    "cnn_v2": "MobileNetV2 V2 (Fine-tune 15)",
    "svm": "SVM A5 V1",
    "svm_v2": "SVM A5 V2",
}
MODEL_SPECS = {
    "cnn": {
        "family": "CNN · Deep Learning",
        "is_svm": False,
        "score_label": "Softmax",
        "accuracy": 72.81,
        "macro_f1": 73.20,
        "top3": 89.29,
        "delta_acc": None,
        "summary": "Lựa chọn mặc định theo Validation · mạng trích xuất đặc trưng sâu.",
    },
    "cnn_v2": {
        "family": "CNN · Fine-tune 15",
        "is_svm": False,
        "score_label": "Softmax",
        "accuracy": 73.09,
        "macro_f1": 73.62,
        "top3": 89.81,
        "delta_acc": 0.28,
        "summary": "Tinh chỉnh tối đa 15 epoch với bộ dữ liệu V2 · dẫn đầu trên 5.006 ảnh Test.",
    },
    "svm": {
        "family": "SVM A5 · Đặc trưng thủ công",
        "is_svm": True,
        "score_label": "OVR",
        "accuracy": 32.26,
        "macro_f1": 31.05,
        "top3": 53.12,
        "delta_acc": None,
        "summary": "Phân lớp tuyến tính trên đặc trưng xử lý ảnh cổ điển (V1 · Task 7).",
    },
    "svm_v2": {
        "family": "SVM A5 · Đặc trưng thủ công",
        "is_svm": True,
        "score_label": "OVR",
        "accuracy": 32.32,
        "macro_f1": 31.28,
        "top3": 53.52,
        "delta_acc": 0.06,
        "summary": "SVM A5 huấn luyện lại với bộ dữ liệu V2 · cải thiện nhẹ Macro-F1 và Top 3.",
    },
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
SAMPLE_DISH_CHIPS = (
    "Phở", "Bún bò Huế", "Bánh mì", "Cơm tấm", "Bánh xèo", "Mì Quảng", "Cao lầu", "Gỏi cuốn",
)
VIEW_LABELS = {
    "resize": "Resize 224 × 224", "gray": "Grayscale", "hue": "H · Sắc độ",
    "saturation": "S · Độ bão hòa", "value": "V · Độ sáng",
    "histogram": "Histogram mức xám", "clahe": "CLAHE trên kênh V", "gaussian": "Gaussian",
    "sobel": "Sobel", "canny": "Canny", "fft": "FFT magnitude (log)", "hog": "HOG",
}
PROCESSING_STAGES = (
    (
        "01",
        "Chuẩn hóa & Không gian màu HSV",
        "Đưa ảnh về 224 × 224 và tách kênh màu giúp phân biệt sắc độ món ăn độc lập với ánh sáng.",
        ("resize", "gray", "hue", "saturation", "value"),
    ),
    (
        "02",
        "Phân bố cường độ & Tăng cường ảnh",
        "Phân tích mức xám, cân bằng tương phản cục bộ (CLAHE) và khử nhiễu Gaussian.",
        ("histogram", "clahe", "gaussian"),
    ),
    (
        "03",
        "Phát hiện biên & Gradient",
        "Làm nổi bật cấu trúc viền bát, nguyên liệu và kết cấu bề mặt bằng Sobel và Canny.",
        ("sobel", "canny"),
    ),
    (
        "04",
        "Miền tần số & Đặc trưng hình dạng",
        "Quan sát phổ tần số không gian (FFT) và hướng gradient cục bộ (HOG) cho bộ phân lớp.",
        ("fft", "hog"),
    ),
)
LOGGER = logging.getLogger(__name__)

# Task 4B, run 3c4db37aff9e, sections 4–6. Counts are for CNN V2 only.
FILTERS = {
    "clahe": "P1 · CLAHE — Tăng tương phản",
    "canny": "P2 · Canny — Tách biên",
    "gamma": "P3 · Gamma 0,8 — Tăng sáng",
    "unsharp": "P4 · Unsharp — Làm sắc nét",
    "median": "P5 · Median 3 × 3 — Lọc nhiễu",
}
VALIDATION = {
    # Incorrect → correct, correct → incorrect, reported class examples.
    "clahe": (116, 206, "Recall của bún thịt nướng tăng 16,00 điểm phần trăm, bánh pía giảm 31,82."),
    "canny": (18, 1790, "Recall của bánh chưng đạt 92%, nhưng nhiều lớp có Recall bằng 0%."),
    "gamma": (58, 64, "Recall của bánh khọt tăng 7,23 điểm phần trăm, bún mắm giảm 10,39."),
    "unsharp": (102, 192, "Recall của bún thịt nướng tăng 6,67 điểm phần trăm, canh chua giảm 24,10."),
    "median": (86, 301, "Recall của bánh đúc tăng 13,85 điểm phần trăm, bún thịt nướng giảm 34,67."),
}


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


def macro_energy_breakdown(protein_g, fat_g, carbs_g):
    """Return caloric share percentages (protein, fat, carbs) for the visual bar."""
    protein_kcal = max(0.0, protein_g) * 4.0
    fat_kcal = max(0.0, fat_g) * 9.0
    carbs_kcal = max(0.0, carbs_g) * 4.0
    total = protein_kcal + fat_kcal + carbs_kcal
    if total <= 0:
        return None
    protein_pct = protein_kcal / total * 100.0
    fat_pct = fat_kcal / total * 100.0
    carbs_pct = max(0.0, 100.0 - protein_pct - fat_pct)
    return protein_pct, fat_pct, carbs_pct


def top3_bar_widths(top3, score_type):
    """Compute 0-100 bar widths for both Softmax probabilities and arbitrary OVR margins."""
    if score_type == "Softmax":
        return [min(100.0, max(0.0, float(value) * 100.0)) for _, value in top3]
    values = [float(value) for _, value in top3]
    if not values:
        return []
    low, high = min(values), max(values)
    if high <= low:
        return [100.0 for _ in values]
    return [30.0 + 70.0 * (value - low) / (high - low) for value in values]


def render_hero():
    st.html(
        """
        <section class="vn-hero">
            <div class="vn-hero-main">
                <div class="vn-eyebrow">Đồ án Xử lý ảnh số · 30VNFoods</div>
                <h1 class="vn-hero-title">Nhận dạng món ăn Việt Nam</h1>
                <p class="vn-hero-subtitle">
                    Trình diễn suy luận MobileNetV2 &amp; SVM A5, tra cứu dinh dưỡng có nguồn và minh họa 12 bước xử lý ảnh số.
                </p>
            </div>
            <div class="vn-hero-badges">
                <span class="vn-pill vn-pill--accent">30 món Việt</span>
                <span class="vn-pill">4 mô hình V1 / V2</span>
                <span class="vn-pill vn-pill--mono">Test 5.006 ảnh</span>
            </div>
        </section>
        """
    )


def render_model_spec_card(model_key):
    spec = MODEL_SPECS[model_key]
    tag_class = "vn-model-tag vn-model-tag--svm" if spec["is_svm"] else "vn-model-tag"
    acc = format_number(spec["accuracy"], 2)
    top3 = format_number(spec["top3"], 2)
    st.html(
        f"""
        <div class="vn-model-card">
            <div class="vn-model-card-top">
                <span class="{tag_class}">{html.escape(spec["family"])}</span>
                <span class="vn-model-score">Acc {acc}% · Top-3 {top3}%</span>
            </div>
            <p class="vn-model-note">{html.escape(spec["summary"])}</p>
        </div>
        """
    )


def render_empty_stage():
    chips_html = "".join(f'<span class="vn-chip">{html.escape(name)}</span>' for name in SAMPLE_DISH_CHIPS)
    remaining = len(DISH_NAMES) - len(SAMPLE_DISH_CHIPS)
    chips_html += f'<span class="vn-chip vn-chip--more">+{remaining} món khác</span>'
    st.html(
        f"""
        <div class="vn-empty-wrap">
            <div class="vn-empty-icon" aria-hidden="true">🍜</div>
            <h2 class="vn-empty-title">Sẵn sàng nhận dạng món ăn Việt</h2>
            <p class="vn-empty-desc">
                Tải ảnh JPG/PNG hoặc chuyển sang Camera ở bảng điều khiển bên trái.
                Hệ thống sẽ tự động dự đoán, tra cứu dinh dưỡng và trích xuất 12 ảnh xử lý số.
            </p>
            <div class="vn-steps-grid">
                <div class="vn-step-item">
                    <div class="vn-step-num">BƯỚC 01</div>
                    <div class="vn-step-label">Chọn mô hình</div>
                    <div class="vn-step-text">Đổi nhanh giữa MobileNetV2 và SVM A5 (V1/V2) để đối chiếu trực tiếp.</div>
                </div>
                <div class="vn-step-item">
                    <div class="vn-step-num">BƯỚC 02</div>
                    <div class="vn-step-label">Đưa ảnh món ăn vào</div>
                    <div class="vn-step-text">Hỗ trợ tải ảnh trực tiếp (≤ 10 MB) hoặc chụp bằng Camera.</div>
                </div>
                <div class="vn-step-item">
                    <div class="vn-step-num">BƯỚC 03</div>
                    <div class="vn-step-label">Khám phá kết quả</div>
                    <div class="vn-step-text">Xem Top 1/Top 3, dinh dưỡng chi tiết và pipeline 12 bước xử lý ảnh.</div>
                </div>
            </div>
            <div class="vn-dish-chips">{chips_html}</div>
        </div>
        """
    )


def show_result(prediction, elapsed, model_key):
    elapsed_ms = format_number(elapsed * 1000, 0)
    model_label = MODEL_NAMES[model_key]
    is_ovr = prediction.score_type == "OVR"

    st.html(
        f"""
        <div class="vn-pred-top">
            <span class="vn-pill vn-pill--accent">Dự đoán chính · Top 1</span>
            <div class="vn-pred-meta">
                <span class="vn-pill">{html.escape(model_label)}</span>
                <span class="vn-pill vn-pill--mono">{elapsed_ms} ms</span>
            </div>
        </div>
        """
    )
    st.subheader(dish_name(prediction.class_name))

    if is_ovr:
        callout_label = "Nhãn predict() · Xếp hạng theo điểm OVR"
        callout_value = html.escape(prediction.class_name)
        callout_cls = "vn-pred-callout vn-pred-callout--ovr"
    else:
        top1_score = next((val for lbl, val in prediction.top3 if lbl == prediction.class_name), prediction.top3[0][1])
        callout_label = "Độ tin cậy Softmax (Top 1)"
        callout_value = f"{format_number(top1_score * 100, 1)}%"
        callout_cls = "vn-pred-callout"

    st.html(
        f"""
        <div class="{callout_cls}">
            <span class="vn-pred-callout-label">{callout_label}</span>
            <span class="vn-pred-callout-value">{callout_value}</span>
        </div>
        <div class="vn-top3-heading">Xếp hạng Top 3 · Điểm {html.escape(prediction.score_type)}</div>
        """
    )

    show_top3(prediction)
    note = (
        "Dự đoán chính dùng predict(). Top 3 xếp theo điểm OVR, không phải xác suất."
        if is_ovr
        else "Điểm Softmax chưa hiệu chỉnh. Thời gian gồm cả tiền xử lý và suy luận."
    )
    st.html(f'<div class="vn-note-box">{html.escape(note)}</div>')


def show_top3(prediction):
    is_ovr = prediction.score_type == "OVR"
    widths = top3_bar_widths(prediction.top3, prediction.score_type)
    rows_html = []
    for rank, ((label, value), width) in enumerate(zip(prediction.top3, widths, strict=True), start=1):
        is_primary = label == prediction.class_name if is_ovr else rank == 1
        row_cls = "vn-top3-row vn-top3-row--first" if is_primary else "vn-top3-row"
        fill_cls = "vn-bar-fill vn-bar-fill--ovr" if is_ovr else "vn-bar-fill"
        score_text = f"{format_number(value * 100, 1)}%" if not is_ovr else format_number(value, 2)
        rows_html.append(
            f"""
            <div class="{row_cls}">
                <div class="vn-top3-head">
                    <span class="vn-top3-dish">
                        <span class="vn-rank-badge">{rank}</span>
                        <span>{html.escape(dish_name(label))}</span>
                    </span>
                    <span class="vn-top3-score">{score_text}</span>
                </div>
                <div class="vn-bar-track">
                    <div class="{fill_cls}" style="width: {width:.1f}%;"></div>
                </div>
            </div>
            """
        )

    st.html(f'<div class="vn-top3-list">{"".join(rows_html)}</div>')


def score_change(before, after):
    delta = round(after - before, 2)
    sign = "+" if delta > 0 else ""
    return (
        f"{format_number(before, 2)}% → {format_number(after, 2)}% "
        f"({sign}{format_number(delta, 2)} điểm phần trăm)"
    )


def show_experiment(session):
    controls, explanation = st.columns([1, 1.5], vertical_alignment="center")
    method = controls.selectbox(
        "Thử tiền xử lý ảnh", tuple(FILTERS), format_func=FILTERS.__getitem__,
        index=None, placeholder="Chọn phương pháp để so sánh…", key="task4b_method",
    )
    explanation.caption(
        "Task 4B · Cả hai ảnh đều dùng MobileNetV2 V2 (Fine-tune 15). "
        "Kết quả chính và dinh dưỡng vẫn theo ảnh gốc và mô hình bạn chọn ở trên."
    )
    if method is None:
        return

    original = resize_rgb(session.image, inference.CNN_SIZE)
    try:
        with st.spinner("Đang so sánh hai ảnh bằng MobileNetV2 V2…"):
            before, _ = session.predict("cnn_v2", predict)
            if method not in session.experiments:
                filtered = image_tools.task4b_image(original, method)
                after, _ = predict("cnn_v2", filtered)
                session.experiments[method] = filtered, after
            filtered, after = session.experiments[method]
    except inference.ModelError as error:
        LOGGER.warning("Task 4B inference failed", exc_info=True)
        st.error(str(error))
        st.button("Thử so sánh lại", key="retry_task4b")
        return

    for col, title, image, result in zip(
        st.columns(2), ("P0 · RGB — Ảnh gốc", FILTERS[method]),
        (original, filtered), (before, after), strict=True,
    ):
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            photo, ranking = st.columns([1, 1.4], vertical_alignment="center")
            photo.image(image, width="stretch", output_format="PNG")
            with ranking:
                show_top3(result)

    selector, comparison = st.columns([1, 2], vertical_alignment="center")
    truth = selector.selectbox(
        "Món thực tế (tùy chọn)", tuple(DISH_NAMES), format_func=dish_name,
        index=None, placeholder="Chọn để kiểm tra đúng / sai", key=f"truth_{session.image_id}",
    )
    target = truth or before.class_name
    change = score_change(before.scores[target] * 100, after.scores[target] * 100)
    comparison.markdown(f"**Softmax của {dish_name(target)}** · {change}")
    if truth:
        first = "Đúng" if before.class_name == truth else "Sai"
        second = "Đúng" if after.class_name == truth else "Sai"
        comparison.caption(f"Đối chiếu Top 1 với món thực tế · {first} → {second}")
    else:
        comparison.caption("Đang theo dõi món đứng đầu ở ảnh gốc, kể cả khi món đó rời Top 3.")

    fixed, broken, example = VALIDATION[method]
    accuracy = score_change(1837 / 2499 * 100, (1837 + fixed - broken) / 2499 * 100)
    st.markdown(f"**Accuracy trên 2.499 ảnh Validation** · {accuracy}")
    st.caption(
        f"Trong báo cáo Task 4B, {fixed} ảnh chuyển từ sai sang đúng và {broken} ảnh từ đúng sang sai. "
        f"{example} Điểm Softmax tăng trên một ảnh chưa đủ để kết luận Accuracy tăng."
    )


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

    st.html(
        f"""
        <div class="vn-nutrition-head">
            <span class="vn-pill">Món trong nguồn: {html.escape(record["source_dish"])}</span>
            <span class="vn-pill vn-pill--accent">Khẩu phần tham khảo: {html.escape(record["serving"])}</span>
        </div>
        """
    )
    with st.container(key="nutrition-metrics"):
        for column, label, key, unit in zip(
            st.columns(4),
            ("Năng lượng", "Chất đạm", "Chất béo", "Bột đường"),
            ("kcal", "protein_g", "fat_g", "carbs_g"),
            ("kcal", "g", "g", "g"),
            strict=True,
        ):
            amount = f"{float(record[key]):g}".replace(".", ",")
            column.metric(label, f"{amount} {unit}")

    protein_g = float(record["protein_g"])
    fat_g = float(record["fat_g"])
    carbs_g = float(record["carbs_g"])
    breakdown = macro_energy_breakdown(protein_g, fat_g, carbs_g)
    if breakdown is not None:
        p_pct, f_pct, c_pct = breakdown
        st.html(
            f"""
            <div class="vn-macro-card">
                <div class="vn-macro-title">Phân bổ tỷ lệ năng lượng từ nhóm chất đa lượng</div>
                <div class="vn-macro-bar">
                    <div class="vn-macro-seg--protein" style="width: {p_pct:.1f}%;"></div>
                    <div class="vn-macro-seg--fat" style="width: {f_pct:.1f}%;"></div>
                    <div class="vn-macro-seg--carbs" style="width: {c_pct:.1f}%;"></div>
                </div>
                <div class="vn-macro-legend">
                    <span class="vn-macro-legend-item">
                        <span class="vn-dot vn-dot--protein"></span>
                        <span><strong>Chất đạm:</strong> {format_number(p_pct, 1)}% ({f"{protein_g:g}".replace(".", ",")} g)</span>
                    </span>
                    <span class="vn-macro-legend-item">
                        <span class="vn-dot vn-dot--fat"></span>
                        <span><strong>Chất béo:</strong> {format_number(f_pct, 1)}% ({f"{fat_g:g}".replace(".", ",")} g)</span>
                    </span>
                    <span class="vn-macro-legend-item">
                        <span class="vn-dot vn-dot--carbs"></span>
                        <span><strong>Bột đường:</strong> {format_number(c_pct, 1)}% ({f"{carbs_g:g}".replace(".", ",")} g)</span>
                    </span>
                </div>
            </div>
            """
        )

    st.caption("Số liệu theo khẩu phần của nguồn. Khẩu phần và thành phần trong ảnh có thể khác.")
    st.link_button("Mở nguồn dinh dưỡng", record["source_url"])


def histogram_chart(counts):
    data = [{"Mức xám": intensity, "Số pixel": int(count)} for intensity, count in enumerate(counts)]
    return (
        alt.Chart(alt.Data(values=data))
        .mark_area(
            color="#C2410C",
            line={"color": "#9A3412", "strokeWidth": 1.6},
            fillOpacity=0.28,
        )
        .encode(
            x=alt.X("Mức xám:Q", scale=alt.Scale(domain=[0, 255]), title="Mức xám (0–255)"),
            y=alt.Y("Số pixel:Q", title="Số pixel"),
            tooltip=[
                alt.Tooltip("Mức xám:Q", title="Mức xám"),
                alt.Tooltip("Số pixel:Q", title="Số pixel", format=","),
            ],
        )
        .properties(height=320)
        .configure_view(strokeWidth=0, fill="#FFFDF9")
        .configure(background="transparent")
        .configure_axis(
            labelColor="#5F544B",
            titleColor="#1F1915",
            gridColor="#EFE5D8",
            domainColor="#D6C4AE",
            labelFontSize=11,
            titleFontSize=11,
        )
    )


def show_processing(session):
    if session.image is None:
        st.info("Tải hoặc chụp ảnh để xem các phép xử lý.")
        return
    if session.views is None:
        session.views = image_tools.processing_views(session.image)

    st.html(
        """
        <div class="vn-pipeline-banner">
            <div>
                <strong>Pipeline minh họa 12 phép xử lý ảnh số</strong>
                <div class="vn-note-box">
                    Biến đổi trực tiếp từ cùng ảnh đầu vào để quan sát đặc trưng màu sắc, cường độ, biên cạnh và tần số.
                </div>
            </div>
            <span class="vn-pill vn-pill--mono">4 giai đoạn · 12 khung ảnh</span>
        </div>
        """
    )

    for stage_num, stage_title, stage_desc, keys in PROCESSING_STAGES:
        st.html(
            f"""
            <div class="vn-stage-header">
                <span class="vn-stage-num">GIAI ĐOẠN {stage_num}</span>
                <span class="vn-stage-title">{html.escape(stage_title)}</span>
                <span class="vn-stage-desc">{html.escape(stage_desc)}</span>
            </div>
            """
        )
        for column, key in zip(st.columns(len(keys), gap="small"), keys, strict=True):
            with column, st.container(border=True, key=f"proc-frame-{key}"):
                st.html(f'<div class="vn-frame-label">{html.escape(VIEW_LABELS[key])}</div>')
                if key == "histogram":
                    st.altair_chart(histogram_chart(session.views[key]), width="stretch", theme=None)
                else:
                    st.image(session.views[key], width="stretch")

    st.caption("Ảnh trung gian dùng để minh họa từng phép biến đổi trong đồ án Xử lý ảnh số.")


def comparison_chart():
    rows = []
    model_order = [MODEL_NAMES[k] for k in ("cnn", "cnn_v2", "svm", "svm_v2")]
    metric_order = ["Accuracy", "Macro-F1", "Top 3"]
    for key in ("cnn", "cnn_v2", "svm", "svm_v2"):
        spec = MODEL_SPECS[key]
        name = MODEL_NAMES[key]
        for metric_label, metric_key in (("Accuracy", "accuracy"), ("Macro-F1", "macro_f1"), ("Top 3", "top3")):
            val = spec[metric_key]
            rows.append({
                "Mô hình": name,
                "Chỉ số": metric_label,
                "Giá trị": val,
                "Nhãn": f"{format_number(val, 1)}%",
            })

    palette = ["#E69362", "#C2410C", "#78A89A", "#0F766E"]
    base = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X("Chỉ số:N", sort=metric_order, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13, labelFontWeight=700)),
        xOffset=alt.XOffset("Mô hình:N", sort=model_order),
        y=alt.Y("Giá trị:Q", scale=alt.Scale(domain=[0, 100]), title="Tỷ lệ (%)"),
    )
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=34).encode(
        color=alt.Color(
            "Mô hình:N",
            sort=model_order,
            scale=alt.Scale(domain=model_order, range=palette),
            legend=alt.Legend(orient="top", title=None, labelLimit=240, labelFontSize=12),
        ),
        tooltip=[
            alt.Tooltip("Mô hình:N", title="Mô hình"),
            alt.Tooltip("Chỉ số:N", title="Chỉ số"),
            alt.Tooltip("Nhãn:N", title="Kết quả"),
        ],
    )
    labels = base.mark_text(dy=-8, fontSize=11, fontWeight=600, color="#1F1915").encode(
        text=alt.Text("Nhãn:N"),
    )
    return (
        (bars + labels)
        .properties(height=310)
        .configure_view(strokeWidth=0, fill="#FFFDF9")
        .configure(background="transparent")
        .configure_axis(
            labelColor="#5F544B",
            titleColor="#1F1915",
            gridColor="#EFE5D8",
            domainColor="#D6C4AE",
            labelFontSize=12,
            titleFontSize=12,
        )
    )


def show_comparison():
    cnn_v1 = MODEL_SPECS["cnn"]
    cnn_v2 = MODEL_SPECS["cnn_v2"]
    svm_v2 = MODEL_SPECS["svm_v2"]
    acc_delta = cnn_v2["accuracy"] - cnn_v1["accuracy"]
    top3_delta = cnn_v2["top3"] - cnn_v1["top3"]
    cnn_vs_svm = cnn_v2["accuracy"] - svm_v2["accuracy"]

    st.html(
        f"""
        <div class="vn-kpi-grid">
            <div class="vn-kpi-card vn-kpi-card--highlight">
                <div class="vn-kpi-label">Accuracy cao nhất (Test)</div>
                <div class="vn-kpi-value">{format_number(cnn_v2["accuracy"], 2)}%</div>
                <div class="vn-kpi-sub">
                    <span class="vn-delta">+{format_number(acc_delta, 2)}%</span>
                    MobileNetV2 V2 so với V1
                </div>
            </div>
            <div class="vn-kpi-card">
                <div class="vn-kpi-label">Độ chính xác Top 3</div>
                <div class="vn-kpi-value">{format_number(cnn_v2["top3"], 2)}%</div>
                <div class="vn-kpi-sub">
                    <span class="vn-delta">+{format_number(top3_delta, 2)}%</span>
                    MobileNetV2 V2 (Fine-tune 15)
                </div>
            </div>
            <div class="vn-kpi-card">
                <div class="vn-kpi-label">Khoảng cách CNN vs SVM A5</div>
                <div class="vn-kpi-value">+{format_number(cnn_vs_svm, 2)}%</div>
                <div class="vn-kpi-sub">Chênh lệch Accuracy trên cùng 5.006 ảnh Test</div>
            </div>
        </div>
        <div class="vn-chart-card">
            <div class="vn-chart-title">Đối chiếu hiệu năng 4 mô hình trên tập Test (5.006 ảnh)</div>
            <div class="vn-chart-sub">So sánh trực tiếp V1 (Task 7) và V2 (Task 4) trên 3 thước đo Accuracy, Macro-F1 và Top 3.</div>
        </div>
        """
    )
    st.altair_chart(comparison_chart(), width="stretch", theme=None)

    table_rows = []
    for key in ("cnn", "cnn_v2", "svm", "svm_v2"):
        spec = MODEL_SPECS[key]
        is_best = key == "cnn_v2"
        row_cls = ' class="is-best"' if is_best else ""
        badge = '<span class="vn-best-tag">Tốt nhất</span>' if is_best else ""
        delta_cell = (
            f'<span class="vn-delta">+{format_number(spec["delta_acc"], 2)}%</span>'
            if spec["delta_acc"] is not None
            else "Mốc V1"
        )
        table_rows.append(
            f"""
            <tr{row_cls}>
                <td>{html.escape(MODEL_NAMES[key])}{badge}</td>
                <td>{html.escape(spec["family"])}</td>
                <td class="num">{format_number(spec["accuracy"], 2)}%</td>
                <td class="num">{format_number(spec["macro_f1"], 2)}%</td>
                <td class="num">{format_number(spec["top3"], 2)}%</td>
                <td class="num">{delta_cell}</td>
            </tr>
            """
        )

    st.html(
        f"""
        <div class="vn-table-wrap">
            <table class="vn-comp-table">
                <thead>
                    <tr>
                        <th>Mô hình</th>
                        <th>Nhóm phương pháp</th>
                        <th class="num">Accuracy</th>
                        <th class="num">Macro-F1</th>
                        <th class="num">Top 3</th>
                        <th class="num">V2 vs V1 (Acc)</th>
                    </tr>
                </thead>
                <tbody>{''.join(table_rows)}</tbody>
            </table>
        </div>
        """
    )
    st.caption("Kết quả đánh giá V1 (Task 7) và V2 (Task 4) trên cùng tập kiểm thử 5.006 ảnh.")


def main():
    st.set_page_config(page_title="Nhận dạng món Việt", page_icon="🍜", layout="wide")
    st.html(APP_DIR / "style.css")
    render_hero()

    if "image_session" not in st.session_state:
        st.session_state.image_session = ImageSession()
    session = st.session_state.image_session

    settings, output = st.columns([1.05, 2.75], gap="large")
    with settings, st.container(border=True, key="input-settings"):
        st.html('<div class="vn-section-kicker">Bảng điều khiển demo</div>')
        model = st.selectbox("Mô hình suy luận", tuple(MODEL_NAMES), format_func=MODEL_NAMES.__getitem__, key="model")
        render_model_spec_card(model)
        source = st.radio("Nguồn ảnh đầu vào", ("Tải ảnh", "Camera"), horizontal=True, key="source")
        if source == "Camera":
            upload = st.camera_input("Chụp ảnh món ăn", key="camera")
        else:
            upload = st.file_uploader("Tải ảnh món ăn (JPG / PNG)", type=["jpg", "jpeg", "png"], max_upload_size=10, key="upload")

    prediction = None
    with output:
        try:
            session.set_image(upload.getvalue() if upload is not None else None, image_tools.read_rgb_image)
        except ValueError as error:
            st.error(str(error))

        if session.image is None:
            with st.container(border=True, key="empty-preview", vertical_alignment="center"):
                render_empty_stage()
        else:
            photo_col, result_col = st.columns([1.05, 1.15], gap="medium")
            with photo_col, st.container(border=True, key="photo-card"):
                height, width = session.image.shape[:2]
                file_name = getattr(upload, "name", "Ảnh đầu vào")
                st.html(
                    f"""
                    <div class="vn-photo-meta">
                        <span class="vn-photo-name" title="{html.escape(file_name)}">{html.escape(file_name)}</span>
                        <span class="vn-photo-dim">{width} × {height} px</span>
                    </div>
                    """
                )
                with st.container(key="input-photo"):
                    st.image(session.image, width="stretch")
            with result_col, st.container(border=True, key="main-prediction"):
                try:
                    spinner = (
                        st.spinner(f"Đang chạy {MODEL_NAMES[model]}…")
                        if model not in session.predictions else nullcontext()
                    )
                    with spinner:
                        prediction, elapsed = session.predict(model, predict)
                    show_result(prediction, elapsed, model)
                except inference.ModelError as error:
                    LOGGER.warning("Inference failed for %s", model, exc_info=True)
                    st.error(str(error))
                    st.button("Thử lại", key="retry")

    if session.image is not None:
        with st.container(border=True, key="experiment"):
            show_experiment(session)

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

    st.html(
        """
        <footer class="vn-footer">
            <span>Ứng dụng nhận dạng trong phạm vi 30 món Việt · Đồ án Xử lý ảnh số</span>
            <span>MobileNetV2 (V1/V2) &amp; SVM A5 (V1/V2) · Chạy hoàn toàn local</span>
        </footer>
        """
    )


if __name__ == "__main__":
    main()
