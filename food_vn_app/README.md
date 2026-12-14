# Nhận dạng món Việt

Ứng dụng Streamlit chạy local với MobileNetV2 và SVM A5 ở cả hai phiên bản. Chọn ảnh JPG/PNG, chụp ảnh hoặc đổi mô hình sẽ tự chạy dự đoán. Tab **Dinh dưỡng** mở mặc định và tra theo món Top 1. Tab **Xử lý ảnh** có 12 khung minh họa từ cùng ảnh.

## Chạy trên Windows

Mở PowerShell trong thư mục `food_vn_app`. Dùng Python 3.13 64-bit.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

Nếu đã kích hoạt `.venv`, bạn có thể chạy trực tiếp `python -m streamlit run app.py`. Trình duyệt sẽ hỏi quyền camera khi bạn dùng tính năng chụp ảnh. [Mở ứng dụng local](http://localhost:8501)

### Mô hình

Chọn **MobileNetV2 V2 (Fine-tune 15)** hoặc **SVM A5 V2** trong bộ chọn mô hình. MobileNetV2 V1 là lựa chọn mặc định theo kết quả Validation. Lần đầu dùng mỗi lựa chọn cần mạng để tải đúng revision. Ứng dụng kiểm tra SHA-256 trước khi nạp model và lưu theo revision trong `.model-cache/`. Để chuẩn bị demo offline, chạy dự đoán một lần với mỗi mô hình cần dùng. [Checkpoint V1](https://huggingface.co/vchiendev/food_vn_classification) · [Checkpoint V2](https://huggingface.co/vchiendev/food_vn_classification_models_v2)

SVM lấy nhãn chính từ `predict()` và xếp Top 3 theo điểm OVR. MobileNetV2 dùng điểm Softmax. Tab **So sánh mô hình** hiển thị Accuracy, Macro-F1 và Top 3 của V1 và V2 trên cùng 5.006 ảnh Test. [Báo cáo V1](../docs/bao_cao_task7_hoan_thanh.md) · [Báo cáo V2](../docs/bao_cao_task4_v2.md)

### Dataset V2

Thư mục local `data/dataset-v2/` chứa 269 ảnh Train bổ sung từ bản xuất Kaggle Task 2, kèm `class_mapping.json` và `pipeline_check.json`. Thư mục này nằm ngoài Git. Để khôi phục từ `task-2.zip` trên máy khác, đưa thư mục `task2_outputs/v2_final/restored_v2/added_images/` và hai tệp JSON từ `task2_outputs/v2_final/` vào `data/dataset-v2/`.

Suy luận trong demo chỉ cần checkpoint và mapping lớp. Để tái lập huấn luyện hoặc đánh giá trên toàn bộ 25.301 ảnh, dùng snapshot V2 có `manifest_v2.csv` cùng bộ 30VNFoods gốc trên Kaggle. Snapshot dataset yêu cầu quyền đọc. [Quy trình khôi phục dữ liệu](../docs/bao_cao_task2_v2.md) · [Snapshot dataset V2](https://huggingface.co/datasets/vchiendev/food_vn_classification_v2/tree/ee12c45ef196d74687012461b11f1e53d4ceb823)

### Dinh dưỡng

`data/nutrition.csv` lưu nguồn, tên món cụ thể trong nguồn, khẩu phần và bốn chỉ số cho từng nhãn. Ứng dụng tra theo tên lớp gốc và hiển thị tên tiếng Việt có dấu. Các khẩu phần có thể khác theo món và công thức, nên mỗi kết quả ghi rõ đơn vị và link nguồn. Món thiếu dữ liệu hiện trạng thái phù hợp. App không ước lượng khẩu phần từ ảnh.

## Kiểm tra

Chạy lệnh sau từ thư mục gốc của dự án.

```powershell
& .\food_vn_app\.venv\Scripts\python.exe -m unittest discover -s food_vn_app/tests -v
```
