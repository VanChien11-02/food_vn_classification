# Task 8 · Nhận dạng món Việt

Ứng dụng Streamlit chạy local bằng MobileNetV2 Task 6A và SVM A5 Task 4B. Hai mô hình nhận một ảnh JPG/PNG mỗi lần. Chọn ảnh, chụp ảnh hoặc đổi mô hình sẽ tự chạy dự đoán. Tab **Dinh dưỡng** mở mặc định và tra theo món Top 1. Tab **Xử lý ảnh** có 12 khung minh họa từ cùng ảnh.

## Chạy trên Windows

Mở PowerShell trong thư mục `food_vn_app`. Dùng Python 3.13 64-bit.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở [ứng dụng local](http://localhost:8501). Nếu đã kích hoạt `.venv`, bạn có thể chạy trực tiếp `python -m streamlit run app.py`. Trình duyệt sẽ hỏi quyền camera khi bạn dùng tính năng chụp ảnh.

### Mô hình

Lần đầu dùng mỗi mô hình cần mạng để tải đúng revision của repo công khai `vchiendev/food_vn_classification`. Repo công khai tải được không cần token. Ứng dụng kiểm tra SHA-256 trước khi nạp file model và dùng bản đã tải cho các lần sau. Để chuẩn bị demo offline, hãy chạy dự đoán một lần với từng mô hình khi còn mạng.

SVM lấy nhãn chính từ `predict()` và xếp Top 3 theo điểm OVR. MobileNetV2 dùng điểm Softmax. Tab **So sánh mô hình** ghi lại Accuracy và Macro-F1 trên tập Test Task 7.

### Dinh dưỡng

`data/nutrition.csv` lưu nguồn, tên món cụ thể trong nguồn, khẩu phần và bốn chỉ số cho từng nhãn. Ứng dụng tra theo tên lớp gốc và hiển thị tên tiếng Việt có dấu. Các khẩu phần có thể khác theo món và công thức, nên mỗi kết quả ghi rõ đơn vị và link nguồn. Món thiếu dữ liệu hiện trạng thái phù hợp. App không ước lượng khẩu phần từ ảnh.

## Kiểm tra

Chạy lệnh sau từ thư mục gốc của dự án.

```powershell
& .\food_vn_app\.venv\Scripts\python.exe -m unittest discover -s food_vn_app/tests -v
```
