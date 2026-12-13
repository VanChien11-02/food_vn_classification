# Task 1 V2 — Gộp dữ liệu tự động

Trạng thái: notebook đã soạn, chưa chạy Kaggle thật. Không có số liệu V2 được xác nhận.

- Notebook: [task1-dataset.ipynb](../task1-dataset.ipynb).
- V1: 25.032 ảnh (17.527 Train / 2.499 Val / 5.006 Test), 30 lớp. Giữ nguyên toàn bộ manifest và class ID.
- Nguồn bổ sung: Combined 2026 (40.432 ảnh công bố; 12 shard), VinaFood21 tùy chọn nếu đã có bản được cấp quyền. Chỉ ánh xạ tên trùng sau chuẩn hóa hoặc alias khai báo rõ.
- Lọc ảnh lỗi bằng Pillow và OpenCV, SHA256, pHash 64 bit (Hamming <=4). So với toàn bộ 25.136 ảnh gốc, kể cả 104 ảnh từng loại. Xử lý exact khác nhãn bằng loại nhóm mới; gần trùng mới bằng giữ bản đầu tiên theo thứ tự ổn định. Không duyệt thủ công.
- Giữ nguyên Val/Test V1; ảnh bổ sung chỉ vào Train. pHash là heuristic, nguy cơ gần trùng V1 và nhãn sai vẫn tồn tại.

## Chạy

1. Kaggle CPU, Internet On, Add Input quandang/vietnamese-foods.
2. Kiểm tra điều kiện sử dụng các nguồn. VinaFood21 mặc định tắt; không cần tải nếu chưa có quyền. Combined dùng revision cố định như PLAN.md.
3. Import notebook, Run All. Output: /kaggle/working/task1_outputs/v2/. Cần đủ dung lượng cho cache Parquet, ảnh ứng viên và ảnh giữ lại; không upload tự động.
4. Gửi dataset_summary.json, class_counts.csv, label_mapping.csv để kiểm tra mức bổ sung và nhãn bị bỏ. Nếu lỗi, gửi traceback. Giữ added_images và manifest để dùng Task 2.

## Kết quả

Chưa chạy dữ liệu thật; không suy đoán số ảnh mới hay Accuracy V2. Các số liệu V1 là kết quả lịch sử. Xem [kế hoạch](plan/PLAN.md). Các nguồn và điều kiện sử dụng cần ghi trong báo cáo cuối; không phân phối lại ảnh khi chưa đủ quyền.
