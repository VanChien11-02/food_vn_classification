<a name="muc-luc"></a>

# Nhận dạng món ăn Việt Nam từ ảnh

Các báo cáo được chia theo từng Task của hai phiên bản nhận dạng 30 món Việt. Hai phiên bản dùng chung 2.499 ảnh Validation và 5.006 ảnh Test. V2 bổ sung 269 ảnh Train, nâng tổng số ảnh từ 25.032 lên 25.301.

| Mô hình | Accuracy V1 | Accuracy V2 | Macro-F1 V1 | Macro-F1 V2 |
|---|---:|---:|---:|---:|
| MobileNetV2 | 72,81% | 73,09% | 73,20% | 73,62% |
| SVM A5 | 32,26% | 32,32% | 31,05% | 31,28% |

Trên tập Test, MobileNetV2 V2 dự đoán đúng 3.659 ảnh, nhiều hơn V1 14 ảnh. Ứng dụng mặc định dùng V1 theo Macro-F1 trên Validation. Thí nghiệm tiền xử lý dùng riêng V2 để so sánh trên cùng một mô hình.

## Báo cáo theo Task

| Nội dung | V1 | V2 |
|---|---|---|
| Khảo sát và bổ sung dữ liệu | [Task 1](reports/v1/task1_dataset.md) | [Task 1](reports/v2/task1_dataset.md) |
| Đọc ảnh, thay đổi kích thước và chuẩn hóa | [Task 2](reports/v1/task2_pipeline.md) | [Task 2](reports/v2/task2_pipeline.md) |
| Tiền xử lý và ảnh hưởng đến dự đoán | [Task 3](reports/v1/task3_preprocessing.md) | [Task 4B](reports/v2/task4b_preprocessing.md) |
| Huấn luyện, tinh chỉnh và kiểm tra độ bền | [SVM và kNN](reports/v1/task4_classical.md) · [CNN](reports/v1/task5_mobilenet.md) · [Thực nghiệm](reports/v1/task6_experiments.md) | [Task 3](reports/v2/task3_training.md) |
| Đánh giá trên Test | [Task 7](reports/v1/task7_evaluation.md) | [Task 4](reports/v2/task4_evaluation.md) |
| Ứng dụng Streamlit | [Task 8](reports/v1/task8_demo.md) | [Task 5](reports/v2/task5_demo.md) |

Các báo cáo giữ số Task, thông số và nhận xét tại thời điểm từng thí nghiệm. Những ghi chú về việc chưa chạy bước tiếp theo phản ánh tiến độ lúc đó. Các hình có hậu tố `_LOCAL` chỉ có trong bản lưu nội bộ của nhóm.

[Kế hoạch V2](plans/v2/PLAN.md) · [Thư mục dự án](../README.md) · [Cơ sở lý thuyết](ly_thuyet_nhan_dang_mon_an_viet_nam.md) · [Nguồn hình](../images/README.md)
