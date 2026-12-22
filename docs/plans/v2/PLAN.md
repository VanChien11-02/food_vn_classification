# Kế hoạch V2 — Nhận dạng món ăn Việt Nam

[Mục lục báo cáo](../../bao_cao.md) · [Notebook V2](../../../notebooks/v2/)

| Kế hoạch theo Task | Tiến độ | Kết quả |
|---|---|---|
| [Task 1 — Dataset V2 Final](plan_task1_dataset.md) | Hoàn thành | [Báo cáo](../../reports/v2/task1_dataset.md) |
| [Task 2 — Pipeline và xử lý ảnh](plan_task2_pipeline.md) | Hoàn thành | [Báo cáo](../../reports/v2/task2_pipeline.md) |
| [Task 3 — Huấn luyện mô hình](plan_task3_training.md) | Hoàn thành | [Báo cáo](../../reports/v2/task3_training.md) |
| [Task 4 — Đánh giá và phân tích](plan_task4_evaluation.md) | Hoàn thành | [Báo cáo](../../reports/v2/task4_evaluation.md) |
| [Task 4B — So sánh ảnh hưởng tiền xử lý đến nhận dạng](plan_task4b_preprocessing.md) | Hoàn thành | [Báo cáo](../../reports/v2/task4b_preprocessing.md) |
| [Task 5 — Demo, báo cáo, bảo vệ](plan_task5_demo.md) | Đã tích hợp demo, còn nghiệm thu và bảo vệ | [Báo cáo](../../reports/v2/task5_demo.md) |

## Phạm vi và kết quả kế thừa

- Phân loại ảnh một món chính trong 30 lớp cố định. SVM RBF A5 (HSV + HOG + FFT) làm baseline, MobileNetV2 fine-tuned làm mô hình chính; giữ Streamlit hiện có.
- V1 là đối chứng; giữ nguyên notebook, checkpoint và số liệu lịch sử. Không ghi đè artifact V1.
- V1 Test: SVM Accuracy 32,26%, Macro-F1 31,05%; MobileNetV2 Accuracy 72,81%, Macro-F1 73,20%, Top-3 89,29%. Kết quả Validation xem Task 3; kết quả Test V2 đã có tại Task 4. Không so sánh Validation V2 với Test V1.

## Nguyên tắc phạm vi

Không làm lại Task 1 hoặc quay lại 1A–1D, không kiểm duyệt từng ảnh, không thêm hệ thống quản lý nhiều tầng. Không xóa kết quả V1; giai đoạn 2–5 tận dụng code cũ. Căn cứ YeuCau_DoAn_XuLyAnh.pdf, phiếu điểm, các báo cáo V1 và kết quả Task 1 V2 Final do nhóm cung cấp.
