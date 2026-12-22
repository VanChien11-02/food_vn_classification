# Task 4 — Đánh giá và phân tích

[Kế hoạch V2](PLAN.md) · [Báo cáo Task 4](../../reports/v2/task4_evaluation.md)

Notebook thực tế [task4-evaluation-v2.ipynb](../../../notebooks/v2/task4-evaluation-v2.ipynb) (5 cell code thực thi, không lỗi); run `ff9176e059b5`. Đánh giá checkpoint đã khóa, không fit hoặc chọn theo Test. Snapshot, mapping, checksum, Test cache được kiểm chứng theo notebook. Số liệu V1 là lịch sử Task 7, không chạy lại.

- [x] Đánh giá trên cùng 5.006 ảnh Test V1. Đã có Accuracy, macro Precision/Recall/F1, Top-3, confusion matrix, per-class CSV, top confusions CSV, ảnh đúng/sai và phân tích giới hạn.
- [x] So sánh V1–V2, SVM–CNN theo cùng tập đánh giá. Test V1 đã từng dùng trước đó, không phải tập mới độc lập. Mức tăng nhỏ; CNN V2 thay đổi cả dữ liệu và giới hạn fine-tuning, không thể quy toàn bộ cải thiện cho 269 ảnh mới.
- [x] Robustness trên 600 ảnh (20/lớp, seed 42), Gaussian Blur 7×7, sigmaX=sigmaY=2 trên RGB gốc trước resize. Accuracy SVM 33,6667% → 22,8333% (−10,8333 điểm %); CNN 73,0000% → 72,1667% (−0,8333 điểm %). SVM clean cache max abs diff=0 và 0 dự đoán khác biệt. Không chọn lại model. Không mở rộng thêm thí nghiệm robustness; Task 4B đã khảo sát ảnh hưởng preprocessing trên Validation, không coi minh họa là chứng minh tăng Accuracy.
- [x] Kiểm tra JSON và CSV đính kèm khớp toàn bộ chỉ số; summary khớp output cuối. Đã viết [V2 · Task 4](../../reports/v2/task4_evaluation.md) và trích 7 hình từ notebook thực tế. Không suy ra số liệu per-class chính xác từ màu heatmap; CSV chi tiết lưu tại artifact Task 4.
- [x] Log cuối notebook ghi `uploaded_and_verified`, revision `34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4`. Receipt `hf_upload_info(1).json` gửi kèm thuộc dataset Task 1, không phải receipt Task 4. Xác nhận Task 4 dựa trên log và code kiểm chứng upload; chưa tải độc lập repo Private. Có thể lưu thêm `final_hf_upload_info.json` của Task 4 làm minh chứng, không cần chạy lại đánh giá.

## Kết quả Test chính thức

| Mô hình | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Top-3 (%) | Đúng/5006 |
|---|---:|---:|---:|---:|---:|---:|
| SVM V1 | 32,2613 | 31,4498 | 31,3854 | 31,0465 | 53,1163 | 1615 |
| SVM V2 | 32,3212 | 31,7015 | 31,6027 | 31,2761 | 53,5158 | 1618 |
| CNN V1 | 72,8126 | 74,3678 | 73,0526 | 73,1986 | 89,2928 | 3645 |
| CNN V2 Fine-tune 15 | 73,0923 | 74,8388 | 73,3165 | 73,6221 | 89,8122 | 3659 |

- SVM V2 Accuracy tăng 0,0599, Macro-F1 tăng 0,2296 điểm %. CNN V2 Accuracy tăng 0,2797, Macro-F1 tăng 0,4235, Top-3 tăng 0,5194 điểm %. Không khẳng định ý nghĩa thống kê; không dùng Test để đổi quyết định chọn mô hình mặc định theo Validation.
- Repo: `vchiendev/food_vn_classification_models_v2`; revision `34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4`; path `task4_outputs/v2_final/ff9176e059b5`. [Kết quả Task 4](https://huggingface.co/vchiendev/food_vn_classification_models_v2/tree/34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4/task4_outputs/v2_final/ff9176e059b5).
- Lưu metrics, predictions, confusion matrix, robustness, config và checksums; hình ảnh món ăn chỉ giữ local. Không chạy lại Task 4 hoặc tinh chỉnh checkpoint theo Test.

**Tiến độ:** Task 1–4 (bao gồm Task 4B) đã hoàn thành. Giữ nguyên toàn bộ kết quả Test của Task 4.

---

[← Task 3](plan_task3_training.md) · [Task 4B →](plan_task4b_preprocessing.md)
