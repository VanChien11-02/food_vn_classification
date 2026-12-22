# Task 4B — So sánh ảnh hưởng tiền xử lý đến nhận dạng

[Kế hoạch V2](PLAN.md) · [Báo cáo Task 4B](../../reports/v2/task4b_preprocessing.md)

- [x] Lần đầu run `3ddca69b9840`: P0 RGB, P1 CLAHE, P2 Canny; 2.499 ảnh Val, cùng CNN V2 Fine-tune 15. Receipt local_only do điều kiện repo Private. Không thay quyền repo model.
- [x] Lần mở rộng run `3c4db37aff9e`: notebook thực tế [task4b-preprocessing-extended-v2.ipynb](../../../notebooks/v2/task4b-preprocessing-extended-v2.ipynb), đủ 5 cell code không lỗi; 6 phương pháp, 14.994 lượt suy luận; xác thực 2.499 ảnh Val, không train hoặc đánh giá Test. P3 Gamma trên V (γ=0,8); P4 Unsharp trên V (FFT/Gaussian LPF/IFFT, k=1, D0=40 bin, reflect pad 16 pixel mỗi phía); P5 Median RGB 3×3. Tham số cố định, không tuning tiếp.
- [x] P0 tái lập chính xác Task 3C cả metrics, Top-1 và thứ tự Top-3; P0–P2 tái lập metrics tổng hợp lần đầu, P1/P2 khớp số đếm chuyển đổi (không xác nhận từng ảnh giữa hai lần).
- [x] Kiểm tra summary, comparison và transitions CSV khớp nhau, SHA256 cả 3 tệp khớp receipt; tổng các nhóm ghép cặp = 2.499 và corrected−harmed khớp số đúng.
- [x] Lưu output vào repo đánh giá riêng `vchiendev/food_vn_classification_evaluations_v2`, revision `0114b4a2a628c61bc401ed93195aba3146c7a9b4`, path `task4b_outputs/v2_extended/3c4db37aff9e`; receipt `uploaded_and_verified`, không đổi visibility repo model. Chưa tải độc lập repo Private. Hình ảnh món ăn lưu local.
- [x] Báo cáo [V2 · Task 4B](../../reports/v2/task4b_preprocessing.md) và `images/v2/04b-preprocessing/` (trích hình từ notebook), bổ sung vào báo cáo Task 4. Liên hệ Lecture 03 Gamma; Lecture 04 Unsharp; tài liệu OpenCV Median.

| Phương pháp | Đúng/2.499 | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Top-3 (%) |
|---|---:|---:|---:|---:|---:|---:|
| P0 – RGB | 1837 | 73,5094 | 74,8312 | 73,6675 | 73,6765 | 90,1961 |
| P1 – CLAHE | 1747 | 69,9080 | 72,5475 | 69,7833 | 69,6647 | 86,9948 |
| P2 – Canny | 65 | 2,6010 | 3,7674 | 4,0262 | 0,7465 | 9,0036 |
| P3 – Gamma | 1831 | 73,2693 | 75,2951 | 73,5988 | 73,6785 | 90,0360 |
| P4 – Unsharp | 1747 | 69,9080 | 72,2370 | 69,9749 | 69,8094 | 88,4754 |
| P5 – Median | 1622 | 64,9060 | 71,4917 | 65,4447 | 66,2420 | 85,7543 |

| Phương pháp | Đúng → Đúng | Sai → Đúng | Đúng → Sai | Sai → Sai | Đổi nhãn dự đoán | Chênh lệch số đúng |
|---|---:|---:|---:|---:|---:|---:|
| P1 – CLAHE | 1631 | 116 | 206 | 546 | 516 | -90 |
| P2 – Canny | 47 | 18 | 1790 | 644 | 2434 | -1772 |
| P3 – Gamma | 1773 | 58 | 64 | 604 | 176 | -6 |
| P4 – Unsharp | 1645 | 102 | 192 | 560 | 459 | -90 |
| P5 – Median | 1536 | 86 | 301 | 576 | 591 | -215 |

- Gamma tăng Macro-F1 chỉ 0,001985 đpt nhưng Accuracy giảm 0,240096 đpt (−6 ảnh đúng). Không có phương pháp bổ sung nào tăng Accuracy so với RGB. Unsharp/CLAHE giảm 90 ảnh đúng mỗi phương pháp, Median giảm 215, Canny giảm 1.772.
- [x] **Chốt Task 4 và Task 4B.** Giữ pipeline RGB/resize/chuẩn hóa trong model. Không tự động thêm phép lọc, không chọn phương pháp theo Softmax, không đổi mặc định CNN V1 đã chốt theo Val. Task 4B là khảo sát trên Validation đã dùng chọn checkpoint, không phải Test mới; không suy rộng cho V1/SVM. Không sửa kết quả Test Task 4.
- [x] [Task 5](plan_task5_demo.md) đã tích hợp chế độ so sánh riêng trên CNN V2 và giữ nguyên dự đoán chính.

---

[← Task 4](plan_task4_evaluation.md) · [Task 5 →](plan_task5_demo.md)
