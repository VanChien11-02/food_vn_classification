# BÁO CÁO TASK 6C – ROBUSTNESS

**Ngày nghiệm thu:** 07/12/2026. **Trạng thái:** hoàn thành theo output notebook `task6c-robustness.ipynb` (17 cell). Hai mô hình đã khóa theo Validation. Đánh giá 600 ảnh Test, không huấn luyện, không tuning. Chưa đánh giá toàn bộ Test. Nguồn: code và output notebook thực tế, nhất là cell 3, 5, 7, 10–15. Chưa tải độc lập artifact HF hoặc chạy lại trên Kaggle.

## 1. Mục tiêu và lý do

Đánh giá khả năng nhận dạng khi ảnh đầu vào thiếu sáng, có nhiễu hoặc mất chi tiết do mờ. Đây là minh chứng cho phiếu điểm 2.5 (robustness/ablation), 2.3 (phân tích), 3.3 (hình bảng), liên hệ Lecture 03 và 04. Task 3 minh họa phép xử lý trên ảnh, Task 6C đo tác động tới classifier đã khóa. Không dùng Test để lựa chọn mô hình hoặc điều chỉnh tiền xử lý.

## 2. Input, output và triển khai

| Bước | Lý do | Input | Output |
|---|---|---|---|
| 6C.1 | Khóa mô hình, tránh sai phiên bản | Manifest Task1, module Task2–4A, SVM Task4B, CNN Task6A, summary Task6B | Hai pipeline inference, mapping, checksum |
| 6C.2 | So sánh cùng mẫu, tiết kiệm tài nguyên | 5.006 Test sạch | 600 ảnh, 20/lớp, seed 42, sample_manifest.csv |
| 6C.3 | Mô phỏng điều kiện suy giảm | RGB gốc uint8, tham số cố định | 7 điều kiện; corruption_examples.png (ảnh Train) |
| 6C.4 | Đo chất lượng trên cùng ảnh | Hai model cố định, các biến thể ảnh | Predictions CSV, metrics JSON, thời gian từng nhánh |
| 6C.5 | Tổng hợp và tái lập | 14 dòng model-condition | robustness_metrics.csv, robustness_summary.json, confusion CSV, robustness_comparison.png, artifact_checksums.json |

Nguồn khóa: Task1 revision `221599cf222c9d2469d238e9fb0b39e017162604`; Task2 `7c2d70946feafc7cc26106607eaa8ef14a225e13`; Task3 `0439a75c9a8396140f0be750b1db86617eead954`; Task4A `f21d848d0aa5090f43ff441bd1b33e557cf50176`, fingerprint `79b8f1ee0bf07b018212`; SVM A5 Task4B `331c6539a1c1cf84b4cb19594657cf7cd117fefe`, model ID `067dd9af6c64286fa42e`; CNN fine-tuned Task6A `b341c0cfdc9dc233775605eba4581e42a90ab437`, run `cadd6a035f32`; lựa chọn A5 Task6B `74db850e8aeac476492263ad8d3a8fd71a2f58d2`, run `590422e8ca48e84a2693`.

## 3. Thiết kế và kiến thức môn học

- Lấy đúng 20 ảnh mỗi lớp từ Test sau sort relative_path, bằng RNG seed 42, không dựa vào dự đoán. Cùng 600 ảnh ở cả bảy điều kiện; 4.200 đầu vào, 8.400 lượt dự đoán. Tập con cân bằng khác phân bố Test đầy đủ.
- Biến đổi trên RGB độ phân giải gốc rồi resize riêng theo pipeline huấn luyện. SVM extract_rgb (HSV 224, HOG/FFT 128), concat 1812 chiều, pipeline tự scale. CNN RGB 224, rescaling trong model, training=False; không augmentation khi inference.
- Thiếu sáng: g = round(alpha*f), alpha=.75/.5, clip [0,255]. Histogram V dịch về cường độ thấp; liên hệ intensity transformation.
- Nhiễu: g = clip(round(f + sigma*z)), z~N(0,1), sigma=10/20 trên thang 0–255. Seed riêng theo SHA256(seed|relative_path); dùng cùng trường z cho hai mức của một ảnh, cùng ảnh suy giảm cho hai model. Liên hệ gradient và thành phần tần số.
- Gaussian blur: kernel 3x3/7x7, sigmaX=0 (OpenCV tự suy ra), BORDER_REFLECT_101. Làm mờ suy giảm chi tiết tần số cao; liên hệ lọc miền không gian và tần số. Kernel trên độ phân giải gốc nên hiệu ứng sau resize phụ thuộc ảnh.
- Checks: identity clean; ảnh hằng 100 thành 50 khi alpha=.5; noise tái lập; blur giữ ảnh hằng; shape/dtype đúng. Output báo Corruption checks passed. Hai checkpoint kiểm chứng checksum/mapping/manifest, không fit.

## 4. Kết quả thực tế (600 ảnh mỗi điều kiện)

Các số liệu dưới đây theo output cell 15, đơn vị %, làm tròn hai chữ số. Delta tính từ giá trị chưa làm tròn, đơn vị điểm phần trăm (đpt).

| Điều kiện | SVM Acc | SVM Precision macro | SVM Recall macro | SVM F1 macro | CNN Acc | CNN Precision macro | CNN Recall macro | CNN F1 macro | CNN Top3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 33.17 | 34.08 | 33.17 | 32.52 | 72.83 | 74.68 | 72.83 | 72.89 | 90.33 |
| Dark .75 | 24.33 | 34.53 | 24.33 | 23.54 | 71.83 | 74.29 | 71.83 | 72.15 | 88.67 |
| Dark .50 | 8.17 | 11.69 | 8.17 | 5.81 | 66.83 | 71.90 | 66.83 | 67.21 | 84.00 |
| Noise 10 | 33.83 | 35.02 | 33.83 | 32.96 | 72.33 | 74.24 | 72.33 | 72.30 | 88.83 |
| Noise 20 | 33.17 | 36.49 | 33.17 | 32.60 | 68.67 | 72.01 | 68.67 | 68.19 | 86.67 |
| Blur 3 | 33.50 | 34.95 | 33.50 | 32.60 | 72.83 | 74.69 | 72.83 | 73.07 | 90.50 |
| Blur 7 | 26.00 | 30.90 | 26.00 | 25.73 | 72.83 | 73.99 | 72.83 | 72.87 | 90.67 |

Top3 SVM không được tính trong notebook 6C. Macro-recall bằng accuracy vì mỗi lớp có đúng 20 mẫu. Delta F1 = 100*(F1_degraded - F1_clean), không so với Validation hoặc Test đầy đủ.

| Điều kiện | ΔF1 SVM (đpt) | ΔF1 CNN (đpt) |
|---|---:|---:|
| Dark .75 | -8.98 | -0.75 |
| Dark .50 | -26.71 | -5.69 |
| Noise 10 | +0.44 | -0.59 |
| Noise 20 | +0.08 | -4.70 |
| Blur 3 | +0.08 | +0.17 |
| Blur 7 | -6.79 | -0.03 |

## 5. Phân tích

Thiếu sáng mạnh gây suy giảm lớn nhất cho cả hai model trong các điều kiện đã thử. SVM đúng 49/600, CNN đúng 401/600. SVM phụ thuộc vào histogram và đặc trưng phổ/gradient; CNN có biểu diễn học được phong phú hơn. Đây là giả thuyết giải thích, chưa có đối chứng riêng từng descriptor dưới nhiễu. Nhiễu Gaussian: SVM gần như giữ F1; CNN giảm rõ ở sigma20, nhưng vẫn đạt F1 tuyệt đối cao hơn. Không suy ra nhiễu cải thiện SVM từ +0.44 đpt trong một lần thử. Resize có thể giảm nhiễu; aggregation có thể giảm độ nhạy. Blur 7: SVM giảm 6.79 đpt, CNN giảm 0.03 đpt; không suy ra CNN luôn chống mờ vì mức blur phụ thuộc kích thước ảnh gốc. CNN có accuracy giống nhau ở clean, blur3, blur7 nhưng Macro-F1 khác, tức phân bố lỗi có thể thay đổi.

## 6. Thời gian và giới hạn

Output: GPU nhìn thấy hai thiết bị, TensorFlow 2.21.0. Clean branch_seconds SVM 27.948334 giây và CNN 6.386159 giây/600 ảnh. SVM gồm trích descriptor và predict; CNN gồm resize, forward và xếp hạng; cả hai không gồm decode/biến đổi chung. Đây là batch 32, phần cứng khác nhau, không phải latency end-to-end một ảnh. Task7 đo riêng.

Hạn chế: subset cân bằng 600 ảnh, một seed và mức suy giảm giả lập; không có khoảng tin cậy, không đại diện mọi điều kiện chụp. 600 ảnh nằm trong 5.006 Test, không phải bộ đánh giá độc lập thứ hai. pHash chưa xác minh; leakage gần trùng vẫn có thể tồn tại. Không tune theo kết quả Test. Không thêm CLAHE/Gaussian vào pipeline để cải thiện dựa trên Test. Thử class_weight/CLAHE đối chứng Validation là tùy chọn đã bỏ để tập trung hoàn thiện đồ án.

## 7. Artifact và kết luận

Revision `6628d2a09534eb3b718dc34a52e761935ebc3a3e`, RUN_ID `980cf0a2547afc2e7734`.
https://huggingface.co/vchiendev/food_vn_classification/tree/6628d2a09534eb3b718dc34a52e761935ebc3a3e/task6_outputs/dd1a08753f303050e45f/robustness_v1/980cf0a2547afc2e7734

Notebook báo TASK 6C PASSED; 14 dòng metrics, mỗi dòng n=600; confusion mỗi điều kiện được kiểm tra tổng 600; checksum trước upload. Hình minh họa chứa ảnh Train lưu local mặc định. Chốt SVM A5 và CNN Task6A theo Val trước khi xem Test; không đổi. Task 6 hoàn thành theo phạm vi điều chỉnh. Task7 full Test sạch 5.006, thêm kNN đối chứng phụ từ cache; metrics, per-class, lỗi, top-3, latency end-to-end.

## 8. Kiến thức vấn đáp

1. **Robustness là gì?** Khả năng duy trì chất lượng khi đầu vào thay đổi, đo trên mô hình cố định.
2. **Khác augmentation?** Augmentation phục vụ huấn luyện; robustness dùng để đánh giá.
3. **Vì sao 600 ảnh?** Đủ 30 lớp, tiết kiệm thời gian, không thay cho full Test.
4. **Vì sao dùng cùng ảnh?** So sánh paired, không lẫn biến động do lấy mẫu khác nhau.
5. **Vì sao seed theo path?** Tái lập noise và dùng cùng trường noise cho hai mức/model.
6. **Tại sao alpha<1 làm tối?** Nhân cường độ làm giảm các mức pixel, dịch histogram V.
7. **Nhiễu Gaussian có ý nghĩa gì?** Nhiễu cộng ngẫu nhiên phân phối chuẩn, gây biến thiên cường độ và phổ.
8. **Blur liên hệ FFT?** Lọc làm mượt thường suy giảm tần số cao.
9. **Vì sao giữ pipeline resize cũ?** Tránh thay đổi biểu diễn ảnh so với khi huấn luyện.
10. **Delta F1 là gì?** Chênh lệch điểm phần trăm so với clean của chính mô hình trên cùng subset.
11. **Điều kiện nào ảnh hưởng nhất?** Dark .5: SVM -26.71, CNN -5.69 đpt.
12. **SVM có bền với mọi nhiễu hơn CNN?** Không; chỉ quan sát độ giảm nhỏ hơn ở hai mức noise đã thử, nhưng F1 tuyệt đối vẫn thấp hơn.
13. **Vì sao F1 tăng nhẹ không kết luận tốt hơn?** Tập mẫu hữu hạn, một lần chạy, chưa đo độ bất định.
14. **Vì sao accuracy = macro recall?** Support mỗi lớp bằng nhau trong subset.
15. **Top3 CNN nghĩa gì?** Nhãn thật nằm trong ba score softmax lớn nhất; không phải độ tin cậy đã hiệu chỉnh.
16. **Tại sao không đổi model sau robustness?** Tránh dùng Test để lựa chọn; nếu thay đổi cần tập đánh giá độc lập mới.
17. **Thời gian branch có phải FPS ứng dụng?** Không, chưa có đọc ảnh và batch=1.
18. **600 ảnh có độc lập với Test đầy đủ?** Không, là tập con.
19. **Giới hạn blur?** Kernel cố định trên ảnh gốc có mức hiệu ứng khác nhau sau resize.
20. **Kết luận Task6?** Shuffle cải thiện CNN, FFT bổ sung giá trị cho SVM trong cấu hình đã thử, CNN đạt F1 cao hơn SVM ở cả bảy điều kiện; không khái quát quá phạm vi.
