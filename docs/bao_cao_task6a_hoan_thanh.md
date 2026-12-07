# Báo cáo Task 6A – Đối chứng cải tiến thứ tự dữ liệu Train

**Trạng thái:** Hoàn thành theo output notebook `task6a-shuffle-ablation.ipynb` (07/12/2026). Chưa đánh giá Test.
**Nguồn:** notebook thực tế 14 cell, đặc biệt cell 5 (audit), 8 (Frozen), 10 (Fine-tuning), 12 (so sánh và upload). Không chạy lại GPU hoặc tải độc lập artifact HF khi nghiệm thu.

## 1. Mục tiêu và lý do
Task 5 có khoảng cách Train–Validation lớn. Train được sắp xếp theo relative_path (có tên lớp) rồi shuffle với buffer 1024 sau decode/cache; các mẫu lớp có thể tập trung theo cụm. Task 6A kiểm chứng một cải tiến dữ liệu: hoán vị toàn bộ metadata Train trước decode, giữ cấu hình mô hình chính. Mục tiêu là tăng đa dạng lớp theo thứ tự đầu vào và cải thiện tổng quát hóa, không đổi tập dữ liệu.

## 2. Input, output và quy trình
| Bước | Lý do | Input | Output |
|---|---|---|---|
| Khôi phục | Tái lập, tránh thay split | Manifest Task 1, module Task 2, mapping | 17.527 Train, 2.499 Val, 30 lớp |
| Trộn metadata | Phân tán lớp mà không giữ toàn bộ pixel trong RAM | Train path/label sorted | train_mixed; kiểm chứng path-label không đổi |
| Audit | Đo đa dạng theo cửa sổ tối đa 32 bản ghi | Train sorted và mixed | shuffle_audit.json |
| Frozen | Đối chứng với backbone cố định | ImageNet MobileNetV2, train_ds, val_ds | frozen_best.keras, history, metrics |
| Fine-tuning | Kiểm tra lợi ích thích nghi backbone | Frozen checkpoint tốt nhất | fine_tuned_best.keras, history, metrics |
| So sánh | Chốt theo Macro-F1 Val, không nhìn Test | 4 checkpoint metrics | validation_comparison.csv, task6a_summary.json, learning_curves.png |
| Lưu | Tái sử dụng, truy vết | Artifact, config, mapping | HF commit và checksum |

## 3. Thiết kế thực nghiệm
- Cùng manifest 25.032 ảnh; Train 17.527, Validation 2.499; Test 5.006 không đọc/đánh giá trong Task 6A.
- Seed 42, batch 32, 224×224 RGB uint8; rescaling [-1,1] trong graph.
- Augmentation: flip ngang, rotation .05, zoom .1, contrast .1; dropout .2.
- Frozen: 10 epoch tối đa, Adam 1e-3; fine-tuning: 8 epoch tối đa, Adam 1e-5; xét mở 30 layer cuối trừ BatchNorm; backbone gọi training=False.
- Categorical crossentropy, EarlyStopping patience 3 và ReduceLROnPlateau factor .3 patience 2; chọn checkpoint theo val_macro_f1.
- Huấn luyện mới từ ImageNet, không nối thêm epoch từ Task 5. Giữ buffer 1024; trộn metadata toàn cục trước decode/cache. Cache riêng tránh lẫn thứ tự cũ.
- Notebook so sánh config baseline ở commit cố định, kiểm tra checksum, mapping, manifest. Có cảnh báo nếu phiên bản thư viện khác nhau. Không thấy cảnh báo khác phiên bản trong output đối chiếu.
- GPU được TensorFlow liệt kê 2 thiết bị; không suy ra đã huấn luyện phân tán trên cả hai.

## 4. Audit và kết quả
| Cửa sổ metadata | Trung bình số lớp | Min | Max |
|---|---:|---:|---:|
| Sorted | 1.049270 | 1 | 2 |
| Mixed | 19.295620 | 14 | 24 |
Audit thực hiện trước tf.shuffle, không phải đo batch thực tế. Path-label và số lượng giữ nguyên.

| Mô hình | Accuracy % | Macro-Precision % | Macro-Recall % | Macro-F1 % | Top-3 % |
|---|---:|---:|---:|---:|---:|
| Task5 Frozen | 42.82 | 69.89 | 44.94 | 42.78 | 70.15 |
| Task5 Fine-tuned | 54.90 | 65.74 | 56.92 | 55.11 | 79.03 |
| Task6A Frozen | 67.79 | 70.43 | 68.37 | 68.44 | 86.71 |
| Task6A Fine-tuned | 73.63 | 75.14 | 74.03 | 73.86 | 89.72 |

Macro-F1 tăng 25.65 điểm phần trăm ở Frozen, 18.75 ở Fine-tuned so với giai đoạn tương ứng Task 5 (tính từ số chưa làm tròn). Fine-tuned mới tăng 5.42 điểm phần trăm so với Frozen mới. Accuracy fine-tuned tăng 18.73 điểm phần trăm. 1840/2499 dự đoán đúng ở Fine-tuned mới. Top-3 đạt 2242/2499.
Frozen trainable 38.430/2.296.414 tham số. Fine-tuning mở 1.510.720 tham số backbone, cộng head 38.430.
Thời gian dự đoán toàn Validation gồm input: 6.052 s Frozen, 6.081 s Fine-tuned; không dùng để kết luận trực tiếp nhanh hơn SVM vì thiết bị và phạm vi đo khác.

## 5. Learning curve
| Epoch | Frozen Train F1 % | Frozen Val F1 % | Fine Train F1 % | Fine Val F1 % |
|---:|---:|---:|---:|---:|
|1|47.66|61.74|73.89|70.11|
|2|62.39|65.58|75.70|70.92|
|3|65.72|63.44|77.09|70.68|
|4|67.36|67.34|78.57|72.45|
|5|68.81|65.40|79.45|72.59|
|6|69.19|65.93|80.34|73.09|
|7|72.63|68.09|81.67|73.86|
|8|72.66|67.81|81.90|72.43|
|9|72.29|68.00|—|—|
|10|73.51|68.44|—|—|

Frozen tốt nhất epoch 10; fine-tuning tốt nhất epoch 7. Frozen giảm LR xuống 3e-4 ở epoch 7 và 9e-5 ở epoch 10. Fine-tuning giữ 1e-5 trong 8 epoch.
Khoảng cách Train–Val F1 Frozen epoch 10 giảm từ khoảng 38.36 xuống 5.07 điểm phần trăm. Không xem Train metric tích lũy trong fit là đánh giá checkpoint cố định. Epoch 8 fine-tuning Train tăng nhưng Val giảm; chọn epoch 7 đúng tiêu chí.

## 6. Confusion matrix
Quan sát hai hình chuẩn hóa theo hàng: đường chéo rõ hơn, đặc biệt bánh mì, bánh pía, bún đậu mắm tôm, cá kho tộ, gỏi cuốn. Bánh đúc, hủ tiếu và một số nhóm bún vẫn khó hơn; ví dụ bánh đúc có nhầm sang bánh canh, các món bún vẫn có ô ngoài đường chéo. Đây là quan sát định tính, không suy ra số lượng chính xác từ màu. Task 7 sẽ phân tích từ CSV dự đoán trên Test.

## 7. Hạn chế và quyết định
- Một lần chạy mỗi cấu hình, cùng seed nhưng huấn luyện GPU có thể không tất định. Kết quả hỗ trợ giả thuyết shuffle, không chứng minh toàn bộ delta chỉ do shuffle hoặc bảo đảm lặp lại.
- Callback tự thích nghi theo Val nên quỹ đạo LR khác nhau là hệ quả của giao thức huấn luyện; không tuyên bố LR thực tế mọi epoch giống nhau.
- Audit chỉ đo cửa sổ metadata. Near-duplicate pHash chưa xác minh vẫn là hạn chế của bộ dữ liệu.
- Hai cảnh báo JPEG trong epoch đầu không gây lỗi huấn luyện.
- Chưa đánh giá Test; không chọn lại cấu hình sau khi xem Test.
- Chốt Task6A Fine-tuned cho nhánh CNN, không tuning thêm. Task6B chỉ so sánh nhóm đặc trưng SVM trên cache cũ; Task6C và Task7 dùng mô hình đã chốt trên Validation.
- Mục 1.4 cải tiến, 2.2 thực nghiệm, 2.3 phân tích, 2.4 baseline và 2.5 đối chứng được hỗ trợ; không quy đổi thành điểm đã đạt. Shuffle là cải tiến pipeline dữ liệu, không phải thuật toán lọc ảnh mới.

## 8. Bàn giao
- Repo: vchiendev/food_vn_classification
- Revision cuối: b341c0cfdc9dc233775605eba4581e42a90ab437
- RUN_ID: cadd6a035f32
- Remote: task6_outputs/dd1a08753f303050e45f/shuffle_ablation_v1/cadd6a035f32
- Checkpoint: fine_tuned_best.keras; kèm model_config.json, class_mapping.json, final_checksums.json.
- Frozen checkpoint riêng: 8b172bb054a71f7f64736691337d4c703fb6e63b
- HF: https://huggingface.co/vchiendev/food_vn_classification/tree/b341c0cfdc9dc233775605eba4581e42a90ab437/task6_outputs/dd1a08753f303050e45f/shuffle_ablation_v1/cadd6a035f32

## 9. Kiến thức vấn đáp cần nắm
1. **Shuffle là gì?** Hoán đổi thứ tự mẫu, giúp batch bớt phụ thuộc thứ tự lưu; không thay đổi nhãn.
2. **Vì sao buffer 1024 có thể chưa đủ?** Ảnh được xếp theo lớp, buffer nhỏ hơn toàn Train; không phải phép hoán vị toàn cục đồng đều.
3. **Vì sao trộn metadata?** Đường dẫn và nhãn nhỏ hơn dữ liệu pixel, có thể hoán vị toàn tập nhẹ hơn.
4. **Shuffle có phải augmentation?** Không. Shuffle đổi thứ tự, augmentation biến đổi ảnh.
5. **Audit 19.30 nghĩa là gì?** Số lớp khác nhau trung bình trên cửa sổ metadata tối đa 32 bản ghi trước tf.shuffle.
6. **Có chứng minh batch thực tế có 19 lớp không?** Không, cần đo batch sau shuffle nếu muốn kết luận đó.
7. **Vì sao huấn luyện lại từ ImageNet?** Giảm nhiễu do nối thêm epoch từ checkpoint cũ.
8. **Vì sao dùng cùng Val?** Để so sánh trên cùng mẫu và chọn checkpoint/mô hình theo quy tắc nhất quán.
9. **Vì sao chỉ fit trên Train?** Val không cập nhật trọng số qua gradient; dùng Val cho checkpoint/siêu tham số.
10. **Macro-F1 tăng bao nhiêu?** Fine-tuned tăng 18.75 điểm phần trăm từ 55.11 lên 73.86.
11. **Fine-tuning còn hữu ích không?** Có trong lần chạy mới, tăng 5.42 điểm phần trăm so với Frozen mới.
12. **Vì sao không chọn epoch 8?** Val F1 thấp hơn epoch 7.
13. **Train F1 giảm nhưng Val F1 tăng nghĩa gì?** Không nên xem Train metric là mục tiêu duy nhất; thứ tự batch, augmentation và trọng số thay đổi ảnh hưởng metric Train.
14. **Có thể khẳng định shuffle gây toàn bộ cải thiện?** Không; một lần đối chứng chưa đủ đánh giá độ biến thiên giữa seed.
15. **Có cần tăng epoch?** Không trong phạm vi hiện tại; giữ checkpoint tốt nhất và ưu tiên ablation/robustness.
16. **Top-3 là gì?** Nhãn thật nằm trong ba lớp được xếp hạng cao nhất.
17. **Mô hình cuối là gì?** Fine-tuned Task 6A, được chọn trên Validation, chưa có kết quả Test.
18. **Vì sao không dùng Test để chọn?** Giữ đánh giá cuối độc lập với quyết định mô hình.
19. **Cải tiến này liên hệ môn học thế nào?** Hỗ trợ quy trình nhận dạng và thực nghiệm; không thay thế minh chứng lọc, gradient, Fourier ở Task 3–4.
20. **Vì sao cần cache và checksum?** Tái sử dụng đúng phiên bản, giảm tính lại và phát hiện artifact không nhất quán.

## 10. Tiến độ
Task 6A hoàn thành theo output. Task 6B: A1 HSV, A2 HOG, A3 FFT, A4 HSV+HOG, tái dùng A5 HSV+HOG+FFT. Cùng RBF C=10, gamma='scale' (giá trị gamma có thể khác theo nhóm), fit scaler Train, cân bằng nhóm, chọn Macro-F1 Val. Task 6C thực hiện sau khi chốt nhánh truyền thống, không dùng Test để tune.
