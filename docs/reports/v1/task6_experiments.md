# V1 · Task 6 — Xáo trộn dữ liệu, loại bỏ đặc trưng và kiểm tra độ bền

[Mục lục báo cáo](../../bao_cao.md) · [task6a-shuffle-ablation](../../../notebooks/v1/task6a-shuffle-ablation.ipynb) · [task6b-feature-ablation](../../../notebooks/v1/task6b-feature-ablation.ipynb) · [task6c-robustness](../../../notebooks/v1/task6c-robustness.ipynb) · [Log huấn luyện](../../../results/v1/learning-curves/learning_curves_from_logs.csv)

[6A · Xáo trộn dữ liệu](#task6a) · [6B · Loại bỏ đặc trưng](#task6b) · [6C · Độ bền](#task6c)

Ngày 07/12/2026 — Hoàn thành phạm vi đã thống nhất. Phần A/B giữ lại lịch sử nghiệm thu tại từng mốc; câu “chưa đánh giá Test” trong các phần này chỉ nói về thời điểm Task6A/B. Phần C đã đánh giá 600 ảnh Test, chưa phải full Test.

| Thực nghiệm | Macro-F1 | Tập |
|---|---|---|
| CNN fine-tuned Task5 → Task6A | 55,11% → 73,86% (+18,75 đpt) | Validation |
| HSV+HOG → HSV+HOG+FFT | 28,20% → 32,26% (+4,05 đpt từ số chưa làm tròn) | Validation |
| Clean SVM / CNN | 32,52% / 72,89% | Test subset 600 |
| Dark .5 SVM / CNN | 5,81% / 67,21% | Test subset 600 |

Giữ hai mô hình khóa theo Validation: SVM A5 và MobileNetV2 Task6A fine-tuned. Không mở rộng tuning. Task7 đánh giá toàn bộ Test sạch 5.006 ảnh. Cần phân biệt kết quả Validation, subset Test và full Test. Các phần sau là báo cáo chi tiết, input/output và kiến thức vấn đáp của từng mốc.

---
<a name="task6a"></a>

## Báo cáo Task 6A – Đối chứng cải tiến thứ tự dữ liệu Train

**Trạng thái:** Hoàn thành theo output notebook [task6a-shuffle-ablation.ipynb](../../../notebooks/v1/task6a-shuffle-ablation.ipynb) (07/12/2026). Chưa đánh giá Test.
**Nguồn:** notebook thực tế 14 cell, đặc biệt cell 5 (audit), 8 (Frozen), 10 (Fine-tuning), 12 (so sánh và upload). Không chạy lại GPU hoặc tải độc lập artifact HF khi nghiệm thu.

### 1. Mục tiêu và lý do
Task 5 có khoảng cách Train–Validation lớn. Train được sắp xếp theo relative_path (có tên lớp) rồi shuffle với buffer 1024 sau decode/cache; các mẫu lớp có thể tập trung theo cụm. Task 6A kiểm chứng một cải tiến dữ liệu: hoán vị toàn bộ metadata Train trước decode, giữ cấu hình mô hình chính. Mục tiêu là tăng đa dạng lớp theo thứ tự đầu vào và cải thiện tổng quát hóa, không đổi tập dữ liệu.

### 2. Input, output và quy trình
| Bước | Lý do | Input | Output |
|---|---|---|---|
| Khôi phục | Tái lập, tránh thay split | Manifest Task 1, module Task 2, mapping | 17.527 Train, 2.499 Val, 30 lớp |
| Trộn metadata | Phân tán lớp mà không giữ toàn bộ pixel trong RAM | Train path/label sorted | train_mixed; kiểm chứng path-label không đổi |
| Audit | Đo đa dạng theo cửa sổ tối đa 32 bản ghi | Train sorted và mixed | shuffle_audit.json |
| Frozen | Đối chứng với backbone cố định | ImageNet MobileNetV2, train_ds, val_ds | frozen_best.keras, history, metrics |
| Fine-tuning | Kiểm tra lợi ích thích nghi backbone | Frozen checkpoint tốt nhất | fine_tuned_best.keras, history, metrics |
| So sánh | Chốt theo Macro-F1 Val, không nhìn Test | 4 checkpoint metrics | validation_comparison.csv, task6a_summary.json, learning_curves.png |
| Lưu | Tái sử dụng, truy vết | Artifact, config, mapping | HF commit và checksum |

### 3. Thiết kế thực nghiệm
- Cùng manifest 25.032 ảnh; Train 17.527, Validation 2.499; Test 5.006 không đọc/đánh giá trong Task 6A.
- Seed 42, batch 32, 224×224 RGB uint8; rescaling [-1,1] trong graph.
- Augmentation: flip ngang, rotation .05, zoom .1, contrast .1; dropout .2.
- Frozen: 10 epoch tối đa, Adam 1e-3; fine-tuning: 8 epoch tối đa, Adam 1e-5; xét mở 30 layer cuối trừ BatchNorm; backbone gọi training=False.
- Categorical crossentropy, EarlyStopping patience 3 và ReduceLROnPlateau factor .3 patience 2; chọn checkpoint theo val_macro_f1.
- Huấn luyện mới từ ImageNet, không nối thêm epoch từ Task 5. Giữ buffer 1024; trộn metadata toàn cục trước decode/cache. Cache riêng tránh lẫn thứ tự cũ.
- Notebook so sánh config baseline ở commit cố định, kiểm tra checksum, mapping, manifest. Có cảnh báo nếu phiên bản thư viện khác nhau. Không thấy cảnh báo khác phiên bản trong output đối chiếu.
- GPU được TensorFlow liệt kê 2 thiết bị; không suy ra đã huấn luyện phân tán trên cả hai.

### 4. Audit và kết quả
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

### 5. Learning curve

![Loss và Accuracy khi xáo trộn dữ liệu](../../../images/v1/06-experiments/task6a_loss_accuracy.png)

*Loss và Accuracy khi xáo trộn dữ liệu*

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

### 6. Confusion matrix
Quan sát hai hình chuẩn hóa theo hàng: đường chéo rõ hơn, đặc biệt bánh mì, bánh pía, bún đậu mắm tôm, cá kho tộ, gỏi cuốn. Bánh đúc, hủ tiếu và một số nhóm bún vẫn khó hơn; ví dụ bánh đúc có nhầm sang bánh canh, các món bún vẫn có ô ngoài đường chéo. Đây là quan sát định tính, không suy ra số lượng chính xác từ màu. Task 7 sẽ phân tích từ CSV dự đoán trên Test.

### 7. Hạn chế và quyết định
- Một lần chạy mỗi cấu hình, cùng seed nhưng huấn luyện GPU có thể không tất định. Kết quả hỗ trợ giả thuyết shuffle, không chứng minh toàn bộ delta chỉ do shuffle hoặc bảo đảm lặp lại.
- Callback tự thích nghi theo Val nên quỹ đạo LR khác nhau là hệ quả của giao thức huấn luyện; không tuyên bố LR thực tế mọi epoch giống nhau.
- Audit chỉ đo cửa sổ metadata. Near-duplicate pHash chưa xác minh vẫn là hạn chế của bộ dữ liệu.
- Hai cảnh báo JPEG trong epoch đầu không gây lỗi huấn luyện.
- Chưa đánh giá Test; không chọn lại cấu hình sau khi xem Test.
- Chốt Task6A Fine-tuned cho nhánh CNN, không tuning thêm. Task6B chỉ so sánh nhóm đặc trưng SVM trên cache cũ; Task6C và Task7 dùng mô hình đã chốt trên Validation.
- Mục 1.4 cải tiến, 2.2 thực nghiệm, 2.3 phân tích, 2.4 baseline và 2.5 đối chứng được hỗ trợ; không quy đổi thành điểm đã đạt. Shuffle là cải tiến pipeline dữ liệu, không phải thuật toán lọc ảnh mới.

### 8. Bàn giao
- Repo: vchiendev/food_vn_classification
- Revision cuối: b341c0cfdc9dc233775605eba4581e42a90ab437
- RUN_ID: cadd6a035f32
- Remote: task6_outputs/dd1a08753f303050e45f/shuffle_ablation_v1/cadd6a035f32
- Checkpoint: fine_tuned_best.keras; kèm model_config.json, class_mapping.json, final_checksums.json.
- Frozen checkpoint riêng: 8b172bb054a71f7f64736691337d4c703fb6e63b
- HF: https://huggingface.co/vchiendev/food_vn_classification/tree/b341c0cfdc9dc233775605eba4581e42a90ab437/task6_outputs/dd1a08753f303050e45f/shuffle_ablation_v1/cadd6a035f32

### 9. Kiến thức vấn đáp cần nắm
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

### 10. Tiến độ
Task 6A hoàn thành theo output. Task 6B: A1 HSV, A2 HOG, A3 FFT, A4 HSV+HOG, tái dùng A5 HSV+HOG+FFT. Cùng RBF C=10, gamma='scale' (giá trị gamma có thể khác theo nhóm), fit scaler Train, cân bằng nhóm, chọn Macro-F1 Val. Task 6C thực hiện sau khi chốt nhánh truyền thống, không dùng Test để tune.


---

<a name="task6b"></a>

## BÁO CÁO TASK 6B – ABLATION STUDY ĐẶC TRƯNG HSV, HOG, FFT

**Ngày nghiệm thu:** 07/12/2026. **Trạng thái:** hoàn thành theo output notebook thực tế [task6b-feature-ablation.ipynb](../../../notebooks/v1/task6b-feature-ablation.ipynb) (19 cell). Task 6C chưa chạy. Mọi kết quả trong báo cáo này là Validation, không phải Test.

### 1. Mục tiêu và lý do

Task 4 đã xây dựng HSV (32), HOG (1764), FFT radial (16), ghép 1812 chiều để phân loại bằng SVM và kNN. Task 6B kiểm chứng khả năng phân loại của từng nhóm, giá trị bổ sung của HOG khi kết hợp HSV, và của FFT khi đã có HSV+HOG. Đây là thí nghiệm đối chứng cho mục 1.4, 2.4, 2.5 và minh chứng bảng biểu mục 3.3 của phiếu điểm; không đồng nghĩa tự động đạt toàn bộ điểm các mục này.

Lý do dùng cache: Task 4A đã trích xuất 25.032 ảnh, mất gần 50 phút; chỉ chọn các cột vector từ cache, không đọc ảnh hoặc tính lại đặc trưng. Không huấn luyện lại A5 vì đã có kết quả kiểm chứng từ Task 4B. Không thêm Canny descriptor, PCA, CLAHE, class_weight hoặc tuning vì không nằm trong phạm vi đã chốt.

### 2. Input và output

| Input | Nguồn |
|---|---|
| Manifest 25.032 ảnh, 30 lớp; mapping | Task 1, revision `221599cf222c9d2469d238e9fb0b39e017162604` |
| Train NPZ 17.527×1812 và Val NPZ 2.499×1812 (ba nhóm riêng) | Task 4A, revision `f21d848d0aa5090f43ff441bd1b33e557cf50176`, fingerprint `79b8f1ee0bf07b018212` |
| A5 metrics/config/predictions/checksums | Task 4B, revision `331c6539a1c1cf84b4cb19594657cf7cd117fefe`, model ID `067dd9af6c64286fa42e` |

| Output | Vai trò |
|---|---|
| `A1_pipeline.joblib` ... `A4_pipeline.joblib` | Pipeline SVM đã fit, đầu vào vector đầy đủ 1812; transformer chọn cột tương ứng |
| `A{1..4}_metrics.json`, `A{1..4}_predictions.csv`, `A{1..4}_confusion.csv`, `A{1..4}_checksums.json` | Đánh giá từng mô hình, nhật ký và checkpoint |
| `ablation_metrics.csv`, `ablation_comparison.png` | So sánh A1–A5 |
| `ablation_config.json`, `class_mapping.json`, `ablation_summary.json`, `artifact_checksums.json` | Tái lập, quyết định model và kiểm tra toàn vẹn |

### 3. Quy trình từng bước

| Bước | Tại sao thực hiện | Input | Output/Kết quả |
|---|---|---|---|
| 6B.1 | Đảm bảo không nhầm mẫu hoặc phiên bản | Manifest, NPZ, metadata, hash | Train (17527,1812), Val (2499,1812); checksum/order/labels OK |
| 6B.2 | Đối chứng công bằng và tái sử dụng A5 | Task4B config/metrics/predictions | Baseline A5 F1 0.3225811726, run ID riêng |
| 6B.3 | Chuẩn hóa nhất quán, tránh leakage | Các nhóm đặc trưng và nhãn Train | StandardScaler từng nhóm, trọng số 1/√d, SVC RBF C=10 gamma=scale |
| 6B.4 | Đo khả năng phân loại dựa vào màu | HSV 32 chiều | A1, F1 0.2058099087 |
| 6B.5 | Đo khả năng phân loại dựa vào gradient | HOG 1764 chiều | A2, F1 0.1757797300 |
| 6B.6 | Đo khả năng phân loại dựa vào phổ | FFT 16 chiều | A3, F1 0.1005596579 |
| 6B.7 | Tạo mốc không FFT | HSV+HOG 1796 chiều | A4, F1 0.2820397517 |
| 6B.8 | Đo mức tăng khi bổ sung FFT và chốt model | A1–A5, Validation predictions | A5 tốt nhất; delta FFT +0.040541421; upload final |

### 4. Lý thuyết và phương pháp

#### 4.1. Ba nhóm đặc trưng

- HSV: histogram riêng từng kênh H (16 bin), S (8), V (8), L1 từng kênh, ghép 32 chiều. Biểu diễn phân bố màu, không lưu vị trí màu. Liên hệ Lecture 02–03: biểu diễn ảnh và histogram.
- HOG: ảnh xám 128×128, cell 16×16, block 2×2, 9 hướng, L2-Hys. Có 8×8 cell, 7×7 block chồng lấp; 7×7×4×9=1764 chiều. Liên hệ Lecture 03: gradient và đạo hàm theo hai hướng. HOG dùng gradient, không đồng nhất với bản đồ Canny.
- FFT radial: ảnh xám 128×128, trừ trung bình, cửa sổ Hann, FFT2 với norm ortho, fftshift, log1p magnitude, bỏ DC, trung bình trên 16 vành bao phủ phổ vuông. Liên hệ Lecture 04: Fourier, magnitude, tần số thấp/cao. Không phải lọc ảnh vì không nhân mặt nạ rồi IFFT để tạo ảnh.

#### 4.2. StandardScaler, cân bằng nhóm và SVM

Với mỗi chiều đặc trưng, z=(x−μ)/σ; μ và σ chỉ được fit trên Train. StandardScaler xử lý chiều có phương sai bằng 0 theo quy tắc thư viện. Nhân từng nhóm với 1/√d để hạn chế nhóm nhiều chiều chi phối khoảng cách; chưa chứng minh trọng số này tối ưu. SVM sử dụng RBF K(x,y)=exp(−γ||x−y||²), C=10, gamma='scale', không PCA, không class_weight. Với gamma='scale', γ=1/(d·Var(X)) nên số gamma thay đổi theo cấu hình sau cân bằng nhóm. So sánh cùng quy tắc, không phải cố định gamma số thực. Không sử dụng Validation để fit scaler.

#### 4.3. Đánh giá

Accuracy = số dự đoán đúng / tổng mẫu. F1 từng lớp = 2PR/(P+R) khi mẫu số khác 0. Macro-Precision, Macro-Recall, Macro-F1 là trung bình qua 30 lớp (zero_division=0). Macro-F1 là tiêu chí chọn mô hình, hòa thì Accuracy rồi ID. Dùng cùng Validation 2.499 ảnh; không xem Test để chọn.

### 5. Kết quả thực tế

Nguồn: output cell 9, 11, 13, 15, 17 của notebook user gửi.

| ID | Nhóm | Chiều | Accuracy % | Macro-P % | Macro-R % | Macro-F1 % | Fit s | Predict s | Gamma thực tế |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | HSV | 32 | 21.8487 | 21.1311 | 20.8814 | 20.5810 | 27.8278 | 4.6392 | ≈1 |
| A2 | HOG | 1764 | 20.1281 | 18.0165 | 18.2315 | 17.5780 | 460.2104 | 84.9472 | ≈1 |
| A3 | FFT | 16 | 13.2053 | 11.6407 | 11.5411 | 10.0560 | 23.1073 | 4.2387 | ≈1 |
| A4 | HSV+HOG | 1796 | 30.3321 | 29.0565 | 28.8798 | 28.2040 | 437.3861 | 86.8541 | ≈0.5 |
| A5 | HSV+HOG+FFT | 1812 | 33.4534 | 33.0228 | 32.6366 | 32.2581 | 403.2814 | 83.5641 | Không ghi trong bảng |

A5 tái sử dụng metrics Task4B; metrics được tính lại từ dự đoán cùng nhãn Val và đối chiếu với bảng gốc. Tổng fit A1–A4 = 948.53 s (~15 phút 49 s). Tổng predict A1–A4 ~180.68 s. Các thời gian trên không gồm trích xuất ảnh, download/upload, phần chuẩn hóa riêng. Không coi đây là tốc độ ứng dụng end-to-end. Notebook chạy sklearn 1.6.1, NumPy 2.1.3, 4 logical CPUs.

### 6. Phân tích và kết luận

- HSV là đặc trưng riêng lẻ tốt nhất (20.5810% F1). Số chiều nhỏ nhưng màu sắc cung cấp tín hiệu hữu ích. Không suy ra HSV luôn tốt nhất trong mọi classifier.
- HOG 1764 chiều không vượt HSV. Ảnh món ăn đa dạng góc chụp, nền phức tạp, hình dáng biến thiên; đây là các giải thích khả dĩ, không được kiểm chứng độc lập. HOG vẫn có ích: A4−A1 = +7.623 điểm phần trăm F1.
- FFT riêng yếu nhất (10.0560%). Tổng hợp theo bán kính làm mất thông tin hướng và vị trí, phổ của các món có thể tương đồng. Nhưng khi thêm FFT vào HSV+HOG, A5−A4 = +4.0541421 điểm phần trăm F1, tương đương khoảng 14.38% tương đối so với A4. Accuracy tăng khoảng 3.12 điểm phần trăm. Đây là bằng chứng thực nghiệm về giá trị bổ sung của miền tần số trong pipeline đã chọn.
- Gamma thực tế khác nhau giữa cấu hình; không quy toàn bộ delta cho FFT một cách tuyệt đối. Chưa thử đầy đủ tổ hợp HSV+FFT/HOG+FFT, chưa nhiều seed, chưa kiểm định thống kê; không cần mở rộng theo phạm vi đồ án.
- Kết quả hình `task6b_ablation_comparison.png` trích từ output cell 17: A5 có cả Accuracy và F1 cao nhất, A3 thấp nhất. Không có ảnh món ăn trong biểu đồ này.

![So sánh năm cấu hình đặc trưng](../../../images/v1/06-experiments/task6b_ablation_comparison.png)

*So sánh năm cấu hình đặc trưng*


### 7. Nghiệm thu và nguồn kết quả

Output cuối: `TASK 6B PASSED | best: A5 | revision: 74db850e8aeac476492263ad8d3a8fd71a2f58d2 | RUN_ID: 590422e8ca48e84a2693`.

- A1 checkpoint: `97e5966236e63b7c1ff195a8114bfd35275a9b25`
- A2 checkpoint: `d24617059f67251e47c993e26fe7e97c70a0e8fe`
- A3 checkpoint: `05baa454c32ca95900c36a4640803ff1a0835300`
- A4 checkpoint: `76f47a603fc6e6c39f3569f8887d164fdafb167b`
- Final: [Hugging Face](https://huggingface.co/vchiendev/food_vn_classification/tree/74db850e8aeac476492263ad8d3a8fd71a2f58d2/task6_outputs/dd1a08753f303050e45f/feature_ablation_v1/590422e8ca48e84a2693)

Đã kiểm tra code/output và hình thực tế trong notebook. Không chạy lại trên Kaggle hoặc xác minh độc lập từng file từ HF. Không đánh giá Test trong Task6B.

### 8. Bàn giao Task 6C và Task 7

Khóa hai mô hình dựa Validation trước khi dùng Test:

| Nhánh | File | Revision | ID |
|---|---|---|---|
| Truyền thống A5 | `svm_pipeline.joblib` | `331c6539a1c1cf84b4cb19594657cf7cd117fefe` | `067dd9af6c64286fa42e` |
| CNN cải tiến | `fine_tuned_best.keras` | `b341c0cfdc9dc233775605eba4581e42a90ab437` | `cadd6a035f32` |

Task6C: 600 ảnh Test, 20/lớp, seed 42, 7 điều kiện: clean, brightness ×0.75/×0.5, Gaussian noise σ10/20, blur 3×3/7×7. Phép biến đổi trên RGB gốc, cả hai nhánh nhận cùng ảnh, resize theo pipeline baseline. Cùng trường nhiễu chuẩn theo path cho hai mức. Báo cáo độ thay đổi so với clean của cùng subset. Không fit/tune và không đổi model sau khi xem Test. Kernel ở độ phân giải gốc có mức ảnh hưởng khác nhau sau resize, ghi hạn chế. Task7 đánh giá đầy đủ 5006 ảnh Test sạch, không dùng kết quả robustness để lựa chọn lại. Gần trùng pHash chưa xác minh vẫn là hạn chế toàn đồ án.

### 9. Kiến thức vấn đáp cần nắm

1. **Ablation là gì?** Thay đổi hoặc loại một thành phần để đo mức thay đổi kết quả trong các điều kiện đối chứng.
2. **Vì sao có A1–A5?** A1–A3 đo từng nhóm, A4 làm mốc không FFT, A5 kiểm tra kết hợp đầy đủ.
3. **Vì sao không đọc lại ảnh?** Cache lưu riêng các descriptor đúng thứ tự đường dẫn/nhãn, chỉ chọn cột cần thiết.
4. **Input SVM A1 có phải 32 chiều không?** Transformer nhận vector đầy đủ 1812 chiều trong notebook rồi chọn 32 chiều; classifier thực sự fit trên 32 chiều.
5. **HSV mô tả gì?** Phân bố sắc màu, độ bão hòa, độ sáng; không giữ vị trí không gian.
6. **HOG có bao nhiêu chiều, vì sao?** 7×7 block ×4 cell ×9 bins =1764.
7. **HOG nhiều chiều sao F1 thấp hơn HSV?** Số chiều không đảm bảo tính phân biệt; gradient có thể nhạy góc chụp/nền. Đây là giả thuyết phù hợp kết quả, không phải chứng minh nhân quả.
8. **FFT radial làm gì?** Tổng hợp log-magnitude phổ theo 16 vành, mô tả phân bố tần số nhưng mất hướng và vị trí.
9. **FFT descriptor khác LPF/HPF?** Descriptor cho vector; lọc tần số cho ảnh sau IFFT.
10. **Vì sao Hann và bỏ DC?** Hann giảm gián đoạn biên, bỏ DC giảm phụ thuộc thành phần trung bình; Hann cũng làm yếu thông tin sát mép.
11. **FFT yếu riêng thì có vô ích không?** Không; A5 hơn A4 4.05 đpt F1, chứng minh giá trị bổ sung theo cấu hình thử.
12. **Delta FFT tính sao?** (0.3225811726−0.2820397517)×100 =4.0541 đpt, không phải 4.05% tương đối.
13. **Vì sao StandardScaler fit Train?** Tránh sử dụng thống kê Validation/Test để huấn luyện.
14. **Vì sao nhân 1/√d?** Hạn chế ưu thế về tổng đóng góp khoảng cách của nhóm nhiều chiều; không bảo đảm cân bằng thông tin tuyệt đối.
15. **Gamma scale có giống nhau không?** Cùng quy tắc nhưng phụ thuộc phương sai và số chiều sau transform; giá trị thực thay đổi.
16. **C=10 có tối ưu chưa?** Chưa, đây là cấu hình baseline giữ nhất quán.
17. **Vì sao Macro-F1?** Trung bình F1 theo lớp, tránh lớp nhiều mẫu chi phối hoàn toàn kết quả.
18. **Vì sao chốt A5?** Macro-F1 Validation cao nhất trong năm cấu hình đã thử; không chọn dựa Test.
19. **Tại sao không tune thêm?** Đồ án đã có baseline và bằng chứng đối chứng; ưu tiên robustness, đánh giá Test, demo và báo cáo.
20. **Kết quả đã chứng minh FFT tốt cho mọi bài toán chưa?** Không, chỉ trên split/cấu hình/seed hiện tại; gamma, tương tác nhóm và biến thiên dữ liệu là hạn chế.
21. **Tại sao Task6C dùng cùng 600 ảnh?** So sánh từng điều kiện theo cùng mẫu, tiết kiệm tài nguyên; không thay thế toàn Test.
22. **Robustness khác augmentation?** Robustness là đo mô hình cố định trên đầu vào suy giảm, augmentation tạo biến thiên trong huấn luyện.

**TASK 6B — COMPLETED.** Không huấn luyện lại A1–A5; tiếp theo Task 6C.


---

<a name="task6c"></a>

## BÁO CÁO TASK 6C – ROBUSTNESS

**Ngày nghiệm thu:** 07/12/2026. **Trạng thái:** hoàn thành theo output notebook [task6c-robustness.ipynb](../../../notebooks/v1/task6c-robustness.ipynb) (17 cell). Hai mô hình đã khóa theo Validation. Đánh giá 600 ảnh Test, không huấn luyện, không tuning. Chưa đánh giá toàn bộ Test. Nguồn: code và output notebook thực tế, nhất là cell 3, 5, 7, 10–15. Chưa tải độc lập artifact HF hoặc chạy lại trên Kaggle.

### 1. Mục tiêu và lý do

Đánh giá khả năng nhận dạng khi ảnh đầu vào thiếu sáng, có nhiễu hoặc mất chi tiết do mờ. Đây là minh chứng cho phiếu điểm 2.5 (robustness/ablation), 2.3 (phân tích), 3.3 (hình bảng), liên hệ Lecture 03 và 04. Task 3 minh họa phép xử lý trên ảnh, Task 6C đo tác động tới classifier đã khóa. Không dùng Test để lựa chọn mô hình hoặc điều chỉnh tiền xử lý.

### 2. Input, output và triển khai

| Bước | Lý do | Input | Output |
|---|---|---|---|
| 6C.1 | Khóa mô hình, tránh sai phiên bản | Manifest Task1, module Task2–4A, SVM Task4B, CNN Task6A, summary Task6B | Hai pipeline inference, mapping, checksum |
| 6C.2 | So sánh cùng mẫu, tiết kiệm tài nguyên | 5.006 Test sạch | 600 ảnh, 20/lớp, seed 42, sample_manifest.csv |
| 6C.3 | Mô phỏng điều kiện suy giảm | RGB gốc uint8, tham số cố định | 7 điều kiện; corruption_examples.png (ảnh Train) |
| 6C.4 | Đo chất lượng trên cùng ảnh | Hai model cố định, các biến thể ảnh | Predictions CSV, metrics JSON, thời gian từng nhánh |
| 6C.5 | Tổng hợp và tái lập | 14 dòng model-condition | robustness_metrics.csv, robustness_summary.json, confusion CSV, robustness_comparison.png, artifact_checksums.json |

Nguồn khóa: Task1 revision `221599cf222c9d2469d238e9fb0b39e017162604`; Task2 `7c2d70946feafc7cc26106607eaa8ef14a225e13`; Task3 `0439a75c9a8396140f0be750b1db86617eead954`; Task4A `f21d848d0aa5090f43ff441bd1b33e557cf50176`, fingerprint `79b8f1ee0bf07b018212`; SVM A5 Task4B `331c6539a1c1cf84b4cb19594657cf7cd117fefe`, model ID `067dd9af6c64286fa42e`; CNN fine-tuned Task6A `b341c0cfdc9dc233775605eba4581e42a90ab437`, run `cadd6a035f32`; lựa chọn A5 Task6B `74db850e8aeac476492263ad8d3a8fd71a2f58d2`, run `590422e8ca48e84a2693`.

### 3. Thiết kế và kiến thức môn học

![Các điều kiện suy giảm chất lượng ảnh](../../../images/v1/06-experiments/task6c_corruption_examples.png)

*Các điều kiện suy giảm chất lượng ảnh*


- Lấy đúng 20 ảnh mỗi lớp từ Test sau sort relative_path, bằng RNG seed 42, không dựa vào dự đoán. Cùng 600 ảnh ở cả bảy điều kiện; 4.200 đầu vào, 8.400 lượt dự đoán. Tập con cân bằng khác phân bố Test đầy đủ.
- Biến đổi trên RGB độ phân giải gốc rồi resize riêng theo pipeline huấn luyện. SVM extract_rgb (HSV 224, HOG/FFT 128), concat 1812 chiều, pipeline tự scale. CNN RGB 224, rescaling trong model, training=False; không augmentation khi inference.
- Thiếu sáng: g = round(alpha*f), alpha=.75/.5, clip [0,255]. Histogram V dịch về cường độ thấp; liên hệ intensity transformation.
- Nhiễu: g = clip(round(f + sigma*z)), z~N(0,1), sigma=10/20 trên thang 0–255. Seed riêng theo SHA256(seed|relative_path); dùng cùng trường z cho hai mức của một ảnh, cùng ảnh suy giảm cho hai model. Liên hệ gradient và thành phần tần số.
- Gaussian blur: kernel 3x3/7x7, sigmaX=0 (OpenCV tự suy ra), BORDER_REFLECT_101. Làm mờ suy giảm chi tiết tần số cao; liên hệ lọc miền không gian và tần số. Kernel trên độ phân giải gốc nên hiệu ứng sau resize phụ thuộc ảnh.
- Checks: identity clean; ảnh hằng 100 thành 50 khi alpha=.5; noise tái lập; blur giữ ảnh hằng; shape/dtype đúng. Output báo Corruption checks passed. Hai checkpoint kiểm chứng checksum/mapping/manifest, không fit.

### 4. Kết quả thực tế (600 ảnh mỗi điều kiện)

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


![Độ bền của CNN và SVM](../../../images/v1/06-experiments/task6c_robustness_comparison.png)

*Độ bền của CNN và SVM*

### 5. Phân tích

Thiếu sáng mạnh gây suy giảm lớn nhất cho cả hai model trong các điều kiện đã thử. SVM đúng 49/600, CNN đúng 401/600. SVM phụ thuộc vào histogram và đặc trưng phổ/gradient; CNN có biểu diễn học được phong phú hơn. Đây là giả thuyết giải thích, chưa có đối chứng riêng từng descriptor dưới nhiễu. Nhiễu Gaussian: SVM gần như giữ F1; CNN giảm rõ ở sigma20, nhưng vẫn đạt F1 tuyệt đối cao hơn. Không suy ra nhiễu cải thiện SVM từ +0.44 đpt trong một lần thử. Resize có thể giảm nhiễu; aggregation có thể giảm độ nhạy. Blur 7: SVM giảm 6.79 đpt, CNN giảm 0.03 đpt; không suy ra CNN luôn chống mờ vì mức blur phụ thuộc kích thước ảnh gốc. CNN có accuracy giống nhau ở clean, blur3, blur7 nhưng Macro-F1 khác, tức phân bố lỗi có thể thay đổi.

### 6. Thời gian và giới hạn

Output: GPU nhìn thấy hai thiết bị, TensorFlow 2.21.0. Clean branch_seconds SVM 27.948334 giây và CNN 6.386159 giây/600 ảnh. SVM gồm trích descriptor và predict; CNN gồm resize, forward và xếp hạng; cả hai không gồm decode/biến đổi chung. Đây là batch 32, phần cứng khác nhau, không phải latency end-to-end một ảnh. Task7 đo riêng.

Hạn chế: subset cân bằng 600 ảnh, một seed và mức suy giảm giả lập; không có khoảng tin cậy, không đại diện mọi điều kiện chụp. 600 ảnh nằm trong 5.006 Test, không phải bộ đánh giá độc lập thứ hai. pHash chưa xác minh; leakage gần trùng vẫn có thể tồn tại. Không tune theo kết quả Test. Không thêm CLAHE/Gaussian vào pipeline để cải thiện dựa trên Test. Thử class_weight/CLAHE đối chứng Validation là tùy chọn đã bỏ để tập trung hoàn thiện đồ án.

### 7. Artifact và kết luận

Revision `6628d2a09534eb3b718dc34a52e761935ebc3a3e`, RUN_ID `980cf0a2547afc2e7734`.
https://huggingface.co/vchiendev/food_vn_classification/tree/6628d2a09534eb3b718dc34a52e761935ebc3a3e/task6_outputs/dd1a08753f303050e45f/robustness_v1/980cf0a2547afc2e7734

Notebook báo TASK 6C PASSED; 14 dòng metrics, mỗi dòng n=600; confusion mỗi điều kiện được kiểm tra tổng 600; checksum trước upload. Hình minh họa chứa ảnh Train lưu local mặc định. Chốt SVM A5 và CNN Task6A theo Val trước khi xem Test; không đổi. Task 6 hoàn thành theo phạm vi điều chỉnh. Task7 full Test sạch 5.006, thêm kNN đối chứng phụ từ cache; metrics, per-class, lỗi, top-3, latency end-to-end.

### 8. Kiến thức vấn đáp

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

---

[← Task 5](task5_mobilenet.md) · [Task 7 →](task7_evaluation.md) · [Mục lục báo cáo](../../bao_cao.md)
