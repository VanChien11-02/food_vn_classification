# BÁO CÁO TASK 6B – ABLATION STUDY ĐẶC TRƯNG HSV, HOG, FFT

**Ngày nghiệm thu:** 07/12/2026. **Trạng thái:** hoàn thành theo output notebook thực tế `task6b-feature-ablation.ipynb` (19 cell). Task 6C chưa chạy. Mọi kết quả trong báo cáo này là Validation, không phải Test.

## 1. Mục tiêu và lý do

Task 4 đã xây dựng HSV (32), HOG (1764), FFT radial (16), ghép 1812 chiều để phân loại bằng SVM và kNN. Task 6B kiểm chứng khả năng phân loại của từng nhóm, giá trị bổ sung của HOG khi kết hợp HSV, và của FFT khi đã có HSV+HOG. Đây là thí nghiệm đối chứng cho mục 1.4, 2.4, 2.5 và minh chứng bảng biểu mục 3.3 của phiếu điểm; không đồng nghĩa tự động đạt toàn bộ điểm các mục này.

Lý do dùng cache: Task 4A đã trích xuất 25.032 ảnh, mất gần 50 phút; chỉ chọn các cột vector từ cache, không đọc ảnh hoặc tính lại đặc trưng. Không huấn luyện lại A5 vì đã có kết quả kiểm chứng từ Task 4B. Không thêm Canny descriptor, PCA, CLAHE, class_weight hoặc tuning vì không nằm trong phạm vi đã chốt.

## 2. Input và output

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

## 3. Quy trình từng bước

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

## 4. Lý thuyết và phương pháp

### 4.1. Ba nhóm đặc trưng

- HSV: histogram riêng từng kênh H (16 bin), S (8), V (8), L1 từng kênh, ghép 32 chiều. Biểu diễn phân bố màu, không lưu vị trí màu. Liên hệ Lecture 02–03: biểu diễn ảnh và histogram.
- HOG: ảnh xám 128×128, cell 16×16, block 2×2, 9 hướng, L2-Hys. Có 8×8 cell, 7×7 block chồng lấp; 7×7×4×9=1764 chiều. Liên hệ Lecture 03: gradient và đạo hàm theo hai hướng. HOG dùng gradient, không đồng nhất với bản đồ Canny.
- FFT radial: ảnh xám 128×128, trừ trung bình, cửa sổ Hann, FFT2 với norm ortho, fftshift, log1p magnitude, bỏ DC, trung bình trên 16 vành bao phủ phổ vuông. Liên hệ Lecture 04: Fourier, magnitude, tần số thấp/cao. Không phải lọc ảnh vì không nhân mặt nạ rồi IFFT để tạo ảnh.

### 4.2. StandardScaler, cân bằng nhóm và SVM

Với mỗi chiều đặc trưng, z=(x−μ)/σ; μ và σ chỉ được fit trên Train. StandardScaler xử lý chiều có phương sai bằng 0 theo quy tắc thư viện. Nhân từng nhóm với 1/√d để hạn chế nhóm nhiều chiều chi phối khoảng cách; chưa chứng minh trọng số này tối ưu. SVM sử dụng RBF K(x,y)=exp(−γ||x−y||²), C=10, gamma='scale', không PCA, không class_weight. Với gamma='scale', γ=1/(d·Var(X)) nên số gamma thay đổi theo cấu hình sau cân bằng nhóm. So sánh cùng quy tắc, không phải cố định gamma số thực. Không sử dụng Validation để fit scaler.

### 4.3. Đánh giá

Accuracy = số dự đoán đúng / tổng mẫu. F1 từng lớp = 2PR/(P+R) khi mẫu số khác 0. Macro-Precision, Macro-Recall, Macro-F1 là trung bình qua 30 lớp (zero_division=0). Macro-F1 là tiêu chí chọn mô hình, hòa thì Accuracy rồi ID. Dùng cùng Validation 2.499 ảnh; không xem Test để chọn.

## 5. Kết quả thực tế

Nguồn: output cell 9, 11, 13, 15, 17 của notebook user gửi.

| ID | Nhóm | Chiều | Accuracy % | Macro-P % | Macro-R % | Macro-F1 % | Fit s | Predict s | Gamma thực tế |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | HSV | 32 | 21.8487 | 21.1311 | 20.8814 | 20.5810 | 27.8278 | 4.6392 | ≈1 |
| A2 | HOG | 1764 | 20.1281 | 18.0165 | 18.2315 | 17.5780 | 460.2104 | 84.9472 | ≈1 |
| A3 | FFT | 16 | 13.2053 | 11.6407 | 11.5411 | 10.0560 | 23.1073 | 4.2387 | ≈1 |
| A4 | HSV+HOG | 1796 | 30.3321 | 29.0565 | 28.8798 | 28.2040 | 437.3861 | 86.8541 | ≈0.5 |
| A5 | HSV+HOG+FFT | 1812 | 33.4534 | 33.0228 | 32.6366 | 32.2581 | 403.2814 | 83.5641 | Không ghi trong bảng |

A5 tái sử dụng metrics Task4B; metrics được tính lại từ dự đoán cùng nhãn Val và đối chiếu với bảng gốc. Tổng fit A1–A4 = 948.53 s (~15 phút 49 s). Tổng predict A1–A4 ~180.68 s. Các thời gian trên không gồm trích xuất ảnh, download/upload, phần chuẩn hóa riêng. Không coi đây là tốc độ ứng dụng end-to-end. Notebook chạy sklearn 1.6.1, NumPy 2.1.3, 4 logical CPUs.

## 6. Phân tích và kết luận

- HSV là đặc trưng riêng lẻ tốt nhất (20.5810% F1). Số chiều nhỏ nhưng màu sắc cung cấp tín hiệu hữu ích. Không suy ra HSV luôn tốt nhất trong mọi classifier.
- HOG 1764 chiều không vượt HSV. Ảnh món ăn đa dạng góc chụp, nền phức tạp, hình dáng biến thiên; đây là các giải thích khả dĩ, không được kiểm chứng độc lập. HOG vẫn có ích: A4−A1 = +7.623 điểm phần trăm F1.
- FFT riêng yếu nhất (10.0560%). Tổng hợp theo bán kính làm mất thông tin hướng và vị trí, phổ của các món có thể tương đồng. Nhưng khi thêm FFT vào HSV+HOG, A5−A4 = +4.0541421 điểm phần trăm F1, tương đương khoảng 14.38% tương đối so với A4. Accuracy tăng khoảng 3.12 điểm phần trăm. Đây là bằng chứng thực nghiệm về giá trị bổ sung của miền tần số trong pipeline đã chọn.
- Gamma thực tế khác nhau giữa cấu hình; không quy toàn bộ delta cho FFT một cách tuyệt đối. Chưa thử đầy đủ tổ hợp HSV+FFT/HOG+FFT, chưa nhiều seed, chưa kiểm định thống kê; không cần mở rộng theo phạm vi đồ án.
- Kết quả hình `task6b_ablation_comparison.png` trích từ output cell 17: A5 có cả Accuracy và F1 cao nhất, A3 thấp nhất. Không có ảnh món ăn trong biểu đồ này.

## 7. Nghiệm thu và nguồn kết quả

Output cuối: `TASK 6B PASSED | best: A5 | revision: 74db850e8aeac476492263ad8d3a8fd71a2f58d2 | RUN_ID: 590422e8ca48e84a2693`.

- A1 checkpoint: `97e5966236e63b7c1ff195a8114bfd35275a9b25`
- A2 checkpoint: `d24617059f67251e47c993e26fe7e97c70a0e8fe`
- A3 checkpoint: `05baa454c32ca95900c36a4640803ff1a0835300`
- A4 checkpoint: `76f47a603fc6e6c39f3569f8887d164fdafb167b`
- Final: [Hugging Face](https://huggingface.co/vchiendev/food_vn_classification/tree/74db850e8aeac476492263ad8d3a8fd71a2f58d2/task6_outputs/dd1a08753f303050e45f/feature_ablation_v1/590422e8ca48e84a2693)

Đã kiểm tra code/output và hình thực tế trong notebook. Không chạy lại trên Kaggle hoặc xác minh độc lập từng file từ HF. Không đánh giá Test trong Task6B.

## 8. Bàn giao Task 6C và Task 7

Khóa hai mô hình dựa Validation trước khi dùng Test:

| Nhánh | File | Revision | ID |
|---|---|---|---|
| Truyền thống A5 | `svm_pipeline.joblib` | `331c6539a1c1cf84b4cb19594657cf7cd117fefe` | `067dd9af6c64286fa42e` |
| CNN cải tiến | `fine_tuned_best.keras` | `b341c0cfdc9dc233775605eba4581e42a90ab437` | `cadd6a035f32` |

Task6C: 600 ảnh Test, 20/lớp, seed 42, 7 điều kiện: clean, brightness ×0.75/×0.5, Gaussian noise σ10/20, blur 3×3/7×7. Phép biến đổi trên RGB gốc, cả hai nhánh nhận cùng ảnh, resize theo pipeline baseline. Cùng trường nhiễu chuẩn theo path cho hai mức. Báo cáo độ thay đổi so với clean của cùng subset. Không fit/tune và không đổi model sau khi xem Test. Kernel ở độ phân giải gốc có mức ảnh hưởng khác nhau sau resize, ghi hạn chế. Task7 đánh giá đầy đủ 5006 ảnh Test sạch, không dùng kết quả robustness để lựa chọn lại. Gần trùng pHash chưa xác minh vẫn là hạn chế toàn đồ án.

## 9. Kiến thức vấn đáp cần nắm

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
