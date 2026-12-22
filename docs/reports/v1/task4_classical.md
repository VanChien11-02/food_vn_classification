# V1 · Task 4 — Trích đặc trưng, huấn luyện SVM và kNN

[Mục lục báo cáo](../../bao_cao.md) · [task4a-feature-extraction](../../../notebooks/v1/task4a-feature-extraction.ipynb) · [task4b-model-training](../../../notebooks/v1/task4b-model-training.ipynb)

**Trạng thái:** Hoàn thành Task 4A và 4B (bước 4.1–4.8), ngày 07/12/2026. Phần 4A được giữ lại; phần 4B bên dưới cập nhật kết quả thực tế.  
**Nguồn kết quả:** [task4a-feature-extraction.ipynb](../../../notebooks/v1/task4a-feature-extraction.ipynb), 13 cell, do người thực hiện chạy trên Kaggle. Đánh giá dựa trên code, console và hình minh họa trong notebook; chưa tải lại độc lập các NPZ từ Hugging Face hoặc chạy lại trích xuất toàn dataset.

## 1. Mục tiêu và liên hệ đồ án

Chuyển mỗi ảnh món ăn thành ba nhóm đặc trưng cố định, phục vụ phân loại 30 lớp bằng SVM/kNN. Kết hợp kiến thức biểu diễn ảnh, histogram, gradient và Fourier đã học và minh họa ở Task 2–3. Giảm chi phí thực nghiệm bằng cache dùng chung, không phải đọc lại ảnh khi thay đổi classifier.

Giữ nguyên manifest Task 1 đã loại 104 tệp SHA256; 25.032 ảnh, 30 lớp, split Train/Val/Test = 17.527/2.499/5.006. Các ứng viên pHash chưa xác minh vẫn là hạn chế kế thừa. Không dùng Test để chọn tham số.

## 2. Input, output và lý do từng bước

| Bước | Lý do | Input | Phương pháp | Output |
|---|---|---|---|---|
| 4.1 | Đảm bảo dùng đúng phiên bản dữ liệu | Manifest, mapping và module Task 2–3 | Tải revision cố định, kiểm tra SHA256 module/manifest, dựng đường dẫn từ relative_path | Manifest 25.032 ảnh, 30 lớp |
| 4.2 | Mô tả phân bố màu | RGB 224×224 | HSV, H 16 + S 8 + V 8 bins, L1 mỗi kênh | HSV float32[32] |
| 4.3 | Mô tả cấu trúc và hướng gradient | Gray 128×128 | HOG, cell 16×16, block 2×2, 9 hướng, L2-Hys | HOG float32[1764] |
| 4.4 | Bổ sung mô tả miền tần số | Gray 128×128 | Demean, Hann 2D, FFT, shift, log-magnitude, 16 vành | FFT float32[16] |
| 4.5 | Tái sử dụng đặc trưng, kiểm chứng thứ tự dữ liệu | Tất cả ảnh trong manifest | Trích xuất theo split, NPZ nén, metadata/checksum, checkpoint HF | 3 NPZ, config, module, summary |

Resize hai kích thước trực tiếp từ ảnh gốc; không áp dụng Gaussian, CLAHE, Canny mặc định (quyết định Task 3). Không fit scaler ở Task 4A. Mỗi ảnh trong bước trích xuất được đọc một lần; 5 ảnh minh họa đọc riêng.

## 3. Nguyên lý và cấu hình thực tế

### 3.1 HSV

Histogram biên từng kênh (không phải joint histogram). H ∈ [0,180), S,V ∈ [0,256) theo OpenCV ảnh 8-bit. Mỗi histogram chuẩn hóa L1, tổng mỗi kênh bằng 1, vector ghép có tổng 3. Kích thước 16+8+8=32. Mất thông tin vị trí và tương quan đồng thời giữa các kênh; HSV không bất biến tuyệt đối trước ánh sáng.

### 3.2 HOG

scikit-image `hog`: 9 orientations không dấu, pixels_per_cell=(16,16), cells_per_block=(2,2), block_norm='L2-Hys', transform_sqrt=False. Ảnh 128×128 cho 8×8 cell, 7×7 block trượt, 4 cell/block và 9 bins/cell:

$$D_{HOG}=7\times7\times4\times9=1764.$$

Gradient được tính nội bộ HOG; Sobel Task 3 minh họa nền tảng đạo hàm, không phải khẳng định scikit-image dùng kernel Sobel. Ảnh HOG trực quan không phải vector classifier. HOG có thể nhạy góc chụp và bố cục, chứa cả đặc trưng nền.

### 3.3 FFT radial descriptor

Grayscale 128×128; trừ mean, nhân cửa sổ Hann 2D; FFT2 `norm='ortho'`, fftshift, log1p(abs(F)). Dùng lưới `fftfreq` theo chu kỳ/pixel, bán kính từ 0 đến sqrt(0,5), gồm cả góc phổ vuông; bỏ DC chính xác tại tâm. Chia 16 vành đều và lấy **trung bình log-magnitude** từng vành (không gọi là năng lượng phổ). Hann hạn chế gián đoạn biên nhưng làm yếu vùng sát mép; radial pooling bỏ pha/hướng. Descriptor không phải lọc ảnh FFT.

Tổng vector HSV | HOG | FFT = 32+1764+16=1812 chiều. HOG chiếm 97,35% số chiều, cần xem xét cân bằng nhóm trong 4B.

## 4. Kết quả thực nghiệm

| Split | Số mẫu | Shape HSV | Shape HOG | Shape FFT | Thời gian trích xuất (s) | Ảnh/s | NPZ (MiB) |
|---|---:|---|---|---|---:|---:|---:|
| Train | 17.527 | 17527×32 | 17527×1764 | 17527×16 | 2100,41 | 8,34 | 97,01 |
| Val | 2.499 | 2499×32 | 2499×1764 | 2499×16 | 283,67 | 8,81 | 13,85 |
| Test | 5.006 | 5006×32 | 5006×1764 | 5006×16 | 578,28 | 8,66 | 27,72 |
| Tổng | 25.032 | | | | 2962,35 | 8,45 | 138,58 |

Tổng khoảng 49 phút 22 giây, không bao gồm tải cache, nén và upload. Tổng dung lượng cộng từ giá trị MiB đã làm tròn trong console. Ma trận float32 chưa nén có 45.357.984 phần tử, 181.431.936 byte (~173 MiB), chưa tính metadata.

Kiểm chứng đã đạt theo notebook: hash NPZ, shape/dtype, hữu hạn, không âm, L1 của histogram từng kênh, y int64, thứ tự relative_path, nhãn và image_sha256 khớp manifest. Ảnh hằng số cho HOG/FFT bằng 0. Hai cảnh báo JPEG byte dư thừa (229 và 9 byte) không ngăn quá trình trích xuất; không có ảnh bị bỏ qua. Không đánh giá Test.

## 5. Nhận xét hình minh chứng

![Đặc trưng HSV, HOG và FFT](../../../images/v1/04-classical/task4a_feature_examples.png)

*Đặc trưng HSV, HOG và FFT*


Hình `task4a_feature_examples.png` trích từ output notebook: 5 ảnh Train Task 3 (bánh mì, bún bò Huế, cơm tấm, bánh xèo, gỏi cuốn); các cột RGB, HSV32, gray128, HOG visualization và FFT16.

- HSV: bánh mì có bin Hue nổi bật ở vùng đỏ-cam/vàng; ảnh gỏi cuốn có bin saturation thấp rất lớn; cơm tấm chứa cả vùng ít bão hòa và sáng. Histogram phản ánh cả nền, không phải phân đoạn món.
- HOG: quan sát cấu trúc vỏ bánh, viền bát bún và các cuốn gỏi xếp hàng. HOG mô tả gradient cục bộ, không đảm bảo phân biệt được toàn bộ món.
- FFT: năm đường đều giảm nhìn chung từ tần số thấp đến cao, một số vành cuối tăng nhẹ. Không kết luận riêng FFT tốt/xấu về nhận dạng khi chưa chạy ablation.

Năm ảnh chỉ là minh họa, không đại diện thống kê cho toàn bộ lớp. Chưa có Accuracy, Macro-F1 hay confusion matrix của classifier trong Task 4A.

## 6. Cache và khả năng tái lập

Repository: `vchiendev/food_vn_classification` (model repo). Cache key `dd1a08753f303050e45f`. Feature fingerprint `79b8f1ee0bf07b018212`.

Revision Task 1: `221599cf222c9d2469d238e9fb0b39e017162604`. Task 2: `7c2d70946feafc7cc26106607eaa8ef14a225e13`. Task 3: `0439a75c9a8396140f0be750b1db86617eead954`. Task 4A: `f21d848d0aa5090f43ff441bd1b33e557cf50176`.

[Cache Task 4A tại commit cố định](https://huggingface.co/vchiendev/food_vn_classification/tree/f21d848d0aa5090f43ff441bd1b33e557cf50176/task4_outputs/dd1a08753f303050e45f/features_v1/79b8f1ee0bf07b018212).

Mỗi NPZ có `hsv`, `hog`, `fft`, `y`, `relative_path`, `image_sha256`; thứ tự theo relative_path trong từng split. Metadata có checksum, số hàng, thời gian. Checkpoint sau mỗi split giúp tránh chạy lại ~50 phút. Hình không upload mặc định; cần xác nhận giấy phép dataset trước khi công khai ảnh.

## 7. Bàn giao Task 4B (ghi nhận thiết kế trước khi chạy; kết quả thực tế ở mục 11–15)

Notebook [task4b-model-training.ipynb](../../../notebooks/v1/task4b-model-training.ipynb) nạp Train và Validation tại revision 4A, kiểm tra checksum và đối chiếu manifest, không cần dataset ảnh, không tải Test NPZ. Fit StandardScaler theo từng nhóm chỉ trên Train, cân bằng 1/sqrt(d), tùy chọn PCA sau đó. SVM RBF C=10, gamma=scale, probability=False; kNN k=5, uniform, Euclidean. Benchmark 3.000 Train phân tầng với seed 42; dùng Val để ghi metrics. Ước lượng chi phí full SVC bằng t_subset×(N_full/N_subset)^2 chỉ là heuristic, không phải thời gian đảm bảo hay timeout. Mặc định ngân sách dự kiến 900 s cho fit SVM; nếu vượt thử PCA128, nếu vẫn vượt chọn LinearSVC + PCA128. Có tùy chọn MODE thủ công. Cả hai mô hình cuối cùng fit toàn bộ 17.527 Train, dùng chung phép biến đổi; không giảm số ảnh. Ghi rõ fallback nếu áp dụng. Không tune thêm C/k hay ablation ở 4B.

Output: pipeline joblib đã fit (nhận vector 1812 chiều thô), mapping, model config, benchmark/validation metrics, predictions, classification reports, confusion matrices và checksum. Thời gian dự đoán classifier và pipeline được ghi riêng, chưa bao gồm đọc ảnh/trích xuất descriptor. Lưu cả hai mô hình, ghi model tốt hơn trên Val theo Macro-F1; chưa kết luận trên Test. Task 6 dùng cache để làm ablation; Task 7 mới đánh giá Test.

Kiểm thử cục bộ notebook 4B: cú pháp 16 cell, preprocessing, benchmark, huấn luyện, lưu/load pipeline, metrics, confusion matrices và tạo artifact với 420 mẫu Train và 120 Val giả lập, 30 lớp, 1812 chiều; cả RBF full, RBF PCA128 và LinearSVC PCA128 chạy được. Tại thời điểm chuẩn bị 4B, kiểm thử giả lập chưa bao gồm tải HF thực tế; kết quả thực tế sau khi người thực hiện chạy Kaggle được cập nhật ở mục 11–15. Kết quả giả lập không phải kết quả đồ án.

## 8. Liên hệ bài giảng và phiếu điểm

- Lecture 02: biểu diễn RGB/gray, sampling và ảnh hưởng resize.
- Lecture 03: histogram, gradient, biến đổi cường độ, lọc không gian; liên hệ HOG.
- Lecture 04: DFT/FFT, magnitude, phase và biểu diễn tần số; radial descriptor là ứng dụng mở rộng.
- OpenCV: đọc/chuyển màu/resize. HOG, SVM, kNN, PCA là kiến thức bổ sung cho Recognition, không tự nhận đã được dạy đầy đủ trong slide.
- Phiếu điểm: 1.3 kỹ thuật chính, 1.1 phân tích bài toán, 3.3 hình minh chứng, nền tảng cho 2.2–2.5 (thực nghiệm, phân tích, baseline, ablation). Không quy toàn bộ số điểm các mục này cho Task 4A khi chưa huấn luyện.

## 9. Kiến thức vấn đáp cần nắm

1. **Descriptor là gì?** Hàm biến ảnh thành vector số có kích thước cố định để mô tả đặc điểm phục vụ nhận dạng.
2. **Tại sao kết hợp HSV, HOG, FFT?** Mô tả màu, hướng gradient, phân bố tần số; khả năng bổ sung cần ablation kiểm chứng.
3. **HSV 32 chiều từ đâu?** 16 H + 8 S + 8 V; histogram riêng, không phải 16×8×8 bins chung.
4. **Tổng histogram HSV bằng mấy?** Từng kênh bằng 1, vector ghép bằng 3.
5. **HOG 1764 chiều?** 7×7 block × 4 cell × 9 hướng.
6. **HOG khác Canny?** HOG là vector thống kê gradient; Canny là bản đồ biên.
7. **L2-Hys?** Chuẩn hóa L2, giới hạn giá trị lớn rồi chuẩn hóa lại.
8. **DFT và FFT?** DFT là phép biến đổi, FFT là thuật toán tính DFT hiệu quả.
9. **Tại sao trừ mean và loại DC?** Giảm ảnh hưởng thành phần sáng trung bình; Hann có thể sinh lại DC nên loại đúng tâm phổ sau FFT.
10. **Hann làm gì?** Hạn chế gián đoạn biên và spectral leakage, đánh đổi thông tin sát mép.
11. **Log-magnitude để làm gì?** Nén dải động phổ, giảm lấn át của hệ số lớn.
12. **FFT radial có phải năng lượng không?** Không, ở đây lấy trung bình log-magnitude, không bình phương magnitude.
13. **Radial pooling mất thông tin gì?** Hướng tần số, pha và thông tin vị trí.
14. **Tại sao không dùng CLAHE mặc định?** Chưa có bằng chứng cải thiện phân loại; giữ baseline đơn giản.
15. **Tại sao cache?** Tách chi phí trích xuất ~49 phút khỏi thử mô hình; bảo đảm tái lập bằng fingerprint và checksum.
16. **Test đã trích xuất có leakage không?** Phép trích xuất cố định từng ảnh không học tham số từ Test; không được fit hoặc chọn mô hình dựa trên Test. Nguy cơ near duplicate vẫn tồn tại.
17. **StandardScaler?** Chuẩn hóa mean/std từng chiều, fit Train.
18. **Vì sao cân bằng 1/sqrt(d)?** Giảm chi phối của nhóm nhiều chiều lên khoảng cách Euclidean; chưa chứng minh tối ưu.
19. **SVM RBF?** Margin lớn, kernel exp(-gamma||x-z||²) biểu diễn quan hệ phi tuyến.
20. **C và gamma?** C điều chỉnh phạt lỗi, gamma ảnh hưởng phạm vi kernel.
21. **PCA?** Chiếu theo hướng phương sai lớn, giảm chiều, có thể mất thông tin phân biệt.
22. **SVM RBF và LinearSVC?** Khác ranh giới và cách tối ưu; không đánh đồng nếu dùng fallback.
23. **kNN?** Bỏ phiếu nhãn của k vector gần nhất; ít chi phí fit nhưng predict cần tính khoảng cách.
24. **Macro-F1?** Trung bình F1 các lớp với trọng số bằng nhau, thích hợp khi mất cân bằng.
25. **Task 4A đã chứng minh classifier nhận dạng tốt chưa?** Chưa. Đã chứng minh tạo đúng vector và cache; cần 4B, ablation và đánh giá độc lập mới kết luận.

## 10. Nghiệm thu Task 4A

Đủ 25.032 mẫu, đúng kích thước, dữ liệu hữu hạn, metadata khớp; cache đã lưu. Không chạy lại. Task 4B đã hoàn thành theo phần sau.

## 11. Task 4B – Mục tiêu, input/output

Nguồn: [task4b-model-training.ipynb](../../../notebooks/v1/task4b-model-training.ipynb) (16 cell, output thực tế Kaggle). Không tải Test NPZ hoặc ảnh gốc. Không thay đổi manifest.

| Bước | Lý do | Input | Phương pháp | Output |
|---|---|---|---|---|
| 4.6a | Đúng dữ liệu và thứ tự mẫu | NPZ Train/Val, manifest, mapping | Kiểm tra checksum và nhãn | X_train (17527,1812), X_val (2499,1812) |
| 4.6b | Giảm khác biệt thang đo và số chiều | HSV/HOG/FFT | StandardScaler từng nhóm, nhân 1/sqrt(d) | Ma trận chuẩn hóa |
| 4.7a | Kiểm soát thời gian | 3000 Train phân tầng | Benchmark RBF, ước lượng bậc hai | Chọn rbf_full |
| 4.7b | Xây classifier so sánh | Toàn bộ Train đã chuẩn hóa | SVC RBF C=10 gamma=scale; kNN k=5 Euclidean uniform | Hai pipeline joblib |
| 4.8 | Đánh giá trước khi dùng Test | 2499 Validation | Accuracy, macro metrics, confusion matrix, timing, kiểm tra nạp lại | CSV/JSON/PNG, model config và HF commit |

## 12. Cấu hình và kết quả

StandardScaler fit trên Train; benchmark fit trên subset Train. Trọng số HSV=0,1767767; HOG=0,0238095; FFT=0,25. Không PCA, không class_weight, không xác suất SVC (probability=False). Hai classifier dùng chung feature space. SVC dùng one-vs-one nội bộ, decision_function_shape='ovr' chỉ định dạng điểm đầu ra. kNN dùng brute, uniform, Euclidean. Seed 42; 2 threads, môi trường sklearn 1.6.1, NumPy 2.1.3. 

### Benchmark

3000 Train: fit 11,466527 s, predict Validation 14,054905 s, Accuracy 24,4898%, Macro-F1 23,0030%. Ước lượng fit toàn bộ 391,385346 s; thực tế 403,281427 s (cao hơn khoảng 3,04%). Dưới ngân sách 900 s nên chọn rbf_full. Ngân sách là heuristic, không phải timeout.

| Metric Validation | SVM | kNN |
|---|---:|---:|
| Accuracy | 0.334534 | 0.173269 |
| Macro-Precision | 0.330228 | 0.222778 |
| Macro-Recall | 0.326366 | 0.167820 |
| Macro-F1 | 0.322581 | 0.168100 |
| Đúng / 2499 | 836 | 433 |
| Fit classifier (s) | 403.281427 | 0.016229 |
| Predict trên vector đã xử lý (s) | 83.564119 | 3.502395 |
| Predict ms/ảnh (batch Val) | 33.439023 | 1.401519 |
| Pipeline predict 100 ảnh (ms/ảnh) | 33.404248 | 1.663830 |

Preprocessing chung khoảng 0,6 s. SVM hơn kNN 15,4481 điểm phần trăm Macro-F1. Chọn SVM làm đại diện nhánh truyền thống. Accuracy còn thấp đối với ứng dụng thực tế, nhưng có giá trị làm baseline; mốc ngẫu nhiên đều 1/30=3,33% chỉ là kỳ vọng lý thuyết. Thời gian chưa gồm đọc ảnh và descriptor. Không dùng Test để chọn mô hình.

### Phân tích Confusion Matrix

![Ma trận nhầm lẫn SVM trên Validation](../../../images/v1/04-classical/svm_confusion.png)

*Ma trận nhầm lẫn SVM trên Validation*

![Ma trận nhầm lẫn kNN trên Validation](../../../images/v1/04-classical/knn_confusion.png)

*Ma trận nhầm lẫn kNN trên Validation*


Hai hình chuẩn hóa theo hàng; ô đường chéo biểu diễn recall từng lớp. Quan sát hình SVM thấy cá kho tộ, bánh mì, bánh tráng nướng, bánh xèo có đường chéo khá rõ. Bánh đúc, bánh bột lọc, cao lầu và các món nước có nhiều sai sót; bún riêu có nhầm sang bún bò Huế. kNN có đường chéo nhìn chung nhạt hơn. Đây là nhận xét định tính từ ảnh, không phải số liệu từng cặp. Cần đọc CSV dự đoán ở Task 7 để thống kê chính xác. Giả thuyết: HSV mất vị trí, HOG nhạy góc chụp, FFT radial mất hướng và pha, nền ảnh ảnh hưởng, tương đồng liên lớp. Chưa xác định đóng góp riêng của các descriptor (Task 6).

## 13. Artifact và bàn giao

- Task4A revision `f21d848d0aa5090f43ff441bd1b33e557cf50176`, fingerprint `79b8f1ee0bf07b018212`.
- Task4B revision `331c6539a1c1cf84b4cb19594657cf7cd117fefe`, model ID `067dd9af6c64286fa42e`.
- [Thư mục models](https://huggingface.co/vchiendev/food_vn_classification/tree/331c6539a1c1cf84b4cb19594657cf7cd117fefe/task4_outputs/dd1a08753f303050e45f/models_v1/79b8f1ee0bf07b018212/067dd9af6c64286fa42e).
- Hai pipeline joblib gồm preprocessing + classifier; đầu vào vector thô 1812 theo thứ tự HSV/HOG/FFT, không chuẩn hóa lại. Chỉ nạp joblib nguồn tin cậy, lưu ý phiên bản sklearn.
- validation_metrics.csv, validation_predictions.csv, classification_reports.json, benchmark_metrics.csv, confusion_matrix_{svm,knn}.csv/png, model_config.json, class_mapping.json, artifact_checksums.json.
- Task 5 dùng cùng manifest, không dùng vector thủ công làm đầu vào CNN. Task 6 ablation các nhóm từ cache, không đọc lại ảnh nếu cấu hình descriptor không đổi. Task 7 mới đánh giá Test sau khi chốt mô hình.

## 14. Kiến thức vấn đáp bổ sung (4B)

1. **Tại sao SVM vượt kNN?** Kết quả trên Validation cho thấy RBF phù hợp hơn trong feature space hiện tại; chưa chứng minh nguyên nhân độc lập. kNN dựa trên khoảng cách cục bộ, dễ bị ảnh hưởng bởi đặc trưng ít phân biệt và phân bố dữ liệu.
2. **RBF kernel?** K(x,z)=exp(-gamma||x-z||²); khoảng cách nhỏ cho độ tương tự lớn. C kiểm soát phạt sai, gamma kiểm soát phạm vi kernel.
3. **Cân bằng nhóm có đảm bảo tối ưu?** Không. Chia sqrt(d) giúp giảm chênh lệch đóng góp kỳ vọng vào khoảng cách bình phương sau chuẩn hóa từng chiều; cần ablation.
4. **Tại sao không PCA?** Benchmark cho thấy RBF đầy đủ trong ngân sách. PCA có thể làm mất thông tin phân biệt.
5. **Tại sao kNN fit nhanh?** Chủ yếu lưu các mẫu, tính láng giềng lúc dự đoán. Brute-force tính khoảng cách với Train.
6. **Accuracy khác Macro-F1?** Accuracy tính tỷ lệ đúng toàn tập; Macro-F1 trung bình F1 từng lớp bằng nhau; F1 là trung bình điều hòa precision/recall.
7. **Confusion Matrix chuẩn hóa theo hàng?** Hàng là nhãn thật, cột là dự đoán; chia cho tổng hàng, đường chéo là recall.
8. **SVC score là xác suất?** Không. decision_function cho điểm quyết định; không hiển thị như phần trăm tin cậy nếu chưa hiệu chỉnh.
9. **Tại sao không đánh giá Test ngay?** Validation dành chọn mô hình; Test để đánh giá cuối khi cấu hình cố định.
10. **So sánh tốc độ CNN và SVM thế nào?** Cùng phần cứng, batch, warmup và phạm vi đo; tính cả đọc/resize/trích đặc trưng nếu so end-to-end.
11. **Thời gian fit ước lượng có đảm bảo không?** Không, n² là heuristic phụ thuộc dữ liệu và solver; lần chạy này sai lệch khoảng 3%.
12. **Tại sao không tối ưu SVM ngay?** Đã có baseline để đối chiếu; ưu tiên hoàn thành MobileNetV2 và các mục thực nghiệm chính.

## 15. Kết luận

Task 4 hoàn thành: đủ cache, hai mô hình, validation metrics và lưu/nạp lại pipeline thành công theo notebook. Phiếu điểm liên quan 1.3, 2.2–2.4, 3.2–3.3; chưa hoàn thành đánh giá Test/robustness. Hạn chế: pHash chưa xác minh, hiệu quả từng nhóm và cân bằng nhóm chưa được cô lập, kết quả Validation không phải Test. Báo cáo dựa trên output notebook và ảnh đã xem, chưa tải độc lập model/CSV HF hoặc chạy lại Kaggle. Không sửa plan tổng thể.

---

[← Task 3](task3_preprocessing.md) · [Task 5 →](task5_mobilenet.md) · [Mục lục báo cáo](../../bao_cao.md)
