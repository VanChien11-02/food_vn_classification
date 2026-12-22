# V1 · Task 7 — Đánh giá trên tập Test

[Mục lục báo cáo](../../bao_cao.md) · [task7-final-evaluation](../../../notebooks/v1/task7-final-evaluation.ipynb)

**Đồ án:** Nhận dạng món ăn Việt Nam — môn Xử lý ảnh số  
**Ngày cập nhật:** 07/12/2026  
**Trạng thái:** Hoàn thành; không huấn luyện/tinh chỉnh thêm sau khi xem Test.  
**Nguồn thực nghiệm:** [task7-final-evaluation.ipynb](../../../notebooks/v1/task7-final-evaluation.ipynb) (19 cell, code và output đã lưu). Các số liệu Validation đối chiếu với kết quả Task 4B và 6A đã chốt. Chưa chạy lại notebook hay truy cập độc lập các artifact HF trong lần nghiệm thu này.

## 1. Mục tiêu, phạm vi và lý do thực hiện

Task 7 đo khả năng nhận dạng của các mô hình đã khóa từ Validation trên toàn bộ 5.006 ảnh Test sạch. Đây là bước đánh giá cuối, không phải bước tối ưu mô hình. Hai mô hình chính là SVM A5 (HSV+HOG+FFT) và MobileNetV2 fine-tuned với shuffle metadata cải tiến; kNN là đối chứng phụ. Giữ nguyên 30 lớp, manifest Task 1, pipeline Task 2, cấu hình descriptor Task 4A và các checkpoint đã chọn.

- **Vì sao cần Test?** Validation đã dùng chọn checkpoint và cấu hình, nên Test cung cấp đánh giá cuối ngoài quá trình chọn mô hình. Task 6C đã quan sát 600 ảnh thuộc Test sau khi khóa model; không có lựa chọn hay tinh chỉnh tiếp dựa trên subset này. Không mô tả Test là tập chưa từng được xem theo nghĩa tuyệt đối.
- **Vì sao so sánh cả ba?** Làm rõ khác biệt giữa bộ phân loại học từ đặc trưng thủ công và đặc trưng học sâu; kNN là mốc đối chứng, không phải ứng viên triển khai chính.
- **Vì sao dùng Macro-F1?** Dữ liệu không cân bằng tuyệt đối, mỗi lớp cần trọng số như nhau trong đánh giá F1.
- **Vì sao đo latency?** Accuracy tốt chưa đủ cho ứng dụng thực tế. Cần đo toàn pipeline ở batch 1 để biết chi phí xử lý một ảnh, tách khỏi tốc độ suy luận trên cache.

## 2. Input và output

| Input | Nguồn |
|---|---|
| Manifest đã lọc SHA256, class mapping | Task 1, revision `221599cf222c9d2469d238e9fb0b39e017162604` |
| Hàm đọc RGB, resize | Task 2, revision `7c2d70946feafc7cc26106607eaa8ef14a225e13` |
| Hàm xử lý ảnh | Task 3, revision `0439a75c9a8396140f0be750b1db86617eead954` |
| Module trích xuất đặc trưng, test.npz | Task 4A, revision `f21d848d0aa5090f43ff441bd1b33e557cf50176`, fingerprint `79b8f1ee0bf07b018212` |
| svm_pipeline.joblib, knn_pipeline.joblib | Task 4B, revision `331c6539a1c1cf84b4cb19594657cf7cd117fefe`, model ID `067dd9af6c64286fa42e` |
| fine_tuned_best.keras | Task 6A, revision `b341c0cfdc9dc233775605eba4581e42a90ab437`, run ID `cadd6a035f32` |
| Kết quả lựa chọn A5 | Task 6B, revision `74db850e8aeac476492263ad8d3a8fd71a2f58d2` |
| Dự đoán Clean trên 600 ảnh | Task 6C, revision `6628d2a09534eb3b718dc34a52e761935ebc3a3e` |
| 5.006 ảnh Test từ dataset Kaggle | `quandang/vietnamese-foods` |

Output gồm `test_metrics.csv`, `per_class_metrics.csv`, `confusion_pairs.csv`, ba CSV predictions, ba confusion matrix dạng CSV/PNG, `test_comparison.png`, `latency_samples.csv`, `latency_summary.csv`, `environment.json`, `evaluation_config.json`, `class_mapping.json`, `evaluation_summary.json`, checkpoint JSON và `artifact_checksums.json`. Ba lưới ảnh minh họa đúng/sai lưu local theo mặc định. Không upload hình chứa ảnh gốc khi chưa xác nhận quyền công khai.

## 3. Quy trình chi tiết

| Bước | Tại sao | Input | Cách làm và output thực tế |
|---|---|---|---|
| 7.1 Khóa nguồn | Bảo đảm so sánh đúng các mô hình đã chọn, tái lập được | Revision, checksum, config | Kiểm chứng module, mapping, cấu hình, hash model; tải 3 checkpoint. Không fit. Kiểm tra sklearn đúng phiên bản huấn luyện. |
| 7.2 Test/cache | Không đọc lại toàn bộ ảnh cho SVM/kNN; tránh lệch nhãn | Manifest, test.npz, metadata | Sort theo relative_path; đối chiếu nhãn, path, image SHA256, kiểu float32, NaN/Inf; X (5006,1812). |
| 7.3 SVM/kNN | Tạo baseline chính và đối chứng phụ | X, pipeline joblib | SVM predict và decision_function OVR; kNN predict_proba và argmax; lưu 5.006 dự đoán/mô hình. |
| 7.4 CNN | Đánh giá mô hình học sâu trong đúng pipeline | 5.006 ảnh, model keras | read_rgb → resize 224 → uint8 → model(training=False); rescaling trong model; batch 32, 157 batch. |
| 7.5 Metrics | Định lượng chất lượng toàn tập và từng lớp | Nhãn thật, top-1, top-3 | Accuracy, macro precision/recall/F1, top-3, confusion matrix 30×30, 90 dòng per-class và cặp nhầm lẫn có hướng. |
| 7.6 Ảnh đúng/sai | Minh họa lỗi thị giác | Dự đoán và ảnh | Seed 42: 4 đúng và 4 sai ngẫu nhiên mỗi mô hình, không chọn lại model. 3 lưới. |
| 7.7 Latency | Đánh giá chi phí sử dụng từng ảnh | 30 ảnh, 1 ảnh/lớp | Batch 1, warmup 3 ảnh/mô hình, đo đọc file + tiền xử lý + top-1; 90 phép đo, mean/median/p95/FPS quy đổi. |
| 7.8 Kiểm chứng | Xác nhận nhất quán giữa các task | 600 dự đoán Clean Task 6C | Join theo relative_path và class_id, khớp 600/600 cho mỗi mô hình chính; lưu summary, checksum, upload HF thành công theo output. |

## 4. Cơ sở lý thuyết và chỉ số

Với lớp i: Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R). Các trường hợp mẫu số 0 đặt zero_division=0 như code. Macro-Precision, Macro-Recall và Macro-F1 lần lượt là trung bình không trọng số của các chỉ số trên 30 lớp; không tính Macro-F1 bằng trung bình điều hòa của Macro-Precision và Macro-Recall.

Accuracy = số ảnh đúng / tổng số ảnh. Top-3 Accuracy = tỷ lệ nhãn thật thuộc ba lớp xếp hạng đầu. Với CNN, điểm là Softmax chưa hiệu chỉnh; kNN là tỷ lệ phiếu láng giềng; SVM là điểm quyết định OVR, không phải xác suất. `predict()` SVM lấy kết quả voting, còn OVR dùng để xếp hạng; 301/5006 ảnh có top-1 ranking khác predict. Không thay đổi cách tính để làm đẹp chỉ số, cần giải thích trong báo cáo/demo. Top-3 SVM là theo ranking OVR, không khẳng định chính là ba lớp tính từ xác suất.

Confusion matrix C[i,j] là số ảnh có nhãn thật i, dự đoán j. Chuẩn hóa theo hàng C[i,j]/sum_j C[i,j] giúp so sánh các lớp có support khác nhau. Đường chéo là recall từng lớp. Tỷ lệ nhầm lẫn có hướng, i→j không nhất thiết bằng j→i.

## 5. Kết quả Test chính thức

Các số thập phân dưới đây lấy từ output notebook (độ chính xác hiển thị 6 chữ số).

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Top-3 | Đúng / 5006 |
|---|---:|---:|---:|---:|---:|---:|
| kNN | 16,4003% | 21,0699% | 16,3340% | 16,3841% | 33,3799% | 821 |
| SVM RBF A5 | 32,2613% | 31,4498% | 31,3854% | 31,0465% | 53,1163% | 1.615 |
| MobileNetV2 6A | 72,8126% | 74,3678% | 73,0526% | 73,1986% | 89,2928% | 3.645 |

- CNN vượt SVM 42,1521 điểm phần trăm Macro-F1, 40,5513 điểm phần trăm Accuracy; nhận dạng đúng nhiều hơn 2.030 ảnh. 1.361 ảnh CNN vẫn sai Top-1.
- Top-3 CNN đúng 4.470 ảnh; có thêm 825 ảnh nhãn thật thuộc Top-3 nhưng không phải Top-1. Còn 536 ảnh không có nhãn thật trong Top-3. Không diễn giải Top-3 thành Top-1 89%.
- Mốc ngẫu nhiên đều 30 lớp kỳ vọng Accuracy 3,33%; đây là mốc lý thuyết, không phải kết quả mô hình đã chạy.


![So sánh ba mô hình V1 trên Test](../../../images/v1/07-evaluation/test_comparison.png)

*So sánh ba mô hình V1 trên Test*

### 5.1. Validation và Test

| Model | Validation Macro-F1 | Test Macro-F1 | Chênh lệch xấp xỉ |
|---|---:|---:|---:|
| kNN | 16,81% | 16,38% | −0,43 đpt |
| SVM | 32,26% | 31,05% | −1,21 đpt |
| CNN 6A | 73,86% | 73,20% | −0,66 đpt |

Kết quả tương đối ổn định giữa hai split trong dataset này. Không chứng minh không overfit hoặc tổng quát hóa trên mọi nguồn ảnh. Chỉ có một lần huấn luyện mỗi cấu hình; pHash chưa xác minh hết, có nguy cơ leakage còn sót lại. Không tuning thêm theo Test.

### 5.2. Tóm tắt tiến trình trước Test

Validation Macro-F1: kNN 16,81%; SVM 32,26%; CNN frozen Task 5 42,78%; fine-tuned Task 5 55,11%; frozen shuffle Task 6A 68,44%; fine-tuned shuffle Task 6A 73,86%. Ablation FFT tăng khoảng 4,05 đpt trong cấu hình SVM; shuffle cải tiến tăng 18,75 đpt trong lần đối chứng CNN. Hai kết quả là bằng chứng cải tiến trong cấu hình/lần chạy đã thử, không khẳng định hiệu ứng độc lập trên mọi seed.

## 6. Phân tích lỗi nhận dạng

![Ma trận nhầm lẫn trên Test của CNN](../../../images/v1/07-evaluation/cnn_confusion.png)

*Ma trận nhầm lẫn trên Test của CNN*

![Ma trận nhầm lẫn trên Test của SVM](../../../images/v1/07-evaluation/svm_confusion.png)

*Ma trận nhầm lẫn trên Test của SVM*

![Ma trận nhầm lẫn trên Test của KNN](../../../images/v1/07-evaluation/knn_confusion.png)

*Ma trận nhầm lẫn trên Test của KNN*


### 6.1. Cặp nhầm lẫn CNN có số lượng lớn nhất

| Nhãn thật | Nhãn dự đoán | Số ảnh | Tỷ lệ trong lớp thật |
|---|---|---:|---:|
| Bún riêu | Bún bò Huế | 45 | 19,82% |
| Bún bò Huế | Phở | 30 | 9,84% |
| Hủ tiếu | Phở | 23 | 11,73% |
| Hủ tiếu | Bánh canh | 22 | 11,22% |
| Mì Quảng | Cao lầu | 19 | 11,11% |
| Bún mắm | Bún bò Huế | 17 | 10,97% |
| Hủ tiếu | Bún thịt nướng | 17 | 8,67% |
| Bánh canh | Phở | 16 | 8,38% |
| Cơm tấm | Bún thịt nướng | 16 | 8,47% |
| Phở | Bún bò Huế | 15 | 9,26% |

Nhóm món nước chiếm nhiều cặp trong danh sách trên. Màu nước dùng, hình dạng sợi, rau/thịt và góc chụp tương tự là các nguyên nhân khả dĩ; chưa kiểm chứng causal bằng Grad-CAM hay thí nghiệm riêng. Cặp SVM lớn nhất là bún riêu→bún bò Huế (35), tiếp theo bún bò Huế→bún riêu (32), phở→bún bò Huế (27). kNN thường nhầm bún riêu→bánh canh (36), hủ tiếu→bánh canh (33).

### 6.2. Năm lớp có F1 CNN thấp nhất

| Lớp | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Bánh đúc | 47,06% | 36,92% | 41,38% | 130 |
| Bánh canh | 39,60% | 51,83% | 44,90% | 191 |
| Hủ tiếu | 60,80% | 38,78% | 47,35% | 196 |
| Phở | 50,00% | 70,37% | 58,46% | 162 |
| Bún thịt nướng | 52,60% | 67,33% | 59,06% | 150 |

Ví dụ phở có recall 70,37% nhưng precision 50%: nhiều ảnh của lớp khác cũng bị dự đoán là phở. Bánh đúc còn khó cho cả SVM (F1 7,25%) và kNN (5,41%). Chỉ nhận xét lớp F1 cao dựa định tính từ hình (bánh mì, bánh pía, bún đậu mắm tôm có đường chéo đậm); không suy ra F1 chính xác từ màu ma trận vì output chỉ in năm lớp thấp nhất mỗi model.

### 6.3. Ảnh đúng và sai thực tế của CNN

![Dự đoán đúng và sai của CNN](../../../images/v1/07-evaluation/cnn_examples.png)

*Dự đoán đúng và sai của CNN*


| Nhãn thật | Dự đoán | Softmax | Nhận xét |
|---|---|---:|---|
| Bánh xèo | Bánh xèo | 0,999 | Màu vàng, hình dạng bánh và rau đặc trưng |
| Bánh canh | Bánh canh | 0,955 | Có thể quan sát sợi và nước dùng |
| Cá kho tộ | Cá kho tộ | 0,992 | Cá trong nồi, cách trình bày rõ |
| Cháo lòng | Cháo lòng | 0,511 | Đúng dù điểm không cao; nhiều thành phần |
| Canh chua | Bún riêu | 0,247 | Nước, rau và nguyên liệu tương tự |
| Bánh cuốn | Bánh bột lọc | 0,573 | Bánh sáng/trong, nước chấm và hành |
| Bánh canh | Canh chua | 0,445 | Màu nước dùng và sợi/chi tiết trong bát |
| Bún mắm | Canh chua | 0,455 | Nhiều rau và hải sản, bố cục bát |

Các nhận xét dựa trên ảnh lưới trích từ notebook, không xác minh lại nhãn gốc. Không lấy 8 ảnh minh họa làm đại diện thống kê. Điểm Softmax 0,999 không đảm bảo xác suất đúng 99,9% ngoài dataset. Ví dụ sai với điểm 0,573 cho thấy không thể dùng ngưỡng đơn giản để đảm bảo đúng. Với demo, hiển thị Top-3 và cho người dùng xác nhận món.


![Dự đoán đúng và sai của SVM](../../../images/v1/07-evaluation/svm_examples.png)

*Dự đoán đúng và sai của SVM*

![Dự đoán đúng và sai của KNN](../../../images/v1/07-evaluation/knn_examples.png)

*Dự đoán đúng và sai của KNN*

## 7. Thời gian xử lý

### 7.1. Full Test (không đồng nhất phạm vi đo)

| Model | Giây | Nội dung |
|---|---:|---|
| SVM | 322,026 | predict và decision_function trên cache, hai phép suy luận |
| kNN | 4,687 | predict_proba trên cache |
| CNN | 582,901 | đọc ảnh, resize, forward batch 32 |

Không so sánh trực tiếp để kết luận tốc độ thuật toán; phạm vi công việc khác nhau. GPU được liệt kê có 2 thiết bị, không suy ra mô hình sử dụng cả hai. TensorFlow 2.21.0 ở phiên này, threadpool CPU giới hạn tối đa 4; không có đầy đủ model GPU/CPU trong output hiển thị (có environment.json ở artifact).

### 7.2. Đo end-to-end batch 1 trên 30 ảnh giống nhau

| Model | Mean (ms) | Median (ms) | P95 (ms) | FPS = 1/mean(s) |
|---|---:|---:|---:|---:|
| SVM | 71,328 | 64,156 | 82,035 | 14,02 |
| kNN | 71,670 | 64,757 | 84,811 | 13,95 |
| CNN | 194,997 | 188,805 | 206,242 | 5,13 |

Mỗi ảnh đo một lượt sau warmup; thời gian từ đọc file đến top-1, chưa tính khởi tạo, upload, hiển thị và tính Top-3. P95 là phân vị 95% mẫu thời gian, không phải độ tin cậy. CNN chậm hơn trong thiết lập batch 1 cụ thể này; không mâu thuẫn Task 6C (batch 32, phạm vi khác). Không kết luận SVM luôn nhanh hơn CNN trên mọi thiết bị. 5,13 FPS là nghịch đảo mean, không phải FPS webcam thực tế. Cả 3 model dự đoán batch 1 khớp 30/30 với full Test.

## 8. Kiểm chứng và lưu trữ

- Test NPZ kiểm chứng (5006,1812); đủ 30 lớp; 3 bảng metrics, 90 dòng per-class, confusion matrix mỗi model có tổng 5006.
- SVM/CNN cùng checksum model với Task 6C, so sánh Clean 600/600 trùng nhãn dự đoán cho từng model; không phải hai tập đánh giá độc lập.
- Output `TASK 7 PASSED | 7c1848664f0a11f2c0b2`.
- Repo `vchiendev/food_vn_classification`, revision Task 7 `5bea352a6eeabcce2f5f475114ee1adf00f4a626`, run ID `7c1848664f0a11f2c0b2`.
- [Artifact Task 7](https://huggingface.co/vchiendev/food_vn_classification/tree/5bea352a6eeabcce2f5f475114ee1adf00f4a626/task7_outputs/dd1a08753f303050e45f/final_test_v1/7c1848664f0a11f2c0b2).
- Hình minh chứng: `task7_figures.zip` gồm 3 confusion matrix, 3 lưới đúng/sai, 1 biểu đồ tổng hợp, trích nguyên output notebook; chỉ dùng cho học tập/báo cáo nếu giấy phép cho phép.

## 9. Liên hệ bài giảng, phiếu điểm và bàn giao

Lecture 02: ảnh số, RGB, grayscale, resize, độ phân giải. Lecture 03: histogram, gradient, lọc không gian, convolution. Lecture 04: FFT, phân bố tần số. Các đặc trưng thủ công đã được kiểm chứng Task 4/6B; CNN là kiến thức mở rộng liên quan convolution. Phân tích lỗi Task 7 giúp nhận xét hạn chế của biểu diễn màu/hình dạng/kết cấu, không cần ép mọi bộ lọc vào model. Các mục phiếu điểm có minh chứng chính: 2.2 thực nghiệm (25), 2.3 phân tích kết quả (20), 2.4 so sánh baseline (20), 3.3 hình/bảng (25); hỗ trợ 1.4 cải tiến và 1.5 demo. Không tự quy thành điểm đạt được.

Chốt CNN Task 6A làm mô hình mặc định cho Task 8, SVM A5 để so sánh, kNN giữ đối chứng báo cáo. Không thay đổi pipeline hoặc huấn luyện thêm theo Test. Task 8 cần tái sử dụng checkpoint/revision/mapping, ảnh trung gian minh họa độc lập, Top-3, tải ảnh/camera, dinh dưỡng tham khảo nếu có nguồn và khẩu phần. Xem [plan_task8_streamlit.md](../../plans/v1/plan_task8_streamlit.md). Task 9 mới viết báo cáo Word chính thức.

**Hạn chế:** một dataset, chưa xác minh toàn bộ gần trùng pHash, chưa có đánh giá độc lập ngoài nguồn, không hiệu chỉnh Softmax, latency chỉ 30 ảnh/mô hình, không có kiểm thử lặp nhiều seed, SVM top-1 khác ranking OVR 301 mẫu. Việc nghiệm thu dựa trên notebook đã chạy, không thực thi lại Kaggle hay tải độc lập artifact HF; các số liệu không phải kết quả xác minh ngoài notebook.

## 10. Kiến thức vấn đáp cần nắm

1. **Tại sao phải đánh giá Test sau khi khóa mô hình?** Để tránh chọn tham số dựa trên kết quả dùng báo cáo cuối.
2. **Task 6C có phải Test độc lập với Task 7?** Không. 600 ảnh là tập con của 5.006 ảnh; không dùng để chọn lại model.
3. **Accuracy 72,81% nghĩa là gì?** CNN đoán đúng Top-1 3.645 trong 5.006 ảnh Test sạch của dataset đã chốt.
4. **Macro-F1 73,20% khác Accuracy thế nào?** Trung bình F1 từng lớp, mỗi lớp trọng số như nhau; Accuracy tính tỷ lệ đúng toàn tập.
5. **Macro-F1 có tính từ Macro-P và Macro-R không?** Không; tính F1 từng lớp rồi lấy trung bình.
6. **Tại sao Accuracy không đủ?** Lớp đông có thể chi phối; Macro-F1 và per-class metrics cho thêm thông tin.
7. **Top-3 89,29% có phải dự đoán đúng 89%?** Không nếu nói Top-1. Đây là tỷ lệ nhãn thật nằm trong ba lớp xếp hạng đầu.
8. **Top-3 có ích cho demo ra sao?** Cho người dùng kiểm tra vài ứng viên khi Top-1 sai; không đảm bảo danh sách có món thật trên ảnh ngoài 30 lớp.
9. **Điểm quyết định SVM có phải xác suất?** Không; dùng để xếp hạng. Không đổi thành phần trăm bằng cách tùy ý chuẩn hóa.
10. **Vì sao SVM top-1 predict có thể khác OVR?** SVC dùng voting one-vs-one; điểm OVR dùng thêm thông tin biên để xếp hạng, có thể khác khi hòa phiếu. 301 mẫu được ghi nhận.
11. **Điểm CNN 0,999 có chắc đúng?** Không; Softmax chưa hiệu chỉnh, đặc biệt trên dữ liệu ngoài miền có thể tự tin sai.
12. **Confusion matrix chuẩn hóa theo hàng cho biết gì?** Tỷ lệ mỗi lớp thật được phân vào từng lớp; đường chéo là recall.
13. **Vì sao phở recall khá nhưng precision thấp?** Nhiều mẫu lớp khác bị dự đoán thành phở, làm giảm precision.
14. **Cặp CNN nhầm nhiều nhất?** Bún riêu→bún bò Huế, 45 ảnh, 19,82% số bún riêu Test.
15. **Vì sao món nước hay bị nhầm?** Có thể do sợi, nước, rau, thịt, bố cục tương đồng; đây là giả thuyết từ quan sát.
16. **Vì sao CNN tốt hơn SVM?** CNN học biểu diễn nhiều tầng phù hợp phân loại; đặc trưng thủ công có giới hạn. Thực nghiệm cho thấy +42,15 đpt Macro-F1 trên Test, không khẳng định CNN luôn thắng.
17. **Validation và Test gần nhau có chứng minh không overfit?** Không. Đây là dấu hiệu ổn định trên hai split của một dataset; cần kiểm thử ngoài nguồn để kết luận rộng hơn.
18. **Tại sao dùng cache Test cho SVM/kNN?** Đặc trưng đã cố định, có kiểm chứng thứ tự/hash; giảm tính lại, không fit trên Test.
19. **Tại sao CNN không chuẩn hóa ảnh lần nữa?** Rescaling đã nằm trong model; chuẩn hóa kép làm sai miền đầu vào.
20. **training=False có vai trò gì?** Chạy inference, vô hiệu hóa augmentation/Dropout theo chế độ inference và giữ hành vi BN đánh giá.
21. **Latency batch 1 có gồm Top-3 không?** Không. Đo từ đọc file tới top-1, warmup trước; web cần đo riêng nếu muốn báo thời gian đầy đủ.
22. **Vì sao không dùng thời gian full Test để so tốc độ trực tiếp?** SVM/kNN dùng cache, CNN đọc ảnh; SVM tính cả predict và decision_function, các phạm vi khác nhau.
23. **FPS 5,13 của CNN có phải video thực tế?** Không; chỉ là nghịch đảo mean latency trên 30 ảnh batch 1.
24. **600/600 dự đoán trùng có ý nghĩa gì?** Kiểm chứng nhất quán pipeline/checkpoint giữa Task 6C và 7, không phải accuracy 100%.
25. **Tại sao không huấn luyện thêm khi Test đã xem?** Nếu điều chỉnh dựa trên Test sẽ làm mất vai trò đánh giá độc lập; phải có tập đánh giá mới.
26. **Kết quả nào cần trình bày trong báo cáo?** Test 5.006 ảnh làm bảng chính, Validation cho quá trình chọn/cải tiến, Robustness trên 600 ảnh ghi riêng, không trộn.
27. **Hạn chế nào còn tồn tại?** Ảnh gần trùng chưa xác minh, chỉ 30 lớp, nhãn/dữ liệu ngoài miền, không hiệu chỉnh xác suất, số lần chạy hạn chế.
28. **Vì sao chọn CNN cho web nhưng vẫn giữ SVM?** CNN tốt nhất theo Validation và được đánh giá Test; SVM minh chứng kiến thức xử lý ảnh và hỗ trợ đối chiếu.

**TASK 7 — COMPLETED.** Chuyển sang Task 8. Không bổ sung tuning hoặc thực nghiệm Test khác trong phạm vi đã chốt.

---

[← Task 6](task6_experiments.md) · [Task 8 →](task8_demo.md) · [Mục lục báo cáo](../../bao_cao.md)
