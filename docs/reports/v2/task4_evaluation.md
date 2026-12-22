# V2 · Task 4 — Đánh giá trên tập Test và thử nghiệm ảnh mờ

[Mục lục báo cáo](../../bao_cao.md) · [Kế hoạch Task 4](../../plans/v2/plan_task4_evaluation.md) · [task4-evaluation-v2](../../../notebooks/v2/task4-evaluation-v2.ipynb)

**Trạng thái:** HOÀN THÀNH Task 4 theo kết quả notebook thực thi ngày 14/12/2026.

**Run ID:** `ff9176e059b5`.

**Phạm vi:** Đánh giá hai mô hình V2 đã khóa trên Validation, đối chiếu V1, phân tích nhầm lẫn và kiểm tra độ bền khi ảnh bị làm mờ. Không huấn luyện hoặc chọn lại mô hình trên Test. **Chưa thực hiện Task 5.**

## 1. Mục tiêu và nguồn minh chứng

Task 4 kiểm chứng khả năng tổng quát hóa của hệ thống nhận dạng 30 lớp món ăn Việt Nam, với hai nhánh: SVM RBF A5 (HSV + HOG + FFT) và MobileNetV2 fine-tuned. Đồ án so sánh hai thế hệ dữ liệu/mô hình V1 và V2 trên cùng tập Test 5.006 ảnh; đồng thời khảo sát tác động của Gaussian Blur lên cả hai mô hình V2.

Tài liệu đầu vào dùng để nghiệm thu:

| File | Vai trò |
|---|---|
| [task4-evaluation-v2.ipynb](../../../notebooks/v2/task4-evaluation-v2.ipynb) | Notebook đã chạy đủ 5 cell code (execution count 1–5), code, log, bảng kết quả, hình thực nghiệm |
| `test_summary.json` | Tổng hợp trạng thái, checkpoint, Test metrics, robustness, giới hạn |
| `test_comparison.csv` | Bảng 4 mô hình, 5.006 ảnh/mô hình |
| `robustness_metrics.csv` | Hai mô hình V2 × hai điều kiện, 600 ảnh/điều kiện |
| `hf_upload_info(1).json` | Biên nhận upload **dataset Task 1**, không phải biên nhận upload Task 4 |
| `cnn_selection.json`, `cnn_finetune15_summary.json`, `svm_summary.json` | Các kết quả Task 3 và quyết định khóa checkpoint đã bàn giao trước đó |

**Kiểm tra khi viết báo cáo:** hai CSV khớp mọi chỉ số với JSON tổng hợp; JSON in ở cell cuối notebook khớp nội dung `test_summary.json`; số dự đoán đúng chia số mẫu khớp Accuracy. Không có output lỗi trong 5 cell code. Các hình dưới đây được trích từ output thật, không tạo bằng dữ liệu giả lập. Chưa tải độc lập artifact Private từ Hugging Face hoặc chạy lại inference trong môi trường viết báo cáo.

## 2. Dữ liệu và mô hình đánh giá

### 2.1. Dataset cố định

| Tập | V1 | V2 Final | Thay đổi |
|---|---:|---:|---:|
| Train | 17.527 | 17.796 | +269 |
| Validation | 2.499 | 2.499 | 0 |
| Test | 5.006 | 5.006 | 0 |
| Tổng | 25.032 | 25.301 | +269 |

269 ảnh mới (210 Combined và 59 StreetFood) chỉ được đưa vào Train; số lớp giữ nguyên 30. Train tăng khoảng 1,53%. Test V2 vẫn là các dòng Test V1 đã dùng ở Task 7, không phải tập Test độc lập mới. Notebook kiểm tra manifest, mapping, số dòng, root_key của toàn bộ Test và cache đặc trưng theo đường dẫn, hash ảnh đã lưu và nhãn. Không tính lại SHA256 byte của toàn bộ ảnh V1 trong lần đánh giá này; gần trùng tồn dư của V1 vẫn là hạn chế.

- Dataset repo: `vchiendev/food_vn_classification_v2`, repo_type=`dataset`.
- Revision: `ee12c45ef196d74687012461b11f1e53d4ceb823`.
- Manifest SHA256: `aaf88adc1f86fb36b7dd9c666104d31b21c9486c8a4f10b0499ee1fd08e6794e`.
- Ảnh V1 mount từ Kaggle `quandang/vietnamese-foods`; ảnh bổ sung lấy từ snapshot Hugging Face đã chốt.

### 2.2. Hai checkpoint V2 đã khóa

| Nội dung | SVM RBF A5 V2 | MobileNetV2 V2 |
|---|---|---|
| Run | `776df2882cd8` | `291273c0834b` |
| Revision | `a487d7a43c139dab2a840befe57dd0c64ae91517` | `45f471956721e0e171cb4e51a4b483fc53d78399` |
| Checkpoint | `svm_pipeline.joblib` | `fine_tuned_15_best.keras` |
| Đầu vào | Vector float32 1.812 chiều | RGB uint8 224×224×3 |
| Phương pháp | HSV32 + HOG1764 + FFT16, scaler fit Train, cân bằng nhóm, SVC C=10, gamma=scale | MobileNetV2 ImageNet, Frozen rồi Fine-tuning tối đa 15 epoch, 30 lớp; chuẩn hóa trong mô hình |
| Macro-F1 Validation | 32,4014% | 73,6765% |

Checkpoint CNN V2 được chọn từ thí nghiệm Task 3C vì Macro-F1 Validation cao hơn CNN V2 Fine-tuned 8 epoch (73,2832%). Quyết định đã được khóa trước khi chạy Test; không phải chọn mô hình theo Accuracy Test. SVM V2 giữ cấu hình A5, không PCA, không tuning thêm. Hai checkpoint V1 được giữ làm đối chứng; các chỉ số Test V1 lấy từ báo cáo Task 7 trước đó chứ không chạy lại ở Task 4.

## 3. Quy trình đánh giá và code quan trọng

### 3.1. Pipeline

```mermaid
flowchart TD
    A[Snapshot V2 + dataset Kaggle] --> B[Kiểm tra revision, checksum, mapping]
    B --> C[5.006 ảnh Test giữ nguyên]
    C --> D[Cache Test HSV + HOG + FFT]
    C --> E[Đọc RGB, resize 224 x 224]
    D --> F[SVM A5 V2 đã khóa]
    E --> G[MobileNetV2 V2 đã khóa]
    F --> H[Metrics, dự đoán, confusion matrix]
    G --> H
    C --> I[600 ảnh Test, 20 ảnh/lớp]
    I --> J[So sánh ảnh gốc và Gaussian Blur]
    J --> K[Hai mô hình V2, không fit]
    K --> L[Bảng robustness]
    H --> M[So sánh V1-V2 và lưu kết quả]
    L --> M
```

| Cell code | Nội dung | Kết quả thực thi |
|---|---|---|
| 1 | Khôi phục dataset, định danh checkpoint và cố định giao thức robustness | Test 5.006 ảnh, 30 lớp, run `ff9176e059b5` |
| 2 | Kiểm tra provenance/checksum và nạp checkpoint; nạp cache Test | `Both locked models and Test feature cache verified. No fit.` |
| 3 | Inference, metrics, ma trận nhầm lẫn, so sánh lịch sử V1, ví dụ đúng/sai | Đủ 2 mô hình V2 và bảng 4 mô hình |
| 4 | Robustness với Gaussian Blur trên 600 ảnh | Đủ 4 hàng metrics, kiểm chứng cache SVM |
| 5 | Tổng hợp, upload và tải lại kiểm chứng checksum | `passed`; log `uploaded_and_verified` |

### 3.2. SVM: tái sử dụng cache Test

Cache Test V1 chứa 5.006 vector với các nhóm HSV (32), HOG (1.764) và FFT (16), tổng 1.812 chiều. Việc tái sử dụng hợp lệ vì Test không đổi và đặc trưng được trích xuất theo phép biến đổi cố định từng ảnh. Notebook đối chiếu thứ tự đường dẫn tương đối, `image_sha256`, nhãn, kích thước, kiểu float32 và tính hữu hạn trước khi ghép ma trận `X_test` có shape `(5006, 1812)`. StandardScaler và bộ phân loại đã fit ở Task 3; không được fit lại trên Test.

Đoạn code trọng tâm (trích từ notebook):

```python
def svm_scores(x):
    with threadpool_limits(limits=2):
        pred = svm.predict(x)
        scores = svm.decision_function(x)
    return pred, scores
```

`pred` là nhãn dự đoán chính của SVC; `scores` là điểm quyết định OVR để xếp hạng Top-3. SVC đa lớp dùng cơ chế voting cho `predict()`, nên không được tự thay `predict()` bằng `argmax(scores)` hoặc gọi điểm OVR là xác suất đã hiệu chỉnh.

### 3.3. CNN: đọc ảnh trực tiếp

Notebook dùng module `data_pipeline_v2.py` có checksum đã kiểm chứng từ checkpoint CNN, đọc RGB, resize 224×224 và tạo batch 32 ảnh uint8. Phép rescaling MobileNetV2 đã nằm trong mô hình (không chuẩn hóa hai lần), augmentation không được kích hoạt lúc inference. Mỗi ảnh sinh ra vector 30 điểm Softmax. Kiểm tra shape, hữu hạn và tổng điểm mỗi hàng gần bằng 1.

```python
rgb = dp.read_rgb(path)
if blur:
    rgb = cv2.GaussianBlur(rgb, (7, 7), sigmaX=2.0, sigmaY=2.0)
imgs.append(dp.cnn_input(rgb))
# Sau khi gom ảnh vào batch x:
batches.append(np.asarray(cnn(x, training=False)))
# Sau khi ghép các batch thành scores_cnn:
pred_cnn = scores_cnn.argmax(1)
```

Softmax là điểm dự đoán chuẩn hóa, chưa được hiệu chỉnh về xác suất đúng ngoài thực tế. Task 4 không sử dụng Test để tìm ngưỡng, điều chỉnh augmentation hoặc thay đổi checkpoint.

## 4. Cơ sở lý thuyết các chỉ số

### 4.1. Accuracy

$$\mathrm{Accuracy}=\frac{N_{\mathrm{correct}}}{N}\times100\%.$$

Trong đó $N$ là tổng ảnh đánh giá; $N_{\mathrm{correct}}$ là số ảnh có dự đoán Top-1 đúng nhãn. Ví dụ CNN V2: $3659/5006\times100\%=73,0923\%$. Có 1.347 ảnh dự đoán sai Top-1. Accuracy phản ánh hiệu quả tổng thể, nhưng có thể bị chi phối bởi lớp có nhiều ảnh.

### 4.2. Precision, Recall, F1-score và macro average

Với lớp $c$, xem lớp đó là dương, các lớp còn lại là âm:

- $TP_c$: ảnh thật thuộc lớp $c$ và được dự đoán đúng là $c$.
- $FP_c$: ảnh không thuộc lớp $c$ nhưng bị dự đoán là $c$.
- $FN_c$: ảnh thuộc lớp $c$ nhưng bị dự đoán thành lớp khác.

$$P_c=\frac{TP_c}{TP_c+FP_c},\qquad R_c=\frac{TP_c}{TP_c+FN_c},\qquad F1_c=\frac{2P_cR_c}{P_c+R_c}.$$

Với $C=30$ lớp, Macro-Precision, Macro-Recall và Macro-F1 lần lượt là trung bình số học của Precision, Recall và F1 của từng lớp:

$$P_{macro}=\frac1C\sum_{c=1}^{C}P_c,\quad R_{macro}=\frac1C\sum_{c=1}^{C}R_c,\quad F1_{macro}=\frac1C\sum_{c=1}^{C}F1_c.$$

Macro-F1 không phải trung bình điều hòa trực tiếp của Macro-Precision và Macro-Recall. Mỗi lớp có trọng số bằng nhau nên Macro-F1 phù hợp để xem xét hiệu năng trên các lớp có số mẫu khác nhau. Notebook dùng `zero_division=0` khi mẫu số không xác định.

**Ví dụ minh họa tự tạo (không phải dữ liệu thực nghiệm):** một lớp có 20 ảnh thật, 16 ảnh dự đoán đúng, và 4 ảnh từ lớp khác bị dự đoán nhầm vào lớp này. Khi đó TP=16, FP=4, FN=4; Precision=16/20=80%, Recall=16/20=80%, F1=80%. Với ma trận nhiều lớp, tính riêng mỗi lớp rồi lấy trung bình macro.

### 4.3. Top-3 Accuracy

Với $y_i$ là nhãn thật của ảnh $i$ và $T_3(i)$ là tập 3 lớp xếp hạng cao nhất theo điểm của mô hình:

$$\mathrm{Top3}=\frac1N\sum_{i=1}^N\mathbf{1}\{y_i\in T_3(i)\}\times100\%.$$

Ví dụ CNN V2 có Top-3 = 89,8122%, tương ứng 4.496/5.006 ảnh có nhãn thật trong ba lớp gợi ý. Không đồng nghĩa mô hình đoán đúng nhãn đứng đầu 89,81% ảnh. Top-3 hữu ích để đưa ra ứng viên khi món ăn có hình dáng gần giống nhau. Với SVM, Top-3 dùng điểm OVR, không phải ba xác suất.

### 4.4. Ma trận nhầm lẫn

Ma trận $M$ có kích thước $30\times30$, trong đó $M_{ij}$ là số ảnh thật thuộc lớp $i$ nhưng được dự đoán là lớp $j$. Tổng tất cả ô bằng 5.006; tổng đường chéo là số dự đoán đúng. Hình trong notebook chuẩn hóa theo hàng: $\widehat M_{ij}=M_{ij}/\sum_jM_{ij}$. Khi đó tổng mỗi hàng có mẫu khác 0 là 1; đường chéo biểu diễn Recall từng lớp, không phải Precision.

**Ví dụ minh họa:** nếu ba ảnh bánh căn được dự đoán là bánh căn, bánh căn, bánh khọt thì hàng bánh căn có 2 ở cột bánh căn và 1 ở cột bánh khọt. Hàng chuẩn hóa có giá trị 2/3 và 1/3 tương ứng. Các ô ngoài đường chéo thể hiện nhầm lẫn, hỗ trợ phân tích nguyên nhân.

### 4.5. Cách tính trong notebook

```python
p, r, f, _ = precision_recall_fscore_support(
    y, pred, labels=LABELS, average='macro', zero_division=0
)
top3 = np.argsort(-scores, axis=1, kind='stable')[:, :3]
accuracy = accuracy_score(y, pred)
top3_accuracy = (top3 == y[:, None]).any(1).mean()
cm = confusion_matrix(y, pred, labels=LABELS)
```

Hàm `metrics()` kiểm tra cùng số mẫu, nhãn hợp lệ và điểm số hữu hạn. Bảng JSON/CSV lưu chỉ số dạng tỷ lệ 0–1; bảng báo cáo dưới đây nhân 100 để biểu diễn phần trăm.

## 5. Kết quả chính trên tập Test (5.006 ảnh)

| Mô hình | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Top-3 (%) | Đúng / 5.006 |
|---|---:|---:|---:|---:|---:|---:|
| SVM V1 (Task 7) | 32,2613 | 31,4498 | 31,3854 | 31,0465 | 53,1163 | 1.615 |
| SVM V2 | 32,3212 | 31,7015 | 31,6027 | 31,2761 | 53,5158 | 1.618 |
| CNN V1 (Task 7) | 72,8126 | 74,3678 | 73,0526 | 73,1986 | 89,2928 | 3.645 |
| CNN V2 (Fine-tune 15) | **73,0923** | **74,8388** | **73,3165** | **73,6221** | **89,8122** | **3.659** |

![Hình 1. So sánh các mô hình trên Test](../../../images/v2/04-evaluation/test_comparison.png)

*Hình 1 — Biểu đồ Accuracy, Macro-F1 và Top-3 từ output notebook. V1 là số liệu lịch sử; V2 là hai checkpoint đã khóa được đánh giá lần này.*

### 5.1. Mức thay đổi V2 so với V1

| Chỉ số | Δ SVM (điểm %) | Δ CNN (điểm %) |
|---|---:|---:|
| Accuracy | +0,0599 | +0,2797 |
| Macro-Precision | +0,2517 | +0,4710 |
| Macro-Recall | +0,2173 | +0,2639 |
| Macro-F1 | +0,2296 | +0,4235 |
| Top-3 | +0,3995 | +0,5194 |
| Chênh số ảnh đúng (ảnh) | +3 | +14 |

Các chênh lệch được tính theo `(V2 − V1) × 100` từ tỷ lệ trong summary; V1 Macro/Top-3 là các giá trị lịch sử đã làm tròn. Đây là điểm phần trăm, không phải phần trăm tăng tương đối.

Cả hai mô hình V2 có cải thiện nhỏ về tất cả chỉ số Test. SVM V2 giữ cùng cấu hình A5, bổ sung 269 ảnh Train và cho kết quả gần V1. CNN V2 vừa sử dụng dữ liệu mới, vừa thay đổi giới hạn fine-tuning từ 8 lên 15 epoch; không thể tách riêng tác động của dữ liệu khỏi khác biệt giao thức huấn luyện, biến thiên giữa các lần chạy và quá trình chọn trên Validation. Không khẳng định mức tăng có ý nghĩa thống kê khi chưa có dự đoán cặp V1/V2 để kiểm định hoặc nhiều seed đối chứng.

### 5.2. SVM so với MobileNetV2

CNN V2 hơn SVM V2 khoảng 40,77 điểm % Accuracy, 42,35 điểm % Macro-F1 và 36,30 điểm % Top-3 (2.041 ảnh đúng nhiều hơn). Một cách giải thích phù hợp là MobileNetV2 học các biểu diễn đặc trưng phân cấp thông qua transfer learning và fine-tuning, trong khi SVM chỉ nhận vector màu, gradient và tần số thiết kế thủ công. HSV mất thông tin vị trí, HOG chủ yếu mô tả hướng gradient, FFT radial tổng hợp phổ và làm mất pha/hướng; các biểu diễn có thể chưa phân biệt tốt món ăn có màu sắc hoặc kết cấu gần giống. Đây là giải thích dựa trên cấu trúc hai nhánh, không phải thí nghiệm chứng minh từng nguyên nhân riêng lẻ.

SVM vẫn có vai trò baseline: liên kết trực tiếp kiến thức xử lý ảnh số (màu sắc, gradient, Fourier) với bài toán phân loại và tạo mốc so sánh với deep learning. Không cần xóa nhánh truyền thống chỉ vì Accuracy thấp.

### 5.3. Phân biệt Validation và Test

| Mô hình | Val Accuracy (%) | Val Macro-F1 (%) | Test Accuracy (%) | Test Macro-F1 (%) |
|---|---:|---:|---:|---:|
| SVM V2 | 33,5734 | 32,4014 | 32,3212 | 31,2761 |
| CNN V2 khóa cuối | 73,5094 | 73,6765 | 73,0923 | 73,6221 |

Chênh Macro-F1 Test − Val lần lượt khoảng −1,13 và −0,05 điểm %. CNN V2 có kết quả khá gần giữa hai tập, nhưng điều này không chứng minh không có overfitting hoặc khả năng tổng quát hóa trên dữ liệu hoàn toàn độc lập. V1 CNN có Val Macro-F1 73,86%, cao hơn CNN V2 73,68%; nếu áp dụng quy tắc chọn phiên bản mặc định dựa trên Validation như đã chốt trong PLAN thì giữ V1. Test là kết quả báo cáo, không phải cơ sở để đổi quyết định sau khi xem Test. V2 vẫn là mô hình chính của thực nghiệm V2, với checkpoint đã khóa.

## 6. Phân tích ma trận nhầm lẫn và ảnh đúng/sai

### 6.1. Ma trận nhầm lẫn SVM V2

![Hình 2. Ma trận nhầm lẫn SVM V2 chuẩn hóa theo hàng](../../../images/v2/04-evaluation/svm_v2_confusion.png)

*Hình 2 — Hàng là nhãn thật, cột là nhãn dự đoán; màu xanh đậm biểu thị tỷ lệ lớn hơn.*

Đường chéo nhìn chung nhạt hơn CNN, nhiều ô ngoài đường chéo. Bánh mì, cá kho tộ và bánh tráng nướng có đường chéo nổi bật hơn nhiều lớp khác; bánh đúc có đường chéo khá nhạt. Nhóm món nước và bún xuất hiện nhiều vùng nhầm lẫn. Đây là quan sát định tính từ heatmap; không suy ra tỷ lệ Recall chính xác hoặc số lượng từng cặp từ màu.

### 6.2. Ma trận nhầm lẫn CNN V2

![Hình 3. Ma trận nhầm lẫn CNN V2 chuẩn hóa theo hàng](../../../images/v2/04-evaluation/cnn_v2_confusion.png)

*Hình 3 — Ma trận 30 lớp; đường chéo đậm hơn rõ rệt so với Hình 2.*

CNN nhận diện nhiều lớp tốt hơn, thể hiện ở đường chéo rõ hơn và các vùng ngoài đường chéo nhìn chung nhạt hơn. Bánh mì, bún đậu mắm tôm, gỏi cuốn và xôi xéo có đường chéo đậm; bánh đúc, bánh canh, bún riêu và hủ tiếu vẫn có đường chéo nhạt tương đối so với nhiều lớp khác. Một số nhóm món nước có cấu trúc/bát đựng/nguyên liệu gần nhau, có thể làm mô hình nhầm lẫn. Các nhận xét về nguyên nhân chỉ là giả thuyết dựa trên ảnh và biểu diễn, không phải kiểm định riêng.

Notebook đã xuất `*_confusion.csv`, `*_per_class.csv` và `*_top_confusions.csv`. Các CSV đó không nằm trong 5 file đính kèm, nên báo cáo này không tự tạo số Recall từng lớp hoặc số lượt nhầm chính xác. Có thể trích trực tiếp các bảng đã lưu từ commit Task 4 khi cần bổ sung bảng phân tích định lượng từng lớp.

### 6.3. Ví dụ dự đoán đúng/sai

Notebook dùng seed 42, chọn ngẫu nhiên 4 ảnh đúng và 4 ảnh sai cho mỗi mô hình (không thay ảnh thủ công). Các mẫu chỉ minh họa hành vi mô hình, không đại diện cho phân bố lỗi chung.

![Minh họa nội bộ của nhóm](../../../images/v2/04-evaluation/cnn_v2_examples_LOCAL.png)

*Hình 4 — CNN V2: hàng trên đúng (bánh xèo, bánh canh, cá kho tộ, cháo lòng); hàng dưới sai.*

![Minh họa nội bộ của nhóm](../../../images/v2/04-evaluation/svm_v2_examples_LOCAL.png)

*Hình 5 — SVM V2: hàng trên đúng (bánh xèo, bánh canh, bún riêu, cao lầu); hàng dưới sai.*

| Mô hình | Nhãn thật | Dự đoán | Nhận xét định tính từ ảnh minh họa |
|---|---|---|---|
| CNN V2 | Canh chua | Bún mắm | Ảnh có nhiều món/bát và thức ăn kèm, đối tượng chính không tách biệt rõ |
| CNN V2 | Bánh cuốn | Bánh đúc | Thành phần bánh màu trắng, nước chấm và đồ ăn kèm có thể tạo biểu diễn tương tự |
| CNN V2 | Bánh canh | Bún bò Huế | Hai món nước có bố cục bát, sợi, thịt và rau tương đối giống nhau |
| CNN V2 | Bún mắm | Bánh canh | Bát nước dùng, topping và góc chụp tạo đặc điểm hình ảnh gần nhau |
| SVM V2 | Cao lầu | Bánh cuốn | Món ăn chiếm một phần ảnh, nền và các đĩa rau có thể ảnh hưởng đặc trưng toàn ảnh |
| SVM V2 | Bánh đúc | Bún riêu | Hình thức trình bày và nền ảnh khác biệt; vector thủ công không đảm bảo nhận dạng thành phần chính |
| SVM V2 | Bánh canh | Hủ tiếu | Màu và hướng gradient của sợi/bát tương đồng |
| SVM V2 | Bún mắm | Bún riêu | Nước dùng và đồ ăn kèm có màu sắc, kết cấu gần nhau |

Có một ảnh bánh canh nhìn giống cùng mẫu xuất hiện ở hàng đúng CNN và hàng sai SVM trong montage; vì không có đường dẫn ảnh trong output hình, không khẳng định đây là cặp cùng file. Điều có thể xác nhận là mỗi mô hình có các ví dụ bánh canh khác nhau được dự đoán đúng/sai như nhãn trên hình.

**Giới hạn phân tích:** chưa có kiểm tra thủ công chất lượng nhãn của toàn bộ 5.006 ảnh; hình ảnh gần giống nhau hoặc nhiều món trong khung hình là tình huống khó, nhưng chưa xác nhận từng dự đoán sai là do nhãn sai, tiền xử lý, nền hay kiến trúc. Không thay đổi checkpoint sau khi xem các lỗi này.

## 7. Thực nghiệm robustness: Gaussian Blur

### 7.1. Mục đích và giao thức

Khảo sát độ nhạy với ảnh bị làm mờ, liên hệ kiến thức lọc trong miền không gian với khả năng nhận dạng. Lấy 600 ảnh từ Test, 20 ảnh cho mỗi lớp trong 30 lớp bằng seed 42. Hai điều kiện là ảnh gốc và ảnh làm mờ bằng Gaussian kernel 7×7, $\sigma_x=\sigma_y=2$. Làm mờ trên ảnh RGB gốc **trước khi resize**; cả hai nhánh dùng cùng ảnh và cùng tham số.

Không thay nhãn, không huấn luyện lại. CNN dùng kết quả clean từ lần inference Test và tính lại điều kiện blur. SVM trích xuất đặc trưng mới ở cả hai điều kiện, so sánh clean với cache: max absolute difference = 0,0 và 0 dự đoán khác biệt trên 600 mẫu. Kết quả này chứng minh cache tương thích với pipeline hiện tại trên mẫu đã kiểm tra, không phải kiểm chứng mọi ảnh.

### 7.2. Công thức Gaussian

Lọc Gaussian là phép tích chập với kernel có trọng số suy giảm khi xa tâm. Với kernel đẳng hướng $\sigma_x=\sigma_y=\sigma$:

$$G(x,y)=\frac{1}{2\pi\sigma^2}\exp\left(-\frac{x^2+y^2}{2\sigma^2}\right).$$

Trong đó $x,y$ là độ lệch so với tâm kernel (với kernel 7×7, chạy từ −3 đến 3); $\sigma$ là độ lệch chuẩn, chi phối độ trải trọng số. Kernel rời rạc được chuẩn hóa $K(u,v)=G(u,v)/\sum G$, tổng trọng số bằng 1. Với từng kênh ảnh:

$$g(i,j)=\sum_{u=-3}^{3}\sum_{v=-3}^{3}K(u,v)f(i-u,j-v).$$

$f$ là ảnh gốc và $g$ là ảnh sau lọc. Gaussian làm suy giảm chi tiết tần số cao, giảm biên sắc nét và thay đổi kết cấu; mức tác động còn phụ thuộc kích thước ảnh gốc và nội dung ảnh. Trong notebook, OpenCV thực hiện phép lọc:

```python
blur = cv2.GaussianBlur(rgb, (7, 7), sigmaX=2.0, sigmaY=2.0)
clean[i] = dp.svm_input(rgb)
blur_features[i] = dp.svm_input(blur)
# CNN: dp.cnn_input(rgb) hoặc dp.cnn_input(blur)
```

**Ví dụ minh họa tính tay:** dùng kernel 3×3 gần Gaussian để đơn giản hóa, không phải kernel thực nghiệm 7×7.

$$f=\begin{bmatrix}10&10&10\\10&90&10\\10&10&10\end{bmatrix},\qquad K=\frac1{16}\begin{bmatrix}1&2&1\\2&4&2\\1&2&1\end{bmatrix}.$$

Tại pixel trung tâm, $g=(4\times90+12\times10)/16=30$. Pixel sáng 90 giảm xuống 30 do lấy trung bình có trọng số với vùng lân cận. Ví dụ cho thấy chi tiết cục bộ bị làm mờ; không khẳng định Gaussian làm giảm Accuracy ở mọi ảnh.

![Minh họa nội bộ của nhóm](../../../images/v2/04-evaluation/robustness_examples_LOCAL.png)

*Hình 6 — Bốn ảnh từ subset robustness. Hàng trên clean, hàng dưới blur; các ảnh được resize để minh họa.*

### 7.3. Kết quả trên subset 600 ảnh

| Mô hình | Điều kiện | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Top-3 (%) | Đúng/600 |
|---|---|---:|---:|---:|---:|---:|---:|
| SVM V2 | Clean | 33,6667 | 37,3941 | 33,6667 | 33,4311 | 53,0000 | 202 |
| SVM V2 | Gaussian Blur | 22,8333 | 26,8085 | 22,8333 | 21,7822 | 42,1667 | 137 |
| CNN V2 | Clean | 73,0000 | 75,7234 | 73,0000 | 73,4115 | 90,6667 | 438 |
| CNN V2 | Gaussian Blur | 72,1667 | 73,9391 | 72,1667 | 72,4483 | 89,8333 | 433 |

Do subset cân bằng 20 ảnh/lớp, Macro-Recall bằng Accuracy (đến sai số số thực). Không lấy Accuracy clean trên 5.006 ảnh làm mốc để tính mức suy giảm robustness.

![Hình 7. So sánh robustness clean và Gaussian Blur](../../../images/v2/04-evaluation/robustness_comparison.png)

### 7.4. Mức suy giảm do làm mờ

| Chỉ số | SVM giảm (điểm %) | CNN giảm (điểm %) |
|---|---:|---:|
| Accuracy | 10,8333 | 0,8333 |
| Macro-Precision | 10,5857 | 1,7844 |
| Macro-Recall | 10,8333 | 0,8333 |
| Macro-F1 | 11,6489 | 0,9632 |
| Top-3 | 10,8333 | 0,8333 |
| Chênh số ảnh đúng (ảnh) | 65 | 5 |

SVM giảm ròng 65 ảnh đúng, từ 202 còn 137; CNN giảm ròng 5 ảnh đúng, từ 438 còn 433. Không diễn giải các chênh lệch này là chính xác 65 hay 5 ảnh chuyển từ đúng sang sai, vì có thể đồng thời có ảnh sai chuyển sang đúng. Chưa có bảng cặp dự đoán robustness để phân tích các chuyển trạng thái đó.

**Nhận xét:** CNN V2 chịu tác động nhỏ hơn nhiều so với SVM V2 đối với Gaussian Blur đã thử. Một giả thuyết là HOG phụ thuộc gradient và FFT descriptor phụ thuộc phổ tần số nên dễ thay đổi khi làm mờ; CNN có thể khai thác thêm đặc trưng cấp cao, hình dạng tổng thể và các biểu diễn đã học. HSV cũng có thể thay đổi do phép trung bình màu ở các vùng biên. Không quy toàn bộ mức giảm của SVM cho riêng HOG hoặc FFT vì chưa có ablation theo nhóm đặc trưng trên ảnh blur. Kết quả chỉ áp dụng cho 600 ảnh, kernel 7×7, sigma 2 và giao thức trước resize; không chứng minh CNN luôn chống nhiễu, xoay, thiếu sáng hay mọi mức blur tốt hơn. Đây là thí nghiệm **độ bền**, không phải chứng minh Gaussian Blur giúp tăng độ chính xác hay cần dùng mặc định trong pipeline nhận dạng.

## 8. Thời gian thực thi và lưu trữ

| Nhánh | Thời gian toàn Test (giây) | Phạm vi đo |
|---|---:|---|
| SVM V2 | 325,9216 | `predict()` và `decision_function()` trên vector cache đã có, giới hạn threadpool=2 |
| CNN V2 | 346,7045 | Đọc ảnh, resize, gom batch, inference |

Hai phạm vi đo khác nhau; SVM không tính trích xuất đặc trưng, CNN có tính đọc và resize. Notebook liệt kê hai GPU khả dụng, không chứng minh mô hình đã dùng cả hai hoặc inference phân tán. Vì vậy không dùng hai con số này để kết luận mô hình nào nhanh hơn hoặc suy ra FPS của ứng dụng.

### 8.1. Output và khả năng tái lập

- Repo kết quả: `vchiendev/food_vn_classification_models_v2`, repo_type=`model`.
- Path: `task4_outputs/v2_final/ff9176e059b5`.
- Revision: `34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4`.
- [Commit Task 4](https://huggingface.co/vchiendev/food_vn_classification_models_v2/commit/34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4).
- Local output: `/kaggle/working/task4_outputs/v2_final/ff9176e059b5`.
- SHA256 của `test_summary.json` đính kèm: `cde1b990f8854925ee31c55df2a77f9c69a629c29f3f0c69059889e5a6ee2a58` (tính trên file được cung cấp).
- SHA256 CNN checkpoint: `f1a03d7a59f74f50a321082df3ea37b22b351b3a3780f9cca147e51bae987e0f`.
- SHA256 SVM checkpoint: `fc56240b028e7bc1c2f881820441251b4968b49695cd79c3d89f7117bfda4136`.

Notebook chỉ upload các báo cáo số liệu và biểu đồ không chứa ảnh món ăn; kiểm tra repo Private trước khi upload. Code tính checksum từng artifact và tải lại tại revision commit để kiểm tra. Log cell cuối xác nhận `HF: uploaded_and_verified 34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4`. File `hf_upload_info(1).json` gửi kèm là receipt dataset Task 1, không thể dùng như receipt Task 4. Do đó xác nhận lưu trữ Task 4 ở đây dựa trên notebook thực thi; chưa đối chiếu độc lập `final_hf_upload_info.json` hoặc tải toàn bộ file từ repo Private.

| Nhóm output | File |
|---|---|
| Thiết lập | `evaluation_config.json`, `class_mapping.json` |
| Kết quả chính | `test_summary.json`, `test_comparison.csv`, `test_comparison.png` |
| Theo từng mô hình | `svm_v2_*`, `cnn_v2_*`: `metrics.json`, `predictions.csv`, `confusion.csv`, `confusion.png`, `per_class.csv`, `top_confusions.csv` |
| Robustness | `robustness_subset.csv`, `robustness_metrics.csv`, `robustness_comparison.png` |
| Kiểm chứng | `evaluation_checksums.json`, receipt `final_hf_upload_info.json` (local) |
| Minh họa local | `cnn_v2_examples_LOCAL.png`, `svm_v2_examples_LOCAL.png`, `robustness_examples_LOCAL.png` |

Các hình trong gói báo cáo được trích từ notebook người thực hiện gửi, dành cho báo cáo học thuật nội bộ. Không đưa montage ảnh lên GitHub/Hugging Face công khai khi chưa xác nhận quyền sử dụng/ghi công từ nguồn dữ liệu.

## 9. Kết luận, hạn chế và liên hệ yêu cầu đồ án

Task 4 hoàn thành phần đánh giá thực nghiệm: cùng tập Test 5.006 ảnh và 30 lớp, so sánh mô hình V1/V2, Accuracy/Precision/Recall/F1, Top-3, confusion matrix, dự đoán đúng/sai, thử độ bền với ảnh mờ và ghi nhận kết quả thực tế. Điều này hỗ trợ các nội dung thực nghiệm, phân tích lỗi, baseline và đối chứng/robustness của đồ án xử lý ảnh. Không quy đổi trực tiếp thành điểm số giảng viên.

- MobileNetV2 V2 đạt 73,0923% Accuracy, 73,6221% Macro-F1 và 89,8122% Top-3 trên Test; hơn V1 tương ứng 0,2797; 0,4235; 0,5194 điểm %. SVM V2 cải thiện nhẹ, Accuracy 32,3212%, Macro-F1 31,2761%.
- Khi làm mờ Gaussian trên subset 600 ảnh, CNN giảm 0,83 điểm % Accuracy so với 10,83 điểm % của SVM. Đây là bằng chứng trong một điều kiện cụ thể, không khẳng định độ bền tổng quát.
- Không thể khẳng định 269 ảnh mới gây ra toàn bộ cải thiện CNN; còn khác biệt fine-tuning và biến thiên huấn luyện. Không có kiểm định ý nghĩa thống kê, đối chứng nhiều seed hay tập Test mới độc lập. Không gọi kết quả trên Test đã sử dụng trước đó là kết quả hoàn toàn chưa từng quan sát.
- Không sử dụng Test để chọn lại checkpoint. V1 giữ nguyên như đối chứng; nếu quy tắc mặc định dựa trên Validation giữa V1/V2 thì vẫn giữ V1. Đánh giá Task 4 kết thúc tại các checkpoint đã khóa.
- Task 4 đã có minh chứng robustness, chưa thực hiện ablation riêng của từng phép tiền xử lý trên V2. Không coi Gaussian Blur là tiền xử lý tăng độ chính xác. Các thí nghiệm minh họa xử lý ảnh Task 2 và ablation V1 phải ghi đúng phạm vi/phiên bản khi đưa vào báo cáo tổng hợp.
- Hạn chế còn lại: gần trùng V1, ảnh nhiều món hoặc nhãn nhiễu, ảnh chụp ngoài tập benchmark, độ tin cậy điểm dự đoán chưa được hiệu chỉnh. Không mở rộng nhiệm vụ bằng việc tìm thêm dataset, tuning hoặc huấn luyện lại sau Task 4.

**Nghiệm thu:** Task 1–4 hoàn thành theo notebook và các file kết quả do nhóm cung cấp. Tiến độ demo local, báo cáo tổng hợp và bảo vệ được theo dõi trong kế hoạch. [Kế hoạch V2](../../plans/v2/PLAN.md)

## 10. Câu hỏi vấn đáp cần nắm

| Câu hỏi | Trả lời ngắn |
|---|---|
| Tại sao dùng cùng Test 5.006 ảnh? | So sánh trên cùng mẫu và nhãn, tránh khác biệt do thay tập đánh giá. Đây không phải Test mới độc lập. |
| Accuracy CNN V2 73,09% có ý nghĩa gì? | 3.659/5.006 ảnh được dự đoán đúng nhãn Top-1. |
| Macro-F1 khác Accuracy thế nào? | F1 tính riêng từng lớp rồi lấy trung bình bằng nhau; Accuracy tính tỷ lệ đúng trên toàn bộ ảnh. |
| Top-3 89,81% có phải Top-1 không? | Không; nhãn thật thuộc ba lớp xếp hạng cao nhất. |
| Vì sao SVM có 1.812 đặc trưng? | HSV 32 + HOG 1.764 + FFT 16; các phép mô tả màu, gradient và phổ tần số. |
| Điểm OVR SVM có phải xác suất? | Không. `predict()` cho nhãn chính, `decision_function()` để xếp hạng Top-3. |
| Vì sao không fit scaler trên Test? | Tránh dùng thống kê tập đánh giá để cập nhật pipeline học máy. |
| Vì sao Gaussian làm ảnh mờ? | Tích chập lấy trung bình có trọng số vùng lân cận, làm suy giảm chi tiết tần số cao. |
| Vì sao CNN giảm ít hơn SVM trong robustness? | Có thể liên quan tới biểu diễn học sâu ít phụ thuộc một số đặc trưng thủ công; chưa có thí nghiệm tách riêng nguyên nhân. |
| Vì sao chỉ chọn 600 ảnh robustness? | 20 ảnh/lớp giúp so sánh cân bằng và giảm chi phí, giữ cùng subset cho hai mô hình/điều kiện. |
| 65 và 5 ảnh giảm đúng là gì? | Chênh lệch ròng số ảnh đúng clean so với blur, không phải số ảnh chắc chắn chuyển từ đúng sang sai. |
| Vì sao không kết luận dataset V2 là nguyên nhân duy nhất? | CNN thay đổi cả dữ liệu lẫn giới hạn fine-tuning; số lần chạy ít và có biến thiên huấn luyện. |
| Vì sao không chọn lại mô hình theo Test? | Test dùng đánh giá checkpoint đã chọn bằng Validation. Chọn sau khi xem Test làm mất tính độc lập của quyết định. |
| Có thể kết luận CNN chạy nhanh hơn SVM không? | Không; phạm vi thời gian đo khác nhau, cần benchmark cùng điều kiện mới kết luận. |

## 11. Tài liệu và bàn giao

- Notebook thực tế và hai CSV, JSON tổng hợp được liệt kê ở mục 1 là nguồn số liệu chính.
- Báo cáo V1 [V1 · Task 7](../v1/task7_evaluation.md): số liệu lịch sử được ghi trong notebook Task 4; không chạy lại tại đây.
- [V2 · Task 1](task1_dataset.md), [V2 · Task 2](task2_pipeline.md), [V2 · Task 3](task3_training.md): lịch sử dataset, pipeline, huấn luyện và quyết định khóa checkpoint.
- [Dataset snapshot V2](https://huggingface.co/datasets/vchiendev/food_vn_classification_v2/tree/ee12c45ef196d74687012461b11f1e53d4ceb823); [CNN V2](https://huggingface.co/vchiendev/food_vn_classification_models_v2/tree/45f471956721e0e171cb4e51a4b483fc53d78399/task3_outputs/v2_final/cnn_extended/291273c0834b); [SVM V2](https://huggingface.co/vchiendev/food_vn_classification_models_v2/tree/a487d7a43c139dab2a840befe57dd0c64ae91517/task3_outputs/v2_final/svm/776df2882cd8).
- [Kết quả Task 4 đã lưu](https://huggingface.co/vchiendev/food_vn_classification_models_v2/tree/34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4/task4_outputs/v2_final/ff9176e059b5).

Biểu đồ được lưu trong `images/v2/04-evaluation/`. Các tệp `*_LOCAL.png` chứa ảnh món ăn và được giữ ngoài Git. Hướng dẫn demo dùng checkpoint đã đánh giá nằm trong tài liệu ứng dụng. [Hướng dẫn Streamlit](../../../food_vn_app/README.md)

---

[← Task 3](task3_training.md) · [Task 4B →](task4b_preprocessing.md) · [Mục lục báo cáo](../../bao_cao.md)
