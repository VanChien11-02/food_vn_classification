# TASK 4 – Nhận dạng món ăn bằng phương pháp truyền thống

**Trạng thái:** kế hoạch triển khai, chưa có kết quả phân loại thực tế. Task 1–3 đã nghiệm thu theo các notebook người dùng chạy. Nguồn nội bộ: [plan_nhan_dang_mon_an_viet_nam.md](plan_nhan_dang_mon_an_viet_nam.md) mục 4, 6; [ly_thuyet_nhan_dang_mon_an_viet_nam.md](../../ly_thuyet_nhan_dang_mon_an_viet_nam.md) mục 5, 6, 12; [V1 · Task 1](../../reports/v1/task1_dataset.md), [V1 · Task 2](../../reports/v1/task2_pipeline.md), [V1 · Task 3](../../reports/v1/task3_preprocessing.md).

## 1. Mục tiêu, phạm vi và phiếu điểm

- Nhận dạng 30 món từ ảnh bằng đặc trưng thiết kế thủ công và Machine Learning; so sánh SVM RBF và kNN trên cùng dữ liệu, cùng biểu diễn. Không huấn luyện CNN ở Task 4.
- Tái sử dụng Task 2 và Task 3; không quét lại dataset, không chia lại tập, không lọc thêm ảnh. Baseline không CLAHE, Gaussian, Canny. Các thử nghiệm bổ sung để Task 6.
- Trọng tâm phiếu điểm: 1.3 kỹ thuật chính (30 điểm); 2.2 thực nghiệm (25), 2.3 phân tích (20), 2.4 so sánh (20), 2.5 ablation/robustness (25, chủ yếu Task 6). Minh họa hỗ trợ 1.1, 1.5 và 3.3. Đây là các mục liên quan, không phải số điểm đã đạt.
- Kiến thức trên lớp: Lecture 02 (biểu diễn ảnh, sampling), Lecture 03 (histogram, gradient), Lecture 04 (Fourier, magnitude), thực hành OpenCV. HOG, SVM, kNN, StandardScaler, PCA là kiến thức mở rộng; không nói rằng mọi thuật toán này đã có trong slide.

## 2. Input đã chốt

| Input | Giá trị |
|---|---|
| Repo | `vchiendev/food_vn_classification` (model) |
| Cache key | `dd1a08753f303050e45f` |
| Task 1 revision | `221599cf222c9d2469d238e9fb0b39e017162604` |
| Task 2 revision | `7c2d70946feafc7cc26106607eaa8ef14a225e13` |
| Task 3 revision | `0439a75c9a8396140f0be750b1db86617eead954` |
| Train / Val / Test | 17.527 / 2.499 / 5.006 |
| Mapping | 30 lớp, ID 0–29 từ Task 1 |
| Seed | 42 |

Kaggle CPU, Internet On, Secret `HF_TOKEN`, dataset `quandang/vietnamese-foods`. Tải artifact theo revision cố định và kiểm tra SHA256 của manifest/module. Không tính lại hash ảnh. Test có thể được trích xuất bằng phép biến đổi cố định không học tham số; không dùng kết quả Test để chọn cấu hình. Các ứng viên pHash còn chưa xác minh là hạn chế kế thừa.

## 3. Pipeline và cấu hình descriptor

`Ảnh gốc → read_rgb → resize trực tiếp → HSV / HOG / FFT → lưu riêng ba nhóm → ghép → StandardScaler fit Train → cân bằng nhóm → (PCA nếu cần) → SVM/kNN → Validation`.

| Nhóm | Input | Tham số | Output |
|---|---|---|---|
| HSV | RGB 224×224 | OpenCV HSV 8-bit; H 16 bins [0,180), S và V mỗi kênh 8 bins [0,256); histogram 1D riêng từng kênh, chuẩn hóa L1 từng kênh | 32 float32 |
| HOG | Gray 128×128 | scikit-image HOG, 9 hướng không dấu, cell 16×16, block 2×2 cell, stride 1 cell, L2-Hys, không transform_sqrt | 1.764 float32 |
| FFT | Gray 128×128 | Trừ mean, Hann 2D, FFT2 norm=ortho, fftshift, log1p magnitude, loại DC, 16 vành đều theo bán kính 0 đến sqrt(0,5), mean log magnitude từng vành | 16 float32 |

Resize 128 và 224 trực tiếp từ ảnh gốc, không resize nối tiếp. HSV dùng histogram biên (marginal), không phải histogram chung H–S–V 16×8×8. Mỗi histogram có tổng 1, cả vector HSV tổng 3. HOG: 8×8 cell, 7×7 block, mỗi block 4×9 = 36 giá trị, tổng 49×36 = 1.764. HOG không lấy trực tiếp ảnh Canny; tính gradient nội bộ. FFT: vành theo `fftfreq` (chu kỳ/pixel), bao phủ cả các góc của phổ vuông, loại đúng DC sau Hann. Đây là trung bình log-magnitude, **không phải năng lượng phổ**. Hann giảm gián đoạn mép, có thể làm giảm thông tin vùng rìa. Radial pooling bỏ thông tin hướng và pha. Tất cả là lựa chọn thiết kế baseline, chưa tối ưu bằng Validation.

Vector ghép 1.812 chiều. HOG chiếm 97,35% số chiều. StandardScaler chuẩn hóa từng chiều nhưng không tự cân bằng đóng góp giữa các nhóm. Đề xuất sau scaler nhân mỗi nhóm với 1/sqrt(d) (HSV: d=32, HOG: 1764, FFT: 16); trọng số cố định, không học từ Val/Test. Đây là cân bằng theo số chiều, không bảo đảm các nhóm hữu ích ngang nhau. Ghi rõ trong model config. Đối chứng chỉ scaler nếu còn ngân sách Task 6.

## 4. Các bước triển khai

| Bước | Lý do | Input | Output |
|---|---|---|---|
| 4.1 | Dùng đúng phiên bản dữ liệu | Manifest, mapping, module Task 2–3 | Manifest đã kiểm tra, config nguồn |
| 4.2 | Mô tả màu | RGB224 | HSV32, histogram minh chứng |
| 4.3 | Mô tả cấu trúc | Gray128 | HOG1764, ảnh HOG minh họa |
| 4.4 | Mô tả kết cấu/tần số | Gray128 | FFT16, biểu đồ radial |
| 4.5 | Tránh đọc lại ảnh khi đổi mô hình | 25.032 đường dẫn | Cache NPZ theo split, metadata và checksum |
| 4.6 | So sánh công bằng, tránh leakage | Vector Train/Val | Scaler fit Train, trọng số nhóm; PCA nếu cần, fit Train |
| 4.7 | Baseline phân loại | Vector đã chuẩn hóa | SVM RBF và kNN, thời gian train/predict |
| 4.8 | Kiểm tra kết quả trước khi sang CNN | Nhãn và dự đoán Validation | Accuracy, Macro-F1/Precision/Recall, confusion matrix, model và config |

### 4A – Trích xuất và cache (notebook đầu tiên)

Trích xuất tuần tự theo split, mỗi ảnh đọc một lần; giữ riêng `hsv`, `hog`, `fft`, `y`, `relative_path`, `image_sha256` trong NPZ float32 (nhãn int64, chuỗi unicode, không pickle). Sắp xếp theo relative_path để thứ tự ổn định. Đối chiếu từng hàng với manifest. Hash NPZ, hash module, hash manifest, config và phiên bản thư viện dùng để xác nhận cache. Từng split lưu local và upload checkpoint, nếu chạy lại ưu tiên cache đúng fingerprint. Không tự bỏ qua ảnh lỗi; báo đường dẫn và dừng split. Không upload hình ảnh gốc nếu chưa xác nhận giấy phép; hình minh chứng chỉ local mặc định. Test cache chỉ lưu, không đánh giá trong Task 4.

Dung lượng lý thuyết ma trận 25.032×1.812×4 = 181.431.936 byte (~173 MiB) trước nén, chưa tính metadata. NPZ nén có kích thước thực tế tùy dữ liệu. Không lưu toàn bộ ảnh RGB vào RAM. CPU; không cần GPU cho các descriptor này.

### 4B – Huấn luyện và đánh giá (sau kiểm chứng cache 4A)

- Tải cache theo commit cố định sau khi 4A hoàn thành. Kiểm tra hash, shape, order, labels. Không cần tải dataset ảnh để fit classifier.
- SVM RBF là mô hình chính theo plan gốc; khởi đầu C=10, gamma='scale', không class_weight. kNN đối chứng k=5, Euclidean, weights='uniform'. Không bật SVC probability=True mặc định (chi phí hiệu chỉnh xác suất). Không gọi decision score là xác suất.
- Đo thời gian trên subset Train phân tầng khoảng 3.000 ảnh, dùng toàn bộ Val để kiểm tra thời gian dự đoán và Macro-F1; không suy ra chính xác thời gian full train từ subset. Có thể thử lưới rất nhỏ C={1,10}, gamma='scale', k={3,5,7} nếu ngân sách cho phép. Fit scaler/PCA chỉ trên phần Train đang dùng. Full train ưu tiên sau khi đo thử. Không mặc định thực hiện grid search toàn bộ 17.527 ảnh.
- Nếu RBF full 1.812 chiều quá chậm: thử PCA 128 (random_state=42, không whiten) sau cân bằng nhóm; dùng chung PCA cho SVM/kNN. Ghi tỷ lệ phương sai giải thích, thời gian và Macro-F1. Nếu vẫn quá chậm, dùng LinearSVC hoặc subset Train phân tầng và ghi rõ giới hạn; giữ Val/Test nguyên. Không đánh tráo LinearSVC thành SVM RBF. Các cấu hình cuối cùng chốt dựa trên ngân sách và Validation, không Test.
- Fit lại trên Train đầy đủ nếu khả thi, lưu pipeline gồm scaler, trọng số, PCA nếu dùng, classifier; lưu cả phiên bản thư viện và mapping. kNN đo cả thời gian dự đoán vì bản chất lưu mẫu Train. Báo Macro-F1 chính, Accuracy, Macro-Precision/Recall, classification report, confusion matrix, thời gian fit và predict (ghi số ảnh và phần cứng).
- Task 6: cùng quy trình chia dữ liệu và scaler cho từng thí nghiệm. So sánh HSV, HOG, FFT riêng; HSV+HOG; HSV+HOG+FFT; SVM/kNN trên vector giống nhau. CLAHE/Gaussian, cân bằng lớp, tham số bổ sung tùy ngân sách; Canny chỉ minh họa. Task 7 dùng Test sau khi chốt cấu hình. Các thí nghiệm ablation không bắt buộc chạy ngay trong 4B.

## 5. Lưu trữ

```
task4_outputs/dd1a08753f303050e45f/
  features_v1/<fingerprint>/
    feature_extraction.py
    feature_config.json
    train.npz / train_meta.json
    val.npz / val_meta.json
    test.npz / test_meta.json
    feature_summary.json
  models_v1/ (sau 4B)
    svm_pipeline.joblib
    knn_pipeline.joblib
    model_config.json
    validation_metrics.csv
    validation_predictions.csv
    classification_reports.json
    confusion_matrix_*.png
```

Hình `descriptor_examples.png` giữ local ở 4A; upload khi đã xác nhận quyền công khai ảnh. Các revision model phải ghi rõ cache nguồn. Chỉ load joblib do mình tạo và từ repo tin cậy, vì pickle/joblib có thể thực thi mã.

## 6. Điều kiện nghiệm thu và giới hạn

4A: đúng 25.032 hàng, 30 lớp và count 17.527/2.499/5.006; mỗi vector đúng 32/1764/16 chiều, float32, hữu hạn, thứ tự nhãn/đường dẫn/hash khớp manifest; có checksum, commit và hình minh chứng. 4B: có baseline SVM và kNN, cả hai dùng cùng cấu hình đặc trưng; scaler/PCA không fit trên Val/Test; có bảng metrics Val, thời gian, model và config. Không đặt ngưỡng Accuracy tùy ý. Không báo kết quả Test hay kết luận mô hình tốt hơn CNN trước khi có thực nghiệm. Hạn chế: mất thông tin vị trí của histogram, HOG nhạy góc chụp, FFT radial bỏ pha/hướng, resize có thể biến dạng, pHash chưa xác minh, số lớp mất cân bằng.

## 7. Kiến thức vấn đáp cần nắm

1. **Descriptor là gì?** Hàm chuyển ảnh kích thước lớn thành vector số cố định mô tả đặc điểm liên quan nhận dạng.
2. **Vì sao HSV?** Tách sắc màu, độ bão hòa, value; có thể phân biệt phân bố màu nguyên liệu, nhưng không bất biến tuyệt đối với ánh sáng.
3. **Histogram 32 chiều tính thế nào?** 16 H + 8 S + 8 V, histogram riêng từng kênh chuẩn hóa L1 rồi nối.
4. **Vì sao HOG 1764?** 8×8 cell; 7×7 block trượt; 4 cell×9 hướng/block, 49×36.
5. **HOG khác Canny?** HOG tổng hợp histogram hướng gradient và chuẩn hóa block, Canny tạo bản đồ biên nhị phân.
6. **L2-Hys là gì?** Chuẩn hóa L2, giới hạn các giá trị lớn rồi chuẩn hóa lại, giảm ảnh hưởng tương phản cục bộ.
7. **FFT descriptor khác lọc FFT?** Descriptor gom thông tin phổ thành vector; lọc nhân mặt nạ và IFFT để tái tạo ảnh.
8. **Vì sao trừ mean và bỏ DC?** Giảm ảnh hưởng thành phần sáng trung bình; Hann có thể sinh DC trở lại nên loại DC rõ ràng.
9. **Vì sao Hann?** Giảm gián đoạn tại mép, hạn chế spectral leakage; có thể làm yếu thông tin sát rìa.
10. **Vì sao log?** Nén dải động của magnitude để thành phần mạnh không lấn át hoàn toàn thành phần yếu.
11. **Vì sao chia vành?** Tóm tắt phổ theo bán kính tần số, giảm kích thước; đánh đổi mất hướng, pha, vị trí.
12. **Tại sao ghép đặc trưng?** Màu, gradient và tần số bổ sung nhau; cần ablation để chứng minh, không mặc định tốt hơn.
13. **Tại sao StandardScaler fit Train?** Tránh sử dụng thông tin phân bố của tập đánh giá trong quá trình học.
14. **Vì sao cân bằng theo sqrt(d)?** Sau chuẩn hóa, tổng bình phương theo nhóm thường tăng theo số chiều; chia sqrt(d) giảm chi phối của HOG.
15. **SVM làm gì?** Tìm ranh giới phân lớp với margin lớn; SVC nhiều lớp dùng one-vs-one khi fit.
16. **RBF kernel?** K(x,z)=exp(-gamma||x-z||²), biểu diễn quan hệ phi tuyến; gamma điều chỉnh phạm vi ảnh hưởng.
17. **C trong SVM?** Điều chỉnh đánh đổi giữa margin và phạt lỗi huấn luyện.
18. **kNN?** Phân loại bằng nhãn của k vector gần nhất, dựa trên khoảng cách đã chuẩn hóa.
19. **Vì sao PCA chỉ là dự phòng?** Giảm chiều, giảm chi phí; có thể mất thông tin phân biệt, phải fit Train.
20. **Macro-F1?** Trung bình F1 của 30 lớp với trọng số bằng nhau, hữu ích khi dữ liệu mất cân bằng.
21. **Vì sao không dùng Test để tune?** Giữ phép đánh giá cuối độc lập với quá trình chọn cấu hình.
22. **Cache giúp gì?** Tách chi phí đọc ảnh/descriptor khỏi huấn luyện và ablation; checksum và thứ tự hàng bảo đảm tương thích.
23. **Vì sao không tăng cường ảnh mặc định?** Task 3 cho thấy lọc có thể làm mất chi tiết, chưa có bằng chứng tăng Macro-F1.
24. **SVM score là xác suất?** Không; decision score dùng để xếp hạng phù hợp, xác suất cần hiệu chỉnh và đánh giá.
25. **Mô hình nào tốt nhất?** Chưa biết cho đến khi có kết quả Validation và đánh giá Test cuối; không suy luận từ lý thuyết hoặc 5 ảnh minh họa.
