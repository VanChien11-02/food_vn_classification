# KẾ HOẠCH ĐỒ ÁN: NHẬN DẠNG MÓN ĂN VIỆT NAM

**Đề tài:** Ứng dụng nhận dạng món ăn Việt Nam bằng xử lý ảnh số, học máy và học sâu  
**Dataset:** [Vietnamese Foods – Kaggle](https://www.kaggle.com/datasets/quandang/vietnamese-foods) (`quandang/vietnamese-foods`)  
**Phạm vi đã thống nhất:** Khảo sát và sử dụng toàn bộ **30 lớp** của dataset, nếu kiểm tra phiên bản tải về xác nhận đủ 30 lớp và dữ liệu hợp lệ.  
**Môi trường:** Kaggle Notebook; dùng CPU cho khảo sát/trích xuất đặc trưng khi phù hợp và GPU cho MobileNetV2.  
**Định hướng:** Cân bằng giữa xử lý ảnh truyền thống và Deep Learning.  
**Nguyên tắc:** Đánh dấu `[x]` khi hoàn thành; ghi lại cấu hình, seed, phiên bản dataset và kết quả từng lần chạy.

---

## 0. Mục tiêu và phạm vi

### 0.1. Mục tiêu
- Xây dựng hệ thống phân loại ảnh món ăn Việt Nam thành 30 lớp.
- Vận dụng kiến thức ảnh số, không gian màu, histogram, lọc miền không gian, phát hiện biên và biến đổi/lọc miền tần số.
- Xây dựng nhánh học máy truyền thống bằng đặc trưng thiết kế thủ công kết hợp SVM và kNN.
- Xây dựng nhánh học sâu bằng Transfer Learning với MobileNetV2.
- So sánh hai hướng tiếp cận trên cùng tập dữ liệu kiểm tra.
- Xây dựng demo nhận ảnh đầu vào và hiển thị dự đoán, thông tin món ăn tham khảo.

### 0.2. Phạm vi và giới hạn
- Dùng toàn bộ 30 lớp; không tự ý loại lớp chỉ vì lớp đó có ít ảnh. Trước hết khảo sát số lượng và chất lượng từng lớp.
- Với 17.581 ảnh Train (trước khi làm sạch), nhánh cổ điển vẫn chạy được trên toàn bộ Train, nhưng grid search SVM nên chạy trên subset Train phân tầng. Chỉ dùng subset cho huấn luyện chính khi thời gian đo được vượt ngân sách; khi đó phải ghi rõ giới hạn và giữ nguyên tập Validation/Test chung.
- Không khẳng định mô hình ước lượng chính xác calo chỉ từ ảnh. Dinh dưỡng được tra từ bảng tham khảo theo món và khẩu phần người dùng chọn.
- Chức năng gợi ý món tương tự là phần mở rộng; không đánh đồng top-k xác suất phân loại với độ tương đồng hình ảnh.

### 0.3. Số liệu dataset (từ kết quả Task 1; cập nhật lại sau khi làm sạch)

- 30 lớp, tổng **25.136 ảnh** (đọc được hết, đều RGB). Dataset có sẵn 3 split: Train **17.581** (69,94%), Validate **2.515** (10,01%), Test **5.040** (20,05%), tức khoảng **70/10/20**.
- Bảng bên dưới là số ảnh **Train** từng lớp: ít nhất Banh pia (310), nhiều nhất Bun bo Hue (1.071), trung bình khoảng 586 ảnh/lớp; tỉ lệ khoảng **3,5 : 1**, tức mất cân bằng vừa phải. Số ảnh Validate/Test theo từng lớp lấy từ thống kê của notebook Task 1.
- **Quyết định:** giữ nguyên split gốc của dataset, không chia lại; chỉ loại ảnh trùng hoặc nhãn xung đột khỏi manifest sau khi rà soát (xem mục 2). Validate và Test nhỏ hơn Train nên cần ghi số mẫu từng lớp ở hai tập này khi báo cáo.
- Kết quả rà soát Task 1: SHA256 trùng 63 nhóm / 129 tệp (38 nhóm khác nhãn, 40 nhóm khác split, 26 nhóm vừa khác nhãn vừa khác split); pHash mới so sánh trên mẫu 1.500 ảnh; chưa chốt manifest sạch.
- Hệ quả thiết kế: dùng **Macro-F1 làm chỉ số chính** (kèm Accuracy và Top-3), thử `class_weight`, và dùng stratified split.

| # | Lớp | Ảnh Train | # | Lớp | Ảnh Train |
|---:|---|---:|---:|---|---:|
| 1 | Banh beo | 451 | 16 | Bun dau mam tom | 640 |
| 2 | Banh bot loc | 503 | 17 | Bun mam | 541 |
| 3 | Banh can | 520 | 18 | Bun rieu | 805 |
| 4 | Banh canh | 674 | 19 | Bun thit nuong | 522 |
| 5 | Banh chung | 354 | 20 | Ca kho to | 473 |
| 6 | Banh cuon | 798 | 21 | Canh chua | 577 |
| 7 | Banh duc | 463 | 22 | Cao lau | 432 |
| 8 | Banh gio | 448 | 23 | Chao long | 751 |
| 9 | Banh khot | 584 | 24 | Com tam | 659 |
| 10 | Banh mi | 935 | 25 | Goi cuon | 598 |
| 11 | Banh pia | 310 | 26 | Hu tieu | 688 |
| 12 | Banh tet | 480 | 27 | Mi quang | 618 |
| 13 | Banh trang nuong | 556 | 28 | Nem chua | 379 |
| 14 | Banh xeo | 821 | 29 | Pho | 564 |
| 15 | Bun bo Hue | 1071 | 30 | Xoi xeo | 366 |

### 0.4. Phân tầng ưu tiên (để vừa 2 tuần)

- **P1 – bắt buộc (gắn trực tiếp với phiếu điểm, xem 0.5):** khảo sát, làm sạch dữ liệu và chia split chống leakage (2.1); phân tích đặc điểm ảnh đầu vào và vẽ sơ đồ pipeline (1.1); ảnh minh họa tiền xử lý trước/sau kèm lý do, gồm cả augmentation (1.2); nhánh A với **HSV + HOG + FFT** (SVM RBF chính, kNN đối chứng) và MobileNetV2 frozen rồi fine-tune (1.3); định nghĩa rõ **baseline và cải tiến** (1.4, 2.4); đánh giá Test bằng Macro-F1, Accuracy, Top-3, confusion matrix, ảnh đúng/sai (2.2, 2.3); ablation tối thiểu và ít nhất 3 phép biến đổi độ bền vững: sáng, nhiễu, mờ (2.5); demo có ảnh trung gian từng bước (1.5); báo cáo Word đủ 6 phần, có trích dẫn IEEE/APA (mục 3); bảng quyết định thiết kế.
- **P2 – làm nếu P1 ổn:** thí nghiệm độ bền vững đầy đủ (ánh sáng, nhiễu, mờ, độ phân giải, góc chụp, ảnh tự chụp; 25 điểm ở mục 2.5); **mô hình lai** (kết hợp đặc trưng thủ công với đặc trưng CNN) làm cải tiến mạnh cho 1.4; ablation đầy đủ các tổ hợp; có/không CLAHE hoặc Gaussian; `class_weight`; phân tích nhóm món dễ nhầm; bảng dinh dưỡng CSV (phiếu điểm không chấm riêng phần này).
- **P3 – chỉ khi còn dư thời gian:** Canny như một descriptor trong vector; Median/Laplacian/Low-pass/High-pass ngoài một ảnh minh họa; letterbox so với resize trực tiếp; 128×128 so với 224×224; subset-train; món tương tự bằng embedding; Grad-CAM; video hoặc webcam thời gian thực trong demo.
- Chạy song song: trích đặc trưng nhánh A (CPU) trong lúc MobileNetV2 huấn luyện (GPU).
- Trước khi chạy toàn bộ 25.136 ảnh, đo thời gian trên khoảng 200 ảnh để ước lượng tổng thời gian trích đặc trưng; nên tạo và lưu bản thu nhỏ (cạnh dài khoảng 256–512 px) một lần để các bước sau dùng chung.

### 0.5. Đối chiếu với phiếu điểm cuối kỳ (330 điểm)

Phiếu điểm chia 3 mục (giải pháp và cài đặt; thực nghiệm và đánh giá; báo cáo), mỗi mục 110 điểm. Mỗi nội dung 1.1–3.5 giao cho **đúng 1 sinh viên**, sinh viên đó tự quay video vấn đáp phần mình; mỗi sinh viên tối đa 40 điểm/mục và 100 điểm tổng. Mục 3 chấm theo **file báo cáo Word** nộp kèm. Vì vậy mọi thành viên cần hiểu toàn bộ pipeline, nhưng phải nắm sâu phần được giao.

| Nội dung | Điểm | Cần có | Mục trong plan |
|---|---:|---|---|
| 1.1 Phân tích bài toán, ảnh đầu vào, sơ đồ pipeline | 20 | Bảng đặc điểm ảnh (nguồn, kích thước, kênh màu, điều kiện chụp), sơ đồ 4 bước | 1, 3 |
| 1.2 Tiền xử lý và tăng cường | 20 | Ảnh trước/sau, lý do chọn, có augmentation và biến đổi hình học | 3, 5 |
| 1.3 Kỹ thuật/mô hình chính | 30 | HSV+HOG+FFT+SVM/kNN và MobileNetV2; giải thích nguyên lý, tham số | 4, 5 |
| 1.4 Cải tiến | 20 | Định nghĩa baseline, nêu cải tiến, chứng minh bằng số liệu | 5 |
| 1.5 Demo | 20 | Nạp ảnh/camera, hiển thị ảnh trung gian từng bước | 8 |
| 2.1 Bộ dữ liệu | 20 | Nguồn, số lượng, nhãn, split, thống kê phân bố lớp | 0.3, 1, 2 |
| 2.2 Thực nghiệm, độ đo | 25 | Macro-F1, Accuracy, Top-3, P/R/F1, tốc độ (FPS) | 7 |
| 2.3 Phân tích kết quả | 20 | Confusion matrix, ảnh đúng/sai, nguyên nhân | 7 |
| 2.4 So sánh baseline | 20 | Truyền thống, MobileNetV2 frozen, bản cải tiến | 5, 6 |
| 2.5 Độ bền vững, ablation | 25 | Biến đổi sáng/nhiễu/mờ/độ phân giải, ảnh tự chụp, ablation | 6 |
| 3.1–3.5 Báo cáo | 110 | Word đủ 6 phần, hình/bảng đánh số, trích dẫn IEEE/APA, hình thức | 9 |

## 1. Chuẩn bị môi trường và khảo sát dataset

- [ ] Tạo Kaggle Notebook và thêm dataset `quandang/vietnamese-foods`.
- [ ] Kiểm tra ngay Internet của notebook có bật không (cần để tải trọng số ImageNet của MobileNetV2). Nếu không bật được, chuẩn bị file trọng số và thêm vào notebook dưới dạng dataset.
- [ ] Kiểm tra hạn mức GPU còn lại trong tuần và giới hạn thời gian mỗi phiên; lên kế hoạch lưu checkpoint thường xuyên.
- [ ] Kiểm tra cấu trúc thư mục, tên nhãn, định dạng ảnh và cách tổ chức dữ liệu.
- [ ] Xác nhận số lớp thực tế; đối chiếu với phạm vi 30 lớp đã chọn và với bảng số liệu ở mục 0.3 (tổng 25.136 ảnh; Train 17.581, Validate 2.515, Test 5.040).
- [ ] Đếm số ảnh hợp lệ trong từng lớp; lập bảng số lượng và biểu đồ phân bố.
- [ ] Thống kê chiều rộng, chiều cao, tỉ lệ khung hình, dung lượng và định dạng ảnh.
- [ ] Hiển thị ngẫu nhiên nhiều ảnh mỗi lớp; quan sát góc chụp, ánh sáng, nền, khẩu phần và mức đa dạng.
- [ ] Phát hiện ảnh đọc lỗi, ảnh sai nhãn, ảnh không phải món ăn hoặc ảnh có nhiều món.
- [ ] Kiểm tra ảnh trùng tuyệt đối bằng hash (SHA256/MD5).
- [ ] Kiểm tra ảnh gần trùng bằng perceptual hash (pHash) hoặc phương pháp tương đương; xem xét thủ công các nhóm nghi vấn.
- [ ] Nếu có nhiều ảnh từ cùng một nguồn/chuỗi ảnh, lưu thông tin nhóm để tránh nhóm liên quan lọt vào nhiều tập.
- [ ] Cố định random seed và lưu cấu hình thực nghiệm.

**Đầu ra cần lưu:** bảng thống kê lớp, biểu đồ phân bố, lưới ảnh mẫu, danh sách ảnh lỗi/trùng và mô tả dataset thực tế. Số liệu ở mục 0.3 chỉ là số ban đầu; báo cáo phải dùng số liệu sau khi kiểm tra và làm sạch.

## 2. Làm sạch và chia dữ liệu

- [ ] Xác định đơn vị dữ liệu và nhãn từ cấu trúc dataset.
- [ ] Xử lý ảnh lỗi và nhãn sai có căn cứ; ghi lại số lượng và lý do.
- [ ] Loại hoặc gom nhóm ảnh trùng/gần trùng trước khi huấn luyện (split gốc được giữ nguyên).
- [ ] **Giữ nguyên split gốc** của dataset (Train / Validate / Test, khoảng 70/10/20) và không chia lại. Ghi lý do trong báo cáo: split có sẵn, đã rà soát rò rỉ và loại bản sao.
- [ ] Xử lý nhóm SHA256 trùng (63 nhóm, 129 tệp): cùng ảnh khác lớp thì xem ảnh, giữ một bản đúng nhãn ở Train nếu xác định chắc, nếu không chắc thì loại mọi bản; cùng lớp khác split thì giữ ở Train và loại khỏi Validate/Test; cùng lớp cùng split thì giữ một bản. Lưu quyết định ra CSV (sha256, path, action, lý do), không sửa dữ liệu gốc.
- [ ] Chạy pHash trên **toàn bộ** 25.136 ảnh (không chỉ mẫu 1.500), xuất danh sách ứng viên và xem thủ công theo thứ tự: cặp khác split trước, rồi cặp khác lớp. Nếu số cặp gần trùng khác split vượt khoảng 1% Validate/Test, cân nhắc lại việc chia theo nhóm.
- [ ] Tạo manifest sạch (path, split, class) và ghi số ảnh từng lớp từng split trước và sau làm sạch.
- [ ] Kiểm tra `cv2.imread` đọc được mọi ảnh (đặc biệt MPO, BMP, PNG), vì Task 1 kiểm tra bằng Pillow nhưng pipeline dùng OpenCV.
- [ ] Với cross-validation hoặc subset tuning bên trong Train, dùng chia phân tầng (và `StratifiedGroupKFold` nếu đã gom nhóm ảnh trùng).
- [ ] Trong Train, nếu còn nhóm ảnh gần trùng, gom nhóm khi cross-validation để tránh rò rỉ giữa các fold.
- [ ] Lưu danh sách đường dẫn và nhãn của từng tập ra CSV/JSON để tái lập.
- [ ] Kiểm tra số lượng từng lớp trong từng tập và lớp nào có quá ít mẫu.
- [ ] Xác nhận không có ảnh trùng/gần trùng giữa Train, Validation và Test.
- [ ] Không augmentation trước khi chia dữ liệu.

**Quy tắc sử dụng tập dữ liệu**
- Train: học tham số mô hình và fit các bước học từ dữ liệu (ví dụ StandardScaler).
- Validation: chọn siêu tham số, so sánh pipeline, chọn checkpoint và early stopping.
- Test: chỉ đánh giá cuối cùng sau khi đã chốt cấu hình; không dùng để chọn mô hình.

## 3. Khảo sát và tiền xử lý ảnh đầu vào

### 3.1. Pipeline chung
- [ ] Đọc ảnh và kiểm tra ảnh đọc thành công.
- [ ] Xác định rõ định dạng màu OpenCV BGR và chuyển sang RGB khi cần.
- [ ] Khảo sát kích thước đầu vào; dùng 224×224 làm cấu hình ban đầu để phù hợp MobileNetV2 và thuận tiện so sánh.
- [ ] So sánh resize trực tiếp với resize giữ tỉ lệ + padding (letterbox); chọn một cách nhất quán và ghi nhận ảnh hưởng.
- [ ] Chọn nội suy phù hợp khi thu nhỏ (có thể thử `INTER_AREA`).
- [ ] Minh họa ảnh trước/sau resize và giải thích ảnh hưởng đến chi tiết nhỏ.
- [ ] Tách rõ chuẩn hóa pixel cho từng nhánh:
  - Nhánh đặc trưng thủ công: chuyển kiểu dữ liệu và chuẩn hóa theo yêu cầu của từng descriptor/scaler.
  - MobileNetV2: dùng đúng hàm tiền xử lý tương ứng với pretrained backbone, chẳng hạn `tf.keras.applications.mobilenet_v2.preprocess_input` (đầu vào RGB, quy đổi theo quy ước của MobileNetV2). Không chồng thêm một phép chuẩn hóa ImageNet khác nếu đã dùng hàm này.

### 3.2. Thí nghiệm xử lý ảnh
Các kỹ thuật dưới đây không mặc định áp dụng tất cả lên mọi ảnh. Mỗi kỹ thuật cần có ảnh minh họa, lý do và thí nghiệm đối chứng.

**Phân mức:** Grayscale, Histogram, HSV, Gaussian, Sobel, Canny, FFT là **P1** (mỗi kỹ thuật một hình minh họa trên cùng vài ảnh đại diện). Thí nghiệm đối chứng CLAHE/Gaussian là **P2**. Median, Laplacian, Low-pass/High-pass chỉ là **P3** (một ảnh minh họa, không đưa vào pipeline).

- [ ] Grayscale: tạo ảnh xám cho Canny/FFT/HOG khi cấu hình yêu cầu.
- [ ] Histogram: khảo sát histogram mức xám và histogram màu.
- [ ] HSV: chuyển màu và khảo sát phân bố H, S, V.
- [ ] Gaussian Blur: thử kernel nhỏ (ví dụ 3×3); đánh giá trước khi dùng cho Canny hoặc thí nghiệm giảm nhiễu.
- [ ] Median Filter: chỉ thử khi có nhiễu dạng phù hợp; không dùng mặc định.
- [ ] Histogram Equalization/CLAHE: thử trên kênh sáng (V của HSV hoặc L của LAB), không cân bằng riêng rẽ các kênh RGB.
- [ ] Sobel: minh họa gradient theo x, y và độ lớn gradient.
- [ ] Canny: minh họa ảnh biên và khảo sát ngưỡng.
- [ ] FFT/DFT: minh họa phổ magnitude log và phase; phân tích một số ảnh đại diện.
- [ ] Nếu thử lọc miền tần số (Low-pass/High-pass), lưu ảnh kết quả và so sánh với ảnh gốc; không mặc định coi bộ lọc này là bước tăng độ chính xác phân loại.

**Đầu ra:** ảnh trước/sau từng phép biến đổi, thông số sử dụng, nhận xét ưu/nhược và quyết định có đưa vào pipeline phân loại hay chỉ trình bày như thí nghiệm.

## 4. Nhánh A – Xử lý ảnh truyền thống + đặc trưng thủ công + Machine Learning

### 4.1. Xây dựng descriptor
- [ ] **HSV Histogram:** thử histogram H-S hoặc H-S-V; chuẩn hóa histogram để có vector đặc trưng.
- [ ] **HOG:** tính trên ảnh xám **128×128**, cell **16×16**, block 2×2, 9 hướng, cho vector khoảng **1.764 chiều**. Không dùng cấu hình mặc định trên ảnh 224×224 (cell 8×8) vì cho khoảng 26.000 chiều, làm SVM RBF rất chậm. Ghi lại cấu hình và độ dài vector; nếu cần giảm chiều, thử PCA.
- [ ] **Canny (mặc định chỉ minh họa, P3 nếu đưa vào vector):** HOG đã dựa trên gradient nên thông tin biên bị trùng. Canny là bản đồ biên, không tự nó là vector đặc trưng cố định; nếu muốn đưa vào, phải định nghĩa cách tổng hợp (mật độ biên, histogram hướng) và đánh giá bằng ablation.
- [ ] **FFT descriptor:** chuyển ảnh xám, áp cửa sổ Hanning nếu cần, tính FFT 2D và fftshift, lấy log-magnitude; chia phổ thành các vành đồng tâm và tính năng lượng/trung bình theo từng vành.
- [ ] Lưu vector đặc trưng và nhãn theo từng tập để tránh trích xuất lại.
- [ ] Kiểm tra NaN/Inf, kích thước vector và thứ tự nhãn.

### 4.2. Thí nghiệm đặc trưng
- [ ] A1: HSV Histogram riêng.
- [ ] A2: HOG riêng.
- [ ] A3 (P3): descriptor Canny/gradient riêng, chỉ làm khi còn thời gian.
- [ ] A4: FFT descriptor riêng.
- [ ] A5 (P1): kết hợp **HSV + HOG + FFT** làm cấu hình chính; thêm Canny chỉ như thí nghiệm P3.
- [ ] So sánh từng nhóm để xác định đóng góp thực tế; không mặc định kết hợp càng nhiều đặc trưng càng tốt.

### 4.3. Huấn luyện bộ phân loại
- [ ] Dùng `StandardScaler` hoặc phương pháp phù hợp; chỉ `fit` trên vector Train, sau đó `transform` Validation/Test.
- [ ] Đóng gói scaler và classifier trong Pipeline của scikit-learn nếu phù hợp để tránh leakage.
- [ ] **kNN:** thử một số giá trị k; khoảng cách được tính trên vector đặc trưng, không phải trực tiếp trên ảnh pixel.
- [ ] **SVM RBF:** thử C và gamma bằng validation hoặc cross-validation chỉ trên Train; ghi lại không gian tìm kiếm và cấu hình tốt nhất. Với khoảng 17.600 mẫu và 30 lớp, tune trên một subset Train phân tầng (hoặc lưới nhỏ) rồi huấn luyện lại trên toàn bộ Train với cấu hình tốt nhất.
- [ ] Phương án dự phòng nếu SVC quá chậm: PCA giảm chiều trước SVC, hoặc `LinearSVC`/`SGDClassifier`; ghi rõ vì sao đổi.
- [ ] Thử `class_weight='balanced'` (P2) và so sánh Macro-F1 với bản không dùng trọng số.
- [ ] Nếu dùng cross-validation và có nhóm ảnh trùng/gần trùng, dùng `StratifiedGroupKFold` để không rò rỉ giữa các fold.
- [ ] Lưu model, scaler, cấu hình descriptor và thứ tự lớp.
- [ ] Đánh giá trên Validation bằng Accuracy, Macro-F1 và Confusion Matrix.

### 4.4. Kiểm soát thời gian
- [ ] Đo thời gian trích xuất đặc trưng và thời gian huấn luyện riêng.
- [ ] Bắt đầu với toàn bộ Train (17.581 ảnh trước khi làm sạch) nếu thời gian đo thử cho phép.
- [ ] Nếu cần giảm tải, chỉ giới hạn số mẫu **Train** mỗi lớp trong thí nghiệm kiểm soát; không thay đổi tập Test dùng chung.
- [ ] So sánh kết quả full-train với subset-train nếu thời gian cho phép và ghi rõ số mẫu.

## 5. Nhánh B – Deep Learning với MobileNetV2

- [ ] Xây pipeline đọc ảnh theo batch, resize và tiền xử lý đúng chuẩn MobileNetV2.
- [ ] Augmentation chỉ áp dụng cho Train (ví dụ lật ngang nếu phù hợp, xoay nhẹ, zoom/crop nhẹ, thay đổi sáng vừa phải). Không augmentation Validation/Test.
- [ ] Nạp MobileNetV2 pretrained trên ImageNet (kiểm tra trọng số tải được, xem mục 1); thay classifier cuối bằng lớp đầu ra 30 lớp.
- [ ] Giai đoạn 1: freeze backbone, huấn luyện phần classifier.
- [ ] Theo dõi train/validation loss và accuracy; tính thêm Macro-F1 trên Validation sau mỗi giai đoạn vì dữ liệu mất cân bằng. Thử `class_weight` (P2).
- [ ] Dùng checkpoint tốt nhất theo chỉ số Validation đã chọn; có thể dùng EarlyStopping và ReduceLROnPlateau.
- [ ] Giai đoạn 2: tùy kết quả, mở một số layer cuối để fine-tune với learning rate nhỏ.
- [ ] Fine-tune đúng cách với Batch Normalization: gọi backbone với `training=False`, giữ các lớp BatchNorm đóng băng khi mở một số khối cuối, dùng learning rate nhỏ (ví dụ cỡ 1e-5); không mở toàn bộ backbone ngay từ đầu.
- [ ] Lưu lịch sử huấn luyện, cấu hình, checkpoint và thời gian.
- [ ] Đánh giá trên Validation bằng Accuracy, Macro-F1 và Confusion Matrix.

### Baseline và cải tiến (phiếu điểm 1.4 và 2.4)
- [ ] Định nghĩa **baseline 1**: HSV + HOG + FFT với SVM RBF (phương pháp xử lý ảnh truyền thống).
- [ ] Định nghĩa **baseline 2**: MobileNetV2 frozen (mô hình gốc chưa cải tiến).
- [ ] Chốt ít nhất một **cải tiến**, nêu rõ so với baseline nào và vì sao kỳ vọng tốt hơn: (i) tối thiểu: fine-tune cùng augmentation và xử lý mất cân bằng; (ii) **mô hình lai (P2)**: nối vector pooled của MobileNetV2 với đặc trưng HSV/FFT rồi huấn luyện SVM hoặc Logistic Regression, hoặc kết hợp xác suất hai nhánh (late fusion); (iii) thêm tiền xử lý CLAHE/Gaussian nếu ablation cho thấy có ích.
- [ ] Lập bảng so sánh baseline và cải tiến trên cùng Test; ghi cả trường hợp cải tiến không giúp ích và giải thích.

## 6. Thực nghiệm đối chứng (Ablation Study)

Ưu tiên thực hiện theo thứ tự; không cần chạy mọi tổ hợp có thể có.

### Nhóm bắt buộc/ưu tiên cao
- [ ] So sánh HSV, HOG, Canny, FFT riêng và một số tổ hợp đặc trưng.
- [ ] SVM so với kNN trên cùng vector đặc trưng.
- [ ] Nhánh truyền thống tốt nhất so với MobileNetV2.
- [ ] MobileNetV2 frozen backbone so với fine-tuning.
- [ ] (P2) Có/không CLAHE hoặc Gaussian trên một cấu hình kiểm soát để xem ảnh hưởng thực tế.
- [ ] (P2) Có/không `class_weight` cho SVM và MobileNetV2, so sánh theo Macro-F1.

### Độ bền vững (phiếu điểm 2.5, P2)
Ablation ở trên đã đóng góp cho mục 2.5; tối thiểu hãy làm ablation cùng ít nhất 3 loại biến đổi (sáng, nhiễu, mờ).
- [ ] Tạo các phiên bản Test bị biến đổi (chỉ từ tập Test, không dùng để tune): đổi độ sáng (hoặc gamma), nhiễu Gaussian, nhiễu muối tiêu, làm mờ Gaussian, giảm độ phân giải rồi phóng lại, xoay/cắt nhẹ, nén JPEG.
- [ ] Mỗi biến đổi dùng 2–3 mức cường độ; ghi rõ tham số và seed; đánh giá cả baseline truyền thống và MobileNetV2 bằng Macro-F1.
- [ ] Vẽ biểu đồ độ suy giảm theo mức cường độ; nhận xét nhánh nào bền hơn và liên hệ lý thuyết (nhiễu và lọc, ánh sáng và CLAHE, mờ và tần số cao).
- [ ] Thử có/không bước tiền xử lý (Gaussian hoặc CLAHE) trên ảnh nhiễu hoặc thiếu sáng để xem có bù được không.
- [ ] Bộ kiểm tra khác: ảnh tự chụp ngoài dataset (khoảng 50–100 ảnh, nhiều món, nhiều điều kiện); ghi rõ cách gán nhãn và không dùng để huấn luyện.

### Nhóm mở rộng (P3), chỉ làm khi P1 và P2 đã xong
- [ ] Kích thước ảnh 128×128 so với 224×224.
- [ ] Resize trực tiếp so với giữ tỉ lệ + padding.
- [ ] Số mẫu Train mỗi lớp khác nhau đối với SVM/kNN.
- [ ] Thử tham số C/gamma của SVM và k của kNN.

**Nguyên tắc:** mỗi so sánh chỉ thay đổi một yếu tố chính; giữ cùng split, cùng tập test và cùng cách tính metric. Ghi cả kết quả âm tính (kỹ thuật không cải thiện) thay vì chỉ chọn kết quả đẹp.

## 7. Đánh giá cuối cùng trên Test

- [ ] Chốt pipeline và siêu tham số dựa trên Validation.
- [ ] Chỉ sau khi chốt mới chạy đánh giá Test.
- [ ] Đánh giá tất cả mô hình cuối cùng trên cùng tập Test.
- [ ] Báo cáo Macro-F1 (chỉ số chính), Accuracy, **Top-3 accuracy**, và Precision, Recall, F1 theo lớp. Ghi rõ số mẫu Test của từng lớp (Test có 5.040 ảnh, trung bình khoảng 168 ảnh/lớp) để đánh giá độ tin cậy của chỉ số theo lớp.
- [ ] Vẽ Confusion Matrix.
- [ ] Phân tích cặp món thường bị nhầm và liên hệ với màu sắc, hình dạng, kết cấu, góc chụp hoặc nền ảnh. Gợi ý nhóm cần kiểm tra (giả thuyết, phải dựa vào confusion matrix thật): Banh chung/Banh tet; Banh beo/Banh bot loc/Banh khot/Banh can/Banh xeo; Bun bo Hue/Bun rieu/Hu tieu/Banh canh/Mi quang/Cao lau; Banh cuon/Goi cuon.
- [ ] Hiển thị lưới ảnh dự đoán đúng và sai kèm nhãn thật, nhãn dự đoán và điểm; phân tích nguyên nhân từng nhóm lỗi (màu giống nhau, ánh sáng, góc chụp, nhiều món, nền).
- [ ] (P3) Grad-CAM cho MobileNetV2 để xem vùng ảnh mô hình dựa vào khi dự đoán sai.
- [ ] Đo thời gian suy luận trên một ảnh, quy ra FPS cho từng mô hình (nhánh truyền thống gồm cả thời gian trích đặc trưng) và ghi rõ môi trường đo.
- [ ] Không điều chỉnh mô hình dựa trên Test; nếu có thay đổi sau khi xem Test, cần một tập đánh giá độc lập mới để kết luận khách quan.

## 8. Ứng dụng demo

- [ ] Chọn mô hình cuối cùng và lưu model, scaler, cấu hình tiền xử lý, mapping nhãn.
- [ ] (P2, phiếu điểm không chấm riêng phần này) Tạo bảng CSV dinh dưỡng cho đủ 30 món, có nguồn tham khảo, đơn vị và khẩu phần chuẩn (việc này tốn thời gian tra cứu, nên làm song song khi chờ train).
- [ ] Viết hàm dự đoán nhận ảnh, áp dụng đúng pipeline lúc huấn luyện và trả về nhãn/top-k cùng điểm dự đoán.
- [ ] Phân biệt điểm xác suất/độ tin cậy đã hiệu chỉnh hay chưa; không diễn giải điểm softmax là xác suất chắc chắn tuyệt đối.
- [ ] Cho người dùng nạp ảnh từ file và từ camera (ví dụ `st.camera_input`); video hoặc webcam thời gian thực là P3.
- [ ] Hiển thị **ảnh trung gian của từng bước** (phiếu điểm 1.5): ảnh gốc, ảnh resize, ảnh xám, các kênh H/S/V, ảnh sau Gaussian/CLAHE, bản đồ biên Sobel hoặc Canny, phổ FFT magnitude, hình minh họa HOG, rồi kết quả top-3.
- [ ] Cho chọn mô hình (nhánh truyền thống, MobileNetV2, bản cải tiến) để so sánh kết quả trực tiếp trên cùng ảnh.
- [ ] Dùng Streamlit để tải ảnh và hiển thị kết quả. Streamlit không phù hợp chạy trực tiếp trong notebook Kaggle: tải model, scaler, mapping nhãn về máy và chạy cục bộ (hoặc dùng Gradio nếu muốn chạy ngay trong notebook). Chốt cách này sớm.
- [ ] (P2) Hiển thị thông tin dinh dưỡng tham khảo theo món và khẩu phần người dùng chọn.
- [ ] Ghi rõ calo là ước lượng tham khảo, không được suy ra chính xác chỉ từ ảnh.
- [ ] (P3) Gợi ý món tương tự bản đơn giản: lấy vector pooled của MobileNetV2 (trước lớp phân loại), chuẩn hóa và tính cosine similarity với các ảnh Train để tìm ảnh/món gần nhất; top-3 phân loại không đồng nghĩa với top-3 ảnh tương tự.
- [ ] Thử ảnh tự chụp ngoài dataset, ghi nhận trường hợp mô hình hoạt động tốt và thất bại.

## 9. Báo cáo

- [ ] Soạn báo cáo bằng **Word** với đủ 6 phần theo phiếu điểm 3.1: Giới thiệu; Cơ sở lý thuyết xử lý ảnh; Phương pháp đề xuất; Thực nghiệm; Kết luận và hướng phát triển; Tài liệu tham khảo. Hai file `.md` hiện tại chỉ là bản nháp và ghi chú, không thay thế báo cáo nộp.
- [ ] Đánh số và chú thích mọi hình, bảng ("Hình 1", "Bảng 1"), và tham chiếu tới chúng trong nội dung (3.3).
- [ ] Chọn một chuẩn trích dẫn (IEEE hoặc APA), dùng nhất quán và có trích dẫn trong nội dung (3.4). Danh sách nguồn gợi ý ở mục 17 của file lý thuyết; kiểm tra lại thông tin xuất bản, đặc biệt lần xuất bản của giáo trình Gonzalez & Woods.
- [ ] Mô tả quá trình khảo sát, thử nghiệm, kết quả âm tính và các quyết định đã đổi (3.2).
- [ ] Kiểm tra hình thức: mục lục, danh mục hình/bảng, font, căn lề, đúng quy định môn học (3.5).
- [ ] Giới thiệu bài toán, mục tiêu và phạm vi 30 lớp.
- [ ] Mô tả dataset thực tế: nguồn, cấu trúc, số lớp, số ảnh từng lớp, chất lượng và phân bố.
- [ ] Trình bày cơ sở lý thuyết: ảnh số, không gian màu, histogram, lọc miền không gian, biên, Fourier/miền tần số, đặc trưng, SVM/kNN, CNN/Transfer Learning.
- [ ] Trình bày pipeline bằng sơ đồ và giải thích lý do từng bước.
- [ ] Đưa vào báo cáo **bảng quyết định thiết kế** (quyết định, phương án thay thế, lý do chọn, bằng chứng thực nghiệm); mẫu ở mục 12 của file lý thuyết.
- [ ] Nêu rõ dữ liệu Train mất cân bằng (3,5 : 1) và cách xử lý.
- [ ] Mô tả cách chia Train/Validation/Test và biện pháp chống leakage.
- [ ] Trình bày thiết lập thí nghiệm, tham số, môi trường Kaggle và cấu hình GPU.
- [ ] Trình bày kết quả bằng bảng, biểu đồ, confusion matrix và ví dụ trực quan.
- [ ] Phân tích vì sao các nhóm đặc trưng/mô hình có kết quả khác nhau.
- [ ] Nêu hạn chế: mất cân bằng, ảnh ngoài phân phối, món tương tự, ảnh nhiều món, calo theo khẩu phần.
- [ ] Trình bày demo và hướng phát triển.
- [ ] Ghi nguồn dataset, tài liệu môn học, OpenCV, scikit-learn, TensorFlow/Keras và MobileNetV2.

## 10. Chuẩn bị bảo vệ

- [ ] Xác định các nội dung 1.1–3.5 được giao cho từng thành viên (nếu làm theo nhóm); mỗi người chuẩn bị video vấn đáp riêng cho phần mình và dán link vào phiếu điểm.
- [ ] Với mỗi nội dung được giao: một câu tóm tắt, hình/bảng minh họa chính, và hai câu hỏi dự kiến kèm trả lời.
- [ ] Giải thích sampling, quantization, spatial resolution và intensity resolution.
- [ ] Giải thích BGR/RGB, Grayscale, HSV và histogram.
- [ ] Giải thích kernel, convolution, Gaussian, Median, Sobel và các bước Canny.
- [ ] Giải thích DFT/FFT, fftshift, magnitude, phase, low-pass và high-pass.
- [ ] Giải thích vì sao chọn HSV/HOG/Canny/FFT và cách biến chúng thành vector đặc trưng.
- [ ] Giải thích SVM RBF, C, gamma, kNN và khoảng cách giữa vector đặc trưng.
- [ ] Giải thích CNN, Transfer Learning, MobileNetV2, freeze và fine-tune.
- [ ] Giải thích Train/Validation/Test, stratified split, leakage, augmentation và scaler.
- [ ] Giải thích Accuracy, Precision, Recall, F1, Macro-F1 và Confusion Matrix.
- [ ] Chuẩn bị trả lời về overfitting, underfitting và các trường hợp phân loại sai.
- [ ] Học bảng quyết định thiết kế: với mỗi lựa chọn, trả lời được "vì sao không dùng phương án khác".
- [ ] Chạy thử notebook/demo và chuẩn bị ảnh dự phòng.

---

## Mức tối thiểu nếu thiếu thời gian

- [ ] Khảo sát đầy đủ 30 lớp và làm sạch dữ liệu.
- [ ] Chia Train/Validation/Test, lưu split và chống leakage.
- [ ] Nhánh truyền thống: HSV Histogram + HOG + FFT (Canny chỉ minh họa); SVM RBF là mô hình chính, kNN làm đối chứng.
- [ ] Nhánh MobileNetV2: frozen backbone; fine-tune nếu còn thời gian.
- [ ] Một số thí nghiệm ablation có kiểm soát (ít nhất: từng nhóm đặc trưng riêng so với ghép, và frozen so với fine-tune).
- [ ] Đánh giá các mô hình trên cùng Test.
- [ ] Định nghĩa baseline (truyền thống, MobileNetV2 frozen) và ít nhất một cải tiến có số liệu so sánh.
- [ ] Ít nhất 3 phép biến đổi độ bền vững (sáng, nhiễu, mờ) trên Test.
- [ ] Demo Streamlit nạp ảnh/camera, hiển thị ảnh trung gian từng bước và kết quả top-3; dinh dưỡng tham khảo nếu còn thời gian.
- [ ] Báo cáo Word đủ 6 phần, hình/bảng đánh số, trích dẫn IEEE hoặc APA.
- [ ] Báo cáo giải thích rõ các kỹ thuật xử lý ảnh đã thực sự triển khai.
