# V1 · Task 3 — Tiền xử lý và tăng cường ảnh

[Mục lục báo cáo](../../bao_cao.md) · [task3-image-preprocessing](../../../notebooks/v1/task3-image-preprocessing.ipynb)

**Đồ án:** Ứng dụng nhận dạng món ăn Việt Nam – Digital Image Processing.  
**Trạng thái:** Hoàn thành phạm vi 8 bước theo plan Task 3; kiểm thử kỹ thuật đạt.  
**Nguồn kết quả:** [task3-image-preprocessing.ipynb](../../../notebooks/v1/task3-image-preprocessing.ipynb) (21 cell, 10 cell code có execution count 1–10, tám ảnh output, không có output lỗi). Đã đọc code, bảng console và quan sát tám hình nhúng. Không chạy lại Kaggle hoặc tải độc lập artifact HF trong lần nghiệm thu này.\
**Môi trường:** Kaggle CPU; OpenCV, NumPy, Pandas, Matplotlib, Hugging Face Hub.

## 1. Mục tiêu và phạm vi

Vận dụng Lecture 02–04 và bài thực hành OpenCV vào ảnh món ăn; hiểu tác dụng của biến đổi cường độ, lọc không gian, gradient, biến đổi Fourier và lọc tần số; tạo minh chứng cho báo cáo, vấn đáp và demo. Phân biệt xử lý ảnh với trích xuất đặc trưng và phân loại. Không kết luận tăng Accuracy/Macro-F1 khi chưa có thực nghiệm mô hình.

Chỉ dùng năm ảnh Train, các thí nghiệm độc lập trên ảnh resize 224×224. Một ảnh tạo thiếu sáng, hai ảnh tạo nhiễu giả lập. Không tạo thêm dữ liệu huấn luyện, không thay đổi manifest hoặc split, không dùng Val/Test để chọn kỹ thuật, không xử lý hàng loạt 25.032 ảnh.

## 2. Input kế thừa và cấu hình

| Thành phần | Giá trị |
|---|---|
| Dataset | `quandang/vietnamese-foods` |
| HF repo (model) | `vchiendev/food_vn_classification` |
| Cache key | `dd1a08753f303050e45f` |
| Task 1 revision | `221599cf222c9d2469d238e9fb0b39e017162604` |
| Task 2 revision | `7c2d70946feafc7cc26106607eaa8ef14a225e13` |
| Task 1 artifacts | `manifest_sha256_filtered.csv`, `class_mapping.json`, `cleaning_summary.json` |
| Task 2 artifacts | `data_pipeline.py`, `data_config.json`, `pipeline_check.json` |
| Dataset chính thức | 25.032 ảnh, 30 lớp; Train 17.527, Val 2.499, Test 5.006 |
| Seed / kích thước minh họa | 42 / 224×224 |
| Kiểu dữ liệu | RGB/gray uint8; gradient float32; phổ FFT phức và lọc tần số float64 |

Notebook tải Task 2 tại revision cố định, xác nhận status passed, hash module, cache key và revision Task 1; dùng module Task 2 để nạp manifest, kiểm tra mapping và hash manifest. Không tải lại hash ảnh. Các thông tin split được kế thừa từ Task 1–2; không quét lại toàn bộ ảnh.

## 3. Quy trình và input/output từng bước

| Bước | Tại sao thực hiện | Input | Output và kiểm thử |
|---|---|---|---|
| 3.1 Nạp pipeline | Tái lập thí nghiệm, cùng nguồn dữ liệu | Artifact Task 1–2, dataset Kaggle | 5 RGB/gray 224×224, `sample_manifest.csv`, `sample_originals.png`; đúng Train, mapping, shape |
| 3.2 Màu/histogram | Mô tả màu và cường độ, nền tảng HSV | RGB 5 ảnh | HSV, gray, histogram RGB/gray/H/S/V, `color_histograms.png`; 35 histogram chuẩn hóa |
| 3.3 Cường độ | Khảo sát thiếu sáng và tương phản | S02 RGB và ảnh tối ×0,5 | Gamma, HE, CLAHE trên V; bảng mean/std V, `intensity_examples.png`; 6 biến thể |
| 3.4 Lọc không gian | Hiểu giảm nhiễu và mất chi tiết | S01/S03 gray, nhiễu Gaussian và muối tiêu | Average/Gaussian/Median, MAE, `spatial_filters.png`; 21 bản ghi gồm cả đối chứng |
| 3.5 Biên | Hiểu gradient và nền tảng HOG | 5 gray sạch | Gx/Gy, magnitude, hướng, Laplacian, Canny, `edge_examples.png`; kiểm tra float hữu hạn và biên nhị phân |
| 3.6 FFT | Hiểu biểu diễn tần số | 5 gray sạch | FFT, log magnitude, phase, IFFT, `fft_spectrum.png`; kiểm tra tái tạo, DC và phần ảo |
| 3.7 Lọc tần số | Hiểu mặt nạ, IFFT và điều kiện biên | 5 gray, tín hiệu 1D và kernel hữu hạn | LPF/HPF, `frequency_filters.png`, `padding_example.png`; kiểm tra mặt nạ bổ sung và tích chập tuyến tính |
| 3.8 Tổng hợp | Tái sử dụng và ghi lại quyết định | Các kết quả trên | Module, config, CSV, checks JSON, 8 hình; commit HF |

## 4. Kết quả, lý thuyết và nhận xét từng bước

### 4.1. Nạp pipeline và chọn mẫu

Sắp xếp relative_path trong từng lớp rồi sample seed 42. Tất cả đều thuộc Train; ảnh gốc giữ để minh họa, các phép xử lý dùng bản resize trực tiếp 224×224 từ Task 2.

| ID | class_name | class_id | relative_path | Gốc W×H |
|---|---|---:|---|---|
| S01 | Banh mi | 9 | Images/Train/Banh mi/215.jpg | 576×330 |
| S02 | Bun bo Hue | 14 | Images/Train/Bun bo Hue/1037.jpg | 600×450 |
| S03 | Com tam | 23 | Images/Train/Com tam/86.jpg | 751×532 |
| S04 | Banh xeo | 13 | Images/Train/Banh xeo/725.jpg | 500×375 |
| S05 | Goi cuon | 24 | Images/Train/Goi cuon/24.jpg | 1080×810 |

Hình 3.1 – `sample_originals.png`: có sự đa dạng về màu, hình dạng, kết cấu và bố cục; resize vuông có thể biến dạng hình học. Chỉ là mẫu minh họa, không đại diện thống kê. S02 dùng thí nghiệm tối; S01/S03 dùng nhiễu; cả năm dùng màu, gradient, FFT.

![Năm ảnh gốc](../../../images/v1/03-preprocessing/sample_originals.png)

*Năm ảnh gốc*


### 4.2. Màu và histogram

OpenCV RGB→HSV với H∈[0,179], S/V∈[0,255]; gray từ Task 2. Histogram h(k) đếm pixel; p(k)=h(k)/(M×N), tổng bằng 1. Gray và mỗi kênh RGB dùng 256 bins; H/S/V lần lượt 16/8/8 bins, chuẩn hóa riêng từng kênh. Có 7 histogram/ảnh, tổng 35; sai số tổng xác suất tối đa 2.220446049250313e-16. Nếu ghép H/S/V thành vector 32 chiều thì từng khối có tổng 1, toàn vector có tổng 3 trước chuẩn hóa bổ sung; không phải histogram liên hợp 3D.

Hình 3.2 – `color_histograms.png`: bánh mì có màu nâu cam và xanh rau; bún bò có đỏ cam và xanh; cơm tấm có vùng cơm sáng và thịt tối; bánh xèo có vàng/xanh; gỏi cuốn có bánh tráng sáng và nền tối. Histogram không mã hóa vị trí và có thể chịu ảnh hưởng của nền. H hiển thị dạng scalar với colormap hue, không phải ảnh RGB. Quyết định: giữ HSV histogram cho Task 4; chưa chứng minh khả năng phân biệt lớp.

![Histogram màu](../../../images/v1/03-preprocessing/color_histograms.png)

*Histogram màu*


### 4.3. Gamma, Histogram Equalization (HE), CLAHE

Tạo ảnh tối bằng nhân RGB với 0,5, làm tròn/clip uint8. Áp dụng từng phương pháp độc lập trên V của HSV rồi chuyển lại RGB. Gamma: s=255(r/255)^gamma; gamma <1 làm sáng, >1 làm tối, =1 giữ nguyên (kiểm tra LUT trên ramp). HE ánh xạ cường độ dựa trên CDF toàn cục, CLAHE dùng tile cục bộ và giới hạn histogram. CLAHE clipLimit=2, tileGridSize=(8,8). Xử lý V giảm nguy cơ biến đổi quan hệ màu so với cân bằng từng kênh RGB nhưng không bảo đảm màu cảm nhận bất biến.

| Biến thể S02 | Mean V | Std V |
|---|---:|---:|
| Gốc | 149.123984 | 59.882495 |
| Tối ×0,5 | 74.557757 | 29.948389 |
| Gamma 0,6 | 118.093052 | 35.537806 |
| Gamma 1,5 | 42.998904 | 21.689204 |
| HE | 128.150829 | 74.764266 |
| CLAHE | 104.822684 | 44.044954 |

Hình 3.3 – `intensity_examples.png`: Gamma 0,6 làm sáng; 1,5 làm tối. HE tạo độ phân tán V lớn nhất; CLAHE cải thiện cục bộ với độ phân tán thấp hơn HE. Các giá trị mean/std là mô tả cường độ V, không phải thước đo trực tiếp chất lượng thị giác hoặc phân loại. Gamma/HE/CLAHE chỉ khảo sát; CLAHE là ứng viên ablation nếu đủ thời gian, không áp mặc định.

![Biến đổi cường độ](../../../images/v1/03-preprocessing/intensity_examples.png)

*Biến đổi cường độ*


### 4.4. Lọc không gian và nhiễu

Gaussian noise mean=0, sigma=10; salt-pepper xác suất 0,02 mỗi pixel, chia đều hai cực. Nhiễu giả lập trên ảnh gray, RNG seed 42, clip uint8. So sánh cùng ảnh nhiễu: Average đồng trọng số, Gaussian trọng số gần tâm lớn hơn, Median lấy trung vị (phi tuyến). Kernel 3×3; thêm Gaussian 5×5 cho S01 Gaussian noise. Average/Gaussian dùng REFLECT_101; Median dùng REPLICATE nội bộ OpenCV. So sánh cùng đầu vào nhưng điều kiện biên không hoàn toàn đồng nhất.

MAE = (1/(MN)) sum |g(x,y)-f(x,y)|, tính trên float để tránh underflow uint8. f là ảnh gốc trước thêm nhiễu giả lập, không khẳng định là ảnh thực tế không có nhiễu.

| Nhiễu | Phương pháp | S01 Bánh mì | S03 Cơm tấm |
|---|---|---:|---:|
| Gaussian | Gốc đối chứng | 0 | 0 |
| Gaussian | Chưa lọc | 7.958 | 7.998 |
| Gaussian | Average 3×3 | 5.947 | 5.690 |
| Gaussian | Gaussian 3×3 | **5.222** | **5.092** |
| Gaussian | Median 3×3 | 5.879 | 5.566 |
| Gaussian | Gaussian 5×5 | 6.191 | Không thử |
| Muối tiêu | Gốc đối chứng | 0 | 0 |
| Muối tiêu | Chưa lọc | **2.573** | **2.611** |
| Muối tiêu | Average 3×3 | 6.845 | 6.406 |
| Muối tiêu | Gaussian 3×3 | 5.914 | 5.576 |
| Muối tiêu | Median 3×3 | 3.526 | 3.040 |

Hình 3.4 – `spatial_filters.png`. Gaussian 3×3 giảm MAE khoảng 34,38%/36,33% với nhiễu Gaussian trên hai mẫu. Gaussian 5×5 kém hơn 3×3 trên S01; có thể do làm mất chi tiết. Với muối tiêu, Median tốt nhất trong các bộ lọc nhưng **không tốt hơn ảnh chưa lọc theo MAE**. Giải thích khả dĩ: nhiễu thưa, tác động lọc toàn ảnh làm biến đổi pixel hợp lệ/chi tiết, MAE tính trên toàn ảnh. Đây là giả thuyết giải thích, chưa đo riêng từng vùng; không kết luận Median luôn kém với muối tiêu. Không chỉnh mức nhiễu để làm đẹp kết quả. Không áp giảm nhiễu đại trà. MAE không phải Accuracy và không đánh giá độ bền vững classifier.

![Lọc trong miền không gian](../../../images/v1/03-preprocessing/spatial_filters.png)

*Lọc trong miền không gian*


### 4.5. Gradient và biên

Sobel k=3 xấp xỉ đạo hàm theo x,y; magnitude=sqrt(Gx²+Gy²); theta=atan2(Gy,Gx). Laplacian dựa trên đạo hàm bậc hai, nhạy với nhiễu, có Gaussian 3×3 trước khi tính. Canny cũng có Gaussian 3×3, ngưỡng 50/150, thử 100/200 trên S01, L2gradient=False (mặc định độ lớn gradient L1 bên trong Canny). Canny thêm NMS, ngưỡng kép, hysteresis. Gradient và Laplacian giữ float32 có dấu; bản đồ Canny uint8 0/255. Hướng gradient được tính/kiểm tra nhưng không có cột hình hướng riêng trong figure.

Hình 3.5 – `edge_examples.png`: Gx/Gy thể hiện biến thiên theo từng hướng, gỏi cuốn có đường nét xếp hàng rõ. Canny ngưỡng cao hơn trên bánh mì cho ít cạnh hơn. Biên có thể phản ánh cả vật thể phụ, nền. HOG sẽ tổng hợp hướng và độ lớn gradient cục bộ, không nhất thiết sử dụng trực tiếp output Sobel này; Canny chỉ minh họa, không làm descriptor chính.

![Phát hiện biên](../../../images/v1/03-preprocessing/edge_examples.png)

*Phát hiện biên*


### 4.6. Fourier Transform

DFT 2D: F(u,v)=sum f(x,y) exp[-j2π(ux/M+vy/N)]. FFT là thuật toán tính DFT; FFT shift đưa DC về tâm. Magnitude |F| và phase arg(F); log(1+|F|) chỉ để hiển thị. IFFT cần phổ phức và ifftshift, không dùng riêng log-magnitude. Với quy ước FFT không chuẩn hóa thuận, F(0,0)/(MN) bằng mean gray.

Hình 3.6 – `fft_spectrum.png`: phổ sáng mạnh ở tâm; phase thể hiện cấu trúc pha phức tạp, không diễn giải trực tiếp như ảnh cường độ. 5 ảnh tái tạo gần như trùng ảnh gray gốc. Sai số max round-trip 1.7053025658242404e-13; phần ảo 7.054166122655854e-14; DC/mean 1.4210854715202004e-14. Đây là kiểm tra đúng phép biến đổi, không đánh giá classifier. Task 4 sẽ xây FFT descriptor bằng tổng hợp phổ, không phải đưa ảnh IFFT hay ảnh lọc vào SVM một cách mặc định.

![Phổ Fourier](../../../images/v1/03-preprocessing/fft_spectrum.png)

*Phổ Fourier*


### 4.7. Lọc tần số và padding

Gaussian LPF H=exp(-D²/(2D0²)); HPF=1−H; D tính bằng lưới fftfreq (cycles/pixel), D0=0,08 là tham số độ rộng Gaussian, không phải ranh giới cắt cứng. Reflect padding hai phía từ 224×224 lên 448×448, FFT2, fftshift, nhân mask, ifftshift, IFFT, crop về 224×224. Giữ float có dấu cho HPF; không dùng abs/clip trước khi kiểm chứng. LPF làm mượt; HPF nổi chi tiết/biên nhưng cũng có thể khuếch đại nhiễu. Vì hai mask có tổng 1, LP+HP tái tạo ảnh trong sai số; max error 1.9895196601282805e-13, phần ảo 6.065669659669828e-14.

Hình 3.7 – `frequency_filters.png`: cả năm ảnh minh họa LP/HP, colormap diverging cho high-pass có dấu. Hình 3.8 – `padding_example.png`: tín hiệu x=[0,0,0,1], kernel [1,2,1]. FFT N=4 tạo circular convolution [2,1,0,1], thành phần cuối bị cuộn về đầu. Padding đến N+M−1=6 tạo linear convolution [0,0,0,1,2,1] (sai số tối đa 1.4802973661668753e-16 so với np.convolve). Ảnh bánh mì LP có/không reflect padding khác chủ yếu ở mép. Phân biệt zero-padding đủ cho tích chập tuyến tính kernel hữu hạn với reflect padding để giảm gián đoạn biên; không coi hai phương pháp hoàn toàn tương đương. Không thử Ideal/Butterworth theo phạm vi đã chốt.

![Lọc trong miền tần số](../../../images/v1/03-preprocessing/frequency_filters.png)

*Lọc trong miền tần số*

![Ảnh hưởng của đệm biên](../../../images/v1/03-preprocessing/padding_example.png)

*Ảnh hưởng của đệm biên*


## 5. Kiểm chứng và nghiệm thu

| Kiểm tra | Kết quả notebook |
|---|---|
| 5 ảnh, Train-only | 5, true |
| Histogram | 35, max sum error 2.220446049250313e-16 |
| Gamma identity/direction | true |
| Intensity outputs | 6 |
| Spatial outputs | 21 (gồm đối chứng) |
| Edge / FFT / frequency samples | 5 / 5 / 5 |
| FFT roundtrip / imag / DC | 1.7053e-13 / 7.0542e-14 / 1.4211e-14 |
| LP+HP / imag | 1.9895e-13 / 6.0657e-14 |
| Zero-padding linear conv | 1.4803e-16 |
| Hình minh chứng | 8 |
| Status | passed |

Các kiểm thử Fourier đều dưới 1e-6. Không có lỗi trong output notebook. Đây là nghiệm thu kỹ thuật và hình minh họa; không phải kết quả phân loại.

## 6. Artifact và khả năng tái lập

Revision Task 3: `0439a75c9a8396140f0be750b1db86617eead954`.

- Commit: https://huggingface.co/vchiendev/food_vn_classification/commit/0439a75c9a8396140f0be750b1db86617eead954
- Tree: https://huggingface.co/vchiendev/food_vn_classification/tree/0439a75c9a8396140f0be750b1db86617eead954/task3_outputs/dd1a08753f303050e45f/preprocessing_v1

Theo code và log upload, năm artifact được lưu HF tại `task3_outputs/dd1a08753f303050e45f/preprocessing_v1/`: `image_preprocessing.py` (hàm thuần, không I/O khi import), `preprocessing_config.json` (tham số, revisions, hash module/manifest, phiên bản thư viện), `sample_manifest.csv` (path/mapping/seed), `preprocessing_checks.json` (kiểm thử), `preprocessing_summary.csv` (kỹ thuật/tham số/metrics). Cột observation mặc định chờ nhận xét; báo cáo này là phần nhận xét, chưa sửa lại CSV trên HF. Tám hình chỉ lưu local (`UPLOAD_FIGURES=False`), có trong notebook và có thể tải từ Kaggle Output. Không đưa ảnh lên HF công khai khi chưa xác minh giấy phép. Token lưu Kaggle Secrets. Chưa tải độc lập các file HF để kiểm chứng lại.

## 7. Đối chiếu bài giảng và phiếu điểm

| Nguồn | Nội dung vận dụng |
|---|---|
| Lecture 01 – Introduction | Phân biệt xử lý ảnh, mô tả, recognition |
| Lecture 02 – Digital Image Fundamentals | Sampling, quantization, ảnh RGB/gray, độ phân giải (slide 4, 7–10, 15–16) |
| Lecture 03 – Intensity Transformations and Spatial Filtering | Gamma, histogram equalization, kernel, smoothing, đạo hàm/biên |
| Lecture 04 – Filtering in Frequency Domain | Magnitude/phase (slide 5–6), convolution theorem (12), FFT shift (14), padding/wrap-around (15–21), LPF/HPF (24–27) |
| Giới thiệu OpenCV | BGR/RGB, ảnh xám, Kaggle/Matplotlib (slide 13), blur (16–17), Canny (18–19), resize (20–21) |

Theo phiếu điểm đã đối chiếu trong plan: mục 1.2 (20 điểm) là trọng tâm Task 3; hỗ trợ 1.1 (20), 1.3 (30), 1.4 (20), 1.5 (20), 2.5 (25), 3.3 (25). Đây là minh chứng đóng góp, không cộng các điểm như điểm Task 3 và không khẳng định đã đạt điểm tối đa. 1.4/2.5 vẫn cần thực nghiệm classifier; 1.5 cần demo thực tế.

## 8. Quyết định và hạn chế

| Kỹ thuật | Vai trò |
|---|---|
| RGB/resize trực tiếp | Baseline chung Task 2 |
| HSV histogram | Nhóm đặc trưng màu Task 4; bins 16/8/8 là cấu hình khởi đầu |
| Gray | Đầu vào HOG và FFT |
| HOG | 128×128, cell 16×16, block 2×2, 9 hướng là cấu hình plan; chốt trong Task 4 |
| FFT descriptor | Tổng hợp phổ thành vector; chốt radial bins, DC, power/magnitude, chuẩn hóa trong Task 4 |
| Gamma, HE, CLAHE | Minh họa; CLAHE là ứng viên đối chứng sau baseline nếu cần |
| Average, Gaussian, Median | Minh họa; không lọc mặc định |
| Sobel, Laplacian, Canny | Minh họa, nền tảng gradient |
| LPF, HPF, IFFT | Minh họa kiến thức miền tần số |
| CNN | RGB 224×224; augmentation và preprocessing riêng MobileNetV2 ở Task 5 |

Hạn chế: 5 mẫu Train thuộc 5 lớp, nhiễu/thiếu sáng giả lập; chưa khái quát cho dataset, chưa đo hiệu quả phân loại, MAE chỉ đo độ lệch với ảnh tham chiếu, điều kiện biên các bộ lọc khác nhau, resize có thể biến dạng, pHash chưa xác minh còn nguy cơ near-duplicate leakage. Không sử dụng Test chọn tham số. Baseline không enhancement bổ sung. Chỉ chọn cải tiến dựa trên Validation sau khi có baseline; Test đánh giá cuối. Không mở rộng Task 3.

## 9. Kiến thức vấn đáp cần nắm

1. **Tại sao tiền xử lý?** Chuẩn hóa biểu diễn và khảo sát giảm nhiễu/tăng tương phản để giữ thông tin hữu ích; không bảo đảm mọi phép xử lý tăng accuracy.
2. **Tại sao không áp dụng tất cả bộ lọc nối tiếp?** Mỗi bộ lọc có mục tiêu khác nhau, nối tiếp có thể làm mất chi tiết và màu sắc; cần đối chứng.
3. **RGB và HSV khác gì?** RGB là ba thành phần màu; HSV tách tương đối sắc màu, độ bão hòa và value. HSV không hoàn toàn bất biến với ánh sáng.
4. **Grayscale mất gì?** Mất thông tin sắc màu, vẫn giữ biến thiên cường độ và nhiều cấu trúc/biên.
5. **Histogram là gì?** Phân bố tần suất pixel; chuẩn hóa thành tỷ lệ, không giữ đầy đủ vị trí.
6. **Gamma <1 và >1?** Với r chuẩn hóa [0,1] và s=r^gamma, gamma<1 làm sáng mức trung gian, gamma>1 làm tối.
7. **HE hoạt động thế nào?** Dùng CDF ánh xạ cường độ để cải thiện tương phản tổng thể; có thể làm nổi nhiễu hoặc thay đổi hình ảnh.
8. **CLAHE khác HE?** CLAHE cân bằng cục bộ theo tile và giới hạn khuếch đại histogram; phù hợp khảo sát tương phản cục bộ.
9. **Vì sao xử lý V thay vì từng kênh RGB?** Giảm nguy cơ làm thay đổi quan hệ màu; vẫn có thể thay đổi màu cảm nhận.
10. **Correlation và convolution?** Convolution lật kernel, correlation không; kernel đối xứng cho kết quả tương ứng giống nhau.
11. **Average, Gaussian, Median khác nhau?** Average đồng trọng số, Gaussian ưu tiên gần tâm, Median lấy trung vị và phi tuyến.
12. **Tại sao Gaussian trước Canny?** Giảm nhiễu gây gradient giả; blur quá mạnh có thể mất biên.
13. **Sobel và Laplacian?** Sobel xấp xỉ đạo hàm bậc nhất theo hướng; Laplacian dựa trên đạo hàm bậc hai, nhạy nhiễu.
14. **Canny làm gì ngoài gradient?** NMS, ngưỡng kép, hysteresis để giữ liên kết biên phù hợp.
15. **Tại sao giữ gradient float có dấu?** Đạo hàm có thể âm; ép uint8 trực tiếp gây mất/biến dạng thông tin.
16. **DFT khác FFT?** DFT là phép biến đổi rời rạc, FFT là thuật toán tính DFT hiệu quả.
17. **Magnitude và phase?** Magnitude mô tả độ lớn tần số; phase chứa nhiều thông tin về cấu trúc và vị trí.
18. **FFT shift và inverse shift?** Đưa DC về tâm để thiết kế mặt nạ/hiển thị; đưa về thứ tự ban đầu trước IFFT.
19. **Vì sao log-magnitude?** Nén dải động để nhìn phổ; không thay thế phổ phức khi lọc hoặc tái tạo.
20. **LPF/HPF khác nhau?** LPF giảm tần số cao làm mượt; HPF giảm tần số thấp làm nổi biến thiên nhanh, có thể khuếch đại nhiễu.
21. **Circular convolution và zero-padding?** Nhân DFT kích thước hữu hạn tương ứng tích chập tuần hoàn; padding đủ cho kernel hữu hạn giúp thu được linear convolution, tránh wrap-around.
22. **Tại sao LP+HP tái tạo ảnh?** Hai mặt nạ bổ sung có tổng bằng 1; Fourier và nghịch đảo tuyến tính, trước clip.
23. **FFT descriptor có phải lọc ảnh?** Không; descriptor tổng hợp phổ thành vector, lọc tạo ảnh đầu ra qua mặt nạ và IFFT.
24. **Tại sao chỉ dùng Train để minh họa?** Không dùng Test làm cơ sở lựa chọn phương pháp; cùng mẫu giúp đối chiếu trực quan, nhưng không đại diện thống kê.
25. **Làm sao biết cải tiến tốt?** Đánh giá trên Val với cùng split/bộ phân loại, so sánh Macro-F1/Accuracy và chi phí; Test cuối sau khi chốt.

26. **Vì sao Median cho MAE cao hơn ảnh muối tiêu chưa lọc?** Với nhiễu thưa 2%, nhiều pixel vốn hợp lệ; Median cũng thay đổi chi tiết ở các vùng không nhiễu. Đây là lời giải thích khả dĩ cho hai mẫu, không phải kết luận phổ quát.
27. **Gaussian 5×5 có luôn tốt hơn 3×3?** Không. S01 nhiễu Gaussian cho MAE 6,191 với 5×5 và 5,222 với 3×3; kernel lớn có thể làm mất chi tiết.
28. **Reflect padding khác zero-padding thế nào?** Reflect mở rộng ảnh bằng phản xạ để giảm gián đoạn biên; zero-padding đủ N+M−1 cho kernel hữu hạn cho phép tính tích chập tuyến tính bằng DFT.
29. **MAE có cho biết Accuracy không?** Không; MAE đo sai lệch pixel so với ảnh tham chiếu. Cần đánh giá classifier trên Validation mới biết hiệu quả nhận dạng.
30. **Vì sao 35 histogram?** 5 ảnh × (1 gray + 3 RGB + 3 HSV). Mỗi histogram được chuẩn hóa riêng; ghép 16+8+8 bins HSV thành 32 chiều là một lựa chọn descriptor Task 4.

## 10. Bàn giao Task 4 và kết luận

- [x] Khôi phục pipeline Task 1–2 và chọn mẫu cố định.
- [x] Màu, histogram, Gamma, HE, CLAHE.
- [x] Average/Gaussian/Median và MAE.
- [x] Sobel/Laplacian/Canny.
- [x] FFT/phase/magnitude/IFFT.
- [x] LPF/HPF/padding.
- [x] Kiểm thử, 8 hình, artifact HF (theo log).
- [x] Nhận xét, vấn đáp và báo cáo.

**Task 3 hoàn thành theo phạm vi đã chốt.** Task 4 sử dụng cùng manifest Task 1, pipeline Task 2, module Task 3 tại revision cố định khi cần. Trích xuất HSV/HOG/FFT riêng từng nhóm, lưu cache theo cấu hình; fit scaler chỉ trên Train, chọn cấu hình bằng Val; không dùng Test để tuning. Giữ baseline không enhancement bổ sung. Kết quả Task 3 chưa xác nhận hiệu quả phân loại; không cần thực hiện lại các bước khảo sát.

### Tài liệu tham khảo nội bộ

1. Phù Khắc Anh, slide Digital Image Processing, Lecture 01–04 và Giới thiệu OpenCV, HCMUTE, tài liệu nguồn dự án.
2. [plan_nhan_dang_mon_an_viet_nam.md](../../plans/v1/plan_nhan_dang_mon_an_viet_nam.md), [ly_thuyet_nhan_dang_mon_an_viet_nam.md](../../ly_thuyet_nhan_dang_mon_an_viet_nam.md), [plan_task3_image_preprocessing.md](../../plans/v1/plan_task3_image_preprocessing.md).
3. [V1 · Task 1](task1_dataset.md), [V1 · Task 2](task2_pipeline.md).
4. [task3-image-preprocessing.ipynb](../../../notebooks/v1/task3-image-preprocessing.ipynb), code và output thực tế.
5. `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx` (đối chiếu theo plan đã chốt).

---

[← Task 2](task2_pipeline.md) · [Task 4 →](task4_classical.md) · [Mục lục báo cáo](../../bao_cao.md)
