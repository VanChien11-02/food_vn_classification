# TASK 3 – TIỀN XỬ LÝ VÀ TĂNG CƯỜNG ẢNH

**Đồ án:** Nhận dạng món ăn Việt Nam bằng xử lý ảnh số, học máy và học sâu.  
**Trạng thái:** Kế hoạch, chưa triển khai; mọi tham số và kết quả mô tả bên dưới là cấu hình đề xuất hoặc điều kiện kiểm thử, không phải kết quả thực nghiệm.  
**Môi trường:** Kaggle CPU, Internet, Kaggle Secret `HF_TOKEN`.  
**Notebook dự kiến:** [task3-image-preprocessing.ipynb](../../../notebooks/v1/task3-image-preprocessing.ipynb).\
**Phạm vi:** 8 bước trong một notebook, 5 ảnh Train cố định; ưu tiên hoàn thành trong một phiên làm việc, không khảo sát lại dataset và không huấn luyện.  

## 1. Mục tiêu

- Vận dụng Lecture 02 (ảnh số), Lecture 03 (biến đổi cường độ và lọc miền không gian), Lecture 04 (lọc miền tần số) và bài thực hành OpenCV.
- Quan sát ảnh hưởng của màu, cường độ, nhiễu, bộ lọc và phổ tần số đối với ảnh món ăn.
- Tạo các hình trước/sau, ghi tham số, phân tích ưu/nhược điểm và bàn giao phương pháp cho Task 4–5.
- Phân biệt rõ tăng cường ảnh cho quan sát với cải thiện khả năng phân loại. Chưa có kết quả mô hình nên không khẳng định phương pháp nào tăng Accuracy/Macro-F1.

## 2. Input và các quyết định kế thừa

| Thành phần | Giá trị |
|---|---|
| Dataset Kaggle | `quandang/vietnamese-foods` |
| Root đã dùng | `/kaggle/input/datasets/quandang/vietnamese-foods` |
| Repo HF (model) | `vchiendev/food_vn_classification` |
| Cache key | `dd1a08753f303050e45f` |
| Revision Task 1 | `221599cf222c9d2469d238e9fb0b39e017162604` |
| Task 1 dir | `task1_outputs/dd1a08753f303050e45f/cleaning_v1/` |
| Manifest / mapping | `manifest_sha256_filtered.csv`, `class_mapping.json`, `cleaning_summary.json` |
| Revision Task 2 | `7c2d70946feafc7cc26106607eaa8ef14a225e13` |
| Task 2 dir | `task2_outputs/dd1a08753f303050e45f/pipeline_v1/` |
| Artifact Task 2 | `data_pipeline.py`, `data_config.json`, `pipeline_check.json` |
| Dataset chính thức | 25.032 ảnh, 30 lớp; Train 17.527, Val 2.499, Test 5.006 |
| Seed | 42 |
| Hợp đồng ảnh | RGB uint8 (H,W,3), 0–255; ảnh xám uint8 (H,W) |
| Baseline resize | trực tiếp, INTER_AREA khi thu nhỏ không tăng chiều nào; INTER_LINEAR nếu tăng ít nhất một chiều |

Nguồn các revision và số liệu: báo cáo Task 1 v6, báo cáo Task 2 hoàn thành và notebook đã chạy. Chưa tải lại độc lập HF trong lần viết plan này. Dataset đã lọc SHA256 nhưng vẫn có nguy cơ ảnh gần trùng chưa xác minh.

Tải module Task 2 tại revision cố định, kiểm tra hash module theo config nếu có trước khi import; dùng `download_task1`, `load_manifest`, `find_dataset_root`, `attach_paths` và `split_manifest`. Dùng `read_rgb`, `resize_rgb`, `to_gray` thay vì viết lại. Không dùng token trong log/config. Kiểm tra path của các ảnh được dùng, không giải mã lại toàn bộ dataset. Không tự tạo mapping, chia split, sửa manifest hay tính lại hash ảnh.

## 3. Phạm vi và thiết kế thí nghiệm

Chọn 5 lớp Train đa dạng: `Banh mi`, `Bun bo Hue`, `Com tam`, `Banh xeo`, `Goi cuon`. Mỗi lớp chọn 1 ảnh theo seed 42 từ danh sách relative_path đã sắp xếp; lưu path, class_id, nhãn và kích thước gốc. Đây là lựa chọn đại diện để minh họa, không phải mẫu thống kê đại diện cho toàn bộ dataset. Nếu một ảnh có chất lượng kém vẫn giữ để quan sát, không đổi mẫu chỉ vì kết quả lọc không đẹp.

Dùng cùng 5 ảnh RGB resize 224×224 làm đầu vào chung của các thí nghiệm độc lập; giữ ảnh gốc cho hình minh họa nếu cần. 128×128 vẫn là baseline HOG Task 4, 224×224 là baseline CNN Task 5. Kích thước HSV/FFT descriptor sẽ chốt ở Task 4.

Để có đối chứng rõ ràng, tạo thêm từ chính 1–2 ảnh Train (không phải mẫu huấn luyện mới):
- Ảnh tối giả lập: nhân cường độ với 0.5, clip và làm tròn về uint8.
- Nhiễu Gaussian: mean 0, sigma 10 mức xám; cộng trên float rồi clip.
- Nhiễu muối tiêu: xác suất tổng 0.02, chia đều muối/tiêu; seed cố định.
- Giữ ảnh sạch tương ứng làm đối chứng; phép biến đổi độc lập, không ghi vào manifest.

Chỉ dùng các ảnh suy giảm này cho minh họa và hiểu tác dụng bộ lọc, không kết luận về độ bền vững của classifier. Robustness và augmentation Train sẽ được triển khai tại Task 5–6.

## 4. Kế hoạch chi tiết

| Bước | Lý do | Input | Xử lý và output | Điều kiện đạt |
|---|---|---|---|---|
| 3.1 Nạp pipeline, chọn mẫu | Dùng đúng dữ liệu và ảnh đối chứng nhất quán | HF Task 1–2, dataset Kaggle | Kiểm tra revision/mapping; chọn 5 ảnh Train, resize 224; `sample_manifest.csv`, hình gốc | 5 ảnh đọc được, đúng split, nhãn và shape |
| 3.2 Màu và histogram | Màu quan trọng với món ăn; gray dùng cho gradient/FFT | RGB 224 | RGB→HSV/gray; histogram gray 256 bins, RGB từng kênh; minh họa H,S,V và histogram HSV chuẩn hóa | Histogram hợp lệ, không đảo kênh; `color_histograms.png` |
| 3.3 Biến đổi cường độ | Khảo sát ảnh tối/độ tương phản thấp | RGB mẫu và ảnh tối giả lập | Gamma, Histogram Equalization, CLAHE trên V của HSV; so sánh histogram V và ảnh trước/sau | Đúng dtype, tham số rõ; `intensity_examples.png` |
| 3.4 Lọc miền không gian | Hiểu kernel và đánh đổi nhiễu/chi tiết | Gray sạch, Gaussian noise, salt-pepper | Average, Gaussian, Median; cùng cửa sổ 3×3; minh họa thêm Gaussian 5×5 trên 1 ảnh | So sánh công bằng cùng đầu vào; `spatial_filters.png` |
| 3.5 Gradient và phát hiện biên | Nền tảng HOG, minh họa biên món ăn | Gray 224 | Sobel Gx/Gy/magnitude, Laplacian, Canny có Gaussian nhỏ trước | Giữ gradient có dấu; `edge_examples.png` |
| 3.6 Fourier | Hiểu phổ, DC, magnitude/phase | Gray 224 | FFT2, fftshift, log1p(abs), angle, inverse round-trip | Phục hồi ảnh gốc với sai số số học nhỏ; `fft_spectrum.png` |
| 3.7 Lọc tần số | Thực hiện đúng quy trình Lecture 04 | Gray 224, phổ và mặt nạ | Gaussian LPF/HPF, nhân phổ, ifftshift, IFFT, crop; minh họa padding | Mặt nạ đúng shape, kết quả hữu hạn, LP+HP tái tạo đầu vào trong sai số; `frequency_filters.png` |
| 3.8 Tổng hợp | Chốt baseline và giả thuyết để thử bằng Val | Hình, tham số, thống kê | Bảng nhận xét, kiểm thử, lưu module/config/figures; upload HF | Đủ artifact, không dùng Test, không khẳng định tăng độ chính xác |

### 4.1. Bước 3.2 – RGB, HSV, Grayscale, Histogram
- `cv2.COLOR_RGB2HSV`, `to_gray` từ Task 2; HSV uint8: H 0–179, S/V 0–255.
- Histogram mức xám: h(k) = số pixel có cường độ k. Histogram chuẩn hóa p(k)=h(k)/(M×N). Tổng xác suất bằng 1 (sai số float nhỏ).
- Minh họa histogram màu riêng từng kênh; thống nhất dải trục và ghi rõ bins. HSV có thể khảo sát H=16, S=8, V=8; Task 4 mới chốt descriptor chính.
- Hiển thị H/S/V dạng scalar có chú giải, không gọi H là ảnh RGB.
- Input: RGB uint8. Output: gray, HSV, histogram, hình. Ý nghĩa: màu bổ sung cấu trúc, histogram không giữ vị trí pixel.

### 4.2. Bước 3.3 – Gamma, HE, CLAHE
- Gamma trên cường độ chuẩn hóa: s=255(r/255)^gamma. gamma=0.6 để làm sáng, gamma=1.5 để làm tối (minh họa một ảnh); gamma=1 là identity.
- Equalization: dựa trên CDF của histogram. `cv2.equalizeHist` trên V.
- CLAHE: `clipLimit=2.0`, `tileGridSize=(8,8)` là khởi đầu.
- Cả ba phương pháp áp dụng độc lập trên V của HSV, chuyển lại RGB. Không cân bằng từng kênh RGB riêng; HSV không đảm bảo màu sắc cảm nhận bất biến.
- So sánh ảnh tối giả lập, ảnh gốc tương ứng, ảnh được xử lý và histogram V. Quan sát quá sáng, vùng bão hòa, tương phản và nhiễu; không giả định histogram đều là ảnh tốt.
- Có thể ghi mean/std cường độ V như mô tả, không dùng chúng để xếp hạng accuracy.

### 4.3. Bước 3.4 – Average / Gaussian / Median
- Average: kernel 3×3, trọng số 1/9.
- Gaussian: kernel 3×3, sigma=0 để OpenCV chọn theo kích thước; thử 5×5 trên một ảnh nhằm minh họa tăng mức làm mờ.
- Median: cửa sổ 3×3; bộ lọc phi tuyến, phù hợp minh họa nhiễu muối tiêu.
- Dùng cùng đầu vào nhiễu và hiển thị ảnh sạch đối chứng. Không mặc định Gaussian tốt hơn Median với mọi dạng nhiễu.
- Giải thích padding, correlation và convolution; kernel đối xứng cho cùng kết quả tương ứng. Ghi rõ quy ước biên: OpenCV blur/Gaussian dùng REFLECT_101 (nếu cấu hình), medianBlur dùng REPLICATE theo triển khai OpenCV. Nhận xét khác biệt gần viền.
- Output là ảnh lọc, không phải descriptor. Có thể tính MAE giữa ảnh khôi phục và ảnh sạch giả lập nếu muốn một chỉ số minh họa; không bắt buộc PSNR/SSIM.

### 4.4. Bước 3.5 – Sobel / Laplacian / Canny
- Sobel ksize=3, ddepth=CV_32F; Gx, Gy, G=sqrt(Gx²+Gy²), theta=atan2(Gy,Gx). Không ép gradient âm thẳng sang uint8.
- Laplacian ksize=3 trên ảnh xám đã Gaussian 3×3 để minh họa đạo hàm bậc hai; giữ kết quả có dấu, chuẩn hóa bản hiển thị riêng.
- Canny: Gaussian 3×3 rồi `cv2.Canny(gray_blur, 50, 150)` (ngưỡng baseline); thử (100,200) trên một ảnh. Giải thích gradient, NMS, double threshold và hysteresis.
- Nhận xét biên món ăn và biên nền, đường viền bát/đĩa. Không đồng nhất edge map với segmentation hoặc vector đặc trưng.
- Hiển thị gradient có dấu bằng thang màu đối xứng hoặc bản magnitude ghi rõ. Không chuẩn hóa min-max từng ảnh rồi suy ra độ lớn gradient tuyệt đối khác nhau.

### 4.5. Bước 3.6 – FFT, magnitude, phase
- DFT 2D biểu diễn ảnh bằng thành phần tần số, FFT là thuật toán tính DFT hiệu quả.
- `F = np.fft.fft2(gray.astype(np.float64))`; `Fs = np.fft.fftshift(F)`.
- `magnitude = np.abs(Fs)`, `phase = np.angle(Fs)`, `spectrum = np.log1p(magnitude)` chỉ dùng hiển thị.
- Thành phần DC ở tâm sau shift, bằng tổng pixel theo quy ước FFT NumPy; chia số pixel ra trung bình.
- IFFT round-trip: `np.fft.ifft2(np.fft.ifftshift(Fs))`. Kiểm tra sai số max giữa phần thực và ảnh đầu vào (<1e-6 cho float64), phần ảo nhỏ; không dùng magnitude thay cho phổ phức khi tái tạo.
- Output: ảnh gốc, phổ log magnitude, phase ([-pi,pi]), ảnh tái tạo. Không suy diễn rằng món ăn nào có phổ riêng biệt trước khi kiểm thử mô hình.

### 4.6. Bước 3.7 – Low-pass / High-pass
- Minh họa Gaussian frequency filter thay vì triển khai mọi loại Ideal/Butterworth/Gaussian.
- Padding phản xạ hai phía để tạo ảnh mở rộng 448×448 từ gray 224×224, giảm gián đoạn biên; sau IFFT crop về vùng gốc. Giải thích đây là lựa chọn thực nghiệm, không bảo đảm triệt tiêu mọi hiệu ứng biên.
- Trên lưới tần số chuẩn hóa `fftfreq` + `fftshift` (cycles/pixel), D=sqrt(fx²+fy²); cutoff D0=0.08 cycles/pixel; H_LP=exp(-D²/(2D0²)), H_HP=1-H_LP.
- Thực hiện `G_shift = F_shift * H`, `ifft2(ifftshift(G_shift))`, lấy phần thực sau kiểm tra phần ảo; crop lại. H cùng shape và cùng quy ước tâm với F.
- Low-pass làm suy giảm tần số cao; high-pass nhấn thành phần biến thiên nhanh, có thể làm nổi nhiễu. High-pass là thành phần có dấu và không tự động là ảnh sharpen; có thể minh họa sharpen = original + alpha*HP trên một ảnh, alpha=0.5, clip riêng khi hiển thị (tùy chọn).
- Kiểm thử H_LP+H_HP=1, LP+HP≈ảnh đầu vào trước khi clip/đổi uint8, cutoff dương, không NaN/Inf.
- Minh họa thêm một ví dụ nhỏ về circular convolution và zero-padding theo Lecture 04: ảnh/ma trận M×N, kernel hữu hạn C×D, FFT padding tối thiểu (M+C−1)×(N+D−1) cho linear convolution đầy đủ, so sánh với convolution tuyến tính có cùng quy ước kernel. Đây là ví dụ lý thuyết riêng, không áp dụng mọi ảnh và không đánh đồng padding cho Gaussian mask với phép convolution kernel hữu hạn.
- Output: phổ, mặt nạ, LPF, HPF có dấu, hình tái tạo/crop và kết quả kiểm thử. Không nhân mặt nạ vào log-magnitude hoặc lấy abs của IFFT để thay thế phần thực.

## 5. Quyết định về pipeline nhận dạng sau Task 3

| Kỹ thuật | Vai trò mặc định | Khi nào mở rộng |
|---|---|---|
| RGB, resize | Baseline chung | Letterbox chỉ nếu có thời gian và kiểm tra Val |
| HSV histogram | Đặc trưng màu Task 4 | Chốt bins/normalization ở Task 4 |
| Gray + HOG | Đặc trưng hướng gradient Task 4 | Không thay HOG bằng ảnh Canny mặc định |
| FFT magnitude | Nền tảng FFT descriptor Task 4 | Định nghĩa radial bins/DC/normalization ở Task 4 |
| Gamma / HE / CLAHE | Minh họa tăng cường cường độ | Thử CLAHE hoặc Gamma như một cấu hình đối chứng nếu còn ngân sách |
| Gaussian / Median / Average | Minh họa giảm nhiễu | Gaussian nhỏ có thể thử nếu cần; không blur mọi ảnh |
| Sobel / Laplacian / Canny | Minh họa gradient/biên | Canny descriptor là tùy chọn sau baseline |
| LPF/HPF | Minh họa bắt buộc Lecture 04 | Không đưa vào pipeline chính nếu chưa có chứng cứ |
| MobileNetV2 | RGB 224 + preprocessing riêng | Augmentation chỉ Train ở Task 5 |

Baseline Task 4: HSV + HOG (sau đó thêm FFT để đánh giá đóng góp). Baseline Task 5: MobileNetV2 frozen, không ép qua chuỗi bộ lọc. Chọn siêu tham số/cấu hình trên Val ở Task 4–6, Test chỉ đánh giá cuối. Mọi cải tiến phải được so sánh với baseline, không suy từ vài hình ảnh.

## 6. Phân tầng và giới hạn công việc

- P1: đủ 8 bước, hình minh họa trên nhóm mẫu nhỏ; gồm Gamma, HE, CLAHE, Average/Gaussian/Median, Sobel/Laplacian/Canny, FFT và Gaussian LPF/HPF; Median/Laplacian/padding chỉ cần một vài mẫu. Không cần mọi kỹ thuật trên cả 5 ảnh.
- P2: một phép so sánh tham số nhỏ (Gaussian 3/5, Canny hai cặp ngưỡng); nếu thiếu thời gian, giữ một cấu hình và ghi lý do. Đánh giá định lượng hiệu quả phân loại chuyển sang Task 4–6.
- P3: Ideal/Butterworth, nhiều cutoff, thử nhiều gamma, letterbox, benchmark nhiều kích thước, sharpen nâng cao. Không bắt buộc.
- Không làm thêm segmentation, morphology, augmentation đầy đủ, PCA, classifier hoặc cache ảnh toàn dataset ở Task 3.
- Điều chỉnh so với plan gốc: nâng minh họa LPF/HPF từ P3 lên bắt buộc vì Lecture 04; thêm Gamma và ví dụ padding; giới hạn Median/Laplacian ở minh họa nhỏ; không yêu cầu đưa chúng vào mô hình. Không ghi đè plan tổng thể gốc trong lần này.

## 7. Output và tái lập

Local: `/kaggle/working/task3_outputs/dd1a08753f303050e45f/preprocessing_v1/`.
HF: `task3_outputs/dd1a08753f303050e45f/preprocessing_v1/`.

```text
preprocessing_v1/
├── image_preprocessing.py
├── preprocessing_config.json
├── sample_manifest.csv
├── preprocessing_checks.json
├── preprocessing_summary.csv
└── figures/
    ├── sample_originals.png
    ├── color_histograms.png
    ├── intensity_examples.png
    ├── spatial_filters.png
    ├── edge_examples.png
    ├── fft_spectrum.png
    ├── frequency_filters.png
    └── padding_example.png
```

- Module: hàm xử lý thuần, không tải ảnh hay chạy notebook khi import; tái sử dụng `data_pipeline.py` đã chốt, phân biệt kết quả tính toán float và bản hiển thị.
- Config: revision Task 1/2, cache key, seed, kích thước, bins, tham số lọc, padding, phiên bản thư viện, hash module, danh sách ảnh. Không chứa HF_TOKEN.
- Sample manifest: relative_path, split, class_name, class_id, kích thước gốc, seed; ghi thêm ảnh nào dùng để tạo nhiễu/ảnh tối.
- Checks: dtype, shape, histogram sums, NaN/Inf, FFT round-trip, LP+HP, padding test. Chỉ upload kết quả thành công sau kiểm tra; nếu lỗi dừng và báo lỗi.
- Summary CSV: kỹ thuật, sample_id, input, tham số, output/figure, nhận xét, vai trò dự kiến, giới hạn; nhận xét chỉ điền khi đã xem output.
- Hình: tiêu đề, nhãn món, thông số, ảnh trước/sau và chú thích; lưu local. Upload ảnh minh họa lên HF chỉ khi được phép theo giấy phép dataset (`UPLOAD_FIGURES=False` mặc định an toàn); vẫn upload code/config/checks nếu kiểm thử đạt. Không ghi đè Task 1–2; lưu commit để tái sử dụng.
- Báo cáo sau khi nghiệm thu: [V1 · Task 3](../../reports/v1/task3_preprocessing.md), gồm mục tiêu, lý do, input/output từng bước, hình thực tế, nhận xét, hạn chế và kiến thức vấn đáp.

## 8. Liên hệ tài liệu lớp và phiếu điểm

- Lecture 02, slide 4–10, 15–16: sampling, quantization, spatial resolution và grayscale/RGB; kế thừa minh chứng Task 2.
- Lecture 03, slide 4–7: miền không gian và kernel; slide 10–27: intensity/log/power-law và Gamma; các phần Histogram processing, smoothing, sharpening: HE, lọc và đạo hàm. CLAHE/HSV histogram descriptor là phần mở rộng triển khai, không mặc định được dạy đầy đủ trong slide.
- Lecture 04, slide 4–6: chủ đề magnitude/phase, FFT shift, circular convolution và padding; slide 12–28: định lý tích chập, quy trình FFT/IFFT, zero-padding, LPF/HPF.
- Giới thiệu OpenCV, slide 12–19: chuyển grayscale, làm mờ và Canny; slide 20–21: resize/crop. Dùng Matplotlib trên Kaggle thay `cv2.imshow`.
- Phiếu điểm gốc: mục 1.2 (20 điểm) yêu cầu tiền xử lý/tăng cường, hình trước/sau, lý do; 1.3 (30) kỹ thuật chính và tham số; 2.5 (25) robustness/ablation; 3.3 (25) hình/bảng minh họa. Task 3 hỗ trợ các mục này, nhưng chưa hoàn thành phần augmentation, classifier, robustness và ablation cho toàn đồ án. Không tự chấm điểm.
- Nguồn nội bộ: [plan_nhan_dang_mon_an_viet_nam.md](plan_nhan_dang_mon_an_viet_nam.md) mục 3, [ly_thuyet_nhan_dang_mon_an_viet_nam.md](../../ly_thuyet_nhan_dang_mon_an_viet_nam.md) mục 1–5, [V1 · Task 2](../../reports/v1/task2_pipeline.md), `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`, các slide bài giảng nêu trên.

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

## 10. Checklist đóng Task 3

- [ ] Nạp đúng artifact và revision Task 1–2; 5 mẫu Train được lưu cố định.
- [ ] Có hình minh chứng màu/histogram và biến đổi cường độ.
- [ ] Có hình lọc miền không gian và phát hiện biên với thông số rõ.
- [ ] Có phổ FFT, phase, LPF/HPF, ví dụ padding; kiểm thử FFT/IFFT và LP+HP đạt.
- [ ] Module/config/checks/summary được lưu; upload artifact được phép lên HF.
- [ ] Nhận xét kết quả thực tế, phân biệt minh họa với cải tiến mô hình; viết báo cáo Task 3.
- [ ] Chốt baseline, chuyển sang Task 4; không mở rộng nếu không có lỗi cản trở.

**Bàn giao:** Task 4 dùng manifest/mapping Task 1, module Task 2, các hàm Task 3 nếu phù hợp. Không chạy lại Task 1–3. Chốt tối thiểu HSV + HOG + FFT, SVM/kNN theo plan; Task 5 dùng MobileNetV2. Phần chọn kỹ thuật tăng cường dựa vào kết quả Validation và ablation sau khi có baseline.
