# V1 · Task 1 — Khảo sát và làm sạch dữ liệu

[Mục lục báo cáo](../../bao_cao.md) · [task1_huggingface_checkpoint](../../../notebooks/v1/task1/task1_huggingface_checkpoint.ipynb) · [task1_bo_sung_huggingface](../../../notebooks/v1/task1/task1_bo_sung_huggingface.ipynb) · [Bảng ảnh trùng](../../../results/v1/duplicates/)

**Phiên bản:** v6 – xác nhận kết quả thực thi và đóng Task 1.  
**Đề tài:** Phân loại 30 món ăn Việt Nam bằng xử lý ảnh số, học máy và học sâu.  
**Môi trường:** Kaggle Notebook, CPU cho khảo sát dữ liệu.  
**Trạng thái:** **Hoàn thành Task 1 theo phạm vi điều chỉnh.** Cell Kaggle đã báo kiểm chứng thành công, giữ 25.032 ảnh và upload Hugging Face; không xác minh thủ công pHash.

## 1. Mục tiêu, phạm vi và lý do kết thúc Task 1

Task 1 nhằm hiểu dữ liệu đầu vào trước khi thiết kế thuật toán, xác định các vấn đề có thể ảnh hưởng đến nhận dạng và tạo kết quả có thể tái sử dụng cho các task tiếp theo. Đây là khảo sát dữ liệu, không phải nghiên cứu chuyên sâu về khử trùng lặp hoặc gán nhãn lại dataset.

Theo phiếu điểm cuối kỳ, mục 2.1 (Bộ dữ liệu) chiếm 20/330 điểm, khoảng 6,06% tổng thang điểm toàn phiếu; Task 1 cũng cung cấp minh chứng cho mục 1.1, 3.2 và 3.3. Để cân đối thời gian cho tiền xử lý, HSV/HOG/FFT, SVM/kNN, MobileNetV2, thực nghiệm và demo, nhóm quyết định dừng việc xác minh thủ công 38 nhóm SHA256 xung đột nhãn và 333 cặp ứng viên pHash.

Nhóm đã thống nhất thực hiện lọc SHA256 tự động ngay cuối Task 1, không yêu cầu kiểm tra từng ảnh. Cell kiểm chứng đã thành công; sử dụng manifest này cho các task sau; không tuyên bố loại hết nguy cơ leakage do pHash chưa xác minh. Không cần chạy lại các bước khảo sát đã hoàn thành nếu cache và dataset không đổi.

### 1.1. Nguồn và căn cứ

- Dataset: [Vietnamese Foods – Kaggle](https://www.kaggle.com/datasets/quandang/vietnamese-foods), `quandang/vietnamese-foods`.
- [Notebook gốc](../../../notebooks/v1/task1/xu-ly-anh.ipynb) (Bước 2–9).
- Bước 10: `exact_duplicates.csv`, `exact_duplicate_groups.csv`, `exact_duplicate_members.csv`, `exact_duplicate_summary.csv`, `exact_duplicate_distribution.png`.
- [Notebook bổ sung](../../../notebooks/v1/task1/task1_bo_sung_huggingface.ipynb) (OpenCV, mẫu 30 lớp, cache và pHash toàn bộ).
- Báo cáo tiền nhiệm: `bao_cao_task1_v5_chot_sha256.md`. Bản v6 xác nhận output Kaggle do người học cung cấp và giữ nội dung khảo sát, input/output, vấn đáp.
- Notebook cuối Task 1: `task1_chot_sha256.ipynb` (một cell độc lập tải cache và lọc SHA256). Tệp này được nhắc trong nhật ký gốc nhưng chưa có trong thư mục dự án.
- Tài liệu môn học: Lecture 01 – Introduction; Lecture 02 – Digital Image Fundamentals; Lecture 03 – Intensity Transformations and Spatial Filtering; Lecture 04 – Filtering in the Frequency Domain; Giới thiệu OpenCV (thầy Phù Khắc Anh, HCMUTE).
- Phiếu điểm: `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`.

Kết quả thực tế trong báo cáo dựa trên output đã lưu trong notebook và các CSV đã cung cấp; không phải một lần chạy lại toàn bộ Kaggle. Việc upload Hugging Face được ghi nhận theo output notebook, chưa xác minh độc lập trực tiếp từng tệp trên repository.

## 2. Tổng kết tiến độ

| Bước | Công việc | Trạng thái |
|---|---|---|
| 1–2 | Gắn dataset, khởi tạo môi trường, seed | Hoàn thành |
| 3–4 | Cấu trúc, lớp và số ảnh | Hoàn thành |
| 5 | Biểu đồ phân bố | Hoàn thành |
| 6, 6.1 | Pillow, metadata, kích thước, định dạng | Hoàn thành |
| 6.2 / 14 | Kiểm tra giải mã bằng OpenCV | Hoàn thành |
| 7, 7.1 | Ảnh mẫu: 10 lớp ban đầu, mở rộng đủ 30 lớp | Hoàn thành khảo sát tổng quan |
| 8 | SHA256 toàn bộ dataset | Hoàn thành |
| 9, 9.1 | pHash, thử mẫu và lưu/khôi phục toàn bộ hash | Hoàn thành |
| 10 | Tổng hợp nhóm SHA256 | Hoàn thành |
| 12 / 9.2 | Tìm ứng viên pHash trên toàn bộ dataset | Hoàn thành |
| 11 | Xử lý SHA256 | Hoàn thành lọc tự động; bỏ xác minh thủ công |
| 13 | Xác minh thủ công pHash | Dừng theo phạm vi mới; chưa thực hiện |
| 15–16 | Manifest lọc SHA256 và kiểm chứng | Hoàn thành; 25.032 ảnh, kiểm chứng đạt |
| 17 | Tổng kết Task 1 | Hoàn thành; báo cáo v6 chốt kết quả |

## 3. Input và output tổng thể

**Input:** Dataset gồm ảnh món ăn đã có nhãn theo thư mục và split Train/Validate/Test; metadata/cache nếu đã tồn tại.

**Xử lý:** Liệt kê thư mục → thống kê lớp → kiểm tra tệp và giải mã → phân tích kích thước → lấy mẫu ảnh → tính SHA256/pHash → tổng hợp nhóm/cặp nghi vấn → lưu cache và minh chứng → lọc SHA256 tối thiểu → kiểm chứng manifest và lưu output.

**Output:** Thống kê dataset, metadata ảnh, bảng/biểu đồ phân bố, sáu lưới ảnh mẫu, danh sách nhóm SHA256 và cặp ứng viên pHash, báo cáo khảo sát, cache tái sử dụng. Output cuối: `manifest_sha256_filtered.csv`, nhật ký quyết định, thống kê trước/sau, mapping lớp và JSON tổng kết. Task 1 chưa tạo vector đặc trưng phân loại, mô hình hoặc kết quả accuracy. Manifest lọc SHA256 đã được tạo theo output Kaggle.

## 4. Mục tiêu, input, xử lý, output và lý do từng bước

| Bước | Tại sao làm? | Input | Phương pháp | Output thực tế |
|---|---|---|---|---|
| 1–2 | Chuẩn bị môi trường và khả năng tái lập | Kaggle, dataset, thư viện | Import NumPy, Pandas, Pillow, OpenCV, Matplotlib; kiểm tra phiên bản, seed 42 | Môi trường sẵn sàng, thông tin phiên bản |
| 3 | Hiểu cách tổ chức dataset, tránh nhầm nhãn/split | `/kaggle/input` | Pathlib, `os.walk`, giới hạn cấp thư mục | Cấu trúc `Images/Train`, `Validate`, `Test` |
| 4 | Biết số lớp, quy mô, cân bằng lớp | Thư mục split/lớp, danh sách đuôi ảnh | Đếm tệp, chuẩn hóa `Validate` thành `val`, groupby/pivot | `df_classes`, `df_pivot`, 90 thư mục lớp, 30 nhãn |
| 5 | Nhận ra lớp nhiều/ít mẫu và cơ sở chọn metric | `df_classes` | Tổng theo `class_name`, biểu đồ theo lớp/split | Bảng và biểu đồ phân bố |
| 6 | Phát hiện tệp lỗi, biết thuộc tính ảnh đầu vào | Đường dẫn ảnh từ các thư mục lớp | Pillow `Image.open`, `verify`, size/format/mode, dung lượng | `df_valid`, `df_invalid`, metadata 25.136 ảnh |
| 6.1 | Chọn resize, nội suy và hiểu nguy cơ mất chi tiết/méo ảnh | Metadata width, height, aspect ratio, file size | Thống kê mô tả, histogram, đánh dấu ngoại lệ | Bảng kích thước, 198 ảnh lớn, 280 ảnh tỷ lệ bất thường |
| 6.2 / 14 | Xác nhận ảnh đọc được bằng thư viện pipeline truyền thống | Đường dẫn metadata/cache | `cv2.imread(..., cv2.IMREAD_COLOR)`, kiểm tra kết quả | `opencv_decode_check.csv`, `opencv_decode_errors.csv`, 0 lỗi |
| 7, 7.1 | Quan sát ánh sáng, góc chụp, nền, biến thiên nội lớp và tương đồng liên lớp | Ảnh Train theo lớp | 5 ảnh/lớp; mở rộng từ 10 lên 30 lớp; seed 42; Pillow/Matplotlib | 150 ảnh, 6 lưới, `train_sample_paths.csv`, mẫu `train_sample_review.csv` |
| 8 | Phát hiện bản sao tệp, nguy cơ leakage/nhãn nhiễu | Byte của từng tệp | `hashlib.sha256`, đọc theo khối 1 MiB, gom hash giống nhau | `hash_to_files`, 63 nhóm, `exact_duplicates.csv`, cache `sha256_records.csv` |
| 9, 9.1 | Phát hiện ảnh giống về thị giác mà SHA256 có thể bỏ sót | Ảnh RGB hoặc cache pHash | `imagehash.phash` mặc định; thử Hamming ≤ 6 trên 1.500 ảnh; khôi phục đủ hash | `df_phash`, `phash_records.csv`, 1 cặp ứng viên trong thử nghiệm mẫu; 25.136 hash toàn bộ |
| 10 | Phân biệt trùng nội bộ, khác split và xung đột nhãn | `df_duplicates`, 129 dòng | Groupby SHA256, đếm split/lớp khác nhau, phân loại 4 mức | Groups, members, summary CSV, biểu đồ; 63 nhóm |
| 12 / 9.2 | Tránh bỏ sót ứng viên do chỉ so sánh mẫu | 25.136 pHash 64-bit, CSV SHA256 | XOR, popcount theo block 512, chỉ đếm cặp i < j, Hamming ≤ 6 | 402 cặp; 69 exact đã biết; 333 ứng viên cần xem thêm |
| 11/15/16 (gộp) | Giảm leakage exact và xung đột nhãn với chi phí thấp | Metadata, SHA256, members CSV | R5 trước R1–R3; lọc theo path, kiểm tra đủ lớp và hash duy nhất | 25.032 ảnh, 104 loại; kiểm chứng đạt |
| Lưu cache | Không phải quét/băm lại ảnh khi Kaggle reset | Metadata, hash, hình, bảng, manifest cache | Hugging Face, revision, checkpoint, kiểm tra tính toàn vẹn | Repository và các CSV/JSON/PNG tái sử dụng |

**Phân biệt:** resize ảnh thu nhỏ để hiển thị mẫu không phải resize ảnh huấn luyện. pHash là công cụ kiểm tra dữ liệu, không phải FFT descriptor của mô hình phân loại. SHA256 là công cụ quản lý dữ liệu, không phải phép lọc ảnh trong giáo trình.

## 5. Kết quả khảo sát dataset

### 5.1. Cấu trúc và phân bố

| Split | Số ảnh | Tỷ lệ |
|---|---:|---:|
| Train | 17.581 | 69,94% |
| Validation (`val`) | 2.515 | 10,01% |
| Test | 5.040 | 20,05% |
| Tổng | 25.136 | 100% |

Mỗi split có đủ 30 lớp, tổng cộng 90 thư mục lớp. Giữ nguyên cách chia gốc khoảng 70/10/20; không tự ý chia lại. Train ít nhất là Banh pia (310 ảnh), nhiều nhất là Bun bo Hue (1.071 ảnh), tỷ lệ 3,45:1. Đây là mất cân bằng lớp đáng chú ý, không phải căn cứ loại bớt lớp. Dùng Macro-F1 cùng Accuracy, Top-3 và phân tích theo lớp; cân nhắc `class_weight` bằng Validation ở task mô hình.

### 5.2. Khả năng đọc ảnh

- 25.136/25.136 tệp vượt qua Pillow `verify()`, mode RGB, không có lỗi được ghi nhận.
- Bước pHash dùng `convert('RGB')` và tính thành công cho toàn bộ ảnh, là bằng chứng bổ sung về giải mã bằng Pillow. `verify()` riêng lẻ không bảo đảm giải mã đầy đủ pixel.
- OpenCV đọc thành công 25.136/25.136 ảnh, 0 lỗi; xuất hiện hai cảnh báo JPEG byte dư (`229 extraneous bytes before marker 0xd9`, `9 extraneous bytes before marker 0xe2`). Cảnh báo không đồng nghĩa lỗi giải mã; không loại ảnh chỉ vì cảnh báo.
- Đọc được ảnh không chứng minh ảnh đúng món, đúng nhãn hoặc không trùng.

| Định dạng thực tế (Pillow) | Số ảnh |
|---|---:|
| JPEG | 25.007 |
| PNG | 120 |
| MPO | 7 |
| BMP | 2 |
| Tổng | 25.136 |

Định dạng thực tế có thể khác phần mở rộng tên tệp. OpenCV `IMREAD_COLOR` thường trả BGR; Matplotlib hiển thị RGB. Không đổi kênh màu lặp lại.

### 5.3. Kích thước và tỷ lệ khung hình

| Thuộc tính | Trung bình | Nhỏ nhất | Trung vị | Lớn nhất |
|---|---:|---:|---:|---:|
| Chiều rộng (px) | 902,09 | 100 | 1.000 | 7.360 |
| Chiều cao (px) | 780,86 | 83 | 720 | 5.616 |
| Tỷ lệ rộng/cao | 1,259 | 0,4 | 1,333 | 4,0 |
| Dung lượng (KB, tính theo byte/1024) | 175,03 | 3,52 | 123,73 | 9.515,88 |

198 ảnh có chiều rộng hoặc cao > 3.000 px; 280 ảnh có tỷ lệ rộng/cao < 0,5 hoặc > 2,0. Không loại chúng chỉ vì kích thước khác biệt. Khi resize cần cân nhắc mất chi tiết, méo hình và nội suy; dùng 224×224 cho MobileNetV2 và 128×128 cho HOG là cấu hình khởi đầu trong plan, chưa phải tối ưu đã được chứng minh.

### 5.4. Khảo sát ảnh mẫu

Bước 7 gốc xem 5 ảnh/lớp của 10 lớp. Bước 7.1 mở rộng 5 ảnh/lớp cho đủ 30 lớp, tổng 150 ảnh Train, seed 42; 6 lưới, mỗi lưới 5 lớp × 5 ảnh.

| Quan sát tổng quan trên ảnh mẫu | Liên hệ kiến thức/task sau |
|---|---|
| Điều kiện sáng và độ tương phản thay đổi | Gamma, histogram equalization, CLAHE; kiểm tra ảnh hưởng thực tế |
| Góc chụp, khoảng cách và cách cắt khung thay đổi | Resize, nội suy, augmentation hình học |
| Nền, bát đĩa, nước chấm và vật thể phụ | HSV/HOG có thể mô tả cả nền; phân tích sai số |
| Bánh chưng/bánh tét có dạng nguyên gói, bóc lá và cắt lát | Biến thiên nội lớp (intra-class variation) |
| Bún/phở/hủ tiếu, bánh căn/bánh khọt, cao lầu/mì Quảng có dấu hiệu tương đồng | Tương đồng liên lớp (inter-class similarity); kiểm chứng bằng confusion matrix |

Nhận xét là định tính trên mẫu, không phải đánh giá toàn bộ 25.136 nhãn. File `train_sample_review.csv` là biểu mẫu, không được coi là mọi ảnh đã được xác minh. Không dùng ảnh Test để tinh chỉnh mô hình.

## 6. Kết quả kiểm tra ảnh trùng

![Phân bố các nhóm ảnh trùng theo SHA256](../../../images/v1/01-dataset/exact_duplicate_distribution.png)

*Phân bố các nhóm ảnh trùng theo SHA256*


### 6.1. SHA256 (Bước 8, 10)

SHA256 là hàm băm mật mã 256 bit (64 ký tự hex) tính trên byte tệp; tệp cùng nội dung byte cho cùng hash. Trong phạm vi dataset, cùng SHA256 được coi là bản sao chính xác với xác suất va chạm cực nhỏ. Resize, nén lại hoặc thay đổi metadata có thể làm SHA256 thay đổi mặc dù hình ảnh nhìn giống nhau.

| Phân loại | Nhóm | Tệp |
|---|---:|---:|
| Khác split, khác nhãn | 26 | 55 |
| Cùng split, khác nhãn | 12 | 24 |
| Khác split, cùng nhãn | 14 | 28 |
| Cùng split, cùng nhãn | 11 | 22 |
| Tổng | 63 | 129 |

60 nhóm có 2 tệp, 3 nhóm có 3 tệp; 40 nhóm khác split; 38 nhóm xung đột nhãn (79 tệp); 25 nhóm cùng nhãn (50 tệp). 129 đường dẫn duy nhất: Train 76, Validation 17, Test 36. Đây là các tệp thuộc nhóm trùng, không phải số ảnh đã loại. Có 66 bản ghi vượt quá một tệp mỗi nhóm (129−63), nhưng nếu loại cả nhóm xung đột thì số loại sẽ khác. Các số liệu nhóm được đối chiếu trực tiếp trên CSV. Chưa xác minh nhãn đúng.

### 6.2. pHash (Bước 9, 9.1, 9.2/12)

Perceptual Hash trong ImageHash mặc định: chuyển xám, resize 32×32, DCT 2D, lấy khối hệ số tần số thấp 8×8, so sánh từng hệ số với trung vị để tạo mã 64 bit (16 ký tự hex). DCT là kiến thức mở rộng có liên hệ với biểu diễn miền tần số; không đồng nhất với DFT/FFT trong Lecture 04.

Khoảng cách Hamming: `d_H(a,b) = popcount(a XOR b)` là số vị trí bit khác nhau. Ngưỡng ≤ 6 được chọn làm ngưỡng tìm ứng viên, không phải chứng minh hai ảnh là bản sao hay ngưỡng tối ưu.

Thử nghiệm ban đầu lấy 1.500 ảnh, 1.124.250 cặp (~0,356% số cặp toàn bộ), thu 1 ứng viên Hamming = 6, cùng Test và cùng Hu tieu. Notebook bổ sung khôi phục 25.136 hash, tính mới 0; dùng NumPy `uint64`, XOR và đếm bit theo block 512, chỉ xét cặp i < j để tránh tính lặp. Độ phức tạp vẫn O(n²), nhưng giảm overhead vòng lặp Python và không lưu ma trận khoảng cách toàn bộ.

C(25.136, 2) = 25.136 × 25.135 / 2 = **315.896.680 cặp**. Output ghi nhận thời gian so sánh 1,62 giây (không gồm tải cache hoặc tính pHash; không phải benchmark chung).

| Kết quả | Số cặp |
|---|---:|
| Tổng ứng viên Hamming ≤ 6 | 402 |
| Cặp đã biết exact SHA256 | 69 |
| Ứng viên còn lại chưa xác minh | 333 |

69 cặp exact = 60×1 + 3×3, khác đơn vị với 63 nhóm SHA256.

| Phân loại 333 ứng viên chưa xác minh | Số cặp |
|---|---:|
| Khác split, khác nhãn | 9 |
| Cùng split, khác nhãn | 12 |
| Khác split, cùng nhãn | 150 |
| Cùng split, cùng nhãn | 162 |
| Tổng | 333 |

159 cặp khác split, 21 cặp khác nhãn, hợp là 171 cặp (159+21−9). Đây là ứng viên, không phải số trường hợp leakage đã xác nhận, cũng không phải số ảnh riêng biệt. pHash có thể bỏ sót bản sao bị crop mạnh/xoay/chỉnh sửa hoặc tạo ứng viên giả vì hai ảnh có bố cục tương tự. Dừng xác minh thủ công theo phạm vi mới.

## 7. Lưu trữ, đầu ra và tái lập

Repository: [vchiendev/food_vn_classification – supplement_v1](https://huggingface.co/vchiendev/food_vn_classification/tree/main/task1_outputs/dd1a08753f303050e45f/supplement_v1). Cache key: `dd1a08753f303050e45f`. Đường dẫn dataset gốc Kaggle: `/kaggle/input/datasets/quandang/vietnamese-foods`.

| Tệp/kết quả | Nội dung và mục đích |
|---|---|
| `dataset_metadata.csv` | `path`, `split`, `class_name`, kích thước, mode, format, dung lượng và aspect ratio; đầu vào các bước sau |
| `sha256_records.csv` | SHA256 theo đường dẫn; tái sử dụng và kiểm tra bản sao |
| `exact_duplicates.csv` | 129 thành viên thuộc nhóm trùng |
| `exact_duplicate_groups.csv` | 63 nhóm và loại xung đột |
| `exact_duplicate_members.csv` | Đường dẫn, nhãn, split, group_id và loại nhóm |
| `exact_duplicate_summary.csv`, `exact_duplicate_distribution.png` | Bảng và hình tổng hợp nhóm |
| `opencv_decode_check.csv`, `opencv_decode_errors.csv` | Kiểm tra giải mã; danh sách lỗi rỗng |
| `train_sample_paths.csv`, `train_sample_review.csv` | Đường dẫn 150 ảnh và mẫu ghi chú khảo sát |
| `train_samples_01.png` … `train_samples_06.png` | Sáu lưới ảnh Train |
| `phash_records.csv`, `phash_errors.csv` | Hash toàn bộ và danh sách lỗi nếu có |
| `near_duplicate_candidates.csv`, `near_duplicate_summary.csv` | 402 cặp và phân loại; `known_exact` tách 69 cặp SHA256 |
| `cache_manifest.json`, `supplement_manifest.json`, `near_duplicate_complete.json` | Nhận diện cache, metadata/điều kiện tái sử dụng và tính toàn vẹn kết quả |

Notebook ghi nhận upload thành công; không xác nhận độc lập từng file trên HF. Cache key dựa trên thông tin đường dẫn/dung lượng không bảo đảm phát hiện thay đổi nội dung nếu kích thước tệp không đổi. Giữ dataset version, revision, seed và ID nhóm/cặp ổn định. Không công khai HF_TOKEN; kiểm tra quyền chia sẻ ảnh mẫu nếu repository public. Khi xây manifest dùng đường dẫn tương đối hoặc ánh xạ root để dễ chuyển môi trường.

## 8. Quyết định về làm sạch và giới hạn thực nghiệm

### 8.1. Quy tắc đầy đủ đã thống nhất trước đây (lưu để truy vết, chưa áp dụng)

- R4: Xung đột nhãn, xác định chắc nhãn đúng thì chỉ xét các bản có nhãn đúng.
- R5: Xung đột nhãn, không xác định chắc chắn thì loại cả nhóm.
- R1: Cùng nhãn, cùng split, giữ một bản theo thứ tự đường dẫn ổn định.
- R2: Cùng nhãn, khác split, ưu tiên giữ Train nếu có.
- R3: Chỉ có Test và Validation, ưu tiên giữ Test.
- Thứ tự: R4/R5 trước, sau đó R1–R3. Không sửa dữ liệu gốc. `confidence=high` cần căn cứ thị giác rõ hoặc đồng thuận độc lập có căn cứ; `low` nếu mơ hồ; `not_required` cho nhóm cùng nhãn chưa xác minh nhãn đúng tuyệt đối.
- pHash: chỉ xử lý như exact khi xác nhận cùng ảnh gốc; hai ảnh khác nhau chỉ giống bố cục hoặc ảnh chụp riêng biệt cùng Train có thể giữ. Khác nhãn luôn cần xem thủ công nếu muốn kết luận nhãn đúng. Các nhóm liên quan qua nhiều cặp phải được xem xét chung, không tự động suy ra bản sao chỉ từ khoảng cách hash.
- Nếu xử lý đầy đủ sau này, ghi `path`, `group_id`, `pair_id` nếu có, split, original_class, action, rule_id, confidence, reason, reviewer; thống kê số loại theo rule/split/lớp. Phần này là phương án đã bàn, không phải công việc bắt buộc còn lại của Task 1.

### 8.2. Phương án tối giản đã chốt ở cuối Task 1 (đã thực hiện trên Kaggle)

Không xác minh từng ảnh: loại toàn bộ 38 nhóm exact xung đột nhãn (79 tệp) vì không có nhãn đã xác minh; với 25 nhóm exact cùng nhãn (50 tệp), giữ một bản mỗi nhóm theo Train → Test → Validation và thứ tự đường dẫn, loại 25 bản. Không đổi nhãn; không chuyển split; không xóa file gốc. Không tự động loại 333 ứng viên pHash chưa xác minh. Quy tắc loại toàn bộ nhóm xung đột là lựa chọn bảo thủ vì bỏ qua xác minh, không có nghĩa cả 79 ảnh đều sai nhãn.

Kết quả thực tế từ output Kaggle, khớp phép tính trước đó trên CSV:

| Lý do loại | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|
| Nhóm xung đột nhãn chưa xác minh | 44 | 9 | 26 | 79 |
| Bản sao cùng nhãn | 10 | 7 | 8 | 25 |
| Tổng loại | 54 | 16 | 34 | 104 |

| Split | Ban đầu | Đã loại | Còn lại |
|---|---:|---:|---:|
| Train | 17.581 | 54 | 17.527 |
| Val | 2.515 | 16 | 2.499 |
| Test | 5.040 | 34 | 5.006 |
| Tổng | 25.136 | 104 | 25.032 |

104/25.136 ≈ 0,41% dataset; Test đã loại 34/5.040 ≈ 0,67%. Output Kaggle do người học cung cấp khớp kết quả tính thử trước đó. Tên manifest là `manifest_sha256_filtered.csv` để không ngụ ý đã làm sạch hoàn toàn.


#### 8.2.1. Thống kê chi tiết theo quy tắc (kết quả thực tế)

| Quy tắc loại | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|
| R5 – Nhóm xung đột chưa xác minh | 44 | 9 | 26 | 79 |
| R1 – Cùng nhãn, cùng split | 10 | 1 | 0 | 11 |
| R2 – Cùng nhãn, ưu tiên Train | 0 | 4 | 8 | 12 |
| R3 – Cùng nhãn, ưu tiên Test thay Val | 0 | 2 | 0 | 2 |
| Tổng | 54 | 16 | 34 | 104 |

R4 không áp dụng. `confidence=not_verified` cho xung đột nhãn chưa xem ảnh (không đồng nghĩa nhãn chắc chắn sai); `not_required` cho nhóm cùng nhãn. Nhật ký gồm 129 tệp, 104 `drop` và 25 `keep` theo quy tắc và kết quả kiểm chứng. Giữ bản có đường dẫn nhỏ nhất theo thứ tự từ điển nếu nhiều bản cùng split ưu tiên.

#### 8.2.2. Input, xử lý, output và điều kiện đóng Task 1

**Input:** Ba CSV gốc `dataset_metadata.csv`, `sha256_records.csv`, `exact_duplicate_members.csv` ở `task1_outputs/dd1a08753f303050e45f/`. Notebook tải cùng một revision của HF và kiểm tra các khóa path/split/class_name, danh sách hash trùng, số bản ghi, số nhóm. Không mở ảnh, không tính lại SHA256/pHash. Điều kiện: gắn đúng dataset gốc và cấp Kaggle Secret `HF_TOKEN`.

**Xử lý:** Gom theo SHA256, áp R5 trước, R1–R3 cho nhóm cùng nhãn; ghi keep/drop theo tệp; lọc metadata theo đường dẫn. Không gán lại nhãn, không chuyển split, không xóa file ảnh. `class_id` cố định từ 0–29 theo thứ tự tên lớp gốc; `relative_path` tính từ root dataset, giúp dùng lại ở môi trường khác.

**Output:** thư mục `cleaning_v1/` dưới cache key (local `/kaggle/working/task1_outputs/dd1a08753f303050e45f/cleaning_v1/`, HF `task1_outputs/dd1a08753f303050e45f/cleaning_v1/`).

| File | Nội dung |
|---|---|
| `manifest_sha256_filtered.csv` | Metadata, SHA256, class_id và relative_path của ảnh giữ lại |
| `cleaning_decisions.csv` | 129 quyết định keep/drop, group_id, rule_id, confidence, reason, kept_path |
| `cleaning_by_split.csv` | Số lượng trước/sau/loại theo split |
| `cleaning_by_class.csv` | Số lượng trước/sau/loại theo split và lớp |
| `cleaning_by_rule.csv` | Số tệp loại theo rule và split |
| `class_mapping.json` | Ánh xạ tên lớp sang class_id dùng chung |
| `cleaning_summary.json` | Cache key, revision nguồn, phạm vi lọc, kết quả kiểm chứng, SHA256 của manifest |

**Điều kiện đạt:** 25.032 dòng, 30 lớp trong mỗi split, path và SHA256 duy nhất, không còn đường dẫn bị loại, giữ nguyên split/nhãn, không mất mẫu ngoài danh sách loại. Số ảnh theo split/rule khớp bảng dự kiến. Chỉ đánh dấu hoàn thành khi cell in thông báo kiểm chứng thành công. Upload HF là bước lưu trữ; nếu upload lỗi thì kết quả local vẫn có thể dùng, nhưng chưa xác nhận lưu từ xa.

**Trạng thái xác minh hiện tại:** Người học đã cung cấp output Kaggle: `KIỂM CHỨNG THÀNH CÔNG — không còn SHA256 lặp trong manifest.` Toàn bộ số lượng theo split và rule khớp dự kiến; đủ 30 lớp mỗi split. Notebook báo upload thành công.

- [Commit kết quả](https://huggingface.co/vchiendev/food_vn_classification/commit/221599cf222c9d2469d238e9fb0b39e017162604).
- [Thư mục cleaning_v1](https://huggingface.co/vchiendev/food_vn_classification/tree/main/task1_outputs/dd1a08753f303050e45f/cleaning_v1).
- Revision cố định dùng từ Task 2: `221599cf222c9d2469d238e9fb0b39e017162604`.

Căn cứ là console người học cung cấp và code đã kiểm tra; chưa tải lại độc lập các file ở commit trên. Không cần rà soát thêm pHash trước khi chuyển task.

### 8.3. Hạn chế cần ghi trong báo cáo cuối kỳ

- Chỉ dùng manifest lọc SHA256 sau khi cell kiểm chứng đạt; không tuyên bố dataset sạch hoặc không có leakage. Nếu cell chưa đạt, chưa bắt đầu huấn luyện.
- Lọc SHA256 chỉ giải quyết trùng tuyệt đối theo quy tắc; nguy cơ gần trùng, ảnh cùng nguồn và nhãn sai ngoài nhóm SHA256 vẫn tồn tại. 333 cặp pHash chưa xác minh, không suy ra số ảnh thực sự trùng từ số cặp.
- Ảnh trùng giữa Train/Test có thể làm kết quả lạc quan; ảnh cùng nội dung khác nhãn có thể làm học và đánh giá kém ổn định. Mức ảnh hưởng thực tế chưa đo, không khẳng định nhỏ/không đáng kể chỉ vì số lượng ít.
- Loại ảnh Test mơ hồ có thể làm tập đánh giá dễ hơn, còn loại rò rỉ có thể làm điểm giảm. Nếu lọc, phải ghi số liệu trước/sau và không so trực tiếp với điểm trên Test gốc như cùng một tập.
- Tất cả mô hình dùng cùng split/manifest đã chốt trước huấn luyện. Train dùng để fit; Validation dùng để chọn cấu hình; Test chỉ đánh giá cuối cùng. Augmentation chỉ Train. Không thay đổi Test theo kết quả dự đoán.
- Khảo sát ảnh mẫu mang tính định tính. Không đánh giá đầy đủ nhãn, độ mờ hoặc watermark của mọi ảnh.

## 9. Liên hệ kiến thức học trên lớp và phiếu điểm

| Tài liệu | Nội dung liên quan Task 1 | Liên hệ task sau |
|---|---|---|
| Lecture 01, slide 5–12, 31–33 | Ảnh số, pixel, phân cấp xử lý ảnh, phân tích/nhận dạng | Sơ đồ pipeline, phân biệt image-to-image với image-to-label |
| Lecture 02, slide 4–16 | Sampling, quantization, độ phân giải không gian/mức xám, RGB | Resize và nội suy, mất chi tiết, đặc trưng màu |
| Lecture 03, slide 2, 4–7, 10–11, 25–31 | Biến đổi cường độ, lân cận/kernel, gamma, độ tương phản; histogram và lọc không gian | Minh họa enhancement, Gaussian/Median, gradient; đánh giá hiệu quả |
| Lecture 04, slide 4–6, 12–21 | Magnitude/phase, tần số thấp/cao, FFT shift, tích chập, padding | FFT descriptor và minh họa lọc tần số; pHash dùng DCT là mở rộng |
| Giới thiệu OpenCV, slide 6–13, 16–21 | BGR, đọc ảnh, kiểm tra `None`, RGB để hiển thị Kaggle | Tiền xử lý, grayscale, blur, Canny, crop/resize |

Task 1 phục vụ mục 2.1 (20 điểm) và hỗ trợ 1.1 (đặc điểm đầu vào), 3.2 (quá trình xây dựng), 3.3 (hình/bảng). Không phải mọi kỹ thuật trong giáo trình đều đã được triển khai ở Task 1. SHA256, pHash, Hamming, cache, quy trình ML và metric phân loại là kiến thức/công cụ bổ sung; phần lọc và đặc trưng nhận dạng sẽ thực hiện ở các task sau.

## 10. Kiến thức vấn đáp cần nắm

Các câu trả lời dưới đây là gợi ý giải thích bằng lời của sinh viên; cần hiểu và đối chiếu code thực tế, không học thuộc máy móc.

### A. Bài toán và dữ liệu

**1. Đồ án giải quyết bài toán gì? Input và output là gì?**  
Phân loại ảnh đa lớp (single-label classification) trong 30 lớp món ăn. Input cuối cùng là ảnh; output mô hình là nhãn hoặc điểm/xác suất dự đoán của các lớp. Không xác định vị trí từng món như object detection, không phân vùng pixel như segmentation, không suy ra calo chính xác chỉ từ ảnh. Riêng Task 1, output là thống kê và dữ liệu khảo sát, chưa có mô hình.

**2. Tại sao cần khảo sát trước khi huấn luyện?**  
Để biết số lớp, phân bố, kích thước, định dạng và khả năng giải mã; phát hiện nguy cơ nhãn nhiễu/trùng dữ liệu; chọn resize, metric và cách đánh giá phù hợp. Không làm chỉ để vẽ biểu đồ.

**3. Dataset có bao nhiêu ảnh và lớp?**  
25.136 ảnh, 30 lớp; Train 17.581, Validation 2.515, Test 5.040 (xấp xỉ 70/10/20). 90 thư mục lớp vì mỗi split có đủ 30 lớp. Đây là số liệu gốc, chưa loại ảnh.

**4. Train, Validation, Test khác nhau thế nào?**  
Train để học tham số và fit scaler/PCA nếu dùng; Validation để chọn siêu tham số, pipeline, checkpoint; Test để đánh giá cuối sau khi chốt. Không dùng Test để chọn cấu hình. Augmentation chỉ tạo biến thể cho Train.

**5. Tại sao giữ split gốc và đủ 30 lớp?**  
Dataset đã có split, thuận tiện tái lập và so sánh trên cùng nguồn. Không loại lớp chỉ vì số ảnh ít. Tuy nhiên split gốc có ảnh trùng nên cần báo cáo hạn chế; giữ split không đồng nghĩa đã chống leakage.

**6. Dataset mất cân bằng như thế nào? Vì sao dùng Macro-F1?**  
Train có 310 ảnh Banh pia và 1.071 ảnh Bun bo Hue ở hai cực, tỷ lệ 3,45:1. Accuracy là tỷ lệ dự đoán đúng chung nên lớp nhiều ảnh có ảnh hưởng lớn hơn. Macro-F1 tính F1 từng lớp rồi lấy trung bình đều giữa 30 lớp: F1 = 2PR/(P+R), Macro-F1 = (1/30)Σ F1_i. Báo cáo cả Accuracy và Macro-F1; chưa có kết quả mô hình.

### B. Kiến thức ảnh số và kiểm tra tệp

**7. Ảnh số là gì? RGB và grayscale khác nhau thế nào?**  
Ảnh số là biểu diễn rời rạc theo tọa độ và giá trị pixel. Ảnh xám thường là ma trận M×N; ảnh màu RGB có ba thành phần mỗi pixel, biểu diễn thường là M×N×3. Với ảnh 8-bit mỗi kênh, có 256 mức, từ 0–255. (Lecture 01, slide 5–8; Lecture 02, slide 7–16.)

**8. Sampling và quantization là gì?**  
Sampling rời rạc hóa tọa độ không gian; quantization rời rạc hóa biên độ/cường độ thành hữu hạn mức. Resize là resampling ảnh đã số hóa, không đồng nhất với lượng tử hóa cường độ. (Lecture 02, slide 4–10.)

**9. Vì sao thống kê kích thước và aspect ratio?**  
Ảnh có kích thước/tỷ lệ khác nhau; mô hình và descriptor cần đầu vào nhất quán. Thu nhỏ có thể mất chi tiết sợi bún, hạt cơm; resize trực tiếp về vuông có thể làm méo hình. Aspect ratio = width/height; 280 ảnh nằm ngoài khoảng [0,5; 2,0]. Không tự động xóa ảnh ngoại lệ.

**10. Pillow verify() và OpenCV imread() khác gì?**  
`verify()` kiểm tra tính hợp lệ tệp theo khả năng của Pillow, không bảo đảm giải mã mọi pixel. `imread` thực sự đọc ảnh thành mảng pixel, trả `None` nếu không đọc được trong trường hợp thông thường. pHash dùng convert RGB cũng cung cấp bằng chứng giải mã. Dataset có 0 lỗi giải mã OpenCV, nhưng có hai cảnh báo JPEG byte dư; không đồng nghĩa ảnh đúng nhãn.

**11. Vì sao cần đổi BGR sang RGB?**  
OpenCV đọc màu thường theo BGR, Matplotlib và pipeline CNN thường dùng RGB. Nếu hiển thị BGR trực tiếp như RGB, đỏ và xanh dương có thể bị đảo. Dùng `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` khi cần. (Giới thiệu OpenCV, slide 6, 13.)

**12. Vì sao định dạng và phần mở rộng có thể khác nhau?**  
Đuôi tệp là tên, còn định dạng do cấu trúc nội dung quyết định. Pillow phát hiện 7 MPO, 2 BMP, 120 PNG và 25.007 JPEG trong danh sách ảnh. Không kết luận lỗi chỉ vì khác JPEG.

### C. Khảo sát ảnh mẫu

**13. Tại sao lấy 5 ảnh/lớp từ Train, seed 42?**  
Lấy mẫu đều cho cả 30 lớp, tránh chỉ quan sát lớp lớn; seed hỗ trợ tái lập với cùng dữ liệu/thứ tự/phương pháp. 150 ảnh giúp khảo sát nhanh, không chứng minh mọi nhãn đúng. Chọn Train giúp hạn chế dùng Test để phát triển phương pháp.

**14. Quan sát ảnh mẫu giúp gì cho bước tiền xử lý?**  
Thay đổi ánh sáng gợi ý khảo sát gamma/histogram/CLAHE; khác góc chụp gợi ý augmentation; nền phức tạp ảnh hưởng đặc trưng toàn ảnh; kích thước khác nhau dẫn đến resize. Không khẳng định mọi phép tăng cường đều cải thiện nhận dạng khi chưa thực nghiệm.

**15. Intra-class variation và inter-class similarity là gì?**  
Intra-class variation: cùng một món nhưng khác cách trình bày, góc chụp, ánh sáng. Inter-class similarity: các món khác nhau nhưng có màu/hình dạng gần nhau. Ví dụ bánh căn/bánh khọt hoặc bún/phở/hủ tiếu. Đây là giả thuyết khó phân biệt, sẽ kiểm tra bằng confusion matrix.

### D. SHA256, pHash và rò rỉ dữ liệu

**16. SHA256 hoạt động thế nào và vì sao đọc theo block?**  
Hàm băm nội dung byte thành digest 256 bit. Đọc theo khối 1 MiB giúp không nạp toàn bộ file vào RAM. Gom theo digest để tìm bản sao. Đây là hash mật mã, không đo khoảng cách thị giác. Hai ảnh resize/nén lại có thể cho digest khác nhau.

**17. Kết quả SHA256 là gì? 63 nhóm và 129 tệp có nghĩa gì?**  
63 nhóm có ít nhất hai tệp cùng digest; tổng 129 thành viên. Có 40 nhóm khác split, 38 nhóm khác nhãn, 26 nhóm đồng thời cả hai. 129−63=66 là số bản sao dư nếu mỗi nhóm giữ một bản, không phải số tệp đã xóa. Chưa xóa ảnh.

**18. Data Leakage khác Label Noise thế nào?**  
Leakage là thông tin lẽ ra chỉ ở tập đánh giá lọt vào quá trình học/chọn mô hình (ví dụ ảnh Test lặp ở Train). Label Noise là nhãn sai hoặc không nhất quán. Một nhóm ảnh có thể mắc cả hai; lỗi nhãn không nhất thiết luôn là leakage và ảnh trùng không nhất thiết làm tăng accuracy nếu nhãn xung đột.

**19. pHash là gì? Tại sao bổ sung sau SHA256?**  
pHash mô tả cấu trúc thị giác thô qua DCT, tạo mã 64 bit. Nó có thể tìm các ảnh cùng gốc dù tệp đã nén lại hoặc thay đổi kích thước; SHA256 có thể bỏ sót trường hợp này. pHash không đảm bảo tìm được mọi bản sao và có thể nhận nhầm ảnh giống bố cục.

**20. DCT khác DFT/FFT như thế nào?**  
DCT dùng các hàm cosine, cho hệ số thực với ảnh thực; DFT biểu diễn bằng các hàm mũ phức, có magnitude và phase. FFT là thuật toán tính DFT nhanh. Cả hai liên hệ với phân tích tần số nhưng pHash dùng DCT, còn FFT descriptor của đồ án dự kiến dùng phổ Fourier. Không trình bày pHash như thuật toán đã được dạy trực tiếp nếu slide không có nội dung đó.

**21. Hamming distance là gì? Ngưỡng ≤ 6 có ý nghĩa gì?**  
Số bit khác nhau giữa hai chuỗi. XOR cho bit 1 ở nơi khác nhau, popcount đếm các bit 1. Ví dụ 101100 và 101010 khác 2 bit. Với pHash 64 bit, ngưỡng ≤ 6 là điều kiện tạo ứng viên, không phải bằng chứng chắc chắn trùng hay ngưỡng tối ưu đã được chứng minh.

**22. Vì sao số cặp tăng rất nhanh? Tại sao dùng block?**  
N ảnh có N(N−1)/2 cặp không thứ tự. 1.500 ảnh có 1.124.250 cặp, toàn dataset có 315.896.680. NumPy XOR/popcount vector hóa, block 512 hạn chế bộ nhớ, chỉ xét i<j tránh cặp lặp và tự so sánh. Độ phức tạp vẫn O(n²). Output đo 1,62 giây cho tìm cặp, không gồm tính hash/tải cache.

**23. Vì sao có 69 cặp SHA256 nhưng chỉ 63 nhóm?**  
60 nhóm hai tệp tạo 60 cặp, 3 nhóm ba tệp tạo 9 cặp, tổng 69. Nhóm, tệp, cặp là các đơn vị khác nhau.

**24. 333 ứng viên pHash có phải 333 ảnh trùng không?**  
Không. Đó là 333 cặp chưa xác minh, sau khi loại 69 cặp SHA256 đã biết khỏi 402 ứng viên. 159 cặp khác split và 21 cặp khác nhãn chỉ báo hiệu nguy cơ. Chưa xác định số ảnh trùng thực sự hay tác động lên mô hình.

### E. Quyết định thiết kế, tái lập và giới hạn

**25. Vì sao dừng Task 1 khi chưa xác minh tất cả ảnh trùng?**  
Đã hoàn thành khảo sát và phát hiện vấn đề trên toàn dataset. Mục tiêu đồ án là phân loại bằng xử lý ảnh, nên dành nguồn lực cho mô hình và thực nghiệm. Chấp nhận giới hạn chưa xác minh gần trùng; thống nhất lọc exact tự động ngay cuối Task 1 để giảm nguy cơ mà không cần xem hàng trăm ảnh. Không tuyên bố dataset sạch hoặc tác động không đáng kể.

**26. Nếu không xem nhãn thủ công thì xử lý SHA256 thế nào?**  
Phương án đã chốt: bỏ toàn bộ 38 nhóm xung đột (79 tệp), giữ một bản trong mỗi nhóm cùng nhãn theo ưu tiên Train, Test, Val. Đã loại 104 tệp (~0,41%), còn 25.032 theo output Kaggle kiểm chứng thành công. Đây là quy tắc bảo thủ. Không tự động loại pHash chỉ vì Hamming nhỏ.

**27. Vì sao cần giữ nguyên dữ liệu gốc và dùng manifest?**  
Để truy vết thay đổi, dễ tái lập và đảm bảo cả hai nhánh mô hình dùng chính xác cùng tập dữ liệu. Manifest liệt kê path, split, class_name/class_id; có thể lọc mà không sửa `/kaggle/input`. Bước cuối Task 1 dùng metadata để tạo manifest lọc SHA256; đã xác nhận output Kaggle do người học gửi.

**28. Vì sao lưu cache trên Hugging Face?**  
Kaggle có thể reset phiên; metadata/hash và kết quả khảo sát giúp tránh tính lại. Lưu revision/cache key, kiểm tra phù hợp dataset và giữ ID nhóm/cặp. Cache không phải đảm bảo tuyệt đối nếu nội dung tệp đổi nhưng đường dẫn/dung lượng giữ nguyên. Không tiết lộ token.

**29. Việc làm sạch Test có làm kết quả thiếu công bằng không?**  
Có thể thay đổi độ khó và kích thước tập đánh giá. Cần chốt quy tắc trước huấn luyện, ghi số ảnh theo split/lớp, dùng cùng Test cho mọi mô hình, không loại mẫu vì mô hình dự đoán sai. Nếu chưa lọc phải nói rõ nguy cơ leakage. Không khẳng định ảnh hưởng nhỏ trước khi đo.

**30. Task 1 vận dụng kiến thức môn học ở đâu?**  
Ảnh số/pixel, sampling, độ phân giải, RGB/grayscale, đọc ảnh OpenCV, phân tích dữ liệu đầu vào và liên hệ tần số qua pHash/DCT. Các phép enhancement, convolution, lọc không gian/tần số và đặc trưng nhận dạng chưa triển khai ở Task 1; sẽ thể hiện trong task sau. SHA256 và cache là công cụ bổ sung cho quản lý dữ liệu.

**31. Vì sao sau lọc SHA256 vẫn không thể khẳng định hết data leakage?**  
Các ảnh cùng nội dung nhưng khác byte, ảnh crop/resize hoặc cùng nguồn có thể còn nằm ở các split. pHash mới tạo ứng viên, chưa xác minh 333 cặp ngoài SHA256. Vì vậy chỉ kết luận không còn SHA256 lặp trong manifest sau khi kiểm tra, không kết luận hết mọi dạng trùng.

**32. Vì sao ưu tiên Train rồi Test rồi Val?**  
Đây là quy tắc cố định đã chốt trước huấn luyện: giữ bản Train nếu có để giữ dữ liệu học, nếu chỉ có Test và Val thì giữ Test. Không di chuyển ảnh sang split khác. Quy tắc có thể thay đổi phân bố đánh giá nên phải báo cáo số mẫu trước/sau và dùng chung manifest.

**33. Làm sao chứng minh bước lọc đúng mà không mở ảnh?**  
Đối chiếu khóa metadata và bảng SHA256, kiểm tra danh sách thành viên trùng đúng với toàn bộ hash, kiểm tra số lượng keep/drop, không còn hash/path lặp, đủ 30 lớp mỗi split, nhãn và split giữ nguyên. Các kiểm tra dựa vào cache gốc; không chứng minh chất lượng ngữ nghĩa của mọi ảnh.

## 11. Bàn giao sang Task 2

- Tái sử dụng cache, metadata, thống kê và file ảnh mẫu, không chạy lại Task 1.
- Cell cuối Task 1 đã kiểm chứng thành công. Task 2 dùng `manifest_sha256_filtered.csv` và `class_mapping.json` trong `cleaning_v1`; không quét lại thư mục ảnh gốc để lập danh sách huấn luyện. Không yêu cầu rà soát thủ công 333 cặp pHash.
- Giữ đủ 30 lớp, split cố định và một danh sách đầu vào chung cho cả hai nhánh.
- Tập trung thiết kế tiền xử lý: đọc BGR/RGB đúng, resize/nội suy, grayscale, histogram, gamma/CLAHE, Gaussian/Median, Sobel/Canny, FFT magnitude/phase, minh họa low-pass/high-pass. Chỉ chọn đưa vào pipeline theo thực nghiệm, không mặc định tất cả kỹ thuật đều có lợi.
- Giữ hướng tiếp cận HSV/HOG/FFT + SVM/kNN và MobileNetV2 theo plan. Đánh giá trên cùng dữ liệu, lưu cấu hình và kết quả.

**Kết luận:** Giai đoạn khảo sát Task 1 hoàn thành theo phạm vi điều chỉnh. 25.136 ảnh, 30 lớp, 0 lỗi giải mã OpenCV; khảo sát 150 ảnh mẫu; phát hiện 63 nhóm SHA256 và 402 cặp ứng viên pHash, trong đó 333 chưa xác minh ngoài exact. Đã có cache và minh chứng. Đã lọc SHA256 tối thiểu và giữ 25.032 ảnh (Train 17.527, Val 2.499, Test 5.006), loại 104 tệp; kiểm chứng đạt theo console Kaggle. Chưa huấn luyện. Task 1 chính thức đóng; Task 2 chuẩn bị pipeline dùng chung, sau đó chuyển trọng tâm sang xử lý ảnh và nhận dạng.

---

[Task 2 →](task2_pipeline.md) · [Mục lục báo cáo](../../bao_cao.md)
