# V1 · Task 2 — Chuẩn bị dữ liệu

[Mục lục báo cáo](../../bao_cao.md) · [task2-data-pipeline](../../../notebooks/v1/task2-data-pipeline.ipynb)

**Đồ án:** Nhận dạng món ăn Việt Nam bằng xử lý ảnh số, học máy và học sâu.  
**Trạng thái:** Hoàn thành theo phạm vi kế hoạch Task 2.  
**Căn cứ:** Notebook đã chạy [task2-data-pipeline.ipynb](../../../notebooks/v1/task2-data-pipeline.ipynb) (16 cell, 8 cell code có execution count 1–8), [plan_task2_data_pipeline.md](../../plans/v1/plan_task2_data_pipeline.md) và kết quả Task 1 đã chốt.\
**Môi trường:** Kaggle, pipeline CPU, OpenCV, NumPy, Pandas, Matplotlib, Hugging Face Hub.  
**Phạm vi kiểm duyệt:** Đọc code, console và hình thực tế nhúng trong notebook. Chưa chạy lại trên Kaggle hoặc tải độc lập các artifact từ repository.

## 1. Mục tiêu và phạm vi

Task 1 đã khảo sát 25.136 ảnh, loại 104 bản ghi theo SHA256 và chốt 25.032 ảnh thuộc 30 lớp. Task 2 không làm sạch hay chia dữ liệu lại. Nhiệm vụ là xây dựng nền tảng đọc ảnh, quản lý nhãn, đường dẫn, split và xử lý ảnh cơ bản dùng chung cho hai nhánh nhận dạng.

- Nhánh A: HSV Histogram, HOG, FFT descriptor và SVM/kNN.
- Nhánh B: MobileNetV2 transfer learning.

Cả hai nhánh phải dùng cùng manifest và class mapping; có thể dùng kích thước hoặc cách chuẩn hóa riêng theo thuật toán. Task 2 không huấn luyện, không đánh giá accuracy, không augmentation và không lưu toàn bộ ảnh resize.

## 2. Input, pipeline và output tổng thể

### 2.1. Input chính thức

| Thành phần | Giá trị |
|---|---|
| Dataset | `quandang/vietnamese-foods` |
| Root Kaggle thực tế | `/kaggle/input/datasets/quandang/vietnamese-foods` |
| Repository HF | `vchiendev/food_vn_classification` (model) |
| Cache key | `dd1a08753f303050e45f` |
| Revision Task 1 | `221599cf222c9d2469d238e9fb0b39e017162604` |
| Remote directory | `task1_outputs/dd1a08753f303050e45f/cleaning_v1/` |
| Manifest | `manifest_sha256_filtered.csv` |
| Mapping | `class_mapping.json` |
| Summary | `cleaning_summary.json` |
| SHA256 của file manifest | `ef67bff93ab9f9d3a45b366e134df6a28c85686f79443c28dbfeb399f208af04` |
| Seed | 42 |

### 2.2. Pipeline

```text
Task 1: manifest + mapping + summary (commit cố định)
        ↓
Kiểm tra SHA256 CSV, schema, nhãn, split
        ↓
Dựng đường dẫn từ relative_path và root Kaggle
        ↓
DataFrame Train / Val / Test
        ↓
read_rgb(path) → RGB uint8 (H,W,3)
        ├── resize_rgb(...,128) → to_gray() → HOG ở Task 4
        ├── RGB/gray theo cấu hình descriptor → HSV, FFT ở Task 4
        └── resize_rgb(...,224) → preprocessing riêng ở Task 5
        ↓
Kiểm thử kỹ thuật → lưu module + config + check + hình
```

Các hàm xử lý ảnh không học tham số từ dữ liệu. Validation/Test chỉ được kiểm tra kỹ thuật ở Task 2, không được dùng để chọn mô hình hoặc phương pháp tăng cường.

### 2.3. Output thực tế

Local: `/kaggle/working/task2_outputs/dd1a08753f303050e45f/pipeline_v1`.

| File | Vai trò | Kích thước notebook ghi nhận |
|---|---|---:|
| `data_pipeline.py` | Module đọc ảnh, nạp manifest, dựng path, split, resize, grayscale | 6.587 byte |
| `data_config.json` | Cấu hình, revision Task 1, hash manifest/module, phiên bản thư viện | 1.281 byte |
| `pipeline_check.json` | Kết quả kiểm thử, số mẫu, đường dẫn mẫu, số lỗi | 2.067 byte |
| `resize_examples.png` | Hình minh chứng xử lý trên 3 ảnh Train | 2.584.574 byte |

Commit Task 2: `7c2d70946feafc7cc26106607eaa8ef14a225e13`.

- [Commit Hugging Face](https://huggingface.co/vchiendev/food_vn_classification/commit/7c2d70946feafc7cc26106607eaa8ef14a225e13)
- [Thư mục pipeline_v1 tại revision cố định](https://huggingface.co/vchiendev/food_vn_classification/tree/7c2d70946feafc7cc26106607eaa8ef14a225e13/task2_outputs/dd1a08753f303050e45f/pipeline_v1)

Console notebook báo upload thành công. Không khẳng định đã xác minh độc lập nội dung trên HF.

## 3. Chi tiết từng bước: mục tiêu, lý do, input/output, kết quả

### 3.1. Bước 2.1 – Khôi phục dữ liệu từ Hugging Face

**Mục tiêu:** dùng đúng phiên bản dữ liệu Task 1, tránh lấy nhầm manifest hoặc mapping.

**Tại sao:** nếu tự quét thư mục dataset gốc, 104 ảnh đã loại có thể trở lại. Nếu dùng revision `main` thay vì commit cố định, dữ liệu có thể thay đổi giữa các lần thực nghiệm.

**Input:** ba file manifest, mapping, summary cùng revision Task 1.

**Cài đặt:** `download_task1()` tải bằng `hf_hub_download`; `load_manifest()` đọc JSON/CSV, kiểm tra cache key, trạng thái validation, hash file manifest, các cột bắt buộc, số dòng, split, path, SHA256 lưu sẵn và ánh xạ class ID. Mapping phải là song ánh giữa 30 tên lớp và ID 0–29. Kiểm tra đủ 30 lớp trong mỗi split.

**Output:** `df_manifest`, `class_to_id`, `id_to_class`, `task1_summary`.

**Kết quả thực tế:** 25.032 dòng, 30 lớp, đúng hash manifest và revision; không phát sinh lỗi kiểm tra. Ví dụ: Banh beo → 0, Banh duc → 6, Bun bo Hue → 14, Pho → 28, Xoi xeo → 29. Không tự tạo lại mapping trong các task sau.

**Lưu ý:** hash của file CSV xác nhận tính nhất quán của manifest với summary. Task 2 không tính lại hash nội dung 25.032 ảnh trên Kaggle; không chứng minh độc lập byte ảnh gốc không thay đổi.

### 3.2. Bước 2.2 – Chuẩn bị Train / Validation / Test

**Mục tiêu:** xây đường dẫn hợp lệ trên môi trường hiện tại, giữ nguyên split/nhãn.

**Tại sao:** đường dẫn tuyệt đối có thể thay đổi khi mount dataset. `relative_path` là khóa đường dẫn có thể dùng lại trên môi trường khác.

**Input:** `df_manifest`, root dataset Kaggle.

**Cài đặt:** `find_dataset_root()` tìm root chứa `Images/Train`, `Images/Validate`, `Images/Test`; `attach_paths()` dựng path từ `relative_path`, kiểm tra path không tuyệt đối, không đi ra ngoài bằng `..`, đối chiếu thư mục split/nhãn, kiểm tra đường dẫn duy nhất và tồn tại. Giữ đường dẫn ban đầu trong `source_path`. `split_manifest()` lọc các dòng theo split, không chia ngẫu nhiên lại.

**Output:** `df_train`, `df_val`, `df_test`.

| Split | Số ảnh thực tế | Vai trò |
|---|---:|---|
| Train | 17.527 | Fit mô hình, scaler, PCA nếu sử dụng |
| Val | 2.499 | Chọn cấu hình và checkpoint |
| Test | 5.006 | Đánh giá cuối sau khi chốt cấu hình |
| Tổng | 25.032 | 30 lớp, đủ lớp trong từng split |

**Kết quả:** notebook xác nhận toàn bộ 25.032 đường dẫn tồn tại. Không có lỗi thiếu đường dẫn. Đây là kiểm tra tồn tại, không phải giải mã lại toàn bộ ảnh.

### 3.3. Bước 2.3 – Hàm đọc ảnh RGB

**Mục tiêu:** thống nhất hợp đồng đầu vào của các thuật toán xử lý ảnh.

**Tại sao:** OpenCV đọc ảnh màu theo BGR, trong khi Matplotlib và pipeline chung dùng RGB. Sai thứ tự kênh làm sai màu hiển thị, histogram màu hoặc dữ liệu đầu vào CNN.

**Input:** đường dẫn ảnh.

**Cài đặt:** `cv2.imread(path, cv2.IMREAD_COLOR)`, kiểm tra None, chuyển `cv2.COLOR_BGR2RGB`; `validate_rgb()` kiểm tra mảng NumPy không rỗng, 3 chiều, 3 kênh, dtype uint8. Nếu đọc thất bại, báo lỗi kèm path, không bỏ ảnh âm thầm.

**Output:** `read_rgb(path)` trả mảng RGB `(H,W,3)`, uint8, miền biểu diễn 0–255. Không chia 255 ở bước chung.

**Kết quả thực tế:** mẫu Banh duc, ID 6, shape `(360,480,3)`, dtype `uint8`, min/max 0/255. Kiểm thử màu bằng PNG tổng hợp: BGR `[10,20,200]` phải trở thành RGB `[200,20,10]`; kiểm tra đạt.

### 3.4. Bước 2.4 – Resize và grayscale cơ bản

**Mục tiêu:** chuẩn hóa kích thước và tạo ảnh xám khi descriptor yêu cầu.

**Input:** ảnh RGB uint8 và kích thước đích.

**Tại sao:** các descriptor và CNN yêu cầu đầu vào có kích thước nhất quán. HOG 128×128 giúp kiểm soát số chiều; MobileNetV2 chọn 224×224. Đây là cấu hình baseline, chưa phải tối ưu thực nghiệm.

**Cài đặt:** `resize_rgb(img,size)` nhận số nguyên hoặc tuple `(width,height)`; nếu không tăng chiều nào và giảm ít nhất một chiều thì `INTER_AREA`, nếu tăng hoặc hỗn hợp thì `INTER_LINEAR`, nếu cùng kích thước trả bản sao. `to_gray()` dùng `cv2.COLOR_RGB2GRAY`.

**Output:** RGB 128×128×3, RGB 224×224×3, grayscale 128×128. Quy ước OpenCV truyền (W,H) nhưng NumPy shape trả (H,W,C).

**Kết quả:** kiểm tra shape/dtype đạt; thử `(96,64)` nhận `(64,96,3)`. Hình 3 hàng × 4 cột gồm ảnh gốc, RGB 128, RGB 224 và gray 128.

| Nhãn mẫu | W × H gốc | Quan sát hình |
|---|---|---|
| Banh duc | 480×360 | Có viền đen sẵn trong ảnh gốc; resize vuông làm biến dạng tỷ lệ, không phải viền do letterbox mới tạo |
| Banh cuon | 1080×1350 | Đĩa món ăn trông rộng hơn sau resize vuông |
| Canh chua | 1080×1080 | Resize giữ tỷ lệ khung hình, nhưng giảm chi tiết |

Ảnh 128 thường giảm chi tiết rõ hơn ảnh 224 trên ba mẫu; grayscale mất sắc màu nhưng giữ biến thiên cường độ và nhiều đường biên. Các quan sát chỉ mang tính trực quan, không chứng minh accuracy của mô hình. Dùng ảnh 128 và 224 như baseline; letterbox chỉ thử nếu cần sau này.

**Minh chứng:** `resize_examples.png` trong pipeline_v1. Hình trong notebook đã được kiểm tra trực tiếp.

![Ảnh gốc và kết quả thay đổi kích thước trên ba mẫu Train](../../../images/v1/02-pipeline/task2_resize_preview.png)

*Ảnh gốc và kết quả thay đổi kích thước trên ba mẫu Train*


### 3.5. Bước 2.5 – Smoke test, đóng gói và lưu kết quả

**Mục tiêu:** phát hiện lỗi tích hợp trước khi trích đặc trưng và huấn luyện.

**Input:** 1 ảnh mỗi lớp Train (30), 3 Val và 3 Test; seed 42; hàm chung và mapping.

**Cài đặt:** đọc ảnh và kiểm tra shape ở hai kích thước, ảnh xám, dtype, miền pixel và hai chiều mapping; ghi lỗi cùng relative path nếu có. Ghi `pipeline_check.json`, `data_config.json`; kiểm tra hash module và JSON trước khi upload danh sách bốn artifact bằng `HfApi.upload_folder`. HF_TOKEN đọc qua Kaggle Secrets, không ghi token ra output/config.

**Output:** module Python, config JSON, check JSON và hình minh chứng như mục 2.3.

| Chỉ số | Kết quả |
|---|---:|
| Train kiểm thử | 30 |
| Validation kiểm thử | 3 |
| Test kiểm thử | 3 |
| Tổng mẫu | 36 |
| Đạt | 36 |
| Lỗi | 0 |
| Trạng thái | passed |

Console: `Smoke test: 36 / 36`, `Lỗi: 0`, `KIỂM THỬ TASK 2 THÀNH CÔNG`. Sau đó upload thành công theo commit đã ghi ở mục 2.3.

**Ý nghĩa:** kiểm thử kỹ thuật đạt trên 36 mẫu, không phải độ chính xác 100% của mô hình và không bảo đảm mọi ảnh sẽ luôn đọc được khi huấn luyện ở môi trường khác.

## 4. Kiến thức lý thuyết liên hệ bài giảng

### 4.1. Ảnh số và độ phân giải

Lecture 02 – Digital Image Fundamentals, slide 4–10, 15–16: sampling rời rạc hóa tọa độ không gian, quantization rời rạc hóa cường độ. Ảnh màu 8-bit/kênh có 256 mức mỗi kênh; mảng RGB có shape H×W×3. Resize thay đổi lưới mẫu không gian, không chủ động giảm số mức biểu diễn nếu vẫn dùng uint8. Nội suy cũng có thể làm tròn giá trị cường độ khi biểu diễn lại bằng số nguyên.

Một ảnh 128×128 có 16.384 pixel; ảnh 224×224 có 50.176 pixel (3,0625 lần). Với RGB uint8, dung lượng mảng thô lần lượt là 49.152 và 150.528 byte, chưa gồm overhead. Số pixel lớn hơn có thể giữ nhiều chi tiết khi lấy mẫu lại từ ảnh gốc nhưng không bảo đảm phân loại tốt hơn.

### 4.2. Nội suy

- Nearest neighbor: chọn giá trị điểm gần nhất; nhanh nhưng dễ tạo dạng khối.
- Bilinear: nội suy từ các điểm lân cận, theo hai trục. Với tọa độ phân số a,b trong một ô, giá trị nội suy là `(1-a)(1-b)I00 + a(1-b)I10 + (1-a)bI01 + abI11` (a,b thuộc [0,1]).
- INTER_AREA: dựa trên quan hệ diện tích pixel, thích hợp cho thu nhỏ, thường hạn chế aliasing so với lấy mẫu gần nhất.

Trong notebook, `INTER_LINEAR` được dùng cho phóng to hoặc trường hợp một chiều tăng, một chiều giảm; không có thí nghiệm so sánh tất cả cách nội suy. Phóng to không tự khôi phục chi tiết đã mất.

### 4.3. RGB, BGR và grayscale

Giới thiệu OpenCV, slide 6, 8–9, 13, 15, 20–21: đọc ảnh, kiểm tra None, chuyển màu, hiển thị trên Kaggle, thay đổi kích thước. RGB/BGR khác thứ tự kênh, không phải hai tập màu hoàn toàn khác. Chuyển RGB sang gray trong OpenCV dùng trọng số xấp xỉ `Y = 0,299R + 0,587G + 0,114B` và làm tròn khi cần. Công thức này là giải thích bổ sung cho hàm OpenCV, không phải kết quả đo từ notebook.

Nhánh HSV cần giữ thông tin màu; HOG/FFT có thể tính từ ảnh xám. Không chuyển cả dataset thành grayscale rồi dùng chung cho CNN hoặc histogram màu.

### 4.4. Tiền xử lý riêng từng nhánh

RGB uint8 là hợp đồng chung. Khi triển khai Task 4, dùng đúng `COLOR_RGB2HSV` và chỉ fit StandardScaler/PCA trên Train nếu sử dụng. Khi triển khai Task 5, MobileNetV2 Keras `preprocess_input` nhận RGB miền 0–255 rồi đưa về [-1,1]; không chia 255 trước. Augmentation chỉ dùng cho Train. Các thao tác này chưa được triển khai ở Task 2.

## 5. Quyết định thiết kế và giới hạn

| Quyết định | Lý do / giới hạn |
|---|---|
| Pin commit Task 1 và Task 2 | Tái sử dụng cùng artifact, không dựa vào `main` thay đổi |
| Không quét lại dataset / không tính lại SHA256 ảnh | Tiết kiệm I/O, dùng kết quả Task 1; tính toàn vẹn byte ảnh hiện tại không được xác nhận lại |
| Giữ RGB uint8 | Dùng được cho nhiều thuật toán; chuẩn hóa riêng theo nhánh |
| Resize trực tiếp | Đơn giản, có thể làm méo ảnh; chưa so sánh letterbox |
| Không lưu mọi ảnh resize | Tiết kiệm dung lượng, giữ ảnh gốc cho Task 3; chỉ cache khi benchmark cho thấy cần |
| Smoke test 36 mẫu | Phát hiện lỗi kỹ thuật cơ bản; không đại diện hiệu năng mô hình |
| Không xác minh lại pHash | Tồn tại nguy cơ gần trùng/ảnh cùng nguồn; 333 ứng viên là trên bộ gốc sau loại các cặp SHA256 đã biết, không khẳng định tất cả vẫn có trong manifest |
| Hình minh chứng đã được upload | Cần bảo đảm quyền phân phối hình mẫu theo giấy phép dataset; nếu chưa rõ nên hạn chế công khai hình hoặc dùng repo riêng phù hợp. Không có bằng chứng về giấy phép trong notebook |

Các đề xuất không làm phát sinh yêu cầu chạy lại Task 2. Nếu về sau có lỗi đọc ảnh, báo path và xử lý nhất quán cho cả hai nhánh, không âm thầm bỏ mẫu riêng từng mô hình.

## 6. Đối chiếu phiếu điểm

Theo kế hoạch Task 2 đã đối chiếu với phiếu điểm, các minh chứng hỗ trợ 1.1 (đặc điểm đầu vào và pipeline), 1.2 (tiền xử lý, hình trước/sau), 2.1 (dữ liệu, split), 3.2 (quá trình xây dựng) và 3.3 (hình/bảng). Task 2 mới là nền tảng; chưa thay thế phần tăng cường ảnh, thực nghiệm đối chứng hoặc mô hình nhận dạng. Không tự quy đổi thành điểm thực tế của giảng viên.

## 7. Kiến thức vấn đáp cần nắm

1. **Task 2 giải quyết vấn đề gì?** Chuẩn bị pipeline đọc ảnh thống nhất, tái sử dụng manifest và mapping đã chốt để các nhánh chạy trên cùng dữ liệu.
2. **Vì sao cần manifest?** Nếu tự quét thư mục, 104 ảnh đã loại có thể được đưa trở lại. Manifest giữ danh sách ảnh, split và nhãn một cách tái lập.
3. **Cache key, revision và SHA256 manifest khác nhau thế nào?** Cache key tổ chức bộ kết quả; revision xác định một commit; SHA256 kiểm tra nội dung file manifest có khớp summary. Hash CSV không phải kiểm tra lại hash từng ảnh.
4. **relative_path có vai trò gì?** Xây đường dẫn từ root hiện tại, không phụ thuộc mount tuyệt đối cũ; đối chiếu được split và nhãn trong cấu trúc thư mục.
5. **Class ID có cần tạo lại không?** Không. Phải dùng mapping 0–29 của Task 1; cả huấn luyện, đánh giá và demo cần cùng mapping.
6. **Train, Val, Test dùng làm gì?** Train học tham số; Val chọn cấu hình/checkpoint; Test chỉ đánh giá sau khi chốt. Kiểm tra kỹ thuật không dùng độ chính xác Test để chọn mô hình.
7. **RGB và BGR khác nhau ra sao?** Cùng ba kênh màu, khác thứ tự. OpenCV đọc BGR; đổi RGB một lần để phù hợp pipeline. Ví dụ `[10,20,200]` BGR thành `[200,20,10]` RGB.
8. **uint8 biểu diễn gì?** Số nguyên không dấu 8-bit, 256 giá trị 0–255. Ảnh RGB có ba giá trị cho mỗi pixel.
9. **Shape (360,480,3) nghĩa là gì?** 360 hàng, 480 cột, ba kênh màu; kích thước ảnh theo W×H là 480×360.
10. **Sampling và quantization khác gì?** Sampling thay đổi vị trí/số lượng mẫu không gian; quantization ánh xạ cường độ vào các mức rời rạc. Resize chủ yếu là lấy mẫu lại không gian.
11. **INTER_AREA và INTER_LINEAR khác gì?** Area phù hợp thu nhỏ vì dựa vào diện tích tương ứng; linear nội suy tuyến tính hai chiều. Notebook dùng linear khi tăng hoặc hỗn hợp.
12. **Tại sao resize có thể méo ảnh?** Khi tỷ lệ W/H gốc khác tỷ lệ đích, hai chiều bị thay đổi theo hệ số khác nhau. Ví dụ Banh cuon 1080×1350 bị kéo về vuông.
13. **Ảnh 224 có bao nhiêu pixel so với 128?** 50.176 so với 16.384, khoảng 3,06 lần. Có thể giữ chi tiết hơn nhưng chi phí tính toán cao hơn tùy thuật toán.
14. **Vì sao chọn 128 cho HOG và 224 cho CNN?** Giới hạn chiều vector HOG và dùng cấu hình MobileNetV2 đã chọn; không khẳng định tối ưu trước khi đo.
15. **Grayscale có mất thông tin không?** Có, loại thông tin sắc màu khi gộp ba kênh thành một. Vẫn giữ nhiều cấu trúc cường độ, thích hợp cho gradient và phổ tần số.
16. **Tại sao không chuẩn hóa pixel ở read_rgb()?** Các nhánh có yêu cầu khác nhau. CNN dùng preprocessing riêng; descriptor có thể cần ảnh uint8, rồi chuẩn hóa vector bằng scaler.
17. **Smoke test 36/36 có nghĩa là accuracy 100% không?** Không. Đây chỉ là 36 mẫu vượt kiểm tra kỹ thuật đọc ảnh, shape, dtype, pixel và mapping; chưa có dự đoán mô hình.
18. **Vì sao không nạp toàn bộ ảnh vào RAM?** Đọc theo nhu cầu hoặc batch giúp tiết kiệm bộ nhớ và giữ khả năng thử nghiệm trên ảnh gốc.
19. **Task 2 đã loại bỏ hết data leakage chưa?** Không. Task 1 xử lý exact duplicate theo SHA256; gần trùng hoặc ảnh cùng nguồn chưa được xác minh hết. Task 2 chỉ kiểm tra và sử dụng manifest đó.
20. **Nếu ảnh không đọc được trong Task 4/5 thì sao?** Báo lỗi kèm path, xác minh nguyên nhân và quyết định nhất quán cho hai nhánh; không tự bỏ ảnh ở một nhánh làm thay đổi tập đánh giá.

## 8. Bàn giao Task 3 – Tiền xử lý và tăng cường ảnh

Task 3 sử dụng module `data_pipeline.py` tại revision Task 2 `7c2d70946feafc7cc26106607eaa8ef14a225e13`, cùng manifest/mapping Task 1 cố định. Tải module và config, kiểm tra hash module theo config trước khi import. Không tạo lại split.

Đề xuất phạm vi gọn (một notebook, dùng vài ảnh Train đại diện, không huấn luyện):

| Nhóm | Kỹ thuật | Minh chứng / liên hệ |
|---|---|---|
| Biểu diễn màu và cường độ | RGB, gray, HSV, histogram, Gamma, Histogram Equalization/CLAHE | Lecture 03: biến đổi cường độ và histogram; ảnh/histogram trước-sau |
| Lọc không gian | Mean, Gaussian, Median; Sobel và Canny | Lecture 03 và OpenCV; so sánh làm mờ, biên, ảnh trung gian |
| Miền tần số | FFT, magnitude log, phase, FFT shift, Gaussian LPF/HPF, IFFT | Lecture 04; phổ và ảnh tái tạo, giải thích padding/wrap-around |
| Tổng kết | Bảng tham số, nhận xét, quyết định pipeline | Không mặc định mọi phép tăng cường có lợi; đánh giá bằng Val sau khi có mô hình |

Task 3 chỉ khảo sát kỹ thuật trên Train, không chọn phương pháp bằng Test, không chạy mọi phép lọc trên 25.032 ảnh. Các cấu hình bổ sung sẽ chỉ đánh giá trên mô hình khi có baseline. Các descriptor cố định và huấn luyện SVM/kNN thuộc Task 4; MobileNetV2 thuộc Task 5.

## 9. Checklist hoàn thành Task 2

- [x] Nạp đúng revision và hash manifest.
- [x] Đủ 25.032 đường dẫn, 30 lớp mỗi split, mapping nhất quán.
- [x] Hàm RGB, resize và grayscale vượt smoke test 36/36.
- [x] Có hình minh chứng, code module, config và file kiểm thử.
- [x] Upload Hugging Face thành công theo output notebook.
- [x] Kiểm duyệt notebook, cập nhật báo cáo, bàn giao Task 3.

**Kết luận:** Task 2 hoàn thành theo phạm vi đã thống nhất. Giữ nguyên pipeline baseline, không mở rộng hoặc chạy lại khi chưa phát hiện lỗi ảnh hưởng tới task sau. Kết luận dựa trên code và output lưu trong notebook, không phải tái chạy độc lập trên toàn dataset.

---

[← Task 1](task1_dataset.md) · [Task 3 →](task3_preprocessing.md) · [Mục lục báo cáo](../../bao_cao.md)
