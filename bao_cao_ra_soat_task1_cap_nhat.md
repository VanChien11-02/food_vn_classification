# BÁO CÁO RÀ SOÁT TASK 1 – NHẬN DẠNG MÓN ĂN VIỆT NAM

**Phiên bản:** 05/12/2026 – cập nhật sau Bước 10, đối chiếu notebook `xu-ly-anh.ipynb`, CSV SHA256 gốc và ba CSV kết quả Bước 10  
**Phạm vi:** kiểm tra cấu trúc dữ liệu, thống kê, khả năng đọc ảnh, xem ảnh mẫu, trùng tuyệt đối SHA256 và kiểm tra gần trùng pHash.

## 1. Tóm tắt tiến độ

| Hạng mục | Trạng thái | Căn cứ |
|---|---|---|
| Khởi tạo môi trường và thư viện | ☑ Hoàn thành | Notebook chạy đến các bước kiểm tra dữ liệu |
| Khám phá cấu trúc dataset | ☑ Hoàn thành | Xác định được `Train`, `Validate`, `Test` |
| Thống kê số lớp và số ảnh | ☑ Hoàn thành | 30 lớp, 25.136 ảnh |
| Biểu đồ phân bố dữ liệu | ☑ Hoàn thành | Notebook đã tạo biểu đồ; dùng tổng theo `class_name` để có 30 lớp, không vẽ 90 thư mục như 90 lớp |
| Kiểm tra ảnh đọc được, kích thước, định dạng, mode | ◐ Cần bổ sung OpenCV | 25.136 ảnh qua Pillow verify(); pHash ghi nhận đủ 25.136 ảnh; chưa kiểm tra OpenCV toàn bộ |
| Hiển thị ảnh mẫu | ☑ Đã chạy; ☑ đã xem một phần | Notebook gọi 10 lớp; ảnh đầu ra được cung cấp để xem trực tiếp gồm Banh beo, Banh mi, Bun bo Hue |
| Tìm ảnh trùng tuyệt đối SHA256 | ☑ Đã chạy | 63 nhóm trùng, 129 tệp thuộc nhóm trùng |
| Phân tích nhóm SHA256 (Bước 10) | ☑ Hoàn thành | Ba CSV và biểu đồ khớp: 63 nhóm, 129 tệp; chưa có quyết định giữ/loại từng nhóm |
| Tìm ảnh gần trùng pHash | ◐ Mới kiểm tra một mẫu | Đã tính pHash cho 25.136 ảnh, nhưng chỉ so sánh 1.500 ảnh lấy mẫu |
| Kiểm tra toàn bộ ảnh gần trùng và xác minh thủ công | ☐ Chưa hoàn thành | Cần so sánh trên toàn bộ dữ liệu hoặc dùng phương pháp tìm kiếm hiệu quả hơn, sau đó xem từng cặp |
| Chốt manifest dữ liệu sạch để huấn luyện | ☐ Chưa hoàn thành | Chưa xử lý các nhóm trùng/nhãn xung đột |

**Kết luận tiến độ:** Phần khám phá và thống kê dữ liệu cơ bản đã hoàn thành. Tuy nhiên, Task 1 chưa nên đánh dấu hoàn tất toàn bộ vì kết quả SHA256 đã phát hiện nhiều ảnh trùng tuyệt đối, bao gồm ảnh được gán nhãn khác nhau và xuất hiện ở nhiều tập. Cần xử lý các trường hợp này trước khi huấn luyện và đánh giá mô hình.

## 2. Cấu trúc và quy mô dataset

Dataset có ba thư mục:

- `Images/Train`
- `Images/Validate`
- `Images/Test`

Trong notebook, `Validate` được chuẩn hóa tên split thành `val`. Dataset có 30 lớp món ăn; mỗi split có đủ 30 lớp, tương ứng 90 thư mục lớp (30 lớp × 3 tập).

| Tập | Số ảnh | Tỷ lệ |
|---|---:|---:|
| Train | 17.581 | 69,94% |
| Validate (`val`) | 2.515 | 10,01% |
| Test | 5.040 | 20,05% |
| **Tổng** | **25.136** | **100%** |

Tỷ lệ thực tế xấp xỉ **70/10/20**, không phải 70/15/15. Giữ nguyên cách chia hiện tại trong giai đoạn rà soát; không tự ý gộp hoặc chia lại trước khi xử lý nguy cơ trùng dữ liệu.

## 3. Kết quả kiểm tra chất lượng tệp ảnh

### 3.1. Khả năng đọc ảnh và chế độ màu

- Tổng số ảnh đã kiểm tra: **25.136**.
- Ảnh vượt qua Pillow `verify()`: **25.136**. Bước 9 đã tính pHash trên 25.136 ảnh bằng `convert("RGB")`, cung cấp thêm bằng chứng giải mã bằng Pillow; chưa xác nhận OpenCV.
- Ảnh lỗi theo phép kiểm tra hiện tại: **0**.
- Chế độ màu: **RGB – 25.136 ảnh**.

Điều này xác nhận các tệp qua `verify()` và có mode RGB; `verify()` tự nó không đảm bảo giải mã pixel đầy đủ; không đồng nghĩa mọi ảnh đều đúng nhãn, đúng nội dung hoặc không trùng lặp.

### 3.2. Định dạng ảnh

| Định dạng | Số lượng |
|---|---:|
| JPEG | 25.007 |
| PNG | 120 |
| MPO | 7 |
| BMP | 2 |
| **Tổng** | **25.136** |

### 3.3. Kích thước và tỷ lệ khung hình

| Thuộc tính | Trung bình | Nhỏ nhất | Trung vị | Lớn nhất |
|---|---:|---:|---:|---:|
| Chiều rộng (px) | 902,09 | 100 | 1.000 | 7.360 |
| Chiều cao (px) | 780,86 | 83 | 720 | 5.616 |
| Tỷ lệ rộng/cao | 1,259 | 0,4 | 1,333 | 4,0 |
| Dung lượng (KB) | 175,03 | 3,52 | 123,73 | 9.515,88 |

Notebook đánh dấu:
- **198 ảnh** có chiều rộng hoặc chiều cao lớn hơn 3.000 px.
- **280 ảnh** có tỷ lệ khung hình nhỏ hơn 0,5 hoặc lớn hơn 2,0.

Đây là các ảnh cần chú ý khi thiết kế bước resize/crop; không nên tự động xóa chỉ vì kích thước hoặc tỷ lệ khác biệt.

## 4. Rà soát ảnh mẫu (Bước 7)

Notebook đã chạy hàm `show_samples` cho 10 lớp: Banh beo, Banh bot loc, Banh mi, Banh xeo, Bun bo Hue, Bun rieu, Com tam, Goi cuon, Pho và Xoi xeo.

Trong các ảnh đầu ra được cung cấp để kiểm tra trực tiếp, có thể ghi nhận:

- **Banh beo:** có ảnh chụp một phần đĩa/khay và ảnh nhiều chén bánh trong cùng khung hình; góc chụp, nền và cách trình bày thay đổi.
- **Banh mi:** hình ảnh tập trung vào bánh mì, nhưng cách cắt khung và bối cảnh chụp khác nhau; có ảnh một ổ, có ảnh nhiều phần/ổ bánh.
- **Bun bo Hue:** có ảnh chụp cận tô bún và ảnh chụp rộng có thêm rau hoặc món ăn khác trong khung hình.

Các nhận xét trên chỉ áp dụng cho ảnh mẫu đã được cung cấp để xem, không đại diện cho toàn bộ 30 lớp. Chưa đủ căn cứ kết luận toàn bộ dataset không có ảnh sai nhãn, ảnh mờ, watermark hoặc ảnh không đúng món. Cần tiếp tục xem các cặp trùng và các ảnh bất thường trước khi chốt dữ liệu.

## 5. Kết quả trùng tuyệt đối SHA256 (Bước 8)

Notebook đã tính SHA256 cho toàn bộ **25.136 ảnh** và file `exact_duplicates.csv` được cung cấp có **129 dòng** thuộc các nhóm trùng.

| Chỉ số | Kết quả |
|---|---:|
| Nhóm hash trùng (cùng nội dung byte) | **63 nhóm** |
| Tổng số tệp nằm trong các nhóm trùng | **129 tệp** |
| Nhóm có ảnh xuất hiện ở nhiều split | **40 nhóm** |
| Nhóm có cùng ảnh nhưng khác nhãn lớp | **38 nhóm** |
| Nhóm vừa khác split vừa khác nhãn lớp | **26 nhóm** |
| Số bản ghi trùng vượt quá một bản mỗi nhóm | **66 bản ghi** (129 − 63) |

Các con số trên được tính từ `exact_duplicates.csv`, gom theo SHA256. Một nhóm có thể chứa 2 hoặc 3 tệp.

### 5.1. Ý nghĩa và rủi ro

1. **Trùng giữa Train và Test/Validate:** ảnh giống hệt nhau xuất hiện ở nhiều tập có thể khiến kết quả đánh giá bị lạc quan do mô hình đã nhìn thấy ảnh đó khi huấn luyện.
2. **Trùng nhưng khác nhãn:** cùng một nội dung ảnh được gán vào nhiều lớp khác nhau. Đây là xung đột nhãn cần xem xét; không thể coi là dữ liệu đúng chỉ vì tệp mở được.
3. **Trùng khác lớp và khác split:** đặc biệt cần ưu tiên rà soát, vì vừa có nguy cơ rò rỉ dữ liệu vừa có nguy cơ nhãn sai.

### 5.2. Hành động đề xuất

- Không xóa hàng loạt 129 tệp ngay lập tức.
- Tạo bảng tổng hợp theo từng SHA256, liệt kê đầy đủ đường dẫn, split và class.
- Ưu tiên xem trước **26 nhóm vừa khác split vừa khác nhãn**; tiếp theo xem các nhóm khác nhãn còn lại.
- Với mỗi nhóm, xác định nhãn đúng dựa trên nội dung ảnh. Nếu không thể xác định chắc chắn, đánh dấu cần loại khỏi tập huấn luyện/đánh giá hoặc đưa vào danh sách chờ xác minh.
- Với ảnh trùng cùng nhãn nhưng khác split, chỉ giữ một bản trong một split. Nên ưu tiên giữ bản ở Train và loại bản lặp khỏi Validate/Test, nhưng chỉ thực hiện sau khi xác nhận đúng ảnh và ghi lại quyết định.
- Lưu quyết định vào một file CSV riêng, không sửa trực tiếp dữ liệu gốc trong `/kaggle/input`.

**Lưu ý:** Các nhóm SHA256 khác nhãn là bằng chứng chắc chắn rằng cùng một tệp byte đang được gán nhãn khác nhau; tuy nhiên, cần xem ảnh để xác định nhãn nào đúng. Báo cáo này chưa tự ý chọn nhãn thay cho người học.

## 6. Kết quả ảnh gần trùng pHash (Bước 9)

- Đã tính pHash thành công cho **25.136/25.136 ảnh**.
- Notebook lấy mẫu ngẫu nhiên **1.500 ảnh** (`random_state=42`) để so sánh từng cặp.
- Ngưỡng Hamming distance đang dùng: **≤ 6**.
- Kết quả trên mẫu: **1 cặp ứng viên**, khoảng cách Hamming bằng 6; cả hai thuộc split Test, lớp Hu tieu.

**Đánh giá:** Phần tính pHash cho toàn bộ ảnh đã chạy thành công, nhưng bước tìm cặp gần trùng mới thực hiện trên mẫu 1.500 ảnh (không phải toàn bộ 25.136 ảnh). Vì vậy, không thể kết luận dataset chỉ có một cặp ảnh gần trùng. Cần chạy so sánh toàn bộ hoặc dùng phương pháp tìm kiếm lân cận phù hợp, rồi kiểm tra trực quan các cặp ứng viên. pHash chỉ tạo ứng viên; khoảng cách nhỏ không tự động chứng minh hai ảnh là cùng một ảnh hoặc cùng nhãn.

## 7. Danh sách việc cần làm tiếp theo

### Ưu tiên 1 – xử lý trùng tuyệt đối

- [x] Tạo bảng tổng hợp 63 nhóm SHA256; đường dẫn thành viên lưu riêng trong `exact_duplicate_members.csv`.
- [x] Xác định 26 nhóm vừa khác split vừa khác nhãn (`priority=1`); có thể lọc trực tiếp từ CSV.
- [ ] Xem ảnh từng nhóm và xác minh nhãn đúng.
- [ ] Lập quyết định giữ/xóa/đổi nhãn cho từng tệp; lưu thành CSV có lý do.
- [ ] Tạo manifest sạch mới; giữ nguyên dataset gốc.

### Ưu tiên 2 – hoàn tất rà soát pHash

- [ ] So sánh pHash trên toàn bộ dữ liệu (hoặc phương pháp tìm kiếm lân cận tương đương), không chỉ mẫu 1.500 ảnh.
- [ ] Xuất danh sách ứng viên có `path_1`, `path_2`, `split_1`, `split_2`, `class_1`, `class_2`, `hamming_distance`.
- [ ] Xem thủ công các cặp ứng viên và ghi kết luận.

### Ưu tiên 3 – chốt dữ liệu cho mô hình

- [ ] Kiểm tra lại số lượng ảnh theo lớp và split sau xử lý.
- [ ] Kiểm tra không còn ảnh SHA256 trùng giữa Train/Validate/Test trong manifest dùng huấn luyện.
- [ ] Kiểm tra các ảnh có nhãn xung đột đã được giải quyết hoặc loại khỏi manifest.
- [ ] Chỉ dùng Train để fit mô hình và các bước tiền xử lý có học tham số; dùng Validate để chọn mô hình/tham số; chỉ dùng Test cho đánh giá cuối cùng.
- [ ] Chỉ áp dụng augmentation cho Train.

## 8. Kết luận

Đã hoàn thành phần thống kê cấu trúc và chất lượng đọc ảnh cơ bản của dataset: **25.136 ảnh, 30 lớp, chia 70/10/20, tất cả ảnh qua Pillow verify() và đều ở mode RGB**. Đã chạy xem ảnh mẫu và kiểm tra SHA256 trên toàn bộ dữ liệu. Kết quả quan trọng nhất là phát hiện **63 nhóm ảnh trùng tuyệt đối**, trong đó có **38 nhóm khác nhãn** và **40 nhóm xuất hiện ở nhiều tập**. Đây là vấn đề cần xử lý trước khi huấn luyện để tránh nhãn nhiễu và rò rỉ dữ liệu.

Do pHash mới được đối chiếu trên 1.500 ảnh lấy mẫu và các nhóm SHA256 chưa được xác minh/giải quyết bằng quyết định dữ liệu, trạng thái phù hợp hiện tại là: **hoàn thành rà soát cơ bản; Task 1 còn phần xử lý trùng lặp và chốt manifest**.


## 9. Kết quả Bước 10 – Phân tích nhóm SHA256 (đã kiểm chứng)

Nguồn: `exact_duplicate_groups.csv`, `exact_duplicate_members.csv`, `exact_duplicate_summary.csv`, `exact_duplicate_distribution.png`, đối chiếu với `exact_duplicates.csv` gốc. Tổng hợp lại từ members và kiểm tra số tệp, số lớp, số split từng hash khớp groups; 129 đường dẫn duy nhất, tập đường dẫn khớp CSV gốc.

| Ưu tiên rà soát | Nhóm | Tệp |
|---|---:|---:|
| 1 – khác split, khác nhãn | 26 | 55 |
| 2 – cùng split, khác nhãn | 12 | 24 |
| 3 – khác split, cùng nhãn | 14 | 28 |
| 4 – cùng split, cùng nhãn | 11 | 22 |
| Tổng | 63 | 129 |

60 nhóm có 2 tệp; 3 nhóm có 3 tệp. 38 nhóm xung đột nhãn (79 tệp), 25 nhóm cùng nhãn (50 tệp). 40 nhóm khác split, trong đó 26 nhóm cũng khác nhãn. 129 tệp liên quan gồm Train 76, Validation 17, Test 36. Đây chưa phải số tệp bị loại. Biểu đồ có số liệu khớp. Không có thao tác sửa/xóa ảnh gốc. Chưa xem ảnh của các nhóm để xác minh nhãn.

## 10. Quy tắc làm sạch đã thống nhất trước Bước 11

Giữ nguyên split gốc; chỉ thay đổi danh sách sử dụng trong manifest. Quy tắc ưu tiên giữ Train, sau đó Test, rồi Validation; chỉ xét giữa các bản đủ điều kiện đúng nhãn. Không dùng kết quả dự đoán mô hình để quyết định giữ/loại Test.

| Rule | Điều kiện | Xử lý |
|---|---|---|
| R4 | Xung đột nhãn, xác định chắc nhãn đúng | Loại các bản sai nhãn khỏi tập ứng viên; tiếp tục R1–R3 trên các bản đúng nhãn |
| R5 | Xung đột nhãn, không chắc chắn | Loại toàn bộ nhóm khỏi manifest |
| R1 | Cùng nhãn trong cùng split | Giữ một bản theo thứ tự đường dẫn ổn định |
| R2 | Cùng nhãn khác split, có Train | Giữ một bản Train, loại các bản còn lại |
| R3 | Cùng nhãn khác split, chỉ có Test và Validation | Giữ một bản Test, loại các bản còn lại |

**Thứ tự:** R4 hoặc R5 trước, sau đó R1–R3. Nếu nhiều bản đúng nhãn cùng split, sắp xếp đường dẫn để chọn một bản nhất quán. Không suy đoán nhãn mới khi không có bản phù hợp. Nếu ảnh không giải mã được, cần xử lý lỗi trước khi chốt bản giữ.

**Confidence:** `high` khi có căn cứ thị giác rõ hoặc hai người đánh giá độc lập đồng thuận với căn cứ hợp lý; `low` khi mơ hồ, có nhiều món, bất đồng hoặc không xác định được nhãn phù hợp. Với nhóm xung đột, `low` áp R5. `not_required` cho exact duplicate cùng nhãn không có xung đột; không có nghĩa nhãn được xác minh đúng tuyệt đối. Các dấu hiệu đơn lẻ (giò heo, lá gói) không đủ khẳng định loại món. Ghi lý do và người rà soát nếu có.

**pHash:** Hamming ≤ 6 chỉ tạo ứng viên, không tự động loại. Cùng ảnh gốc đã resize/nén/crop nhẹ sau xác minh: xử lý theo thứ tự quy tắc SHA256. Hai ảnh khác nhau chỉ giống bố cục: giữ. Hai ảnh chụp riêng biệt gần giống, cùng Train/cùng nhãn: có thể giữ. Điểm phân biệt này là đề xuất bổ sung để tránh mâu thuẫn giữa giữ ảnh gần trùng Train và loại bản sao đã chỉnh sửa. Khác nhãn luôn xem thủ công. Nếu các ảnh thực sự liên quan ở nhiều split, xử lý theo nhóm để tránh leakage; không suy ra tất cả ảnh trong một thành phần liên thông là cùng ảnh chỉ vì pHash gần nhau. Trạng thái chưa rõ: pending, cần giải quyết hoặc loại nhóm nghi vấn khỏi manifest trước khi chốt nếu không thể loại trừ rò rỉ. Không đánh dấu một cặp là trùng chỉ dựa vào hash.

**Nhật ký:** mỗi tệp một dòng với `group_id`, `sha256` (nếu có), `path`, `split`, `original_class`, `action` (keep/drop/pending), `rule_id`, `confidence`, `reason`, `reviewer`. Với pHash lưu thêm `pair_id`, hai đường dẫn, Hamming, kết luận quan hệ và lý do; tổng hợp nhóm đã xác minh trước khi quyết định cuối cùng. Mỗi tệp loại có một lý do chính để không đếm trùng giữa rule. Báo cáo số ảnh loại theo rule và split/lớp; lưu bảng trước/sau. Không ghi đè dữ liệu gốc.

**Hạn chế đánh giá:** loại ảnh Test mơ hồ có thể làm tập đánh giá dễ hơn; loại ảnh rò rỉ có thể làm kết quả giảm. 36/5.040 (0,71%) tệp Test nằm trong nhóm SHA256 trùng, không phải số ảnh bị loại. Chưa biết ảnh hưởng thực tế, đặc biệt trước khi rà soát pHash. Dùng cùng clean Test cho mọi mô hình, ghi rõ khác biệt với split gốc; không so sánh trực tiếp như cùng tập Test nếu số mẫu thay đổi. Không điều chỉnh quy tắc dựa trên điểm Test.

## 11. Bổ sung Bước 6, 7, 9 – chưa có output thực tế

Code kèm theo: `task1_bo_sung_buoc_6_7_9.ipynb`. Copy cell vào cuối notebook đang chạy để tận dụng RAM; hoặc chạy riêng khi đã gắn dataset/cache. Chỉ dùng CPU. Các cell đã kiểm tra cú pháp và thuật toán so sánh block đã đối chiếu với brute force trên 35 hash giả lập (595 cặp); chưa chạy trên dataset Kaggle thực tế.

| Bước | Việc bổ sung | Đầu ra | Trạng thái |
|---|---|---|---|
| Khởi tạo/cache | Lưu metadata, pHash, SHA256 đầy đủ nếu còn biến trong RAM | `dataset_metadata.csv`, `phash_records.csv`, `sha256_records.csv` (nếu có) | Chờ chạy |
| 6.2 | OpenCV imread trên toàn bộ ảnh; không lặp Pillow verify | `opencv_decode_check.csv`, `opencv_decode_errors.csv` | Chờ chạy |
| 7.1 | Lấy 5 ảnh Train/lớp với seed 42, 30 lớp; xem và ghi nhận xét | `train_sample_paths.csv`, `train_samples_01.png` đến `06.png`, `train_sample_review.csv` | Chờ chạy |
| 9.1 | Dùng lại hash hoặc chỉ tính phần thiếu; kiểm tra 64 bit và đủ 25.136 ảnh | `phash_records.csv`, `phash_errors.csv` | Chờ chạy |
| 9.2 / Bước 12 | Tìm hết ứng viên Hamming ≤ 6 bằng XOR + popcount theo block 512; cặp i < j | `near_duplicate_candidates.csv` | Chờ chạy |
| 11 | Xem 38 nhóm SHA256 xung đột nhãn và áp quy tắc cho 63 nhóm | Quyết định làm sạch từng tệp | Chưa thực hiện |
| 13 | Xem cặp/nhóm gần trùng, xử lý nguy cơ leakage và nhãn | Bảng xác minh pHash | Chưa thực hiện |
| 15–17 | Chốt manifest, kiểm tra lại, cập nhật báo cáo | `clean_manifest.csv`, thống kê trước/sau | Chưa thực hiện |

Số cặp pHash toàn bộ: 25.136 × 25.135 / 2 = 315.896.680. Không tạo ma trận khoảng cách toàn bộ trong RAM. Bước 9.2 là thực hiện sớm phần tính toán Bước 12 đã dự kiến, không cần làm lại Bước 12 sau này nếu kết quả được lưu và phiên bản dữ liệu không đổi. Bước 14 kiểm tra giải mã tương ứng phần 6.2; không chạy lại trùng lặp khi đã xác minh. Các bước 6.2, 7.1, 9.1–9.2 có thể thực hiện trước Bước 11 vì chưa thay đổi dataset.

pHash của ImageHash sử dụng DCT, không phải FFT descriptor của mô hình; cả hai liên hệ biểu diễn miền tần số nhưng mục tiêu khác nhau. Bước 7.1 phục vụ minh chứng đặc điểm ảnh đầu vào, không xác nhận mọi ảnh đúng nhãn. Bước 6.2 liên hệ bài giảng OpenCV (slide 8–9). Slide 4 Lecture 04 về FFT/miền tần số và slide 8–10 Lecture 02 về độ phân giải có thể dùng làm cơ sở lý thuyết khi phân tích sau này.

**Quản lý thời gian:** lưu cache ngay khi còn biến RAM; không chạy lại SHA256 hoặc verify chỉ để làm bước bổ sung. Nếu session mất và không có cache pHash, phải tính lại pHash; file exact_duplicates.csv chỉ chứa 129 ảnh, không thay thế hash đầy đủ. Lưu kết quả ra ngoài phiên Kaggle trước khi restart; cache chỉ dùng với cùng phiên bản dataset, đường dẫn và cấu hình thuật toán. Không có kết quả mới nào được tự điền trước khi người học chạy.
