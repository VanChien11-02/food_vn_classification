# TASK 2 – CHUẨN BỊ PIPELINE DỮ LIỆU DÙNG CHUNG

**Trạng thái:** Kế hoạch, chưa triển khai.  
**Phạm vi điều chỉnh:** Task 1 đã làm sạch SHA256 tối thiểu và giữ split. Task 2 chỉ chuẩn bị đầu vào tái sử dụng; không rà soát lại dataset.  
**Môi trường:** Kaggle CPU, Internet và HF_TOKEN như Task 1.  
**Nguồn:** plan gốc mục 2–3.1, báo cáo Task 1 v6, Lecture 02 và Giới thiệu OpenCV.  
**Ngân sách đề xuất:** Một notebook, 5 bước, một phiên làm việc; chỉ mở rộng nếu có lỗi cản trở pipeline.

## 1. Input chính thức

- Repo: `vchiendev/food_vn_classification` (model).
- Cache key: `dd1a08753f303050e45f`.
- Revision cố định: `221599cf222c9d2469d238e9fb0b39e017162604`.
- Remote directory: `task1_outputs/dd1a08753f303050e45f/cleaning_v1/`.
- Ba file: `manifest_sha256_filtered.csv`, `class_mapping.json`, `cleaning_summary.json`.
- Root Kaggle từ notebook trước: `/kaggle/input/datasets/quandang/vietnamese-foods`.
- 25.032 ảnh, 30 lớp; train 17.527, val 2.499, test 5.006. Số liệu theo console Kaggle do người học cung cấp; chưa xác minh độc lập repo.
- pHash: 333 cặp ứng viên ngoài exact trong dataset gốc chưa xác minh. Không suy ra tất cả còn tồn tại trong manifest mới.

## 2. Các bước triển khai

| Bước | Tại sao | Input | Xử lý | Output / điều kiện đạt |
|---|---|---|---|---|
| 2.1 Nạp dữ liệu | Cố định phiên bản, dùng chung tập đánh giá | 3 file từ HF | Tải cùng revision; đối chiếu SHA256 file manifest với summary; kiểm tra số hàng, ID, mapping và 30 lớp/split | `df_manifest`, `class_to_id`, `id_to_class`; đúng số liệu Task 1 |
| 2.2 Chuẩn bị split và path | Chạy được khi vị trí mount thay đổi | Manifest, root Kaggle | Dựng đường dẫn bằng `relative_path`; kiểm tra tồn tại, không quét lại folder để tạo tập; giữ nguyên class_id và split | `df_train`, `df_val`, `df_test`; không path trùng/thiếu; không fit hay chọn tham số bằng test |
| 2.3 Hàm đọc ảnh | Tránh sai kênh màu và lỗi đọc | Đường dẫn ảnh | `cv2.imread(..., cv2.IMREAD_COLOR)` → BGR sang RGB; kiểm tra None, shape, dtype; trả RGB uint8 | `read_rgb(path)`; lỗi phải báo kèm path, không âm thầm bỏ mẫu |
| 2.4 Resize cơ bản | Chuẩn hóa đầu vào, liên hệ sampling và nội suy | RGB uint8 | Resize trực tiếp 128×128 (HOG), 224×224 (CNN), INTER_AREA khi thu nhỏ hai chiều, INTER_LINEAR khi phóng to hoặc resize hỗn hợp; gray khi descriptor yêu cầu | `resize_rgb`, `to_gray`; ảnh đúng shape; lưu một hình minh họa từ Train; kích thước HSV/FFT chốt ở Task 4 |
| 2.5 Smoke test và lưu | Chứng minh pipeline dùng được, tái lập giữa notebook | 30 ảnh Train (1/lớp, seed 42), vài ảnh Val/Test | Kiểm tra shape, dtype, kênh màu, giá trị pixel, label mapping; chỉ kiểm tra kỹ thuật trên Test, không chọn phương pháp từ Test; lưu code/config/summary và hình minh chứng | `data_pipeline.py`, `data_config.json`, `pipeline_check.json`, `resize_examples.png`; tất cả kiểm tra đạt; upload đúng các file |

## 3. Quy ước pipeline

- Hàm đọc chung cho cả hai nhánh trả RGB uint8, shape (H,W,3), giá trị 0–255. `cv2.cvtColor` sau đó sử dụng đúng `COLOR_RGB2GRAY` hoặc `COLOR_RGB2HSV`.
- Resize trực tiếp hình vuông là baseline đã chọn vì đơn giản; có thể méo hình. Letterbox là thử nghiệm tùy chọn sau khi có baseline, không chọn dựa trên Test.
- 128×128 cho HOG, 224×224 cho MobileNetV2. Không ép HSV và FFT dùng chung kích thước HOG nếu chưa định nghĩa descriptor.
- Chuẩn hóa MobileNetV2 ở Task 5 bằng `preprocess_input` đúng miền đầu vào; không chia 255 trước rồi lại gọi hàm này. `StandardScaler` vector đặc trưng chỉ fit Train ở Task 4.
- Không augmentation, không trích đặc trưng hoặc huấn luyện ở Task 2. Augmentation chỉ Train; Task 3 khảo sát tăng cường ảnh trên mẫu Train.
- Không lưu 25.032 ảnh resize hàng loạt lúc này. Đọc theo nhu cầu, theo batch khi huấn luyện; cache descriptor/ảnh chỉ khi benchmark sau này cho thấy cần thiết.
- Không sửa file nguồn hoặc manifest Task 1. Nếu thiếu ảnh/không đúng mapping thì dừng và kiểm tra root/revision trước.

## 4. Output lưu trữ đề xuất

Local: `/kaggle/working/task2_outputs/dd1a08753f303050e45f/pipeline_v1/`.
HF: `task2_outputs/dd1a08753f303050e45f/pipeline_v1/`.

- `data_pipeline.py`: hàm đọc, dựng path, resize, grayscale, nạp và kiểm tra manifest.
- `data_config.json`: revision Task 1, cache key, SHA256 manifest, seed, mapping nguồn, quy ước RGB, kích thước, nội suy, phiên bản thư viện. Không ghi token.
- `pipeline_check.json`: số mẫu kiểm tra, số lỗi, shape/dtype, kiểm tra mapping/path, trạng thái đạt hoặc không đạt.
- `resize_examples.png`: ảnh Train gốc và các kích thước minh họa, ghi kích thước thực.

Không sao chép lại manifest/mapping nếu có thể tham chiếu đúng revision Task 1. Notebook dự kiến [task2-data-pipeline.ipynb](../../../notebooks/v1/task2-data-pipeline.ipynb).

## 5. Liên hệ môn học và phiếu điểm

- Lecture 02, slide 4–10: sampling, biểu diễn ma trận pixel, độ phân giải không gian/cường độ. Resize là thay đổi lưới lấy mẫu của ảnh số, có thể mất chi tiết; không đồng nhất với lượng tử hóa mức xám.
- Giới thiệu OpenCV, slide 6, 8–9, 13, 20–21: BGR, imread, kiểm tra None, RGB khi hiển thị Kaggle, crop/resize.
- Phiếu điểm: hỗ trợ 1.1 (đầu vào, pipeline), 1.2 (minh họa tiền xử lý cơ bản), 2.1 (split dùng chung), 3.2–3.3 (quy trình và hình minh chứng). Không khẳng định đạt điểm trước khi thực hiện.

## 6. Kiến thức vấn đáp cần nắm

1. **Vì sao dùng manifest thay vì quét lại thư mục?** Để không đưa lại 104 ảnh đã loại, giữ split/mapping thống nhất và tái lập thực nghiệm.
2. **Vì sao BGR sang RGB?** OpenCV đọc màu theo BGR mặc định, pipeline chung dùng RGB; chuyển đúng một lần để tránh đảo màu.
3. **Resize liên quan Sampling hay Quantization?** Resize thay đổi lưới mẫu không gian; không trực tiếp thay đổi số mức cường độ biểu diễn nếu giữ uint8.
4. **INTER_AREA và INTER_LINEAR?** INTER_AREA phù hợp khi giảm kích thước, INTER_LINEAR nội suy tuyến tính để tạo giá trị tại tọa độ mới; không bảo đảm khôi phục chi tiết đã mất.
5. **Vì sao dùng hai kích thước?** 128×128 giúp giữ HOG ở số chiều vừa phải; 224×224 là cấu hình đầu vào CNN đã chọn. Không khẳng định tối ưu trước thực nghiệm.
6. **Vì sao không chia 255 trong hàm đọc chung?** Các descriptor và CNN có yêu cầu đầu vào khác nhau; giữ uint8 cho OpenCV và áp preprocessing riêng từng nhánh.
7. **Vì sao không nạp mọi ảnh vào RAM?** Đọc theo nhu cầu giảm bộ nhớ; tránh tạo mảng lớn và sao chép dữ liệu chưa cần thiết.
8. **Train/Val/Test được sử dụng thế nào?** Train học tham số; Val chọn cấu hình và checkpoint; Test đánh giá cuối. Smoke test kỹ thuật không dùng kết quả nhận dạng để chọn mô hình.

## 7. Điều kiện đóng Task 2

- [ ] Nạp đúng revision và hash manifest.
- [ ] Đủ 25.032 path tồn tại, 30 lớp mỗi split, class_id nhất quán.
- [ ] Hàm đọc RGB, resize và grayscale vượt smoke test.
- [ ] Có hình minh chứng và file cấu hình, code dùng lại được.
- [ ] Lưu output lên HF, kiểm tra output, cập nhật báo cáo rồi sang Task 3.

Không mở rộng Task 2 sang làm sạch pHash hoặc thử nhiều cấu hình tiền xử lý. Đây là kế hoạch đề xuất, chưa có kết quả chạy Task 2.
