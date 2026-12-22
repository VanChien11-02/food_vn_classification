# V2 · Task 1 — Bổ sung dữ liệu huấn luyện

[Mục lục báo cáo](../../bao_cao.md) · [Kế hoạch Task 1](../../plans/v2/plan_task1_dataset.md) · [task1-dataset](../../../notebooks/v2/task1-dataset.ipynb)

**Trạng thái: hoàn thành.** Kết quả lấy từ notebook `task1-dataset(1).ipynb` đã chạy, `dataset_summary(1).json`, `class_counts(1).csv`, `source_counts.csv`, `added_by_class_source.csv` và receipt `hf_upload_info.json` do nhóm cung cấp. Đã đối chiếu số liệu và checksum giữa các tệp. Chưa tải độc lập snapshot Private hay kiểm tra lại từng ảnh thật trong môi trường này.

## 1. Mục tiêu và phương pháp

Mở rộng Train V1 nhưng giữ 30 lớp, giữ nguyên Val/Test và so sánh công bằng. Dùng 30VNFoods (25.032 ảnh sau lọc 104 ảnh từ 25.136 ảnh gốc), Combined 2026 và StreetFood. Chuẩn hóa tên lớp, giải mã bằng Pillow/OpenCV, loại SHA256 trùng và ứng viên pHash Hamming <= 4 so với toàn bộ dữ liệu gốc/ảnh bổ sung. Với StreetFood, chỉ lấy ảnh nguyên khung có đúng một loại nhãn YOLO hợp lệ. Bỏ VinaFood21 do ít lớp trùng và chưa rõ quyền, bỏ ThanThoai9x vì không xác thực được gated dataset. Không duyệt từng ảnh.

## 2. Kết quả thực tế

| Tập | V1 | V2 Final | Tăng |
|---|---:|---:|---:|
| Train | 17.527 | 17.796 | 269 |
| Validation | 2.499 | 2.499 | 0 |
| Test | 5.006 | 5.006 | 0 |
| Tổng | 25.032 | 25.301 | 269 |

Train tăng 1.53%; tổng tăng 1.07%. Notebook báo passed và 30 lớp. 21 lớp có ảnh bổ sung; StreetFood bổ sung chủ yếu Banh gio (33), Pho (25), Banh mi (1).

| Nguồn | Tổng | Ngoài nhãn | SHA256 trùng gốc | Nghi gần trùng gốc | YOLO lỗi | Nghi gần trùng mới | Giữ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Combined | 40.432 | 15.562 | 24.658 | 2 | 0 | 0 | 210 |
| StreetFood | 3.526 | 423 | 0 | 3.033 | 10 | 1 | 59 |
| Tổng | 43.958 | 15.985 | 24.658 | 3.035 | 10 | 1 | 269 |

Không có lý do loại do lỗi giải mã được ghi trong summary. Số ứng viên gần trùng không chứng minh tất cả là bản sao; đây là lọc tự động thận trọng. Tăng dữ liệu không đảm bảo tăng Accuracy. Không thay đổi ngưỡng vì muốn tăng số ảnh; không bổ sung thêm nguồn ở Task 1.

### Bổ sung theo lớp

| Lớp | Combined | StreetFood | Tổng |
|---|---:|---:|---:|
| Banh beo | 0 | 0 | 0 |
| Banh bot loc | 0 | 0 | 0 |
| Banh can | 11 | 0 | 11 |
| Banh canh | 1 | 0 | 1 |
| Banh chung | 0 | 0 | 0 |
| Banh cuon | 0 | 0 | 0 |
| Banh duc | 1 | 0 | 1 |
| Banh gio | 21 | 33 | 54 |
| Banh khot | 0 | 0 | 0 |
| Banh mi | 1 | 1 | 2 |
| Banh pia | 0 | 0 | 0 |
| Banh tet | 1 | 0 | 1 |
| Banh trang nuong | 30 | 0 | 30 |
| Banh xeo | 1 | 0 | 1 |
| Bun bo Hue | 2 | 0 | 2 |
| Bun dau mam tom | 1 | 0 | 1 |
| Bun mam | 14 | 0 | 14 |
| Bun rieu | 1 | 0 | 1 |
| Bun thit nuong | 15 | 0 | 15 |
| Ca kho to | 0 | 0 | 0 |
| Canh chua | 3 | 0 | 3 |
| Cao lau | 20 | 0 | 20 |
| Chao long | 21 | 0 | 21 |
| Com tam | 0 | 0 | 0 |
| Goi cuon | 1 | 0 | 1 |
| Hu tieu | 2 | 0 | 2 |
| Mi quang | 0 | 0 | 0 |
| Nem chua | 1 | 0 | 1 |
| Pho | 3 | 25 | 28 |
| Xoi xeo | 59 | 0 | 59 |
| Tổng | 210 | 59 | 269 |


![Phân bố dữ liệu V2 theo lớp](../../../images/v2/01-dataset/class_distribution.png)

*Phân bố dữ liệu V2 theo lớp*

![Ảnh mẫu của 30 lớp món ăn](../../../images/v2/01-dataset/sample_images_LOCAL.png)

*Ảnh mẫu của 30 lớp món ăn · Chỉ có trên máy local*

## 3. Lưu trữ và bàn giao

Receipt báo `uploaded_and_verified`. Script upload được thiết kế kiểm tra từng ảnh mới theo SHA256, kiểm tra manifest/mapping/split, tạo ZIP chỉ gồm 269 ảnh mới, upload lên repo Private, tải lại manifest và ZIP từ commit để so sánh hash. Ảnh V1 vẫn mount từ Kaggle. Đây là xác nhận theo receipt đã gửi, không khẳng định quyền truy cập độc lập từ bên ngoài.

| Mục | Giá trị |
|---|---|
| Repository | `vchiendev/food_vn_classification_v2` |
| Repo type | dataset |
| Revision | `ee12c45ef196d74687012461b11f1e53d4ceb823` |
| SHA256 manifest | `aaf88adc1f86fb36b7dd9c666104d31b21c9486c8a4f10b0499ee1fd08e6794e` |
| SHA256 ZIP | `579128879b5c7cf8dac3e12464acc8d97e72f21cfabfb021dfa2678dffea25a7` |
| Số ảnh ZIP | 269 |
| V1 revision | `221599cf222c9d2469d238e9fb0b39e017162604` |
| Combined revision | `695cc11845502d8af099f3e9a236d379e1a6eb48` |
| StreetFood revision | `72f40957172d98245bf180ba46e55cac190daba8` |

[Commit snapshot](https://huggingface.co/datasets/vchiendev/food_vn_classification_v2/commit/ee12c45ef196d74687012461b11f1e53d4ceb823). Task 2 đọc `manifest_v2.csv`, `class_mapping.json`, `dataset_summary.json`, `bundle_info.json`, `added_images.zip` tại revision cố định, dùng `root_key` và `relative_path`, HF_TOKEN có quyền đọc. Không tải lại Combined/StreetFood, không upload lại ảnh V1.

## 4. Hạn chế và kết luận

- V1 vẫn có ứng viên gần trùng chưa xác minh; pHash có thể bỏ sót hoặc loại nhầm; nhãn không duyệt từng ảnh; StreetFood dựa vào nhãn annotation một loại, không bảo đảm mọi đối tượng được gán nhãn.
- Quyền sử dụng theo nguồn: [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods), [Combined](https://huggingface.co/datasets/jeandeanny/vn-food-combined-2026) (công bố CC BY-NC-SA 4.0), [StreetFood](https://huggingface.co/datasets/HoagMin/Vietnamese_StreetFood_Dataset) (công bố CC BY 4.0). Giữ ghi công và điều kiện nguồn; chế độ Private không thay thế quyền sử dụng.
- Chốt 25.301 ảnh, 30 lớp. Đạt điều kiện kỹ thuật, không mở rộng thêm; chuyển sang Task 2. Chưa có kết quả huấn luyện V2.

---

[Task 2 →](task2_pipeline.md) · [Mục lục báo cáo](../../bao_cao.md)
