# Task 1 V2 — Gộp dữ liệu tự động

**Trạng thái (13/12/2026):** Đạt kiểm tra kỹ thuật trên Kaggle với Combined. Kết quả đối chiếu từ notebook đã chạy và ba tệp `dataset_summary.json`, `class_counts.csv`, `label_mapping.csv` do nhóm cung cấp. VinaFood21 chưa chạy.

- Notebook: [task1-dataset.ipynb](../task1-dataset.ipynb).
- V1: 25.032 ảnh (17.527 Train / 2.499 Val / 5.006 Test), 30 lớp. Giữ nguyên toàn bộ manifest và class ID.
- Nguồn bổ sung: Combined 2026 (40.432 ảnh công bố; 12 shard), VinaFood21 tùy chọn nếu đã có bản được cấp quyền. Chỉ ánh xạ tên trùng sau chuẩn hóa hoặc alias khai báo rõ.
- Lọc ảnh lỗi bằng Pillow và OpenCV, SHA256, pHash 64 bit (Hamming <=4). So với toàn bộ 25.136 ảnh gốc, kể cả 104 ảnh từng loại. Xử lý exact khác nhãn bằng loại nhóm mới; gần trùng mới bằng giữ bản đầu tiên theo thứ tự ổn định. Không duyệt thủ công.
- Giữ nguyên Val/Test V1; ảnh bổ sung chỉ vào Train. pHash là heuristic, nguy cơ gần trùng V1 và nhãn sai vẫn tồn tại.

## Chạy

1. Kaggle CPU, Internet On, Add Input quandang/vietnamese-foods.
2. Kiểm tra điều kiện sử dụng các nguồn. VinaFood21 mặc định tắt; không cần tải nếu chưa có quyền. Combined dùng revision cố định như PLAN.md.
3. Import notebook, Run All. Output: /kaggle/working/task1_outputs/v2/. Cần đủ dung lượng cho cache Parquet, ảnh ứng viên và ảnh giữ lại; không upload tự động.
4. Gửi dataset_summary.json, class_counts.csv, label_mapping.csv để kiểm tra mức bổ sung và nhãn bị bỏ. Nếu lỗi, gửi traceback. Giữ added_images và manifest để dùng Task 2.

## Kết quả

Notebook chạy đủ 5 cell code, không có output lỗi; cell cuối báo `status: passed`. Đã xác thực SHA256 ảnh V1 và lập chỉ mục 25.136 ảnh gốc theo console notebook. Có hai loại cảnh báo JPEG byte dư, không gây lỗi giải mã. Tổng theo lớp/split khớp summary.

| Tập | V1 | V2 | Tăng |
|---|---:|---:|---:|
| Train | 17.527 | 17.737 | 210 |
| Val | 2.499 | 2.499 | 0 |
| Test | 5.006 | 5.006 | 0 |
| Tổng | 25.032 | 25.242 | 210 |

Train tăng 1,20%; toàn bộ dataset tăng 0,84%. Giữ 30 lớp.

| Kết quả lọc Combined | Số ảnh |
|---|---:|
| Tổng | 40.432 |
| Nhãn ngoài 30 lớp | 15.562 |
| Trùng SHA256 với ảnh gốc | 24.658 |
| Nghi gần trùng pHash với ảnh gốc | 2 |
| Bổ sung vào Train | 210 |

103 nhãn nguồn, 30 nhãn ánh xạ thành công, 24.870 ảnh thuộc lớp mục tiêu. Trong đó 99,15% trùng SHA256. Không có lý do loại ảnh lỗi trong summary. 21 lớp có bổ sung, 9 lớp không có ảnh mới. Lớp tăng nhiều nhất: Xoi xeo +59 (366 lên 425), Banh trang nuong +30, Banh gio +21, Chao long +21, Cao lau +20, Bun thit nuong +15, Bun mam +14, Banh can +11; 13 lớp còn lại +19.

## Nhận xét và bàn giao

- Đạt tiêu chí kỹ thuật theo output notebook; chưa tải/kiểm chứng độc lập toàn bộ manifest V2 và byte của ảnh mới. Không khẳng định đã loại hết near duplicate hoặc nhãn sai. Chưa có kết quả huấn luyện V2.
- Combined có độ chồng lặp cao vì chứa 30VNFoods. Không nới ngưỡng pHash hoặc tăng số lớp để làm đẹp số lượng.
- Giữ output hiện tại; nếu có quyền sử dụng VinaFood21, có thể chạy thêm một lần trước khi chốt nguồn cuối và huấn luyện, dùng output mới để bảo toàn kết quả hiện tại. Nếu thư mục dùng mã số thay cho tên món, đối chiếu bảng nhãn tác giả trước khi dùng; không tự suy đoán. Không cần duyệt từng ảnh.
- Lưu `manifest_v2.csv`, `class_mapping.json` và `added_images/` cùng nhau cho Task 2; không công bố ảnh khi quyền phân phối chưa rõ. Không cần sửa notebook cho kết quả Combined hiện tại.
- [Combined dataset card](https://huggingface.co/datasets/jeandeanny/vn-food-combined-2026), [VinaFood21](https://uit-together.github.io/datasets/), [kế hoạch](plan/PLAN.md).
