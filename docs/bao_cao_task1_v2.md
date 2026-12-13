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


## Lần bổ sung cuối — StreetFood + ThanThoai9x (đang triển khai)

Theo quyết định nhóm, VinaFood21 tạm dừng vì bản Kaggle không có giấy phép rõ ràng. Notebook mới xây lại từ V1 + Combined vào `v2_final`, không ghi đè `v2` đã có 25.242 ảnh.

- StreetFood: [dataset card](https://huggingface.co/datasets/HoagMin/Vietnamese_StreetFood_Dataset), ZIP `Vietnamese_StreetFood_14Class.zip`. Đọc `data.yaml`, kiểm tra 14 tên lớp/ID theo card; chỉ 10 lớp tương ứng (0,1,2,3,5,6,7,9,11,12; Phở bò -> Pho). Dùng ảnh nguyên khung có đúng một loại nhãn YOLO; loại ảnh thiếu nhãn, sai annotation, nhiều loại nhãn, ngoài phạm vi. Giấy phép công bố CC BY 4.0, cần ghi công.
- ThanThoai9x: [dataset card](https://huggingface.co/datasets/ThanThoai9x/vietnamese-food-images/blob/main/README.md). 34.104 ảnh và 33 nhãn công bố; 16 nhãn trực tiếp có tổng 15.559 ảnh trước lọc theo card. Stream split train, chỉ đọc image, dish_label, is_food, quality_is_good, food_score, dish_score. Loại nhãn ngoài phạm vi, cờ chất lượng sai, điểm thiếu/không hữu hạn. Ngưỡng 0,85 cho cả hai điểm chỉ áp nếu toàn bộ điểm hữu hạn quan sát ở nhãn mục tiêu nằm trong [0,1]; nếu không thì chỉ dùng cờ chất lượng và điểm hữu hạn, ghi rõ policy. Đây là heuristic, không phải xác suất nhãn đúng. CC BY-NC 4.0 công bố cho nghiên cứu phi thương mại; ảnh gốc Google Maps thuộc người đăng, cần xác nhận quyền và điều khoản; tắt USE_THANTHOAI nếu chưa rõ. Không lưu tên tác giả review, địa chỉ, GPS, text hay URL.
- Resolve SHA thực tế của hai nguồn lúc chạy, ghi summary để tái lập. Ưu tiên giữ Combined rồi StreetFood rồi ThanThoai trong greedy pHash; nếu nhóm exact có xung đột nhãn thì vẫn loại cả nhóm bổ sung. Không duyệt từng ảnh. Giữ nguyên V1/Val/Test, ngưỡng Hamming 4.
- Output thêm `source_counts.csv`, `added_by_class_source.csv` và summary theo từng nguồn; bảo toàn output lần trước. Tải dữ liệu trên Kaggle, không upload ảnh/metadata lên GitHub/HF tự động.
- Trạng thái: mới triển khai code dựa trên dataset card và cấu trúc được công bố. Chưa mở ZIP thực tế, chưa kiểm tra schema/điểm trên Parquet thật và chưa có số ảnh mới được xác nhận. Notebook có self-test nhỏ; cần Run All trên Kaggle để xác nhận.
