# PLAN — Nhận dạng món ăn Việt Nam (V2, tinh gọn)

**Môn học:** Xử lý ảnh số.  
**Quyết định mới:** Mở rộng dữ liệu để cải thiện khả năng nhận dạng; làm sạch tự động, không duyệt từng ảnh. Giữ 30 lớp, hai mô hình và demo hiện có. Không bảo đảm Accuracy sẽ tăng trước thực nghiệm.

## 1. Phạm vi và kết quả kế thừa

- Phân loại một ảnh có món chính vào một trong 30 lớp, giữ nguyên class ID của V1.
- SVM RBF A5 (HSV + HOG + FFT) làm baseline; MobileNetV2 fine-tuned làm mô hình chính.
- Streamlit: ảnh JPG/PNG, tên món, điểm dự đoán, Top-3; giữ chức năng phụ đang ổn định.
- V1 là mốc so sánh, không xóa notebook, manifest, checkpoint hay kết quả V1.

| V1 | Số ảnh |
|---|---:|
| Train | 17.527 |
| Validation | 2.499 |
| Test | 5.006 |
| Tổng | 25.032 |

Kết quả lịch sử Task 7 trên cùng 5.006 ảnh Test: SVM Accuracy 32,26%, Macro-F1 31,05%; MobileNetV2 Accuracy 72,81%, Macro-F1 73,20%, Top-3 Accuracy 89,29%. Đây không phải số liệu V2.

## 2. Task 1 — Gộp và làm sạch dataset V2

**Notebook mới:** [task1-dataset.ipynb](../../task1-dataset.ipynb). Chạy Kaggle CPU, Internet On. Một notebook, chạy tuần tự, không có các Task 1A/1B/1C/1D hay quy trình duyệt ảnh.

| Nguồn | Vai trò |
|---|---|
| [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) | V1 chính thức; 25.136 ảnh gốc, 25.032 ảnh sau lọc exact |
| [Vietnamese Food Combined 2026](https://huggingface.co/datasets/jeandeanny/vn-food-combined-2026) | Nguồn bổ sung ưu tiên; công bố 40.432 ảnh, 103 lớp, có chồng lặp 30VNFoods |
| [StreetFood](https://huggingface.co/datasets/HoagMin/Vietnamese_StreetFood_Dataset) | Bổ sung ưu tiên; khoảng 3.500 ảnh, 14 lớp, ZIP YOLO, 10 lớp mục tiêu, CC BY 4.0 công bố |
| [ThanThoai9x Vietnamese Food Images](https://huggingface.co/datasets/ThanThoai9x/vietnamese-food-images) | Bổ sung có điều kiện; 34.104 ảnh/33 nhãn, 16 nhãn trùng trực tiếp, nhãn AI; CC BY-NC 4.0 công bố, ảnh Google Maps cần xác nhận quyền/điều khoản |
| VinaFood21 | Tạm dừng: bản Kaggle sonbui25 ghi License Unknown, ít lớp trùng; mặc định tắt |

Chỉ dùng các ảnh bổ sung thuộc 30 lớp V1. Không cộng trực tiếp số lượng ảnh nguồn. Chỉ đưa ảnh mới hợp lệ vào Train; giữ nguyên 2.499 Val và 5.006 Test của V1 để so sánh. Combined không được dùng làm External Test. Không dùng StreetFood/ThanThoai làm tập đánh giá độc lập vì toàn bộ ảnh bổ sung hợp lệ được đưa vào Train V2.

### 2.1 Các bước

- [x] Nạp manifest và mapping V1 từ revision `221599cf222c9d2469d238e9fb0b39e017162604`; kiểm tra số dòng, SHA256 manifest, split, nhãn và đường dẫn.
- [x] Chuẩn hóa tên lớp (bỏ dấu, không phân biệt hoa thường, dấu cách/gạch nối); chỉ nhận trùng tên hoặc alias rõ nghĩa đã khai báo. Bỏ nhãn mơ hồ, không suy đoán theo tên gần giống.
- [x] Đọc Combined Parquet theo revision cố định `695cc11845502d8af099f3e9a236d379e1a6eb48`, giải mã nhãn ClassLabel từ metadata shard; tùy chọn đọc VinaFood21 theo thư mục lớp.
- [x] Kiểm tra giải mã Pillow/OpenCV, loại ảnh lỗi. SHA256 để nhận diện tệp trùng tuyệt đối; pHash 64 bit, Hamming <= 4 để loại ảnh bổ sung nghi gần trùng. Kiểm tra với toàn bộ bộ gốc 30VNFoods (kể cả 104 ảnh từng loại) và các ảnh bổ sung đã giữ. Không thêm ảnh trùng/ gần trùng với Val/Test.
- [x] Nhóm exact trùng khác nhãn giữa các ứng viên bổ sung: loại cả nhóm; cùng nhãn: giữ một bản. Với pHash chỉ là heuristic, ưu tiên V1 và giữ ảnh bổ sung đầu tiên theo thứ tự ổn định; không duyệt từng ảnh.
- [x] Xuất manifest V2, mapping giữ nguyên, thống kê theo lớp/split/nguồn, nhật ký tổng hợp lý do loại, hình phân bố và ảnh minh họa. Ảnh bổ sung giữ byte gốc để dùng tiếp.

- [ ] Chạy lại notebook với StreetFood và ThanThoai (chỉ bật nguồn đã xác nhận quyền); kiểm tra YAML 14 lớp, bỏ ảnh thiếu/sai nhãn hoặc nhiều lớp YOLO; ThanThoai chỉ nhận 16 nhãn rõ ràng, cờ is_food và quality_is_good, điểm hữu hạn; nếu toàn bộ điểm quan sát ở lớp mục tiêu thuộc [0,1] áp ngưỡng food/dish >= 0,85, nếu khác thang thì dùng cờ chất lượng và ghi cảnh báo. Không lưu metadata người đánh giá. Ghi revision nguồn, thống kê từng nguồn/lớp và chốt dataset sau lần chạy thật.

### 2.2 Điều kiện đạt

V1 nguyên vẹn, đủ 30 lớp, Val/Test giữ đúng danh sách ảnh và nhãn; Train V2 = Train V1 + số ảnh mới. Ảnh mới có đường dẫn tồn tại, giải mã được, SHA256 duy nhất và không khớp pHash trong ngưỡng đã chọn với ảnh gốc hoặc ảnh mới trước đó. Các nguồn bắt buộc hoàn thành, số ảnh mới > 0, thống kê khớp manifest. Không tự động tuyên bố loại hết data leakage: V1 còn ứng viên gần trùng chưa xác minh, pHash có thể bỏ sót hoặc loại nhầm. Không sửa tập Test sau khi xem kết quả.

Đầu ra lần bổ sung cuối: `/kaggle/working/task1_outputs/v2_final/` (giữ thư mục v2 cũ) gồm `manifest_v2.csv`, `class_mapping.json`, `dataset_summary.json`, `cleaning_log.csv`, `class_counts.csv`, `source_counts.csv`, `added_by_class_source.csv`, `label_mapping.csv`, `format_counts.csv`, `dimensions.csv`, `class_distribution.png`, `sample_images.png` và `added_images/`. Giữ ảnh V1 ở mount Kaggle, ảnh mới ở output. Task 2 phải đọc đúng hai root từ manifest. Không tự upload ảnh hay metadata công khai. Lưu output hợp lệ cho lần chạy sau trong phạm vi quyền sử dụng.

Giấy phép: kiểm tra một lần theo nguồn trước khi sử dụng; Combined công bố CC BY-NC-SA 4.0, cần ghi công nguồn gốc/thành phần và tuân thủ điều khoản; VinaFood21 chỉ dùng bản được cấp quyền. Ghi nguồn và điều kiện sử dụng trong báo cáo, không xây dựng hệ thống quản trị giấy phép. Không công bố lại ảnh nếu chưa rõ quyền.

**Trạng thái (13/12/2026):** Đạt kiểm tra kỹ thuật với 30VNFoods + Combined. Notebook Kaggle chạy đủ 5 cell, báo `passed`; 25.242 ảnh, 17.737 Train (+210, +1,20%), 2.499 Val, 5.006 Test, 30 lớp. Đối chiếu thống kê và notebook do nhóm cung cấp; chưa kiểm tra độc lập toàn bộ manifest/ảnh đầu ra. Combined chỉ bổ sung 210 ảnh do chồng lặp lớn. Đã viết adapter StreetFood và ThanThoai, chưa chạy hai nguồn mới. VinaFood21 tạm dừng vì giấy phép Unknown; giữ bộ kết quả hiện tại, không huấn luyện lại trước khi nhóm chốt nguồn cuối cùng. [Báo cáo kết quả](../bao_cao_task1_v2.md).

## 3. Task 2 — Xử lý ảnh và pipeline

- [ ] Tận dụng Task 2/3/4A V1; đọc manifest V2 và đúng root ảnh, dùng mapping cũ. Không chia lại dữ liệu.
- [ ] MobileNetV2: RGB 224x224, chuẩn hóa đúng pipeline (không normalize hai lần), augmentation chỉ Train.
- [ ] SVM: HSV RGB 224x224; HOG, FFT trên gray 128x128; giữ thứ tự đặc trưng và fit scaler chỉ Train.
- [ ] Tận dụng Histogram, CLAHE/Gamma, Gaussian/Median, Sobel/Canny, FFT và hình minh họa Task 3. Phân biệt phép minh họa với preprocessing thực sự sử dụng.
- [ ] Kiểm tra sample input/output và minh họa so sánh preprocessing. Không thêm erosion/dilation, Watershed, SIFT/SURF hoặc các thuật toán không cần thiết.

## 4. Task 3 — Huấn luyện mô hình

- [ ] Huấn luyện lại MobileNetV2 với Train V2 và chọn checkpoint trên Val V1; giữ cấu hình V1 để so sánh tác động dữ liệu (ghi seed, epoch, batch, optimizer, LR, augmentation và tiêu chí chọn).
- [ ] Huấn luyện lại SVM A5 trên V2; tái sử dụng code trích xuất HSV/HOG/FFT, fit trên Train V2, dùng Val chọn nếu cần. kNN chỉ đối chứng phụ, không mở rộng.
- [ ] Lưu checkpoint V2 riêng, không ghi đè V1; biểu đồ Train/Val Loss, Accuracy và thông số.
- [ ] Nếu thay đổi hyperparameter/kiến trúc, tách kết quả thành thí nghiệm khác, không quy toàn bộ cải thiện cho dữ liệu.

## 5. Task 4 — Đánh giá

- [ ] Đánh giá trên cùng Test V1, sau khi đã khóa mô hình bằng Val. Báo cáo Accuracy, macro Precision/Recall/F1, Top-3, Confusion Matrix, per-class và ảnh đúng/sai.
- [ ] So sánh V1 vs V2 (cùng kiến trúc, split đánh giá), SVM vs CNN. Báo cáo kết quả thật dù giảm; không chọn model theo Test. Test V1 đã từng được xem và có nguy cơ gần trùng tồn dư, không gọi là tập hoàn toàn mới.
- [ ] Tận dụng kết quả Task 3, 6B/6C V1 để giải thích lý thuyết/robustness lịch sử; nếu trình bày là kết quả V2 thì phải chạy lại tương ứng. Chọn một minh chứng robustness hoặc ablation cho V2 (không thêm external test lớn). Nếu thiếu so sánh preprocessing trên phân loại, thực hiện tối đa một đối chứng trên Val, ví dụ RGB vs CLAHE, không mặc định cải thiện.

## 6. Task 5 — Demo, báo cáo và bảo vệ

- [ ] Cập nhật app Streamlit dùng checkpoint được chọn, mapping/preprocessing khớp; kiểm thử ảnh hợp lệ/lỗi, Top-1/Top-3, chạy local và chuẩn bị offline. Không mở rộng camera/dinh dưỡng/hosting.
- [ ] Báo cáo khoa học tối thiểu 40 trang không tính phụ lục, theo 8 mục: Giới thiệu; Tổng quan lý thuyết; Bài toán & dataset; Phương pháp; Thí nghiệm & so sánh; Demo; Kết luận & hướng phát triển; Tài liệu tham khảo IEEE. Có hình minh họa, pseudo-code/mô tả thuật toán, giải thích thông số và phân tích lỗi.
- [ ] Slide và vấn đáp: hiểu dataset, SHA256/pHash, resize/normalize, HSV/HOG/FFT, CNN/transfer learning, độ đo, kết quả và giới hạn.

## 7. Nguyên tắc quản lý phạm vi

Không thêm mô hình hay thuật toán chỉ để tăng số lượng; không kiểm duyệt từng ảnh, không thêm hệ thống audit/provenance nhiều tầng; chỉ lưu thông tin nguồn và lý do loại đơn giản. Kế hoạch này thay thế các plan V1 và phương án Task 1A–1D chưa push; các notebook/báo cáo lịch sử V1 giữ làm đối chứng. Không xóa file local của thành viên. Căn cứ: YeuCau_DoAn_XuLyAnh.pdf (trang 1–3), phiếu điểm cuối kỳ, README và báo cáo Task 1–8 V1. Mở rộng dữ liệu là quyết định của nhóm, không phải yêu cầu bắt buộc của giảng viên.
