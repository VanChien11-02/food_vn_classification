# PLAN TASK 5 – MOBILE NET V2 / TRANSFER LEARNING

**Mục tiêu:** xây nhánh Deep Learning 30 lớp, so sánh frozen và fine-tuning có kiểm soát; sử dụng cùng manifest Task 1, mapping và pipeline Task 2. GPU Kaggle; không dùng Test trong Task 5. SVM baseline Validation Macro-F1 0.322581, Accuracy 0.334534. Không đặt ngưỡng accuracy bắt buộc.

## 1. Phạm vi và tám bước

| Bước | Lý do | Input | Output |
|---|---|---|---|
| 5.1 | Tái lập và tránh đưa lại ảnh bị loại | Task1 manifest, Task2 module | Train 17527, Val 2499; mapping 30 |
| 5.2 | Đọc theo batch, không nạp tất cả ảnh RAM | RGB uint8 | tf.data 224×224, one-hot labels, batch 32 |
| 5.3 | Tăng đa dạng Train, minh chứng | Batch ảnh | flip ngang, xoay ±18°, zoom ±10%, contrast ±10%; chỉ Train |
| 5.4 | Tận dụng đặc trưng ImageNet | MobileNetV2 include_top=False | GAP 1280, Dropout 0.2, Dense 30 softmax |
| 5.5 | Baseline frozen | Backbone đóng băng | checkpoint tốt nhất val_macro_f1, history, metrics |
| 5.6 | Thích nghi đặc trưng với món Việt | Frozen best | mở 30 layer cuối, giữ BN frozen, LR 1e-5, checkpoint |
| 5.7 | So sánh trên cùng Validation | Hai checkpoint | accuracy, macro precision/recall/F1, Top-3, confusion matrix, dự đoán |
| 5.8 | Tái sử dụng ở Task 6–8 | Models, config, metrics | artifact HF có checksum, commit và báo cáo |

## 2. Cấu hình

RGB 224×224 resize trực tiếp bằng module Task 2; đầu vào uint8. Mô hình có Rescaling(1/127.5, offset=-1), tương đương MobileNetV2 preprocess_input trên 0–255, không scale lần nữa. Augmentation nằm trong graph và tự tắt ở inference. Adam, categorical crossentropy, batch 32, seed 42. Frozen tối đa 10 epoch LR 1e-3; fine-tune tối đa 8 epoch LR 1e-5. EarlyStopping patience 3, ReduceLROnPlateau patience 2; checkpoint val_macro_f1. Dùng GPU một thiết bị, FP32 mặc định để đơn giản. Fine-tune bắt đầu từ checkpoint frozen tốt nhất, compile lại sau khi thay trainable. Backbone gọi training=False giữ thống kê BN; lớp BN không trainable. Hai giai đoạn cùng augmentation; chưa class_weight để cô lập thay đổi chính. Không đảm bảo fine-tuning cải thiện; nếu thấp hơn thì giữ frozen. Val dùng nhiều lần để chọn checkpoint, không xem là Test độc lập. 

## 3. Kế thừa và thời gian

Task1 revision 221599cf222c9d2469d238e9fb0b39e017162604; Task2 revision 7c2d70946feafc7cc26106607eaa8ef14a225e13; cache dd1a08753f303050e45f. Không dùng feature NPZ Task4 cho CNN. Đọc OpenCV theo batch qua tf.numpy_function, prefetch; có tùy chọn disk cache uint8 cho Train/Val (khoảng 2.81 GiB dữ liệu pixel cộng overhead; Kaggle phải đủ chỗ). Cache trước shuffle/augmentation; cache file gắn run ID cục bộ. Không cache ảnh lên HF. Upload frozen trước fine-tune. Cùng run có thể chạy lại cell fine-tune nếu cần; phiên reset có thể nạp checkpoint từ commit frozen với tùy chọn FROZEN_REVISION. Không báo thời gian huấn luyện trước khi đo.

## 4. Lý thuyết

CNN sử dụng kernel học được thay vì descriptor cố định; convolution/correlation, stride, padding liên hệ Lecture 03. MobileNetV2 sử dụng depthwise separable convolution, inverted residual, linear bottleneck. Với kernel k×k, Cin, Cout, conv thường k² Cin Cout tham số (bỏ bias); depthwise + pointwise k² Cin + Cin Cout. GAP lấy trung bình không gian mỗi kênh, giảm tham số head. Softmax p_i=exp(z_i)/sum exp(z_j), cross-entropy=-log(p_nhãn_đúng). Transfer learning dùng trọng số ImageNet; freeze giữ trọng số backbone, fine-tune cập nhật một phần. BatchNorm dùng thống kê inference trong backbone. Không coi softmax là xác suất đã hiệu chỉnh.

## 5. Đánh giá và nghiệm thu

Macro-F1 là chỉ số chọn chính, Accuracy/Top-3 bổ sung. Confusion Matrix 30×30 trên Val, báo cáo từng lớp. So sánh đúng 2499 mẫu Val; không kết luận tốc độ SVM CPU vs CNN GPU là so sánh công bằng. Báo cáo giới hạn near duplicate kế thừa. Nghiệm thu khi cả hai checkpoint, history, metrics và upload có output; không cần tuning thêm. Nếu fine-tune không tăng điểm vẫn báo cáo. Task 6 ablation/robustness, Task 7 Test. Phiếu điểm 1.2, 1.3, 1.4, 2.2–2.5, 3.3.

## 6. Vấn đáp

- Vì sao MobileNetV2? Backbone nhẹ, pretrained, phù hợp tài nguyên và demo; chưa chứng minh tốt nhất.
- CNN khác HOG? CNN học kernel từ dữ liệu, HOG mô tả gradient thủ công.
- Depthwise và pointwise? Depthwise lọc từng kênh; 1×1 pointwise trộn kênh.
- Inverted residual? Mở rộng kênh rồi depthwise và chiếu tuyến tính về bottleneck, skip khi phù hợp.
- Freeze và fine-tune? Freeze giữ trọng số backbone; fine-tune cập nhật một phần với LR nhỏ.
- Vì sao BN giữ frozen? Giảm nguy cơ làm lệch thống kê pretrained với batch nhỏ.
- Vì sao augmentation Train-only? Không làm biến đổi tập đánh giá chuẩn, tránh đánh giá sai điều kiện.
- Tại sao [-1,1]? Quy ước pretrained MobileNetV2; không áp thêm normalization.
- Vì sao GAP? Giảm không gian thành vector 1280, tránh flatten lớn.
- Softmax có phải độ tin cậy đã hiệu chỉnh? Không, cần calibration nếu cần xác suất đáng tin.
- Vì sao checkpoint theo Macro-F1? Mỗi lớp đóng góp ngang nhau, phù hợp dataset mất cân bằng.
- Tại sao không class_weight ngay? Giữ đối chứng frozen/fine-tune ít yếu tố thay đổi; thử sau nếu cần.
- Nếu fine-tune tệ hơn? Giữ frozen, phân tích overfit hoặc LR/khác biệt dữ liệu; không chỉnh Test.
- Vì sao không dùng cache HOG cho CNN? CNN học trực tiếp từ ảnh, không từ descriptor thủ công.
- Vì sao không dùng Test? Để giữ tập đánh giá cuối độc lập khỏi chọn mô hình.
