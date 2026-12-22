# PLAN TASK 6 – ABLATION, CẢI TIẾN VÀ ROBUSTNESS

Mục tiêu: cung cấp minh chứng cho mục 1.4, 2.4, 2.5 và 3.3 phiếu điểm, không biến task thành tìm siêu tham số diện rộng. Kế thừa 25.032 ảnh; Train 17.527, Val 2.499, Test 5.006; mọi lựa chọn cấu hình dựa Val. Cấu hình chỉ đánh giá Test sau khi khóa. Mức ưu tiên và subset bên dưới là đề xuất triển khai nhằm tiết kiệm tài nguyên, điều chỉnh plan gốc.

## 1. Kết quả đã có, không chạy lại

| Đối chứng | Macro-F1 Val | Trạng thái |
|---|---|---|
| SVM vs kNN, cùng HSV+HOG+FFT | 32,26% vs 16,81% | Task4 hoàn thành |
| Truyền thống vs CNN | 32,26% vs 55,11% | Task4–5 hoàn thành trên Val |
| Frozen vs fine-tuned | 42,78% vs 55,11% | Task5 hoàn thành |

Không dùng các con số này như Test. Không phải làm thêm Canny descriptor vì HOG đã mô tả gradient và quyết định Task3–4 chỉ minh họa Canny.

## 2. Task 6A – Cải tiến thứ tự Train cho MobileNetV2 (ưu tiên)

Phát hiện trong notebook Task5: train sort relative_path chứa class folder rồi decode/cache, shuffle buffer 1024. Có thể dẫn đến batch lệch theo lớp. Đối chứng từ ImageNet với cùng seed, hai giai đoạn 10+8 epoch tối đa, LR, augmentation, batch, checkpoint, mapping, không đổi số mẫu. Thay đổi duy nhất chủ đích: trộn toàn bộ thứ tự metadata Train bằng seed 42 trước decode/cache; vẫn shuffle 1024 ảnh mỗi epoch. Val không thay thứ tự. Không gọi đây là full shuffle mỗi epoch. Có thể kiểm tra đa dạng lớp trên các cửa sổ 32 phần tử của thứ tự metadata trước/sau; không phải số lớp thực của batch sau tf.shuffle. Không mở rộng tuning hay class_weight.

Input: Task1/2 pinned, Task5 frozen/fine metrics (final revision 272865229d51efdc448de5b8c42dc9d6cfa7b9f8). Output: model_config, checkpoints, history, predictions, metrics, confusion, comparison, audit shuffle, checksum, revision riêng. Không overwrite Task5. Cùng budget tối đa, early stopping có thể làm số epoch thực khác; ghi nhận. Chọn best CNN theo Val Macro-F1 giữa cả hai frozen/fine Task5 và hai stage Task6A; tie giữ baseline Task5 hoặc stage đơn giản hơn theo thứ tự cố định. Nếu GPU hạn chế có thể bỏ đối chứng, ghi hạn chế và giữ Task5 fine. Một seed không chứng minh tính ổn định thống kê.

## 3. Task 6B – Ablation đặc trưng (bắt buộc)

Input NPZ Task4A fingerprint 79b8f1ee0bf07b018212, revision f21d848d0aa5090f43ff441bd1b33e557cf50176; chỉ Train/Val. Giữ full Train, cùng Val và class mapping, SVC RBF C=10, gamma='scale', không PCA, không class_weight; fit scaler chỉ trên Train. Chuẩn hóa theo nhóm và trọng số 1/sqrt(d) giữ như baseline. Gamma scale được tính từ vector mỗi cấu hình, do đó giá trị gamma thực có thể khác; ghi rõ, so sánh pipeline theo cùng quy tắc chứ không gọi là cố định gamma số học.

| ID | Đặc trưng | Chiều | Lý do |
|---|---|---:|---|
| A1 | HSV | 32 | Đóng góp màu |
| A2 | HOG | 1764 | Đóng góp gradient |
| A3 | FFT | 16 | Đóng góp phổ |
| A4 | HSV+HOG | 1796 | Mốc không FFT |
| A5 | HSV+HOG+FFT | 1812 | Dùng lại Task4 SVM, Macro-F1 32,26% |

A5-A4 là phép so sánh bổ sung FFT, không suy ra đóng góp độc lập tuyệt đối vì tương tác giữa nhóm và gamma. Không trích xuất lại ảnh. Chạy checkpoint từng cấu hình; có thể chạy từng cell nếu CPU giới hạn. Output ablation_metrics.csv, per-class metrics, validation predictions, model nếu muốn tái sử dụng cấu hình tốt nhất, plot, config, checksum. Chọn SVM tốt nhất dựa Macro-F1 Val; ưu tiên mô hình đơn giản nếu bằng điểm theo quy tắc đã định. Nếu A5 không tốt nhất vẫn báo cáo tất cả.

## 4. Task 6C – Robustness (bắt buộc nhưng giới hạn)

Chỉ sau khi chốt CNN và SVM bằng Validation. Plan gốc yêu cầu ít nhất 3 loại biến đổi, 2–3 mức. Đề xuất 3 loại × 2 mức + clean, trên cùng subset Test phân tầng cố định 20 ảnh/lớp (600 ảnh, seed 42, lấy từ manifest; nếu lớp không đủ thì báo lỗi hoặc chốt quy tắc trước đánh giá). Đây là đánh giá robustness subset, không thay thế Test đầy đủ Task7. Nếu tài nguyên đủ có thể dùng cả 5006 nhưng không cần thiết. Không chọn subset dựa mô hình hoặc kết quả. Lưu sample manifest và hash.

| Điều kiện | Mức nhẹ | Mức mạnh |
|---|---|---|
| Thiếu sáng | nhân 0,75 | nhân 0,5 |
| Gaussian noise | sigma 10 | sigma 20 (thang 0–255) |
| Gaussian blur | 3×3 | 7×7 |

Tạo biến đổi trên cùng ảnh RGB gốc đã resize 224 trước khi đưa vào từng pipeline, hoặc tốt hơn trên RGB gốc cho cả hai nhánh rồi resize như baseline; chốt cách thứ hai để không làm khác preprocessing HOG/FFT 128 trực tiếp. Dùng hàm resize Task2 và descriptor Task4A, CNN rescaling trong model. Dùng seed theo path cho noise, lưu tham số; cùng ảnh biến đổi cho cả hai mô hình. Clean subset dùng preprocessing chuẩn (không resize qua 224 trước HOG nếu baseline dùng resize trực tiếp 128). Không huấn luyện hoặc hiệu chỉnh trên Test, không dùng robustness để đổi mô hình; báo cáo độ giảm so với clean của chính subset, không lấy metric toàn Test/Val làm mẫu số. Đo accuracy, macro-F1, delta điểm %, vẽ line/bar và một vài ảnh minh họa. Không upload ảnh dataset nếu chưa có quyền.

Tùy chọn nếu còn thời gian: trên Validation riêng, so sánh có/không CLAHE hoặc Gaussian khi thiếu sáng/nhiễu, không làm trên Test để chọn phương pháp. Thêm class_weight là P2, bỏ nếu thiếu thời gian; ưu tiên Task7 và demo.

## 5. Task 7 bàn giao

Khóa model IDs, revisions, feature fingerprint, config, mapping, checksum, rule chọn mô hình trên Val trước khi dùng Test. Task7 đánh giá đầy đủ 5006 Test ảnh sạch, dùng cache NPZ với SVM/kNN và ảnh RGB CNN; tính macro metrics, top-3 nếu định nghĩa score xếp hạng rõ, confusion, lỗi và latency end-to-end cùng điều kiện nếu so tốc độ. Không điều chỉnh mô hình sau khi xem Test. Báo cáo pHash gần trùng chưa xác minh.

## 6. Kiến thức vấn đáp

- Ablation là gì? Bỏ/thêm một thành phần có kiểm soát để đo tác động thực tế; không phải cứ thêm đặc trưng là tốt.
- Vì sao dùng cùng split? Đảm bảo so sánh trên cùng mẫu; scaler chỉ fit Train.
- A5-A4 nói lên gì? Hiệu quả bổ sung FFT theo cấu hình đã thử, không chứng minh FFT tốt mọi bài toán.
- Vì sao shuffle trước decode/cache? Trộn toàn bộ metadata nhẹ hơn hàng GiB ảnh, giảm gom lớp; buffer tiếp tục trộn mỗi epoch.
- Vì sao không tune trên Test? Test là đánh giá cuối độc lập; sử dụng để chọn mô hình làm lệch kết quả.
- Robustness khác augmentation? Robustness đo chất lượng mô hình đã cố định trên biến đổi; augmentation tạo biến thiên trong huấn luyện.
- Vì sao clean subset riêng? Delta cần so trên cùng ảnh, tránh ảnh hưởng khác mẫu.
- Vì sao thử ánh sáng/nhiễu/mờ? Liên hệ Gamma/HSV, lọc không gian và tần số; làm mờ giảm chi tiết tần số cao, nhiễu thêm biến thiên.
- Nếu kết quả cải tiến âm? Báo cáo trung thực, giữ model Val tốt nhất, không thay đổi Test.
- 600 ảnh có thay cho 5006? Không, chỉ là subset robustness phân tầng; Task7 dùng full Test. Macro-F1 subset có biến động lấy mẫu.

## 7. Điều kiện hoàn thành

Task6A chạy một đối chứng hoặc ghi rõ bỏ vì tài nguyên; Task6B đủ A1–A5; khóa model trên Val; Task6C 3 loại × 2 mức và clean trên subset đã cố định. Có CSV, config, hình, báo cáo và checkpoint. Không mở rộng thêm nếu các điều kiện trên đã đạt.
