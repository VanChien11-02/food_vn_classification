# V1 · Task 5 — Huấn luyện MobileNetV2

[Mục lục báo cáo](../../bao_cao.md) · [task5-mobilenetv2](../../../notebooks/v1/task5-mobilenetv2.ipynb)

**Trạng thái:** Hoàn thành phạm vi Task 5 (frozen và fine-tuning). Kết quả là baseline Validation; chưa đánh giá Test. Điểm hạn chế về shuffle được chuyển sang thí nghiệm cải tiến Task 6A.

**Nguồn kiểm chứng:** Notebook [task5-mobilenetv2.ipynb](../../../notebooks/v1/task5-mobilenetv2.ipynb) người dùng chạy trên Kaggle, 14 cell, output lưu sẵn; đối chiếu [task4b-model-training.ipynb](../../../notebooks/v1/task4b-model-training.ipynb), [plan_task5_mobilenetv2.md](../../plans/v1/plan_task5_mobilenetv2.md) và module Task 2. Không chạy lại huấn luyện hay xác minh độc lập file remote. Các số liệu bên dưới là output thực tế, trừ những mục ghi rõ là tính toán hoặc đề xuất.

## 1. Mục tiêu và liên hệ môn học

Xây dựng nhánh Deep Learning nhận dạng 30 món ăn, so sánh bộ trích xuất pretrained cố định và fine-tuning, trên cùng manifest với HSV/HOG/FFT + SVM/kNN. CNN là kiến thức mở rộng; liên hệ Lecture 02 (RGB, lấy mẫu, độ phân giải), Lecture 03 (kernel, lọc không gian, tích chập/tương quan), và bài giới thiệu OpenCV (đọc ảnh, đổi màu, resize). Không đồng nhất CNN với lọc tần số ở Lecture 04.

Task 5 cung cấp minh chứng cho mục 1.3 kỹ thuật chính, 1.4 cải tiến, 2.2 thực nghiệm, 2.3 phân tích kết quả, 2.4 so sánh baseline, 2.5 đối chứng và 3.3 hình ảnh bảng biểu; không mặc định đạt toàn bộ điểm các mục này.

## 2. Input, output và các bước

| Bước | Vì sao thực hiện | Input | Output / kết quả |
|---|---|---|---|
| 5.1 | Dùng đúng dữ liệu đã chốt, không đưa ảnh loại trở lại | Manifest, mapping, module Task 2 | Train 17.527, Val 2.499, đủ 30 lớp, checksum đạt |
| 5.2 | Giới hạn RAM và chi phí đọc ảnh mỗi epoch | Path, class_id | tf.data, RGB uint8 224×224×3, one-hot 30, batch 32; 548/79 batch |
| 5.3 | Tăng biến thiên hình học và tương phản trong Train | Ảnh RGB | Flip ngang, rotation factor 0,05 (±18°), zoom 0,1, contrast 0,1; hình minh họa |
| 5.4 | Tận dụng đặc trưng ImageNet | MobileNetV2 pretrained | GAP 1280, Dropout 0,2, Dense 30 softmax |
| 5.5 | Thiết lập baseline khi backbone đóng băng | Train/Val, model | frozen_best.keras, best epoch 10 |
| 5.6 | Thích nghi với ảnh món ăn | Frozen best | fine_tuned_best.keras, best epoch 7 |
| 5.7 | So sánh trên cùng Val, chọn theo Macro-F1 | Hai checkpoint | Accuracy, Macro-F1, Macro-P/R, Top-3, confusion, dự đoán |
| 5.8 | Tái lập và bàn giao | Model, history, config, metrics | Upload HF kèm checksum, final revision |

Dữ liệu Task 1: 25.032 ảnh = 17.527 Train + 2.499 Val + 5.006 Test. Đã lọc SHA256 tối thiểu, chưa xác minh toàn bộ pHash. Task 5 không đọc ảnh Test để đánh giá hay chọn mô hình. Mapping dùng ID 0–29. TF 2.21.0, output liệt kê hai GPU vật lý, không có distributed strategy trong code nên không khẳng định huấn luyện đồng thời hai GPU. Seed 42 không bảo đảm tái lập tuyệt đối trên GPU.

## 3. Kiến trúc và nguyên lý

RGB uint8 → augmentation (chỉ training) → Rescaling(1/127.5, offset=-1) → MobileNetV2 include_top=False → feature map 7×7×1280 → GAP 1280 → Dropout 0.2 → Dense 30 softmax. Không chuẩn hóa lần nữa khi inference. OpenCV resize giữ cấu hình Task 2, không thêm CLAHE/Gaussian/Canny.

- Convolution thông thường: k² Cin Cout tham số (không bias); depthwise + pointwise: k² Cin + Cin Cout. Depthwise xử lý từng kênh; pointwise 1×1 trộn kênh. MobileNetV2 dùng inverted residual, expansion, depthwise, linear projection; skip khi kích thước phù hợp.
- CNN học trọng số kernel theo loss; bộ lọc Gaussian/Sobel Task 3 có kernel thiết kế trước. Các thư viện CNN thường thực hiện tương quan chéo, vẫn gọi là convolution.
- GAP trung bình các vị trí không gian của từng kênh; giảm số tham số so với flatten.
- Softmax p_i=exp(z_i)/sum_j exp(z_j). Categorical crossentropy = -log(p_true) với nhãn one-hot. Softmax chưa phải xác suất đã hiệu chỉnh.
- Transfer learning: tái sử dụng trọng số ImageNet. Frozen chỉ học head; fine-tune mở 30 layer cuối trừ BN, backbone gọi training=False để giữ thống kê BN. Compile lại sau thay trainable.

## 4. Cấu hình huấn luyện và kết quả

| Tham số | Frozen | Fine-tuning |
|---|---|---|
| Adam LR ban đầu | 0,001 | 0,00001 |
| Epoch tối đa / đã chạy | 10/10 | 8/8 |
| Trainable params | 38.430 | 1.549.150 (1.510.720 backbone + 38.430 head) |
| Tổng params (không tính optimizer) | 2.296.414 | 2.296.414 |
| Checkpoint best | Epoch 10 | Epoch 7 |
| Val loss ở checkpoint | 2,9756 | 1,6611 |
| Val Macro-F1 | 0,4278386088 | 0,5510800290 |
| Augmentation, batch, loss | Giống nhau, 32, categorical crossentropy | Giống frozen |

EarlyStopping patience=3, ReduceLROnPlateau patience=2, factor=0,3, checkpoint theo val_macro_f1. Fine-tuning LR giảm xuống 3e-6 từ epoch 6. Không class weight.

### Learning curve (từ console, số làm tròn)

| Epoch | Frozen train F1 | Frozen val F1 | Fine train F1 | Fine val F1 |
|---:|---:|---:|---:|---:|
|1|0,5449|0,1116|0,7192|0,4417|
|2|0,6872|0,2556|0,7547|0,4719|
|3|0,7399|0,3090|0,7765|0,4926|
|4|0,7645|0,3336|0,7867|0,4877|
|5|0,7818|0,3394|0,7891|0,4813|
|6|0,7888|0,3783|0,7328|0,5449|
|7|0,7941|0,3858|0,7395|0,5511|
|8|0,7980|0,3978|0,7465|0,5481|
|9|0,8083|0,3960|—|—|
|10|0,8114|0,4278|—|—|

Frozen train-val F1 gap 38,36 điểm % ở epoch 10; fine-tuned gap 18,84 điểm % tại epoch 7. Train metrics tích lũy trong lúc trọng số đang thay đổi, augmentation bật; Val chạy với checkpoint cuối epoch và augmentation tắt, nên không xem chênh lệch này là đo overfitting hoàn toàn thuần túy. Cần kiểm tra cả cách shuffle. Fine-tuning giảm Val loss và tăng F1; cải thiện xảy ra sau thêm epoch và cập nhật backbone, không cô lập tuyệt đối tác động của mở backbone khỏi thời gian huấn luyện thêm. Một lần chạy, chưa có độ lệch chuẩn nhiều seed. Không tăng epoch chỉ để có kết quả đẹp.

## 5. So sánh với Task 4 (Validation 2.499 ảnh)

| Model | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Top-3 | Đúng |
|---|---:|---:|---:|---:|---:|---:|
| kNN |17,33%|22,28%|16,78%|16,81%|—|433|
| SVM RBF |33,45%|33,02%|32,64%|32,26%|—|836|
| MobileNetV2 Frozen |42,82%|69,89%|44,94%|42,78%|70,15%|1070|
| MobileNetV2 Fine-tuned |54,90%|65,74%|56,92%|55,11%|79,03%|1372|

Frozen → fine-tuned: +12,08 điểm % Accuracy; +12,32 điểm % Macro-F1; +8,88 điểm % Top-3. Fine-tuned vượt SVM 22,85 điểm % Macro-F1. Precision macro giảm nhưng recall tăng và F1 tăng; một lớp được dự đoán ít có thể có precision cao song recall thấp. Macro-F1 tính F1 từng lớp rồi trung bình, không lấy harmonic mean của hai giá trị macro-P/R.

Top-3 cho biết nhãn thật có trong ba lớp xếp hạng đầu, không phải ba dự đoán đều đúng. SVM/kNN chưa có Top-3 trong output Task4, không điền số 0.

Thời gian predict Val (gồm pipeline input đã cache): frozen 5,9462 s, fine 5,8848 s (~2,38 và 2,35 ms/ảnh theo batch). Không đại diện latency một ảnh từ file; không so trực tiếp với SVM CPU trên vector. Console ghi epoch đầu frozen 695s, các epoch sau khoảng 33–34s; phù hợp chi phí lần đầu đọc/cache ảnh, không kết luận chính xác phần nào tốn bao nhiêu. Fine-tuning 37–46s/epoch. Tổng fit xấp xỉ 1000s + 309s theo thời lượng epoch làm tròn, không phải thời gian wall-clock toàn notebook. File *_training.json lưu số đo chính xác nhưng chưa đọc độc lập.

## 6. Nhận xét hình minh chứng

- Augmentation: bốn ảnh minh họa đầu tiên đều thuộc bánh bèo (theo thứ tự path), quan sát được lật, xoay, zoom, thay đổi tương phản; không cần nhận định đại diện 30 lớp. Kiểm tra augmentation(training=False) giữ ảnh đầu vào đã đạt.
- Confusion Matrix frozen: một số lớp ở cuối thứ tự nhãn như phở, nem chua, xôi xéo nổi bật; nhiều lớp bún/bánh canh bị dự đoán sang phở; nhiều lớp đầu có recall thấp.
- Fine-tuned: đường chéo rõ hơn ở bánh xèo, bánh chưng, bánh tét, bún đậu mắm tôm, cơm tấm, cao lầu. Bún bò Huế, bún mắm, bún riêu, bánh canh và hủ tiếu vẫn hay nhầm sang phở. Bánh đúc và bánh bột lọc còn yếu. Đây là nhận xét định tính từ ảnh matrix chuẩn hóa hàng, chưa có số đếm chính xác từng cặp; Task 7 dùng CSV để tính.
- Learning curves: Val F1 tăng theo hai giai đoạn; checkpoint fine epoch 7 cao hơn epoch 8. Không nối trục epoch của hai giai đoạn như cùng bắt đầu từ ImageNet; epoch fine 1 bắt đầu từ frozen best.

![Tăng cường dữ liệu Train](../../../images/v1/05-mobilenet/augmentation_examples.png)

*Tăng cường dữ liệu Train*

![MobileNetV2 khi đóng băng trọng số](../../../images/v1/05-mobilenet/frozen_confusion.png)

*MobileNetV2 khi đóng băng trọng số*

![MobileNetV2 sau tinh chỉnh](../../../images/v1/05-mobilenet/fine_tuned_confusion.png)

*MobileNetV2 sau tinh chỉnh*

![Đường học theo giai đoạn](../../../images/v1/05-mobilenet/learning_curves.png)

*Đường học theo giai đoạn*

![Loss và Accuracy theo epoch](../../../images/v1/05-mobilenet/task5_loss_accuracy.png)

*Loss và Accuracy theo epoch*


## 7. Phát hiện khi rà soát code: thứ tự Train và shuffle

Cell 5.1 sắp xếp `train` theo `relative_path`; module Task2 xác nhận path có dạng `Images/<split>/<class_name>/...`. Vì thế ảnh cùng lớp nằm liền nhau. Cell 5.2–5.3 decode rồi cache, sau đó chỉ `ds.shuffle(1024, seed=42, reshuffle_each_iteration=True)`. Buffer này nhỏ hơn nhiều so với 17.527 ảnh và gần bằng số ảnh của một lớp lớn. Không phải hoán vị ngẫu nhiên toàn tập: các batch đầu/cuối epoch có thể tập trung ở các lớp gần nhau trong thứ tự folder. Điều này có thể gây lệch gradient theo thứ tự và góp phần vào xu hướng dự đoán lớp cuối. Không phải data leakage, không phải lỗi gán nhãn đã xác nhận, và chưa chứng minh là nguyên nhân duy nhất của gap train-val.

Không nên tăng buffer lên toàn bộ Train sau decode một cách máy móc: 17.527×224×224×3 byte ≈2,46 GiB chỉ tính pixel uint8; overhead/batch/prefetch/cache khác còn tăng. Đề xuất Task 6A: hoán vị danh sách đường dẫn Train bằng seed cố định trước decode/cache, giữ shuffle buffer 1024 và reshuffle mỗi epoch. Val giữ nguyên thứ tự. Như vậy cache vẫn tái sử dụng và tập Train đã được trộn lớp toàn cục trước bước shuffle cục bộ. Đây không phải hoán vị toàn bộ mỗi epoch; là giải pháp chi phí thấp.

Đối chứng công bằng: chạy lại frozen 10 + fine 8 từ ImageNet với cùng cấu hình và seed, chỉ thay thứ tự Train; giữ kết quả Task5 cũ, không overwrite. Chọn theo Macro-F1 Val. Nếu không đủ GPU có thể giữ baseline hiện tại, báo cáo hạn chế; không buộc chạy lặp nhiều lần. Không dùng Test để quyết định. Nếu tăng kết quả thì kết luận cải tiến có lợi trong một lần chạy, không khẳng định quan hệ nhân quả tuyệt đối do stochastic training.

## 8. Artifact bàn giao

Repo `vchiendev/food_vn_classification`, cache key `dd1a08753f303050e45f`, run ID `b7985ef10cef`.
- Task1 revision `221599cf222c9d2469d238e9fb0b39e017162604`.
- Task2 revision `7c2d70946feafc7cc26106607eaa8ef14a225e13`.
- Frozen revision `8bde4720f2e618ee70459486a52584dda5844525`.
- Final revision `272865229d51efdc448de5b8c42dc9d6cfa7b9f8`.
- Path `task5_outputs/dd1a08753f303050e45f/mobilenetv2_v1/b7985ef10cef/`.
- [Thư mục final](https://huggingface.co/vchiendev/food_vn_classification/tree/272865229d51efdc448de5b8c42dc9d6cfa7b9f8/task5_outputs/dd1a08753f303050e45f/mobilenetv2_v1/b7985ef10cef).

Mỗi stage frozen/fine_tuned: `*_best.keras`, `*_history.csv`, `*_training.json`, `*_metrics.json`, `*_predictions.csv`, `*_report.json`, `*_confusion.csv/png`. File chung: `model_config.json`, `class_mapping.json`, `data_pipeline.py`, `validation_comparison.csv`, `learning_curves.png`, `task5_summary.json`, `frozen_checksums.json`, `final_checksums.json`. Notebook báo TASK 5 PASSED, best fine_tuned. Ảnh augmentation lưu local, không upload theo code. Chọn fine_tuned làm CNN baseline trước Task6A. Task7/8 sẽ nạp checkpoint theo revision cố định và kiểm tra checksum, input RGB uint8 resize 224, mapping đúng; không scale lần nữa.

## 9. Hạn chế và điều kiện đóng Task 5

Đã chạy đúng hai giai đoạn, đủ số lượng Train/Val, kiểm tra checksum, lưu checkpoint và metrics. Chưa có kết quả Test; gần trùng pHash chưa xác minh; khác biệt distribution và shuffle có thể ảnh hưởng. Một seed, một backbone, không calibration, không thử nhiều hyperparameter. Không so latency khác phần cứng. Chưa chạy lại độc lập hay tải artifact remote. Hai cảnh báo JPEG không gây lỗi giải mã. Task 5 đóng theo phạm vi đã chốt, thí nghiệm shuffle là cải tiến Task 6 chứ không làm mất giá trị baseline.

## 10. Kiến thức vấn đáp cần nắm

1. **CNN khác đặc trưng thủ công?** CNN học kernel theo loss; HSV/HOG/FFT mô tả bằng quy tắc cố định.
2. **Convolution và correlation?** Convolution lật kernel; correlation không. CNN thường dùng correlation nhưng trọng số được học.
3. **Vì sao MobileNetV2?** Nhẹ, pretrained, phù hợp GPU có hạn và demo; chưa khẳng định tối ưu mọi backbone.
4. **Depthwise convolution?** Lọc từng kênh riêng, giảm chi phí.
5. **Pointwise convolution?** Kernel 1×1 kết hợp thông tin các kênh.
6. **Inverted residual?** Mở rộng kênh, depthwise, chiếu tuyến tính về bottleneck; residual khi shape phù hợp.
7. **GAP?** Trung bình feature map theo không gian, tạo 1280 chiều và giảm tham số head.
8. **Transfer learning?** Tái sử dụng trọng số từ bài toán ImageNet.
9. **Frozen?** Backbone cố định, chỉ head 38.430 tham số được học.
10. **Fine-tuning?** Cập nhật một phần backbone với LR nhỏ, khởi đầu từ frozen tốt nhất.
11. **Vì sao giữ BN frozen?** Giữ thống kê pretrained, tránh lệch thống kê do batch nhỏ hoặc dữ liệu mới; không bảo đảm luôn tốt hơn.
12. **Vì sao compile lại?** Để optimizer/training graph nhận đúng tập trọng số trainable mới.
13. **Vì sao [-1,1]?** Quy ước đầu vào MobileNetV2 pretrained, rescaling đã có trong model.
14. **Augmentation có dùng Val/Test?** Không trong đánh giá chuẩn; corruption kiểm thử robustness là thí nghiệm riêng.
15. **Dropout?** Tắt ngẫu nhiên một phần activation khi training nhằm regularization; inference tắt dropout.
16. **Softmax có phải confidence đã hiệu chỉnh?** Không; chỉ score chuẩn hóa tổng bằng 1, calibration cần thực nghiệm riêng.
17. **Categorical crossentropy?** Đo -log score của lớp thật khi nhãn one-hot.
18. **Macro-F1?** Trung bình F1 các lớp, mỗi lớp trọng số bằng nhau; chọn checkpoint theo metric này.
19. **Top-3?** Lớp thật xuất hiện trong ba score cao nhất.
20. **Fine-tuning tăng bao nhiêu?** Macro-F1 42,78% → 55,11%, +12,32 điểm phần trăm trên Val.
21. **Tại sao giữ checkpoint epoch 7?** Val F1 cao nhất ở đó; epoch 8 giảm nhẹ.
22. **Train/Val gap có chứng minh overfitting không?** Là dấu hiệu nhưng cần xét metric training, augmentation, distribution, cách shuffle.
23. **Shuffle buffer 1024 có trộn toàn bộ tập?** Không. Path đã xếp theo lớp nên batch có thể tập trung một vài lớp; trộn path trước decode/cache là cải tiến đề xuất.
24. **Vì sao không shuffle toàn ảnh bằng buffer lớn?** Ảnh decoded tốn RAM; trộn metadata rẻ hơn, giữ cache.
25. **Vì sao giữ nguyên Val?** So sánh trực tiếp các cấu hình; Test chưa dùng để lựa chọn.
26. **Tại sao CNN nhầm nhiều món bún thành phở?** Hình ảnh cho thấy xu hướng; nguyên liệu tương đồng và thứ tự train là giả thuyết, cần đối chứng.
27. **Tốc độ dự đoán có bao gồm đọc ảnh từ ổ đĩa?** Số đo Task5 dùng pipeline Val đã cache, không đại diện end-to-end latency ảnh đơn.
28. **Vì sao không dùng NPZ của Task4 cho CNN?** Mạng cần ảnh RGB để học đặc trưng, NPZ là vector thủ công cho classifier truyền thống.
29. **Tại sao giữ cả hai checkpoint?** Đối chứng frozen/fine-tuned, chọn cấu hình, tái lập và phục vụ báo cáo.
30. **Nếu cải tiến shuffle không tốt hơn?** Giữ model Val tốt nhất theo quy tắc đã chốt, ghi cả kết quả không cải thiện, không chọn dựa Test.

---

[← Task 4](task4_classical.md) · [Task 6 →](task6_experiments.md) · [Mục lục báo cáo](../../bao_cao.md)
