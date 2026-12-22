# Nhận dạng món ăn Việt Nam từ ảnh

Một ảnh có thể chứa cả tô phở, rau và nước chấm. Đồ án yêu cầu chọn **một món chính trong 30 lớp** cho toàn ảnh. Nếu ảnh nằm ngoài 30 lớp, mô hình vẫn có thể trả về một tên món với điểm cao. Ứng dụng không đếm món, khoanh vùng nguyên liệu hay cân khẩu phần.

[Sơ đồ tổng thể](#tong-the) · [Sơ đồ chi tiết](#chi-tiet) · [Đọc theo một ảnh](#anh) · [Các Task V1](#v1) · [Các Task V2](#v2) · [Đọc kết quả](#ket-qua) · [Chạy thử bằng Python](#chay-thu)

<a name="tong-the"></a>

## Sơ đồ tổng thể từ ảnh đầu vào đến kết quả

![Năm bước nhận dạng món ăn gồm ảnh đầu vào, tiền xử lý, trích đặc trưng, nhận dạng và kết quả đầu ra](../images/pipeline_tong_the.png)

[Phóng to sơ đồ tổng thể (SVG)](../images/pipeline_tong_the.svg)

Đọc từ trái sang phải và theo **một trong hai nhánh** ở bước 2–4. Nhánh trên dùng MobileNetV2 để học đặc trưng từ ảnh RGB. Nhánh dưới tính đặc trưng màu sắc, hướng biên và tần số rồi đưa vào SVM. Cả hai đều xử lý toàn ảnh nên không cần phân đoạn riêng vùng món ăn. Cột cuối minh họa kết quả của MobileNetV2 V2 trên ảnh phở bò.

<a name="chi-tiet"></a>

## Sơ đồ chi tiết từ huấn luyện đến chạy thử

![Sơ đồ từ dữ liệu đến mô hình, nhận dạng một ảnh và so sánh bộ lọc](../images/pipeline.png)

[Phóng to sơ đồ chi tiết (SVG)](../images/pipeline.svg) · [Xem báo cáo chi tiết từng Task](bao_cao.md)

Đọc sơ đồ từ trên xuống. **Phần 01** diễn ra trên Kaggle để tạo mô hình. **Phần 02** là công việc ứng dụng làm khi bạn tải một ảnh. **Phần 03** chỉ chạy khi bạn chọn một phương pháp trong mục *Thử tiền xử lý ảnh*. Khi mở demo, bạn có thể đi thẳng tới phần 02 vì đã có mô hình huấn luyện sẵn.

<a name="anh"></a>

## 1. Theo dấu một ảnh từ lúc tải lên đến lúc thấy tên món

Mở [ảnh phở bò](../samples/ph%E1%BB%9F%20b%C3%B2.jpg) và chọn **MobileNetV2 V2 (Fine-tune 15)** để theo đúng ví dụ dưới đây. Khi mới mở ứng dụng, mô hình mặc định là CNN V1.

| Bước | Vị trí trong mã | Dữ liệu đi qua |
|---|---|---|
| Nhận ảnh | [app.py](../food_vn_app/app.py) → `main()` | Streamlit nhận tệp JPG/PNG hoặc ảnh camera và đọc thành chuỗi byte. |
| Kiểm tra và giải mã | [image_tools.py](../food_vn_app/image_tools.py) → `read_rgb_image()` | Kiểm tra định dạng, dung lượng tối đa 10 MB và giới hạn 20 triệu pixel. OpenCV giải mã BGR rồi đổi sang RGB. Ảnh mẫu có dạng `(4032, 3024, 3)` theo thứ tự cao, rộng, kênh. |
| Quản lý phiên | [ui_state.py](../food_vn_app/ui_state.py) → `ImageSession.set_image()` | Tính mã băm của nội dung ảnh. Khi ảnh đổi, xóa dự đoán và ảnh trung gian cũ. Trên cùng ảnh, có thể dùng lại kết quả đã tính cho từng mô hình. |
| Nạp mô hình | [inference.py](../food_vn_app/inference.py) → `load_model()` | Lấy đúng phiên bản từ bộ nhớ đệm hoặc tải về, kiểm tra SHA-256 và thứ tự 30 nhãn. Bảng nhãn giúp đổi vị trí trong vector số về đúng tên món. |
| Dự đoán | [inference.py](../food_vn_app/inference.py) → `predict()` | Tùy lựa chọn, chạy CNN hoặc SVM. Hàm trả về nhãn chính, Top 3, loại điểm và điểm của cả 30 lớp. |
| Hiển thị | [app.py](../food_vn_app/app.py) → `show_result()`, `show_nutrition()` | Đổi `Pho` thành “Phở” để hiển thị. Dùng khóa `Pho` để tra [nutrition.csv](../food_vn_app/data/nutrition.csv). Khẩu phần tham khảo trong bảng có thể khác khẩu phần thực tế. |

### Nhánh CNN học cách nhìn ảnh

1. [`resize_rgb()`](../food_vn_app/pipeline.py) đưa ảnh về 224 × 224. Khi thu nhỏ dùng `INTER_AREA`, khi một chiều cần phóng lớn dùng `INTER_LINEAR`. Thay đổi trực tiếp cả hai chiều có thể làm bát tròn trông hơi méo.
2. `batch = resize_rgb(rgb, CNN_SIZE)[None, ...]` thêm chiều đầu tiên cho số ảnh. Mạng nhận `(1, 224, 224, 3)`. Mảng vẫn là `uint8`, giá trị từ 0 đến 255.
3. Trong mạng, `Rescaling(1/127.5, offset=-1)` đưa các giá trị về khoảng [−1, 1]. Nếu chia 255 thêm một lần trước khi gọi mạng, ảnh sẽ sai thang giá trị mà mô hình đã học.
4. MobileNetV2 trích đặc trưng, `GlobalAveragePooling2D` lấy trung bình theo không gian và lớp `Dense` với Softmax tạo 30 điểm có tổng gần 1. `training=False` tắt tăng cường ngẫu nhiên và Dropout ở lúc dự đoán.
5. `argmax()` chọn vị trí có điểm cao nhất. Ở ví dụ này Phở đạt 49,02% và Bún bò Huế đạt 48,24%. Phở đứng đầu vì cao hơn khoảng 0,78 điểm phần trăm, dù điểm dưới 50%.

### Nhánh SVM dùng ba nhóm đặc trưng do nhóm thiết kế

Đọc [`extract_rgb()` trong pipeline.py](../food_vn_app/pipeline.py). Hàm tạo hai kích thước **trực tiếp từ ảnh gốc**. Ảnh 128 × 128 không đi qua bước trung gian 224 × 224.

| Hàm | Đầu vào | Cách biểu diễn | Số giá trị |
|---|---|---|---:|
| `hsv_descriptor()` | RGB 224 × 224 | Đổi sang HSV, đếm phân bố sắc độ, độ bão hòa và độ sáng với 16 + 8 + 8 khoảng. Hai ảnh có bố cục rất khác vẫn có thể có màu giống nhau. | 32 |
| `hog_descriptor()` | Xám 128 × 128 | Đếm hướng biến thiên sáng tối. Có 8 × 8 ô, mỗi ô 16 × 16 pixel. Khối 2 × 2 ô trượt qua 7 × 7 vị trí, mỗi ô có 9 hướng. | 7 × 7 × 4 × 9 = 1.764 |
| `fft_descriptor()` | Xám 128 × 128 | Trừ trung bình, nhân cửa sổ Hann, biến đổi Fourier và lấy trung bình biên độ log trên 16 vành tần số. Mô tả độ thô mịn của kết cấu. | 16 |

`np.concatenate` ghép đúng thứ tự HSV → HOG → FFT được **1.812 giá trị**. Pipeline lưu trong tệp `.joblib` chuẩn hóa bằng thống kê học từ Train, nhân trọng số từng nhóm theo `1/√d` với `d` là số chiều của nhóm, rồi đưa vào SVM dùng kernel RBF.

SVM lấy nhãn chính từ `predict()`. Ứng dụng xếp Top 3 bằng `decision_function()` theo điểm OVR. Điểm này không phải xác suất nên không thể so trực tiếp với phần trăm Softmax. Nếu hai cách xếp hạng khác nhau, thông tin dinh dưỡng vẫn theo nhãn chính.

### Ba vị trí dễ nhầm trên giao diện

| Vị trí | Điều thực sự xảy ra |
|---|---|
| Dự đoán chính | Chạy mô hình người dùng chọn trên ảnh gốc qua đúng bước chuẩn bị đầu vào của mô hình đó. |
| Tab **Xử lý ảnh** | `processing_views()` tạo 12 hình minh họa. Chẳng hạn Sobel, Canny và phổ FFT giúp quan sát tín hiệu. Ứng dụng không xếp 12 phép biến đổi thành một chuỗi để đưa vào CNN. |
| **Thử tiền xử lý ảnh** | `show_experiment()` dùng riêng CNN V2 cho cả hai cột. Nếu đang chọn SVM hoặc CNN V1 ở trên, hãy so hai cột trong phần thử nghiệm với nhau. Kết quả chính và dinh dưỡng vẫn giữ nguyên. |

<a name="v1"></a>

## 2. V1 xây dựng phương pháp ban đầu

V1 bắt đầu từ 30VNFoods. Mỗi hàng dưới đây nối một việc cần làm với notebook chứa mã nguồn và báo cáo giải thích kết quả. Trong notebook, dùng chức năng tìm kiếm để tới tên hàm hoặc từ khóa ghi trong bảng.

| Task và mã nguồn | Việc cần hiểu trong code | Kết quả dùng ở đâu |
|---|---|---|
| **1** · [Notebook gốc](../notebooks/v1/task1/xu-ly-anh.ipynb) · [Khảo sát](../notebooks/v1/task1/task1_huggingface_checkpoint.ipynb) · [Bổ sung](../notebooks/v1/task1/task1_bo_sung_huggingface.ipynb) | `show_samples()` xem ảnh theo lớp. SHA-256 phát hiện tệp trùng byte. pHash tìm ảnh trông gần giống để rà soát. Hai ảnh gần giống có thể vẫn là hai ảnh khác nhau. | [Báo cáo 1](reports/v1/task1_dataset.md) ghi nhận loại 104 ảnh trong 25.136 ảnh gốc. Còn 25.032 ảnh. Bảng kê đường dẫn, nhãn và tập dữ liệu được dùng lại ở các bước sau. |
| **2** · [Pipeline](../notebooks/v1/task2-data-pipeline.ipynb) | `load_manifest()`, `attach_paths()` và `split_manifest()` nối bảng kê với tệp ảnh, giữ nguyên cách chia tập. `read_rgb()` và `resize_rgb()` thống nhất cách đọc ảnh. | [Báo cáo 2](reports/v1/task2_pipeline.md) mô tả đầu vào dùng chung, giúp so sánh công bằng giữa các mô hình. |
| **3** · [Tiền xử lý](../notebooks/v1/task3-image-preprocessing.ipynb) | Đọc `enhance_value()`, `smooth()`, `sobel()`, `canny()` và `fft_spectrum()` để quan sát thay đổi về ánh sáng, nhiễu, biên và tần số. | [Báo cáo 3](reports/v1/task3_preprocessing.md) giải thích hình trước/sau. V2 Task 4B mới đo trực tiếp mức thay đổi dự đoán khi áp từng bộ lọc. |
| **4A** · [Trích đặc trưng](../notebooks/v1/task4a-feature-extraction.ipynb) | `extract_split()` chuyển mỗi ảnh thành ba nhóm số. `validate_cache()` kiểm tra dữ liệu đã lưu để tránh trích lại hoặc ghép sai nhãn. | Ma trận đặc trưng cho [Task 4B V1](reports/v1/task4_classical.md). |
| **4B** · [Huấn luyện truyền thống](../notebooks/v1/task4b-model-training.ipynb) | `make_preprocessor()`, `make_svm()`, `make_knn()` tạo hai bộ phân loại từ cùng đặc trưng. kNN xét 5 hàng xóm gần nhất, SVM tìm ranh giới phân lớp. | [Báo cáo 4](reports/v1/task4_classical.md) dùng kNN làm đối chứng. SVM A5 được đưa vào ứng dụng. |
| **5** · [MobileNetV2](../notebooks/v1/task5-mobilenetv2.ipynb) | `build_model()` dùng trọng số ImageNet. `train_stage()` huấn luyện đầu phân loại trước, sau đó tinh chỉnh một phần mạng. | [Báo cáo 5](reports/v1/task5_mobilenet.md) ghi Macro-F1 Validation 55,11% sau tinh chỉnh, dẫn tới câu hỏi về thứ tự dữ liệu. |
| **6A** · [Xáo trộn](../notebooks/v1/task6a-shuffle-ablation.ipynb) | `window_diversity()` kiểm tra mức đa dạng nhãn. Nếu đường dẫn đã xếp theo lớp, bộ đệm 1.024 ảnh có thể còn nhiều ảnh cùng món. Nhóm trộn toàn danh sách trước khi giải mã rồi huấn luyện lại. | [Báo cáo 6A](reports/v1/task6_experiments.md#task6a) ghi Macro-F1 Validation 73,86%. Đây là CNN V1 dùng trong ứng dụng. |
| **6B** · [Loại từng nhóm đặc trưng](../notebooks/v1/task6b-feature-ablation.ipynb) | `experiment()` thử A1 HSV, A2 HOG, A3 FFT, A4 HSV + HOG và A5 đủ ba nhóm. | [Báo cáo 6B](reports/v1/task6_experiments.md#task6b) cho thấy Macro-F1 Validation tăng từ 28,20% ở A4 lên 32,26% ở A5. |
| **6C** · [Kiểm tra độ bền](../notebooks/v1/task6c-robustness.ipynb) | `degrade()` tạo ảnh tối, nhiễu hoặc mờ. `run_condition()` chạy từng điều kiện trên cùng 600 ảnh Test. | [Báo cáo 6C](reports/v1/task6_experiments.md#task6c) cho thấy khi giảm cường độ còn một nửa, Macro-F1 của SVM giảm từ 32,52% xuống 5,81%, CNN từ 72,89% xuống 67,21%. |
| **7** · [Đánh giá cuối](../notebooks/v1/task7-final-evaluation.ipynb) | `cached_predictions()` dùng đặc trưng đã lưu cho mô hình truyền thống. CNN đọc ảnh. So sánh trên cùng 5.006 ảnh Test, xem thêm các cặp món thường nhầm. | [Báo cáo 7](reports/v1/task7_evaluation.md) là mốc đối chiếu cho V2. |
| **8** · [Streamlit](../food_vn_app/app.py) | `main()` nối thao tác chọn ảnh, nạp mô hình, dự đoán, hiển thị và tra dinh dưỡng. | [Báo cáo 8](reports/v1/task8_demo.md) ghi quá trình nghiệm thu demo V1. |

**Giới hạn khi chạy lại Task 1.** [Báo cáo V1](reports/v1/task1_dataset.md) có nhắc tới notebook chốt SHA-256 riêng. Tệp đó chưa có trong thư mục dự án. Để tái lập đúng các tập, dùng bảng kê đã chốt theo hướng dẫn Task 2. Có thể xem [các bảng ảnh trùng](../results/v1/duplicates/) để hiểu bước làm sạch.

<a name="v2"></a>

## 3. V2 thay đổi những gì?

V2 kế thừa V1. **Task 4B của V1** huấn luyện SVM và kNN. **Task 4B của V2** giữ nguyên CNN đã huấn luyện rồi thay đầu vào để đo tác động của bộ lọc.

### Task 1 và 2 · Thêm ảnh, giữ mốc so sánh

| Tập | V1 | V2 | Câu hỏi mà tập này trả lời |
|---|---:|---:|---|
| Train | 17.527 | 17.796 | Mô hình học từ những ví dụ nào? |
| Validation | 2.499 | 2.499 | Cấu hình và bộ trọng số nào được giữ lại? |
| Test | 5.006 | 5.006 | Mô hình đã chốt dự đoán đúng bao nhiêu ảnh trên cùng mốc đánh giá? |
| Tổng | 25.032 | 25.301 | V2 có thêm 269 ảnh ở Train. |

**[Task 1 · Notebook](../notebooks/v2/task1-dataset.ipynb) · [Báo cáo](reports/v2/task1_dataset.md).** `target()` quy tên nhãn về 30 món, `accept_candidate()` kiểm tra ứng viên. Nhóm lọc ảnh trùng byte và loại ứng viên gần trùng khi khoảng cách Hamming của pHash không quá 4. Với StreetFood, chỉ giữ ảnh có một loại nhãn hợp lệ. Sau lọc, Combined đóng góp 210 ảnh và StreetFood đóng góp 59 ảnh. `build_bundle()` đóng gói dữ liệu bổ sung kèm bảng kê. Bộ lọc tự động có thể bỏ sót ảnh gần trùng.

**[Task 2 · Notebook](../notebooks/v2/task2-data-pipeline-v2.ipynb) · [Báo cáo](reports/v2/task2_pipeline.md).** Notebook ghi module `data_pipeline_v2.py` trong môi trường Kaggle rồi nhập dưới tên `dp`. `dp.restore_v2()` ghép dữ liệu gốc với phần bổ sung và kiểm tra phiên bản. Với một ảnh, `dp.cnn_input(rgb)` trả RGB 224 × 224 × 3, còn `dp.svm_input(rgb)` trả 1.812 số. Bài kiểm tra đầu vào dùng 269 ảnh mới và 30 ảnh cũ.

### Task 3 · Huấn luyện và chọn trọng số

**[3A · CNN](../notebooks/v2/task3a-mobilenetv2-v2.ipynb).** `make_ds()` chuẩn bị các lô 32 ảnh. Khi huấn luyện, mạng có thể lật ngang, xoay, phóng thu và đổi tương phản. Giai đoạn đầu giữ cố định MobileNetV2 đã học từ ImageNet để học lớp phân loại 30 món. Sau đó nhóm cho phép một phần mạng thay đổi để thích nghi với ảnh món Việt.

**[3B · SVM](../notebooks/v2/task3b-svm-v2.ipynb).** `make_features()` kết hợp đặc trưng đã lưu với đặc trưng của ảnh bổ sung. `ColumnTransformer` chuẩn hóa từng nhóm, `SVC(C=10.0, kernel='rbf', gamma='scale')` phân lớp. Pipeline đã khớp dữ liệu Train được lưu để ứng dụng áp dụng lại đúng cách biến đổi đó.

**[3C · Fine-tune 15](../notebooks/v2/task3c-finetune15-v2.ipynb).** Hai lần thử bắt đầu từ cùng bộ trọng số tốt nhất của giai đoạn đóng băng. Tên “15” là **giới hạn số epoch tinh chỉnh**. Cả hai cấu hình đều xét 30 lớp cuối của mạng nền và giữ cố định BatchNormalization.

| Giai đoạn | Giới hạn epoch | Adam learning rate | Macro-F1 Validation |
|---|---:|---:|---:|
| Đóng băng mạng nền | 10 | 0,001 | 67,37% |
| Tinh chỉnh ban đầu | 8 | 0,00001 | 73,28% |
| Tinh chỉnh mở rộng | 15 | 0,00001 | 73,68% |

`ModelCheckpoint` giữ trọng số có `val_macro_f1` tốt nhất. `EarlyStopping` có thể dừng sớm. Không cộng 8 và 15 thành 23 epoch liên tiếp. Xem [đường học của hai lần tinh chỉnh](../images/v2/03-training/fine_tuned_15_curves.png) và [báo cáo Task 3](reports/v2/task3_training.md).

### Task 4 · Đánh giá mô hình đã chốt

Trong [notebook Task 4](../notebooks/v2/task4-evaluation-v2.ipynb), `cnn_scores()` và `svm_scores()` tính điểm từng ảnh. `metrics()` đối chiếu dự đoán với nhãn thật. `write_results()` lưu kết quả để phân tích. Ngoài Test đủ 5.006 ảnh, nhóm dùng 600 ảnh để so sánh trước và sau làm mờ Gaussian 7 × 7, σ = 2. Accuracy giảm 0,83 điểm phần trăm với CNN và 10,83 với SVM. Kết quả chỉ áp dụng cho điều kiện làm mờ đã thử. [Xem báo cáo và ma trận nhầm lẫn](reports/v2/task4_evaluation.md).

### Task 4B · Tách ảnh hưởng của bộ lọc khỏi ảnh hưởng của mô hình

Mở [notebook Task 4B](../notebooks/v2/task4b-preprocessing-extended-v2.ipynb) tại `preprocess()`, sau đó đối chiếu với [`task4b_image()`](../food_vn_app/image_tools.py). Mỗi phương pháp bắt đầu bằng **cùng ảnh RGB đã resize**. Khi chuyển từ Gamma sang Median, ứng dụng quay lại RGB rồi mới lọc Median.

| Mã | Phép biến đổi riêng cho từng ảnh | Accuracy trên 2.499 ảnh Validation |
|---|---|---:|
| P0 | RGB giữ nguyên sau resize | 73,51% |
| P1 | CLAHE trên kênh sáng V, giới hạn 2, lưới 8 × 8 | 69,91% |
| P2 | Chuyển xám, Gaussian 3 × 3, Canny 50/150, nhân ba kênh | 2,60% |
| P3 | Gamma 0,8 trên kênh V để nâng các mức sáng trung gian | 73,27% |
| P4 | Unsharp trên V, cộng lại chi tiết sau lọc thông thấp bằng FFT | 69,91% |
| P5 | Median 3 × 3 trên từng kênh RGB | 64,91% |

Canny giữ đường biên nhưng làm mất phần lớn thông tin màu và kết cấu mà CNN đã học trên ảnh tự nhiên. Đây là một cách giải thích cho kết quả thấp của P2 với mô hình này.

**Vì sao có món tốt hơn nhưng Accuracy chung lại giảm?** Gamma tăng Recall của bánh khọt 7,23 điểm phần trăm. Trên toàn tập, Gamma sửa đúng 58 ảnh nhưng làm sai 64 ảnh vốn đúng. Tổng số đúng giảm 6, tương ứng `(58 − 64) / 2499 × 100 ≈ −0,24` điểm phần trăm. [Báo cáo 4B](reports/v2/task4b_preprocessing.md) có bảng chuyển đổi và [biểu đồ theo phương pháp](../images/v2/04b-preprocessing/paired_transitions.png).

### Task 5 · Đưa mô hình vào ứng dụng

[`show_experiment()`](../food_vn_app/app.py) luôn dùng mã mô hình `cnn_v2`. Tên lớp để theo dõi là `truth or before.class_name`. Nếu người dùng chọn món thật, ứng dụng theo dõi điểm của món đó và kiểm tra Top 1 đúng hay sai. Nếu chưa chọn, ứng dụng theo dõi nhãn đứng đầu của ảnh RGB. Trường `scores` giữ đủ 30 điểm nên có thể so sánh cùng một món ngay cả khi nó rời Top 3.

[Hướng dẫn chạy Streamlit](../food_vn_app/README.md) · [Báo cáo Task 5](reports/v2/task5_demo.md) · [Kế hoạch V2](plans/v2/PLAN.md)

<a name="ket-qua"></a>

## 4. Đọc đúng các con số khi trình bày

| Mô hình | Đúng trên 5.006 ảnh Test | Accuracy | Macro-F1 | Top 3 |
|---|---:|---:|---:|---:|
| SVM A5 V1 | 1.615 | 32,26% | 31,05% | 53,12% |
| SVM A5 V2 | 1.618 | 32,32% | 31,28% | 53,52% |
| MobileNetV2 V1 | 3.645 | 72,81% | 73,20% | 89,29% |
| MobileNetV2 V2 | 3.659 | 73,09% | 73,62% | 89,81% |

- **Accuracy** đếm số ảnh có nhãn chính đúng chia tổng số ảnh. **Top 3** đếm ảnh có nhãn thật thuộc ba dự đoán đầu.
- **Precision của Phở** trả lời “Trong các ảnh bị gọi là Phở, bao nhiêu ảnh thật sự là phở?”. **Recall của Phở** trả lời “Trong các ảnh phở thật, mô hình nhận ra bao nhiêu?”.
- **F1** của một món là trung bình điều hòa của Precision và Recall. **Macro-F1** lấy trung bình F1 của 30 món, nên mỗi món có cùng trọng số dù số ảnh khác nhau.
- Trong **ma trận nhầm lẫn**, đọc theo hàng của nhãn thật. Ô trên đường chéo là nhận đúng. Ô hàng Phở, cột Bún bò Huế là ảnh phở bị gọi nhầm thành bún bò Huế.

**Vì sao mặc định là V1?** Nhóm chọn theo Macro-F1 trên Validation. V1 đạt 73,86%, V2 đạt 73,68%. Trên Test, V2 đúng thêm 14 ảnh, tương đương khoảng 0,28 điểm phần trăm Accuracy. Tập Test đã được dùng để đánh giá cả hai phiên bản nên giữ riêng vai trò đánh giá. Chênh lệch nhỏ này chưa đủ để khẳng định riêng việc thêm ảnh là nguyên nhân.

<a name="chay-thu"></a>

## 5. Tự chạy lại ví dụ phở bò

Mở PowerShell tại thư mục gốc dự án. Dùng môi trường đã cài theo [README ứng dụng](../food_vn_app/README.md). Lần đầu nạp CNN V2 có thể cần mạng để tải trọng số. Đoạn sau gọi trực tiếp các hàm mà Streamlit đang dùng. Không cần huấn luyện lại hay tải trọn dataset.

```powershell
@'
from pathlib import Path
from food_vn_app.image_tools import read_rgb_image, task4b_image
from food_vn_app.inference import load_model, predict
from food_vn_app.pipeline import resize_rgb, extract_rgb

photo = Path("samples/ph\u1edf b\u00f2.jpg")
rgb = read_rgb_image(photo.read_bytes())
print("RGB:", rgb.shape)
print("SVM:", {name: x.size for name, x in extract_rgb(rgb).items()})

model = load_model("cnn_v2")
original = resize_rgb(rgb, 224)
for method in ("rgb", "gamma", "median"):
    image = original if method == "rgb" else task4b_image(original, method)
    result = predict("cnn_v2", model, image)
    print(method, result.class_name, f"Pho = {result.scores['Pho']:.2%}")
'@ | & .\food_vn_app\.venv\Scripts\python.exe -X utf8 -
```

Đường dẫn trong mã dùng mã Unicode để PowerShell đọc đúng tên tệp `phở bò.jpg`. Có thể thay bằng đường dẫn tới ảnh khác và đổi `'Pho'` thành khóa tương ứng trong cột `class_name` của [bảng dinh dưỡng](../food_vn_app/data/nutrition.csv).

| Đầu vào CNN V2 | Nhãn chính | Điểm của Phở | Nếu món thật là phở |
|---|---|---:|---|
| RGB gốc | Phở | 49,02% | Đúng |
| Gamma 0,8 | Bún bò Huế | 46,41% | Sai |
| Median 3 × 3 | Phở | 52,76% | Đúng |

Ở dòng Gamma, **46,41% là điểm của Phở**. Bún bò Huế đứng đầu với 49,54%. Với Median, điểm của Phở tăng nhưng nhãn vẫn đúng như ảnh gốc. Đây là lý do giao diện tách điểm của một món, đúng/sai của một ảnh và Accuracy của cả tập.
