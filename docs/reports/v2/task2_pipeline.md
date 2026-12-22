# V2 · Task 2 — Khôi phục dữ liệu và kiểm tra pipeline

[Mục lục báo cáo](../../bao_cao.md) · [Kế hoạch Task 2](../../plans/v2/plan_task2_pipeline.md) · [task2-data-pipeline-v2](../../../notebooks/v2/task2-data-pipeline-v2.ipynb)

**Trạng thái:** HOÀN THÀNH (kiểm chứng kỹ thuật).

**Căn cứ:** `task2-data-pipeline-v2(2).ipynb` đã chạy trên Kaggle; `pipeline_check.json` do nhóm cung cấp. Đọc code và output cả 4 cell, đối chiếu JSON, quan sát hai hình minh họa. Không chạy lại toàn bộ dữ liệu trong môi trường kiểm tra.

## 1. Mục tiêu và phạm vi

Task 2 khôi phục bộ dữ liệu V2 Final đã chốt ở Task 1, xây dựng đầu vào nhất quán cho MobileNetV2 và SVM A5; tận dụng thuật toán, tham số và code V1 để thí nghiệm bổ sung dữ liệu có mốc đối chứng. Không thay đổi nhãn, split, không huấn luyện mô hình, không chọn siêu tham số bằng Test. CLAHE, Gaussian, Sobel, Canny và ảnh phổ FFT là minh họa môn xử lý ảnh; không mặc định áp tất cả vào huấn luyện.

## 2. Input và khôi phục dữ liệu (cell 1)

| Thành phần | Giá trị đã kiểm chứng theo notebook |
|---|---|
| Kaggle dataset | `quandang/vietnamese-foods` |
| HF dataset | `vchiendev/food_vn_classification_v2` |
| Revision | `ee12c45ef196d74687012461b11f1e53d4ceb823` |
| SHA256 manifest | `aaf88adc1f86fb36b7dd9c666104d31b21c9486c8a4f10b0499ee1fd08e6794e` |
| SHA256 ZIP ảnh mới | `579128879b5c7cf8dac3e12464acc8d97e72f21cfabfb021dfa2678dffea25a7` |
| Số ảnh bổ sung | 269 (Combined 210, StreetFood 59) |
| Số lớp | 30, ID 0–29 không đổi |

Quy trình: tải đúng revision bằng Secret `HF_TOKEN` → kiểm tra SHA256 manifest và ZIP, summary, mapping với V1 → đối chiếu toàn bộ bản ghi V1 → giải nén đúng danh sách 269 ảnh bổ sung trong manifest và kiểm tra SHA256 từng ảnh → dựng đường dẫn từ `root_key` và `relative_path`. Không dùng đường dẫn tuyệt đối đã lưu ở session cũ. Không tải lại Combined/StreetFood, không quét lại pHash.

Console thực tế: `Snapshot verified: ee12c45ef196d74687012461b11f1e53d4ceb823`, `Images: 25301 Classes: 30`. ZIP tải khoảng 45,2 MB theo progress output.

| Split | V1 | Mới | Tổng V2 Final |
|---|---:|---:|---:|
| Train | 17.527 | 269 | 17.796 |
| Validation | 2.499 | 0 | 2.499 |
| Test | 5.006 | 0 | 5.006 |
| Tổng | 25.032 | 269 | 25.301 |

## 3. Pipeline và kiến thức xử lý ảnh (cell 2)

```text
Ảnh gốc -> OpenCV imread BGR -> RGB uint8
    |-- RGB 224x224 -> MobileNetV2 (normalize và augmentation trong model)
    |-- RGB 224x224 -> HSV histogram 32
    |-- RGB 128x128 -> grayscale -> HOG 1764 + FFT 16
                                      -> ghép 1812 -> SVM A5
```

### 3.1 Đọc ảnh, resize, chuyển màu

OpenCV đọc ảnh theo BGR, `cvtColor(..., COLOR_BGR2RGB)` đổi thứ tự kênh một lần. Kiểm tra ảnh không rỗng, dtype uint8. Hai nhánh resize trực tiếp từ ảnh gốc, dùng INTER_AREA nếu cả hai chiều không tăng và có chiều giảm; INTER_LINEAR khi có chiều phóng lớn. Resize về hình vuông có thể làm biến dạng tỷ lệ ảnh; đây là cấu hình kế thừa V1, không phải phương án tối ưu đã được chứng minh. Gray chuyển từ RGB 128x128, không resize từ ảnh RGB224.

### 3.2 MobileNetV2

Đầu vào `uint8` 224x224x3, giá trị pixel 0–255. Kế hoạch Task 3 dùng Rescaling `x/127.5 - 1` trong model, đưa về [-1,1]; không chuẩn hóa thêm ở data loader. Ví dụ x=0 → -1; x=127,5 → 0; x=255 → 1. Augmentation chỉ hoạt động khi training. Không huấn luyện hoặc tạo Accuracy CNN trong Task 2.

### 3.3 SVM A5

- **HSV histogram (32):** H có 16 bins, S và V mỗi kênh 8 bins. Histogram từng kênh chia cho số pixel (L1). Ví dụ 4 pixel thuộc hai bin với số đếm 3 và 1 → [0,75; 0,25]. Không giữ vị trí pixel.
- **HOG (1764):** Ảnh gray 128x128, cell 16x16 → 8x8 cell; block 2x2, trượt một cell → 7x7 block; mỗi block có 4 cell, 9 bins hướng. D = 7×7×4×9 = 1764. Chuẩn hóa L2-Hys, `transform_sqrt=False`; HOG được tính nội bộ bằng scikit-image, không lấy ảnh Sobel/Canny làm input mặc định.
- **FFT (16):** gray 128x128, trừ mean, nhân cửa sổ Hann 2D, FFT2 chuẩn hóa ortho và fftshift, lấy log(1+|F|). Chia 16 vành theo bán kính tần số, bỏ DC ở tâm, lấy trung bình log-magnitude từng vành. Đây là descriptor, không phải năng lượng phổ hay thao tác lọc ảnh.
- Ghép theo thứ tự HSV | HOG | FFT: 32+1764+16=1812 phần tử float32. Task 3 fit StandardScaler và trọng số từng nhóm chỉ từ Train trước khi huấn luyện SVM RBF.

**Kết quả cell 2:** `Smoke test passed: 299 Train images; CNN (224,224,3), SVM (1812,)`. Kiểm tra toàn bộ 269 ảnh mới và 30 ảnh Train V1 (mỗi lớp một ảnh). Tất cả vector hữu hạn, đúng kích thước/dtype. Không suy ra đã giải mã hoặc tính descriptor của mọi ảnh V2 ở Task 2.

## 4. Minh họa các kỹ thuật xử lý ảnh (cell 3)

Hình `preprocessing_examples.png` trong notebook thực tế có 3 hàng: Banh beo (30vnfoods), Banh can (combined), Banh gio (streetfood). Mỗi hàng có Original, RGB224, Gray128, CLAHE V, Gaussian, Sobel, Canny, FFT log và HOG.

![So sánh các phép xử lý trên ba nguồn dữ liệu](../../../images/v2/02-pipeline/preprocessing_examples_LOCAL.png)

*So sánh các phép xử lý trên ba nguồn dữ liệu · Chỉ có trên máy local*


| Kỹ thuật | Tham số trong notebook | Quan sát định tính |
|---|---|---|
| CLAHE | HSV, kênh V, clipLimit=2, tileGridSize=(8,8) | Tăng tương phản cục bộ; chi tiết vùng sáng/tối thay đổi, vẫn có thể làm nổi nhiễu |
| Gaussian | Gray128, kernel 3x3, BORDER_REFLECT_101 | Làm mượt chi tiết nhỏ và làm mờ một phần biên |
| Sobel | Gx, Gy CV_32F, kernel 3x3; magnitude sqrt(Gx²+Gy²) | Làm nổi vùng biến thiên cường độ, viền bánh/đĩa/lá |
| Canny | Gaussian trước, ngưỡng thấp 50/cao 150 | Bản đồ biên mảnh, có cả đường biên nền và vật chứa |
| FFT log | log(1+abs(fftshift(fft2(gray)))) | Thành phần sáng ở vùng tâm, ảnh bánh giò có vệt theo trục; hình này khác descriptor FFT16 đã bỏ DC, dùng Hann |
| HOG visualization | Cùng tham số HOG ở mục 3 | Mô tả hướng gradient cục bộ, không phải vector 1764 hiển thị trực tiếp |

Hình `histogram_clahe.png` so sánh histogram kênh V trước/sau CLAHE trên ảnh Train bánh bèo. Trên hình, phân bố vùng sáng giảm một phần và các mức xám trung bình/tối có tần suất cao hơn. CLAHE là biến đổi cục bộ, không đảm bảo histogram toàn ảnh phẳng. Không dùng hình này làm bằng chứng Accuracy tăng.

![Histogram kênh V trước và sau CLAHE](../../../images/v2/02-pipeline/histogram_clahe.png)

*Histogram kênh V trước và sau CLAHE*


Các hình nằm trong notebook đã thực thi; dùng trong báo cáo khi tuân thủ ghi công và điều kiện nguồn ảnh, không tự công khai ảnh.

## 5. Output và nghiệm thu (cell 4)

| Artifact | Công dụng |
|---|---|
| `data_pipeline_v2.py` | Module restore, đọc/resize/chuyển màu và HSV/HOG/FFT |
| `data_config.json` | Repo, revision, hash, kích thước, thứ tự đặc trưng, seed |
| `class_mapping.json` | Class ID V1 giữ nguyên |
| `pipeline_check.json` | Kết quả kiểm tra kỹ thuật |
| `preprocessing_examples.png`, `histogram_clahe.png` | Hình minh họa xử lý ảnh trên Train |

`pipeline_check.json` khớp console cell 4: status `passed`, seed 42, 299 ảnh kiểm thử, CNN uint8 [224,224,3], SVM HSV32/HOG1764/FFT16, tổng 1812. Cả 4 cell có execution count 1–4, không có error output. **Task 2 hoàn thành trong phạm vi đã chốt.** Module trong notebook được trích nguyên văn để tái sử dụng ở Task 3, không cần upload lại ảnh hoặc giữ session cũ.

Hạn chế: Task 2 không tính lại hash byte toàn bộ ảnh V1; chưa kiểm thử descriptor trên toàn bộ ảnh cũ; V1 vẫn có nguy cơ gần trùng tồn dư; 3 ảnh minh họa không đại diện cho mọi lớp. Chưa huấn luyện, chưa đánh giá Test, chưa có bằng chứng tăng độ chính xác.

## 6. Bàn giao Task 3

- **Task 3A — MobileNetV2**: notebook GPU độc lập [task3a-mobilenetv2-v2.ipynb](../../../notebooks/v2/task3a-mobilenetv2-v2.ipynb), ImageNet + protocol Task 6A V1. Train 17.796, Val 2.499, seed 42, batch 32, frozen tối đa 10 epoch LR=1e-3, fine-tune tối đa 8 epoch LR=1e-5, mở 30 layer cuối backbone trừ BatchNormalization. Chọn checkpoint bằng Macro-F1 Val; không nối thêm epoch từ checkpoint V1 và không dùng Test.
- **Task 3B — SVM A5**: notebook CPU [task3b-svm-v2.ipynb](../../../notebooks/v2/task3b-svm-v2.ipynb). Tận dụng cache descriptor V1 cố định tại revision `f21d848d0aa5090f43ff441bd1b33e557cf50176`, fingerprint `79b8f1ee0bf07b018212` sau khi kiểm tra hash, thứ tự, nhãn và 30 vector mẫu. Trích xuất 269 ảnh mới; nếu cache không tương thích, cho phép trích xuất lại Train/Val. StandardScaler từng nhóm fit Train, trọng số 1/sqrt(d), SVC RBF C=10, gamma=scale, không PCA/class_weight.
- Lưu riêng model, config, metrics và receipt upload (nếu bật). Tùy chọn Private model repo `vchiendev/food_vn_classification_models_v2` với run ID; không upload lại ảnh. Task 4 mới đánh giá Test.
- Hai notebook huấn luyện là bản triển khai, chưa có kết quả V2 thật. Không thay đổi cấu hình chỉ vì Test V1 đã biết.

## 7. Kiến thức vấn đáp trọng tâm

1. Vì sao dùng hai kích thước resize? CNN và các descriptor có cấu hình đầu vào khác nhau; resize trực tiếp giảm nội suy lặp.
2. Vì sao không normalize CNN hai lần? MobileNetV2 trong mô hình nhận ảnh uint8 rồi chuẩn hóa [-1,1]; normalize thêm làm sai miền giá trị.
3. Vì sao HOG dài 1764? 7x7 block × 4 cell × 9 hướng.
4. FFT log trong hình và FFT16 khác gì? Hình minh họa phổ 2D; FFT16 tổng hợp log-magnitude theo 16 vành, bỏ DC, dùng cửa sổ Hann.
5. Gaussian/CLAHE/Canny có nằm trong pipeline nhận dạng mặc định không? Không; đang minh họa các phép đã học. Không khẳng định tăng Accuracy nếu chưa có đối chứng.
6. Vì sao scaler fit trên Train? Tránh đưa thống kê Validation/Test vào quá trình huấn luyện.
7. Task 2 đã chứng minh gì? Khôi phục đúng snapshot và tạo đầu vào đúng cấu hình cho hai mô hình trên 299 ảnh Train; chưa chứng minh chất lượng phân loại.

---

[← Task 1](task1_dataset.md) · [Task 3 →](task3_training.md) · [Mục lục báo cáo](../../bao_cao.md)
