# V2 · Task 4B — So sánh sáu phương pháp tiền xử lý

[Mục lục báo cáo](../../bao_cao.md) · [Kế hoạch Task 4B](../../plans/v2/plan_task4b_preprocessing.md) · [task4b-preprocessing-extended-v2](../../../notebooks/v2/task4b-preprocessing-extended-v2.ipynb)

**Trạng thái:** Hoàn thành, đã lưu và kiểm chứng output.\
**Run:** `3c4db37aff9e` — 6 phương pháp, 2.499 ảnh Validation, 30 lớp.\
**Phạm vi:** Phần bổ sung của Task 4; không thay đổi dataset, trọng số, quy tắc chọn mô hình hay kết quả Test đã công bố. Không triển khai Task 5 trong lần tổng kết này.

## 1. Mục tiêu và thiết kế thực nghiệm

Đánh giá một cách có đối chứng liệu tăng cường ảnh có giúp CNN nhận dạng tốt hơn hay không, đồng thời đáp ứng yêu cầu so sánh kỹ thuật preprocessing trong đề cương đồ án. Thí nghiệm giữ cố định ảnh, nhãn, thứ tự, checkpoint và chuẩn hóa; chỉ thay phép biến đổi ảnh sau resize. Không train lại, không áp dụng augmentation lúc suy luận, không chọn phương pháp theo điểm Softmax.

- Dataset V2 Final: 25.301 ảnh, Train 17.796, Validation 2.499, Test 5.006; 30 lớp cố định.
- Chỉ dùng 2.499 ảnh Validation, đều thuộc V1. Kiểm tra SHA256 byte ảnh đủ 2.499/2.499 theo notebook.
- MobileNetV2 V2 Fine-tune 15, run `291273c0834b`, checkpoint `fine_tuned_15_best.keras`.
- Resize trực tiếp RGB 224 × 224, kiểu uint8; chuẩn hóa nằm trong mô hình; batch 32, seed 42.
- 6 cấu hình độc lập, 14.994 lượt suy luận. Không nối các phép lọc thành chuỗi.
- Notebook người dùng cung cấp: [task4b-preprocessing-extended-v2.ipynb](../../../notebooks/v2/task4b-preprocessing-extended-v2.ipynb) (nội dung là bản mở rộng). Cả 5 cell code đã thực thi; không có output kiểu lỗi. TensorFlow 2.21.0, log nhận diện hai GPU; không suy ra đã dùng đồng thời cả hai GPU.
- Lần đầu P0–P2 (run `3ddca69b9840`) chỉ lưu local. Lần cuối chạy lại P0–P2 cùng P3–P5.

## 2. Phương pháp và thông số

| ID | Pipeline sau resize | Tham số |
|---|---|---|
| P0 | RGB không đổi | 224 × 224 |
| P1 | HSV → CLAHE trên V → RGB | clipLimit=2, tileGridSize=(8,8) |
| P2 | Gray → Gaussian → Canny → nhân 3 kênh | Gaussian 3×3, sigma=0 (OpenCV chọn), low=50, high=150, aperture=3, L2gradient=False |
| P3 | HSV → Gamma trên V → RGB | γ=0,8 |
| P4 | HSV → V → FFT → Gaussian LPF → IFFT → Unsharp → RGB | reflect pad 16 pixel mỗi phía (256×256), D0=40 bin, k=1 |
| P5 | Median riêng trên các kênh RGB | kernel 3×3, biên replicate |

Các tham số là lựa chọn cố định của nhóm, không phải tham số tối ưu do giảng viên quy định. Mỗi phương pháp trả ảnh RGB uint8 có shape `(224,224,3)`.

### 2.1. RGB và CLAHE

Resize dùng pipeline gốc: INTER_AREA khi thu nhỏ cả hai chiều (hoặc một chiều bằng), INTER_LINEAR khi phóng hoặc có chiều tăng. P0 giữ thông tin màu và kết cấu. P1 tăng tương phản cục bộ trên V; giới hạn histogram và nội suy giữa tile giúp hạn chế thay đổi đột ngột nhưng không bảo đảm không khuếch đại nhiễu. CLAHE trên V giúp hạn chế thay đổi H/S; chuyển đổi HSV/RGB và làm tròn vẫn có thể gây sai khác.

### 2.2. Canny

Canny gồm làm mượt, tìm gradient, triệt tiêu không cực đại, ngưỡng kép và theo dõi biên. P2 dùng hàm `cv2.Canny` sau Gaussian, rồi lặp ảnh biên 0/255 thành 3 kênh. Đây là đối chứng lệch phân bố: CNN học từ RGB tự nhiên, không được huấn luyện trên bản đồ biên. Không kết luận Canny vô dụng cho mọi bài toán.

### 2.3. Gamma Correction — Lecture 03, mục Power-law transformation

Công thức chuẩn hóa cho ảnh 8 bit:

$$s=255(r/255)^{\gamma}.$$

$r$: cường độ đầu vào, $s$: cường độ đầu ra, $\gamma$: hệ số lũy thừa. Với $\gamma=0,8$, mức trung gian được tăng sáng, điểm 0 và 255 giữ nguyên. Ví dụ r=100 → s≈121 (làm tròn). Đây là phép biến đổi điểm ảnh; không thay đổi kích thước hoặc bố cục.

```python
gamma_lut = np.rint(255*(np.arange(256,dtype=np.float64)/255)**0.8).astype(np.uint8)
hsv = cv2.cvtColor(rgb224, cv2.COLOR_RGB2HSV)
hsv[:,:,2] = cv2.LUT(hsv[:,:,2], gamma_lut)
result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
```

### 2.4. Unsharp Masking — Lecture 04, trang PDF 66–67

Lọc thông thấp Gaussian trong miền tần số:

$$H_{LP}(u,v)=\exp[-D^2(u,v)/(2D_0^2)].$$
$$f_{LP}(x,y)=\mathcal F^{-1}\{H_{LP}(u,v)F(u,v)\}.$$
$$g_{mask}=f-f_{LP},\qquad g=f+k g_{mask}.$$

Trong đó $f$ là kênh V ảnh sau resize, $F$ là phổ Fourier, $D$ là khoảng cách tần số đến DC, $D_0$ là tham số điều khiển độ rộng Gaussian, $f_{LP}$ là ảnh làm mờ, $g_{mask}$ là phần chi tiết có dấu, $k$ điều khiển độ tăng cường. Theo slide, k=1 là Unsharp Masking, k>1 là Highboost. Ở đây k=1, D0=40 bin trên lưới 256×256. Không gọi D0 là sigma trong miền không gian.

Ví dụ đơn giản tại một pixel: f=150, fLP=120, mask=30, g=180. Nếu f=220, fLP=170 thì g=270, phải clip về 255. Không tính trừ trên uint8 vì giá trị âm có thể bị wrap-around.

Notebook dùng `np.fft.fftfreq` tạo lưới tần số **không shift**, phù hợp với `fft2`, DC tại [0,0]. Padding phản xạ 16 mỗi phía giảm gián đoạn biên, sau IFFT cắt về 224×224. Đây là cách triển khai thực nghiệm, không khẳng định padding phản xạ loại hết hiệu ứng biên.

```python
u = np.fft.fftfreq(256)*256
D2 = u[:,None]**2 + u[None,:]**2
H_LP = np.exp(-D2/(2*40.0**2))
f = value.astype(np.float64)
padded = np.pad(f,16,mode='reflect')
low = np.fft.ifft2(H_LP*np.fft.fft2(padded)).real
lp = low[16:240,16:240]
g = f + (f-lp)
result_v = np.rint(np.clip(g,0,255)).astype(np.uint8)
```

### 2.5. Median Filter — Giới thiệu OpenCV, trang PDF 16–17, Bài tập 2

$$g(x,y)=\operatorname{median}\{f(x+i,y+j): i,j\in\{-1,0,1\}\}.$$

Ví dụ cửa sổ 3×3:
```
45  48  50
49 255  47
46  51  52
```
Sắp xếp 45,46,47,48,49,50,51,52,255; phần tử thứ 5 là 49. Pixel trung tâm 255 được thay bằng 49. Median phi tuyến, hữu ích với nhiễu xung nhưng có thể làm mất chi tiết nhỏ.

```python
result = cv2.medianBlur(rgb224, 3)
```
OpenCV áp dụng trên từng kênh ảnh màu; ví dụ lý thuyết là một kênh.

## 3. Cách tính và kiểm chứng

Với cùng nhãn thật $y_i$ và dự đoán Top-1 $\hat y_i$:

$$Accuracy=\frac{1}{N}\sum_i \mathbf{1}(y_i=\hat y_i).$$

Precision, Recall, F1 tính cho mỗi lớp theo TP/(TP+FP), TP/(TP+FN), 2PR/(P+R), sau đó lấy trung bình không trọng số trên đủ 30 lớp (zero_division=0). Macro-F1 không phải F1 của Macro-Precision và Macro-Recall. Top-3 là tỷ lệ nhãn thật nằm trong ba lớp có điểm Softmax cao nhất, không phải Top-1; Softmax không phải độ tin cậy đã hiệu chỉnh.

Các ảnh được xử lý theo batch. Mô hình gọi `cnn(x, training=False)`, không chuẩn hóa ngoài mô hình. `argmax` xác định Top-1, `argsort` giảm dần xác định Top-3. Confusion matrix hàng thật/cột dự đoán; tổng phần tử=2.499, vết ma trận bằng số đúng. Hình confusion chuẩn hóa theo hàng, thể hiện tỷ lệ từng lớp.

Kiểm chứng: P0 khớp chính xác cả 5 metrics với Task 3C, 0 khác biệt Top-1 và 0 khác biệt thứ tự Top-3. P0–P2 khớp toàn bộ metrics tổng hợp lần trước, P1–P2 khớp cả các số đếm chuyển đổi. Không khẳng định khớp từng dự đoán P1–P2 giữa hai lần vì không có file dự đoán từng ảnh của lần trước trong đối chứng đó.

## 4. Kết quả Validation

| Phương pháp | Đúng/2.499 | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Top-3 (%) |
|---|---:|---:|---:|---:|---:|---:|
| P0 – RGB | 1837 | 73,5094 | 74,8312 | 73,6675 | 73,6765 | 90,1961 |
| P1 – CLAHE | 1747 | 69,9080 | 72,5475 | 69,7833 | 69,6647 | 86,9948 |
| P2 – Canny | 65 | 2,6010 | 3,7674 | 4,0262 | 0,7465 | 9,0036 |
| P3 – Gamma | 1831 | 73,2693 | 75,2951 | 73,5988 | 73,6785 | 90,0360 |
| P4 – Unsharp | 1747 | 69,9080 | 72,2370 | 69,9749 | 69,8094 | 88,4754 |
| P5 – Median | 1622 | 64,9060 | 71,4917 | 65,4447 | 66,2420 | 85,7543 |

![Biểu đồ so sánh sáu phương pháp](../../../images/v2/04b-preprocessing/preprocessing_comparison.png)

Chênh lệch so với P0 (điểm phần trăm, không phải phần trăm tương đối):

| Phương pháp | Δ Accuracy | Δ Macro-P | Δ Macro-R | Δ Macro-F1 | Δ Top-3 |
|---|---:|---:|---:|---:|---:|
| P1 – CLAHE | -3,6014 | -2,2837 | -3,8842 | -4,0119 | -3,2013 |
| P2 – Canny | -70,9084 | -71,0638 | -69,6413 | -72,9301 | -81,1925 |
| P3 – Gamma | -0,2401 | 0,4639 | -0,0687 | 0,0020 | -0,1601 |
| P4 – Unsharp | -3,6014 | -2,5942 | -3,6926 | -3,8672 | -1,7207 |
| P5 – Median | -8,6034 | -3,3395 | -8,2228 | -7,4345 | -4,4418 |

Gamma có Macro-F1 cao hơn P0 **0,001985 điểm phần trăm**, nhưng Accuracy thấp hơn 0,240096 điểm phần trăm (6 ảnh đúng ít hơn), Top-3 giảm 0,160064 điểm phần trăm. Cả hai Macro-F1 đều làm tròn 73,68%. Chênh lệch rất nhỏ, không chứng minh Gamma cải thiện đáng kể; không thay đổi pipeline mặc định.

Unsharp và CLAHE cùng đúng 1.747 ảnh, nhưng Unsharp Macro-F1 và Top-3 cao hơn CLAHE; không đồng nghĩa hai phương pháp nhận dạng đúng cùng các ảnh. Median giảm 215 ảnh đúng, phù hợp với khả năng làm mất texture hoặc làm biến dạng chi tiết, nhưng đây là giả thuyết giải thích, chưa đo trực tiếp đặc trưng mạng. Canny thấp hơn kỳ vọng chọn ngẫu nhiên đều 1/30≈3,33%; không suy ra ý nghĩa thống kê hay hiệu quả của một CNN được huấn luyện trên Canny.

## 5. Phân tích ghép cặp trước/sau

| Phương pháp | Đúng → Đúng | Sai → Đúng | Đúng → Sai | Sai → Sai | Đổi nhãn dự đoán | Chênh lệch số đúng |
|---|---:|---:|---:|---:|---:|---:|
| P1 – CLAHE | 1631 | 116 | 206 | 546 | 516 | -90 |
| P2 – Canny | 47 | 18 | 1790 | 644 | 2434 | -1772 |
| P3 – Gamma | 1773 | 58 | 64 | 604 | 176 | -6 |
| P4 – Unsharp | 1645 | 102 | 192 | 560 | 459 | -90 |
| P5 – Median | 1536 | 86 | 301 | 576 | 591 | -215 |

![Biểu đồ số ảnh được sửa đúng và bị làm sai](../../../images/v2/04b-preprocessing/paired_transitions.png)

Mỗi hàng gồm 2.499 ảnh; số ảnh đổi nhãn có thể bao gồm Sai→Sai (hai nhãn dự đoán sai khác nhau). Công thức:

$$\Delta Accuracy_{pp}=\frac{N_{Sai\to Đúng}-N_{Đúng\to Sai}}{2499}\times100.$$

Gamma: (58−64)/2499×100≈−0,2401 đpt. CLAHE sửa 116 nhưng làm sai 206, ròng −90. Unsharp sửa 102 nhưng làm sai 192, ròng −90. Median sửa 86 nhưng làm sai 301, ròng −215. Canny sửa 18 nhưng làm sai 1790, ròng −1772. Vì vậy không thể chỉ chọn vài ảnh được sửa đúng để kết luận một phương pháp hữu ích cho toàn bộ dataset.

## 6. Confusion Matrix và kết quả từng lớp

| Phương pháp | Hình ma trận nhầm lẫn |
|---|---|
| P0 – RGB | [Xem hình](../../../images/v2/04b-preprocessing/P0_RGB_confusion.png) |
| P1 – CLAHE | [Xem hình](../../../images/v2/04b-preprocessing/P1_CLAHE_confusion.png) |
| P2 – Canny | [Xem hình](../../../images/v2/04b-preprocessing/P2_Canny_confusion.png) |
| P3 – Gamma | [Xem hình](../../../images/v2/04b-preprocessing/P3_Gamma_confusion.png) |
| P4 – Unsharp | [Xem hình](../../../images/v2/04b-preprocessing/P4_Unsharp_confusion.png) |
| P5 – Median | [Xem hình](../../../images/v2/04b-preprocessing/P5_Median_confusion.png) |

![RGB, ma trận chuẩn hóa theo hàng](../../../images/v2/04b-preprocessing/P0_RGB_confusion.png)

![Canny, ma trận chuẩn hóa theo hàng](../../../images/v2/04b-preprocessing/P2_Canny_confusion.png)

Ví dụ trích từ bảng Recall từng lớp hiển thị trong notebook (làm tròn, đơn vị điểm phần trăm):

| Phương pháp | Lớp tăng Recall | Δ Recall | Lớp giảm Recall | Δ Recall |
|---|---|---:|---|---:|
| Gamma | Bánh khọt | +7,23 | Bún mắm | −10,39 |
| Unsharp | Bún thịt nướng | +6,67 | Canh chua | −24,10 |
| Median | Bánh đúc | +13,85 | Bún thịt nướng | −34,67 |
| CLAHE | Bún thịt nướng | +16,00 | Bánh pía | −31,82 |

Canny có Recall bánh chưng 92%, nhiều lớp 0%; cho thấy mô hình không giữ được phân biệt đa lớp khi chuyển sang bản đồ biên. Các thay đổi recall không dùng để xây quy tắc chọn phương pháp riêng từng lớp (nhãn thật chưa biết khi nhận dạng).

![Các ví dụ ghép cặp chọn từ kết quả đúng/sai thật](../../../images/v2/04b-preprocessing/preprocessing_examples_LOCAL.png)

Hình gồm một ví dụ sửa đúng và một ví dụ làm sai cho mỗi phương pháp (10 cặp), chọn theo seed 42 từ các nhóm kết quả. Đây là minh họa được chọn theo outcome, không đại diện ngẫu nhiên toàn tập. Hiển thị đúng ảnh tensor trước chuẩn hóa trong model. Không công bố lại hình ảnh món ăn nếu chưa rõ quyền; gói này dùng nội bộ nhóm.

## 7. Nghiệm thu và lưu trữ

- Dataset revision: `ee12c45ef196d74687012461b11f1e53d4ceb823`.
- Manifest SHA256: `aaf88adc1f86fb36b7dd9c666104d31b21c9486c8a4f10b0499ee1fd08e6794e`.
- CNN revision: `45f471956721e0e171cb4e51a4b483fc53d78399`, path `task3_outputs/v2_final/cnn_extended/291273c0834b`.
- CNN checkpoint SHA256: `f1a03d7a59f74f50a321082df3ea37b22b351b3a3780f9cca147e51bae987e0f`.
- Run 3c4db37aff9e, thời gian tổng vòng đánh giá 136,7203 giây (bao gồm hash, đọc, resize, xử lý và inference; không phải benchmark tốc độ riêng từng thuật toán).
- Repo đánh giá riêng `vchiendev/food_vn_classification_evaluations_v2` (Private theo kiểm tra trong code), revision `0114b4a2a628c61bc401ed93195aba3146c7a9b4`, path `task4b_outputs/v2_extended/3c4db37aff9e`.
- [Commit Hugging Face](https://huggingface.co/vchiendev/food_vn_classification_evaluations_v2/commit/0114b4a2a628c61bc401ed93195aba3146c7a9b4). Receipt báo `uploaded_and_verified`; log notebook hoàn tất. Không thay quyền repo model.
- Kiểm tra độc lập tại đây: ba tệp người dùng cung cấp (summary, comparison, transitions) khớp từng SHA256 trong receipt; CSV khớp JSON; số đếm ghép cặp khớp tổng và chênh lệch số đúng. Không tải độc lập lại artifact Private hoặc chạy lại model tại đây.
- Các hình trong báo cáo được trích trực tiếp từ output hiển thị notebook (không phải byte PNG lưu bằng savefig trên HF, có thể khác SHA256). Dữ liệu per-class đầy đủ, paired predictions và confusion CSV đã được notebook lưu; không tự dựng lại các bảng chi tiết chưa tải.

## 8. Tổng kết Task 4 và giới hạn

Task 4 chính đánh giá 5.006 ảnh Test: CNN V2 Accuracy 73,09%, Macro-F1 73,62%, Top-3 89,81%; SVM V2 Accuracy 32,32%, Macro-F1 31,28%, Top-3 53,52%. So với V1, CNN V2 tăng 0,28 đpt Accuracy, SVM V2 tăng 0,06 đpt. Robustness trên 600 ảnh Test, Gaussian Blur 7×7 sigma=2: Accuracy CNN V2 giảm 0,83 đpt, SVM V2 giảm 10,83 đpt. Chi tiết xem [V2 · Task 4](task4_evaluation.md).

Task 4B là đánh giá thăm dò **Validation**, đã từng sử dụng chọn checkpoint; không phải bằng chứng Test độc lập và không thay thế các số Test trên. Không khẳng định phương pháp không thể cải thiện nếu được huấn luyện lại với đầu vào tương ứng; chỉ kết luận với CNN V2 cố định và bộ tham số đã thử. Không suy rộng sang CNN V1 hoặc SVM. Không khẳng định ý nghĩa thống kê hay quan hệ nhân quả từ một lần thực nghiệm. Không tối ưu tiếp tham số trên Validation.

**Quyết định đóng Task 4:** giữ pipeline RGB + resize + chuẩn hóa trong mô hình; không tự động áp thêm Gamma/CLAHE/Canny/Unsharp/Median. Giữ mặc định CNN V1 đã chọn theo Validation trước đó và tùy chọn CNN V2 của ứng dụng hiện có. Nếu nhóm thực hiện chế độ so sánh preprocessing trong Task 5, trình bày kết quả trước/sau riêng, ưu tiên CNN V2 đã kiểm chứng, không tự chọn nhãn bằng Softmax lớn nhất và không thay kết quả chính. Chưa triển khai chế độ đó. Không mở thêm thí nghiệm. Xem [phần cập nhật ứng dụng](task5_demo.md).

## 9. Câu hỏi vấn đáp

1. **Tại sao không dùng Test cho Task 4B?** Test đã được dùng đánh giá mô hình khóa. Task 4B là khảo sát bổ sung trên Validation, không dùng để sửa chỉ số Test.
2. **Vì sao phải giữ cùng checkpoint?** Để so sánh ảnh hưởng riêng của biến đổi đầu vào với trọng số cố định.
3. **Gamma < 1 có tác dụng gì?** Tăng cường độ trung gian; ảnh thường sáng hơn. Không bảo đảm nhận dạng tốt hơn.
4. **Gamma có thắng Baseline không?** Không về Accuracy hoặc Top-3; Macro-F1 tăng khoảng 0,002 đpt, rất nhỏ. Giữ Baseline.
5. **Unsharp khác Canny ra sao?** Unsharp cộng chi tiết vào ảnh gốc; Canny tạo bản đồ biên, bỏ phần lớn màu và kết cấu.
6. **D0=40 nghĩa gì?** Tham số độ rộng Gaussian trong miền tần số theo bin của lưới 256×256, không phải bán kính kernel ảnh.
7. **Median là lọc tuyến tính không?** Không, vì chọn trung vị theo thứ tự, không phải tổng trọng số cố định.
8. **Vì sao không dùng HSV V thành ảnh xám cho mọi phương pháp?** Giữ lại H/S để phục hồi ảnh màu cho CNN vốn học trên RGB.
9. **Tại sao số ảnh sửa đúng không đủ kết luận?** Cần tính số ảnh đúng bị làm sai nữa; hiệu ứng ròng bằng corrected−harmed.
10. **Một phương pháp có Recall tăng ở một lớp có nên tự chọn theo lớp không?** Không, nhãn thật lúc dự đoán chưa biết; chưa đánh giá quy tắc tự chọn.
11. **Kết quả Canny chứng minh thuật toán không tốt?** Không, chỉ cho thấy đầu vào Canny không phù hợp CNN đã huấn luyện RGB trong cấu hình hiện tại.
12. **Vì sao ảnh đẹp hơn không luôn chính xác hơn?** Cảm nhận thị giác khác đặc trưng mạng đã học; biến đổi ảnh có thể tạo distribution shift hoặc mất chi tiết.
13. **Có cần huấn luyện lại hay thêm thuật toán?** Không trong phạm vi đã chốt. Kết quả âm vẫn là minh chứng đáp ứng yêu cầu so sánh preprocessing.

## 10. Tài liệu và minh chứng

- `xu-ly-anh_lecture03-filteringinspatialdomain.pdf` — power-law (Gamma), histogram processing, spatial filtering.
- `xu-ly-anh_lecture04-filteringinfrequencydomain_tuan03.pdf` — Unsharp masking and highboost filtering, trang PDF 66–67.
- `gioi_thieu_opencv.pdf` — Bài tập 2, làm mờ ảnh bằng trung bình, Gaussian, Median; Bài tập 3, Canny.
- `YeuCau_DoAn_XuLyAnh.pdf` — yêu cầu bảng so sánh các kỹ thuật preprocessing.
- [task4b-preprocessing-extended-v2.ipynb](../../../notebooks/v2/task4b-preprocessing-extended-v2.ipynb), `preprocessing_summary(1).json`, `preprocessing_comparison(1).csv`, `paired_transitions(1).csv`, `final_hf_upload_info (2).json` (kết quả thực tế do nhóm cung cấp).
- [V2 · Task 4](task4_evaluation.md) (Test và robustness), [V2 · Task 3](task3_training.md) (Validation và checkpoint đã khóa).

**Task 4 và Task 4B: HOÀN THÀNH. Task 5: giữ tình trạng đã tích hợp checkpoint, chưa nghiệm thu và chưa mở rộng chức năng trong lần này.**

---

[← Task 4](task4_evaluation.md) · [Task 5 →](task5_demo.md) · [Mục lục báo cáo](../../bao_cao.md)
