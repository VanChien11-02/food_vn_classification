# LÝ THUYẾT ĐỒ ÁN: NHẬN DẠNG MÓN ĂN VIỆT NAM

**Mục đích tài liệu:** Ôn tập và giải thích trước giảng viên các kiến thức xử lý ảnh số được vận dụng trong đồ án, lý do lựa chọn thuật toán, cách xây dựng dữ liệu Train/Validation/Test và cách đánh giá mô hình.

**Phạm vi đồ án đã thống nhất:** Phân loại toàn bộ 30 lớp trong dataset Vietnamese Foods trên Kaggle; xây dựng hai hướng tiếp cận cân bằng: (A) xử lý ảnh truyền thống + đặc trưng thủ công + SVM/kNN và (B) Transfer Learning với MobileNetV2.

**Dữ liệu:** 30 lớp, 25.136 ảnh (đọc được hết, đều RGB) với split có sẵn Train 17.581 / Validate 2.515 / Test 5.040 (khoảng 70/10/20). Trong Train, số ảnh mỗi lớp từ 310 (Banh pia) đến 1.071 (Bun bo Hue), tỉ lệ khoảng 3,5 : 1, nên mất cân bằng vừa phải. Đồ án giữ nguyên split gốc sau khi loại ảnh trùng và nhãn xung đột.

**Phiếu điểm:** đồ án được chấm theo phiếu 330 điểm (giải pháp và cài đặt; thực nghiệm và đánh giá; báo cáo Word). Các mục 14–17 bên dưới bổ sung phần lý thuyết gắn với phiếu: pipeline và đặc điểm ảnh đầu vào (1.1), tham số quan trọng (1.3), độ bền vững (2.5) và tài liệu tham khảo (3.4).

> Phân biệt rõ: phần lý thuyết giải thích nguyên lý; phần thực nghiệm phải chứng minh kỹ thuật nào thực sự cải thiện kết quả. Không nên khẳng định trước mọi phép xử lý đều có lợi cho nhận dạng món ăn.

---

## 1. Nền tảng ảnh số

### 1.1. Ảnh số, lấy mẫu và lượng tử hóa

- Ảnh thực tế có thể xem là hàm liên tục theo tọa độ không gian và cường độ sáng/màu.
- **Sampling (lấy mẫu):** rời rạc hóa tọa độ không gian thành lưới pixel.
- **Quantization (lượng tử hóa):** rời rạc hóa giá trị biên độ/cường độ thành một số mức hữu hạn.
- Ảnh số có thể biểu diễn dưới dạng ma trận pixel; ảnh màu thường có nhiều kênh.

**Liên hệ đồ án:** ảnh món ăn được lưu dưới dạng dữ liệu số. Khi resize, giảm kích thước hoặc chuyển ảnh sang grayscale, thông tin không gian/màu có thể thay đổi hoặc mất đi.

### 1.2. Độ phân giải không gian

- Thể hiện mức độ chi tiết không gian mà ảnh có thể biểu diễn.
- Số pixel nhiều hơn thường giúp lưu được chi tiết nhỏ hơn, nhưng làm tăng chi phí lưu trữ và tính toán.
- Resize xuống quá nhỏ có thể làm mất sợi bún, sợi mì, hạt cơm, rau thơm hoặc chi tiết bề mặt món ăn.

**Liên hệ đồ án:** dùng 224×224 làm kích thước khởi đầu cho MobileNetV2; đây là lựa chọn thực nghiệm, không phải kích thước tối ưu được bảo đảm. Có thể so sánh 128×128 và 224×224 nếu thời gian cho phép. Nhánh đặc trưng thủ công dùng ảnh xám 128×128 để tính HOG (xem mục 5.2) nhằm giữ vector đặc trưng đủ ngắn.

### 1.3. Độ phân giải mức xám

- Với k bit/pixel, số mức biểu diễn là $L=2^k$.
- Ảnh 8-bit grayscale có 256 mức, từ 0 đến 255.
- Lượng tử hóa quá thô có thể làm mất biến thiên cường độ và tạo false contouring.

### 1.4. Các dạng ảnh thường gặp

| Dạng ảnh | Đặc điểm | Vai trò trong đồ án |
|---|---|---|
| Grayscale | Một giá trị cường độ/pixel | Canny, Sobel, HOG và FFT |
| RGB | Ba kênh màu | Ảnh màu đầu vào và CNN |
| BGR | Thứ tự kênh thường được OpenCV dùng khi đọc ảnh | Cần đổi đúng khi hiển thị hoặc đưa vào mô hình |
| Binary | Pixel thuộc hai mức | Có thể xuất hiện trong mặt nạ/ảnh biên sau ngưỡng |

**Lưu ý OpenCV:** `cv2.imread()` thường trả ảnh màu theo BGR. Matplotlib và nhiều pipeline học sâu thường mong đợi RGB. Cần chuyển bằng `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` khi phù hợp; không chuyển lặp nhiều lần.

### 1.5. Quan hệ lân cận và khoảng cách pixel

- N4: các pixel trên, dưới, trái, phải.
- ND: bốn pixel chéo.
- N8: hợp của N4 và ND.
- Các khái niệm 4-adjacency, 8-adjacency và m-adjacency mô tả quan hệ kề.
- Khoảng cách Euclid giữa hai tọa độ:  

$$
D_E(p,q)=\sqrt{(x_p-x_q)^2+(y_p-y_q)^2}
$$

- Khoảng cách city-block: $D_4=|x_p-x_q|+|y_p-y_q|$.
- Khoảng cách chessboard: $D_8=\max(|x_p-x_q|,|y_p-y_q|)$.

**Liên hệ đồ án:** lân cận là cơ sở của các kernel lọc không gian. Khi dùng kNN trong đồ án, khoảng cách thường được tính giữa **vector đặc trưng của hai ảnh**, không phải khoảng cách tọa độ pixel trực tiếp.

---

## 2. Tiền xử lý và biểu diễn màu

### 2.1. Resize và nội suy

- Resize đưa ảnh về kích thước đầu vào cố định cho bộ trích xuất đặc trưng hoặc mạng CNN.
- Nearest Neighbor chọn pixel gần nhất, nhanh nhưng có thể tạo ảnh khối.
- Bilinear nội suy từ các pixel lân cận, thường mượt hơn.
- Bicubic dùng vùng lân cận lớn hơn, có thể cho ảnh mượt nhưng tốn tính toán hơn.
- Khi thu nhỏ, `cv2.INTER_AREA` thường là lựa chọn phù hợp để giảm hiện tượng răng cưa.

**Vấn đề tỉ lệ khung hình:** resize trực tiếp về hình vuông có thể làm méo món ăn. Có thể so sánh:
1. Resize trực tiếp về 224×224.
2. Resize giữ tỉ lệ rồi padding (letterbox) về 224×224.

Phải dùng nhất quán cùng một cách trong Train, Validation, Test và demo.

### 2.2. Chuẩn hóa pixel

- Chia 255 đưa pixel 8-bit về khoảng [0,1].
- Một số mô hình pretrained yêu cầu quy tắc tiền xử lý riêng.
- Với MobileNetV2 của TensorFlow/Keras, có thể dùng `tf.keras.applications.mobilenet_v2.preprocess_input`; hàm này đưa dữ liệu theo quy ước đầu vào của MobileNetV2 (thường về khoảng [-1,1]).
- Không áp dụng chồng nhiều phép chuẩn hóa không tương thích.

**Lưu ý:** chuẩn hóa pixel đầu vào CNN khác với `StandardScaler` trên vector đặc trưng của SVM/kNN.

### 2.3. Không gian màu RGB và HSV

- RGB biểu diễn màu bằng ba thành phần Red, Green, Blue.
- HSV biểu diễn:
  - H (Hue): sắc màu.
  - S (Saturation): độ bão hòa.
  - V (Value): độ sáng.
- HSV tách tương đối thông tin sắc màu khỏi độ sáng, thuận tiện khi khảo sát màu sắc dưới điều kiện chiếu sáng khác nhau.
- Trong OpenCV với ảnh HSV 8-bit thông thường, H có miền giá trị 0–179, S và V có miền 0–255.

**Liên hệ đồ án:** tạo HSV Histogram để mô tả phân bố màu của món ăn. HSV không loại bỏ hoàn toàn ảnh hưởng ánh sáng; cần kiểm chứng hiệu quả bằng thực nghiệm.

### 2.4. Histogram ảnh

- Histogram mức xám biểu diễn số lượng pixel theo từng mức cường độ.
- Histogram màu mô tả phân bố giá trị của một hoặc nhiều kênh màu.
- Có thể chuẩn hóa histogram để giảm phụ thuộc vào tổng số pixel.
- Histogram mô tả phân bố, nhưng không lưu đầy đủ vị trí không gian của các pixel.

**Ứng dụng:** dùng HSV Histogram làm vector đặc trưng màu cho SVM/kNN. Cần xác định số bin và cách ghép kênh; ví dụ thử H=16, S=8, V=8 rồi đánh giá trên Validation.

### 2.5. Histogram Equalization và CLAHE

- Histogram Equalization dùng phân phối tích lũy (CDF) để biến đổi cường độ, nhằm tăng độ tương phản tổng thể.
- CLAHE (Contrast Limited Adaptive Histogram Equalization) thực hiện cân bằng cục bộ theo các vùng nhỏ và giới hạn mức khuếch đại để tránh làm nổi nhiễu quá mức.
- Với ảnh màu, nên áp dụng trên kênh sáng phù hợp (ví dụ V của HSV hoặc L của LAB), tránh cân bằng độc lập các kênh RGB vì có thể làm lệch màu.

**Liên hệ đồ án:** CLAHE là thí nghiệm đối chứng cho ảnh thiếu sáng/độ tương phản thấp, không phải bước bắt buộc cho mọi ảnh món ăn.

---

## 3. Lọc trong miền không gian

### 3.1. Nguyên lý kernel, tương quan và tích chập

- Lọc không gian dùng mặt nạ/kernel trượt trên ảnh.
- Giá trị đầu ra tại một vị trí được tính từ các pixel lân cận và trọng số kernel:

$$
g(x,y)=\sum_s\sum_t w(s,t)f(x+s,y+t)
$$

- Tương quan và tích chập khác nhau ở thao tác lật kernel; với kernel đối xứng, kết quả tương ứng có thể giống nhau.
- Ở biên ảnh cần quy định padding như zero, replicate hoặc reflect.

**Liên hệ đồ án:** các bộ lọc làm mờ và toán tử gradient hoạt động dựa trên vùng lân cận pixel.

### 3.2. Bộ lọc làm mờ (thông thấp)

| Bộ lọc | Đặc điểm | Khi nào cân nhắc |
|---|---|---|
| Mean/Average (`cv2.blur`) | Trung bình các pixel trong cửa sổ; làm mượt nhưng có thể nhòe biên | Nhiễu nhẹ |
| Gaussian (`cv2.GaussianBlur`) | Trọng số lớn ở tâm và giảm dần theo khoảng cách | Giảm nhiễu trước khi tính gradient/Canny |
| Median (`cv2.medianBlur`) | Thay pixel bằng trung vị lân cận; phi tuyến | Nhiễu muối tiêu |

- Kernel lớn làm mờ mạnh hơn nhưng có thể xóa chi tiết.
- Với ảnh món ăn, cần thận trọng vì sợi mì, rau và bề mặt thức ăn là chi tiết quan trọng.
- Có thể thử Gaussian 3×3 và 5×5 như một thí nghiệm, không mặc định chọn kernel lớn.

### 3.3. Gradient và Sobel

- Biên thường xuất hiện ở nơi cường độ thay đổi nhanh.
- Sobel xấp xỉ đạo hàm theo hai hướng:

$$
G_x=\frac{\partial f}{\partial x},\quad
G_y=\frac{\partial f}{\partial y}
$$

- Độ lớn gradient:

$$
G=\sqrt{G_x^2+G_y^2}
$$

- Hướng gradient:

$$
\theta=\operatorname{atan2}(G_y,G_x)
$$

- Gradient giúp mô tả vị trí thay đổi cường độ, hình dạng và kết cấu.

### 3.4. Laplacian

- Laplacian dựa trên đạo hàm bậc hai theo không gian.
- Có thể làm nổi vùng thay đổi cường độ nhanh, nhưng nhạy với nhiễu.
- Thường cần làm mờ trước nếu ảnh có nhiễu đáng kể.

### 3.5. Canny Edge Detection

Các bước chính:
1. Gaussian Blur giảm nhiễu.
2. Tính gradient và hướng gradient.
3. Non-Maximum Suppression (NMS) giữ cực đại cục bộ để làm mảnh biên.
4. Double Threshold phân loại biên mạnh/yếu.
5. Hysteresis giữ biên yếu nếu nối với biên mạnh.

**Sobel và Canny khác nhau:**
- Sobel chủ yếu tính xấp xỉ gradient.
- Canny là quy trình phát hiện biên nhiều bước, dùng gradient nhưng bổ sung NMS và ngưỡng kép.

**Liên hệ đồ án:** biên có thể phản ánh đường viền bát, hình dạng nguyên liệu hoặc sợi thức ăn. Canny tạo ảnh biên; để dùng cho phân loại cần thiết kế descriptor có kích thước cố định, chẳng hạn mật độ biên hoặc histogram hướng gradient. Bản đồ biên không tự động trở thành vector đặc trưng.

---

## 4. Miền tần số: DFT, FFT và lọc

### 4.1. Biến đổi Fourier 2D

- DFT biểu diễn ảnh không gian thành tổng các thành phần tần số.
- FFT là thuật toán tính DFT hiệu quả hơn.
- Trong NumPy có thể dùng `np.fft.fft2()` để tính FFT 2D và `np.fft.fftshift()` để đưa thành phần tần số thấp về vùng tâm phổ khi hiển thị/phân tích.
- Tần số thấp thường tương ứng biến thiên chậm; tần số cao thường liên quan biến thiên nhanh, biên, chi tiết nhỏ và cả nhiễu.

### 4.2. Magnitude và Phase

- Biến đổi Fourier là đại lượng phức:

$$
F(u,v)=|F(u,v)|e^{j\phi(u,v)}
$$

- Magnitude $|F(u,v)|$: độ lớn thành phần tần số.
- Phase $\phi(u,v)$: thông tin pha, có vai trò quan trọng trong cấu trúc và vị trí không gian của ảnh.
- Khi trực quan hóa magnitude thường dùng log để nén dải động:

$$
S(u,v)=\log(1+|F(u,v)|)
$$


### 4.3. Lọc trong miền tần số

Quy trình tổng quát:
1. Tính Fourier Transform.
2. Dịch phổ nếu cần để thiết kế/hiển thị bộ lọc.
3. Nhân phổ với hàm lọc $H(u,v)$.
4. Tính biến đổi Fourier ngược để trở lại miền không gian.

- Low-pass filter giữ vùng tần số thấp và suy giảm tần số cao; thường tạo hiệu ứng làm mờ/giảm thành phần biến thiên nhanh.
- High-pass filter giữ hoặc nhấn mạnh thành phần tần số cao; có thể làm nổi chi tiết/biên nhưng cũng khuếch đại nhiễu.
- Các dạng bộ lọc có thể gồm Ideal, Butterworth và Gaussian.
- Ideal có đáp ứng cắt đột ngột và có thể gây ringing; Gaussian chuyển tiếp mượt hơn.
- Định lý tích chập: tích chập trong miền không gian tương ứng phép nhân trong miền tần số.

**Phân biệt:** FFT là phép biến đổi; Low-pass/High-pass là các bộ lọc áp dụng trên miền tần số.

### 4.4. FFT làm đặc trưng kết cấu

- Có thể tính FFT trên ảnh xám, lấy log-magnitude và chia phổ thành các vành đồng tâm.
- Tính năng lượng hoặc giá trị trung bình trong mỗi vành để tạo vector đặc trưng có kích thước cố định.
- Vector này có thể bổ sung thông tin về mức độ biến thiên/kết cấu.
- Có thể dùng cửa sổ Hanning để giảm ảnh hưởng biên khi phân tích phổ.

**Giới hạn:** không được mặc định món mịn luôn có một dạng phổ và món nhiều sợi luôn có dạng phổ khác. Cần kiểm tra bằng hình minh họa và kết quả phân loại thực tế.

---

## 5. Trích xuất đặc trưng thủ công

Mục tiêu là chuyển ảnh thành vector số có kích thước cố định để bộ phân loại truyền thống xử lý.

### 5.1. HSV Histogram – đặc trưng màu

- Chuyển ảnh RGB/BGR đúng cách sang HSV.
- Tính histogram trên các kênh đã chọn.
- Chuẩn hóa histogram.
- Ghép các histogram thành vector đặc trưng.

**Ưu điểm:** đơn giản, dễ trực quan hóa, biểu diễn phân bố màu.  
**Hạn chế:** không giữ vị trí không gian; món có màu tương tự có thể có histogram gần nhau.

### 5.2. HOG – Histogram of Oriented Gradients

- Tính gradient theo hai hướng.
- Chia ảnh thành cell nhỏ.
- Tính histogram hướng gradient trong từng cell.
- Chuẩn hóa theo block để giảm ảnh hưởng thay đổi độ sáng/độ tương phản cục bộ.
- Ghép các histogram thành vector HOG.

**Độ dài vector:** với cell 8×8, block 2×2, 9 hướng, ảnh 224×224 cho khoảng 26.000 chiều, quá dài cho SVM RBF trên hàng chục nghìn ảnh. Trong đồ án dùng ảnh xám 128×128 với cell 16×16 (khoảng 1.764 chiều); có thể thêm PCA nếu cần giảm chiều.

**Ưu điểm:** mô tả cấu trúc hình dạng và hướng biên.  
**Hạn chế:** có thể nhạy với tư thế, góc chụp và thay đổi hình dạng; vector có thể dài.

### 5.3. Canny/Gradient descriptor

- Canny cung cấp bản đồ biên.
- Có thể tính mật độ biên = số pixel biên / tổng số pixel.
- Có thể bổ sung histogram hướng gradient để mô tả hướng biên.
- Cần cố định cách tính để mọi ảnh tạo ra vector cùng kích thước.

**Lưu ý:** HOG đã dựa trên gradient (tương tự Sobel) nên thông tin biên bị trùng với descriptor Canny. Vì vậy trong đồ án Canny được dùng chủ yếu để minh họa và phân tích; chỉ đưa vào vector như một thí nghiệm bổ sung nếu còn thời gian, và phải có ablation chứng minh nó đóng góp.

### 5.4. FFT descriptor

- Chuyển ảnh sang grayscale.
- Tính FFT 2D, fftshift và log-magnitude.
- Chia phổ thành các vành tần số.
- Tính đặc trưng thống kê cho từng vành và ghép thành vector.

### 5.5. Ghép và chuẩn hóa đặc trưng

- Cấu hình chính: ghép HSV, HOG và FFT thành vector tổng hợp; Canny/gradient chỉ thêm khi thí nghiệm bổ sung.
- Các nhóm đặc trưng có số chiều và thang giá trị khác nhau.
- Dùng StandardScaler hoặc phương pháp chuẩn hóa thích hợp.
- Chỉ `fit` scaler trên Train; dùng scaler đã fit để `transform` Validation và Test.
- Nên thử từng nhóm riêng trước khi ghép để biết nhóm nào đóng góp hữu ích.

---

## 6. Thuật toán Machine Learning truyền thống

### 6.1. k-Nearest Neighbors (kNN)

- Với ảnh mới, tính khoảng cách giữa vector đặc trưng của ảnh đó và vector của các ảnh Train.
- Chọn k láng giềng gần nhất.
- Dự đoán lớp theo đa số phiếu hoặc quy tắc trọng số.

**Khoảng cách Euclid giữa hai vector đặc trưng:**

$$
d(\mathbf{x},\mathbf{y})=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$


- k nhỏ có thể nhạy với nhiễu; k lớn có thể làm ranh giới phân loại quá mượt.
- kNN dễ hiểu, phù hợp làm mô hình đối chứng.
- Khi dữ liệu lớn, dự đoán có thể chậm vì cần tìm láng giềng trong tập Train.
- Chuẩn hóa đặc trưng quan trọng vì các chiều có thang đo khác nhau.

### 6.2. Support Vector Machine (SVM)

- SVM tìm siêu phẳng phân tách các lớp với margin lớn.
- Với bài toán nhiều lớp, thư viện thường triển khai chiến lược đa lớp như one-vs-one hoặc one-vs-rest.
- Kernel RBF cho phép mô hình hóa ranh giới phi tuyến trong không gian đặc trưng.

Hai tham số thường cần khảo sát:
- **C:** điều chỉnh mức phạt cho lỗi phân loại; C lớn thường cố gắng phân loại đúng dữ liệu Train hơn nhưng có thể tăng nguy cơ overfit.
- **gamma:** điều chỉnh phạm vi ảnh hưởng của một điểm trong kernel RBF; gamma lớn tạo ranh giới phức tạp hơn, gamma nhỏ tạo ảnh hưởng rộng hơn.

**Lý do chọn:** phù hợp làm mô hình truyền thống trên vector đặc trưng thủ công; có thể so sánh với kNN và phân tích tác động của từng nhóm đặc trưng.

**Quy trình:** scaler chỉ fit trên Train; chọn C/gamma bằng Validation hoặc cross-validation trên Train; sau khi chốt mới đánh giá Test.

**Chi phí tính toán:** thời gian huấn luyện SVM RBF tăng nhanh theo số mẫu (xấp xỉ giữa bình phương và lập phương). Với khoảng 17.600 mẫu Train và 30 lớp, có thể tune C/gamma trên một subset Train phân tầng rồi huấn luyện lại trên toàn bộ Train. Phương án dự phòng: PCA trước SVC, hoặc dùng bộ phân loại tuyến tính (`LinearSVC`, `SGDClassifier`).

**Mất cân bằng lớp:** `class_weight='balanced'` tăng mức phạt cho lỗi ở lớp ít mẫu; cần so sánh Macro-F1 có và không dùng tham số này.

---

## 7. Deep Learning và Transfer Learning

### 7.1. CNN

- CNN dùng các lớp convolution để học đặc trưng từ dữ liệu.
- Các lớp đầu thường học mẫu đơn giản như cạnh, hướng và tương phản.
- Các lớp sâu hơn kết hợp đặc trưng thành mẫu phức tạp hơn.
- Pooling/stride giúp thay đổi kích thước biểu diễn; các lớp phân loại cuối đưa ra điểm số cho từng lớp.

**Liên hệ môn học:** convolution trong CNN có liên hệ với phép tích chập/lọc không gian, nhưng kernel của CNN được học thông qua quá trình tối ưu thay vì chỉ do người thiết kế đặt sẵn.

### 7.2. Transfer Learning

- Dùng mô hình đã huấn luyện trên tập dữ liệu lớn làm backbone trích xuất đặc trưng.
- Thay lớp phân loại cuối bằng classifier phù hợp với số lớp món ăn (30 lớp).
- Giảm thời gian và nhu cầu dữ liệu so với huấn luyện từ đầu.

Hai giai đoạn:
1. **Feature extraction / Frozen backbone:** đóng băng backbone, chỉ huấn luyện classifier mới.
2. **Fine-tuning:** mở một số lớp cuối và huấn luyện với learning rate nhỏ để thích nghi với dataset món ăn.

### 7.3. MobileNetV2

- Kiến trúc CNN tương đối nhẹ, phù hợp khi tài nguyên tính toán có giới hạn.
- Sử dụng depthwise separable convolution và các cấu trúc inverted residual/linear bottleneck.
- Có thể dùng trọng số pretrained ImageNet.
- Phù hợp để làm nhánh Deep Learning có chi phí triển khai tương đối vừa phải.

### 7.4. Huấn luyện

- Loss thường dùng cho phân loại đa lớp: categorical cross-entropy hoặc sparse categorical cross-entropy tùy cách mã hóa nhãn.
- Optimizer có thể dùng Adam.
- Theo dõi loss và accuracy trên Train/Validation.
- Early Stopping giúp dừng khi Validation không còn cải thiện.
- Checkpoint lưu trọng số tốt nhất theo metric Validation.
- Fine-tune với learning rate nhỏ. Khi mở một số khối cuối, giữ các lớp Batch Normalization ở chế độ suy luận (gọi backbone với `training=False` trong Keras); nếu không, thống kê BN bị cập nhật theo batch nhỏ và có thể làm accuracy Validation tụt đột ngột.

### 7.5. Data Augmentation

- Có thể dùng lật ngang, xoay nhẹ, crop/zoom nhẹ hoặc thay đổi độ sáng vừa phải.
- Chỉ áp dụng augmentation cho Train.
- Không augmentation Validation/Test.
- Phép biến đổi phải giữ nguyên ý nghĩa nhãn; không dùng biến đổi quá mạnh làm món ăn mất đặc trưng.

---

## 8. Chia Train / Validation / Test và chống Data Leakage

### 8.1. Vai trò các tập

| Tập | Tỉ lệ và số ảnh (split gốc) | Vai trò |
|---|---:|---|
| Train | khoảng 70% (17.581 ảnh) | Học tham số mô hình và fit các bước tiền xử lý có học |
| Validation | khoảng 10% (2.515 ảnh) | Chọn siêu tham số, so sánh pipeline, early stopping |
| Test | khoảng 20% (5.040 ảnh) | Đánh giá cuối cùng sau khi đã chốt mô hình |

Đồ án giữ nguyên split gốc của dataset (không chia lại); chỉ loại ảnh trùng hoặc nhãn xung đột khỏi manifest. Cần kiểm tra mỗi lớp đều có đủ mẫu ở cả ba tập sau khi làm sạch.

### 8.2. Stratified Split và Group Split

- Stratified split cố gắng giữ tỉ lệ lớp giữa các tập.
- Nếu ảnh có nhóm liên quan (ảnh gốc và ảnh chỉnh sửa, burst/sequence, ảnh gần trùng hoặc cùng nguồn), cần tránh đưa các ảnh cùng nhóm vào nhiều tập.
- Có thể cần group split hoặc quy trình chia theo nhóm kết hợp kiểm tra phân bố lớp.
- Trong scikit-learn, `StratifiedGroupKFold` vừa giữ tỉ lệ lớp vừa không để cùng một nhóm ở hai fold; có thể dùng để tạo split hoặc cross-validation khi đã gom nhóm ảnh trùng/gần trùng.

### 8.3. Data Leakage

Các tình huống gây leakage:
- Ảnh trùng/gần trùng nằm ở Train và Test.
- Augmentation được tạo trước khi chia, khiến bản gốc và bản biến đổi rơi vào các tập khác nhau.
- Scaler hoặc bước chọn đặc trưng được fit trên toàn bộ dữ liệu trước khi chia.
- Dùng Test để chọn tham số hoặc chọn checkpoint.

**Nguyên tắc:** chia dữ liệu trước; fit scaler trên Train; chọn cấu hình bằng Validation; Test chỉ dùng ở bước đánh giá cuối.

### 8.4. Tái lập thực nghiệm

- Cố định random seed.
- Lưu danh sách file của từng tập.
- Lưu mapping nhãn, cấu hình tiền xử lý và phiên bản thư viện.
- Lưu cấu hình mô hình, tham số, lịch sử huấn luyện và checkpoint.

### 8.5. Mất cân bằng lớp

- Trong Train, tỉ lệ lớp nhiều nhất so với ít nhất khoảng 3,5 : 1, nên Accuracy có thể bị lệch về các lớp lớn như Bun bo Hue, Banh mi.
- Validate (2.515 ảnh) và Test (5.040 ảnh) nhỏ hơn Train; lớp có ít mẫu ở hai tập này cho chỉ số theo lớp nhiễu hơn, nên cần nêu số mẫu theo lớp khi báo cáo.
- Biện pháp: stratified split, dùng Macro-F1 làm chỉ số chính, thử `class_weight` (SVM và Keras), augmentation hợp lý cho Train. Không nhân bản ảnh trước khi chia split.

---

## 9. Đánh giá mô hình

### 9.1. Accuracy

Tỉ lệ dự đoán đúng trên tổng số mẫu. Có thể gây hiểu nhầm khi các lớp mất cân bằng.

### 9.2. Precision, Recall và F1-score

- Precision: trong số mẫu được dự đoán thuộc một lớp, có bao nhiêu mẫu đúng.
- Recall: trong số mẫu thực sự thuộc một lớp, mô hình tìm đúng được bao nhiêu.
- F1-score: trung bình điều hòa của Precision và Recall.


$$
F1=2\cdot\frac{Precision\cdot Recall}{Precision+Recall}
$$


### 9.3. Macro-F1

- Tính F1 riêng cho từng lớp rồi lấy trung bình không trọng số.
- Mỗi lớp có mức đóng góp như nhau, do đó hữu ích khi số ảnh mỗi lớp không đồng đều.

### 9.4. Confusion Matrix

- Hàng thường biểu diễn nhãn thật, cột biểu diễn nhãn dự đoán (cần ghi rõ quy ước trong báo cáo).
- Cho biết những lớp thường bị nhầm lẫn.
- Có thể chọn các cặp món nhầm nhiều để phân tích màu sắc, kết cấu, hình dạng, góc chụp và nền.

### 9.5. Overfitting và Underfitting

- Overfitting: Train tốt nhưng Validation kém hoặc khoảng cách hai tập tăng rõ.
- Underfitting: cả Train và Validation đều kém.
- Có thể cân nhắc augmentation hợp lý, regularization, dropout, early stopping, giảm độ phức tạp hoặc điều chỉnh learning rate tùy nguyên nhân.

### 9.6. So sánh công bằng

- Các mô hình phải dùng cùng danh sách Test.
- Chọn cấu hình bằng Validation.
- Báo cáo Accuracy, Macro-F1 và các metric theo lớp.
- Có thể báo cáo thời gian trích xuất đặc trưng, huấn luyện và suy luận; cần nêu rõ môi trường đo.
- Không dùng Test để điều chỉnh mô hình.

### 9.7. Top-k accuracy

- Top-3 accuracy cho biết nhãn đúng có nằm trong ba dự đoán điểm cao nhất hay không.
- Với 30 lớp có nhiều món giống nhau về hình thức, Top-3 cho thấy mô hình "gần đúng" ở mức nào; vẫn báo cáo cùng Accuracy và Macro-F1, không thay thế chúng.

### 9.8. Các nhóm món có thể bị nhầm (giả thuyết cần kiểm chứng)

Dựa trên tên lớp, có thể dự đoán một số nhóm dễ nhầm, nhưng chỉ kết luận sau khi xem confusion matrix thực tế:
- Banh chung và Banh tet (hình khối, lá gói).
- Banh beo, Banh bot loc, Banh khot, Banh can, Banh xeo (bánh nhỏ, màu vàng/trắng, nhiều topping).
- Bun bo Hue, Bun rieu, Hu tieu, Banh canh, Mi quang, Cao lau (món sợi trong tô nước hoặc trộn).
- Banh cuon và Goi cuon (món cuốn).

---

## 10. Thiết kế thực nghiệm (Ablation Study)

Mục tiêu là xác định từng thành phần có đóng góp gì, không chỉ tìm một kết quả Accuracy cao.

### 10.1. Nhánh đặc trưng thủ công
1. HSV Histogram riêng.
2. HOG riêng.
3. Canny/gradient descriptor riêng.
4. FFT descriptor riêng.
5. Một số tổ hợp đặc trưng.
6. SVM so với kNN trên cùng đặc trưng.

### 10.2. Tiền xử lý
1. Không CLAHE so với có CLAHE.
2. Không Gaussian so với Gaussian kernel nhỏ.
3. Resize trực tiếp so với giữ tỉ lệ + padding.
4. Kích thước 128×128 so với 224×224 nếu đủ thời gian.

### 10.3. Deep Learning
1. Frozen backbone.
2. Fine-tune một số layer cuối.
3. Có/không augmentation (nếu muốn kiểm chứng và đủ thời gian).

### 10.4. Mô hình lai và độ bền vững
1. Mô hình lai: nối vector pooled của MobileNetV2 với đặc trưng HSV/FFT rồi huấn luyện SVM hoặc Logistic Regression, hoặc kết hợp xác suất hai nhánh (late fusion).
2. Độ bền vững: đánh giá trên Test bị biến đổi (xem mục 16).

### 10.5. Nguyên tắc thực nghiệm
- Mỗi lần so sánh chỉ thay đổi một yếu tố chính.
- Giữ split và tập Test cố định.
- Ghi lại cả trường hợp không cải thiện.
- Không kết luận một phép xử lý tốt chỉ dựa vào một vài ảnh trực quan; cần metric trên Validation/Test.

---

## 11. Demo và thông tin dinh dưỡng

### 11.1. Nhận dạng
- Ảnh đầu vào phải đi qua đúng pipeline tiền xử lý đã dùng khi huấn luyện.
- Hiển thị nhãn dự đoán và top-k nếu cần.
- Điểm softmax hoặc decision score không mặc nhiên là xác suất chắc chắn đã hiệu chỉnh.

### 11.2. Ảnh trung gian trong demo
- Demo cần cho nạp ảnh hoặc camera và hiển thị kết quả từng bước: ảnh gốc, resize, ảnh xám, các kênh H/S/V, ảnh sau Gaussian/CLAHE, biên Sobel hoặc Canny, phổ FFT magnitude, hình minh họa HOG, rồi dự đoán top-3.
- Mục đích: cho thấy các kỹ thuật xử lý ảnh thực sự được dùng trong pipeline, không chỉ chạy một mô hình hộp đen.

### 11.3. Dinh dưỡng và calo
- Dùng bảng dữ liệu tham khảo theo món, có nguồn, đơn vị và khẩu phần.
- Người dùng chọn khẩu phần hoặc khối lượng để hệ thống ước lượng theo dữ liệu tham chiếu.
- Không tuyên bố suy ra chính xác calo chỉ từ ảnh vì ảnh đơn lẻ không cho biết đầy đủ khối lượng và thành phần nguyên liệu.

### 11.4. Món tương tự
- Top-k phân loại là các lớp có điểm dự đoán cao, không nhất thiết là món tương tự nhất.
- Nếu triển khai tìm món tương tự, có thể trích embedding từ backbone, chuẩn hóa vector và dùng cosine similarity để tìm các ảnh/món gần nhau trong không gian embedding.
- Cần mô tả đây là tương đồng theo biểu diễn học được, không nhất thiết tương đương tương đồng dinh dưỡng hoặc hương vị.
- Bản đơn giản: lấy vector pooled của MobileNetV2 (trước lớp phân loại), chuẩn hóa L2, rồi tính cosine similarity giữa ảnh đầu vào và các ảnh Train; lấy ảnh gần nhất và suy ra món tương ứng.

---

## 12. Bảng quyết định thiết kế (vì sao chọn, vì sao không chọn phương án khác)

| Quyết định | Phương án thay thế | Lý do chọn | Bằng chứng cần có |
|---|---|---|---|
| Đặc trưng màu HSV histogram | RGB histogram, LAB | Tách sắc màu khỏi độ sáng, dễ giải thích | Ablation HSV riêng so với RGB (nếu có thời gian) |
| HOG cho hình dạng/cấu trúc | LBP, SIFT/ORB, mật độ biên Canny | Mô tả hướng gradient có chuẩn hóa theo block; đã thành thuật toán quen thuộc | Accuracy/Macro-F1 của HOG riêng |
| FFT năng lượng theo vành | Gabor, LBP (kết cấu) | Gắn trực tiếp bài giảng miền tần số; vector ngắn | Ablation có và không FFT |
| Canny chỉ minh họa | Đưa vào vector | HOG đã chứa thông tin gradient; tránh trùng | Ảnh minh họa; thí nghiệm P3 nếu làm |
| SVM RBF (mô hình chính) | Random Forest, Logistic Regression | Ranh giới phi tuyến, hợp vector chiều trung bình | So sánh trên cùng vector đặc trưng |
| kNN (đối chứng) | Bỏ | Đơn giản, làm mốc | So sánh SVM và kNN |
| MobileNetV2 | ResNet50, EfficientNet, CNN tự xây | Nhẹ, có pretrained, phù hợp thời gian và tài nguyên Kaggle | Frozen so với fine-tune; (tùy chọn) so với một backbone khác |
| Transfer Learning | Train từ đầu | Ít dữ liệu và thời gian hơn | Learning curve; không khẳng định luôn tốt hơn |
| Gaussian nhẹ (3×3) | Median, không lọc | Giảm nhiễu trước gradient mà ít mất chi tiết | Ablation có và không Gaussian |
| CLAHE trên kênh sáng | Equalization toàn cục, không dùng | Tăng tương phản cục bộ, tránh lệch màu | Ablation; chấp nhận kết quả không cải thiện |
| Resize 224×224 (CNN), 128×128 xám (HOG) | Kích thước khác | Khớp đầu vào MobileNetV2; giữ vector HOG ngắn | So sánh 128 và 224 (P3) |
| Giữ split gốc 70/10/20 sau khi loại ảnh trùng | Chia lại 70/15/15 hoặc chia ngẫu nhiên | Split có sẵn; SHA256 cho thấy trùng chỉ chiếm khoảng 0,3% nên loại bản sao là đủ, tránh leakage mà không đổi cách chia | Bảng số ảnh trước/sau làm sạch; số cặp pHash khác split |
| Macro-F1 làm chỉ số chính | Chỉ Accuracy | Dữ liệu mất cân bằng 3,5 : 1 | Báo cáo cả Accuracy, Top-3, F1 từng lớp |

Với mỗi dòng, chuẩn bị trả lời ba câu: vì sao chọn, vì sao không chọn phương án thay thế, và thực nghiệm nào chứng minh.

---

## 13. Câu hỏi giảng viên có thể hỏi

**Vì sao phải resize ảnh?**  
Để đưa ảnh về kích thước đầu vào thống nhất cho bộ trích đặc trưng và mô hình. Kích thước cần cân bằng giữa giữ chi tiết và chi phí tính toán.

**Vì sao cần quan tâm sampling và quantization?**  
Đó là hai quá trình tạo ảnh số từ tín hiệu liên tục: rời rạc hóa tọa độ và rời rạc hóa giá trị cường độ.

**BGR khác RGB thế nào?**  
Khác thứ tự ba kênh màu. OpenCV thường đọc ảnh theo BGR; nếu đưa nhầm thứ tự vào pipeline RGB thì màu bị diễn giải sai.

**Vì sao dùng HSV Histogram?**  
HSV tách sắc màu, độ bão hòa và độ sáng, giúp mô tả phân bố màu. Tuy nhiên histogram không lưu vị trí pixel và vẫn có thể bị ảnh hưởng bởi ánh sáng.

**Vì sao làm mờ trước Canny?**  
Nhiễu có thể tạo biến thiên cường độ giả; Gaussian làm giảm thành phần nhiễu trước khi tính gradient, giúp hạn chế biên giả.

**Sobel khác Canny thế nào?**  
Sobel tính xấp xỉ gradient. Canny dùng gradient nhưng bổ sung làm mờ, NMS, ngưỡng kép và hysteresis để tạo bản đồ biên mảnh, liên tục hơn.

**FFT khác bộ lọc tần số thế nào?**  
FFT chuyển ảnh sang miền tần số. Bộ lọc tần số nhân phổ với hàm lọc rồi biến đổi ngược về miền không gian.

**Magnitude và phase khác nhau thế nào?**  
Magnitude biểu diễn độ lớn thành phần tần số; phase biểu diễn pha và có vai trò quan trọng đối với cấu trúc/vị trí không gian.

**Vì sao FFT có thể làm đặc trưng?**  
Phân bố năng lượng theo vùng tần số có thể mô tả một phần đặc điểm kết cấu. Hiệu quả phải được kiểm chứng bằng thực nghiệm.

**HOG là gì?**  
HOG mô tả phân bố hướng gradient trong các cell và chuẩn hóa theo block để tạo vector đặc trưng hình dạng/cấu trúc.

**Vì sao dùng SVM RBF?**  
SVM tìm ranh giới phân lớp có margin lớn; RBF hỗ trợ ranh giới phi tuyến trên vector đặc trưng thủ công. C và gamma cần được chọn bằng Validation/cross-validation trên Train.

**kNN tính khoảng cách giữa những gì?**  
Trong đồ án này, kNN tính khoảng cách giữa các vector đặc trưng của ảnh, không phải trực tiếp giữa tọa độ pixel của hai ảnh.

**Vì sao cần StandardScaler?**  
Các nhóm đặc trưng có thang đo khác nhau; chuẩn hóa giúp tránh nhóm có giá trị lớn chi phối khoảng cách hoặc quá trình học. Scaler chỉ fit trên Train.

**Vì sao dùng MobileNetV2?**  
Đây là kiến trúc tương đối nhẹ, có pretrained weights và phù hợp với giới hạn thời gian/tài nguyên. Có thể tận dụng đặc trưng đã học rồi fine-tune cho 30 lớp món ăn.

**Vì sao không train CNN từ đầu?**  
Transfer Learning thường tiết kiệm dữ liệu và thời gian hơn trong bối cảnh đồ án; đây là lựa chọn thực nghiệm phù hợp, không phải khẳng định luôn tốt hơn trong mọi trường hợp.

**Train, Validation và Test khác nhau thế nào?**  
Train dùng để học; Validation dùng chọn cấu hình và theo dõi quá trình; Test dùng đánh giá cuối cùng sau khi chốt mô hình.

**Data leakage là gì?**  
Thông tin từ tập đánh giá lọt vào quá trình huấn luyện/chọn mô hình, ví dụ ảnh trùng giữa Train và Test hoặc fit scaler trên toàn bộ dữ liệu.

**Vì sao Macro-F1 quan trọng?**  
Macro-F1 tính trung bình F1 của từng lớp với trọng số bằng nhau, giúp nhìn rõ hiệu quả ở các lớp ít ảnh.

**Nếu Train accuracy cao nhưng Validation accuracy thấp thì sao?**  
Đó là dấu hiệu có thể overfit. Cần xem learning curve, dữ liệu, augmentation, regularization và độ phức tạp mô hình.

**Vì sao không dùng top-3 dự đoán làm món tương tự?**  
Top-3 là các lớp có điểm phân loại cao nhất cho ảnh đầu vào; món tương tự nên được xác định bằng embedding và độ tương đồng vector nếu muốn đo similarity.

**Có thể tính calo chính xác từ ảnh không?**  
Không thể chỉ từ ảnh RGB thông thường. Hệ thống chỉ nên tra cứu/ước lượng theo món và khẩu phần tham chiếu do người dùng cung cấp.

**Vì sao Canny không nằm trong vector đặc trưng chính?**  
HOG đã dựa trên gradient nên Canny mang thông tin biên gần như trùng; giữ Canny để minh họa và phân tích, chỉ thêm vào vector như thí nghiệm bổ sung có ablation.

**Vì sao HOG tính trên ảnh 128×128 với cell 16×16?**  
Cấu hình mặc định trên ảnh 224×224 cho khoảng 26.000 chiều, làm SVM RBF rất chậm; cấu hình đã chọn cho khoảng 1.764 chiều, vẫn giữ cấu trúc hướng gradient chính.

**Vì sao không dùng Random Forest hoặc ResNet?**  
Không phải vì chúng sai, mà vì SVM RBF phù hợp vector chiều trung bình và có lý thuyết margin dễ trình bày, còn MobileNetV2 nhẹ hơn và hợp giới hạn thời gian/GPU. Có thể nêu đây là hướng so sánh mở rộng.

**Dataset mất cân bằng thì xử lý thế nào?**  
Dữ liệu Train có tỉ lệ lớp lớn nhất so với nhỏ nhất khoảng 3,5 : 1; dùng Macro-F1 làm chỉ số chính, thử `class_weight`, và báo cáo số mẫu từng lớp.

**Vì sao báo cáo thêm Top-3 accuracy?**  
Nhiều món giống nhau về hình thức; Top-3 cho biết nhãn đúng có nằm trong ba gợi ý đầu hay không, nhưng không thay thế Accuracy và Macro-F1.

**Vì sao giữ BatchNorm đóng băng khi fine-tune?**  
Batch nhỏ làm thống kê BN cập nhật không ổn định và có thể phá đặc trưng pretrained; giữ BN ở chế độ suy luận giúp fine-tune ổn định hơn.

**Cải tiến của đồ án so với baseline là gì?**  
Nêu cụ thể: baseline là nhánh truyền thống (HSV + HOG + FFT với SVM) và MobileNetV2 frozen; cải tiến là fine-tune kèm augmentation, và (nếu làm) mô hình lai ghép đặc trưng thủ công với đặc trưng CNN. Chỉ khẳng định cải tiến có ích khi có số liệu so sánh trên cùng Test.

**Ảnh đầu vào của bài toán có đặc điểm gì?**  
Trả lời bằng thống kê đã đo (kích thước, kênh màu, điều kiện chụp, phân bố lớp), không trả lời theo phỏng đoán.

**Mô hình có bền vững với nhiễu, ánh sáng, mờ không?**  
Trả lời bằng biểu đồ Macro-F1 theo mức cường độ của từng phép biến đổi; nêu nhánh nào suy giảm nhanh hơn và giải thích bằng lý thuyết (gradient khuếch đại nhiễu, mất tần số cao khi mờ, chuẩn hóa ánh sáng).

**Vì sao giữ nguyên split gốc của dataset?**  
Dataset đã chia sẵn Train/Validate/Test (khoảng 70/10/20). Sau khi rà soát, ảnh trùng tuyệt đối chỉ chiếm khoảng 0,3% (66 bản sao thừa trên 25.136 ảnh), nên loại các bản sao khỏi manifest là đủ để tránh rò rỉ mà không phải chia lại. Nếu quét pHash toàn bộ cho thấy nhiều cặp gần trùng khác split thì cần xem xét lại.

**Ảnh trùng khác nhãn được xử lý thế nào?**  
Cùng một tệp xuất hiện ở hai lớp là nhãn nhiễu chắc chắn. Xem ảnh để xác định nhãn đúng; nếu không chắc (ví dụ Bun bo Hue và Bun rieu) thì loại mọi bản khỏi manifest, ghi quyết định vào CSV và không sửa dữ liệu gốc.

---

## 14. Pipeline tổng thể và đặc điểm ảnh đầu vào (phiếu điểm 1.1)

```
Ảnh đầu vào
   -> Tiền xử lý (resize, chuẩn hóa, Gaussian, CLAHE; augmentation chỉ ở Train)
   -> Trích đặc trưng / mô hình
        Nhánh A: HSV + HOG + FFT -> SVM / kNN
        Nhánh B: MobileNetV2 (frozen, fine-tune)
   -> Nhận dạng (nhãn, top-3)
   -> Kết quả (tên món, thông tin dinh dưỡng tham khảo)
```

Các đặc điểm ảnh cần khảo sát và ghi vào báo cáo (chỉ ghi sau khi đã kiểm tra thực tế):

| Nội dung | Cách khảo sát |
|---|---|
| Nguồn ảnh | Ghi tác giả, URL, ngày truy cập của dataset Kaggle; nêu nguồn gốc ảnh nếu dataset có mô tả |
| Kích thước | Thống kê rộng, cao, tỉ lệ khung hình (nhỏ nhất, trung vị, lớn nhất) |
| Kênh màu và định dạng | Kiểm tra số kênh (RGB, xám, RGBA), định dạng tệp, ảnh lỗi |
| Điều kiện chụp | Xem mẫu ngẫu nhiên: ánh sáng, nền, góc chụp, nhiều món, có người, ảnh có chữ |
| Chất lượng | Mờ, nhiễu, quá tối/quá sáng, ảnh trùng |
| Phân bố lớp | Bảng số ảnh theo lớp, tỉ lệ nhiều nhất so với ít nhất |

---

## 15. Tham số quan trọng cần giải thích (phiếu điểm 1.3)

| Thành phần | Tham số | Ý nghĩa | Cách chọn |
|---|---|---|---|
| HSV histogram | Số bin H, S, V | Độ chi tiết biểu diễn màu | Thử vài cấu hình trên Validation |
| Gaussian | Kích thước kernel, sigma | Mức làm mờ | 3×3 hoặc 5×5; kiểm tra bằng ablation |
| CLAHE | `clipLimit`, `tileGridSize` | Giới hạn khuếch đại tương phản, kích thước ô | Thử quanh giá trị mặc định trong ví dụ OpenCV (clipLimit khoảng 2, ô 8×8) |
| Canny | Ngưỡng thấp/cao, kích thước Sobel | Độ nhạy biên | Tỉ lệ cao : thấp khoảng 2:1 đến 3:1 |
| HOG | Kích thước cell, block, số hướng | Chi tiết và độ dài vector | 16×16, 2×2, 9 trên ảnh xám 128×128 |
| FFT | Số vành, log-magnitude | Độ phân giải theo tần số | Khoảng 8–16 vành |
| SVM RBF | C, gamma, `class_weight` | C: mức phạt lỗi; gamma: tầm ảnh hưởng một mẫu | Lưới theo thang log, chọn bằng Validation |
| kNN | k, độ đo khoảng cách | Số láng giềng | Thử một vài giá trị k lẻ |
| MobileNetV2 | Learning rate, batch size, số epoch, số khối mở, dropout | Điều khiển hội tụ và overfitting | Giai đoạn 1 lr lớn hơn, giai đoạn 2 lr nhỏ; early stopping |
| Augmentation | Biên độ xoay, zoom, độ sáng | Mức đa dạng dữ liệu Train | Vừa phải, không làm đổi bản chất món ăn |

---

## 16. Độ bền vững (phiếu điểm 2.5)

Mục tiêu là xem mô hình thay đổi thế nào khi điều kiện ảnh khác với dữ liệu huấn luyện. Các kỳ vọng dưới đây là giả thuyết cần kiểm chứng, không phải kết luận.

| Biến đổi | Mô phỏng điều gì | Cách tạo (gợi ý) | Giả thuyết liên hệ lý thuyết |
|---|---|---|---|
| Độ sáng/gamma | Ánh sáng khác nhau | `cv2.convertScaleAbs`, hiệu chỉnh gamma | Đặc trưng màu theo H, S ít nhạy hơn V; CLAHE có thể bù |
| Nhiễu Gaussian | Nhiễu cảm biến | Cộng nhiễu chuẩn bằng NumPy | Gradient khuếch đại nhiễu nên HOG dễ giảm; Gaussian blur có thể bù |
| Nhiễu muối tiêu | Điểm ảnh hỏng | Đặt ngẫu nhiên điểm 0 hoặc 255 | Median phù hợp hơn Gaussian |
| Làm mờ | Rung tay, lấy nét kém | `cv2.GaussianBlur` | Mất tần số cao nên đặc trưng FFT vành ngoài và HOG giảm |
| Giảm độ phân giải | Ảnh nhỏ, nén mạnh | Thu nhỏ rồi phóng lại | Mất chi tiết kết cấu |
| Xoay/cắt nhẹ | Góc chụp khác | Biến đổi hình học | HOG nhạy hướng; CNN có thể bền hơn nếu có augmentation |
| Nén JPEG | Chất lượng nén thấp | `cv2.imencode` với chất lượng thấp | Tạo khối, ảnh hưởng gradient |

Nguyên tắc:
- Biến đổi chỉ áp dụng trên bản sao của tập Test; không dùng để tune; cố định seed và ghi rõ mức cường độ.
- Không huấn luyện lại mô hình cho từng điều kiện, trừ khi thí nghiệm nói rõ đang kiểm tra tác dụng của augmentation.
- Ngoài biến đổi nhân tạo, nên có một bộ ảnh tự chụp khác phân phối (khoảng 50–100 ảnh) và ghi rõ cách gán nhãn.
- Kết quả trình bày bằng biểu đồ Macro-F1 theo mức cường độ cho từng mô hình.

---

## 17. Tài liệu tham khảo gợi ý (phiếu điểm 3.4)

Kiểm tra lại thông tin xuất bản trước khi đưa vào báo cáo, và dùng nhất quán IEEE hoặc APA.

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, Pearson. Slide môn học ghi "4rd edition, 2008", nhưng bản năm 2008 là lần xuất bản thứ 3 và lần thứ 4 ra năm 2018; hãy ghi đúng lần xuất bản của cuốn bạn thực sự dùng.
2. J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 8, no. 6, pp. 679–698, 1986.
3. N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2005.
4. C. Cortes and V. Vapnik, "Support-vector networks," *Mach. Learn.*, vol. 20, pp. 273–297, 1995.
5. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, 1994, pp. 474–485.
6. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE CVPR*, 2018.
7. G. Bradski, "The OpenCV library," *Dr. Dobb's Journal of Software Tools*, 2000.
8. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
9. TensorFlow/Keras: trích dẫn theo hướng dẫn chính thức của dự án.
10. Dataset Kaggle `quandang/vietnamese-foods`: ghi tác giả, URL và ngày truy cập.
11. P. K. Anh, slide bài giảng Xử lý ảnh số (các buổi 1–4 và giới thiệu OpenCV), Trường Đại học Công nghệ Kỹ thuật TP.HCM.

---

## 18. Từ khóa cần nắm

sampling, quantization, spatial resolution, intensity resolution, pixel, neighborhood, BGR, RGB, grayscale, HSV, histogram, histogram equalization, CLAHE, interpolation, kernel, correlation, convolution, padding, Gaussian, Median, Sobel, Laplacian, Canny, gradient, NMS, hysteresis, DFT, FFT, fftshift, magnitude, phase, low-pass, high-pass, HOG, feature vector, StandardScaler, kNN, Euclidean distance, SVM, margin, RBF, C, gamma, CNN, Transfer Learning, MobileNetV2, fine-tuning, augmentation, Train/Validation/Test, stratified split, group split, data leakage, Accuracy, Precision, Recall, F1, Macro-F1, confusion matrix, overfitting, underfitting, class_weight, PCA, cosine similarity, Top-k accuracy, StratifiedGroupKFold, baseline, late fusion, robustness, FPS.
