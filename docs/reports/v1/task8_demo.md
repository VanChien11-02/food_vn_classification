# V1 · Task 8 — Nghiệm thu ứng dụng Streamlit

[Mục lục báo cáo](../../bao_cao.md) · [Ảnh thử](../../../samples/)

**Ngày tổng hợp:** 08/12/2026  
**Ứng dụng:** `food_vn_app`  
**Trạng thái:** Hoàn thành demo local theo kết quả kiểm thử do người thực hiện cung cấp; chưa nghiệm thu độc lập source hoặc hosting công khai.  
**Source:** https://github.com/VanChien11-02/food_vn_classification

## 1. Mục tiêu và phạm vi

Đưa hai mô hình đã khóa và đánh giá ở Task 7 vào ứng dụng nhận dạng ảnh tĩnh, cho phép tải ảnh JPG/PNG, hiển thị tên món tiếng Việt và ba ứng viên xếp hạng, đồng thời minh họa các kỹ thuật xử lý ảnh. Không huấn luyện lại, không thay đổi split, nhãn, trọng số hoặc cấu hình mô hình chính thức.

Ứng dụng local là hình thức đáp ứng mục demo của tài liệu `YeuCau_DoAn_XuLyAnh.pdf`, trang 2–3. Tài liệu chấp nhận website và ứng dụng desktop, không bắt buộc hosting online. Phạm vi đã xác nhận không bao gồm kiểm thử hosting, camera, dinh dưỡng hay tính calo; các chức năng này chưa có bằng chứng trong biên bản được cung cấp. Nếu đã triển khai thì bổ sung minh chứng; nếu chưa thì ghi rõ phạm vi. Dinh dưỡng là nội dung gợi ý của đề tài, không phải yêu cầu bắt buộc chung trong PDF.

## 2. Input, output và lý do thực hiện

| Thành phần | Input | Xử lý / lý do | Output |
|---|---|---|---|
| Nạp mô hình | Checkpoint, revision, mapping | Kiểm tra SHA-256 và dùng đúng artifact để tái lập Task 7 | CNN và SVM sẵn sàng inference |
| Đầu vào | Tệp JPG/PNG, lựa chọn model | Đọc ảnh RGB và tiền xử lý nhất quán với đánh giá | Ảnh đầu vào hợp lệ |
| Nhánh CNN | RGB uint8, resize 224×224 | MobileNetV2 fine-tuned, chuẩn hóa bên trong model | Top-1 và Top-3 theo Softmax |
| Nhánh SVM | RGB | Trích xuất HSV 32, HOG 1764, FFT 16; ghép đúng thứ tự và đưa qua pipeline đã lưu | Top-1 và Top-3 theo điểm OVR |
| Trực quan hóa | Ảnh đầu vào | Minh họa kiến thức xử lý ảnh, tách khỏi pipeline phân loại | 11 ảnh trung gian và 1 histogram theo kiểm thử |
| Giao diện | Kết quả inference, ánh xạ lớp | Hiển thị tên món tiếng Việt có dấu; cho phép đổi model trên cùng ảnh | Kết quả trực quan cho người dùng |

Sơ đồ logic (theo pipeline đã chốt, không khẳng định cấu trúc file source thực tế):

```text
Ảnh JPG/PNG → RGB
  ├─ Resize 224×224 → MobileNetV2 → Softmax → Top-1 / Top-3
  ├─ HSV + HOG + FFT → vector 1812 → SVM pipeline → predict / OVR
  └─ Minh họa xử lý ảnh độc lập → ảnh trung gian + histogram
                          ↓
             Giao diện kết quả tiếng Việt
```

## 3. Nguồn mô hình và kết quả tham chiếu

Repo mô hình: `vchiendev/food_vn_classification`; dataset key `dd1a08753f303050e45f`.

| Thành phần | Revision | Run/model ID | Artifact |
|---|---|---|---|
| CNN Task 6A | `b341c0cfdc9dc233775605eba4581e42a90ab437` | `cadd6a035f32` | `fine_tuned_best.keras` |
| SVM Task 4B | `331c6539a1c1cf84b4cb19594657cf7cd117fefe` | `067dd9af6c64286fa42e` | `svm_pipeline.joblib` |
| Đánh giá Task 7 | `5bea352a6eeabcce2f5f475114ee1adf00f4a626` | `7c1848664f0a11f2c0b2` | Test metrics |

Theo biên bản kiểm thử local, hai checkpoint khớp revision, run ID và SHA-256 với Task 7; không cần tải lại qua mạng trong các lượt inference. Giá trị hash đầy đủ chưa được cung cấp trong biên bản này.

| Mô hình | Test Accuracy | Test Macro-F1 | Test Top-3 |
|---|---:|---:|---:|
| SVM A5 | 32,26% | 31,05% | 53,12% |
| MobileNetV2 Task 6A | 72,81% | 73,20% | 89,29% |

Các chỉ số trên là kết quả Task 7 trên 5.006 ảnh Test, không phải accuracy đo từ 5 ảnh demo.

## 4. Kết quả nghiệm thu local

![Giao diện Streamlit tại thời điểm kiểm thử](../../../images/demo/test_web.png)

*Giao diện Streamlit tại thời điểm kiểm thử*


Người thực hiện báo cáo đã chạy 12 bài kiểm thử (chưa có danh sách/log chi tiết từng bài), thử 5 tệp JPG/PNG với hai checkpoint thật, hoàn thành 10/10 lượt dự đoán. Không cần tải lại model qua mạng. Server trả HTTP 200, đạt 15/15 lần kiểm tra trạng thái trong khoảng 28 giây.

| Mục | Kết quả báo cáo | Minh chứng |
|---|---|---|
| Web hoạt động | Đạt trong kiểm tra ngắn | HTTP 200, 15/15 lần trong khoảng 28 giây |
| Upload ảnh | Đạt | 5/5 tệp JPG/PNG được nhận và xử lý |
| Hiển thị ảnh gốc | Đạt | 5/5 tệp có ảnh và tên tệp |
| Checkpoint Task 7 | Đạt | Hai checkpoint khớp revision, run ID, SHA-256 |
| Pipeline inference | Đạt | RGB uint8 resize 224×224 cho CNN; HSV/HOG/FFT đúng thứ tự cho SVM |
| Nhãn Top-1 | Đạt | 10/10 lượt hiển thị tên món tiếng Việt có dấu |
| Top-3 và điểm | Đạt | CNN Softmax, SVM điểm OVR |
| Minh họa xử lý ảnh | Đạt | 11 ảnh trung gian + 1 histogram, 12 khung |
| Demo trực tiếp | Đạt trên máy đã kiểm thử | Upload → dự đoán → đổi model → xem ảnh trung gian |

**Kết luận:** 9/9 tiêu chí demo local theo biên bản; không suy rộng thành kiểm thử tải, uptime dài hạn, khả năng chạy trên máy khác hoặc hosting online.

### 4.1. Ví dụ dự đoán

| Tệp | CNN | SVM |
|---|---|---|
| `bánh bèo.jpg` | Trùng tên món theo báo cáo | Trùng tên món theo báo cáo |
| `bánh mì.png` | Trùng tên món theo báo cáo | Trùng tên món theo báo cáo |
| `phở bò.jpg` | Khác tên tệp | Khác tên tệp |
| Hai tệp còn lại | Chưa cung cấp nhãn/kết quả cụ thể | Chưa cung cấp nhãn/kết quả cụ thể |

Không dùng tên tệp làm ground truth đã kiểm chứng. Nếu người thực hiện xác nhận ảnh phở bò đúng là phở, đây là ví dụ nhận dạng sai để phân tích hạn chế. Không tự suy đoán nhãn mà hai model đã trả về. 10/10 lượt chạy thành công là tỷ lệ thành công kỹ thuật, không phải Accuracy 100%.

## 5. Các quy tắc trình bày đúng về inference

- CNN chứa lớp `mobilenet_scale` trong checkpoint đã chốt; không normalize lần hai. SVM pipeline chứa scaler và cân bằng nhóm; không áp dụng lần hai.
- Softmax không phải độ chắc chắn tuyệt đối, vì chưa hiệu chỉnh xác suất. Điểm OVR không phải xác suất, không gắn ký hiệu % cho OVR.
- Theo Task 7, SVM `predict()` và lớp xếp đầu theo OVR có thể không trùng (301 trường hợp trên Test). Cần ghi rõ nguồn Top-1 và nguồn Top-3, không chỉnh lại kết quả Task 7. Việc UI đã phân biệt rõ hai trường hợp này chưa được xác minh độc lập.
- Các ảnh trung gian chỉ phục vụ minh họa nếu không thuộc pipeline thực tế; không mô tả CLAHE, Gaussian, Canny hoặc LPF/HPF như bước bắt buộc của CNN/SVM baseline.
- Mô hình closed-set chỉ gồm 30 lớp; chưa có cơ chế phát hiện ảnh ngoài miền đã kiểm chứng. Không điều chỉnh mô hình dựa trên các ảnh demo hoặc Test đã xem.

## 6. Hạn chế và việc bàn giao

Chưa truy cập được nội dung repository qua web ở lần rà soát này; chưa đọc source, chưa tự chạy lại kiểm thử. Không có ảnh chụp giao diện, tên/nhãn hai tệp còn lại, log 12 bài kiểm thử, thông tin môi trường, lệnh chạy chính xác hoặc Git commit ứng dụng trong biên bản. Không tuyên bố đã kiểm thử camera, file lỗi/quá lớn, dinh dưỡng, hosting, tính ổn định dài hạn hoặc đối chiếu từng dự đoán với cùng ảnh Test nếu chưa có bằng chứng.

Trước khi bảo vệ, lưu ảnh chụp màn hình kết quả CNN, SVM, tab xử lý ảnh và một ví dụ sai; giữ README/lệnh khởi động thực tế, dependencies, commit Git và model đã cache. Nên thử ngắt mạng rồi mở lại app để xác nhận khả năng demo offline. Nếu làm phần dinh dưỡng, phải có nguồn và đơn vị khẩu phần; không suy lượng calo chính xác từ ảnh đơn. Không bắt buộc làm thêm nếu giới hạn phạm vi đề tài cho phép.

## 7. Kiến thức vấn đáp cần nắm

1. **Tại sao không train lại khi triển khai?** Training đã hoàn thành; inference chỉ sử dụng trọng số/pipeline cố định để dự đoán.
2. **Tại sao cần checkpoint và checksum?** Để xác định đúng artifact đã đánh giá và kiểm tra tính toàn vẹn byte, hỗ trợ tái lập.
3. **Vì sao giữ cả CNN và SVM?** CNN cho kết quả Test tốt hơn; SVM minh họa đặc trưng màu, gradient và tần số của môn học.
4. **Input/output CNN là gì?** Ảnh RGB resize 224×224, đầu ra 30 điểm Softmax tương ứng 30 lớp.
5. **Input/output SVM là gì?** Vector HSV/HOG/FFT 1812 chiều, đầu ra nhãn và điểm quyết định theo lớp.
6. **Tại sao không normalize lần hai?** Các bước chuẩn hóa đã được lưu trong checkpoint/pipeline.
7. **Top-3 có ý nghĩa gì?** Ba lớp được xếp hạng cao nhất; không đảm bảo nhãn thật nằm trong danh sách ở từng ảnh.
8. **Softmax và OVR khác nhau thế nào?** Softmax là phân bố điểm chuẩn hóa, chưa được hiệu chỉnh; OVR của SVM là điểm quyết định, không phải xác suất.
9. **Tất cả ảnh minh họa có đi vào classifier không?** Không. Chỉ các bước thuộc pipeline đã đánh giá được dùng cho nhận dạng; các phép lọc khác minh họa riêng.
10. **10/10 inference có nghĩa Accuracy 100% không?** Không, đó là kết quả chạy kỹ thuật. Accuracy chính thức của CNN là 72,81% trên Test Task 7.
11. **Vì sao phở có thể bị nhận nhầm?** Các món nước có thể tương đồng về sợi, nước dùng, nguyên liệu và bố cục; cần xem ảnh và nhãn thật trước khi kết luận nguyên nhân cụ thể.
12. **Local có đáp ứng demo không?** Có, theo PDF nếu ứng dụng chạy được và trình diễn trực tiếp đủ đầu vào, xử lý, đầu ra. Online không được nêu là bắt buộc.
13. **Có cần dataset đầy đủ trên máy demo?** Không cần để inference ảnh đơn; cần checkpoint, mapping, module và môi trường tương thích.
14. **Nếu ảnh không thuộc 30 món thì sao?** Hệ thống có thể vẫn trả một nhãn trong 30 lớp; cần cảnh báo giới hạn, chưa có bộ phát hiện ngoài miền được xác nhận.
15. **Calo có thể suy ra chính xác từ ảnh không?** Không; nếu có chức năng này, chỉ tra thông tin tham khảo theo món/khẩu phần được xác nhận, có nguồn.

## 8. Bàn giao Task 9

Giữ nguyên Task 1–7 và kết quả chính thức, không huấn luyện lại. Đưa phần demo vào mục 6 của báo cáo theo PDF: kiến trúc, input/output, ảnh giao diện, bảng kiểm thử, ví dụ đúng/sai và giới hạn. Báo cáo cuối tối thiểu 40 trang không tính phụ lục, theo 8 phần yêu cầu và chuẩn trích dẫn IEEE; sử dụng mẫu định dạng của trường nếu có. Sử dụng biểu đồ Loss/Accuracy đã bổ sung từ log Task 5 và 6A; trình bày bảng so sánh preprocessing Task 3. 

**Nguồn:** biên bản kiểm thử local do người thực hiện cung cấp ngày 08/12/2026; plan Task 8; báo cáo Task 7; `YeuCau_DoAn_XuLyAnh.pdf` (trang 2–3). Đây là báo cáo tổng hợp nghiệm thu theo bằng chứng được cung cấp, không thay cho xác minh độc lập source.

---

[← Task 7](task7_evaluation.md) · [Mục lục báo cáo](../../bao_cao.md)
