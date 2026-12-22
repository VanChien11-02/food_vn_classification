# TASK 8 — Web nhận dạng món ăn Việt Nam (Streamlit)

**Ngày:** 07/12/2026. **Trạng thái:** Kế hoạch, chưa triển khai/chưa kiểm thử.  
**Cơ sở:** mục 8 plan tổng thể; báo cáo Task 1–7, phiếu điểm mục 1.5 demo và 1.2–1.3 xử lý ảnh. Mục tiêu là hoàn thiện sản phẩm phục vụ đồ án, không mở lại phần huấn luyện.

## 1. Mục tiêu, phạm vi

Ứng dụng nhận ảnh món ăn từ file hoặc camera, đưa ra tên món Top-1, Top-3, điểm dự đoán và các ảnh trung gian. Mô hình mặc định là MobileNetV2 Task 6A, cho phép chuyển sang SVM A5 để minh họa nhánh truyền thống. KNN giữ làm đối chứng trong báo cáo, không bắt buộc triển khai. Tùy chọn tra thông tin dinh dưỡng cơ bản theo món người dùng xác nhận và khẩu phần có nguồn. Không tự suy khối lượng hay calo chính xác từ ảnh.

| Mức | Công việc |
|---|---|
| P1 | Upload JPG/PNG, chụp ảnh camera, CNN/SVM, Top-1/Top-3, ảnh trung gian, xử lý lỗi, kiểm thử và tài liệu chạy |
| P2 | Thông tin dinh dưỡng cơ bản có nguồn/khẩu phần, điều chỉnh khẩu phần nếu có dữ liệu, mô tả món |
| P3 | Grad-CAM, gợi ý ảnh tương tự bằng embedding, video real-time, thêm checkpoint frozen/kNN vào UI |

Chọn Streamlit chạy local trước; không triển khai cloud công khai trước khi demo local đạt. Đây là quyết định thiết kế đề xuất, chưa xác nhận môi trường máy người dùng, khả năng tương thích phiên bản, giấy phép công khai model/ảnh và dữ liệu dinh dưỡng. Không cần tải dataset Kaggle đầy đủ hay cache NPZ để suy luận ảnh người dùng.

## 2. Input/output và nguồn model đã khóa

Repo HF: `vchiendev/food_vn_classification`, key `dd1a08753f303050e45f`.

| Thành phần | Revision / thư mục |
|---|---|
| data_pipeline.py, data_config.json | `7c2d70946feafc7cc26106607eaa8ef14a225e13` / `task2_outputs/<key>/pipeline_v1` |
| image_preprocessing.py, preprocessing_config.json | `0439a75c9a8396140f0be750b1db86617eead954` / `task3_outputs/<key>/preprocessing_v1` |
| feature_extraction.py, feature_config.json | `f21d848d0aa5090f43ff441bd1b33e557cf50176` / `task4_outputs/<key>/features_v1/79b8f1ee0bf07b018212` |
| svm_pipeline.joblib, class_mapping.json, model_config.json, artifact_checksums.json | `331c6539a1c1cf84b4cb19594657cf7cd117fefe` / `task4_outputs/<key>/models_v1/79b8f1ee0bf07b018212/067dd9af6c64286fa42e` |
| fine_tuned_best.keras, class_mapping.json, model_config.json, final_checksums.json | `b341c0cfdc9dc233775605eba4581e42a90ab437` / `task6_outputs/<key>/shuffle_ablation_v1/cadd6a035f32` |
| test_metrics.csv, evaluation_summary.json | `5bea352a6eeabcce2f5f475114ee1adf00f4a626` / `task7_outputs/<key>/final_test_v1/7c1848664f0a11f2c0b2` |

Input app: một ảnh hợp lệ, lựa chọn model, tùy chọn xác nhận món và khẩu phần. Output: ảnh gốc, ảnh trung gian, nhãn tiếng Việt, 3 ứng viên cùng loại điểm, thời gian suy luận (nếu đo), thông tin tham khảo và cảnh báo phạm vi 30 lớp. Không thay đổi mapping gốc; tên tiếng Việt có dấu là bảng hiển thị bổ sung đối chiếu đủ 30 lớp.

## 3. Kiến trúc và quy tắc inference

```text
Upload / camera → kiểm tra ảnh → đọc RGB uint8
    ├─ CNN: resize 224×224 → model(training=False) → Softmax → Top-3
    ├─ SVM: extract_rgb → HSV/HOG/FFT → concat 1812 → joblib pipeline
    │       → predict (Top-1) + decision_function OVR (Top-3)
    └─ Minh họa độc lập: HSV / Gray / CLAHE / Gaussian / Sobel / Canny / FFT / HOG
              (không đưa ảnh tăng cường vào baseline)
           → UI kết quả → người dùng xác nhận món → tra bảng dinh dưỡng nếu có
```

- CNN đã có rescaling `mobilenet_scale`, không chia 255 hay preprocess_input lần nữa; ảnh đầu vào RGB uint8, resize 224 bằng module Task 2. Không train, không augmentation khi inference.
- SVM dùng đúng module Task 4A và thứ tự concat `[hsv,hog,fft]`, pipeline joblib đã chứa scaler/cân bằng nhóm; không chuẩn hóa lần hai.
- Kiểm tra checksum ở revision cố định trước khi load; joblib có thể thực thi mã khi deserialize, chỉ nạp artifact do dự án tự tạo và tin cậy, không nhận model do người dùng upload.
- SVM Top-1 lấy predict(), Top-3 xếp hạng OVR như Task 7. Trên Test có 301 trường hợp predict khác top-1 ranking, UI phải hiển thị rõ nhãn chính và danh sách xếp hạng, không giả vờ giống nhau. Không chuyển score OVR sang xác suất. Softmax CNN chưa hiệu chỉnh; không dùng ngưỡng tự đặt để khẳng định đúng/sai.
- Giữ model ở cache resource của Streamlit; tải theo nhu cầu (CNN mặc định, SVM khi chọn) tránh tải lớn nếu không cần. HF token nếu cần lấy từ env/Streamlit secrets, không commit vào Git, dùng quyền đọc tối thiểu. Kiểm tra sklearn đúng phiên bản ghi trong model_config.json; lấy phiên bản cụ thể từ artifact, không đoán. Tạo môi trường riêng, TensorFlow tương thích checkpoint; CPU local đủ để thử nhưng tốc độ chưa đo.

## 4. Giao diện đề xuất

| Khu vực | Nội dung |
|---|---|
| Sidebar | Chọn MobileNetV2 hoặc SVM, chế độ upload/camera, nút phân tích, tùy chọn hiển thị minh họa |
| Kết quả | Ảnh đầu vào, tên dự đoán, Top-3 có điểm và nhãn loại điểm, thời gian đo nếu có |
| Tab Xử lý ảnh | Ảnh resize, grayscale, H/S/V, histogram, CLAHE/Gaussian, Sobel/Canny, FFT magnitude, HOG |
| Tab So sánh | Bảng Test Task 7 (CNN 72,81% Acc / 73,20% F1; SVM 32,26% / 31,05%), tùy chọn chạy hai model trên cùng ảnh |
| Tab Dinh dưỡng | Chọn/xác nhận tên món, khẩu phần chuẩn, kcal/protein/carb/fat nếu có nguồn, thiếu nguồn thì ghi chưa có dữ liệu |
| Footer | Mô hình giới hạn 30 món, có thể dự đoán sai hoặc ảnh ngoài miền, không suy đoán calo từ ảnh |

Không hiển thị tỷ lệ Test Accuracy như xác suất của từng dự đoán. Các ảnh CLAHE/Gaussian/Canny/FFT là minh họa độc lập, không trình bày như bước bắt buộc của classifier. Chỉ HOG/FFT/HSV ở nhánh SVM là descriptor thực tế. Nếu cần tối ưu trình diễn, chỉ tạo ảnh minh họa khi mở tab/nút.

## 5. Các bước thực hiện

| Bước | Mục tiêu/lý do | Input | Output |
|---|---|---|---|
| 8.1 | Chuẩn bị môi trường local và tải model đã chốt | HF revisions, config, checksum | `model_loader.py`, `model_config.json`, `requirements.txt`/README |
| 8.2 | Tạo inference độc lập để kiểm thử trước UI | Ảnh RGB, mapping, checkpoint | `inference.py`: top-1/top-3, score type, model id |
| 8.3 | Xây giao diện tải ảnh/camera và kết quả | Hàm inference | `app.py`, bảng nhãn hiển thị |
| 8.4 | Minh họa kiến thức xử lý ảnh | Module Task 2–4A | `visualization.py`, ảnh trung gian, histogram, HOG, phổ FFT |
| 8.5 | Dinh dưỡng cơ bản (P2) | Bảng có nguồn và khẩu phần chuẩn | `nutrition.csv`, nguồn và đơn vị; hỗ trợ xác nhận món/khẩu phần; nếu chưa có dữ liệu thì hiển thị thiếu thay vì bịa |
| 8.6 | Kiểm thử kỹ thuật và ảnh ngoài dataset | Ảnh tự chụp, ảnh demo được phép, ảnh hỏng | Bảng test cases, ảnh màn hình, nhật ký lỗi, đo latency local nếu cần |
| 8.7 | Đóng gói bàn giao | Source và hướng dẫn | ZIP/repo app, README, checklist, báo cáo Task 8, ảnh/video demo |

## 6. Dinh dưỡng: giới hạn và cách thiết kế

Nếu có dữ liệu đáng tin cậy, CSV gồm class_id, class_name, serving_g hoặc đơn vị khẩu phần, kcal, protein_g, carb_g, fat_g, source_url, mô tả cách chế biến/khẩu phần, ngày truy cập, ghi chú. Tra nguồn phù hợp món Việt và ghi rõ sự khác nhau về công thức; không lấy số liệu không nguồn để điền đủ 30 dòng. Có thể dùng dữ liệu theo 100g hoặc khẩu phần mẫu nếu ghi rõ. Nếu nguồn là khẩu phần chuẩn và người dùng chọn hệ số khẩu phần k, tính giá trị tham khảo = k × giá trị chuẩn (giả định thành phần giữ nguyên). Không ước lượng cân nặng từ ảnh đơn, không gọi bảng tham khảo là phép đo chính xác. Nếu người dùng chưa xác nhận món, chỉ cho xem thông tin của ứng viên với chú thích. Top-3 lớp không phải gợi ý món tương tự theo cosine embedding.

## 7. Cấu trúc source đề xuất

```text
food_vn_app/
  app.py
  model_loader.py
  inference.py
  visualization.py
  configs/model_sources.json
  data/display_names.json
  data/nutrition.csv          # chỉ tạo khi có dữ liệu nguồn
  requirements.txt
  README.md
  tests/test_inference.py
  .gitignore                  # secrets và cache, không commit token
  .streamlit/config.toml      # tùy chọn
```

Không cần đóng gói lại model lớn trong ZIP source; tải đúng revision và cache ở lần chạy đầu. Nếu demo không có mạng, tải sẵn artifact trên máy, kiểm tra checksum rồi chạy offline. Có thể triển khai host sau khi local đạt; không giả định dịch vụ miễn phí đủ RAM/CPU.

## 8. Kiểm thử và điều kiện nghiệm thu

- Chạy được trên môi trường local có hướng dẫn cài đặt; kiểm tra dependency và hash trước khi load.
- Upload/chụp ảnh hoạt động; xử lý file hỏng, định dạng không hỗ trợ, ảnh quá lớn, không có ảnh, ảnh grayscale/RGBA theo quy tắc đọc RGB; không lưu ảnh người dùng ngoài nhu cầu inference.
- Đủ 30 mapping, vector 1812 đúng thứ tự, CNN input 224×224×3; CNN score hữu hạn tổng ~1; SVM score hữu hạn và đúng nhãn. Không train trong app.
- Đối chiếu vài ảnh đã có prediction Task 7 nếu có file ảnh hợp lệ và đúng decoder. Kiểm tra dự đoán nhất quán; nếu khác tìm lỗi kỹ thuật, không chỉnh model theo Test. Không dùng kết quả thử ảnh ngoài dataset để quảng cáo accuracy mới.
- Top-3 rõ loại điểm, tách SVM predict với ranking; không biến softmax thành cam kết xác suất.
- Tối thiểu ảnh gốc, resize, grayscale, HSV/histogram, ảnh minh họa spatial filter và biên, FFT, HOG hiển thị có chú thích.
- Thử một nhóm nhỏ ảnh tự chụp (đề xuất 5–10 ảnh) có đúng/sai và ít nhất một ảnh ngoài 30 lớp; ghi nhận hạn chế closed-set, không tạo benchmark thống kê từ vài ảnh.
- Nếu bảng dinh dưỡng chưa đủ nguồn, hiển thị "chưa có dữ liệu"; không cản trở demo nhận dạng chính. Lưu ảnh màn hình phù hợp giấy phép, viết README và báo cáo.

## 9. Kiến thức vấn đáp

1. **Vì sao CNN mặc định?** Chọn từ Validation; Test đã xác nhận Macro-F1 73,20% trên 5.006 ảnh, cao hơn SVM 31,05%.
2. **Vì sao vẫn có SVM?** Minh họa và so sánh với các descriptor xử lý ảnh trên lớp.
3. **Ảnh trung gian có phải đều dùng để predict?** Không; một số chỉ minh họa, pipeline baseline không thêm CLAHE/Canny/LPF.
4. **Vì sao không chuẩn hóa lần nữa?** CNN chứa rescaling; SVM chứa scaler trong joblib.
5. **Top-3 có phải món tương tự?** Không, là xếp hạng lớp; món tương tự cần thước đo embedding/ảnh khác.
6. **SVM score và CNN Softmax khác gì?** OVR không phải xác suất; Softmax chưa hiệu chỉnh, không bảo đảm đúng.
7. **Ảnh món ngoài 30 lớp thì sao?** Mô hình closed-set vẫn có thể gán một trong 30 lớp; cần cảnh báo và cho xác nhận, chưa có bộ phát hiện ngoài miền.
8. **Calo được tính như thế nào?** Tra dữ liệu tham khảo theo món và khẩu phần do người dùng chọn; không suy ra thành phần/khối lượng chính xác từ ảnh.
9. **Vì sao cache model?** Tránh tải/nạp trọng số mỗi lần giao diện rerun; kiểm chứng nguồn trước khi sử dụng.
10. **Tốc độ web có bằng Task 7 không?** Không chắc; thiết bị, model load, tính Top-3, xử lý UI và ảnh trung gian khác phạm vi đo.
11. **Có được huấn luyện thêm khi demo đoán sai?** Không trong thực nghiệm đã chốt; ghi hạn chế và hướng phát triển, nếu cải tiến cần đánh giá độc lập mới.
12. **Liên hệ phiếu điểm?** 1.5 demo yêu cầu ảnh trung gian và kết quả nhận dạng; 1.2–1.3 giải thích nguyên lý; 3.3 hình minh chứng.

## 10. Bàn giao Task 9

Sau khi Task 8 chạy ổn, đóng phạm vi, dùng các báo cáo Markdown Task 1–8 làm nguồn để soạn Word 6 phần theo phiếu điểm, hình/bảng có đánh số, trích dẫn IEEE/APA nhất quán, video vấn đáp theo phân công. Không tự gán điểm số. Plan này chưa phải kết quả thực nghiệm hay sản phẩm đã chạy.
