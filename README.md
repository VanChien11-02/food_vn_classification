# Nhận dạng món ăn Việt Nam

> **Kế hoạch V2 (đang triển khai):** [PLAN.md](docs/plan/PLAN.md) · [Task 1 — gộp dataset tự động](task1-dataset.ipynb). Giữ 30 lớp, mở rộng Train, giữ nguyên Val/Test V1. Các kết quả và mô hình được mô tả bên dưới là V1; chưa có kết quả V2. Không dùng notebook cũ để gộp V2.

Đồ án **Xử lý ảnh số** nhận dạng 30 món Việt từ ảnh. Dự án so sánh **SVM** dùng đặc trưng HSV, HOG và FFT với **MobileNetV2** được tinh chỉnh trên ảnh món Việt. Các notebook lưu lại quy trình từ làm sạch dữ liệu đến đánh giá. Ứng dụng Streamlit dùng các mô hình đã huấn luyện để chạy demo trên CPU.

## Dùng thử

Ứng dụng nhận ảnh JPG/PNG hoặc ảnh chụp từ camera, tự dự đoán khi nhận ảnh và tự cập nhật khi đổi mô hình. Kết quả gồm món dự đoán chính, ba ứng viên hàng đầu và loại điểm của mô hình.

- **Dinh dưỡng** mở mặc định và tra theo món dự đoán Top 1. Bảng [dữ liệu dinh dưỡng](food_vn_app/data/nutrition.csv) ghi năng lượng, chất đạm, chất béo, bột đường, khẩu phần tham khảo và nguồn cho 30 món.
- **Xử lý ảnh** hiển thị resize 224 × 224, ảnh xám, ba kênh H/S/V, histogram, CLAHE, Gaussian, Sobel, Canny, phổ biên độ FFT và HOG.
- **So sánh mô hình** xem lại kết quả của MobileNetV2 và SVM A5 trên cùng tập Test.

### Chạy local trên Windows

Sau khi clone repo, mở PowerShell tại thư mục gốc của dự án và dùng **Python 3.13 64-bit**.

```powershell
python -m venv food_vn_app/.venv
& .\food_vn_app\.venv\Scripts\python.exe -m pip install -r food_vn_app/requirements.txt
& .\food_vn_app\.venv\Scripts\python.exe -m streamlit run food_vn_app/app.py
```

Mở [localhost:8501](http://localhost:8501). Lần đầu dùng mỗi mô hình, ứng dụng tải checkpoint từ repo công khai, kiểm tra SHA-256 rồi lưu cache để dùng lại. Sau khi cả hai checkpoint đã tải xong, demo có thể chạy offline. [Checkpoint trên Hugging Face](https://huggingface.co/vchiendev/food_vn_classification) · [Hướng dẫn và lệnh kiểm thử](food_vn_app/README.md)

## Dữ liệu và kết quả

Sau khi loại các bản ghi ảnh trùng theo SHA-256, tập **30VNFoods** còn **25.032 ảnh** thuộc 30 lớp, gồm 17.527 ảnh Train, 2.499 ảnh Validation và 5.006 ảnh Test. [Bộ dữ liệu gốc trên Kaggle](https://www.kaggle.com/datasets/quandang/vietnamese-foods) · [Báo cáo dữ liệu](docs/bao_cao_task2_hoan_thanh.md)

Kết quả cuối của Task 7 trên cùng **5.006 ảnh Test**. [Báo cáo đánh giá](docs/bao_cao_task7_hoan_thanh.md)

| Mô hình | Accuracy Top 1 | Macro-F1 | Accuracy Top 3 |
| --- | ---: | ---: | ---: |
| MobileNetV2 fine-tuned (Task 6A) | **72,81%** | **73,20%** | **89,29%** |
| SVM RBF A5 | 32,26% | 31,05% | 53,12% |
| kNN (đối chứng) | 16,40% | 16,38% | 33,38% |

MobileNetV2 là mô hình mặc định của demo. SVM A5 là lựa chọn dùng đặc trưng thủ công. Các dự đoán của cả hai mô hình giới hạn trong 30 lớp của bộ dữ liệu.

## Các phần của đồ án

| Task | Nội dung | Tài liệu và mã nguồn |
| --- | --- | --- |
| 1 | Khảo sát dữ liệu, phát hiện ảnh trùng và chốt nhãn | [Notebook](task1-cleaning.ipynb) · [Báo cáo](docs/bao_cao_task1.md) |
| 2 | Xây dựng pipeline đọc, resize và dùng các tập dữ liệu đã chốt trong manifest | [Notebook](task2-data-pipeline.ipynb) · [Báo cáo](docs/bao_cao_task2_hoan_thanh.md) |
| 3 | Thử nghiệm các phép xử lý ảnh và phát hiện biên | [Notebook](task3-image-preprocessing.ipynb) · [Báo cáo](docs/bao_cao_task3_hoan_thanh.md) |
| 4 | Trích xuất HSV/HOG/FFT và huấn luyện SVM, kNN | [Trích xuất](task4a-feature-extraction.ipynb) · [Huấn luyện](task4b-model-training.ipynb) · [Báo cáo](docs/bao_cao_task4_hoan_thanh.md) |
| 5 | Huấn luyện và tinh chỉnh MobileNetV2 | [Notebook](task5-mobilenetv2.ipynb) · [Báo cáo](docs/bao_cao_task5_hoan_thanh.md) |
| 6 | Thử nghiệm xáo trộn dữ liệu, loại từng nhóm đặc trưng và đo độ bền với ảnh biến đổi | [Xáo trộn](task6a-shuffle-ablation.ipynb) · [Ablation](task6b-feature-ablation.ipynb) · [Robustness](task6c-robustness.ipynb) · [Báo cáo](docs/bao_cao_task6_hoan_thanh.md) |
| 7 | Đánh giá các mô hình đã chọn trên tập Test | [Notebook](task7-final-evaluation.ipynb) · [Báo cáo](docs/bao_cao_task7_hoan_thanh.md) |
| 8 | Tích hợp suy luận, ảnh trung gian và dinh dưỡng vào Streamlit | [Mã ứng dụng](food_vn_app/) · [Hướng dẫn](food_vn_app/README.md) |

## Giấy phép

Mã nguồn của dự án theo giấy phép MIT. Nguồn và giấy phép của ảnh từ bộ dữ liệu được ghi riêng. [Giấy phép mã nguồn](LICENSE) · [Nguồn ảnh minh họa](images/README.md)
