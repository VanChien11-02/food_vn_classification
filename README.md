# Nhận dạng món ăn Việt Nam

Đồ án **Xử lý ảnh số** nhận dạng 30 món Việt từ ảnh. Dự án so sánh **SVM** dùng đặc trưng HSV, HOG và FFT với **MobileNetV2** được tinh chỉnh trên ảnh món Việt. Các notebook lưu lại quy trình từ làm sạch dữ liệu đến đánh giá. Ứng dụng Streamlit dùng các mô hình đã huấn luyện để chạy demo trên CPU.

## Dùng thử

Ứng dụng nhận ảnh JPG/PNG hoặc ảnh chụp từ camera, tự dự đoán khi nhận ảnh và tự cập nhật khi đổi mô hình. Kết quả gồm món dự đoán chính, ba ứng viên hàng đầu và loại điểm của mô hình.

- **Dinh dưỡng** mở mặc định và tra theo món dự đoán Top 1. Bảng [dữ liệu dinh dưỡng](food_vn_app/data/nutrition.csv) ghi năng lượng, chất đạm, chất béo, bột đường, khẩu phần tham khảo và nguồn cho 30 món.
- **Xử lý ảnh** hiển thị resize 224 × 224, ảnh xám, ba kênh H/S/V, histogram, CLAHE, Gaussian, Sobel, Canny, phổ biên độ FFT và HOG.
- **So sánh mô hình** hiển thị kết quả của MobileNetV2 và SVM A5 ở cả hai phiên bản trên cùng tập Test.

### Chạy local trên Windows

Sau khi clone repo, mở PowerShell tại thư mục gốc của dự án và dùng **Python 3.13 64-bit**.

```powershell
python -m venv food_vn_app/.venv
& .\food_vn_app\.venv\Scripts\python.exe -m pip install -r food_vn_app/requirements.txt
& .\food_vn_app\.venv\Scripts\python.exe -m streamlit run food_vn_app/app.py
```

Mở ứng dụng tại `localhost:8501`. Trong mục **Mô hình**, chọn **MobileNetV2 V2 (Fine-tune 15)** hoặc **SVM A5 V2** để dùng checkpoint mới. Lần đầu chọn một mô hình và tải ảnh, ứng dụng tải checkpoint, kiểm tra SHA-256 rồi lưu lại để dùng offline. [Mở ứng dụng](http://localhost:8501) · [Hướng dẫn và lệnh kiểm thử](food_vn_app/README.md)

## Dữ liệu và kết quả

V2 Final có **25.301 ảnh** thuộc 30 lớp. Tập Train có **17.796 ảnh**, gồm 17.527 ảnh V1 và 269 ảnh bổ sung từ Combined và StreetFood. Validation (2.499 ảnh) và Test (5.006 ảnh) dùng cùng các ảnh của V1. [Bộ dữ liệu gốc trên Kaggle](https://www.kaggle.com/datasets/quandang/vietnamese-foods) · [Báo cáo dataset V2](docs/bao_cao_task1_v2.md)

Kết quả V1 và V2 trên cùng **5.006 ảnh Test**. [Đánh giá V1](docs/bao_cao_task7_hoan_thanh.md) · [Đánh giá V2](docs/bao_cao_task4_v2.md)

| Mô hình | Accuracy Top 1 | Macro-F1 | Accuracy Top 3 |
| --- | ---: | ---: | ---: |
| MobileNetV2 V1 | 72,81% | 73,20% | 89,29% |
| MobileNetV2 V2 (Fine-tune 15) | 73,09% | 73,62% | 89,81% |
| SVM A5 V1 | 32,26% | 31,05% | 53,12% |
| SVM A5 V2 | 32,32% | 31,28% | 53,52% |

Demo mặc định chọn MobileNetV2 V1 theo Macro-F1 trên Validation. Bộ chọn mô hình cho phép chuyển giữa V1 và V2 trên cùng ảnh. [Kế hoạch V2](docs/plan/PLAN.md)

## Notebook và báo cáo V2

| Task | Nội dung | Tài liệu và mã nguồn |
| --- | --- | --- |
| 1 | Bổ sung ảnh Train vào bộ dữ liệu | [Notebook](task1-dataset.ipynb) · [Báo cáo](docs/bao_cao_task1_v2.md) |
| 2 | Khôi phục snapshot và chuẩn bị pipeline | [Notebook](task2-data-pipeline-v2.ipynb) · [Báo cáo](docs/bao_cao_task2_v2.md) |
| 3 | Huấn luyện và chọn checkpoint bằng Validation | [CNN](task3a-mobilenetv2-v2.ipynb) · [SVM](task3b-svm-v2.ipynb) · [Fine-tune 15](task3c-finetune15-v2.ipynb) · [Báo cáo](docs/bao_cao_task3_v2.md) |
| 4 | Đánh giá trên Test và phân tích ảnh bị làm mờ | [Notebook](task4-evaluation-v2.ipynb) · [Báo cáo](docs/bao_cao_task4_v2.md) |
| 5 | Tích hợp checkpoint V2 vào demo | [Ứng dụng Streamlit](food_vn_app/) · [Hướng dẫn](food_vn_app/README.md) |

## Notebook và báo cáo V1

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
