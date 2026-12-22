# Nhận dạng món ăn Việt Nam

Đồ án **Xử lý ảnh số** nhận dạng 30 món Việt từ ảnh. Dự án so sánh **SVM** dùng đặc trưng HSV, HOG và FFT với **MobileNetV2** được tinh chỉnh trên ảnh món Việt. Các notebook lưu lại quy trình từ làm sạch dữ liệu đến đánh giá. Ứng dụng Streamlit dùng các mô hình đã huấn luyện để chạy demo trên CPU.

[Báo cáo theo Task của V1 và V2](docs/bao_cao.md) · [Lý thuyết](docs/ly_thuyet_nhan_dang_mon_an_viet_nam.md) · [Ảnh thử](samples/)

## Dùng thử

Ứng dụng nhận ảnh JPG/PNG hoặc ảnh chụp từ camera, tự dự đoán khi nhận ảnh và tự cập nhật khi đổi mô hình. Kết quả gồm món dự đoán chính, ba ứng viên hàng đầu và loại điểm của mô hình.

- **Dinh dưỡng** mở mặc định và tra theo món dự đoán Top 1. Bảng [dữ liệu dinh dưỡng](food_vn_app/data/nutrition.csv) ghi năng lượng, chất đạm, chất béo, bột đường, khẩu phần tham khảo và nguồn cho 30 món.
- **Xử lý ảnh** hiển thị resize 224 × 224, ảnh xám, ba kênh H/S/V, histogram, CLAHE, Gaussian, Sobel, Canny, phổ biên độ FFT và HOG.
- **Thử tiền xử lý ảnh** so sánh ảnh gốc với CLAHE, Canny, Gamma, Unsharp hoặc Median trên cùng MobileNetV2 V2. [Xem kết quả Task 4B](docs/reports/v2/task4b_preprocessing.md)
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

V2 Final có **25.301 ảnh** thuộc 30 lớp. Tập Train có **17.796 ảnh**, gồm 17.527 ảnh V1 và 269 ảnh bổ sung từ Combined và StreetFood. Validation (2.499 ảnh) và Test (5.006 ảnh) dùng cùng các ảnh của V1. [Bộ dữ liệu gốc trên Kaggle](https://www.kaggle.com/datasets/quandang/vietnamese-foods) · [Báo cáo dataset V2](docs/reports/v2/task1_dataset.md)

Kết quả V1 và V2 trên cùng **5.006 ảnh Test**. [Đánh giá V1](docs/reports/v1/task7_evaluation.md) · [Đánh giá V2](docs/reports/v2/task4_evaluation.md)

| Mô hình | Accuracy Top 1 | Macro-F1 | Accuracy Top 3 |
| --- | ---: | ---: | ---: |
| MobileNetV2 V1 | 72,81% | 73,20% | 89,29% |
| MobileNetV2 V2 (Fine-tune 15) | 73,09% | 73,62% | 89,81% |
| SVM A5 V1 | 32,26% | 31,05% | 53,12% |
| SVM A5 V2 | 32,32% | 31,28% | 53,52% |

Demo mặc định chọn MobileNetV2 V1 theo Macro-F1 trên Validation. Bộ chọn mô hình cho phép chuyển giữa V1 và V2 trên cùng ảnh. [Kế hoạch V2 theo Task](docs/plans/v2/PLAN.md)

## Cấu trúc dự án

| Thư mục | Nội dung |
|---|---|
| [notebooks/v1](notebooks/v1/) và [notebooks/v2](notebooks/v2/) | Notebook theo thứ tự Task. Các bản Kaggle nội bộ của V2 nằm trong `kaggle-local/` trên máy làm việc. |
| [docs](docs/) | [Báo cáo theo Task](docs/bao_cao.md), lý thuyết và kế hoạch [V1](docs/plans/v1/) · [V2](docs/plans/v2/PLAN.md) |
| [images](images/README.md) | Hình trong báo cáo theo phiên bản, Task và ảnh giao diện |
| [results/v1](results/v1/) | Bảng CSV về ảnh trùng và lịch sử huấn luyện |
| [samples](samples/) | Năm ảnh JPG/PNG để thử ứng dụng |
| [food_vn_app](food_vn_app/) | Ứng dụng Streamlit, dữ liệu dinh dưỡng và kiểm thử |

## Notebook và báo cáo V2

| Task | Nội dung | Tài liệu và mã nguồn |
| --- | --- | --- |
| 1 | Bổ sung ảnh Train vào bộ dữ liệu | [Notebook](notebooks/v2/task1-dataset.ipynb) · [Báo cáo](docs/reports/v2/task1_dataset.md) |
| 2 | Khôi phục snapshot và chuẩn bị pipeline | [Notebook](notebooks/v2/task2-data-pipeline-v2.ipynb) · [Báo cáo](docs/reports/v2/task2_pipeline.md) |
| 3 | Huấn luyện và chọn checkpoint bằng Validation | [CNN](notebooks/v2/task3a-mobilenetv2-v2.ipynb) · [SVM](notebooks/v2/task3b-svm-v2.ipynb) · [Fine-tune 15](notebooks/v2/task3c-finetune15-v2.ipynb) · [Báo cáo](docs/reports/v2/task3_training.md) |
| 4 | Đánh giá trên Test và phân tích ảnh bị làm mờ | [Notebook](notebooks/v2/task4-evaluation-v2.ipynb) · [Báo cáo](docs/reports/v2/task4_evaluation.md) |
| 4B | So sánh 6 cách tiền xử lý trên Validation | [Notebook](notebooks/v2/task4b-preprocessing-extended-v2.ipynb) · [Báo cáo](docs/reports/v2/task4b_preprocessing.md) |
| 5 | Tích hợp checkpoint V2 vào demo | [Ứng dụng Streamlit](food_vn_app/) · [Hướng dẫn](food_vn_app/README.md) · [Báo cáo](docs/reports/v2/task5_demo.md) |

## Notebook và báo cáo V1

| Task | Nội dung | Tài liệu và mã nguồn |
| --- | --- | --- |
| 1 | Khảo sát dữ liệu, phát hiện ảnh trùng và kiểm tra nhãn | [Khảo sát](notebooks/v1/task1/task1_huggingface_checkpoint.ipynb) · [Bổ sung](notebooks/v1/task1/task1_bo_sung_huggingface.ipynb) · [Báo cáo](docs/reports/v1/task1_dataset.md) |
| 2 | Xây dựng pipeline đọc, resize và dùng các tập dữ liệu đã chốt trong manifest | [Notebook](notebooks/v1/task2-data-pipeline.ipynb) · [Báo cáo](docs/reports/v1/task2_pipeline.md) |
| 3 | Thử nghiệm các phép xử lý ảnh và phát hiện biên | [Notebook](notebooks/v1/task3-image-preprocessing.ipynb) · [Báo cáo](docs/reports/v1/task3_preprocessing.md) |
| 4 | Trích xuất HSV/HOG/FFT và huấn luyện SVM, kNN | [Trích xuất](notebooks/v1/task4a-feature-extraction.ipynb) · [Huấn luyện](notebooks/v1/task4b-model-training.ipynb) · [Báo cáo](docs/reports/v1/task4_classical.md) |
| 5 | Huấn luyện và tinh chỉnh MobileNetV2 | [Notebook](notebooks/v1/task5-mobilenetv2.ipynb) · [Báo cáo](docs/reports/v1/task5_mobilenet.md) |
| 6 | Thử nghiệm xáo trộn dữ liệu, loại từng nhóm đặc trưng và đo độ bền với ảnh biến đổi | [Xáo trộn](notebooks/v1/task6a-shuffle-ablation.ipynb) · [Ablation](notebooks/v1/task6b-feature-ablation.ipynb) · [Robustness](notebooks/v1/task6c-robustness.ipynb) · [Báo cáo](docs/reports/v1/task6_experiments.md) |
| 7 | Đánh giá các mô hình đã chọn trên tập Test | [Notebook](notebooks/v1/task7-final-evaluation.ipynb) · [Báo cáo](docs/reports/v1/task7_evaluation.md) |
| 8 | Tích hợp suy luận, ảnh trung gian và dinh dưỡng vào Streamlit | [Mã ứng dụng](food_vn_app/) · [Hướng dẫn](food_vn_app/README.md) · [Báo cáo](docs/reports/v1/task8_demo.md) |

## Giấy phép

Mã nguồn của dự án theo giấy phép MIT. Nguồn và giấy phép của ảnh từ bộ dữ liệu được ghi riêng. [Giấy phép mã nguồn](LICENSE) · [Nguồn ảnh minh họa](images/README.md)
