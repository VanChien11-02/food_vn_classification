# Task 2 — Pipeline và xử lý ảnh

[Kế hoạch V2](PLAN.md) · [Báo cáo Task 2](../../reports/v2/task2_pipeline.md)

- [x] Chạy [task2-data-pipeline-v2.ipynb](../../../notebooks/v2/task2-data-pipeline-v2.ipynb): tải đúng revision, kiểm tra checksum manifest/ZIP, so sánh mapping và tập V1 với manifest gốc, giải nén 269 ảnh, kiểm tra hash từng ảnh mới và đường dẫn toàn bộ dữ liệu. Không quét lại pHash toàn bộ.
- [x] Dùng lại các hàm V1: đọc OpenCV BGR -> RGB, resize RGB 224x224 trực tiếp cho CNN/HSV, resize trực tiếp 128x128 -> gray cho HOG/FFT; INTER_AREA khi thu nhỏ, INTER_LINEAR khi phóng. CNN nhận RGB uint8 ở đầu vào; chuẩn hóa MobileNetV2 trong mô hình đúng cấu hình V1, augmentation chỉ Train ở Task 3.
- [x] HSV 32 (16+8+8 bins), HOG 1764, FFT 16; giữ đúng thứ tự vector 1812 và tham số V1. Kiểm tra đầu vào/đầu ra trên ảnh Train. Không fit scaler ở Task 2.
- [x] Minh họa trước/sau với histogram kênh V, CLAHE, Gaussian, Sobel/Canny, phổ FFT, HOG; tái sử dụng kết quả Task 3 V1 cho lý thuyết. Phân biệt minh họa và pipeline mô hình thực sự. Không áp toàn bộ phép lọc vào ảnh train, không thêm morphology/thuật toán không cần thiết.
- [x] Lưu module dùng chung, cấu hình, thống kê kiểm tra và hình minh họa. Chỉ đánh dấu hoàn thành khi notebook chạy thật, kiểm tra passed. Không cần upload lại ảnh V2.

**Nghiệm thu Task 2:** `pipeline_check.json` báo `passed`; 4 cell thực thi thành công, 299 ảnh Train (269 mới + 30 V1) kiểm thử hai đầu vào. Snapshot đã tải thành công trên Kaggle. Xem [V2 · Task 2](../../reports/v2/task2_pipeline.md). Không tính lại SHA256 ảnh V1 hoặc tuyên bố đã kiểm thử mọi pixel.

---

[← Task 1](plan_task1_dataset.md) · [Task 3 →](plan_task3_training.md)
