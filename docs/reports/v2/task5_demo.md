# V2 · Task 5 — So sánh tiền xử lý trong ứng dụng

[Mục lục báo cáo](../../bao_cao.md) · [Kế hoạch Task 5](../../plans/v2/plan_task5_demo.md)

Sau khi tải hoặc chụp ảnh, chọn **Thử tiền xử lý ảnh** để so sánh RGB với CLAHE, Canny, Gamma, Unsharp hoặc Median. Hai cột cùng dùng MobileNetV2 V2. Ứng dụng theo dõi điểm Softmax của cùng một món và cho phép nhập nhãn thật để đối chiếu đúng/sai. Kết quả chính và thông tin dinh dưỡng vẫn theo mô hình đã chọn trên ảnh gốc.

Trong [thí nghiệm Task 4B](task4b_preprocessing.md), Gamma giúp sửa 58 dự đoán sai nhưng làm sai 64 dự đoán đúng. Vì vậy nhóm giữ RGB làm đầu vào mặc định. Mức thay đổi điểm của một ảnh và Accuracy trên 2.499 ảnh Validation được trình bày riêng.

[Hướng dẫn chạy ứng dụng](../../../food_vn_app/README.md) · [Ảnh thử](../../../samples/)

---

[← Task 4B](task4b_preprocessing.md) · [Mục lục báo cáo](../../bao_cao.md)
