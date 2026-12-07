# Task 8 Streamlit

> Triển khai theo `docs/plan/plan_task8_streamlit.md` và giao diện đã chốt trong cuộc trao đổi.

**Mục tiêu** — Chạy nhận dạng từng ảnh JPG/PNG trên Windows bằng MobileNetV2 hoặc SVM A5 đã huấn luyện.

- [ ] Kiểm tra luồng Streamlit bằng AppTest. Ảnh mới và thay đổi mô hình chạy dự đoán; chuyển tab giữ kết quả của ảnh đang mở.
- [ ] Nạp artifact Task 4B/6A theo revision đã chốt, kiểm tra SHA-256, giữ điểm Softmax và OVR theo Task 7. Thử cả hai checkpoint trên ảnh local.
- [ ] Dùng pipeline đã có để kiểm tra ảnh và tạo đủ ảnh trung gian. Chỉ tính ảnh minh họa khi mở tab Xử lý ảnh.
- [ ] Hiển thị Dinh dưỡng mặc định theo nhãn dự đoán chính. Khớp dữ liệu với tên lớp gốc, ghi khẩu phần và nguồn, để trống khi chưa xác minh.
- [ ] Kiểm tra ảnh hỏng, ảnh đổi trong cùng phiên, dự đoán SVM khác thứ tự OVR, thiếu artifact và thiếu dữ liệu dinh dưỡng. Thêm hướng dẫn chạy local.
