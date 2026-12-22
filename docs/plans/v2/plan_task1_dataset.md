# Task 1 — Dataset V2 Final

[Kế hoạch V2](PLAN.md) · [Báo cáo Task 1](../../reports/v2/task1_dataset.md)

| Tập | V1 | V2 Final | Tăng |
|---|---:|---:|---:|
| Train | 17.527 | 17.796 | 269 |
| Val | 2.499 | 2.499 | 0 |
| Test | 5.006 | 5.006 | 0 |
| Tổng | 25.032 | 25.301 | 269 |

- [x] Giữ 30 lớp và mapping V1; dùng manifest V1 đã lọc SHA256 từ 25.136 ảnh gốc.
- [x] Chuẩn hóa nhãn theo lớp, không duyệt từng ảnh. Combined 40.432 ảnh nguồn, giữ 210; StreetFood 3.526 ảnh nguồn, giữ 59. Bỏ ThanThoai9x (gated, chưa có quyền) và VinaFood21 (License Unknown của bản Kaggle, ít lớp trùng).
- [x] Kiểm tra giải mã Pillow/OpenCV, SHA256, pHash 64 bit Hamming <= 4 với toàn bộ ảnh gốc (kể cả 104 ảnh loại) và ảnh bổ sung. StreetFood chỉ nhận ảnh có một loại nhãn YOLO hợp lệ; không huấn luyện YOLO.
- [x] Kiểm chứng số lượng, đường dẫn, SHA256 lưu trong manifest, mapping và tập Val/Test không đổi. Notebook 5 cell báo passed; 269 ảnh bổ sung vào Train. Không tuyên bố loại hết gần trùng hay nhãn sai; pHash là heuristic.
- [x] Lưu snapshot lên Hugging Face: upload script đã kiểm tra từng ảnh bổ sung, đóng ZIP, upload và tải lại kiểm chứng SHA256 manifest/ZIP. Căn cứ receipt người dùng cung cấp, không phải lần tải độc lập repo Private.
- [x] Đóng phạm vi dữ liệu: không tìm thêm nguồn, không chạy lại Task 1 khi Kaggle reset.

## Snapshot cố định

- Dataset repo: `vchiendev/food_vn_classification_v2` (repo_type=dataset; cache Private theo thiết kế upload).
- Revision: `ee12c45ef196d74687012461b11f1e53d4ceb823`. [Commit](https://huggingface.co/datasets/vchiendev/food_vn_classification_v2/commit/ee12c45ef196d74687012461b11f1e53d4ceb823).
- Manifest SHA256: `aaf88adc1f86fb36b7dd9c666104d31b21c9486c8a4f10b0499ee1fd08e6794e`.
- added_images.zip SHA256: `579128879b5c7cf8dac3e12464acc8d97e72f21cfabfb021dfa2678dffea25a7`.
- Combined: `695cc11845502d8af099f3e9a236d379e1a6eb48`; StreetFood: `72f40957172d98245bf180ba46e55cac190daba8`; V1: `221599cf222c9d2469d238e9fb0b39e017162604`.
- Task 2 dùng Kaggle Secret HF_TOKEN có quyền đọc; mount `quandang/vietnamese-foods` + giải nén ZIP 269 ảnh. Định vị qua `root_key`, `relative_path`, không dùng đường dẫn tuyệt đối session cũ. Không lưu token ra file.
- Nguồn: [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods), [Combined](https://huggingface.co/datasets/jeandeanny/vn-food-combined-2026), [StreetFood](https://huggingface.co/datasets/HoagMin/Vietnamese_StreetFood_Dataset). Giữ ghi công và điều kiện nguồn; Combined công bố CC BY-NC-SA 4.0, StreetFood CC BY 4.0. Cache Private không thay thế quyền sử dụng. Không công bố lại ảnh khi chưa rõ quyền.

---

[Task 2 →](plan_task2_pipeline.md)
