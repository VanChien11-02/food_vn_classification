# PLAN — Nhận dạng món ăn Việt Nam (V2 Final)

**Môn học:** Xử lý ảnh số. **Task 1: hoàn thành và lưu snapshot.** Task 2: hoàn thành theo notebook và pipeline_check.json đã chạy. Task 3: hoàn thành, CNN V2 Fine-tune 15 và SVM A5 V2 đã khóa bằng Validation. Task 4: hoàn thành theo notebook thực tế và log upload. Task 5: hoàn thành phần tích hợp demo local.

## 1. Phạm vi và kết quả kế thừa

- Phân loại ảnh một món chính trong 30 lớp cố định. SVM RBF A5 (HSV + HOG + FFT) làm baseline, MobileNetV2 fine-tuned làm mô hình chính; giữ Streamlit hiện có.
- V1 là đối chứng; giữ nguyên notebook, checkpoint và số liệu lịch sử. Không ghi đè artifact V1.
- V1 Test: SVM Accuracy 32,26%, Macro-F1 31,05%; MobileNetV2 Accuracy 72,81%, Macro-F1 73,20%, Top-3 89,29%. Kết quả Validation xem Task 3; kết quả Test V2 đã có tại Task 4. Không so sánh Validation V2 với Test V1.

## 2. Task 1 — Dataset V2 Final [HOÀN THÀNH]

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

### Snapshot cố định

- Dataset repo: `vchiendev/food_vn_classification_v2` (repo_type=dataset; cache Private theo thiết kế upload).
- Revision: `ee12c45ef196d74687012461b11f1e53d4ceb823`. [Commit](https://huggingface.co/datasets/vchiendev/food_vn_classification_v2/commit/ee12c45ef196d74687012461b11f1e53d4ceb823).
- Manifest SHA256: `aaf88adc1f86fb36b7dd9c666104d31b21c9486c8a4f10b0499ee1fd08e6794e`.
- added_images.zip SHA256: `579128879b5c7cf8dac3e12464acc8d97e72f21cfabfb021dfa2678dffea25a7`.
- Combined: `695cc11845502d8af099f3e9a236d379e1a6eb48`; StreetFood: `72f40957172d98245bf180ba46e55cac190daba8`; V1: `221599cf222c9d2469d238e9fb0b39e017162604`.
- Task 2 dùng Kaggle Secret HF_TOKEN có quyền đọc; mount `quandang/vietnamese-foods` + giải nén ZIP 269 ảnh. Định vị qua `root_key`, `relative_path`, không dùng đường dẫn tuyệt đối session cũ. Không lưu token ra file.
- Nguồn: [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods), [Combined](https://huggingface.co/datasets/jeandeanny/vn-food-combined-2026), [StreetFood](https://huggingface.co/datasets/HoagMin/Vietnamese_StreetFood_Dataset). Giữ ghi công và điều kiện nguồn; Combined công bố CC BY-NC-SA 4.0, StreetFood CC BY 4.0. Cache Private không thay thế quyền sử dụng. Không công bố lại ảnh khi chưa rõ quyền.

## 3. Task 2 — Pipeline và xử lý ảnh [HOÀN THÀNH]

- [x] Chạy `task2-data-pipeline-v2.ipynb`: tải đúng revision, kiểm tra checksum manifest/ZIP, so sánh mapping và tập V1 với manifest gốc, giải nén 269 ảnh, kiểm tra hash từng ảnh mới và đường dẫn toàn bộ dữ liệu. Không quét lại pHash toàn bộ.
- [x] Dùng lại các hàm V1: đọc OpenCV BGR -> RGB, resize RGB 224x224 trực tiếp cho CNN/HSV, resize trực tiếp 128x128 -> gray cho HOG/FFT; INTER_AREA khi thu nhỏ, INTER_LINEAR khi phóng. CNN nhận RGB uint8 ở đầu vào; chuẩn hóa MobileNetV2 trong mô hình đúng cấu hình V1, augmentation chỉ Train ở Task 3.
- [x] HSV 32 (16+8+8 bins), HOG 1764, FFT 16; giữ đúng thứ tự vector 1812 và tham số V1. Kiểm tra đầu vào/đầu ra trên ảnh Train. Không fit scaler ở Task 2.
- [x] Minh họa trước/sau với histogram kênh V, CLAHE, Gaussian, Sobel/Canny, phổ FFT, HOG; tái sử dụng kết quả Task 3 V1 cho lý thuyết. Phân biệt minh họa và pipeline mô hình thực sự. Không áp toàn bộ phép lọc vào ảnh train, không thêm morphology/thuật toán không cần thiết.
- [x] Lưu module dùng chung, cấu hình, thống kê kiểm tra và hình minh họa. Chỉ đánh dấu hoàn thành khi notebook chạy thật, kiểm tra passed. Không cần upload lại ảnh V2.

**Nghiệm thu Task 2:** `pipeline_check.json` báo `passed`; 4 cell thực thi thành công, 299 ảnh Train (269 mới + 30 V1) kiểm thử hai đầu vào. Snapshot đã tải thành công trên Kaggle. Xem `bao_cao_task2_v2.md`. Không tính lại SHA256 ảnh V1 hoặc tuyên bố đã kiểm thử mọi pixel.

## 4. Task 3 — Huấn luyện mô hình [HOÀN THÀNH]

- [x] Task 3A: MobileNetV2 V2. Lần đầu `4928ecf53409` đã train, chọn Fine-tuned, Accuracy Val 73,2293%, Macro-F1 73,5064%, Top-3 89,5958%; receipt `local_only`. Nhóm đã chạy lại từ đầu với UPLOAD_HF=True, run mới `2929982831d1`, receipt `uploaded_and_verified`, commit `096d3cf3703d3422e64972adb071afb63b890e02`. Summary run mới đã đối chiếu SHA256 đúng receipt; Fine-tuned được chọn, Val Accuracy 72,9892%, Macro-P 74,7927%, Macro-R 73,3096%, Macro-F1 73,2832%, Top-3 89,3958%. Không dùng metrics lần đầu cho checkpoint mới. Chưa tải độc lập model_config của run mới.
- [x] Task 3B: SVM A5 V2, run `776df2882cd8`. Notebook thực thi thành công. SVC RBF C=10 gamma=scale, StandardScaler từng nhóm fit Train, trọng số 1/sqrt(d), không PCA. Cache V1 kiểm tra checksum/nhãn/thứ tự, 30 vector kiểm tra lại có max abs diff=0, chỉ trích xuất thêm 269 ảnh ngoài mẫu kiểm tra. X_train=(17796,1812), X_val=(2499,1812). Fit 391,6074 s; nạp lại model kiểm tra 20 mẫu. Val: Accuracy 33,5734%, Macro-P 32,9240%, Macro-R 32,8757%, Macro-F1 32,4014%, Top-3 55,1821%. 839/2499 ảnh đúng. Score SVC OVR không phải xác suất.
- [x] Lưu hai mô hình riêng trong `vchiendev/food_vn_classification_models_v2` (Private theo code). Không ghi đè V1. Xác nhận dựa trên receipt CNN và output notebook SVM, chưa tải độc lập repo Private.
- [x] Đọc summary run CNN mới, xác nhận SHA256 của file summary, revision dataset, số Train/Val, selected_checkpoint và checksum được ghi trong summary khớp receipt upload; ghi metrics đúng run. Chưa tải độc lập checkpoint hoặc model_config.
- [x] Task 3C: dùng lại checkpoint Frozen run 2929982831d1; thử Fine-tuning tối đa 15 epoch. Run `291273c0834b`, Val Accuracy 73,5094%, Macro-P 74,8312%, Macro-R 73,6675%, Macro-F1 73,6765%, Top-3 90,1961%. Tăng 0,3934 điểm % Macro-F1 so với run 8 epoch đã upload. Summary báo passed, chưa đánh giá Test; receipt uploaded_and_verified, SHA256 file summary khớp, checkpoint hash và revision nhất quán với selection.
- [x] Khóa CNN V2 `fine_tuned_15_best.keras` và SVM V2 `svm_pipeline.joblib`. Chọn CNN V2 theo Validation, không tuning tiếp hoặc chọn theo Test. V1 vẫn là đối chứng và có Val Macro-F1 cao hơn CNN V2 (73,86% vs 73,68%); nếu chọn mô hình mặc định giữa V1/V2 theo Val Macro-F1 thì giữ V1. Có thể trình bày cả hai phiên bản trong demo, không dùng Test để đổi quyết định.

### Artifact bàn giao

| Nhánh | Run | Revision | Thư mục |
|---|---|---|---|
| CNN V2 baseline 8 epoch | 2929982831d1 | `096d3cf3703d3422e64972adb071afb63b890e02` | `task3_outputs/v2_final/cnn/2929982831d1` |
| CNN V2 khóa cuối | 291273c0834b | `45f471956721e0e171cb4e51a4b483fc53d78399` | `task3_outputs/v2_final/cnn_extended/291273c0834b` |
| SVM A5 V2 | 776df2882cd8 | `a487d7a43c139dab2a840befe57dd0c64ae91517` | `task3_outputs/v2_final/svm/776df2882cd8` |

- CNN V2 khóa cuối `fine_tuned_15_best.keras` SHA256: `f1a03d7a59f74f50a321082df3ea37b22b351b3a3780f9cca147e51bae987e0f`. Summary SHA256 `7da6a0cd8de746d700b6d4f84150e21916d4fad17063148ba6a71a9e6c7f8ed8`; `cnn_selection.json` báo `locked`, `selected=trial_15`.
- SVM `svm_pipeline.joblib` SHA256: `fc56240b028e7bc1c2f881820441251b4968b49695cd79c3d89f7117bfda4136`.
- CNN `fine_tuned_best.keras` SHA256: `ed8ee3187af3fcd58b19cc74662129b01e9a6c4daa5a4c4af54288db3fc21ea5`.
- CNN `frozen_best.keras` SHA256: `ad5fa6d92a09ded8166179544282ec749975eca7b1e25a93d9ef1149146993e6`.
- CNN `cnn_summary.json` SHA256: `49c3241cd5328b0e033cec6517bbe19ef0433717904c94a10ebbab7eaceb8b5b`. Summary mới khớp SHA256 này, chọn `fine_tuned_best.keras` của run `2929982831d1`.
- SVM V1 Val (Task 6B A5): Accuracy 33,4534%, Macro-F1 32,2581%; V2 tăng khoảng 0,12 và 0,14 điểm phần trăm. Mức tăng nhỏ, không khẳng định ý nghĩa thống kê.
- Hai lần CNN V2 tối đa 8 epoch thấp hơn V1 trên Val (run mới giảm khoảng 0,64 điểm % Accuracy và 0,58 điểm % Macro-F1). CNN V2 khóa cuối có Val Macro-F1 73,6765%. Test V2 xem Task 4; không đủ bằng chứng quy nguyên nhân cho dữ liệu hoặc khẳng định ý nghĩa thống kê. Không cần quay lại Task 1.

## 5. Task 4 — Đánh giá và phân tích [HOÀN THÀNH]

Notebook thực tế `task4-evaluation-v2(2).ipynb` (5 cell code thực thi, không lỗi); run `ff9176e059b5`. Đánh giá checkpoint đã khóa, không fit hoặc chọn theo Test. Snapshot, mapping, checksum, Test cache được kiểm chứng theo notebook. Số liệu V1 là lịch sử Task 7, không chạy lại.

- [x] Đánh giá trên cùng 5.006 ảnh Test V1. Đã có Accuracy, macro Precision/Recall/F1, Top-3, confusion matrix, per-class CSV, top confusions CSV, ảnh đúng/sai và phân tích giới hạn.
- [x] So sánh V1–V2, SVM–CNN theo cùng tập đánh giá. Test V1 đã từng dùng trước đó, không phải tập mới độc lập. Mức tăng nhỏ; CNN V2 thay đổi cả dữ liệu và giới hạn fine-tuning, không thể quy toàn bộ cải thiện cho 269 ảnh mới.
- [x] Robustness trên 600 ảnh (20/lớp, seed 42), Gaussian Blur 7×7, sigmaX=sigmaY=2 trên RGB gốc trước resize. Accuracy SVM 33,6667% → 22,8333% (−10,8333 điểm %); CNN 73,0000% → 72,1667% (−0,8333 điểm %). SVM clean cache max abs diff=0 và 0 dự đoán khác biệt. Không chọn lại model. Không mở rộng thêm thí nghiệm; chưa chạy ablation riêng preprocessing V2, không coi minh họa là chứng minh tăng Accuracy.
- [x] Kiểm tra JSON và CSV đính kèm khớp toàn bộ chỉ số; summary khớp output cuối. Đã viết `bao_cao_task4_v2.md` và trích 7 hình từ notebook thực tế. Không suy ra số liệu per-class chính xác từ màu heatmap; CSV chi tiết lưu tại artifact Task 4.
- [x] Log cuối notebook ghi `uploaded_and_verified`, revision `34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4`. Receipt `hf_upload_info(1).json` gửi kèm thuộc dataset Task 1, không phải receipt Task 4. Xác nhận Task 4 dựa trên log và code kiểm chứng upload; chưa tải độc lập repo Private. Có thể lưu thêm `final_hf_upload_info.json` của Task 4 làm minh chứng, không cần chạy lại đánh giá.

### Kết quả Test chính thức

| Mô hình | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Top-3 (%) | Đúng/5006 |
|---|---:|---:|---:|---:|---:|---:|
| SVM V1 | 32,2613 | 31,4498 | 31,3854 | 31,0465 | 53,1163 | 1615 |
| SVM V2 | 32,3212 | 31,7015 | 31,6027 | 31,2761 | 53,5158 | 1618 |
| CNN V1 | 72,8126 | 74,3678 | 73,0526 | 73,1986 | 89,2928 | 3645 |
| CNN V2 Fine-tune 15 | 73,0923 | 74,8388 | 73,3165 | 73,6221 | 89,8122 | 3659 |

- SVM V2 Accuracy tăng 0,0599, Macro-F1 tăng 0,2296 điểm %. CNN V2 Accuracy tăng 0,2797, Macro-F1 tăng 0,4235, Top-3 tăng 0,5194 điểm %. Không khẳng định ý nghĩa thống kê; không dùng Test để đổi quyết định chọn mô hình mặc định theo Validation.
- Repo: `vchiendev/food_vn_classification_models_v2`; revision `34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4`; path `task4_outputs/v2_final/ff9176e059b5`. [Kết quả Task 4](https://huggingface.co/vchiendev/food_vn_classification_models_v2/tree/34cc1fffccb0603b1aa90fbdbb0b20e5ef66d3c4/task4_outputs/v2_final/ff9176e059b5).
- Lưu metrics, predictions, confusion matrix, robustness, config và checksums; hình ảnh món ăn chỉ giữ local. Không chạy lại Task 4 hoặc tinh chỉnh checkpoint theo Test.

**Tiến độ:** Hoàn thành Task 1–4 và phần demo local của Task 5.

## 6. Task 5 — Demo, báo cáo, bảo vệ

- [x] Tích hợp MobileNetV2 V2 Fine-tune 15 và SVM A5 V2 vào Streamlit, dùng chung mapping 30 lớp và pipeline đã đánh giá. Giữ MobileNetV2 V1 mặc định theo Macro-F1 Validation. Đã kiểm tra SHA-256, chạy 20 lượt suy luận từ cache trên 5 ảnh bằng 4 checkpoint và kiểm tra đổi model V2, kết quả dinh dưỡng, ảnh lỗi qua AppTest. [Hướng dẫn ứng dụng](../../food_vn_app/README.md)
- [ ] Báo cáo khoa học tối thiểu 40 trang không tính phụ lục, theo 8 mục: Giới thiệu; Tổng quan lý thuyết; Bài toán và dữ liệu; Phương pháp; Thí nghiệm và so sánh; Demo; Kết luận/hướng phát triển; Tài liệu tham khảo IEEE. Có hình, bảng, pseudocode, giải thích công thức/thông số và phân tích lỗi.
- [ ] Slide/vấn đáp: giải thích resize, màu, histogram/CLAHE, lọc, HSV/HOG/FFT, CNN/transfer learning, độ đo, kết quả và giới hạn.

## 7. Nguyên tắc phạm vi

Không làm lại Task 1 hoặc quay lại 1A–1D, không kiểm duyệt từng ảnh, không thêm hệ thống quản lý nhiều tầng. Không xóa kết quả V1; giai đoạn 2–5 tận dụng code cũ. Căn cứ YeuCau_DoAn_XuLyAnh.pdf, phiếu điểm, các báo cáo V1 và kết quả Task 1 V2 Final do nhóm cung cấp.
