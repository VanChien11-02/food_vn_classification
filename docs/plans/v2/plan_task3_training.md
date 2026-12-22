# Task 3 — Huấn luyện mô hình

[Kế hoạch V2](PLAN.md) · [Báo cáo Task 3](../../reports/v2/task3_training.md)

- [x] Task 3A: MobileNetV2 V2. Lần đầu `4928ecf53409` đã train, chọn Fine-tuned, Accuracy Val 73,2293%, Macro-F1 73,5064%, Top-3 89,5958%; receipt `local_only`. Nhóm đã chạy lại từ đầu với UPLOAD_HF=True, run mới `2929982831d1`, receipt `uploaded_and_verified`, commit `096d3cf3703d3422e64972adb071afb63b890e02`. Summary run mới đã đối chiếu SHA256 đúng receipt; Fine-tuned được chọn, Val Accuracy 72,9892%, Macro-P 74,7927%, Macro-R 73,3096%, Macro-F1 73,2832%, Top-3 89,3958%. Không dùng metrics lần đầu cho checkpoint mới. Chưa tải độc lập model_config của run mới.
- [x] Task 3B: SVM A5 V2, run `776df2882cd8`. Notebook thực thi thành công. SVC RBF C=10 gamma=scale, StandardScaler từng nhóm fit Train, trọng số 1/sqrt(d), không PCA. Cache V1 kiểm tra checksum/nhãn/thứ tự, 30 vector kiểm tra lại có max abs diff=0, chỉ trích xuất thêm 269 ảnh ngoài mẫu kiểm tra. X_train=(17796,1812), X_val=(2499,1812). Fit 391,6074 s; nạp lại model kiểm tra 20 mẫu. Val: Accuracy 33,5734%, Macro-P 32,9240%, Macro-R 32,8757%, Macro-F1 32,4014%, Top-3 55,1821%. 839/2499 ảnh đúng. Score SVC OVR không phải xác suất.
- [x] Lưu hai mô hình riêng trong `vchiendev/food_vn_classification_models_v2` (Private theo code). Không ghi đè V1. Xác nhận dựa trên receipt CNN và output notebook SVM, chưa tải độc lập repo Private.
- [x] Đọc summary run CNN mới, xác nhận SHA256 của file summary, revision dataset, số Train/Val, selected_checkpoint và checksum được ghi trong summary khớp receipt upload; ghi metrics đúng run. Chưa tải độc lập checkpoint hoặc model_config.
- [x] Task 3C: dùng lại checkpoint Frozen run 2929982831d1; thử Fine-tuning tối đa 15 epoch. Run `291273c0834b`, Val Accuracy 73,5094%, Macro-P 74,8312%, Macro-R 73,6675%, Macro-F1 73,6765%, Top-3 90,1961%. Tăng 0,3934 điểm % Macro-F1 so với run 8 epoch đã upload. Summary báo passed, chưa đánh giá Test; receipt uploaded_and_verified, SHA256 file summary khớp, checkpoint hash và revision nhất quán với selection.
- [x] Khóa CNN V2 `fine_tuned_15_best.keras` và SVM V2 `svm_pipeline.joblib`. Chọn CNN V2 theo Validation, không tuning tiếp hoặc chọn theo Test. V1 vẫn là đối chứng và có Val Macro-F1 cao hơn CNN V2 (73,86% vs 73,68%); nếu chọn mô hình mặc định giữa V1/V2 theo Val Macro-F1 thì giữ V1. Có thể trình bày cả hai phiên bản trong demo, không dùng Test để đổi quyết định.

## Artifact bàn giao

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

---

[← Task 2](plan_task2_pipeline.md) · [Task 4 →](plan_task4_evaluation.md)
