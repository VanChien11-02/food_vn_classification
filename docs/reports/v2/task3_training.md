# V2 · Task 3 — Huấn luyện SVM và tinh chỉnh MobileNetV2

[Mục lục báo cáo](../../bao_cao.md) · [Kế hoạch Task 3](../../plans/v2/plan_task3_training.md) · [task3a-mobilenetv2-v2](../../../notebooks/v2/task3a-mobilenetv2-v2.ipynb) · [task3b-svm-v2](../../../notebooks/v2/task3b-svm-v2.ipynb) · [task3c-finetune15-v2](../../../notebooks/v2/task3c-finetune15-v2.ipynb)

**Trạng thái:** Hai nhánh đã train và lưu model trên Hugging Face theo file xác nhận và output Kaggle. SVM đã nghiệm thu; summary CNN run đã upload được xác nhận đúng checksum và checkpoint. Task 3A/3B/3C hoàn thành, đã khóa CNN V2 Fine-tune 15 và SVM A5 V2 trước Test.

## 1. Nguồn và phạm vi

- `task3b-svm-v2(2).ipynb`, `svm_summary.json`, `final_hf_upload_info(1).json` (run CNN mới).
- `cnn_summary.json` lần chạy trước (run 4928ecf53409), `cnn_summary (1).json` run 2929982831d1 (SHA256 khớp receipt upload) và báo cáo V1 Task 6A/6B. Hai run CNN phải phân biệt.
- Snapshot dataset `vchiendev/food_vn_classification_v2` revision `ee12c45ef196d74687012461b11f1e53d4ceb823`; manifest SHA256 `aaf88adc1f86fb36b7dd9c666104d31b21c9486c8a4f10b0499ee1fd08e6794e`.
- 30 lớp, Train 17.796, Val 2.499, Test 5.006; giữ nguyên Val/Test của V1. Chỉ dùng Train để fit trọng số/scaler, dùng Val để lựa chọn. Không có số liệu Test V2.

## 2. SVM A5 — phương pháp và kết quả thực tế

RGB 224x224 -> HSV histogram 32 chiều (16+8+8). Gray 128x128 (resize trực tiếp từ ảnh gốc) -> HOG 1764 chiều, FFT 16 chiều. HOG 9 hướng, cell 16x16, block 2x2, L2-Hys. FFT dùng demean, Hann 2D, FFT2 norm=ortho, fftshift, log1p magnitude, trung bình 16 vành bỏ DC. Vector 1812 chiều.

StandardScaler theo từng chiều/nhóm, fit trên Train; nhân trọng số 1/sqrt(d) cho mỗi nhóm để giảm ảnh hưởng nhóm nhiều chiều. SVC kernel RBF, C=10, gamma=scale, probability=False, OVR decision score, không PCA, không class_weight. Không gọi điểm OVR là xác suất.

Cache V1 `f21d848d0aa5090f43ff441bd1b33e557cf50176`, fingerprint `79b8f1ee0bf07b018212`. Kiểm tra checksum NPZ, fingerprint, mapping, nhãn, relative_path và SHA256 lưu sẵn; đối chiếu 30 vector Train tính lại, max abs diff 0.0. Tái sử dụng 17.527 Train + 2.499 Val, trích xuất 269 ảnh mới ngoài mẫu kiểm tra. Không tải Test NPZ trong Task 3B.

| Chỉ số | V1 A5 Val (%) | V2 Val (%) | Delta (điểm %) |
|---|---:|---:|---:|
| Accuracy | 33,4534 | 33,5734 | +0,1200 |
| Macro-Precision | 33,0228 | 32,9240 | -0,0988 |
| Macro-Recall | 32,6366 | 32,8757 | +0,2391 |
| Macro-F1 | 32,2581 | 32,4014 | +0,1433 |
| Top-3 | Chưa đối chiếu | 55,1821 | — |

839/2499 dự đoán đúng; 1379/2499 có nhãn thật trong Top-3. X_train (17796,1812), X_val (2499,1812). Fit 391,607425741 s (~6 phút 32 giây), không bao gồm tải/trích xuất và dự đoán. Reload joblib dự đoán khớp 20 mẫu. SVM tăng nhẹ nhưng chưa đủ bằng chứng về cải thiện đáng kể.


![Ma trận nhầm lẫn SVM V2 trên Validation](../../../images/v2/03-training/svm_confusion.png)

*Ma trận nhầm lẫn SVM V2 trên Validation*

## 3. MobileNetV2 — phân biệt các lần chạy

Cấu hình thiết kế V1 Task 6A: ImageNet, augmentation chỉ Train, metadata shuffle seed 42, batch 32, frozen tối đa 10 epoch Adam 1e-3, fine-tuning tối đa 8 epoch Adam 1e-5, 30 layer cuối của backbone ngoại trừ BatchNormalization, chọn bằng Val Macro-F1. Cần kiểm tra model_config của run mới để xác nhận cấu hình thực tế.

| Chỉ số Val (%) | V1 Task6A Fine-tuned | V2 lần đầu Fine-tuned (4928ecf53409) | V2 lần mới (2929982831d1) |
|---|---:|---:|---|
| Accuracy | 73,63 | 73,23 | 72,99 |
| Macro-Precision | 75,14 | 74,59 | 74,79 |
| Macro-Recall | 74,03 | 73,52 | 73,31 |
| Macro-F1 | 73,86 | 73,51 | 73,28 |
| Top-3 | 89,72 | 89,60 | 89,40 |

Run đầu có trạng thái local_only. Run mới đã upload cả Frozen và Fine-tuned. Checksum của `cnn_summary.json` và `fine_tuned_best.keras` thay đổi giữa hai run. File `cnn_summary (1).json` có SHA256 `49c3241cd5328b0e033cec6517bbe19ef0433717904c94a10ebbab7eaceb8b5b`, khớp receipt run mới. Dataset revision, manifest hash, Train/Val đúng và test_evaluated=false. selected_stage=fine_tuned; SHA256 được ghi cho checkpoint khớp receipt. Đây không phải lần tải độc lập byte checkpoint.

### Kết quả từng giai đoạn của run 2929982831d1

| Chỉ số Validation | Frozen (%) | Fine-tuned (%) | Delta (điểm %) |
|---|---:|---:|---:|
| Accuracy | 66,9468 | 72,9892 | +6,0424 |
| Macro-Precision | 69,5651 | 74,7927 | +5,2276 |
| Macro-Recall | 67,4864 | 73,3096 | +5,8232 |
| Macro-F1 | 67,3725 | 73,2832 | +5,9106 |
| Top-3 | 86,7547 | 89,3958 | +2,6411 |

Fine-tuned đúng 1.824/2.499 ảnh; Top-3 đúng 2.234/2.499. SVM V2 có Accuracy 33,57%, CNN V2 cao hơn khoảng 39,42 điểm %. CNN V2 run mới thấp hơn V1 khoảng 0,64 điểm % Accuracy và 0,58 điểm % F1. Run V2 đầu và mới chênh 0,24 điểm % Accuracy, 0,22 điểm % F1. Không đủ bằng chứng quy toàn bộ thay đổi cho 269 ảnh mới hoặc khẳng định có ý nghĩa thống kê. File summary không cho biết epoch tốt nhất hoặc lịch sử loss của run mới; không gán đường học lần trước cho run mới.


![CNN V2 trước khi tinh chỉnh](../../../images/v2/03-training/frozen_confusion.png)

*CNN V2 trước khi tinh chỉnh*

![CNN V2 sau tinh chỉnh lần đầu](../../../images/v2/03-training/fine_tuned_confusion.png)

*CNN V2 sau tinh chỉnh lần đầu*

![Đường học MobileNetV2 V2](../../../images/v2/03-training/learning_curves.png)

*Đường học MobileNetV2 V2*

## 4. Bàn giao model

Repo `vchiendev/food_vn_classification_models_v2`.

| Artifact | Run | Commit |
|---|---|---|
| CNN | 2929982831d1 | [096d3cf](https://huggingface.co/vchiendev/food_vn_classification_models_v2/commit/096d3cf3703d3422e64972adb071afb63b890e02) |
| SVM | 776df2882cd8 | [a487d7a](https://huggingface.co/vchiendev/food_vn_classification_models_v2/commit/a487d7a43c139dab2a840befe57dd0c64ae91517) |

CNN path `task3_outputs/v2_final/cnn/2929982831d1`. Receipt báo uploaded_and_verified. SVM path `task3_outputs/v2_final/svm/776df2882cd8`. Notebook báo uploaded_and_verified, không có output lỗi. Chưa tải độc lập artifact Private hoặc chạy lại model.

- SVM checkpoint SHA256: `fc56240b028e7bc1c2f881820441251b4968b49695cd79c3d89f7117bfda4136`.
- CNN Fine-tuned SHA256: `ed8ee3187af3fcd58b19cc74662129b01e9a6c4daa5a4c4af54288db3fc21ea5`.
- CNN Frozen SHA256: `ad5fa6d92a09ded8166179544282ec749975eca7b1e25a93d9ef1149146993e6`.
- CNN summary SHA256: `49c3241cd5328b0e033cec6517bbe19ef0433717904c94a10ebbab7eaceb8b5b`.

## 5. Quyết định tiếp theo

Phạm vi Task 3A/3B đã đạt kỹ thuật. CNN ứng viên chính là Fine-tuned run 2929982831d1, SVM là run 776df2882cd8. Hai model đã lưu theo receipt/console. Không train lại vì thiếu file.

Có thể khóa ngay hai model và chuyển Task 4. Nếu nhóm còn muốn thử cải thiện CNN, đề xuất đúng một đối chứng [task3c-finetune15-v2.ipynb](../../../notebooks/v2/task3c-finetune15-v2.ipynb): dùng lại checkpoint Frozen tốt nhất của chính run đã upload, mở 30 layer cuối trừ BatchNormalization, Adam 1e-5, giữ dữ liệu, augmentation và callback V1/V2, tăng giới hạn Fine-tuning từ 8 lên 15. Không phải thêm 15 epoch vào Fine-tuned. Giữ toàn bộ artifact đối chứng cũ. Đọc và đối chiếu config nguồn trước khi train. Chọn checkpoint mới chỉ khi Macro-F1 Val lớn hơn 0,7328316708309968 và upload/kiểm chứng thành công; bằng hoặc thấp hơn giữ run cũ. Đây là thí nghiệm bổ sung, không phải kết quả bắt buộc, không đảm bảo cải thiện; một lần chạy chưa tách được ảnh hưởng ngẫu nhiên. Không thử thêm cấu hình sau đó.

Task 4: khóa cấu hình trước khi đánh giá trên cùng 5.006 ảnh Test V1 (đã từng được dùng, không phải tập mới hoàn toàn); so sánh SVM/CNN và V1/V2, một phép robustness/ablation phù hợp. Chọn model triển khai theo Validation (có thể là V1), không chọn theo Test. Không thêm nguồn dữ liệu.

## 6. Hạn chế

Tái dùng feature cache cũ được đối chiếu 30 mẫu, không tính lại mọi vector hoặc SHA256 byte của toàn bộ ảnh V1 trong Task 3B. pHash có thể bỏ sót gần trùng. SVM OVR chưa hiệu chuẩn xác suất. Mức tăng V2 nhỏ, một lần fit không đủ để kết luận quan hệ nhân quả hoặc ý nghĩa thống kê. Kết quả Task 3 dựa trên notebook/receipt người dùng cung cấp, không phải chạy lại độc lập. Chưa cập nhật GitHub.


## 7. Nghiệm thu Task 3C và khóa checkpoint (14/12/2026)

Nguồn: `cnn_finetune15_summary.json`, `cnn_selection.json`, `final_hf_upload_info(2).json`. Đã tính SHA256 file summary thực tế và đối chiếu receipt; checkpoint hash ghi trong summary/selection/receipt, revision, run ID và snapshot khớp. Chưa tải độc lập checkpoint Private. Không có notebook đã thực thi/history của lần 15 epoch trong ba tệp gửi, nên không suy ra số epoch thực chạy, best epoch hoặc thời gian huấn luyện.

Đối chứng được thiết kế bắt đầu từ Frozen tốt nhất run 2929982831d1, tăng giới hạn Fine-tuning từ 8 lên 15, không cộng thêm 15 epoch vào Fine-tuned. EarlyStopping và lựa chọn trên Validation giữ nguyên; summary không chứng minh đầy đủ từng hyperparameter thực chạy.

| Chỉ số Val | Baseline 8 (%) | Trial tối đa 15 (%) | Delta (điểm %) |
|---|---:|---:|---:|
| Accuracy | 72.9892 | 73.5094 | +0.5202 |
| Macro-Precision | 74.7927 | 74.8312 | +0.0384 |
| Macro-Recall | 73.3096 | 73.6675 | +0.3579 |
| Macro-F1 | 73.2832 | 73.6765 | +0.3934 |
| Top-3 Accuracy | 89.3958 | 90.1961 | +0.8003 |

Trial đúng 1.837/2.499 ảnh (tăng 13 ảnh); Top-3 đúng 2.254/2.499. Macro-F1 tăng 0,3934 điểm phần trăm; quy tắc chọn nghiêm ngặt được đáp ứng. So với V1 Task 6A, Accuracy thấp hơn khoảng 0,12 điểm %, Macro-F1 thấp hơn khoảng 0,18 điểm %, Top-3 cao hơn khoảng 0,48 điểm %. Không quy kết cải thiện do dữ liệu hoặc số epoch một cách nhân quả; GPU có biến thiên, chỉ một trial kéo dài. Không có bằng chứng ý nghĩa thống kê.

**CNN V2 chính thức:** `fine_tuned_15_best.keras`; run `291273c0834b`; revision `45f471956721e0e171cb4e51a4b483fc53d78399`; thư mục `task3_outputs/v2_final/cnn_extended/291273c0834b`; SHA256 `f1a03d7a59f74f50a321082df3ea37b22b351b3a3780f9cca147e51bae987e0f`; summary SHA256 `7da6a0cd8de746d700b6d4f84150e21916d4fad17063148ba6a71a9e6c7f8ed8`. [Commit](https://huggingface.co/vchiendev/food_vn_classification_models_v2/commit/45f471956721e0e171cb4e51a4b483fc53d78399). SVM V2 giữ run `776df2882cd8` revision `a487d7a43c139dab2a840befe57dd0c64ae91517`, SHA256 `fc56240b028e7bc1c2f881820441251b4968b49695cd79c3d89f7117bfda4136`. Cả hai khóa trước Test, không huấn luyện tiếp. Các mục 3–5 là lịch sử quyết định trước trial; mục này thay thế quyết định chờ khóa.

Task 4 đánh giá hai mô hình V2 đã khóa, đối chiếu kết quả V1 lịch sử trên cùng 5.006 Test, thực hiện một robustness Gaussian blur 7×7 sigma=2 trên 600 ảnh cố định. Không dùng Test để chọn model. V1 vẫn có Val Macro-F1 cao hơn V2; nếu chọn mặc định giữa các phiên bản theo Validation thì V1. Chưa có kết quả Test V2, chưa cập nhật GitHub.

![Ma trận nhầm lẫn của CNN V2 Fine-tune 15](../../../images/v2/03-training/fine_tuned_15_confusion.png)

*Ma trận nhầm lẫn của CNN V2 Fine-tune 15*

![So sánh loss, Accuracy và Macro-F1 khi giới hạn ở 8 và 15 epoch](../../../images/v2/03-training/fine_tuned_15_curves.png)

*So sánh loss, Accuracy và Macro-F1 khi giới hạn ở 8 và 15 epoch*

---

[← Task 2](task2_pipeline.md) · [Task 4 →](task4_evaluation.md) · [Mục lục báo cáo](../../bao_cao.md)
