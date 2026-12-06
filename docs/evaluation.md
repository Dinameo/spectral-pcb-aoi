# Báo cáo Đánh giá Định lượng & Nghiên cứu Ablation — `spectral-pcb-aoi`

Tài liệu này ghi nhận toàn bộ kết quả đánh giá định lượng của hệ thống **100% Classical Computer Vision & 2D Signal Processing (0% AI/ML/DL)** trên 3 tập benchmark: **Synthetic Multi-Seed**, **Real DeepPCB (MIT License)** và **Real MVTec AD `grid` (CC BY-NC-SA 4.0)**.

Toàn bộ số liệu trong tài liệu này khớp chính xác tuyệt đối với các tệp kết quả được theo dõi trong Git:
- [`docs/benchmarks/eval_summary.json`](benchmarks/eval_summary.json)
- [`docs/benchmarks/pcb_ablation.csv`](benchmarks/pcb_ablation.csv)
- [`docs/benchmarks/periodic_ablation.csv`](benchmarks/periodic_ablation.csv)

---

## 1. Xác thực Nguồn Dữ liệu Thực tế & SHA-256

Script [`scripts/download_real_datasets.py`](../scripts/download_real_datasets.py) tải trực tiếp hai tập dữ liệu mở hợp lệ giấy phép về thư mục `data/real_datasets/` (được `.gitignore` loại trừ khỏi Git) và kiểm chứng **100% ảnh có mã băm SHA-256 duy nhất (`80 / 80` ảnh duy nhất, không trùng lặp nội dung)**:

| Bộ dữ liệu | Nguồn chính thức | Giấy phép | Số lượng mẫu kiểm chứng |
| :--- | :--- | :--- | :--- |
| **DeepPCB** | `https://github.com/tangsanli5201/DeepPCB` | **MIT License** | **24 cặp ảnh** (48 ảnh `640×640`, 141 bounding boxes trải đủ 6 lớp lỗi `open`, `short`, `mousebite`, `spur`, `spurious_copper`, `pinhole`) + 12 mẫu `template` biến dạng sạch để đo `FPR` và `Alignment RMSE` |
| **MVTec AD `grid`** | `https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/grid` | **CC BY-NC-SA 4.0** | **32 ảnh `1024×1024`**: **12 ảnh `good`** (không lỗi, đo `Pixel/Image FPR`) + **20 ảnh lỗi** (4 ảnh mỗi lớp `bent`, `broken`, `glue`, `metal_contamination`, `thread`) kèm pixel-level ground-truth binary mask |

---

## 2. Quy ước Chỉ số Đánh giá

1. **Synthetic PCB & Synthetic Periodic / MVTec `grid` (Pixel-level Ground Truth):**
   - Tính trực tiếp `Pixel IoU`, `Pixel Dice/F1`, `Pixel Precision`, `Pixel Recall`, `Clean Pixel FPR` và `Clean Image FPR` (tỷ lệ ảnh sạch bị báo lỗi giả).
   - `Alignment Corner RMSE (px)`: Căn trung bình bình phương (đơn vị điểm ảnh) của khoảng cách Euclid giữa vị trí 4 góc ảnh $p _ i$ (`(0, 0)`, `(W-1, 0)`, `(W-1, H-1)`, `(0, H-1)`) khi chiếu qua $H _ {\text{est}}$ và khi chiếu qua $H _ {\text{gt}}$ (cùng chiều ánh xạ, sau khi chia tọa độ thuần nhất): $\mathrm{RMSE} = \sqrt{\frac{1}{4} \sum _ {i=1}^{4} \lVert H _ {\text{est}}(p _ i) - H _ {\text{gt}}(p _ i) \rVert _ 2^2}$.
2. **Real DeepPCB (Box-level Ground Truth):**
   - Vì DeepPCB cung cấp nhãn dạng bounding boxes `(x1, y1, x2, y2, class_id)` thay vì pixel mask, hệ thống đánh giá minh bạch theo 4 nhóm chỉ số:
     - **Box-level Detection (`Box Precision`, `Box Recall`, `Box F1`):** Khớp 1-1 tham lam giữa các thành phần lỗi dự đoán và GT box theo tiêu chí `Box IoU >= 0.10` hoặc tâm vùng dự đoán nằm trong GT box (đệm dung sai `4 px`).
     - **`Pixel Precision in GT Boxes`:** Tỷ lệ pixel báo lỗi nằm trong hợp các GT box trên tổng số pixel báo lỗi.
     - **`6-Class Accuracy`:** Tỷ lệ phân loại đúng lớp lỗi (`open`, `short`, `mousebite`, `spur`, `spurious_copper`, `pinhole`) trên các hộp TP khớp được, thuần bằng luật hình học–tô-pô: biến thiên số thành phần liên thông $\Delta N _ {\text{cc}}$, độ chồng lấp biên, độ tròn và cực tính đồng tối/sáng tự động nhận diện.
     - **Semi-Synthetic Perturbation trên 12 `template` DeepPCB thật:** Áp dụng biến đổi hình học biết trước $H _ {\text{gt}}$ (dịch chuyển lẻ pixel, xoay $\pm 1.5^\circ$, co giãn `1.005×`, gradient sáng + nhiễu) để đo chính xác `Semi-Synth Align RMSE (px)` và `Clean Pixel/Image FPR`.

---

## 3. Kết quả Ablation — Nhánh 1: Reference-Based PCB AOI (`A1`, `A2`, `A3`)

### 3.1. Synthetic Multi-Seed PCB Benchmark (`6` mẫu lỗi + `6` mẫu sạch, `512×512`)

| Cấu hình | Align RMSE (px) | Pixel IoU | Pixel Dice/F1 | Pixel Precision | Pixel Recall | 6-Class Acc | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** (ORB-only + Otsu) | `0.4696` | `0.9653` | `0.9813` | `0.9715` | `0.9927` | `0.0` | `0.285231` | `1.0` | `35.48` |
| **A2** (+Pyramid ECC + Valid ROI) | `0.1879` | `0.9967` | `0.9983` | `0.9997` | `0.997` | `0.0` | `0.324937` | `1.0` | `91.93` |
| **A3** (Full: +Illum +Morph +MAD/Gated Otsu + Topology) | **`0.1879`** | **`0.9736`** | **`0.9866`** | **`0.9953`** | **`0.9781`** | **`1.0`** | **`0.0`** | **`0.0`** | `342.03` |

![Reference-Based PCB AOI Alignment and Ablation](assets/pcb_alignment_and_ablation.png)

### 3.2. Real DeepPCB Benchmark (`24` cặp ảnh thật, `141` GT boxes + `12` bản sạch biến dạng)

| Cấu hình | Semi-Synth RMSE (px) | Box TP / FP / FN | Box Precision | Box Recall | Box F1 | Pixel Prec in GT | 6-Class Acc | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** (ORB-only + Otsu) | `3.6927` | `135 / 1994 / 6` | `0.0634` | `0.9574` | `0.1189` | `0.1387` | `0.0` | `0.014378` | `0.9167` | `53.1` |
| **A2** (+Pyramid ECC + Valid ROI) | `0.2177` | `138 / 2019 / 3` | `0.064` | `0.9787` | `0.1201` | `0.1725` | `0.0` | `0.145303` | `1.0` | `237.19` |
| **A3** (Full Classical Pipeline) | **`0.2177`** | **`141 / 110 / 0`** | **`0.5618`** | **`1.0`** | **`0.7194`** | **`0.8086`** | **`0.617`** | **`0.0`** | **`0.0`** | `590.37` |

**Phân tích khoa học:**
- **Pyramid ECC (`A2`/`A3` vs `A1`):** Giảm sai số căn chỉnh trên ảnh DeepPCB thật từ **`3.6927 px` xuống `0.2177 px`** (cải thiện ~17×, đạt chuẩn sub-pixel).
- **Morphology + Local Illumination + MAD/Gated Otsu (`A3` vs `A1`/`A2`):** Loại bỏ gần như toàn bộ viền giả do nhiễu nén JPEG và chênh sáng — cắt giảm `Box FP` từ **`2,019` xuống `110`** (giảm ~18×), nâng `Box F1` từ `0.1201` lên **`0.7194`**, đạt **`Box Recall = 1.0` (141/141 lỗi thật)** và đưa **`Clean Image FPR` từ `1.0` (100% báo giả) về `0.0` (0% báo giả)**.
- **Phân loại Hình học–Tô-pô thuần toán học (0% ML):** Đạt `100%` (`1.0`) trên synthetic và **`61.7%` (`0.617`)** trên 6 lớp lỗi thực tế của DeepPCB hoàn toàn không dùng mô hình học máy.

![Real DeepPCB Contact Sheet](assets/deeppcb_real_contact_sheet.png)

---

## 4. Kết quả Ablation — Nhánh 2: Reference-Free Periodic Texture AOI (`B1`, `B2`)

### 4.1. Synthetic Multi-Seed Periodic Benchmark (`6` mẫu lỗi + `6` mẫu sạch, `512×512`)

| Cấu hình | Pixel IoU | Pixel Dice/F1 | Pixel Precision | Pixel Recall | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** (Spatial High-Pass Baseline) | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `12.03` |
| **B2** (Full 2D FFT Symmetric Gaussian Notch) | **`0.5772`** | **`0.7318`** | **`0.5934`** | **`0.9548`** | **`0.0`** | **`0.0`** | `129.81` |

![2D FFT Symmetric Gaussian Notch Walkthrough](assets/fft_notch_spectrum_walkthrough.png)

### 4.2. Real MVTec AD `grid` Benchmark (`20` ảnh lỗi + `12` ảnh `good`, `1024×1024`)

| Cấu hình | Pixel IoU | Pixel Dice/F1 | Pixel Precision | Pixel Recall | Image Defect Recall | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** (Spatial High-Pass Baseline) | `0.004` | `0.0077` | `0.2046` | `0.0041` | `0.25` | `0.000021` | `0.1667` | `39.03` |
| **B2** (Full 2D FFT Symmetric Gaussian Notch) | **`0.0222`** | **`0.0359`** | `0.1043` | **`0.0226`** | `0.15` | `0.000477` | `0.25` | `636.61` |

**Phân tích khoa học & Giới hạn minh bạch trên MVTec `grid`:**
- Trên bề mặt tuần hoàn tổng hợp có chu kỳ ổn định, `B2` (`Reflect Padding + 2D Tukey + Auto-Peak + Symmetric Gaussian Notch`) đạt **`F1 = 0.7318` (`Recall = 0.9548`, `Clean FPR = 0.0`)** trong khi baseline không gian `B1` hoàn toàn thất bại (`F1 = 0.0`).
- Trên ảnh thực tế MVTec AD `grid` (`1024×1024`), `B2` cải thiện **`Pixel IoU` gấp 5.5× (`0.0222` vs `0.004`)** và **`Dice/F1` gấp 4.7× (`0.0359` vs `0.0077`)** so với `B1`, phát hiện tốt các dị vật có tương phản cục bộ rõ (`metal_contamination`, `thread`). Tuy nhiên, do lưới kim loại thực tế bị cong nhẹ và biến dạng hình học không dừng (*non-stationary spacing*), các lỗi uốn dây biên độ nhỏ (`bent`) và keo trong suốt (`glue`) khó tách hoàn toàn bằng biến đổi Fourier toàn cục 2D tĩnh — đây là giới hạn vật lý kinh điển của lọc phổ toàn cục thuần cổ điển (có thể cải tiến trong tương lai bằng STFT 2D cục bộ hoặc ngân hàng bộ lọc Gabor đa hướng).

![Real MVTec AD grid Contact Sheet](assets/mvtec_grid_real_contact_sheet.png)

---

## 5. Tái lập Thực nghiệm & Trích dẫn Dữ liệu

```bash
# 1. Tải và kiểm chứng SHA-256 tập dữ liệu thật (DeepPCB + MVTec grid)
python scripts/download_real_datasets.py

# 2. Chạy toàn bộ benchmark Ablation và xuất docs/benchmarks/*.json, *.csv
spectral-pcb-aoi evaluate --data-root data/real_datasets --output-dir docs/benchmarks

# 3. Tái tạo 4 ảnh kiểm chứng vào docs/assets/*.png
python scripts/generate_verification_assets.py

# 4. Chạy toàn bộ bộ kiểm thử (bao gồm Zero-AI AST guard cho cả src/ và scripts/)
pytest -v
```

### Trích dẫn & Bản quyền Bộ dữ liệu
1. **DeepPCB (MIT License):** Tang, S., He, F., Huang, X., & Yang, J. (2019). *Online PCB Defect Detector on a New PCB Defect Dataset*. arXiv:1902.06197. `https://github.com/tangsanli5201/DeepPCB`.
2. **MVTec AD — `grid` subset (CC BY-NC-SA 4.0):** Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR 2019. Public mirror: `https://huggingface.co/datasets/foersben/mvtec-ad`.
