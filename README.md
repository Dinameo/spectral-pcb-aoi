# spectral-pcb-aoi

Kiểm tra lỗi quang học tự động (Automated Optical Inspection — AOI) cho mạch in (PCB) và bề mặt có hoa văn chu kỳ bằng **Thị giác máy tính cổ điển & Xử lý tín hiệu 2D thuần túy**.

> **Cam kết 0% AI / ML / DL (Pure Classical CV & Signal Processing):**
> Dự án tuyệt đối **không** sử dụng bất kỳ mô hình học sâu, mạng nơ-ron hay thư viện Machine Learning nào (`torch`, `tensorflow`, `keras`, `onnx`, `scikit-learn`, `ultralytics`, `cv2.dnn`, `cv2.ml`, v.v.). Toàn bộ pipeline dựa trên hình học chiếu, biến đổi Fourier 2D, đại số tuyến tính và hình thái học toán học (Mathematical Morphology), được bảo vệ tự động xuyên suốt cả `src/` và `scripts/` bằng `tests/test_smoke.py::test_zero_ai_dependencies_and_imports`.

---

## Kiến trúc 2 Nhánh Thuần Cổ điển

1. **Nhánh 1 — Reference-Based PCB AOI (`A1`, `A2`, `A3`):**
   - **Căn chỉnh sub-pixel (`ORB + RANSAC` → Multi-scale Gaussian Pyramid `cv2.findTransformECC`):** Đạt sai số góc ảnh `< 0.25 px` dưới biến dạng hình học lẻ pixel và chênh sáng, kết hợp `Valid ROI Border Mask` co biên $\ge 5\text{ px}$.
   - **Chuẩn hóa sáng cục bộ (`Local Mean/Std Matching` & `Morphological Background Division`)** cùng cơ chế tự động nhận diện cực tính đồng tối/sáng (tương thích cả mạch sáng trên nền tối lẫn DeepPCB mạch đen trên nền trắng).
   - **Sai khác có dấu + Hình thái học (`Opening`, `White Top-Hat`, `Black-Hat`) + Phân ngưỡng bền vững (`MAD` & `Gated Otsu`):** Giữ `Clean Image FPR = 0.0` trên bo mạch không lỗi.
   - **Phân loại Hình học–Tô-pô 6 lớp lỗi PCB (`open`, `short`, `mousebite`, `spur`, `spurious_copper`, `pinhole`)** hoàn toàn không dùng ML dựa trên $\Delta N_{\text{cc}}$, tỷ lệ chồng lấp biên và độ tròn.
2. **Nhánh 2 — Reference-Free Periodic Texture AOI (`B1`, `B2`):**
   - **Đệm phản xạ (`BORDER_REFLECT_101`) + Cửa sổ `2D Tukey`** bảo toàn 100% vùng ảnh gốc ở dải phẳng `1.0` đồng thời chống rò phổ biên.
   - **`2D FFT` + Tự động dò đỉnh phổ tuần hoàn** trên phổ log dư trừ median cục bộ (bảo vệ đĩa DC) → **Mặt nạ `Symmetric Gaussian Notch Reject`** → **`2D IFFT`** → **Bản đồ năng lượng cục bộ RMS + Ngưỡng `MAD` + Hình thái học**.

---

## Kết quả Kiểm chứng & Hình ảnh Minh họa

Toàn bộ số liệu dưới đây khớp chính xác 100% với [`docs/benchmarks/eval_summary.json`](docs/benchmarks/eval_summary.json), [`docs/benchmarks/pcb_ablation.csv`](docs/benchmarks/pcb_ablation.csv) và [`docs/benchmarks/periodic_ablation.csv`](docs/benchmarks/periodic_ablation.csv). Xem báo cáo phân tích đầy đủ tại [`docs/evaluation.md`](docs/evaluation.md).

### 1. Nhánh Reference-Based PCB AOI (`A1` vs `A2` vs `A3`)

| Tập dữ liệu | Cấu hình | Align RMSE (px) | Primary F1 | Precision | Recall | Pixel IoU / GT Prec | 6-Class Acc | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic PCB (6 lỗi + 6 sạch) | **A1** | `0.4696` | `0.9813` | `0.9715` | `0.9927` | `0.9653` | `0.0` | `0.285231` | `1.0` | `35.48` |
| Synthetic PCB (6 lỗi + 6 sạch) | **A2** | `0.1879` | `0.9983` | `0.9997` | `0.997` | `0.9967` | `0.0` | `0.324937` | `1.0` | `91.93` |
| Synthetic PCB (6 lỗi + 6 sạch) | **A3** | **`0.1879`** | **`0.9866`** | **`0.9953`** | **`0.9781`** | **`0.9736`** | **`1.0`** | **`0.0`** | **`0.0`** | `342.03` |
| Real DeepPCB (24 cặp, 141 boxes) | **A1** | `3.6927` | `0.1189` | `0.0634` | `0.9574` | `0.1387` | `0.0` | `0.014378` | `0.9167` | `53.1` |
| Real DeepPCB (24 cặp, 141 boxes) | **A2** | `0.2177` | `0.1201` | `0.064` | `0.9787` | `0.1725` | `0.0` | `0.145303` | `1.0` | `237.19` |
| Real DeepPCB (24 cặp, 141 boxes) | **A3** | **`0.2177`** | **`0.7194`** | **`0.5618`** | **`1.0`** | **`0.8086`** | **`0.617`** | **`0.0`** | **`0.0`** | `590.37` |

![PCB Alignment and Ablation](docs/assets/pcb_alignment_and_ablation.png)

![Real DeepPCB Contact Sheet](docs/assets/deeppcb_real_contact_sheet.png)

### 2. Nhánh Reference-Free Periodic Texture AOI (`B1` vs `B2`)

| Tập dữ liệu | Cấu hình | Pixel IoU | Pixel Dice/F1 | Pixel Precision | Pixel Recall | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic Periodic (6 lỗi + 6 sạch) | **B1** | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `12.03` |
| Synthetic Periodic (6 lỗi + 6 sạch) | **B2** | **`0.5772`** | **`0.7318`** | **`0.5934`** | **`0.9548`** | **`0.0`** | **`0.0`** | `129.81` |
| Real MVTec `grid` (20 lỗi + 12 sạch) | **B1** | `0.004` | `0.0077` | `0.2046` | `0.0041` | `0.000021` | `0.1667` | `39.03` |
| Real MVTec `grid` (20 lỗi + 12 sạch) | **B2** | **`0.0222`** | **`0.0359`** | `0.1043` | **`0.0226`** | `0.000477` | `0.25` | `636.61` |

![2D FFT Symmetric Gaussian Notch Walkthrough](docs/assets/fft_notch_spectrum_walkthrough.png)

![Real MVTec AD grid Contact Sheet](docs/assets/mvtec_grid_real_contact_sheet.png)

---

## Cấu trúc Thư mục

```text
spectral-pcb-aoi/
├── pyproject.toml                       # Cấu hình gói thuần cổ điển & CLI entrypoint
├── .gitignore                           # Loại trừ data/, outputs/, cache; giữ docs/assets/*.png
├── README.md                            # Tổng quan dự án, bảng Ablation & ảnh kiểm chứng
├── docs/
│   ├── plan.md                          # Kế hoạch kỹ thuật 5 giai đoạn
│   ├── evaluation.md                    # Báo cáo đánh giá định lượng & phân tích Ablation
│   ├── assets/                          # 4 ảnh PNG kiểm chứng (tracked trong Git)
│   └── benchmarks/                      # eval_summary.json, pcb_ablation.csv, periodic_ablation.csv
├── scripts/
│   ├── download_real_datasets.py        # Tải & xác thực 100% SHA-256 duy nhất cho DeepPCB + MVTec grid
│   └── generate_verification_assets.py  # Tái tạo tất định 4 ảnh kiểm chứng docs/assets/*.png
├── src/
│   └── spectral_pcb_aoi/
│       ├── __init__.py                  # Phiên bản gói (__version__ = "0.1.0")
│       ├── cli.py                       # CLI: generate-synthetic, inspect, evaluate
│       ├── synthetic.py                 # Bộ sinh dữ liệu PCB (6 lớp) & vân tuần hoàn có GT tuyệt đối
│       ├── baseline.py                  # Baseline Pha 2 (A1 translation+Otsu, B1 spatial high-pass)
│       ├── alignment.py                 # Căn chỉnh sub-pixel ORB + RANSAC + Pyramid ECC + Valid ROI
│       ├── illumination.py              # Local Mean/Std Matching & Morphological Background Division
│       ├── pcb_reference_aoi.py         # Pipeline A1–A3 + Morphology Top/Black-Hat + Topology 6 lớp
│       ├── periodic_fft_aoi.py          # Pipeline B1–B2 (Reflect-Pad Tukey + 2D FFT Symmetric Notch)
│       ├── dataset.py                   # Loader & kiểm chứng SHA-256 cho DeepPCB và MVTec grid
│       ├── metrics.py                   # IoU, Dice/F1, Precision, Recall, FPR, Alignment Corner RMSE
│       └── eval.py                      # Suite benchmark Ablation tự động xuất JSON & CSV
└── tests/
    ├── test_smoke.py                    # Smoke CLI & Zero-AI AST guard (quét cả src/ và scripts/)
    ├── test_phase2_baseline.py          # Kiểm thử generator, metrics và baseline Pha 2
    ├── test_phase3_core.py              # Kiểm thử Pyramid ECC, A1–A3, B1–B2 và phân loại 6 lớp
    └── test_phase4_eval.py              # Kiểm thử dataset loader, box matching và benchmark artifacts
```

---

## Cài đặt, Tái lập Thực nghiệm & Kiểm thử

Yêu cầu **Python >= 3.11**.

```bash
# 1. Cài đặt gói ở chế độ phát triển
pip install -e ".[dev]"

# 2. Sinh dữ liệu tổng hợp & kiểm tra một cặp ảnh qua CLI
spectral-pcb-aoi generate-synthetic --output-dir outputs/synthetic --seed 42
spectral-pcb-aoi inspect --mode reference --config A3 \
  --template outputs/synthetic/pcb/defected_template.png \
  --test outputs/synthetic/pcb/defected_test.png \
  --output-dir outputs/inspect_pcb --save-overlay

# 3. Tải & xác thực SHA-256 tập dữ liệu thực tế (DeepPCB + MVTec grid)
python scripts/download_real_datasets.py

# 4. Chạy lại toàn bộ benchmark định lượng & tái sinh 4 ảnh kiểm chứng
spectral-pcb-aoi evaluate --data-root data/real_datasets --output-dir docs/benchmarks
python scripts/generate_verification_assets.py

# 5. Chạy toàn bộ bộ kiểm thử (bao gồm Zero-AI guard)
pytest -v
```

---

## Bản quyền & Trích dẫn Dữ liệu Thực tế

- **DeepPCB (MIT License):** Tang, S., He, F., Huang, X., & Yang, J. (2019). *Online PCB Defect Detector on a New PCB Defect Dataset*. arXiv:1902.06197 (`https://github.com/tangsanli5201/DeepPCB`).
- **MVTec AD — `grid` subset (CC BY-NC-SA 4.0):** Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR 2019 (`https://huggingface.co/datasets/foersben/mvtec-ad`).
