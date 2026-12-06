<div align="center">

# `spectral-pcb-aoi`

**Kiểm tra lỗi quang học tự động (AOI) cho mạch in PCB và bề mặt hoa văn chu kỳ bằng Thị giác máy tính Cổ điển & Xử lý Tín hiệu 2D thuần túy — 0% AI/ML/DL.**

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Pure Classical CV | 0% AI/ML](https://img.shields.io/badge/Pure_Classical_CV-0%25_AI%2FML-0F766E?style=flat-square)
![Pytest 19 passed](https://img.shields.io/badge/Pytest-19_passed-16A34A?style=flat-square&logo=pytest&logoColor=white)
![Datasets MIT / CC BY-NC-SA 4.0](https://img.shields.io/badge/Datasets-MIT_%2F_CC_BY--NC--SA_4.0-4B5563?style=flat-square)

[Demo Trực quan](#demo-truc-quan) · [Tổng quan](#tong-quan) · [Kiến trúc & Toán học](#kien-truc-va-toan-hoc) · [Cài đặt & Quickstart](#cai-dat-va-quickstart) · [Tham chiếu CLI](#tham-chieu-cli) · [Thực nghiệm & Ablation](#thuc-nghiem-va-ablation) · [Cấu trúc Thư mục](#cau-truc-thu-muc) · [Dữ liệu & Trích dẫn](#du-lieu-va-trich-dan)

</div>

---

<a id="demo-truc-quan"></a>
## Demo Trực quan

### 1. Phát hiện & Phân loại 6 lớp lỗi trên Mạch in Thật (`DeepPCB` — Cấu hình `A3`)
![Kết quả phát hiện và phân loại 6 lớp lỗi PCB trên ảnh thật DeepPCB](docs/assets/deeppcb_real_contact_sheet.png)
> Kết quả đối sánh trên tập mạch in thực tế **DeepPCB** (`24` cặp ảnh, `141` GT boxes): cấu hình **`A3`** đạt **`Box Recall = 1.0`** (`141/141` lỗi thật), **`Box F1 = 0.7194`**, **`Pixel Precision in GT = 0.8086`**, **`6-Class Accuracy = 0.617`** (thuần hình học–tô-pô) và **`Clean Image FPR = 0.0`** trên bo mạch sạch.

### 2. Lọc phổ 2D FFT Symmetric Gaussian Notch trên Bề mặt Tuần hoàn (Không cần Ảnh mẫu — Cấu hình `B2`)
![Minh họa quy trình lọc phổ 2D FFT Symmetric Gaussian Notch](docs/assets/fft_notch_spectrum_walkthrough.png)
> Quy trình khử nền tuần hoàn không cần ảnh tham chiếu (`B2`): đệm phản xạ + cửa sổ 2D Tukey → phát hiện tự động các đỉnh phổ tuần hoàn (bảo vệ đĩa DC) → áp mặt nạ `Symmetric Gaussian Notch Reject` → tái tạo ảnh dư bằng `2D IFFT` để cô lập dị vật.

---

<a id="tong-quan"></a>
## Tổng quan & Triết lý 0% AI/ML

Trong dây chuyền kiểm tra quang học công nghiệp (**Automated Optical Inspection — AOI**), các hệ thống học sâu thường gặp 3 rào cản thực tế: cần hàng nghìn mẫu lỗi hiếm để huấn luyện, phụ thuộc GPU và khó giải thích nguyên nhân báo lỗi giả khi đổi lô mạch hoặc điều kiện chiếu sáng.

`spectral-pcb-aoi` giải quyết bài toán bằng **100% Toán học – Hình học – Xử lý tín hiệu 2D cổ điển**:

- **Tất định & Không cần dữ liệu huấn luyện:** Vận hành trực tiếp từ ảnh mẫu chuẩn (*Golden Template*) cho PCB hoặc hoàn toàn không cần ảnh mẫu (*Reference-Free*) cho bề mặt hoa văn chu kỳ.
- **Thuần CPU, thư viện tối giản:** Chỉ phụ thuộc `numpy`, `scipy`, `opencv-python-headless`, `matplotlib` (và `pytest` khi kiểm thử).
- **Kiểm soát báo lỗi giả chặt chẽ:** Đạt `Clean Pixel FPR = 0.0` và `Clean Image FPR = 0.0` trên cả PCB tổng hợp lẫn ảnh thật `DeepPCB` biến dạng sạch.
- **Cơ chế bảo vệ `Zero-AI AST Guard` tự động:** Bài kiểm thử `tests/test_smoke.py::test_zero_ai_dependencies_and_imports` phân tích toàn bộ cây cú pháp AST trên cả `src/` và `scripts/` để đảm bảo **0%** sử dụng `torch`, `tensorflow`, `keras`, `onnx`, `scikit-learn`, `ultralytics`, `cv2.dnn`, `cv2.ml` hay bất kỳ thư viện AI/ML/DL nào.

---

<a id="kien-truc-va-toan-hoc"></a>
## Kiến trúc & Cơ sở Toán học

Hệ thống gồm **2 nhánh thuật toán độc lập** phủ trọn hai kịch bản AOI kinh điển:

```mermaid
flowchart TD
    subgraph B1["Nhánh 1: Reference-Based PCB AOI (A1 -> A3)"]
        I1["Ảnh Mẫu Template & Ảnh Kiểm tra Test"] --> R1["Căn chỉnh Sub-pixel: ORB + RANSAC -> Pyramid ECC"]
        R1 --> M1["Mặt nạ Valid ROI Border (co biên >= 5 px)"]
        M1 --> L1["Chuẩn hóa sáng cục bộ (Local Mean/Std & Morph Background)"]
        L1 --> D1["Sai khác có dấu + Hình thái học (Opening, Top-Hat, Black-Hat)"]
        D1 --> T1["Phân ngưỡng bền vững MAD & Gated Otsu"]
        T1 --> C1["Phân loại 6 lớp lỗi thuần Hình học-Tô-pô"]
    end

    subgraph B2["Nhánh 2: Reference-Free Periodic Texture AOI (B1 -> B2)"]
        I2["Ảnh Bề mặt Hoa văn Chu kỳ"] --> P2["Đệm phản xạ BORDER_REFLECT_101 + Cửa sổ 2D Tukey"]
        P2 --> F2["Biến đổi 2D FFT -> Phổ log dư trừ Median cục bộ"]
        F2 --> N2["Tự động dò đỉnh phổ (bảo vệ DC) -> Symmetric Gaussian Notch"]
        N2 --> IF2["Biến đổi ngược 2D IFFT -> Ảnh dư bất thường"]
        IF2 --> E2["Bản đồ năng lượng RMS + Ngưỡng MAD + Hình thái học"]
    end
```

### Tóm tắt Cơ sở Toán học

1. **Căn chỉnh hình học Sub-pixel (`alignment.py`):**
   - Khởi tạo phép biến đổi thô bằng `ORB + RANSAC`, sau đó tinh chỉnh đa tỷ lệ trên tháp Gaussian bằng `cv2.findTransformECC` (tối ưu hệ số tương quan nâng cao ECC). Sai số góc ảnh đạt `< 0.25 px` (`0.1879 px` trên Synthetic, `0.2177 px` trên DeepPCB), kết hợp co biên vùng hợp lệ `Valid ROI` $\ge 5\text{ px}$ để triệt tiêu nhiễu mép warp.
2. **Chuẩn hóa chiếu sáng & Hình thái học có dấu (`illumination.py`, `pcb_reference_aoi.py`):**
   - Áp dụng *Local Mean/Std Matching* và *Morphological Background Division*, rồi tự động nhận diện cực tính đồng tối/sáng thành hệ số cực tính $s _ {\text{pol}} \in \lbrace +1, -1 \rbrace$: bằng `+1` khi đồng sáng trên nền tối, bằng `-1` khi đồng tối trên nền sáng (như DeepPCB mạch đen/nền trắng).
   - Đặt $\Delta I = s _ {\text{pol}} \cdot (I _ {\text{norm}} - I _ {\text{ref}}) \cdot M _ {\text{valid}}$, trong đó $I _ {\text{norm}}$ là ảnh kiểm tra đã căn chỉnh và chuẩn hóa sáng, $I _ {\text{ref}}$ là ảnh mẫu, $M _ {\text{valid}}$ là mặt nạ `Valid ROI`. Tách riêng kênh thừa đồng $I _ {\text{excess}} = \max(0, \Delta I)$ và kênh thiếu đồng $I _ {\text{deficit}} = \max(0, -\Delta I)$, lọc nhiễu viền bằng `Opening`, `White Top-Hat`, `Black-Hat`, rồi phân ngưỡng kết hợp `MAD` và `Gated Otsu`.
3. **Phân loại 6 lớp lỗi PCB không dùng ML (`pcb_reference_aoi.py`):**
   - Phân biệt `open`, `short`, `mousebite`, `spur`, `spurious_copper`, `pinhole` dựa trên bất biến tô-pô $\Delta N _ {\text{cc}}$ (biến thiên số thành phần liên thông của mạch đồng mẫu khi cộng vùng lỗi kênh thừa hoặc trừ vùng lỗi kênh thiếu), tỷ lệ chồng lấp biên đồng và độ tròn hình học (*circularity*).
4. **Lọc phổ 2D FFT Symmetric Gaussian Notch (`periodic_fft_aoi.py`):**
   - Đệm phản xạ `BORDER_REFLECT_101` kết hợp cửa sổ `2D Tukey` (dải phẳng `1.0` phủ trọn ảnh gốc) giúp chống rò phổ biên mà không làm suy hao lỗi sát viền.
   - Quy ước tọa độ: phổ sau `fftshift` có kích thước bằng ảnh đã đệm $H' \times W'$; gốc $(0, 0)$ của hệ tọa độ tần số $(u, v)$ đặt tại tâm DC, ứng với chỉ số $(u _ 0, v _ 0) = (\lfloor H'/2 \rfloor, \lfloor W'/2 \rfloor)$ trên mảng phổ. Với mỗi cặp đỉnh phổ tuần hoàn đối xứng liên hợp $(u _ k, v _ k)$ và $(-u _ k, -v _ k)$ phát hiện tự động ngoài đĩa DC, áp mặt nạ triệt Gaussian với bán kính toàn cục $D _ 0$ (tham số `notch_radius`):

$$
H _ {\text{notch}}(u, v) = \prod _ {k} \left(1 - \exp\left(-\frac{(u - u _ k)^2 + (v - v _ k)^2}{2 D _ 0^2}\right)\right)\left(1 - \exp\left(-\frac{(u + u _ k)^2 + (v + v _ k)^2}{2 D _ 0^2}\right)\right)
$$

Phổ đã nhân mặt nạ được tái tạo về miền không gian bằng `2D IFFT` và cắt bỏ vùng đệm; ảnh dư thu được dùng để tính bản đồ năng lượng RMS cục bộ, rồi phân ngưỡng `MAD` kết hợp hình thái học để khoanh vùng dị vật.

---

<a id="cai-dat-va-quickstart"></a>
## Cài đặt & Quickstart 60 Giây

**Yêu cầu hệ thống:** `Python >= 3.11` (chạy hoàn toàn trên CPU).

```bash
# 1. Cài đặt gói ở chế độ phát triển kèm bộ kiểm thử pytest
pip install -e ".[dev]"

# 2. Sinh bộ dữ liệu tổng hợp (PCB 6 lớp lỗi + bề mặt tuần hoàn có Ground-Truth)
spectral-pcb-aoi generate-synthetic --output-dir outputs/synthetic --seed 42

# 3. Kiểm tra nhanh một cặp ảnh PCB theo nhánh Reference (cấu hình đầy đủ A3)
spectral-pcb-aoi inspect --mode reference --config A3 \
  --template outputs/synthetic/pcb/defected_template.png \
  --test outputs/synthetic/pcb/defected_test.png \
  --output-dir outputs/inspect_pcb --save-overlay

# 4. Kiểm tra nhanh một ảnh bề mặt tuần hoàn không cần ảnh mẫu (cấu hình B2)
spectral-pcb-aoi inspect --mode periodic --config B2 \
  --test outputs/synthetic/periodic/defected_periodic.png \
  --output-dir outputs/inspect_periodic --save-overlay
```

**Đầu ra nhận được trong `outputs/inspect_pcb/`:**
- `defect_mask.png` — Mặt nạ nhị phân vị trí lỗi.
- `overlay.png` — Ảnh phủ màu vùng lỗi kèm bounding box (khi bật `--save-overlay`).
- `report.json` — Báo cáo định lượng JSON gồm số inliers ORB, trạng thái hội tụ ECC, ngưỡng `MAD/Otsu`, danh sách lỗi kèm tọa độ và nhãn 6 lớp.

### Tái lập Toàn bộ Benchmark & Ảnh Kiểm chứng trên Dữ liệu Thật

```bash
# 1. Tải & xác thực 100% SHA-256 duy nhất (80/80 ảnh) cho DeepPCB + MVTec AD grid
python scripts/download_real_datasets.py

# 2. Chạy toàn bộ benchmark Ablation (Synthetic + DeepPCB + MVTec grid)
spectral-pcb-aoi evaluate --data-root data/real_datasets --output-dir docs/benchmarks

# 3. Tái sinh tất định cả 4 ảnh kiểm chứng vào docs/assets/
python scripts/generate_verification_assets.py
```

---

<a id="tham-chieu-cli"></a>
## Tham chiếu Lệnh CLI

Tất cả lệnh và cờ dưới đây được đối chiếu trực tiếp từ `spectral-pcb-aoi <command> --help` (`src/spectral_pcb_aoi/cli.py`):

| Lệnh | Mục đích | Các cờ chính & Giá trị mặc định |
| :--- | :--- | :--- |
| `spectral-pcb-aoi --version` | Hiển thị phiên bản gói (`0.1.0`) | `--version` |
| `spectral-pcb-aoi generate-synthetic` | Sinh ảnh PCB (6 lớp lỗi) & bề mặt tuần hoàn có GT tuyệt đối | `--output-dir outputs/synthetic`, `--seed 42`, `--size 512` |
| `spectral-pcb-aoi inspect` | Kiểm tra lỗi 1 ảnh đơn theo nhánh `reference` hoặc `periodic` | `--test <PATH>` *(bắt buộc)*, `--mode {reference,periodic}`, `--config {A1,A2,A3,B1,B2}`, `--template <PATH>`, `--output-dir outputs/inspect`, `--save-overlay` |
| `spectral-pcb-aoi evaluate` | Chạy bộ đánh giá Ablation xuất JSON & CSV | `--data-root data/real_datasets`, `--output-dir docs/benchmarks`, `--synthetic-only` |

---

<a id="thuc-nghiem-va-ablation"></a>
## Thực nghiệm Định lượng & Nghiên cứu Ablation

Toàn bộ số liệu trong 2 bảng dưới đây khớp chính xác **100.0%** với [`docs/benchmarks/eval_summary.json`](docs/benchmarks/eval_summary.json), [`docs/benchmarks/pcb_ablation.csv`](docs/benchmarks/pcb_ablation.csv) và [`docs/benchmarks/periodic_ablation.csv`](docs/benchmarks/periodic_ablation.csv). Phân tích chi tiết từng kịch bản và mã SHA-256 xem tại [`docs/evaluation.md`](docs/evaluation.md).

### 1. Nhánh Reference-Based PCB AOI (`A1` vs `A2` vs `A3`)

- **`A1`:** `ORB + RANSAC` + Otsu cơ bản.
- **`A2`:** `A1` + Multi-scale `Pyramid ECC` + `Valid ROI Border Mask`.
- **`A3` (Đề xuất):** `A2` + Chuẩn hóa chiếu sáng cục bộ + Hình thái học (`Opening`, `Top-Hat`, `Black-Hat`) + Ngưỡng `MAD/Gated Otsu` + Phân loại 6 lớp Hình học–Tô-pô.

| Tập dữ liệu | Cấu hình | Align RMSE (px) | Primary F1 | Precision | Recall | Pixel IoU / GT Prec | 6-Class Acc | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic PCB (6 lỗi + 6 sạch) | **A1** | `0.4696` | `0.9813` | `0.9715` | `0.9927` | `0.9653` | `0.0` | `0.285231` | `1.0` | `35.48` |
| Synthetic PCB (6 lỗi + 6 sạch) | **A2** | `0.1879` | `0.9983` | `0.9997` | `0.997` | `0.9967` | `0.0` | `0.324937` | `1.0` | `91.93` |
| Synthetic PCB (6 lỗi + 6 sạch) | **A3** | **`0.1879`** | **`0.9866`** | **`0.9953`** | **`0.9781`** | **`0.9736`** | **`1.0`** | **`0.0`** | **`0.0`** | `342.03` |
| Real DeepPCB (24 cặp, 141 boxes) | **A1** | `3.6927` | `0.1189` | `0.0634` | `0.9574` | `0.1387` | `0.0` | `0.014378` | `0.9167` | `53.1` |
| Real DeepPCB (24 cặp, 141 boxes) | **A2** | `0.2177` | `0.1201` | `0.064` | `0.9787` | `0.1725` | `0.0` | `0.145303` | `1.0` | `237.19` |
| Real DeepPCB (24 cặp, 141 boxes) | **A3** | **`0.2177`** | **`0.7194`** | **`0.5618`** | **`1.0`** | **`0.8086`** | **`0.617`** | **`0.0`** | **`0.0`** | `590.37` |

**Nhận xét kỹ thuật:**
- **Đóng góp của `Pyramid ECC` (`A2`/`A3` vs `A1`):** Hạ sai số căn chỉnh trên ảnh thật DeepPCB từ `3.6927 px` xuống **`0.2177 px`** (cải thiện ~17×, đạt chuẩn sub-pixel).
- **Đóng góp của Chuẩn hóa sáng + Hình thái học + `MAD/Gated Otsu` (`A3` vs `A2`):** Cắt giảm `Box FP` trên DeepPCB từ `2,019` xuống **`110`** (~18×), nâng `Box F1` từ `0.1201` lên **`0.7194`** với **`Box Recall = 1.0`** (`141/141` lỗi thật) và triệt tiêu hoàn toàn báo giả trên bo sạch (`Clean Image FPR: 1.0 -> 0.0`).

![Biểu đồ căn chỉnh và nghiên cứu Ablation nhánh PCB A1-A3](docs/assets/pcb_alignment_and_ablation.png)

### 2. Nhánh Reference-Free Periodic Texture AOI (`B1` vs `B2`)

- **`B1`:** Baseline lọc thông cao không gian (*Spatial High-Pass*).
- **`B2` (Đề xuất):** `Reflect-Pad + 2D Tukey` + `2D FFT Auto-Peak` + `Symmetric Gaussian Notch` + `2D IFFT` + `RMS + MAD`.

| Tập dữ liệu | Cấu hình | Pixel IoU | Pixel Dice/F1 | Pixel Precision | Pixel Recall | Clean Pixel FPR | Clean Image FPR | Runtime (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic Periodic (6 lỗi + 6 sạch) | **B1** | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `12.03` |
| Synthetic Periodic (6 lỗi + 6 sạch) | **B2** | **`0.5772`** | **`0.7318`** | **`0.5934`** | **`0.9548`** | **`0.0`** | **`0.0`** | `129.81` |
| Real MVTec `grid` (20 lỗi + 12 sạch) | **B1** | `0.004` | `0.0077` | `0.2046` | `0.0041` | `0.000021` | `0.1667` | `39.03` |
| Real MVTec `grid` (20 lỗi + 12 sạch) | **B2** | **`0.0222`** | **`0.0359`** | `0.1043` | **`0.0226`** | `0.000477` | `0.25` | `636.61` |

**Nhận xét kỹ thuật & Giới hạn thực tế (minh bạch khoa học):**
- Trên bề mặt có chu kỳ ổn định (Synthetic Periodic), `B2` đạt **`F1 = 0.7318`** (`Recall = 0.9548`, `Clean FPR = 0.0`), trong khi `B1` không phát hiện được lỗi (`F1 = 0.0`).
- Trên **MVTec AD `grid`** (`1024×1024`), `B2` nâng `Pixel IoU` lên **5.5×** (`0.0222` vs `0.004`) và `Dice/F1` lên **4.7×** (`0.0359` vs `0.0077`) so với `B1`, bắt tốt các dị vật có tương phản cục bộ rõ (`metal_contamination`, `thread`). Tuy nhiên, do lưới kim loại thật có biến dạng cong nhẹ không dừng (*non-stationary spacing*), các lỗi uốn dây nhỏ (`bent`) và keo trong suốt (`glue`) khó tách triệt để bằng 2D FFT toàn cục tĩnh — đây là giới hạn vật lý kinh điển của phương pháp phổ toàn cục thuần cổ điển.

![Kết quả kiểm chứng trên ảnh thực tế MVTec AD grid](docs/assets/mvtec_grid_real_contact_sheet.png)

---

<a id="cau-truc-thu-muc"></a>
## Cấu trúc Thư mục & Kiểm thử

```text
spectral-pcb-aoi/
├── pyproject.toml                       # Cấu hình gói thuần cổ điển & CLI entrypoint
├── .gitignore                           # Loại trừ data/, outputs/, cache; giữ docs/assets/*.png
├── README.md                            # Tài liệu tổng quan dự án
├── docs/
│   ├── plan.md                          # Kế hoạch kỹ thuật 5 giai đoạn
│   ├── evaluation.md                    # Báo cáo đánh giá định lượng & phân tích Ablation
│   ├── assets/
│   │   ├── deeppcb_real_contact_sheet.png
│   │   ├── fft_notch_spectrum_walkthrough.png
│   │   ├── mvtec_grid_real_contact_sheet.png
│   │   └── pcb_alignment_and_ablation.png
│   └── benchmarks/
│       ├── eval_summary.json
│       ├── pcb_ablation.csv
│       └── periodic_ablation.csv
├── scripts/
│   ├── download_real_datasets.py        # Tải & xác thực 80/80 SHA-256 duy nhất (DeepPCB + MVTec grid)
│   └── generate_verification_assets.py  # Tái tạo tất định 4 ảnh kiểm chứng docs/assets/*.png
├── src/
│   └── spectral_pcb_aoi/
│       ├── __init__.py                  # Phiên bản gói (__version__ = "0.1.0")
│       ├── cli.py                       # CLI: generate-synthetic, inspect, evaluate
│       ├── synthetic.py                 # Bộ sinh PCB (6 lớp) & bề mặt chu kỳ có GT tuyệt đối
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

### Chạy Bộ Kiểm thử (`pytest`)

```bash
pytest -v
```

Bộ kiểm thử gồm **19 test cases** xác thực: Zero-AI AST guard (`src/`, `scripts/`, `pyproject.toml`), độ chính xác căn chỉnh sub-pixel ECC, phân loại 6 lớp lỗi PCB, lọc phổ 2D FFT Notch, tải dữ liệu SHA-256 và tính nhất quán của báo cáo benchmark.

---

<a id="du-lieu-va-trich-dan"></a>
## Bản quyền Dữ liệu & Trích dẫn Học thuật

- **Mã nguồn dự án:** Chưa khai báo tệp `LICENSE` riêng tại thư mục gốc repository (vui lòng liên hệ maintainer trước khi sử dụng thương mại).
- **DeepPCB (`MIT License`):**
  Tang, S., He, F., Huang, X., & Yang, J. (2019). *Online PCB Defect Detector on a New PCB Defect Dataset*. arXiv:1902.06197 (`https://github.com/tangsanli5201/DeepPCB`).
- **MVTec AD — `grid` subset (`CC BY-NC-SA 4.0`):**
  Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. IEEE/CVF CVPR 2019 (`https://huggingface.co/datasets/foersben/mvtec-ad`).
