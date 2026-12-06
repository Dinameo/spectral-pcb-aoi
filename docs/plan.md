# Kế hoạch Kỹ thuật 5 Giai đoạn — `spectral-pcb-aoi`

Tài liệu này mô tả chi tiết lộ trình triển khai, kiến trúc phân rã module và tiêu chí nghiệm thu định lượng cho dự án **spectral-pcb-aoi** — hệ thống kiểm tra lỗi mạch in (PCB) & bề mặt hoa văn chu kỳ sử dụng **100% Thị giác máy tính cổ điển & Xử lý tín hiệu 2D (0% AI/ML/DL)**.

> **Ghi chú:** Đây là tài liệu kế hoạch gốc lập từ Pha 1; phân rã module ở mục 2 là dự kiến ban đầu. Cấu trúc module phát hành thực tế (ví dụ `alignment.py`, `pcb_reference_aoi.py`, `periodic_fft_aoi.py`) xem tại [`README.md`](../README.md#cau-truc-thu-muc).

---

## 1. Quy ước Nhánh Git & Checkpoint

- Không commit/push trực tiếp lên `main` khi chưa vượt qua QA Gate độc lập và chưa có xác nhận.
- Mỗi pha phát triển trên nhánh riêng, kết thúc bằng commit theo chuẩn Conventional Commits và gắn thẻ `checkpoint/spectral-pcb-aoi/<ten-moc>-<YYYYMMDD>`.
- Ràng buộc **0% AI/ML/DL** được kiểm tra tự động ở mọi pha qua `tests/test_smoke.py::test_zero_ai_dependencies_and_imports`.

---

## 2. Phân rã Module Dự kiến (`src/spectral_pcb_aoi/`)

```text
src/spectral_pcb_aoi/
├── __init__.py          # Phiên bản gói & metadata
├── cli.py               # CLI entrypoint: generate-synthetic, inspect, evaluate
├── synthetic.py         # (Pha 2) Bộ sinh ảnh PCB & hoa văn chu kỳ kèm mask ground-truth toán học
├── registration.py      # (Pha 3) Căn chỉnh ảnh ORB + RANSAC Homography + sub-pixel ECC
├── spectral.py          # (Pha 3) Biến đổi 2D FFT, tự động dò đỉnh chu kỳ, Notch Filter & IFFT
├── morphology.py        # (Pha 3) Lọc hình thái học Top-Hat / Black-Hat, ngưỡng hóa & lọc thành phần liên thông
├── pipeline.py          # (Pha 2–3) Điều phối luồng kiểm tra hoàn chỉnh (baseline & nâng cao)
├── datasets.py          # (Pha 4) Tải và xác thực SHA-256 cho subset dữ liệu PCB thật hợp lệ license
├── metrics.py           # (Pha 2 & 4) Tính IoU, Precision, Recall, F1, sai số căn chỉnh & thời gian chạy
└── visualization.py     # (Pha 5) Xuất ảnh trực quan hóa đa tầng vào docs/assets/*.png
```

---

## 3. Kế hoạch Chi tiết Từng Giai đoạn & Tiêu chí Nghiệm thu

### Pha 1 (`chore/init-repo`): Khởi tạo Khung Dự án & Zero-AI Guard
- **Phạm vi:**
  - Thiết lập cấu trúc `src/` layout, `pyproject.toml` (chỉ gồm `numpy`, `scipy`, `opencv-python-headless`, `matplotlib` và optional `pytest`), `.gitignore`, `README.md`, `docs/plan.md`.
  - Xây dựng khung CLI (`--version`, `--help`, khai báo subcommand dự kiến `generate-synthetic`, `inspect`, `evaluate`).
  - Viết `tests/test_smoke.py` gồm kiểm thử import, CLI và `test_zero_ai_dependencies_and_imports` (phân tích `pyproject.toml` bằng `tomllib` và duyệt AST toàn bộ `src/`).
- **Tiêu chí nghiệm thu:**
  - `pytest -q` đạt **100% PASS** trên môi trường sạch.
  - `git status` sạch trên nhánh `chore/init-repo`, có commit chuẩn và tag `checkpoint/spectral-pcb-aoi/phase1-scaffold-20261204`.

### Pha 2 (`feat/phase2-baseline`): Dữ liệu Tổng hợp & Pipeline Baseline
- **Phạm vi:**
  - Xây dựng `synthetic.py`: Sinh cặp ảnh (golden template + test image) cho cả PCB (đường mạch đồng, pad, via) và bề mặt lưới chu kỳ với biến dạng hình học đã biết (dịch chuyển, xoay nhỏ, thay đổi ánh sáng tuyến tính, nhiễu Gaussian) và các loại khuyết tật có **mask ground-truth pixel chính xác tuyệt đối** (`open`, `short`, `spur`, `mouse_bite`, `missing_hole`).
  - Xây dựng pipeline baseline (trừ ảnh chuẩn hóa + ngưỡng Otsu + lọc nhiễu cơ bản) và tích hợp vào CLI (`generate-synthetic`, `inspect`, `evaluate`).
- **Tiêu chí nghiệm thu:**
  - Bộ sinh dữ liệu tái lập được hoàn toàn theo `seed` (`deterministic`).
  - Baseline chạy end-to-end qua CLI, xuất báo cáo JSON định lượng (Precision, Recall, F1, IoU).
  - Unit test bao phủ sinh dữ liệu, metric và CLI; `pytest -q` PASS 100% kể cả Zero-AI guard.

### Pha 3 (`feat/phase3-core-algorithms`): Thuật toán Cốt lõi Vector hóa trên CPU
- **Phạm vi:**
  - `registration.py`: Triển khai `ORB + RANSAC` thô kết hợp tinh chỉnh `ECC` (Euclidean/Affine/Homography) đạt độ chính xác sub-pixel.
  - `spectral.py`: Triển khai cửa sổ hóa (Hann/Tukey), `2D FFT`, phát hiện đỉnh phổ chu kỳ tự động (loại trừ vùng DC), tạo mặt nạ `Butterworth/Gaussian Notch Reject` vector hóa bằng NumPy/SciPy và tái tạo `IFFT2`.
  - `morphology.py`: Triển khai `White Top-Hat`, `Black-Hat`, chuẩn hóa tương phản cục bộ, ngưỡng hóa thích nghi/hysteresis và lọc hình thái theo diện tích/tỷ lệ khung hình.
- **Tiêu chí nghiệm thu:**
  - Sai số căn chỉnh trên dữ liệu tổng hợp có biến dạng hình học đạt **< 0.5 pixel** (RMSE sub-pixel).
  - F1-score phát hiện khuyết tật trên dữ liệu tổng hợp có nhiễu + lệch góc + đổi sáng đạt **>= 0.90**, vượt trội rõ rệt so với baseline Pha 2.
  - Thời gian xử lý trung bình trên CPU cho ảnh 1024×1024 đạt **< 1.0 giây/ảnh**.
  - Kiểm thử đơn vị và kiểm thử hồi quy PASS 100%.

### Pha 4 (`feat/phase4-ablation-eval`): Dữ liệu Thật (SHA-256) & Nghiên cứu Ablation
- **Phạm vi:**
  - Tích hợp script tải subset dữ liệu PCB công khai hợp lệ license (ví dụ DeepPCB / Peking University PCB subset cho mục đích đánh giá học thuật), bắt buộc kiểm tra mã băm **SHA-256** và lưu trong `data/` (được `.gitignore` loại trừ).
  - Thực hiện nghiên cứu **Ablation Study** định lượng so sánh từng cấu phần:
    1. Baseline (chỉ trừ ảnh + Otsu)
    2. + `ORB + ECC` Registration
    3. + `2D FFT Notch` Spectral Filtering
    4. Full Pipeline (`ORB + ECC` + `2D FFT Notch` + `Top-Hat / Black-Hat`)
- **Tiêu chí nghiệm thu:**
  - Mọi tệp dữ liệu tải về đều vượt kiểm tra SHA-256 và ghi rõ nguồn/license.
  - Báo cáo định lượng đầy đủ (Precision, Recall, F1, IoU, False Positive Rate, thời gian CPU) cho thấy đóng góp thực chất của từng thành phần trong bảng Ablation.

### Pha 5 (`docs/phase5-release` → `main`): Trực quan hóa, QA Gate & Phát hành
- **Phạm vi:**
  - Sinh bộ ảnh minh họa kiểm chứng vào `docs/assets/*.png` (ảnh gốc vs. đã căn chỉnh, phổ 2D FFT & mặt nạ Notch, bản đồ Top-Hat/Black-Hat, overlay dự đoán vs. ground-truth, biểu đồ Ablation).
  - Cập nhật `README.md` nhúng bảng kết quả thực tế và hình ảnh kiểm chứng.
  - Kiểm định QA Gate độc lập (reproducibility, zero-AI guard, clean git history, license compliance) trước khi gộp vào `main` và phát hành GitHub Public.
- **Tiêu chí nghiệm thu:**
  - Toàn bộ ảnh trong `docs/assets/*.png` sắc nét, tái sinh được từ CLI, dung lượng gọn nhẹ.
  - Vượt QA Gate độc lập không còn lỗi blocker, sẵn sàng phát hành phiên bản `v1.0.0`.
