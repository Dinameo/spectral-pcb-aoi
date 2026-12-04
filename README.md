# spectral-pcb-aoi

Kiểm tra lỗi quang học tự động (Automated Optical Inspection — AOI) cho mạch in (PCB) và bề mặt có hoa văn chu kỳ bằng **Thị giác máy tính cổ điển & Xử lý tín hiệu 2D thuần túy**.

> **Cam kết 0% AI / ML / DL (Pure Classical CV & Signal Processing):**
> Dự án tuyệt đối **không** sử dụng bất kỳ mô hình học sâu, mạng nơ-ron hay thư viện Machine Learning nào (`torch`, `tensorflow`, `keras`, `onnx`, `scikit-learn`, `ultralytics`, `cv2.dnn`, v.v.). Toàn bộ pipeline dựa trên hình học chiếu, biến đổi Fourier 2D, đại số tuyến tính và hình thái học toán học (Mathematical Morphology), được bảo vệ xuyên suốt bằng bài kiểm thử tự động `test_zero_ai_dependencies_and_imports`.

---

## Mục tiêu bài toán

Phát hiện và định vị chính xác các khuyết tật trên bảng mạch in (PCB) — như đứt mạch (*open*), chập mạch (*short*), thiếu đồng (*mouse bite*), dư đồng (*spur*), lỗ khoan lệch/thiếu (*missing hole*) — cũng như lỗi trên các bề mặt có cấu trúc lặp chu kỳ, đáp ứng:

- **Tính giải thích tuyệt đối (Explainable by Design):** Mọi bước đều có mô hình toán học tường minh và tham số vật lý kiểm soát được.
- **Chạy hoàn toàn trên CPU:** Không yêu cầu GPU, không cần tập dữ liệu huấn luyện lớn.
- **Kiểm chứng định lượng:** Đánh giá trên cả bộ dữ liệu tổng hợp có ground-truth tuyệt đối (Pha 2) và subset dữ liệu PCB thật có giấy phép hợp lệ kèm kiểm tra SHA-256 (Pha 4).

---

## Kiến trúc toán học cốt lõi dự kiến

1. **Căn chỉnh ảnh dưới mức điểm ảnh (Sub-pixel Registration — `ORB + ECC`):**
   - Khởi tạo thô bằng đặc trưng `ORB` kết hợp ước lượng đồng phẳng bền vững `RANSAC Homography`.
   - Tinh chỉnh sub-pixel bằng thuật toán `Enhanced Correlation Coefficient (ECC)` cực đại hóa tương quan chuẩn hóa giữa ảnh mẫu (golden reference) và ảnh kiểm tra.
2. **Lọc phổ 2D (`2D FFT Notch + IFFT`):**
   - Chuyển ảnh sang miền tần số không gian 2D (`FFT2`), xác định và triệt tiêu các đỉnh phổ tuần hoàn (periodic texture peaks) bằng bộ lọc chắn băng (`Notch Reject Filter`) trơn (Butterworth/Gaussian), sau đó biến đổi ngược (`IFFT2`) để làm nổi bật các dị thường phi chu kỳ.
3. **Phân tích Hình thái học Toán học (`Morphological Top-Hat / Black-Hat`):**
   - Tách khuyết tật sáng (dư đồng/chập mạch) qua `White Top-Hat` và khuyết tật tối (đứt mạch/khuyết lỗ) qua `Black-Hat`, kết hợp ngưỡng hóa thích nghi và phân tích thành phần liên thông (Connected Component Analysis) để lọc nhiễu và phân loại hình học.

---

## Lộ trình 5 giai đoạn

| Giai đoạn | Nhánh Git | Mục tiêu chính |
| :--- | :--- | :--- |
| **Pha 1** | `chore/init-repo` | Khởi tạo khung dự án, cấu hình `pyproject.toml`, tài liệu kế hoạch và bài kiểm thử bảo vệ 0% AI. |
| **Pha 2** | `feat/phase2-baseline` | Bộ sinh dữ liệu PCB/hoa văn chu kỳ tổng hợp có ground-truth toán học tuyệt đối + pipeline baseline + CLI. |
| **Pha 3** | `feat/phase3-core-algorithms` | Triển khai đầy đủ các module cốt lõi (`ORB + ECC`, `2D FFT Notch`, `Top-Hat / Black-Hat`) tối ưu vector hóa trên CPU. |
| **Pha 4** | `feat/phase4-ablation-eval` | Tải subset dữ liệu thật hợp lệ license (xác thực SHA-256), đánh giá định lượng (Precision/Recall/F1/IoU) và bảng Ablation. |
| **Pha 5** | `docs/phase5-release` → `main` | Sinh bộ ảnh kiểm chứng `docs/assets/*.png`, hoàn thiện tài liệu, vượt QA Gate độc lập và phát hành GitHub. |

Chi tiết kỹ thuật từng giai đoạn xem tại [docs/plan.md](docs/plan.md).

---

## Cấu trúc thư mục

```text
spectral-pcb-aoi/
├── pyproject.toml              # Cấu hình gói, dependencies thuần cổ điển và CLI entrypoint
├── .gitignore                  # Loại trừ dữ liệu nặng/cache, giữ ngoại lệ docs/assets/*.png
├── README.md                   # Tổng quan dự án, kiến trúc và hướng dẫn sử dụng
├── docs/
│   └── plan.md                 # Kế hoạch kỹ thuật chi tiết 5 giai đoạn & tiêu chí nghiệm thu
├── src/
│   └── spectral_pcb_aoi/
│       ├── __init__.py         # Khai báo phiên bản gói (__version__)
│       └── cli.py              # Giao diện dòng lệnh (spectral-pcb-aoi)
└── tests/
    └── test_smoke.py           # Kiểm thử smoke CLI và Zero-AI guard test (AST + pyproject.toml)
```

---

## Cài đặt & Kiểm thử

Yêu cầu **Python >= 3.11**.

```bash
# Cài đặt ở chế độ phát triển kèm công cụ kiểm thử
pip install -e ".[dev]"

# Kiểm tra CLI
spectral-pcb-aoi --version
spectral-pcb-aoi --help

# Chạy toàn bộ bộ kiểm thử
pytest -q
```
