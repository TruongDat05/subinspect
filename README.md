# SubInspect

Đồ án tái hiện pipeline few-shot của [SubspaceAD](https://arxiv.org/abs/2602.23013) trên MVTec AD gốc, kèm đánh giá mở rộng trên MPDD. Mỗi lần chạy dùng DINOv2 pretrained đóng băng và một PCA riêng cho từng dataset, category, k và seed. **Chưa chạy benchmark thực trên hai dataset.** Các kiểm thử bên dưới xác minh code với đầu vào tổng hợp.

Kế thừa từ [CLendering/SubspaceAD](https://github.com/CLendering/SubspaceAD/tree/ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7), commit `ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7`, theo [Apache-2.0](LICENSE). Nhóm bổ sung loader MPDD, kiểm tra dữ liệu, sửa tính nhất quán khi fit PCA, quản lý manifest, tiếp tục thí nghiệm, báo cáo nhiều seed và kiểm thử đối chiếu. Xem [nguồn và khác biệt](docs/provenance.md).

## Cài và kiểm tra ngoại tuyến

Chạy từ thư mục chứa `pyproject.toml`. Yêu cầu Python ≥3.11. Phiên bản trực tiếp đã thử trên Linux với Python 3.13.13 nằm trong [constraints-tested.txt](constraints-tested.txt). Đây là ràng buộc phiên bản trực tiếp, không khóa toàn bộ thư viện con hoặc driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-tested.txt -e '.[test]'
subinspect --help
python -m pytest -q
python -m pytest -q tests/test_runner.py tests/test_features.py
```

Hai file test cuối chạy thử CLI bằng ảnh và đặc trưng giả lập, đồng thời thử extractor và pipeline với DINOv2 rất nhỏ khởi tạo ngẫu nhiên tại chỗ. Không cần dataset hoặc kết nối Hub để chạy test. Nếu dùng tổ hợp Python và PyTorch khác, có thể cài bằng `python -m pip install -e '.[test]'` rồi kiểm thử lại.

## Chuẩn bị dữ liệu

| Dataset | Category | Train tốt | Đánh giá tốt | Đánh giá lỗi | Tổng đánh giá | Tổng ảnh |
|---|---:|---:|---:|---:|---:|---:|
| [MVTec AD gốc](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | 15 | 3.629 | 467 | 1.258 | 1.725 | 5.354 |
| [MPDD](https://github.com/stepanje/MPDD) | 6 | 888 | 176 | 282 | 458 | 1.346 |

Số liệu theo [bảng thống kê benchmark ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08382-supp.pdf), chưa đếm trên archive cục bộ. Cả hai có mask lỗi theo pixel. Dùng trang chính thức ở bảng để lấy dữ liệu theo điều khoản từng nguồn. Với MVTec, chọn AD gốc, tránh AD 2 và LOCO. Với MPDD, theo mục tải của tác giả. Chưa xác minh khả năng tải trực tiếp từng archive.

Giải nén riêng từng bộ. Đặt `--root` tại thư mục chứa các category. Ví dụ cấu trúc được loader chấp nhận với tên ảnh minh họa

```text
datasets/mvtec/bottle/
  train/good/000.png
  test/good/000.png
  test/broken_large/000.png
  ground_truth/broken_large/000_mask.png
datasets/mpdd/bracket_black/
  train/good/000.png
  test/good/000.png
  test/<defect>/000.png
  ground_truth/<defect>/000_mask.png
```

Tác giả MPDD gọi phần đánh giá là *validation*. Loader ánh xạ nguyên thư mục `validation/` hoặc `test/` sang split logic `test`, từ chối khi cả hai có ảnh. Không chia lại, không chọn ngưỡng theo nhãn đánh giá. Nếu archive khác cấu trúc, kiểm tra mapping tên category, defect và mask trước khi chuyển sang một bản riêng. Công cụ chỉ đọc dữ liệu.

Mỗi sample gồm ID tương đối, đường dẫn ảnh, category, split, nhãn 0/1 và đường dẫn mask nếu có. Chỉ tên thư mục con trực tiếp `good` biểu thị ảnh tốt. Mask của ảnh tốt là toàn 0. Ảnh lỗi cần mask đọc được, cùng kích thước và có foreground. Kiểm tra cả trùng nội dung RGB giữa train và test, ID, số lượng và SHA-256. Thêm `--category bottle` cho phép kiểm tra riêng một category, bỏ kiểm tra tổng toàn bộ.

```bash
subinspect check --config configs/mvtec.yaml --root datasets/mvtec
subinspect check --config configs/mpdd.yaml --root datasets/mpdd
```

## Chạy thực nghiệm

Lần chạy thật đầu tiên có thể tải [checkpoint Giant đã ghim revision](https://huggingface.co/facebook/dinov2-with-registers-giant/tree/8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb). Khi đã có cache đầy đủ, dùng `HF_HUB_OFFLINE=1` nếu cần. `device: auto` chọn CPU khi không có CUDA hoặc tổng VRAM không vượt dung lượng tham số float32 (khoảng 4,55 GB). GPU còn cần bộ nhớ cho attention, hidden states và PCA. Nếu thiếu VRAM, đặt `device: cpu` trong YAML hoặc dùng GPU lớn hơn. CPU có thể rất chậm. Mặc định batch 1. Tăng `batch_size` nếu đủ bộ nhớ. Với 4-shot có xoay, cần khoảng 1,76 GB tạm cho đặc trưng support, có thể đặt `TMPDIR` trên ổ đủ chỗ. Tính pixel AUROC chính xác cần thêm RAM để sắp xếp pixel trong một category.

```bash
# Một lần chạy và xuất tối đa vis_count hình
subinspect run --config configs/mvtec.yaml --root datasets/mvtec --category bottle --k 1 --seed 42
subinspect run --config configs/mpdd.yaml --root datasets/mpdd --category bracket_black --k 1 --seed 42

# Toàn bộ lưới, lần lượt 225 và 90 lần fit nếu chưa có kết quả
subinspect benchmark --config configs/mvtec.yaml --root datasets/mvtec
subinspect benchmark --config configs/mpdd.yaml --root datasets/mpdd

# Chỉ kiểm tra và tổng hợp lại, không tải model
subinspect aggregate --config configs/mvtec.yaml --root datasets/mvtec
subinspect aggregate --config configs/mpdd.yaml --root datasets/mpdd
```

## Phương pháp và báo cáo

- [Cấu hình MVTec](configs/mvtec.yaml) và [MPDD](configs/mpdd.yaml) theo script few-shot. Nhóm chọn seed 42, 43, 44, 45, 46. Với mỗi k ∈ {1, 2, 4}, xáo trộn ID train tốt đã sắp xếp, lấy k ảnh. Ảnh còn lại vẫn thuộc train. Giữ bản gốc, thêm 30 phép xoay đều ngẫu nhiên 0°–345° mỗi ảnh, trừ transistor. Xoay trước resize, nearest, nền đen, giữ khung.
- RGB 672 × 672, resize bicubic vuông, không crop, chuẩn hóa theo checkpoint. DINOv2-G với registers ở eval và inference mode, float32. Bỏ CLS và số register lấy từ model. Trung bình hidden states tại `-12,-13,-14,-15,-16,-17,-18`. Mỗi ảnh cho lưới 48 × 48 vector 1.536 chiều.
- PCA gom tất cả patch support, tính mean và covariance mẫu float64 trên cùng đặc trưng, lấy ít thành phần nhất đạt 99% phương sai. Không whitening, `drop_k=0`. Với các cột trực chuẩn của C, dùng `x_recon = μ + C Cᵀ (x − μ)` và `score(x) = ‖x − x_recon‖₂²`. Tính residual theo dtype đầu vào. Không sử dụng mask nền, CLAHE hay lọc phản xạ.
- Nội suy tuyến tính lưới điểm lên 672 × 672, Gaussian 3 × 3 với σ = 4, GT nearest cùng kích thước. Điểm ảnh toàn cục `mtop1p` là trung bình của `max(1, floor(0.01 × H × W))` điểm lớn nhất sau làm mờ, tức 4.515 pixel ở cấu hình chính.
- **Image AUROC** và **Image AP** dùng điểm toàn ảnh, AP theo `sklearn.average_precision_score`. **Pixel AUROC** gộp pixel trong category. **AU-PRO** trung bình đều độ bao phủ các vùng liên thông 8 hướng, 300 ngưỡng theo phân vị pixel âm, tích phân tới FPR 0,3 và chia 0,3. [Chi tiết biên](docs/provenance.md). Cả bốn dùng điểm thô. Min–max riêng từng ảnh chỉ phục vụ hình minh họa.
- Mỗi k và seed lấy trung bình đều giữa các category, sau đó tính mean ± **độ lệch chuẩn mẫu** qua 5 seed (`ddof=1`). CLI hiển thị %, độ lệch chuẩn tính bằng điểm phần trăm. Mỗi k thiếu bất kỳ cặp category/seed hợp lệ nào sẽ có `complete=false`, danh sách `missing`, không có thống kê 5 seed. Lệnh aggregate trả mã khác 0 nếu thiếu. Dữ liệu thiếu category hoặc sai tổng chính thức khiến kiểm tra toàn bộ dừng với lỗi.

## Đầu ra và chạy lại

```text
results/<dataset>/
  summary.json
  <category>/k<k>/seed<seed>/<sha256>/
    config.json     # cấu hình, protocol, môi trường, commit và hash mã nguồn
    manifest.json   # seed, ID support theo thứ tự, góc xoay, SHA-256 dữ liệu
    result.json     # 4 metric thang 0–1, rank PCA, số token, số ảnh test, ID hình
    status.json     # running, failed hoặc complete và checksum kết quả
    run.log
    panel-000.png   # RGB | GT | heatmap min–max | chồng ảnh
```

Đổi thư mục bằng `--output`. `vis_count` từ 0 đến 20, mặc định 3 ảnh test đầu theo ID. Chạy lại cùng lệnh để tiếp tục. Chương trình kiểm tra config, mã nguồn, môi trường, manifest, nội dung ảnh/mask và checksum kết quả trước khi bỏ qua run đã hoàn tất. Thay đổi config hoặc dữ liệu tạo đường dẫn khác. Lỗi khi chạy dừng benchmark và ghi traceback. Dùng aggregate để kiểm tra phần còn thiếu. `summary.json` phản ánh lần tổng hợp gần nhất, kèm khóa run và SHA-256 dataset. Chạy tuần tự trong cùng output.

Để tái chạy độc lập, dùng đường dẫn manifest do lần chạy trước tạo, giữ `config.json` cùng thư mục. Lệnh dưới đây giả định chỉ có một phiên bản run tương ứng.

```bash
subinspect replay --root datasets/mvtec --manifest results/mvtec/bottle/k1/seed42/*/manifest.json --output results/replay
```

Replay đối chiếu ID, thứ tự, góc và fingerprint với dữ liệu cùng kế hoạch sinh từ seed, sau đó dùng manifest đã lưu. Để so sánh chính xác, dùng commit và phiên bản thư viện trong config. Không bảo đảm trùng từng bit giữa thiết bị hoặc phiên bản khác nhau.

## Đọc code và trích dẫn

Bắt đầu ở [CLI](src/subinspect/cli.py) và [runner](src/subinspect/runner.py). Đi theo [data](src/subinspect/data), [DINOv2](src/subinspect/features/dinov2.py), [PCA và scoring](src/subinspect/core), [đánh giá](src/subinspect/evaluation), [visualization](src/subinspect/visualization.py) và [quản lý kết quả](src/subinspect/artifacts.py). [Tài liệu kiểm chứng](docs/provenance.md) phân biệt thay đổi hành vi với phần giữ nguyên upstream.

1. Camile Lendering, Erkut Akdag, Egor Bondarev. [SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling](https://arxiv.org/html/2602.23013v3). CVPR 2026, tr. 28557–28566.
2. Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger. [MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf). CVPR 2019.
3. Stepan Jezek, Martin Jonak, Radim Burget, Pavel Dvorak, Milos Skotak. [Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions](https://doi.org/10.1109/ICUMT54235.2021.9631567). ICUMT 2021, DOI 10.1109/ICUMT54235.2021.9631567.
