# Gói nộp PPO của nhóm 4

[Gói ZIP](output/nhom-4.zip) · [Manifest đầu vào](manifest.json) · [Cách chấm và huấn luyện lại](tai-tao.md) · [Kết quả 16 seed của 7-1](ppo/diem-7-1.csv)

| Màn | Thư mục trong `cac-lan-chay/` | Checkpoint duy nhất của màn | Bước | Chạm cờ, seed 2026 |
|---|---|---|---:|---:|
| 1-1 | `e0-s1` | `step_004997120.pt` | 4.997.120 | 20/20 |
| 4-1 | `4-1-tv2-s2` | `step_004997120.pt` | 4.997.120 | 20/20 |
| 7-1 | `7-1-tv4-s1` | `step_009998336.pt` | **9.998.336** | **19/20** |

Nhóm chọn 4-1 cho phần thưởng bắt buộc giới hạn 10 triệu bước. 7-1 là màn cộng điểm ngoài danh sách, dùng ít hơn 10 triệu bước và đạt **279/320** trên 16 seed kiểm tra. Các mốc trung gian của 7-1 được ghi trong lịch huấn luyện. Giữ riêng thư mục 1-1 và 4-1 vì hai tệp cùng tên chứa trọng số khác nhau.

[App Windows x64 (ZIP riêng)](output/Mario-Truc-Tiep-3-Man-Windows-x64.zip) có sẵn môi trường chạy trên CPU. Giải nén vào thư mục mới, giữ `app/` và `runtime/` cạnh `Mario-Truc-Tiep.exe`. Trong `app/manifest.json`, mỗi màn trỏ tới trọng số khớp SHA-256 với gói nộp. Mỗi lần chọn màn chạy một lượt.

## Kiểm tra sau khi giải nén

Từ gốc gói, chạy lệnh đầu để đối chiếu SHA-256 với `manifest.json`. Sau khi [cài thư viện](tai-tao.md#cài-đặt-để-chấm), dùng lệnh thứ hai để chấm bằng script gốc và đối chiếu JSON từng màn. Chọn thư mục đầu ra mới để giữ kết quả gốc.

```bash
python nop-bai/ppo/kiem_tra.py
python nop-bai/ppo/kiem_tra.py --cham --out cham-lai
```

Bảng trên dùng game gốc, seed 2026, 20 lượt mỗi màn và tối đa 3.000 bước mỗi lượt trên CPU với PyTorch 2.10.0. Tệp JSON ghi từng lượt, còn video minh họa một lượt.

## Biên dịch báo cáo và slide

Báo cáo dùng lớp `article`, slide dùng Beamer với theme Madrid, cả hai biên dịch bằng XeLaTeX. Giữ `hinh/` cạnh [báo cáo `.tex`](../bao-cao/bao-cao.tex) hoặc [slide `.tex`](../trinh-chieu/trinh-chieu.tex). Chạy từ gốc repo hoặc gốc gói đã giải nén với Tectonic.

```bash
cd bao-cao
tectonic bao-cao.tex
cd ../trinh-chieu
tectonic trinh-chieu.tex
```

Có thể chạy XeLaTeX hai lần trong từng thư mục. Trên Overleaf, tải tệp `.tex` và thư mục `hinh/` tương ứng, đặt tệp `.tex` làm tệp chính rồi chọn XeLaTeX.

Báo cáo biên dịch từ gói giải nén nằm trong `bao-cao/`. PDF dùng để nộp nằm ở gốc gói.

## Chiếu video demo

Giải nén toàn bộ gói nộp rồi mở `trinh-chieu/xem-video.html` trong trình duyệt. Bấm nút phát ở màn cần chiếu và dùng nút toàn màn hình của video. Có thể mở sẵn trang này cạnh `trinh-chieu/trinh-chieu.pdf` và chuyển cửa sổ khi đến phần demo. Các tệp MP4 nằm trong `danh-gia/` của từng lần chạy dưới `cac-lan-chay/`.

## Tạo lại ZIP từ repo

Chạy từ gốc repo có Git và các commit trong [manifest](manifest.json). [Bản mẫu](manifest.example.json) dùng cùng bộ ba checkpoint. Thư mục `runs/` chứa dữ liệu cục bộ và nằm ngoài Git. Để đóng gói lại từ ZIP có sẵn, sao chép từng bộ `config.yaml`, `progress.csv`, `evals.csv` và `checkpoints/` từ `cac-lan-chay/<nhãn>/` về đúng `run_dir` trong manifest đầu vào. Đặt hai tệp trong `danh-gia/` vào `evaluation/` của lần chạy đó.

```bash
python nop-bai/dong_goi.py --manifest nop-bai/manifest.json --check-only
python nop-bai/dong_goi.py --manifest nop-bai/manifest.json --out nop-bai/output/nhom-4-kiem-tra.zip
```

Công cụ đối chiếu SHA-256, số bước, cấu hình nhúng, hai CSV, số lượt chạm cờ và chuỗi NOOP. `evals.csv` ghi 5 lượt đánh giá nội bộ mỗi mốc. `ket-qua.json` ghi 20 lượt chấm theo đề. Dùng tên ZIP mới khi tạo lại gói.

Trong repo, `nop-bai/manifest.json` chỉ tới đầu vào. Trong ZIP, `manifest.json` ở gốc ghi đường dẫn sau khi đóng gói và mã băm của từng tệp. `submission_commit` xác định mã nền. Các tệp tái tạo, tài liệu, hình và mã bổ sung lấy từ thư mục làm việc. [README của ZIP](ppo/README.md) dùng liên kết tương đối từ gốc gói đã giải nén.
