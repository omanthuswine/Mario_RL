# Đóng gói bài nộp

Sao `manifest.example.json` thành `manifest.json`, điền số nhóm và đường dẫn các tệp. Đường dẫn tương đối được tính từ gốc repo.

```bash
python nop-bai/dong_goi.py --manifest nop-bai/manifest.json --check-only
python nop-bai/dong_goi.py --manifest nop-bai/manifest.json
```

`--check-only` kiểm tra đầu vào. Bỏ tùy chọn này để tạo `nop-bai/output/nhom-<số>.zip`; dùng `--out` nếu cần đặt tên khác. Cần Git và các commit của những lần chạy được ghi trong manifest.

Đầu vào gồm:

- `runs`: checkpoint 1-1 và màn thưởng được chọn. Mỗi mục có cấu hình, hai CSV, checkpoint, commit mã, JSON và video đánh giá.
- `support_runs`: các lần chạy đối chứng hoặc checkpoint cha khi học chuyển giao. Không yêu cầu JSON/video đánh giá cuối cho các mục này.
- `report`, `slides`, `reproduction`: báo cáo PDF, trình chiếu và hướng dẫn tái tạo.

Công cụ đối chiếu cấu hình nhúng trong checkpoint với `config.yaml`, tìm bước checkpoint trong `progress.csv` và `evals.csv`, kiểm tra kết quả 20 lượt seed 2026 cùng chuỗi NOOP. Tệp zip giữ mã theo từng commit, mã nộp cuối ở `submission_commit` (mặc định HEAD), dữ liệu lần chạy và SHA-256 của từng tệp.

Trước khi nộp, giải nén sang thư mục mới, cài thư viện và chạy lại đánh giá trên từng checkpoint. Mở video, slide và kiểm tra báo cáo không quá 8 trang.
