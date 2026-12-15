# Đóng gói bài nộp

[Tải gói nộp nhóm 4 đã chốt](output/nhom-4.zip). Trong gói, `tai-tao.md` hướng dẫn chạy lại E0, huấn luyện B2, nối các chặng 7-1 và đánh giá checkpoint theo Mục 4.

## Tạo gói từ dữ liệu huấn luyện

Sao `manifest.example.json` thành `manifest.json`, điền số nhóm và đường dẫn các tệp. Đường dẫn tương đối được tính từ gốc repo.

```bash
python nop-bai/dong_goi.py --manifest nop-bai/manifest.json --check-only
python nop-bai/dong_goi.py --manifest nop-bai/manifest.json --out nop-bai/output/nhom-4-kiem-tra.zip
```

`--check-only` kiểm tra đầu vào. `--out` đặt tên cho gói mới. Tên mặc định là `nop-bai/output/nhom-<số>.zip`. Cần Git và các commit của những lần chạy được ghi trong manifest.

Đầu vào gồm:

- `runs`: checkpoint 1-1 và màn thưởng được chọn. Mỗi mục có cấu hình, hai CSV, checkpoint, commit mã, JSON và video đánh giá.
- `support_runs`: các lần chạy đối chứng hoặc checkpoint cha khi học chuyển giao. Không yêu cầu JSON/video đánh giá cuối cho các mục này.
- `report`, `slides`, `reproduction`: báo cáo PDF, trình chiếu và hướng dẫn tái tạo.

Công cụ đối chiếu cấu hình nhúng trong checkpoint với `config.yaml`, tìm bước checkpoint trong `progress.csv` và `evals.csv`, kiểm tra kết quả 20 lượt seed 2026 cùng chuỗi NOOP. ZIP lưu mã nguồn, cấu hình, công cụ và kiểm thử theo từng commit, cùng SHA-256 của từng tệp. Các tệp nộp như PDF, slide và dữ liệu chạy lấy từ manifest. `submission_commit` mặc định là HEAD.

Trước khi nộp, giải nén sang thư mục mới, cài thư viện và chạy lại đánh giá trên từng checkpoint. Mở video, slide và kiểm tra báo cáo không quá 8 trang.
