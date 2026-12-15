# PPO 7-1 trên game gốc

Checkpoint `step_011927552.pt` đạt **314/320 lượt chạm cờ (98,125%)**. Có 12/16 seed đạt 20/20, bao gồm seed 2026. Mục tiêu 320/320 còn thiếu 6 lượt.

| Seed | Số lượt chạm cờ |
|---|---:|
| 2026, 7, 11, 23, 57, 101, 509, 887, 3089, 4219, 6571, 9109 | 20/20 mỗi seed |
| 42, 314 | 19/20 mỗi seed |
| 1, 1601 | 18/20 mỗi seed |

Nhóm huấn luyện tiếp bằng PPO trên RTX 5090, dùng ảnh đã tiền xử lý làm đầu vào. Các điều chỉnh phần thưởng và tần suất tập theo NOOP chỉ áp dụng khi train. Checkpoint ở bước 11.927.552 vượt mốc 10 triệu bước và được lưu riêng cho thử nghiệm. Cả 16 seed đã được dùng để chọn checkpoint.

Khi chấm, script gốc lấy mẫu hành động theo chính sách trên CPU và sinh NOOP theo seed. Mỗi lượt giới hạn 3.000 bước. Kết quả khi chạy riêng `mario_ppo.evaluate` cho từng seed khớp với kết quả của `scripts/eval_seeds.py`. Tiêu chí duy nhất là chạm cờ (`flag_get`).

## Chấm lại

Tải [step_011927552.pt](https://github.com/omanthuswine/Mario_RL/releases/download/tv4-ppo-7-1-314/step_011927552.pt) từ GitHub Release. Đặt tệp tại thư mục gốc của repo và kiểm tra SHA-256 trước khi nạp.

```text
8b3374adab14fe1d1ac9f7251c4d62fb23892b5a408a1f62b93befaa83bedb55
```

```bash
python scripts/eval_seeds.py --ckpt step_011927552.pt --level 7-1 --episodes 20 --seeds 2026 1 7 11 23 42 57 101 314 509 887 1601 3089 4219 6571 9109 --max-steps 3000 --torch-threads 1
python -m mario_ppo.evaluate --ckpt step_011927552.pt --level 7-1 --episodes 20 --seed 2026 --max-steps 3000
```
