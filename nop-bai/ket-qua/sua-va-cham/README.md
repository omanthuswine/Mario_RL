# Thí nghiệm TV2 về sửa va chạm trên 4-1 và 7-1

**Phạm vi sử dụng trong bài nộp.** Nhóm chọn 4-1 của TV2 (B3 trong báo cáo). Kết quả 7-1 bên dưới (7-1 VC trong báo cáo) chỉ dùng làm đối chứng. Gói hiện tại dùng [7-1 của TV4 tại 9.998.336 bước](../7-1/README.md), đạt 19/20 với seed 2026 và 279/320 lượt trên game gốc.

[Tóm tắt của script TV2](tom-tat.txt)

Chạy `python scripts/train_qua_dem.py` (cấu hình `configs/4-1-sua-va-cham.yaml` và `configs/7-1-sua-va-cham.yaml`) theo bản TV2 `f8c489d` trên RTX 5090. PPO học 4-1 từ E0 rồi dùng checkpoint 4-1 seed 2 để học 7-1 seed 1. Cả hai chặng dùng `env.fix_collision: true` khi train.

| Màn và môi trường chấm | 2026 | 1 | 7 | 42 | Chạm cờ |
|---|---:|---:|---:|---:|---:|
| [4-1 gốc](4-1-s2/eval-goc.json) | 20 | 20 | 20 | 20 | 80/80 (100%) |
| [4-1 sửa va chạm](4-1-s2/eval-da-sua.json) | 20 | 20 | 20 | 20 | 80/80 (100%) |
| [7-1 gốc](7-1-s1/eval-goc.json) | 14 | 15 | 17 | 16 | 62/80 (77,5%) |
| [7-1 sửa va chạm](7-1-s1/eval-da-sua.json) | 15 | 16 | 17 | 18 | 66/80 (82,5%) |

Mỗi seed gồm 20 lượt với tối đa 3.000 bước tác tử mỗi lượt. Cột ĐẠT trong tóm tắt dùng tỷ lệ chạm cờ trung bình từ 80% trên game đã sửa. Ở thí nghiệm TV2, màn 7-1 đạt trung bình nhưng seed 2026 chỉ có 15/20 trên bản sửa, nên `all_solved` trong JSON là `false`. Trên game gốc, bản 7-1 của TV2 chưa đạt tiêu chí thay checkpoint nộp của nhóm (71/80 và ít nhất 16/20 ở seed 2026). Điểm chạm cờ không chứng nhận các lượt sạch từng pixel.

## Đối chiếu checkpoint

Trong thí nghiệm TV2, các tệp được lưu trong thư mục `checkpoints` tương ứng của `runs/qua-dem/4-1-s2` và `runs/qua-dem/7-1-s1`. Bảng ghi SHA-256 của từng tệp.

| Tệp | SHA-256 |
|---|---|
| `step_004997120.pt` | `783638fdb4f20a100edec94d2911c8daa3ae6e9b871b67f7a774df6ff14f974c` |
| `step_009998336.pt` | `cfa900e2084f2b58d17068acf8340df5da05faa14509f1bf627238d2c4c42b0a` |

## Ba checkpoint đối chứng trên game đã sửa

Bảng 6 của báo cáo so sánh thêm ba checkpoint huấn luyện trên game gốc. Lệnh: `python scripts/eval_seeds.py --ckpt <checkpoint> --level <màn> --seeds 2026 1 7 42 --episodes 20 --torch-threads 2 --fixed-game --out eval-da-sua.json`. Trường `checkpoint_sha256` trong từng JSON xác định đúng tệp đã chấm.

| Checkpoint | Game gốc | Game đã sửa | Nơi thất bại chính trên game đã sửa |
|---|---:|---:|---|
| [E0, 1-1](e0-s1/eval-da-sua.json) | 79/80 | 79/80 | một lượt, x = 1796 |
| [B2, 4-1](4-1-b2/eval-da-sua.json) | 79/80 | 1/80 | cây ăn thịt, x = 1854 (79 lượt) |
| [7-1 nộp](7-1-nop/eval-da-sua.json) | 71/80 | 3/80 | cây ăn thịt, x ≈ 1755 (58/77 lượt) |
