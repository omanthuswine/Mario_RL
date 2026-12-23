# Bản 7-1 nộp, học trên game gốc

Gói nộp và app Windows dùng **seed học 1, 9.998.336 bước**. Nhóm khởi tạo từ E0 của 1-1, dùng PPO với ảnh đã tiền xử lý và chấm trên game gốc.

| Phạm vi | Lượt chạm cờ |
|---|---:|
| [Seed 2026 theo Mục 4](ket-qua-7-1.json) | 19/20 |
| Bốn seed 2026, 1, 7, 42 | 71/80 |
| [16 seed kiểm tra](../../ppo/diem-7-1.csv) | 279/320 |

Seed 2026 có một lượt trượt. Lượt thứ ba bắt đầu với 0 NOOP và kết thúc ở x = 2170 sau 201 bước. Trong [320 lượt](../../ppo/luot-7-1.csv), 25 trong 41 lượt trượt dừng ở vùng x từ 2100 đến 2299.

## Nhận diện tệp

Tệp trong ZIP là `cac-lan-chay/7-1-tv4-s1/checkpoints/step_009998336.pt`. Bản đối chứng 7-1 VC trùng tên tệp và số bước. Đối chiếu SHA-256 với `manifest.json` ở gốc ZIP trước khi dùng.

```text
8fa87dddc7750e2c9f486db4bceea31e9fcafef1377074408994ee1a198d7e18
```

Xem [cấu hình](config.yaml), [tiến trình PPO](progress.csv), [đánh giá nội bộ](evals.csv) và hướng dẫn tái tạo `tai-tao.md` ở gốc ZIP.
