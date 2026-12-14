# Train lại 4-1 và 7-1 trên game đã sửa lỗi va chạm (chạy trên máy Trường)

## Vì sao phải train lại

Game gốc chỉ kiểm tra va chạm giữa Mario và quái ở khung hình chẵn. Hai bên chạm nhau đúng một khung hình lẻ thì game bỏ qua, nên Mario đi xuyên Bullet Bill hoặc cây ăn thịt mà không chết. Hai model 4-1 và 7-1 đang nộp phụ thuộc vào lỗi này (mỗi màn 80 lượt, seed 2026, 1, 7, 42):

| Màn | Game gốc | Game đã sửa |
|---|---|---|
| 1-1 | 79/80 | 79/80 |
| 4-1 | 79/80 | 1/80, chết ở cây ăn thịt x = 1854 |
| 7-1 | 71/80 | 3/80, phần lớn chết ở cây ăn thịt x ≈ 1755 |

1-1 không cần train lại.

Khóa `env.fix_collision: true` sửa hai byte trên bản sao tạm của game, chỉ khi huấn luyện. `mario_ppo.evaluate` và các lượt `[eval]` trong lúc train vẫn chạy game gốc theo đúng đề. Không phải tải hay sửa tệp game nào.

## Chuẩn bị

Dùng lại môi trường Python đã train B2. Từ gốc repo:

```bash
git fetch origin
git switch tv2/sua-va-cham
sha256sum runs/1-1/e0-s1/checkpoints/step_004997120.pt
python -m pytest -q tests/test_rom_fix.py
```

SHA-256 của E0 phải là `eb8706a7245e71fab4549ee0a2c544954111f984c42fc6cbe15fad3ce76522fa`, test phải qua hết (8 test).

## Bước 1: 4-1, khoảng 1 giờ

```bash
python -m mario_ppo.train --config configs/4-1-sua-va-cham.yaml init_from=runs/1-1/e0-s1/checkpoints/step_004997120.pt

RUN=runs/4-1/sua-va-cham-s2
CKPT=$RUN/checkpoints/step_004997120.pt
python -m mario_ppo.evaluate --ckpt $CKPT --level 4-1 --episodes 20 --seed 2026 --out $RUN/ket-qua-4-1.json --video $RUN/4-1.mp4
python scripts/eval_seeds.py --ckpt $CKPT --level 4-1 --seeds 2026 1 7 42 --out $RUN/eval-goc.json
python scripts/eval_seeds.py --ckpt $CKPT --level 4-1 --seeds 2026 1 7 42 --fixed-game --out $RUN/eval-da-sua.json
```

Trong lúc train, cột `flag` ở các dòng `step` là kết quả trên game đã sửa. Dòng `[eval]` là game gốc. Cần nhìn cột `flag`. Nếu cột `x` đứng quanh 1854 tới cuối thì model chưa học được cách né cây ăn thịt.

**Đạt** khi `mean_flag_rate` từ 0.8 trở lên trong `eval-da-sua.json`. Nếu chưa đạt, chạy lại đúng một lần với seed khác, thêm `seed=1 run_dir=runs/4-1/sua-va-cham-s1` vào cuối lệnh train. Vẫn chưa đạt thì dừng, gửi log cho Kiên, chưa chạy 7-1.

## Bước 2: 7-1, khoảng 2 giờ

Bắt đầu từ checkpoint 4-1 vừa đạt, vì nó đã học né cây ăn thịt. Nếu 4-1 đạt ở seed 1 thì sửa đường dẫn `init_from` cho khớp.

```bash
python -m mario_ppo.train --config configs/7-1-sua-va-cham.yaml init_from=runs/4-1/sua-va-cham-s2/checkpoints/step_004997120.pt

RUN=runs/7-1/sua-va-cham-s1
CKPT=$RUN/checkpoints/step_009998336.pt
python -m mario_ppo.evaluate --ckpt $CKPT --level 7-1 --episodes 20 --seed 2026 --out $RUN/ket-qua-7-1.json --video $RUN/7-1.mp4
python scripts/eval_seeds.py --ckpt $CKPT --level 7-1 --seeds 2026 1 7 42 --out $RUN/eval-goc.json
python scripts/eval_seeds.py --ckpt $CKPT --level 7-1 --seeds 2026 1 7 42 --fixed-game --out $RUN/eval-da-sua.json
```

Để mỗi lần train chạy một mạch. Nếu bị ngắt giữa chừng, đổi `run_dir` sang thư mục mới và chạy lại từ đầu, không dùng `resume`: `resume` không khôi phục thống kê chuẩn hóa phần thưởng.

## Gửi lại cho Kiên

Với mỗi lần chạy, kể cả lần chưa đạt:

- `config.yaml`, `progress.csv`, `evals.csv`
- `ket-qua-*.json`, `eval-goc.json`, `eval-da-sua.json`
- checkpoint cuối và video: gửi qua Drive hoặc Release, không commit vào repo

Chưa thay model trong `nhom-4.zip`. Model mới chỉ thay model cũ khi đạt trên game đã sửa và không kém model cũ trên game gốc: 4-1 từ 79/80, 7-1 từ 71/80, đồng thời seed 2026 từ 16/20. Nếu thay, báo cáo phải ghi rõ đã huấn luyện trên game sửa lỗi va chạm và chuỗi chuyển giao 1-1 → 4-1 → 7-1.
