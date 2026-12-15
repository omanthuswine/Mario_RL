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

## Chạy qua đêm bằng một lệnh

Chạy thử cả chuỗi trước (khoảng 3 phút, kết quả 0% là bình thường). Cuối cùng phải hiện `XONG` và không có `Traceback`:

```bash
python scripts/train_qua_dem.py --thu
```

Rồi chạy thật và để máy tự làm, nhớ tắt chế độ tự ngủ:

```bash
nohup python scripts/train_qua_dem.py > train-dem.log 2>&1 &
```

Đóng terminal được. Xem tiến độ bằng `tail -f train-dem.log`.

Script tự làm lần lượt:

1. Train 4-1 từ E0 (5 triệu bước, khoảng 1 giờ) rồi chấm trên game gốc và game đã sửa.
2. Nếu 4-1 chưa đạt 80% trên game đã sửa thì train lại một lần với seed 1 rồi chấm.
3. Train 7-1 từ bản 4-1 tốt hơn (10 triệu bước, khoảng 2 giờ) rồi chấm.

Tổng khoảng 3,5 đến 4,5 giờ. Sáng ra xem `runs/qua-dem/tom-tat.txt`.

Nếu máy bị ngắt giữa chừng, chạy lại đúng lệnh trên: lần train đã xong được giữ, lần dở được train lại từ đầu. Không dùng `resume`, vì `resume` không khôi phục thống kê chuẩn hóa phần thưởng.

Trong log, cột `flag` ở các dòng `step` là kết quả trên game đã sửa, dòng `[eval]` là game gốc.

## Gửi lại cho Kiên

`runs/qua-dem/tom-tat.txt`, và với mỗi thư mục trong `runs/qua-dem/`, kể cả lần chưa đạt:

- `config.yaml`, `progress.csv`, `evals.csv`
- `ket-qua-*.json`, `eval-goc.json`, `eval-da-sua.json`
- checkpoint cuối và video: gửi qua Drive hoặc Release, không commit vào repo

Chưa thay model trong `nhom-4.zip`. Model mới chỉ thay model cũ khi đạt trên game đã sửa và không kém model cũ trên game gốc: 4-1 từ 79/80, 7-1 từ 71/80, đồng thời seed 2026 từ 16/20. Nếu thay, báo cáo phải ghi rõ đã huấn luyện trên game sửa lỗi va chạm và chuỗi chuyển giao 1-1 → 4-1 → 7-1.
