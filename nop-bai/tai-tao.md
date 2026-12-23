# Tái tạo ba checkpoint PPO của nhóm 4

## Bộ trọng số dùng để chấm

| Màn | Lần chạy | Bước | Seed 2026 | SHA-256 |
|---|---|---:|---:|---|
| 1-1 | `e0-s1` | 4.997.120 | 20/20 | `eb8706a7245e71fab4549ee0a2c544954111f984c42fc6cbe15fad3ce76522fa` |
| 4-1 | `4-1-tv2-s2` | 4.997.120 | 20/20 | `783638fdb4f20a100edec94d2911c8daa3ae6e9b871b67f7a774df6ff14f974c` |
| 7-1 | `7-1-tv4-s1` | 9.998.336 | 19/20 | `8fa87dddc7750e2c9f486db4bceea31e9fcafef1377074408994ee1a198d7e18` |

Hai màn đầu trùng tên tệp nhưng khác trọng số. Giữ nguyên thư mục riêng cho từng màn. Trong repo, `nop-bai/manifest.json` khai báo đường dẫn đầu vào. Trong ZIP, `manifest.json` ở gốc liệt kê đường dẫn thực tế và SHA-256. Các đường dẫn `resume`, `init_from` và `checkpoint` trong cấu hình cùng JSON gốc phản ánh vị trí lúc huấn luyện và chấm. Không cần các thư mục cũ để chấm lại.

## Cài đặt để chấm

Giải nén toàn bộ ZIP. Từ thư mục có `manifest.json`, dùng Python 3.12 trong môi trường ảo mới. Có thể kiểm tra mã băm trước khi cài thư viện.

```bash
python nop-bai/ppo/kiem_tra.py
python -m venv .venv
```

Trên Windows PowerShell chạy `.\.venv\Scripts\Activate.ps1`. Trên Linux chạy `source .venv/bin/activate` và chuẩn bị trình biên dịch C++ để dựng nes-py. Chỉ trên Windows x64, cài wheel của nhóm trước.

```powershell
python -m pip install tools/wheels/nes_py-8.2.1-py3-none-win_amd64.whl
```

Cài tiếp trên cả hai hệ điều hành. Bộ kiểm thử đóng gói cần Git.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 gymnasium==1.4.0 opencv-python-headless==4.11.0.86 imageio==2.38.2 imageio-ffmpeg==0.8.2 -e .
python -m pytest -q
python nop-bai/ppo/kiem_tra.py --cham --out cham-lai
```

Lệnh cuối đặt hai luồng CPU cho OpenMP và MKL. Nó chạy ba lần `mario_ppo.evaluate` từ gốc ZIP và đối chiếu mọi trường JSON sau khi chuẩn hóa đường dẫn checkpoint. Mỗi lần chạy cần tên thư mục đầu ra mới. Có thể chấm từng màn riêng như sau.

```bash
python -m mario_ppo.evaluate --ckpt cac-lan-chay/e0-s1/checkpoints/step_004997120.pt --level 1-1 --episodes 20 --seed 2026 --max-steps 3000 --out ket-qua-1-1.json --video 1-1.mp4
python -m mario_ppo.evaluate --ckpt cac-lan-chay/4-1-tv2-s2/checkpoints/step_004997120.pt --level 4-1 --episodes 20 --seed 2026 --max-steps 3000 --out ket-qua-4-1.json --video 4-1.mp4
python -m mario_ppo.evaluate --ckpt cac-lan-chay/7-1-tv4-s1/checkpoints/step_009998336.pt --level 7-1 --episodes 20 --seed 2026 --max-steps 3000 --out ket-qua-7-1.json --video 7-1.mp4
```

Kết quả tính theo `flag_get` trên game gốc. Mỗi lượt bắt đầu với 0–30 NOOP theo seed. Mạng nhận bốn ảnh xám 84 × 84. Mỗi hành động lấy mẫu từ chính sách và lặp tối đa bốn khung NES. Ngưỡng vượt màn là 16/20. Các tệp MP4 minh họa một lượt mỗi màn theo cách chọn của script.

Gói dùng Windows, Python 3.12 và PyTorch 2.10.0+cpu với hai luồng. Kết quả của 7-1 khớp lần chấm gốc ở cả 20 lượt. Lượt thứ ba dừng ở x = 2170 sau 201 bước. Khi đổi phiên bản thư viện, chuỗi hành động lấy mẫu có thể thay đổi.

## Đánh giá bổ sung cho 7-1

```bash
python scripts/eval_seeds.py --ckpt cac-lan-chay/7-1-tv4-s1/checkpoints/step_009998336.pt --level 7-1 --episodes 20 --seeds 2026 1 7 11 23 42 57 101 314 509 887 1601 3089 4219 6571 9109 --max-steps 3000 --torch-threads 1 --out danh-gia-16-seed.json
```

Tổng cộng 279/320 lượt chạm cờ (87,1875%). Có 14/16 seed đạt ít nhất 16/20. Seed 509 và 1601 cùng đạt 15/20. Xem `nop-bai/ppo/diem-7-1.csv` và `nop-bai/ppo/luot-7-1.csv` để đối chiếu điểm, số NOOP, số bước và vị trí từng lượt. Bài chấm Mục 4 dùng riêng seed 2026.

## Huấn luyện lại

Dùng môi trường GPU riêng có PyTorch hỗ trợ CUDA, cùng các thư viện trên. E0 dùng PyTorch 2.6.0+cu124 trên RTX 4050. 4-1 và 7-1 dùng PyTorch 2.10.0+cu128 trên RTX 5090. Mã gốc tương ứng với các commit `cbaf1e4` cho E0, `f8c489d` cho 4-1 và `83ab4f7` cho 7-1. Mã trong `mario_ppo/` ở gốc dùng chung cho lệnh tái tạo, hỗ trợ cả hai chế độ học. Tệp `evaluate.py` giữ nguyên.

Trong ZIP, các lệnh sau chạy từ gốc. Từ repo, thay đường dẫn E0 bằng `runs/1-1/e0-s1/checkpoints/step_004997120.pt`. Thêm `--check-only` để kiểm tra lịch và cấu hình trước khi huấn luyện. Bỏ tùy chọn đó để chạy thật. Chọn thư mục mới cho mỗi lần chạy.

```bash
python nop-bai/ppo/tai_luyen.py --level 1-1 --out hoc-1-1
python nop-bai/ppo/tai_luyen.py --level 4-1 --e0 cac-lan-chay/e0-s1/checkpoints/step_004997120.pt --out hoc-4-1
python nop-bai/ppo/tai_luyen.py --level 7-1 --e0 cac-lan-chay/e0-s1/checkpoints/step_004997120.pt --out hoc-7-1
```

* **1-1** học từ đầu với seed 1, cấu hình `configs/1-1-e0.yaml`. Bản gốc nối tiếp một số lần, lần cuối từ bước 4.001.792. Lệnh trên bắt đầu từ trọng số ngẫu nhiên và giữ lịch 4.997.120 bước. Khi muốn dùng E0 mới tự học cho hai màn sau, chỉ định `--e0 hoc-1-1/e0/checkpoints/step_004997120.pt`.
* **4-1** khởi tạo từ E0, seed 2 và học 4.997.120 bước với `configs/4-1-sua-va-cham.yaml`. Nhóm bật sửa va chạm trong phần huấn luyện. Khi chấm, script luôn chạy game gốc. Màn thưởng này nằm trong hạn mức 10 triệu bước ở Mục 3.3.
* **7-1** dùng PPO trên game gốc với seed 1, khởi tạo từ E0. Checkpoint nộp là bản **9.998.336 bước**, dưới 10 triệu. Bản đối chứng 7-1 VC có cùng tên tệp nhưng học từ 4-1 và có mã SHA-256 khác. Chỉ dùng bản có mã băm trong bảng đầu tài liệu.

### Bốn chặng học 7-1

Trình chạy dùng `configs/7-1-bonus.yaml`, sau đó nạp lại cấu hình của chặng trước cùng trọng số, bộ đếm và trạng thái Adam. Các mốc là số bước tích lũy riêng của 7-1. Chặng đầu giữ lịch giảm tốc độ học đến 4.997.120 bước. Ba chặng sau đặt lịch đến mốc kết thúc của từng chặng.

| Chặng | Mốc tích lũy | Hệ số chiết khấu | Tốc độ học cấu hình | Hệ số entropy đầu lịch |
|---|---:|---:|---:|---:|
| 1 | 999.424 | 0,90 | 0,00025 | 0,01 |
| 2 | 4.997.120 | 0,90 | 0,00025 | 0,01 |
| 3 | 6.995.968 | 0,90 | 0,000105 | 0,00225 |
| 4 | 9.998.336 | 0,95 | 0,00025 | 0,0055 |

PPO dùng GAE với λ = 0,95, ngưỡng cắt 0,2 và 4 vòng cập nhật trên 8 lô nhỏ. 16 môi trường × 256 bước × 2.441 đợt cho đúng 9.998.336 bước tác tử. Cấu hình đặt thưởng cờ 5 và cắt lượt sau 150 bước không tiến khi học. Khi chấm, script gốc bỏ các điều chỉnh này. Tệp kết quả tái huấn luyện nằm tại `hoc-7-1/base-9998336/checkpoints/step_009998336.pt`. Huấn luyện lại có thể cho trọng số khác do tính ngẫu nhiên.

### Đọc số liệu

* `progress.csv` chứa đủ 2.441 đợt cập nhật của 7-1 từ bước 4.096 đến 9.998.336. `evals.csv` ghi 5 lượt kiểm tra nội bộ mỗi mốc. Ở mốc cuối, 3/5 lượt nội bộ chạm cờ. Kết quả dùng tính điểm là 19/20 lượt trong `danh-gia/ket-qua.json` theo giao thức Mục 4.
* Gói ZIP chứa một checkpoint cho mỗi màn. Thí nghiệm so sánh γ trong báo cáo (Mục 4) gồm E0 (γ = 0,9) và E1 (γ = 0,99), mỗi cấu hình chạy seed huấn luyện 1 và 2, ngân sách 1.998.848 bước với lịch tốc độ học và entropy của lần chạy 4.997.120 bước. Từ gốc repo:

```bash
python -m mario_ppo.train --config configs/1-1-e0.yaml seed=1 algo.total_steps=1998848 run_dir=hoc-gamma/e0-s1
python -m mario_ppo.train --config configs/1-1-e0.yaml seed=2 algo.total_steps=1998848 run_dir=hoc-gamma/e0-s2
python -m mario_ppo.train --config configs/1-1-tv4-e1.yaml seed=1 run_dir=hoc-gamma/e1-s1
python -m mario_ppo.train --config configs/1-1-tv4-e1.yaml seed=2 run_dir=hoc-gamma/e1-s2
```

  Cấu hình thực chạy, log và JSON đánh giá bốn seed nằm ở `nop-bai/ket-qua/1-1-e0/`, `1-1-e0-s2/`, `1-1-e1/` và `1-1-e1-s2/`. Với E0 seed 1, báo cáo dùng checkpoint 2.002.944 bước của lần chạy 4.997.120 bước.
