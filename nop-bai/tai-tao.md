# Tái tạo kết quả


Mở `tai-tao.md` trong [gói nộp nhóm 4](output/nhom-4.zip) để dùng đúng mã nguồn đã chốt, các cấu hình theo từng chặng và hướng dẫn cài phiên bản thư viện tương ứng.

## E0 trên màn 1-1

Cấu hình E0 bắt đầu từ trọng số ngẫu nhiên ở seed 1 và chạy đến 4.997.120 bước. Dùng môi trường PyTorch `2.6.0+cu124` khi tái hiện lần chạy GPU.

```bash
python -m mario_ppo.train --config configs/1-1-e0.yaml resume=null init_from=null run_dir=runs/1-1/e0-tai-tao
```

Checkpoint E0 của bản nộp có trong ZIP và tại [Release E0](https://github.com/omanthuswine/Mario_RL/releases/tag/E0). Để chạy các lệnh chuyển giao bên dưới từ repo, đặt tệp tại `runs/1-1/e0-s1/checkpoints/step_004997120.pt`.

## E2 trên màn 1-1

E1 và E2 dùng Python 3.12, PyTorch 2.6.0+cu124 và NumPy 1.26.4. Trên Windows, cài wheel NES của nhóm trước các thư viện còn lại.

```powershell
py -3.12 -m venv .venv
# Nếu chưa có sẵn tệp .whl trong tools/wheels/: .venv\Scripts\python.exe tools/build_nes_py_windows.py
.venv\Scripts\python.exe -m pip install tools/wheels/nes_py-8.2.1-py3-none-win_amd64.whl
.venv\Scripts\python.exe -m pip install -r configs/requirements-e2.txt
.venv\Scripts\python.exe -m pytest -q
```

Huấn luyện từ đầu với seed 1, ngân sách 1.998.848 bước:

```powershell
.venv\Scripts\python.exe -m mario_ppo.train --config configs/1-1-tv4-e2.yaml
```

Lần chạy ghi cấu hình, log, checkpoint và video vào `runs/1-1/tv4-e2-s1/`. Hệ số entropy giữ ở 0.01; lịch lr dùng `schedule_steps=4997120` để khớp E0 trong đoạn so sánh.

Đánh giá checkpoint cuối:

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.venv\Scripts\python.exe -m mario_ppo.evaluate --ckpt runs/1-1/tv4-e2-s1/checkpoints/step_001998848.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
```

Kết quả đã đo: 19/20 lượt chạm cờ. JSON gốc nằm trong `nop-bai/ket-qua/1-1-e2/`.

## E1 trên màn 1-1

E1 đổi gamma từ 0.9 thành 0.99, giữ lịch lr và entropy của E0 trên đoạn 1.998.848 bước:

```powershell
.venv\Scripts\python.exe -m mario_ppo.train --config configs/1-1-tv4-e1.yaml
.venv\Scripts\python.exe -m mario_ppo.evaluate --ckpt runs/1-1/tv4-e1-s1/checkpoints/step_001998848.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-e1.json --video e1.mp4
```

Checkpoint cuối E1 đạt 19/20 lượt với seed 2026. Đánh giá nhiều seed cho một checkpoint dùng script của TV3:

```powershell
.venv\Scripts\python.exe scripts/eval_seeds.py --ckpt runs/1-1/tv4-e1-s1/checkpoints/step_001998848.pt --level 1-1 --seeds 1 7 42 --episodes 20 --out eval-seeds-e1.json
```

E1 cuối đạt 16/20, 17/20, 20/20 ở các seed 1, 7, 42; E2 cuối đạt 19/20, 18/20, 20/20. JSON đầy đủ được giữ trong thư mục kết quả tương ứng. Đây là các seed đánh giá, cả hai thí nghiệm mới có một seed huấn luyện.

Mỗi thư mục chạy giữ cấu hình đã dùng. Khi chạy lại để đối chiếu, đặt `run_dir` khác để giữ nguyên log và checkpoint ban đầu.

## B3 nộp màn thưởng 4-1

B3 là checkpoint 4-1 được nộp, thay cho B2. B3 dùng cấu hình của B2, khởi tạo từ E0, seed 2, ngân sách 4.997.120 bước, và huấn luyện trên trò chơi đã sửa lỗi bỏ sót va chạm (`env.fix_collision: true`, xem `mario_ppo/rom_fix.py`). Tùy chọn này chỉ có hiệu lực khi `eval_mode=False`; đánh giá luôn chạy trò chơi gốc. Mã huấn luyện ở commit `fd68e34` (giống `f8c489d` của nhánh TV2, chỉ khác chuỗi mô tả trong `ppo.py`), chạy trên RTX 5090. Đặt checkpoint E0 theo hướng dẫn trên rồi chạy từ gốc repo:

```bash
python -m mario_ppo.train --config configs/4-1-sua-va-cham.yaml init_from=runs/1-1/e0-s1/checkpoints/step_004997120.pt run_dir=runs/qua-dem/4-1-s2 seed=2 algo.total_steps=4997120
```

Lệnh trên là bước 4-1 của `scripts/train_qua_dem.py`. Checkpoint nộp là `runs/qua-dem/4-1-s2/checkpoints/step_004997120.pt`, SHA-256 `783638fdb4f20a100edec94d2911c8daa3ae6e9b871b67f7a774df6ff14f974c`, tải tại [Release tv4-sua-va-cham-v1](https://github.com/omanthuswine/Mario_RL/releases/tag/tv4-sua-va-cham-v1). Đánh giá theo Mục 4:

```bash
python -m mario_ppo.evaluate --ckpt runs/qua-dem/4-1-s2/checkpoints/step_004997120.pt --level 4-1 --episodes 20 --seed 2026 --out ket-qua-4-1.json --video 4-1.mp4
```

Kết quả báo cáo là 20/20 ở seed 2026 và 80/80 trên bốn seed 2026, 1, 7, 42, cả trên trò chơi gốc lẫn trò chơi đã sửa (`scripts/eval_seeds.py --fixed-game`). Cấu hình thực chạy và JSON đánh giá nằm ở `nop-bai/ket-qua/sua-va-cham/4-1-s2/`.

## B2 trên màn 4-1 (không nộp, đã thay bằng B3)

B2 huấn luyện bằng mã ở commit `ae563d4` với Python 3.12.3, PyTorch 2.10.0+cu128 và NumPy 1.26.4 trên RTX 5090. Môi trường dùng `gymnasium==1.4.0`, `mo-gymnasium==1.3.2` và `nes-py==8.2.1`. Đặt checkpoint E0 theo hướng dẫn trên rồi chạy từ gốc repo.

```bash
python -m mario_ppo.train --config configs/4-1-tv4-b2.yaml init_from=runs/1-1/e0-s1/checkpoints/step_004997120.pt
```

Checkpoint nộp là `runs/4-1/tv4-b2-s2/checkpoints/step_002998272.pt`, SHA-256 `b874eda6f675ea6abe7af3745d29a084d90457088623c8ccfe6c3f6c75e128aa`. Gói bàn giao B2 có thể giải nén vào `runs/4-1/tv4-b2-s2/` để dùng với `manifest.example.json`. Đánh giá theo Mục 4:

```bash
python -m mario_ppo.evaluate --ckpt runs/4-1/tv4-b2-s2/checkpoints/step_002998272.pt --level 4-1 --episodes 20 --seed 2026 --out ket-qua-4-1.json --video 4-1.mp4
```

Số liệu báo cáo là 19/20 ở seed 2026 và 20/20 ở từng seed 1, 7, 42. Cấu hình thực chạy, hai CSV và JSON đánh giá nằm ở `nop-bai/ket-qua/4-1-b2/`.

## 7-1 nộp phần cộng điểm

7-1 huấn luyện bằng mã ở commit `83ab4f7`, cùng phiên bản Python, PyTorch và giả lập như B2. Chặng đầu dùng checkpoint E0. Ba chặng sau dùng `resume` để nạp checkpoint cùng màn, giữ trạng thái Adam và bộ đếm bước. Chạy từ gốc repo.

```bash
python -m mario_ppo.train --config configs/7-1-bonus.yaml init_from=runs/1-1/e0-s1/checkpoints/step_004997120.pt run_dir=runs/7-1/tv4-7-1-e0-s1 device=cuda algo.total_steps=999424
python -m mario_ppo.train --config runs/7-1/tv4-7-1-e0-s1/config.yaml resume=runs/7-1/tv4-7-1-e0-s1/checkpoints/step_000999424.pt run_dir=runs/7-1/tv4-7-1-5m-s1 algo.total_steps=4997120
python -m mario_ppo.train --config runs/7-1/tv4-7-1-5m-s1/config.yaml resume=runs/7-1/tv4-7-1-5m-s1/checkpoints/step_004997120.pt run_dir=runs/7-1/tv4-7-1-7m-s1 algo.total_steps=6995968 algo.schedule_steps=6995968 algo.lr=0.000105 algo.ent_coef=0.00225 algo.ent_coef_end=0.0005
python -m mario_ppo.train --config runs/7-1/tv4-7-1-7m-s1/config.yaml resume=runs/7-1/tv4-7-1-7m-s1/checkpoints/step_006995968.pt run_dir=runs/7-1/tv4-7-1-10m-s1 algo.total_steps=9998336 algo.schedule_steps=9998336 algo.gamma=0.95 algo.lr=0.00025 algo.ent_coef=0.0055 algo.ent_coef_end=0.0005
```

Để nối đường cong như trong báo cáo, trước mỗi lệnh `resume`, chép `progress.csv` và `evals.csv` từ thư mục của đoạn trước sang `run_dir` mới để chương trình ghi thêm vào cuối. `manifest.example.json` ghi checkpoint nộp và ba checkpoint trung gian cần khi tái tạo từ từng mốc. Có thể giải nén các gói 7-1 lần lượt vào các thư mục `tv4-7-1-e0-s1`, `tv4-7-1-5m-s1`, `tv4-7-1-7m-s1` và `tv4-7-1-10m-s1` trong `runs/7-1/`.

SHA-256 của `step_009998336.pt` là `8fa87dddc7750e2c9f486db4bceea31e9fcafef1377074408994ee1a198d7e18`. Lệnh đánh giá theo Mục 4:

```bash
python -m mario_ppo.evaluate --ckpt runs/7-1/tv4-7-1-10m-s1/checkpoints/step_009998336.pt --level 7-1 --episodes 20 --seed 2026 --out ket-qua-7-1.json --video 7-1.mp4
```

Kết quả báo cáo là 19/20 ở seed 2026. JSON gốc, kết quả từng seed bổ sung và hai CSV nằm trong `nop-bai/ket-qua/7-1/`.

## Vẽ lại hình từ dữ liệu đã có

Các thư mục `nop-bai/ket-qua/` giữ cấu hình thực tế, `progress.csv`, `evals.csv` và JSON đánh giá. CSV E0 lấy nguyên từ Release E0; cấu hình E0 trích từ checkpoint của bản phát hành đó. Hình so sánh chỉ dùng đoạn đầu đến 1.998.848 bước.

```powershell
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/1-1-e0 nop-bai/ket-qua/1-1-e1 nop-bai/ket-qua/1-1-e2 --labels E0 E1 E2 --max-steps 1998848 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --title 'E0, E1 and E2 | 1-1, seed 1' --out bao-cao/hinh/tv4-e0-e1-e2.png
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/4-1-b2 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --out bao-cao/hinh/tv4-b2-4-1.png
.venv\Scripts\python.exe scripts/plot_xpos.py nop-bai/ket-qua/4-1-b2/ket-qua-4-1.json --bins 15 --out bao-cao/hinh/tv4-b2-xpos.png
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/7-1 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --out bao-cao/hinh/tv4-7-1.png
```
