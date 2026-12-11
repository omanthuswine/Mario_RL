# Chạy lại các thí nghiệm TV4

E1, E2 và P3 dùng Python 3.12, PyTorch 2.6.0+cu124 và NumPy 1.26.4. Trên Windows, cài wheel NES của nhóm trước khi cài các thư viện còn lại (nếu chạy từ bản mã nguồn giải nén trong `nhom-4.zip` chưa có sẵn tệp `.whl`, chạy `.venv\Scripts\python.exe tools/build_nes_py_windows.py` để dựng lại wheel bằng Zig mà không cần Visual Studio Build Tools):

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

## P3 trên màn 3-3

Checkpoint và hai log E0 được nhóm phát hành tại [Release E0](https://github.com/omanthuswine/Mario_RL/releases/tag/E0). Đặt checkpoint vào `runs/1-1/e0-s1/checkpoints/step_004997120.pt`; SHA-256 của tệp là `eb8706a7245e71fab4549ee0a2c544954111f984c42fc6cbe15fad3ce76522fa`.

```powershell
.venv\Scripts\python.exe -m mario_ppo.train --config configs/3-3-tv4-p3.yaml init_from=runs/1-1/e0-s1/checkpoints/step_004997120.pt
.venv\Scripts\python.exe -m mario_ppo.evaluate --ckpt runs/3-3/tv4-p3-s1/checkpoints/step_000999424.pt --level 3-3 --episodes 20 --seed 2026 --out ket-qua-3-3.json --video 3-3.mp4
```

P3 chạy 999.424 bước, kết quả 0/20 lượt. `init_from` nạp trọng số và bắt đầu lại optimizer cùng bộ đếm; `resume` dành cho tiếp tục lần chạy đã bị ngắt.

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

## B2 nộp màn thưởng 4-1

B2 huấn luyện bằng mã ở commit `ae563d4` với Python 3.12.3, PyTorch 2.10.0+cu128 và NumPy 1.26.4 trên RTX 5090. Môi trường dùng `gymnasium==1.4.0`, `mo-gymnasium==1.3.2` và `nes-py==8.2.1`. Đặt checkpoint E0 đúng đường dẫn ở phần P3 rồi chạy từ gốc repo:

```bash
python -m mario_ppo.train --config configs/4-1-tv4-b2.yaml init_from=runs/1-1/e0-s1/checkpoints/step_004997120.pt
```

Checkpoint nộp là `runs/4-1/tv4-b2-s2/checkpoints/step_002998272.pt`, SHA-256 `b874eda6f675ea6abe7af3745d29a084d90457088623c8ccfe6c3f6c75e128aa`. Gói bàn giao B2 có thể giải nén vào `runs/4-1/tv4-b2-s2/` để dùng với `manifest.example.json`. Đánh giá theo Mục 4:

```bash
python -m mario_ppo.evaluate --ckpt runs/4-1/tv4-b2-s2/checkpoints/step_002998272.pt --level 4-1 --episodes 20 --seed 2026 --out ket-qua-4-1.json --video 4-1.mp4
```

Số liệu báo cáo là 19/20 ở seed 2026 và 20/20 ở từng seed 1, 7, 42. Cấu hình thực chạy, hai CSV và JSON đánh giá nằm ở `nop-bai/ket-qua/4-1-b2/`.

## 7-1 nộp phần cộng điểm

7-1 huấn luyện bằng mã ở commit `83ab4f7`, cùng phiên bản Python, PyTorch và giả lập như B2. Lần đầu dùng E0 theo đường dẫn ở phần P3. Ba lần sau dùng `resume` với checkpoint cùng màn. Chạy từ gốc repo:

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
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/1-1-e0 nop-bai/ket-qua/1-1-e2 --labels E0 E2 --max-steps 1998848 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --out bao-cao/hinh/tv4-e0-e2.png
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/1-1-e0 nop-bai/ket-qua/1-1-e1 nop-bai/ket-qua/1-1-e2 --labels E0 E1 E2 --max-steps 1998848 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --title 'E0, E1 and E2 | 1-1, seed 1' --out bao-cao/hinh/tv4-e0-e1-e2.png
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/3-3-p3 --labels P3 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --out bao-cao/hinh/tv4-p3.png
.venv\Scripts\python.exe scripts/plot_xpos.py nop-bai/ket-qua/3-3-p3/e0-truoc-khi-hoc-3-3.json nop-bai/ket-qua/3-3-p3/step_000999424.json --bins 15 --out bao-cao/hinh/tv4-p3-xpos.png
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/4-1-b2 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --out bao-cao/hinh/tv4-b2-4-1.png
.venv\Scripts\python.exe scripts/plot_xpos.py nop-bai/ket-qua/4-1-b2/ket-qua-4-1.json --bins 15 --out bao-cao/hinh/tv4-b2-xpos.png
.venv\Scripts\python.exe scripts/plot_curves.py nop-bai/ket-qua/7-1 --panels return x_pos flag entropy kl clipfrac --cols 3 --smooth 5 --out bao-cao/hinh/tv4-7-1.png
```
