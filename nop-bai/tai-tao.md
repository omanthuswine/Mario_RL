# Chạy lại E2

E2 dùng Python 3.12, PyTorch 2.6.0+cu124 và NumPy 1.26.4. Cài wheel NES của nhóm trước khi cài các thư viện còn lại:

```powershell
py -3.12 -m venv .venv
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

P3 dùng `configs/3-3-tv4-p3.yaml`. Khi có checkpoint E0, truyền `init_from=<checkpoint>` để nạp trọng số và bắt đầu lại bộ đếm bước; `resume` dành cho tiếp tục một lần chạy đã bị ngắt.
