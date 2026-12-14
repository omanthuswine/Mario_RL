# Dạy Mario vượt màn bằng PPO

Nhóm 4 huấn luyện tác tử chỉ quan sát ảnh, dùng PPO để vượt màn cơ sở 1-1, chuyển giao sang màn thưởng 4-1 và màn cộng điểm 7-1. [Đề bài](de-bai.md)

## Gói nộp và demo

| Tệp | Nội dung |
|---|---|
| [Gói nộp nhóm 4](nop-bai/output/nhom-4.zip) | Mã nguồn theo commit, checkpoint, số liệu, video, PDF và slide |
| [App xem trực tiếp](nop-bai/output/Mario-Truc-Tiep-3-Man-Windows-x64.zip) | Giải nén trên Windows 64-bit, mở `Mario-Truc-Tiep.exe` rồi chọn màn |
| [Báo cáo PDF](bao-cao/bao-cao.pdf) và [slide](trinh-chieu/trinh-chieu.pptx) | Kết quả, thí nghiệm đối chứng và demo |

Theo giao thức Mục 4 với seed `2026`, các checkpoint nộp đạt **20/20** ở 1-1 và **19/20** ở mỗi màn 4-1, 7-1. Lệnh tái huấn luyện E0, cấu hình từng chặng 7-1 và phiên bản thư viện nằm trong `tai-tao.md` của gói nộp. App chứa các checkpoint tinh chỉnh để trình diễn điểm và xu.

## Cài đặt

### Windows 64-bit

Dùng Python 3.11 hoặc 3.12 và wheel NES đã có trong repo. Ví dụ dưới đây cài bản PyTorch CPU để kiểm thử.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install tools/wheels/nes_py-8.2.1-py3-none-win_amd64.whl
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pytest -q
```

### Linux

Cần Python 3.10–3.12 và trình biên dịch C++ để cài `nes-py`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pytest -q
```

Khi huấn luyện lại bằng GPU, dùng phiên bản CUDA và PyTorch ghi trong `tai-tao.md` của gói nộp.

## Cấu trúc

| Tệp | Vai trò |
|---|---|
| `mario_ppo/wrappers.py` | Tiền xử lý ảnh, gộp phần thưởng và wrapper huấn luyện |
| `mario_ppo/model.py` | Mạng actor-critic |
| `mario_ppo/ppo.py` | GAE, hàm mất mát PPO và cập nhật mô hình |
| `mario_ppo/env.py` | Ghép các wrapper cho chế độ huấn luyện và đánh giá |
| `mario_ppo/train.py` | Thu dữ liệu, huấn luyện, ghi số liệu và checkpoint |
| `mario_ppo/evaluate.py` | Giao thức chấm điểm của đề |
| `configs/` | Cấu hình mặc định và các lần chạy |
| `tests/` | Bài kiểm tra của đề và của nhóm |

```bash
python -m pytest -q tests/test_gae.py
python -m pytest -q -k frameskip
```

## Huấn luyện

```bash
python -m mario_ppo.train                                        # 1-1, cấu hình mặc định
python -m mario_ppo.train level=1-4 algo.total_steps=8000000 seed=2
python -m mario_ppo.train algo.num_envs=8 run_dir=runs/thu-nghiem # máy ít lõi
python -m mario_ppo.train resume=runs/1-1/<run>/checkpoints/step_002000000.pt
```

Mỗi lần chạy ghi vào `runs/<màn>/<thời điểm>/`:

| Tệp | Nội dung |
|---|---|
| `config.yaml` | cấu hình đã dùng |
| `progress.csv` | mỗi lần cập nhật: sps, lr, policy_loss, value_loss, entropy, approx_kl, clipfrac, ep_return, x_pos, flag_rate (100 lượt gần nhất) |
| `evals.csv` | mỗi checkpoint: flag_rate của 5 lượt đánh giá |
| `checkpoints/step_*.pt` | trọng số, optimizer, số bước, cấu hình |
| `videos/step_*.mp4` | lượt tốt nhất ở mỗi checkpoint |

## Đánh giá (giống hệt cách chấm)

```bash
python -m mario_ppo.evaluate --ckpt runs/1-1/<run>/checkpoints/step_003000000.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
```

## Thêm mẹo huấn luyện

1. Viết wrapper mới ở cuối `mario_ppo/wrappers.py`.
2. Bật nó trong khối `if not eval_mode:` của `make_env` (`mario_ppo/env.py`), đọc tham số từ `tricks`.
3. Thêm khóa tương ứng vào mục `env:` của cấu hình, ví dụ `env.max_no_progress_steps=200`.

Chế độ đánh giá bỏ qua các wrapper huấn luyện trong khối này.

[Đóng gói bài nộp](nop-bai/README.md)
