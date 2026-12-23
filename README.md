# Dạy Mario vượt màn bằng PPO

Nhóm 4 huấn luyện tác tử chỉ quan sát ảnh, dùng PPO để vượt màn cơ sở 1-1, chuyển giao sang màn thưởng 4-1 và màn cộng điểm 7-1. [Đề bài](de-bai.md)

## Gói nộp và demo

[Gói nộp nhóm 4](nop-bai/output/nhom-4.zip) · [Báo cáo 8 trang](bao-cao/bao-cao.pdf) · [Slide 14 trang](trinh-chieu/trinh-chieu.pdf) · [Manifest](nop-bai/manifest.json) · [Hướng dẫn tái tạo](nop-bai/tai-tao.md)

| Màn | Checkpoint | Bước tác tử | Chạm cờ, seed 2026 |
|---|---|---:|---:|
| 1-1 cơ sở | [E0, seed 1](https://github.com/omanthuswine/Mario_RL/releases/tag/E0) | 4.997.120 | 20/20 |
| 4-1 thưởng bắt buộc | [B3, seed 2](https://github.com/omanthuswine/Mario_RL/releases/tag/tv4-sua-va-cham-v1) | 4.997.120 | 20/20 |
| 7-1 cộng điểm | [Seed 1, học tiếp từ E0](nop-bai/ket-qua/7-1/README.md) | **9.998.336** | **19/20** |

Bảng dùng script gốc trên CPU với PyTorch 2.10.0. Mỗi lượt lấy mẫu hành động từ chính sách, bắt đầu với 0–30 NOOP theo seed và giới hạn 3.000 bước. Bản 4-1 học trên game đã sửa va chạm. Cả ba màn đều chấm trên game gốc.

Nhóm chọn 4-1 cho Mục 3.3. Màn 7-1 cộng điểm cũng nằm dưới 10 triệu bước. Bản 7-1 học tiếp từ E0 trên game gốc, đạt [279/320 lượt chạm cờ](nop-bai/ppo/diem-7-1.csv) trên 16 seed. Bản 7-1 nộp và bản đối chứng 7-1 VC cùng tên tệp. Dùng mã SHA-256 trong manifest để nhận đúng bản nộp.

[App Windows x64 (ba màn)](nop-bai/output/Mario-Truc-Tiep-3-Man-Windows-x64.zip) dùng cùng ba checkpoint trong bảng. Giải nén vào thư mục mới, mở `Mario-Truc-Tiep.exe`, nhập `2026` rồi chọn màn để xem lượt đầu. Để trống ô seed để xem một lượt ngẫu nhiên. App đã kèm PyTorch 2.10.0 CPU.

Để xem video có sẵn, giải nén gói nộp và mở `trinh-chieu/xem-video.html` để xem ba video. Chạy `python nop-bai/ppo/kiem_tra.py` từ gốc gói để kiểm tra SHA-256. Các bước [đóng gói và biên dịch tài liệu](nop-bai/README.md) dùng đường dẫn trong repo.

## Phần mở rộng: dạy từng kỹ năng

Ngoài ba checkpoint nộp, nhóm dạy thêm bốn chính sách biết ăn nấm, ăn hoa, ném lửa, bắt sao, đội ô, nhặt xu và chui hầm (Mục 6 của báo cáo). Hai chính sách 4-1 vượt trần 10 triệu bước của đề nên không dùng để chấm.

| Chính sách | Triệu bước cộng dồn | Chạm cờ trên 160 lượt |
|---|---:|---:|
| 1-1, ăn vật phẩm và bắt sao | 17,04 | 153 |
| 1-1, chui hầm | 6,00 | 160 |
| 4-1, đội ô và nhặt xu | 14,26 | 152 |
| 4-1, ăn nấm rồi chui hầm | 13,52 | 147 |

[Cách dạy từng bài](tung-bai/README.md) · [Số liệu từng lượt](nop-bai/ket-qua/tung-bai/README.md). Checkpoint và video nằm trong `lam-them/` của gói nộp.

## Cài đặt

### Windows 64-bit

Dùng Python 3.12 và wheel NES đã có trong repo. Ví dụ dưới đây cài bản PyTorch CPU để kiểm thử.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install tools/wheels/nes_py-8.2.1-py3-none-win_amd64.whl
.venv\Scripts\python.exe -m pip install numpy==1.26.4 gymnasium==1.4.0 opencv-python-headless==4.11.0.86 imageio==2.38.2 imageio-ffmpeg==0.8.2 -e .
.venv\Scripts\python.exe -m pytest -q
```

### Linux

Cần Python 3.10–3.12 và trình biên dịch C++ để cài `nes-py`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 gymnasium==1.4.0 opencv-python-headless==4.11.0.86 imageio==2.38.2 imageio-ffmpeg==0.8.2 -e .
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
| `mario_ppo/ky_nang.py`, `mario_ppo/khoi_dau/` | Điểm thưởng kỹ năng và chỗ thả Mario giữa màn, chỉ bật khi học (phần mở rộng) |
| `tung-bai/`, `thu-sai/` | Lịch dạy từng bài, công cụ đếm và ghi đường tập (phần mở rộng) |
| `tests/` | Bài kiểm tra của đề và của nhóm |

```bash
python -m pytest -q tests/test_gae.py
python -m pytest -q -k frameskip
```

## Huấn luyện

Để chạy lại các chặng dẫn đến ba checkpoint đã chọn, dùng [lịch huấn luyện](nop-bai/tai-tao.md#huấn-luyện-lại). Các lệnh dưới đây minh họa cách dùng trình huấn luyện chung.

```bash
python -m mario_ppo.train                                        # 1-1, cấu hình mặc định
python -m mario_ppo.train level=1-4 algo.total_steps=8000000 seed=2
python -m mario_ppo.train algo.num_envs=8 run_dir=runs/thu-nghiem # máy ít lõi
python -m mario_ppo.train resume=runs/1-1/<run>/checkpoints/step_002000000.pt
```

Mặc định, trình huấn luyện ghi kết quả vào `runs/<màn>/<thời điểm>/`.

| Tệp | Nội dung |
|---|---|
| `config.yaml` | cấu hình đã dùng |
| `progress.csv` | mỗi lần cập nhật ghi sps, lr, policy_loss, value_loss, entropy, approx_kl, clipfrac, ep_return, x_pos, flag_rate (100 lượt gần nhất) |
| `evals.csv` | kết quả chấm nội bộ 5 lượt mỗi mốc khi huấn luyện |
| `checkpoints/step_*.pt` | trọng số, optimizer, số bước, cấu hình |
| `videos/step_*.mp4` | lượt tốt nhất ở mỗi checkpoint |

## Đánh giá theo Mục 4

Lệnh dưới đây dùng đường dẫn trong repo khi đã có trọng số tại vị trí ghi trong manifest. Nếu dùng gói ZIP, xem [lệnh chấm cả ba màn](nop-bai/tai-tao.md#cài-đặt-để-chấm).

```bash
python -m mario_ppo.evaluate --ckpt runs/7-1/tv4-7-1-10m-s1/checkpoints/step_009998336.pt --level 7-1 --episodes 20 --seed 2026 --max-steps 3000 --out ket-qua-7-1.json --video 7-1.mp4
```

## Thêm mẹo huấn luyện

1. Viết wrapper mới ở cuối `mario_ppo/wrappers.py`.
2. Bật nó trong khối `if not eval_mode:` của `make_env` (`mario_ppo/env.py`), đọc tham số từ `tricks`.
3. Thêm khóa tương ứng vào mục `env:` của cấu hình, ví dụ `env.max_no_progress_steps=200`.

Chế độ đánh giá bỏ qua các wrapper huấn luyện trong khối này.

[Đóng gói bài nộp](nop-bai/README.md)
