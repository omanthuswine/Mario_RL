# Phần báo cáo TV2 (Công Kiên) — bản để ghép

## 1. Cài đặt

**Mạng `ActorCritic` (`mario_ppo/model.py`):** Đầu vào ảnh `uint8` kích thước `(B, 4, 84, 84)` được ép sang `float32` và chia cho `255.0` ngay trong `forward`. Kiến trúc mặc định `nature` dùng thân Nature-CNN (3 tầng chập `32×8×8/4`, `64×4×4/2`, `64×3×3/1`, kích hoạt ReLU, tầng tuyến tính ẩn 512) chung cho hai đầu tuyến tính: đầu chính sách sinh `logits` trên tập hành động và đầu giá trị sinh ước lượng vô hướng `V(s)`. Tất cả tầng chập và tuyến tính của Nature-CNN được khởi tạo trực giao: `gain = √2` cho tầng ẩn ReLU, `gain = 0.01` cho đầu chính sách (giữ phân phối hành động ban đầu gần đều để tránh sụp khám phá sớm), và `gain = 1.0` cho đầu giá trị. Ngoài ra, mô-đun hỗ trợ tùy chọn `model.arch: impala` (IMPALA-CNN 15 tầng với 6 khối dư theo Espeholt et al., 2018); tuy nhiên đo thực nghiệm trên CPU cho thấy một lượt lan truyền xuôi 512 ảnh của IMPALA mất ~664 ms so với ~52 ms của Nature-CNN (chậm hơn ~13 lần), nên cấu hình chuẩn `E0` chọn `nature` để tối ưu thông lượng mẫu.

**Vòng huấn luyện và công cụ (`mario_ppo/train.py`, `scripts/plot_curves.py`):**
- Bổ sung lịch giảm tuyến tính hệ số entropy (`algo.ent_coef` → `algo.ent_coef_end`) và khóa `algo.schedule_steps` (cho phép các thí nghiệm cắt ngắn 2 triệu bước giữ đúng độ dốc giảm `lr` và `ent_coef` của lần chạy đối chứng `E0` dài 5 triệu bước).
- Tách riêng khóa học chuyển giao `init_from` khỏi `resume`: `init_from` chỉ nạp trọng số mạng, khởi tạo mới bộ tối ưu Adam và đặt lại bộ đếm bước về 0 để tuân thủ nghiêm ngặt trần ngân sách 10 triệu bước trên màn thưởng. Cấu hình thiếu đường dẫn bắt buộc (`init_from: ???`) bị chặn sớm trước khi tạo thư mục kết quả.
- Bổ sung `scripts/plot_curves.py` vẽ 8 đại lượng chẩn đoán (hỗ trợ gộp nhiều seed kèm dải min–max và cắt mốc bước qua `--max-steps`).

**Rà soát phần tiền xử lý & môi trường (`wrappers.py`, `env.py`) và các lỗi hệ thống đã xử lý:**
- Các wrapper bắt buộc (`FrameSkip` gộp cực đại hai khung cuối chống nhấp nháy sprite NES, `GrayResize` theo độ chói ITU-R BT.601, `ScalarizeReward` giữ `vector_reward` trong `info`) cùng ba wrapper định hình phần thưởng (`FlagBonus`, `NoProgressTruncation`, `StickyAction`) chỉ bật khi `eval_mode=False`, đảm bảo không làm sai lệch giao thức chấm điểm.
- **Lỗi đa tiến trình trên Windows:** `AsyncVectorEnv(context="forkserver")` ném `ValueError` vì Windows không hỗ trợ `forkserver`. Đã chuyển tự động sang `"spawn"` trên `win32`.
- **Lỗi biên dịch `nes-py` trên Windows:** Gói `nes-py 8.2.1` trên PyPI chỉ có mã nguồn C++, đòi hỏi Visual Studio Build Tools. Nhóm đã biên dịch sẵn thư viện giả lập bằng trình biên dịch Zig và đóng gói thành tệp wheel nội bộ (`tools/wheels/nes_py-8.2.1-py3-none-win_amd64.whl`), giúp cả nhóm cài đặt tức thời trên Python 3.11–3.12.

## 2. Thiết lập huấn luyện

*(Khung tổng hợp — điền đầy đủ từ `ghi-chu/` của các thành viên sau khi kết thúc các lần chạy chính thức)*

| Màn | Lần chạy / Checkpoint nộp | Khác `default.yaml` | Khởi tạo | Số bước | Thời gian | sps | Phần cứng | `flag_rate` (seed 2026) |
|---|---|---|---|---|---|---|---|---|
| 1-1 | **E0** (`step_004997120.pt`, `configs/1-1-e0.yaml`) | `weights=[1,1,2,0,0]`, `ent_coef_end=5e-4`, `flag_bonus=5`, `max_no_progress_steps=150` | Từ đầu | 4.997.120 | ~3,5 giờ | ~399 | Ryzen 7 7435HS + RTX 4050 | **1,00 (20/20)** |
| 1-1 | **E2** (`configs/1-1-tv4-e2.yaml`, TV4) | Như E0, giữ cố định `ent_coef=0,01` (`ent_coef_end=null`) | Từ đầu | 1.998.848 | ~1,4 giờ | ~404 | i9-14900HX + RTX 4070 | **0,95 (19/20)** |
| Màn thưởng | *(chờ chốt B1)* | *(theo P1–P3)* | `init_from` E0 / từ đầu | ≤ 10,0M | — | — | — | — |

- **Thông lượng & kiểm thử trên máy TV2** (AMD Ryzen 7 7435HS 8 lõi / 16 luồng, RTX 4050 Laptop 6 GB, RAM 16 GB, Windows 11, 16 môi trường `spawn`, Nature-CNN): đạt **~398–416 sps** khi huấn luyện E0 trên `torch 2.6.0+cu124` (tăng hơn 2 lần so với ~`150–220 sps` trên `torch+cpu`).
- **Đánh giá E0 trên màn `1-1`:** Ngoài kết quả chuẩn Mục 4 **`1,00` (20/20, `mean_x_pos = 3161`)** trên `seed = 2026`, kiểm tra độ vững trên 3 seed bổ sung (`scripts/eval_seeds.py --seeds 1 7 42`, 20 lượt/seed) đạt `seed 1 = 0,95` (19/20), `seed 7 = 1,00` (20/20), `seed 42 = 1,00` (20/20) — tổng **79/80 lượt chạm cờ** (`min = 0,95`, `mean = 0,983`). Đường cong học của E0 lưu tại `bao-cao/hinh/e0-1-1.png`.

## 4. Thí nghiệm so sánh E1: hệ số chiết khấu γ = 0,99 so với γ = 0,9

- **Giả thuyết:** Sau `FrameSkip(4)` (1 bước tác tử = 4 khung hình ≈ 1/15 giây), hệ số chiết khấu `γ = 0,9` của `E0` có chân trời hiệu dụng `1 / (1 - γ) = 10` bước (~0,67 giây), tập trung mạnh vào phản xạ né chướng ngại vật và tiến sang phải tức thời với phương sai lợi tức thấp. Khi tăng lên `γ = 0,99` (chân trời hiệu dụng 100 bước ≈ 6,7 giây), tác tử nhìn xa hơn về phía cột cờ và phần thưởng cuối lượt, nhưng tổng phần thưởng chiết khấu tích lũy nhiều nhiễu từ các pha nhảy/chết xa trong tương lai, làm tăng phương sai mục tiêu của critic (`value_loss` lớn hơn) và có thể làm chậm tốc độ học giai đoạn đầu (2 triệu bước đầu).
- **Thiết lập:** Giữ cố định toàn bộ cấu hình của `E0` trên màn `1-1` (`seed = 1`, `num_envs = 16`, `num_steps = 256`, `lr = 2,5e-4`, `ent_coef: 0,01 → 0,0005`, `schedule_steps = 4.997.120`), **chỉ thay duy nhất `algo.gamma = 0,99`** (`configs/1-1-tv2-e1.yaml`) và chạy `1.998.848` bước để đối chiếu trực tiếp với 2 triệu bước đầu của `E0`.
- **Kết quả & Kết luận:** *(Điền số liệu `flag_rate`, `x_pos`, `value_loss` và hình `bao-cao/hinh/e1.pdf` sau khi hoàn tất lần chạy E0 và E1).*
