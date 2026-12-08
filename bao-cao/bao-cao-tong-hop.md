# Báo cáo đồ án cuối kỳ: Dạy Mario vượt màn bằng PPO

**Học phần:** Học tăng cường — Học kỳ 1, năm học 2026–2027  
**Nhóm thực hiện:** TV1, TV2, TV3, TV4

Bản ghép theo Mục 6 của đề bài, tối đa 8 trang khi xuất PDF.

---

## 1. Cài đặt

### 1.1 Tổng quan các thành phần đã cài đặt

1. **Tiền xử lý và môi trường (`mario_ppo/wrappers.py`, `mario_ppo/env.py`):**
   - `FrameSkip(skip=4)`: lặp hành động 4 khung hình, cộng dồn véc-tơ thưởng 5 chiều (`float32`), dừng sớm khi `terminated` hoặc `truncated`, và lấy cực đại theo điểm ảnh của 2 khung cuối (chống hiện tượng nhấp nháy sprite của NES, tương tự `MaxAndSkipEnv` của DQN Atari).
   - `GrayResize(84)`: chuyển RGB 240×256 sang ảnh xám 84×84 `uint8` theo độ chói (`cv2.COLOR_RGB2GRAY`) và thu nhỏ bằng `cv2.INTER_AREA` để giảm răng cưa.
   - `ScalarizeReward(weights)`: tính tích vô hướng `w · r` (trả về `float`), giữ nguyên véc-tơ gốc trong `info["vector_reward"]`.
   - **Mẹo chỉ bật khi huấn luyện (`if not eval_mode:`):** `FlagBonus` (cộng thưởng khi chạm cờ, tối đa 1 lần/lượt, tự quy đổi theo `weights[0]`), `NoProgressTruncation` (cắt lượt với `truncated=True` sau `max_no_progress_steps` bước không tăng `x_pos`, đặt ngoài `RandomNoopStart` để không tính nhầm bước NOOP đầu lượt, và vẫn bootstrap trong GAE theo Pardo et al. 2018), và `StickyAction` (tùy chọn, dùng `self.np_random` để đảm bảo tái lập). Phần `eval_mode=True` và `mario_ppo/evaluate.py` giữ nguyên hoàn toàn theo Mục 3.5.

2. **Kiến trúc mạng Actor–Critic (`mario_ppo/model.py`):**
   - Đầu vào `(B, 4, 84, 84)` kiểu `uint8` được ép `float32` và chia `255.0` ngay trong `forward`.
   - Kiến trúc mặc định `nature` (Nature-CNN: 3 tầng chập `32×8×8/4`, `64×4×4/2`, `64×3×3/1`, ReLU, FC 512) dùng chung cho đầu chính sách (`logits`) và đầu giá trị (`V(s)`). Khởi tạo trực giao: `gain = √2` cho tầng ẩn, `gain = 0,01` cho đầu chính sách (giữ phân phối ban đầu gần đều để khám phá tốt), `gain = 1,0` cho đầu giá trị.
   - Hỗ trợ tùy chọn `model.arch: impala` (IMPALA-CNN 15 tầng, 6 khối dư); đo thực nghiệm trên CPU cho thấy một lượt forward 512 ảnh của IMPALA mất ~664 ms so với ~52 ms của Nature-CNN (chậm hơn ~13 lần), nên toàn bộ lần chạy chính dùng `nature`.

3. **GAE và cập nhật PPO (`mario_ppo/ppo.py`):**
   - `compute_gae`: tính sai số TD trên tensor `(T, N)` với `δ_t = r_t + γ V_next - V_t`. Đặt `V_next = 0` khi kết thúc thật (`terminated`, ưu tiên nếu cả hai cờ cùng bật), dùng `final_values[t]` khi bị cắt ngắn (`truncated`), và `last_value` ở cuối rollout. Truy hồi `A_t = δ_t + γλ A_{t+1}` bị ngắt ở cả `terminated` lẫn `truncated` để không trộn lợi thế giữa hai lượt; mục tiêu critic là `returns = advantages + values`.
   - `clipped_policy_loss`, `value_loss`, `approx_kl_and_clipfrac`, `ppo_loss`, `ppo_update`: tối thiểu hóa âm mục tiêu cắt PPO (`clip_eps = 0,2`), value loss MSE (không hệ số `1/2`, hỗ trợ cắt giá trị), trừ `ent_coef * entropy`. Lợi thế được chuẩn hóa theo từng minibatch (`std` tổng thể + `1e-8`), xáo trộn dữ liệu mỗi epoch, cắt chuẩn gradient ở `0,5`, và dừng sớm các epoch còn lại nếu `approx_kl` trung bình vượt `target_kl`.

4. **Vòng huấn luyện và công cụ hỗ trợ (`mario_ppo/train.py`, `scripts/`):**
   - Bổ sung lịch giảm tuyến tính entropy (`ent_coef` → `ent_coef_end`), khóa `schedule_steps` (giữ đúng độ dốc giảm `lr` và `ent_coef` khi so sánh các lần chạy 2M bước với E0 5M bước), và khóa `init_from` (chỉ nạp trọng số mạng cho học chuyển giao, đặt lại bước về 0 để tuân thủ trần 10M bước).
   - Công cụ đánh giá & trực quan hóa: `scripts/plot_curves.py`, `scripts/eval_seeds.py`, `scripts/plot_xpos.py`, và đóng gói `nop-bai/dong_goi.py`.

### 1.2 Lỗi thực tế đã gặp và cách khắc phục

- **`AsyncVectorEnv(context="forkserver")` lỗi trên Windows:** Windows không hỗ trợ `forkserver` → tự động chuyển sang `"spawn"` khi `sys.platform == "win32"`.
- **Biên dịch `nes-py 8.2.1` trên Windows:** PyPI chỉ có mã nguồn C++ đòi Visual Studio Build Tools → nhóm biên dịch DLL bằng Zig và đóng gói wheel nội bộ (`tools/wheels/nes_py-8.2.1-py3-none-win_amd64.whl`).
- **Đường dẫn có dấu tiếng Việt gây crash `nes-py`:** chuyển thư mục dự án sang đường dẫn ASCII không dấu.
- **Khóa bắt buộc `init_from: ???` của OmegaConf:** `.get("init_from")` trả `None` thay vì báo lỗi → thêm bước kiểm tra cấu hình đầy đủ trước khi tạo thư mục chạy.

### 1.3 Kết quả kiểm thử (`pytest`)

Chạy trên nhánh `main` (commit `cbaf1e4`, Python 3.11.9, PyTorch `2.6.0+cu124`): **126/126 bài kiểm tra đều qua** trong `42,01s` (bao gồm toàn bộ 5 bộ kiểm tra công khai của đề và các bài kiểm tra mở rộng của nhóm).

| Bộ kiểm tra | Nội dung chính | Kết quả |
|---|---|---|
| `tests/test_wrappers.py` + `test_wrappers_tricks.py` | 3 wrapper bắt buộc + 3 wrapper mẹo + `eval_mode` | Qua toàn bộ |
| `tests/test_model.py` + `test_model_arch.py` | `ActorCritic` (Nature-CNN, IMPALA-CNN, giao diện `act`) | Qua toàn bộ |
| `tests/test_gae.py` + `test_gae_boundaries.py` | GAE tính tay, `λ=0/1`, ranh giới `terminated`/`truncated` | Qua toàn bộ |
| `tests/test_ppo.py` + `test_ppo_update.py` | Policy/value/entropy loss, KL early-stop, gradient | Qua toàn bộ |
| `tests/test_pipeline.py` | Vòng `train.py` + `evaluate.py` đầu-cuối trên giả lập thật | Qua toàn bộ |
| `tests/test_train_helpers.py`, `test_eval_seeds.py`, `test_plot_xpos.py`, `test_tv3_configs.py`, `test_tv4_configs.py`, `test_tv4_submission.py` | Công cụ vẽ, đánh giá đa seed, cấu hình, đóng gói nộp bài | Qua toàn bộ |
| **Tổng cộng (`pytest -q`)** | **Toàn bộ kho mã** | **126 passed** |

---

## 2. Thiết lập huấn luyện

Tất cả lần chạy trong bảng dùng tập hành động `simple` (7 hành động), kiến trúc `nature`, `num_envs = 16`, `num_steps = 256` (4.096 bước/rollout), `update_epochs = 4`, `num_minibatches = 8`, `clip_eps = 0,2`, `gae_lambda = 0,95`, `lr = 2,5e-4` giảm tuyến tính về 0 và `max_grad_norm = 0,5`.

| Màn | Lần chạy / Config | Khác `default.yaml` | Khởi tạo | Số bước | Thời gian | Tốc độ (sps) | Phần cứng | `flag_rate` (seed 2026) |
|---|---|---|---|---:|---|---:|---|---:|
| **1-1** | **E0** (`configs/1-1-e0.yaml`, `step_004997120.pt`) | `weights=[1,1,2,0,0]`, `ent_coef_end=5e-4`, `flag_bonus=5`, `max_no_progress_steps=150` | Từ đầu | 4.997.120 | ~3g 30p | ~399 | Ryzen 7 7435HS + RTX 4050 (6 GB) | **1,00 (20/20)** |
| 1-1 | **E2** (`configs/1-1-tv4-e2.yaml`, ablation) | Như E0, `ent_coef_end=null` (giữ `ent_coef=0,01`), `schedule_steps=4997120` | Từ đầu | 1.998.848 | 1g 22p | 403,8 | i9-14900HX + RTX 4070 (8 GB) | **0,95 (19/20)** |
| 1-1 | **E1** (`configs/1-1-tv4-e1.yaml`) | Đổi `gamma` từ 0,9 lên 0,99, giữ lịch lr và entropy của E0 | Từ đầu | 1.998.848 | 42 phút 57 giây | 775,6 | i9-14900HX + RTX 4070 (8 GB) | **0,95 (19/20)** |
| **4-1 (màn thưởng)** | **B2** (`configs/4-1-tv4-b2.yaml`, `step_002998272.pt`) | Seed 2, `gamma=0,9`, `weights=[1,1,2,0,0]`, entropy `0,01 → 0,0005`, `flag_bonus=5`, `max_no_progress_steps=150` | `init_from` E0 `step_004997120.pt` | 2.998.272 | 34 phút 28 giây | ~1.450 | RTX 5090 | **0,95 (19/20)** |
| **7-1 (cộng điểm)** | `step_009998336.pt`, cấu hình lưu trong `nop-bai/ket-qua/7-1/` | Seed 1, cùng tiền xử lý và phần thưởng với B2, `gamma=0,9` ở ba đoạn đầu và `gamma=0,95` ở đoạn cuối | `init_from` E0, sau đó `resume` trên 7-1 | 9.998.336 | 2 giờ 3 phút 28 giây | ~1.350 | RTX 5090 | **0,95 (19/20)** |

B2 chỉ nạp trọng số từ E0 đã học 4.997.120 bước trên 1-1. Optimizer và bộ đếm bước được tạo mới. B2 học 732 rollout trên 4-1, dưới giới hạn 10 triệu bước của đề. Cấu hình thực chạy và dữ liệu đánh giá nằm trong `nop-bai/ket-qua/4-1-b2/`.

Trên 7-1, lần đầu nạp trọng số E0 rồi đếm lại từ 0. Ba lần nối tiếp giữ trọng số, optimizer và số bước từ các mốc 999.424, 4.997.120 và 6.995.968 trên chính màn 7-1. Thời gian trong bảng là tổng thời gian bốn đoạn huấn luyện. Đoạn cuối bắt đầu với tốc độ học thực tế khoảng `7,5e-5` và giảm tuyến tính về 0.

**Kiểm chứng độ vững E0 trên nhiều seed (`scripts/eval_seeds.py --seeds 1 7 42`, 20 lượt/seed):** `seed 1 = 0,95` (19/20), `seed 7 = 1,00` (20/20), `seed 42 = 1,00` (20/20). Gộp với seed 2026 được **79/80 lượt chạm cờ** trên 4 seed (`min = 0,95`, `mean = 0,9875`).

---

## 3. Đường cong học

### 3.1 Màn 1-1 — Baseline E0 (5 triệu bước)

![Đường cong học E0 trên màn 1-1](hinh/e0-1-1.png)

- **Lợi tức (`ep_return`):** tăng nhanh từ `13,34` ở rollout đầu lên `105,05` tại 2,0M bước và ổn định quanh `106,9–107,2` ở cuối 5,0M bước.
- **Vị trí x (`x_pos`):** tăng từ `509,4` lên `3105,7` tại 2,0M bước và tiệm cận trần màn `3154–3161` trong giai đoạn 3M–5M bước.
- **Tỉ lệ chạm cờ (`flag_rate`):** tăng từ `0,0` lên `0,95` (100 lượt huấn luyện gần nhất) ở 2,0M bước và `0,99–1,00` ở 5,0M bước. Trên đánh giá định kỳ 5 lượt, E0 đạt `2/5` ở 0,5M và giữ **5/5 (1,00)** liên tục ở mọi mốc từ 1,0M đến 5,0M bước.
- **Entropy:** giảm mượt từ `1,938` xuống `0,543` tại 2,0M bước và `0,339` ở 5,0M bước, cho thấy chính sách chuyển dần từ khám phá sang khai thác ổn định mà không bị sụp entropy sớm.
- **`approx_kl` và tỉ lệ cắt (`clipfrac`):** trong toàn lần chạy 5M bước, `approx_kl` trung bình `0,0058` (lớn nhất `0,0363`, luôn dưới ngưỡng cảnh báo `0,05`); `clipfrac` trung bình `0,0643` (lớn nhất `0,1513`) và tiến dần về `0` ở cuối chạy khi `lr → 0`, chứng tỏ bước cập nhật PPO luôn nằm trong vùng tin cậy.

### 3.2 Màn thưởng 4-1

![Đường cong học B2 trên màn 4-1](hinh/tv4-b2-4-1.png)

Lợi tức trung bình tăng từ 14,10 lên 120,77, vị trí cuối trung bình tăng từ 530,2 lên 3.578,2, tỷ lệ chạm cờ trong nhóm lượt huấn luyện gần nhất tăng từ 0 lên 0,99. Entropy giảm từ 0,606 xuống 0,306. `approx_kl` cao nhất là 0,0363 ở rollout đầu. `approx_kl` và `clipfrac` cùng giảm về gần 0 khi lịch giảm tốc độ học tiến tới cuối lần chạy.

### 3.3 Màn cộng điểm 7-1

![Đường cong học trên màn 7-1](hinh/tv4-7-1.png)

Từ rollout đầu đến cuối, lợi tức trung bình tăng từ 14,59 lên 94,37, vị trí cuối từ 542,5 lên 2.788,9 và tỷ lệ chạm cờ khi học từ 0 lên 0,91. Entropy cuối là 0,429. `approx_kl` cao nhất là 0,0637 ở rollout đầu. `approx_kl` và `clipfrac` nhích lên khi đặt lại lịch tốc độ học ở hai lần nối tiếp cuối, rồi giảm gần 0 ở cuối lần chạy.

---

## 4. Thí nghiệm so sánh

### 4.1 Thí nghiệm E2: Giữ cố định hệ số entropy (`ent_coef = 0,01`) so với lịch giảm tuyến tính (E0)

- **Giả thuyết:** Giữ cố định `ent_coef = 0,01` (`ent_coef_end: null`) giúp duy trì khám phá lâu hơn, nhưng có thể làm chính sách hội tụ chậm hơn và ít dứt khoát hơn lịch giảm tuyến tính của E0 (`0,01 → 0,0005` trên `schedule_steps = 4.997.120`).
- **Thiết lập:** Giữ nguyên toàn bộ siêu tham số, phần thưởng, mẹo và `seed = 1` của E0 trên màn `1-1`, **chỉ đổi duy nhất `ent_coef_end: null`**, so sánh trực tiếp tại mốc **1.998.848 bước** (tại mốc này `ent_coef` của E0 đã giảm xuống `0,0062`, còn E2 giữ `0,01`).

![Đường cong học E2 trên màn 1-1](hinh/tv4-e2.png)

| Chỉ số tại mốc 1.998.848 bước | E0 (`ent_coef`: 0,01 → 0,0062) | E2 (`ent_coef` cố định 0,01) |
|---|---:|---:|
| `ep_return` (100 lượt train cuối) | 105,05 | 104,98 |
| `x_pos` trung bình (train) | 3105,7 | 3103,9 |
| `flag_rate` (train 100 lượt cuối) | 0,95 | 0,95 |
| Đánh giá định kỳ 5 lượt (0,5M / 1,0M / 1,5M / 2,0M) | 2/5 → **5/5** → 5/5 → 5/5 | 2/5 → 4/5 → **5/5** → 5/5 |
| Entropy cuối đoạn 2M | **0,5427** | 0,6425 |
| `approx_kl` trung bình (max) | 0,00835 (0,0363) | 0,00821 (0,0194) |
| `clipfrac` trung bình | 0,09119 | 0,09117 |
| Đánh giá Mục 4 (`seed 2026`, 20 lượt) | *(20/20 ở bản cuối 5M)* | **19/20 (0,95)** |

- **Kết luận:** Trong 2 triệu bước đầu, sự khác biệt giữa E0 và E2 về lợi tức (`105,05` vs `104,98`), `x_pos` và độ ổn định cập nhật (`approx_kl`, `clipfrac`) là rất nhỏ — ngay cả khi giữ `ent_coef = 0,01`, entropy của E2 vẫn tự giảm từ `1,939` xuống `0,643` và đạt `19/20` ở `seed 2026`. Tuy nhiên, lịch giảm entropy của E0 giúp chính sách tập trung nhanh hơn (`entropy = 0,543` vs `0,643`, đạt 5/5 định kỳ từ mốc 1,0M thay vì 1,5M), và khi tiếp tục giảm tới `0,0005` ở 5M bước đã đưa E0 lên mức ổn định `20/20` (`entropy = 0,339`).

### 4.2 Thí nghiệm E1: Hệ số chiết khấu `γ = 0,99` so với `γ = 0,9` (E0)

- **Giả thuyết:** Sau `FrameSkip(4)` (~1/15 giây/bước), `γ = 0,9` cho chân trời hiệu dụng 10 bước (~0,67 giây), tập trung vào né chướng ngại vật tức thời với phương sai mục tiêu critic thấp. Tăng lên `γ = 0,99` (chân trời 100 bước ≈ 6,7 giây) giúp nhìn xa hơn nhưng dễ làm tăng phương sai lợi tức (`value_loss` lớn hơn) và chậm hội tụ trong 2 triệu bước đầu.
- **Thiết lập:** E1 chạy từ đầu với seed huấn luyện 1. So với E0, E1 chỉ đổi `algo.gamma` thành 0,99 và dùng 488 rollout đầu của E0 làm đối chứng tại đúng mốc 1.998.848 bước. Lịch giảm lr và entropy của cả hai dùng `schedule_steps = 4.997.120`. Gamma được dùng trong cả GAE và chuẩn hóa phần thưởng. Lợi tức trong bảng được ghi trước bước chuẩn hóa.

![Đường cong E0, E1 và E2 trên cùng 1.998.848 bước](hinh/tv4-e0-e1-e2.png)

| Chỉ số tại mốc 1.998.848 bước | E0 (γ = 0,9) | E1 (γ = 0,99) |
|---|---:|---:|
| Lợi tức trung bình 100 lượt cuối | 105,054 | 104,515 |
| Vị trí cuối trung bình 100 lượt | 3.105,7 | 3.097,1 |
| Tỷ lệ chạm cờ khi huấn luyện | 0,95 | 0,93 |
| Entropy cuối đoạn | 0,54272 | 0,73136 |
| `approx_kl` trung bình (lớn nhất) | 0,00835 (0,03630) | 0,00805 (0,01418) |
| `clipfrac` trung bình | 0,09119 | 0,09883 |

E1 cải thiện lợi tức và tỷ lệ chạm cờ chậm hơn ở đoạn đầu, sau đó tiến gần E0. Entropy cuối đoạn của E1 cao hơn. Checkpoint cuối E1 đạt 19/20 ở seed 2026 và lần lượt 16/20, 17/20, 20/20 ở các seed 1, 7, 42, tổng 72/80. Kết quả từ một seed huấn luyện chưa cho thấy lợi ích rõ của `γ = 0,99` trong ngân sách này.

---

## 5. Phân tích thất bại

### 5.1 Phương pháp

Dùng `scripts/plot_xpos.py` vẽ histogram vị trí `x` cuối lượt với cùng hệ bin trên các tệp JSON đánh giá theo giao thức Mục 4 (`20` lượt/seed, khởi đầu bằng 0–30 bước NOOP ngẫu nhiên). Lưu ý phương pháp luận: tệp JSON của `evaluate.py` không ghi `flag_get` theo từng lượt nên biểu đồ bao gồm **mọi lượt** (cả lượt chạm cờ tại `x = 3161` trên màn `1-1`); các cụm `x < 3161` cho biết vùng kết thúc sớm để đối chiếu nguyên nhân.

![Phân bố vị trí x cuối lượt trên màn 1-1 qua các mốc E2 và E0 đa seed](hinh/xpos-1-1.png)

### 5.2 Kết quả phân tích trên màn 1-1

Tổng hợp từ 4 mốc checkpoint của E2 (`seed 2026`, 80 lượt) và E0 5M đa seed (`seeds 1, 7, 42`, 60 lượt):

- **Cụm thất bại chính quanh `x ≈ 1959–2022`** (xuất hiện 6 lần ở E2 các mốc 0,5M–1,5M: `1959, 1963, 1963, 2018, 2020, 2022`, và cũng là **lượt trượt duy nhất** của E0 5M trong 80 lượt thử đa seed ở `seed = 1, x = 2018`): đây là đoạn chuyển tiếp hố nhảy kèm quái di chuyển ở nửa sau màn `1-1`. Do khởi đầu bằng số bước NOOP ngẫu nhiên (0–30), pha di chuyển của quái bị lệch nhẹ so với quỹ đạo quen thuộc, khiến một sai lệch nhỏ về thời điểm nhảy dẫn tới rơi hố hoặc chạm quái.
- **Cụm `x ≈ 2471–2476` và `x ≈ 1792–1798` ở giai đoạn đầu (0,5M–1,5M bước):** xuất hiện ở E0 0,5M (`1798, 2476`) và E2 0,5M–1,5M (`1795, 1792, 2471, 2472`) — tương ứng cụm ống nước giữa màn và bậc thang/hố cuối trước cột cờ. Khi huấn luyện dài hơn (tới 2M–5M bước với lịch giảm `lr` và `ent_coef`), cả hai cụm lỗi này biến mất hoàn toàn (`E2 2M` chỉ còn 1 lỗi sớm ở `x = 679`; `E0 5M` đạt `20/20` trên `seed 2026`, `seed 7`, `seed 42`).
- **Biện pháp đã áp dụng và hiệu quả:** kết hợp `FlagBonus(5)` + `NoProgressTruncation(150)` + lịch giảm `ent_coef` về `5e-4` trên 5M bước giúp nâng tỉ lệ vượt màn từ `0,40` (mốc 0,5M định kỳ) lên **`1,00` (20/20)** trên `seed 2026` và **`0,9875`** trung bình trên 4 seed.

### 5.3 Phân tích thất bại trên màn 4-1

![Vị trí cuối của 20 lượt đánh giá B2, seed 2026](hinh/tv4-b2-xpos.png)

Trong đánh giá seed 2026 của checkpoint cuối, 19 lượt kết thúc ở cột cờ (`x=3593`). Lượt 15 dừng ở `x=2115` sau 177 bước. Vị trí cuối khoanh được đoạn cần kiểm tra. Video của script đánh giá ghi lượt chạm cờ đầu tiên, nên nguyên nhân của lượt dừng sớm chưa được xác nhận.

Checkpoint ở 2.002.944 bước đạt 20/20 với seed 2026 nhưng chỉ đạt 15/20 với seed 7. Checkpoint cuối đạt 19/20 trên seed 2026 và 20/20 trên mỗi seed 1, 7, 42, tổng **79/80**, thấp nhất **95%**. Nhóm chọn `step_002998272.pt` vì kết quả đều hơn giữa các seed. Chạy lại checkpoint cuối ở môi trường Python/PyTorch khác cho kết quả 20/20 với seed 2026.

### 5.4 Kết quả chọn checkpoint 7-1

Ở 6.995.968 bước, nhiều lượt kết thúc quanh `x=2170–2273`. Sau đoạn huấn luyện bổ sung, checkpoint `step_009998336.pt` đạt **19/20** với seed 2026, tương ứng **+10 điểm** theo công thức của đề. Lượt còn lại dừng ở `x=2170` sau 201 bước. Chạy lại seed 2026 ở môi trường Python/PyTorch khác đạt 18/20.

| Phép đánh giá | 6.995.968 bước | 9.998.336 bước |
|---|---:|---:|
| Seed 2026 | 18/20 | **19/20** |
| Bốn seed dùng để chọn checkpoint (2026, 1, 7, 42) | 69/80 | **71/80** |
| Bốn seed kiểm chứng riêng (11, 23, 57, 101) | 64/80 | **73/80** |
| Seed thấp nhất trong tám seed | 13/20 | **16/20** |

---

## 6. Phân công và đóng góp

| Thành viên | Nhiệm vụ chính | Sản phẩm & đóng góp cụ thể |
|---|---|---|
| **TV1** | Tiền xử lý & mẹo huấn luyện | Cài đặt `FrameSkip`, `GrayResize`, `ScalarizeReward`, thiết kế 3 wrapper mẹo (`StickyAction`, `FlagBonus`, `NoProgressTruncation`), 28 kiểm thử wrapper và ghi chú xử lý lỗi đường dẫn tiếng Việt (`ghi-chu/tv1.md`). |
| **TV2** | Điều phối, mạng, vòng huấn luyện & tích hợp | Cài `ActorCritic` (Nature/IMPALA), bổ sung `ent_coef_end`, `schedule_steps`, `init_from`, sửa `spawn` & dựng wheel `nes-py` cho Windows, viết `plot_curves.py`, tích hợp toàn bộ 4 nhánh lên `main` (`126 passed`), huấn luyện & đánh giá hoàn tất baseline **E0 5M (20/20)**, ghép báo cáo. |
| **TV3** | GAE, công cụ đánh giá & phân tích thất bại | Cài `compute_gae` + 12 kiểm thử ranh giới, viết `scripts/eval_seeds.py`, `scripts/plot_xpos.py`, chuẩn bị cấu hình thử nghiệm P1 (`4-1`) / P2 (`1-2`), phát hiện và sửa lỗi OmegaConf `init_from: ???`. |
| **TV4** | PPO loss/update, đánh giá và đóng gói | Cài 5 hàm PPO và kiểm thử, viết `nop-bai/dong_goi.py`, chạy E1, E2, P3, huấn luyện B2 màn 4-1 và màn cộng điểm 7-1, kiểm tra checkpoint nộp trên nhiều seed. |
