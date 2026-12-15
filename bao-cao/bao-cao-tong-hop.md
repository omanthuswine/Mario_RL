# Báo cáo đồ án cuối kỳ: Dạy Mario vượt màn bằng PPO

**Học phần:** Học tăng cường — Học kỳ 1, năm học 2026–2027  
**Nhóm 4:** Quốc Anh (TV1), Công Kiên (TV2), Hải Đăng (TV3), Trường (TV4)

---

## 1. Cài đặt

### 1.1 Tổng quan các thành phần đã cài đặt

1. **Tiền xử lý và môi trường (`mario_ppo/wrappers.py`, `mario_ppo/env.py`):**
   - `FrameSkip(skip=4)`: lặp hành động 4 khung hình, cộng dồn véc-tơ thưởng 5 chiều (`float32`), dừng sớm khi `terminated` hoặc `truncated`, và lấy cực đại theo điểm ảnh của 2 khung cuối (chống hiện tượng nhấp nháy sprite của NES, tương tự `MaxAndSkipEnv` của DQN Atari).
   - `GrayResize(84)`: chuyển RGB 240×256 sang ảnh xám 84×84 `uint8` theo độ chói (`cv2.COLOR_RGB2GRAY`) và thu nhỏ bằng `cv2.INTER_AREA` để giảm răng cưa.
   - `ScalarizeReward(weights)`: tính tích vô hướng `w · r` (trả về `float`), giữ nguyên véc-tơ gốc trong `info["vector_reward"]`.
   - **Mẹo chỉ bật khi huấn luyện (`if not eval_mode:`):** `FlagBonus` (cộng thưởng khi chạm cờ, tối đa 1 lần/lượt, tự quy đổi theo `weights[0]`), `NoProgressTruncation` (cắt lượt với `truncated=True` sau `max_no_progress_steps` bước không tăng `x_pos`, đặt ngoài `RandomNoopStart` để không tính nhầm bước NOOP đầu lượt, và vẫn bootstrap trong GAE theo Pardo et al. 2018), và `StickyAction` (tùy chọn, dùng `self.np_random` để đảm bảo tái lập). Phần `eval_mode=True` và `mario_ppo/evaluate.py` giữ nguyên hoàn toàn theo Mục 3.5.
   - **Huấn luyện trên trò chơi đã sửa lỗi va chạm (`env.fix_collision`, `mario_ppo/rom_fix.py`):** vá hai byte trên một bản sao tạm của ROM để trò chơi kiểm tra va chạm giữa Mario và kẻ địch ở mọi khung hình (Mục 5.5). Bản vá chỉ được áp dụng trong nhánh `if not eval_mode:`; mọi phép đánh giá đều chạy trò chơi gốc.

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
- **`resume` không khôi phục thống kê của `NormalizeReward` (hạn chế còn lại):** checkpoint chỉ lưu trọng số, optimizer và số bước, nên thang phần thưởng được ước lượng lại từ đầu sau mỗi lần chạy tiếp. Ảnh hưởng lên mất mát giá trị được phân tích ở Mục 3.1. Nhóm giữ nguyên mã để khớp với các checkpoint đã nộp.

### 1.3 Kết quả kiểm thử (`pytest`)

Chạy trên nhánh `main` (commit `5704e7d`, Python 3.11.9, PyTorch `2.6.0+cu124`): **137/137 bài kiểm tra đều qua** trong `31,30s`. Ngoài 5 bộ kiểm tra công khai của đề (wrapper, mạng, GAE, PPO và vòng huấn luyện–đánh giá đầu-cuối trên giả lập thật), nhóm bổ sung kiểm thử cho các wrapper mẹo và `eval_mode`, kiến trúc IMPALA, ranh giới `terminated`/`truncated` của GAE, dừng sớm theo KL, đánh giá đa seed, bản vá va chạm, cấu hình nộp và gói nộp bài.

---

## 2. Thiết lập huấn luyện

Tất cả lần chạy trong bảng dùng tập hành động `simple` (7 hành động), kiến trúc `nature`, `num_envs = 16`, `num_steps = 256` (4.096 bước/rollout), `update_epochs = 4`, `num_minibatches = 8`, `clip_eps = 0,2`, `gae_lambda = 0,95`, `lr = 2,5e-4` giảm tuyến tính và `max_grad_norm = 0,5`. Các lần chạy 2M bước dùng lịch giảm của E0 (`schedule_steps = 4.997.120`) nên dừng khi `lr` còn `1,5e-4`. Riêng 7-1 đổi lịch ở hai chặng cuối, ghi dưới bảng. Máy A: Ryzen 7 7435HS + RTX 4050 (6 GB); máy B: i9-14900HX + RTX 4070 (8 GB); máy C: RTX 5090.

| Màn | Lần chạy / Config | Khác `default.yaml` | Khởi tạo | Số bước | Thời gian | Tốc độ (sps) | Máy | `flag_rate` (seed 2026) |
|---|---|---|---|---:|---|---:|---|---:|
| **1-1** | **E0** (`configs/1-1-e0.yaml`, `step_004997120.pt`) | `weights=[1,1,2,0,0]`, `ent_coef_end=5e-4`, `flag_bonus=5`, `max_no_progress_steps=150` | Từ đầu | 4.997.120 | ~3 giờ 30 phút | ~399 | A | **1,00 (20/20)** |
| 1-1 | **E2** (`configs/1-1-tv4-e2.yaml`, ablation) | Như E0, `ent_coef_end=null` (giữ `ent_coef=0,01`), `schedule_steps=4997120` | Từ đầu | 1.998.848 | 1 giờ 22 phút | 403,8 | B | **0,95 (19/20)** |
| 1-1 | **E1** (`configs/1-1-tv4-e1.yaml`) | Đổi `gamma` từ 0,9 lên 0,99, giữ lịch lr và entropy của E0 | Từ đầu | 1.998.848 | 42 phút 57 giây | 775,6 | B | **0,95 (19/20)** |
| 1-1 | **E0, seed 2** (`nop-bai/ket-qua/1-1-e0-s2/`) | Như E0, seed 2 | Từ đầu | 1.998.848 | ~1 giờ 21 phút | 409,9 | A | **0,95 (19/20)** |
| 1-1 | **E1, seed 2** (`nop-bai/ket-qua/1-1-e1-s2/`) | Như E1, seed 2 | Từ đầu | 1.998.848 | ~1 giờ 19 phút | 422,7 | A | **0,75 (15/20)** |
| **4-1 (màn thưởng)** | **B3** (`configs/4-1-sua-va-cham.yaml`, `step_004997120.pt`) | Như B2, thêm `fix_collision=true` | `init_from` E0 `step_004997120.pt` | 4.997.120 | **[CHỜ]** | **[CHỜ]** | C | **1,00 (20/20)** |
| 4-1 | B2, bản nộp trước (`configs/4-1-tv4-b2.yaml`, `step_002998272.pt`) | Seed 2, `gamma=0,9`, `weights=[1,1,2,0,0]`, entropy `0,01 → 0,0005`, `flag_bonus=5`, `max_no_progress_steps=150` | `init_from` E0 `step_004997120.pt` | 2.998.272 | 34 phút 28 giây | ~1.450 | C | **0,95 (19/20)** |
| **7-1 (cộng điểm)** | `step_009998336.pt`, cấu hình lưu trong `nop-bai/ket-qua/7-1/` | Seed 1, cùng tiền xử lý và phần thưởng với B2, `gamma=0,9` ở ba đoạn đầu và `gamma=0,95` ở đoạn cuối | `init_from` E0, sau đó `resume` trên 7-1 | 9.998.336 | 2 giờ 3 phút 28 giây | ~1.350 | C | **0,95 (19/20)** |
| 7-1 | 7-1 VC, thí nghiệm (`configs/7-1-sua-va-cham.yaml`) | Như B3, seed 1 | `init_from` B3 | 9.998.336 | **[CHỜ]** | **[CHỜ]** | C | 0,70 (14/20) |

E0 được chạy thành ba đoạn, nối tiếp bằng `resume` ở 3.502.080 và 4.001.792 bước. B2 chỉ nạp trọng số từ E0 đã học 4.997.120 bước trên 1-1. Optimizer và bộ đếm bước được tạo mới. B2 học 732 rollout trên 4-1, dưới giới hạn 10 triệu bước của đề. B3, checkpoint 4-1 được nộp, giữ nguyên cấu hình B2, chỉ thêm `fix_collision` và tăng ngân sách lên 1.220 rollout vì màn khó hơn khi mọi va chạm đều được tính. B3 và 7-1 VC (khởi tạo từ B3, tức chuỗi chuyển giao 1-1 → 4-1 → 7-1) đều chạy liền một mạch, không `resume`. Dữ liệu nằm trong `nop-bai/ket-qua/4-1-b2/` và `nop-bai/ket-qua/sua-va-cham/`.

Trên 7-1, lần đầu nạp trọng số E0 rồi đếm lại từ 0. Ba lần nối tiếp giữ trọng số, optimizer và số bước từ các mốc 999.424, 4.997.120 và 6.995.968 trên chính màn 7-1. Thời gian trong bảng là tổng thời gian bốn đoạn huấn luyện. Hai chặng đầu dùng lịch của E0. Hai chặng sau đặt lại lịch: chặng ba bắt đầu với `lr = 3,0e-5` và `ent_coef = 0,0010`, chặng bốn với `lr = 7,5e-5` và `ent_coef = 0,0020`. Trong mỗi chặng, `lr` giảm về 0 và `ent_coef` giảm về `0,0005`.

**Kiểm chứng độ vững E0 trên nhiều seed (`scripts/eval_seeds.py --seeds 1 7 42`, 20 lượt/seed):** `seed 1 = 0,95` (19/20), `seed 7 = 1,00` (20/20), `seed 42 = 1,00` (20/20). Gộp với seed 2026 được **79/80 lượt chạm cờ** trên 4 seed (`min = 0,95`, `mean = 0,9875`).

---

## 3. Đường cong học

### 3.1 Màn 1-1 — Baseline E0 (5 triệu bước)

![Đường cong học E0 trên màn 1-1](hinh/e0-1-1.png)

- **Lợi tức (`ep_return`):** tăng nhanh từ `13,34` ở rollout đầu lên `105,05` tại 2,0M bước và dao động trong khoảng `105,6–107,2` từ 4,8M đến 5,0M bước.
- **Vị trí x (`x_pos`):** tăng từ `509,4` lên `3105,7` tại 2,0M bước và trung bình `3125` trong giai đoạn 3M–5M bước (cột cờ ở `x = 3161`).
- **Tỉ lệ chạm cờ (`flag_rate`):** tăng từ `0,0` lên `0,95` (100 lượt huấn luyện gần nhất) ở 2,0M bước và `0,95–1,00` từ 4,8M đến 5,0M bước. Trên đánh giá định kỳ 5 lượt, E0 đạt `2/5` ở 0,5M và giữ **5/5 (1,00)** liên tục ở mọi mốc từ 1,0M đến 5,0M bước.
- **Entropy:** giảm mượt từ `1,938` xuống `0,543` tại 2,0M bước và `0,339` ở 5,0M bước, cho thấy chính sách chuyển dần từ khám phá sang khai thác ổn định mà không bị sụp entropy sớm.
- **`approx_kl` và tỉ lệ cắt (`clipfrac`):** trong toàn lần chạy 5M bước, `approx_kl` trung bình `0,0058` (lớn nhất `0,0363`, dưới ngưỡng cảnh báo `0,05`); `clipfrac` trung bình `0,0643` (lớn nhất `0,1513`) và tiến dần về `0` ở cuối chạy khi `lr → 0`. Chính sách không có bước cập nhật quá lớn.
- **Mất mát giá trị:** tăng vọt ngay sau hai lần `resume`, từ `0,007` lên `0,24` ở 3,50M và từ `0,40` lên `2,43` ở 4,00M bước, rồi giảm dần còn `0,18`. Thời điểm trùng với lúc thống kê của `NormalizeReward` bị đặt lại (Mục 1.2), nên critic phải học lại theo thang phần thưởng mới. Đây là cách giải thích hợp lý nhất, nhóm chưa chạy đối chứng không ngắt. Tỉ lệ chạm cờ định kỳ vẫn giữ 5/5.

### 3.2 Màn thưởng 4-1

**[CHỜ `progress.csv` của B3: thay hình và đoạn nhận xét dưới đây (đang là của B2) bằng đường cong của B3.]**

![Đường cong học B2 trên màn 4-1](hinh/tv4-b2-4-1.png)

Lợi tức trung bình tăng từ 14,10 lên 120,77, vị trí cuối trung bình tăng từ 530,2 lên 3.578,2, tỷ lệ chạm cờ trong nhóm lượt huấn luyện gần nhất tăng từ 0 lên 0,99. Entropy giảm từ 0,606 xuống 0,306. `approx_kl` cao nhất là 0,0363 ở rollout đầu. `approx_kl` và `clipfrac` cùng giảm về gần 0 khi lịch giảm tốc độ học tiến tới cuối lần chạy.

### 3.3 Màn cộng điểm 7-1

![Đường cong học trên màn 7-1](hinh/tv4-7-1.png)

Từ rollout đầu đến cuối, lợi tức trung bình tăng từ 14,59 lên 94,37, vị trí cuối từ 542,5 lên 2.788,9 và tỷ lệ chạm cờ khi học từ 0 lên 0,91. Entropy cuối là 0,429. `approx_kl` cao nhất là 0,0637 ở rollout đầu. `approx_kl` và `clipfrac` nhích lên khi đặt lại lịch tốc độ học ở hai lần nối tiếp cuối, rồi giảm gần 0 ở cuối lần chạy. Mất mát giá trị cũng tăng sau mỗi lần `resume` (ví dụ `0,13 → 0,57` ở 7,0M bước), giống E0.

---

## 4. Thí nghiệm so sánh

### 4.1 Thí nghiệm E2: Giữ cố định hệ số entropy (`ent_coef = 0,01`) so với lịch giảm tuyến tính (E0)

- **Giả thuyết:** Giữ cố định `ent_coef = 0,01` (`ent_coef_end: null`) giúp duy trì khám phá lâu hơn, nhưng có thể làm chính sách hội tụ chậm hơn và ít dứt khoát hơn lịch giảm tuyến tính của E0 (`0,01 → 0,0005` trên `schedule_steps = 4.997.120`).
- **Thiết lập:** Giữ nguyên toàn bộ siêu tham số, phần thưởng, mẹo và `seed = 1` của E0 trên màn `1-1`, **chỉ đổi duy nhất `ent_coef_end: null`**, so sánh trực tiếp tại mốc **1.998.848 bước** (tại mốc này `ent_coef` của E0 đã giảm xuống `0,0062`, còn E2 giữ `0,01`).

![Đường cong học E0 và E2 trên màn 1-1, cùng 1.998.848 bước](hinh/tv4-e0-e2.png)

| Chỉ số tại mốc 1.998.848 bước | E0 (`ent_coef`: 0,01 → 0,0062) | E2 (`ent_coef` cố định 0,01) |
|---|---:|---:|
| `ep_return` (100 lượt train cuối) | 105,05 | 104,98 |
| `x_pos` trung bình (train) | 3105,7 | 3103,9 |
| `flag_rate` (train 100 lượt cuối) | 0,95 | 0,95 |
| Đánh giá định kỳ 5 lượt (0,5M / 1,0M / 1,5M / 2,0M) | 2/5 → **5/5** → 5/5 → 5/5 | 2/5 → 4/5 → **5/5** → 5/5 |
| Entropy cuối đoạn 2M | **0,5427** | 0,6425 |
| `approx_kl` trung bình (max) | 0,00835 (0,0363) | 0,00821 (0,0194) |
| `clipfrac` trung bình | 0,09119 | 0,09117 |
| Đánh giá Mục 4 (`seed 2026`, 20 lượt) | 20/20 * | 19/20 |
| Đánh giá bốn seed (2026, 1, 7, 42) | 77/80 * | 76/80 |

\* Đo ở checkpoint E0 gần nhất, 2.002.944 bước, nhiều hơn E2 đúng một rollout.

- **Kết luận:** Ở mốc 2 triệu bước, E0 và E2 gần như ngang nhau về lợi tức (`105,05` và `104,98`), `x_pos`, độ ổn định cập nhật và tỉ lệ chạm cờ trên bốn seed (`77/80` và `76/80`). Khác biệt rõ nhất là entropy: E0 còn `0,543`, E2 còn `0,643`, đúng với dự đoán rằng lịch giảm làm chính sách dứt khoát hơn. Việc E0 đạt 5/5 định kỳ sớm hơn một mốc chỉ dựa trên 5 lượt nên chưa đủ để kết luận về tốc độ hội tụ. Thí nghiệm dùng một seed huấn luyện và dừng ở 2M bước, khi `ent_coef` của E0 mới giảm còn `0,0062`, nên chưa trả lời được lịch giảm có lợi hay không ở giai đoạn sau.

### 4.2 Thí nghiệm E1: Hệ số chiết khấu `γ = 0,99` so với `γ = 0,9` (E0)

- **Giả thuyết:** Sau `FrameSkip(4)` (~1/15 giây/bước), `γ = 0,9` cho chân trời hiệu dụng 10 bước (~0,67 giây), tập trung vào né chướng ngại vật tức thời với phương sai mục tiêu critic thấp. Tăng lên `γ = 0,99` (chân trời 100 bước ≈ 6,7 giây) giúp nhìn xa hơn nhưng dễ làm tăng phương sai lợi tức (`value_loss` lớn hơn) và chậm hội tụ trong 2 triệu bước đầu.
- **Thiết lập:** Mỗi cấu hình chạy từ đầu với hai seed huấn luyện 1 và 2, so tại mốc 1.998.848 bước. E1 chỉ đổi `algo.gamma` thành 0,99. Lịch giảm lr và entropy của cả hai dùng `schedule_steps = 4.997.120`. Gamma được dùng trong cả GAE và chuẩn hóa phần thưởng. Lợi tức trong bảng được ghi trước bước chuẩn hóa.

![Đường cong E0 và E1, trung bình hai seed huấn luyện, dải mờ là min–max](hinh/e0-e1-2seed.png)

| Chỉ số tại mốc 1.998.848 bước | E0, seed 1 | E0, seed 2 | E1, seed 1 | E1, seed 2 |
|---|---:|---:|---:|---:|
| Lợi tức trung bình 100 lượt cuối | 105,05 | 106,13 | 104,52 | 101,74 |
| Vị trí cuối trung bình 100 lượt | 3.105,7 | 3.134,3 | 3.097,1 | 3.020,5 |
| Tỷ lệ chạm cờ khi huấn luyện | 0,95 | 0,97 | 0,93 | 0,90 |
| Entropy cuối đoạn | 0,543 | 0,613 | 0,731 | 0,888 |
| Mất mát giá trị trung bình | 0,108 | 0,118 | 0,089 | 0,105 |
| Đánh giá Mục 4 (seed 2026) | 20/20 * | 19/20 | 19/20 | 15/20 |
| Đánh giá bốn seed (2026, 1, 7, 42) | 77/80 * | 78/80 | 72/80 | 61/80 |

\* Đo ở checkpoint 2.002.944 bước như Mục 4.1.

- **Kết luận:** Với ngân sách 2 triệu bước, `γ = 0,9` tốt hơn ở cả hai seed huấn luyện: E0 chạm cờ **155/160** lượt (97%), E1 chạm cờ **133/160** lượt (83%). E1 học chậm hơn ở đoạn đầu và entropy cuối đoạn cao hơn, khớp với dự đoán hội tụ chậm. Dự đoán mất mát giá trị lớn hơn thì không đúng, vì phần thưởng được chuẩn hóa theo chính `γ` nên hai giá trị này không cùng thang. Khoảng cách giữa hai seed của E1 khá lớn, và kết quả chưa cho biết E1 có đuổi kịp khi chạy tới 5M bước hay không.

---

## 5. Phân tích thất bại

### 5.1 Phương pháp

`scripts/plot_xpos.py` vẽ histogram vị trí `x` cuối lượt từ các tệp JSON đánh giá theo giao thức Mục 4. Vì JSON không ghi `flag_get` theo từng lượt, biểu đồ gồm mọi lượt; các cụm `x < 3161` trên 1-1 là vùng kết thúc sớm. Nguyên nhân của từng cụm được xác nhận bằng cách chạy lại đúng lượt đó và xem khung hình hoặc RAM.

![Phân bố vị trí x cuối lượt trên màn 1-1 qua các mốc E2 và E0 đa seed](hinh/xpos-1-1.png)

### 5.2 Kết quả phân tích trên màn 1-1

Tổng hợp từ 4 mốc checkpoint của E2 (`seed 2026`, 80 lượt) và E0 5M đa seed (`seeds 1, 7, 42`, 60 lượt):

- **Cụm chính ở `x ≈ 1959–2022`** gồm 6 lượt của E2 ở các mốc 0,5M–1,5M (`1959, 1963, 1963, 2018, 2020, 2022`) và **lượt trượt duy nhất** của E0 5M trong 80 lượt đa seed (`seed = 1, x = 2018`). Đoạn này là mặt đất bằng với một nhóm Goomba đi liền nhau, không có hố. Nhóm chạy lại đúng lượt trượt của E0 và xem khung hình: Mario giẫm một con, đáp xuống giữa các con còn lại rồi chạm con phía trước (Hình 7). Số bước NOOP đầu lượt làm lệch vị trí của nhóm Goomba, nên cùng một nhịp nhảy có lượt qua, có lượt không.

![Lượt trượt của E0 5M trên màn 1-1, seed 1: sáu khung hình trong một giây cuối, từ trái sang phải](hinh/that-bai-1-1-e0.png)

- **Cụm `x ≈ 1792–1798`** (E0 0,5M: `1798`; E2: `1795, 1792`) cũng là chạm cặp Goomba trên mặt đất. **Cụm `x ≈ 2471–2476`** (E0 0,5M: `2476`; E2: `2471, 2472`) là hố giữa hai bậc thang. Ở E2 2M, cụm Goomba vẫn còn trên seed 1, 7, 42 (`1788, 1796`). Ở E0 5M, cả hai cụm không còn xuất hiện trong 80 lượt.
- **Nhóm đã thử gì:** huấn luyện dài hơn. Trên cùng bốn seed, E0 tăng từ `77/80` ở 2M lên `79/80` ở 5M bước. `FlagBonus(5)` và `NoProgressTruncation(150)` được bật trong mọi lần chạy 1-1, nên nhóm chưa tách được đóng góp riêng của từng mẹo.

### 5.3 Phân tích thất bại trên màn 4-1

B2, checkpoint nộp trước đây, đạt 79/80 lượt trên bốn seed của trò chơi gốc; lượt trượt duy nhất (seed 2026, lượt 15) dừng ở `x = 2115`, sát một ống có cây ăn thịt. Đánh giá lại trên trò chơi đã sửa lỗi va chạm (Mục 5.5), B2 chỉ còn **1/80**, và cả 79 lượt thất bại đều dừng ở cây ăn thịt đầu tiên (`x = 1854`). Như vậy tỉ lệ chạm cờ cao của B2 chủ yếu đến từ lỗi của trò chơi chứ không phải từ một chính sách né cây. Checkpoint thay thế B3 đạt 80/80 trên cả hai phiên bản, nên không còn lượt thất bại để phân tích trên 4-1.

### 5.4 Chọn checkpoint và phân tích thất bại trên màn 7-1

Ở 6.995.968 bước, nhiều lượt kết thúc quanh `x=2170–2273`. Sau đoạn huấn luyện bổ sung, checkpoint `step_009998336.pt` đạt **19/20** với seed 2026, tương ứng **+10 điểm** theo công thức của đề. Lượt còn lại dừng ở `x=2170` sau 201 bước. Chạy lại seed 2026 ở môi trường Python/PyTorch khác đạt 18/20.

| Phép đánh giá | 6.995.968 bước | 9.998.336 bước |
|---|---:|---:|
| Seed 2026 | 18/20 | **19/20** |
| Bốn seed dùng để chọn checkpoint (2026, 1, 7, 42) | 69/80 | **71/80** |
| Bốn seed kiểm chứng riêng (11, 23, 57, 101) | 64/80 | **73/80** |
| Seed thấp nhất trong tám seed | 13/20 | **16/20** |

Trong 160 lượt của checkpoint cuối có 16 lượt trượt, 12 lượt dừng ở `x = 2167–2197`. Đây là chỗ có hai Hammer Bros đứng dưới và trên một hàng gạch. Nhóm dựng lại 6 lượt trượt (2 lượt khi chạy lại seed 2026, 4 lượt trong 40 lượt chạy thêm), cả 6 đều chết vì Hammer Bros, trong đó một lượt ở cặp đứng trước đó (`x = 1376`). Trong 4 lượt, Mario nhảy dưới hàng gạch, đầu chạm gạch nên rơi sớm xuống kẻ địch (Hình 8). Hammer Bros di chuyển và ném búa thất thường, nên nhịp nhảy quen thuộc không đủ ở đoạn này. Hướng thử tiếp theo là cho một phần lượt huấn luyện bắt đầu gần `x = 2100`.

![Lượt trượt trên màn 7-1 ở cặp Hammer Bros: sáu khung hình trong một giây cuối, từ trái sang phải](hinh/that-bai-7-1.png)

### 5.5 Lỗi bỏ sót va chạm của trò chơi và huấn luyện lại

**Hiện tượng.** Video đánh giá trên 4-1 và 7-1 cho thấy Mario nhiều lần đi xuyên Bullet Bill hoặc cây ăn thịt mà không mất mạng. Nhóm ghi RAM từng khung hình của 24 lượt 7-1 và so hộp va chạm (bounding box) của Mario với hộp của kẻ địch: cả 22 lần hai hộp chồng nhau mà không bị tính đều chỉ kéo dài đúng một khung hình, và khung hình đó luôn có bộ đếm khung lẻ.

**Nguyên nhân.** Thủ tục `PlayerEnemyCollision` tại địa chỉ `$D853` của ROM mở đầu bằng `LDA FrameCounter; LSR A; BCS NoPECol` (mã máy `A5 09 4A B0 F4`), tức là bỏ qua kiểm tra va chạm Mario–kẻ địch ở mọi khung hình lẻ. Đây là hành vi có sẵn của trò chơi gốc, có lẽ để giảm tải cho CPU, không phải lỗi trong mã của nhóm. Khi Mario và kẻ địch di chuyển nhanh ngược chiều, một lần chồng hộp chỉ kéo dài một khung lẻ bị bỏ qua hoàn toàn, và chính sách PPO đã học khai thác điều này.

**Kiểm chứng.** Phát lại đúng chuỗi nút bấm của 24 lượt trên trò chơi gốc tái tạo y hệt các quỹ đạo đã ghi. Trên ROM thay lệnh `BCS` bằng hai lệnh `NOP` (`B0 F4 → EA EA`), Mario mất mạng ngay ở khung hình kế tiếp sau lần chạm (lượt 20) hoặc vài khung hình sau đó (lượt 4, 8, 17).

**Cách sửa và tính hợp lệ.** Khi `env.fix_collision: true`, `mario_ppo/rom_fix.py` sao ROM đã cài ra một thư mục tạm, kiểm tra đúng 5 byte gốc rồi mới vá 2 byte, nạp vào trình giả lập và xóa bản sao. Thao tác chỉ chạy trong nhánh `if not eval_mode:` của `make_env`. Vì vậy giao thức Mục 4 vẫn chấm trên trò chơi gốc, `evaluate.py` không đổi, và đầu vào của mạng vẫn chỉ là khung hình. `tests/test_rom_fix.py` kiểm tra rằng chỉ hai byte thay đổi, bản vá không được áp dụng khi `eval_mode=True`, và hàm nạp ROM của thư viện được khôi phục sau khi tạo môi trường. Để đánh giá trên trò chơi đã sửa, `scripts/eval_seeds.py` có thêm tùy chọn `--fixed-game`; đây chỉ là phép đo phụ.

**Kết quả.** Mỗi ô là số lượt chạm cờ trên 80 lượt (20 lượt cho mỗi seed 2026, 1, 7, 42):

| Checkpoint | Trò chơi gốc | Trò chơi đã sửa | Vị trí thất bại chính trên trò chơi đã sửa |
|---|---:|---:|---|
| E0, 1-1 | 79/80 | 79/80 | Không phụ thuộc lỗi |
| B2, 4-1 (nộp trước) | 79/80 | 1/80 | Cây ăn thịt, `x = 1854` |
| 7-1 đang nộp | 71/80 | 3/80 | Chủ yếu cây ăn thịt, `x ≈ 1755` |
| **B3, 4-1 (nộp)** | **80/80** | **80/80** | Không có lượt thất bại |
| 7-1 VC | 62/80 | 66/80 | Hammer Bros, `x ≈ 1378` và `x ≈ 2161` |

Các số B3 và 7-1 VC đo trên máy huấn luyện và được đo lại độc lập trên máy thứ hai: B3 cho kết quả giống hệt, 7-1 VC lệch không quá 2 lượt mỗi cột.

![Hộp va chạm tại cây ăn thịt đầu tiên của 4-1 trên trò chơi đã sửa; xanh lá: Mario, đỏ: cây. (a) B2 mất mạng ngay khi hai hộp tiếp xúc; (b), (c) B3 vượt qua, hộp cách nhau 6 và 9 px](hinh/va-cham-4-1.png)

Hình trên cũng giải thích vì sao B3 trông như chạm vào cây: hộp va chạm của cây ăn thịt chỉ phủ phần dưới của đầu cây, nên hình của Mario có thể chồng lên miệng cây mà hai hộp vẫn cách nhau. Trong suốt lượt, khoảng cách nhỏ nhất giữa hai hộp là 5 px. B3 tối ưu đúng theo quy tắc va chạm của trò chơi, không cần lỗi bỏ sót.

**Thảo luận và lựa chọn nộp.** Huấn luyện trên phiên bản chặt hơn không làm giảm kết quả trên trò chơi gốc: B3 tăng từ 79/80 lên 80/80. Trên 7-1, chính sách học lại không còn chết ở cây ăn thịt, nhưng chưa vượt được hai cặp Hammer Bros vốn là điểm yếu ở Mục 5.4. Vì vậy 7-1 VC đạt 14/20 ở seed 2026, thấp hơn checkpoint 7-1 hiện nộp (19/20). Nhóm nộp B3 cho 4-1, và giữ checkpoint 7-1 cũ vì giao thức chấm dùng trò chơi gốc, đồng thời nêu rõ hạn chế: checkpoint 7-1 này phụ thuộc vào lỗi va chạm. **[CHỜ kết quả 7-1 VC seed 2.]**

---

## 6. Phân công và đóng góp

| Thành viên | Nhiệm vụ chính | Sản phẩm & đóng góp cụ thể |
|---|---|---|
| **Quốc Anh** (TV1) | Tiền xử lý & mẹo huấn luyện | Cài đặt `FrameSkip`, `GrayResize`, `ScalarizeReward`, thiết kế 3 wrapper mẹo (`StickyAction`, `FlagBonus`, `NoProgressTruncation`), kiểm thử cho các wrapper mẹo và cách xử lý lỗi đường dẫn tiếng Việt. |
| **Công Kiên** (TV2) | Điều phối, mạng, vòng huấn luyện & tích hợp | Cài `ActorCritic` (Nature/IMPALA), bổ sung `ent_coef_end`, `schedule_steps`, `init_from`, sửa `spawn` & dựng wheel `nes-py` cho Windows, viết `plot_curves.py`, tích hợp toàn bộ 4 nhánh lên `main`, phát hiện và chứng minh lỗi bỏ sót va chạm, viết bản vá `rom_fix.py` và quy trình huấn luyện lại, huấn luyện & đánh giá baseline **E0 5M (20/20)**, chạy E0 và E1 với seed 2, ghép báo cáo. |
| **Hải Đăng** (TV3) | GAE, công cụ đánh giá & phân tích thất bại | Cài `compute_gae` và kiểm thử ranh giới lượt, viết `scripts/eval_seeds.py`, `scripts/plot_xpos.py`, chuẩn bị cấu hình thử nghiệm P1 (`4-1`) / P2 (`1-2`), phát hiện và sửa lỗi OmegaConf `init_from: ???`. |
| **Trường** (TV4) | PPO loss/update, đánh giá và đóng gói | Cài 5 hàm PPO và kiểm thử, viết `nop-bai/dong_goi.py`, chạy E1, E2, P3, huấn luyện B2 màn 4-1 và màn cộng điểm 7-1, huấn luyện lại B3 và 7-1 VC trên trò chơi đã sửa, kiểm tra checkpoint nộp trên nhiều seed. |
