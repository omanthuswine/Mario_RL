# PPO và các thí nghiệm TV4

## Cài đặt

Policy loss lấy âm của `mean(min(ratio * A, clamp(ratio, 1-eps, 1+eps) * A))`. Value loss dùng MSE, không nhân 1/2; khi bật cắt giá trị thì lấy sai số lớn hơn giữa dự đoán thường và dự đoán đã cắt. Loss tổng cộng thêm `vf_coef * value_loss` và trừ `ent_coef * entropy`.

Lợi thế được chuẩn hóa theo từng minibatch bằng độ lệch chuẩn tổng thể, cộng `1e-8` ở mẫu số. Returns giữ nguyên. Mỗi epoch xáo lại dữ liệu, cập nhật từng minibatch và cắt chuẩn gradient ở 0.5. Dừng sau epoch nếu KL trung bình vượt `target_kl`.

GAE dùng giá trị quan sát cuối khi truncation, đồng thời ngắt truy hồi sang lượt mới. Terminal không bootstrap và được ưu tiên khi cả hai cờ cùng bật.

Kết quả `pytest -q`: **128 passed**. Bộ kiểm tra gồm ví dụ tính tay, gradient, chuẩn hóa lợi thế, ranh giới lượt, dừng theo KL và pipeline trên giả lập thật. Cấu hình E1 và E2 được kiểm tra để giữ các lựa chọn còn lại của E0.

| Nhóm kiểm tra | Số ca đạt |
|---|---:|
| Wrapper và mẹo huấn luyện | 10 |
| Mạng Nature-CNN, IMPALA-CNN | 11 |
| GAE và ranh giới lượt | 12 |
| Mất mát và cập nhật PPO | 19 |
| Vòng huấn luyện và pipeline | 10 |
| Đánh giá nhiều seed và biểu đồ x | 30 |
| Cấu hình thí nghiệm TV3, TV4 | 17 |
| Kiểm tra và đóng gói bài nộp | 19 |
| **Tổng** | **128** |

## E2: giữ hệ số entropy 0.01

Giả thuyết: hệ số entropy cố định giúp duy trì khám phá, nhưng có thể làm chính sách ổn định chậm hơn lịch giảm của E0.

E2 giữ các lựa chọn của E0, đổi `ent_coef_end` thành `null` và chạy 488 rollout, tương đương **1.998.848 bước**. `schedule_steps=4997120` giữ cùng lịch lr trên đoạn so sánh. Tại cuối đoạn này, hệ số entropy của E0 theo cấu hình là 0.0062, còn E2 là 0.01.

| Thiết lập | Giá trị |
|---|---|
| Màn, seed, khởi tạo | 1-1, seed 1, từ đầu |
| Môi trường × bước mỗi rollout | 16 × 256 |
| Epoch, minibatch, clip | 4, 8, 0.2 |
| Gamma, lambda, lr đầu | 0.9, 0.95, 2.5e-4 |
| Trọng số phần thưởng | [1, 1, 2, 0, 0] |
| Thưởng cờ, ngưỡng không tiến | 5, 150 bước |
| Phần cứng | i9-14900HX, RAM 32 GB, RTX 4070 Laptop 8 GB |
| Thư viện chính | Python 3.12, PyTorch 2.6.0+cu124, NumPy 1.26.4 |
| Thời gian, tốc độ toàn lần chạy | 1 giờ 22 phút 30 giây, 403.8 bước/giây |

Thời gian trên tính cả khởi tạo, đánh giá định kỳ và ghi video.

| Bước checkpoint | Định kỳ 5 lượt | Seed 2026, 20 lượt | x cuối trung bình |
|---|---|---|---|
| 503.808 | 2/5 | 16/20 | 2.972,25 |
| 1.003.520 | 4/5 | 16/20 | 2.891,60 |
| 1.503.232 | 5/5 | 16/20 | 2.873,80 |
| 1.998.848 | 5/5 | **19/20** | **3.036,90** |

Bản cuối đạt flag_rate **0.95**, vượt ngưỡng 0.8 của màn 1-1. Đánh giá dùng nguyên script của đề với 20 lượt, seed 2026. Chạy lại bản cuối trong môi trường Python mới trên cùng máy cho kết quả từng lượt khớp hoàn toàn. JSON đánh giá ở `nop-bai/ket-qua/1-1-e2/`.

Ba seed đánh giá bổ sung 1, 7, 42 lần lượt đạt 19/20, 18/20 và 20/20. Tính cùng seed 2026 là **76/80 lượt**, tỷ lệ thấp nhất trên bốn seed là **0.90**. E2 có thể dùng làm checkpoint dự phòng 1-1.

## Đường cong học

Hình `hinh/tv4-e2.png` dùng trung bình trượt 5 lần cập nhật. Các giá trị sau lấy từ log chưa làm trơn:

- **Lợi tức:** từ 13.33 ở rollout đầu lên 104.98 ở cuối. Tăng rõ trong khoảng 0.2–0.5 triệu bước, sau đó dao động quanh mức cao.
- **Vị trí x:** từ 509.4 lên 3103.9. Từ khoảng 0.8 triệu bước, trung bình đã gần cuối màn; vẫn có các lượt dừng sớm.
- **Chạm cờ:** từ 0 lên 0.95 trong 100 lượt huấn luyện cuối. Ba checkpoint đầu cùng đạt 16/20 ở seed 2026, bản cuối tăng lên 19/20.
- **Entropy:** từ 1.93861 xuống 0.64253, thấp nhất 0.48114. Hệ số cố định không làm entropy của chính sách cố định; chính sách vẫn tập trung dần vào các hành động đã học.
- **approxKL:** trung bình 0.00821, lớn nhất 0.01943, dưới mức cảnh báo 0.05 của nhóm.
- **Tỷ lệ cắt:** trung bình 0.09117, dao động 0.01099–0.14294. Một phần mẫu nằm ngoài biên ratio 0.8–1.2.

## E1: gamma 0.99

Giả thuyết: gamma cao hơn có thể giữ tín hiệu phần thưởng xa tốt hơn, nhưng cũng làm thay đổi bài toán ước lượng giá trị. E1 dùng `configs/1-1-tv4-e1.yaml`, seed huấn luyện 1, khởi tạo từ đầu ở commit `318458e`. Trên đoạn đối chứng 1.998.848 bước, E1 giữ thiết lập E0 và chỉ đổi gamma từ 0.9 thành 0.99; lịch lr và hệ số entropy vẫn tính theo 4.997.120 bước.

Trong mã hiện tại, gamma được dùng cho cả GAE và `NormalizeReward`. Lợi tức trong log lấy từ `RecordEpisodeStatistics` trước bước chuẩn hóa phần thưởng, nên các đường return vẫn cùng đơn vị. Thí nghiệm này chưa tách riêng hai tác động của gamma.

E1 hoàn thành 488 rollout, 15.616 bước gradient trên cùng máy và bộ thư viện như E2. Thời gian cả lần chạy **42 phút 57 giây**, tốc độ **775.6 bước/giây**, tính cả đánh giá định kỳ và ghi video.

Return tăng từ 13.338 lên 104.515, x từ 509.4 lên 3097.1; tỷ lệ chạm cờ trong 100 lượt huấn luyện cuối là 0.93. Entropy giảm từ 1.93803 xuống 0.73136, thấp nhất 0.72171. KL lớn nhất 0.01418, không vượt mức cảnh báo 0.05; tỷ lệ cắt trung bình 0.09883. Value loss từ 1.59467 xuống 0.00499. Không có chỉ số NaN hay vô hạn trong log.

| Bước checkpoint | Định kỳ 5 lượt | Seed 2026, 20 lượt | x cuối trung bình |
|---|---|---|---|
| 503.808 | 0/5 | 6/20 | 2.356,60 |
| 1.003.520 | 2/5 | 14/20 | 2.792,10 |
| 1.503.232 | 3/5 | **20/20** | **3.161,00** |
| 1.998.848 | 5/5 | **19/20** | **3.141,05** |

Checkpoint cuối vượt ngưỡng 0.8 của màn 1-1. Đã chạy lại bằng mã tách từ commit `318458e` và môi trường Python kiểm tra độc lập; mọi chỉ số cùng dữ liệu của 20 lượt đều khớp. Cả bốn checkpoint đã qua đối chiếu cấu hình, log, JSON và video bằng công cụ đóng gói. Dữ liệu ở `nop-bai/ket-qua/1-1-e1/`.

Checkpoint 1.503.232 đạt 20/20 với seed 2026 nhưng chỉ đạt 15/20, 16/20 và 19/20 trên các seed đánh giá 1, 7, 42. Tính cùng seed 2026 là 70/80 lượt, thấp nhất 0.75. Vì vậy không chọn checkpoint chỉ dựa vào điểm cao nhất ở một seed.

Checkpoint cuối đạt 16/20, 17/20 và 20/20 ở ba seed bổ sung, tổng cộng **72/80 lượt** trên cả bốn seed. Tỷ lệ thấp nhất **0.80** vừa bằng ngưỡng yêu cầu, còn biên an toàn thấp hơn E2 và E0.

## So sánh E0, E1 và E2 trên cùng ngân sách

Log E0 lấy từ bản phát hành `E0` của repo, đã kiểm tra SHA-256. Chỉ lấy 488 rollout đầu đến đúng bước 1.998.848 để ghép với E1 và E2; mỗi dòng của ba log có cùng `global_step`. Hình làm trơn 5 lần cập nhật, bảng dùng số liệu chưa làm trơn.

![E0, E1 và E2 trên cùng đoạn bước](hinh/tv4-e0-e1-e2.png)

| Chỉ số | E0 | E1 | E2 |
|---|---:|---:|---:|
| Return cuối đoạn, TB 100 lượt | 105.054 | 104.515 | 104.976 |
| x cuối đoạn, TB 100 lượt | 3105.7 | 3097.1 | 3103.9 |
| Chạm cờ khi huấn luyện | 0.95 | 0.93 | 0.95 |
| Entropy cuối đoạn | 0.54272 | 0.73136 | 0.64253 |
| Hệ số entropy dùng ở lần cập nhật cuối đoạn | 0.006208 | 0.006208 | 0.01 |
| lr dùng ở lần cập nhật cuối đoạn | 0.0001502049 | 0.0001502049 | 0.0001502049 |
| approxKL trung bình | 0.008347 | 0.008047 | 0.008212 |
| approxKL lớn nhất | 0.03630 | 0.01418 | 0.01943 |
| Tỷ lệ cắt trung bình | 0.091193 | 0.098835 | 0.091175 |

Trong đoạn gần 2 triệu bước, E0 và E2 có return, x và tỷ lệ chạm cờ gần nhau. E0 có entropy thấp hơn ở cuối đoạn, còn E2 giữ mức khám phá cao hơn. Chưa thấy lợi ích rõ về tỷ lệ thắng khi giữ hệ số cố định. Đây là kết quả một seed huấn luyện trên hai máy, cần thêm seed để đánh giá độ ổn định của chênh lệch.

E1 tăng return, x và tỷ lệ chạm cờ chậm hơn E0 ở đoạn đầu, sau đó tiến gần mức của đối chứng. Entropy cuối đoạn của E1 cao nhất trong ba cấu hình. Chưa thấy lợi ích rõ của gamma 0.99 ở ngân sách này; cần thêm seed huấn luyện trước khi kết luận về độ ổn định.

Đánh giá định kỳ E0 ở bước 2.002.944 nằm sau đoạn so sánh một rollout, nên không coi đó là đúng mốc cuối của E2. Bản E0 5 triệu bước đạt 20/20 là kết quả ở ngân sách lớn hơn; không dùng điểm này để quy toàn bộ chênh lệch cho lịch entropy.

Checkpoint E0 5 triệu bước đã được nạp và đánh giá lại bằng mã hiện tại trên máy TV4: 20/20, toàn bộ x_pos, steps và noop_steps khớp JSON của nhóm. Dữ liệu ba seed bổ sung trong repo có 59/60 lượt thắng; gộp cùng seed 2026 là 79/80, tương đương 0.9875.

## Độ ổn định các checkpoint 1-1

Bảng dùng để chọn checkpoint, với số bước huấn luyện ghi riêng; không dùng chênh lệch giữa E0 5 triệu bước và các bản ngắn hơn để kết luận về từng siêu tham số. Kết quả E0 lấy từ nhóm, đã kiểm tra lại seed 2026 trên máy TV4.

| Checkpoint | Bước huấn luyện | Seed 2026 | Seed 1 | Seed 7 | Seed 42 | Thấp nhất |
|---|---:|---:|---:|---:|---:|---:|
| E0 cuối | 4.997.120 | 20/20 | 19/20 | 20/20 | 20/20 | 0.95 |
| E1 trung gian | 1.503.232 | 20/20 | 15/20 | 16/20 | 19/20 | 0.75 |
| E1 cuối | 1.998.848 | 19/20 | 16/20 | 17/20 | 20/20 | 0.80 |
| E2 cuối | 1.998.848 | 19/20 | 19/20 | 18/20 | 20/20 | 0.90 |

E0 vẫn là lựa chọn nộp 1-1; E2 là bản dự phòng. Các seed ở bảng là seed đánh giá của checkpoint huấn luyện với seed 1, chưa thay thế lần huấn luyện bằng seed thứ hai.

## P3: thăm dò màn 3-3

Dùng `configs/3-3-tv4-p3.yaml`, seed 1, khởi tạo trọng số từ E0 4.997.120 bước trên 1-1. `init_from` tạo optimizer mới và đếm lại bước từ 0. Đã chạy **999.424 bước trên 3-3**, gồm 244 rollout và 7.808 bước gradient; phần học trên 1-1 được ghi riêng.

Máy và thư viện như E2. Thời gian cả lần chạy là **31 phút 31.5 giây**, tốc độ **528.4 bước/giây**. Hai lần đánh giá định kỳ tại 503.808 và 999.424 bước đều đạt 0/5, các lượt kết thúc ở x=771.

| Trạng thái trên màn 3-3 | Bước học trên 3-3 | Seed 2026, 20 lượt | x cuối trung bình |
|---|---:|---:|---:|
| E0 trước học chuyển giao | 0 | 0/20 | 307.85 |
| P3 sau học chuyển giao | 999.424 | 0/20 | 771.00 |

![Đường cong P3](hinh/tv4-p3.png)

- Return tăng từ 7.188 lên 22.275 và x từ 311.8 lên 771 trong thống kê huấn luyện. Sau khoảng 0.15 triệu bước, cả hai đường gần như đi ngang; tỷ lệ chạm cờ luôn bằng 0.
- Entropy cuối là 0.52377. KL lớn nhất 0.06279 xuất hiện ở rollout đầu, sau đó không còn lần nào vượt 0.05; KL trung bình cả lần là 0.00835. Tỷ lệ cắt trung bình 0.08241.
- Value loss giảm từ 5.83855 xuống 0.00041 nhưng tác tử vẫn không vượt màn. Critic khớp tốt kết quả của hành vi hiện tại chưa đủ để chứng minh chính sách hoàn thành mục tiêu.

![Vị trí kết thúc trước và sau P3](hinh/tv4-p3-xpos.png)

Trước khi học trên 3-3, vị trí cuối của 20 lượt nằm trong khoảng 288–333. Sau P3, cả 20 lượt đều kết thúc ở x=771 sau 65 bước tác tử. Phân bố này cho thấy chính sách lặp lại cùng điểm kẹt; riêng x cuối lượt chưa xác định được nguyên nhân thất bại.

Trong video định kỳ checkpoint 503.808, đoạn 5.4–6.0 giây cho thấy Mario đáp xuống bệ thấp, không vượt lên được bệ cao kế tiếp rồi rơi xuống. Đây là quan sát từ một lượt do script chọn, chưa phải thống kê nguyên nhân của mọi lượt.

![Bệ thấp, 5.4 giây](hinh/tv4-p3-5s4.png) ![Rơi xuống, 6.0 giây](hinh/tv4-p3-6s0.png)

P3 đi xa hơn bản E0 chưa học màn này nhưng chưa đạt yêu cầu 0.8. JSON đánh giá nằm trong `nop-bai/ket-qua/3-3-p3/`.

Đã tách mã ở commit `660cf76` sang thư mục khác và chạy lại checkpoint cuối bằng môi trường Python kiểm tra độc lập. Các chỉ số, vị trí x, số bước và chuỗi NOOP của cả 20 lượt đều khớp lần đánh giá ban đầu.

## B2 trên màn thưởng 4-1

Nhóm chốt `step_002998272.pt` làm checkpoint nộp. B2 bắt đầu từ trọng số E0 4.997.120 bước, dùng seed huấn luyện 2 và chạy 2.998.272 bước trên 4-1. Kết quả chính thức với seed 2026 là **19/20**. Các seed 1, 7 và 42 đều đạt 20/20, tổng **79/80** so với 66/80 của lần thăm dò 999.424 bước. Hai lần chạy khác seed huấn luyện và ngân sách, nên so sánh này dùng để chọn checkpoint. Số liệu và phân tích vị trí kết thúc nằm ở [báo cáo tổng hợp](bao-cao-tong-hop.md#53-phân-tích-thất-bại-trên-màn-4-1).

## Màn cộng điểm 7-1

Nhóm chốt `step_009998336.pt` cho 7-1. Màn này học từ E0, với các mốc 999.424, 4.997.120, 6.995.968 và 9.998.336 bước trên 7-1. Trên seed 2026, số lượt chạm cờ lần lượt là 7/20, 16/20, 18/20 và 19/20. Bản cuối đạt **144/160 lượt trên tám seed**, thấp nhất 16/20. [Cấu hình và các bước tái tạo](../nop-bai/tai-tao.md#7-1-nộp-phần-cộng-điểm).
