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

## Đường cong học

Hình `hinh/tv4-e2.png` dùng trung bình trượt 5 lần cập nhật. Các giá trị sau lấy từ log chưa làm trơn:

- **Lợi tức:** từ 13.33 ở rollout đầu lên 104.98 ở cuối. Tăng rõ trong khoảng 0.2–0.5 triệu bước, sau đó dao động quanh mức cao.
- **Vị trí x:** từ 509.4 lên 3103.9. Từ khoảng 0.8 triệu bước, trung bình đã gần cuối màn; vẫn có các lượt dừng sớm.
- **Chạm cờ:** từ 0 lên 0.95 trong 100 lượt huấn luyện cuối. Ba checkpoint đầu cùng đạt 16/20 ở seed 2026, bản cuối tăng lên 19/20.
- **Entropy:** từ 1.93861 xuống 0.64253, thấp nhất 0.48114. Hệ số cố định không làm entropy của chính sách cố định; chính sách vẫn tập trung dần vào các hành động đã học.
- **approxKL:** trung bình 0.00821, lớn nhất 0.01943, dưới mức cảnh báo 0.05 của nhóm.
- **Tỷ lệ cắt:** trung bình 0.09117, dao động 0.01099–0.14294. Một phần mẫu nằm ngoài biên ratio 0.8–1.2.

## So sánh E0–E2 trên cùng ngân sách

Log E0 lấy từ bản phát hành `E0` của repo, đã kiểm tra SHA-256. Chỉ lấy 488 rollout đầu đến đúng bước 1.998.848 để ghép với E2; mỗi dòng của hai log có cùng `global_step`.

![E0 và E2 trên cùng đoạn bước](hinh/tv4-e0-e2.png)

| Chỉ số | E0 | E2 |
|---|---:|---:|
| Return cuối đoạn, TB 100 lượt | 105.054 | 104.976 |
| x cuối đoạn, TB 100 lượt | 3105.7 | 3103.9 |
| Chạm cờ khi huấn luyện | 0.95 | 0.95 |
| Entropy cuối đoạn | 0.54272 | 0.64253 |
| Hệ số entropy dùng ở lần cập nhật cuối đoạn | 0.006208 | 0.01 |
| lr dùng ở lần cập nhật cuối đoạn | 0.0001502049 | 0.0001502049 |
| approxKL trung bình | 0.008347 | 0.008212 |
| approxKL lớn nhất | 0.03630 | 0.01943 |
| Tỷ lệ cắt trung bình | 0.091193 | 0.091175 |

Trong đoạn gần 2 triệu bước, hai cấu hình có return, x và tỷ lệ chạm cờ gần nhau. E0 có entropy thấp hơn ở cuối đoạn, còn E2 giữ mức khám phá cao hơn. Chưa thấy lợi ích rõ về tỷ lệ thắng khi giữ hệ số cố định. Đây là kết quả một seed trên hai máy, cần thêm seed để đánh giá độ ổn định của chênh lệch.

Đánh giá định kỳ E0 ở bước 2.002.944 nằm sau đoạn so sánh một rollout, nên không coi đó là đúng mốc cuối của E2. Bản E0 5 triệu bước đạt 20/20 là kết quả ở ngân sách lớn hơn; không dùng điểm này để quy toàn bộ chênh lệch cho lịch entropy.

Checkpoint E0 5 triệu bước đã được nạp và đánh giá lại bằng mã hiện tại trên máy TV4: 20/20, toàn bộ x_pos, steps và noop_steps khớp JSON của nhóm. Dữ liệu ba seed bổ sung trong repo có 59/60 lượt thắng; gộp cùng seed 2026 là 79/80, tương đương 0.9875.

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

P3 đi xa hơn bản E0 chưa học màn này nhưng chưa đạt yêu cầu 0.8. Cần đối chiếu kết quả thăm dò 1-2 và 4-1 trước khi chốt màn thưởng. JSON đánh giá nằm trong `nop-bai/ket-qua/3-3-p3/`.

Đã tách mã ở commit `660cf76` sang thư mục khác và chạy lại checkpoint cuối bằng môi trường Python kiểm tra độc lập. Các chỉ số, vị trí x, số bước và chuỗi NOOP của cả 20 lượt đều khớp lần đánh giá ban đầu.
