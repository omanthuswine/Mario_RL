# PPO và thí nghiệm E2

## Cài đặt

Policy loss lấy âm của `mean(min(ratio * A, clamp(ratio, 1-eps, 1+eps) * A))`. Value loss dùng MSE, không nhân 1/2; khi bật cắt giá trị thì lấy sai số lớn hơn giữa dự đoán thường và dự đoán đã cắt. Loss tổng cộng thêm `vf_coef * value_loss` và trừ `ent_coef * entropy`.

Lợi thế được chuẩn hóa theo từng minibatch bằng độ lệch chuẩn tổng thể, cộng `1e-8` ở mẫu số. Returns giữ nguyên. Mỗi epoch xáo lại dữ liệu, cập nhật từng minibatch và cắt chuẩn gradient ở 0.5. Dừng sau epoch nếu KL trung bình vượt `target_kl`.

GAE dùng giá trị quan sát cuối khi truncation, đồng thời ngắt truy hồi sang lượt mới. Terminal không bootstrap và được ưu tiên khi cả hai cờ cùng bật.

Kết quả `pytest -q`: **126 passed**. Bộ kiểm tra gồm ví dụ tính tay, gradient, chuẩn hóa lợi thế, ranh giới lượt, dừng theo KL và pipeline trên giả lập thật. Chạy lại trong môi trường Python riêng với bản mã xuất ra thư mục mới cũng qua đủ 126 bài.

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

Cần log E0 trên cùng đoạn bước và cùng seed để kết luận về ảnh hưởng của lịch entropy. Kết quả E2 riêng lẻ chưa xác định được lựa chọn nào tốt hơn.
