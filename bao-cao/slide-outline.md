# Khung trình chiếu & chuẩn bị hỏi đáp (Phần E — 5 điểm)

**Thời lượng:** 10 phút trình bày (~1 phút/slide) + 5 phút hỏi đáp.  
**Mục tiêu:** Chứng minh nhóm hiểu sâu PPO, tuân thủ đúng giao thức Mục 3.5/4, có số liệu thật và demo trực tiếp.

---

## Dàn ý 10 slide

1. **Trang bìa (0:30)** — Tên đồ án, danh sách 4 thành viên & vai trò, tóm tắt kết quả nổi bật: `126/126 pytest`, màn `1-1` đạt **`1,00` (20/20)** trên `seed=2026`, màn thưởng `[CHỜ ĐIỀN]`.
2. **Bài toán & Tiền xử lý môi trường (1:00)** — Quan sát RGB `240×256` → `FrameSkip(4)` (max 2 khung cuối chống nhấp nháy sprite) → `GrayResize(84)` (`INTER_AREA`) → `FrameStack(4)`; trọng số thưởng `[1, 1, 2, 0, 0]`; phân biệt rõ chuỗi huấn luyện (`FlagBonus`, `NoProgressTruncation`) và `eval_mode=True` sạch 100%.
3. **Kiến trúc mạng & GAE/PPO (1:15)** — Nature-CNN (khởi tạo trực giao `gain=√2 / 0,01 / 1,0`, nhanh hơn IMPALA ~13× trên CPU); GAE phân biệt rạch ròi `terminated` (`V_next=0`) vs `truncated` (bootstrap `final_values`, ngắt truy hồi); mục tiêu cắt PPO (`clip=0,2`), chuẩn hóa lợi thế theo minibatch, cắt gradient `0,5`.
4. **Kỹ thuật hệ thống & Kiểm thử (0:45)** — Sửa lỗi `forkserver` → `spawn` trên Windows, đóng gói wheel `nes-py` bằng Zig, tách `init_from` khỏi `resume`, `schedule_steps` cho ablation; bảng kết quả **`126 passed`**.
5. **Kết quả màn 1-1 — Baseline E0 (1:15)** — Chèn hình `bao-cao/hinh/e0-1-1.png`: 5M bước (~3,5 giờ trên RTX 4050, ~399 sps), đạt **20/20 (`1,00`)** trên `seed=2026` và **79/80 (`0,983`)** trên 4 seed (`2026, 1, 7, 42`); `approx_kl` TB `0,0058` (< 0,05), `entropy` giảm mượt `1,94 → 0,34`.
6. **Demo video màn 1-1 (1:00)** — Phát trực tiếp `e0-1-1-5M.mp4` (hoàn thành màn trong 272 bước tác tử, vượt mượt toàn bộ hố & quái).
7. **Thí nghiệm so sánh E2 & E1 (1:15)** — Chèn `tv4-e2.png` + bảng so sánh E0 vs E2 tại 2M bước (`ep_return 105,05` vs `104,98`, `entropy 0,543` vs `0,643`, E2 đạt `19/20`); bổ sung so sánh E1 (`γ=0,99` vs `0,9`) khi TV4 xong.
8. **Phân tích thất bại trên 1-1 (1:00)** — Chèn `bao-cao/hinh/xpos-1-1.png`: chỉ ra cụm trượt chính `x ≈ 1959–2022` (lệch pha quái do NOOP ngẫu nhiên) và các cụm đầu (`1792–1798`, `2471–2476`) được giải quyết nhờ lịch giảm `ent_coef` + chạy đủ 5M bước.
9. **Màn thưởng (Phần C) & Màn cộng điểm (1:15)** — `[CHỜ ĐIỀN từ TV4: màn đã chọn, khởi tạo init_from E0, số bước, flag_rate seed 2026, video demo + 1 nhận xét thất bại.]`
10. **Tổng kết & Phân công (0:30)** — Bảng đóng góp 4 thành viên, bài học rút ra về tinh chỉnh PPO, kết thúc & mời câu hỏi.

---

## Bộ câu hỏi Q&A dự kiến (5 phút)

1. **Vì sao `NoProgressTruncation` trả `truncated=True` chứ không phải `terminated=True`?**  
   Theo Pardo et al. (2018), giới hạn thời gian không tiến không nằm trong quan sát ảnh đầu vào. Nếu đặt `terminated=True`, GAE ép `V_next = 0` khiến critic học sai rằng trạng thái đó dẫn tới cái chết; đặt `truncated=True` giữ bootstrap `final_values[t]` nhưng vẫn ngắt truy hồi lợi thế sang lượt mới.
2. **Mẹo `FlagBonus` và `NoProgressTruncation` có ảnh hưởng đến điểm chấm Mục 4 không?**  
   Không. Cả hai nằm hoàn toàn trong nhánh `if not eval_mode:` của `make_env`; `evaluate.py` gọi `eval_mode=True` nên không có mẹo định hình phần thưởng, không chuẩn hóa thưởng, và lấy mẫu ngẫu nhiên đúng giao thức đề.
3. **Vì sao chọn Nature-CNN thay vì IMPALA-CNN dù đã cài cả hai?**  
   Đo trực tiếp trên CPU cho thấy forward 512 ảnh của IMPALA chậm gấp ~13 lần Nature-CNN (`664 ms` vs `52 ms`). Với ngân sách 5–10M bước, Nature-CNN đạt ~400 sps và đã vượt `1-1` đạt `20/20` (79/80 đa seed), hiệu quả tính toán cao hơn hẳn.
4. **Vì sao dùng `init_from` thay vì `resume` khi học chuyển giao sang màn thưởng?**  
   `resume` nạp cả `global_step` (5M) và trạng thái Adam cũ, làm `lr` và `ent_coef` bị giảm sẵn gần 0 và trộn ngân sách bước với 1-1. `init_from` chỉ nạp trọng số mạng, khởi tạo lại Adam và đếm bước từ 0 đúng trần 10M của đề.
5. **Tại sao E0 vẫn trượt 1/20 lượt ở `seed=1` (`x=2018`) dù đạt 20/20 trên `seed=2026`?**  
   Chính sách khi đánh giá lấy mẫu ngẫu nhiên (không argmax) cộng với 0–30 bước NOOP đầu lượt làm lệch nhẹ pha di chuyển của quái tại đoạn hố nhảy `x ≈ 2000`. Tỉ lệ tổng thể 79/80 (`98,75%`) cho thấy chính sách đã rất vững.
