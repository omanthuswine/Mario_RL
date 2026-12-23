# Số liệu gốc của các bảng và hình trong báo cáo

Mỗi thư mục giữ cấu hình thực chạy, `progress.csv`, `evals.csv` và JSON đánh giá của một lần chạy. Ba checkpoint nộp nằm ở `cac-lan-chay/` (gốc gói); thư mục này giữ các lần chạy dùng để so sánh và đánh giá thêm.

| Thư mục | Lần chạy | Dùng ở |
|---|---|---|
| `1-1-e0/` | E0, seed 1 (checkpoint nộp 1-1) | Bảng 5 (checkpoint 2.002.944 bước), Bảng 6 và Hình 5 (bốn seed ở 4.997.120 bước) |
| `1-1-e0-s2/` | E0, seed 2, 1.998.848 bước | Bảng 5, Hình 4 |
| `1-1-e1/` | E1 (γ = 0,99), seed 1 | Bảng 5, Hình 4 |
| `1-1-e1-s2/` | E1 (γ = 0,99), seed 2 | Bảng 5, Hình 4 |
| `4-1-b2/` | B2, checkpoint 4-1 đầu tiên trên game gốc | Bảng 6 (79/80 trên game gốc) |
| `7-1/` | Checkpoint nộp 7-1; `eval-seeds-7-1.json` có mục `reference` cho mốc 6.995.968 bước | Bảng 7, Hình 5 |
| `sua-va-cham/` | Đánh giá trên game đã sửa lỗi va chạm; B3 (4-1 nộp) và 7-1 VC | Bảng 6, Hình 5 |
| `tung-bai/` | Phần mở rộng: 160 lượt cho từng bài và bốn chính sách cuối | Bảng 8 |

Trong tên tệp và cấu hình, mã thành viên là TV1 Trần Quốc Anh, TV2 Nguyễn Công Kiên, TV3 Nguyễn Quý Hải Đăng, TV4 Nguyễn Thiên Trường. Tên lần chạy có `tv4` (như `7-1-tv4-s1`) là chạy trên máy của TV4; ai huấn luyện bản nào ghi ở bảng Phân công của báo cáo. Báo cáo gọi các lần chạy theo tên thí nghiệm: E0, E1, B2, B3, 7-1 và 7-1 VC (bản 7-1 trong `sua-va-cham/`).

Hình 1–4 vẽ bằng `scripts/plot_curves.py`, Hình 5 bằng `scripts/ve_vi_tri_that_bai.py`; lệnh nằm trong docstring của từng script.
