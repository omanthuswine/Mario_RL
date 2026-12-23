# Dạy Mario vượt màn bằng PPO

Nhóm 4, học kỳ 1 năm học 2026–2027. [Báo cáo 8 trang](bao-cao.pdf) · [Trình chiếu 14 trang](trinh-chieu/trinh-chieu.pdf) · [Phát video](trinh-chieu/xem-video.html) · [Tái tạo](tai-tao.md)

| Màn | Checkpoint nộp | Bước tác tử | Seed 2026 | Kết quả |
|---|---|---:|---:|---|
| 1-1 | [E0](cac-lan-chay/e0-s1/checkpoints/step_004997120.pt) | 4.997.120 | 20/20 | [JSON](cac-lan-chay/e0-s1/danh-gia/ket-qua.json) · [Video](cac-lan-chay/e0-s1/danh-gia/video.mp4) |
| 4-1 | [B3, seed 2](cac-lan-chay/4-1-tv2-s2/checkpoints/step_004997120.pt) | 4.997.120 | 20/20 | [JSON](cac-lan-chay/4-1-tv2-s2/danh-gia/ket-qua.json) · [Video](cac-lan-chay/4-1-tv2-s2/danh-gia/video.mp4) |
| 7-1 | [Seed 1, học tiếp từ E0](cac-lan-chay/7-1-tv4-s1/checkpoints/step_009998336.pt) | 9.998.336 | 19/20 | [JSON](cac-lan-chay/7-1-tv4-s1/danh-gia/ket-qua.json) · [Video](cac-lan-chay/7-1-tv4-s1/danh-gia/video.mp4) |

Script gốc chấm trên CPU với PyTorch 2.10.0, lấy mẫu hành động trong tối đa 3.000 bước mỗi lượt. Mỗi MP4 minh họa một lượt mà script chọn. Tệp JSON ghi cả 20 lượt.

Nhóm chọn 4-1 theo Mục 3.3 và 7-1 cho phần cộng điểm. Cả hai màn đều dưới 10 triệu bước. Tác tử 7-1 học tiếp từ E0 trên game gốc và đạt [279/320 lượt trên 16 seed](nop-bai/ppo/diem-7-1.csv). Seed 2026 đạt 19/20, cao hơn ngưỡng 16/20.

## Phần làm thêm: dạy từng kỹ năng

Mục 6 của báo cáo. Bốn chính sách này biết ăn vật phẩm, ném lửa, bắt sao, đội ô, nhặt xu và chui hầm. Chúng **không thay ba checkpoint nộp ở trên**; hai chính sách 4-1 vượt trần 10 triệu bước của đề.

| Chính sách | Triệu bước cộng dồn | Chạm cờ trên 160 lượt | Tệp |
|---|---:|---:|---|
| 1-1, ăn vật phẩm và bắt sao | 17,04 | 153 | [Checkpoint](lam-them/1-1-an-do-bat-sao.pt) · [Video](lam-them/1-1-an-do-bat-sao.mp4) |
| 1-1, chui hầm | 6,00 | 160 | [Checkpoint](lam-them/1-1-chui-ham.pt) · [Video](lam-them/1-1-chui-ham.mp4) |
| 4-1, đội ô và nhặt xu | 14,26 | 152 | [Checkpoint](lam-them/4-1-doi-o.pt) · [Video](lam-them/4-1-doi-o.mp4) |
| 4-1, ăn nấm rồi chui hầm | 13,52 | 147 | [Checkpoint](lam-them/4-1-chui-ham.pt) · [Video](lam-them/4-1-chui-ham.mp4) |

Mỗi video là một lượt được chọn để minh họa, vẽ bằng đồ họa gốc của game. Cách dạy từng bài và những chỗ bị kẹt: [tung-bai/README.md](tung-bai/README.md). Cấu hình của chính sách chui hầm 1-1 nằm ở `thu-sai/configs/` (học 3,5 triệu bước với `bt-s2`, rồi 2,5 triệu với `v20-ham`). Số liệu từng lượt: [nop-bai/ket-qua/tung-bai/](nop-bai/ket-qua/tung-bai/README.md).

## Kiểm tra sau khi giải nén

Chạy từ thư mục chứa [manifest.json](manifest.json). Lệnh đầu chỉ yêu cầu Python 3.12. Lệnh sau cần cài thư viện theo [tai-tao.md](tai-tao.md), tạo thư mục mới và giữ nguyên tệp gốc.

```bash
python nop-bai/ppo/kiem_tra.py
python nop-bai/ppo/kiem_tra.py --cham --out cham-lai
```

Mỗi thư mục trong `cac-lan-chay/` chứa cấu hình thực tế, số liệu học, checkpoint, JSON và video. Số liệu gốc của các bảng và hình khác trong báo cáo nằm ở `nop-bai/ket-qua/` (xem README trong đó). Mã thành viên trong tên tệp: TV1 Trần Quốc Anh, TV2 Nguyễn Công Kiên, TV3 Nguyễn Quý Hải Đăng, TV4 Nguyễn Thiên Trường. Tên lần chạy có `tv4` (như `7-1-tv4-s1`) là chạy trên máy của TV4; ai huấn luyện bản nào ghi ở bảng Phân công của báo cáo. Mã chấm ở `mario_ppo/`. Mã giúp tái tạo các chặng học 7-1 nằm trong `nop-bai/ppo/`. Thư mục `ma-nguon/` lưu bản mã PPO theo commit làm cơ sở cho từng lần chạy. Hướng dẫn tái tạo giải thích các thay đổi chỉ dùng khi học và nguồn của các bảng số liệu. Kết quả trên game đã sửa lỗi va chạm (Bảng 6 của báo cáo) nằm ở `nop-bai/ket-qua/sua-va-cham/`.
