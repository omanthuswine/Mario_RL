# Công cụ đếm và ghi đường tập

Phần còn dùng của giai đoạn mò mẫm, trước khi chuyển sang [dạy từng bài một](../tung-bai/README.md). Khoảng 40 cấu hình thử khác của giai đoạn đó không đi vào chính sách nào trong báo cáo nên không kèm ở đây.

| Tệp | Dùng để làm gì |
|---|---|
| `thong_ke_man.py` | chơi nhiều ván từ đầu màn, đếm cờ, nấm, hoa, sao, xu, ô "?", quái; `tung-bai/day.py` gọi để chấm từng bài |
| `cham_ky_nang.py` | chấm kỹ năng của một checkpoint và quay một ván; `tung-bai/day.py` cũng gọi |
| `ghi_duong_e0.py`, `dung_duong_nam.py`, `tim_duong_hoa.py` | ghi các dãy nút trong `mario_ppo/khoi_dau/` để thả Mario vào giữa màn khi học |
| `configs/1-1-chien-binh-bt-s2.yaml` | màn 1-1 chui hầm, 3,5 triệu bước đầu, học từ mạng trắng |
| `configs/1-1-chien-binh-v20-ham.yaml` | màn 1-1 chui hầm, 2,5 triệu bước tiếp theo, học tiếp từ bản trên |
