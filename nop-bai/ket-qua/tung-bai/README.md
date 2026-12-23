# Số liệu phần mở rộng (Mục 6 của báo cáo)

Mỗi tệp JSON là một chính sách, chấm 160 lượt từ đầu màn trên game gốc: 20 lượt cho mỗi seed 101, 202, 303, 404, 505, 606, 707, 808.
Cách chấm như đề (0–30 NOOP theo seed, lấy mẫu hành động, tối đa 3.000 bước), chỉ thêm bộ đếm đọc bộ nhớ game. Lệnh:

```bash
python thu-sai/thong_ke_man.py --ckpt <checkpoint.pt> --level 1-1 --episodes 20 --seed 101 --out ket-qua.json
```

Từ cột Cờ đến cột Hầm là số lượt làm được trên 160. Xu, ô "?" và địch là trung bình mỗi lượt; giây là trung bình các lượt chạm cờ. Ô "?" chỉ tính ô chứa xu hoặc nấm/hoa.
Dòng in đậm là bốn chính sách ở Bảng 8. Số bước của màn 4-1 gồm cả phần học ở 1-1 trước đó.

| Tệp | Chính sách | Triệu bước cộng dồn | Cờ | Nấm đầu màn | Hoa | Lửa | Sao | Hầm | Xu | Ô "?" | Địch | Giây |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1-1-nop-e0.json` | 1-1, E0 (nộp) | 5,00 | 158 | 0 | 0 | 0 | 0 | 0 | 0,0 | 0,7 | 3,7 | 18,1 |
| `1-1-bai-1.json` | 1-1, bài 1: tới cờ | 1,25 | 150 | 0 | 0 | 0 | 0 | 0 | 0,0 | 0,2 | 4,8 | 17,9 |
| `1-1-bai-2.json` | 1-1, bài 2: ăn nấm | 4,02 | 150 | 150 | 0 | 0 | 0 | 0 | 0,8 | 2,0 | 5,7 | 22,2 |
| `1-1-bai-3.json` | 1-1, bài 3: ăn hoa | 6,52 | 153 | 149 | 141 | 123 | 0 | 0 | 0,6 | 2,5 | 11,3 | 23,9 |
| `1-1-bai-4.json` | 1-1, bài 4: ném lửa | 7,52 | 153 | 160 | 156 | 147 | 0 | 0 | 0,8 | 2,8 | 13,8 | 23,6 |
| `1-1-bai-5.json` | 1-1, bài 5: xu, đỉnh cờ | 8,27 | 155 | 160 | 158 | 150 | 0 | 0 | 2,8 | 4,8 | 14,2 | 23,4 |
| `1-1-bai-6.json` | 1-1, bài 6: đội ô "?" | 9,78 | 145 | 156 | 149 | 124 | 0 | 0 | 6,8 | 7,8 | 13,2 | 25,7 |
| `1-1-bai-7.json` | 1-1, bài 7: ô trên cao | 12,78 | 157 | 160 | 158 | 151 | 4 | 0 | 7,7 | 8,8 | 14,6 | 24,5 |
| `1-1-bai-8.json` | **1-1, bài 8: bắt sao** | 17,04 | 153 | 160 | 159 | 152 | 153 | 0 | 7,5 | 8,5 | 14,6 | 29,3 |
| `1-1-chui-ham.json` | **1-1, chui hầm (học riêng)** | 6,00 | 160 | 0 | 0 | 0 | 0 | 160 | 22,0 | 3,0 | 5,0 | 14,1 |
| `4-1-nop-b3.json` | 4-1, B3 (nộp) | 9,99 | 159 | 0 | 0 | 0 | 0 | 0 | 5,1 | 1,0 | 0,0 | 20,0 |
| `4-1-bai-1.json` | 4-1, bài 1: tới cờ | 4,26 | 155 | 0 | 0 | 0 | 0 | 0 | 2,4 | 1,3 | 0,0 | 21,3 |
| `4-1-bai-2.json` | 4-1, bài 2: ăn nấm | 7,27 | 139 | 158 | 0 | 0 | 0 | 0 | 4,2 | 2,7 | 0,0 | 24,4 |
| `4-1-bai-3.json` | 4-1, bài 3: xu, đỉnh cờ | 9,27 | 154 | 159 | 0 | 0 | 0 | 0 | 14,8 | 5,0 | 0,0 | 23,9 |
| `4-1-bai-4.json` | 4-1, bài 4: đội ô "?" | 11,26 | 151 | 159 | 0 | 0 | 0 | 0 | 17,4 | 6,8 | 0,0 | 24,0 |
| `4-1-bai-5a.json` | **4-1, bài 5a: đội thêm ô** | 14,26 | 152 | 160 | 0 | 0 | 0 | 0 | 30,2 | 8,8 | 0,0 | 30,6 |
| `4-1-bai-5b.json` | **4-1, bài 5b: nấm rồi chui hầm** | 13,52 | 147 | 160 | 0 | 0 | 0 | 151 | 22,4 | 4,0 | 0,0 | 24,1 |
| `1-1-bai-8-seed-52.json` | 1-1, bài 8 chạy lại, seed 52 | 17,29 | 156 | 156 | 156 | 147 | 155 | 0 | 7,3 | 8,3 | 14,4 | 28,9 |
| `1-1-bai-8-seed-53.json` | 1-1, bài 8 chạy lại, seed 53 | 18,03 | 158 | 158 | 158 | 154 | 155 | 0 | 7,7 | 8,7 | 14,7 | 28,9 |

Mỗi JSON có `tong_ket` (các số trên) và `cac_seed` (từng lượt: chạm cờ, vị trí cuối, số bước, từng loại vật phẩm, danh sách ô đã đội).

Các số trên chấm trên máy Linux dùng để huấn luyện. Chấm lại bốn chính sách in đậm trên Windows với PyTorch 2.6.0 ra 156, 160, 148 và 153 lượt chạm cờ; bắt sao 155, chui hầm 160 (1-1) và 150 (4-1).
Chênh lệch này do phiên bản thư viện khác nhau thì chuỗi hành động lấy mẫu khác nhau.

Bốn chính sách này là phần làm thêm, không thay ba checkpoint nộp. Từ bài 4 của màn 4-1 trở đi, tổng số bước vượt trần 10 triệu của đề.
