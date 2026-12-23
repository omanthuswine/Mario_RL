# Dạy Mario từng bài một

Phần mở rộng, Mục 6 của báo cáo. Số liệu 160 lượt của từng chính sách: [nop-bai/ket-qua/tung-bai/](../nop-bai/ket-qua/tung-bai/README.md).

**Ý tưởng:** mỗi bài chỉ thêm một kỹ năng, từ dễ đến khó. Mario làm được ổn định thì dừng ngay, lấy bản đó học bài kế. Không bài nào học thừa bước.

## Luật

1. Cứ 250 nghìn bước chấm 20 ván từ đầu màn, đúng kiểu đề chấm. **Đạt 2 lần liền thì dừng.**
2. "Đạt" nghĩa là kỹ năng đang học được ít nhất 18/20 ván **và** kỹ năng cũ không tụt dưới 17/20.
3. Xu và số quái không có mức "đủ", nên học tới khi 2 lần chấm liền không tăng nữa.
4. Hết trần của bài (2 tới 3 triệu bước, ghi ở `total_steps`) mà chưa đạt thì dừng để tìm lỗi, không học cố. Tìm ra lỗi thì học tiếp từ bản đang có, không học lại từ đầu.

## Các bài

| Màn 1-1 | Học gì | Thêm gì so với bài trước |
|---|---|---|
| Bài 1 | tới cờ, từ mạng trắng | cấu hình E0 |
| Bài 2 | ăn nấm đầu màn (ô x = 336) | điểm đội ô nấm, ăn nấm; tập từ chỗ sắp ăn được rồi lùi dần về đầu màn |
| Bài 3 | ăn hoa (ô x = 1248) để có lửa | mở thêm 5 nút (cần trái + nhảy); tập quanh ô hoa rồi lùi dần |
| Bài 4 | ném lửa, hạ quái | điểm hạ quái |
| Bài 5 | nhặt xu, đỉnh cờ | điểm xu, sao, đỉnh cờ |
| Bài 6 | đội hầu hết 13 ô "?", kể cả 5 ô trên cao | mỗi ô một mục tiêu: đội được +10, lại gần ô chưa đội thì cộng, bỏ đi thì trừ; tập từ sát lúc đội trúng rồi lùi dần |
| Bài 7 | 4 ô "?" trên cao còn thiếu | ghi lại đường tập theo cách chạy mới, thả sát hơn một nhịp |
| Bài 8 (ba đoạn: `bai-8-sao`, `bai-9-sao`, `bai-10-sao`) | đứng chờ rồi bắt sao | sao 100 điểm, nhìn xa hơn (gamma 0,99), tập ở 8 thời điểm, nâng xác suất nút nhảy một lần |
| Chốt | không học gì mới | tốc độ học và độ ngẫu nhiên giảm về gần 0 |

Bản chui hầm của màn 1-1 học riêng, không theo bài: xem [thu-sai/](../thu-sai/README.md).

| Màn 4-1 | Học gì | Thêm gì so với bài trước |
|---|---|---|
| Bài 1 | tới cờ | học tiếp từ bài 1 của màn 1-1 |
| Bài 2 | ăn nấm đầu màn (ô x = 400) | như bài 2 của 1-1 |
| Bài 3 | nhặt xu, đỉnh cờ | điểm xu, đỉnh cờ |
| Bài 4 | đội ô "?" | mỗi ô một mục tiêu, như bài 6 của 1-1 |
| Bài 5a (`man-4-1-mat-dat.yaml`) | đội thêm ô, nhặt thêm xu | ô hay bị bỏ được 40 điểm thay vì 10 (chưa kể 10 điểm của đồng xu trong ô), ghi lại đường tập theo cách chạy mới |
| Bài 5b (`man-4-1.yaml`) | ăn nấm rồi chui hầm | mở nút xuống, thưởng 20 điểm mỗi lần chui, thả ngay trên miệng ống rồi lùi dần |
| Chốt | không học gì mới | như trên |

Bài 5a và 5b là hai nhánh, cùng học tiếp từ bài 4.

## Kết quả

Chấm 160 ván từ đầu màn (8 hạt giống, mỗi hạt giống 20 ván), trên game gốc. Dòng in đậm là bốn bản trong video.

| Màn 1-1 | Bước của bài | Cộng dồn | Tới cờ | Nấm đầu màn | Hoa | Ván hạ quái bằng lửa | Bắt sao | Quái mỗi ván | Xu mỗi ván | Ô "?" mỗi ván | Chui hầm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Bản đã nộp (E0) | 5,00 triệu | 5,00 triệu | 158 | 0 | 0 | 0 | 0 | 3,7 | 0 | 0,7 | 0 |
| Bài 1: tới cờ | 1,25 triệu | 1,25 triệu | 150 | 0 | 0 | 0 | 0 | 4,9 | 0 | | 0 |
| Bài 2: ăn nấm đầu màn | 2,76 triệu | 4,02 triệu | 150 | 150 | 0 | 0 | 0 | 5,7 | 0,8 | | 0 |
| Bài 3: ăn hoa, có lửa | 2,50 triệu | 6,52 triệu | 153 | 149 | 141 | 123 | 0 | 11,2 | 0,6 | | 0 |
| Bài 4: ném lửa, hạ quái | 1,00 triệu | 7,52 triệu | 153 | 160 | 156 | 147 | 0 | 13,9 | 0,8 | | 0 |
| Bài 5: nhặt xu, đỉnh cờ | 0,75 triệu | 8,27 triệu | 155 | 160 | 158 | 150 | 0 | 14,3 | 2,8 | 4,8 | 0 |
| Bài 6: đội ô "?" | 1,50 triệu | 9,78 triệu | 145 | 156 | 149 | 124 | 0 | 13,2 | 6,8 | 7,8 | 0 |
| Bài 7: ô trên cao | 3,00 triệu | 12,78 triệu | 157 | 160 | 158 | 151 | 4 | 14,6 | 7,7 | 8,8 | 0 |
| **Bài 8: bắt sao, rồi chốt** | 4,26 triệu | 17,04 triệu | 153 | 160 | 159 | 152 | 153 | 14,6 | 7,5 | 8,5 | 0 |
| **Chui hầm, học riêng** | 6,00 triệu | 6,00 triệu | 160 | 0 | 0 | 0 | 0 | 5,0 | 22,0 | 3,0 | 160 |

Bài 3 thiếu 3 ván hoa so với mức 90% (144 ván); vẫn sang bài 4 vì bài 4 giữ nguyên thưởng nấm, hoa.

Bài 8 gồm đoạn đầu 1.503.232 bước, đoạn hai 1.503.232, đoạn ba 503.808 và lượt chốt 749.568. Chạy lại đoạn ba và lượt chốt thêm hai lần:
hạt giống 52, cộng cho nút nhảy 5,5 thì sao 155, tới cờ 156, nấm 156, hoa 156; hạt giống 53, trừ 7 ở nút lên thay vì cộng cho nút nhảy thì sao 155, tới cờ 158, nấm 158,
hoa 158. Lượt chốt sau bài 6 không dùng: bài 7 học tiếp từ bản trước lượt chốt đó.

| Màn 4-1 | Bước của bài | Cộng dồn (gồm 1,25 triệu ở 1-1) | Tới cờ | Nấm đầu màn | Xu mỗi ván | Ô "?" mỗi ván | Chui hầm | Độ cao lúc chạm cờ (1 là đỉnh) |
|---|---|---|---|---|---|---|---|---|
| Bản đã nộp (B3) | 5,00 triệu | 9,99 triệu (gồm 5,00 triệu ở 1-1) | 159 | 0 | 5,1 | 1,0 | 0 | 0,00 |
| Bài 1: tới cờ | 3,00 triệu | 4,26 triệu | 155 | 0 | 2,4 | | 0 | 0,73 |
| Bài 2: ăn nấm đầu màn | 3,01 triệu | 7,27 triệu | 139 | 158 | 4,2 | | 0 | |
| Bài 3: nhặt xu, đỉnh cờ | 2,00 triệu | 9,27 triệu | 154 | 159 | 14,8 | 5,0 | 0 | 0,96 |
| Bài 4: đội ô "?" | 2,00 triệu | 11,26 triệu | 151 | 159 | 17,4 | 6,8 | 0 | 0,95 |
| **Bài 5a: đội thêm ô** | 3,00 triệu | 14,26 triệu | 152 | 160 | 30,2 | 8,8 | 0 | 0,20 |
| **Bài 5b: chui hầm, rồi chốt** | 2,25 triệu | 13,52 triệu | 147 | 160 | 22,4 | 4,0 | 151 | 0,96 |

**Từ bài 4 của màn 4-1 trở đi vượt 10 triệu bước**, trần của đề cho màn thứ hai, nên các bản này chỉ để tìm hiểu, không nộp. Bản nộp vẫn là E0 và B3.

**Đổi lại thì mất gì:** các bản mới tới cờ kém bản đã nộp 5 đến 12 ván trên 160 (trừ bản chui hầm 1-1: hơn 2 ván), và mỗi ván lâu hơn. Màn 1-1: 18,1 giây lên 29,3
giây vì đứng chờ sao; chui hầm thì nhanh hơn, 14,1 giây. Màn 4-1: 20,0 giây lên 30,6 giây (đội ô) và 24,1 giây (chui hầm).

**Mốc của bài 1, màn 1-1** (bước nào Mario bắt đầu làm được):

| Mốc | Bước |
|---|---|
| Nhặt xu đầu tiên | 672 |
| Giẫm chết quái đầu tiên | 1.776 |
| **Chạm cờ lần đầu** (do may) | 37.808 |
| Một nửa số lượt tới cờ | 0,59 triệu |
| 80% số lượt | 0,95 triệu |
| Chấm 20 ván: 0, 7, 14, 19, 19 | ở 0,25; 0,5; 0,75; 1,0; 1,25 triệu |

Bản đã nộp (E0) học 5,0 triệu bước với cùng cấu hình.

**Số bước bỏ đi** (đếm từ mọi `progress.csv`, không nằm trong cột cộng dồn; chưa tính bản chui hầm 1-1 vì học riêng):

| Màn | Đã chạy tất cả | Nằm trong các bản dùng | Bỏ đi |
|---|---|---|---|
| 1-1 | khoảng 44,0 triệu | 17,04 triệu | khoảng 27,0 triệu: các lần hỏng ở bài 2, 3 và 8, các lượt chạy đôi để so hai cách, các lượt chốt không dùng |
| 4-1 | khoảng 29,2 triệu, chưa kể 1,25 triệu ở 1-1 | 15,26 triệu (hai nhánh 5a, 5b) | khoảng 13,9 triệu |

Lý do từng lần hỏng ở mục dưới.

## Những chỗ bị kẹt, vì sao, sửa thế nào

| Kẹt ở đâu | Vì sao | Sửa |
|---|---|---|
| 1-1, bài 2: học ăn nấm thì **quên đường về cờ** (từ khoảng 0,5 xuống 0) | Điểm nấm 12 + 50 quá to so với điểm chạy. Thưởng được chia theo độ lớn chung, nên điểm chạy mỗi bước còn nhỏ hơn phần thưởng cho việc bấm ngẫu nhiên | Giữ nguyên điểm chạy của bài 1, điểm nấm hạ xuống 5 + 20 |
| 1-1, bài 2: thả gần ô thì ăn được 14–16/16, thả xa thì 0/16, chơi từ đầu màn 0/20 | Đường tập tìm bằng cách bấm ngẫu nhiên, đi khác hẳn cách Mario chạy. Mario nhảy từ x = 198, giẫm nấm độc ở x = 318 rồi lao qua gầm ô; đường kia thì dừng và nhảy tại chỗ. Chỗ tập lùi tới chỗ hai cách đi tách nhau là kẹt (360 nghìn bước không nhúc nhích) | Tập trên **đường chính Mario chạy**, chỉ thêm đoạn phanh lại và đội ô (`ghi_duong.py`) |
| 1-1 và 4-1, bài 2: thả đúng lúc bật nhảy thì ăn 11–15/16, sớm hơn **một nhịp** (còn phải bấm lùi một cái) thì 0–1/16 | Bấm lùi mà cả chục nhịp sau mới có điểm thì khó học | Thêm điểm cho mỗi điểm ảnh lại gần ô, ra xa bị trừ đúng bằng đó (`near_block`). 1-1 lùi thêm được 8 nhịp, 4-1 thì không |
| 4-1, bài 2: vẫn kẹt đúng nhịp đó thêm 300 nghìn bước | **Nút lùi đã "chết".** Ép bấm lùi thì ăn 12/12 ván, mà mạng bấm nó 1 phần 100 nghìn. Học tới cờ thì lùi luôn bất lợi, nên xác suất bấm lùi bị đẩy xuống dưới 1 phần triệu; không được bấm thử thì không học lại được. Tăng hệ số entropy không cứu được, vì lực đẩy của nó tỉ lệ với chính xác suất đó | Lúc nạp mạng, nhân điểm số (logit) của mọi nút với 1/3 rồi cộng 1 cho nút lùi: thứ tự các nút giữ nguyên, chỉ bớt tự tin. 100 nghìn bước sau qua chỗ kẹt, 250 nghìn bước ăn nấm 13/20 từ đầu màn |
| 1-1, bài 2: kẹt ở khung 112, lúc Mario đang bay tới ô với tốc độ tối đa | Phải bấm lùi 3 nhịp liền từ trước khi tới ô, mà mạng bấm nút đó 0,1–9%. Điểm lại gần ô lại chỉ trừ khi đã chạy quá ô, lúc đó phanh không kịp | Cộng 2,5 vào logit nút lùi, và đo khoảng cách từ **chỗ Mario sẽ dừng** (vị trí cộng quãng phanh). 200 nghìn bước tới được chỗ mà lượt chạy đôi không có hai chỉnh này cần 800 nghìn |
| 4-1, bài 2: ăn nấm được 13/20 nhưng tới cờ tụt từ 17/20 xuống 3/20 và đứng yên | Mạng bớt tự tin nên quên đường; 90% số lượt vẫn là lượt tập ăn nấm dù đã thạo | Tập xong thì giảm lượt tập xuống 30% (`p_done`) |
| Bài 3 chạy 125 bước mỗi giây thay vì 550 | Chỗ tập nằm ở khung 700, mỗi chỗ mới phải phát lại game từ đầu màn | Lưu sẵn trạng thái mỗi 64 khung một mốc |
| 1-1, bài 2: tăng độ ngẫu nhiên lên 0,02 cho dễ bỏ thói quen cũ | Bấm loạn hơn ở mọi chỗ: tới cờ tụt từ 0,9 xuống 0,55, ăn nấm học chậm hơn | Trả về 0,01 |
| 4-1, bài 1: đứng ở 16/20 suốt từ 1,75 tới 2,25 triệu bước | Tốc độ học giảm quá chậm (lịch trải tới 5 triệu bước) nên mạng vẫn đổi mạnh giữa hai lần chấm | Học tiếp 0,75 triệu bước với tốc độ học giảm về 0 |
| 1-1, bài 3: tập hoa xong thì **quên ăn nấm đầu màn** (19/20 xuống 0/20) | 90% số lượt tập bắt đầu khi đã ăn nấm rồi, và đoạn đó tắt mất `near_block`, thứ dạy Mario phanh trước ô nấm. Nút lùi ở chỗ phải phanh rơi từ 1,0 xuống dưới 0,01 | Bật lại `near_block`, cộng lại cho nút lùi, tập xen nấm và hoa: nấm 20/20, hoa 19/20 |
| 1-1, bài 3: ăn hoa xong hay rơi hố ngay sau đó | 90% lượt tập dừng ngay khi ăn xong nên không ai dạy đoạn sau | Nửa số lượt bắt đầu ngay trước ba chỗ hay hỏng |
| 4-1, bài 3: trên game đã sửa tới cờ 76/80, trên game gốc chỉ 41/80 | Mario chỉ tập trên game đã sửa. Hai bên giống hệt nhau tới lúc chạm nấm; game gốc nhận chạm muộn một khung hình, mọi thứ sau đó lệch một nhịp nên nhảy hụt hố | Nửa số Mario tập trên game gốc, nửa trên game đã sửa (`fix_collision: half`): 154/160 trên game gốc, 77/80 trên game đã sửa |
| 1-1, bài 7: đội được gạch sao ở 156/160 ván mà chỉ bắt được 4 | Đứng chờ sao mất chừng 25 nhịp. Với gamma 0,97 mọi điểm phía sau chỉ còn 47%, nên bỏ sao chạy tiếp là đúng theo luật thưởng cũ | Sao 100 điểm, gamma 0,99 (còn 78%). Mới đổi thế này thì vẫn chỉ 5/160 |
| 1-1, bài 8: đã đổi điểm và gamma mà sao vẫn 5/160 ván | Kẹt ở đúng một nhịp, lúc vừa đội gạch xong. Ép bấm nút nào có nhảy cũng bắt được, mà mạng bấm nút lên (vô dụng) 99%, bấm nhảy dưới 1%. Lúc đầu đoán nhầm là thiếu nút lùi, cộng cho nút lùi thì không ăn thua | Cộng vào logit nút nhảy một lần lúc nạp mạng: 51/160 sau 1,5 triệu bước; cộng tiếp một lần nữa rồi chốt: 153/160 |
| 4-1, bài 4: mỗi ô được 20 điểm (ô 10, xu trong ô 10) thì chỉ đội khoảng 7 ô; học thêm 3 triệu bước cũng không hơn mà tới cờ tụt còn 11/20 | Dừng lại chừng 20 nhịp thì điểm phía sau còn 54%, mất khoảng 23 điểm, nhiều hơn 20 điểm của ô | Bài 5a: phần thưởng của ô lên 40 (cộng xu là 50): khoảng 9 ô, xu từ 17 lên 30 mỗi ván, tới cờ 152/160 |
| 4-1, bài 5b: chui hầm không tự học được | Tính từ miệng ống, chui chỉ hơn đi tiếp khoảng 4,5 điểm, ít hơn mức may rủi giữa các ván | Thưởng 20 điểm mỗi lần chui và thả ngay trên miệng ống rồi lùi dần: 20/20 ván sau 1,5 triệu bước |
| Chấm 20 ván lúc 16, lúc 19 | 20 ván ít quá, hơn kém 2–3 ván là may rủi | Bài nào đạt cũng chấm lại 160 ván trước khi kết luận |

## Tệp

- `day.py`: tự học, tự chấm, tự chuyển bài.
- `ghi_duong.py`: ghi đường tập ăn nấm, ăn hoa nối liền với cách chạy của chính Mario.
- `ghi_duong_o.py`: như trên, cho các ô "?" đang bị bỏ qua (ô trên cao: leo lên gạch trước rồi mới đội).
- `man-1-1.yaml`: màn 1-1, bài 1 tới 8. `man-4-1.yaml`: màn 4-1, bài 1 tới 4 rồi 5b (chui hầm). `man-4-1-mat-dat.yaml`: bài 1 tới 4 rồi 5a (đội thêm ô).
- Các đường tập nằm ở `mario_ppo/khoi_dau/`.
- Bốn bản trong video, ở `runs/tung-bai/ban-cuoi/` (không nằm trong git): `1-1-bai-8.pt`, `1-1-chui-ham.pt`, `4-1-bai-5.pt`, `4-1-chui-ham.pt`.
- Kết quả tải về `runs/tung-bai/<màn>/`: `tien-do.csv` (mọi lần chấm), `<bài>/lan-dau.json` (bước đầu tiên làm được từng việc), `<bài>/dat.json` (bản đạt).
