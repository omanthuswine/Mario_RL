# Phần báo cáo TV3 — bản để TV2 ghép

## 1. Cài đặt

TV3 cài Generalized Advantage Estimation (GAE) trên tensor `(T, N)`.
Sai số TD là `δ_t = r_t + γ V_next - V_t`: đặt `V_next = 0` khi lượt kết thúc
thật, dùng `final_values[t]` khi bị cắt ngắn, dùng `values[t+1]` khi tiếp tục.
Tại cuối rollout đang tiếp tục, dùng `last_value` để bootstrap. Truy hồi
`A_t = δ_t + γλ A_(t+1)` chỉ tiếp tục trong cùng lượt; cả termination lẫn
truncation đều chặn lợi thế của lượt sau. Mục tiêu critic là `A_t + V_t`.
Điểm cần phân biệt: truncation vẫn bootstrap từ quan sát cuối nhưng không
truy hồi sang quan sát đầu lượt mới do autoreset trả về.

Kiểm thử gồm kết quả tính tay, λ=0, λ=1, nhiều môi trường độc lập và các ranh giới
trộn trong rollout. Các bài bổ sung kiểm tra mask bool/float, dtype float64,
không sửa đầu vào, termination ưu tiên khi cả hai cờ cùng bật, và bỏ qua giá trị
bootstrap không được dùng. Tổng 12 bài GAE qua.

Đã đọc phần PPO của TV4: tối thiểu hóa âm mục tiêu cắt, critic MSE không hệ số
1/2, entropy khuyến khích khám phá, chuẩn hóa lợi thế theo minibatch, cắt gradient
và dừng các epoch còn lại theo approxKL trung bình của epoch. Code TV2 cung cấp
mạng Nature/IMPALA, `init_from` chỉ nạp trọng số và lịch entropy mà PPO đọc lại
mỗi lần cập nhật. Còn cần TV4 duyệt GAE theo quy trình nhóm.

Lỗi tích hợp đã sửa: OmegaConf `.get("init_from")` có thể trả `None` cho giá trị
bắt buộc `???`, làm cấu hình chuyển giao chạy từ đầu. Vòng train hiện kiểm tra
đủ cấu hình trước khi tạo dữ liệu lần chạy. Script nhiều seed cũng chặn output
trùng checkpoint để không ghi JSON đè trọng số.

Kiểm thử toàn repo tại mốc này: **82 qua, 11 lỗi**; toàn bộ lỗi nằm ở wrapper
TV1 còn TODO và pipeline phụ thuộc wrapper. Đây chưa phải mốc toàn bộ pytest qua.
Chi tiết môi trường, nguồn nhánh và lệnh kiểm tra ở `ghi-chu/tv3.md`.

## 2. Thiết lập huấn luyện

Đã chuẩn bị P1 màn 4-1 từ đầu và P2 màn 1-2 chuyển giao từ E0, mỗi lần 999.424
bước (8 × 256 mẫu/rollout). Ngân sách chia hết rollout để tránh vượt trần khi
train thu trọn đoạn. P2 bắt buộc checkpoint E0; chưa có checkpoint nên chưa chạy.
Cấu hình hiện chưa dùng mẹo TV1 và chưa được gọi là cấu hình E0 chính thức.
Chưa chốt màn thưởng/B1, phần cứng chạy, thời gian hay sps; bổ sung từ lần chạy
thật sau khi có wrapper và kết quả P1–P3.

## 3. Đường cong học

Chưa có dữ liệu P1/P2/B1. Khi có `progress.csv`/`evals.csv`, dùng `plot_curves.py`
của TV2 và viết nhận xét riêng cho lợi tức, vị trí x, tỉ lệ cờ, entropy, approxKL,
tỉ lệ cắt. Nhận xét phải dẫn mốc bước và giá trị thực; không suy ra thành công
chỉ từ lợi tức tăng. P1–P3 khác cả màn và cách khởi tạo nên không dùng chúng làm
thí nghiệm so sánh chỉ thay một yếu tố ở Mục 4.

## 5. Phân tích thất bại

Công cụ `eval_seeds.py` gọi nguyên evaluator của đề với mỗi seed, lưu đủ dữ liệu
từng lượt trong kết quả gốc, in flag_rate từng seed và nhỏ nhất. Kiểm tra seed
2026 riêng theo lệnh chấm và bổ sung seed 1, 7, 42; chọn checkpoint có biên an
toàn qua các seed, không chỉ dựa vào kết quả 5 lượt khi train lưu checkpoint.

`plot_xpos.py` vẽ histogram vị trí cuối lượt từ JSON đánh giá, dùng bin chung
khi so các checkpoint cùng màn. Hình bao gồm mọi lượt, kể cả chạm cờ: evaluator
không lưu `flag_get` từng lượt nên không được gọi đây là “phân bố vị trí chết”.
Các cụm x chỉ gợi ý vùng cần kiểm tra video; chưa phân biệt được chết, hết giờ
hay hết giới hạn bước. Video gốc giữ một lượt tốt nhất nên cũng không chứng minh
nguyên nhân phổ biến của mọi thất bại.

Chưa có JSON/video thật, vì vậy chưa kết luận vùng hay chết, nguyên nhân hoặc
hiệu quả của biện pháp khắc phục. Khi có dữ liệu cho 1-1 và màn thưởng, bổ sung
cho mỗi màn: hình histogram, số lượt và seed, checkpoint, cụm vị trí nổi bật,
bằng chứng video kèm thời điểm, giả thuyết nguyên nhân, biện pháp đã thử và
flag_rate trước/sau theo cùng giao thức. Phần này cần hoàn thiện trước khi nộp.
