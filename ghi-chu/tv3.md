# Ghi chú TV3 — Hải Đăng

## Trạng thái ngày 01/12/2026

Đã hoàn thành mã GAE, công cụ đánh giá nhiều seed và vẽ vị trí x cuối lượt,
cấu hình thăm dò P1/P2, kiểm thử và phần mô tả cài đặt trong `bao-cao/tv3.md`.
Chưa có kết quả huấn luyện, checkpoint được chọn, màn thưởng chính thức hoặc
phân tích nguyên nhân chết từ video. Người dùng xác nhận chưa có code TV1 và
checkpoint E0. Vì vậy chưa chạy P1/P2/B1 hoặc đánh giá checkpoint thật.

Nhánh làm việc: `tv3/gae-loss`; commit nền: `ea9bb0f`.
Các thay đổi của lượt làm việc này chưa commit. Đây không phải mã commit của
một thí nghiệm. Trước lần huấn luyện thật, commit mã/cấu hình đã được nhóm duyệt
và ghi `git rev-parse HEAD`, cấu hình máy, phiên bản thư viện vào mục lần chạy.

## Code các thành viên đã đọc và tích hợp

Đã cập nhật remote và đọc nội dung code, chọn từng tệp/hàm để tích hợp;
không `git merge`, không mang các tài liệu cũ hay thao tác xóa tệp từ nhánh khác.

| Nguồn | Mốc đã đọc | Phần lấy vào nhánh TV3 |
|---|---|---|
| `origin/tv2/model` | `973c3bc` | `ActorCritic` Nature/IMPALA, `tests/test_model_arch.py`, khóa `model.arch` |
| `origin/tv2/train` | `47c1614` | Windows `spawn`, `init_from`, lịch entropy, `plot_curves.py`, kiểm thử helper, các khóa cấu hình và dependency matplotlib |
| `origin/tv4/ppo` | `3a30a03` (code chính `8ac89d8`) | 5 hàm PPO, `tests/test_ppo_update.py`; giữ phần GAE do TV3 viết |
| TV1 | Chưa có nhánh/code | Wrapper bắt buộc còn TODO; các mẹo chưa dùng được |

Không sửa `evaluate.py`, `env.py`, `wrappers.py`, các bài kiểm tra công khai,
ghi chú của thành viên khác hay nội dung phân công.

Một sửa nhỏ khi tích hợp vào `train.py`: giải toàn bộ cấu hình bằng
`OmegaConf.to_container(..., throw_on_missing=True)` trước khi tạo thư mục lần chạy.
Lý do: `cfg.get("init_from")` trả `None` khi giá trị là `???`, có thể khiến P2 chạy
từ đầu thay vì chuyển giao. Kiểm thử xác nhận cấu hình thiếu checkpoint bị từ chối
trước khi ghi dữ liệu lần chạy. Giao diện `init_from`/`resume` của TV2 vẫn được giữ.

## Cài đặt và kiểm chứng

GAE dùng `final_values` tại truncation, không bootstrap tại termination, dùng
`last_value` ở cuối rollout chưa kết thúc; chặn truy hồi tại cả hai ranh giới lượt.
`torch.where` chọn giá trị hợp lệ, không để giá trị cuối không được dùng làm nhiễm
kết quả. Hỗ trợ mask bool/float, giữ dtype/device và không sửa dữ liệu đầu vào.

Đã rà soát code PPO của TV4: dấu hàm mục tiêu cắt, critic không có hệ số 1/2,
chuẩn hóa lợi thế theo minibatch với `unbiased=False`, detach mục tiêu cũ,
KL theo `((ratio-1)-log_ratio).mean()`, gradient clipping, KL trung bình epoch,
đọc entropy động đều khớp giao diện. Đây là ghi nhận rà soát kỹ thuật;
TV4 vẫn cần duyệt phần GAE theo cặp duyệt chéo của nhóm trước khi gộp vào main.

Môi trường kiểm tra nằm trong `.venv/runtime` (Python 3.12.16, torch 2.15.0+cpu,
NumPy 1.26.4, Gymnasium 1.4.0, MO-Gymnasium 1.3.2, OmegaConf 2.4.0,
nes-py 8.2.1 từ wheel Windows của nhóm). Không thay Python hệ thống.

Kết quả bộ kiểm thử ngày 01/12/2026: **82 passed, 11 failed**, 14,03 giây.
11 lỗi đều là `NotImplementedError` ở wrapper TV1: 7 bài wrapper và 4 bài pipeline.
Không bỏ qua hay sửa bài kiểm tra để làm xanh kết quả. Chưa xác minh pipeline
trên giả lập đến hết lượt huấn luyện/đánh giá.

| Nhóm | Kết quả |
|---|---|
| GAE công khai + ranh giới bổ sung | 12 qua |
| Đánh giá nhiều seed | 17 qua |
| Vẽ vị trí x | 13 qua |
| Cấu hình TV3 và chặn P2 thiếu checkpoint | 5 qua |
| Các phần model/PPO/helper và parse_level | 35 qua |
| Wrapper/pipeline phụ thuộc TV1 | 11 lỗi do TODO |

Lệnh chạy lại trên PowerShell từ gốc repo (dùng một thư mục tạm kiểm thử riêng):

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:MPLCONFIGDIR = "$PWD/.venv/mpl-cache"
New-Item -ItemType Directory -Path .venv/test-output -Force | Out-Null
.\.venv\runtime\Scripts\python.exe -m pytest -q --basetemp=.venv/test-output/recheck --tb=short
```

JUnit của lần kiểm tra thực tế: `.venv/test-output/all-1.xml` (local, không đưa git).
Một số lần kiểm tra đầu bị lỗi tạo thư mục tạm trong sandbox Windows; dùng
`--basetemp` trong workspace với thư mục cha đã tồn tại đã giải quyết được.

## Đánh giá và chọn checkpoint 1-1

Khi nhận checkpoint E0/E2 của nhóm, chạy lệnh chính thức seed 2026 trên từng ứng
viên, sau đó kiểm tra thêm seed 1, 7, 42. Các đường dẫn dưới đây là chỗ cần thay
bằng checkpoint thật; thư mục `runs/analysis` phải tạo trước lệnh evaluate.

```powershell
$E0 = 'runs/1-1/<lan-chay>/checkpoints/<checkpoint>.pt'
New-Item -ItemType Directory -Path runs/analysis -Force | Out-Null
.\.venv\runtime\Scripts\python.exe -m mario_ppo.evaluate --ckpt $E0 --level 1-1 --episodes 20 --seed 2026 --out runs/analysis/e0-2026.json --video runs/analysis/e0-2026.mp4
.\.venv\runtime\Scripts\python.exe scripts/eval_seeds.py --ckpt $E0 --level 1-1 --seeds 1 7 42 --out runs/analysis/e0-seeds.json
.\.venv\runtime\Scripts\python.exe scripts/plot_xpos.py runs/analysis/e0-2026.json runs/analysis/e0-seeds.json --out runs/analysis/e0-xpos.png --summary runs/analysis/e0-xpos.json
```

`eval_seeds.py` gọi nguyên `evaluate_checkpoint` trên CPU: mặc định 20 lượt/seed,
3000 bước/lượt, ngưỡng 0,8; in từng flag_rate, min và mean. JSON giữ nguyên
toàn bộ kết quả từng seed trong `results`, bao gồm x_pos, steps, noop_steps,
global_step. Không dùng giá trị trung bình để che seed kém; `all_solved` yêu cầu
mọi seed đạt ngưỡng. Chặn seed trùng và đường dẫn output trùng checkpoint.
`--torch-threads` mặc định 2 và được ghi vào JSON để truy vết.

Chọn ứng viên đạt ít nhất 0,8 ở seed 2026 và mọi seed bổ sung; ưu tiên min_flag_rate
cao, sau đó mean_flag_rate. Nếu chưa ứng viên nào đạt, ghi rõ chưa đạt và đề nghị
chủ E0 tiếp tục huấn luyện; không tự coi checkpoint tốt nhất là đã vượt.
TV4 vẫn chạy đánh giá cuối và TV3 chạy lại trên máy khác theo phân công.

## P1/P2 và lựa chọn màn thưởng

- `configs/4-1-tv3-p1.yaml`: 4-1 từ đầu, seed 1.
- `configs/1-2-tv3-p2.yaml`: 1-2 học chuyển giao, bắt buộc cung cấp `init_from`.
- Mỗi tệp là cấu hình đầy đủ: 8 môi trường × 256 bước, 488 rollout = **999.424 bước**.
  Không đặt đúng 1 triệu vì `train.py` thu trọn rollout và sẽ làm tròn lên.
- Mọi mẹo TV1 đang tắt. Đây là cấu hình thăm dò tạm thời, chưa phải E0 đã chốt.
  Trước P2, khớp `model.arch`, tập hành động và tiền xử lý với checkpoint E0.

Chỉ chạy sau khi wrapper TV1 và pipeline đã qua, mã/cấu hình đã commit:

```powershell
.\.venv\runtime\Scripts\python.exe -m mario_ppo.train --config configs/4-1-tv3-p1.yaml
.\.venv\runtime\Scripts\python.exe -m mario_ppo.train --config configs/1-2-tv3-p2.yaml init_from=$E0
```

Nhận thêm kết quả P3 màn 3-3 từ TV4 rồi mới chốt B1. So sánh đường cong x_pos
trong cùng màn, flag_rate theo cùng giao thức, độ ổn định và chi phí; không so
trực tiếp giá trị x tuyệt đối giữa các màn có chiều dài khác nhau. Ghi rõ P1 từ
đầu, P2/P3 chuyển giao nên đây không phải thí nghiệm chỉ khác một yếu tố.

Chưa tạo cấu hình B1 cuối cùng khi chưa có dữ liệu chọn màn. Với batch 2048,
ngân sách riêng tối đa an toàn là 9.998.336 bước. Nếu tính cả probe cùng màn
999.424 bước trong ngân sách, dành B1 tối đa 8.998.912 bước, tổng 9.998.336.
Ghi rõ cách đếm, mọi lần chạy lại và số bước E0 dùng khởi tạo. Không dùng `resume`
để chuyển từ 1-1 sang màn thưởng; `resume` dành cho tiếp tục cùng lần chạy.

## Phân tích thất bại và bàn giao

`plot_xpos.py` đọc JSON chính thức hoặc JSON nhiều seed, vẽ histogram với bin
chung cho các tệp cùng màn và xuất thống kê. Không trộn các màn. JSON chính thức
không có `flag_get` từng lượt nên hình là **vị trí cuối của mọi lượt**, không thể
gắn tất cả thành lượt chết hoặc suy ra nguyên nhân chỉ từ x. Video chính thức
chỉ lưu lượt chạm cờ đầu tiên hoặc lượt đi xa nhất, không đại diện mọi thất bại.
Khi có video, ghi seed, checkpoint, x, thời điểm trong video, quan sát và mức độ
chắc chắn; chưa có bằng chứng thì ghi “chưa xác định”.

Các việc TV3 còn phụ thuộc đầu vào thật: chạy thử ~200k và đo sps; P1/P2; chọn
checkpoint 1-1; nhận P3 để chốt B1; huấn luyện màn thưởng; phân tích hình/video;
đọc soát bản báo cáo ghép; kiểm tra gói nộp trên máy thứ hai. Không điền số liệu
huấn luyện hoặc nhận xét video trước khi thực hiện các việc này.

## Nhật ký lần chạy

Chưa có lần huấn luyện thật. Khi chạy, bổ sung: tên lần chạy, mã commit, config,
khởi tạo và số bước nguồn, phần cứng, phiên bản thư viện, bước thực tế, thời gian,
sps, checkpoint, JSON/video đánh giá, flag_rate theo từng seed và nhận xét.
