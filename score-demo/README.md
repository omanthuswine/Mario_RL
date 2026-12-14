# Tái tạo bản demo điểm cao

Bộ này dùng để rà lại ba checkpoint demo 1-1, 4-1 và 7-1. Các mô hình được khởi tạo bằng checkpoint của nhóm, sau đó học các chuỗi thao tác đã chọn trong giả lập. 1-1 và 7-1 chỉnh đầu actor bằng quy hoạch tuyến tính. 4-1 học phân loại hành động bằng AdamW. Bước xuất checkpoint nhân logit lần cuối theo hệ số trong cấu hình.

| Vị trí | Nội dung |
|---|---|
| `tinh-chinh/<màn>/config.yaml` | Cấu hình quan sát, hành động và bước tinh chỉnh |
| `tinh-chinh/<màn>/chuoi-thao-tac.json` | Chuỗi thao tác dùng làm nhãn, kèm số liệu lượt chơi |
| `tinh-chinh/ma-nguon/` | Mã huấn luyện tinh chỉnh, môi trường và script chấm |
| `cac-lan-chay/app-<màn>/` | `progress.csv` và `evals.csv` của bản được chọn |

Ở 4-1, `progress.csv` chứa số liệu epoch 10 của bản đã chọn. `progress-chay-lai.csv` chứa 16 epoch của lần chạy lại độc lập.

## Checkpoint

Giải nén `Mario-RL-score-demo-checkpoints.zip` từ Drive vào thư mục `score-demo/`. Giữ nguyên các đường dẫn `tinh-chinh/<màn>/khoi-tao.pt`, `tinh-chinh/<màn>/truoc-hieu-chinh.pt` và `cac-lan-chay/app-<màn>/checkpoints/<màn>.pt`.

## Xuất và chấm lại

Môi trường tái tạo dùng Python 3.12, PyTorch `2.10.0+cu128`, SciPy `1.17.1` và các phiên bản trong `tai-tao/thu-vien-chung.txt`. Chạy từ `score-demo/`.

```bash
python tinh-chinh/tai-tao.py 1-1 --out ket-qua/1-1.pt
python tinh-chinh/tai-tao.py 4-1 --out ket-qua/4-1.pt
python tinh-chinh/tai-tao.py 7-1 --out ket-qua/7-1.pt
```

Các lệnh trên áp dụng hệ số cuối và kiểm tra từng tensor với checkpoint demo. Để chạy lại quá trình học, thêm `--train-again` và đổi đường dẫn đầu ra. Cờ này cho 4-1 chạy lại tối ưu AdamW. Kết quả đó có thể khác checkpoint epoch 10 đã lưu.

Chấm từ `score-demo/tinh-chinh/ma-nguon/` bằng script gốc với 20 lượt, seed 2026 và giới hạn 3.000 bước.

```bash
python -m mario_ppo.evaluate --ckpt ../../ket-qua/1-1.pt --episodes 20 --seed 2026
python -m mario_ppo.evaluate --ckpt ../../ket-qua/4-1.pt --episodes 20 --seed 2026
python -m mario_ppo.evaluate --ckpt ../../ket-qua/7-1.pt --episodes 20 --seed 2026
```

`PrefixStart` chỉ bật khi cấu hình huấn luyện có `prefix_start`. Ba cấu hình demo trong thư mục này dùng chuỗi thao tác làm nhãn cho bước tinh chỉnh và chạy chấm với `eval_mode=True`.
