# Ghi chú TV1 (Quốc Anh)

## Cài đặt (cho mục 1 của báo cáo)

- Phần đã cài:
  - `wrappers.py`, ba wrapper bắt buộc (nhánh `tv1/wrappers`, qua 7/7 `tests/test_wrappers.py`):
    - `FrameSkip`: lặp một hành động `skip` khung, cộng dồn phần thưởng véc-tơ (float32), dừng sớm khi lượt kết thúc hoặc bị cắt, quan sát là max theo điểm ảnh của 2 khung cuối.
    - `GrayResize`: RGB 240×256 → xám 84×84 uint8 theo độ sáng (`cv2.COLOR_RGB2GRAY`), cập nhật `observation_space`.
    - `ScalarizeReward`: `w · r` trả `float` của Python, giữ véc-tơ gốc trong `info["vector_reward"]`, ném `ValueError` nếu số trọng số sai.
  - `wrappers.py`, ba wrapper mẹo (phần "Wrapper bổ sung của nhóm"):
    - `StickyAction(env, prob)`: với xác suất `prob` (0 ≤ prob < 1) thực thi lại hành động của bước trước thay cho hành động mới.
    - `FlagBonus(env, bonus)`: cộng `bonus` vào thành phần x_pos ở bước chạm cờ, tối đa một lần mỗi lượt.
    - `NoProgressTruncation(env, max_steps, as_terminal=False)`: cắt lượt khi x không vượt được x lớn nhất của lượt trong `max_steps` bước tác tử liên tiếp; thêm `info["no_progress"] = True`.
  - `env.py`, khối `if not eval_mode:` của `make_env`: bật mẹo theo khóa trong `env:` của cấu hình. Mọi khóa mặc định tắt:

    | Khóa | Kiểu | Giá trị tắt | Ý nghĩa |
    |---|---|---|---|
    | `sticky_prob` | số thực 0–1 | `0.0` | xác suất hành động dính mỗi bước tác tử |
    | `flag_bonus` | số thực | `0.0` | thưởng cờ, đơn vị phần thưởng **sau** trọng số |
    | `max_no_progress_steps` | số nguyên | `0` | số bước tác tử không tiến thì cắt lượt |
    | `no_progress_as_terminal` | bool | `false` | `true` thì lượt bị cắt trả `terminated` (chỉ cho E3) |

    Khóa lạ (gõ sai tên) sinh `warnings.warn`, không ném lỗi, vì `evaluate.py` truyền nguyên `env_cfg` của checkpoint vào `make_env`.
  - Thứ tự khi huấn luyện, từ trong ra ngoài: `FrameSkip → StickyAction → FlagBonus → RandomNoopStart → NoProgressTruncation → ScalarizeReward → GrayResize → FrameStack → RecordEpisodeStatistics → NormalizeReward`.
    - Cả ba mẹo nằm sau `FrameSkip`, nên một "bước" là một quyết định của tác tử (4 khung). Chúng nằm trước `ScalarizeReward`, nên phần thưởng còn là véc-tơ 5 chiều.
    - `StickyAction` nằm trong `RandomNoopStart`, nên các NOOP đầu lượt cũng đi qua nó. Điều này vô hại vì NOOP lặp lại vẫn là NOOP.
  - `tests/test_wrappers_tricks.py`: 28 bài kiểm tra.
    - Dùng môi trường giả điều khiển được chuỗi x_pos, thời điểm kết thúc và `flag_get`.
    - Dùng `make_env` thật để kiểm tra: `eval_mode=True` bỏ qua mọi mẹo; khi huấn luyện đủ wrapper và đúng thứ tự; `flag_bonus` chia `weights[0]`; `weights[0] ≤ 0` thì báo lỗi; khóa lạ thì cảnh báo; không có khóa mẹo nào thì chuỗi wrapper giữ nguyên như trước.
- Lựa chọn quan trọng và lý do:
  - **Max của 2 khung cuối trong `FrameSkip`**: NES vẽ sprite xen kẽ giữa các khung (nhấp nháy), nên chỉ lấy khung cuối có thể mất Goomba hoặc Mario. Max theo điểm ảnh giữ được cả hai. Cách này giống `MaxAndSkipEnv` của bài DQN Atari.
  - **`INTER_AREA` khi thu nhỏ**: lấy trung bình theo vùng, ít răng cưa và nhiễu hơn `INTER_LINEAR` khi giảm 240×256 → 84×84.
  - **`flag_bonus` chia `weights[0]`**:
    - Người chạy nghĩ theo phần thưởng sau trọng số, ví dụ "thưởng cờ 15".
    - `FlagBonus` cộng vào thành phần x_pos **trước** `ScalarizeReward`, sau đó thành phần này bị nhân với `weights[0]`.
    - Vì vậy `make_env` truyền `flag_bonus / weights[0]` để sau trọng số đúng bằng `flag_bonus` (hợp đồng mục 2). Nếu `weights[0] ≤ 0` thì không quy đổi được, nên ném `ValueError` thay vì âm thầm đổi dấu hoặc chia cho 0.
  - **`NoProgressTruncation` đặt sau `RandomNoopStart`**: nếu đặt trong, các bước NOOP đầu lượt (đến 30 bước, Mario đứng yên) bị tính là "không tiến" và ăn vào ngân sách `max_no_progress_steps`. Đặt ngoài thì bộ đếm bắt đầu khi tác tử thật sự điều khiển.
  - **Mặc định `truncated`, không phải `terminated`** (Pardo et al. 2018, "Time Limits in Reinforcement Learning"):
    - Giới hạn "không tiến" không nằm trong trạng thái mà mạng nhìn thấy. Nếu coi là kết thúc thật, giá trị trạng thái đó bị kéo về 0 một cách vô lý, và tác tử học rằng đứng yên là "chết".
    - Với `truncated=True`, `train.py` bootstrap từ quan sát cuối (`final_values` trong GAE).
    - `no_progress_as_terminal: true` chỉ để làm thí nghiệm E3, kiểm chứng điều này.
  - **`StickyAction` dùng `self.np_random`**: bộ sinh số ngẫu nhiên của môi trường được đặt lại theo `reset(seed=...)`, nên cùng seed cho cùng chuỗi hành động. Như vậy lần chạy tái tạo được (quy định 3.5.4), khác với dùng `random`/`np.random` toàn cục. Hành động thực sự được thực thi được lưu làm `last_action`, đúng theo Machado et al. 2018.
  - **Wrapper không sửa dữ liệu của wrapper bên trong**: `FlagBonus` chép phần thưởng sang mảng mới, `NoProgressTruncation` và `ScalarizeReward` tạo `dict` `info` mới.
- Lỗi đã gặp và cách sửa:
  - **nes_py lỗi access violation khi đường dẫn có tiếng Việt.**
    - Repo cũ nằm ở `D:\Học tăng cường\BTL\Mario_RL`; `make_env` làm Python chết ngay khi nạp ROM.
    - Phát hiện: gán thư mục sang một ổ ảo không dấu bằng `subst` (ví dụ `subst X: "D:\Học tăng cường\BTL"`) rồi chạy từ `X:\Mario_RL`. Khi đó lỗi biến mất, nên nguyên nhân là đường dẫn có ký tự ngoài ASCII mà DLL trình giả lập không đọc được.
    - Sửa: chuyển repo sang `D:\RL\Mario_RL`, đường dẫn không dấu. `.venv` cũng phải tạo lại, vì venv ghi cứng đường dẫn cũ.
  - **Lệnh `python` mặc định là 3.13.5** (của miniconda, đứng đầu PATH), nằm ngoài khoảng 3.10–3.12 mà các gói (nes_py, gym-super-mario-bros, mo-gymnasium) hỗ trợ. Sửa: tạo venv bằng `py -3.12 -m venv .venv`; trình khởi chạy `py` chọn đúng bản 3.12 đã cài.
  - **Không xóa được `.venv` cũ** vì tiện ích isort của VS Code đang chạy `python.exe` của venv đó. Cách vòng qua: đổi tên `python.exe` sang `python.exe.old` (Windows cho đổi tên tệp đang chạy) rồi tạo venv mới đè lên. Có thể xóa tệp `.old` sau khi đóng VS Code.
  - Kiểm tra thật: chạy `make_env("1-1", seed=0, max_no_progress_steps=50, noop_max=0)` và chỉ bấm NOOP. Lượt bị cắt ở **bước 51** với `truncated=True`, `info["no_progress"]=True`, x_pos = 40. Nếu `no_progress_as_terminal=True` thì cũng ở bước 51 nhưng trả `terminated=True`. Bước 51 chứ không phải 50 vì `reset()` của mo-supermario không trả `x_pos`, nên bước đầu chỉ đặt mốc x.
- Phần đã duyệt chéo cho ai, điều mình hiểu ra khi duyệt: (chưa; sẽ duyệt `tv2/model`, `tv2/train` của TV2)

## Máy

- CPU: Intel Core i5-1135G7 @ 2.40 GHz, 4 lõi / 8 luồng
- RAM: 8 GB (Windows thấy 7.7 GB; lúc đo còn trống khoảng 1.2 GB)
- GPU: Intel Iris Xe Graphics (tích hợp, không có GPU NVIDIA)
- Ổ đĩa: C: còn 8.8 GB / 99.6 GB; D: còn 66.7 GB / 138.0 GB
- Hệ điều hành: Windows 10 Pro 22H2 (10.0.19045); Python 3.12.4; torch 2.15.0+cpu
- sps: (đo ở lần chạy thử 200k bước)

## Lần chạy

(chưa có)
