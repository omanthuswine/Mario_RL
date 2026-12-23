"""Quay mỗi bản thành một video, các ván chạy nối tiếp, phóng to nét, 60 hình/giây: ván đầu tiên của mỗi seed, đúng cách chơi lúc chấm.

    python scripts/quay_video.py xem <bản> <seed> <seed> ...          # chỉ chơi, in Mario làm được gì để chọn seed
    python scripts/quay_video.py quay <bản> <thư mục ra> <seed> ...   # quay các seed đã chọn, theo thứ tự ghi

<bản>: ba bản đã nộp 1-1, 4-1, 7-1; bốn bản dạy từng bài 1-1-sao, 1-1-ham, 4-1-o, 4-1-ham. Sau khi chạm cờ thì quay thêm đoạn game tự cho Mario tụt cột cờ, đi vào lâu đài.
Mạng chơi trên bản hình khối như lúc chấm. Hình trong video lấy từ bản đồ họa gốc của game bấm y hệt từng nút; bộ nhớ hai bên được so từng nhịp,
lệch một byte là dừng, nên video đúng là ván đó.
"""
import json
import sys
from pathlib import Path

import mo_gymnasium as mo
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mario_ppo.env import make_env, parse_level  # noqa: E402
from mario_ppo.evaluate import load_model  # noqa: E402
from mario_ppo.ky_nang import SKILLS  # noqa: E402

G = Path("runs/tung-bai/ban-cuoi")
BAN = {  # tên bản: màn, checkpoint, chữ trên video, chữ đầu tên tệp (theo thứ tự chiếu)
    "1-1": ("1-1", "runs/1-1/e0-s1/checkpoints/step_004997120.pt", "Màn 1-1, chạm cờ", "Mở đầu 1"),
    "4-1": ("4-1", "runs/qua-dem/4-1-s2/checkpoints/step_004997120.pt", "Màn 4-1, chạm cờ", "Mở đầu 2"),
    "7-1": ("7-1", "runs/7-1/tv4-7-1-10m-s1/checkpoints/step_009998336.pt", "Màn 7-1, chạm cờ", "Mở đầu 3"),
    "1-1-sao": ("1-1", G / "1-1-bai-8.pt", "Màn 1-1, ăn đồ bắt sao", "Video 1"),
    "1-1-ham": ("1-1", G / "1-1-chui-ham.pt", "Màn 1-1, chui hầm", "Video 2"),
    "4-1-o": ("4-1", G / "4-1-bai-5.pt", "Màn 4-1, đội ô nhặt xu", "Video 3"),
    "4-1-ham": ("4-1", G / "4-1-chui-ham.pt", "Màn 4-1, ăn nấm rồi chui hầm", "Video 4")}
PHONG, CAO = 4, 64  # phóng to mấy lần, chiều cao dải chữ


def choi(model, ck, man, seed, hinh=None):
    env = make_env(man, **{k: v for k, v in ck["config"]["env"].items() if k in ("actions", "frame_skip", "frame_stack", "size")},
                   normalize_reward=False, skill_bonus=dict.fromkeys(SKILLS, 0.0))
    noop = int(np.random.default_rng(seed).integers(0, 31, size=20)[0])
    torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    u, ram = env.unwrapped, env.unwrapped.ram
    if hinh is not None:
        dep = mo.make("mo-supermario-v0", target=parse_level(man), rom_mode="vanilla")
        dep.reset(seed=seed)
        v = dep.unwrapped
        assert np.array_equal(u.ram, v.ram), "hai bản lệch nhau ngay từ đầu"
        buoc, buoc_v, tien = u.step, v.step, v._frame_advance

        def tien_v(b):  # khung game tự chạy, ví dụ lúc chui ống
            tien(b)
            hinh.append(v.screen.copy())

        def step(b):
            kq = buoc(b)
            buoc_v(b)
            hinh.append(v.screen.copy())
            assert np.array_equal(u.ram, v.ram), "hai bản lệch nhau"
            return kq
        u.step, v._frame_advance = step, tien_v
    xong, n, ham = False, 0, 0
    while not xong and n < 3000:
        a = 0 if n < noop else int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0])
        obs, _, t, c, info = env.step(a)
        xong, n = t or c, n + 1
        ham |= int(ram[0x74E]) == 2
    if hinh is not None and info["flag_get"]:
        for _ in range(230):
            v._frame_advance(0)
    s = info["skills"]
    env.close()
    return {"seed": seed, "co": bool(info["flag_get"]), "ham": int(ham), "nam_hoa": int(s["power_up"]), "mat": int(s["power_down"]), "sao": int(s["star"]),
            "lua": int(s["fire"]), "quai": int(s["stomp"] + s["fire"] + s["bump"]), "xu": int(s["coin"]), "giay": round((n - noop) * 4 / 60, 1), "cho": noop}


def ghi(g, hinh, chu):
    from PIL import Image, ImageDraw, ImageFont
    w = hinh[0].shape[1] * PHONG
    dai = Image.new("RGB", (w, CAO), "#20365D")
    ImageDraw.Draw(dai).text((24, CAO / 2), chu, font=ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 34), fill="white", anchor="lm")
    dai = np.asarray(dai)
    for f in hinh + [hinh[-1]] * 30:
        g.append_data(np.concatenate([dai, f.repeat(PHONG, 0).repeat(PHONG, 1)]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    viec, ten, *con = sys.argv[1:]
    man, tep, mo_ta, dau = BAN[ten]
    model, ck = load_model(tep)
    model.eval()
    ra = None
    if viec == "quay":
        import imageio.v2 as iio
        ra = iio.get_writer(Path(con.pop(0)) / f"{dau} - {mo_ta}.mp4", fps=60, codec="libx264", macro_block_size=16,
                            output_params=["-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p"])
    for seed in map(int, con):
        hinh = [] if ra else None
        with torch.no_grad():
            kq = choi(model, ck, man, seed, hinh)
        if ra:
            ghi(ra, hinh, f"{mo_ta}   ·   seed {seed}")
        print(json.dumps(kq), flush=True)
    if ra:
        ra.close()
