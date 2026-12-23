"""Đếm kỹ năng của một checkpoint: hạ quái, xu, nấm/hoa, độ cao chạm cờ, thời gian về đích.

    python thu-sai/cham_ky_nang.py --ckpt <checkpoint.pt> --level 1-1 --out ket-qua.json --video choi.mp4

Chạy đúng giao thức của đề (game gốc, NOOP 0-30 và xúc xắc từ seed, chọn nút bằng lấy mẫu), chỉ thêm bộ đếm.
Không thay mario_ppo/evaluate.py: tỉ lệ chạm cờ để báo cáo vẫn lấy từ lệnh của đề.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mario_ppo.env import make_env  # noqa: E402
from mario_ppo.evaluate import load_model  # noqa: E402
from mario_ppo.ky_nang import SKILLS  # noqa: E402

TEN = {"coin": "xu", "stomp": "giẫm", "fire": "ném lửa", "bump": "hạ cách khác", "item": "vật phẩm hiện ra", "power_up": "nấm/hoa ăn được",
       "power_down": "mất nấm/lửa", "star": "sao", "life": "mạng", "flag_top": "độ cao cờ (0-1)", "pipe": "xuống hầm"}
# Chỉ giữ phần quan sát và hành động; mọi mẹo huấn luyện đều tắt, bộ đếm có thưởng 0.
GIU = ("actions", "frame_skip", "frame_stack", "size")


def cham(ckpt, level, episodes, seed, max_steps=3000, video=None):
    model, ck = load_model(ckpt)
    model.eval()
    env_cfg = {k: v for k, v in ck["config"]["env"].items() if k in GIU}
    env = make_env(level, **env_cfg, normalize_reward=False, record_frames=video is not None,
                   skill_bonus=dict.fromkeys(SKILLS, 0.0))
    noops = np.random.default_rng(seed).integers(0, 31, size=episodes)
    torch.manual_seed(seed)
    luot, frames, best = [], None, None
    for i, n in enumerate(noops):
        obs, info = env.reset(seed=seed + i)
        done, steps = False, 0
        for _ in range(int(n)):
            obs, _, term, trunc, info = env.step(0)
            if term or trunc:
                done = True
                break
        while not done and steps < max_steps:
            action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
            obs, _, term, trunc, info = env.step(int(action))
            done, steps = term or trunc, steps + 1
        r = {"flag": bool(info["flag_get"]), "x": int(info["x_pos"]), "steps": steps, **info["skills"]}
        luot.append(r)
        if video is not None:
            diem = (r["flag"], r["star"], r["fire"], r["stomp"] + r["bump"], r["coin"])
            if best is None or diem > best:
                best, frames = diem, list(env.get_wrapper_attr("frames"))
    env.close()
    if video is not None:
        import imageio.v3 as iio
        iio.imwrite(video, np.stack(frames), fps=60, codec="libx264")
    tb = {k: float(np.mean([r[k] for r in luot])) for k in ("flag", "x", "steps", *SKILLS)}
    return {"ckpt": str(ckpt), "level": level, "episodes": episodes, "seed": seed, "trung_binh": tb, "luot": luot}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out")
    p.add_argument("--video")
    a = p.parse_args()
    torch.set_num_threads(2)
    kq = cham(a.ckpt, a.level, a.episodes, a.seed, video=a.video)
    tb = kq["trung_binh"]
    print(f"{a.level}: chạm cờ {tb['flag']:.0%}, x {tb['x']:.0f}, {tb['steps']:.0f} bước | trung bình mỗi ván: "
          + ", ".join(f"{TEN[k]} {tb[k]:.2f}" for k in TEN))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
