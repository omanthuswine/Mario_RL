"""Ghi lại dãy nút (byte NES, từng khung) mà một checkpoint bấm trong một ván, để SkillBonus phát lại một đoạn đầu
ngẫu nhiên khi bắt đầu lượt HỌC (khởi đầu giữa màn, env.skill_bonus... start_replay). Game gốc tất định từ lúc reset,
nên phát lại đúng dãy nút là tới đúng chỗ cũ.

    python thu-sai/ghi_duong_e0.py --ckpt goc/1-1.pt --level 1-1 --out mario_ppo/khoi_dau/1-1-e0.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import load_model
from mario_ppo.ky_nang import SkillBonus


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fix-collision", action="store_true", help="ghi trên game đã sửa lỗi va chạm, như lúc học B3 (4-1)")
    p.add_argument("--toi-da-khung", type=int, default=0, help="dừng sau từng này khung (mạng hay đứng lì, không về đích)")
    p.add_argument("--cho", type=int, default=0, help="đứng chờ từng này nhịp (4 khung) ở đầu màn, như giao thức chấm")
    a = p.parse_args()
    torch.set_num_threads(2)
    model, _ = load_model(a.ckpt)
    model.eval()
    bo_nut = torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]["env"]["actions"]
    nut, xs = [], []
    goc_step = SkillBonus.step

    def ghi(self, action):
        out = goc_step(self, action)
        nut.append(int(action))
        xs.append(int(out[4].get("x_pos", 0)))
        return out

    SkillBonus.step = ghi
    torch.manual_seed(a.seed)
    env = make_env(a.level, seed=a.seed, skill_bonus={"coin": 0.0}, normalize_reward=False,
                   fix_collision=a.fix_collision, actions=bo_nut)
    obs, _ = env.reset(seed=a.seed)
    for _ in range(a.cho):
        obs = env.step(0)[0]
    while True:
        obs, _, term, trunc, info = env.step(int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0]))
        if term or trunc or 0 < a.toi_da_khung <= len(nut):
            break
    print(f"{len(nut)} khung, x cuối {info['x_pos']}, chạm cờ {info['flag_get']}, lên bậc {info['skills']['power_up']}")
    Path(a.out).write_text(json.dumps({"ckpt": str(a.ckpt), "level": a.level, "flag": bool(info["flag_get"]),
                                       "nut": nut, "x": xs}), encoding="utf-8")


if __name__ == "__main__":
    main()
