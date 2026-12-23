"""Thống kê một checkpoint lấy được BAO NHIÊU TRÊN BAO NHIÊU thứ có trong màn: quái, ô có đồ, xu, nấm/hoa, sao, mạng.

    python thu-sai/thong_ke_man.py --ckpt <checkpoint.pt> --level 1-1 --out kq.json

Cùng giao thức và cùng seed với cham_ky_nang.py (20 ván, seed 2026) nên số quái, xu, nấm khớp với file ky-nang-*.json.
Đọc RAM chỉ để ĐẾM. Ô có đồ tìm trong bộ đệm bản đồ của game ($0500, hai trang 13 x 16 ô).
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

# Mã ô -> loại đồ trong ô
O = {0xC0: "xu", 0x5F: "xu", 0xC1: "nam", 0x55: "nam", 0x5A: "nam", 0x58: "nhieu-xu", 0x5D: "nhieu-xu", 0x57: "sao", 0x5C: "sao",
     0x60: "mang", 0x59: "mang", 0x5E: "mang"}
DA_MO = (0xC4, 0x23, 0x00)  # ô rỗng, ô đang nảy lên
GIU = ("actions", "frame_skip", "frame_stack", "size")


class Dem:
    def __init__(self, ram):
        self.ram, self.thay, self.mo = ram, {}, set()
        self.sao = self.mang = self.ham = 0
        self.truoc = (int(ram[0x79F]), int(ram[0x75A]))

    def buoc(self):
        r = self.ram
        sao, mang = int(r[0x79F]), int(r[0x75A])
        self.sao += int(sao > 0 and self.truoc[0] == 0)
        self.mang += int(mang == self.truoc[1] + 1)
        self.truoc = (sao, mang)
        if int(r[0x74E]) != 1:  # không ở trên mặt đất (đã chui ống xuống hầm)
            self.ham = 1
            return
        trang, mx = int(r[0x6D]), int(r[0x6D]) * 256 + int(r[0x86])
        ve = int(r[0x725]) * 16 + int(r[0x726])  # cột tiếp theo game sẽ vẽ
        for p in (trang, trang + 1):
            buf = np.asarray(r[0x500 + 208 * (p % 2): 0x500 + 208 * (p % 2) + 208]).reshape(13, 16)
            for y, x in zip(*np.nonzero(np.isin(buf, list(O)))):
                if p * 16 + int(x) >= ve:
                    continue  # cột này chưa vẽ, trong bộ đệm còn là ô của trang cũ
                self.thay.setdefault((p * 256 + int(x) * 16, int(y)), O[int(buf[y, x])])
            for (x, y) in self.thay:  # chỉ xét ô sát Mario: ô xa phía sau có thể đã bị trang mới ghi đè
                if x // 256 == p and abs(x - mx) <= 48 and int(buf[y, x % 256 // 16]) in DA_MO:
                    self.mo.add((x, y))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    model, ck = load_model(a.ckpt)
    model.eval()
    env = make_env(a.level, **{k: v for k, v in ck["config"]["env"].items() if k in GIU}, normalize_reward=False,
                   skill_bonus=dict.fromkeys(SKILLS, 0.0))
    noops = np.random.default_rng(a.seed).integers(0, 31, size=a.episodes)
    torch.manual_seed(a.seed)
    luot, thay = [], {}
    for i, n in enumerate(noops):
        obs, info = env.reset(seed=a.seed + i)
        dem, done, steps, an = Dem(env.unwrapped.ram), False, 0, []
        for _ in range(int(n)):
            obs, _, te, tr, info = env.step(0)
            done = done or te or tr
        while not done and steps < a.max_steps:
            truoc = info["skills"]["power_up"] if "skills" in info else 0
            obs, _, te, tr, info = env.step(int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0]))
            dem.buoc()
            if info["skills"]["power_up"] > truoc:
                an.append([int(info["x_pos"]), int(env.unwrapped.ram[0x39])])  # chỗ ăn, loại 0 nấm / 1 hoa
            done, steps = te or tr, steps + 1
        thay.update(dem.thay)
        luot.append({"flag": bool(info["flag_get"]), "x": int(info["x_pos"]), "steps": steps, **info["skills"], "an": an,
                     "sao": dem.sao, "mang": dem.mang, "ham": dem.ham, "mo": sorted(dem.mo)})
    env.close()
    mo = {f"{x},{y},{loai}": sum((x, y) in r["mo"] for r in luot) for (x, y), loai in sorted(thay.items())}
    kq = {"ckpt": a.ckpt, "buoc": int(ck.get("global_step", 0)), "level": a.level, "episodes": a.episodes, "seed": a.seed, "o_mo": mo, "luot": luot}
    Path(a.out).write_text(json.dumps(kq, ensure_ascii=False), encoding="utf-8")
    tb = lambda f: float(np.mean([f(r) for r in luot]))  # noqa: E731
    print(f"{a.out}: co {tb(lambda r: r['flag']):.2f} quai {tb(lambda r: r['stomp'] + r['fire'] + r['bump']):.2f} xu {tb(lambda r: r['coin']):.2f} "
          f"o {tb(lambda r: len(r['mo'])):.2f}/{len(mo)} nam/hoa {tb(lambda r: r['power_up']):.2f} sao {tb(lambda r: r['sao']):.2f} mang {tb(lambda r: r['mang']):.2f}")


if __name__ == "__main__":
    main()
