"""Tìm một dãy nút lấy được hoa ở màn 1-1, để làm CHỖ TẬP khi huấn luyện (start_replay). Hai đường:

--duong cao:  ô cao x = 1744 (đã to nhờ ăn nấm ở x = 1248);
--duong thap: ăn nấm ở x = 336 trước (đường 1-1-nam336 rồi đi về phía nấm), nên ô x = 1248 ở hàng thấp ra hoa.

Đoạn đầu do một checkpoint của nhóm tự chơi (đã to nhờ ăn nấm ở x = 1248); từ gần ô cao thì thử ngẫu nhiên các cụm nút tới khi
đội được ô và ăn được hoa. Mạng KHÔNG học chép dãy nút này: nó chỉ dùng để đưa Mario tới chỗ tập, còn lại PPO tự học.

    python thu-sai/tim_duong_hoa.py --ckpt <v16-san.pt> --seed 0 --out mario_ppo/khoi_dau/1-1-hoa.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import load_model
from mario_ppo.ky_nang import SkillBonus

R, L, A, B = 0x80, 0x40, 0x01, 0x02
CUM = (R, L, A, R | A, L | A, 0, R | B, R | A | B, L | A | B)


def x_mario(r):
    return int(r[0x6D]) * 256 + int(r[0x86])


def o(r, x, y):
    return int(r[0x500 + 208 * ((x // 256) % 2) + 16 * y + x % 256 // 16])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--giay", type=float, default=50)
    p.add_argument("--duong", choices=("cao", "thap"), default="cao")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    model, ck = load_model(a.ckpt)
    model.eval()
    nut = []
    goc_step = SkillBonus.step

    def ghi(self, action):
        nut.append(int(action))
        return goc_step(self, action)

    SkillBonus.step = ghi
    torch.manual_seed(a.seed)
    env = make_env("1-1", seed=a.seed, skill_bonus={"coin": 0.0}, normalize_reward=False, actions=ck["config"]["env"]["actions"])
    obs, _ = env.reset(seed=a.seed)
    sb = env
    while not isinstance(sb, SkillBonus):
        sb = sb.env
    u = sb.env.unwrapped
    r = u.ram
    moc = {}
    if a.duong == "thap":
        dau = json.loads(Path("mario_ppo/khoi_dau/1-1-nam336.json").read_text(encoding="utf-8"))["nut"]
        for b in dau:
            sb.step(b)
        while int(r[0x756]) == 0:  # đi về phía nấm
            ix = int(r[0x73]) * 256 + int(r[0x8C])
            if sb.step(R if ix >= x_mario(r) else L)[2] or len(nut) > 800:
                raise SystemExit("không ăn được nấm ở x = 336")
        moc["an_nam"] = len(nut)
        for _ in range(4):  # nạp lại 4 ảnh cho mạng
            obs, *_ = env.step(0)
    tu_x, o_dich, x_max = (1660, (1744, 3), 1900) if a.duong == "cao" else (1190, (1248, 7), 1400)
    while x_mario(r) < tu_x:
        obs, _, te, tr, _ = env.step(int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0]))
        if te or tr:
            raise SystemExit("chết trước khi tới chỗ tìm")
    print(f"seed {a.seed}: tới x {x_mario(r)} sau {len(nut)} khung, bậc {int(r[0x756])}", flush=True)
    rng, het = random.Random(a.seed), time.time() + a.giay

    def thu(goc, muc_tieu, dai):
        """Thử ngẫu nhiên từ trạng thái đã lưu (goc khung đầu của nut) tới khi muc_tieu() đúng."""
        u._backup()
        n = 0
        while time.time() < het:
            n += 1
            u._restore()
            u.done = False
            day = []
            while len(day) < dai:
                c, k = rng.choice(CUM), rng.choice((4, 8, 12, 16, 24, 32))
                for _ in range(k):
                    u._frame_advance(c)
                    day.append(c)
                    if int(r[0xE]) in (0x0B, 0x06) or int(r[0xB5]) > 1 or int(r[0x756]) == 0 or x_mario(r) > x_max:
                        break
                    if muc_tieu():
                        return day, n
                else:
                    continue
                break
        return None, n

    buoc = [("doi_o_hoa", lambda: o(r, *o_dich) in (0xC4, 0x23, 0x00), 200), ("an_hoa", lambda: int(r[0x756]) == 2, 400)]
    if a.duong == "cao":
        buoc.insert(0, ("tren_o_thap", lambda: r[0x1D] == 0 and abs(x_mario(r) - 1744) <= 12 and int(r[0xCE]) < 125, 260))
    for ten, muc, dai in buoc:
        day, n = thu(len(nut), muc, dai)
        if day is None:
            raise SystemExit(f"seed {a.seed}: không tìm được '{ten}' sau {n} lần thử; mốc {moc}")
        nut.extend(day)
        moc[ten] = len(nut)
        print(f"seed {a.seed}: {ten} ở khung {len(nut)}, x {x_mario(r)}, y {int(r[0xCE])}, {n} lần thử", flush=True)
    env2 = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, normalize_reward=False)  # phát lại từ đầu để kiểm và ghi x
    s2 = env2
    while not isinstance(s2, SkillBonus):
        s2 = s2.env
    env2.reset(seed=0)
    xs = []
    for b in nut:
        xs.append(int(s2.env.step(b)[4]["x_pos"]))
    if int(s2.env.unwrapped.ram[0x756]) != 2:
        raise SystemExit("phát lại không ra Mario có lửa")
    Path(a.out).write_text(json.dumps({"tu": f"{Path(a.ckpt).name} seed {a.seed} rồi thử ngẫu nhiên", "level": "1-1", "moc": moc,
                                       "nut": nut, "x": xs}), encoding="utf-8")
    print(f"seed {a.seed}: OK, {len(nut)} khung")


if __name__ == "__main__":
    main()
