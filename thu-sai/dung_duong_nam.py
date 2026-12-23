"""Dựng đường "đứng chờ nấm" cho khởi đầu sát đích (start_replay): đường mạng gốc tới lúc nấm (loại 0) chui ra, rồi đứng yên
--cho khung. Kiểm: từ cuối đường, đi về phía nấm thì ăn được.

    python thu-sai/dung_duong_nam.py --vao mario_ppo/khoi_dau/1-1-e0.json --out mario_ppo/khoi_dau/1-1-nam.json
"""
import argparse
import json
from pathlib import Path

from mario_ppo.env import make_env
from mario_ppo.ky_nang import SkillBonus

RIGHT, LEFT, NOOP = 0b10000000, 0b01000000, 0  # byte nút NES


def tim(env):
    while not isinstance(env, SkillBonus):
        env = env.env
    return env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vao", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--level", default="1-1")
    p.add_argument("--cho", type=int, default=100, help="số khung đứng yên sau khi nấm bắt đầu chui ra")
    a = p.parse_args()
    nut = json.loads(Path(a.vao).read_text(encoding="utf-8"))["nut"]
    env = make_env(a.level, seed=0, skill_bonus={"coin": 0.0}, normalize_reward=False)
    sb = tim(env)
    env.reset(seed=0)
    ram = sb.env.unwrapped.ram
    for f, b in enumerate(nut):
        _, _, te, tr, info = sb.env.step(b)
        if ram[0x14] and ram[0x1B] == 0x2E and ram[0x39] == 0:
            break
    else:
        raise SystemExit("đường đã ghi không làm nấm chui ra")
    duong, xs = list(nut[: f + 1]), []
    for _ in range(a.cho):
        _, _, te, tr, info = sb.env.step(NOOP)
        duong.append(NOOP)
    print(f"nấm chui ra ở khung {f}, Mario x {info['x_pos']}; đường dài {len(duong)} khung")
    for t in range(400):  # đi về phía nấm
        ix, mx = int(ram[0x73]) * 256 + int(ram[0x8C]), int(info["x_pos"])
        b = (RIGHT if ix >= mx else LEFT) if ram[0x14] else RIGHT
        _, _, te, tr, info = sb.env.step(b)
        if int(ram[0x756]) > 0:
            print(f"ăn được nấm sau {t} khung, x {info['x_pos']}")
            break
        if te or tr:
            raise SystemExit("chết hoặc hết lượt trước khi ăn được")
    else:
        raise SystemExit("không ăn được nấm")
    env2 = make_env(a.level, seed=0, skill_bonus={"coin": 0.0}, normalize_reward=False)  # ghi x từng khung
    sb2 = tim(env2)
    env2.reset(seed=0)
    for b in duong:
        xs.append(int(sb2.env.step(b)[4]["x_pos"]))
    Path(a.out).write_text(json.dumps({"tu": a.vao, "level": a.level, "nam_khung": f, "nut": duong, "x": xs}), encoding="utf-8")


if __name__ == "__main__":
    main()
