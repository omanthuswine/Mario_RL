"""Ghi đường tập cho một mục tiêu Mario đang bỏ qua: đội ô "?", ăn sao, chui ống xuống hầm. Nối liền với cách chạy của chính Mario.

Mạng tự chạy tới gần mục tiêu; từ một chỗ rẽ ngẫu nhiên thì bấm ngẫu nhiên từng cụm, theo từng chặng:
    o    ô thấp: đội mở ô. Ô trên cao (hàng 3): đứng được lên hàng gạch dưới, rồi nhảy đội.
    sao  đội mở ô, rồi bắt được sao.
    ham  đứng được lên miệng ống, rồi bấm xuống.
Xong thì gọt: thay từng nút bằng nút mạng vốn hay bấm hơn, miễn vẫn tới đích. Đường tìm bừa có những nút mạng chỉ bấm một phần triệu, và chỗ tập
đặt ngay trước nút đó thì không ván nào thành công (đo được ở ô x = 1696: 0/12). Cuối cùng mạng chơi tiếp, phải sống và qua khỏi ô mới nhận.
Giữ đường dễ nhất, tức tổng -ln(xác suất mạng bấm từng nút) nhỏ nhất.

    python tung-bai/ghi_duong_o.py --ckpt ban-cuoi.pt --level 1-1 --mon o --o 1696 7 --bac 2 --hat 3 --out duong.json
    python tung-bai/ghi_duong_o.py --ckpt ban-cuoi.pt --level 4-1 --mon ham --o 1608 0 --bac 1 --out duong.json
"""
import argparse
import contextlib
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import load_model
from mario_ppo.ky_nang import SkillBonus
from mario_ppo.rom_fix import fixed_collision
from mario_ppo.wrappers import ButtonActions, GrayResize

GACH = 112  # RAM $CE khi Mario đứng trên hàng gạch dưới hoặc trên miệng ống cao 4 ô
XUONG = 10  # nút xuống trong bộ complex
DICH = {"o": "box", "sao": "star", "ham": "pipe"}


def lop(env, loai):
    while not isinstance(env, loai):
        env = env.env
    return env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--mon", choices=list(DICH), default="o")
    p.add_argument("--o", type=int, nargs=2, required=True, metavar=("X", "HANG"))
    p.add_argument("--bac", type=int, default=0, help="bậc sức mạnh ít nhất ở chỗ rẽ: 1 to, 2 có lửa")
    p.add_argument("--truoc", type=int, default=130, help="rẽ sớm nhất cách ô bao nhiêu điểm ảnh")
    p.add_argument("--cho", type=int, default=0)
    p.add_argument("--hat", type=int, default=0)
    p.add_argument("--giay", type=float, default=50)
    p.add_argument("--sua", action="store_true", help="ghi trên game đã sửa va chạm: ăn nấm xong hai game lệch nhau một khung nên đường không dùng chung được")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.hat)
    rng, (ox, hang), het = random.Random(a.hat), a.o, time.time() + a.giay
    mang, _ = load_model(a.ckpt)
    thuong = {"boxes": [a.o]} if a.mon != "ham" else {"pipe_at": ox}
    env = make_env(a.level, seed=0, skill_bonus={"coin": 0.0, **thuong}, normalize_reward=False, actions="complex", fix_collision=a.sua)
    nut, xam, sb, goc = lop(env, ButtonActions).action, lop(env, GrayResize).observation, lop(env, SkillBonus), env.unwrapped

    def bam(u, hds, anh=None):
        for hd in hds:
            for _ in range(4):
                u._frame_advance(nut(hd))
            if anh is not None:
                anh.append(xam(np.array(u.screen)))

    def may(hds=()):
        """Máy NES mới đã chạy các bước hds rồi lưu lại (mỗi máy chỉ giữ được một bản lưu)."""
        with fixed_collision() if a.sua else contextlib.nullcontext():
            u = type(goc)(*goc._ezpickle_args, **goc._ezpickle_kwargs)
        u.reset()
        bam(u, hds)
        u._backup()
        return u

    def ve(u):
        u._restore()
        u.done = False

    x = lambda u: int(u.ram[0x6D]) * 256 + int(u.ram[0x86])  # noqa: E731
    hong = lambda u: int(u.ram[0xE]) in (0x0B, 0x06) or int(u.ram[0xB5]) > 1  # noqa: E731
    bac = lambda u: int(u.ram[0x756])  # noqa: E731
    dung = lambda u, rong: int(u.ram[0x1D]) == 0 and int(u.ram[0xCE]) == GACH and abs(x(u) - ox) <= rong  # noqa: E731

    def mo(u):
        goc.ram[:] = u.ram  # dùng đúng hàm nhận ra ô đã mở của lúc học
        return bool(sb._box_is_open((ox, hang)))

    # Mỗi chặng: (đã tới đích chưa, dài nhất bao nhiêu bước, bấm thử những nút nào)
    chay_nhay = (0, 1, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9)
    chang = {"o": [(lambda u: dung(u, 40), 40, chay_nhay)] * (hang <= 4) + [(mo, 14 if hang <= 4 else 30, chay_nhay)],
             "sao": [(mo, 30, chay_nhay), (lambda u: int(u.ram[0x79F]) > 0, 45, chay_nhay)],
             "ham": [(lambda u: dung(u, 9), 45, chay_nhay), (lambda u: int(u.ram[0x74E]) == 2, 12, (XUONG, XUONG, 0, 1, 6))]}[a.mon]

    def xs(anh):
        with torch.no_grad():
            q = torch.softmax(mang(torch.as_tensor(np.stack(anh)[None]))[0], -1)[0].numpy()
        return np.concatenate([q, np.full(12 - len(q), 1e-3)])  # mạng 7 nút: 5 nút mới coi như ít bấm

    def tren_duong(u, anh0, hds):
        """Chạy hds từ chỗ rẽ -> (xác suất 12 nút trước mỗi bước, số bước tới lúc đạt đích cuối hoặc None)."""
        ve(u)
        anh, qs = deque(anh0, maxlen=4), []
        for k, hd in enumerate(hds):
            qs.append(xs(anh))
            bam(u, [hd], anh)
            if hong(u):
                return qs, None
            if chang[-1][0](u):
                return qs, k + 1
        return qs, None

    kho = lambda qs, hds: float(sum(min(-np.log(q[h] + 1e-12), 12.0) for q, h in zip(qs, hds)))  # noqa: E731

    tot, lan, toi, song = None, 0, 0, 0
    while time.time() < het:
        # 1. mạng tự chạy từ đầu màn tới quanh mục tiêu; nhớ ảnh ở từng chỗ rẽ
        u = may()
        anh = deque([xam(np.array(u.screen))] * 4, maxlen=4)
        dau, re = [0] * a.cho, []
        bam(u, dau, anh)
        while len(dau) < a.cho + 420 and not hong(u) and x(u) < ox + 70:
            if x(u) >= ox - a.truoc and bac(u) >= a.bac:
                if a.mon != "ham" and mo(u):
                    break  # mạng tự đội được rồi
                re.append((len(dau), list(anh)))
            q = xs(anh)
            dau.append(int(rng.choices(range(12), weights=q / q.sum())[0]))
            bam(u, dau[-1:], anh)
        if len(re) < 3 or hong(u):
            continue
        for _ in range(3):
            tu, anh0 = rng.choice(re)
            u, them = may(dau[:tu]), []
            bac0 = bac(u)
            # 2. bấm ngẫu nhiên qua từng chặng
            for dich, gioi, nut_thu in chang:
                ngan, moc = None, time.time() + 4
                while time.time() < min(moc, het):
                    ve(u)
                    lan, thu = lan + 1, []
                    on = lambda u: not hong(u) and bac(u) >= bac0 and (abs(x(u) - ox) < 190 or int(u.ram[0x74E]) == 2)  # noqa: E731
                    while len(thu) < gioi and on(u) and not dich(u):
                        for h in [rng.choice(nut_thu)] * rng.choice((1, 1, 2, 2, 3, 4, 6, 8)):
                            bam(u, [h])
                            thu.append(h)
                            if dich(u):
                                break
                    if on(u) and dich(u):
                        ngan = thu
                        break
                if ngan is None:
                    break
                them += ngan
                u = may(dau[:tu] + them)
            else:
                toi += 1
                # 3. gọt cho giống thói quen của mạng
                u = may(dau[:tu])
                qs, n = tren_duong(u, anh0, them)
                if n is None:
                    continue
                them, gia, moc, i, im = them[:n], kho(qs[:n], them[:n]), time.time() + 7, 0, 0
                while time.time() < min(moc, het) and im < len(them):
                    i, im = i % len(them), im + 1
                    for h in np.argsort(-qs[i])[:3]:
                        if qs[i][h] <= 2 * qs[i][them[i]]:
                            break
                        thu = [*them[:i], int(h), *them[i + 1:], 0, 0]
                        qs2, n = tren_duong(u, anh0, thu)
                        if n is not None and kho(qs2[:n], thu[:n]) < gia - 0.1:
                            them, qs, gia, im = thu[:n], qs2[:n], kho(qs2[:n], thu[:n]), 0
                            break
                    i += 1
                if tot is not None and gia >= tot[0]:
                    continue
                # 4. mạng chơi tiếp: phải sống và qua khỏi ô (dưới hầm thì mạng chưa biết đường ra, không đòi)
                tiep = [0] * 16
                if a.mon != "ham":
                    for _ in range(4):
                        ve(u)
                        anh, tiep = deque(anh0, maxlen=4), []
                        bam(u, them, anh)
                        while len(tiep) < 110 and not hong(u) and x(u) <= ox + 200:
                            q = xs(anh)
                            tiep.append(int(rng.choices(range(12), weights=q / q.sum())[0]))
                            bam(u, tiep[-1:], anh)
                        if not hong(u) and x(u) > ox + 200:
                            break
                        tiep = None
                    if tiep is None:
                        continue
                song += 1
                tot = (gia, dau[:tu] + them + tiep, tu, max(float(-np.log(q[h] + 1e-12)) for q, h in zip(qs, them)))
    ket = f"{a.level} {a.mon} {a.o}, chờ {a.cho}, hạt {a.hat}: {lan} lần thử, tới đích {toi}, nhận {song}"
    if tot is None:
        raise SystemExit(ket)
    gia, hds, re, te = tot
    # 5. phát lại trên môi trường học để ghi đúng khung đạt đích
    env.reset(seed=0)
    ghi, xs_, moc = [nut(h) for h in hds for _ in range(4)], [], None
    for f, b in enumerate(ghi, 1):
        _, _, chet, _, info = sb.step(b)
        xs_.append(int(info["x_pos"]))
        moc = f if moc is None and info["skills"][DICH[a.mon]] else moc
        assert not chet, "phát lại thì chết"
    assert moc, "phát lại không tới đích"
    print(f"{ket}; rẽ ở khung {4 * re} (x {xs_[4 * re - 1]}), đạt ở khung {moc}, độ khó {gia:.1f}, nút khó nhất e^-{te:.1f}", flush=True)
    Path(a.out).write_text(json.dumps({"tu": f"{Path(a.ckpt).parts[-3]} tự chạy, chờ {a.cho} bước", "level": a.level, "bat_dau": 4 * a.cho, "mon": a.mon, "sua": a.sua,
                                       "o": a.o, "re": 4 * re, "kho": round(gia, 1), "moc": {f"an_{a.mon}": moc}, "nut": ghi, "x": xs_}), encoding="utf-8")


if __name__ == "__main__":
    main()
