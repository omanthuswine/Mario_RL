"""Ghi đường tập NỐI LIỀN với cách chạy của chính Mario, để làm chỗ tập (start_replay) cho bài ăn nấm và bài ăn hoa.

Mạng tự chạy từ đầu màn; gần tới ô thì thử bấm ngẫu nhiên (phanh lại, đội ô) tới khi món đồ chui ra, rồi để một mạng đã biết ăn làm nốt.
Lấy đường ngắn nhất ăn được. Vì sao không dùng đường tìm bằng cách bấm ngẫu nhiên từ xa: đường đó đi khác hẳn cách Mario chạy, nên lùi chỗ
tập tới chỗ hai cách đi tách nhau là kẹt (1-1, khung 88-92). Trên đường này Mario chỉ phải học thêm đúng đoạn phanh và đội ô.

    python tung-bai/ghi_duong.py --ckpt chay.pt --an biet-an.pt --level 1-1 --mon nam --o 336 --out mario_ppo/khoi_dau/1-1-chay-0.json
    python tung-bai/ghi_duong.py --ckpt da-an-nam.pt --an biet-an-hoa.pt --level 1-1 --mon hoa --o 1248 --out mario_ppo/khoi_dau/1-1-hoa-0.json

--cho: số bước đứng yên ở đầu màn (lúc học và lúc chấm đều có 0..30 bước như vậy). --phan i/n: chỉ thử từ phần thứ i của các chỗ rẽ,
để chạy n tiến trình song song rồi giữ đường ngắn nhất. --sau-doi: chỉ rẽ SAU KHI chính mạng đã tự đội được ô (ô hoa: chạy qua là đội trúng
gần 9/10 ván), nên trước đó Mario không phải đổi thói quen nào.
"""
import argparse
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
from mario_ppo.wrappers import ButtonActions, GrayResize

BAC = {"nam": 1, "hoa": 2}  # bậc sức mạnh sau khi ăn được: 1 là to, 2 là có lửa
SO_NUT = {"nam": 7, "hoa": 10}  # bấm thử trong 7 nút của simple; hoa thêm trái + nhảy, trái + chạy (3 nút đầu trong 5 nút thêm của complex)


def lop(env, loai):
    while not isinstance(env, loai):
        env = env.env
    return env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="mạng đang học, tự chạy từ đầu màn (bài hoa: phải tự ăn được nấm)")
    p.add_argument("--an", help="mạng đã biết ăn món này khi ở gần ô; bỏ trống thì dùng --ckpt")
    p.add_argument("--level", required=True)
    p.add_argument("--mon", choices=list(BAC), default="nam")
    p.add_argument("--o", type=int, required=True, help="x của ô")
    p.add_argument("--cho", type=int, default=0)
    p.add_argument("--noi", help="phát lại đường đã ghi này trước (vd đường ăn nấm) rồi mới để mạng chạy tiếp; khi đó --cho bỏ qua")
    p.add_argument("--phan", default="0/1")
    p.add_argument("--hat", type=int, default=0)
    p.add_argument("--sau-doi", action="store_true")
    p.add_argument("--giay", type=float, default=45)
    p.add_argument("--fix-collision", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    i, n = map(int, a.phan.split("/"))
    torch.set_num_threads(1)
    torch.manual_seed(100 * a.cho + i + 10_000 * a.hat)
    rng = random.Random(100 * a.cho + i + 10_000 * a.hat)
    chay, _ = load_model(a.ckpt)
    an, _ = load_model(a.an or a.ckpt)
    # simple là đúng 7 nút đầu của complex nên một bảng nút dùng được cho cả hai loại mạng
    env = make_env(a.level, seed=0, skill_bonus={"coin": 0.0}, normalize_reward=False, actions="complex", fix_collision=a.fix_collision)
    env.reset(seed=0)
    nut, xam, u = lop(env, ButtonActions).action, lop(env, GrayResize).observation, env.unwrapped
    r, dich = u.ram, BAC[a.mon]
    mx = lambda: int(r[0x6D]) * 256 + int(r[0x86])  # noqa: E731
    hong = lambda: int(r[0xE]) in (0x0B, 0x06) or int(r[0xB5]) > 1  # noqa: E731
    do_ra = lambda: r[0x14] and int(r[0x1B]) == 0x2E  # noqa: E731

    def bam(hd, anh):
        for _ in range(4):
            u._frame_advance(nut(hd))
        anh.append(xam(np.array(u.screen)))

    def chon(mang, anh):
        with torch.no_grad():
            return int(mang.act(torch.as_tensor(np.stack(anh)[None]))[0])

    # 1. Mạng tự chạy từ đầu màn tới quanh ô, với đúng bậc sức mạnh cần có (bài hoa: đã ăn nấm); nhớ các bước ở quanh ô làm chỗ rẽ
    noi = json.loads(Path(a.noi).read_text(encoding="utf-8")) if a.noi else {"nut": [], "bat_dau": 4 * a.cho}
    truoc = [next(h for h in range(env.action_space.n) if nut(h) == b) for b in noi["nut"][::4]]
    a.cho = noi["bat_dau"] // 4
    for _ in range(30):
        env.reset(seed=0)
        anh, dau, re = deque([xam(np.array(u.screen))] * 4, maxlen=4), [], []
        for hd in truoc:
            dau.append(hd)
            bam(hd, anh)
        qua = 60 if a.sau_doi else 0  # đội xong Mario còn trôi đi một đoạn
        while mx() < a.o + 60 + qua and not hong() and len(dau) < a.cho + 400:
            if len(dau) >= a.cho and a.o - 110 <= mx() <= a.o + 40 + qua and int(r[0x756]) == dich - 1 and (do_ra() or not a.sau_doi):
                re.append((len(dau), list(anh)))
            dau.append(0 if len(dau) < a.cho else chon(chay, anh))
            bam(dau[-1], anh)
        if len(re) >= (3 if a.sau_doi else 5):
            break
    else:
        raise SystemExit("30 lượt không lượt nào tới được ô với đúng bậc sức mạnh")
    re = re[i::n]

    # 2. Từ mỗi chỗ rẽ: bấm ngẫu nhiên từng cụm tới khi món đồ chui ra (không cần mạng nên nhanh), rồi từ đó mạng biết ăn chơi tiếp, xen kẽ
    # với bấm ngẫu nhiên phòng khi mạng chưa từng thấy cảnh này
    tot, lan, doi, duoc = None, 0, 0, 0
    con_on = lambda: not hong() and dich - 1 <= int(r[0x756]) and a.o - 250 < mx() < a.o + 200  # noqa: E731

    def cum():
        return [rng.randrange(SO_NUT[a.mon])] * rng.choice((1, 1, 2, 3, 4))

    # Máy NES chỉ giữ được MỘT bản lưu, mà reset() cũng dùng bản lưu đó: về đầu màn đúng một lần, rồi đi tiếp từ chỗ rẽ trước tới chỗ rẽ sau
    env.reset(seed=0)
    toi = 0
    for buoc, anh0 in re:
        if toi:
            u._restore()
        u.done = False
        for hd in dau[toi:buoc]:
            for _ in range(4):
                u._frame_advance(nut(hd))
        u._backup()
        toi = buoc
        het = time.time() + a.giay / len(re)
        while time.time() < het:
            u._restore()
            u.done, lan, them = False, lan + 1, []
            while len(them) < 16 and not do_ra() and con_on():
                hd = cum()
                for h in hd:
                    for _ in range(4):
                        u._frame_advance(nut(h))
                them += hd
            if not do_ra() or not con_on():
                continue
            doi += 1
            for thu in range(24):  # đội được ô là hiếm (khoảng 1%), nên mỗi lần được thì thử ăn nhiều kiểu
                u._restore()
                u.done, anh, tiep = False, deque(anh0, maxlen=4), []
                for hd in them:
                    bam(hd, anh)
                con = 60 if tot is None else min(60, len(tot) - buoc - len(them) - 1)  # dài hơn đường tốt nhất thì bỏ sớm
                # Ô hoa, đã chạy quá ô: thử thẳng kiểu "phanh, nhảy ngược lên nóc gạch, rồi thả", mỗi đoạn dài ngắn ngẫu nhiên. Đường ra được
                # chỉ gồm ba nút bấm liền mạch nên dễ học hơn đường bấm lung tung.
                ke = ([rng.choice((6, 8))] * rng.randrange(10) + [rng.choice((7, 9))] * rng.randint(3, 10) + [rng.choice((0, 6))] * 60
                      if a.sau_doi and a.mon == "hoa" and thu % 6 else None)
                while len(tiep) < con and con_on() and int(r[0x756]) < dich:
                    hd = [ke[len(tiep)]] if ke else [chon(an, anh)] if thu % 2 == 0 else cum()
                    for h in hd:
                        bam(h, anh)
                    tiep += hd
                if int(r[0x756]) == dich and not hong():
                    duoc += 1
                    if tot is None or buoc + len(them) + len(tiep) < len(tot):
                        tot = dau[:buoc] + them + tiep
    ket = f"{a.level} {a.mon} chờ {a.cho}, phần {a.phan}: {lan} lần thử, {doi} lần đội được ô, {duoc} lần ăn được"
    if tot is None:
        raise SystemExit(ket)

    # 3. Kiểm: phát lại từ đầu màn trên môi trường mới, ghi mốc theo đúng bộ đếm lúc học
    ghi, xs, moc, ra, dem = [nut(hd) for hd in tot for _ in range(4)] + [0] * 16, [], {}, 0, {}
    env = make_env(a.level, seed=0, skill_bonus={"coin": 0.0}, normalize_reward=False, fix_collision=a.fix_collision)
    env.reset(seed=0)
    sb = lop(env, SkillBonus)
    for f, b in enumerate(ghi, 1):
        info = sb.step(b)[4]
        xs.append(int(info["x_pos"]))
        ra = f if info["skills"]["item"] > dem.get("item", 0) else ra
        if info["skills"]["power_up"] > dem.get("power_up", 0):
            ten = "nam" if int(sb.env.unwrapped.ram[0x756]) == 1 else "hoa"
            moc[f"doi_o_{ten}"], moc[f"an_{ten}"] = ra, f
        dem = info["skills"]
    assert f"an_{a.mon}" in moc, "phát lại không ăn được"
    print(f"{ket}; đường ngắn nhất {moc} khung, x {xs[moc[f'an_{a.mon}'] - 1]}", flush=True)
    Path(a.out).write_text(json.dumps({"tu": f"{Path(a.ckpt).parts[-3]} tự chạy, chờ {a.cho} bước", "level": a.level, "bat_dau": 4 * a.cho,
                                       "moc": moc, "nut": ghi, "x": xs}), encoding="utf-8")


if __name__ == "__main__":
    main()
