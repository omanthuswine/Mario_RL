"""Chạy một mạch qua đêm: train 4-1 rồi 7-1 trên game đã sửa va chạm, tự chấm, không cần bấm gì giữa chừng.

    python scripts/train_qua_dem.py --thu     # chạy thử cả chuỗi vài phút, ghi vào runs/thu-qua-dem
    python scripts/train_qua_dem.py           # chạy thật

4-1 chưa đạt 80% trên game đã sửa thì tự train lại một lần với seed 1. 7-1 bắt đầu từ bản 4-1 tốt hơn.
Bị ngắt thì chạy lại đúng lệnh cũ: lần train đã xong được giữ, lần dở được đổi tên và train lại từ đầu.
Kết quả tóm tắt nằm ở tom-tat.txt trong thư mục runs/qua-dem.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E0 = "runs/1-1/e0-s1/checkpoints/step_004997120.pt"
SEEDS = ["2026", "1", "7", "42"]
DAT = 0.8


def chay(*args):
    print(f"\n[{time.strftime('%H:%M:%S')}] python {' '.join(map(str, args))}", flush=True)
    return subprocess.run([sys.executable, "-X", "utf8", *map(str, args)], cwd=ROOT).returncode


def train(level, seed, steps, init, goc, thu):
    """Trả checkpoint cuối; không train lại nếu lần chạy đã có checkpoint đó."""
    run = goc / f"{level}-s{seed}"
    ckpt = run / "checkpoints" / f"step_{steps:09d}.pt"
    if (ROOT / ckpt).exists():
        print(f"Đã có {ckpt}, bỏ qua bước train.", flush=True)
        return ckpt
    if (ROOT / run).exists():
        (ROOT / run).rename(ROOT / f"{run}-do-dang-{time.strftime('%Y%m%d-%H%M%S')}")
    args = [f"init_from={Path(init).as_posix()}", f"run_dir={run.as_posix()}", f"seed={seed}",
            f"algo.total_steps={steps}"]
    if thu:
        args += ["eval_episodes=1", "eval_max_steps=100"]
    if chay("-m", "mario_ppo.train", "--config", f"configs/{level}-sua-va-cham.yaml", *args):
        raise SystemExit(f"Train {level} seed {seed} bị lỗi, xem log phía trên.")
    return ckpt


def cham(level, ckpt, thu):
    """Chấm chính thức (seed 2026, video) và 4 seed trên game gốc lẫn game đã sửa."""
    run = ckpt.parents[1]
    luot, buoc = ("1", "100") if thu else ("20", "3000")
    chay("-m", "mario_ppo.evaluate", "--ckpt", ckpt, "--level", level, "--episodes", luot, "--max-steps", buoc,
         "--seed", "2026", "--out", run / f"ket-qua-{level}.json", "--video", run / f"{level}.mp4")
    ti_le = {}
    for ten, them in (("goc", []), ("da-sua", ["--fixed-game"])):
        out = run / f"eval-{ten}.json"
        ma = chay("scripts/eval_seeds.py", "--ckpt", ckpt, "--level", level, "--seeds", *SEEDS, "--episodes", luot,
                  "--max-steps", buoc, "--out", out, *them)
        ti_le[ten] = None if ma else json.loads((ROOT / out).read_text(encoding="utf-8"))["mean_flag_rate"]
    return ti_le


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--thu", action="store_true", help="chạy thử cả chuỗi với rất ít bước")
    thu = p.parse_args().thu
    if not (ROOT / E0).exists():
        raise SystemExit(f"Thiếu checkpoint E0: {E0}")
    goc = Path("runs/thu-qua-dem" if thu else "runs/qua-dem")
    (ROOT / goc).mkdir(parents=True, exist_ok=True)
    buoc_41, buoc_71 = (4096, 4096) if thu else (4_997_120, 9_998_336)
    dong = []

    def ghi(level, ckpt, kq):
        so = {k: "lỗi khi chấm" if v is None else f"{v:.1%}" for k, v in kq.items()}
        dat = kq["da-sua"] is not None and kq["da-sua"] >= DAT
        dong.append(f"{level}  game gốc {so['goc']}  game đã sửa {so['da-sua']}  {'ĐẠT' if dat else 'CHƯA ĐẠT'}  "
                    f"{ckpt.as_posix()}")
        (ROOT / goc / "tom-tat.txt").write_text("\n".join(dong) + "\n", encoding="utf-8")
        print("\n" + dong[-1], flush=True)
        return dat

    tot = None
    for seed in (2, 1):
        ckpt = train("4-1", seed, buoc_41, E0, goc, thu)
        kq = cham("4-1", ckpt, thu)
        diem = -1.0 if kq["da-sua"] is None else kq["da-sua"]
        if tot is None or diem > tot[0]:
            tot = (diem, ckpt)
        if ghi("4-1", ckpt, kq):
            break

    ckpt = train("7-1", 1, buoc_71, tot[1], goc, thu)
    ghi("7-1", ckpt, cham("7-1", ckpt, thu))
    print("\n===== XONG =====\n" + "\n".join(dong), flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
