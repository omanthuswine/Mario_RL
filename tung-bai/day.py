"""Dạy Mario từng bài một: mỗi bài một kỹ năng, học tới khi đạt thì dừng ngay và sang bài kế.

    python tung-bai/day.py tung-bai/man-1-1.yaml --ra runs/tung-bai/1-1
    python tung-bai/day.py tung-bai/man-4-1.yaml --ra runs/tung-bai/4-1   # bài 1 chờ bài 1 của màn 1-1
    python tung-bai/day.py tung-bai/man-1-1.yaml --ra runs/thu/1-1 --thu  # chạy thử cả chuỗi trong vài phút

Luật dừng:
  1. Cứ 250 nghìn bước chấm 20 ván từ đầu màn (game gốc, mọi mẹo huấn luyện đều tắt). Đạt 2 lần liền thì dừng.
  2. "Đạt" (mục dat) = kỹ năng đang học đủ số ván VÀ các kỹ năng cũ không tụt.
  3. Kỹ năng không có mức "đủ" như xu, số quái (mục tang): học tới khi 2 lần chấm liền không tăng, lấy lần tốt nhất
     trong các lần vẫn giữ được kỹ năng cũ.
  4. Hết trần của bài mà chưa đạt thì dừng cả chuỗi để tìm lỗi, không học cố.

Mỗi bài học tiếp từ checkpoint đạt của bài trước và kế thừa cấu hình bài trước, trong tệp yaml chỉ ghi phần thêm (mục hoc).
Bị ngắt thì chạy lại đúng lệnh cũ: bài đã đạt được bỏ qua; bài dở hoặc hỏng đổi tên thành <bài>.hong-<n>, giữ lại để đếm đủ
số bước đã tốn. Chạy trên Linux (dừng tiến trình học bằng nhóm tiến trình).
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

GOC = Path(__file__).resolve().parents[1]
SO_TIEN_TRINH = 4            # chia các ván của một lần chấm
LIEN, KIEN_NHAN = 2, 2       # luật 1; luật 3
HAT_CUOI = (2026, 1, 7, 42)  # seed chấm bản cuối; các lần chấm giữa chừng dùng seed khác


def do(luot):
    """Một lần chấm -> con số. co, nam_dau, hoa, lua, sao, ham (xuống hầm): số VÁN làm được; quai, xu, o, dinh_co: trung bình mỗi ván."""
    tb = lambda f: round(sum(map(f, luot)) / len(luot), 2)  # noqa: E731
    return {
        "co": sum(r["flag"] for r in luot),
        # Ô nấm đầu tiên ở x = 336 (1-1) và 400 (4-1), ô kế tiếp mãi sau x = 1200
        "nam_dau": sum(any(loai == 0 and x < 700 for x, loai in r["an"]) for r in luot),
        "hoa": sum(any(loai == 1 for _, loai in r["an"]) for r in luot),
        "lua": sum(r["fire"] >= 1 for r in luot),
        "sao": sum(r["sao"] > 0 for r in luot),
        "quai": tb(lambda r: r["stomp"] + r["fire"] + r["bump"]),
        "xu": tb(lambda r: r["coin"]),
        "o": tb(lambda r: len(r["mo"])),
        "dinh_co": tb(lambda r: r["flag_top"]),
        "ham": sum(r["ham"] > 0 for r in luot),
    }


def chon(lan_cham, bai, het=False):
    """Các lần chấm từ đầu bài tới giờ -> chỉ số của lần được chọn để dừng, hoặc None nếu phải học tiếp."""
    dat = [all(kq[k] >= v for k, v in bai["dat"].items()) for kq in lan_cham]
    if not bai.get("tang"):
        return len(dat) - 1 if len(dat) >= LIEN and all(dat[-LIEN:]) else None
    tot = max((i for i, d in enumerate(dat) if d), key=lambda i: lan_cham[i][bai["tang"]], default=None)
    return tot if tot is not None and (het or len(dat) - 1 - tot >= KIEN_NHAN) else None


def lenh(*args, luong=None, **kw):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(GOC), os.environ.get("PYTHONPATH")]))}
    if luong:
        env["OMP_NUM_THREADS"] = str(luong)
    return subprocess.Popen([sys.executable, "-X", "utf8", "-u", *map(str, args)], cwd=GOC, env=env, **kw)


def cham(ckpt, man, so_van, hat, noi):
    """Chấm so_van ván từ đầu màn; trả danh sách ván (thu-sai/thong_ke_man.py đếm)."""
    noi.mkdir(parents=True, exist_ok=True)
    ra = [noi / f"{ckpt.stem}-{i}.json" for i in range(SO_TIEN_TRINH)]
    ps = [lenh("thu-sai/thong_ke_man.py", "--ckpt", ckpt, "--level", man, "--episodes", so_van // SO_TIEN_TRINH, "--seed", hat + i,
               "--out", r, luong=1, stdout=subprocess.DEVNULL) for i, r in enumerate(ra)]
    if any([p.wait() for p in ps]):
        raise RuntimeError(f"chấm {ckpt} bị lỗi")
    return [v for r in ra for v in json.loads(r.read_text(encoding="utf-8"))["luot"]]


def buoc(ckpt):
    return int(Path(ckpt).stem.split("_")[1])


def hoc(bai, cfg, run, man, so_van, ghi):
    """Học một bài tới khi luật dừng cho phép; trả (checkpoint được chọn hoặc None, kết quả chấm của nó)."""
    run.mkdir(parents=True)
    OmegaConf.save(cfg, run / "cau-hinh.yaml")
    with open(run / "log.txt", "w", encoding="utf-8") as log:
        p = lenh("-m", "mario_ppo.train", "--config", run / "cau-hinh.yaml", stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ck, kq = [], []
    try:
        while True:
            xong = p.poll() is not None  # đọc trước khi liệt kê, để không sót checkpoint cuối
            moi = [c for c in sorted((run / "checkpoints").glob("step_*.pt")) if c not in ck
                   and (xong or time.time() - c.stat().st_mtime > 3)]  # chờ ghi xong tệp
            if not moi:
                if xong:
                    break
                time.sleep(2)
                continue
            ck.append(moi[0])
            kq.append(do(cham(moi[0], man, so_van, 100_000 + buoc(moi[0]) // 1000, run / "cham")))
            i = None if bai.get("chot") else chon(kq, bai)
            ghi(buoc(moi[0]), kq[-1])
            if i is not None:
                return ck[i], kq[i]
        if p.returncode:
            raise RuntimeError(f"huấn luyện lỗi, xem {run / 'log.txt'}")
        i = len(ck) - 1 if bai.get("chot") else chon(kq, bai, het=True)
        return (None, None) if i is None else (ck[i], kq[i])
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)  # cả các tiến trình môi trường
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


def da_chay(run):
    """Số bước đã thật sự chạy trong một thư mục bài (kể cả phần sau checkpoint được chọn)."""
    f = run / "progress.csv"
    dong = f.read_text().splitlines()[1:] if f.exists() else []
    return int(dong[-1].split(",")[0]) if dong else 0


def cham_cuoi(ckpt, man, so_van, ra):
    """Bản cuối: lệnh chấm của đề, video, và đếm kỹ năng trên 4 seed."""
    viec = [("-m", "mario_ppo.evaluate", "--ckpt", ckpt, "--level", man, "--episodes", so_van, "--seed", 2026, "--out", ra / "danh-gia.json"),
            ("thu-sai/cham_ky_nang.py", "--ckpt", ckpt, "--level", man, "--episodes", so_van, "--out", ra / "ky-nang.json", "--video", ra / "choi.mp4"),
            *(("thu-sai/thong_ke_man.py", "--ckpt", ckpt, "--level", man, "--episodes", so_van, "--seed", h, "--out", ra / f"cuoi-seed{h}.json")
              for h in HAT_CUOI)]
    ps = [lenh(*v, luong=1, stdout=subprocess.DEVNULL) for v in viec]
    [p.wait() for p in ps]  # đề chấm trả mã khác 0 khi dưới ngưỡng, không phải lỗi
    return do([v for h in HAT_CUOI for v in json.loads((ra / f"cuoi-seed{h}.json").read_text(encoding="utf-8"))["luot"]])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("man", type=Path, help="tệp bài học, ví dụ tung-bai/man-1-1.yaml")
    a.add_argument("--ra", type=Path, required=True)
    a.add_argument("--thu", action="store_true", help="chạy thử: mỗi bài 3 đợt, 4 ván mỗi lần chấm, bài nào cũng đạt")
    a = a.parse_args()
    tep, ra, so_van = OmegaConf.load(a.man), a.ra.resolve(), 4 if a.thu else 20
    ra.mkdir(parents=True, exist_ok=True)
    for s in (signal.SIGTERM, signal.SIGHUP):  # đóng cửa sổ tmux thì vẫn chạy finally để dừng tiến trình học
        signal.signal(s, lambda *_: sys.exit(1))

    def su_kien(chu):
        dong = f"{time.strftime('%H:%M:%S')} {tep.man} {chu}"
        print(dong, flush=True)
        with open(ra / "su-kien.txt", "a", encoding="utf-8") as f:
            f.write(dong + "\n")

    truoc = None  # dat.json của bài trước
    for k in range(len(tep.bai)):
        tep = OmegaConf.load(a.man)  # đọc lại trước mỗi bài: sửa được cấu hình các bài sau mà không phải dừng bài đang học
        cfg = OmegaConf.merge(tep.chung, *[b.get("hoc") or {} for b in tep.bai[: k + 1]])
        bai = OmegaConf.to_container(tep.bai[k])
        run, ket = ra / bai["ma"], ra / bai["ma"] / "dat.json"
        if ket.exists():
            truoc = json.loads(ket.read_text(encoding="utf-8"))
            continue
        if bai.get("tu"):
            while not (ra / bai["tu"]).exists():
                time.sleep(10)
            truoc = json.loads((ra / bai["tu"]).read_text(encoding="utf-8"))
        if run.exists():
            n = 1
            while (ra / f"{bai['ma']}.hong-{n}").exists():
                n += 1
            run.rename(ra / f"{bai['ma']}.hong-{n}")
        c = OmegaConf.merge(cfg, {"run_dir": str(run), "init_from": truoc and truoc["ckpt"]})
        if a.thu:
            c = OmegaConf.merge(c, {"checkpoint_every": 4096, "algo": {"total_steps": 12_288}})
            bai["dat"] = dict.fromkeys(bai.get("dat", {}), 0)
        goc = truoc["cong_don"] if truoc else 0

        def ghi(b, kq):
            moi = not (ra / "tien-do.csv").exists()
            with open(ra / "tien-do.csv", "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if moi:
                    w.writerow(["gio", "bai", "buoc", "cong_don", *kq])
                w.writerow([time.strftime("%H:%M:%S"), bai["ma"], b, goc + b, *kq.values()])
            print(f"{time.strftime('%H:%M:%S')} {tep.man} {bai['ma']} {b / 1e6:.2f}M", " ".join(f"{k} {v}" for k, v in kq.items()), flush=True)

        su_kien(f"BAT DAU {bai['ma']} ({bai['ten']})")
        ckpt, kq = hoc(bai, c, run, str(tep.man), so_van, ghi)
        if ckpt is None:
            su_kien(f"HET TRAN {bai['ma']}: {da_chay(run)} bước mà chưa đạt {bai['dat']}, dừng cả chuỗi")
            raise SystemExit(1)
        truoc = {"ckpt": str(ckpt), "buoc": buoc(ckpt), "cong_don": goc + buoc(ckpt), "da_chay": da_chay(run), "ket_qua": kq}
        if bai.get("chot"):
            truoc["bon_seed"] = cham_cuoi(ckpt, str(tep.man), so_van, run)
        ket.write_text(json.dumps(truoc, ensure_ascii=False, indent=1), encoding="utf-8")
        su_kien(f"DAT {bai['ma']} o buoc {truoc['buoc']} (cong don {truoc['cong_don']}): {truoc.get('bon_seed') or kq}")
    su_kien("XONG CA CHUOI")


if __name__ == "__main__":
    main()
