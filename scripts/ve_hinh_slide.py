"""Vẽ các hình mới của tệp trình chiếu (trinh-chieu/hinh/).

    python scripts/ve_hinh_slide.py            # vẽ tất cả
    python scripts/ve_hinh_slide.py tha-lui    # vẽ một hình

Số liệu:
  mạng vào - ra : chạy bản E0 ở lượt đầu của seed 2026, bước 98 (Mario tới mép hố đầu tiên)
  các dải ảnh   : chơi một ván bằng bốn chính sách đã chốt trong runs/tung-bai/ban-cuoi, và phát lại đường tập trong mario_ppo/khoi_dau
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RA = Path("trinh-chieu/hinh")
NAVY, ACCENT, GRAY, RED = "#20365D", "#00736B", "#A9B4C2", "#B5482F"
INK, MUTED, GRID = "#162943", "#5B6B7F", "#E3E8EF"
NUT = ["đứng yên", "phải", "phải + nhảy", "phải + chạy", "phải + chạy + nhảy", "nhảy", "trái (lùi)"]
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "text.color": INK, "axes.edgecolor": "#AAB4C0",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})


def _gon(ax, luoi="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    if luoi:
        ax.grid(axis=luoi, color=GRID, lw=0.8)


def _luu(fig, ten):
    fig.savefig(RA / ten, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("ok", RA / ten)


def mang():
    """Ảnh vào (1 ảnh gốc, 4 ảnh xám) và xác suất 7 nút ở mép hố đầu tiên của màn 1-1."""
    import cv2
    import numpy as np
    import torch
    sys.path.insert(0, ".")
    from mario_ppo.env import make_env
    from mario_ppo.evaluate import load_model
    model, ck = load_model("runs/1-1/e0-s1/checkpoints/step_004997120.pt")
    env = make_env("1-1", **dict(ck["config"]["env"], eval_mode=True, record_frames=True))
    torch.manual_seed(2026)
    obs, _ = env.reset(seed=2026)
    for _ in range(int(np.random.default_rng(2026).integers(0, 31, size=20)[0])):
        obs = env.step(0)[0]
    for _ in range(98):
        obs = env.step(int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0]))[0]
    x = np.asarray(obs)
    with torch.no_grad():
        logits, v = model(torch.as_tensor(x[None]))
    p = torch.softmax(logits, -1)[0].numpy()
    to = lambda a, k: np.kron(a, np.ones((k, k) + (1,) * (a.ndim - 2), dtype=a.dtype))  # phóng to, giữ nguyên ô ảnh
    cv2.imwrite(str(RA / "khung-goc.png"), cv2.cvtColor(to(env.get_wrapper_attr("frames")[-1], 3), cv2.COLOR_RGB2BGR))
    for i in range(4):
        cv2.imwrite(str(RA / f"khung-xam-{i + 1}.png"), to(x[i], 5))
    env.close()
    print("V =", round(float(v), 2), "p =", [round(100 * float(q), 1) for q in p])
    fig, ax = plt.subplots(figsize=(1.95, 1.42))
    y = range(7)
    ax.barh(y, 100 * p, height=0.62, color=[ACCENT if q == p.max() else GRAY for q in p])
    for i, q in enumerate(p):
        ax.text(100 * q + 3, i, f"{100 * q:.0f}%", va="center", fontsize=7.8, color=INK,
                fontweight="bold" if q == p.max() else "normal")
    ax.set_yticks(list(y), NUT, fontsize=7.8)
    ax.invert_yaxis(); ax.set_xlim(0, 128); ax.set_xticks([])
    _gon(ax, None); ax.spines["bottom"].set_visible(False)
    _luu(fig, "dau-ra-7-nut.pdf")


def moc_hoc():
    """Lần đầu làm được từng việc khi học màn 1-1 từ mạng trắng (runs/tung-bai/1-1/bai-1-co)."""
    moc = [(672, "nhặt xu\nđầu tiên", "672"), (1776, "giẫm quái\nđầu tiên", "1.776"), (37808, "chạm cờ lần đầu\n(do may)", "37.808"),
           (590000, "qua 5/10\nván", "0,59 triệu"), (950000, "qua 8/10\nván", "0,95 triệu")]
    fig, ax = plt.subplots(figsize=(5.5, 0.95))
    ax.set_xscale("log"); ax.set_xlim(330, 3.4e6); ax.set_ylim(-1.15, 1.35)
    ax.axhline(0, color=GRAY, lw=2, zorder=1)
    for i, (x, chu, so) in enumerate(moc):
        dat = i >= 3
        ax.scatter([x], [0], s=62, color=ACCENT if dat else "white", edgecolor=ACCENT, linewidth=1.6, zorder=3)
        ha = {0: "right", 1: "left", 3: "right", 4: "left"}.get(i, "center"); dx = {0: 1.3, 1: 0.77, 3: 1.18, 4: 0.85}.get(i, 1.0)
        ax.text(x * dx, 0.32, chu, ha=ha, va="bottom", fontsize=8, linespacing=1.05)
        ax.text(x * dx, -0.38, so, ha=ha, va="top", fontsize=8.5, color=ACCENT if dat else MUTED, fontweight="bold")
    ax.axis("off")
    _luu(fig, "moc-hoc.pdf")




def _quay(ck, man, seed=2026):
    """Chơi một ván bằng mạng đã chốt, trả về mọi khung hình và (x, y, số cuộn, số xu, khu) ở từng khung."""
    import numpy as np
    import torch
    sys.path.insert(0, ".")
    from mario_ppo.env import make_env
    from mario_ppo.evaluate import load_model
    model, c = load_model(ck); torch.manual_seed(seed)
    env = make_env(man, **dict(c["config"]["env"], eval_mode=True)); obs, _ = env.reset(seed=seed)
    u, hinh, so, buoc, tua = env.unwrapped, [], [], env.unwrapped.step, env.unwrapped._frame_advance

    def ghi():
        r = u.ram; hinh.append(u.screen.copy())
        so.append((int(r[0x6D]) * 256 + int(r[0x86]), int(r[0xCE]), int(r[0x71A]) * 256 + int(r[0x71C]), int(r[0x75E]), int(r[0x74E])))

    def step(b):
        k = buoc(b); ghi(); return k

    def tiep(b):
        tua(b); ghi()
    u.step, u._frame_advance = step, tiep
    het = False
    while not het:
        with torch.no_grad():
            a = int(model.act(torch.as_tensor(np.asarray(obs)[None]))[0])
        obs, _, x, y, _ = env.step(a); het = x or y
    return np.stack(hinh), np.array(so)


def _dai(ten, o, vong=()):
    """Ghép các ô ảnh thành một dải ngang: mỗi ô (ảnh, chữ), thanh chữ phía trên, mũi tên giữa hai ô. vong: (ô, x, y, số) vẽ thêm vòng số."""
    CAO, HO = 24, 26
    cao = o[0][0].shape[0]; rong = sum(a.shape[1] for a, _ in o) + HO * (len(o) - 1)
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * (cao + CAO) / rong)); fig.subplots_adjust(0, 0, 1, 1); x = 0; trai = []
    for i, (a, chu) in enumerate(o):
        w = a.shape[1]; trai.append(x)
        ax.imshow(a, extent=(x, x + w, cao, 0), interpolation="nearest")
        ax.add_patch(plt.Rectangle((x, -CAO), w, CAO, color=NAVY)); ax.text(x + w / 2, -CAO / 2, chu, ha="center", va="center", fontsize=9.4, fontweight="bold", color="white")
        if i: ax.annotate("", (x - 2, cao / 2), (x - HO + 2, cao / 2), arrowprops={"arrowstyle": "-|>", "color": ACCENT, "lw": 2.4, "mutation_scale": 15})
        x += w + HO
    for i, cx, cy, k in vong:
        ax.scatter([trai[i] + cx], [cy], s=125, color="white", edgecolor=NAVY, linewidth=1.3, zorder=4)
        ax.text(trai[i] + cx, cy + 0.3, str(k), ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY, zorder=5)
    ax.set_xlim(0, rong); ax.set_ylim(cao, -CAO); ax.axis("off"); fig.savefig(RA / ten, dpi=300); plt.close(fig); print("ok", RA / ten)


def ham_11():
    """Màn 1-1, bản chui hầm: đứng trên miệng ống, lấy xu dưới hầm, chui lên gần cuối màn."""
    h, s = _quay("runs/tung-bai/ban-cuoi/1-1-chui-ham.pt", "1-1"); ham = int((s[:, 4] == 2).argmax())
    dung = max(t for t in range(ham - 60, ham) if s[t][1] <= 112 and s[t][0] > 900)
    len_ = next(t for t in range(ham + 200, len(s)) if s[t][4] == 1 and s[t][0] > 2610 and s[t][1] <= 150)
    _dai("ham-1-1-dai.png", [(h[dung][72:232], "1. Đứng trên ống, bấm xuống"), (h[ham + 104][72:232], "2. Dưới hầm có 19 xu"), (h[len_][72:232], "3. Chui lên gần cuối màn")])


def doi_o_41():
    """Màn 4-1, bản đội ô: ăn nấm, dừng lại đội ô, đập viên gạch nhiều xu cạnh cột cờ."""
    h, s = _quay("runs/tung-bai/ban-cuoi/4-1-bai-5.pt", "4-1"); xu = lambda k: int((s[:, 3] >= k).argmax())
    nam = int(((s[:, 0] > 405) & (s[:, 1] <= 130)).argmax())
    _dai("doi-o-4-1-dai.png", [(h[nam + 6][72:232], "1. Ăn nấm"), (h[xu(6) + 4][72:232], "2. Dừng lại đội ô “?”"), (h[xu(19) + 6][72:232], "3. Đập gạch nhiều xu trước cờ")])


def ham_41():
    """Màn 4-1, bản chui hầm: các chỗ thả có thật gần ống (đường tập 4-1-b5-ham-0a), rồi cảnh dưới hầm."""
    import json
    import numpy as np
    from mario_ppo.env import make_env
    h, s = _quay("runs/tung-bai/ban-cuoi/4-1-chui-ham.pt", "4-1"); ham = int((s[:, 4] == 2).argmax())
    env = make_env("4-1", seed=0, eval_mode=True); env.reset(seed=0); u = env.unwrapped; man, vt = [], []
    for n in json.loads(Path("mario_ppo/khoi_dau/4-1-b5-ham-0a.json").read_text(encoding="utf-8"))["nut"]:
        u._frame_advance(int(n)); r = u.ram; man.append(u.screen.copy())
        vt.append((int(r[0x6D]) * 256 + int(r[0x86]), int(r[0xCE]), int(r[0x71A]) * 256 + int(r[0x71C])))
    env.close()
    x0, rong = 1880, 330; lech = [vt[max(0, i - 1)][2] for i in range(len(vt))]; nen = np.zeros((240, rong, 3), np.uint8)
    for c in range(rong):
        cot = [m[:, x0 + c - k] for m, k in zip(man[700:], lech[700:]) if 0 <= x0 + c - k < 256]; nen[:, c] = np.median(np.stack(cot), axis=0)
    troi = nen[80, 200].copy()
    for c in range(-x0 % 16, rong - 15, 16):   # ô "?" nhấp nháy và bị đội nên trung vị nhòe: tô lại một màu
        if np.abs(nen[96:112, c + 4:c + 12].astype(int) - troi).mean() > 25: nen[96:112, c:c + 16] = (252, 160, 68)
    anh = nen.copy(); vong = []
    for k, t in enumerate((952, 900, 868, 836), 1):
        x, y, _ = vt[t]; o = np.zeros((240, rong, 3), np.uint8)
        for c in range(rong):
            if 0 <= x0 + c - lech[t] < 256: o[:, c] = man[t][:, x0 + c - lech[t]]
        co = np.zeros((240, rong), bool); co[y:y + 34, max(0, x - x0 - 3):x - x0 + 17] = True
        khac = co & (np.abs(o.astype(int) - nen).sum(-1) > 30); anh[khac] = o[khac]; vong.append((0, x - x0 + 8, y - 72 - 9, k)); print(k, t, x, y)
    _dai("ham-4-1-dai.png", [(anh[72:232], "Lúc học: thả gần ống, được thì lùi xa dần"), (h[ham + 104][72:232], "Dưới hầm có 18 xu")], vong)


def tha_lui():
    """Màn 1-1, bài ăn nấm: năm chỗ thả có thật (khung 252, 144, 112, 76, 0 của đường tập 1-1-chay-0), ghép trên một ảnh dài của đầu màn."""
    import json
    import numpy as np
    from PIL import Image
    sys.path.insert(0, ".")
    from mario_ppo.env import make_env
    env = make_env("1-1", seed=0, eval_mode=True); env.reset(seed=0); u = env.unwrapped
    man, cuon, x, y = [], [], [], []
    for n in json.loads(Path("mario_ppo/khoi_dau/1-1-chay-0.json").read_text(encoding="utf-8"))["nut"]:
        u._frame_advance(int(n)); r = u.ram; man.append(u.screen.copy())
        cuon.append(int(r[0x71A]) * 256 + int(r[0x71C])); x.append(int(r[0x6D]) * 256 + int(r[0x86])); y.append(int(r[0xCE]))
    env.close()
    lech = [cuon[max(0, i - 1)] for i in range(len(cuon))]   # ảnh trên màn hình chậm một khung so với số cuộn trong bộ nhớ
    rong, tren, duoi = 480, 104, 232
    nen = np.zeros((240, rong, 3), np.uint8)   # nền: trung vị qua các khung trước lúc đội ô, nên quái và Mario biến mất
    for c in range(rong):
        nen[:, c] = np.median(np.stack([m[:, c - s] for m, s in zip(man[:140], lech) if 0 <= c - s < 256]), axis=0)
    for k in (256, 336, 368): nen[144:160, k:k + 16] = man[112][144:160, k - lech[112]:k - lech[112] + 16]   # ô "?" nhấp nháy: lấy lúc sáng
    anh = nen.copy()
    cho = [(252, 1), (112, 2), (76, 3), (0, 4)]
    o_dan = [(t, x[t] - 3, x[t] + 18, y[t] + 14, y[t] + 34) for t, _ in cho] + [(252, 370, 394, 126, 144)]   # bốn Mario và cây nấm
    for t, x0, x1, y0, y1 in o_dan:
        o = np.zeros((240, rong, 3), np.uint8); r = min(256, rong - lech[t]); o[:, lech[t]:lech[t] + r] = man[t][:, :r]
        co = np.zeros((240, rong), bool); co[y0:y1, max(0, x0):x1] = True
        khac = co & (np.abs(o.astype(int) - nen).sum(-1) > 30)
        if t == 112: khac &= ~(o.min(-1) > 200)   # bỏ số điểm "100" hiện trên đầu Mario
        anh[khac] = o[khac]
    fig, ax = plt.subplots(figsize=(6.4, 6.4 * (duoi - tren) / rong))
    fig.subplots_adjust(0, 0, 1, 1); ax.imshow(anh[tren:duoi], extent=(0, rong, duoi, tren), interpolation="nearest"); ax.axis("off")
    for t, k in cho:
        cx, cy = x[t] + 7, y[t] + 5
        ax.scatter([cx], [cy], s=140, color="white", edgecolor=NAVY, linewidth=1.3, zorder=4)
        ax.text(cx, cy + 0.3, str(k), ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY, zorder=5)
    ax.annotate("", (52, 221), (424, 221), arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.2, "mutation_scale": 15})
    ax.text(238, 221, " chỗ thả lùi dần về đầu màn ", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", bbox={"fc": "#E45C10", "ec": "none", "pad": 1.5})
    ax.text(344, 139, "ô nấm", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="white"); ax.text(397, 137, "cây nấm", ha="left", va="center", fontsize=8.6, fontweight="bold", color="white")
    fig.savefig(RA / "tha-lui.png", dpi=300); plt.close(fig); print("ok", RA / "tha-lui.png", [(x[t], y[t]) for t, _ in cho])



HINH = {"mang": mang, "moc-hoc": moc_hoc, "tha-lui": tha_lui,
        "ham-1-1-dai": ham_11, "doi-o-4-1-dai": doi_o_41, "ham-4-1-dai": ham_41}

if __name__ == "__main__":
    RA.mkdir(parents=True, exist_ok=True)
    for ten in sys.argv[1:] or HINH:
        HINH[ten]()
