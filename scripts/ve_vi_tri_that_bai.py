"""Vẽ Hình 5 của báo cáo: vị trí x cuối lượt của các lượt thất bại khi đánh giá ba checkpoint nộp.

    python scripts/ve_vi_tri_that_bai.py nop-bai/ket-qua/sua-va-cham/4-1-s2/eval-goc.json bao-cao/hinh/xpos-3-man.png

Dữ liệu (chạy từ gốc gói nộp hoặc gốc repo):
  1-1 E0: seed 2026 và ba seed 1, 7, 42 (nop-bai/ket-qua/1-1-e0/), 80 lượt;
  4-1 B3: tệp truyền ở đối số đầu, bốn seed 2026, 1, 7, 42 trên game gốc, 80 lượt;
  7-1:    seed 2026 và bảy seed 1, 7, 42, 11, 23, 57, 101 (nop-bai/ket-qua/7-1/), 160 lượt.
Lượt thất bại là lượt có x cuối nhỏ hơn x của các lượt chạm cờ. Mỗi chấm là một lượt, gom theo ô rộng 40 điểm ảnh.
Hình 8 của slide dùng cùng dữ liệu, chỉ khác bố cục và cỡ chữ.
"""
import json, sys, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(p):
    d = json.load(open(p, encoding="utf-8-sig")); return d.get("results", [d])

f41, out = sys.argv[1], sys.argv[2]
sets = [
    ("1-1 · E0", load("nop-bai/ket-qua/1-1-e0/ket-qua-1-1-5M.json") + load("nop-bai/ket-qua/1-1-e0/eval-seeds-5M.json"),
     [(2018, "nhóm Goomba")]),
    ("4-1 · B3", load(f41), []),
    ("7-1", load("nop-bai/ket-qua/7-1/ket-qua-7-1.json") + load("nop-bai/ket-qua/7-1/eval-seeds-7-1.json"),
     [(2182, "cặp Hammer Bros")]),
]
NAVY, GRID, INK, MUTED = "#1F3A5F", "#E3E8EF", "#1F2933", "#5B6B7F"
BIN = 40
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig, axes = plt.subplots(3, 1, figsize=(7.2, 3.9), sharex=True)
for ax, (name, rs, notes) in zip(axes, sets):
    xs = [x for r in rs for x in r["x_pos"]]
    flag_x = max(xs); n = len(xs)
    flags = sum(1 for x in xs if x == flag_x)
    fails = [x for x in xs if x < flag_x]
    stacks = collections.Counter(int(x // BIN) for x in fails)
    for b, c in stacks.items():
        cx = b * BIN + BIN / 2
        ax.scatter([cx] * c, range(1, c + 1), s=22, color=NAVY, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(flag_x, color=MUTED, lw=1.2, ls=(0, (3, 2)), zorder=2)
    ax.text(flag_x - 25, 15.3, f"chạm cờ {flags}/{n}", ha="right", va="top", color=INK, fontsize=8)
    for x, label in notes:
        c = max(v for b, v in stacks.items() if abs(b * BIN + BIN / 2 - x) < 60)
        ax.text(x - 50, c + 0.3, label, ha="right", va="center", color=MUTED, fontsize=7.5)
    if not fails:
        ax.text(1600, 7, "không có lượt thất bại", ha="center", va="center", color=MUTED, fontsize=8, style="italic")
    ax.set_ylim(0, 15.5); ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", color=INK, fontsize=8.5, labelpad=6)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#AAB4C0")
    ax.tick_params(colors=MUTED, length=0)
axes[-1].set_xlim(0, 3700)
axes[-1].set_xlabel("Vị trí x cuối lượt (điểm ảnh); mỗi chấm là một lượt thất bại", color=INK)
fig.tight_layout(h_pad=0.6)
fig.savefig(out, dpi=220)
print("ok", out)
