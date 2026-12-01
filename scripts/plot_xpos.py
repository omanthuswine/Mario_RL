"""Vẽ phân bố vị trí x cuối lượt từ JSON đánh giá, không cần chạy giả lập.

    python scripts/plot_xpos.py ket-qua-1-1.json --out runs/analysis/xpos.png
    python scripts/plot_xpos.py seed-2026.json nhieu-seed.json --bins 25 --out runs/analysis/compare.png

Nhận JSON của mario_ppo.evaluate hoặc eval_seeds.py (khóa results).
JSON gốc không lưu flag_get từng lượt: biểu đồ gồm TẤT CẢ lượt, không phải
chỉ lượt chết. Cần đối chiếu video để xác định nguyên nhân kết thúc.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys


LIMITATION = (
    "All episodes are included. Evaluation JSON has no per-episode flag_get; "
    "final x alone cannot identify deaths, timeouts or successful episodes."
)


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_dataset(path):
    """Đọc một tệp, gộp các seed trong tệp nhưng giữ nguồn để truy vết."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: JSON must be an object")
    records = data.get("results", [data])
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: results must be a non-empty list")

    levels, positions, seeds, checkpoints = set(), [], [], []
    weighted_flags = 0.0
    for index, record in enumerate(records):
        context = f"{path}: result {index + 1}"
        if not isinstance(record, dict):
            raise ValueError(f"{context} must be an object")
        level = record.get("level")
        if not isinstance(level, str) or not level.strip():
            raise ValueError(f"{context}: level must be a non-empty string")
        levels.add(level)
        xpos = record.get("x_pos")
        if not isinstance(xpos, list) or not xpos or not all(_finite_number(x) for x in xpos):
            raise ValueError(f"{context}: x_pos must be a non-empty list of finite numbers")
        episodes = record.get("episodes")
        if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes != len(xpos):
            raise ValueError(f"{context}: episodes must equal the length of x_pos")
        flag_rate = record.get("flag_rate")
        if not _finite_number(flag_rate) or not 0 <= flag_rate <= 1:
            raise ValueError(f"{context}: flag_rate must be finite and between 0 and 1")
        positions.extend(xpos)
        weighted_flags += flag_rate * episodes
        if "seed" in record:
            seeds.append(record["seed"])
        if record.get("checkpoint") not in checkpoints and record.get("checkpoint") is not None:
            checkpoints.append(record["checkpoint"])

    if len(levels) != 1:
        raise ValueError(f"{path}: cannot combine different levels: {', '.join(sorted(levels))}")
    level = next(iter(levels))
    if data.get("results") is not None and data.get("level", level) != level:
        raise ValueError(f"{path}: top-level level disagrees with results")
    return {
        "source": str(path), "label": path.stem, "level": level,
        "episodes": len(positions), "flag_rate": weighted_flags / len(positions),
        "x_pos": positions, "seeds": seeds, "checkpoints": checkpoints,
    }


def plot_xpos(paths, out, bins=20, summary_out=None):
    """Vẽ các tệp cùng màn trên chung cạnh bin, trả thống kê đã dùng để vẽ."""
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("at least one evaluation JSON is required")
    out = Path(out)
    if out.suffix.lower() != ".png":
        raise ValueError("out must have the .png extension")
    input_paths = {path.resolve() for path in paths}
    if out.resolve() in input_paths:
        raise ValueError("out must not overwrite an input file")
    if summary_out is not None:
        summary_out = Path(summary_out)
        if summary_out.resolve() in input_paths or summary_out.resolve() == out.resolve():
            raise ValueError("summary must not overwrite an input file or the figure")
    datasets = [load_dataset(path) for path in paths]
    levels = {dataset["level"] for dataset in datasets}
    if len(levels) != 1:
        raise ValueError(f"cannot compare different levels: {', '.join(sorted(levels))}")
    level = next(iter(levels))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    all_positions = [x for dataset in datasets for x in dataset["x_pos"]]
    edges = np.histogram_bin_edges(all_positions, bins=bins)
    summary = {"level": level, "population": "all_episodes", "limitation": LIMITATION,
               "bin_edges": edges.tolist(), "datasets": []}
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        for dataset in datasets:
            positions = dataset["x_pos"]
            counts, _ = np.histogram(positions, bins=edges)
            ax.hist(positions, bins=edges, histtype="stepfilled", alpha=0.35,
                    linewidth=1.5, edgecolor="black",
                    label=f"{dataset['label']} (n={len(positions)}, flag={dataset['flag_rate']:.2f})")
            summary["datasets"].append({
                key: value for key, value in dataset.items() if key != "x_pos"
            } | {
                "mean_x_pos": statistics.mean(positions),
                "median_x_pos": statistics.median(positions),
                "min_x_pos": min(positions), "max_x_pos": max(positions),
                "bin_counts": counts.tolist(),
            })
        ax.set(title=f"Level {level}: final positions of all episodes",
               xlabel="Final x position (pixels)", ylabel="Number of episodes")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9)
        fig.text(0.5, 0.025,
                 "Includes successful and unsuccessful episodes. Final x alone does not identify the cause of termination.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)
    finally:
        plt.close(fig)
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="JSON từ evaluate.py hoặc eval_seeds.py; cùng một màn")
    parser.add_argument("--out", required=True, help="biểu đồ PNG")
    parser.add_argument("--bins", type=_positive_int, default=20, help="số khoảng histogram (mặc định: 20)")
    parser.add_argument("--summary", default=None, help="lưu thống kê và cạnh/số đếm bin vào JSON")
    args = parser.parse_args(argv)
    try:
        summary = plot_xpos(args.inputs, args.out, bins=args.bins, summary_out=args.summary)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.out}; level {summary['level']}; {len(summary['datasets'])} dataset(s).")
    print(LIMITATION)
    return summary


if __name__ == "__main__":
    # Windows redirected output may otherwise use cp1252, which cannot encode Vietnamese.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
