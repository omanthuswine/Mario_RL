"""Tái tạo trọng số Mario từ bước tinh chỉnh cuối."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf
import torch


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "ma-nguon"


def train_again(folder, cfg, output):
    level = cfg["level"]
    warm = folder / "khoi-tao.pt"
    routes = folder / "chuoi-thao-tac.json"
    if cfg["fit"]["method"] == "head_lp":
        args = [str(CODE / "stage_refine_head.py"), level, str(warm), str(routes), str(output)]
    else:
        args = [
            "-m", "scripts.train_clean_route", "--ckpt", str(warm), "--routes", str(routes),
            "--out", str(output), "--epochs", str(cfg["fit"]["epochs"]),
            "--lr", str(cfg["fit"]["lr"]), "--min-margin", str(cfg["fit"]["min_margin"]),
            "--action-set", cfg["env"]["actions"], "--frame-stack", str(cfg["env"]["frame_stack"]),
            "--prefer-score", "--allow-lakitu-stomp",
        ]
    env = os.environ.copy()
    env.update(PYTHONPATH=str(CODE), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    subprocess.run([sys.executable, "-B", *args], cwd=CODE, env=env, check=True)
    snapshots = [torch.load(path, map_location="cpu", weights_only=True)
                 for path in sorted(output.glob("epoch-*.pt"))]
    fitted = [state for state in snapshots if state["clean_route_fit"]["disagreements"] == 0
              and state["clean_route_fit"]["logit_margin"] > 0]
    if not fitted:
        raise RuntimeError("Không tìm thấy checkpoint khớp chuỗi thao tác sau khi tinh chỉnh.")
    chosen = max(fitted, key=lambda state: (
        state["clean_route_fit"].get("epoch", 0), state["clean_route_fit"]["logit_scale"]
    ))
    multiplier = cfg["fit"]["logit_multiplier"] if cfg["fit"]["method"] == "head_lp" else 1
    return chosen["model"], multiplier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=("1-1", "4-1", "7-1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-again", action="store_true",
                        help="Chạy lại cả bước tinh chỉnh từ dữ liệu và checkpoint khởi tạo.")
    args = parser.parse_args()

    folder = ROOT / args.level
    cfg = OmegaConf.to_container(OmegaConf.load(folder / "config.yaml"), resolve=True)
    if args.train_again:
        with TemporaryDirectory(prefix="mario-fit-") as temp:
            model, multiplier = train_again(folder, cfg, Path(temp))
    else:
        fitted = torch.load(folder / "truoc-hieu-chinh.pt", map_location="cpu", weights_only=True)
        model, multiplier = fitted["model"], cfg["fit"]["logit_multiplier"]

    for key in ("policy.weight", "policy.bias"):
        model[key] *= multiplier
    exported = {"model": model, "config": {"level": args.level, "env": cfg["env"]}}
    reference = ROOT.parent / "cac-lan-chay" / f"app-{args.level}" / "checkpoints" / f"{args.level}.pt"
    original = torch.load(reference, map_location="cpu", weights_only=True)
    equal = original["model"].keys() == model.keys() and all(
        torch.equal(original["model"][name], tensor) for name, tensor in model.items()
    )
    if not args.train_again and not equal:
        raise RuntimeError("Tệp tái tạo không khớp trọng số bản nộp.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as handle:
        torch.save(exported, handle)
    print("Trùng trọng số bản nộp." if equal else "Trọng số có sai khác sau khi chạy lại.")
    print(args.out)


if __name__ == "__main__":
    main()
