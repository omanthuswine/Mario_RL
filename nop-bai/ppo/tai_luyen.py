"""Kiểm tra chuỗi mốc và chạy lại PPO trong thư mục mới."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = [(999424, []), (4997120, []),
        (6995968, ["algo.schedule_steps=6995968", "algo.lr=0.000105",
                   "algo.ent_coef=0.00225", "algo.ent_coef_end=0.0005"]),
        (9998336, ["algo.schedule_steps=9998336", "algo.gamma=0.95",
                   "algo.lr=0.00025", "algo.ent_coef=0.0055", "algo.ent_coef_end=0.0005"])]


def recipe(level, e0):
    if level == "1-1":
        yield "e0", ROOT/"configs/1-1-e0.yaml", 4997120, ["resume=null", "init_from=null"]
        return
    if level == "4-1":
        yield "tv2", ROOT/"configs/4-1-sua-va-cham.yaml", 4997120, [f"init_from={e0}", "device=cuda"]
        return
    cfg = ROOT/"configs/7-1-bonus.yaml"
    previous = None
    for step, overrides in BASE:
        name = f"base-{step}"
        args = [f"init_from={e0}", "device=cuda", f"algo.total_steps={step}", *overrides]
        if previous:
            args.append(f"resume={previous}")
        yield name, cfg, step, args
        previous = f"{name}/checkpoints/step_{step:09d}.pt"
        cfg = Path(name)/"config.yaml"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", choices=["1-1","4-1","7-1"], required=True)
    p.add_argument("--e0", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    if a.level != "1-1" and (not a.e0 or not a.e0.is_file()):
        p.error("--e0 cần trỏ tới trọng số 1-1 của nhóm")
    work = a.out.resolve()
    plan = list(recipe(a.level, a.e0.resolve().as_posix() if a.e0 else None))
    if not a.check_only:
        work.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    configs = {}
    for name, cfg, step, args in plan:
        args = [*args, f"run_dir={name}"]
        parent_cfg = OmegaConf.load(cfg) if cfg.is_absolute() else configs[cfg.parts[0]]
        resolved = OmegaConf.merge(parent_cfg, OmegaConf.from_dotlist(args))
        OmegaConf.to_container(resolved, resolve=True, throw_on_missing=True)
        configs[name] = resolved
        print(name, "lịch", resolved.algo.total_steps, "lấy bước", step, flush=True)
        if a.check_only:
            continue
        source = ROOT
        env["PYTHONPATH"] = str(source)
        subprocess.run([sys.executable,"-B","-P","-m","mario_ppo.train","--config",str(cfg),*args],
                       cwd=work, env=env, check=True)
        ck = work/name/"checkpoints"/f"step_{step:09d}.pt"
        if not ck.is_file():
            raise FileNotFoundError(ck)
    if not a.check_only:
        print(ck)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
