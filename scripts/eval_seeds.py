"""Đánh giá độ ổn định của một checkpoint bằng giao thức gốc trên nhiều seed.

    python scripts/eval_seeds.py --ckpt checkpoint.pt --level 1-1 --seeds 2026 1 7 42 --out runs/eval-seeds.json

Mỗi seed gọi nguyên evaluate_checkpoint, trên CPU, với chính sách lấy mẫu và
NOOP của script chấm. Kết quả nhiều seed bổ sung cho lần chấm seed 2026;
không thay thế JSON/video chính thức do mario_ppo.evaluate xuất.

Thêm --fixed-game để đo trên game đã sửa lỗi bỏ sót va chạm (mario_ppo/rom_fix.py). Đây là
phép đo phụ; điểm của đề luôn tính trên game gốc.
"""
import argparse
import contextlib
import json
from pathlib import Path
import sys


# Hỗ trợ cả `python scripts/eval_seeds.py` và `python -m scripts.eval_seeds`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _validate(ckpt, seeds, episodes, max_steps, threshold, torch_threads):
    if not Path(ckpt).is_file():
        raise ValueError(f"Không tìm thấy checkpoint: {ckpt}")
    if not seeds:
        raise ValueError("Cần ít nhất một seed.")
    if any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds):
        raise ValueError("Seed phải là số nguyên không âm.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Các seed phải khác nhau để không đếm trùng lượt đánh giá.")
    for name, value in (("episodes", episodes), ("max_steps", max_steps), ("torch_threads", torch_threads)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} phải là số nguyên dương.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold phải nằm trong [0, 1].")


def evaluate_seeds(ckpt, level=None, seeds=(1, 7, 42), episodes=20,
                   max_steps=3000, threshold=0.8, torch_threads=2,
                   *, evaluator=None, on_result=None):
    """Trả tổng hợp cùng toàn bộ kết quả gốc của từng seed.

    `evaluator` và `on_result` cho phép kiểm thử không cần trình giả lập và
    hiển thị tiến độ sau mỗi seed; mặc định dùng evaluate_checkpoint có sẵn.
    Không lấy trung bình để che một seed không đạt: all_solved xét seed tệ nhất.
    """
    seeds = list(seeds)
    _validate(ckpt, seeds, episodes, max_steps, threshold, torch_threads)
    torch_module, old_threads = None, None
    if evaluator is None:
        import torch
        from mario_ppo.evaluate import evaluate_checkpoint

        torch_module = torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(torch_threads)
        evaluator = evaluate_checkpoint

    results = []
    try:
        for seed in seeds:
            result = evaluator(
                ckpt=str(ckpt), level=level, episodes=episodes, seed=seed,
                max_steps=max_steps, threshold=threshold, device="cpu",
            )
            results.append(result)
            if on_result is not None:
                on_result(result)
    finally:
        if torch_module is not None:
            torch_module.set_num_threads(old_threads)

    rates = [result["flag_rate"] for result in results]
    return {
        "checkpoint": str(ckpt),
        "level": results[0]["level"],
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "max_steps": max_steps,
        "threshold": threshold,
        "device": "cpu",
        "torch_threads": torch_threads,
        "min_flag_rate": min(rates),
        "mean_flag_rate": sum(rates) / len(rates),
        "all_solved": all(rate >= threshold for rate in rates),
        "results": results,
    }


def _print_result(result):
    print(f"seed {result['seed']}: flag_rate={result['flag_rate']:.3f}, "
          f"mean_x_pos={result['mean_x_pos']:.1f} ({result['episodes']} lượt)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--level", default=None, help="mặc định: màn trong checkpoint")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 42])
    parser.add_argument("--episodes", type=int, default=20, help="số lượt cho mỗi seed (mặc định: 20)")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--fixed-game", action="store_true", help="đo trên game đã sửa lỗi bỏ sót va chạm")
    parser.add_argument("--out", help="JSON tổng hợp, giữ đầy đủ x_pos/steps/noop_steps từng seed")
    args = parser.parse_args(argv)
    try:
        _validate(args.ckpt, args.seeds, args.episodes, args.max_steps, args.threshold, args.torch_threads)
        if args.out and Path(args.out).resolve() == Path(args.ckpt).resolve():
            raise ValueError("Tệp kết quả không được ghi đè checkpoint.")
    except ValueError as exc:
        parser.error(str(exc))

    game = contextlib.nullcontext()
    if args.fixed_game:
        from mario_ppo.rom_fix import fixed_collision
        game = fixed_collision()
    with game:
        summary = evaluate_seeds(
            args.ckpt, args.level, args.seeds, args.episodes, args.max_steps,
            args.threshold, args.torch_threads, on_result=_print_result,
        )
    summary["fixed_game"] = args.fixed_game
    print(f"{summary['level']}: min_flag_rate={summary['min_flag_rate']:.3f}, "
          f"mean_flag_rate={summary['mean_flag_rate']:.3f} -> "
          f"{'đạt ở mọi seed' if summary['all_solved'] else 'chưa đạt ở mọi seed'}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Đã lưu {out}")
    return summary


if __name__ == "__main__":
    # PowerShell redirected output may default to cp1252, which cannot print Vietnamese.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
