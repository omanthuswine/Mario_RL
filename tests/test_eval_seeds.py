"""Kiểm tra hợp đồng đánh giá nhiều seed, không cần ROM/checkpoint huấn luyện."""
import json
from types import SimpleNamespace
import sys

import pytest

from scripts import eval_seeds


@pytest.fixture
def ckpt(tmp_path):
    path = tmp_path / "checkpoint.pt"
    path.touch()
    return path


def fake_result(kwargs, rate=0.9):
    episodes = kwargs["episodes"]
    return {
        "checkpoint": kwargs["ckpt"], "level": kwargs["level"] or "4-1",
        "global_step": 1000, "seed": kwargs["seed"], "episodes": episodes,
        "flag_rate": rate, "mean_x_pos": 100.0,
        "x_pos": [100] * episodes, "steps": [30] * episodes,
        "noop_steps": [2] * episodes, "threshold": kwargs["threshold"],
        "solved": rate >= kwargs["threshold"],
    }


def test_calls_original_protocol_and_preserves_each_result(ckpt):
    calls, originals, reported = [], [], []

    def evaluator(**kwargs):
        calls.append(kwargs)
        result = fake_result(kwargs, {2026: 1.0, 1: 0.8, 7: 0.75}[kwargs["seed"]])
        originals.append(result)
        return result

    summary = eval_seeds.evaluate_seeds(
        ckpt, seeds=[2026, 1, 7], evaluator=evaluator, on_result=reported.append,
    )
    assert calls == [
        {"ckpt": str(ckpt), "level": None, "episodes": 20, "seed": seed,
         "max_steps": 3000, "threshold": 0.8, "device": "cpu"}
        for seed in [2026, 1, 7]
    ]
    assert summary["results"] == originals == reported
    assert all(summary["results"][i] is originals[i] for i in range(3))
    assert summary["level"] == "4-1"
    assert summary["min_flag_rate"] == 0.75
    assert summary["mean_flag_rate"] == pytest.approx(0.85)
    assert summary["all_solved"] is False


def test_threshold_inclusive_and_overrides_forwarded(ckpt):
    def evaluator(**kwargs):
        assert kwargs["episodes"] == 4
        assert kwargs["max_steps"] == 100
        assert kwargs["level"] == "1-2"
        return fake_result(kwargs, rate=0.5)

    summary = eval_seeds.evaluate_seeds(
        ckpt, "1-2", seeds=[42], episodes=4, max_steps=100,
        threshold=0.5, evaluator=evaluator,
    )
    assert summary["all_solved"] is True
    assert summary["episodes_per_seed"] == 4


@pytest.mark.parametrize("override", [
    {"seeds": []}, {"seeds": [1, 1]}, {"seeds": [-1]}, {"seeds": [1.5]},
    {"episodes": 0}, {"max_steps": 0}, {"torch_threads": 0},
    {"threshold": -0.1}, {"threshold": 1.1}, {"threshold": float("nan")},
])
def test_invalid_input_rejected_before_evaluation(ckpt, override):
    def must_not_run(**kwargs):
        pytest.fail("Invalid input must not start an evaluation")

    with pytest.raises(ValueError):
        eval_seeds.evaluate_seeds(ckpt, evaluator=must_not_run, **override)


def test_missing_checkpoint_rejected(tmp_path):
    with pytest.raises(ValueError, match="checkpoint"):
        eval_seeds.evaluate_seeds(tmp_path / "missing.pt")


def test_default_evaluator_restores_torch_threads_on_error(ckpt, monkeypatch):
    thread_counts = []
    fake_torch = SimpleNamespace(get_num_threads=lambda: 8, set_num_threads=thread_counts.append)

    def fail(**kwargs):
        raise RuntimeError("evaluation failed")

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "mario_ppo.evaluate", SimpleNamespace(evaluate_checkpoint=fail))
    with pytest.raises(RuntimeError, match="evaluation failed"):
        eval_seeds.evaluate_seeds(ckpt, seeds=[1], torch_threads=2)
    assert thread_counts == [2, 8]


def test_cli_prints_rates_and_writes_usable_json(ckpt, tmp_path, monkeypatch, capsys):
    real_evaluate_seeds = eval_seeds.evaluate_seeds

    def stub(*args, **kwargs):
        return real_evaluate_seeds(*args, **kwargs, evaluator=lambda **kw: fake_result(kw))

    monkeypatch.setattr(eval_seeds, "evaluate_seeds", stub)
    out = tmp_path / "new-folder" / "seeds.json"
    summary = eval_seeds.main([
        "--ckpt", str(ckpt), "--seeds", "1", "7", "42", "--out", str(out),
    ])
    assert json.loads(out.read_text(encoding="utf-8")) == summary
    output = capsys.readouterr().out
    for seed in [1, 7, 42]:
        assert f"seed {seed}: flag_rate=0.900" in output
    assert "min_flag_rate=0.900" in output


def test_cli_bad_seed_list_has_argparse_error(ckpt, capsys):
    with pytest.raises(SystemExit) as exc:
        eval_seeds.main(["--ckpt", str(ckpt), "--seeds", "1", "1"])
    assert exc.value.code == 2
    assert "khác nhau" in capsys.readouterr().err


def test_cli_output_cannot_overwrite_checkpoint(ckpt, monkeypatch, capsys):
    original = b"checkpoint weights must be preserved"
    ckpt.write_bytes(original)

    def must_not_run(*args, **kwargs):
        pytest.fail("Output collision must be rejected before evaluating the checkpoint")

    monkeypatch.setattr(eval_seeds, "evaluate_seeds", must_not_run)
    same_path = ckpt.parent / "unused" / ".." / ckpt.name
    with pytest.raises(SystemExit) as exc:
        eval_seeds.main(["--ckpt", str(ckpt), "--out", str(same_path)])
    assert exc.value.code == 2
    assert "checkpoint" in capsys.readouterr().err
    assert ckpt.read_bytes() == original
