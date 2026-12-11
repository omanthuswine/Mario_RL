"""Kiểm tra cấu hình nộp, tính sạch của eval_mode và tính hợp lệ của JSON kết quả Mục 4."""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue
import pytest

from mario_ppo.env import make_env
from mario_ppo.train import train
from mario_ppo.wrappers import FlagBonus, NoProgressTruncation, RandomNoopStart, StickyAction


ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    return OmegaConf.load(ROOT / "configs" / name)


def _wrappers(env):
    chain = []
    cur = env
    while cur is not None:
        chain.append(type(cur))
        cur = getattr(cur, "env", None)
    return chain


@pytest.mark.parametrize("name,expected_level,budget", [
    ("1-1-e0.yaml", "1-1", 5_000_000),
    ("4-1-tv4-b2.yaml", "4-1", 10_000_000),
    ("7-1-bonus.yaml", "7-1", 10_000_000),
])
def test_submitted_configs_are_complete_and_within_budget(name, expected_level, budget):
    cfg = _load(name)
    default = OmegaConf.to_container(_load("default.yaml"), resolve=True)
    for key, value in default.items():
        assert key in cfg.keys()
        if isinstance(value, dict):
            assert set(value) <= set(cfg[key])
    assert str(cfg.level) == expected_level
    batch_size = cfg.algo.num_envs * cfg.algo.num_steps
    assert 0 < cfg.algo.total_steps <= budget
    assert cfg.algo.total_steps % batch_size == 0
    assert batch_size % cfg.algo.num_minibatches == 0
    assert cfg.resume is None


@pytest.mark.parametrize("name,expected_level", [
    ("4-1-tv4-b2.yaml", "4-1"),
    ("7-1-bonus.yaml", "7-1"),
])
def test_transfer_configs_require_init_from_before_creating_run(name, expected_level, tmp_path):
    cfg = _load(name)
    cfg.run_dir = str(tmp_path / "blocked")
    assert str(cfg.level) == expected_level
    assert OmegaConf.is_missing(cfg, "init_from")
    with pytest.raises(MissingMandatoryValue, match="init_from"):
        train(cfg)
    assert not Path(cfg.run_dir).exists()


def test_eval_mode_strips_all_e0_training_tricks():
    env_kwargs = OmegaConf.to_container(_load("1-1-e0.yaml").env, resolve=True)
    env = make_env("1-1", seed=0, eval_mode=True, **env_kwargs)
    try:
        chain = _wrappers(env)
        for forbidden in (FlagBonus, NoProgressTruncation, StickyAction, RandomNoopStart, gym.wrappers.NormalizeReward):
            assert forbidden not in chain
    finally:
        env.close()


@pytest.mark.parametrize("rel_path,expected_level,max_steps", [
    ("nop-bai/ket-qua/1-1-e0/ket-qua-1-1-5M.json", "1-1", 5_000_000),
    ("nop-bai/ket-qua/4-1-b2/ket-qua-4-1.json", "4-1", 10_000_000),
    ("nop-bai/ket-qua/7-1/ket-qua-7-1.json", "7-1", 10_000_000),
])
def test_committed_official_results_pass_muc4_protocol(rel_path, expected_level, max_steps):
    data = json.loads((ROOT / rel_path).read_text(encoding="utf-8-sig"))
    expected_noops = np.random.default_rng(2026).integers(0, 31, size=20).tolist()
    assert data["level"] == expected_level
    assert data["episodes"] == 20
    assert data["seed"] == 2026
    assert 0 < data["global_step"] <= max_steps
    assert data["noop_steps"] == expected_noops
    assert len(data["x_pos"]) == 20
    assert len(data["steps"]) == 20
    assert all(0 <= step <= 3000 for step in data["steps"])
    assert data["threshold"] == 0.8
    assert data["flag_rate"] >= 0.8
    assert data["solved"] is True
    assert data["mean_x_pos"] == pytest.approx(sum(data["x_pos"]) / 20)
