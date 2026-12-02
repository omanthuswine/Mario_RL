"""Cấu hình thăm dò TV3 phải độc lập và giữ đúng nguồn khởi tạo/ngân sách."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ("4-1-tv3-p1.yaml", "1-2-tv3-p2.yaml")


def _load(name):
    return OmegaConf.load(ROOT / "configs" / name)


def _assert_contains_keys(actual, template):
    for key in template:
        assert key in actual.keys(), f"Missing standalone configuration key: {key}"
        if OmegaConf.is_dict(template[key]):
            _assert_contains_keys(actual[key], template[key])


@pytest.mark.parametrize("name", CONFIGS)
def test_probe_is_standalone_with_safe_rollout_budget(name):
    cfg = _load(name)
    _assert_contains_keys(cfg, _load("default.yaml"))
    batch_size = cfg.algo.num_envs * cfg.algo.num_steps
    assert 0 < cfg.algo.total_steps <= 1_000_000
    assert cfg.algo.total_steps % batch_size == 0
    assert batch_size % cfg.algo.num_minibatches == 0
    assert cfg.resume is None
    # The TV1 training tricks are not available yet; no probe may silently depend on them.
    assert cfg.env.flag_bonus == 0
    assert cfg.env.max_no_progress_steps == 0
    assert cfg.env.no_progress_as_terminal is False
    assert cfg.env.sticky_prob == 0


def test_p1_starts_from_scratch_and_resolves_without_default_merge():
    cfg = _load(CONFIGS[0])
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert resolved["init_from"] is None
    assert resolved["level"] == "4-1"
    assert resolved["run_dir"] == "runs/4-1/tv3-p1-s1"


def test_p2_requires_transfer_checkpoint_and_accepts_cli_override():
    cfg = _load(CONFIGS[1])
    assert OmegaConf.is_missing(cfg, "init_from")
    with pytest.raises(MissingMandatoryValue):
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([
        "init_from=runs/1-1/tv1-e0-s1/checkpoints/step_002000000.pt"
    ]))
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert resolved["init_from"].endswith("step_002000000.pt")
    assert resolved["resume"] is None
    assert resolved["level"] == "1-2"
    assert resolved["run_dir"] == "runs/1-2/tv3-p2-s1"


def test_train_rejects_missing_transfer_checkpoint_before_creating_run(tmp_path):
    from mario_ppo.train import train

    cfg = _load(CONFIGS[1])
    cfg.run_dir = str(tmp_path / "must-not-start")
    with pytest.raises(MissingMandatoryValue, match="init_from"):
        train(cfg)
    assert not Path(cfg.run_dir).exists()
