"""Kiểm tra cấu hình đối chứng và điều kiện khởi tạo của các lần chạy TV4."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue

from mario_ppo.ppo import linear_schedule


ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    return OmegaConf.load(ROOT / "configs" / name)


def test_e2_matches_e0_except_entropy_budget_and_output():
    baseline = OmegaConf.to_container(_load("1-1-e0.yaml"), resolve=True)
    experiment = OmegaConf.to_container(_load("1-1-tv4-e2.yaml"), resolve=True)
    assert experiment["run_dir"] == "runs/1-1/tv4-e2-s1"
    assert experiment["algo"]["total_steps"] == 1_998_848
    assert experiment["algo"]["ent_coef_end"] is None
    baseline["run_dir"] = experiment["run_dir"]
    baseline["algo"]["total_steps"] = experiment["algo"]["total_steps"]
    baseline["algo"]["ent_coef_end"] = None
    assert experiment == baseline


def test_e1_matches_e0_except_gamma_budget_and_output():
    baseline = OmegaConf.to_container(_load("1-1-e0.yaml"), resolve=True)
    experiment = OmegaConf.to_container(_load("1-1-tv4-e1.yaml"), resolve=True)
    assert experiment["run_dir"] == "runs/1-1/tv4-e1-s1"
    assert experiment["algo"]["gamma"] == 0.99
    assert experiment["algo"]["total_steps"] == 1_998_848
    baseline["run_dir"] = experiment["run_dir"]
    baseline["algo"]["total_steps"] = experiment["algo"]["total_steps"]
    baseline["algo"]["gamma"] = 0.99
    assert experiment == baseline


@pytest.mark.parametrize("step", [0, 4096, 503808, 1003520, 1998848])
def test_e2_lr_matches_e0_at_comparison_steps(step):
    baseline, experiment = _load("1-1-e0.yaml").algo, _load("1-1-tv4-e2.yaml").algo
    assert linear_schedule(baseline.lr, step, baseline.schedule_steps) == pytest.approx(
        linear_schedule(experiment.lr, step, experiment.schedule_steps)
    )


@pytest.mark.parametrize("name,budget", [
    ("1-1-tv4-e1.yaml", 2_000_000), ("1-1-tv4-e2.yaml", 2_000_000),
    ("3-3-tv4-p3.yaml", 1_000_000),
])
def test_tv4_rollouts_fit_budget_and_configs_are_complete(name, budget):
    cfg = _load(name)
    default = OmegaConf.to_container(_load("default.yaml"), resolve=True)
    for key, value in default.items():
        assert key in cfg.keys()
        if isinstance(value, dict):
            assert set(value) <= set(cfg[key])
    batch_size = cfg.algo.num_envs * cfg.algo.num_steps
    assert 0 < cfg.algo.total_steps <= budget
    assert cfg.algo.total_steps % batch_size == 0
    assert batch_size % cfg.algo.num_minibatches == 0
    assert cfg.resume is None


def test_p3_requires_checkpoint_before_creating_run(tmp_path):
    from mario_ppo.train import train

    cfg = _load("3-3-tv4-p3.yaml")
    cfg.run_dir = str(tmp_path / "not-started")
    assert cfg.level == "3-3"
    assert OmegaConf.is_missing(cfg, "init_from")
    with pytest.raises(MissingMandatoryValue, match="init_from"):
        train(cfg)
    assert not Path(cfg.run_dir).exists()


def test_p3_accepts_explicit_transfer_without_resuming_step_counter():
    cfg = OmegaConf.merge(_load("3-3-tv4-p3.yaml"), OmegaConf.from_dotlist([
        "init_from=runs/1-1/e0-s1/checkpoints/step_002002944.pt",
    ]))
    data = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert data["init_from"].endswith("step_002002944.pt")
    assert data["resume"] is None
