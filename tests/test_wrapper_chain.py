"""Kiểm tra thứ tự và sự có mặt của các wrapper do mario_ppo.env.make_env tạo ra.

Chế độ học dùng mục env của configs/1-1-e0.yaml; riêng sticky_prob được ghi đè thành 0.25 (e0 để 0.0,
khi đó make_env không thêm StickyAction) để kiểm tra được cả StickyAction.
"""
import numpy as np
import pytest
from omegaconf import OmegaConf

from mario_ppo.env import make_env


def wrapper_names(env):
    """Tên lớp từ ngoài vào trong, đi theo .env cho tới môi trường gốc (phần tử cuối)."""
    names = []
    while True:
        names.append(type(env).__name__)
        inner = getattr(env, "env", None)
        if inner is None or inner is env:
            return names
        env = inner


def _e0_env_cfg(**overrides):
    cfg = OmegaConf.to_container(OmegaConf.load("configs/1-1-e0.yaml").env, resolve=True)
    cfg.update(overrides)
    return cfg


def _inner_of(names, inner, outer):
    """`inner` nằm trong `outer` (gần game hơn) = đứng sau trong danh sách ngoài-vào-trong."""
    return names.index(inner) > names.index(outer)


@pytest.fixture
def train_env():
    env = make_env("1-1", seed=0, eval_mode=False, **_e0_env_cfg(sticky_prob=0.25))
    yield env
    env.close()


@pytest.fixture
def eval_env():
    env = make_env("1-1", seed=0, eval_mode=True, **_e0_env_cfg(noop_max=30))
    yield env
    env.close()


TRAIN_REQUIRED = ["ButtonActions", "FrameSkip", "RandomNoopStart", "StickyAction", "FlagBonus",
                  "NoProgressTruncation", "ScalarizeReward", "GrayResize", "FrameStackObservation",
                  "NormalizeReward"]
EVAL_FORBIDDEN = ["RandomNoopStart", "StickyAction", "FlagBonus", "NoProgressTruncation", "NormalizeReward"]
EVAL_REQUIRED = ["ButtonActions", "FrameSkip", "ScalarizeReward", "GrayResize", "FrameStackObservation"]


def test_train_mode_has_all_wrappers(train_env):
    names = wrapper_names(train_env)
    missing = [n for n in TRAIN_REQUIRED if n not in names]
    assert not missing, f"thiếu {missing}; chuỗi thật: {names}"


def test_train_mode_relative_order(train_env):
    names = wrapper_names(train_env)
    assert _inner_of(names, "FrameSkip", "GrayResize"), names
    assert _inner_of(names, "ScalarizeReward", "NormalizeReward"), names


def test_e0_config_as_is_has_no_sticky_action():
    env = make_env("1-1", seed=0, eval_mode=False, **_e0_env_cfg())
    try:
        assert "StickyAction" not in wrapper_names(env)  # sticky_prob: 0.0 trong 1-1-e0.yaml
    finally:
        env.close()


def test_eval_mode_drops_training_wrappers(eval_env):
    names = wrapper_names(eval_env)
    present = [n for n in EVAL_FORBIDDEN if n in names]
    assert not present, f"chế độ chấm không được có {present}; chuỗi thật: {names}"
    missing = [n for n in EVAL_REQUIRED if n not in names]
    assert not missing, f"thiếu {missing}; chuỗi thật: {names}"


@pytest.mark.parametrize("env_fixture", ["train_env", "eval_env"])
def test_observation_shape_and_dtype(env_fixture, request):
    env = request.getfixturevalue(env_fixture)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
    obs, *_ = env.step(0)
    assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
