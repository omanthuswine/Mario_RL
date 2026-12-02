"""Kiểm tra các wrapper mẹo huấn luyện: FlagBonus, NoProgressTruncation, StickyAction."""
import gymnasium as gym
import numpy as np
import pytest

from mario_ppo.wrappers import FlagBonus, NoProgressTruncation, ScalarizeReward, StickyAction


class _StepEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 4, 3), np.uint8)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, xs, flag_at=None):
        self.xs = list(xs)
        self.flag_at = flag_at
        self.idx = 0
        self.taken = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx = 0
        self.taken = []
        return np.zeros((4, 4, 3), np.uint8), {"x_pos": 40, "flag_get": False}

    def step(self, action):
        self.taken.append(int(action))
        x = self.xs[min(self.idx, len(self.xs) - 1)]
        flag = self.flag_at is not None and self.idx == self.flag_at
        self.idx += 1
        rew = np.array([1.0, -0.1, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.zeros((4, 4, 3), np.uint8), rew, flag, False, {"x_pos": x, "flag_get": flag}


def test_flag_bonus_adds_exact_post_weight_bonus():
    weights = [2.0, 1.0, 2.0, 0.0, 0.0]
    env = ScalarizeReward(FlagBonus(_StepEnv([50, 60], flag_at=1), bonus=5.0, x_weight=weights[0]), weights)
    env.reset()
    _, r0, *_ = env.step(1)
    _, r1, term, *_ = env.step(1)
    assert term
    assert r0 == pytest.approx(2.0 * 1.0 + 1.0 * (-0.1))
    assert r1 == pytest.approx(r0 + 5.0)


def test_no_progress_truncates_by_default_and_terminates_when_configured():
    env = NoProgressTruncation(_StepEnv([45, 45, 45, 50]), max_steps=2, as_terminal=False)
    env.reset()
    _, _, term, trunc, _ = env.step(1)  # x=45 > 40 -> tiến triển
    assert not term and not trunc
    _, _, term, trunc, _ = env.step(1)  # đứng yên lần 1
    assert not term and not trunc
    _, _, term, trunc, _ = env.step(1)  # đứng yên lần 2 -> cắt ngắn
    assert not term and trunc

    env_term = NoProgressTruncation(_StepEnv([40, 40]), max_steps=2, as_terminal=True)
    env_term.reset()
    env_term.step(1)
    _, _, term, trunc, _ = env_term.step(1)
    assert term and not trunc


def test_sticky_action_repeats_previous_when_prob_is_one():
    base = _StepEnv([50, 60, 70])
    env = StickyAction(base, sticky_prob=1.0)
    env.reset(seed=0)
    env.step(2)
    env.step(3)
    env.step(1)
    assert base.taken == [2, 2, 2]
