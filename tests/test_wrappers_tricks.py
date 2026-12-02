"""Kiểm tra các wrapper mẹo huấn luyện của TV1 (StickyAction, FlagBonus, NoProgressTruncation) và cách
make_env bật chúng theo khóa cấu hình (phan-cong.md mục 2)."""
import gymnasium as gym
import numpy as np
import pytest

from mario_ppo.wrappers import (FlagBonus, FrameSkip, NoProgressTruncation, RandomNoopStart, ScalarizeReward,
                                StickyAction)

TRICK_WRAPPERS = (StickyAction, FlagBonus, NoProgressTruncation)


class _ScriptedEnv(gym.Env):
    """Môi trường giả điều khiển được: chuỗi x_pos, bước kết thúc và có chạm cờ hay không.

    - xs: x_pos ở reset là xs[0], ở bước k là xs[min(k, len(xs) - 1)].
    - end_at: bước kết thúc lượt (terminated=True); flag: lượt kết thúc là chạm cờ (flag_get=True) hay chết.
    - Phần thưởng véc-tơ 5 chiều cố định [1, 2, 3, 4, 5]; ghi lại các hành động thực sự nhận được.
    """

    observation_space = gym.spaces.Box(0, 255, (4, 4), np.uint8)
    action_space = gym.spaces.Discrete(7)
    REWARD = np.arange(1, 6, dtype=np.float32)

    def __init__(self, xs=(0,), end_at=None, flag=False):
        self.xs, self.end_at, self.flag = list(xs), end_at, flag
        self.k, self.actions = 0, []

    def _x(self):
        return self.xs[min(self.k, len(self.xs) - 1)]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # đặt self.np_random theo seed (StickyAction dùng qua wrapper)
        self.k, self.actions = 0, []
        return np.zeros((4, 4), np.uint8), {"x_pos": self._x()}

    def step(self, action):
        self.k += 1
        self.actions.append(int(action))
        terminated = self.end_at is not None and self.k >= self.end_at
        info = {"x_pos": self._x(), "flag_get": bool(terminated and self.flag)}
        return np.zeros((4, 4), np.uint8), self.REWARD.copy(), terminated, False, info


# --------------------------------------------------------------------------------------------- StickyAction

def test_sticky_prob_zero_always_executes_new_action():
    env = StickyAction(_ScriptedEnv(), prob=0.0)
    env.reset(seed=0)
    acts = [i % 7 for i in range(200)]
    for a in acts:
        env.step(a)
    assert env.unwrapped.actions == acts


def test_sticky_prob_near_one_repeats_previous_action():
    env = StickyAction(_ScriptedEnv(), prob=0.999)
    env.reset(seed=0)
    for a in range(1, 101):
        env.step(a % 6 + 1)  # không bao giờ xin NOOP
    executed = env.unwrapped.actions
    # last_action ban đầu là NOOP, nên gần như mọi bước đều lặp lại NOOP
    assert executed.count(0) >= 90
    # reset đặt lại last_action về NOOP
    env.step(5)
    env.reset(seed=1)
    assert env.last_action == 0


def test_sticky_same_seed_same_executed_actions():
    def run(seed):
        env = StickyAction(_ScriptedEnv(), prob=0.5)
        env.reset(seed=seed)
        for a in [i % 7 for i in range(300)]:
            env.step(a)
        return env.unwrapped.actions

    assert run(7) == run(7)
    assert run(7) != run(8)


@pytest.mark.parametrize("prob", [1.0, -0.1, 1.5])
def test_sticky_rejects_bad_prob(prob):
    with pytest.raises(ValueError):
        StickyAction(_ScriptedEnv(), prob=prob)


# --------------------------------------------------------------------------------------------- FlagBonus

def test_flag_bonus_only_on_flag_step_and_only_x_component():
    env = FlagBonus(_ScriptedEnv(end_at=3, flag=True), bonus=10.0)
    env.reset()
    for _ in range(2):
        _, r, terminated, _, _ = env.step(1)
        assert not terminated
        assert np.allclose(r, _ScriptedEnv.REWARD)
    _, r, terminated, _, info = env.step(1)
    assert terminated and info["flag_get"]
    assert r.dtype == np.float32
    assert r[0] == pytest.approx(1.0 + 10.0)
    assert np.allclose(r[1:], _ScriptedEnv.REWARD[1:])


def test_flag_bonus_not_paid_on_death():
    env = FlagBonus(_ScriptedEnv(end_at=2, flag=False), bonus=10.0)
    env.reset()
    env.step(1)
    _, r, terminated, _, info = env.step(1)
    assert terminated and not info["flag_get"]
    assert np.allclose(r, _ScriptedEnv.REWARD)


def test_flag_bonus_once_per_episode_and_reset_rearms():
    inner = _ScriptedEnv(end_at=1, flag=True)
    env = FlagBonus(inner, bonus=5.0)
    env.reset()
    r1 = env.step(0)[1]
    r2 = env.step(0)[1]  # môi trường giả vẫn báo chạm cờ nếu bước tiếp mà không reset
    assert r1[0] == pytest.approx(6.0) and r2[0] == pytest.approx(1.0)
    env.reset()
    assert env.step(0)[1][0] == pytest.approx(6.0)


def test_flag_bonus_does_not_mutate_inner_reward():
    inner = _ScriptedEnv(end_at=1, flag=True)
    shared = inner.REWARD.copy()
    inner.step = lambda a: (np.zeros((4, 4), np.uint8), shared, True, False, {"x_pos": 0, "flag_get": True})
    env = FlagBonus(inner, bonus=5.0)
    env.reset()
    env.step(0)
    assert np.allclose(shared, _ScriptedEnv.REWARD)


# --------------------------------------------------------------------------------------------- NoProgressTruncation

def test_no_progress_truncates_exactly_at_max_steps():
    env = NoProgressTruncation(_ScriptedEnv(xs=[40]), max_steps=5)
    env.reset()
    for _ in range(4):
        _, _, terminated, truncated, info = env.step(0)
        assert not terminated and not truncated and "no_progress" not in info
    _, _, terminated, truncated, info = env.step(0)
    assert truncated and not terminated
    assert info["no_progress"] is True


def test_no_progress_counter_resets_when_x_increases():
    # đứng yên 4 bước, tiến 1 bước, rồi đứng yên tiếp
    xs = [40, 40, 40, 40, 40, 41] + [41] * 20
    env = NoProgressTruncation(_ScriptedEnv(xs=xs), max_steps=5)
    env.reset()
    for _ in range(4):
        env.step(0)
    assert env.counter == 4
    env.step(0)  # x = 41 > 40
    assert env.counter == 0 and env.best_x == 41
    truncated_at = None
    for t in range(1, 11):
        _, _, _, truncated, _ = env.step(0)
        if truncated:
            truncated_at = t
            break
    assert truncated_at == 5


def test_no_progress_going_back_does_not_reset_counter():
    xs = [100, 100, 90, 95, 99, 100, 100]
    env = NoProgressTruncation(_ScriptedEnv(xs=xs), max_steps=6)
    env.reset()
    outs = [env.step(0) for _ in range(6)]
    assert outs[-1][3] is True  # lùi rồi quay lại x cũ vẫn không tính là tiến


def test_no_progress_as_terminal():
    env = NoProgressTruncation(_ScriptedEnv(xs=[0]), max_steps=3, as_terminal=True)
    env.reset()
    env.step(0)
    env.step(0)
    _, _, terminated, truncated, info = env.step(0)
    assert terminated and not truncated and info["no_progress"]


def test_no_progress_reset_clears_counter():
    env = NoProgressTruncation(_ScriptedEnv(xs=[0]), max_steps=3)
    env.reset()
    env.step(0)
    env.step(0)
    assert env.counter == 2
    env.reset()
    assert env.counter == 0 and env.best_x == 0
    assert not env.step(0)[3] and not env.step(0)[3]
    assert env.step(0)[3]


def test_no_progress_leaves_real_episode_end_alone():
    env = NoProgressTruncation(_ScriptedEnv(xs=[0], end_at=3), max_steps=3)
    env.reset()
    env.step(0)
    env.step(0)
    _, _, terminated, truncated, info = env.step(0)
    assert terminated and not truncated and "no_progress" not in info


def test_no_progress_does_not_mutate_inner_info():
    inner_info = {"x_pos": 0}
    inner = _ScriptedEnv(xs=[0])
    inner.step = lambda a: (np.zeros((4, 4), np.uint8), inner.REWARD.copy(), False, False, inner_info)
    env = NoProgressTruncation(inner, max_steps=1)
    env.reset()
    _, _, _, truncated, info = env.step(0)
    assert truncated and info["no_progress"] and "no_progress" not in inner_info


@pytest.mark.parametrize("n", [0, -1, 2.5, True])
def test_no_progress_rejects_bad_max_steps(n):
    with pytest.raises(ValueError):
        NoProgressTruncation(_ScriptedEnv(), max_steps=n)


# --------------------------------------------------------------------------------------------- make_env (cần nes_py)

ALL_TRICKS = dict(flag_bonus=15.0, max_no_progress_steps=100, no_progress_as_terminal=False, sticky_prob=0.25)


def _chain(env):
    """Danh sách kiểu wrapper từ ngoài vào trong, dừng ở môi trường gốc."""
    out = []
    while isinstance(env, gym.Wrapper):
        out.append(type(env))
        env = env.env
    return out


def _make(**kw):
    from mario_ppo.env import make_env
    env = make_env("1-1", seed=0, **kw)
    chain = _chain(env)
    return env, chain


def test_make_env_eval_mode_ignores_all_tricks():
    env, chain = _make(eval_mode=True, noop_max=30, **ALL_TRICKS)
    try:
        assert not any(t in chain for t in TRICK_WRAPPERS + (RandomNoopStart,))
        # đúng chuỗi của eval_mode khi không có khóa mẹo nào
        env0, chain0 = _make(eval_mode=True, noop_max=30)
        env0.close()
        assert chain == chain0
    finally:
        env.close()


def test_make_env_training_enables_all_tricks_in_order():
    env, chain = _make(noop_max=30, **ALL_TRICKS)
    try:
        # từ ngoài vào trong: ScalarizeReward -> NoProgress -> RandomNoop -> FlagBonus -> Sticky -> FrameSkip
        i = chain.index(ScalarizeReward)
        assert chain[i + 1:i + 6] == [NoProgressTruncation, RandomNoopStart, FlagBonus, StickyAction, FrameSkip]
        sticky = next(w for w in _iter(env) if isinstance(w, StickyAction))
        flag = next(w for w in _iter(env) if isinstance(w, FlagBonus))
        nop = next(w for w in _iter(env) if isinstance(w, NoProgressTruncation))
        assert sticky.prob == 0.25
        assert flag.bonus == pytest.approx(15.0 / 1.0)  # weights[0] mặc định = 1
        assert nop.max_steps == 100 and nop.as_terminal is False
        env.reset(seed=0)
        env.step(1)
    finally:
        env.close()


def test_make_env_flag_bonus_divided_by_x_weight():
    env, _ = _make(flag_bonus=15.0, weights=[0.5, 1.0, 2.0, 0.05, 0.05])
    try:
        flag = next(w for w in _iter(env) if isinstance(w, FlagBonus))
        assert flag.bonus == pytest.approx(30.0)  # 30 đơn vị x_pos * 0.5 = 15 sau trọng số
    finally:
        env.close()


def test_make_env_no_progress_as_terminal_flag():
    env, _ = _make(max_no_progress_steps=10, no_progress_as_terminal=True)
    try:
        nop = next(w for w in _iter(env) if isinstance(w, NoProgressTruncation))
        assert nop.as_terminal is True
    finally:
        env.close()


def test_make_env_flag_bonus_rejects_nonpositive_x_weight():
    from mario_ppo.env import make_env
    with pytest.raises(ValueError, match="weights"):
        make_env("1-1", seed=0, flag_bonus=15.0, weights=[0.0, 1.0, 2.0, 0.05, 0.05])


def test_make_env_unknown_key_warns():
    with pytest.warns(UserWarning, match="flag_bonuss"):
        env, _ = _make(flag_bonuss=15.0)
    env.close()


def test_make_env_without_tricks_unchanged_chain():
    from mario_ppo.wrappers import ButtonActions, DeathPenaltyFix, GrayResize, XPosWrapFix
    expected_top = [gym.wrappers.NormalizeReward, gym.wrappers.RecordEpisodeStatistics,
                    gym.wrappers.FrameStackObservation, GrayResize, ScalarizeReward]
    expected_bottom = [FrameSkip, ButtonActions, XPosWrapFix, DeathPenaltyFix]
    for noop_max, middle in [(0, []), (30, [RandomNoopStart])]:
        env, chain = _make(noop_max=noop_max)
        env.close()
        assert chain[:9 + len(middle)] == expected_top + middle + expected_bottom
        # đặt rõ giá trị tắt cũng phải cho cùng chuỗi
        env, chain_off = _make(noop_max=noop_max, flag_bonus=0.0, max_no_progress_steps=0,
                               no_progress_as_terminal=False, sticky_prob=0.0)
        env.close()
        assert chain_off == chain


def _iter(env):
    while isinstance(env, gym.Wrapper):
        yield env
        env = env.env
