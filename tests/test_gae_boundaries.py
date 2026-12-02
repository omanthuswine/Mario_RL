"""Các ranh giới autoreset mà TV3 cần giữ đúng khi ghép với train.py."""
import pytest
import torch

from mario_ppo.ppo import compute_gae


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_terminal_takes_precedence_and_ignores_unused_values(mask_dtype):
    # Bốn env độc lập: tiếp tục, terminal, truncated, cả terminal và truncated.
    values = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64)
    rewards = torch.tensor([[2., 3., 4., 5.]], dtype=torch.float64)
    terminated = torch.tensor([[0, 1, 0, 1]], dtype=mask_dtype)
    truncated = torch.tensor([[0, 0, 1, 1]], dtype=mask_dtype)
    final_values = torch.tensor([[float("nan"), float("nan"), 10., float("nan")]],
                                dtype=torch.float64)
    last_value = torch.tensor([6., float("nan"), 999., float("nan")], dtype=torch.float64)
    originals = (rewards, values, terminated, truncated, final_values, last_value)
    inputs = [tensor.clone() for tensor in originals]
    advantages, returns = compute_gae(*inputs, gamma=.5, lam=.95)
    torch.testing.assert_close(advantages, torch.tensor([[4., 1., 6., 1.]], dtype=torch.float64))
    torch.testing.assert_close(returns, advantages + values)
    assert advantages.dtype == values.dtype and advantages.device == values.device
    for original, copied in zip(originals, inputs):
        torch.testing.assert_close(original, copied, equal_nan=True)


def test_mixed_episode_boundaries_match_discounted_returns():
    # lambda=1: cột 0 gồm một terminal và một lượt đang chạy; cột 1 bị cắt giữa đoạn.
    rewards = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    values = torch.tensor([[.1, .2], [.3, .4], [.5, .6]])
    terminated = torch.tensor([[0., 0.], [1., 0.], [0., 0.]])
    truncated = torch.tensor([[False, True], [False, False], [False, False]])
    final_values = torch.tensor([[0., 8.], [0., 0.], [0., 0.]])
    advantages, returns = compute_gae(rewards, values, terminated, truncated, final_values,
                                      torch.tensor([10., 12.]), gamma=.5, lam=1.)
    expected = torch.tensor([[2.5, 6.], [3., 10.], [10., 12.]])
    torch.testing.assert_close(returns, expected)
    torch.testing.assert_close(advantages, expected - values)


def test_gamma_zero_ignores_future_rewards():
    rewards = torch.tensor([[1.], [20.], [300.]])
    values = torch.tensor([[.5], [3.], [8.]])
    zeros = torch.zeros_like(rewards)
    advantages, returns = compute_gae(rewards, values, zeros, zeros, zeros,
                                      torch.tensor([999.]), gamma=0., lam=.95)
    torch.testing.assert_close(returns, rewards)
    torch.testing.assert_close(advantages, rewards - values)
