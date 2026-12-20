"""Tests for optimizers.py. Run with: uv run pytest 00-math"""

import numpy as np
import optimizers as opt
import pytest


def test_paths_have_one_row_per_step():
    for path in opt.run_comparison(n_steps=10).values():
        assert path.shape == (11, 2)
        assert np.allclose(path[0], opt.W0)


def test_gradient_descent_is_stable_only_below_two_over_lambda_max():
    lambda_max = 25.0
    stable = opt.gradient_descent(opt.quadratic_grad, opt.W0, 0.99 * 2 / lambda_max, 2000)
    unstable = opt.gradient_descent(opt.quadratic_grad, opt.W0, 1.01 * 2 / lambda_max, 2000)
    assert opt.quadratic_loss(stable[-1]) < 1e-6
    assert opt.quadratic_loss(unstable[-1]) > opt.quadratic_loss(opt.W0)


def test_momentum_beats_gradient_descent_on_an_ill_conditioned_valley():
    paths = opt.run_comparison(n_steps=300)
    gd_steps = opt.steps_to_reach(paths["Gradient descent (lr 0.07)"], 1e-6)
    mom_steps = opt.steps_to_reach(paths["Momentum (lr 0.07, beta 0.5)"], 1e-6)
    assert mom_steps is not None and gd_steps is not None
    assert mom_steps < gd_steps / 2


def test_adam_first_step_is_lr_in_every_coordinate():
    # Bias correction makes m_hat = g and s_hat = g^2 at t = 1, so the step is lr * sign(g).
    path = opt.adam(opt.quadratic_grad, opt.W0, lr=0.1, n_steps=1)
    assert np.allclose(np.abs(path[1] - path[0]), 0.1, atol=1e-6)


def test_adam_converges():
    path = opt.adam(opt.quadratic_grad, opt.W0, lr=0.1, n_steps=300)
    assert opt.quadratic_loss(path[-1]) < 1e-6


def test_warmup_cosine_schedule():
    lrs = [opt.warmup_cosine_lr(s, 100, 10, lr_max=1e-3) for s in range(100)]
    assert lrs[0] == pytest.approx(1e-4)
    assert lrs[9] == pytest.approx(1e-3)
    assert all(a <= b for a, b in zip(lrs[:9], lrs[1:10], strict=True))  # warmup rises
    assert all(a >= b for a, b in zip(lrs[9:-1], lrs[10:], strict=True))  # cosine falls
    assert opt.warmup_cosine_lr(100, 100, 10, lr_max=1e-3) == pytest.approx(0.0)


def test_step_decay_schedule():
    assert opt.step_decay_lr(0, 100, 1.0) == pytest.approx(1.0)
    assert opt.step_decay_lr(50, 100, 1.0) == pytest.approx(0.1)
    assert opt.step_decay_lr(75, 100, 1.0) == pytest.approx(0.01)
    assert opt.step_decay_lr(np.int64(75), 100, 1.0) == pytest.approx(0.01)
