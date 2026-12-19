"""Tests for logistic_regression.py. Run with: uv run pytest 01-classical-ml"""

import logistic_regression as lr
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression


@pytest.fixture
def blobs():
    return lr.make_blobs(n_per_class=150, gap=2.0, seed=1)


def test_sigmoid_is_stable_and_symmetric():
    z = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])
    s = lr.sigmoid(z)
    assert np.all(np.isfinite(s))
    assert s[0] == 0.0 and s[2] == 0.5 and s[4] == 1.0
    assert np.allclose(s + lr.sigmoid(-z), 1.0)  # sigmoid(-z) = 1 - sigmoid(z)


def test_loss_is_finite_for_confident_predictions():
    X = np.array([[1.0], [-1.0]])
    y = np.array([0.0, 1.0])
    w = np.array([0.0, 1000.0])  # very confident and wrong on both samples
    assert lr.bce_loss(X, y, w) == pytest.approx(1000.0)


def test_gradient_matches_numerical_gradient(blobs):
    X, y = blobs
    w = np.random.default_rng(0).normal(size=X.shape[1] + 1)
    eps = 1e-6
    numerical = np.array(
        [
            (lr.bce_loss(X, y, w + eps * e, 0.1) - lr.bce_loss(X, y, w - eps * e, 0.1)) / (2 * eps)
            for e in np.eye(len(w))
        ]
    )
    assert np.allclose(lr.bce_gradient(X, y, w, l2=0.1), numerical, rtol=1e-5, atol=1e-8)


def test_matches_sklearn_with_the_same_penalty(blobs):
    # sklearn minimizes sum(losses) + (alpha / 2) * ||w||^2, with alpha = 1 / C and the bias
    # not penalized. Dividing by n gives mean loss + (alpha / (2 n)) * ||w||^2, so
    # alpha = l2 * n.
    X, y = blobs
    l2 = 0.05
    w, _, _ = lr.fit_gradient_descent(X, y, l2=l2, n_iters=5000)
    model = LogisticRegression(alpha=l2 * len(y), tol=1e-10, max_iter=10000).fit(X, y)
    assert np.allclose(w, np.r_[model.intercept_, model.coef_[0]], atol=1e-5)


def test_learns_a_good_boundary(blobs):
    X, y = blobs
    w, losses, _ = lr.fit_gradient_descent(X, y, l2=0.01)
    assert lr.accuracy(X, y, w) > 0.8
    assert len(losses) == 2001 and losses[-1] < losses[0]


def test_l2_keeps_weights_bounded_on_separable_data():
    X, y = lr.make_blobs(gap=6.0)
    _, _, free = lr.fit_gradient_descent(X, y, l2=0.0, n_iters=5000)
    _, _, ridge = lr.fit_gradient_descent(X, y, l2=0.01, n_iters=5000)
    assert free[-1] > free[1000] + 1.0  # still growing late in training
    assert abs(ridge[-1] - ridge[1000]) < 0.05  # settled
