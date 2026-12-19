"""Tests for linear_regression.py. Run with: uv run pytest 01-classical-ml

Each test checks one function, against scikit-learn or a numerical gradient.
"""

import linear_regression as lr
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression


@pytest.fixture
def data():
    X, y, _ = lr.make_data(n_samples=300, n_features=3, seed=42)
    return X, y


def sklearn_weights(X, y):
    model = LinearRegression().fit(X, y)
    return np.concatenate([[model.intercept_], model.coef_])


def test_add_bias_shape_and_ones(data):
    X, _ = data
    Xb = lr.add_bias(X)
    assert Xb.shape == (X.shape[0], X.shape[1] + 1)
    assert np.allclose(Xb[:, 0], 1.0)


def test_predict_shape(data):
    X, _ = data
    w = np.zeros(X.shape[1] + 1)
    assert lr.predict(X, w).shape == (X.shape[0],)


def test_mse_loss_is_zero_for_perfect_fit():
    X = np.array([[1.0], [2.0], [3.0]])
    y = 2.0 + 3.0 * X[:, 0]
    assert lr.mse_loss(X, y, np.array([2.0, 3.0])) == pytest.approx(0.0)


def test_closed_form_matches_sklearn(data):
    X, y = data
    assert np.allclose(lr.fit_closed_form(X, y), sklearn_weights(X, y), atol=1e-6)


def test_gradient_matches_numerical_gradient(data):
    X, y = data
    w = np.random.default_rng(0).normal(size=X.shape[1] + 1)
    eps = 1e-6
    numerical = np.array(
        [
            (lr.mse_loss(X, y, w + eps * e) - lr.mse_loss(X, y, w - eps * e)) / (2 * eps)
            for e in np.eye(len(w))
        ]
    )
    assert np.allclose(lr.mse_gradient(X, y, w), numerical, rtol=1e-4, atol=1e-6)


def test_gradient_descent_converges_to_sklearn(data):
    X, y = data
    w, losses = lr.fit_gradient_descent(X, y, lr=0.05, n_iters=3000)
    assert np.allclose(w, sklearn_weights(X, y), atol=1e-3)
    assert len(losses) == 3001
    assert losses[-1] == pytest.approx(lr.mse_loss(X, y, w))
    assert losses[-1] < losses[0]
