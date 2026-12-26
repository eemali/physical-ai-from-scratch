"""A multilayer perceptron with a hand-written backward pass, in PyTorch.

The forward pass stores each layer's pre-activations z and activations a. The backward pass
starts from the softmax cross-entropy gradient (p - y) / n and moves back one layer at a time:
dW = dz^T a_prev, db = sum(dz), then da_prev = dz W and dz_prev = da_prev * f'(z_prev).
Samples are rows here, so the formulas are the transposes of the per-sample column form used
in the note. The tests compare every gradient with autograd and train the network on the
8 x 8 digits from scikit-learn.

Run the demo:    uv run python 02-mlps-cnns/code/mlp.py
Save figures:    add --save (writes mlp-xor.png, activations.png, mlp-approximation.png,
                 mlp-vanishing-gradients.png and mlp-digits.png to 02-mlps-cnns/assets/)
Run the tests:   uv run pytest 02-mlps-cnns
"""

import math
import sys
from pathlib import Path

import torch

DTYPE = torch.float64
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# Activations and their derivatives
# ---------------------------------------------------------------------------

ACTIVATIONS = {
    "relu": (torch.relu, lambda z: (z > 0).to(z.dtype)),
    "sigmoid": (torch.sigmoid, lambda z: torch.sigmoid(z) * (1 - torch.sigmoid(z))),
    "tanh": (torch.tanh, lambda z: 1 - torch.tanh(z) ** 2),
}


def softmax(logits: torch.Tensor) -> torch.Tensor:
    """Row-wise softmax, shifted by the row maximum so exp never overflows."""
    e = (logits - logits.max(1, keepdim=True).values).exp()
    return e / e.sum(1, keepdim=True)


def cross_entropy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy with the log-sum-exp trick: log p_y = z_y - logsumexp(z)."""
    return (torch.logsumexp(logits, 1) - logits[torch.arange(len(y)), y]).mean()


# ---------------------------------------------------------------------------
# The MLP: parameters, forward pass and hand-written backward pass
# ---------------------------------------------------------------------------


def init_mlp(sizes, gen, activation="relu"):
    """Weights (out, in) drawn with variance 2 / fan_in for ReLU (He) and 1 / fan_in for
    sigmoid and tanh; biases start at zero."""
    gain = 2.0 if activation == "relu" else 1.0
    return [
        (
            torch.randn(n_out, n_in, generator=gen, dtype=DTYPE) * math.sqrt(gain / n_in),
            torch.zeros(n_out, dtype=DTYPE),
        )
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def forward(params, X, activation="relu"):
    """Return the logits and the cache of pre-activations zs and activations acts."""
    f, _ = ACTIVATIONS[activation]
    acts, zs = [X], []
    for i, (W, b) in enumerate(params):
        z = acts[-1] @ W.T + b
        zs.append(z)
        acts.append(z if i == len(params) - 1 else f(z))  # no activation on the logits
    return acts[-1], (zs, acts)


def backward(params, cache, y, activation="relu"):
    """Gradients of the mean softmax cross-entropy with respect to every W and b."""
    _, df = ACTIVATIONS[activation]
    zs, acts = cache
    n = len(y)
    dz = softmax(zs[-1])
    dz[torch.arange(n), y] -= 1
    dz /= n  # (p - y) / n, the gradient at the logits
    grads = []
    for i in range(len(params) - 1, -1, -1):
        W, _ = params[i]
        grads.append((dz.T @ acts[i], dz.sum(0)))
        if i > 0:
            dz = (dz @ W) * df(zs[i - 1])  # back through W, then through f
    return grads[::-1]


def accuracy(params, X, y, activation="relu"):
    return (forward(params, X, activation)[0].argmax(1) == y).double().mean().item()


def train(sizes, X, y, X_test, y_test, epochs=60, lr=0.2, batch=128, seed=0):
    """Mini-batch SGD with the hand-written gradients. Returns the parameters and, per
    epoch, the training loss and the test accuracy."""
    gen = torch.Generator().manual_seed(seed)
    params = init_mlp(sizes, gen)
    history = {"train_loss": [], "test_acc": []}
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for start in range(0, len(X), batch):
            idx = perm[start : start + batch]
            _, cache = forward(params, X[idx])
            grads = backward(params, cache, y[idx])
            params = [
                (W - lr * dW, b - lr * db) for (W, b), (dW, db) in zip(params, grads, strict=True)
            ]
        history["train_loss"].append(cross_entropy(forward(params, X)[0], y).item())
        history["test_acc"].append(accuracy(params, X_test, y_test))
    return params, history


# ---------------------------------------------------------------------------
# Small examples
# ---------------------------------------------------------------------------

XOR_X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=DTYPE)
XOR_Y = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=DTYPE)


def xor_mlp(X):
    """Hand-set weights: h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 - 1), output = h1 - 2 h2."""
    h = torch.relu(
        X @ torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=DTYPE).T
        + torch.tensor([0.0, -1.0], dtype=DTYPE)
    )
    return h @ torch.tensor([1.0, -2.0], dtype=DTYPE)


def tiny_network_example():
    """The worked backpropagation example: x = 2, two ReLU hidden units, one linear output,
    squared error with target 1. Returns the forward values and the gradients."""
    x = torch.tensor([2.0], dtype=DTYPE)
    W1 = torch.tensor([[0.5], [-1.0]], dtype=DTYPE, requires_grad=True)
    b1 = torch.tensor([0.0, 1.0], dtype=DTYPE, requires_grad=True)
    W2 = torch.tensor([[2.0, 3.0]], dtype=DTYPE, requires_grad=True)
    b2 = torch.tensor([0.5], dtype=DTYPE, requires_grad=True)
    z1 = W1 @ x + b1
    a1 = torch.relu(z1)
    y_hat = W2 @ a1 + b2
    loss = 0.5 * (y_hat - 1.0) ** 2
    loss.backward()
    return {
        "z1": z1,
        "a1": a1,
        "y_hat": y_hat,
        "loss": loss,
        "dW1": W1.grad,
        "db1": b1.grad,
        "dW2": W2.grad,
        "db2": b2.grad,
    }


def load_digits_split(seed=0):
    """The 8 x 8 digits scaled to [0, 1], split 75% / 25% at random."""
    from sklearn.datasets import load_digits

    d = load_digits()
    X = torch.tensor(d.data, dtype=DTYPE) / 16
    y = torch.tensor(d.target)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    n_train = int(0.75 * len(X))
    tr, te = perm[:n_train], perm[n_train:]
    return X[tr], y[tr], X[te], y[te]


def layer_gradient_norms(activation, depth=10, width=64, seed=0):
    """Norm of each layer's weight gradient at initialization, for a deep MLP on the digits."""
    X, y, _, _ = load_digits_split()
    params = init_mlp(
        [64] + [width] * depth + [10], torch.Generator().manual_seed(seed), activation
    )
    _, cache = forward(params, X[:256], activation)
    grads = backward(params, cache, y[:256], activation)
    return [dW.norm().item() for dW, _ in grads[:-1]]  # hidden layers only


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _show_or_save(fig, out: Path | None) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100)
        plt.close(fig)
    else:
        plt.show()


def plot_xor(out: Path | None = None) -> None:
    """XOR: the best linear fit predicts 0.5 everywhere; the two-unit MLP solves it."""
    import matplotlib.pyplot as plt

    A = torch.cat([XOR_X, torch.ones(4, 1, dtype=DTYPE)], 1)
    w = torch.linalg.lstsq(A, XOR_Y[:, None]).solution.squeeze(1)
    assert torch.allclose(w, torch.tensor([0.0, 0.0, 0.5], dtype=DTYPE), atol=1e-12)
    g = torch.linspace(-0.5, 1.5, 300, dtype=DTYPE)
    gx, gy = torch.meshgrid(g, g, indexing="xy")
    grid = torch.stack([gx.ravel(), gy.ravel()], 1)
    colors = ["tab:blue" if t == 0 else "tab:orange" for t in XOR_Y]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ax = axes[0]
    ax.axhspan(-0.5, 1.5, color="gray", alpha=0.2)
    ax.text(0.5, 0.5, "prediction 0.5\neverywhere", ha="center", va="center", fontsize=12)
    ax.set(title="Best linear model: cannot separate the classes")
    ax = axes[1]
    pred = (xor_mlp(grid) > 0.5).reshape(gx.shape).double()
    ax.contourf(gx, gy, pred, levels=[-0.5, 0.5, 1.5], colors=["tab:blue", "tab:orange"], alpha=0.3)
    ax.set(title="MLP with two ReLU units: solves XOR")
    for ax in axes:
        ax.scatter(XOR_X[:, 0], XOR_X[:, 1], c=colors, s=200, edgecolor="k", zorder=3)
        ax.set(xlabel="x1", ylabel="x2", xlim=(-0.5, 1.5), ylim=(-0.5, 1.5), aspect="equal")
    _show_or_save(fig, out)


def plot_activations(out: Path | None = None) -> None:
    """All the activation functions in one panel, and all their derivatives in another."""
    import matplotlib.pyplot as plt

    x = torch.linspace(-4, 4, 801, requires_grad=True)
    funcs = [
        ("sigmoid", torch.sigmoid, "-"),
        ("tanh", torch.tanh, "-"),
        ("ReLU", torch.relu, "-"),
        ("leaky ReLU (0.1)", lambda t: torch.nn.functional.leaky_relu(t, 0.1), "--"),
        ("GELU", torch.nn.functional.gelu, "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, f, ls in funcs:
        y = f(x)
        (g,) = torch.autograd.grad(y.sum(), x)
        axes[0].plot(x.detach(), y.detach(), lw=2, ls=ls, label=name)
        axes[1].plot(x.detach(), g, lw=2, ls=ls, label=name)
    for ax in axes:
        ax.axhline(0, c="gray", lw=0.5)
        ax.axvline(0, c="gray", lw=0.5)
    axes[0].set(title="Activation functions", xlabel="z", ylabel="f(z)", ylim=(-1.5, 4))
    axes[1].set(title="Their derivatives", xlabel="z", ylabel="f'(z)", ylim=(-0.2, 1.2))
    axes[1].annotate(
        "sigmoid: at most 0.25", xy=(0, 0.25), xytext=(1.2, 0.45), arrowprops={"arrowstyle": "->"}
    )
    axes[1].annotate(
        "ReLU: zero for z < 0", xy=(-2.5, 0), xytext=(-3.9, 0.3), arrowprops={"arrowstyle": "->"}
    )
    axes[0].legend(fontsize=8)
    _show_or_save(fig, out)


def plot_approximation(out: Path | None = None) -> None:
    """One hidden layer of ReLU units fitting a 1D curve with 3, 10 and 100 units."""
    import matplotlib.pyplot as plt

    x = torch.linspace(-3, 3, 200, dtype=DTYPE)[:, None]
    target = torch.sin(2 * x) + 0.3 * x
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, units in zip(axes, [3, 10, 100], strict=True):
        torch.manual_seed(0)
        net = torch.nn.Sequential(
            torch.nn.Linear(1, units), torch.nn.ReLU(), torch.nn.Linear(units, 1)
        ).double()
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(3000):
            opt.zero_grad()
            loss = ((net(x) - target) ** 2).mean()
            loss.backward()
            opt.step()
        ax.plot(x, target, c="k", lw=2, label="target")
        ax.plot(x, net(x).detach(), c="tab:red", lw=2, ls="--", label="MLP")
        ax.set(title=f"{units} hidden ReLU units, MSE {loss.item():.4f}", xlabel="x")
    axes[0].legend(fontsize=9)
    _show_or_save(fig, out)


def plot_vanishing_gradients(out: Path | None = None) -> None:
    """Weight-gradient norm per layer at initialization, 10 hidden layers, sigmoid and ReLU."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for activation, c in [("sigmoid", "tab:blue"), ("relu", "tab:red")]:
        norms = layer_gradient_norms(activation)
        ax.semilogy(range(1, len(norms) + 1), norms, marker="o", c=c, label=activation)
    ax.set(
        title="Gradient size per layer at initialization",
        xlabel="layer (1 = nearest the input)",
        ylabel="norm of the weight gradient (log scale)",
    )
    ax.legend()
    _show_or_save(fig, out)


def plot_digits(history, out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], c="tab:blue")
    axes[0].set(title="Training loss", xlabel="epoch", ylabel="cross-entropy", yscale="log")
    axes[1].plot(epochs, history["test_acc"], c="tab:green")
    axes[1].set(
        title=f"Test accuracy, final {history['test_acc'][-1]:.1%}",
        xlabel="epoch",
        ylabel="accuracy",
        ylim=(0.8, 1.0),
    )
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_xor_weights_solve_xor():
    assert torch.equal(xor_mlp(XOR_X), XOR_Y)


def test_tiny_network_worked_example():
    v = tiny_network_example()
    assert v["a1"].tolist() == [1.0, 0.0] and v["y_hat"].item() == 2.5 and v["loss"].item() == 1.125
    assert v["dW2"].tolist() == [[1.5, 0.0]] and v["db2"].tolist() == [1.5]
    assert v["dW1"].squeeze(1).tolist() == [6.0, 0.0] and v["db1"].tolist() == [3.0, 0.0]


def test_softmax_cross_entropy_gradient_is_p_minus_y():
    logits = torch.tensor([[2.0, 1.0, -1.0]], dtype=DTYPE, requires_grad=True)
    cross_entropy(logits, torch.tensor([0])).backward()
    p = softmax(logits.detach())
    assert torch.allclose(logits.grad, p - torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE))


def test_hand_written_backward_matches_autograd():
    gen = torch.Generator().manual_seed(0)
    X = torch.randn(16, 5, generator=gen, dtype=DTYPE)
    y = torch.randint(0, 3, (16,), generator=gen)
    for activation in ACTIVATIONS:
        params = init_mlp([5, 8, 6, 3], gen, activation)
        _, cache = forward(params, X, activation)
        grads = backward(params, cache, y, activation)
        leaves = [(W.clone().requires_grad_(), b.clone().requires_grad_()) for W, b in params]
        cross_entropy(forward(leaves, X, activation)[0], y).backward()
        for (W, b), (dW, db) in zip(leaves, grads, strict=True):
            assert torch.allclose(W.grad, dW) and torch.allclose(b.grad, db)


def test_finite_difference_check():
    gen = torch.Generator().manual_seed(1)
    X = torch.randn(8, 4, generator=gen, dtype=DTYPE)
    y = torch.randint(0, 3, (8,), generator=gen)
    params = init_mlp([4, 5, 3], gen, "tanh")
    grads = backward(params, forward(params, X, "tanh")[1], y, "tanh")
    W = params[0][0]
    eps = 1e-6
    for i, j in [(0, 0), (2, 3), (4, 1)]:
        old = W[i, j].item()
        W[i, j] = old + eps
        up = cross_entropy(forward(params, X, "tanh")[0], y).item()
        W[i, j] = old - eps
        down = cross_entropy(forward(params, X, "tanh")[0], y).item()
        W[i, j] = old
        assert abs((up - down) / (2 * eps) - grads[0][0][i, j].item()) < 1e-8


def test_digits_test_accuracy_above_95_percent():
    X, y, X_test, y_test = load_digits_split()
    _, history = train([64, 128, 10], X, y, X_test, y_test)
    assert history["test_acc"][-1] > 0.95
    assert history["train_loss"][-1] < history["train_loss"][0] / 5


def test_sigmoid_gradients_vanish_faster_than_relu():
    sig, relu = layer_gradient_norms("sigmoid"), layer_gradient_norms("relu")
    assert sig[0] / sig[-1] < 1e-3  # first layer gets a thousand times less than the last
    assert relu[0] / relu[-1] > 0.1


if __name__ == "__main__":
    v = tiny_network_example()
    print({k: t.detach().tolist() for k, t in v.items()})
    X, y, X_test, y_test = load_digits_split()
    _, history = train([64, 128, 10], X, y, X_test, y_test)
    print(
        f"digits: final train loss {history['train_loss'][-1]:.4f}, test accuracy "
        f"{history['test_acc'][-1]:.4f} after {len(history['test_acc'])} epochs"
    )
    for act in ("sigmoid", "relu"):
        n = layer_gradient_norms(act)
        print(
            act, "layer-1 / layer-10 gradient norm:", f"{n[0] / n[-1]:.2e}", [f"{v:.1e}" for v in n]
        )
    save = "--save" in sys.argv
    plot_xor(out=ASSETS / "mlp-xor.png" if save else None)
    plot_activations(out=ASSETS / "activations.png" if save else None)
    plot_approximation(out=ASSETS / "mlp-approximation.png" if save else None)
    plot_vanishing_gradients(out=ASSETS / "mlp-vanishing-gradients.png" if save else None)
    plot_digits(history, out=ASSETS / "mlp-digits.png" if save else None)
