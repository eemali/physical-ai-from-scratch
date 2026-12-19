# Linear regression

**Phase:** 1 · **Code:** [`linear_regression.py`](../code/linear_regression.py) · **Related:** math refreshers on [linear algebra](../../00-math/notes/linear-algebra.md) (projection, normal equations), [probability](../../00-math/notes/probability.md) (maximum likelihood) and [optimization](../../00-math/notes/optimization.md) (gradient descent); logistic regression and regularization (coming next)

> [!NOTE]
> Linear regression predicts a number as a weighted sum of input features, choosing the weights that minimize the mean squared error. It is the simplest model with all the parts every later model has: parameters, a loss, a gradient and an optimizer.

## Intuition

Imagine a cloud of points and a ruler. Linear regression slides and tilts the ruler until the total of the squared vertical gaps between the points and the ruler is as small as possible. With more features, the ruler becomes a flat plane (a hyperplane), but the idea is the same.

Each weight answers one question: "if this feature goes up by one unit and everything else stays the same, how much does the prediction change?" The bias is the prediction when every feature is zero.

Why **squared** error? It punishes large mistakes much more than small ones, it is smooth (so it has a gradient everywhere), and, as shown below, it is exactly what you get if you assume the noise is Gaussian. The price is sensitivity to outliers: one far-away point can pull the whole line towards it.

## Math

**Model.** Stack the $n$ samples as rows of $\mathbf{X} \in \mathbb{R}^{n \times d}$ and add a column of ones in front to get $\mathbf{X}_b \in \mathbb{R}^{n \times (d+1)}$. Then the bias is just $w_0$ and

$$
\hat{\mathbf{y}} = \mathbf{X}_b \mathbf{w}, \qquad \mathbf{w} \in \mathbb{R}^{d+1}, \quad \hat{\mathbf{y}} \in \mathbb{R}^{n}
$$

**Loss.** The mean squared error:

$$
L(\mathbf{w}) = \frac{1}{n} \lVert \mathbf{X}_b \mathbf{w} - \mathbf{y} \rVert^2
= \frac{1}{n} (\mathbf{X}_b \mathbf{w} - \mathbf{y})^\top (\mathbf{X}_b \mathbf{w} - \mathbf{y})
$$

**Gradient.** Expand the product:

$$
L(\mathbf{w}) = \frac{1}{n} \left( \mathbf{w}^\top \mathbf{X}_b^\top \mathbf{X}_b \mathbf{w} - 2 \mathbf{y}^\top \mathbf{X}_b \mathbf{w} + \mathbf{y}^\top \mathbf{y} \right)
$$

Use $\nabla_{\mathbf{w}}(\mathbf{w}^\top A \mathbf{w}) = 2A\mathbf{w}$ for symmetric $A$, and $\nabla_{\mathbf{w}}(\mathbf{b}^\top \mathbf{w}) = \mathbf{b}$:

$$
\nabla_{\mathbf{w}} L = \frac{2}{n} \left( \mathbf{X}_b^\top \mathbf{X}_b \mathbf{w} - \mathbf{X}_b^\top \mathbf{y} \right) = \frac{2}{n} \mathbf{X}_b^\top (\mathbf{X}_b \mathbf{w} - \mathbf{y})
$$

Read it as: **features transposed, times the residuals**. Each weight moves in proportion to how strongly its feature correlates with the current error.

**Closed form.** The loss is convex, so the minimum is where the gradient is zero:

$$
\mathbf{X}_b^\top \mathbf{X}_b \mathbf{w}^* = \mathbf{X}_b^\top \mathbf{y}
\quad \Longrightarrow \quad
\mathbf{w}^* = (\mathbf{X}_b^\top \mathbf{X}_b)^{-1} \mathbf{X}_b^\top \mathbf{y}
$$

These are the **normal equations**: at the optimum, the residual vector is orthogonal (normal) to every column of $\mathbf{X}_b$. Geometrically, $\hat{\mathbf{y}}$ is the projection of $\mathbf{y}$ onto the space spanned by the features.

**Gradient descent.** Start from $\mathbf{w} = \mathbf{0}$ and repeat, with learning rate $\eta$:

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}} L
$$

**Probabilistic view: MSE is maximum likelihood.** Assume each target is the linear prediction plus Gaussian noise:

$$
y_i = \mathbf{x}_{b,i}^\top \mathbf{w} + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)
$$

The log-likelihood of the data is

$$
\log p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = -\frac{n}{2} \log(2\pi\sigma^2) - \frac{1}{2\sigma^2} \sum_{i=1}^{n} (y_i - \mathbf{x}_{b,i}^\top \mathbf{w})^2
$$

The first term doesn't depend on $\mathbf{w}$, so maximizing the likelihood is the same as minimizing the sum of squared errors. Choosing MSE is therefore an assumption about the noise: Gaussian, with the same variance everywhere. Assume Laplace noise instead and you get absolute error (L1 loss), which is more robust to outliers.

## Diagram

```mermaid
flowchart LR
    X[Features X] --> B[Add a bias column of ones to X]
    B --> P["Predict ŷ = Xw"]
    P --> L[MSE loss]
    L --> G["Gradient (2/n) Xᵀ(ŷ − y)"]
    G -->|"w ← w − η ∇L"| P
```

After the second box, $\mathbf{X}$ includes the bias column ($\mathbf{X}_b$ in the equations above). The closed form skips the loop entirely and jumps straight to the point where the gradient is zero.

## Code

Implemented in [`linear_regression.py`](../code/linear_regression.py), with tests in [`test_linear_regression.py`](../code/test_linear_regression.py):

```bash
uv run python 01-classical-ml/code/linear_regression.py          # add --save to rewrite the figure below
uv run pytest 01-classical-ml
```

The core is three lines:

```python
residual = add_bias(X) @ w - y                      # prediction error
grad = (2.0 / len(y)) * add_bias(X).T @ residual    # gradient
w = w - lr * grad                                   # one descent step
```

The tests check the closed form against scikit-learn, the gradient against a numerical (finite-difference) gradient, and that gradient descent reaches the same weights.

**Result** on 200 noisy samples with one feature: both methods find the same line (weights −1.218 and −0.932), and gradient descent reaches the closed-form loss (MSE 0.262) within 0.1% in 20 iterations.

![Fitted lines and the gradient descent loss curve](../assets/linear-regression-fit.png)

## Closed form vs gradient descent

| | Closed form | Gradient descent |
| --- | --- | --- |
| Cost | About $O(nd^2 + d^3)$: building and solving a $d \times d$ system | $O(nd)$ per iteration, times the number of iterations |
| Better when | Few features (up to a few thousand) and the data fits in memory | Many features, huge datasets, or streaming data (use mini-batches) |
| What can go wrong | $\mathbf{X}_b^\top \mathbf{X}_b$ is singular or ill-conditioned when features are collinear | Diverges if the learning rate is too high; slow if features are on very different scales |
| Hyperparameters | None | Learning rate, number of iterations, batch size |

In practice, libraries solve least squares with a QR or SVD decomposition rather than the textbook inverse. Gradient descent matters because it is the only option for models without a closed form, which is every neural network from Phase 2 onwards.

## Where it is used

- **Every linear layer** in a neural network is this model; the final layer of a regression network is linear regression on learned features.
- **Linear probes** (Phase 2) fit a linear model on frozen features to measure how good a representation is.
- **Robot action heads** that regress continuous actions with an MSE loss, as in basic behaviour cloning (Phase 6). Their weakness, averaging over multiple valid actions, is exactly the Gaussian-noise assumption above, and it is why Diffusion Policy exists.
- **Baselines.** Before training anything big, a linear model shows how much signal is in the features.

## Common pitfalls

> [!WARNING]
> Explicitly inverting $\mathbf{X}_b^\top \mathbf{X}_b$ with `np.linalg.inv` is slower and numerically less stable than solving the system. Use `np.linalg.solve` or `np.linalg.lstsq`.

- **Collinear features.** If two features are (nearly) copies of each other, $\mathbf{X}_b^\top \mathbf{X}_b$ is (nearly) singular and the weights become huge and unstable. Remove one feature or add L2 regularization (ridge regression).
- **Unscaled features.** With features on very different scales, the loss surface becomes a long narrow valley. Gradient descent then needs a tiny learning rate and zig-zags. Standardize features first.
- **Learning rate too high.** The loss grows instead of shrinking. Plot the loss curve on every run.
- **Forgetting the bias.** Without the column of ones, the line is forced through the origin.
- **Reading weights as importance.** A weight's size depends on the feature's units, and correlated features share credit unpredictably.
- **Outliers.** Squared error lets one extreme point dominate the fit. Consider Huber or L1 loss.

## Interview questions

<details markdown="1">
<summary>Derive the closed-form solution of linear regression.</summary>

Write the loss as $L(\mathbf{w}) = \frac{1}{n}(\mathbf{X}_b\mathbf{w} - \mathbf{y})^\top(\mathbf{X}_b\mathbf{w} - \mathbf{y})$. Its gradient is $\frac{2}{n}\mathbf{X}_b^\top(\mathbf{X}_b\mathbf{w} - \mathbf{y})$. The loss is convex, so set the gradient to zero: $\mathbf{X}_b^\top\mathbf{X}_b\mathbf{w} = \mathbf{X}_b^\top\mathbf{y}$. If $\mathbf{X}_b^\top\mathbf{X}_b$ is invertible (no collinear features), $\mathbf{w}^* = (\mathbf{X}_b^\top\mathbf{X}_b)^{-1}\mathbf{X}_b^\top\mathbf{y}$. Geometrically, the residual is orthogonal to every feature column, so the prediction is the projection of $\mathbf{y}$ onto the column space of $\mathbf{X}_b$.

</details>

<details markdown="1">
<summary>When would you use gradient descent instead of the closed form?</summary>

When the number of features is large (solving a $d \times d$ system costs about $O(d^3)$ time), when the data doesn't fit in memory or arrives as a stream (mini-batch gradient descent processes it in chunks), or when you add a loss or regularizer that has no closed form, such as L1 (lasso). The closed form is better for small, well-conditioned problems because it is exact and has no learning rate to tune.

</details>

<details markdown="1">
<summary>Why is MSE the maximum-likelihood loss under Gaussian noise?</summary>

Assume each target is the linear prediction plus Gaussian noise:

$$y_i = \mathbf{x}_{b,i}^\top\mathbf{w} + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$

Then the log-likelihood of the data is

$$\log p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = \text{const} - \frac{1}{2\sigma^2} \sum_{i=1}^{n} (y_i - \mathbf{x}_{b,i}^\top\mathbf{w})^2$$

Maximizing it over $\mathbf{w}$ is the same as minimizing the sum of squared errors. So choosing MSE means assuming Gaussian noise with constant variance. Laplace noise would give L1 loss instead.

</details>

<details markdown="1">
<summary>What are the assumptions of linear regression, and what happens when they break?</summary>

1. **Linearity:** the target is a linear function of the features. If not, the model underfits; add feature transformations or use a nonlinear model.
2. **Independent errors.** Correlated errors, as in time series, make the uncertainty estimates too optimistic.
3. **Constant noise variance** (homoscedasticity). If the noise grows with the input, the fit is still unbiased but inefficient, and confidence intervals are wrong; weighted least squares helps.
4. **Gaussian noise**, needed for exact confidence intervals and for MSE to be the maximum-likelihood loss. Heavy-tailed noise means outliers dominate.
5. **No perfect collinearity.** Otherwise $\mathbf{X}_b^\top\mathbf{X}_b$ is singular and the weights aren't unique; ridge regression fixes this.

</details>

## References

- [Stanford CS229 lecture notes](https://cs229.stanford.edu/), part 1: linear regression and the normal equations
- *An Introduction to Statistical Learning*, chapter 3: linear regression
- *Pattern Recognition and Machine Learning* (Bishop), section 3.1: the maximum-likelihood view
