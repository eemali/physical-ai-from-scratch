# Linear regression

**Phase:** 1 · **Code:** [`linear_regression.py`](../code/linear_regression.py) · **Related:** [logistic regression](logistic-regression.md), [linear algebra](../../00-math/notes/linear-algebra.md), [probability](../../00-math/notes/probability.md), [optimization](../../00-math/notes/optimization.md)

> [!NOTE]
> Linear regression predicts a number as a weighted sum of the input features, with the weights chosen to minimize the mean squared error. This note covers the model and loss, the closed-form solution, gradient descent, the probabilistic view, and the assumptions behind the model.

## Introduction

- **Model:** the prediction is a weighted sum of the features plus a bias. With one feature it is a straight line, and with several features it is a flat plane, or hyperplane.
- **Loss:** the weights are chosen to make the average squared gap between predictions and targets as small as possible.
- **Two ways to fit:** the best weights can be computed directly from a formula, or found step by step with gradient descent.
- **Why it matters:** it is the simplest model with every part that later models have, namely parameters, a loss, a gradient and an optimizer, and every linear layer of a neural network computes the same weighted sum.

## Core

### 1. Model and loss

Stack the $n$ samples as the rows of $\mathbf{X} \in \mathbb{R}^{n \times d}$, and add a column of ones in front to get $\mathbf{X} _b \in \mathbb{R}^{n \times (d+1)}$. The first weight $w_0$ is then the bias, and the model and the mean squared error (MSE) are

$$
\hat{\mathbf{y}} = \mathbf{X} _b \mathbf{w}, \qquad L(\mathbf{w}) = \frac{1}{n} \lVert \mathbf{X} _b \mathbf{w} - \mathbf{y} \rVert^2
$$

- **Each weight is the change in the prediction when its feature increases by one unit and the other features stay fixed.**

    The bias is the prediction when every feature is zero. Without the column of ones, the model has no bias, and the fitted line is forced through the origin.

- **A weight's size is not a measure of its feature's importance.**

    The size depends on the feature's units: measuring a length in millimetres instead of metres divides its weight by 1000. Correlated features also share credit unpredictably, so their individual weights can be large, small or of either sign.

- **Squared error punishes large mistakes much more than small ones.**

    It is smooth, so it has a gradient everywhere, and it corresponds to Gaussian noise (section 4). The price is sensitivity to outliers: a single far-away point can pull the whole fit towards it.

**In ML:** every linear layer of a neural network computes $\mathbf{X}\mathbf{W}^\top + \mathbf{b}$, and the last layer of a regression network is linear regression on learned features. A linear model is also the standard first baseline: it shows how much signal the features contain before anything larger is trained.

### 2. Closed-form solution

The loss is convex, so its minimum is where the gradient is zero. Setting the gradient to zero gives the normal equations and their solution:

$$
\mathbf{X} _b^\top \mathbf{X} _b \mathbf{w}^\ast = \mathbf{X} _b^\top \mathbf{y}
\quad \Longrightarrow \quad
\mathbf{w}^\ast = (\mathbf{X} _b^\top \mathbf{X} _b)^{-1} \mathbf{X} _b^\top \mathbf{y}
$$

<details markdown="1">
<summary>Derivation of the normal equations</summary>

1. Expanding the square gives $L(\mathbf{w}) = \frac{1}{n} \big( \mathbf{w}^\top \mathbf{X} _b^\top \mathbf{X} _b \mathbf{w} - 2 \mathbf{y}^\top \mathbf{X} _b \mathbf{w} + \mathbf{y}^\top \mathbf{y} \big)$.
2. Using the gradients $2\mathbf{A}\mathbf{w}$ of $\mathbf{w}^\top \mathbf{A} \mathbf{w}$ for symmetric $\mathbf{A}$ and $\mathbf{a}$ of $\mathbf{a}^\top \mathbf{w}$ (see [linear algebra](../../00-math/notes/linear-algebra.md)), the gradient is $\nabla L = \frac{2}{n} \big( \mathbf{X} _b^\top \mathbf{X} _b \mathbf{w} - \mathbf{X} _b^\top \mathbf{y} \big) = \frac{2}{n} \mathbf{X} _b^\top (\mathbf{X} _b \mathbf{w} - \mathbf{y})$.
3. Setting it to zero gives $\mathbf{X} _b^\top \mathbf{X} _b \mathbf{w}^\ast = \mathbf{X} _b^\top \mathbf{y}$. If $\mathbf{X} _b^\top \mathbf{X} _b$ is invertible, multiplying by its inverse gives $\mathbf{w}^\ast$.

</details>

- **The prediction is the projection of $\mathbf{y}$ onto the space spanned by the features.**

    The normal equations say $\mathbf{X} _b^\top (\mathbf{y} - \mathbf{X} _b \mathbf{w}^\ast) = \mathbf{0}$: the residual is orthogonal, or normal, to every feature column, which gives the equations their name. The prediction $\hat{\mathbf{y}}$ is therefore the point in the column space of $\mathbf{X} _b$ closest to $\mathbf{y}$.

- **Collinear features make the solution unstable or not unique.**

    If two features are nearly copies of each other, $\mathbf{X} _b^\top \mathbf{X} _b$ is nearly singular, and the weights become huge and change a lot with small changes in the data. Removing one of the features, or adding L2 regularization (ridge regression), restores a unique and stable solution (see [linear algebra](../../00-math/notes/linear-algebra.md), section 5).

- **Solve the system instead of computing the inverse.**

    Forming $\mathbf{X} _b^\top \mathbf{X} _b$ squares the condition number, and computing an inverse is slower and less accurate than solving. Libraries solve least squares from $\mathbf{X} _b$ itself with a QR decomposition or an SVD, as `torch.linalg.lstsq` does.

**Example:** on 200 noisy samples with one feature, the closed form gives the weights $[-1.218 \enspace -0.932]^\top$, close to the true weights $[-1.171 \enspace -0.945]^\top$ used to generate the data, with an MSE of 0.262 (see [Code](#code)).

### 3. Gradient descent

Starting from $\mathbf{w} = \mathbf{0}$, gradient descent repeats the update

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L, \qquad \nabla L = \frac{2}{n} \mathbf{X} _b^\top (\mathbf{X} _b \mathbf{w} - \mathbf{y})
$$

- **The gradient is the features transposed, times the residuals.**

    Each entry of $\mathbf{X} _b^\top (\hat{\mathbf{y}} - \mathbf{y})$ sums one feature times the prediction error over all samples. A weight therefore changes most when its feature is large on exactly the samples with large errors, and it stops changing when its feature is uncorrelated with the remaining errors. At the minimum, every feature is uncorrelated with the residuals, which is what the normal equations in section 2 state.

- **Standardize the features before using gradient descent.**

    Features on very different scales turn the loss into a long, narrow valley, because the condition number of the Hessian $\frac{2}{n} \mathbf{X} _b^\top \mathbf{X} _b$ becomes large. Gradient descent then needs a small learning rate and zig-zags (see [optimization](../../00-math/notes/optimization.md)). A learning rate that is too high makes the loss grow instead of falling, so the loss curve should be checked on every run.

- **The closed form is exact for small problems, and gradient descent scales to large ones.**

    | | Closed form | Gradient descent |
    | --- | --- | --- |
    | Cost | About $O(nd^2 + d^3)$, to build and solve a $d \times d$ system | $O(nd)$ per iteration, times the number of iterations |
    | Better when | Up to a few thousand features, and the data fits in memory | Many features, very large datasets or streaming data, with mini-batches |
    | What can go wrong | Collinear features make the system singular or ill-conditioned | Divergence if the learning rate is too high, slow progress on unscaled features |
    | Settings to choose | None | Learning rate, number of iterations, batch size |

**Example:** on the same data, gradient descent with a learning rate of 0.1 comes within 0.1% of the closed-form MSE after 20 iterations and reaches the same weights.

**In ML:** gradient descent matters because most models have no closed form. Every neural network from Phase 2 onwards is trained this way.

### 4. Probabilistic view: MSE is maximum likelihood

Assume that each target is the linear prediction plus independent Gaussian noise:

$$
y_i = \mathbf{x} _i^\top \mathbf{w} + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)
$$

where $\mathbf{x} _i$ is the $i$-th row of $\mathbf{X} _b$.

- **Under Gaussian noise, maximizing the likelihood is the same as minimizing the squared error.**

    The log-likelihood is $-\frac{n}{2} \log(2\pi\sigma^2) - \frac{1}{2\sigma^2} \sum_i (y_i - \mathbf{x} _i^\top \mathbf{w})^2$. The first term does not depend on $\mathbf{w}$, so the maximum-likelihood weights are the least-squares weights (see [probability](../../00-math/notes/probability.md)).

<details markdown="1">
<summary>Derivation of the log-likelihood</summary>

1. Under the model, each target is Gaussian around its prediction, $y_i \mid \mathbf{x} _i \sim \mathcal{N}(\mathbf{x} _i^\top \mathbf{w}, \sigma^2)$, so its density is $\frac{1}{\sqrt{2\pi\sigma^2}} \exp\big( -\frac{(y_i - \mathbf{x} _i^\top \mathbf{w})^2}{2\sigma^2} \big)$.
2. The noise terms are independent, so the likelihood of the data is the product of these densities, and its logarithm is the sum of their logarithms.
3. The logarithm of one density is $-\frac{1}{2} \log(2\pi\sigma^2) - \frac{(y_i - \mathbf{x} _i^\top \mathbf{w})^2}{2\sigma^2}$.
4. Adding over the $n$ samples gives $-\frac{n}{2} \log(2\pi\sigma^2) - \frac{1}{2\sigma^2} \sum_i (y_i - \mathbf{x} _i^\top \mathbf{w})^2$, in which only the second term depends on $\mathbf{w}$.

</details>

- **Choosing MSE is therefore an assumption about the noise.**

    The assumption is Gaussian noise with the same variance everywhere. Laplace noise gives the absolute error instead, which is more robust to outliers, and the Huber loss combines squared error for small residuals with absolute error for large ones.

- **A Gaussian prior on the weights turns least squares into ridge regression.**

    MAP estimation with $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$ adds the penalty $\lambda \lVert \mathbf{w} \rVert^2$, with $\lambda = \sigma^2 / \tau^2$, to the sum of squared errors (see [probability](../../00-math/notes/probability.md), section 5). Setting the gradient to zero gives the closed form $(\mathbf{X} _b^\top \mathbf{X} _b + \lambda \mathbf{I})^{-1} \mathbf{X} _b^\top \mathbf{y}$, and adding $\lambda \mathbf{I}$ makes the matrix invertible even with collinear features. In practice, the bias is not penalized: the first diagonal entry of $\lambda \mathbf{I}$ is set to zero, or the features and targets are centered first.

**In ML:** robot policies trained by behaviour cloning with an MSE loss make the same Gaussian assumption. When a situation allows several good actions, such as passing an obstacle on the left or on the right, the MSE-optimal prediction is their average, which can be a bad action. This is one motivation for Diffusion Policy (Phase 6), which models the full distribution of actions.

### 5. Assumptions

The fitted weights and their uncertainty are only trustworthy when the assumptions behind the model hold.

| Assumption | What goes wrong when it fails | Fix |
| --- | --- | --- |
| Linearity: the target is a linear function of the features | The model underfits | Transform the features, for example with squares or products, or use a nonlinear model |
| Independent errors | Uncertainty estimates become too optimistic, as in time series | Model the correlation, or use time-series methods |
| Constant noise variance (homoscedasticity) | The fit stays unbiased but is inefficient, and confidence intervals are wrong | Weighted least squares |
| Gaussian noise | Outliers dominate the fit, and exact confidence intervals no longer hold | A robust loss such as absolute error or Huber |
| No perfect collinearity | $\mathbf{X} _b^\top \mathbf{X} _b$ is singular, and the weights are not unique | Remove redundant features, or use ridge regression |

## Code

[`linear_regression.py`](../code/linear_regression.py) implements both ways to fit, and [`test_linear_regression.py`](../code/test_linear_regression.py) tests them.

```bash
uv run python 01-classical-ml/code/linear_regression.py   # add --save to rewrite the figure
uv run pytest 01-classical-ml
```

The core of gradient descent is three lines:

```python
residual = add_bias(X) @ w - y                      # prediction error
grad = (2.0 / len(y)) * add_bias(X).T @ residual    # features transposed, times the residuals
w = w - lr * grad                                   # one descent step
```

The tests check the closed form against scikit-learn, the gradient against a numerical gradient computed by finite differences, and that gradient descent reaches the same weights as the closed form.

![Fitted lines from both methods, and the gradient descent loss curve](../assets/linear-regression-fit.png)

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>Derive the closed-form solution of linear regression.</summary>

**Set the gradient of the squared error to zero, which gives the normal equations.**

- The loss is $L(\mathbf{w}) = \frac{1}{n} (\mathbf{X} _b \mathbf{w} - \mathbf{y})^\top (\mathbf{X} _b \mathbf{w} - \mathbf{y})$, and its gradient is $\frac{2}{n} \mathbf{X} _b^\top (\mathbf{X} _b \mathbf{w} - \mathbf{y})$.
- The loss is convex, so setting the gradient to zero gives the minimum: $\mathbf{X} _b^\top \mathbf{X} _b \mathbf{w} = \mathbf{X} _b^\top \mathbf{y}$.
- If $\mathbf{X} _b^\top \mathbf{X} _b$ is invertible, which requires no collinear features, $\mathbf{w}^\ast = (\mathbf{X} _b^\top \mathbf{X} _b)^{-1} \mathbf{X} _b^\top \mathbf{y}$.
- Geometrically, the residual is orthogonal to every feature column, so the prediction is the projection of $\mathbf{y}$ onto the column space of $\mathbf{X} _b$.

</details>

<details markdown="1">
<summary>When would you use gradient descent instead of the closed form?</summary>

**Use gradient descent when the problem is too large for the closed form, or when the loss has no closed form at all.**

- Solving the $d \times d$ system costs about $O(d^3)$ time, which becomes too expensive with many features.
- When the data does not fit in memory or arrives as a stream, mini-batch gradient descent processes it in chunks.
- Some losses and penalties have no closed form, such as L1 regularization (lasso) or any neural network.
- For small, well-conditioned problems, the closed form is better, because it is exact and has no learning rate to tune.

</details>

<details markdown="1">
<summary>Why is MSE the maximum-likelihood loss under Gaussian noise?</summary>

**The log of a Gaussian density is a negative squared error plus a constant, so maximizing the likelihood minimizes the squared error.**

- Assume $y_i = \mathbf{x} _i^\top \mathbf{w} + \varepsilon_i$ with independent noise $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$.
- The log-likelihood is $-\frac{n}{2} \log(2\pi\sigma^2) - \frac{1}{2\sigma^2} \sum_i (y_i - \mathbf{x} _i^\top \mathbf{w})^2$, and only the second term depends on $\mathbf{w}$.
- Choosing MSE therefore means assuming Gaussian noise with constant variance. Laplace noise gives the absolute error instead.

</details>

<details markdown="1">
<summary>What are the assumptions of linear regression, and what happens when they break?</summary>

**The model assumes a linear relationship, independent errors, constant and Gaussian noise, and no perfect collinearity.**

- If the relationship is not linear, the model underfits; feature transformations or a nonlinear model help.
- Correlated errors, as in time series, make the uncertainty estimates too optimistic.
- Noise whose variance changes with the input leaves the fit unbiased but makes it inefficient and the confidence intervals wrong; weighted least squares helps.
- Heavy-tailed noise lets outliers dominate the fit; a robust loss such as Huber helps.
- Perfect collinearity makes $\mathbf{X} _b^\top \mathbf{X} _b$ singular, so the weights are not unique; ridge regression fixes this.

</details>

<details markdown="1">
<summary>Why should features be standardized before training with gradient descent?</summary>

**Features on very different scales make the loss poorly conditioned, so gradient descent becomes slow and unstable.**

- The Hessian of the loss is $\frac{2}{n} \mathbf{X} _b^\top \mathbf{X} _b$, and features on very different scales give it a large condition number.
- The loss then forms a long, narrow valley: the learning rate must be small enough for the steepest direction, so progress along the flattest direction is very slow.
- Standardizing each feature to zero mean and unit variance makes the valley rounder.
- The closed-form solution does not need standardization, because rescaling a feature only rescales its weight and leaves the predictions unchanged. Regularization does need it: the penalty treats all weights the same, so without standardization it shrinks the weights of features whose values are small numbers much more than those of features whose values are large numbers.

</details>

<details markdown="1">
<summary>Can the size of a weight be read as the importance of its feature?</summary>

**No: a weight's size depends on its feature's units, and correlated features share credit unpredictably.**

- A weight is the change in the prediction per unit of its feature, so changing the units changes the weight without changing the model.
- When features are correlated, the model can shift weight between them with little change in the loss, so individual weights can be large, small or of either sign.
- Weights of standardized features are more comparable, but they still describe association, not cause.

</details>

## References

- [Stanford CS229 lecture notes](https://cs229.stanford.edu/), part 1: linear regression, the normal equations and the probabilistic interpretation.
- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), chapter 3: linear regression and its assumptions.
- *Pattern Recognition and Machine Learning* (Bishop), section 3.1: the maximum-likelihood view of least squares.
