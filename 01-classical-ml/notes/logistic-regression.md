# Logistic regression and regularization

**Phase:** 1 · **Code:** [`logistic_regression.py`](../code/logistic_regression.py) · **Related:** [linear regression](linear-regression.md), math refreshers on [probability](../../00-math/notes/probability.md) (cross-entropy, MAP) and [optimization](../../00-math/notes/optimization.md) (gradient descent, convexity)

> [!NOTE]
> Logistic regression is a linear model of the log-odds: a weighted sum of the features is squashed by a sigmoid into a probability, and the weights are fit by maximizing the likelihood of the labels (minimizing cross-entropy). L2 or L1 regularization keeps the weights from growing without bound and, in the L1 case, switches off features entirely.

## Intuition

Linear regression outputs any real number, but a classifier needs a probability between 0 and 1. Logistic regression keeps the linear score $z = \mathbf{w}^\top \mathbf{x}$ and passes it through the sigmoid, an S-shaped curve that maps large negative scores to almost 0, large positive scores to almost 1, and a score of 0 to exactly 0.5.

The score itself has a meaning: it is the **log-odds** of the positive class. Each weight says how much one unit of its feature raises or lowers the log-odds. The decision boundary, where the probability is 0.5, is where the score is zero: a straight line in 2-D and a flat hyperplane in general. The sigmoid only changes how confident the model is on either side of that boundary, not where it lies.

Training asks which weights make the observed labels most probable. That gives the cross-entropy loss, whose gradient has the same "features times errors" shape as linear regression. What differs is that there is no closed form, and that when the classes can be perfectly separated, the model keeps becoming more confident forever. Regularization stops that.

## Math

**Model.** Let $\mathbf{x}_i$ be the $i$-th row of $\mathbf{X}_b$, the feature matrix with a leading column of ones, so $w_0$ is the bias:

$$
p_i = p(y_i = 1 \mid \mathbf{x}_i) = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}, \qquad z_i = \mathbf{w}^\top \mathbf{x}_i
$$

Inverting the sigmoid shows that the score is the log-odds:

$$
\log \frac{p_i}{1 - p_i} = \mathbf{w}^\top \mathbf{x}_i
$$

So $e^{w_j}$ is an **odds ratio**: one more unit of feature $j$ multiplies the odds of class 1 by $e^{w_j}$, with the other features fixed.

**Loss.** Each label is a Bernoulli outcome with probability $p_i$. As derived in the [probability note](../../00-math/notes/probability.md), the negative log-likelihood is the binary cross-entropy:

$$
L(\mathbf{w}) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \Big]
$$

**Gradient.** The sigmoid has the convenient derivative $\sigma'(z) = \sigma(z)(1 - \sigma(z))$. For one sample, the chain rule through $p_i$ gives

$$
\frac{\partial L_i}{\partial z_i} = -\frac{y_i}{p_i} p_i (1 - p_i) + \frac{1 - y_i}{1 - p_i} p_i (1 - p_i) = p_i - y_i
$$

and since $\partial z_i / \partial \mathbf{w} = \mathbf{x}_i$:

$$
\nabla_{\mathbf{w}} L = \frac{1}{n} \mathbf{X}_b^\top (\mathbf{p} - \mathbf{y})
$$

This is the linear regression gradient again, with the predicted probability in place of the predicted value. (Without the factor 2, because cross-entropy has no square.)

**Convexity, and no closed form.** The Hessian is

$$
\nabla^2_{\mathbf{w}} L = \frac{1}{n} \mathbf{X}_b^\top \mathbf{S} \mathbf{X}_b, \qquad \mathbf{S} = \text{diag}\big(p_i (1 - p_i)\big)
$$

Every $p_i (1 - p_i)$ is positive, so the Hessian is positive semi-definite and the loss is convex: gradient descent finds the global minimum. But setting the gradient to zero gives equations that are nonlinear in $\mathbf{w}$ (through $\mathbf{p}$), so there is no formula like the normal equations. Newton's method with this Hessian is the classic solver (iteratively reweighted least squares).

**Separable data.** If a hyperplane separates the two classes perfectly, scaling $\mathbf{w}$ up pushes every $p_i$ closer to its label and lowers the loss, forever. The loss approaches zero but no finite $\mathbf{w}$ reaches it, so the maximum-likelihood estimate doesn't exist. Gradient descent keeps growing the weights; their direction settles on the maximum-margin separator, the same boundary an SVM finds, but the probabilities become absurdly overconfident.

**L2 regularization.** Add a penalty on the weights, but not on the bias:

$$
L_{\text{L2}}(\mathbf{w}) = L(\mathbf{w}) + \frac{\lambda}{2} \sum_{j=1}^{d} w_j^2, \qquad \nabla L_{\text{L2}} = \nabla L + \lambda \mathbf{w} \quad (\text{bias entry excluded})
$$

The penalty makes the loss strictly convex, so the minimum is unique and finite even on separable data. As in the [probability note](../../00-math/notes/probability.md), this is MAP estimation with a Gaussian prior on the weights. The bias is left out because shifting all scores by a constant says nothing about model complexity.

**L1 regularization.** Penalize absolute values instead:

$$
L_{\text{L1}}(\mathbf{w}) = L(\mathbf{w}) + \lambda \sum_{j=1}^{d} \lvert w_j \rvert
$$

This is a Laplace prior, and it sets many weights to **exactly zero**. The reason is in how hard each penalty pulls a weight back towards zero. The L2 pull is $\lambda w_j$: it fades as the weight shrinks, so a small weight is barely pushed and never quite reaches zero. The L1 pull is $\lambda$ times the sign of $w_j$: a constant force no matter how small the weight is. If the loss gradient on a weight, measured at zero, is weaker than $\lambda$, nothing can hold the weight away from zero, so it lands exactly there and stays. Geometrically, the L1 constraint region is a diamond whose corners lie on the axes, and the loss contours usually touch it first at a corner, where some coordinates are zero.

**More than two classes.** Use one score per class and the softmax, $p_{ik} = e^{z_{ik}} / \sum_c e^{z_{ic}}$, with categorical cross-entropy. The gradient keeps the same form, $\frac{1}{n} \mathbf{X}_b^\top (\mathbf{P} - \mathbf{Y})$, with one column per class and one-hot labels in $\mathbf{Y}$.

## Diagram

```mermaid
flowchart LR
    X["Features x, with a 1 for the bias"] --> Z["Score z = wᵀx (log-odds)"]
    Z --> S["Sigmoid: p = σ(z)"]
    S --> L["Cross-entropy + L2 penalty"]
    L --> G["Gradient Xᵀ(p − y)/n + λw"]
    G -->|"w ← w − η · gradient"| Z
```

The boundary is wherever the score is zero. The sigmoid only turns the distance from it into a probability.

## Code

Implemented in [`logistic_regression.py`](../code/logistic_regression.py), with tests in [`test_logistic_regression.py`](../code/test_logistic_regression.py):

```bash
uv run python 01-classical-ml/code/logistic_regression.py          # add --save to rewrite the figure below
uv run pytest 01-classical-ml
```

The training step, and the two details that keep it numerically safe:

```python
grad = add_bias(X).T @ (sigmoid(add_bias(X) @ w) - y) / len(y)   # features times errors
grad[1:] += l2 * w[1:]                                             # L2, bias not penalized
w = w - lr * grad

# sigmoid: e = exp(-|z|), then 1/(1+e) for z >= 0 and e/(1+e) for z < 0, so exp never overflows
# loss:    mean(logaddexp(0, z) - y * z), which equals cross-entropy but never takes log(0)
```

The tests check that the sigmoid stays finite at ±1000, the gradient against a numerical gradient, the fitted weights against scikit-learn with the same penalty (they agree to within $10^{-5}$), and that L2 keeps the weights bounded on separable data.

**Results** on scikit-learn's breast cancer dataset (569 tumours, 30 features, standardized, 426 for training and 143 for testing), after 2,000 steps of gradient descent:

| L2 strength $\lambda$ | Train accuracy | Test accuracy | Weight norm |
| --- | --- | --- | --- |
| 0 | 99.1% | 95.8% | 6.13, and still growing |
| 0.01 | 99.1% | 95.1% | 2.32 |
| 0.1 | 97.2% | 95.8% | 1.11 |

Predicting the majority class alone would score 62.9%. One test sample is 0.7 percentage points, so the three test accuracies differ by a single tumour. The real difference is in the weights: without L2 they keep growing (16.5 after 20,000 steps), so the predicted probabilities keep drifting towards 0 and 1 even though the accuracy no longer changes.

![Decision boundary with probability contours, and weight norm on separable data with and without L2](../assets/logistic-regression.png)

On the left, the boundary is a straight line, and the probability fades from 0 to 1 across it. On the right, on data that a line separates perfectly, the weights keep growing without a penalty and settle with one.

**L1 vs L2 on the same data**, with scikit-learn at the same strength:

```python
from sklearn.linear_model import LogisticRegression

l1 = LogisticRegression(l1_ratio=1.0, solver="saga", alpha=20, max_iter=20000).fit(X_tr, y_tr)
l2 = LogisticRegression(l1_ratio=0.0, alpha=20, max_iter=20000).fit(X_tr, y_tr)
# L1: 4 of 30 weights non-zero, test accuracy 95.1%
# L2: all 30 non-zero (smallest |w| = 0.007), test accuracy 95.8%
```

L1 found that 4 of the 30 measurements carry almost all of the signal. L2 shrank the weights but kept every feature.

## Where it is used

- **The last layer of every classifier** (Phase 2 onwards) is softmax regression on learned features; the network learns features that make the classes linearly separable for it.
- **Linear probes** (Phase 2): logistic regression on frozen features measures how much a representation already knows.
- **Reward models and DPO** (Phase 4): the Bradley–Terry preference model is logistic regression on the difference of two rewards, and the DPO loss is a logistic loss on a difference of log-probability ratios.
- **Binary heads in robotics** (Phases 6–7): grasp success, contact, collision or "task done" predictors are a sigmoid on a learned score, trained with binary cross-entropy.
- **Weight decay** (all phases): the L2 penalty here is the same weight decay used to train deep networks, applied in decoupled form by AdamW (see the [optimization note](../../00-math/notes/optimization.md)).
- **Feature selection**: L1-regularized logistic regression is a quick way to find which of many signals matter.

## Common pitfalls

> [!WARNING]
> Never compute `np.log(sigmoid(z))` directly. For large $\lvert z \rvert$ the probability rounds to exactly 0 or 1 and the loss becomes infinite. Compute the loss from the logit with `logaddexp` (or `BCEWithLogitsLoss` in PyTorch), and make the sigmoid itself overflow-safe.

- **Regularizing unscaled features.** The penalty treats every weight the same, but a weight's size depends on its feature's units. Standardize first, or the penalty falls mostly on features measured in small units.
- **Penalizing the bias.** That pulls predictions towards 50% for no reason. Libraries exclude it; from-scratch code has to as well.
- **Ignoring separable data.** Without regularization the weights diverge and the probabilities become meaningless, even though the accuracy looks perfect.
- **Reading the output as a calibrated probability.** Logistic regression is often reasonably calibrated because it minimizes log-loss, but regularization pulls probabilities towards 0.5, and class re-weighting shifts them. Check with a reliability diagram.
- **Thresholding at 0.5 by default.** The right threshold depends on the cost of each kind of mistake and on class balance. Pick it on validation data.
- **Accuracy on imbalanced data.** With 99% negatives, predicting "negative" always scores 99%. Use precision, recall or ROC-AUC.
- **scikit-learn's strength parameter.** It used to be `C`, the *inverse* strength; recent versions use `alpha = 1/C` on the summed loss. In both, the penalty on the mean loss is $\lambda = \alpha / n$, so the same value means a weaker penalty on a larger dataset.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>Why is logistic regression a linear classifier even though it uses a sigmoid?</summary>

Because the decision depends only on the linear score. The model predicts class 1 when $\sigma(\mathbf{w}^\top\mathbf{x}) \geq 0.5$, and since the sigmoid is monotonic and equals 0.5 exactly at zero, that is the same as $\mathbf{w}^\top\mathbf{x} \geq 0$. The boundary is therefore the hyperplane $\mathbf{w}^\top\mathbf{x} = 0$. The sigmoid changes the confidence on each side, not the shape of the boundary. Any threshold other than 0.5 also gives a hyperplane, just shifted. To get a curved boundary you have to change the features (add squares or products) or use a nonlinear model.

</details>

<details markdown="1">
<summary>Why does L1 give sparse weights and L2 doesn't?</summary>

Compare how hard each penalty pulls a weight towards zero. L2 adds $\lambda w_j$ to the gradient, a pull that shrinks with the weight, so small weights get only a tiny push and settle at small but non-zero values. L1 adds $\lambda$ times the sign of $w_j$, the same pull whatever the size of the weight. If the data's gradient on a weight is weaker than $\lambda$, nothing balances that constant pull and the weight is driven to exactly zero (solvers implement this as soft-thresholding). Geometrically, the L1 ball is a diamond with corners on the axes, and the loss contours usually first touch it at a corner, where some coordinates are zero; the L2 ball is round and has no corners. On the breast cancer data, at the same strength, L1 kept 4 of 30 features and L2 kept all 30.

</details>

<details markdown="1">
<summary>Derive the gradient of the logistic regression loss.</summary>

For one sample, the loss is $-[y \log p + (1 - y)\log(1 - p)]$ with $p = \sigma(z)$ and $z = \mathbf{w}^\top\mathbf{x}$. The sigmoid's derivative is $p(1 - p)$. So the derivative with respect to $z$ is $-y(1 - p) + (1 - y)p$, which simplifies to $p - y$. Multiplying by $\partial z / \partial \mathbf{w} = \mathbf{x}$ and averaging over samples:

$$\nabla_{\mathbf{w}} L = \frac{1}{n}\mathbf{X}^\top(\mathbf{p} - \mathbf{y})$$

It is the linear regression gradient with probabilities in place of predictions. With L2, add $\lambda\mathbf{w}$, leaving out the bias.

</details>

<details markdown="1">
<summary>Why not train logistic regression with mean squared error?</summary>

Two reasons. First, squared error on top of a sigmoid is not convex in the weights, so gradient descent can get stuck, while cross-entropy is convex. Second, the gradient vanishes exactly when the model is most wrong. With MSE the gradient for one sample is $(p - y) p(1 - p) \mathbf{x}$; if the model is confidently wrong, say $p \approx 0$ when $y = 1$, the factor $p(1 - p)$ is nearly zero and the model barely learns. Cross-entropy's gradient is $(p - y)\mathbf{x}$, which is largest when the mistake is largest. And cross-entropy is the maximum-likelihood loss for Bernoulli labels, so it is the principled choice.

</details>

<details markdown="1">
<summary>What happens when you train logistic regression on linearly separable data?</summary>

The maximum-likelihood weights don't exist. Once a hyperplane separates the classes, multiplying the weights by any factor above 1 keeps the same boundary but pushes every probability closer to its label, which lowers the loss. So gradient descent keeps increasing the weight norm forever, and the predicted probabilities head to exactly 0 and 1. The direction of the weights converges to the maximum-margin separator, the same one a hard-margin SVM finds. Accuracy looks perfect, but the probabilities are useless and the model is fragile. L2 regularization fixes it: the penalty grows with the norm, so the loss has a finite, unique minimum.

</details>

<details markdown="1">
<summary>How do you interpret a logistic regression coefficient?</summary>

The model is linear in the log-odds, $\log(p/(1 - p)) = \mathbf{w}^\top\mathbf{x}$. So $w_j$ is the change in log-odds for one more unit of feature $j$, with the others held fixed, and $e^{w_j}$ is the odds ratio: $w_j = 0.7$ means one more unit roughly doubles the odds. It is not a constant change in probability, because the sigmoid is steepest at 0.5 and flat near 0 and 1. The usual caveats from linear regression still apply: the size depends on the feature's units, correlated features share credit unpredictably, and it describes association, not cause.

</details>

<details markdown="1">
<summary>How does logistic regression extend to more than two classes?</summary>

Give each class $k$ its own weight vector and score, and turn the scores into probabilities with the softmax, $p_k = e^{z_k} / \sum_c e^{z_c}$. Train with categorical cross-entropy, the negative log-probability of the correct class. The gradient keeps the same form, $\frac{1}{n}\mathbf{X}^\top(\mathbf{P} - \mathbf{Y})$, with one column per class and one-hot labels. With two classes the softmax reduces to the sigmoid of the score difference. The alternative is one-vs-rest, training one binary classifier per class, but its scores aren't a proper distribution. Softmax regression is exactly the final layer of a neural network classifier.

</details>

## References

- [Stanford CS229 lecture notes](https://cs229.stanford.edu/), part 2: logistic regression, Newton's method and generalized linear models
- *An Introduction to Statistical Learning*, chapter 4 (classification) and section 6.2 (ridge and lasso)
- *Pattern Recognition and Machine Learning* (Bishop), section 4.3: probabilistic discriminative models
- Soudry et al., [*The Implicit Bias of Gradient Descent on Separable Data*](https://arxiv.org/abs/1710.10345) (2018): why the weight direction converges to the maximum-margin separator
