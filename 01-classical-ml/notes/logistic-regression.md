# Logistic regression and regularization

**Phase:** 1 · **Code:** [`logistic_regression.py`](../code/logistic_regression.py) · **Related:** [linear regression](linear-regression.md), [probability](../../00-math/notes/probability.md), [optimization](../../00-math/notes/optimization.md)

> [!NOTE]
> Logistic regression turns a linear score into a probability with the sigmoid, and fits the weights by minimizing cross-entropy. This note covers the model and its log-odds, the loss and its gradient, convexity, separable data, L1 and L2 regularization, more than two classes, and how to use the predicted probabilities.

## Introduction

- **Model:** a weighted sum of the features gives a score, and the sigmoid squashes the score into a probability between 0 and 1.
- **Decision:** the model predicts the positive class when the probability is at least 0.5, which happens exactly when the score is positive. The boundary between the classes is therefore a straight line, or a flat hyperplane.
- **Training:** the weights are chosen to make the observed labels as probable as possible, which gives the cross-entropy loss. Unlike linear regression, there is no closed-form solution, so the model is trained by gradient descent.
- **Regularization:** a penalty on the weights keeps them finite, and the L1 penalty also switches off unhelpful features.

## Core

### 1. Model and log-odds

Let $\mathbf{x} _i$ be the $i$-th row of $\mathbf{X} _b$, the feature matrix with a leading column of ones, so that $w_0$ is the bias. The model is

$$
p_i = p(y_i = 1 \mid \mathbf{x} _i) = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}, \qquad z_i = \mathbf{w}^\top \mathbf{x} _i
$$

- **The score is the log-odds of the positive class.**

    The odds of an event are its probability divided by the probability that it does not happen, $p / (1 - p)$: a probability of 0.8 gives odds of 4, meaning the event is four times as likely to happen as not. Inverting the sigmoid gives $p_i / (1 - p_i) = e^{z_i}$, so the score is the logarithm of the odds: $\log \frac{p_i}{1 - p_i} = \mathbf{w}^\top \mathbf{x} _i$. Each weight is therefore the change in log-odds when its feature increases by one unit and the other features stay fixed. The same change multiplies the odds by $e^{w_j}$, which is called the odds ratio: $w_j = 0.7$ roughly doubles the odds, since $e^{0.7} \approx 2$.

- **A weight does not give a constant change in probability.**

    The sigmoid is steepest at a probability of 0.5 and flat near 0 and 1, so the same change in log-odds moves the probability a lot near 0.5 and very little near the extremes.

- **Logistic regression is a linear classifier, even though the sigmoid is not linear.**

    The sigmoid is increasing and equals 0.5 exactly at zero, so predicting class 1 when $p_i \geq 0.5$ is the same as predicting it when $\mathbf{w}^\top \mathbf{x} _i \geq 0$. The boundary is the hyperplane $\mathbf{w}^\top \mathbf{x} = 0$. A threshold $t$ other than 0.5 gives the boundary $\mathbf{w}^\top \mathbf{x} = \log \frac{t}{1 - t}$, which is parallel to it. A curved boundary needs new features, such as squares or products, or a nonlinear model.

**In ML:** a linear probe is logistic regression trained on the frozen features of a pretrained network. Its accuracy measures how much the representation already knows about a task (Phase 2).

### 2. Loss and gradient

Each label is a Bernoulli outcome with probability $p_i$, so the negative log-likelihood is the binary cross-entropy (see [probability](../../00-math/notes/probability.md)):

$$
L(\mathbf{w}) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \Big], \qquad \nabla L = \frac{1}{n} \mathbf{X} _b^\top (\mathbf{p} - \mathbf{y})
$$

- **The gradient is the linear regression gradient with probabilities in place of predictions.**

    For one sample, the derivative of the loss with respect to the score is simply $p_i - y_i$, the prediction error. Multiplying by $\mathbf{x} _i$ and averaging gives the same "features transposed, times the errors" form as in linear regression, without the factor 2, because cross-entropy has no square.

<details markdown="1">
<summary>Derivation of the gradient</summary>

1. The sigmoid has the derivative $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, so $\partial p_i / \partial z_i = p_i (1 - p_i)$.
2. The derivative of the loss of one sample with respect to $p_i$ is $-\frac{y_i}{p_i} + \frac{1 - y_i}{1 - p_i}$.
3. By the chain rule, the derivative with respect to the score is $\big( -\frac{y_i}{p_i} + \frac{1 - y_i}{1 - p_i} \big) p_i (1 - p_i) = -y_i (1 - p_i) + (1 - y_i) p_i = p_i - y_i$.
4. Since $\partial z_i / \partial \mathbf{w} = \mathbf{x} _i$, the gradient for one sample is $(p_i - y_i) \mathbf{x} _i$, and averaging over the samples gives $\frac{1}{n} \mathbf{X} _b^\top (\mathbf{p} - \mathbf{y})$.

</details>

- **Cross-entropy is the right loss, and mean squared error is not.**

    With the squared error $\frac{1}{2}(p_i - y_i)^2$, the gradient for one sample is $(p_i - y_i) p_i (1 - p_i) \mathbf{x} _i$. When the model is confidently wrong, for example $p_i \approx 0$ for $y_i = 1$, the factor $p_i (1 - p_i)$ is nearly zero, so the model barely learns from its worst mistakes. Mean squared error through a sigmoid is also not convex, while cross-entropy is.

- **Compute the loss from the score, not from the probability.**

    For a large score, the sigmoid rounds to exactly 0 or 1, and $\log 0$ makes the loss infinite. The loss can be written directly in terms of the score as $\log(1 + e^{z_i}) - y_i z_i$, which `np.logaddexp` or PyTorch's `BCEWithLogitsLoss` computes without overflow.

<details markdown="1">
<summary>Derivation of the loss in terms of the score</summary>

1. With $p = \sigma(z)$, the two logarithms are $\log p = -\log(1 + e^{-z})$ and $\log(1 - p) = -z - \log(1 + e^{-z})$.
2. Substituting into $-[y \log p + (1 - y) \log(1 - p)]$ gives $\log(1 + e^{-z}) + (1 - y) z$.
3. Since $\log(1 + e^{-z}) + z = \log(1 + e^{z})$, the loss is $\log(1 + e^{z}) - y z$, which never computes $p$. For example, with $z = 40$ and $y = 0$, the usual form gives $\log 0$ because $\sigma(40)$ rounds to 1, while this form gives the correct loss of 40.

</details>

**In ML:** binary heads in robotics, such as grasp-success, contact or "task done" predictors, are a sigmoid on a learned score trained with binary cross-entropy (Phases 6 and 7). Reward models are trained the same way: the Bradley–Terry model of preferences is logistic regression on the difference between two rewards, and the DPO loss is a logistic loss (Phase 4).

### 3. Convexity and the lack of a closed form

The Hessian of the loss is

$$
\nabla^2 L = \frac{1}{n} \mathbf{X} _b^\top \mathbf{S} \mathbf{X} _b, \qquad \mathbf{S} = \text{diag}\big( p_i (1 - p_i) \big)
$$

<details markdown="1">
<summary>Derivation of the Hessian</summary>

1. The gradient is $\frac{1}{n} \sum_i (p_i - y_i) \mathbf{x} _i$, and only $p_i$ depends on $\mathbf{w}$, with $\partial p_i / \partial \mathbf{w} = p_i (1 - p_i) \mathbf{x} _i$.
2. Differentiating one term therefore gives the outer product $p_i (1 - p_i) \mathbf{x} _i \mathbf{x} _i^\top$, and summing over the samples gives $\frac{1}{n} \mathbf{X} _b^\top \mathbf{S} \mathbf{X} _b$.
3. For any direction $\mathbf{v}$, $\mathbf{v}^\top \nabla^2 L \mathbf{v} = \frac{1}{n} \sum_i p_i (1 - p_i) (\mathbf{x} _i^\top \mathbf{v})^2 \geq 0$, so the Hessian is positive semi-definite.
4. Compared with the linear regression Hessian $\frac{2}{n} \mathbf{X} _b^\top \mathbf{X} _b$, each sample is weighted by $p_i (1 - p_i)$, so confidently classified samples add almost no curvature.

</details>

- **The loss is convex, so gradient descent finds the global minimum.**

    Every $p_i (1 - p_i)$ is positive, so the Hessian is positive semi-definite.

- **There is no closed-form solution.**

    Setting the gradient to zero gives equations that are nonlinear in $\mathbf{w}$, because $\mathbf{p}$ depends on $\mathbf{w}$ through the sigmoid. The classic solver is Newton's method with the Hessian above, known as iteratively reweighted least squares; gradient descent and its variants are used for large problems.

### 4. Separable data

- **If a hyperplane separates the two classes perfectly, the maximum-likelihood weights do not exist.**

    Multiplying the weights by any factor greater than 1 keeps the same boundary but pushes every probability closer to its label, which lowers the loss. The loss approaches zero, but no finite set of weights reaches it, so gradient descent keeps increasing the weights.

- **The direction of the weights still converges, to the maximum-margin separator.**

    The boundary settles on the same hyperplane that a hard-margin SVM finds, but the predicted probabilities head to exactly 0 and 1. The accuracy looks perfect while the probabilities become meaningless.

<details markdown="1">
<summary>Derivation with the margin</summary>

1. With the sign $s_i = 2y_i - 1$ and the margin $m_i = s_i \mathbf{w}^\top \mathbf{x} _i$, the loss of one sample is $\log(1 + e^{-m_i})$ for both labels, so $L(\mathbf{w}) = \frac{1}{n} \sum_i \log(1 + e^{-m_i})$. A hyperplane separates the data when every $m_i > 0$.
2. Scaling separating weights by $c$ gives $L(c\mathbf{w}) = \frac{1}{n} \sum_i \log(1 + e^{-c m_i})$, which strictly decreases in $c$ and tends to 0 as $c \to \infty$. Every finite $\mathbf{w}$ has $L(\mathbf{w}) > 0$, so no finite weights minimize the loss.
3. For a fixed separating direction $\mathbf{u}$, $\mathbf{u}^\top \nabla L(\mathbf{w}) = \frac{1}{n} \sum_i (p_i - y_i) \mathbf{u}^\top \mathbf{x} _i < 0$ for every finite $\mathbf{w}$, because each $p_i - y_i$ has the opposite sign to $\mathbf{u}^\top \mathbf{x} _i$. The gradient is therefore never zero, and every step moves the weights further along $\mathbf{u}$.
4. For a large norm $c = \lVert \mathbf{w} \rVert$ with direction $\mathbf{u}$, $L \approx \frac{1}{n} \sum_i e^{-c m_i(\mathbf{u})}$, which the smallest margin dominates. The norm then grows like $\log t$ in the number of steps $t$, and minimizing the loss over $\mathbf{u}$ means maximizing $\min_i s_i \mathbf{u}^\top \mathbf{x} _i$, the hard-margin SVM objective.

</details>

**Example:** on the breast cancer data, which is almost separable, the weight norm without regularization is 6.13 after 2,000 steps and 16.5 after 20,000 steps, while the test accuracy no longer changes (see [Code](#code)).

### 5. Regularization

Regularization adds a penalty on the weights, but not on the bias, because shifting every score by the same constant says nothing about how complex the model is:

$$
L_{\text{L2}} = L + \frac{\lambda}{2} \sum_{j=1}^{d} w_j^2, \qquad L_{\text{L1}} = L + \lambda \sum_{j=1}^{d} \lvert w_j \rvert
$$

- **L2 regularization keeps the weights finite and makes the minimum unique.**

    The penalty grows with the weights, so the loss has a finite minimum even on separable data, and it makes the loss strictly convex. It adds $\lambda w_j$ to the gradient of each weight. It is MAP estimation with a Gaussian prior on the weights, and it is the same weight decay used to train deep networks (see [optimization](../../00-math/notes/optimization.md)).

- **L1 regularization sets some weights to exactly zero.**

    L2 pulls a weight towards zero with the force $\lambda w_j$, which fades as the weight shrinks, so small weights settle at small but non-zero values. L1 pulls with the constant force $\lambda$ times the sign of $w_j$, whatever the weight's size. If the gradient of the loss on a weight is weaker than $\lambda$, nothing balances that pull, and the weight lands exactly at zero. Geometrically, the L1 constraint region is a diamond with corners on the axes, and the loss contours usually touch it first at a corner. L1 corresponds to a Laplace prior.

- **Standardize the features before regularizing.**

    The penalty treats every weight the same, but a weight's size depends on its feature's units. Without standardization, the penalty falls mostly on features whose values are small numbers, because they need large weights, and barely touches features whose values are large numbers.

**Example:** on the breast cancer data, at the same strength, L1 keeps 4 of the 30 weights non-zero with a test accuracy of 95.1%, while L2 keeps all 30, the smallest with $\lvert w \rvert = 0.007$, with a test accuracy of 95.8%.

**In ML:** L1-regularized logistic regression is a quick way to find which of many signals matter.

### 6. More than two classes

With $K$ classes, each class $k$ gets its own weight vector and score $z_{ik}$, and the softmax turns the scores into probabilities:

$$
p_{ik} = \frac{e^{z_{ik}}}{\sum_c e^{z_{ic}}}, \qquad \nabla L = \frac{1}{n} \mathbf{X} _b^\top (\mathbf{P} - \mathbf{Y})
$$

The loss is the categorical cross-entropy, the negative log-probability of the correct class. $\mathbf{P}$ holds the predicted probabilities with one column per class, and $\mathbf{Y}$ holds the one-hot labels.

<details markdown="1">
<summary>Derivation of the gradient</summary>

1. For one sample, $\log p_k = z_k - \log \sum_c e^{z_c}$, and since the one-hot labels sum to one, the loss is $\ell = -\sum_k y_k z_k + \log \sum_c e^{z_c}$.
2. Differentiating with respect to one score gives $\partial \ell / \partial z_j = -y_j + e^{z_j} / \sum_c e^{z_c} = p_j - y_j$.
3. The score $z_j$ depends only on $\mathbf{w} _j$, with $\partial z_j / \partial \mathbf{w} _j = \mathbf{x}$, so $\partial \ell / \partial \mathbf{w} _j = (p_j - y_j) \mathbf{x}$.
4. With the weight vectors as the columns of $\mathbf{W}$, one sample gives $\mathbf{x} (\mathbf{p} - \mathbf{y})^\top$, and averaging over the samples gives $\frac{1}{n} \mathbf{X} _b^\top (\mathbf{P} - \mathbf{Y})$.

</details>

- **With two classes, the softmax reduces to the sigmoid of the difference between the two scores.**

    Dividing the numerator and denominator by $e^{z_{i1}}$ gives $p_{i1} = 1 / (1 + e^{-(z_{i1} - z_{i0})})$.

- **Softmax regression is preferred to one-vs-rest.**

    One-vs-rest trains one binary classifier per class, but its scores do not form a proper probability distribution over the classes.

**In ML:** the last layer of every neural network classifier is softmax regression on learned features. The network learns features that make the classes linearly separable for this layer.

### 7. Using the predicted probabilities

- **Choose the decision threshold for the task, not 0.5 by default.**

    The right threshold depends on the cost of each kind of mistake and on the class balance, and it should be chosen on validation data.

- **Accuracy is misleading on imbalanced data.**

    With 99% negative samples, always predicting "negative" scores 99% accuracy. Precision, recall or ROC-AUC give a better picture.

- **The probabilities are often reasonably calibrated, but this needs to be checked.**

    Minimizing cross-entropy tends to produce calibrated probabilities, but regularization pulls them towards 0.5, and re-weighting the classes shifts them. A reliability diagram, which compares predicted probabilities with observed frequencies, shows whether they can be trusted.

## Code

[`logistic_regression.py`](../code/logistic_regression.py) implements the model with L2 regularization and gradient descent in PyTorch, with the gradient written by hand, and contains its own tests.

```bash
uv run python 01-classical-ml/code/logistic_regression.py   # add --save to rewrite the figure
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

The tests check that the sigmoid stays finite at ±1000 and matches `torch.sigmoid`, the loss against PyTorch's `binary_cross_entropy_with_logits`, the hand-written gradient against autograd, the fitted weights against scikit-learn with the same penalty (they agree to within $10^{-5}$), and that L2 keeps the weights bounded on separable data.

**Results** on scikit-learn's breast cancer dataset (569 tumours, 30 standardized features, 426 for training and 143 for testing), after 2,000 steps of gradient descent:

| L2 strength $\lambda$ | Train accuracy | Test accuracy | Weight norm |
| --- | --- | --- | --- |
| 0 | 99.1% | 95.8% | 6.13, and still growing |
| 0.01 | 99.1% | 95.1% | 2.32 |
| 0.1 | 97.2% | 95.8% | 1.11 |

Predicting the majority class alone would score 62.9%. One test sample is 0.7 percentage points, so the three test accuracies differ by a single tumour. The real difference is in the weights: without L2 they keep growing, so the predicted probabilities keep drifting towards 0 and 1 even though the accuracy no longer changes.

![Decision boundary with probability contours, and weight norm on separable data with and without L2](../assets/logistic-regression.png)

On the left, the boundary is a straight line, and the probability changes from 0 to 1 across it. On the right, on data that a line separates perfectly, the weights keep growing without a penalty and settle with one.

The L1 and L2 comparison in section 5 uses scikit-learn at the same strength. scikit-learn applies `alpha` to the summed loss, so the penalty on the mean loss is $\lambda = \alpha / n$; older versions used `C` $= 1/\alpha$ instead.

```python
from sklearn.linear_model import LogisticRegression

l1 = LogisticRegression(l1_ratio=1.0, solver="saga", alpha=20, max_iter=20000).fit(X_tr, y_tr)
l2 = LogisticRegression(l1_ratio=0.0, alpha=20, max_iter=20000).fit(X_tr, y_tr)
```

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>Why is logistic regression a linear classifier even though it uses a sigmoid?</summary>

**The decision depends only on the sign of the linear score, so the boundary is a hyperplane.**

- The model predicts class 1 when $\sigma(\mathbf{w}^\top \mathbf{x}) \geq 0.5$. The sigmoid is increasing and equals 0.5 exactly at zero, so this is the same as $\mathbf{w}^\top \mathbf{x} \geq 0$.
- The sigmoid does not move or bend the boundary; it only sets how the probability changes with the distance from it. A threshold $t$ other than 0.5 gives the boundary $\mathbf{w}^\top \mathbf{x} = \log \frac{t}{1 - t}$, which is parallel to $\mathbf{w}^\top \mathbf{x} = 0$.
- A curved boundary needs new features, such as squares or products, or a nonlinear model.

</details>

<details markdown="1">
<summary>How do you interpret a logistic regression coefficient?</summary>

**A coefficient is the change in log-odds per unit of its feature, and its exponential is an odds ratio.**

- The model is linear in the log-odds, $\log(p / (1 - p)) = \mathbf{w}^\top \mathbf{x}$, so $w_j$ is the change in log-odds for one more unit of feature $j$ with the others fixed.
- $e^{w_j}$ is the factor by which the odds change: $w_j = 0.7$ roughly doubles the odds.
- It is not a constant change in probability, because the sigmoid is steep near 0.5 and flat near 0 and 1. As in linear regression, the size depends on the feature's units, correlated features share credit, and the coefficient describes association, not cause.

</details>

<details markdown="1">
<summary>Derive the gradient of the logistic regression loss.</summary>

**The derivative with respect to the score is $p - y$, so the gradient is the features transposed, times the errors.**

- For one sample, the loss is $-[y \log p + (1 - y) \log (1 - p)]$ with $p = \sigma(z)$ and $z = \mathbf{w}^\top \mathbf{x}$, and the sigmoid's derivative is $p(1 - p)$.
- By the chain rule, the derivative with respect to $z$ is $-y(1 - p) + (1 - y)p = p - y$.
- Multiplying by $\partial z / \partial \mathbf{w} = \mathbf{x}$ and averaging over the samples gives $\frac{1}{n} \mathbf{X} _b^\top (\mathbf{p} - \mathbf{y})$. With L2 regularization, add $\lambda \mathbf{w}$, leaving out the bias.

</details>

<details markdown="1">
<summary>Why not train logistic regression with mean squared error?</summary>

**Mean squared error through a sigmoid is not convex, and its gradient vanishes when the model is most wrong.**

- With the squared error $\frac{1}{2}(p - y)^2$, the gradient for one sample is $(p - y) p (1 - p) \mathbf{x}$. When the model is confidently wrong, for example $p \approx 0$ for $y = 1$, the factor $p(1 - p)$ is nearly zero, so it barely learns.
- Cross-entropy's gradient is $(p - y) \mathbf{x}$, which is largest when the mistake is largest, and the cross-entropy loss is convex.
- Cross-entropy is also the maximum-likelihood loss for Bernoulli labels.

</details>

<details markdown="1">
<summary>What happens when you train logistic regression on linearly separable data?</summary>

**The maximum-likelihood weights do not exist, so the weights grow without bound unless they are regularized.**

- Once a hyperplane separates the classes, scaling the weights up keeps the boundary and pushes every probability towards its label, which always lowers the loss.
- Gradient descent therefore increases the weight norm forever, and the probabilities head to exactly 0 and 1. The direction of the weights converges to the maximum-margin separator that a hard-margin SVM finds.
- L2 regularization fixes this: the penalty grows with the weights, so the loss has a finite, unique minimum.

</details>

<details markdown="1">
<summary>Why does L1 give sparse weights and L2 does not?</summary>

**L1 pulls every weight towards zero with a constant force, while the L2 pull fades as the weight shrinks.**

- L2 adds $\lambda w_j$ to the gradient, so small weights get only a tiny push and settle at small but non-zero values.
- L1 adds $\lambda$ times the sign of $w_j$, whatever the weight's size. If the data's gradient on a weight is weaker than $\lambda$, nothing balances the pull, and the weight is driven to exactly zero. Solvers implement this as soft-thresholding.
- Geometrically, the L1 constraint region is a diamond with corners on the axes, where the loss contours usually touch it first, while the L2 region is round. On the breast cancer data, at the same strength, L1 kept 4 of 30 features and L2 kept all 30.

</details>

<details markdown="1">
<summary>How does logistic regression extend to more than two classes?</summary>

**Give each class its own score, turn the scores into probabilities with the softmax, and train with categorical cross-entropy.**

- The probability of class $k$ is $e^{z_k} / \sum_c e^{z_c}$, and the loss is the negative log-probability of the correct class.
- The gradient keeps the same form, $\frac{1}{n} \mathbf{X} _b^\top (\mathbf{P} - \mathbf{Y})$, with one column per class and one-hot labels.
- With two classes, the softmax reduces to the sigmoid of the score difference. One-vs-rest is an alternative, but its scores are not a proper distribution. Softmax regression is exactly the final layer of a neural network classifier.

</details>

## References

- [Stanford CS229 lecture notes](https://cs229.stanford.edu/), part 2: logistic regression, Newton's method and generalized linear models.
- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), chapter 4 on classification and section 6.2 on ridge and lasso.
- *Pattern Recognition and Machine Learning* (Bishop), section 4.3: probabilistic discriminative models.
- [Soudry and others, *The Implicit Bias of Gradient Descent on Separable Data*](https://arxiv.org/abs/1710.10345) (2018): why the direction of the weights converges to the maximum-margin separator.
