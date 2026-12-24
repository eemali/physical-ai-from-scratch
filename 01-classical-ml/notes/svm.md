# Support vector machines

**Phase:** 1 · **Code:** [`svm.py`](../code/svm.py) · **Related:** [logistic regression](logistic-regression.md), [evaluation](evaluation.md), [optimization](../../00-math/notes/optimization.md)

> [!NOTE]
> A support vector machine (SVM) is a linear classifier that places its boundary as far as possible from both classes. This note covers the hard and soft margins, the hinge loss, the dual problem and support vectors, the kernel trick, and how an SVM compares with logistic regression.

## Introduction

- **Idea:** among all hyperplanes that separate the classes, choose the one with the largest distance to the nearest samples on either side.
- **Support vectors:** the solution depends only on the samples on or inside the margin; all other samples can move without changing it.
- **Kernels:** the method uses the data only through dot products, so replacing them with a kernel gives non-linear boundaries without computing new features.
- **Today:** SVMs remain strong on small datasets with fixed features. On large datasets and raw signals, neural networks have replaced them, but the hinge loss, the margin and the kernel idea still appear across machine learning.

## Core

The training data are $n$ pairs $(\mathbf{x} _1, y_1), \dots, (\mathbf{x} _n, y_n)$. Each $\mathbf{x} _i$ is a $p$-dimensional real vector, and each label $y_i$ is $+1$ or $-1$, marking the class of the sample. The goal is the maximum-margin hyperplane: the hyperplane that separates the samples with $y_i = +1$ from those with $y_i = -1$ and is as far as possible from the closest sample of either class.

A linear classifier predicts the sign of the score $f(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$. The product $y_i f(\mathbf{x} _i)$ is called the margin of a sample: it is positive when the sample is classified correctly, negative when it is not, and larger the further the sample lies on its side.

### 1. Hard margin

The decision boundary is the hyperplane where the score is zero, $\mathbf{w}^\top \mathbf{x} + b = 0$. The vector $\mathbf{w}$ is perpendicular to it, and $b$ shifts it away from the origin.

If the classes can be separated, two parallel hyperplanes, $\mathbf{w}^\top \mathbf{x} + b = +1$ and $\mathbf{w}^\top \mathbf{x} + b = -1$, can be placed so that no sample lies between them. The region between them is the margin, and the maximum-margin hyperplane lies halfway between them. Scaling $\mathbf{w}$ and $b$ together does not move a hyperplane, so they can always be scaled until the closest samples lie exactly on these two lines.

Moving a distance $d$ along the unit normal $\mathbf{w} / \lVert \mathbf{w} \rVert$ raises $f$ by $d \lVert \mathbf{w} \rVert$, so going from the line $-1$ to the line $+1$ needs $d = 2 / \lVert \mathbf{w} \rVert$. This is the margin width. Every sample must lie on the correct side of the margin, $\mathbf{w}^\top \mathbf{x} _i + b \geq 1$ when $y_i = +1$ and $\mathbf{w}^\top \mathbf{x} _i + b \leq -1$ when $y_i = -1$, which combine into $y_i (\mathbf{w}^\top \mathbf{x} _i + b) \geq 1$. Maximizing the width $2 / \lVert \mathbf{w} \rVert$ is the same as minimizing $\frac{1}{2} \lVert \mathbf{w} \rVert^2$, the L2 penalty of [logistic regression](logistic-regression.md), which gives the hard-margin SVM:

$$
\min_{\mathbf{w}, b} \frac{1}{2} \lVert \mathbf{w} \rVert^2 \quad \text{subject to} \quad y_i (\mathbf{w}^\top \mathbf{x} _i + b) \geq 1 \text{ for every } i
$$

<details markdown="1">
<summary>Derivation: scaling the hyperplane and the margin width</summary>

1. Multiplying $\mathbf{w}$ and $b$ by any $c > 0$ keeps the hyperplane, because $(c\mathbf{w})^\top \mathbf{x} + cb = 0$ exactly when $\mathbf{w}^\top \mathbf{x} + b = 0$. Only the size of every score changes, by the factor $c$.
2. For a separating hyperplane, the smallest margin $m = \min_i y_i f(\mathbf{x} _i)$ is positive. Dividing $\mathbf{w}$ and $b$ by $m$ makes it exactly 1, so the closest samples lie on $f(\mathbf{x}) = \pm 1$ and all others have $y_i f(\mathbf{x} _i) > 1$. Without this choice, $\lVert \mathbf{w} \rVert$ could be made as small as desired without changing the hyperplane, and minimizing it would mean nothing.
3. Moving from $\mathbf{x}$ a distance $d$ along the unit normal $\mathbf{u} = \mathbf{w} / \lVert \mathbf{w} \rVert$ changes the score by $d \lVert \mathbf{w} \rVert$:

    $$f(\mathbf{x} + d\mathbf{u}) = \mathbf{w}^\top \mathbf{x} + b + d \mathbf{w}^\top \mathbf{w} / \lVert \mathbf{w} \rVert = f(\mathbf{x}) + d \lVert \mathbf{w} \rVert$$

4. Moving along the normal is the shortest path between parallel lines, so distances follow from how much the score must change. Two parallel lines $f(\mathbf{x}) = c_1$ and $f(\mathbf{x}) = c_2$ are therefore $\lvert c_2 - c_1 \rvert / \lVert \mathbf{w} \rVert$ apart, and a point $\mathbf{x}$ lies $\lvert f(\mathbf{x}) \rvert / \lVert \mathbf{w} \rVert$ from the hyperplane $f = 0$. For the margin lines $c_1 = -1$ and $c_2 = +1$, the width is $2 / \lVert \mathbf{w} \rVert$, and each margin line lies $1 / \lVert \mathbf{w} \rVert$ from the hyperplane.

**Example:** the line $2x_1 + x_2 = 4$ can be written with $\mathbf{w} = [4 \enspace 2]^\top$ and $b = -8$. If the closest sample is $[2.5 \enspace 1]^\top$, its score is 4, so dividing by 4 gives the canonical form $\mathbf{w} = [1 \enspace 0.5]^\top$, $b = -2$, with $\lVert \mathbf{w} \rVert = 1.118$. The point $[1 \enspace 0]^\top$ lies on the line $-1$, and moving $2 / 1.118 = 1.789$ along $\mathbf{u} = [0.894 \enspace 0.447]^\top$ reaches $[2.6 \enspace 0.8]^\top$, whose score is $+1$. The margin width is therefore 1.789.

</details>

![Maximum-margin hyperplane with the two margin hyperplanes, the normal vector w, the margin width 2 over the norm of w, and the support vectors](../assets/svm-max-margin.png)

- **A large margin makes the classifier robust.**

    Small changes in a sample, such as noise in a sensor reading, do not move it across a boundary that is far from every training sample. Generalization bounds for SVMs depend on the margin rather than on the number of features, which is why SVMs work well with many features and few samples.

- **Only the support vectors define the solution.**

    The support vectors are the samples that lie exactly on the margin. Removing or moving any other sample, as long as it stays outside the margin, does not change the hyperplane.

- **Logistic regression on separable data converges to the same direction.**

    Without regularization, gradient descent on the logistic loss grows the weights forever, but their direction approaches the maximum-margin hyperplane (see section 4 of the [logistic regression](logistic-regression.md) note).

### 2. Soft margin and hinge loss

Real data is rarely separable, so some samples must be allowed to violate the margin. The hinge loss measures how much each sample violates it:

$$
\ell(\mathbf{x} _i, y_i) = \max\big(0, 1 - y_i f(\mathbf{x} _i)\big)
$$

The hinge loss is zero when a sample is classified correctly with a margin of at least 1, that is, when $y_i f(\mathbf{x} _i) \geq 1$. Otherwise it equals $1 - y_i f(\mathbf{x} _i)$, which grows the further the sample lies on the wrong side: a sample just inside the margin has a small loss, a sample on the boundary has a loss of 1, and a misclassified sample has a loss above 1.

The soft-margin SVM minimizes the margin term plus the total hinge loss:

$$
\min_{\mathbf{w}, b} \frac{1}{2} \lVert \mathbf{w} \rVert^2 + C \sum_{i=1}^{n} \max\big(0, 1 - y_i f(\mathbf{x} _i)\big)
$$

The parameter $C$ sets the trade-off between a wide margin, from the first term, and keeping the samples on the correct side of their margin lines, from the second. For a large enough $C$ on separable data, the solution is the hard-margin SVM, while the method still gives a classifier when the data is not separable.

The same problem can be written with a slack variable $\xi_i \geq 0$ for each sample, which equals its hinge loss at the optimum:

$$
\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2} \lVert \mathbf{w} \rVert^2 + C \sum_{i=1}^{n} \xi_i \quad \text{subject to} \quad y_i f(\mathbf{x} _i) \geq 1 - \xi_i, \quad \xi_i \geq 0
$$

A sample with $\xi_i = 0$ is on or beyond its margin line, one with $0 < \xi_i \leq 1$ is inside the margin but on the correct side, and one with $\xi_i > 1$ is misclassified.

The subgradient of the hinge loss comes only from the samples with $y_i f(\mathbf{x} _i) < 1$: $\mathbf{w} - C \sum_i y_i \mathbf{x} _i$ for the weights and $-C \sum_i y_i$ for the bias, summed over those samples.

![Hinge, logistic and 0-1 losses as functions of the margin](../assets/svm-losses.png)

- **The hinge loss is zero once a sample is beyond the margin, while the logistic loss is never zero.**

    A sample with $y f(\mathbf{x}) \geq 1$ costs nothing and has no gradient, so the SVM ignores all samples that are classified with enough margin. The logistic loss keeps decreasing for every sample, so every sample keeps pulling on the weights. Both losses, the logistic one in base 2 as in the figure, are convex upper bounds of the 0-1 loss, which counts errors but cannot be optimized by gradients.

- **$C$ trades the margin width against margin violations.**

    A large $C$ makes violations expensive, so the margin narrows to fit the training data, which can overfit. A small $C$ allows more violations and keeps a wide margin, which can underfit. Dividing the objective by $Cn$ gives the mean hinge loss plus $\frac{\lambda}{2} \lVert \mathbf{w} \rVert^2$ with $\lambda = 1/(Cn)$, so $C$ plays the role of an inverse regularization strength.

- **With a soft margin, the support vectors are all the samples on or inside the margin.**

    They are the samples with $y_i f(\mathbf{x} _i) \leq 1$: those on the margin ($\xi_i = 0$), those inside it ($0 < \xi_i \leq 1$), and those on the wrong side of the boundary ($\xi_i > 1$).

**Example:** on two overlapping Gaussian blobs of 200 samples, the linear SVM with $C = 1$ has a margin width of 1.09, uses 23 support vectors and classifies 96.5% of the training samples correctly.

![Linear SVM on two blobs, with the boundary, the two margin lines and the 23 support vectors circled](../assets/svm-margin.png)

### 3. Dual problem and support vectors

The SVM is usually solved in its dual form, which comes from the Lagrangian of the constrained problem. Each sample gets a multiplier $\alpha_i \geq 0$, which measures how strongly that sample holds the boundary in place:

$$
\max_{\boldsymbol{\alpha}} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j \mathbf{x} _i^\top \mathbf{x} _j \quad \text{subject to} \quad 0 \leq \alpha_i \leq C, \quad \sum_{i=1}^{n} \alpha_i y_i = 0
$$

- **The weights are a weighted sum of the support vectors.**

    The solution is $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x} _i$, which comes from setting the derivative of the Lagrangian with respect to $\mathbf{w}$ to zero (step 4 of the derivation), and $\alpha_i > 0$ only for the support vectors, so the prediction is $f(\mathbf{x}) = \sum _{i \in \text{SV}} \alpha_i y_i \mathbf{x} _i^\top \mathbf{x} + b$. The bias follows from any sample on the margin, with $0 < \alpha_i < C$: there $y_i f(\mathbf{x} _i) = 1$, so $b = y_i - \mathbf{w}^\top \mathbf{x} _i$.

- **The value of $\alpha_i$ tells where a sample lies.**

    A sample with $\alpha_i = 0$ lies beyond its margin line and has no effect on the solution. A sample with $0 < \alpha_i < C$ lies exactly on its margin line. A sample with $\alpha_i = C$ lies inside the margin or on the wrong side, which in section 2 means $\xi_i > 0$. All three cases follow from complementary slackness (steps 6 and 7 of the derivation): a multiplier can be positive only when its constraint is active.

- **The dual uses the data only through dot products.**

    Both the training problem and the prediction contain the samples only as $\mathbf{x} _i^\top \mathbf{x} _j$. The dual therefore needs only the $n \times n$ table of these dot products, called the Gram matrix, and never the features themselves. Replacing each dot product with a kernel $k(\mathbf{x} _i, \mathbf{x} _j)$ is the kernel trick of section 4.

<details markdown="1">
<summary>Derivation of the dual</summary>

1. **Primal.** The hard-margin SVM minimizes $\frac{1}{2} \lVert \mathbf{w} \rVert^2$ subject to $g_i = y_i (\mathbf{w}^\top \mathbf{x} _i + b) - 1 \geq 0$ for every sample.

2. **Lagrangian and dual function.** Each constraint gets a multiplier $\alpha_i \geq 0$, and the dual function is the minimum of the Lagrangian over $\mathbf{w}$ and $b$, without constraints:

    $$L(\mathbf{w}, b, \boldsymbol{\alpha}) = \frac{1}{2} \lVert \mathbf{w} \rVert^2 - \sum_i \alpha_i \big( y_i (\mathbf{w}^\top \mathbf{x} _i + b) - 1 \big), \qquad q(\boldsymbol{\alpha}) = \min _{\mathbf{w}, b} L(\mathbf{w}, b, \boldsymbol{\alpha})$$

3. **Lower bound.** At the primal optimum every $g_i \geq 0$, so the penalty terms can only lower $L$, and $q(\boldsymbol{\alpha}) \leq \frac{1}{2} \lVert \mathbf{w}^\star \rVert^2$ for every $\boldsymbol{\alpha} \geq 0$. The dual problem looks for the highest lower bound, $\max _{\boldsymbol{\alpha} \geq 0} q(\boldsymbol{\alpha})$. The SVM is convex with linear constraints, so this bound is exact: the dual's maximum equals the primal's minimum.

4. **Computing the dual function.** Setting the derivatives of $L$ to zero gives $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x} _i$ from $\mathbf{w}$, and $\sum_i \alpha_i y_i = 0$ from $b$. Without the second condition, $L$ would be linear in $b$ and $q$ would be $-\infty$, so it becomes a constraint of the dual. Substituting $\mathbf{w}$, the term $\frac{1}{2} \lVert \mathbf{w} \rVert^2$ becomes $\frac{1}{2} \sum_i \sum_j \alpha_i \alpha_j y_i y_j \mathbf{x} _i^\top \mathbf{x} _j$, the term $\sum_i \alpha_i y_i \mathbf{w}^\top \mathbf{x} _i$ becomes the full double sum, and the bias term vanishes:

    $$q(\boldsymbol{\alpha}) = \sum_i \alpha_i - \frac{1}{2} \sum_i \sum_j \alpha_i \alpha_j y_i y_j \mathbf{x} _i^\top \mathbf{x} _j$$

5. **Dual problem.** Maximizing $q(\boldsymbol{\alpha})$ subject to $\alpha_i \geq 0$ and $\sum_i \alpha_i y_i = 0$ gives the dual of the main text. Its solution gives back the weights through $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x} _i$.

6. **Which constraints are active.** At the optimum, the lower bound of step 3 can be written as a chain:

    $$q(\boldsymbol{\alpha}^\star) \leq L(\mathbf{w}^\star, b^\star, \boldsymbol{\alpha}^\star) = \frac{1}{2} \lVert \mathbf{w}^\star \rVert^2 - \sum_i \alpha_i^\star g_i \leq \frac{1}{2} \lVert \mathbf{w}^\star \rVert^2$$

    The dual's maximum equals the primal's minimum, so the chain starts and ends with the same value, and both inequalities are equalities. The second one gives $\sum_i \alpha_i^\star g_i = 0$. Each term is a product of two non-negative numbers, so the sum is zero only if every term is zero: $\alpha_i^\star g_i = 0$ for every sample. This is complementary slackness. A sample beyond its margin line has $g_i > 0$, so its $\alpha_i^\star$ must be zero, and it has no effect on $\mathbf{w}$. Only a sample on its margin line, with $g_i = 0$, can have $\alpha_i^\star > 0$.

7. **Soft margin.** The soft-margin problem minimizes $\frac{1}{2} \lVert \mathbf{w} \rVert^2 + C \sum_i \xi_i$ subject to $y_i (\mathbf{w}^\top \mathbf{x} _i + b) \geq 1 - \xi_i$ and $\xi_i \geq 0$. The first constraints get multipliers $\alpha_i \geq 0$, and the slack constraints get multipliers $\mu_i \geq 0$:

    $$L = \frac{1}{2} \lVert \mathbf{w} \rVert^2 + C \sum_i \xi_i - \sum_i \alpha_i \big( y_i (\mathbf{w}^\top \mathbf{x} _i + b) - 1 + \xi_i \big) - \sum_i \mu_i \xi_i$$

    The derivatives with respect to $\mathbf{w}$ and $b$ give the same two results as in step 4. The derivative with respect to $\xi_i$ gives $C - \alpha_i - \mu_i = 0$, so $\alpha_i = C - \mu_i \leq C$. Collecting the terms in $\xi_i$ gives $(C - \alpha_i - \mu_i) \xi_i = 0$, so they cancel, and the dual is the same as in step 5, with the added bound $0 \leq \alpha_i \leq C$. Complementary slackness for the slack constraints gives $\mu_i \xi_i = 0$, so a sample with $\xi_i > 0$, inside the margin or misclassified, has $\mu_i = 0$ and therefore $\alpha_i = C$.

**Example:** for $\min_x x^2$ subject to $x \geq 1$, the Lagrangian $x^2 - \alpha(x - 1)$ is smallest at $x = \alpha / 2$, so $q(\alpha) = \alpha - \frac{\alpha^2}{4}$. Its maximum is at $\alpha = 2$, where $q(2) = 1$ equals the primal minimum at $x = 1$. The constraint is active, so $\alpha > 0$. For the constraint $x \geq -1$, the minimum $x = 0$ already satisfies it, so it would be inactive and get $\alpha = 0$, like a sample beyond the margin.

</details>

### 4. Kernel trick

A kernel is a function $k(\mathbf{x}, \mathbf{z}) = \boldsymbol{\phi}(\mathbf{x})^\top \boldsymbol{\phi}(\mathbf{z})$ that equals a dot product after some feature map $\boldsymbol{\phi}$. Replacing every $\mathbf{x} _i^\top \mathbf{x} _j$ in the dual with $k(\mathbf{x} _i, \mathbf{x} _j)$ trains a linear SVM on the features $\boldsymbol{\phi}(\mathbf{x})$, whose boundary is non-linear in $\mathbf{x}$:

$$
f(\mathbf{x}) = \sum_{i \in \text{SV}} \alpha_i y_i k(\mathbf{x} _i, \mathbf{x}) + b
$$

The two common kernels are the polynomial kernel, $k(\mathbf{x}, \mathbf{z}) = (1 + \mathbf{x}^\top \mathbf{z})^p$, and the RBF (Gaussian) kernel, $k(\mathbf{x}, \mathbf{z}) = \exp(-\gamma \lVert \mathbf{x} - \mathbf{z} \rVert^2)$, whose feature space has infinitely many dimensions.

- **A kernel computes a dot product of features without computing the features.**

    For two-dimensional inputs, $(\mathbf{x}^\top \mathbf{z})^2 = \boldsymbol{\phi}(\mathbf{x})^\top \boldsymbol{\phi}(\mathbf{z})$ with $\boldsymbol{\phi}(\mathbf{x}) = [x_1^2 \enspace \sqrt{2} x_1 x_2 \enspace x_2^2]^\top$. The kernel needs one dot product and one square, while the explicit features grow quickly with the input dimension and the degree, and for the RBF kernel cannot be written out at all.

- **$\gamma$ sets how far each support vector reaches, and a large $\gamma$ overfits.**

    The RBF kernel falls off over a distance of about $1/\sqrt{\gamma}$. With a small $\gamma$, each support vector influences a wide region and the boundary is smooth, close to linear. With a large $\gamma$, each support vector influences only its close neighbors, so the boundary wraps around individual training samples. $C$ and $\gamma$ are tuned together, on a log-scale grid with cross-validation (see section 7 of the [evaluation](evaluation.md) note).

- **Kernel SVMs do not scale to large datasets.**

    Training uses the $n \times n$ kernel matrix, which needs memory proportional to $n^2$ and time between $n^2$ and $n^3$, and each prediction costs one kernel evaluation per support vector. For large datasets, a linear SVM, approximate kernel features or a neural network is used instead.

**Example:** on two interleaved moons with 200 training and 1,000 test samples and $C = 1$, the RBF kernel with $\gamma = 0.1$ gives an almost linear boundary that underfits (86% on both sets). $\gamma = 2$ follows the moons (97% training, 95% test). $\gamma = 100$ wraps around single training samples and overfits (99% training, 93% test).

![RBF kernel SVM decision boundaries on two moons for gamma 0.1, 2 and 100](../assets/svm-rbf.png)

**In ML:** before deep learning, a linear SVM on histogram-of-oriented-gradients (HOG) features was the standard pedestrian detector in driver assistance and robotics. Today, SVMs are still a strong baseline on small datasets with fixed features, such as embeddings from a pretrained network.

### 5. SVM compared with logistic regression

| | SVM | Logistic regression |
| --- | --- | --- |
| Loss | Hinge, zero beyond the margin | Logistic, never zero |
| Output | A score $f(\mathbf{x})$, not a probability | A probability $\sigma(f(\mathbf{x}))$ |
| Solution | Depends only on the support vectors | Depends on every sample |
| Regularization | $C$, an inverse strength | $\lambda$ |
| Several classes | One-vs-rest or one-vs-one | Softmax |
| Non-linear boundaries | Kernels | Feature engineering, or a neural network |

- **SVM scores are not probabilities, but Platt scaling turns them into probabilities.**

    Platt scaling was introduced for SVMs: it fits $\sigma(a f(\mathbf{x}) + b)$ on held-out data (see section 5 of the [evaluation](evaluation.md) note). When calibrated probabilities are needed directly, logistic regression is the simpler choice.

- **Features must be scaled before training an SVM.**

    The margin and the RBF kernel are both measured with Euclidean distances, so a feature with a large range dominates them. Standardizing each feature with the training mean and standard deviation is a required step, not an option.

## Code

[`svm.py`](../code/svm.py) implements a linear soft-margin SVM trained by subgradient descent on the hinge loss, with the subgradient written by hand, and a kernel SVM trained in its kernelized form with autograd, both in PyTorch. It contains its own tests.

```bash
uv run python 01-classical-ml/code/svm.py   # add --save to rewrite the figures
uv run pytest 01-classical-ml
```

The subgradient of the soft-margin objective comes only from the samples inside the margin:

```python
inside = (y * (X @ w + b) < 1).to(X.dtype)  # samples with margin below 1
grad_w = w - C * (inside * y) @ X
grad_b = -C * (inside * y).sum()
```

The kernel SVM uses the representer form $f(\mathbf{x}) = \sum_j \beta_j k(\mathbf{x} _j, \mathbf{x}) + b$ and minimizes $\frac{1}{2} \boldsymbol{\beta}^\top K \boldsymbol{\beta}$ plus $C$ times the hinge loss, where $\boldsymbol{\beta}^\top K \boldsymbol{\beta}$ is $\lVert \mathbf{w} \rVert^2$ in the feature space. This avoids a special solver for the dual.

The tests check the hand-written subgradient against autograd, check that the linear SVM matches scikit-learn's weights and support vectors, check that the kernel SVM agrees with scikit-learn on at least 97% of the test samples, and check that a large $\gamma$ overfits.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>Why does an SVM maximize the margin, and how wide is the margin?</summary>

**A wide margin keeps the boundary far from every training sample, which makes the classifier robust and generalize well; its width is 2 divided by the norm of the weights.**

- The weights and bias are scaled so that the closest samples have $y f(\mathbf{x}) = 1$. The distance from the boundary to each margin line is then $1 / \lVert \mathbf{w} \rVert$.
- Maximizing $2 / \lVert \mathbf{w} \rVert$ is the same as minimizing $\frac{1}{2} \lVert \mathbf{w} \rVert^2$, which gives a convex problem with one global optimum.
- Small perturbations of a sample cannot move it across a boundary that is far away, and the generalization bounds depend on the margin rather than on the number of features.

</details>

<details markdown="1">
<summary>What are support vectors, and why do they matter?</summary>

**They are the training samples on or inside the margin, and they alone define the solution.**

- In the dual, $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x} _i$ with $\alpha_i > 0$ only for the support vectors, so all other samples have no effect.
- Removing a sample outside the margin leaves the boundary unchanged.
- The prediction of a kernel SVM costs one kernel evaluation per support vector, so the number of support vectors sets the prediction cost.

</details>

<details markdown="1">
<summary>How does the hinge loss differ from the logistic loss?</summary>

**The hinge loss is zero for every sample beyond the margin, while the logistic loss is never zero.**

- The hinge loss is $\max(0, 1 - y f(\mathbf{x}))$, so samples with $y f(\mathbf{x}) \geq 1$ have no loss and no gradient. This gives a sparse solution that depends only on the support vectors.
- The logistic loss $\log(1 + e^{-y f(\mathbf{x})})$ keeps decreasing, so every sample pulls on the weights. In exchange, it gives probabilities.
- Both, with the logistic loss in base 2, are convex upper bounds of the 0-1 loss, and both grow linearly for badly misclassified samples.

</details>

<details markdown="1">
<summary>What does the parameter C control in a soft-margin SVM?</summary>

**C sets the price of margin violations, so it trades a wide margin against fitting the training data.**

- A large $C$ makes violations expensive: the margin narrows, fewer training samples are misclassified, and the model can overfit.
- A small $C$ tolerates violations: the margin stays wide and the model is more regularized, which can underfit.
- $C$ acts like an inverse regularization strength, $\lambda = 1/(Cn)$, and is chosen by cross-validation on a log scale.

</details>

<details markdown="1">
<summary>What is the kernel trick, and when would an SVM with an RBF kernel overfit?</summary>

**A kernel computes the dot product of feature vectors without computing the features, so an SVM can learn a non-linear boundary at the cost of a linear one; an RBF kernel overfits when gamma or C is too large.**

- The SVM dual and its predictions use the data only through dot products, so replacing $\mathbf{x} _i^\top \mathbf{x} _j$ with $k(\mathbf{x} _i, \mathbf{x} _j) = \boldsymbol{\phi}(\mathbf{x} _i)^\top \boldsymbol{\phi}(\mathbf{x} _j)$ trains a linear classifier on the features $\boldsymbol{\phi}$.
- For example, $(\mathbf{x}^\top \mathbf{z})^2$ equals the dot product of the degree-2 features $[x_1^2 \enspace \sqrt{2} x_1 x_2 \enspace x_2^2]^\top$, and the RBF kernel corresponds to infinitely many features.
- The RBF kernel's reach is about $1/\sqrt{\gamma}$. A large $\gamma$ makes each support vector affect only its close neighbors, so the boundary wraps around single samples; a large $C$ adds to this by punishing every violation.
- Signs of overfitting are a training accuracy far above the validation accuracy and a large fraction of samples as support vectors.

</details>

<details markdown="1">
<summary>Why is the SVM often solved in its dual form?</summary>

**The dual uses the data only through dot products, which allows kernels, and its solution shows directly which samples are support vectors.**

- The dual variables $\alpha_i$ are zero for every sample outside the margin, so the solution is sparse.
- The dual has $n$ variables, one per sample, while the primal has one per feature. The dual is therefore cheaper when the features outnumber the samples, and the primal is cheaper for large datasets with few features.
- Linear SVMs on large datasets are usually trained in the primal, with subgradient or coordinate methods.

</details>

<details markdown="1">
<summary>When would you choose an SVM over logistic regression, or the reverse?</summary>

**Choose an SVM for a non-linear boundary on a small dataset with a kernel; choose logistic regression when you need probabilities or have a large dataset.**

- On linearly separable or nearly separable data, the two give similar boundaries, because logistic regression's weights also approach the maximum-margin direction.
- An SVM ignores samples that are classified with enough margin, which makes it less sensitive to many easy samples; logistic regression uses every sample.
- Logistic regression gives probabilities directly and extends to several classes with the softmax. An SVM needs Platt scaling for probabilities and one-vs-rest for several classes.
- Kernel SVMs need memory proportional to $n^2$, so for large datasets a linear model or a neural network is preferred.

</details>

<details markdown="1">
<summary>How do you get probabilities from an SVM, and why must features be scaled?</summary>

**Fit Platt scaling on held-out data for probabilities; scale the features because margins and kernels depend on Euclidean distances.**

- The SVM score $f(\mathbf{x})$ ranks samples but is not a probability. Platt scaling fits $\sigma(a f(\mathbf{x}) + b)$ on a validation set, without changing the ranking.
- A feature measured in thousands dominates both $\lVert \mathbf{w} \rVert$ and the distance in the RBF kernel over a feature measured in fractions.
- Standardizing each feature with the training mean and standard deviation, and applying the same statistics to the test data, avoids this and avoids leakage.

</details>

## References

- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), chapter 9 on support vector machines.
- *Pattern Recognition and Machine Learning* (Bishop), section 7.1 on maximum margin classifiers and the dual.
- [Wikipedia, *Support vector machine*](https://en.wikipedia.org/wiki/Support_vector_machine): the linear SVM, the hard and soft margins, and the kernel trick, in more detail.
- [Cortes and Vapnik, *Support-Vector Networks*](https://doi.org/10.1007/BF00994018) (1995): the soft-margin SVM.
- [Dalal and Triggs, *Histograms of Oriented Gradients for Human Detection*](https://doi.org/10.1109/CVPR.2005.177) (2005): the HOG features with a linear SVM for pedestrian detection.
- [scikit-learn user guide on support vector machines](https://scikit-learn.org/stable/modules/svm.html): the formulations, kernels and practical tips used here.
