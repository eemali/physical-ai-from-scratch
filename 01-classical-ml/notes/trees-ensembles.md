# Decision trees and ensembles

**Phase:** 1 · **Code:** [`trees_ensembles.py`](../code/trees_ensembles.py) · **Related:** [evaluation](evaluation.md), [logistic regression](logistic-regression.md), [probability](../../00-math/notes/probability.md)

> [!NOTE]
> A decision tree predicts by asking a sequence of yes/no questions about single features. On its own it overfits easily, but ensembles of trees are among the strongest models for tabular data. This note covers how a tree chooses its splits, how to control its size, random forests, gradient boosting, and how bagging and boosting differ.

## Introduction

- **Tree:** each internal node tests one feature against a threshold, and each leaf holds a prediction: a class distribution for classification, or a number for regression.
- **Training:** the tree is grown greedily from the top, choosing at each node the split that makes the two children as pure as possible.
- **Ensembles:** a random forest averages many deep trees to reduce their variance; gradient boosting adds many shallow trees one after another, each correcting the errors of the ones before.
- **Where they are used:** on tabular data, such as sensor logs, fleet statistics or test-bench measurements, gradient-boosted trees usually match or beat neural networks, train in minutes on a CPU, and need little feature preparation.

## Core

### 1. Decision trees

A tree splits the feature space into rectangular regions, one per leaf. To predict, a sample moves from the root down to a leaf, going left when its feature value is at or below the node's threshold and right otherwise. The leaf's prediction is the majority class, or the class proportions, of the training samples that reached it; for regression, it is their mean target.

At each node, the tree tries every feature and every threshold between consecutive distinct values, and keeps the split with the largest drop in impurity. For classification with class proportions $p_k$ in a node, the two common impurities are:

$$
\text{Gini} = 1 - \sum_k p_k^2, \qquad \text{entropy} = -\sum_k p_k \log_2 p_k
$$

A split of a node with $n$ samples into children with $n_L$ and $n_R$ samples is scored by the impurity drop, also called the information gain when entropy is used:

$$
\Delta = I(\text{parent}) - \frac{n_L}{n} I(\text{left}) - \frac{n_R}{n} I(\text{right})
$$

For regression, the impurity is the variance of the targets in the node, so the best split is the one that most reduces the squared error of predicting each child's mean.

- **Gini impurity and entropy almost always choose the same split.**

    Both are zero for a pure node and largest when the classes are equally mixed, and their curves have nearly the same shape. Gini needs no logarithm, so it is slightly faster and is the default in most libraries. Entropy has an information-theory reading: the information gain is the reduction in the number of bits needed to encode the class.

- **The tree is grown greedily, one split at a time.**

    Finding the smallest tree that fits the data exactly is computationally hard, so each split is chosen to be the best one at that moment, without looking ahead. Sorting each feature once lets all thresholds be scored together, so a split costs about $d n \log n$ for $n$ samples and $d$ features.

- **Trees need no feature scaling and handle mixed feature types.**

    A split depends only on the order of a feature's values, so standardizing or any other increasing transformation leaves the tree unchanged. Categorical features can be split by groups of categories, and some implementations route missing values to the better side.

**Example:** a node holds 10 samples, 6 of class A and 4 of class B, so its Gini impurity is $1 - 0.6^2 - 0.4^2 = 0.48$. A split into children with (4 A, 1 B) and (2 A, 3 B) has impurities 0.32 and 0.48, a weighted average of 0.40 and a drop of 0.08. A split into (6 A, 1 B) and (0 A, 3 B) has impurities 0.245 and 0, a weighted average of $0.7 \cdot 0.245 = 0.171$ and a drop of 0.309, so the tree chooses the second split.

### 2. Overfitting and controlling tree size

A tree grown until every leaf is pure fits the training data perfectly, including its noise. Its regions then follow single training samples, and a small change in the data, such as one sample more or less, can change the first split and with it the whole tree.

- **A deep tree has low bias and high variance.**

    It can represent almost any boundary, so its bias is small, but its prediction depends strongly on the particular training set. A shallow tree is the opposite: stable, but too coarse to follow a curved boundary.

- **The size is controlled by limits or by pruning.**

    Common limits are a maximum depth, a minimum number of samples in each leaf, and a minimum impurity drop for a split. Cost-complexity pruning instead grows a full tree and then removes the branches whose impurity drop is not worth their size, choosing the trade-off by cross-validation (see section 7 of the [evaluation](evaluation.md) note).

- **Trees cannot extrapolate, and their boundaries are axis-aligned steps.**

    A regression tree predicts a leaf mean, so outside the range of the training targets it predicts a constant. A diagonal boundary needs many small steps to approximate, which is one reason why a single tree is rarely the best model.

**Example:** on two noisy interleaved moons with 300 training and 1,000 test samples, a tree of depth 1 reaches 77.4% test accuracy, a tree of depth 3 reaches 86.8%, and the fully grown tree, of depth 13, fits all training samples but reaches only 84.5% on the test set.

### 3. Bagging and random forests

Bagging (bootstrap aggregating) trains many trees on bootstrap samples, each drawn with replacement from the training set and of the same size, and averages their predictions. A random forest adds one more source of randomness: at each split, only a random subset of the features, typically $\sqrt{d}$ for classification, is considered.

If each of $B$ trees has prediction variance $\sigma^2$ and any two trees have correlation $\rho$, the variance of their average is:

$$
\text{Var}\Big[ \frac{1}{B} \sum_{b=1}^{B} \hat{f} _b(\mathbf{x}) \Big] = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2
$$

<details markdown="1">
<summary>Derivation of the variance of an average</summary>

1. The variance of a sum is the sum of all variances and covariances: $\text{Var}\big[\sum_b \hat{f} _b\big] = \sum_b \text{Var}[\hat{f} _b] + \sum _{b \neq c} \text{Cov}[\hat{f} _b, \hat{f} _c]$.
2. With $B$ variances equal to $\sigma^2$ and $B(B - 1)$ covariances equal to $\rho \sigma^2$, the sum has variance $B \sigma^2 + B(B - 1) \rho \sigma^2$.
3. Dividing by $B^2$ for the average gives $\frac{\sigma^2}{B} + \frac{B - 1}{B} \rho \sigma^2 = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$.

</details>

- **Averaging reduces the variance, but only down to the correlation term.**

    The second term shrinks as trees are added, but the first term, $\rho \sigma^2$, does not. Adding more trees therefore never hurts, but beyond a point it no longer helps; lowering the correlation between trees is what reduces the variance further.

- **Random feature subsets make the trees less correlated.**

    Without them, every tree would choose the same strong feature for its first split, and the trees would be very similar. Restricting each split to a random subset forces different trees to use different features, which lowers $\rho$. The bias stays close to that of a single deep tree, since each tree is still grown fully.

- **The out-of-bag error is a free validation estimate.**

    Each bootstrap sample leaves out about 37% of the training samples, since the chance that a sample is never drawn in $n$ draws is $(1 - 1/n)^n \approx e^{-1}$. Predicting each sample with only the trees that did not see it gives an estimate of the test error without a separate validation set.

- **Impurity-based feature importance is biased; permutation importance is safer.**

    The default importance adds up each feature's impurity drops over all splits. It favours features with many distinct values, such as continuous features or identifiers, because they offer more possible splits, and it is measured on the training data. Permutation importance instead measures how much the validation score drops when one feature's values are shuffled. Correlated features share their importance under both methods.

**Example:** on the moons, a random forest of 100 trees reaches 88.6% test accuracy, against 84.5% for one fully grown tree, and its out-of-bag accuracy of 86.7% is close to the test value.

### 4. Boosting

Boosting builds an additive model one small tree at a time, with each new tree trained to correct the mistakes of the current model. AdaBoost, the first widely used version, increases the weights of misclassified samples so that the next tree focuses on them. Gradient boosting generalizes the idea to any differentiable loss.

Gradient boosting starts from a constant $F_0$, such as the mean target or the log-odds of the positive class, and adds trees with a small learning rate $\eta$:

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta h_m(\mathbf{x}), \qquad h_m \approx -\frac{\partial L(y, F)}{\partial F} \Big|_{F = F_{m-1}}
$$

Each tree $h_m$ is fitted to the negative gradient of the loss at the current predictions, which is a step of gradient descent in the space of functions instead of the space of weights.

<details markdown="1">
<summary>Why the trees fit residuals</summary>

1. For the squared error $L = \frac{1}{2}(y - F)^2$, the negative gradient is $y - F$, the ordinary residual, so each tree is fitted to what the current model still gets wrong.
2. For the logistic loss with $p = \sigma(F)$, the negative gradient with respect to the logit $F$ is $y - p$, the residual in probability (see the [logistic regression](logistic-regression.md) note).
3. A tree fitted to these values moves every prediction a small step in the direction that lowers the loss fastest, which is gradient descent with one step per tree.
4. In practice, the tree's splits are chosen by fitting the negative gradient, and its leaf values are then set by a Newton step: for the logistic loss, the leaf value is $\sum_i (y_i - p_i) / \sum_i p_i (1 - p_i)$ over the samples in the leaf. This is the second-order step that XGBoost uses for every loss.

</details>

- **Boosting reduces bias by adding shallow trees one after another.**

    Each tree has only a few levels, typically depth 3 to 8, so on its own it underfits. Each new tree corrects part of the remaining error, so the ensemble becomes more flexible with every tree, and the bias falls.

- **The learning rate and the number of trees trade off, and too many trees overfit.**

    A smaller learning rate takes smaller steps, so it needs more trees but usually reaches a lower test error. Unlike a random forest, boosting keeps fitting the training data as trees are added and eventually overfits, so the number of trees is chosen by early stopping on a validation set.

- **XGBoost and LightGBM add regularization and speed.**

    XGBoost uses the second derivative of the loss to set leaf values and score splits, and adds penalties on the number of leaves and on the size of the leaf values. LightGBM and XGBoost bin each feature into histograms, which makes split finding much faster, and LightGBM grows trees leaf by leaf, splitting whichever leaf reduces the loss most. Both handle missing values and subsample rows and features, as a random forest does.

**Example:** on the moons, gradient boosting with depth-3 trees and a learning rate of 0.1 reaches its lowest test loss, 0.250, after 76 trees, and 89.5% test accuracy after 100 trees. With a learning rate of 0.5, the lowest test loss, 0.259, comes after only 7 trees, and the test loss then rises steadily as the model fits the training noise.

![Decision boundaries on two moons of a depth-3 tree, a fully grown tree, a random forest and gradient boosting](../assets/trees-boundaries.png)

![Training and test logistic loss of gradient boosting against the number of trees, for learning rates 0.5 and 0.1](../assets/boosting-curve.png)

### 5. Bagging compared with boosting

| | Bagging and random forests | Boosting |
| --- | --- | --- |
| Trees | Deep, low bias and high variance | Shallow, high bias and low variance |
| Main effect | Reduces variance by averaging | Reduces bias by correcting errors in sequence |
| Training | Trees are independent, so they train in parallel | Each tree depends on the previous ones, so training is sequential |
| More trees | Never overfits, only stops improving | Eventually overfits, so it needs early stopping |
| Noisy labels | Robust | More sensitive, since it keeps fitting hard samples |
| Tuning | Works well with defaults | Needs the learning rate, number of trees and depth tuned |

- **Use a random forest as a robust baseline, and gradient boosting for the best accuracy.**

    A random forest gives good results with almost no tuning and is hard to overfit. Tuned gradient boosting is usually more accurate on tabular data and is the standard choice in practice, as the cross-topic question in the Phase 1 README discusses.

**In ML:** in robotics and autonomous driving, boosted trees are common for tabular problems around the learned perception and control stack, such as predicting failures from fleet logs, scoring the quality of collected data, or modelling the latency of a component from its configuration.

## Code

[`trees_ensembles.py`](../code/trees_ensembles.py) implements a decision tree from scratch, with Gini impurity for classification and variance for regression, a random forest built on it, and gradient boosting for binary classification with Newton leaf values, all in PyTorch. It contains its own tests.

```bash
uv run python 01-classical-ml/code/trees_ensembles.py   # add --save to rewrite the figures
uv run pytest 01-classical-ml
```

Sorting a feature once gives the class counts of every possible left child, so all thresholds are scored together:

```python
order = torch.argsort(X[:, j])
left = torch.cumsum(onehot[order], 0)[:-1]   # class counts left of each threshold
right = onehot.sum(0) - left
child = (n_left * gini(left) + (n - n_left) * gini(right)) / n
```

The tests check the Gini impurity and entropy of a known node, check that the first split matches scikit-learn's for classification and regression, check that a depth-3 tree agrees with scikit-learn on at least 99% of the test samples, check that the forest beats a single deep tree, check that the boosting training loss decreases, and check the formula for the variance of an average by simulation.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. -->

<details markdown="1">
<summary>How does a decision tree choose a split, and how do Gini impurity and entropy compare?</summary>

**It tries every feature and threshold and keeps the split with the largest drop in weighted impurity; Gini and entropy almost always choose the same split.**

- For each feature, the samples are sorted, and each threshold between consecutive distinct values is scored by $I(\text{parent})$ minus the size-weighted impurities of the two children.
- Gini is $1 - \sum_k p_k^2$ and entropy is $-\sum_k p_k \log_2 p_k$. Both are zero for a pure node and largest for an even mix, with nearly the same shape.
- Gini avoids the logarithm and is the usual default; entropy gives the information gain in bits.
- For regression, the impurity is the variance, so the split minimizes the squared error of the two children's means.

</details>

<details markdown="1">
<summary>Why do decision trees overfit, and how do you prevent it?</summary>

**A fully grown tree fits every training sample, including noise, so it has low bias but high variance; limit its size, prune it, or average many trees.**

- A deep tree's regions follow individual samples, and a small change in the data can change the first split and the whole tree.
- Limits such as a maximum depth, a minimum number of samples per leaf, or a minimum impurity drop stop growth early.
- Cost-complexity pruning grows a full tree and removes branches that do not reduce the impurity enough for their size, with the trade-off chosen by cross-validation.
- In practice, the best fix is an ensemble: a random forest averages deep trees, and boosting combines shallow ones.

</details>

<details markdown="1">
<summary>How does a random forest reduce variance, and why does it pick random features at each split?</summary>

**Averaging $B$ trees reduces the variance to $\rho \sigma^2 + (1 - \rho) \sigma^2 / B$, and random features lower the correlation $\rho$ between trees.**

- Each tree is grown on a bootstrap sample, so the trees differ, and averaging them cancels much of their individual variance.
- The second term shrinks with more trees, but the first does not, so very correlated trees gain little from averaging.
- Considering only a random subset of features at each split, typically $\sqrt{d}$, stops every tree from using the same strong feature first, which makes the trees less correlated.
- About 37% of the samples are left out of each bootstrap sample, which gives the out-of-bag error as a free validation estimate.

</details>

<details markdown="1">
<summary>How do bagging and boosting differ in what they reduce?</summary>

**Bagging reduces variance by averaging independent deep trees; boosting reduces bias by adding shallow trees in sequence, each correcting the previous ones.**

- Bagging's trees have low bias and high variance, and averaging removes much of the variance. Boosting's trees have high bias and low variance, and adding them reduces the bias.
- Bagging trains its trees in parallel and does not overfit as trees are added; boosting trains them one after another and needs early stopping.
- Boosting is usually more accurate after tuning but more sensitive to noisy labels; a random forest works well with defaults.

</details>

<details markdown="1">
<summary>How does gradient boosting work, and why does each tree fit residuals?</summary>

**Each new tree is fitted to the negative gradient of the loss at the current predictions, which for the squared error is the residual, and added with a small learning rate.**

- The model is $F_m = F_{m-1} + \eta h_m$, starting from a constant such as the mean or the log-odds.
- For $L = \frac{1}{2}(y - F)^2$ the negative gradient is $y - F$, the residual; for the logistic loss it is $y - p$, the residual in probability.
- Fitting a tree to the negative gradient is one step of gradient descent in function space. XGBoost also uses the second derivative to set each leaf's value by a Newton step.

</details>

<details markdown="1">
<summary>How do the learning rate and the number of trees interact in gradient boosting?</summary>

**A smaller learning rate needs more trees but usually generalizes better, and the number of trees should be chosen by early stopping because boosting eventually overfits.**

- Each tree's contribution is scaled by the learning rate, so a small rate takes many small steps and a large rate few large ones.
- Small steps act as regularization: the model approaches the training data slowly, and the validation loss reaches a lower minimum.
- The training loss keeps falling as trees are added, while the validation loss eventually rises, so training stops at the validation minimum.
- Common settings are a learning rate of 0.01 to 0.1, trees of depth 3 to 8, and row and feature subsampling.

</details>

<details markdown="1">
<summary>What are the pitfalls of feature importance from tree ensembles?</summary>

**Impurity-based importance favours features with many distinct values and is measured on the training data; permutation importance on validation data is more reliable, and correlated features share importance under both.**

- The default importance sums each feature's impurity drops, so continuous features and identifiers, which offer many possible splits, look more important than they are.
- Permutation importance shuffles one feature on validation data and measures the drop in score, which reflects how much the model really depends on it.
- When two features are correlated, the model can use either one, so each may look unimportant although together they matter.
- SHAP values give per-sample attributions with a consistent definition, at a higher computational cost.

</details>

## References

- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), chapter 8 on tree-based methods.
- *The Elements of Statistical Learning* (Hastie, Tibshirani, Friedman), chapters 10, 15 and 16 on boosting, random forests and ensembles.
- [Breiman, *Random Forests*](https://doi.org/10.1023/A:1010933404324) (2001): the random forest and the out-of-bag error.
- [Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*](https://doi.org/10.1214/aos/1013203451) (2001): gradient boosting as gradient descent in function space.
- [Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754) (2016): second-order boosting with regularization.
- [scikit-learn user guide on decision trees](https://scikit-learn.org/stable/modules/tree.html) and [on ensembles](https://scikit-learn.org/stable/modules/ensemble.html).
