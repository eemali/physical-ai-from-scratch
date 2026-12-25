# Decision trees and ensembles

**Phase:** 1 · **Code:** [`trees_ensembles.py`](../code/trees_ensembles.py) · **Related:** [evaluation](evaluation.md), [logistic regression](logistic-regression.md), [probability](../../00-math/notes/probability.md)

> [!NOTE]
> A decision tree predicts by asking a short sequence of yes/no questions about the input. One tree on its own is easy to understand but overfits easily. Combining many trees, either by averaging them (random forests) or by adding them one after another (gradient boosting), gives some of the strongest models for tabular data. This note builds up the idea step by step, with small worked examples.

## Introduction

- **Tree:** a flowchart of questions such as "is the object narrower than 4 cm?". Each answer leads to another question or to a final prediction, called a leaf.
- **Training:** the tree is built from the top down. At each step it picks the question that best separates the classes, then repeats the same process on each side.
- **Ensembles:** a random forest trains many different trees and averages their answers; gradient boosting trains small trees one after another, each fixing the mistakes of the ones before.
- **Where they are used:** on tabular data, such as sensor logs, fleet statistics or test-bench measurements, gradient-boosted trees usually match or beat neural networks, train in minutes on a CPU, and need little feature preparation.

## Core

### 1. Decision trees

**How a tree predicts.** Suppose a robot must predict whether a grasp will succeed, from the object's width, the surface friction and the object's mass. A small tree for this task could look like this:

```mermaid
flowchart TD
    A{"Object width at most 4 cm?"} -->|yes| B{"Friction at least 0.5?"}
    A -->|no| C{"Mass at most 0.5 kg?"}
    B -->|yes| D["Success, 90 percent of training grasps"]
    B -->|no| E["Failure, 70 percent of training grasps"]
    C -->|yes| F["Success, 60 percent of training grasps"]
    C -->|no| G["Failure, 85 percent of training grasps"]
```

To predict, a sample starts at the top question and follows the answers down to a leaf. An object 3 cm wide on a surface with friction 0.7 answers "yes" to the first question and "yes" to the second, so it reaches the leaf "Success". The leaf's percentage is the share of training samples in that leaf with that outcome, so the tree also gives a probability. For example, if 50 training grasps reach the leaf "Success" and 45 of them succeeded, the leaf predicts success with probability 45 / 50 = 0.9. For a regression task, a leaf predicts the mean target of its training samples instead.

Each question tests one feature against a threshold, so the tree cuts the feature space into rectangles, one per leaf. The figure in section 2 shows these rectangles on two-dimensional data.

**Impurity: how mixed a node is.** A good question sends the samples of each class to different sides, so that each side is as pure as possible. Impurity measures how mixed a node is. The most common measure is the Gini impurity, which for class proportions $p_k$ is:

$$
\text{Gini} = 1 - \sum_k p_k^2
$$

For a node with 10 samples of two classes:

| Samples of class A and B | Proportions | Gini impurity | Meaning |
| --- | --- | --- | --- |
| 10 and 0 | 1.0 and 0.0 | $1 - 1^2 - 0^2 = 0$ | Pure: one class only |
| 8 and 2 | 0.8 and 0.2 | $1 - 0.64 - 0.04 = 0.32$ | Mostly one class |
| 5 and 5 | 0.5 and 0.5 | $1 - 0.25 - 0.25 = 0.5$ | Most mixed |

The Gini impurity is the probability of labelling a sample wrongly if labels were drawn at random from the node's own class proportions. A sample of class $k$ is picked with probability $p_k$, and its drawn label is wrong with probability $1 - p_k$, so:

$$
P(\text{wrong}) = \sum_k p_k (1 - p_k) = \sum_k p_k - \sum_k p_k^2 = 1 - \sum_k p_k^2
$$

The last step uses $\sum_k p_k = 1$. For the node with 8 and 2 samples, this gives $0.8 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$, the value in the table.

The other common measure is entropy, $-\sum_k p_k \log_2 p_k$, which is also zero for a pure node and largest for an even mix.

![Gini impurity and entropy of a two-class node against the share of class 1](../assets/trees-impurity.png)

**Choosing the best question.** At each node, the tree tries every feature and, for each feature, every threshold between two consecutive values. It scores each candidate split by how much it lowers the impurity, weighting each child by its share of the samples:

$$
\Delta = I(\text{parent}) - \frac{n_L}{n} I(\text{left}) - \frac{n_R}{n} I(\text{right})
$$

where $I$ is the impurity, $n$ is the number of samples in the node, and $n_L$ and $n_R$ are the numbers that go left and right. The split with the largest drop $\Delta$ is kept. When entropy is used, $\Delta$ is called the information gain.

**Example:** a node holds 10 samples, 6 of class A and 4 of class B, so its Gini impurity is $1 - 0.6^2 - 0.4^2 = 0.48$. Two candidate splits:

| Split | Left child | Right child | Weighted impurity of the children | Drop $\Delta$ |
| --- | --- | --- | --- | --- |
| First | 4 A, 1 B: Gini 0.32 | 2 A, 3 B: Gini 0.48 | $0.5 \cdot 0.32 + 0.5 \cdot 0.48 = 0.40$ | $0.48 - 0.40 = 0.08$ |
| Second | 6 A, 1 B: Gini 0.245 | 0 A, 3 B: Gini 0 | $0.7 \cdot 0.245 + 0.3 \cdot 0 = 0.171$ | $0.48 - 0.171 = 0.309$ |

The second split leaves one child completely pure and the other almost pure, so its drop is much larger, and the tree chooses it.

**Growing the tree.** The tree repeats the same step in each child, choosing the best split for the samples that reached it. Growth stops when a node is pure or when a limit is reached, such as a maximum depth. This greedy procedure picks the best split at each moment without looking ahead. Finding the best tree overall is computationally too hard, and the greedy choice works well in practice.

**Regression trees.** For a numeric target, the impurity is the variance of the targets in the node, and each leaf predicts the mean. For example, a node with targets 2, 3, 10 and 11 has mean 6.5 and variance 16.25. Splitting between 3 and 10 gives children with means 2.5 and 10.5, each with variance 0.25, so the drop is $16.25 - 0.25 = 16$, the largest possible here.

- **Gini impurity and entropy almost always choose the same split.**

    The figure shows that, after scaling, their curves have nearly the same shape. Gini needs no logarithm, so it is slightly faster and is the default in most libraries.

- **Trees need no feature scaling.**

    A split depends only on the order of a feature's values, not on their scale, so standardizing a feature, or measuring it in millimetres instead of metres, does not change the tree. Trees also handle mixed numeric and categorical features.

### 2. Overfitting and controlling tree size

If a tree keeps splitting until every leaf is pure, it fits every training sample, including the noisy ones. Its rectangles then become very small and follow individual samples, which hurts its accuracy on new data. A small change in the training set, such as one sample more or less, can also change the first split and with it the whole tree.

The figure shows trees of increasing depth on two noisy interleaved moons, with 300 training and 1,000 test samples. The depth-1 tree makes one cut and underfits. Depths 2 and 3 capture the main shape. The fully grown tree, of depth 13, classifies every training sample correctly but does worse on the test set than the depth-3 tree.

![Regions of a tree on two moons for depth 1, 2, 3 and fully grown, with training and test accuracy](../assets/trees-depth.png)

- **A deep tree has low bias and high variance.**

    Bias is the error from a model that is too simple to follow the true pattern, like the depth-1 tree. Variance is the error from a model that changes too much with the particular training set, like the fully grown tree. A deep tree can follow almost any boundary, so its bias is small, but its predictions depend strongly on which samples it saw.

- **Limit the tree's size to control overfitting.**

    The usual limits are a maximum depth, a minimum number of samples in each leaf, and a minimum impurity drop for a split. Pruning is the alternative: grow a full tree, then remove the branches that do not improve the validation score enough. The limits are chosen by cross-validation (see section 7 of the [evaluation](evaluation.md) note).

- **Trees cannot extrapolate, and their boundaries are steps.**

    A regression tree predicts the mean of a leaf, so beyond the range of its training data it predicts a constant. Every boundary is made of cuts parallel to the axes, so a diagonal boundary needs many small steps to approximate.

### 3. Bagging and random forests

**The idea.** One deep tree has high variance: trained on a slightly different sample, it gives different answers. Averaging many such trees cancels much of this variation, in the same way that the average of many noisy measurements is more reliable than a single one. The trees must differ for the average to help, and bagging makes them differ by training each on a different random sample of the data.

```mermaid
flowchart LR
    D["Training data"] --> S1["Bootstrap sample 1"] --> T1["Tree 1"]
    D --> S2["Bootstrap sample 2"] --> T2["Tree 2"]
    D --> S3["Bootstrap sample B"] --> T3["Tree B"]
    T1 --> V["Average or vote"]
    T2 --> V
    T3 --> V
    V --> P["Prediction"]
```

**Bootstrap samples.** A bootstrap sample has the same size as the training set but is drawn with replacement, so some samples appear several times and others not at all. With 6 training samples numbered 1 to 6, one bootstrap sample might be 2, 5, 5, 1, 6, 2: samples 2 and 5 appear twice, and samples 3 and 4 are left out. Bagging (bootstrap aggregating) trains one fully grown tree on each bootstrap sample and averages their predicted probabilities, or takes a majority vote.

**Random forests.** A random forest adds one more source of randomness: at each split, a tree may choose only among a random subset of the features, typically $\sqrt{d}$ of the $d$ features for classification. Without this, every tree would use the same strongest feature for its first split, and the trees would be too similar to gain much from averaging. A random forest is therefore bagging of trees plus random feature subsets, not the same as bagging. Bagging works with any kind of model, and a random forest that may use all $d$ features at every split is exactly bagged trees.

**Why averaging works.** If each tree's prediction has variance $\sigma^2$ and any two trees have correlation $\rho$, the variance of the average of $B$ trees is:

$$
\text{Var}\Big[ \frac{1}{B} \sum_{b=1}^{B} \hat{f}_b(\mathbf{x}) \Big] = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2
$$

The second term shrinks as trees are added, but the first does not. If the trees were independent ($\rho = 0$), averaging 100 of them would cut the variance 100 times. If they were identical ($\rho = 1$), averaging would not help at all. The random bootstrap samples and random feature subsets keep $\rho$ low.

<details markdown="1">
<summary>Derivation of the variance of an average</summary>

1. The variance of a sum is the sum of all the variances and covariances: $\text{Var}\big[\sum_b \hat{f} _b\big] = \sum_b \text{Var}[\hat{f} _b] + \sum _{b \neq c} \text{Cov}[\hat{f} _b, \hat{f} _c]$.
2. With $B$ variances equal to $\sigma^2$ and $B(B - 1)$ covariances equal to $\rho \sigma^2$, the sum has variance $B \sigma^2 + B(B - 1) \rho \sigma^2$.
3. Dividing by $B^2$ for the average gives $\frac{\sigma^2}{B} + \frac{B - 1}{B} \rho \sigma^2 = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$.

</details>

![Test accuracy of a random forest against the number of trees, compared with one fully grown tree](../assets/forest-curve.png)

- **Adding trees to a random forest never causes overfitting.**

    Each new tree only makes the average more stable. As the figure shows, the accuracy rises quickly over the first few trees and then levels off, so more trees cost time but do not hurt.

- **The out-of-bag error is a free estimate of the test error.**

    Each bootstrap sample leaves out about 37% of the training samples, since the chance that a sample is never drawn in $n$ draws is $(1 - 1/n)^n \approx e^{-1} = 0.37$. In the example above, samples 3 and 4 are out of bag for that tree. Predicting each training sample with only the trees that did not see it gives an estimate of the test error without a separate validation set.

**Example:** on the moons, a random forest of 100 trees reaches 88.6% test accuracy, against 84.5% for one fully grown tree, and its out-of-bag accuracy of 86.7% is close to the test value.

### 4. Feature importance

Feature importance is a score for each feature that says how much a trained model relies on it. Tree ensembles provide it almost for free, which is one reason they are popular. There are two common ways to compute it.

**Impurity-based importance adds up how much each feature lowered the impurity, over every split that used it.** Each split's drop $\Delta_t$ is weighted by the share of training samples $n_t / n$ that reached its node, so a split near the top counts more than one deep in the tree:

$$
\text{Imp}(j) = \sum_{\text{splits } t \text{ on feature } j} \frac{n_t}{n} \Delta_t
$$

The scores are averaged over all the trees and scaled to sum to 1. This is the default in most libraries.

**Example:** a tree trained on 100 grasps has three splits:

| Split | Feature | Samples at the node | Gini drop $\Delta$ | Weighted drop |
| --- | --- | --- | --- | --- |
| Root | width | 100 | 0.20 | $1.0 \cdot 0.20 = 0.20$ |
| Left child | friction | 60 | 0.10 | $0.6 \cdot 0.10 = 0.06$ |
| Right child | width | 40 | 0.05 | $0.4 \cdot 0.05 = 0.02$ |

Width gets $0.20 + 0.02 = 0.22$ and friction gets $0.06$. After scaling, width has importance $0.22 / 0.28 \approx 0.79$ and friction $0.21$. Mass was never used, so it gets 0.

**Permutation importance shuffles one feature's values in the validation data and measures how much the score drops.** Shuffling keeps the values realistic but breaks their link to the samples, so the column no longer carries information. The steps are: measure the validation score, shuffle one column, measure the score again, and take the drop as that feature's importance. Then restore the column and repeat for each feature, averaging over a few shuffles.

**Example:** a model with 90% validation accuracy, trained on data that also contains a grasp ID number with a different value for every sample:

| Feature shuffled | Validation accuracy | Permutation importance |
| --- | --- | --- |
| None | 0.90 | — |
| Width | 0.70 | 0.20 |
| Friction | 0.84 | 0.06 |
| Mass | 0.89 | 0.01 |
| Grasp ID | 0.90 | 0.00 |

- **Impurity-based importance favours features with many distinct values.**

    A feature with many distinct values, such as a continuous measurement or an ID number, offers many possible thresholds. A deep tree can always find one that separates a few noisy samples, and these small drops add up. In the example, the grasp ID gets an impurity-based importance above zero, although its permutation importance is 0.

- **Impurity-based importance is measured on the training data; permutation importance on validation data is more reliable.**

    Splits that only memorize training noise still earn impurity credit. Permutation importance measures what the model needs on new data, at the cost of predicting the validation set again for every feature.

- **Correlated features share their importance, so each can look unimportant.**

    Suppose the data has both the object width and the gripper opening, which is almost the same number. The trees use one at some splits and the other at others, so the impurity credit is divided. Shuffling one of them hardly lowers the score, because the model still has the other. Each then looks unimportant, although removing both would hurt the model badly.

- **Importance is not causation.**

    A high importance means the model relies on the feature, not that the feature causes the outcome. SHAP values go further and split each single prediction into one contribution per feature, at a higher computational cost.

### 5. Boosting

**The idea.** A golfer rarely sinks the ball with one shot. The first shot gets close, and each following shot corrects the remaining distance. Boosting builds a model the same way: it starts with a simple guess, then adds small trees one after another, each trained to correct the errors that the model still makes.

**What a boosted model is.** A boosted model is a start value plus the outputs of many small trees, added together:

$$
F(\mathbf{x}) = F_0 + \eta h_1(\mathbf{x}) + \eta h_2(\mathbf{x}) + \dots + \eta h_M(\mathbf{x})
$$

Here $F_0$ is a constant, such as the mean of the training targets, each $h_m$ is a small regression tree, and the learning rate $\eta$, typically between 0.01 and 0.3, scales each tree's contribution. No single tree is a good model on its own: each tree predicts only a correction to the sum of the trees before it.

- **A random forest averages complete models; boosting adds corrections.**

    In a random forest, every tree predicts the answer by itself, and the forest averages these independent answers. In boosting, tree 1 predicts how far the start value is from the targets, tree 2 predicts what the start value plus tree 1 still misses, and so on. A forest works like a panel of experts voting; boosting works like a chain of editors, each fixing what is still wrong in the draft it receives.

**Training builds the trees one after another.**

1. Set $F_0$ to the mean of the training targets.
2. Compute each training sample's residual $y - F$, the part that the current model still misses.
3. Fit a small regression tree to the residuals, with the features as inputs.
4. Add $\eta$ times the tree's output to the model.
5. Repeat from step 2 until $M$ trees have been added.

```mermaid
flowchart TD
    F0["Start: predict the mean"] --> R["Compute the errors of the current model"]
    R --> T["Fit a small tree to the errors"]
    T --> A["Add a small step of the tree to the model"]
    A -->|"repeat for M trees"| R
```

Each tree is trained on what the earlier trees left unexplained, so the trees must be trained in sequence.

**Prediction passes a new sample through every tree and adds the outputs.** Each tree sends the sample down to one leaf and returns that leaf's value. At prediction time the trees do not depend on each other: the prediction is $F_0$ plus $\eta$ times the sum of the leaf values.

**Worked example with the squared error.** Take three training samples with one feature, $x = 1, 2, 3$, and targets 1, 3 and 8. The trees have a single split, and the learning rate is $\eta = 0.5$, so half of each tree's correction is added. The residual of each sample, $y - F$, is what the current prediction $F$ still misses, and each new tree is trained to predict the residuals, not the targets:

| | Target $y$ | Start $F_0$ | Residual | Tree 1 predicts | New $F_1 = F_0 + 0.5 \cdot h_1$ | Residual | Tree 2 predicts | New $F_2 = F_1 + 0.5 \cdot h_2$ | Residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sample 1, $x = 1$ | 1 | 4 | −3 | −2 | 3 | −2 | −2 | 2 | −1 |
| Sample 2, $x = 2$ | 3 | 4 | −1 | −2 | 3 | 0 | 1 | 3.5 | −0.5 |
| Sample 3, $x = 3$ | 8 | 4 | 4 | 4 | 6 | 2 | 1 | 6.5 | 1.5 |
| Sum of squared errors | | | 26 | | | 8 | | | 3.5 |

![The worked example after the start, tree 1 and tree 2, with the residuals drawn as arrows from each prediction to its target](../assets/boosting-worked-example.png)

**Start.** The model predicts the mean of the targets, $(1 + 3 + 8) / 3 = 4$, for every sample, which leaves the residuals −3, −1 and 4.

**Tree 1.** Tree 1 is a regression tree fitted to the residuals −3, −1 and 4, and it has two possible splits. The split at $x \le 2.5$ separates sample 3, leaving −3 and −1 on one side and 4 on the other. Each leaf predicts the mean residual of its samples, $(-3 - 1) / 2 = -2$ and 4. The tree scores the split by how far each residual is from its leaf's prediction: $(-3 + 2)^2 + (-1 + 2)^2 + (4 - 4)^2 = 1 + 1 + 0 = 2$. The split at $x \le 1.5$ separates sample 1 instead and would give leaves −3 and $(-1 + 4) / 2 = 1.5$, with score $(-3 + 3)^2 + (-1 - 1.5)^2 + (4 - 1.5)^2 = 0 + 6.25 + 6.25 = 12.5$. Tree 1 therefore uses the split at $x \le 2.5$. Adding half of its predictions moves the model to 3, 3 and 6.

**Tree 2.** Tree 2 is fitted the same way to the new residuals −2, 0 and 2. Here both splits give a score of 2, and the table uses the split at $x \le 1.5$, with leaves −2 and $(0 + 2) / 2 = 1$. Adding half of its predictions moves the model to 2, 3.5 and 6.5.

**Predicting a new sample.** The trained model is the start value 4, tree 1, which asks whether $x \le 2.5$ and gives −2 if yes and 4 if no, and tree 2, which asks whether $x \le 1.5$ and gives −2 if yes and 1 if no:

| New sample | Tree 1 leaf | Tree 2 leaf | Prediction $F = 4 + 0.5 h_1 + 0.5 h_2$ |
| --- | --- | --- | --- |
| $x = 2.8$ | no: 4 | no: 1 | $4 + 2 + 0.5 = 6.5$ |
| $x = 1.2$ | yes: −2 | yes: −2 | $4 - 1 - 1 = 2$ |

The sample at $x = 2.8$ lies near sample 3, whose target is 8, so its prediction is high. The sample at $x = 1.2$ lies near sample 1, whose target is 1, so its prediction is low. More trees would bring both predictions closer to the targets.

**Why only half of each tree is added.** With $\eta = 1$, tree 1 alone would change the predictions to 2, 2 and 8, and the sum of squared errors would fall from 26 to 2 in one step. On real data, the residuals also contain noise, and full steps start fitting that noise after only a few trees. Small steps make each tree correct only part of the error, so the model approaches the data gradually and generalizes better.

**More trees give a finer fit.** The next figure shows the same process on a noisy curve, with single-split trees and $\eta = 0.3$. After one tree the fit is a single step; each added tree adds another step, so the fit becomes smoother, and the training error falls from 0.369 after one tree to 0.016 after 100.

![Boosting with single-split trees fitting a noisy sine curve after 1, 3, 10 and 100 trees](../assets/boosting-steps.png)

**Why it is called gradient boosting.** For the squared error $L = \frac{1}{2}(y - F)^2$, the negative gradient with respect to the prediction is $-\partial L / \partial F = y - F$, which is exactly the residual. Fitting each tree to the residuals therefore moves every prediction a small step downhill on the loss: it is gradient descent, taken on the predictions instead of on weights. For any differentiable loss, the trees are fitted to its negative gradient:

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta h_m(\mathbf{x}), \qquad h_m \approx -\frac{\partial L(y, F)}{\partial F} \Big|_{F = F_{m-1}}
$$

Changing only the loss lets the same method handle classification, robust regression and ranking.

**Boosting for classification.** For two classes, the sum of the trees is a logit $F$, the log-odds of class 1, and the probability is $p = \sigma(F) = 1 / (1 + e^{-F})$. With the logistic loss, the negative gradient is $y - p$, the residual in probability, so each tree is fitted to $y - p$. A new sample is predicted by adding up the trees as before, converting the sum to $p$, and predicting class 1 when $p \ge 0.5$.

**The leaf values use a Newton step.** The residual $y - p$ is a gap in probability, but a tree's output is added to the logit. Changing the logit by $\Delta F$ changes the probability by only about $p(1 - p) \Delta F$, because $p(1 - p)$ is the slope of the sigmoid. Each leaf therefore divides the sum of its residuals by the sum of $p_i (1 - p_i)$, which converts the probability gap into a logit step:

$$
\text{leaf value} = \frac{\sum_i (y_i - p_i)}{\sum_i p_i (1 - p_i)}
$$

**Example:** with equal numbers of each class, the starting logit is $F_0 = \log(0.5 / 0.5) = 0$, so every sample has $p = 0.5$. A positive sample ($y = 1$) has residual 0.5, and a negative sample ($y = 0$) has residual −0.5. If the first tree puts $n$ samples, all positive, in a leaf, the leaf value is $(n \cdot 0.5) / (n \cdot 0.25) = 2$. With $\eta = 0.1$, those samples move to $F = 0.2$ and $p = \sigma(0.2) \approx 0.55$, a small step toward the correct class.

<details markdown="1">
<summary>Derivation of the Newton leaf value for the logistic loss</summary>

1. For the logistic loss with $p = \sigma(F)$, the first derivative with respect to the logit is $g_i = p_i - y_i$, and the second derivative is $h_i = p_i (1 - p_i)$ (see the [logistic regression](logistic-regression.md) note).
2. Adding a value $v$ to the logits of all samples in a leaf changes their loss by about $\sum_i \big( g_i v + \frac{1}{2} h_i v^2 \big)$, by a second-order Taylor expansion.
3. Setting the derivative with respect to $v$ to zero gives $\sum_i g_i + v \sum_i h_i = 0$, so $v^\star = -\sum_i g_i / \sum_i h_i = \sum_i (y_i - p_i) / \sum_i p_i (1 - p_i)$.
4. XGBoost, LightGBM and the code of this note use this value for every leaf. XGBoost adds a penalty $\lambda$ to the denominator, $\sum_i h_i + \lambda$, which shrinks the leaf values.

</details>

- **Boosting uses shallow trees and reduces bias.**

    Each tree has only a few levels, typically depth 3 to 8, so on its own it underfits. Adding many of them makes the model gradually more flexible, so boosting mainly reduces bias, while a random forest mainly reduces variance.

- **The learning rate and the number of trees trade off, and too many trees overfit.**

    A small learning rate adds only a little of each tree, so it needs more trees but usually reaches a lower test error. Unlike a random forest, boosting keeps fitting the training data as trees are added and eventually starts fitting noise. The number of trees is therefore chosen by early stopping: training stops when the validation loss stops improving.

- **XGBoost and LightGBM are fast, regularized versions of gradient boosting.**

    They use Newton steps for the leaf values, add penalties on the number of leaves and the size of their values, bin each feature into a histogram so that finding splits is fast, and handle missing values. LightGBM also grows each tree leaf by leaf, splitting whichever leaf lowers the loss most.

**Example:** on the moons, gradient boosting with depth-3 trees and a learning rate of 0.1 reaches its lowest test loss, 0.250, after 76 trees, and 89.5% test accuracy after 100 trees. With a learning rate of 0.5, the lowest test loss, 0.259, comes after only 7 trees, and the test loss then rises steadily as the model fits the training noise, while the training loss keeps falling. In the figure, the dashed lines are the training loss and the solid lines the test loss, and the best number of trees is where a solid line reaches its lowest point.

![Training and test logistic loss of gradient boosting against the number of trees, for learning rates 0.5 and 0.1](../assets/boosting-curve.png)

### 6. Bagging compared with boosting

![Decision boundaries on two moons of a fully grown tree, a random forest and gradient boosting](../assets/trees-boundaries.png)

| | Bagging and random forests | Boosting |
| --- | --- | --- |
| Trees | Deep, low bias and high variance | Shallow, high bias and low variance |
| Main effect | Reduces variance by averaging | Reduces bias by correcting errors in sequence |
| Training | Trees are independent, so they train in parallel | Each tree depends on the previous ones, so training is sequential |
| More trees | Never overfits, only stops improving | Eventually overfits, so it needs early stopping |
| Noisy labels | Robust | More sensitive, since it keeps fitting hard samples |
| Tuning | Works well with default settings | Needs the learning rate, number of trees and depth tuned |

- **Use a random forest as a robust baseline, and gradient boosting for the best accuracy.**

    A random forest gives good results with almost no tuning and is hard to overfit. Tuned gradient boosting is usually more accurate on tabular data and is the standard choice in practice, as the cross-topic question in the Phase 1 README discusses.

**In ML:** in robotics and autonomous driving, boosted trees are common for tabular problems around the learned perception and control stack, such as predicting failures from fleet logs, scoring the quality of collected data, or modelling the latency of a component from its configuration.

## Code

[`trees_ensembles.py`](../code/trees_ensembles.py) implements a decision tree from scratch, with Gini impurity for classification and variance for regression, a random forest built on it, and gradient boosting for regression and for binary classification, all in PyTorch. It contains its own tests.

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

The tests check the Gini impurity and entropy of a known node, check that the first split matches scikit-learn's for classification and regression, check that a depth-3 tree agrees with scikit-learn on at least 99% of the test samples, check that the forest beats a single deep tree, check that the boosting training loss decreases, check the worked boosting example of section 5, and check the formula for the variance of an average by simulation.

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
- Pruning grows a full tree and removes branches that do not improve the validation score enough, with the trade-off chosen by cross-validation.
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
- Fitting a tree to the negative gradient is one step of gradient descent on the predictions. XGBoost also uses the second derivative to set each leaf's value by a Newton step.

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

- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), chapter 8 on tree-based methods, a gentle first read.
- *The Elements of Statistical Learning* (Hastie, Tibshirani, Friedman), chapters 10, 15 and 16 on boosting, random forests and ensembles.
- [Breiman, *Random Forests*](https://doi.org/10.1023/A:1010933404324) (2001): the random forest and the out-of-bag error.
- [Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*](https://doi.org/10.1214/aos/1013203451) (2001): gradient boosting as gradient descent on the predictions.
- [Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754) (2016): second-order boosting with regularization.
- [scikit-learn user guide on decision trees](https://scikit-learn.org/stable/modules/tree.html) and [on ensembles](https://scikit-learn.org/stable/modules/ensemble.html).
