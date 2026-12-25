# Unsupervised learning: PCA, k-means and Gaussian mixtures

**Phase:** 1 · **Code:** [`unsupervised.py`](../code/unsupervised.py) · **Related:** [linear algebra](../../00-math/notes/linear-algebra.md), [probability](../../00-math/notes/probability.md), [evaluation](evaluation.md)

> [!NOTE]
> Unsupervised learning finds structure in data that has no labels. This note covers the three classical methods that interviews ask about most: PCA, which describes the data with fewer numbers; k-means, which groups the samples into clusters; and Gaussian mixtures, which model clusters of any shape with soft, probabilistic assignments. Each method is built up from a small worked example.

## Introduction

- **No labels:** the data is only a set of feature vectors, such as sensor readings or image embeddings, with no target to predict. The goal is to describe how the data is arranged.
- **Reducing dimensions:** PCA finds the few directions along which the data varies most, so each sample can be described by a few numbers instead of many.
- **Clustering:** k-means splits the samples into groups of nearby points, each represented by its center.
- **Modelling the data's density:** a Gaussian mixture describes the data as a sum of Gaussian blobs, which gives soft cluster assignments and a probability for any new point.

## Core

### 1. Principal component analysis (PCA)

**The idea.** Features are often redundant. In a correlated cloud of points, most of the variation lies along one direction, and knowing a point's position along that direction tells almost everything about it. PCA finds new axes, called principal components, ordered by how much of the data's variance lies along them. Keeping only the first few gives a shorter description of each sample that loses as little as possible.

![A correlated 2D cloud with its two principal directions, and the same cloud projected onto the first direction](../assets/pca-directions.png)

In the figure, the first principal component (PC1) carries 96% of the variance, and PC2, perpendicular to it, carries only 4%. Keeping only PC1 replaces each 2D point by one number, its position along the red line. Each point moves onto the line, and the short red segments show what is lost.

**How PCA is computed.**

1. Center the data: subtract the mean of each feature, so the cloud is centered on the origin.
2. Find the directions. The principal directions are the eigenvectors of the covariance matrix $\mathbf{C} = \mathbf{X}^\top \mathbf{X} / (n - 1)$ of the centered data $\mathbf{X}$, and the variance along each direction is its eigenvalue. In practice they are computed from the SVD of the centered data, $\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$: the columns of $\mathbf{V}$ are the directions, and the variances are $\sigma_j^2 / (n - 1)$ (see the [linear algebra](../../00-math/notes/linear-algebra.md) note).
3. Project: the new coordinates of a sample are $\mathbf{z} = \mathbf{V} _k^\top (\mathbf{x} - \boldsymbol{\mu})$, where $\mathbf{V} _k$ holds the first $k$ directions. To map back, $\hat{\mathbf{x}} = \boldsymbol{\mu} + \mathbf{V} _k \mathbf{z}$.

**Example:** take four points, $[1 \enspace 1]^\top$, $[2 \enspace 2]^\top$, $[3 \enspace 4]^\top$ and $[4 \enspace 3]^\top$. Their mean is $[2.5 \enspace 2.5]^\top$, and the covariance matrix of the centered points is:

$$
\mathbf{C} = \frac{1}{3} \begin{bmatrix} 5 & 4 \\ 4 & 5 \end{bmatrix}
$$

Its eigenvectors are $[1 \enspace 1]^\top / \sqrt{2}$, with eigenvalue 3, and $[1 \enspace -1]^\top / \sqrt{2}$, with eigenvalue $1/3$. PC1 points along the diagonal and keeps $3 / (3 + 1/3) = 0.9$, or 90%, of the variance. The four points get the PC1 coordinates $-2.12$, $-0.71$, $1.41$ and $1.41$. The last two points get the same coordinate: the difference between $[3 \enspace 4]^\top$ and $[4 \enspace 3]^\top$ lies entirely along PC2, which was dropped.

**Choosing the number of components.** The explained-variance ratio of component $j$ is its share of the total variance, $\lambda_j / \sum _i \lambda_i$. A common rule keeps the smallest $k$ whose cumulative share reaches 90% or 95%. Another looks for an elbow, where adding components stops helping much. When PCA feeds a model, $k$ can also be chosen by the model's validation score.

**Example:** the digits dataset has 8 × 8 images, so 64 pixel features. The first 10 components keep 74% of the variance, 21 components keep 90% and 29 keep 95%. The images on the right show one digit rebuilt from $k$ components: with 21 of the 64 numbers, the digit is already clear.

![Cumulative explained variance of the digits dataset, and one digit rebuilt from 2, 10, 21 and 64 components](../assets/pca-digits.png)

<details markdown="1">
<summary>Why the principal directions are the eigenvectors of the covariance matrix</summary>

1. The coordinate of a centered sample along a unit direction $\mathbf{w}$ is $\mathbf{w}^\top \mathbf{x}$, so the variance of the data along $\mathbf{w}$ is $\mathbf{w}^\top \mathbf{C} \mathbf{w}$.
2. PCA maximizes $\mathbf{w}^\top \mathbf{C} \mathbf{w}$ subject to $\mathbf{w}^\top \mathbf{w} = 1$. The Lagrangian is $\mathbf{w}^\top \mathbf{C} \mathbf{w} - \lambda (\mathbf{w}^\top \mathbf{w} - 1)$.
3. Setting its gradient to zero gives $\mathbf{C} \mathbf{w} = \lambda \mathbf{w}$, so $\mathbf{w}$ must be an eigenvector, and the variance along it is $\mathbf{w}^\top \mathbf{C} \mathbf{w} = \lambda$.
4. The largest variance comes from the eigenvector with the largest eigenvalue. The next component maximizes the variance among directions perpendicular to the first, which gives the eigenvector with the second-largest eigenvalue, and so on.
5. Maximizing the kept variance is the same as minimizing the reconstruction error. For each centered sample, $\lVert \mathbf{x} \rVert^2 = \lVert \mathbf{V} _k^\top \mathbf{x} \rVert^2 + \lVert \mathbf{x} - \mathbf{V} _k \mathbf{V} _k^\top \mathbf{x} \rVert^2$ by Pythagoras, and the left side is fixed. Keeping more of the first term leaves less of the second.

</details>

- **Standardize features measured in different units before PCA.**

    PCA follows variance, and variance depends on units. If width is in millimetres and mass in kilograms, the width numbers are far larger, and PC1 simply points along width. Scaling each feature to unit variance first lets all features count equally. Features that share a unit, such as the pixels of an image, are usually left as they are.

- **The principal components are uncorrelated.**

    In the new coordinates, the covariance matrix is diagonal, with the variances $\lambda_j$ on the diagonal. Dividing each coordinate by $\sqrt{\lambda_j}$ also gives every coordinate unit variance, which is called whitening.

- **PCA finds only linear structure and is sensitive to outliers.**

    PCA can only rotate and drop axes, so data that lies on a curve, such as a spiral, needs many components. Variance squares distances, so a few far-away points can pull the principal directions toward themselves.

- **PCA is for compression and preprocessing; t-SNE and UMAP are for visualization.**

    t-SNE and UMAP are nonlinear methods that place similar samples close together in 2D, which often shows clusters that PCA hides. Their axes and the distances between far-apart groups have no meaning, the result changes with the random seed, and t-SNE cannot map new points without rerunning. PCA is linear, deterministic and keeps meaningful axes, so it is the choice for reducing features before a model.

### 2. k-means clustering

**The idea.** k-means splits the data into $k$ clusters. Each cluster is represented by its center, and each sample belongs to the cluster with the nearest center. A good clustering keeps every sample close to its center, so k-means minimizes the sum of squared distances from the samples to their centers:

$$
J = \sum _{i=1}^{n} \lVert \mathbf{x} _i - \boldsymbol{\mu} _{c_i} \rVert^2
$$

where $c_i$ is the cluster of sample $i$ and $\boldsymbol{\mu} _{c_i}$ its center.

**The algorithm alternates between two simple steps.**

1. Choose $k$ starting centers.
2. Assignment step: assign each sample to its nearest center.
3. Update step: move each center to the mean of the samples assigned to it.
4. Repeat steps 2 and 3 until the assignments stop changing.

```mermaid
flowchart TD
    S["Choose k starting centers"] --> A["Assign each sample to its nearest center"]
    A --> U["Move each center to the mean of its samples"]
    U -->|"assignments changed"| A
    U -->|"no change"| E["Stop"]
```

**Example:** cluster the six 1D points 1, 2, 3, 10, 11 and 12 into $k = 2$ clusters, starting from the poor centers 1 and 2:

| Step | Centers | Clusters | Objective $J$ |
| --- | --- | --- | --- |
| Assign | 1 and 2 | $\lbrace 1 \rbrace$ and $\lbrace 2, 3, 10, 11, 12 \rbrace$ | $0 + (0 + 1 + 64 + 81 + 100) = 246$ |
| Update | 1 and $(2 + 3 + 10 + 11 + 12) / 5 = 7.6$ | $\lbrace 1 \rbrace$ and $\lbrace 2, 3, 10, 11, 12 \rbrace$ | 89.2 |
| Assign | 1 and 7.6 | $\lbrace 1, 2, 3 \rbrace$ and $\lbrace 10, 11, 12 \rbrace$ | 41.68 |
| Update | 2 and 11 | $\lbrace 1, 2, 3 \rbrace$ and $\lbrace 10, 11, 12 \rbrace$ | $1 + 0 + 1 + 1 + 0 + 1 = 4$ |
| Assign | 2 and 11 | no change, so stop | 4 |

Point 2 starts with the second center, but once that center moves to 7.6, points 2 and 3 are closer to the first center and switch clusters. Every step lowers the objective. The figure shows the same process on three 2D blobs, from a poor start to convergence after 6 iterations.

![k-means on three blobs: the start, the first two iterations and the converged clusters, with the objective of each](../assets/kmeans-steps.png)

- **The objective never increases, so k-means always stops, but possibly at a local minimum.**

    The assignment step lowers $J$ because each sample moves to a closer center. The update step lowers $J$ because the mean is the point with the smallest sum of squared distances to a set of samples. There are only finitely many ways to assign the samples, so the algorithm must stop. The result depends on the start, though: two centers that start in the same blob can end up splitting it, while another center covers two blobs. The usual fix is to run k-means from several starts and keep the result with the lowest $J$.

- **k-means++ spreads the starting centers out.**

    The first center is a random sample. Each next center is a sample chosen with probability proportional to its squared distance from the nearest center chosen so far, so far-away regions are likely to get a center. In the example, if the first center is 1, the squared distances to the other points are 1, 4, 81, 100 and 121, so the second center is one of 10, 11 or 12 with probability $302 / 307 \approx 0.98$. The poor start 1 and 2 becomes very unlikely.

- **Choose k with the elbow method or the silhouette score.**

    The objective always falls as $k$ grows, and reaches zero when every sample is its own cluster, so $k$ cannot be chosen by minimizing $J$. The elbow method plots $J$ against $k$ and picks the point where the decrease suddenly slows.

    The silhouette score measures how well each sample fits its own cluster compared with the nearest other cluster. For each sample, $a$ is its mean distance to the other samples in its own cluster, and $b$ is the smallest of its mean distances to the samples of each other cluster. Its silhouette is $s = (b - a) / \max(a, b)$, which lies between −1 and 1: close to 1 when the sample is much closer to its own cluster, close to 0 on a border between clusters, and negative when it is closer to another cluster. By convention, a sample that is alone in its cluster gets $s = 0$; otherwise it would score 1, and making every sample its own cluster would look perfect. The average over all samples rates the clustering, and the $k$ with the highest average is chosen.

    **Example:** for the six points with $k = 2$, the point 1 has $a = (1 + 2) / 2 = 1.5$ and $b = (9 + 10 + 11) / 3 = 10$, so $s = 8.5 / 10 = 0.85$, and the average over all six points is 0.85. With $k = 3$, splitting the right group into $\lbrace 10, 11 \rbrace$ and $\lbrace 12 \rbrace$ leaves 11 on a border and 12 alone, both with $s = 0$, and the average falls to 0.50, so the silhouette chooses $k = 2$.

- **k-means assumes round clusters of similar size.**

    The boundary between two clusters is the line halfway between their centers, perpendicular to the line joining them. Long, thin clusters are therefore cut across, and a small, tight cluster next to a large, spread-out one takes some of the large cluster's points. The figure shows both cases. Features must be on comparable scales, because distances mix them, and outliers pull the means toward themselves.

![Two failure modes of k-means: elongated clusters cut across, and clusters of different spreads split halfway between their centers](../assets/kmeans-failures.png)

### 3. Gaussian mixture models and EM

**The idea.** A Gaussian mixture model describes each cluster as a Gaussian blob with its own center, its own shape and its own share of the data. The data is imagined to be generated in two steps: first pick a component $k$ with probability $\pi_k$, then draw the sample from that component's Gaussian. The density of the data is then:

$$
p(\mathbf{x}) = \sum _{k=1}^{K} \pi_k \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu} _k, \boldsymbol{\Sigma} _k)
$$

where the weights $\pi_k$ sum to 1, $\boldsymbol{\mu} _k$ is the mean of component $k$, and the covariance $\boldsymbol{\Sigma} _k$ sets its shape: round, elongated, and in any orientation (see the [probability](../../00-math/notes/probability.md) note).

**Soft assignments.** Instead of a single cluster label, each sample gets a responsibility for each component: the probability that the component generated it. By Bayes' rule:

$$
r _{ik} = \frac{\pi_k \mathcal{N}(\mathbf{x} _i \mid \boldsymbol{\mu} _k, \boldsymbol{\Sigma} _k)}{\sum _j \pi_j \mathcal{N}(\mathbf{x} _i \mid \boldsymbol{\mu} _j, \boldsymbol{\Sigma} _j)}
$$

In words, the numerator is component $k$'s contribution to the density at $\mathbf{x} _i$, and the denominator is the total density $p(\mathbf{x} _i)$, so the responsibility is the fraction of the density at that point that comes from component $k$. In the terms of Bayes' rule, $\pi_k$ is the prior probability of component $k$, the Gaussian is the likelihood of the sample under it, and $r _{ik}$ is the posterior. The responsibilities of a sample sum to 1. A sample deep inside one blob has a responsibility close to 1 for it, while a sample between two blobs is shared.

![A two-component mixture fitted to seven 1D points: the weighted components and their sum, and the responsibilities along x](../assets/gmm-1d.png)

The figure shows a mixture of two Gaussians fitted to the seven points of the worked example below. On the left, the two shaded curves are the weighted components $\pi_k \mathcal{N}(x \mid \mu_k, \sigma_k^2)$, and the black curve, their sum, is $p(x)$. On the right, the responsibilities are the shaded curves' shares of the black curve. Near the left group, almost all the density comes from component 1, and near the right group from component 2. Around $x = 7$, where the two shaded curves cross, the responsibilities switch from one component to the other.

**Fitting means maximizing the likelihood.** The parameters are chosen to make the observed data as probable as possible, which means maximizing the log-likelihood $\log L = \sum _i \log p(\mathbf{x} _i)$ (see maximum likelihood in the [probability](../../00-math/notes/probability.md) note). For a single Gaussian, this has a closed-form answer: the sample mean and covariance. For a mixture, each $\log p(\mathbf{x} _i)$ is the log of a sum over the components. Setting the derivatives to zero gives equations in which each component's answer depends on the responsibilities, which in turn depend on all the parameters, so there is no closed-form solution. EM solves this by iterating.

**EM solves a chicken-and-egg problem.** If the component of every sample were known, each Gaussian could be fitted separately, with the mean and covariance of its own samples. If the Gaussians were known, the responsibilities would follow from the formula above. Expectation–maximization (EM) alternates between the two:

1. Start from initial parameters, usually from a k-means result.
2. E-step: compute the responsibilities $r _{ik}$ with the current parameters.
3. M-step: refit each component with a weighted version of the usual formulas for one Gaussian, in which every sample counts with its responsibility. The table below gives the formulas.
4. Repeat steps 2 and 3 until the log-likelihood stops improving.

| Quantity | One Gaussian fitted to its own $n$ samples | EM's M-step for component $k$ |
| --- | --- | --- |
| Number of samples | $n$ | $N_k = \sum _i r _{ik}$, the effective number |
| Weight | 1 | $\pi_k = N_k / n$ |
| Mean | $\frac{1}{n} \sum _i \mathbf{x} _i$ | $\frac{1}{N_k} \sum _i r _{ik} \mathbf{x} _i$ |
| Covariance | $\frac{1}{n} \sum _i (\mathbf{x} _i - \boldsymbol{\mu})(\mathbf{x} _i - \boldsymbol{\mu})^\top$ | $\frac{1}{N_k} \sum _i r _{ik} (\mathbf{x} _i - \boldsymbol{\mu} _k)(\mathbf{x} _i - \boldsymbol{\mu} _k)^\top$ |

If every responsibility were exactly 0 or 1, $N_k$ would be the number of samples in cluster $k$, and the new mean would be the plain mean of its samples, which is the k-means update step.

**Example:** take the seven 1D points 1, 2, 3, 6, 10, 11 and 12, and two components that start with means 2 and 11, variances 4 and equal weights. In the E-step, the point 6 lies 4 from the first mean and 5 from the second. The variances are equal, so the Gaussian densities are proportional to $e^{-(x - \mu)^2 / 8}$, and its responsibilities are:

$$
r_{6,1} = \frac{e^{-16/8}}{e^{-16/8} + e^{-25/8}} = \frac{0.135}{0.135 + 0.044} = 0.755
$$

All the responsibilities after this E-step are:

| Point | 1 | 2 | 3 | 6 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Responsibility of component 1 | 1.00 | 1.00 | 1.00 | 0.755 | 0.0004 | 0.00 | 0.00 |
| Responsibility of component 2 | 0.00 | 0.00 | 0.0004 | 0.245 | 1.00 | 1.00 | 1.00 |

In the M-step, component 1 has $N_1 = 3.755$ effective samples and component 2 has $N_2 = 3.245$, so the new weights are 0.536 and 0.464. The new means are 2.81 and 10.62: the point 6 pulls the first mean up with weight 0.755 and the second mean down with weight 0.245. The new variances are 3.11 and 2.37. k-means would instead give the point 6 entirely to the nearer center.

**Example:** on three long, thin, parallel clusters, k-means cuts across them, while a Gaussian mixture with full covariances fits one ellipse to each cluster and recovers more than 98% of the true labels. EM converges in 39 iterations.

![k-means and a Gaussian mixture on three elongated clusters, with the mixture's 2-standard-deviation ellipses](../assets/gmm-vs-kmeans.png)

**Using a fitted mixture.** A new point's cluster is the component with the largest responsibility, and the responsibilities also say how certain that choice is. The density $p(\mathbf{x})$ itself flags unusual points: a point far from every component has a very low density, so a threshold on $p(\mathbf{x})$ detects outliers. New samples can be drawn with the two-step story from the start of this section: pick a component with probability $\pi_k$, then draw from its Gaussian.

<details markdown="1">
<summary>Why each EM iteration never lowers the likelihood</summary>

1. For any distribution $q(k)$ over the components, the log-likelihood of a sample splits into two parts. Bayes' rule, $p(\mathbf{x}, k) = p(k \mid \mathbf{x}) p(\mathbf{x})$, gives $\log p(\mathbf{x}) = \log p(\mathbf{x}, k) - \log p(k \mid \mathbf{x})$ for every $k$. Averaging this over $k$ with the weights $q(k)$, which sum to 1, and then adding and subtracting $\sum _k q(k) \log q(k)$ gives:

    $$\log p(\mathbf{x}) = \sum _k q(k) \log \frac{p(\mathbf{x}, k)}{q(k)} + \sum _k q(k) \log \frac{q(k)}{p(k \mid \mathbf{x})}$$

    The second sum is the KL divergence $\text{KL}\big(q(k) \enspace \Vert \enspace p(k \mid \mathbf{x})\big)$.

2. The KL divergence is never negative, so the first part, called the evidence lower bound, is never above $\log p(\mathbf{x})$.

3. The E-step sets $q(k) = p(k \mid \mathbf{x})$, the responsibilities. The KL divergence becomes zero, so the bound touches the log-likelihood.

4. The M-step keeps $q$ fixed and chooses the new parameters $\theta'$ that maximize the bound. The old parameters $\theta$ were one of the candidates, so the bound cannot fall. The log-likelihood is at least the bound for any parameters, by point 2. Together, with the equality from point 3:

    $$\log L(\theta') \ge \text{ELBO}(q, \theta') \ge \text{ELBO}(q, \theta) = \log L(\theta)$$

    After the M-step, $q$ is no longer the posterior under $\theta'$, so the KL gap reopens and the log-likelihood can rise by more than the bound; the next E-step closes the gap again. The M-step works on the bound instead of the log-likelihood because of where the log sits. The log-likelihood has the log outside the sum over components:

    $$\log L(\theta) = \sum _i \log \sum _k \pi_k \mathcal{N}(\mathbf{x} _i \mid \boldsymbol{\mu} _k, \boldsymbol{\Sigma} _k)$$

    The bound, with $q$ fixed, has the log inside the sum:

    $$\text{ELBO}(q, \theta) = \sum _i \sum _k q _{ik} \big( \log \pi_k + \log \mathcal{N}(\mathbf{x} _i \mid \boldsymbol{\mu} _k, \boldsymbol{\Sigma} _k) \big) - \sum _i \sum _k q _{ik} \log q _{ik}$$

    In the bound, each component's parameters appear only in its own terms, so they can be found separately in closed form, as in the M-step table; the last sum does not depend on the parameters. In the log-likelihood, the log of a sum ties all the components together, so there is no closed-form maximum.

</details>

- **EM never lowers the likelihood, but it can stop at a local optimum or too early.**

    The result depends on the starting parameters, so EM is usually started from k-means and run from several starts. The stopping tolerance also matters. EM stops when one iteration raises the average log-likelihood by less than the tolerance:

    $$\frac{\log L _{\text{new}} - \log L _{\text{old}}}{n} < \text{tol}$$

    It also stops after a maximum number of iterations, 100 by default in scikit-learn. Dividing by the number of samples $n$ lets the same tolerance work for any dataset size. A small gain does not always mean the end, though: EM can pass through a slow stretch and then climb much further. On the elongated clusters, scikit-learn with its default tolerance of $10^{-3}$ stops after 8 iterations, at an average log-likelihood of $-4.38$. With a tolerance of $10^{-10}$, it continues for 165 iterations and reaches $-3.79$, a much better fit, which this note's code also reaches.

- **k-means is the limit of EM with round, equal, shrinking clusters.**

    Give every component the same weight and the same round covariance $\sigma^2 \mathbf{I}$, and let $\sigma$ shrink toward zero. The responsibility of the nearest mean then tends to 1 and all others to 0, so the E-step becomes the k-means assignment step and the M-step becomes the k-means update step. k-means is therefore EM with hard assignments, which explains why it prefers round clusters of similar size.

- **A component can collapse onto a single point, so a small value is added to the covariance.**

    If one component's mean sits exactly on one sample and its variance shrinks toward zero, its density at that sample grows without limit, and so does the likelihood. This is a useless solution. Adding a small value, such as $10^{-6}$, to the diagonal of every covariance prevents it.

- **Choose the number of components with the Bayesian information criterion.**

    The likelihood always rises with more components, so it cannot choose $K$ alone. The Bayesian information criterion, $\text{BIC} = -2 \log L + m \log n$, adds a penalty for the number of free parameters $m$, where $\log L$ is the log-likelihood of the fitted mixture and $n$ the number of samples, and the $K$ with the lowest BIC is chosen. Full covariances have $d(d + 1)/2$ parameters per component, so in high dimensions diagonal or shared covariances are often used instead.

### 4. k-means compared with Gaussian mixtures

| | k-means | Gaussian mixture |
| --- | --- | --- |
| Assignment | Hard: one cluster per sample | Soft: a probability for each component |
| Cluster shape | Round, of similar size | Ellipses of any size and orientation |
| Parameters per cluster | A center, $d$ numbers | A weight, a mean and a covariance, up to $1 + d + d(d + 1)/2$ numbers |
| Output | Cluster labels | Responsibilities and a density $p(\mathbf{x})$ for any point |
| Fitting | Fast and simple | Slower, needs a covariance regularizer |
| Relation | Hard-assignment limit of EM | General model, usually started from k-means |

- **Use k-means for fast, scalable clustering, and a Gaussian mixture when clusters differ in shape or probabilities are needed.**

    k-means is the usual first choice and scales to millions of samples. A Gaussian mixture costs more, but it handles elongated and unequal clusters, says how certain each assignment is, and gives a density that can flag unusual samples, since an outlier has a low $p(\mathbf{x})$.

**In ML:** in robotics, PCA compresses high-dimensional sensor features and is used to visualize learned embeddings. k-means builds codebooks that turn continuous values into discrete tokens; Behavior Transformers, for example, cluster robot actions with k-means into bins. Gaussian mixtures appear as policy heads in behavior cloning, where a network outputs the weights, means and covariances of a mixture so that it can represent several valid actions for the same situation.

## Code

[`unsupervised.py`](../code/unsupervised.py) implements PCA through the SVD, k-means with k-means++ starts, and EM for Gaussian mixtures with full covariances, all in PyTorch. It contains its own tests.

```bash
uv run python 01-classical-ml/code/unsupervised.py   # add --save to rewrite the figures
uv run pytest 01-classical-ml
```

One EM iteration is an E-step and an M-step:

```python
log_joint = dist.log_prob(X.unsqueeze(1)) + weights.log()      # log pi_k N(x_i | mu_k, Sigma_k)
resp = (log_joint - torch.logsumexp(log_joint, 1, keepdim=True)).exp()   # E-step
nk = resp.sum(0)
weights, means = nk / len(X), resp.T @ X / nk[:, None]                # M-step
```

The tests check the PCA worked example and that the principal directions and explained variance match scikit-learn's on the digits, check the k-means worked example and that the k-means objective never increases and matches scikit-learn's, check that the EM log-likelihood never decreases and matches scikit-learn's with a tight tolerance, check the EM worked example of section 3, and check that a small shared variance makes the Gaussian mixture's assignments as hard as k-means.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. -->

<details markdown="1">
<summary>How does PCA work, and how is it related to the SVD?</summary>

**PCA centers the data and finds the directions of largest variance, which are the eigenvectors of the covariance matrix and the right singular vectors of the centered data.**

- With the centered data $\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$, the covariance is $\mathbf{X}^\top \mathbf{X} / (n - 1) = \mathbf{V} \boldsymbol{\Sigma}^2 \mathbf{V}^\top / (n - 1)$, so the columns of $\mathbf{V}$ are the principal directions and the variances are $\sigma_j^2 / (n - 1)$.
- The SVD is preferred because it avoids forming $\mathbf{X}^\top \mathbf{X}$, which squares the condition number.
- The projection onto the first $k$ directions keeps the most variance and, equivalently, gives the smallest reconstruction error of any linear projection onto $k$ dimensions.

</details>

<details markdown="1">
<summary>How do you choose the number of principal components?</summary>

**Keep the smallest number of components whose cumulative explained variance reaches a target such as 90% or 95%, or choose it by the downstream model's validation score.**

- The explained-variance ratio of component $j$ is $\lambda_j / \sum _i \lambda_i$.
- An elbow in the plot of explained variance against the number of components is another guide.
- On the 64-pixel digits, 21 components keep 90% of the variance.

</details>

<details markdown="1">
<summary>Why should features be standardized before PCA, and when should they not be?</summary>

**PCA follows variance, which depends on units, so features in different units must be scaled to unit variance, or the feature with the largest numbers dominates.**

- A feature in millimetres has a variance a million times larger than the same feature in metres, so it would take over PC1.
- Features that share a unit and scale, such as image pixels, are usually only centered, because their relative variances carry information.

</details>

<details markdown="1">
<summary>How do PCA and t-SNE differ?</summary>

**PCA is a linear, deterministic projection that keeps global structure and meaningful axes; t-SNE is a nonlinear, stochastic embedding for visualization that keeps only local neighborhoods.**

- PCA can project new samples and is used to compress features before a model.
- t-SNE places similar samples close together in 2D, often revealing clusters, but distances between clusters and cluster sizes are not meaningful.
- t-SNE results change with the seed and its perplexity setting, and new points require rerunning it. UMAP is similar but faster and can map new points.

</details>

<details markdown="1">
<summary>How does k-means work, and why does it converge?</summary>

**It alternates between assigning each sample to the nearest center and moving each center to the mean of its samples; both steps lower the sum of squared distances, so it must stop.**

- The objective is $J = \sum _i \lVert \mathbf{x} _i - \boldsymbol{\mu} _{c_i} \rVert^2$.
- The mean minimizes the sum of squared distances to a set of points, so the update step cannot raise $J$, and reassignment to a closer center cannot either.
- There are finitely many assignments, so it stops, but only at a local minimum that depends on the start. Several restarts with k-means++ starts are used in practice.

</details>

<details markdown="1">
<summary>What are the failure modes of k-means, and how do you choose k?</summary>

**k-means assumes round clusters of similar size and spread, so it splits elongated clusters, misplaces boundaries between unequal clusters, and is affected by feature scale and outliers.**

- Boundaries lie halfway between centers, so cluster shape and spread are ignored.
- Features should be standardized, and outliers can be handled with k-medoids, which uses actual samples as centers.
- The objective always falls with $k$, so $k$ is chosen with the elbow method, the silhouette score, or the needs of the application.

</details>

<details markdown="1">
<summary>How does EM fit a Gaussian mixture model?</summary>

**The E-step computes each sample's responsibilities from the current Gaussians, and the M-step refits each Gaussian's weight, mean and covariance as a responsibility-weighted average.**

- The responsibility is $r _{ik} = \pi_k \mathcal{N}(\mathbf{x} _i \mid \boldsymbol{\mu} _k, \boldsymbol{\Sigma} _k) / \sum _j \pi_j \mathcal{N}(\mathbf{x} _i \mid \boldsymbol{\mu} _j, \boldsymbol{\Sigma} _j)$, by Bayes' rule.
- With $N_k = \sum _i r _{ik}$, the M-step sets $\pi_k = N_k / n$, $\boldsymbol{\mu} _k = \sum _i r _{ik} \mathbf{x} _i / N_k$, and the weighted covariance.
- Each iteration never lowers the likelihood, because the E-step makes a lower bound tight and the M-step raises the bound. EM is started from k-means and run from several starts, because it finds only a local optimum.
- A small value is added to each covariance, because a component collapsing onto one point would make the likelihood unbounded.

</details>

<details markdown="1">
<summary>How is k-means related to a Gaussian mixture model?</summary>

**k-means is EM for a Gaussian mixture with equal weights and a shared round covariance whose variance shrinks to zero, which turns soft responsibilities into hard assignments.**

- As $\sigma \to 0$, the responsibility of the nearest mean tends to 1, so the E-step becomes the assignment step and the M-step becomes the mean update.
- This is why k-means prefers round clusters of similar size, while a full-covariance mixture fits ellipses of any shape.
- A mixture also gives the probability of each assignment and a density $p(\mathbf{x})$, which can be used to detect outliers.

</details>

## References

- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), chapter 12 on unsupervised learning, a gentle first read.
- *Pattern Recognition and Machine Learning* (Bishop), chapter 9 on k-means, mixtures and EM, and chapter 12 on PCA.
- [Shlens, *A Tutorial on Principal Component Analysis*](https://arxiv.org/abs/1404.1100) (2014): PCA and its link to the SVD, step by step.
- [Arthur and Vassilvitskii, *k-means++: The Advantages of Careful Seeding*](https://dl.acm.org/doi/10.5555/1283383.1283494) (2007): the k-means++ initialization.
- [van der Maaten and Hinton, *Visualizing Data using t-SNE*](https://www.jmlr.org/papers/v9/vandermaaten08a.html) (2008): the t-SNE method.
- [scikit-learn user guide on clustering](https://scikit-learn.org/stable/modules/clustering.html), [on PCA](https://scikit-learn.org/stable/modules/decomposition.html) and [on Gaussian mixtures](https://scikit-learn.org/stable/modules/mixture.html).
