# Probability

**Phase:** 0 · **Related:** [linear algebra](linear-algebra.md), [optimization](optimization.md), [linear regression](../../01-classical-ml/notes/linear-regression.md)

> [!NOTE]
> Most loss functions in machine learning come from a probabilistic model of the data. This note covers expectation and covariance, Bayes' rule, the Gaussian distribution, maximum likelihood and MAP estimation, and entropy, cross-entropy and KL divergence.

## Introduction

- **A probability distribution** assigns a probability to every possible value of a random variable: a probability mass function for discrete values, a density for continuous ones.
- **Data:** training samples are usually assumed to be independent and identically distributed (i.i.d.), drawn from an unknown data distribution.
- **Model:** a model defines a distribution $p(y \mid \mathbf{x}; \theta)$ over outputs, and training chooses the parameters $\theta$ that make the observed data most probable.
- **Losses:** mean squared error assumes Gaussian noise, cross-entropy is the negative log-likelihood of a categorical model, and weight regularization is a prior on the parameters.

## Core

### 1. Expectation, variance and covariance

| Quantity | Formula | Meaning |
| --- | --- | --- |
| Expectation | $\mathbb{E}[x] = \sum_x x p(x)$ | Average value under the distribution |
| Variance | $\text{Var}[x] = \mathbb{E}[(x - \mathbb{E}[x])^2] = \mathbb{E}[x^2] - \mathbb{E}[x]^2$ | Average squared deviation from the mean |
| Covariance | $\text{Cov}[x, y] = \mathbb{E}[(x - \mathbb{E}[x])(y - \mathbb{E}[y])]$ | How two variables vary together |
| Covariance matrix | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x} - \boldsymbol{\mu})(\mathbf{x} - \boldsymbol{\mu})^\top]$ | All pairwise covariances; symmetric and PSD (see [linear algebra](linear-algebra.md)) |

For continuous variables, the sums become integrals over the density.

- **Expectation is linear, even for dependent variables, but variance is not.**

    $\mathbb{E}[ax + by] = a\mathbb{E}[x] + b\mathbb{E}[y]$ holds for any $x$ and $y$. For variance, $\text{Var}[x + y] = \text{Var}[x] + \text{Var}[y] + 2\text{Cov}[x, y]$, so variances add only when the covariance is zero.

- **Independent variables have zero covariance, but zero covariance does not imply independence.**

    Covariance measures only linear dependence. For example, if $x$ is uniform on $[-1, 1]$ and $y = x^2$, then $\text{Cov}[x, y] = 0$, although $y$ is completely determined by $x$. The covariance is zero because $y$ rises with $x$ on the right half and falls on the left half, so the two effects cancel. For jointly Gaussian variables, however, zero covariance does imply independence.

- **The average of $n$ independent samples with variance $\sigma^2$ has variance $\sigma^2 / n$.**

    Scaling a variable by $1/n$ multiplies its variance by $1/n^2$, and the variances of the $n$ independent samples add to $n\sigma^2$, which gives $\sigma^2 / n$. The standard deviation therefore falls only as $1 / \sqrt{n}$: four times as many samples halve the noise. If the samples are positively correlated, the covariance terms do not vanish and the variance falls more slowly.

**In ML:** by linearity of expectation, a mini-batch gradient is an unbiased estimate of the full gradient, and by the result above, its variance is $\sigma^2 / B$ for a batch of size $B$ (see [optimization](optimization.md)). PCA produces uncorrelated features, which are not necessarily independent.

### 2. Bayes' rule

Bayes' rule updates a prior belief about the parameters $\theta$ with the evidence from the data $\mathcal{D}$:

$$
\underbrace{p(\theta \mid \mathcal{D})} _{\text{posterior}} = \frac{\overbrace{p(\mathcal{D} \mid \theta)}^{\text{likelihood}} \enspace \overbrace{p(\theta)}^{\text{prior}}}{\underbrace{p(\mathcal{D})} _{\text{evidence}}}
$$

- **The evidence does not depend on $\theta$, so for estimation the posterior is proportional to the likelihood times the prior.**

    The evidence $p(\mathcal{D})$ only normalizes the posterior. It is needed to compare models, but not to find the best parameters of one model.

- **The likelihood is not a probability distribution over $\theta$.**

    $p(\mathcal{D} \mid \theta)$ is a distribution over the data for a fixed $\theta$. As a function of $\theta$, it does not sum or integrate to one.

**Example:** a condition affects 1% of people, which is the prior. A test detects it in 90% of affected people, which is the likelihood, and wrongly flags 5% of healthy people as positive. These two rates are separate: the 10% of affected people that the test misses are false negatives, while the 5% of healthy people it flags are false positives. The probability of the condition after a positive result is

$$P(\text{condition} \mid +) = \frac{0.90 \times 0.01}{0.90 \times 0.01 + 0.05 \times 0.99} \approx 0.15$$

The denominator is the evidence: the total probability of a positive result, from both groups. In counts, out of 10,000 people, 90 of the 100 affected people test positive, but so do 495 of the 9,900 healthy people. Only 90 of the 585 positive results, about 15%, are correct.

**In ML:** a Kalman filter applies Bayes' rule at every step: the predicted state is the prior, the measurement gives the likelihood, and the updated state is the posterior.

### 3. Gaussian distribution

The Gaussian distribution in $d$ dimensions, with mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$, is

$$
\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{\sqrt{(2\pi)^d \det(\boldsymbol{\Sigma})}} \exp\left(-\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)
$$

- **The density is constant on ellipses whose axes are the eigenvectors of $\boldsymbol{\Sigma}$.**

    The exponent contains the squared Mahalanobis distance $(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})$. The length of each axis of the ellipse is proportional to the square root of the corresponding eigenvalue.

- **A linear transformation of a Gaussian is Gaussian.**

    If $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, then $\mathbf{A}\mathbf{x} + \mathbf{b} \sim \mathcal{N}(\mathbf{A}\boldsymbol{\mu} + \mathbf{b}, \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top)$.

- **Marginalizing or conditioning a joint Gaussian gives a Gaussian.**

    This keeps every step of a Kalman filter Gaussian, so the filter only needs to track a mean and a covariance.

- **Sums of many small independent effects tend to a Gaussian.**

    This is the central limit theorem, and it is the usual reason for modelling noise as Gaussian.

**In ML:** Gaussian noise leads to the squared-error loss (section 4). VAEs use $\mathcal{N}(\mathbf{0}, \mathbf{I})$ as the prior over latent variables, and diffusion models add Gaussian noise step by step.

### 4. Maximum likelihood estimation (MLE)

Maximum likelihood chooses the parameters that make the observed data most probable:

$$
\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_i \log p(x_i \mid \theta)
$$

- **Samples are assumed i.i.d., so the likelihood is a product and its logarithm is a sum.**

    The logarithm keeps the same maximum, turns the product into a sum that is easy to differentiate and to average over mini-batches, and avoids the underflow of a product of many small probabilities. Consecutive frames of sequential data are not independent, so treating them as i.i.d. makes the model overconfident.

- **Each common loss is the negative log-likelihood of the label under an assumed probability distribution.**

    The network's output is read as the parameters of a distribution over the label, and maximum likelihood minimizes $-\log p(y \mid \mathbf{x})$ for each sample. Gaussian noise gives mean squared error, Laplace noise gives mean absolute error, a Bernoulli label gives binary cross-entropy, and a categorical label gives cross-entropy.

<details markdown="1">
<summary>Negative log-likelihood of each loss, and what the choice assumes</summary>

The output is the mean of a Gaussian in regression, or the class probabilities in classification. Writing out $-\log p(y \mid \mathbf{x})$ for each distribution gives the standard losses. Additive constants and fixed scale factors do not change the minimizing parameters, so they are dropped.

| Model for the label | Negative log-likelihood of one sample | Loss |
| --- | --- | --- |
| Gaussian with fixed variance $\sigma^2$ | $(y - \hat{y})^2 / (2\sigma^2)$ plus a constant | Mean squared error |
| Laplace with fixed scale $b$ | $\lvert y - \hat{y} \rvert / b$ plus a constant | Mean absolute error |
| Bernoulli with probability $\hat{p}$ | $-[y \log \hat{p} + (1 - y) \log (1 - \hat{p})]$ | Binary cross-entropy |
| Categorical with probabilities $\hat{\mathbf{p}}$ | $-\log \hat{p} _y$, the log-probability of the true class | Cross-entropy |

The choice of loss is therefore an assumption about the noise in the labels. The light tails of the Gaussian make large errors very unlikely, so MSE reacts strongly to outliers. The heavier tails of the Laplace distribution make MAE more robust.

</details>

- **Compute the log-probabilities from the logits with log-softmax, not as the logarithm of the softmax.**

    Computing $\log \hat{p}_k$ in two steps fails: a large logit makes $e^{z_k}$ overflow to infinity, which gives `nan`, and a very small probability rounds to zero, which gives $\log 0 = -\infty$. Subtracting the largest logit $m = \max_j z_j$ and taking the logarithm directly avoids both. In PyTorch, pass the logits directly to `F.cross_entropy`, or `nn.BCEWithLogitsLoss` for binary labels, and do not apply a softmax or sigmoid first.

<details markdown="1">
<summary>The stable formula, why it works, and an example</summary>

The logits $\mathbf{z}$ are the raw outputs of the last layer, and the softmax turns them into probabilities, $\hat{p}_k = e^{z_k} / \sum_j e^{z_j}$. The softmax does not change when the same constant is subtracted from every logit, so

$$\log \hat{p}_k = z_k - m - \log \sum_j e^{z_j - m}$$

After the shift, the largest exponent is $e^0 = 1$. Nothing overflows, and the sum is at least 1, so its logarithm is always defined. Both PyTorch functions compute this stable form internally. For example, $\mathbf{z} = [1000 \enspace 1001 \enspace 1002]^\top$ gives `nan` with the naive formula, but the log-probabilities $[-2.408 \enspace -1.408 \enspace -0.408]^\top$ with the stable one.

</details>

- **The maximum-likelihood estimate of a Gaussian's mean is unbiased, but the estimate of its variance is biased.**

    The estimates are the sample mean $\hat{\mu} = \frac{1}{n} \sum_i x_i$ and the sample variance $\hat{\sigma}^2 = \frac{1}{n} \sum_i (x_i - \hat{\mu})^2$. An estimate is unbiased when its expected value equals the true value. By linearity of expectation, $\mathbb{E}[\hat{\mu}] = \mu$, but $\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n} \sigma^2$, which is $0.8\sigma^2$ for $n = 5$. Dividing by $n - 1$ instead of $n$ (Bessel's correction) removes the bias. In PyTorch, `torch.var` divides by $n - 1$ by default; `correction=0` gives the maximum-likelihood estimate.

<details markdown="1">
<summary>Why the variance estimate is biased, with its derivation</summary>

The variance estimate measures deviations from the sample mean instead of the true mean $\mu$. The sample mean is the point that minimizes the sum of squared deviations for this data, so the deviations from it are smaller than the deviations from the true mean, and the estimate is too small on average. The difference is negligible for large datasets, but it matters for statistics computed over small batches.

1. Expanding the square gives $\sum_i (x_i - \hat{\mu})^2 = \sum_i x_i^2 - n\hat{\mu}^2$.
2. Each sample has $\mathbb{E}[x_i^2] = \sigma^2 + \mu^2$. The sample mean has variance $\sigma^2 / n$ (section 1), so $\mathbb{E}[\hat{\mu}^2] = \sigma^2 / n + \mu^2$.
3. Therefore the expected sum is $n(\sigma^2 + \mu^2) - n(\sigma^2 / n + \mu^2) = (n - 1)\sigma^2$, and dividing by $n$ gives $\frac{n-1}{n} \sigma^2$.

</details>

**In ML:** every classification loss, including next-token prediction in language models, is a cross-entropy. Behaviour cloning trains a policy by maximizing the likelihood of the demonstrated actions.

### 5. Maximum a posteriori estimation (MAP)

MAP chooses the parameters with the highest posterior probability. Taking the logarithm of Bayes' rule and dropping the evidence, which does not depend on $\theta$, adds the log-prior to the log-likelihood:

$$
\hat{\theta}_{\text{MAP}} = \arg\max_\theta \Big[ \sum_i \log p(x_i \mid \theta) + \log p(\theta) \Big]
$$

- **A Gaussian prior on the weights gives L2 regularization, with $\lambda = \sigma^2 / \tau^2$.**

    Here $\sigma^2$ is the noise variance and $\tau^2$ is the prior variance, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$. A narrow prior, meaning a small $\tau^2$, expresses a strong belief that the weights are small, and therefore gives a large $\lambda$. This value of $\lambda$ applies when the loss is the sum of squared errors. If the loss is the mean instead, dividing the whole objective by $n$ does not change its minimum, so the same prior corresponds to $\lambda = \sigma^2 / (n\tau^2)$.

<details markdown="1">
<summary>Derivation of ridge regression from MAP</summary>

1. With Gaussian noise, the log-likelihood of linear regression is $-\frac{1}{2\sigma^2} \sum_i (y_i - \mathbf{x}_i^\top \mathbf{w})^2$ plus a constant.
2. The log of the Gaussian prior is $-\frac{1}{2\tau^2} \lVert \mathbf{w} \rVert^2$ plus a constant.
3. Multiplying the sum of the two by $-2\sigma^2$ turns the maximization into a minimization and gives the ridge objective:

$$\min_{\mathbf{w}} \sum_i (y_i - \mathbf{x}_i^\top \mathbf{w})^2 + \frac{\sigma^2}{\tau^2} \lVert \mathbf{w} \rVert^2$$

</details>

- **A Laplace prior on the weights gives L1 regularization, which sets some weights to exactly zero.**

    A Laplace prior with scale $b$ has $\log p(\mathbf{w}) = -\lVert \mathbf{w} \rVert_1 / b$ plus a constant, which gives L1 regularization with $\lambda = 2\sigma^2 / b$. The gradient of the L1 penalty has the same size, $\lambda$, however small a weight is, so it can push a weight all the way to zero. The gradient of the L2 penalty, $2\lambda w$, shrinks as the weight shrinks, so L2 makes weights small but rarely exactly zero.

- **As the amount of data grows, MAP approaches MLE.**

    The log-likelihood is a sum over the samples and grows with the dataset, while the log-prior stays fixed. The prior therefore matters most when the data is scarce.

**In ML:** weight decay is a Gaussian prior on the weights. MAP keeps only the peak of the posterior; full Bayesian methods keep the whole posterior and use it to express uncertainty.

### 6. Entropy, cross-entropy and KL divergence

The surprise of an outcome with probability $q(x)$ is $-\log q(x)$: a rare outcome is more surprising than a common one. Each quantity below is an average surprise.

| Quantity | Formula | Meaning |
| --- | --- | --- |
| Entropy | $H(p) = -\sum_x p(x) \log p(x)$ | Uncertainty of $p$: zero for a certain outcome, largest for a uniform distribution |
| Cross-entropy | $H(p, q) = -\sum_x p(x) \log q(x)$ | Average surprise of the model $q$ on data from $p$ |
| KL divergence | $D_{\mathrm{KL}}(p \parallel q) = \sum_x p(x) \log \frac{p(x)}{q(x)}$ | Extra surprise from using $q$ instead of $p$ |

With the natural logarithm, these quantities are measured in nats; with $\log_2$, they are measured in bits. The entropy of a distribution over $K$ outcomes lies between 0 and $\log K$. For example, a fair coin has an entropy of $\log 2 \approx 0.693$ nats, which is 1 bit.

> [!IMPORTANT]
> $H(p, q) = H(p) + D_{\mathrm{KL}}(p \parallel q)$, and $H(p)$ does not depend on the model. Minimizing cross-entropy, minimizing KL divergence and maximizing likelihood therefore give the same parameters.

- **KL divergence is never negative, and it is zero only when $q = p$.**

    This is Gibbs' inequality. It also means that the lowest possible cross-entropy is $H(p)$, not zero. With one-hot labels, $H(p) = 0$. Label smoothing mixes the one-hot labels with a uniform distribution, so $H(p)$, and therefore the lowest possible loss, is above zero.

- **KL divergence is not symmetric, so it is not a distance.**

    In general, $D_{\mathrm{KL}}(p \parallel q) \neq D_{\mathrm{KL}}(q \parallel p)$. Forward KL, $D_{\mathrm{KL}}(p \parallel q)$, is mode-covering and is minimized by maximum likelihood. Reverse KL, $D_{\mathrm{KL}}(q \parallel p)$, is mode-seeking and is used in variational inference.

<details markdown="1">
<summary>Forward and reverse KL compared</summary>

| Direction | Average taken over | Behaviour | Used in |
| --- | --- | --- | --- |
| Forward, $D_{\mathrm{KL}}(p \parallel q)$ | The data distribution $p$ | Mode-covering: $q$ spreads to cover every region where $p$ has mass | Maximum likelihood training |
| Reverse, $D_{\mathrm{KL}}(q \parallel p)$ | The model distribution $q$ | Mode-seeking: $q$ concentrates on one region of $p$ | Variational inference, VAEs, the KL penalty in RLHF |

For example, a single Gaussian fitted to data with two peaks covers both peaks under forward KL, and locks onto one peak under reverse KL.

</details>

**Example:** for $\mathbf{p} = [0.7 \enspace 0.2 \enspace 0.1]^\top$ and $\mathbf{q} = [0.4 \enspace 0.4 \enspace 0.2]^\top$, the entropy is $H(p) = 0.802$ nats and the cross-entropy is $H(p, q) = 0.986$ nats. Their difference is $D_{\mathrm{KL}}(p \parallel q) = 0.184$, while $D_{\mathrm{KL}}(q \parallel p) = 0.192$.

**In ML:** the VAE objective contains a KL term, RLHF and DPO keep the fine-tuned model close to a reference model with a KL penalty, and knowledge distillation minimizes the KL divergence between the teacher's and the student's outputs.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>Are uncorrelated random variables independent?</summary>

**No: zero covariance rules out only a linear relationship, while independence rules out every relationship.**

- Independence implies zero covariance, because $\mathbb{E}[xy] = \mathbb{E}[x]\mathbb{E}[y]$ for independent variables.
- The converse fails: if $x$ is uniform on $[-1, 1]$ and $y = x^2$, then $\text{Cov}[x, y] = \mathbb{E}[x^3] = 0$, although $y$ is determined by $x$.
- For jointly Gaussian variables, zero covariance does imply independence.

</details>

<details markdown="1">
<summary>Explain Bayes' rule with a concrete example.</summary>

**The posterior combines the prior with the evidence, so a rare condition stays unlikely even after a positive test.**

- Take a test with 90% detection and 5% false positives, for a condition that affects 1% of people.

$$P(\text{condition} \mid +) = \frac{0.90 \times 0.01}{0.90 \times 0.01 + 0.05 \times 0.99} \approx 0.15$$

- Only about 15% of positive results are correct, because the false positives from the large healthy group outnumber the true positives. Sensor fusion uses the same reasoning to combine a prior estimate with a noisy measurement.

</details>

<details markdown="1">
<summary>Why does minimizing mean squared error correspond to maximum likelihood?</summary>

**Mean squared error is the negative log-likelihood when the label has Gaussian noise with a fixed variance.**

- With $y = \hat{y} + \epsilon$ and $\epsilon \sim \mathcal{N}(0, \sigma^2)$, the log-likelihood of one sample is $-(y - \hat{y})^2 / (2\sigma^2)$ plus a constant.
- Summing over independent samples and dropping the constants leaves the sum of squared errors, so both objectives have the same minimum.
- Laplace noise gives the absolute error instead, which is less sensitive to outliers.

</details>

<details markdown="1">
<summary>Derive cross-entropy loss from maximum likelihood.</summary>

**Cross-entropy is the negative log-likelihood of labels modelled as Bernoulli or categorical variables.**

- The probability of one binary label is $\hat{p}_i^{y_i} (1 - \hat{p}_i)^{1 - y_i}$, which equals $\hat{p}_i$ for label 1 and $1 - \hat{p}_i$ for label 0.
- For independent samples, the likelihood is the product, and its negative logarithm is the sum $-\sum_i [y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i)]$.
- With $K$ classes and a softmax, the same steps give $-\sum_i \log \hat{p} _{i, y_i}$, where $\hat{p} _{i, y_i}$ is the probability that the model gives to the true class $y_i$ of sample $i$.

</details>

<details markdown="1">
<summary>Why use cross-entropy instead of mean squared error for classification?</summary>

**Cross-entropy gives a strong gradient when the model is confidently wrong, while mean squared error through a sigmoid or softmax gives almost none.**

- With a sigmoid output and cross-entropy, the gradient with respect to the logit is $\hat{p} - y$, which stays large when the prediction is wrong.
- With mean squared error, the gradient contains the sigmoid's derivative $\hat{p}(1 - \hat{p})$, which is close to zero when the output saturates near 0 or 1, so a confidently wrong model learns slowly.
- Cross-entropy is also the maximum-likelihood loss for a categorical label, and for logistic regression it is convex in the weights, while mean squared error through a sigmoid is not.

</details>

<details markdown="1">
<summary>Why is the maximum-likelihood estimate of a Gaussian's variance biased?</summary>

**It measures deviations from the sample mean instead of the true mean, and the sample mean minimizes the sum of squared deviations for that data, so the estimate is too small on average.**

- The estimate is $\hat{\sigma}^2 = \frac{1}{n} \sum_i (x_i - \hat{\mu})^2$, with the sample mean $\hat{\mu} = \frac{1}{n} \sum_i x_i$.
- Its expected value is $\frac{n-1}{n} \sigma^2$, and dividing by $n - 1$ instead (Bessel's correction) removes the bias.
- The bias is negligible for large datasets, but noticeable for statistics computed over small batches.

</details>

<details markdown="1">
<summary>What is the difference between MLE and MAP, and how does L2 regularization relate to MAP?</summary>

**MAP adds a log-prior to the log-likelihood, and a Gaussian prior on the weights gives L2 regularization.**

- MLE maximizes the likelihood alone. MAP maximizes the posterior, which is proportional to the likelihood times the prior.
- With Gaussian noise of variance $\sigma^2$ and a Gaussian prior of variance $\tau^2$, MAP is ridge regression with $\lambda = \sigma^2 / \tau^2$ for the sum of squared errors. A Laplace prior gives L1 regularization, which sets some weights to exactly zero.
- With a large amount of data, the likelihood dominates and MAP approaches MLE.

</details>

<details markdown="1">
<summary>What does KL divergence measure, why is it not symmetric, and where is each direction used?</summary>

**KL divergence is the extra average surprise from using $q$ when the data comes from $p$, and it is asymmetric because the average is taken under $p$.**

- It equals cross-entropy minus entropy, is never negative, and is zero only when $q = p$.
- Forward KL penalizes $q$ for missing any region where $p$ has mass, so it is mode-covering. Maximum likelihood minimizes it.
- Reverse KL penalizes $q$ for placing mass where $p$ has none, so it is mode-seeking. Variational inference, VAEs and the KL penalty in RLHF use it.

</details>

## References

- [*Mathematics for Machine Learning*](https://mml-book.github.io/) (Deisenroth, Faisal, Ong), chapters 6 and 8: a free book with chapters on probability, distributions and probabilistic modelling.
- *Pattern Recognition and Machine Learning* (Bishop), chapters 1 and 2: the standard reference for probability distributions, maximum likelihood and Bayesian inference.
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/): the probabilistic interpretation of least squares and generalized linear models.
