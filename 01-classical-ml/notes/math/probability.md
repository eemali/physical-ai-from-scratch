# Math refresher: probability

**Phase:** 1 · **Related:** [linear algebra](linear-algebra.md), [optimization](optimization.md), [linear regression](../linear-regression.md)

> [!NOTE]
> Almost every ML loss is a probability statement in disguise: mean squared error assumes Gaussian noise, cross-entropy is the negative log-likelihood of a categorical model, and regularization is a prior on the weights. Bayes' rule, maximum likelihood, and the entropy family (entropy, cross-entropy, KL divergence) connect all of them.

## Intuition

A model doesn't just predict a value; it assigns **probabilities** to possible outcomes. Training then asks: which parameters make the data we actually saw most probable? That single question, maximum likelihood, produces the standard losses.

Bayes' rule adds one more ingredient: what we believed **before** seeing the data. Combining that prior belief with the evidence gives the posterior, and taking its peak gives maximum a posteriori (MAP) estimation, which is maximum likelihood plus regularization.

Entropy measures uncertainty. Cross-entropy measures how surprised a model $q$ is, on average, by data that really comes from $p$. KL divergence is the extra surprise caused by using $q$ instead of the truth $p$. Minimizing cross-entropy loss is the same as pushing the model towards the data distribution.

## Math

### Expectation, variance and covariance

$$
\mathbb{E}[x] = \sum_x x p(x), \qquad \text{Var}[x] = \mathbb{E}\big[(x - \mathbb{E}[x])^2\big] = \mathbb{E}[x^2] - \mathbb{E}[x]^2
$$

For a vector $\mathbf{x}$, the covariance matrix is $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x} - \boldsymbol{\mu})(\mathbf{x} - \boldsymbol{\mu})^\top]$. It is symmetric and positive semi-definite (see [linear algebra](linear-algebra.md)). Expectation is linear, $\mathbb{E}[a x + b y] = a \mathbb{E}[x] + b \mathbb{E}[y]$, whether or not $x$ and $y$ are independent.

### Bayes' rule

For parameters $\theta$ and observed data $\mathcal{D}$:

$$
\underbrace{p(\theta \mid \mathcal{D})}_{\text{posterior}} = \frac{\overbrace{p(\mathcal{D} \mid \theta)}^{\text{likelihood}} \overbrace{p(\theta)}^{\text{prior}}}{\underbrace{p(\mathcal{D})}_{\text{evidence}}}
$$

The evidence doesn't depend on $\theta$, so for estimation we only need posterior $\propto$ likelihood $\times$ prior.

### The Gaussian

$$
\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{d/2} \det(\boldsymbol{\Sigma})^{1/2}} \exp\left(-\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)
$$

Three properties make it everywhere in ML and estimation: a linear transform of a Gaussian is Gaussian; conditioning one part of a joint Gaussian on another gives a Gaussian (the basis of the Kalman filter update); and by the central limit theorem, sums of many small independent effects tend to be Gaussian, which is why noise is usually modelled this way.

### Maximum likelihood (MLE)

Assume the samples are independent and identically distributed (i.i.d.). The likelihood is a product, so we maximize its logarithm, which turns the product into a sum:

$$
\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^{n} \log p(x_i \mid \theta)
$$

For a Gaussian, this gives the sample mean, and a variance estimate that divides by $n$:

$$
\hat{\mu} = \frac{1}{n} \sum_{i=1}^{n} x_i, \qquad \hat{\sigma}^2_{\text{MLE}} = \frac{1}{n} \sum_{i=1}^{n} (x_i - \hat{\mu})^2
$$

That variance estimate is **biased**: its expected value is $\frac{n-1}{n}\sigma^2$, because $\hat{\mu}$ was fitted to the same data. Dividing by $n - 1$ instead removes the bias.

### Maximum a posteriori (MAP): priors become regularizers

MAP maximizes the posterior instead, which adds the log-prior to the log-likelihood:

$$
\hat{\theta}_{\text{MAP}} = \arg\max_\theta \left[ \sum_{i=1}^{n} \log p(x_i \mid \theta) + \log p(\theta) \right]
$$

For linear regression with Gaussian noise of variance $\sigma^2$ and a Gaussian prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$, maximizing the posterior is the same as minimizing

$$
\sum_{i=1}^{n} (y_i - \mathbf{x}_i^\top \mathbf{w})^2 + \frac{\sigma^2}{\tau^2} \lVert \mathbf{w} \rVert^2
$$

This is **ridge regression (L2)** with $\lambda = \sigma^2 / \tau^2$. A tighter prior (small $\tau$) means stronger regularization. A Laplace prior gives **L1 (lasso)** instead. As $n$ grows, the likelihood term dominates and MAP approaches MLE.

### Entropy, cross-entropy and KL divergence

For discrete distributions $p$ (the truth) and $q$ (the model):

$$
H(p) = -\sum_x p(x) \log p(x), \qquad H(p, q) = -\sum_x p(x) \log q(x)
$$

$$
D_{\mathrm{KL}}(p \parallel q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p) \geq 0
$$

- **Entropy** $H(p)$ is the average surprise of samples from $p$: zero for a certain outcome, largest for a uniform distribution.
- **Cross-entropy** $H(p, q)$ is the average surprise when the model $q$ scores data that really comes from $p$.
- **KL divergence** is the gap between them. It is zero only when $q = p$, and it is **not symmetric**, so it is not a distance.

Because $H(p)$ is fixed by the data, **minimizing cross-entropy is the same as minimizing KL divergence**, and both are the same as maximizing likelihood.

### Cross-entropy is maximum likelihood for classification

For binary labels, model $p(y = 1 \mid \mathbf{x}) = \hat{p}$ as a Bernoulli. The likelihood of one label is $\hat{p}^{y} (1 - \hat{p})^{1 - y}$, so the negative log-likelihood over the dataset is the **binary cross-entropy**:

$$
\mathcal{L} = -\sum_{i=1}^{n} \Big[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \Big]
$$

With $K$ classes and a softmax output, the same argument gives the categorical cross-entropy $-\sum_i \log \hat{p} _{i, y_i}$: the negative log-probability the model gave to the correct class. Here $\hat{p} _{i, y_i}$ means the entry of the softmax output for sample $i$ at its true class $y_i$. For example, if sample $i$ is labelled class 3, it is the probability the model gave to class 3.

## Diagram

From prior and data to the three kinds of estimate:

```mermaid
flowchart LR
    Pr["Prior p(θ)"] --> Post["Posterior p(θ | D)"]
    L["Likelihood p(D | θ)"] --> Post
    L --> MLE["MLE: maximize likelihood"]
    Post --> MAP["MAP: peak of posterior = MLE + regularizer"]
    Post --> FB["Full Bayesian: keep the whole distribution"]
```

## Code

The numbers behind the definitions, for $p = (0.7, 0.2, 0.1)$ and $q = (0.4, 0.4, 0.2)$, in nats (natural log):

```python
import numpy as np

p = np.array([0.7, 0.2, 0.1])
q = np.array([0.4, 0.4, 0.2])

entropy = -(p * np.log(p)).sum()          # 0.802
cross_entropy = -(p * np.log(q)).sum()    # 0.986
kl_pq = (p * np.log(p / q)).sum()         # 0.184 = cross_entropy - entropy
kl_qp = (q * np.log(q / p)).sum()         # 0.192, not equal: KL is not symmetric

# Softmax must subtract the max first, or large logits overflow
z = np.array([1000.0, 1001.0, 1002.0])
np.exp(z) / np.exp(z).sum()                        # [nan, nan, nan]
np.exp(z - z.max()) / np.exp(z - z.max()).sum()    # [0.090, 0.245, 0.665]
```

A simulation of 200,000 samples of size $n = 5$ from a standard Gaussian gives an average MLE variance of 0.80, matching $\frac{n-1}{n} = 0.8$, while dividing by $n - 1$ gives 1.00.

## Where it is used

- **Every classification loss** from Phase 1 onwards is cross-entropy; **next-token prediction** in LLMs (Phase 3–4) is categorical cross-entropy over the vocabulary.
- **Regularization** (Phase 1): L2 weight decay is a Gaussian prior, L1 a Laplace prior.
- **VAEs and diffusion models** (Phase 5): the training objective is a likelihood bound with a KL term between distributions.
- **RLHF and DPO** (Phase 4): a KL penalty, explicit in RLHF and built into the DPO loss, keeps the fine-tuned model close to a reference model. **PPO** (Phase 6) limits how far each update moves the policy, usually by clipping and sometimes with a KL penalty.
- **Stochastic robot policies** (Phase 6–7): a policy outputs a distribution over actions, and behaviour cloning maximizes the likelihood of the demonstrated actions.
- **Kalman filters and sensor fusion**: Bayes' rule with Gaussians, where the posterior after each measurement is again Gaussian.

## Common pitfalls

> [!WARNING]
> Never compute `log(softmax(z))` as two separate steps. Large logits overflow and tiny probabilities become `log(0) = -inf`. Use a fused, stable function such as `log_softmax` (log-sum-exp with the maximum subtracted first).

- **Confusing likelihood with probability of the parameters.** $p(\mathcal{D} \mid \theta)$ is a function of $\theta$ but not a distribution over $\theta$; it doesn't sum to one over $\theta$.
- **Treating KL as a distance.** It is asymmetric, and the direction changes the behaviour (see the interview question on forward and reverse KL).
- **Forgetting the i.i.d. assumption.** Summing log-likelihoods assumes independent samples. Consecutive frames from a robot or a car are strongly correlated, so treating them as independent overstates how much evidence you have.
- **Biased variance.** NumPy's `np.var` divides by $n$ by default (`ddof=0`); pass `ddof=1` for the unbiased estimate.
- **Probabilities that aren't calibrated.** A softmax output sums to one, but that doesn't make it a trustworthy probability. Check calibration separately.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>Derive cross-entropy loss from maximum likelihood.</summary>

Model each binary label as a Bernoulli variable with predicted probability $\hat{p}_i$, so the probability of the observed label is $\hat{p}_i^{y_i} (1 - \hat{p}_i)^{1 - y_i}$. Assuming independent samples, the likelihood is the product over the dataset. Taking the negative log turns the product into a sum:

$$-\log L = -\sum_{i=1}^{n} \left[ y_i \log \hat{p}_i + (1 - y_i) \log(1 - \hat{p}_i) \right]$$

That is binary cross-entropy, so minimizing it is maximum likelihood. With $K$ classes and a softmax, the same steps give the categorical cross-entropy, the negative log-probability of the correct class.

</details>

<details markdown="1">
<summary>What is the difference between MLE and MAP, and how does L2 regularization relate to MAP?</summary>

MLE picks the parameters that make the data most likely. MAP picks the parameters with the highest posterior probability, which adds the log-prior. With Gaussian noise of variance $\sigma^2$ and a Gaussian prior on the weights with variance $\tau^2$, the MAP objective for linear regression becomes

$$\min_{\mathbf{w}} \sum_{i=1}^{n} (y_i - \mathbf{x}_i^\top \mathbf{w})^2 + \frac{\sigma^2}{\tau^2} \lVert \mathbf{w} \rVert^2$$

So L2 regularization is a Gaussian prior, with $\lambda = \sigma^2 / \tau^2$: the stronger the prior belief that weights are small, the larger the penalty. A Laplace prior gives L1 instead. With lots of data the likelihood dominates and MAP approaches MLE.

</details>

<details markdown="1">
<summary>What does KL divergence measure, and why is it not symmetric?</summary>

KL divergence measures the extra average surprise, or extra bits or nats, from using a model distribution $q$ when the data really comes from $p$. It equals cross-entropy minus entropy, is always zero or positive, and is zero only when the two distributions match. It is not symmetric because the expectation is taken under $p$: regions where $p$ is large but $q$ is tiny are penalized heavily, but not the other way around. For example, with $p = (0.7, 0.2, 0.1)$ and $q = (0.4, 0.4, 0.2)$, the two directions give 0.184 and 0.192 nats.

</details>

<details markdown="1">
<summary>What is the difference between forward and reverse KL, and where is each used?</summary>

Forward KL, $D_{\mathrm{KL}}(p \parallel q)$, averages over the true distribution $p$. It punishes the model for giving low probability anywhere the data has mass, so it is mode-covering: a single Gaussian fitted to two peaks spreads over both. Maximum likelihood training minimizes forward KL. Reverse KL, $D_{\mathrm{KL}}(q \parallel p)$, averages over the model $q$. It punishes the model for putting mass where the data has none, so it is mode-seeking: the same Gaussian locks onto one peak. Variational inference, including the VAE objective, uses reverse KL. So does the KL penalty in RLHF, which averages over the model being trained and keeps it close to a reference model.

</details>

<details markdown="1">
<summary>Explain Bayes' rule with a concrete example.</summary>

A test detects a condition 99% of the time, gives a false positive 5% of the time, and the condition affects 1% of people. Given a positive result, Bayes' rule weighs the true positives against all positives:

$$P(\text{condition} \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} \approx 0.17$$

So only about 17% of positive results are real, because the condition is rare: the prior matters as much as the test's accuracy. The same logic drives sensor fusion, where a prior track estimate is combined with a noisy new measurement.

</details>

<details markdown="1">
<summary>Why is the maximum-likelihood estimate of a Gaussian's variance biased?</summary>

The estimate uses the sample mean, which was fitted to the same data. The sample mean always sits closer to the data points than the true mean does, so the squared deviations around it are systematically too small. Its expected value is $\frac{n-1}{n}\sigma^2$, so dividing by $n - 1$ instead of $n$ (Bessel's correction) removes the bias. The bias shrinks as $n$ grows, so in large-scale ML it rarely matters, but with small batches it does.

</details>

<details markdown="1">
<summary>Why do we maximize the log-likelihood instead of the likelihood?</summary>

Three reasons. The logarithm is increasing, so the maximum is in the same place. It turns a product over thousands of samples into a sum, which is easier to differentiate and lets mini-batch training average per-sample losses. And it avoids numerical underflow: a product of many probabilities below one quickly rounds to zero in floating point, while a sum of logs stays well within range.

</details>

## References

- *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong), chapters 6 and 8: probability and maximum likelihood, written for ML
- *Pattern Recognition and Machine Learning* (Bishop), chapters 1–2: Bayes, Gaussians, MLE vs MAP
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/): probabilistic interpretation of least squares and generalized linear models
