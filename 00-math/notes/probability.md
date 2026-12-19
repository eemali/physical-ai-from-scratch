# Math refresher: probability

**Phase:** 0 · **Related:** [linear algebra](linear-algebra.md), [optimization](optimization.md), [linear regression](../../01-classical-ml/notes/linear-regression.md)

> [!NOTE]
> Most loss functions in machine learning can be derived from a probabilistic model. Mean squared error corresponds to assuming Gaussian noise, cross-entropy is the negative log-likelihood of a categorical model, and regularization corresponds to a prior distribution on the weights. Bayes' rule, maximum likelihood estimation, and the related quantities entropy, cross-entropy and KL divergence connect these ideas.

## Intuition

A probabilistic model does not only predict a single value; it assigns **probabilities** to all possible outcomes. Training can then be stated as a question: which parameter values make the observed data most probable? Answering this question is called maximum likelihood estimation, and it produces the standard loss functions.

Bayes' rule adds a second source of information: what we believed about the parameters **before** seeing the data, called the prior. Combining the prior with the evidence from the data gives the posterior distribution. Choosing the parameters at the peak of the posterior is called maximum a posteriori (MAP) estimation, and it is equivalent to maximum likelihood estimation with a regularization term.

Entropy measures the uncertainty of a distribution. Cross-entropy measures the average surprise of a model distribution $q$ when it is evaluated on data that actually comes from the distribution $p$. KL divergence measures the additional surprise caused by using $q$ instead of the true distribution $p$. Therefore, minimizing the cross-entropy loss moves the model distribution towards the data distribution.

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

The evidence $p(\mathcal{D})$ does not depend on $\theta$; it only scales the posterior so that it sums to one. When we compare different values of $\theta$, it can therefore be ignored, and it is sufficient to use the proportionality: posterior $\propto$ likelihood $\times$ prior.

### The Gaussian

$$
\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{d/2} \det(\boldsymbol{\Sigma})^{1/2}} \exp\left(-\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)
$$

Three properties explain why the Gaussian distribution is used so widely in machine learning and estimation:

- A linear transformation of a Gaussian random variable is again Gaussian.
- Conditioning one part of a jointly Gaussian vector on another part gives a Gaussian distribution. This property is the basis of the Kalman filter update.
- By the central limit theorem, the sum of many small independent effects tends towards a Gaussian distribution. For this reason, measurement noise is usually modelled as Gaussian.

### Maximum likelihood (MLE)

Assume that the samples are independent and identically distributed (i.i.d.). The likelihood of the dataset is then the product of the probabilities of the individual samples. We maximize the logarithm of the likelihood instead, because the logarithm turns the product into a sum and does not change the location of the maximum:

$$
\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^{n} \log p(x_i \mid \theta)
$$

For a Gaussian distribution, maximum likelihood gives the sample mean as the estimate of the mean, and a variance estimate that divides by $n$:

$$
\hat{\mu} = \frac{1}{n} \sum_{i=1}^{n} x_i, \qquad \hat{\sigma}^2_{\text{MLE}} = \frac{1}{n} \sum_{i=1}^{n} (x_i - \hat{\mu})^2
$$

This variance estimate is **biased**: its expected value is $\frac{n-1}{n}\sigma^2$ rather than $\sigma^2$. The bias arises because $\hat{\mu}$ is estimated from the same data that is used to compute the deviations. Dividing by $n - 1$ instead of $n$ removes the bias.

### Maximum a posteriori (MAP): priors become regularizers

MAP estimation maximizes the posterior instead of the likelihood. Taking the logarithm of the posterior adds the log-prior to the log-likelihood:

$$
\hat{\theta}_{\text{MAP}} = \arg\max_\theta \left[ \sum_{i=1}^{n} \log p(x_i \mid \theta) + \log p(\theta) \right]
$$

Consider linear regression with Gaussian noise of variance $\sigma^2$ and a Gaussian prior on the weights, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$. Maximizing the posterior is then equivalent to minimizing

$$
\sum_{i=1}^{n} (y_i - \mathbf{x}_i^\top \mathbf{w})^2 + \frac{\sigma^2}{\tau^2} \lVert \mathbf{w} \rVert^2
$$

This is the objective of **ridge regression (L2 regularization)** with penalty strength $\lambda = \sigma^2 / \tau^2$. A narrow prior, which has a small $\tau$, expresses a strong belief that the weights are close to zero and therefore gives a larger $\lambda$ and stronger regularization. A Laplace prior on the weights gives **L1 regularization (lasso)** instead. As the number of samples $n$ grows, the likelihood term grows with $n$ while the prior term stays the same size, so the MAP estimate approaches the maximum likelihood estimate.

### Entropy, cross-entropy and KL divergence

For discrete distributions $p$ (the truth) and $q$ (the model):

$$
H(p) = -\sum_x p(x) \log p(x), \qquad H(p, q) = -\sum_x p(x) \log q(x)
$$

$$
D_{\mathrm{KL}}(p \parallel q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p) \geq 0
$$

- **Entropy** $H(p)$ is the average surprise of samples drawn from $p$. It is zero when one outcome is certain, and it is largest for a uniform distribution.
- **Cross-entropy** $H(p, q)$ is the average surprise when the model distribution $q$ is used to evaluate data that actually comes from $p$.
- **KL divergence** is the difference between the cross-entropy and the entropy. It is zero only when $q = p$. It is **not symmetric**, because $D_{\mathrm{KL}}(p \parallel q)$ and $D_{\mathrm{KL}}(q \parallel p)$ are generally different, so it is not a distance in the mathematical sense.

The cross-entropy equals the entropy of the data plus the KL divergence, $H(p, q) = H(p) + D_{\mathrm{KL}}(p \parallel q)$. The entropy $H(p)$ depends only on the data distribution, so it is a constant with respect to the model parameters. Therefore, **the parameters that minimize the cross-entropy also minimize the KL divergence**. In practice $p$ is the empirical distribution of the training samples, and the cross-entropy is then the average negative log-likelihood of those samples. Minimizing it is therefore the same as maximizing the likelihood.

### Cross-entropy is maximum likelihood for classification

For binary labels, the model predicts the probability $\hat{p} = p(y = 1 \mid \mathbf{x})$, and each label is treated as a Bernoulli random variable. The likelihood of one label can be written as $\hat{p}^{y} (1 - \hat{p})^{1 - y}$: this expression equals $\hat{p}$ when $y = 1$ and $1 - \hat{p}$ when $y = 0$. For independent samples, the likelihood of the dataset is the product of these terms. Taking the negative logarithm turns the product into a sum and gives the **binary cross-entropy**:

$$
\mathcal{L} = -\sum_{i=1}^{n} \Big[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \Big]
$$

With $K$ classes and a softmax output, the same argument gives the categorical cross-entropy $-\sum_i \log \hat{p} _{i, y_i}$, which is the negative log-probability that the model assigns to the correct class of each sample. Here $\hat{p} _{i, y_i}$ means the entry of the softmax output for sample $i$ at its true class $y_i$. For example, if sample $i$ is labelled class 3, it is the probability the model gave to class 3.

## Diagram

The diagram shows how the prior and the data lead to three kinds of estimate:

```mermaid
flowchart LR
    Pr["Prior p(θ)"] --> Post["Posterior p(θ | D)"]
    L["Likelihood p(D | θ)"] --> Post
    L --> MLE["MLE: maximize likelihood"]
    Post --> MAP["MAP: peak of posterior = MLE + regularizer"]
    Post --> FB["Full Bayesian: keep the whole distribution"]
```

## Code

The following code computes the quantities defined above for $p = (0.7, 0.2, 0.1)$ and $q = (0.4, 0.4, 0.2)$. The results are in nats, because the natural logarithm is used:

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

To check the bias of the variance estimate, we drew 200,000 samples of size $n = 5$ from a standard Gaussian distribution, whose true variance is 1. The maximum likelihood estimate, which divides by $n$, has an average value of 0.80, which matches $\frac{n-1}{n} = 0.8$. The estimate that divides by $n - 1$ has an average value of 1.00.

## Where it is used

- **Classification** (Phase 1 onwards): every classification loss in this roadmap is a cross-entropy. **Next-token prediction** in language models (Phases 3–4) is a categorical cross-entropy over the vocabulary.
- **Regularization** (Phase 1): L2 weight decay corresponds to a Gaussian prior on the weights, and L1 regularization corresponds to a Laplace prior.
- **VAEs and diffusion models** (Phase 5): the training objective is a bound on the likelihood that contains a KL divergence between two distributions.
- **RLHF and DPO** (Phase 4): a KL penalty, explicit in RLHF and built into the DPO loss, keeps the fine-tuned model close to a reference model. **PPO** (Phase 6) limits how far each update moves the policy, usually by clipping and sometimes with a KL penalty.
- **Stochastic robot policies** (Phases 6–7): a policy outputs a probability distribution over actions, and behaviour cloning maximizes the likelihood of the actions in the demonstrations.
- **Kalman filters and sensor fusion**: the Kalman filter applies Bayes' rule with Gaussian distributions, so the posterior after each measurement is again Gaussian.

## Common pitfalls

> [!WARNING]
> Do not compute `log(softmax(z))` as two separate steps. Large logits cause the exponential to overflow, and very small probabilities are rounded to zero, which gives `log(0) = -inf`. Use a combined, numerically stable function such as `log_softmax`, which computes the log-sum-exp after subtracting the maximum logit.

- **Confusing the likelihood with a probability of the parameters.** The likelihood $p(\mathcal{D} \mid \theta)$ is a function of $\theta$, but it is not a probability distribution over $\theta$, and it does not sum to one over $\theta$.
- **Treating KL divergence as a distance.** KL divergence is not symmetric, and the two directions lead to different behaviour when a model is fitted (see the interview question on forward and reverse KL).
- **Ignoring the i.i.d. assumption.** Adding log-likelihoods over samples assumes that the samples are independent. Consecutive frames recorded by a robot or a car are strongly correlated, so treating them as independent overstates the amount of evidence in the data.
- **Using the biased variance by mistake.** NumPy's `np.var` divides by $n$ by default (`ddof=0`). Pass `ddof=1` to obtain the unbiased estimate.
- **Assuming that probabilities are calibrated.** A softmax output sums to one, but this does not guarantee that its values are reliable probabilities. Calibration must be checked separately, for example with a reliability diagram.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>Derive cross-entropy loss from maximum likelihood.</summary>

Model each binary label as a Bernoulli random variable with predicted probability $\hat{p}_i$. The probability of the observed label is then $\hat{p}_i^{y_i} (1 - \hat{p}_i)^{1 - y_i}$, which equals $\hat{p}_i$ when the label is 1 and $1 - \hat{p}_i$ when the label is 0. If the samples are independent, the likelihood of the dataset is the product of these probabilities. Taking the negative logarithm turns the product into a sum:

$$-\log L = -\sum_{i=1}^{n} \left[ y_i \log \hat{p}_i + (1 - y_i) \log(1 - \hat{p}_i) \right]$$

This expression is the binary cross-entropy, so minimizing the binary cross-entropy is the same as maximizing the likelihood. With $K$ classes and a softmax output, the same steps give the categorical cross-entropy, which is the negative log-probability of the correct class.

</details>

<details markdown="1">
<summary>What is the difference between MLE and MAP, and how does L2 regularization relate to MAP?</summary>

MLE chooses the parameters that make the observed data most probable. MAP chooses the parameters with the highest posterior probability, so its objective is the log-likelihood plus the log-prior. For linear regression with Gaussian noise of variance $\sigma^2$ and a Gaussian prior on the weights with variance $\tau^2$, the MAP objective becomes

$$\min_{\mathbf{w}} \sum_{i=1}^{n} (y_i - \mathbf{x}_i^\top \mathbf{w})^2 + \frac{\sigma^2}{\tau^2} \lVert \mathbf{w} \rVert^2$$

L2 regularization is therefore equivalent to a Gaussian prior, with penalty strength $\lambda = \sigma^2 / \tau^2$. A small $\tau$ means a narrow prior, which expresses a strong belief that the weights are close to zero, and it gives a large $\lambda$. A Laplace prior gives L1 regularization instead. When there is a large amount of data, the likelihood term outweighs the prior term, and the MAP estimate approaches the MLE.

</details>

<details markdown="1">
<summary>What does KL divergence measure, and why is it not symmetric?</summary>

KL divergence measures the additional average surprise, in bits or nats, that results from using a model distribution $q$ when the data actually comes from $p$. It equals the cross-entropy minus the entropy. It is always zero or positive, and it is zero only when the two distributions are equal. It is not symmetric because the average is taken under $p$. Regions where $p$ is large but $q$ is very small are therefore penalized heavily, while regions where $q$ is large but $p$ is small are penalized only weakly. For example, with $p = (0.7, 0.2, 0.1)$ and $q = (0.4, 0.4, 0.2)$, the two directions give 0.184 and 0.192 nats.

</details>

<details markdown="1">
<summary>What is the difference between forward and reverse KL, and where is each used?</summary>

Forward KL, $D_{\mathrm{KL}}(p \parallel q)$, averages over the true distribution $p$. It penalizes the model for assigning low probability to any region where the data has probability mass, so it is mode-covering: a single Gaussian fitted to data with two peaks spreads out to cover both peaks. Maximum likelihood training minimizes forward KL. Reverse KL, $D_{\mathrm{KL}}(q \parallel p)$, averages over the model distribution $q$. It penalizes the model for assigning probability to regions where the data has none, so it is mode-seeking: the same Gaussian concentrates on one of the two peaks. Variational inference, including the VAE objective, uses reverse KL. So does the KL penalty in RLHF, which averages over the model being trained and keeps it close to a reference model.

</details>

<details markdown="1">
<summary>Explain Bayes' rule with a concrete example.</summary>

Consider a test that detects a condition in 99% of affected people, gives a false positive in 5% of unaffected people, and is used in a population where 1% of people have the condition. Given a positive result, Bayes' rule compares the probability of a true positive with the total probability of a positive result:

$$P(\text{condition} \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} \approx 0.17$$

Therefore, only about 17% of positive results are true positives. The reason is that the condition is rare, so the false positives from the large unaffected group outnumber the true positives. The prior probability matters as much as the accuracy of the test. The same reasoning is used in sensor fusion, where a prior estimate of a track is combined with a new, noisy measurement.

</details>

<details markdown="1">
<summary>Why is the maximum-likelihood estimate of a Gaussian's variance biased?</summary>

The estimate measures the deviations from the sample mean, and the sample mean is computed from the same data. The sum of squared deviations is smallest around the sample mean, so it is always smaller than or equal to the sum of squared deviations around the true mean. As a result, the estimate is systematically too small. Its expected value is $\frac{n-1}{n}\sigma^2$, so dividing by $n - 1$ instead of $n$ removes the bias; this is called Bessel's correction. The bias decreases as $n$ grows, so it is negligible for large datasets, but it is noticeable when statistics are computed over small batches.

</details>

<details markdown="1">
<summary>Why do we maximize the log-likelihood instead of the likelihood?</summary>

There are three reasons. First, the logarithm is an increasing function, so the log-likelihood has its maximum at the same parameters as the likelihood. Second, the logarithm turns a product over many samples into a sum, which is easier to differentiate and allows mini-batch training to average the losses of individual samples. Third, it avoids numerical underflow: the product of many probabilities smaller than one quickly becomes smaller than the smallest floating-point number and is rounded to zero, while the sum of their logarithms remains within the representable range.

</details>

## References

- *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong), chapters 6 and 8: probability and maximum likelihood, written for ML
- *Pattern Recognition and Machine Learning* (Bishop), chapters 1–2: Bayes, Gaussians, MLE vs MAP
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/): probabilistic interpretation of least squares and generalized linear models
