# Phase 1: Interview questions

Every topic note ends with its own interview questions and answers. This page is the index: it links to them, lists the questions still waiting for their note, and holds the few questions that span several topics.

> [!TIP]
> Answer aloud first, then open the answer. If your answer needs more than about 5 sentences, the idea isn't clear yet.

## Answered in notes

| Note | Questions |
| --- | --- |
| [Math refresher: linear algebra](../00-math/notes/linear-algebra.md#interview-questions) | SVD vs eigen-decomposition · rank · condition number · symmetric matrices and PSD · gradient of wᵀAw · gradient of a linear layer |
| [Math refresher: probability](../00-math/notes/probability.md#interview-questions) | Cross-entropy from maximum likelihood · MLE vs MAP and L2 · KL divergence and its asymmetry · forward vs reverse KL · Bayes' rule example · biased variance estimate · why log-likelihood |
| [Math refresher: optimization](../00-math/notes/optimization.md#interview-questions) | Learning-rate schedules · momentum and Adam vs gradient descent · stable learning rate and conditioning · mini-batch SGD and batch size · Adam with L2 vs AdamW · warmup · convexity and local minima |
| [Linear regression](notes/linear-regression.md#interview-questions) | Closed-form derivation · closed form vs gradient descent · MSE as maximum likelihood · assumptions and what breaks |
| [Logistic regression and regularization](notes/logistic-regression.md#interview-questions) | Why it is a linear classifier · why L1 is sparse and L2 isn't · gradient derivation · why not MSE · separable data · reading a coefficient · more than two classes |

## Waiting for their note

These move into the note when it's written, and the note gets a row in the table above.

**Evaluation**

- Your dataset is 99% negative. Why is accuracy misleading, and what would you measure instead?
- What does it mean for a classifier to be well calibrated, and how would you check it?

**PCA**

- How does PCA relate to SVD? How do you choose the number of components?

**k-means and Gaussian mixtures**

- How does k-means work, and what are its failure modes?
- How does EM fit a Gaussian mixture model? How is it related to k-means?

**Decision trees and ensembles**

- How does a decision tree choose a split? Compare Gini impurity and entropy.
- Bagging vs boosting: how do random forests and gradient boosting differ in what they reduce?

**SVM**

- What is the kernel trick, and when would an SVM with an RBF kernel overfit?

**MLP and backpropagation**

- Walk through backpropagation for a 2-layer MLP with a softmax output.
- What is a gradient check, and why is it worth doing on a from-scratch implementation?

## Cross-topic questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>Explain the bias-variance trade-off with an example.</summary>

For squared error, the expected error of a model on a new point splits into three parts:

$$\mathbb{E}\big[(y - \hat{f}(\mathbf{x}))^2\big] = \text{Bias}\big[\hat{f}(\mathbf{x})\big]^2 + \text{Var}\big[\hat{f}(\mathbf{x})\big] + \sigma^2$$

Bias is how far the average prediction, over many training sets, is from the truth. Variance is how much the prediction changes from one training set to another. $\sigma^2$ is the noise no model can remove. Example: fit polynomials to 20 noisy samples of a sine wave. A straight line misses the curve on every training set (high bias). A degree-15 polynomial passes through every point but swings wildly between them and changes completely with new samples (high variance). A degree around 3 to 5 has the lowest test error. Regularization moves along the same trade-off: a larger L2 penalty adds bias and removes variance. More data lowers variance without adding bias. Very large neural networks can generalize well despite fitting the training data exactly ("double descent"), so in deep learning the trade-off is controlled more by data, regularization and training than by parameter count alone.

</details>

<details markdown="1">
<summary>When would you choose gradient boosting over a neural network?</summary>

For **tabular data**: rows of mixed numeric and categorical features, such as sensor logs, fleet statistics or test-bench measurements. On this kind of data, gradient-boosted trees (XGBoost, LightGBM, CatBoost) usually match or beat neural networks while training in minutes on a CPU with little tuning. They also handle missing values and unscaled features natively, and are easier to explain with feature importances or SHAP values. Choose a neural network when the input is **unstructured** (images, audio, text, point clouds), when there is enough data to learn features rather than hand-craft them, when you want to reuse a pretrained model, or when the model must be trained end to end with other differentiable parts, as in a perception stack or a robot policy. A good habit is to train a boosted-tree baseline first on any tabular problem: a neural network has to beat it to justify its cost.

</details>

<details markdown="1">
<summary>How does a Kalman filter relate to Bayesian inference?</summary>

A Kalman filter is exact recursive Bayesian inference for a linear system with Gaussian noise. The **predict** step pushes the previous posterior through the motion model, which gives the prior for the current state: a Gaussian with mean $\hat{\mathbf{x}} _{k \mid k-1}$ and covariance $\mathbf{P} _{k \mid k-1}$. The **update** step applies Bayes' rule with the measurement likelihood $\mathcal{N}(\mathbf{z} _k; \mathbf{H}\mathbf{x} _k, \mathbf{R})$. Because the prior and likelihood are Gaussian and the measurement is linear in the state, the posterior is Gaussian too, so the mean and covariance are all the filter needs to carry forward. The Kalman gain decides how far to move from the prediction towards the measurement:

$$\mathbf{K} = \mathbf{P} _{k \mid k-1}\mathbf{H}^\top \big(\mathbf{H}\mathbf{P} _{k \mid k-1}\mathbf{H}^\top + \mathbf{R}\big)^{-1}, \qquad \hat{\mathbf{x}} _{k \mid k} = \hat{\mathbf{x}} _{k \mid k-1} + \mathbf{K}\big(\mathbf{z} _k - \mathbf{H}\hat{\mathbf{x}} _{k \mid k-1}\big)$$

In one dimension this is a precision-weighted average: the less noisy of prediction and measurement gets more weight. For Gaussians, the posterior mean is also the MAP estimate and the minimum mean-squared-error estimate, and the update is the same as regularized least squares with the prior acting as the regularizer, the same link as L2 regularization and a Gaussian prior. With nonlinear models the posterior stops being Gaussian, which is why the EKF and UKF approximate it and particle filters represent it with samples.

</details>
