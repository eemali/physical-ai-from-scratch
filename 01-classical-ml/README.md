# Phase 1: Classical ML

This phase covers the classical models that later phases build on, at the depth that interviews test: linear and logistic regression and how to evaluate a model first, then a from-scratch MLP, trees and ensembles, unsupervised learning and SVMs. Each note ends with its own interview questions, and the questions below connect results from more than one note.

| Note | Covers | Code |
| --- | --- | --- |
| [Linear regression](notes/linear-regression.md) | Least squares, the normal equations and projection, gradient descent, MSE as maximum likelihood, assumptions | [`linear_regression.py`](code/linear_regression.py) |
| [Logistic regression and regularization](notes/logistic-regression.md) | Sigmoid and log-odds, cross-entropy and its gradient, separable data, L1 and L2 regularization, softmax for several classes | [`logistic_regression.py`](code/logistic_regression.py) |
| [Evaluation and calibration](notes/evaluation.md) | Precision, recall and F1, ROC and precision–recall curves, choosing a threshold, calibration and Platt scaling, regression metrics, validation splits and leakage | [`evaluation.py`](code/evaluation.py) |

## Notes still to write

Each of these questions moves into its note when the note is written.

| Topic | Interview questions to answer |
| --- | --- |
| MLP and backpropagation | How does backpropagation work for a two-layer MLP with a softmax output? What is a gradient check, and why is it worth doing on a from-scratch implementation? |
| Decision trees and ensembles | How does a decision tree choose a split, and how do Gini impurity and entropy compare? How do bagging and boosting differ in what they reduce? |
| Unsupervised learning: PCA, k-means and Gaussian mixtures | How does PCA relate to the SVD, and how do you choose the number of components? How does k-means work, and what are its failure modes? How does EM fit a Gaussian mixture model, and how is it related to k-means? |
| SVM | What is the kernel trick, and when would an SVM with an RBF kernel overfit? |

## Cross-topic interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>Explain the bias-variance trade-off with an example.</summary>

**The expected squared error splits into bias squared, variance and noise: simple models have high bias, flexible models have high variance, and the best model balances the two.**

$$\mathbb{E}\big[(y - \hat{f}(\mathbf{x}))^2\big] = \text{Bias}\big[\hat{f}(\mathbf{x})\big]^2 + \text{Var}\big[\hat{f}(\mathbf{x})\big] + \sigma^2$$

- Bias is how far the average prediction, over many training sets, is from the truth. Variance is how much the prediction changes from one training set to another. $\sigma^2$ is the noise that no model can remove.
- For example, when polynomials are fitted to 20 noisy samples of a sine wave, a straight line misses the curve on every training set (high bias). A degree-15 polynomial passes through every point but swings between them and changes completely with new samples (high variance). A degree of 3 to 5 gives the lowest test error.
- A larger L2 penalty adds bias and removes variance, and more data lowers variance without adding bias.
- Very large neural networks can generalize well while fitting the training data exactly (double descent), so in deep learning the trade-off depends more on data, regularization and training than on the number of parameters alone.

</details>

<details markdown="1">
<summary>When would you choose gradient boosting over a neural network?</summary>

**Choose gradient boosting for tabular data, and a neural network for unstructured inputs such as images, audio, text or point clouds.**

- On rows of mixed numeric and categorical features, such as sensor logs, fleet statistics or test-bench measurements, gradient-boosted trees (XGBoost, LightGBM, CatBoost) usually match or beat neural networks, train in minutes on a CPU, and need little tuning.
- They handle missing values and unscaled features natively, and they are easier to explain with feature importances or SHAP values.
- A neural network is the better choice when there is enough data to learn features rather than hand-craft them, when a pretrained model can be reused, or when the model must be trained end to end with other differentiable parts, as in a perception stack or a robot policy.
- A good habit is to train a boosted-tree baseline first on any tabular problem: a neural network has to beat it to justify its cost.

</details>

<details markdown="1">
<summary>How does a Kalman filter relate to Bayesian inference?</summary>

**A Kalman filter is exact recursive Bayesian inference for a linear system with Gaussian noise.**

- The predict step pushes the previous posterior through the motion model, which gives the prior for the current state: a Gaussian with mean $\hat{\mathbf{x}} _{k \mid k-1}$ and covariance $\mathbf{P} _{k \mid k-1}$.
- The update step applies Bayes' rule with the measurement likelihood $\mathcal{N}(\mathbf{z} _k; \mathbf{H}\mathbf{x} _k, \mathbf{R})$. With a Gaussian prior, a Gaussian likelihood and a measurement that is linear in the state, the posterior is Gaussian too, so the filter only needs to carry a mean and a covariance forward.
- The Kalman gain $\mathbf{K}$ decides how far to move from the prediction towards the measurement:

$$\mathbf{K} = \mathbf{P} _{k \mid k-1}\mathbf{H}^\top \big(\mathbf{H}\mathbf{P} _{k \mid k-1}\mathbf{H}^\top + \mathbf{R}\big)^{-1}, \qquad \hat{\mathbf{x}} _{k \mid k} = \hat{\mathbf{x}} _{k \mid k-1} + \mathbf{K}\big(\mathbf{z} _k - \mathbf{H}\hat{\mathbf{x}} _{k \mid k-1}\big)$$

- In one dimension, the update is a precision-weighted average: whichever of the prediction and the measurement is less noisy gets more weight.
- For Gaussians, the posterior mean is also the MAP estimate and the minimum mean-squared-error estimate. The update is the same as regularized least squares with the prior acting as the regularizer, which is the same link as between L2 regularization and a Gaussian prior.
- With nonlinear models, the posterior is no longer Gaussian. The EKF and UKF approximate it, and particle filters represent it with samples.

</details>
