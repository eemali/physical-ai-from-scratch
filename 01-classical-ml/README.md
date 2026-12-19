# Phase 1: Math and classical ML

**Weeks 1–2 · 22 Dec 2026 to 4 Jan 2027**

A fast revision of the math and classical models that everything later builds on. The goal is not to relearn ML, but to make the foundations sharp enough to derive on a whiteboard and implement without help.

```mermaid
flowchart TB
    subgraph W1[Week 1]
        direction LR
        M[Math refresh] --> L[Linear and logistic regression] --> R[Regularization and evaluation]
    end
    subgraph W2[Week 2]
        direction LR
        U[PCA and k-means] --> T[Trees and ensembles] --> N[MLP with backprop]
    end
    W1 --> W2
```

## What to learn

| Area | Topics |
| --- | --- |
| [Linear algebra](../00-math/notes/linear-algebra.md) | Eigen-decomposition, SVD, PCA, matrix calculus for gradients |
| [Probability](../00-math/notes/probability.md) | MLE vs MAP, Bayes' rule, Gaussians, KL divergence, entropy and cross-entropy |
| [Optimization](../00-math/notes/optimization.md) | Gradient descent, momentum, Adam, learning-rate schedules, convexity |
| Supervised models | [Linear](notes/linear-regression.md) and [logistic](notes/logistic-regression.md) regression, L1/L2 regularization, SVM and kernels, decision trees, random forests, gradient boosting |
| Evaluation | Bias-variance trade-off, cross-validation, precision/recall, ROC-AUC, calibration, class imbalance |
| Unsupervised | k-means, Gaussian mixture models with EM, and their link to Kalman filtering |

## What to build

Math refresher notes, written first:

- [x] [Linear algebra](../00-math/notes/linear-algebra.md): projection, rank, eigen-decomposition, SVD, condition number, matrix calculus
- [x] [Probability](../00-math/notes/probability.md): Bayes' rule, Gaussians, MLE vs MAP, entropy, cross-entropy, KL divergence
- [x] [Optimization](../00-math/notes/optimization.md): convexity, gradient descent, momentum, Adam, learning-rate schedules

Implement from scratch in NumPy:

- [x] Linear regression with gradient descent and the closed-form solution ([note](notes/linear-regression.md))
- [x] Logistic regression with L2 regularization ([note](notes/logistic-regression.md))
- [ ] PCA via SVD on a small image dataset
- [ ] k-means
- [ ] Decision tree classifier (Gini split)
- [ ] 2-layer MLP with hand-written backprop and a gradient check

Use scikit-learn or XGBoost (focus on understanding, not reimplementation):

- SVM with kernels
- Random forests and gradient boosting
- Gaussian mixture models (derive EM on paper)

> [!TIP]
> If you can explain a model's loss and update rule on a whiteboard, you don't need to code it. If you can't, code it.

## Done when

- [ ] The NumPy MLP trains on MNIST to above 95% test accuracy
- [ ] You can derive the MLP's backprop on a whiteboard without notes
- [ ] Every Phase 1 note has its interview questions answered, and the cross-topic questions in [Interview questions](interview-qa.md) are answered too

## Resources

- [Stanford CS229 lecture notes](https://cs229.stanford.edu/)
- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani)
- *Pattern Recognition and Machine Learning* (Bishop), chapters 1–4 and 9

## Results

| Build | Metric | Result |
| --- | --- | --- |
| [Linear regression](notes/linear-regression.md) | MSE on synthetic data (200 samples, 1 feature) | 0.262 with both methods; gradient descent within 0.1% of the closed form in 20 iterations |
| [Optimizers](../00-math/notes/optimization.md) | Steps to loss < 1e-6 on a quadratic with condition number 25 | Gradient descent 110, momentum 43, Adam 150 |
| Logistic regression | Test accuracy, breast cancer data (143 test samples) | 95.1–95.8% for L2 from 0 to 0.1 (majority class: 62.9%); L1 keeps 4 of 30 features at 95.1% |
| MLP on MNIST | Test accuracy | |
| PCA | Variance explained by top 50 components | |
