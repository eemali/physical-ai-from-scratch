# Phase 1: Classical ML

**Weeks 1–2 · 22 Dec 2026 to 4 Jan 2027**

A fast revision of the classical models that everything later builds on. The goal is not to relearn machine learning, but to make the foundations clear enough to derive on a whiteboard and to implement without help. The mathematics these models use is collected in [Phase 0: Math foundations](../00-math/README.md).

```mermaid
flowchart TB
    subgraph W1[Week 1]
        direction LR
        L[Linear and logistic regression] --> R[Regularization and evaluation]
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
| Supervised models | [Linear](notes/linear-regression.md) and [logistic](notes/logistic-regression.md) regression, L1/L2 regularization, SVM and kernels, decision trees, random forests, gradient boosting |
| Evaluation | Bias-variance trade-off, cross-validation, precision/recall, ROC-AUC, calibration, class imbalance |
| Unsupervised | k-means, Gaussian mixture models with EM, and their link to Kalman filtering |

## What to build

Implement from scratch in NumPy:

- [x] Linear regression with gradient descent and the closed-form solution ([note](notes/linear-regression.md))
- [x] Logistic regression with L2 regularization ([note](notes/logistic-regression.md))
- [ ] PCA via SVD on a small image dataset
- [ ] k-means
- [ ] Decision tree classifier (Gini split)
- [ ] 2-layer MLP with hand-written backprop and a gradient check

Use scikit-learn or XGBoost, with the focus on understanding rather than reimplementation:

- SVM with kernels
- Random forests and gradient boosting
- Gaussian mixture models (derive EM on paper)

> [!TIP]
> If you can explain a model's loss and update rule on a whiteboard, it is not necessary to implement it. If you cannot, implement it.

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
| [Logistic regression](notes/logistic-regression.md) | Test accuracy, breast cancer data (143 test samples) | 95.1–95.8% for L2 from 0 to 0.1 (majority class: 62.9%); L1 keeps 4 of 30 features at 95.1% |
| MLP on MNIST | Test accuracy | |
| PCA | Variance explained by top 50 components | |
