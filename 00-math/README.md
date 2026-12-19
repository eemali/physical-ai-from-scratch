# Phase 0: Math foundations

**Completed in December 2026, before Phase 1**

This phase collects the mathematics that every later phase relies on. The aim is not a complete course, but a working command of the ideas that appear again and again in machine learning: enough to derive a loss or an update rule on a whiteboard and to recognize numerical problems in code.

The notes are referenced from the later phases wherever a result is used. For example, the linear regression note relies on projection and the condition number, and the logistic regression note relies on cross-entropy and maximum a posteriori estimation.

```mermaid
flowchart LR
    LA[Linear algebra] --> OPT[Optimization]
    PR[Probability] --> OPT
    LA --> ML[Phase 1 onwards: models and training]
    PR --> ML
    OPT --> ML
```

## Notes

| Note | Topics |
| --- | --- |
| [Linear algebra](notes/linear-algebra.md) | Projection, rank, eigen-decomposition, singular value decomposition, condition number, matrix calculus for gradients |
| [Probability](notes/probability.md) | Expectation and covariance, Bayes' rule, the Gaussian distribution, maximum likelihood and MAP estimation, entropy, cross-entropy and KL divergence |
| [Optimization](notes/optimization.md) | Convexity, gradient descent and conditioning, mini-batch SGD, momentum, RMSProp and Adam, AdamW, learning-rate schedules |

Each note ends with interview questions and their answers. The [interview questions page](interview-qa.md) lists them by note.

## Code

| Code | Contents |
| --- | --- |
| [`optimizers.py`](code/optimizers.py) | Gradient descent, momentum and Adam on a two-dimensional quadratic, and a warmup-plus-cosine learning-rate schedule |
| [`test_optimizers.py`](code/test_optimizers.py) | Tests for the stability limit of gradient descent, the speed-up from momentum, Adam's first step and the schedule |

## Results

| Experiment | Metric | Result |
| --- | --- | --- |
| [Optimizers](notes/optimization.md) on a quadratic with condition number 25 | Steps until the loss is below 1e-6 | Gradient descent 110, momentum 43, Adam 150 |
| Gradient descent near its stability limit, $2 / \lambda_{\max} = 0.08$ | Loss after 500 steps | Learning rate 0.079: converges; learning rate 0.081: diverges to 2.6e+12 |

## Resources

- *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong): linear algebra, probability and optimization written for machine learning
- [MIT 18.06SC Linear Algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) (Gilbert Strang)
- *Deep Learning* (Goodfellow, Bengio, Courville), chapters 2–4 and 8
