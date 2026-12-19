# Phase 0: Math foundations

This phase covers the linear algebra, probability and optimization that later phases rely on, at the depth that interviews test. Each note ends with its own interview questions, and the questions below connect results from more than one note.

| Note | Covers | Code |
| --- | --- | --- |
| [Linear algebra](notes/linear-algebra.md) | Projection, rank, eigen-decomposition, SVD, condition number, matrix calculus, backpropagation | None |
| [Probability](notes/probability.md) | Expectation and covariance, Bayes' rule, the Gaussian distribution, MLE and MAP estimation, entropy, cross-entropy and KL divergence | None |
| [Optimization](notes/optimization.md) | Convexity, gradient descent and conditioning, mini-batch SGD, momentum, RMSProp, Adam and AdamW, learning-rate schedules | [`optimizers.py`](code/optimizers.py) |

## Cross-topic interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>Why is ridge regression both a MAP estimate and a fix for ill-conditioning?</summary>

**The L2 penalty comes from a Gaussian prior on the weights, and the same term adds $\lambda\mathbf{I}$ to $\mathbf{X}^\top\mathbf{X}$, which raises every eigenvalue.**

- With Gaussian noise of variance $\sigma^2$ and a Gaussian prior of variance $\tau^2$ on the weights, the MAP estimate minimizes the ridge loss with $\lambda = \sigma^2 / \tau^2$ ([probability](notes/probability.md)).
- The ridge solution is $(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$. Adding $\lambda\mathbf{I}$ raises every eigenvalue of $\mathbf{X}^\top\mathbf{X}$ by $\lambda$, so the matrix is always invertible and its condition number falls ([linear algebra](notes/linear-algebra.md)).
- A stronger prior, meaning a smaller $\tau^2$, therefore gives a larger $\lambda$, more shrinkage of the weights and better conditioning.

</details>

<details markdown="1">
<summary>Why does the condition number matter both for solving least squares and for training with gradient descent?</summary>

**It limits the accuracy of a direct solve and the speed of an iterative one.**

- In a direct solve, rounding errors can be amplified by up to $\kappa$, and forming $\mathbf{X}^\top\mathbf{X}$ squares it ([linear algebra](notes/linear-algebra.md)).
- In gradient descent, the learning rate must stay below $2 / \lambda_{\max}$. With a learning rate of $1 / \lambda_{\max}$, the error along the flattest direction shrinks only by a factor of $1 - 1/\kappa$ per step, so the number of steps grows in proportion to $\kappa$ ([optimization](notes/optimization.md)).
- Feature standardization and ridge regression help in both cases, because both reduce the condition number.

</details>
