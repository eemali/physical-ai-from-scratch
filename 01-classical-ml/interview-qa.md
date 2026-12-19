# Phase 1: Interview questions

Every topic note ends with its own interview questions and answers. This page is the index: it links to them, lists the questions still waiting for their note, and holds the few questions that span several topics.

> [!TIP]
> Answer aloud first, then open the answer. If your answer needs more than about 5 sentences, the idea isn't clear yet.

## Answered in notes

| Note | Questions |
| --- | --- |
| [Math refresher: linear algebra](notes/math/linear-algebra.md#interview-questions) | SVD vs eigen-decomposition · rank · condition number · symmetric matrices and PSD · gradient of wᵀAw · gradient of a linear layer |
| [Math refresher: probability](notes/math/probability.md#interview-questions) | Cross-entropy from maximum likelihood · MLE vs MAP and L2 · KL divergence and its asymmetry · forward vs reverse KL · Bayes' rule example · biased variance estimate · why log-likelihood |
| [Math refresher: optimization](notes/math/optimization.md#interview-questions) | Learning-rate schedules · momentum and Adam vs gradient descent · stable learning rate and conditioning · mini-batch SGD and batch size · Adam with L2 vs AdamW · warmup · convexity and local minima |
| [Linear regression](notes/linear-regression.md#interview-questions) | Closed-form derivation · closed form vs gradient descent · MSE as maximum likelihood · assumptions and what breaks |

## Waiting for their note

These move into the note when it's written, and the note gets a row in the table above.

**Logistic regression and regularization**

- Why does L1 give sparse weights and L2 doesn't?
- Why is logistic regression a linear classifier even though it uses a sigmoid?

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

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, and keep math out of <summary> titles. -->

<details markdown="1">
<summary>Explain the bias-variance trade-off with an example.</summary>

_Answer to be written._

</details>

<details markdown="1">
<summary>When would you choose gradient boosting over a neural network?</summary>

_Answer to be written._

</details>

<details markdown="1">
<summary>How does a Kalman filter relate to Bayesian inference?</summary>

_Answer to be written._

</details>
