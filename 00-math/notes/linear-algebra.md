# Math refresher: linear algebra

**Phase:** 0 · **Related:** [probability](probability.md), [optimization](optimization.md), [linear regression](../../01-classical-ml/notes/linear-regression.md)

> [!NOTE]
> Linear algebra is the language of ML: data is a matrix, a model layer is a matrix, and training is calculus on matrices. Four ideas carry most of the weight: matrices as transformations, eigen-decomposition, the singular value decomposition (SVD), and matrix calculus for gradients.

## Intuition

A matrix is a **machine that transforms vectors**: it can rotate, stretch, squash and project them. Multiplying a vector by a matrix moves it somewhere else in space; multiplying two matrices chains two transformations.

In ML, the same object plays two roles:

- **Data:** a matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ holds $n$ samples as rows and $d$ features as columns.
- **Model:** a weight matrix $\mathbf{W}$ transforms each input vector into an output vector. Every linear layer, attention projection and LoRA adapter is one.

Most questions about a matrix come down to "what does this transformation do to space?" Eigen-decomposition and SVD answer that by finding the directions the matrix stretches the most and the least.

## Math

### Vectors, dot products and projection

The dot product $\mathbf{a}^\top \mathbf{b} = \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert \cos\theta$ measures how much two vectors point the same way. It is zero when they are orthogonal. Projecting $\mathbf{b}$ onto the direction of $\mathbf{a}$ gives

$$
\text{proj}_{\mathbf{a}}(\mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\mathbf{a}^\top \mathbf{a}} \mathbf{a}
$$

Least squares generalizes this: the prediction $\hat{\mathbf{y}}$ is the projection of $\mathbf{y}$ onto the space spanned by the columns of $\mathbf{X}$ (see [linear regression](../../01-classical-ml/notes/linear-regression.md)).

### Rank, column space and invertibility

The **column space** of $\mathbf{A}$ is every vector it can produce, $\lbrace \mathbf{A}\mathbf{x} \rbrace$. Its dimension is the **rank**. For a square matrix $\mathbf{A} \in \mathbb{R}^{d \times d}$, these all mean the same thing:

- $\mathbf{A}$ is invertible
- $\text{rank}(\mathbf{A}) = d$
- $\det(\mathbf{A}) \neq 0$
- no eigenvalue is zero
- $\mathbf{A}\mathbf{x} = \mathbf{0}$ only for $\mathbf{x} = \mathbf{0}$

If two features are copies of each other, $\mathbf{X}$ loses rank, $\mathbf{X}^\top\mathbf{X}$ becomes singular, and least squares has no unique answer.

### Eigen-decomposition

An eigenvector of a square matrix is a direction that the matrix only stretches, by a factor $\lambda$ called its eigenvalue:

$$
\mathbf{A}\mathbf{v} = \lambda \mathbf{v}
$$

A **symmetric** matrix ($\mathbf{A} = \mathbf{A}^\top$), such as a covariance matrix or a Hessian, has real eigenvalues and orthogonal eigenvectors, so it splits into rotate, scale, rotate back:

$$
\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top, \qquad \mathbf{Q}^\top \mathbf{Q} = \mathbf{I}
$$

A symmetric matrix is **positive semi-definite** (PSD) when $\mathbf{x}^\top \mathbf{A} \mathbf{x} \geq 0$ for every $\mathbf{x}$, which is the same as all eigenvalues being $\geq 0$. Covariance matrices are always PSD, because $\mathbf{x}^\top \boldsymbol{\Sigma} \mathbf{x}$ is the variance of the projected data, and a variance can't be negative.

### Singular value decomposition (SVD)

Every matrix, square or not, decomposes as

$$
\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top
$$

where $\mathbf{U}$ and $\mathbf{V}$ have orthonormal columns and $\boldsymbol{\Sigma}$ is diagonal with singular values $\sigma_1 \geq \sigma_2 \geq \dots \geq 0$. Read it right to left: rotate with $\mathbf{V}^\top$, stretch each axis by $\sigma_i$, rotate with $\mathbf{U}$.

SVD and eigen-decomposition are tied together:

$$
\mathbf{X}^\top \mathbf{X} = \mathbf{V} \boldsymbol{\Sigma}^2 \mathbf{V}^\top
$$

So the right singular vectors of $\mathbf{X}$ are the eigenvectors of $\mathbf{X}^\top\mathbf{X}$, and its eigenvalues are the squared singular values. This is why PCA can be computed with an SVD of the centred data, without ever forming the covariance matrix.

**Low-rank approximation.** Keeping only the top $k$ singular values gives the closest matrix to $\mathbf{X}$ that has rank $k$, in the least-squares sense (the Eckart–Young theorem):

$$
\mathbf{X}_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

### Condition number

The condition number measures how close a matrix is to being singular:

$$
\kappa(\mathbf{X}) = \frac{\sigma_{\max}}{\sigma_{\min}}
$$

A large $\kappa$ means small errors in the input become large errors in the solution. Because $\mathbf{X}^\top\mathbf{X}$ squares the singular values, it also squares the condition number: $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$. That is the main reason to solve least squares with `np.linalg.lstsq` (which works on $\mathbf{X}$ through an SVD) rather than inverting $\mathbf{X}^\top\mathbf{X}$. The condition number of the Hessian also sets how slowly gradient descent converges (see the [optimization](optimization.md) note).

### Matrix calculus

The convention here: the gradient of a scalar $f(\mathbf{w})$ with respect to $\mathbf{w}$ has **the same shape as $\mathbf{w}$**. Checking shapes catches most mistakes. The identities used throughout this repo:

| Function $f(\mathbf{w})$ | Gradient $\nabla_{\mathbf{w}} f$ |
| --- | --- |
| $\mathbf{a}^\top \mathbf{w}$ | $\mathbf{a}$ |
| $\mathbf{w}^\top \mathbf{w} = \lVert \mathbf{w} \rVert^2$ | $2\mathbf{w}$ |
| $\mathbf{w}^\top \mathbf{A} \mathbf{w}$ | $(\mathbf{A} + \mathbf{A}^\top)\mathbf{w}$, which is $2\mathbf{A}\mathbf{w}$ if $\mathbf{A}$ is symmetric |
| $\lVert \mathbf{X}\mathbf{w} - \mathbf{y} \rVert^2$ | $2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ |

**Chain rule.** For $\mathbf{z} = \mathbf{W}\mathbf{x}$ followed by a scalar loss $L(\mathbf{z})$, the gradients are

$$
\frac{\partial L}{\partial \mathbf{W}} = \frac{\partial L}{\partial \mathbf{z}} \mathbf{x}^\top, \qquad \frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}^\top \frac{\partial L}{\partial \mathbf{z}}
$$

These two lines are backpropagation through a linear layer: the weight gradient is an outer product, and the error flows backwards through $\mathbf{W}^\top$. The MLP note later in Phase 1 builds on exactly this.

## Diagram

How the SVD acts on a vector, read left to right:

```mermaid
flowchart LR
    x[Input vector x] --> R1["Rotate: Vᵀx"]
    R1 --> S["Stretch each axis by σᵢ"]
    S --> R2["Rotate: U(ΣVᵀx)"]
    R2 --> y["Output Xx"]
```

## Code

A quick check of the key facts in NumPy, on 100 samples where the 4th feature is almost a copy of the 1st:

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 3))
X = np.c_[X, X[:, 0] + 1e-6 * rng.normal(size=100)]   # near-collinear column

U, S, Vt = np.linalg.svd(X, full_matrices=False)
np.allclose(U @ np.diag(S) @ Vt, X)                     # True: X = U Σ Vᵀ
np.allclose(np.linalg.eigvalsh(X.T @ X)[::-1], S**2)    # True: eig(XᵀX) = σ²
np.linalg.cond(X)          # 2.43e+06
np.linalg.cond(X.T @ X)    # 5.88e+12, the square of cond(X)
```

The smallest singular value is about $6 \times 10^{-6}$: the matrix is nearly rank-deficient, and inverting $\mathbf{X}^\top\mathbf{X}$ would multiply rounding errors by about $10^{12}$. The damage is already visible: the smallest eigenvalue of $\mathbf{X}^\top\mathbf{X}$ comes out as $4.0567 \times 10^{-11}$, while the exact value $\sigma_{\min}^2$ is $4.0571 \times 10^{-11}$, so only 4 digits survive. The `allclose` check above still passes only because its absolute tolerance hides errors that small.

## Where it is used

- **Least squares and PCA** (Phase 1): projection, SVD and the normal equations.
- **Backpropagation** (Phase 1 MLP onwards): the matrix chain rule above, repeated layer by layer.
- **LoRA** (Phase 4): fine-tunes a model by adding a low-rank update $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, betting that the change a task needs has low rank.
- **Attention** (Phase 3): the scores $\mathbf{Q}\mathbf{K}^\top$ are dot products between every query and every key.
- **Quantization and compression** (Phase 8): low-rank factorization and the spread of singular values decide how much a layer can be compressed.
- **Kalman filters**: covariance matrices are PSD, and their eigenvectors are the axes of the uncertainty ellipse.

## Common pitfalls

> [!WARNING]
> Never solve a linear system with `np.linalg.inv(A) @ b`. Use `np.linalg.solve(A, b)`, or `np.linalg.lstsq` for least squares. It is faster and much more accurate when $\mathbf{A}$ is ill-conditioned.

- **`eig` instead of `eigh` for symmetric matrices.** `np.linalg.eigh` is faster, always returns real values and orthonormal vectors, and sorts eigenvalues in ascending order, so reverse them for "largest first".
- **Sign ambiguity.** If $\mathbf{v}$ is an eigenvector or singular vector, so is $-\mathbf{v}$. Two libraries can return opposite signs, so compare vectors up to sign.
- **`full_matrices=True` by default.** `np.linalg.svd` returns a square $n \times n$ $\mathbf{U}$, which is huge for many samples. Pass `full_matrices=False`.
- **Row vs column vectors.** NumPy stores samples as rows, so a layer is often written `X @ W.T` in code but $\mathbf{W}\mathbf{x}$ in the math. Check shapes at every step.
- **Calling a matrix "invertible" when it's only barely so.** A nonzero determinant says nothing about accuracy; the condition number does.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>What is the SVD, and how does it relate to eigen-decomposition?</summary>

Any matrix factors as $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$: a rotation, a scaling of each axis by a singular value, and another rotation. Eigen-decomposition only exists for some square matrices, but SVD exists for every matrix. They connect through $\mathbf{X}^\top\mathbf{X}$:

$$\mathbf{X}^\top\mathbf{X} = \mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$$

So the right singular vectors of $\mathbf{X}$ are the eigenvectors of $\mathbf{X}^\top\mathbf{X}$, and the eigenvalues are the squared singular values. For a symmetric PSD matrix, the SVD and the eigen-decomposition are the same.

</details>

<details markdown="1">
<summary>What is the rank of a matrix, and why does it matter in ML?</summary>

The rank is the number of linearly independent columns: the dimension of the space the matrix can produce. It matters in three ways. A rank-deficient data matrix (duplicate or collinear features) makes least squares non-unique and $\mathbf{X}^\top\mathbf{X}$ singular, which ridge regression fixes. Low rank also means compressibility: a weight matrix with a few large singular values can be approximated by a product of two thin matrices. LoRA uses this idea to fine-tune large models with a low-rank update instead of changing every weight.

</details>

<details markdown="1">
<summary>What does the condition number tell you, and why is inverting the matrix in the normal equations risky?</summary>

The condition number $\kappa = \sigma_{\max}/\sigma_{\min}$ says how much relative errors in the input can be amplified in the solution. With $\kappa = 10^{6}$ you can lose about 6 digits of precision. Forming $\mathbf{X}^\top\mathbf{X}$ squares the condition number, so a mildly ill-conditioned $\mathbf{X}$ with $\kappa = 10^{6}$ becomes $10^{12}$, close to the limit of double precision. Solving least squares through QR or SVD on $\mathbf{X}$ itself avoids that. In optimization, the condition number of the Hessian sets how slowly gradient descent converges.

</details>

<details markdown="1">
<summary>Why are the eigenvectors of a symmetric matrix orthogonal, and why is a covariance matrix positive semi-definite?</summary>

Take eigenpairs $(\lambda_1, \mathbf{v}_1)$ and $(\lambda_2, \mathbf{v}_2)$ with $\lambda_1 \neq \lambda_2$. Using symmetry, $\lambda_1 \mathbf{v}_1^\top\mathbf{v}_2 = (\mathbf{A}\mathbf{v}_1)^\top\mathbf{v}_2 = \mathbf{v}_1^\top\mathbf{A}\mathbf{v}_2 = \lambda_2 \mathbf{v}_1^\top\mathbf{v}_2$, so $(\lambda_1 - \lambda_2)\mathbf{v}_1^\top\mathbf{v}_2 = 0$ and the dot product must be zero. A covariance matrix is PSD because, for any direction $\mathbf{x}$, the quantity $\mathbf{x}^\top\boldsymbol{\Sigma}\mathbf{x}$ is the variance of the data projected onto $\mathbf{x}$, and a variance is never negative.

</details>

<details markdown="1">
<summary>Derive the gradient of the quadratic form wᵀAw.</summary>

Write it as a double sum, $f = \sum_i \sum_j w_i A_{ij} w_j$. Differentiating with respect to $w_k$ picks up the terms where $i = k$ and where $j = k$: $\partial f/\partial w_k = \sum_j A_{kj} w_j + \sum_i w_i A_{ik}$. In vector form:

$$\nabla_{\mathbf{w}}(\mathbf{w}^\top\mathbf{A}\mathbf{w}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{w}$$

For symmetric $\mathbf{A}$ this is $2\mathbf{A}\mathbf{w}$, which is the step used in the linear regression gradient.

</details>

<details markdown="1">
<summary>What is the gradient of a linear layer z = Wx with respect to W and x?</summary>

Given the upstream gradient $\mathbf{g} = \partial L/\partial \mathbf{z}$, each $z_i = \sum_j W_{ij} x_j$, so $\partial L/\partial W_{ij} = g_i x_j$. That is an outer product, and the input gradient sends the error back through the transpose:

$$\frac{\partial L}{\partial \mathbf{W}} = \mathbf{g}\mathbf{x}^\top, \qquad \frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}^\top\mathbf{g}$$

Shape check: $\mathbf{g}\mathbf{x}^\top$ has the same shape as $\mathbf{W}$, and $\mathbf{W}^\top\mathbf{g}$ the same shape as $\mathbf{x}$. For a batch stored as rows, the weight gradient becomes a sum of these outer products over the batch.

</details>

## References

- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) (Gilbert Strang): the classic course; lectures on projections, eigenvalues and SVD
- *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong), chapters 2–5: free online, written for ML
- [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf): reference for matrix calculus identities
