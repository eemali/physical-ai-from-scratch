# Linear algebra

**Phase:** 0 · **Related:** [probability](probability.md), [optimization](optimization.md), [linear regression](../../01-classical-ml/notes/linear-regression.md)

> [!NOTE]
> Machine learning represents data and model layers as matrices, and trains models with gradients computed through them. This note covers projection, rank, eigen-decomposition, the singular value decomposition (SVD), the condition number, matrix calculus and backpropagation.

## Introduction

- **A matrix is a linear transformation:** multiplying a vector by a matrix rotates, stretches or projects it, and multiplying two matrices applies two transformations in sequence.
- **Data:** a matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ holds $n$ samples as rows and $d$ features as columns.
- **Model:** a weight matrix $\mathbf{W}$ maps each input vector to an output vector. Linear layers, attention projections and LoRA adapters are all weight matrices.
- **Training:** the gradients of the loss with respect to these matrices follow from matrix calculus, and backpropagation computes them layer by layer.
- **Eigen-decomposition and SVD** describe a matrix by the directions it stretches most and least. Those directions explain PCA, conditioning and low-rank compression.

## Core

### 1. Dot product and projection

The dot product measures how much two vectors point in the same direction:

$$
\mathbf{a}^\top \mathbf{b} = \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert \cos\theta
$$

It is positive when the vectors point the same way, zero when they are orthogonal, and negative when they point in opposite directions. The projection of $\mathbf{b}$ onto the direction of $\mathbf{a}$ is the part of $\mathbf{b}$ that lies along $\mathbf{a}$:

$$
\text{proj}_{\mathbf{a}}(\mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\mathbf{a}^\top \mathbf{a}} \mathbf{a}
$$

**Example:** for $\mathbf{a} = [1 \enspace 0]^\top$ and $\mathbf{b} = [3 \enspace 4]^\top$, the projection is $[3 \enspace 0]^\top$: the part of $\mathbf{b}$ along the first axis.

**In ML:** the least-squares prediction $\hat{\mathbf{y}}$ is the projection of $\mathbf{y}$ onto the space spanned by the columns of $\mathbf{X}$ (see [linear regression](../../01-classical-ml/notes/linear-regression.md)). Attention scores are dot products between queries and keys.

### 2. Rank and invertibility

The **column space** of $\mathbf{A}$ is the set of all vectors $\mathbf{A}\mathbf{x}$ that it can produce. Its dimension is the **rank**, which equals the number of linearly independent columns. For a square matrix $\mathbf{A} \in \mathbb{R}^{d \times d}$, the following statements are equivalent:

| Statement | Meaning |
| --- | --- |
| $\mathbf{A}$ is invertible | Every output comes from exactly one input |
| $\text{rank}(\mathbf{A}) = d$ | All columns are linearly independent |
| $\det(\mathbf{A}) \neq 0$ | The transformation does not flatten space |
| No eigenvalue is zero | The matrix scales every eigenvector by a nonzero factor |
| $\mathbf{A}\mathbf{x} = \mathbf{0}$ only for $\mathbf{x} = \mathbf{0}$ | Only the zero vector is mapped to zero |

**Example:** the following matrix has rank 1, because the second column is twice the first:

$$\mathbf{A} = \begin{bmatrix} 1 & 2 \cr 2 & 4 \end{bmatrix}$$

Its determinant is $1 \times 4 - 2 \times 2 = 0$, so it is not invertible.

**In ML:** if two features are copies of each other, $\mathbf{X}$ loses rank, $\mathbf{X}^\top\mathbf{X}$ is not invertible, and least squares has no unique solution. Ridge regression restores a unique solution (see section 5).

### 3. Eigen-decomposition

An eigenvector $\mathbf{v}$ of a square matrix is a direction that the matrix only stretches, without rotating it. The stretch factor $\lambda$ is the eigenvalue:

$$
\mathbf{A}\mathbf{v} = \lambda \mathbf{v}
$$

A **symmetric** matrix ($\mathbf{A} = \mathbf{A}^\top$), such as a covariance matrix or a Hessian, has real eigenvalues and orthogonal eigenvectors. It can therefore be written as a rotation, a scaling along the axes, and the rotation back:

$$
\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top, \qquad \mathbf{Q}^\top \mathbf{Q} = \mathbf{I}
$$

Here the columns of $\mathbf{Q}$ are the eigenvectors and $\boldsymbol{\Lambda}$ is the diagonal matrix of eigenvalues.

- **A symmetric matrix is positive semi-definite (PSD) when all its eigenvalues are at least zero.**

    Equivalently, $\mathbf{x}^\top \mathbf{A} \mathbf{x} \geq 0$ for every vector $\mathbf{x}$.

- **A covariance matrix is always PSD.**

    Let $\mathbf{z}$ be one data sample with mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{z} - \boldsymbol{\mu})(\mathbf{z} - \boldsymbol{\mu})^\top]$. Projecting the centered sample onto a direction $\mathbf{x}$ gives the number $\mathbf{x}^\top(\mathbf{z} - \boldsymbol{\mu})$. The variance of these numbers is exactly $\mathbf{x}^\top \boldsymbol{\Sigma} \mathbf{x}$, and a variance, being an average of squares, cannot be negative.

**Example:** the following matrix has eigenvalue 3 along $[1 \enspace 1]^\top$ and eigenvalue 1 along $[1 \enspace -1]^\top$:

$$\mathbf{A} = \begin{bmatrix} 2 & 1 \cr 1 & 2 \end{bmatrix}$$

It stretches vectors three times along the diagonal and leaves the other diagonal unchanged.

**In ML:** the eigenvectors of a covariance matrix are the principal components used in PCA and the axes of the uncertainty ellipse in a Kalman filter. The eigenvalues of a Hessian describe the curvature that controls gradient descent (see [optimization](optimization.md)).

### 4. Singular value decomposition (SVD)

Every matrix, square or not, can be written as

$$
\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top
$$

where $\mathbf{U}$ and $\mathbf{V}$ have orthonormal columns and $\boldsymbol{\Sigma}$ is diagonal with the singular values $\sigma_1 \geq \sigma_2 \geq \dots \geq 0$. Read from right to left, $\mathbf{X}$ acts on a vector in three steps: it rotates the vector with $\mathbf{V}^\top$, stretches each axis by $\sigma_i$, and rotates the result with $\mathbf{U}$.

> [!IMPORTANT]
> $\mathbf{X}^\top \mathbf{X} = \mathbf{V} \boldsymbol{\Sigma}^2 \mathbf{V}^\top$: the right singular vectors of $\mathbf{X}$ are the eigenvectors of $\mathbf{X}^\top\mathbf{X}$, and its eigenvalues are the squared singular values.

- **Keeping the $k$ largest singular values gives the closest matrix of rank $k$ to $\mathbf{X}$.**

    The approximation is $\mathbf{X}_k = \sum _{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$, and no other matrix of rank at most $k$ has a smaller error (the Eckart–Young theorem).

- **The singular values of a symmetric matrix are the absolute values of its eigenvalues, $\sigma_i = \lvert \lambda_i \rvert$.**

    They therefore equal the eigenvalues only when the matrix is also PSD.

**Example:** the symmetric PSD matrix in section 3 has eigenvalues 3 and 1, and the same singular values. In contrast, the following matrix is symmetric but not PSD: its eigenvalues are 1 and −1, while its singular values are 1 and 1.

$$\begin{bmatrix} 0 & 1 \cr 1 & 0 \end{bmatrix}$$

**In ML:** PCA is computed from the SVD of the centered data, without forming the covariance matrix. LoRA fine-tunes a model with a low-rank update $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, and model compression keeps only the largest singular values of each layer.

### 5. Condition number

The condition number of a matrix is the ratio of its largest to its smallest singular value:

$$
\kappa(\mathbf{A}) = \frac{\sigma_{\max}}{\sigma_{\min}} \geq 1
$$

- **The condition number measures how much the solution $\mathbf{x}$ of $\mathbf{A}\mathbf{x} = \mathbf{b}$ can change when $\mathbf{b}$ changes slightly.**

    A small error in $\mathbf{b}$, from measurement noise or rounding, can produce a relative error in $\mathbf{x}$ up to $\kappa$ times larger. A condition number close to 1 means the problem is well-conditioned. A large condition number means it is ill-conditioned, or close to singular.

<details markdown="1">
<summary>Intuition: two lines</summary>

In a 2 × 2 system, each equation is a line, and the solution is the point where the lines intersect:

- If the lines cross at a right angle, shifting one line slightly moves the intersection only slightly ($\kappa = 1$).
- If the lines are nearly parallel, the same shift moves the intersection far along the lines ($\kappa$ is large).
- If the lines are exactly parallel, there is no unique intersection: the matrix is singular, and $\kappa$ is infinite.

For example, the lines $x + y = 2$ and $x + 1.1y = 2.1$ intersect at $[1 \enspace 1]^\top$, and their matrix has $\kappa \approx 42$. Shifting the second line by $0.05$ moves the intersection by about $0.71$. For two perpendicular lines through the same point, the same shift moves it by only about $0.035$.

</details>

- **A condition number of $10^k$ can cost about $k$ digits of precision.**

    Double precision (`float64`) stores about 16 significant digits, so every number carries a rounding error of about $10^{-16}$. Solving the system can multiply this error by up to $\kappa$, giving an error of about $\kappa \times 10^{-16}$. A condition number of $10^k$ therefore leaves only about $16 - k$ correct digits, and at $10^{16}$ none remain. Single precision (`float32`), common in deep learning, keeps only about 7 digits, so the same condition number does more damage there.

> [!IMPORTANT]
> Forming $\mathbf{X}^\top\mathbf{X}$ squares the condition number: $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$. Least squares should therefore be solved from $\mathbf{X}$ itself, with QR or SVD (for example `torch.linalg.lstsq`), not by inverting $\mathbf{X}^\top\mathbf{X}$. In general, solve a linear system with `torch.linalg.solve` rather than computing an inverse, which is slower and less accurate.

- **Ridge regression improves conditioning.**

    Adding $\lambda\mathbf{I}$ shifts every eigenvalue of $\mathbf{X}^\top\mathbf{X}$ from $\sigma_i^2$ to $\sigma_i^2 + \lambda$, which gives $\kappa(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I}) = (\sigma_{\max}^2 + \lambda) / (\sigma_{\min}^2 + \lambda)$. This is finite even when $\mathbf{X}$ is rank-deficient.

**In ML:** a large condition number of the Hessian slows gradient descent, and feature standardization and normalization layers reduce it (see [optimization](optimization.md)).

### 6. Matrix calculus

The gradient of a scalar with respect to a variable has the same shape as that variable. Checking shapes catches most mistakes in derivations and code.

| Function $f(\mathbf{w})$ | Gradient $\nabla_{\mathbf{w}} f$ | Key step |
| --- | --- | --- |
| $\mathbf{a}^\top \mathbf{w}$ | $\mathbf{a}$ | $\frac{\partial}{\partial w_k} \sum_i a_i w_i = a_k$ |
| $\mathbf{w}^\top \mathbf{w} = \lVert \mathbf{w} \rVert^2$ | $2\mathbf{w}$ | $\frac{\partial}{\partial w_k} \sum_i w_i^2 = 2 w_k$ |
| $\mathbf{w}^\top \mathbf{A} \mathbf{w}$ | $(\mathbf{A} + \mathbf{A}^\top)\mathbf{w}$, which is $2\mathbf{A}\mathbf{w}$ for symmetric $\mathbf{A}$ | $\frac{\partial}{\partial w_k} \sum_i \sum_j w_i A_{ij} w_j = \sum_j A_{kj} w_j + \sum_i A_{ik} w_i$ |
| $\lVert \mathbf{X}\mathbf{w} - \mathbf{y} \rVert^2$ | $2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | $\mathbf{w}^\top \mathbf{X}^\top \mathbf{X} \mathbf{w} - 2\mathbf{y}^\top \mathbf{X} \mathbf{w} + \mathbf{y}^\top \mathbf{y}$, then rows 1 and 3 |

The Jacobian $\mathbf{J}$ of $\mathbf{z} \in \mathbb{R}^m$ with respect to $\mathbf{x} \in \mathbb{R}^n$ is the $m \times n$ matrix with entries $J_{ij} = \partial z_i / \partial x_j$. For a scalar loss $L$ that depends on $\mathbf{x}$ through $\mathbf{z}$, the chain rule gives $\nabla_{\mathbf{x}} L = \mathbf{J}^\top \nabla_{\mathbf{z}} L$.

The Hessian $\mathbf{H} = \nabla^2 f$ is the matrix of second derivatives, $H_{ij} = \partial^2 f / \partial w_i \partial w_j$, which is symmetric for smooth functions. Its eigenvalues give the curvature in each direction. A function whose Hessian is PSD everywhere is convex, and the condition number $\lambda_{\max} / \lambda_{\min}$ measures how much steeper it is in some directions than in others. For least squares, differentiating the gradient $2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ again gives $\mathbf{H} = 2\mathbf{X}^\top\mathbf{X}$. It is PSD because $\mathbf{v}^\top \mathbf{H} \mathbf{v} = 2 \lVert \mathbf{X}\mathbf{v} \rVert^2 \geq 0$, so the loss is convex, with condition number $\kappa(\mathbf{X})^2$.

### 7. Backpropagation

Backpropagation computes vector-Jacobian products, not full Jacobians. Each layer receives the gradient with respect to its output and returns $\mathbf{J}^\top$ times that gradient, which is the gradient with respect to its input. It computes this product directly, without forming $\mathbf{J}$. For example, the Jacobian of ReLU on 4096 units has about 16.8 million entries, while the product needs only 4096 multiplications. Because the loss is a single number, one backward pass from the loss gives the gradients of all parameters, at about the cost of the forward pass. This approach is called reverse-mode differentiation; computing the gradients in the forward direction instead would need one pass per parameter.

| Layer | Forward | Gradient for parameters | Gradient for input |
| --- | --- | --- | --- |
| Linear | $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ | $\mathbf{g}\mathbf{x}^\top$ for $\mathbf{W}$, and $\mathbf{g}$ for $\mathbf{b}$ | $\mathbf{W}^\top\mathbf{g}$ |
| Linear, batch stored as rows | $\mathbf{Z} = \mathbf{X}\mathbf{W}^\top + \mathbf{b}$ | $\mathbf{G}^\top\mathbf{X}$ for $\mathbf{W}$, and the sum of the rows of $\mathbf{G}$ for $\mathbf{b}$ | $\mathbf{G}\mathbf{W}$ |
| Elementwise activation | $\mathbf{a} = f(\mathbf{z})$ | None | $\partial L / \partial \mathbf{a} \odot f'(\mathbf{z})$ |
| Softmax with cross-entropy loss | $\mathbf{p} = \text{softmax}(\mathbf{z})$ | None | $\mathbf{p} - \mathbf{y}$ |

Here $\mathbf{g} = \partial L / \partial \mathbf{z}$ and $\mathbf{G} = \partial L / \partial \mathbf{Z}$ have the same shapes as $\mathbf{z}$ and $\mathbf{Z}$, $\mathbf{b}$ is added to every row in the batch form, $\odot$ is the elementwise product, and $\mathbf{y}$ is the one-hot label. Each gradient has the shape of its variable: for $\mathbf{W} \in \mathbb{R}^{m \times n}$, the outer product $\mathbf{g}\mathbf{x}^\top$ is also $m \times n$. The batch form is the one used in code, as in PyTorch's `nn.Linear`.

<details markdown="1">
<summary>Derivation of the linear layer gradients</summary>

Each output is $z_i = \sum_j W_{ij} x_j + b_i$, and $g_i$ is the derivative of $L$ with respect to $z_i$.

**Weight:** $W_{ij}$ affects only $z_i$, with $\partial z_i / \partial W_{ij} = x_j$. The derivative of $L$ with respect to $W_{ij}$ is therefore $g_i x_j$, and these entries form the outer product $\mathbf{g}\mathbf{x}^\top$.

**Bias:** $b_i$ affects only $z_i$, with derivative 1, so the gradient is $\mathbf{g}$.

**Input:** $x_j$ affects every output $z_i$, with $\partial z_i / \partial x_j = W_{ij}$. Summing over all outputs gives $\sum_i W_{ij} g_i$, which is entry $j$ of $\mathbf{W}^\top\mathbf{g}$.

For a batch, each sample contributes its own outer product, and their sum is $\mathbf{G}^\top\mathbf{X}$. The bias gradient likewise sums $\mathbf{g}$ over the samples.

</details>

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>What is the SVD, and how does it relate to eigen-decomposition?</summary>

**Every matrix has an SVD, $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$; its right singular vectors are the eigenvectors of $\mathbf{X}^\top\mathbf{X}$, whose eigenvalues are the squared singular values.**

- The SVD rotates a vector, scales each axis by a singular value, and rotates again.
- Eigen-decomposition exists only for some square matrices, while the SVD exists for every matrix.
- The link comes from $\mathbf{X}^\top\mathbf{X} = \mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$, which is an eigen-decomposition of $\mathbf{X}^\top\mathbf{X}$.
- For a symmetric matrix, $\sigma_i = \lvert \lambda_i \rvert$, so the two decompositions coincide when the matrix is PSD.

</details>

<details markdown="1">
<summary>What is the rank of a matrix, and why does it matter in ML?</summary>

**The rank is the number of linearly independent columns, which is the dimension of the space the matrix can produce; low rank means redundant features or a compressible matrix.**

- Duplicate or collinear features make $\mathbf{X}$ rank-deficient, so $\mathbf{X}^\top\mathbf{X}$ is singular and least squares has no unique solution. Ridge regression restores a unique solution.
- A weight matrix with only a few large singular values is close to a low-rank matrix, so it can be approximated by the product of two thin matrices.
- LoRA uses this idea to fine-tune a large model with a low-rank update $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ instead of changing every weight.

</details>

<details markdown="1">
<summary>What does the condition number tell you, and why is inverting the matrix in the normal equations risky?</summary>

**The condition number $\kappa = \sigma_{\max} / \sigma_{\min}$ bounds how much relative errors in the input are amplified in the solution, and forming $\mathbf{X}^\top\mathbf{X}$ squares it.**

- A condition number of $10^k$ can cost about $k$ of the 16 digits available in `float64`.
- With $\kappa(\mathbf{X}) = 10^6$, the normal equations have $\kappa(\mathbf{X}^\top\mathbf{X}) = 10^{12}$, which leaves only about 4 correct digits.
- Solving from $\mathbf{X}$ itself with QR or SVD, as `torch.linalg.lstsq` does, avoids the squaring.
- In optimization, the condition number of the Hessian sets how slowly gradient descent converges.

</details>

<details markdown="1">
<summary>Why are the eigenvectors of a symmetric matrix orthogonal?</summary>

**Symmetry lets the matrix move across a dot product, which forces eigenvectors with different eigenvalues to be orthogonal.**

- Take eigenpairs $(\lambda_1, \mathbf{v}_1)$ and $(\lambda_2, \mathbf{v}_2)$ with $\lambda_1 \neq \lambda_2$. Because $\mathbf{A}^\top = \mathbf{A}$, we have $(\mathbf{A}\mathbf{v}_1)^\top\mathbf{v}_2 = \mathbf{v}_1^\top\mathbf{A}\mathbf{v}_2$.
- The left side equals $\lambda_1 \mathbf{v}_1^\top\mathbf{v}_2$ and the right side equals $\lambda_2 \mathbf{v}_1^\top\mathbf{v}_2$, so $(\lambda_1 - \lambda_2)\mathbf{v}_1^\top\mathbf{v}_2 = 0$. Because $\lambda_1 \neq \lambda_2$, the dot product $\mathbf{v}_1^\top\mathbf{v}_2$ is zero.
- For a repeated eigenvalue, the eigenvectors span a subspace, and an orthogonal basis can be chosen inside it. This is why every symmetric matrix can be written as $\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$.

</details>

<details markdown="1">
<summary>Why does backpropagation use reverse-mode differentiation?</summary>

**The loss is a single number, so one backward pass gives the gradients of all parameters, while forward mode would need one pass per parameter.**

- Reverse mode multiplies the chain of Jacobians starting from the gradient of the loss, so every step is a cheap vector-Jacobian product.
- Forward mode starts from one input direction, so each pass gives the derivative with respect to only one parameter.
- Forward mode is the better choice only when there are few inputs and many outputs.

</details>

<details markdown="1">
<summary>What are the gradients of a linear layer with respect to its weights, bias and input?</summary>

**For $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ and $\mathbf{g} = \partial L / \partial \mathbf{z}$, the gradients are $\mathbf{g}\mathbf{x}^\top$ for $\mathbf{W}$, $\mathbf{g}$ for $\mathbf{b}$, and $\mathbf{W}^\top\mathbf{g}$ for $\mathbf{x}$.**

- Each output is $z_i = \sum_j W_{ij} x_j + b_i$, so the derivative with respect to $W_{ij}$ is $g_i x_j$, which is entry $(i, j)$ of the outer product $\mathbf{g}\mathbf{x}^\top$.
- Shape check: $\mathbf{g}\mathbf{x}^\top$ has the shape of $\mathbf{W}$, and $\mathbf{W}^\top\mathbf{g}$ has the shape of $\mathbf{x}$.
- For a batch stored as rows, $\mathbf{Z} = \mathbf{X}\mathbf{W}^\top + \mathbf{b}$, the gradients are $\mathbf{G}^\top\mathbf{X}$ for $\mathbf{W}$, the sum of the rows of $\mathbf{G}$ for $\mathbf{b}$, and $\mathbf{G}\mathbf{W}$ for $\mathbf{X}$.

</details>

## References

- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) (Gilbert Strang): the classic course, with lectures on projections, eigenvalues and the SVD.
- [*Mathematics for Machine Learning*](https://mml-book.github.io/) (Deisenroth, Faisal, Ong), chapters 2 to 5: a free book written for machine learning, covering linear algebra, matrix decompositions and vector calculus.
- [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) (Petersen, Pedersen): a reference for matrix calculus identities.
- [CS231n notes on backpropagation](https://cs231n.github.io/optimization-2/) (Stanford): a short explanation of backpropagation with worked examples.
