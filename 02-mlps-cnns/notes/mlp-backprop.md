# MLPs and backpropagation

**Phase:** 2 · **Code:** [`mlp.py`](../code/mlp.py) · **Related:** [logistic regression](../../01-classical-ml/notes/logistic-regression.md), [linear algebra](../../00-math/notes/linear-algebra.md), [optimization](../../00-math/notes/optimization.md)

> [!NOTE]
> A multilayer perceptron (MLP) stacks layers of linear maps with nonlinear functions between them, and it is the building block of every later network in this repository. Backpropagation computes the gradient of the loss with respect to every weight in one backward pass, which is what makes training such networks possible. This note builds both up from logistic regression, with small worked examples and a network whose gradients are written by hand.

## Introduction

- **What an MLP is:** a chain of layers. Each layer takes a linear combination of its inputs and passes it through a nonlinear activation function. The last layer produces the output, such as class scores.
- **Why it matters:** an MLP can learn its own features from raw inputs, instead of relying on hand-made ones, and the same pieces reappear inside CNNs, transformers and robot policies.
- **How it is trained:** by gradient descent on a loss, as in the [optimization](../../00-math/notes/optimization.md) note. Backpropagation applies the chain rule from the loss back through the layers, so all the gradients come out of one backward pass.

## Core

### 1. From logistic regression to an MLP

**A neuron.** A neuron computes a weighted sum of its inputs plus a bias, then applies an activation function $f$:

$$
z = \mathbf{w}^\top \mathbf{x} + b, \qquad a = f(z)
$$

Logistic regression is a single neuron whose activation is the sigmoid (see the [logistic regression](../../01-classical-ml/notes/logistic-regression.md) note). An MLP connects many neurons in layers.

**A layer.** A layer applies many neurons, also called units, to the same input at once. Layer $l$ takes the previous layer's activations $\mathbf{a}^{l-1}$ and computes:

$$
\mathbf{z}^{l} = \mathbf{W}^{l} \mathbf{a}^{l-1} + \mathbf{b}^{l}, \qquad \mathbf{a}^{l} = f(\mathbf{z}^{l})
$$

Row $j$ of the weight matrix $\mathbf{W}^{l}$ holds the weights of neuron $j$, so $\mathbf{W}^{l}$ has one row per neuron in layer $l$ and one column per neuron in layer $l - 1$. The vector $\mathbf{z}^{l}$ holds the pre-activations and $\mathbf{a}^{l}$ the activations; $f$ is applied to each entry separately.

**An MLP.** The input is $\mathbf{a}^{0} = \mathbf{x}$. Each hidden layer feeds the next, and the last layer usually has no activation of its own: its outputs are passed to the loss, for example as class scores called logits. Computing all the layers in order, from the input to the output, is the forward pass.

```mermaid
flowchart LR
    x1(("x1")) --> h1(("h1"))
    x1 --> h2(("h2"))
    x1 --> h3(("h3"))
    x2(("x2")) --> h1
    x2 --> h2
    x2 --> h3
    h1 --> y(("output"))
    h2 --> y
    h3 --> y
```

The diagram shows an MLP with 2 inputs, one hidden layer of 3 neurons and 1 output. Every neuron is connected to every neuron in the previous layer, so such layers are called fully connected or dense.

**Example:** the network trained on the digits in section 4 has 64 inputs, one hidden layer of 128 neurons and 10 outputs. Its weight matrices have shapes $128 \times 64$ and $10 \times 128$, so it has $64 \cdot 128 + 128 + 128 \cdot 10 + 10 = 9610$ parameters.

- **Without a nonlinearity, an MLP is just a linear model.**

    Two linear layers in a row give $\mathbf{W}^{2} (\mathbf{W}^{1} \mathbf{x} + \mathbf{b}^{1}) + \mathbf{b}^{2} = (\mathbf{W}^{2} \mathbf{W}^{1}) \mathbf{x} + (\mathbf{W}^{2} \mathbf{b}^{1} + \mathbf{b}^{2})$, which is again one linear map. However many linear layers are stacked, the result can only draw straight decision boundaries. The activation function between the layers is what lets the network represent boundaries that are not straight lines.

**Example: XOR.** The XOR problem has four points: $[0 \enspace 0]^\top$ and $[1 \enspace 1]^\top$ belong to class 0, and $[0 \enspace 1]^\top$ and $[1 \enspace 0]^\top$ to class 1. No straight line separates the two classes, so every linear model fails; the best least-squares fit predicts 0.5 for every point. An MLP with two ReLU hidden units, where $\text{ReLU}(z) = \max(0, z)$, solves it with these hand-set weights:

$$
h_1 = \text{ReLU}(x_1 + x_2), \qquad h_2 = \text{ReLU}(x_1 + x_2 - 1), \qquad \hat{y} = h_1 - 2 h_2
$$

| Input $[x_1 \enspace x_2]^\top$ | $h_1$ | $h_2$ | Output $\hat{y}$ | Class |
| --- | --- | --- | --- | --- |
| $[0 \enspace 0]^\top$ | 0 | 0 | 0 | 0 |
| $[0 \enspace 1]^\top$ | 1 | 0 | 1 | 1 |
| $[1 \enspace 0]^\top$ | 1 | 0 | 1 | 1 |
| $[1 \enspace 1]^\top$ | 2 | 1 | 0 | 0 |

![XOR: the best linear model predicts 0.5 everywhere, while the MLP with two hidden ReLU units separates the classes](../assets/mlp-xor.png)

- **The hidden layers learn new features, and the last layer is a linear model on them.**

    In the XOR example, the hidden layer maps the four inputs to the new coordinates $[h_1 \enspace h_2]^\top$: $[0 \enspace 0]^\top$, $[1 \enspace 0]^\top$, $[1 \enspace 0]^\top$ and $[2 \enspace 1]^\top$. In these coordinates the two classes can be separated by the straight line $h_1 - 2 h_2 = 0.5$, which is what the output layer computes. Training finds such features automatically, which is why MLPs need far less feature engineering than linear models.

### 2. Activation functions

![Sigmoid, tanh, ReLU, leaky ReLU and GELU in one panel, and their derivatives in another](../assets/activations.png)

The left panel shows the common activation functions, and the right panel their derivatives. The derivative matters as much as the function: during backpropagation, every gradient that flows back through a neuron is multiplied by $f'(z)$.

**Sigmoid.** $\sigma(z) = 1 / (1 + e^{-z})$ squashes any input into $(0, 1)$. Its derivative is $\sigma(z)(1 - \sigma(z))$, which is at most 0.25, at $z = 0$, and close to zero for large positive or negative inputs.

**Tanh.** $\tanh(z)$ squashes inputs into $(-1, 1)$. It is a shifted and scaled sigmoid, $\tanh(z) = 2 \sigma(2z) - 1$, so its outputs are centered on zero and its slope reaches 1 at $z = 0$, but it still flattens for large inputs.

**ReLU.** $\text{ReLU}(z) = \max(0, z)$ passes positive inputs unchanged and sets negative inputs to zero. Its derivative is 1 for $z > 0$ and 0 for $z < 0$. It is cheap to compute and is the default activation in hidden layers.

**Leaky ReLU.** $\max(\alpha z, z)$ with a small slope such as $\alpha = 0.1$ keeps a small gradient for negative inputs.

**GELU.** $z \Phi(z)$, where $\Phi$ is the standard normal cumulative distribution function, is a smooth version of ReLU that dips slightly below zero for negative inputs. It is the standard activation in transformers.

- **Saturating activations cause vanishing gradients.**

    Sigmoid and tanh flatten out for large inputs, so their derivatives there are close to zero. A neuron in that flat region passes almost no gradient back, and the weights before it stop learning. With sigmoid, the activation's slope multiplies the gradient by at most 0.25 at every layer, so unless the weights are large, the gradient shrinks rapidly toward the input (see section 5).

- **ReLU keeps gradients alive for positive inputs, but a neuron can die.**

    For $z > 0$, ReLU's slope is exactly 1, so gradients pass through unchanged, which is why deep ReLU networks train much faster than sigmoid networks. For $z < 0$, the slope is 0. If a neuron's pre-activation becomes negative for every training input, for example after a large weight update, it outputs zero and receives zero gradient forever. This is a dead ReLU. Leaky ReLU and GELU avoid it by keeping a nonzero slope for negative inputs.

- **Sigmoid outputs are not centered on zero.**

    Sigmoid's outputs are always positive, so all the gradients of a neuron's incoming weights have the same sign, which makes gradient descent zigzag. Tanh, being centered on zero, trains better than sigmoid in hidden layers. Sigmoid remains the right choice for an output that must be a probability.

### 3. Output layers and losses

The last layer and the loss are chosen together, by the task. For the three standard pairs, the gradient of the loss with respect to the last layer's pre-activations has the same simple form, prediction minus target:

| Task | Output layer | Loss | Gradient at the output pre-activations |
| --- | --- | --- | --- |
| Regression | Linear, $\hat{y} = z$ | Squared error $\frac{1}{2}(\hat{y} - y)^2$ | $\hat{y} - y$ |
| Two classes | Sigmoid, $p = \sigma(z)$ | Binary cross-entropy | $p - y$ |
| Several classes | Softmax, $p_k = e^{z_k} / \sum_j e^{z_j}$ | Cross-entropy $-\log p_y$ | $\mathbf{p} - \mathbf{y}$, with $\mathbf{y}$ one-hot |

The softmax turns the logits $\mathbf{z}$ into probabilities that are positive and sum to 1, and the cross-entropy is the negative log of the probability given to the true class $y$.

**Example:** with logits $[2 \enspace 1 \enspace -1]^\top$, the exponentials are 7.39, 2.72 and 0.37, which sum to 10.48, so the softmax gives $\mathbf{p} = [0.705 \enspace 0.259 \enspace 0.035]^\top$. If the true class is the first, the loss is $-\log 0.705 = 0.35$, and the gradient at the logits is $\mathbf{p} - \mathbf{y} = [-0.295 \enspace 0.259 \enspace 0.035]^\top$: the true class's logit is pushed up, and the others down in proportion to their probabilities.

<details markdown="1">
<summary>Why the softmax cross-entropy gradient is p minus y</summary>

1. Write the loss as $L = -\log p_y = -z_y + \log \sum_j e^{z_j}$.
2. The derivative of the first term with respect to $z_k$ is $-1$ if $k = y$ and 0 otherwise, which is $-y_k$ for the one-hot vector $\mathbf{y}$.
3. The derivative of the second term is $e^{z_k} / \sum_j e^{z_j} = p_k$.
4. Together, $\partial L / \partial z_k = p_k - y_k$, so $\partial L / \partial \mathbf{z} = \mathbf{p} - \mathbf{y}$. The same steps with one logit give $p - y$ for the sigmoid and binary cross-entropy.

</details>

- **Compute the softmax and the cross-entropy with the log-sum-exp trick.**

    Exponentials overflow for large logits: $e^{1000}$ is infinite in floating point. Subtracting the largest logit from every logit leaves the softmax unchanged, because the factor $e^{-\max}$ cancels between the numerator and the denominator, and keeps every exponential at most 1. The loss is computed directly in log space, with the same shift by the largest logit $m$:

    $$-\log p_y = \log \sum_j e^{z_j} - z_y = m + \log \sum_j e^{z_j - m} - z_y$$

    This never forms $p_y$, which may round to zero: for logits $[0 \enspace 200]^\top$ with the true class first, $p_y \approx e^{-200}$ is zero in 32-bit floats, but the formula gives the correct loss, $200 + \log(1 + e^{-200}) - 0 \approx 200$. Libraries therefore take the logits, not the probabilities, as the input to the loss.

### 4. Backpropagation

**The idea.** Training needs the gradient of the loss with respect to every weight. The loss depends on a weight in the first layer only through all the layers after it, so its gradient is a long chain-rule product. Backpropagation evaluates this product efficiently. The forward pass computes and stores every layer's $\mathbf{z}^{l}$ and $\mathbf{a}^{l}$. The backward pass then starts at the loss and moves back one layer at a time, reusing the gradient already computed for the layer above, so no product is computed twice.

```mermaid
flowchart LR
    X["input x"] -->|"forward: store z1, a1"| L1["layer 1"]
    L1 -->|"forward: store z2, a2"| L2["layer 2"]
    L2 --> LOSS["loss"]
    LOSS -.->|"backward: delta 2"| L2
    L2 -.->|"backward: delta 1"| L1
```

**Example:** take one input $x = 2$, a hidden layer of two ReLU neurons, one linear output and the squared error with target $y = 1$. The weights are $\mathbf{W}^{1} = [0.5 \enspace -1]^\top$, $\mathbf{b}^{1} = [0 \enspace 1]^\top$, $\mathbf{W}^{2} = [2 \enspace 3]$ and $b^{2} = 0.5$.

| Forward pass | Value |
| --- | --- |
| Hidden pre-activations $\mathbf{z}^{1} = \mathbf{W}^{1} x + \mathbf{b}^{1}$ | $[0.5 \cdot 2 + 0 \enspace\enspace -1 \cdot 2 + 1]^\top = [1 \enspace -1]^\top$ |
| Hidden activations $\mathbf{a}^{1} = \text{ReLU}(\mathbf{z}^{1})$ | $[1 \enspace 0]^\top$ |
| Output $\hat{y} = \mathbf{W}^{2} \mathbf{a}^{1} + b^{2}$ | $2 \cdot 1 + 3 \cdot 0 + 0.5 = 2.5$ |
| Loss $L = \frac{1}{2}(\hat{y} - y)^2$ | $\frac{1}{2} \cdot 1.5^2 = 1.125$ |

| Backward pass | Value |
| --- | --- |
| At the output: $\delta^{2} = \partial L / \partial \hat{y} = \hat{y} - y$ | 1.5 |
| Output weights: $\partial L / \partial \mathbf{W}^{2} = \delta^{2} (\mathbf{a}^{1})^\top$, and $\partial L / \partial b^{2} = \delta^{2}$ | $[1.5 \enspace 0]$ and 1.5 |
| Back through $\mathbf{W}^{2}$: $\partial L / \partial \mathbf{a}^{1} = (\mathbf{W}^{2})^\top \delta^{2}$ | $[3 \enspace 4.5]^\top$ |
| Back through ReLU: $\boldsymbol{\delta}^{1} = \partial L / \partial \mathbf{a}^{1} \odot \text{ReLU}'(\mathbf{z}^{1})$ | $[3 \cdot 1 \enspace\enspace 4.5 \cdot 0]^\top = [3 \enspace 0]^\top$ |
| Hidden weights: $\partial L / \partial \mathbf{W}^{1} = \boldsymbol{\delta}^{1} x$, and $\partial L / \partial \mathbf{b}^{1} = \boldsymbol{\delta}^{1}$ | $[6 \enspace 0]^\top$ and $[3 \enspace 0]^\top$ |

The second hidden neuron has $z = -1$, so ReLU outputs zero and its slope is zero. It contributes nothing to the output, and its weights get zero gradient for this input. If that happened for every input, it would be a dead ReLU.

**The general equations.** Write $\boldsymbol{\delta}^{l} = \partial L / \partial \mathbf{z}^{l}$, the error signal at layer $l$. For a network with $M$ layers, the backward pass computes:

$$
\boldsymbol{\delta}^{M} = \frac{\partial L}{\partial \mathbf{z}^{M}}, \qquad \boldsymbol{\delta}^{l} = \big( (\mathbf{W}^{l+1})^\top \boldsymbol{\delta}^{l+1} \big) \odot f'(\mathbf{z}^{l})
$$

$$
\frac{\partial L}{\partial \mathbf{W}^{l}} = \boldsymbol{\delta}^{l} (\mathbf{a}^{l-1})^\top, \qquad \frac{\partial L}{\partial \mathbf{b}^{l}} = \boldsymbol{\delta}^{l}
$$

The first error signal comes from the table in section 3, for example $\mathbf{p} - \mathbf{y}$. Each step back multiplies by the transposed weights and then, entry by entry ($\odot$), by the activation's slope. The weight gradient is the outer product of the layer's error signal with its input. For a mini-batch, these gradients are averaged over the samples.

<details markdown="1">
<summary>Derivation of the backward equations from the chain rule</summary>

1. The loss depends on $\mathbf{z}^{l}$ only through $\mathbf{z}^{l+1} = \mathbf{W}^{l+1} f(\mathbf{z}^{l}) + \mathbf{b}^{l+1}$.
2. By the chain rule, $\delta^{l} _j = \sum_k \delta^{l+1} _k \partial z^{l+1} _k / \partial z^{l} _j$, and $\partial z^{l+1} _k / \partial z^{l} _j = W^{l+1} _{kj} f'(z^{l} _j)$.
3. So $\delta^{l} _j = f'(z^{l} _j) \sum_k W^{l+1} _{kj} \delta^{l+1} _k$, which in vector form is $\boldsymbol{\delta}^{l} = \big( (\mathbf{W}^{l+1})^\top \boldsymbol{\delta}^{l+1} \big) \odot f'(\mathbf{z}^{l})$.
4. The weight $W^{l} _{jk}$ affects the loss only through $z^{l} _j = \sum_k W^{l} _{jk} a^{l-1} _k + b^{l} _j$, so $\partial L / \partial W^{l} _{jk} = \delta^{l} _j a^{l-1} _k$, which is the outer product $\boldsymbol{\delta}^{l} (\mathbf{a}^{l-1})^\top$. Likewise, $\partial L / \partial b^{l} _j = \delta^{l} _j$.

</details>

- **The backward pass costs about twice the forward pass, and it needs the stored activations.**

    Each layer's backward step is two matrix products, one for $\boldsymbol{\delta}^{l}$ and one for the weight gradient, against one in the forward pass, so a full training step costs about three forward passes. The backward pass needs every layer's $\mathbf{z}^{l}$ and $\mathbf{a}^{l}$, so they must be kept in memory until it runs. This is why training needs much more memory than inference, and why activation memory grows with the batch size.

- **Backpropagation is reverse-mode differentiation.**

    The loss is one number, and the network has millions of parameters. Going backward from the loss gives the gradients of all parameters in one pass, while going forward would need one pass per parameter (see the [linear algebra](../../00-math/notes/linear-algebra.md) note). PyTorch's autograd records the operations of the forward pass as a graph and applies exactly these backward rules automatically.

- **Check hand-written gradients with finite differences.**

    For a single weight $w$, the central difference $\big( L(w + \epsilon) - L(w - \epsilon) \big) / (2 \epsilon)$ approximates $\partial L / \partial w$, with an error that shrinks like $\epsilon^2$. Comparing it with the backpropagated value, in 64-bit floats and with $\epsilon$ around $10^{-6}$, catches most mistakes. It needs two forward passes per weight, so it is used only to test code, never to train.

**Example:** the code trains an MLP with 64 inputs, 128 ReLU hidden units and 10 outputs on the 8 × 8 digits, using only the hand-written backward pass and mini-batch SGD. After 60 epochs, it classifies 96.7% of the test images correctly.

![Training loss and test accuracy of the MLP on the digits over 60 epochs](../assets/mlp-digits.png)

### 5. Depth, width and vanishing gradients

**Universal approximation.** An MLP with one hidden layer can approximate any continuous function on a bounded region as closely as needed, given enough hidden neurons. With ReLU, the reason is easy to see: each hidden neuron adds one kink, so a single hidden layer computes a piecewise linear function, and more neurons give more pieces. The figure fits a curve with 3, 10 and 100 hidden ReLU units; the mean squared error falls from 0.404 to 0.049 to 0.0002.

![One hidden layer of 3, 10 and 100 ReLU units fitting a 1D curve](../assets/mlp-approximation.png)

- **Universal approximation says a wide network can represent a function, not that training will find it or that it is efficient.**

    The theorem does not say how many neurons are needed, which can be astronomically many, or whether gradient descent will find the right weights, or whether the result generalizes. In practice, deep networks are much more efficient than wide shallow ones: each layer can reuse the features of the layer below, and the number of linear pieces a ReLU network can form grows exponentially with depth, but only polynomially with width.

**Vanishing and exploding gradients.** The backward equation multiplies the error signal at every layer by $(\mathbf{W}^{l+1})^\top$ and by $f'(\mathbf{z}^{l})$. Over many layers, the gradient reaching the first layer is a product of many such factors. If they are typically smaller than 1, the gradient shrinks exponentially with depth and the early layers barely learn: the gradient vanishes. If they are typically larger than 1, it grows exponentially and training becomes unstable: the gradient explodes.

**Example:** the figure shows, for a network with 10 hidden layers of 64 units, the size of each layer's weight gradient at initialization on the digits. With sigmoid, each layer's slope is at most 0.25, and the gradient at the first layer is about $3 \times 10^{-7}$, roughly 440,000 times smaller than at the last hidden layer. With ReLU and matching initialization, all layers receive gradients of similar size, between 0.36 and 0.57.

![Weight-gradient norm per layer at initialization for a 10-layer MLP, with sigmoid and with ReLU](../assets/mlp-vanishing-gradients.png)

- **Deep networks train because of ReLU-like activations, careful initialization, normalization and residual connections.**

    ReLU's slope of 1 for positive inputs avoids the shrinking from the activation. Initializing the weights with variance $2 / n_{\text{in}}$ (He initialization), as the code does, keeps the size of the signal roughly constant from layer to layer. Normalization layers and residual connections, covered in the next notes, keep it stable during training as well. Exploding gradients are also capped directly by gradient clipping, which rescales the gradient when its norm exceeds a threshold.

- **The weights must not all start at the same value.**

    If all the weights of a layer start equal, for example at zero, every neuron in that layer computes the same output, receives the same gradient and makes the same update. The neurons stay identical forever, so the layer behaves like a single neuron. Random initialization breaks this symmetry. Biases can start at zero, because the random weights already make the neurons differ.

**In ML:** MLPs appear inside almost every modern network. Transformers contain a two-layer MLP, with GELU or a similar activation, in every block, usually four times wider than the model dimension. Classification heads on top of CNNs are MLPs. In robotics and reinforcement learning, policy and value networks that map a robot's state, such as joint angles and velocities, to actions are often small MLPs, and diffusion policies use MLPs to embed time steps and conditions.

## Code

[`mlp.py`](../code/mlp.py) implements an MLP with a hand-written forward and backward pass in PyTorch, with ReLU, sigmoid or tanh hidden layers and a softmax cross-entropy output, and trains it on the digits with mini-batch SGD. It contains its own tests.

```bash
uv run python 02-mlps-cnns/code/mlp.py   # add --save to rewrite the figures
uv run pytest 02-mlps-cnns
```

The backward pass is a loop from the last layer to the first, shown here in simplified form. The code stores samples as rows, so the formulas are the transposes of the column form in section 4:

```python
dz = (softmax(zs[-1]) - one_hot(y)) / n          # delta at the logits
for i in reversed(range(len(params))):
    grads[i] = (dz.T @ acts[i], dz.sum(0))       # dW and db
    if i > 0:
        dz = (dz @ params[i][0]) * df(zs[i - 1])  # back through W, then f
```

The tests check that the hand-set XOR weights classify all four points, check every number in the worked example of section 4, check that the softmax cross-entropy gradient is $\mathbf{p} - \mathbf{y}$, check that the hand-written gradients match autograd for all three activations, check them against finite differences, check that the MLP reaches more than 95% test accuracy on the digits, and check that sigmoid gradients vanish with depth while ReLU gradients do not.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. Don't end a paragraph or table cell with text in curly braces outside math, because the site reads it as HTML attributes and hides it. -->

<details markdown="1">
<summary>Why does a neural network need nonlinear activation functions?</summary>

**Without them, any stack of linear layers collapses into a single linear map, so the network could only draw straight decision boundaries.**

- Two layers give $\mathbf{W}^{2}(\mathbf{W}^{1} \mathbf{x} + \mathbf{b}^{1}) + \mathbf{b}^{2} = (\mathbf{W}^{2} \mathbf{W}^{1}) \mathbf{x} + \text{const}$, which is linear.
- XOR shows the limit: no line separates its classes, but two ReLU units solve it.
- The nonlinearity lets the hidden layers build new features in which the classes become linearly separable for the last layer.

</details>

<details markdown="1">
<summary>Explain backpropagation. What does it cost?</summary>

**It applies the chain rule from the loss back through the layers, reusing each layer's error signal for the layer below, so one backward pass gives the gradients of all the weights.**

- The forward pass stores each layer's pre-activations and activations.
- The backward pass computes $\boldsymbol{\delta}^{l} = \big( (\mathbf{W}^{l+1})^\top \boldsymbol{\delta}^{l+1} \big) \odot f'(\mathbf{z}^{l})$ and the weight gradient $\boldsymbol{\delta}^{l} (\mathbf{a}^{l-1})^\top$.
- It costs about twice the forward pass, so a training step costs about three forward passes, and it needs the stored activations, which dominate training memory.

</details>

<details markdown="1">
<summary>Derive the gradient of the softmax cross-entropy loss.</summary>

**The gradient with respect to the logits is the predicted probabilities minus the one-hot target, $\mathbf{p} - \mathbf{y}$.**

- Write $L = -z_y + \log \sum_j e^{z_j}$. The first term gives $-y_k$, and the second gives $e^{z_k} / \sum_j e^{z_j} = p_k$.
- The true class's logit is pushed up by $1 - p_y$, and every other logit down by its probability.
- In practice, the loss is computed from the logits with the log-sum-exp trick, subtracting the largest logit to avoid overflow.

</details>

<details markdown="1">
<summary>What are vanishing and exploding gradients, and how are they addressed?</summary>

**The gradient reaching early layers is a product of one factor per layer, so it shrinks or grows exponentially with depth when those factors are below or above 1.**

- Sigmoid's slope is at most 0.25, so the activation alone shrinks the gradient by at least a factor of 4 per layer; in the note's 10-layer example, the first layer's gradient is about 440,000 times smaller than the last.
- Fixes: ReLU-like activations, He or Xavier initialization that keeps the signal's variance constant, normalization layers, residual connections, and gradient clipping against explosions.
- Recurrent networks suffer most, because the same weight matrix is applied at every time step.

</details>

<details markdown="1">
<summary>What is a dead ReLU, and how do you avoid it?</summary>

**A ReLU neuron whose pre-activation is negative for every input outputs zero and gets zero gradient, so it never recovers.**

- It often follows a large update, such as one caused by a high learning rate, that pushes the bias or weights far negative.
- Avoid it with a smaller learning rate, careful initialization, or activations with a nonzero slope for negative inputs, such as leaky ReLU or GELU.
- The fraction of neurons that are zero for all inputs in a batch is a simple diagnostic.

</details>

<details markdown="1">
<summary>What does the universal approximation theorem say, and why are networks deep rather than wide?</summary>

**One hidden layer with enough neurons can approximate any continuous function on a bounded region, but it may need impractically many neurons, and the theorem says nothing about training or generalization.**

- With ReLU, a single hidden layer is a piecewise linear function with one kink per neuron.
- Depth is more efficient: layers reuse the features below them, and the number of linear pieces grows exponentially with depth but only polynomially with width.
- Deep networks also tend to generalize better for structured data such as images, where features are naturally hierarchical.

</details>

<details markdown="1">
<summary>Why can't all the weights be initialized to zero?</summary>

**Neurons in a layer with identical weights compute the same output, receive the same gradient and make the same update, so they stay identical and the layer acts like one neuron.**

- Random initialization breaks this symmetry. Biases can start at zero.
- The scale matters too: variance $2 / n_{\text{in}}$ for ReLU (He initialization), or about $1 / n_{\text{in}}$ for tanh (LeCun initialization), keeps the signal's size roughly constant across layers. Xavier initialization uses the variance $2 / (n _{\text{in}} + n _{\text{out}})$, which balances the forward and backward passes.

</details>

<details markdown="1">
<summary>How do forward-mode and reverse-mode automatic differentiation differ?</summary>

**Forward mode pushes derivatives from the inputs to the outputs and needs one pass per input; reverse mode pulls them from the outputs back to the inputs and needs one pass per output.**

- A loss is one output depending on millions of parameters, so reverse mode, which is backpropagation, gets all the gradients in one backward pass.
- Reverse mode must store the intermediate values of the forward pass, which costs memory; forward mode does not.
- Forward mode is efficient when there are few inputs and many outputs, such as a Jacobian of a function of a few variables.

</details>

## References

- *Deep Learning* (Goodfellow, Bengio, Courville), chapter 6 on deep feedforward networks, including the XOR example and backpropagation.
- [Nielsen, *Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com/), chapter 2: a step-by-step derivation of the backpropagation equations.
- [CS231n notes on backpropagation](https://cs231n.github.io/optimization-2/) (Stanford): backpropagation on computational graphs with worked examples.
- [Rumelhart, Hinton and Williams, *Learning representations by back-propagating errors*](https://doi.org/10.1038/323533a0) (1986): the paper that made backpropagation standard.
- [Glorot and Bengio, *Understanding the difficulty of training deep feedforward neural networks*](https://proceedings.mlr.press/v9/glorot10a.html) (2010): vanishing gradients and Xavier initialization.
- [He et al., *Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852) (2015): He initialization for ReLU networks.
- [Hendrycks and Gimpel, *Gaussian Error Linear Units (GELUs)*](https://arxiv.org/abs/1606.08415) (2016): the GELU activation.
