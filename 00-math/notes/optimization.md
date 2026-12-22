# Optimization

**Phase:** 0 · **Code:** [`optimizers.py`](../code/optimizers.py) · **Related:** [linear algebra](linear-algebra.md), [probability](probability.md), [linear regression](../../01-classical-ml/notes/linear-regression.md)

> [!NOTE]
> Training a model means minimizing a loss over its weights by following the gradient. This note covers gradient descent and the learning-rate limit, convexity, mini-batch SGD, momentum, RMSProp and Adam, weight decay and AdamW, and learning-rate schedules.

## Introduction

- **Loss:** a function $f(\mathbf{w})$ that measures how badly the model with weights $\mathbf{w}$ fits the data. Training searches for weights with a small loss.
- **Gradient:** the vector $\mathbf{g} = \nabla f(\mathbf{w})$ points in the direction in which the loss increases fastest, so a small step against it lowers the loss.
- **Learning rate:** the step size $\eta$. Too small, and training is slow; too large, and the loss grows instead of falling.
- **Optimizer:** the rule that turns gradients into weight updates. Momentum and Adam remember past gradients to take better steps than plain gradient descent.

## Core

### 1. Gradient descent and the learning rate

Gradient descent repeatedly steps against the gradient:

$$
\mathbf{w} _{t+1} = \mathbf{w} _t - \eta \nabla f(\mathbf{w} _t)
$$

Near a minimum, every smooth loss is approximately a constant plus a quadratic, $f(\mathbf{w}) \approx f(\mathbf{w}^\ast) + \frac{1}{2} (\mathbf{w} - \mathbf{w}^\ast)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\ast)$, whose Hessian $\mathbf{H}$ has eigenvalues from $\lambda_{\min}$ in the flattest direction to $\lambda_{\max}$ in the steepest direction. Their ratio $\kappa = \lambda_{\max} / \lambda_{\min}$ is the condition number (see [linear algebra](linear-algebra.md)).

- **Gradient descent is stable only if $\eta < 2 / \lambda_{\max}$.**

    Each step multiplies the error along eigenvector $i$ of $\mathbf{H}$ by $1 - \eta \lambda_i$, and the error shrinks only if every factor lies between −1 and 1. As $\eta$ increases, each factor decreases, fastest in the steepest direction, so the steepest direction is the first to reach −1, at $\eta = 2 / \lambda_{\max}$. Above this limit, the steps overshoot in the steepest direction and the loss grows without bound.

- **The flattest direction sets the speed, so a large condition number makes training slow.**

    Below the limit, the error in the flattest direction shrinks only by the factor $1 - \eta \lambda_{\min}$ per step. Even with the largest stable learning rate, this factor is at least $1 - 2/\kappa$, so the number of steps grows in proportion to $\kappa$. Standardizing the inputs, normalization layers and adaptive optimizers such as Adam reduce the effect.

<details markdown="1">
<summary>Derivation of the learning-rate limit</summary>

1. The second-order Taylor expansion of the loss around the minimum $\mathbf{w}^\ast$ is $f(\mathbf{w}) \approx f(\mathbf{w}^\ast) + \nabla f(\mathbf{w}^\ast)^\top (\mathbf{w} - \mathbf{w}^\ast) + \frac{1}{2} (\mathbf{w} - \mathbf{w}^\ast)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\ast)$, where $\mathbf{H}$ is the Hessian at $\mathbf{w}^\ast$.
2. The gradient is zero at the minimum, $\nabla f(\mathbf{w}^\ast) = \mathbf{0}$, so the linear term vanishes. The gradient of the remaining quadratic is $\mathbf{H}(\mathbf{w} - \mathbf{w}^\ast)$, so one step gives $\mathbf{w} _{t+1} = \mathbf{w} _t - \eta \mathbf{H}(\mathbf{w} _t - \mathbf{w}^\ast)$.
3. Subtracting $\mathbf{w}^\ast$ from both sides gives the update of the error $\mathbf{e} = \mathbf{w} - \mathbf{w}^\ast$, the distance from the minimum: $\mathbf{e} _{t+1} = (\mathbf{I} - \eta \mathbf{H}) \mathbf{e} _t$. Convergence means that this error shrinks to zero.
4. Write the error in the orthonormal eigenvectors of $\mathbf{H}$, $\mathbf{e} = \sum_i c_i \mathbf{v} _i$. The loss then separates into one parabola per direction, $\frac{1}{2} \sum_i \lambda_i c_i^2$, and each step multiplies each coordinate by its own factor: $c_i \leftarrow (1 - \eta \lambda_i) c_i$.
5. The error shrinks only if $\lvert 1 - \eta \lambda_i \rvert < 1$ for every $i$, which requires $0 < \eta < 2 / \lambda_i$. The tightest condition comes from $\lambda_{\max}$, which gives $\eta < 2 / \lambda_{\max}$.
6. The overall speed is set by the largest factor $\lvert 1 - \eta \lambda_i \rvert$, which is always in the flattest or the steepest direction. Increasing $\eta$ shrinks the flat factor $1 - \eta \lambda_{\min}$, but makes the steep factor $1 - \eta \lambda_{\max}$ more negative. The best learning rate makes the two factors equal in magnitude but opposite in sign, because the flat factor is positive and the steep factor is negative: $1 - \eta \lambda_{\min} = -(1 - \eta \lambda_{\max})$, which gives $\eta = 2 / (\lambda_{\min} + \lambda_{\max})$.
7. Substituting this learning rate gives the factor $(\lambda_{\max} - \lambda_{\min}) / (\lambda_{\max} + \lambda_{\min}) = (\kappa - 1) / (\kappa + 1)$ per step. For $\kappa = 25$, the best learning rate is about 0.077, and the error shrinks by the factor 0.923 per step. For a large $\kappa$, the factor is about $1 - 2/\kappa$, so even the best learning rate needs a number of steps that grows in proportion to $\kappa$.

</details>

**Example:** for $\mathbf{H} = \text{diag}(1, 25)$, the condition number is 25 and the limit is $2 / 25 = 0.08$.

| $\eta$ | Flat factor $1 - \eta$ | Steep factor $1 - 25\eta$ | Result |
| --- | --- | --- | --- |
| 0.07 | 0.93 | −0.75 | Converges, zig-zagging in the steep direction |
| 0.08 | 0.92 | −1.00 | At the limit: the steep error neither grows nor shrinks |
| 0.10 | 0.90 | −1.50 | Diverges |

**In ML:** a loss that rises or becomes `nan` early in training usually means the learning rate is above this limit.

### 2. Convexity

A function is convex when the line segment between any two points on its graph never lies below the graph. For a twice-differentiable function, this is the same as a Hessian that is positive semi-definite everywhere.

- **For a convex function, every local minimum is a global minimum.**

    Gradient descent with a suitable learning rate therefore finds the best solution. Linear regression, logistic regression and ridge regression have convex losses.

- **Neural network losses are not convex, but poor local minima are rarely the main difficulty.**

    Swapping two hidden units gives different weights with the same loss, so there are many separate minima of equal quality. In high dimensions, most points where the gradient is zero are saddle points, which curve up in some directions and down in others. Gradient noise and momentum help the optimizer to move past them.

**Example:** $f(w) = w^4 - w^2$ is not convex. It has two minima, at $w = \pm 1/\sqrt{2} \approx \pm 0.71$, and a local maximum at $w = 0$.

**In ML:** the practical difficulties in training deep networks are poor conditioning, flat regions, and exploding or vanishing gradients, rather than bad local minima.

### 3. Mini-batch stochastic gradient descent (SGD)

Computing the gradient over the whole dataset is expensive, so SGD estimates it from a random mini-batch $\mathcal{B}$ of samples:

$$
\mathbf{g} _{\mathcal{B}} = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{i \in \mathcal{B}} \nabla \ell_i(\mathbf{w})
$$

Here $\ell_i$ is the loss of sample $i$. One pass over the whole dataset is called an epoch.

- **The mini-batch gradient is correct on average, and its variance falls in proportion to $1 / \lvert \mathcal{B} \rvert$.**

    By linearity of expectation, the expected mini-batch gradient equals the full gradient. For independent samples, its variance is the variance of a single sample's gradient divided by the batch size (see [probability](probability.md)). The noise therefore falls only as $1 / \sqrt{\lvert \mathcal{B} \rvert}$: a batch of 128 is half as noisy as a batch of 32, at four times the cost.

- **Some gradient noise helps.**

    The noise helps the optimizer to escape saddle points, and it is thought to favour flat minima, which tend to generalize better than sharp ones.

- **A larger batch allows a larger learning rate.**

    For SGD, the linear scaling rule multiplies the learning rate by $k$ when the batch size is multiplied by $k$, together with a warmup (section 7). The rule stops working beyond a certain batch size, where larger batches no longer reduce the number of steps needed.

**In ML:** every deep network is trained with mini-batches, typically of 32 to 4096 samples, often spread over several GPUs.

### 4. Momentum

Momentum keeps a running sum of past gradients, called the velocity $\mathbf{v}$, and steps along it:

$$
\mathbf{v} _{t+1} = \beta \mathbf{v} _t + \mathbf{g} _t, \qquad \mathbf{w} _{t+1} = \mathbf{w} _t - \eta \mathbf{v} _{t+1}
$$

The momentum coefficient $\beta$ is usually 0.9.

- **Gradient components that keep their sign accumulate, and components that flip sign cancel.**

    In a narrow valley, the gradient across the valley flips sign at every step, so it cancels in the velocity. The gradient along the valley floor keeps its sign, so it builds up. This removes most of the zig-zag of gradient descent.

- **For a constant gradient, the step grows to $1 / (1 - \beta)$ times the gradient step.**

    The velocity approaches $\mathbf{g} / (1 - \beta)$, which is 10 times the gradient for $\beta = 0.9$. Momentum therefore moves faster along consistent directions without a larger learning rate.

- **With well-chosen $\eta$ and $\beta$, momentum needs about $\sqrt{\kappa}$ steps instead of $\kappa$.**

    On a quadratic, the best settings shrink the error by about $(\sqrt{\kappa} - 1) / (\sqrt{\kappa} + 1)$ per step, compared with $(\kappa - 1) / (\kappa + 1)$ for gradient descent. For $\kappa = 100$, this is about 10 times fewer steps.

**Example:** on the quadratic of section 1, momentum with $\eta = 0.07$ and $\beta = 0.5$ reaches a loss below $10^{-6}$ in 43 steps, while gradient descent with the same learning rate needs 110 (see [Code](#code)).

**In ML:** SGD with momentum 0.9 is the standard optimizer for training CNNs from scratch. Nesterov momentum, a common variant, computes the gradient at the point the momentum step alone would reach, $\mathbf{w} _t - \eta\beta\mathbf{v} _t$, instead of at the current weights, which lets it correct an overshoot one step earlier.

### 5. Adaptive learning rates: RMSProp and Adam

Adaptive optimizers give each weight its own step size, based on the size of its recent gradients. All operations below act on each weight separately, and $\mathbf{g}^2$ is the elementwise square.

**RMSProp** divides each weight's gradient by the root of a running average of its squared gradients:

$$
\mathbf{s} _t = \rho \mathbf{s} _{t-1} + (1 - \rho) \mathbf{g} _t^2, \qquad \mathbf{w} _t = \mathbf{w} _{t-1} - \eta \frac{\mathbf{g} _t}{\sqrt{\mathbf{s} _t} + \epsilon}
$$

The decay rate $\rho$ is typically between 0.9 and 0.99.

**Adam** combines a running average of the gradients, as in momentum, with the RMSProp scaling, and corrects both averages for their start at zero:

$$
\mathbf{m} _t = \beta_1 \mathbf{m} _{t-1} + (1 - \beta_1) \mathbf{g} _t, \qquad \mathbf{s} _t = \beta_2 \mathbf{s} _{t-1} + (1 - \beta_2) \mathbf{g} _t^2
$$

$$
\hat{\mathbf{m}} _t = \frac{\mathbf{m} _t}{1 - \beta_1^t}, \qquad \hat{\mathbf{s}} _t = \frac{\mathbf{s} _t}{1 - \beta_2^t}, \qquad \mathbf{w} _t = \mathbf{w} _{t-1} - \eta \frac{\hat{\mathbf{m}} _t}{\sqrt{\hat{\mathbf{s}} _t} + \epsilon}
$$

The usual settings are $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$.

- **Adam's step size depends on how consistent a weight's gradient is, not on how large it is.**

    Each weight's step is $\eta$ times the ratio of its average gradient to its typical gradient size. Making a weight's gradients larger or smaller changes both by the same factor, so the ratio stays the same. If the gradient keeps the same sign, the ratio is close to 1, and the weight moves by about $\eta$. If the gradient keeps changing sign, the ratio is close to 0, and the weight barely moves. This makes Adam robust to badly scaled parameters and noisy gradients, and it helps when some weights have much larger gradients than others, which is one common cause of a large condition number.

- **The bias correction makes the first few steps the right size.**

    Both averages start at zero, so without the correction they are too small in the first few steps. Dividing by $1 - \beta_1^t$ and $1 - \beta_2^t$ removes this factor, and its effect fades as $t$ grows.

<details markdown="1">
<summary>Derivation of the bias correction</summary>

1. Unrolling the average from $\mathbf{m} _0 = \mathbf{0}$ gives $\mathbf{m} _t = (1 - \beta_1) \sum _{k=1}^{t} \beta_1^{t-k} \mathbf{g} _k$.
2. If the gradient were constant, $\mathbf{g} _k = \mathbf{g}$, the weights of this sum add up to $1 - \beta_1^t$, so $\mathbf{m} _t = (1 - \beta_1^t) \mathbf{g}$, which is too small in the first few steps.
3. Dividing by $1 - \beta_1^t$ removes this factor. For example, at $t = 1$ with $\beta_1 = 0.9$, $\mathbf{m} _1 = 0.1 \mathbf{g}$ and $\hat{\mathbf{m}} _1 = \mathbf{g}$. The same argument applies to $\mathbf{s} _t$ with $\beta_2$.

</details>

**Example:** for a first gradient $\mathbf{g} _1 = [-4 \enspace 50]^\top$ and $\eta = 0.1$, the bias-corrected averages are $\hat{\mathbf{m}} _1 = \mathbf{g} _1$ and $\hat{\mathbf{s}} _1 = \mathbf{g} _1^2$, so Adam's first step changes the weights by $[0.1 \enspace -0.1]^\top$. Gradient descent with the same learning rate would change them by $[0.4 \enspace -5]^\top$. Its steps are proportional to the gradients, so the second weight moves 12.5 times as far as the first, while Adam moves both weights by the same amount.

**In ML:** Adam, in its AdamW form (section 6), is the default optimizer for Transformers, vision-language models and VLAs.

### 6. Weight decay and AdamW

Weight decay shrinks every weight towards zero at each step: $\mathbf{w} \leftarrow \mathbf{w} - \eta \gamma \mathbf{w}$, with a decay coefficient $\gamma$ that is typically between 0.01 and 0.1.

- **For SGD, weight decay and L2 regularization are the same.**

    Adding $\frac{\gamma}{2} \lVert \mathbf{w} \rVert^2$ to the loss adds $\gamma \mathbf{w}$ to the gradient, so an SGD step subtracts exactly $\eta \gamma \mathbf{w}$.

- **For Adam, they differ, and AdamW applies weight decay directly.**

    With L2 regularization, the term $\gamma \mathbf{w}$ is part of the gradient, so Adam divides it by $\sqrt{\hat{\mathbf{s}} _t}$. Weights with large gradients are then barely regularized. AdamW takes the Adam step with the gradient of the loss alone and then applies $\mathbf{w} \leftarrow \mathbf{w} - \eta \gamma \mathbf{w}$, which shrinks all weights at the same rate.

**In ML:** `torch.optim.Adam` with `weight_decay` adds the gradient of the L2 penalty, $\gamma\mathbf{w}$, to the loss gradient, so it has the problem described above; use `torch.optim.AdamW` for decoupled weight decay. Weight decay is usually applied only to weight matrices, and not to biases or normalization parameters, because pulling those towards zero shifts or shrinks the layer outputs without reducing overfitting.

### 7. Learning-rate schedules

A schedule changes the learning rate during training: a large rate early gives fast progress, and a small rate late lets the weights settle into the minimum.

| Schedule | Rule | Typical use |
| --- | --- | --- |
| Constant | $\eta_t = \eta$ | Small experiments |
| Step decay | Divide the rate by 10 at fixed epochs | CNNs |
| Linear warmup | Increase the rate from near zero to $\eta_{\max}$ over the first few steps | Transformers, large batches |
| Cosine decay | Lower the rate along half a cosine wave from $\eta_{\max}$ to $\eta_{\min}$ | Transformers, fine-tuning |

![Learning rate per training step for four schedules](../assets/lr-schedules.png)

- **The learning rate must decay for training to settle.**

    With a constant rate, the mini-batch noise keeps the weights moving around the minimum, and the loss stalls. Lowering the rate reduces this movement.

- **Warmup prevents large, unreliable updates at the start of training.**

    At the start, Adam's averages rest on very few gradients, and a freshly initialized network can have large or badly scaled gradients. Full-size steps at this point can make the loss diverge. Warmup raises the rate gradually while these statistics stabilize.

**Example:** the standard recipe for Transformers is a linear warmup over the first few hundred or thousand steps, followed by cosine decay to near zero.

**In ML:** gradient clipping, which rescales the gradient when its norm exceeds a threshold such as 1.0, is usually combined with these schedules to stop single bad batches from causing very large updates.

### 8. Choosing an optimizer

| Situation | Choice |
| --- | --- |
| Transformers, vision-language models, VLAs | AdamW with warmup and cosine decay |
| CNNs trained from scratch | SGD with momentum 0.9 and step or cosine decay, or AdamW |
| Fine-tuning a pretrained model | AdamW with a small learning rate and a short warmup |
| Small convex problems | Plain gradient descent or a second-order method |

## Code

A training step in PyTorch:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)  # see section 6 for excluding biases
warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])

for x, y in loader:
    optimizer.zero_grad()                 # gradients accumulate across steps otherwise
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
```

[`optimizers.py`](../code/optimizers.py) implements gradient descent, momentum, Adam and the warmup-plus-cosine schedule from scratch in PyTorch, with gradients from autograd, and compares them on the quadratic of section 1 with $\mathbf{H} = \text{diag}(1, 25)$, starting from $[-4 \enspace 2]^\top$. Its tests check each update rule against `torch.optim`.

```bash
uv run python 00-math/code/optimizers.py   # add --save to rewrite the figures
uv run pytest 00-math
```

| Optimizer and settings | Steps until the loss is below $10^{-6}$ |
| --- | --- |
| Gradient descent, $\eta = 0.07$ | 110 |
| Momentum, $\eta = 0.07$, $\beta = 0.5$ | 43 |
| Adam, $\eta = 0.1$ | 150, after oscillating near the minimum |
| Gradient descent, $\eta = 0.079$, just below the limit | 351 |
| Gradient descent, $\eta = 0.081$, just above the limit | Never: the loss is $2.6 \times 10^{12}$ after 500 steps |

![Optimizer paths on the loss contours and loss per iteration](../assets/optimizers-quadratic.png)

Gradient descent zig-zags in the steep direction, and momentum removes most of the zig-zag. Adam first moves along the diagonal, because its first few steps have equal size in both coordinates, and then oscillates near the minimum, because its steps do not shrink with the gradient. On large, noisy and badly scaled networks, the same behaviour makes it robust.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>What is the largest stable learning rate for gradient descent on a quadratic, and why does ill-conditioning slow training?</summary>

**The limit is $2 / \lambda_{\max}$, and below it the flattest direction improves very slowly when the condition number is large.**

- Each step multiplies the error along eigenvector $i$ by $1 - \eta \lambda_i$, which must lie between −1 and 1.
- Because $\eta$ must stay below $2 / \lambda_{\max}$, the factor for the flattest direction is at least $1 - 2/\kappa$, which is close to 1 when $\kappa$ is large. The error in that direction shrinks very slowly, so the number of steps grows in proportion to $\kappa$.
- For example, $\lambda_{\max} = 25$ gives a limit of 0.08: a learning rate of 0.079 converges, and 0.081 diverges.

</details>

<details markdown="1">
<summary>Is training a neural network a convex problem? Should we worry about local minima?</summary>

**No, the loss is not convex, but poor local minima are rarely the main difficulty.**

- Swapping two hidden units gives different weights with the same loss, so there are many separate minima of equal quality.
- Most points with zero gradient in high dimensions are saddle points, which gradient noise and momentum help to pass.
- The usual difficulties are poor conditioning, flat regions, and exploding or vanishing gradients.

</details>

<details markdown="1">
<summary>Why does mini-batch SGD work, and how does the batch size affect the learning rate?</summary>

**The mini-batch gradient is correct on average, and a larger batch reduces its noise, which usually allows a larger learning rate.**

- The expected mini-batch gradient equals the full gradient, at a much lower cost per step.
- Its variance is inversely proportional to the batch size, and some noise helps to escape saddle points.
- For SGD, the linear scaling rule multiplies the learning rate by the same factor as the batch size, with a warmup, until larger batches stop helping.

</details>

<details markdown="1">
<summary>How do momentum and Adam improve on plain gradient descent?</summary>

**Momentum reduces zig-zagging and speeds up consistent directions, and Adam gives each weight a step size suited to its gradients.**

- Momentum sums past gradients: oscillating components cancel and consistent ones accumulate. With good settings, it needs about $\sqrt{\kappa}$ steps instead of $\kappa$.
- Adam divides each weight's average gradient by its typical gradient size, so the step depends on how consistent the gradient is, not on how large it is. A weight with a consistent gradient moves by about $\eta$, and a weight with a noisy gradient barely moves. This makes Adam robust to badly scaled parameters and noisy gradients.

</details>

<details markdown="1">
<summary>Why does Adam need bias correction?</summary>

**Adam's running averages start at zero, so without correction they are too small in the first few steps.**

- With a constant gradient $\mathbf{g}$, the first average after $t$ steps is $(1 - \beta_1^t) \mathbf{g}$, which is only $0.1 \mathbf{g}$ at $t = 1$ for $\beta_1 = 0.9$.
- Dividing by $1 - \beta_1^t$, and the second average by $1 - \beta_2^t$, restores the right size, and the correction fades as $t$ grows.
- Without it, the second average, with $\beta_2 = 0.999$, is especially small early on, which would distort the first few steps.

</details>

<details markdown="1">
<summary>What is the difference between Adam with L2 regularization and AdamW?</summary>

**Adam rescales the gradient of the L2 penalty and weakens it for weights with large gradients, while AdamW applies weight decay directly.**

- With L2 regularization, the term $\gamma \mathbf{w}$ is part of the gradient, so Adam divides it by the root of the running average of squared gradients.
- AdamW takes the Adam step with the gradient of the loss alone, and then shrinks every weight by $\eta \gamma \mathbf{w}$.
- For plain SGD, the two give the same update, $\mathbf{w} \leftarrow \mathbf{w} - \eta\nabla f(\mathbf{w}) - \eta\gamma\mathbf{w}$, because SGD scales every part of the gradient by the same $\eta$.

</details>

<details markdown="1">
<summary>Why does gradient descent need a learning-rate schedule? What goes wrong if the rate is too high or too low?</summary>

**A large rate early gives fast progress, and a small rate late lets training settle into the minimum.**

- Too high: the steps overshoot in the steepest direction, and above $2 / \lambda_{\max}$ the loss diverges.
- Too low: progress in flat directions is very slow.
- With a constant rate, mini-batch noise keeps the weights moving around the minimum, so the rate must decay for the loss to settle.

</details>

<details markdown="1">
<summary>Why do Transformers use learning-rate warmup?</summary>

**Warmup prevents large, unreliable updates before the optimizer's statistics have stabilized.**

- At the start, Adam's averages rest on very few gradients, and the freshly initialized network can have large or badly scaled gradients, so full-size steps can make the loss diverge.
- Warmup raises the learning rate linearly from near zero over the first few steps, followed by cosine or linear decay.

</details>

## References

- [*Deep Learning*](https://www.deeplearningbook.org/) (Goodfellow, Bengio, Courville), chapter 8: optimization for training deep models, freely available online.
- [Kingma and Ba, *Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) (2014): the original Adam paper, including the bias correction.
- [Loshchilov and Hutter, *Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (2017): the paper that introduced AdamW.
- [Goh, *Why Momentum Really Works*](https://distill.pub/2017/momentum/) (Distill, 2017): an interactive explanation of momentum and the $\sqrt{\kappa}$ speed-up.
- [Goyal and others, *Accurate, Large Minibatch SGD*](https://arxiv.org/abs/1706.02677) (2017): the linear scaling rule with warmup.
