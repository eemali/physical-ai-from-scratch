# Math refresher: optimization

**Phase:** 1 · **Code:** [`optimizers.py`](../../code/optimizers.py) · **Related:** [linear algebra](linear-algebra.md), [probability](probability.md), [linear regression](../linear-regression.md)

> [!NOTE]
> Training is optimization: pick a loss, follow its gradient downhill. The learning rate, the shape of the loss surface (its curvature and conditioning), and how the optimizer remembers past gradients (momentum, Adam) decide whether training is fast, slow or unstable.

## Intuition

Imagine walking downhill in fog: you can only feel the slope under your feet. Gradient descent takes a step down the steepest slope, scaled by the learning rate. Too small a step and you crawl; too large and you overshoot, bounce across the valley and can end up higher than you started.

Most real loss surfaces are **long, narrow valleys**: steep across, nearly flat along. Gradient descent bounces between the steep walls while making slow progress along the floor. **Momentum** fixes this by remembering the direction you've been going, so the back-and-forth cancels out and the steady downhill direction builds up. **Adam** goes further and gives every parameter its own step size, based on how large its gradients have been.

## Math

### Convexity

A function is convex if the straight line between any two points on its graph lies above the graph:

$$
f(\theta \mathbf{x} + (1 - \theta)\mathbf{y}) \leq \theta f(\mathbf{x}) + (1 - \theta) f(\mathbf{y}), \qquad \theta \in [0, 1]
$$

For a twice-differentiable function, that is the same as the Hessian $\nabla^2 f$ being positive semi-definite everywhere. On a convex function every local minimum is a global minimum, which is why linear and logistic regression are easy to train. Neural network losses are not convex, but in high dimensions most critical points are saddle points rather than bad local minima, and gradient methods with some noise escape them.

### Gradient descent, and why conditioning matters

$$
\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \nabla f(\mathbf{w}_t)
$$

Near a minimum, any smooth loss looks like a quadratic $f(\mathbf{w}) = \frac{1}{2} \mathbf{w}^\top \mathbf{A} \mathbf{w}$, whose gradient is $\mathbf{A}\mathbf{w}$. One step multiplies the weights by $(\mathbf{I} - \eta \mathbf{A})$, so along each eigenvector of $\mathbf{A}$ the error shrinks by a factor $(1 - \eta \lambda_i)$. That gives two rules:

- **Stability:** every factor must have magnitude below 1, so the learning rate must satisfy $\eta < 2 / \lambda_{\max}$. The steepest direction sets the limit.
- **Speed:** the flattest direction shrinks by only $(1 - \eta \lambda_{\min})$ per step. With the best learning rate, the error shrinks by about $\frac{\kappa - 1}{\kappa + 1}$ per step, where $\kappa = \lambda_{\max} / \lambda_{\min}$ is the condition number (see [linear algebra](linear-algebra.md)).

A large condition number therefore means a small safe learning rate and slow progress along the flat directions. Standardizing features, normalization layers and adaptive optimizers all exist largely to fight this.

### Stochastic and mini-batch gradient descent

Computing the gradient over all $n$ samples is expensive. Mini-batch SGD estimates it from a random batch $\mathcal{B}$:

$$
\mathbf{g}_{\mathcal{B}} = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{i \in \mathcal{B}} \nabla \ell_i(\mathbf{w})
$$

The estimate is unbiased, and its variance falls as $1 / \lvert \mathcal{B} \rvert$. The noise is not only a cost: it helps escape saddle points and tends to favour flat minima, which generalize better. A common heuristic when changing batch size is to scale the learning rate in proportion (the linear scaling rule), usually together with warmup.

### Momentum

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla f(\mathbf{w}_t), \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta \mathbf{v}_{t+1}
$$

The velocity $\mathbf{v}$ is an exponentially weighted sum of past gradients. Gradient components that keep the same sign (along the valley) add up, giving an effective step of up to $\eta / (1 - \beta)$. Components that flip sign (across the valley) cancel. Typical $\beta$ is 0.9.

### RMSProp and Adam

RMSProp divides each parameter's step by a running root-mean-square of its gradient, so parameters with large gradients take smaller steps and vice versa. Adam combines that with momentum and corrects both running averages for starting at zero:

$$
\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{s}_t = \beta_2 \mathbf{s}_{t-1} + (1 - \beta_2)\mathbf{g}_t^2
$$

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1 - \beta_2^t}, \qquad \mathbf{w}_t = \mathbf{w}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}
$$

The defaults are $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$. Because the update is a ratio, its size is roughly $\eta$ in every coordinate regardless of the gradient's scale. That makes Adam robust to badly scaled parameters and noisy gradients, which is why it is the default for deep networks.

**AdamW.** Adding an L2 penalty to the loss doesn't work as intended with Adam, because the penalty's gradient gets divided by $\sqrt{\hat{\mathbf{s}}_t}$ too, so heavily updated weights are barely regularized. AdamW applies weight decay directly to the weights instead: $\mathbf{w} \leftarrow \mathbf{w} - \eta \lambda \mathbf{w}$, separate from the adaptive step. It is the standard optimizer for Transformers and VLAs.

### Learning-rate schedules

A fixed learning rate is a compromise: large enough to make early progress, small enough to settle at the end. Schedules change it over training:

- **Step decay:** divide by 10 at fixed epochs (common for CNNs).
- **Cosine decay:** smoothly from $\eta_{\max}$ to $\eta_{\min}$ over $T$ steps.
- **Linear warmup:** start small and ramp up to $\eta_{\max}$ over the first few hundred or thousand steps, then decay.

Warmup followed by cosine decay is the standard recipe for Transformers:

$$
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \frac{t - t_{\text{warmup}}}{T - t_{\text{warmup}}}\right)\right)
$$

## Diagram

How each optimizer turns gradients into a step:

```mermaid
flowchart LR
    G["Gradient g"] --> GD["Gradient descent: step = η g"]
    G --> M["Momentum: v = βv + g<br>step = η v"]
    G --> A1["Adam: m = running average of g"]
    G --> A2["Adam: s = running average of g²"]
    A1 --> AS["step = η m / (√s + ε)<br>with m and s bias-corrected"]
    A2 --> AS
```

## Code

Implemented in [`optimizers.py`](../../code/optimizers.py), with tests in [`test_optimizers.py`](../../code/test_optimizers.py):

```bash
uv run python 01-classical-ml/code/optimizers.py          # add --save to rewrite the figure below
uv run pytest 01-classical-ml
```

The test problem is $f(\mathbf{w}) = \frac{1}{2} \mathbf{w}^\top \mathbf{A} \mathbf{w}$ with $\mathbf{A} = \text{diag}(1, 25)$: a narrow valley with condition number 25, starting from $(-4, 2)$. The stability limit for gradient descent is $2 / \lambda_{\max} = 0.08$.

| Run | Steps until loss < 1e-6 |
| --- | --- |
| Gradient descent, learning rate 0.07 | 110 |
| Momentum, learning rate 0.07, β = 0.5 | 43 |
| Adam, learning rate 0.1 | 150 (first crossing; it keeps oscillating near the minimum) |
| Gradient descent, learning rate 0.079 | 351 (just inside the limit: it bounces for a long time) |
| Gradient descent, learning rate 0.081 | never: diverges, loss 2.6e+12 after 500 steps |

![Optimizer paths on the loss contours and loss per iteration](../../assets/optimizers-quadratic.png)

What the figure shows:

- **Gradient descent** zig-zags across the steep direction while creeping along the flat one.
- **Momentum**, with the same learning rate, cancels most of the zig-zag and is about 2.5 times faster.
- **Adam** isn't the fastest here. Its first steps are the same size in both coordinates, so it walks straight down the diagonal, and near the minimum it oscillates because its step size doesn't shrink with the gradient. On a clean, small quadratic that's a weakness; on a deep network with noisy gradients and parameters of very different scales, the same property is what makes it robust. A decaying learning rate fixes the oscillation.

## Where it is used

- **Every training run from Phase 2 onwards** uses SGD with momentum (common for CNNs) or AdamW (the default for Transformers, VLMs and VLAs).
- **Warmup plus cosine decay** is the standard schedule for Transformers (Phase 3) and for fine-tuning VLMs and VLAs (Phases 4 and 7).
- **Conditioning** explains why batch normalization and layer normalization help (Phase 2–3): they make the loss surface rounder.
- **Policy optimization** (Phase 6): PPO is gradient ascent on a clipped objective, usually with Adam.
- **Quantization-aware training** (Phase 8) fine-tunes with a small learning rate around an already good minimum.

## Common pitfalls

> [!WARNING]
> If the loss rises or becomes `NaN` in the first few hundred steps, lower the learning rate or add warmup before changing anything else. A learning rate above the stability limit diverges no matter how good the rest of the setup is.

- **Not plotting the loss.** Every run should log a loss curve; most optimizer problems are visible in it at a glance.
- **Unscaled inputs.** Features on very different scales create a high condition number, so gradient descent needs a tiny learning rate. Standardize inputs first.
- **L2 penalty with Adam instead of AdamW.** The regularization is weakened unpredictably. Use decoupled weight decay.
- **Forgetting to zero gradients** in PyTorch. Gradients accumulate by default, so each step would use the sum of all previous gradients.
- **Changing batch size without changing the learning rate.** A larger batch has less noise and usually tolerates, and needs, a larger learning rate.
- **Judging an optimizer on one problem.** As the figure shows, the ranking depends on the problem; Adam's strengths show up on large, noisy, badly scaled models.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>Why does gradient descent need a learning rate schedule? What goes wrong if the rate is too high or too low?</summary>

Too high, and steps overshoot the minimum along the steepest direction: above $2 / \lambda_{\max}$ the loss diverges, and just below it the weights bounce for a long time. Too low, and progress along flat directions is painfully slow, and SGD can get stuck near saddle points. A schedule gets the best of both: a large rate early to make fast progress and explore, and a small rate late to settle into the minimum instead of bouncing around it, since mini-batch noise keeps the weights moving unless the step shrinks. Warmup at the start protects against unstable early updates.

</details>

<details markdown="1">
<summary>How do momentum and Adam improve on plain gradient descent?</summary>

Momentum keeps a running sum of past gradients. In a narrow valley, the components across the valley flip sign and cancel, while the component along the floor keeps its sign and builds up, so the path stops zig-zagging. On the quadratic in this note, momentum reached the target in 43 steps against 110 for gradient descent at the same learning rate. Adam adds a per-parameter step size: it divides by a running root-mean-square of each parameter's gradient, so every parameter moves by roughly the learning rate regardless of its gradient scale. That makes it robust to badly scaled parameters and noisy gradients, which matters most for large networks.

</details>

<details markdown="1">
<summary>What is the largest stable learning rate for gradient descent on a quadratic, and why does ill-conditioning slow training?</summary>

For a quadratic with Hessian $\mathbf{A}$, each step multiplies the error along eigenvector $i$ by $(1 - \eta \lambda_i)$. Stability needs every factor below 1 in magnitude, so $\eta < 2 / \lambda_{\max}$. But the flattest direction then shrinks by only $(1 - \eta \lambda_{\min})$ per step, so the number of steps grows with the condition number $\kappa = \lambda_{\max} / \lambda_{\min}$. The steep direction limits the step size and the flat direction sets the speed. In this note's example, $\lambda_{\max} = 25$ gives a limit of 0.08: a learning rate of 0.079 still converges and 0.081 diverges.

</details>

<details markdown="1">
<summary>Why does mini-batch SGD work, and how does the batch size affect the learning rate?</summary>

The mini-batch gradient is an unbiased estimate of the full gradient, so on average it points the right way, at a fraction of the cost. Its noise has variance proportional to one over the batch size. Some noise is useful: it helps escape saddle points and sharp minima. With a larger batch the estimate is less noisy, so a larger learning rate is usually safe; a common heuristic scales the learning rate in proportion to the batch size, combined with warmup. Beyond some batch size, the gains stop and generalization can suffer.

</details>

<details markdown="1">
<summary>What is the difference between Adam with L2 regularization and AdamW?</summary>

With L2 in the loss, the penalty's gradient $\lambda \mathbf{w}$ goes through Adam's adaptive scaling like any other gradient, so it is divided by the running root-mean-square of the gradient. Weights with large, frequent gradients therefore get much less regularization than intended. AdamW decouples the two: it takes the adaptive step on the loss gradient only, and separately shrinks every weight by $\eta \lambda \mathbf{w}$. Regularization then works uniformly, which generalizes better, and AdamW became the standard for training Transformers.

</details>

<details markdown="1">
<summary>Why do Transformers use learning-rate warmup?</summary>

At the start of training, Adam's second-moment estimates are based on very few gradients and are unreliable, and the network is in a poorly conditioned region, so full-size steps can blow up the loss or push layers into saturated, hard-to-recover states. Warmup increases the learning rate linearly from near zero over the first few hundred or thousand steps, giving those statistics time to settle. It is usually followed by cosine or linear decay.

</details>

<details markdown="1">
<summary>Is training a neural network a convex problem? Should we worry about local minima?</summary>

No, the loss of a network with hidden layers is not convex: permuting hidden units alone gives many equivalent minima. In practice, bad local minima are rarely the problem in high dimensions. Most critical points are saddle points, where the loss curves up in some directions and down in others, and gradient noise plus momentum escape them. Real difficulties are more often poor conditioning, flat plateaus, and exploding or vanishing gradients, which careful initialization, normalization and learning-rate schedules address.

</details>

## References

- *Deep Learning* (Goodfellow, Bengio, Courville), chapter 8: optimization for training deep models
- [Kingma and Ba, *Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) (2014)
- [Loshchilov and Hutter, *Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (AdamW, 2017)
- [Goh, *Why Momentum Really Works*](https://distill.pub/2017/momentum/) (Distill, 2017): interactive explanation of momentum on quadratics
