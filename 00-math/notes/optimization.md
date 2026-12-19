# Optimization

**Phase:** 0 · **Code:** [`optimizers.py`](../code/optimizers.py) · **Related:** [linear algebra](linear-algebra.md), [probability](probability.md), [linear regression](../../01-classical-ml/notes/linear-regression.md)

> [!NOTE]
> Training = minimizing a loss $f(\mathbf{w})$ over the weights $\mathbf{w}$ by following its gradient $\mathbf{g} = \nabla f(\mathbf{w})$ with learning rate $\eta$. The learning rate, the curvature of the loss and the optimizer's memory of past gradients decide whether training is fast, slow or unstable.

## Update rules

| Method | Update | What it does | Typical settings |
| --- | --- | --- | --- |
| Gradient descent | $\mathbf{w} _{t+1} = \mathbf{w} _t - \eta \mathbf{g} _t$ | Step against the gradient | $\eta$ below $2 / \lambda_{\max}$ |
| Mini-batch SGD | Same, with $\mathbf{g}$ averaged over a batch $\mathcal{B}$ | Cheap, noisy, correct on average | Batch 32–4096 |
| Momentum | $\mathbf{v} _{t+1} = \beta \mathbf{v} _t + \mathbf{g} _t$, then $\mathbf{w} _{t+1} = \mathbf{w} _t - \eta \mathbf{v} _{t+1}$ | Sums past gradients: oscillations cancel, consistent directions accumulate | $\beta = 0.9$ |
| RMSProp | Divide each weight's step by $\sqrt{\text{running mean of } g^2}$ | Per-weight step size | Decay 0.9–0.99 |
| Adam | Momentum + RMSProp + bias correction (below) | Every weight moves about $\eta$ per step | $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ |
| AdamW | Adam step, then $\mathbf{w} \leftarrow \mathbf{w} - \eta \gamma \mathbf{w}$ | Weight decay ($\gamma$) that is not rescaled by Adam | $\gamma$ from 0.01 to 0.1 |

**Adam in full** (all operations per weight):

$$
\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{s}_t = \beta_2 \mathbf{s}_{t-1} + (1 - \beta_2)\mathbf{g}_t^2
$$

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1 - \beta_2^t}, \qquad \mathbf{w}_t = \mathbf{w}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}
$$

- The bias correction compensates for $\mathbf{m}$ and $\mathbf{s}$ starting at zero.

<details markdown="1">
<summary>Derivation of the bias correction (often asked)</summary>

1. Unrolling the average from $\mathbf{m}_0 = \mathbf{0}$ gives $\mathbf{m}_t = (1 - \beta_1) \sum _{k=1}^{t} \beta_1^{t-k} \mathbf{g}_k$.
2. If the gradient were constant, $\mathbf{g}_k = \mathbf{g}$, the weights sum to $1 - \beta_1^t$, so $\mathbf{m}_t = (1 - \beta_1^t)\mathbf{g}$: too small in early steps.
3. Dividing by $1 - \beta_1^t$ removes this factor. For example, at $t = 1$ with $\beta_1 = 0.9$, $\mathbf{m}_1 = 0.1\mathbf{g}$ and $\hat{\mathbf{m}}_1 = \mathbf{g}$. The same applies to $\mathbf{s}_t$ with $\beta_2$.

</details>

- Example: first gradient $(-4, 50)$ → Adam's first step with $\eta = 0.1$ is $(+0.1, -0.1)$. Gradient descent would move the second weight 12.5 times further.

## Key results

### Learning rate limit and conditioning

Near a minimum, every smooth loss is approximately a quadratic with Hessian $\mathbf{A}$. Its eigenvalues range from $\lambda_{\min}$ (flattest direction) to $\lambda_{\max}$ (steepest direction), and $\kappa = \lambda_{\max} / \lambda_{\min}$ is the condition number.

> [!IMPORTANT]
> - **Stable only if** $\eta < 2 / \lambda_{\max}$: the steepest direction sets the limit.
> - **Speed** is set by the flattest direction, which improves by only a factor $1 - \eta \lambda_{\min}$ per step.
> - Large $\kappa$ → small safe $\eta$ → slow training. Standardization, normalization layers and Adam reduce the effect.

<details markdown="1">
<summary>Derivation of the learning rate limit (often asked)</summary>

1. For $f(\mathbf{w}) = \frac{1}{2}\mathbf{w}^\top \mathbf{A} \mathbf{w}$ the gradient is $\mathbf{A}\mathbf{w}$, so one step gives $\mathbf{w} _{t+1} = (\mathbf{I} - \eta \mathbf{A})\mathbf{w} _t$.
2. Along each eigenvector of $\mathbf{A}$, this multiplies the error by $1 - \eta \lambda_i$, independently of the other directions.
3. The error shrinks only if every factor lies between −1 and 1. The steepest direction reaches −1 first, which gives $\eta < 2 / \lambda_{\max}$.

</details>

Example with $\mathbf{A} = \text{diag}(1, 25)$, so $\kappa = 25$ and the limit is 0.08:

| $\eta$ | Flat factor $1 - \eta$ | Steep factor $1 - 25\eta$ | Result |
| --- | --- | --- | --- |
| 0.07 | 0.93 | −0.75 | Converges with a zig-zag |
| 0.08 | 0.92 | −1.00 | At the limit |
| 0.10 | 0.90 | −1.50 | Diverges |

### Convexity

- Definition: the line segment between any two points of the graph never lies below the graph; equivalently, the Hessian is positive semi-definite everywhere.
- Convex → every local minimum is global. Linear and logistic regression are convex.
- Not convex: $w^4 - w^2$ (minima at $w \approx \pm 0.71$), and every neural network.
- In high dimensions, the usual obstacle is a **saddle point** (curving up in some directions, down in others), not a poor local minimum. Gradient noise and momentum help to pass it.

### Mini-batch noise

$$
\mathbf{g}_{\mathcal{B}} = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{i \in \mathcal{B}} \nabla \ell_i(\mathbf{w})
$$

- Unbiased: equal to the full gradient on average.
- Variance $\propto 1 / \lvert \mathcal{B} \rvert$: batch 128 has a quarter of the variance of batch 32.
- Noise helps to escape saddle points and favours flat minima, which generalize better.
- **Linear scaling rule:** multiply the batch size by $k$ → multiply $\eta$ by about $k$, with warmup.

### Momentum and Adam in one line each

- **Momentum:** a constant gradient gives steps up to $1 / (1 - \beta)$ times larger, which is 10 times for $\beta = 0.9$.
- **Adam:** the step is a ratio of average gradient to gradient size, so its size is about $\eta$ for every weight, whatever the gradient scale.
- **AdamW vs Adam + L2:** with Adam, the L2 gradient $\gamma \mathbf{w}$ is divided by $\sqrt{\hat{\mathbf{s}}_t}$, so weights with large gradients are barely regularized. AdamW shrinks all weights equally.

## Learning-rate schedules

| Schedule | Rule | Typical use |
| --- | --- | --- |
| Constant | $\eta_t = \eta$ | Small experiments |
| Step decay | Divide by 10 at fixed epochs | CNNs |
| Linear warmup | Rise from near 0 to $\eta_{\max}$ over the first steps | Transformers, large batches |
| Cosine decay | Half a cosine wave from $\eta_{\max}$ down to $\eta_{\min}$ | Transformers, fine-tuning |

Standard recipe for Transformers: linear warmup over the first few hundred or thousand steps, then cosine decay to near zero.

## Diagram

```mermaid
flowchart LR
    G["Gradient g"] --> GD["Gradient descent: step = η g"]
    G --> M["Momentum: v = βv + g<br>step = η v"]
    G --> A1["Adam: m = running average of g"]
    G --> A2["Adam: s = running average of g²"]
    A1 --> AS["step = η m / (√s + ε)<br>with m and s bias-corrected"]
    A2 --> AS
```

## Experiment

Code: [`optimizers.py`](../code/optimizers.py) and [`test_optimizers.py`](../code/test_optimizers.py). Run `uv run python 00-math/code/optimizers.py` (add `--save` to rewrite the figure) and `uv run pytest 00-math`.

Quadratic with $\mathbf{A} = \text{diag}(1, 25)$, start $(-4, 2)$, stability limit 0.08:

| Optimizer and settings | Steps until the loss is below $10^{-6}$ |
| --- | --- |
| Gradient descent, $\eta = 0.07$ | 110 |
| Momentum, $\eta = 0.07$, $\beta = 0.5$ | 43 |
| Adam, $\eta = 0.1$ | 150, then oscillates near the minimum for a while |
| Gradient descent, $\eta = 0.079$ (just below the limit) | 351 |
| Gradient descent, $\eta = 0.081$ (just above the limit) | Never: loss $2.6 \times 10^{12}$ after 500 steps |

![Optimizer paths on the loss contours and loss per iteration](../assets/optimizers-quadratic.png)

- Gradient descent zig-zags in the steep direction.
- Momentum removes most of the zig-zag: about 2.5 times faster.
- Adam first moves along the diagonal (equal steps) and oscillates near the minimum, because its steps do not shrink with the gradient. On large, noisy, badly scaled networks the same behaviour makes it robust.

## Which optimizer to use

| Situation | Choice |
| --- | --- |
| Transformers, vision-language models, VLAs | AdamW with warmup and cosine decay |
| CNNs trained from scratch | SGD with momentum 0.9 and step or cosine decay, or AdamW |
| Fine-tuning a pretrained model | AdamW with a small $\eta$ and short warmup |
| Small convex problems | Plain gradient descent or a second-order method |

## Where it is used

- **Phase 2 onwards:** every training run uses SGD with momentum or AdamW.
- **Phases 3, 4 and 7:** warmup with cosine decay for Transformers and fine-tuning.
- **Phases 2–3:** normalization layers help because they improve conditioning.
- **Phase 6:** PPO is trained by gradient ascent, usually with Adam.

## Pitfalls

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Loss rises or becomes `NaN` early | Learning rate above the stability limit | Lower $\eta$ or add warmup |
| Very slow progress | Unscaled inputs, large $\kappa$ | Standardize inputs, use Adam or normalization |
| Regularization has little effect | L2 penalty used with Adam | Use AdamW |
| Each step grows larger | Gradients not reset in PyTorch | Call `optimizer.zero_grad()` every step |
| Unstable after increasing the batch size | Learning rate not adjusted | Scale $\eta$ with the batch size, add warmup |
| Loss stalls near the end | Learning rate too high to settle | Decay the learning rate |

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. -->

<details markdown="1">
<summary>Why does gradient descent need a learning rate schedule? What goes wrong if the rate is too high or too low?</summary>

**A large rate early gives fast progress; a small rate late lets training settle into the minimum.**

- Too high: steps overshoot in the steepest direction; above $2 / \lambda_{\max}$ the loss diverges.
- Too low: progress in flat directions is very slow.
- Mini-batch noise keeps the weights moving near the minimum unless $\eta$ decreases. Warmup prevents unstable early updates.

</details>

<details markdown="1">
<summary>How do momentum and Adam improve on plain gradient descent?</summary>

**Momentum reduces zig-zagging; Adam gives each weight a step size suited to its gradients.**

- Momentum sums past gradients: oscillating components cancel and consistent ones accumulate. In this note's experiment it needed 43 steps instead of 110.
- Adam divides each weight's average gradient by its typical gradient size, so every weight moves by about $\eta$. This makes it robust to badly scaled parameters and noisy gradients.

</details>

<details markdown="1">
<summary>What is the largest stable learning rate for gradient descent on a quadratic, and why does ill-conditioning slow training?</summary>

**The limit is $2 / \lambda_{\max}$; with a large condition number, the flattest direction then improves very slowly.**

- Each step multiplies the error along eigenvector $i$ by $1 - \eta \lambda_i$, which must lie between −1 and 1.
- Below the limit, the factor for the flattest direction is close to 1, so the number of steps grows with $\kappa$.
- Example: $\lambda_{\max} = 25$ gives a limit of 0.08; 0.079 converges and 0.081 diverges.

</details>

<details markdown="1">
<summary>Why does mini-batch SGD work, and how does the batch size affect the learning rate?</summary>

**The batch gradient is correct on average, and a larger batch reduces its noise, which usually allows a larger learning rate.**

- The expected batch gradient equals the full gradient, at a much lower cost per step.
- Variance is inversely proportional to the batch size; some noise helps to escape saddle points.
- Heuristic: scale $\eta$ with the batch size and add warmup, until larger batches stop helping.

</details>

<details markdown="1">
<summary>What is the difference between Adam with L2 regularization and AdamW?</summary>

**Adam rescales the L2 gradient and weakens it; AdamW applies weight decay directly.**

- With L2, the gradient $\gamma \mathbf{w}$ is divided by the root of the running average of squared gradients, so weights with large gradients are barely regularized.
- AdamW takes the Adam step with the loss gradient only, then multiplies every weight by $1 - \eta \gamma$.

</details>

<details markdown="1">
<summary>Why do Transformers use learning-rate warmup?</summary>

**Warmup prevents large, unreliable updates before the optimizer's statistics have stabilized.**

- Early on, Adam's averages rest on very few gradients and the network is poorly conditioned, so full-size steps can make the loss diverge.
- Warmup raises $\eta$ linearly from near zero over the first steps, followed by cosine or linear decay.

</details>

<details markdown="1">
<summary>Is training a neural network a convex problem? Should we worry about local minima?</summary>

**No, the loss is not convex, but poor local minima are rarely the main difficulty.**

- Swapping two hidden units gives different weights with the same loss, so there are many separate minima.
- Most points with zero gradient in high dimensions are saddle points, which noise and momentum help to pass.
- The usual difficulties are poor conditioning, flat regions and exploding or vanishing gradients.

</details>

## References

- *Deep Learning* (Goodfellow, Bengio, Courville), chapter 8
- [Kingma and Ba, *Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) (2014)
- [Loshchilov and Hutter, *Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (AdamW, 2017)
- [Goh, *Why Momentum Really Works*](https://distill.pub/2017/momentum/) (Distill, 2017)
