# Diffusion models

**Phase:** 5 · **Related:** [ACT](../../06-rl-imitation/papers/act.md) (a CVAE policy), Diffusion Policy (to write), π0 (to write)

> [!NOTE]
> A diffusion model learns to generate data by reversing a gradual noising process: training teaches a network to predict the noise in a noisy sample, and sampling starts from pure noise and removes it step by step. This note covers the forward and reverse processes, the noise-prediction loss, noise schedules, DDPM and DDIM sampling, why diffusion captures several modes, conditioning and classifier-free guidance, and how it compares with VAEs and GANs.

## Introduction

- **The idea:** destroying data with noise is easy; a network learns to undo one small step of it, and many small steps turn noise into data.
- **Why it matters:** diffusion gives the best image quality and diversity among generative models, trains with a simple and stable loss, and represents data with several modes.
- **Where it is used:** image and video generation, and in robotics to generate action sequences (Diffusion Policy) and, through the closely related flow matching, π0's action expert.

![Forward and reverse processes on 2D data: two clusters become pure noise after 1000 steps, and the reverse process turns noise back into the two clusters](../assets/diffusion-chain.png)

## Core

### 1. Forward process: adding noise

**Each step mixes in a little Gaussian noise, with a variance set by the schedule.**

$$q(x_t \mid x_{t-1}) = \mathcal{N}\big(\sqrt{1 - \beta_t} \cdot x_{t-1}, \beta_t I\big)$$

Here $\beta_t$ is the noise added at step $t$, small and growing over $T$ steps. DDPM uses $T = 1000$ and $\beta_t$ rising linearly from 0.0001 to 0.02.

**The noisy sample at any step has a closed form, so training never runs the chain.**

With $\alpha_t = 1 - \beta_t$ and $\bar{\alpha} _t = \alpha_1 \alpha_2 \cdots \alpha_t$:

$$x_t = \sqrt{\bar{\alpha} _t} \cdot x_0 + \sqrt{1 - \bar{\alpha} _t} \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

$\bar{\alpha} _t$ is the share of the original signal's variance that is left: 1 at the start, close to 0 at step $T$, where $x_T$ is practically pure noise.

<details markdown="1">
<summary>Derivation of the closed form</summary>

One step gives $x_t = \sqrt{\alpha_t} x_{t-1} + \sqrt{1 - \alpha_t} \epsilon_t$. Substituting the same expression for $x_{t-1}$:

$$x_t = \sqrt{\alpha_t \alpha_{t-1}} x_{t-2} + \sqrt{\alpha_t (1 - \alpha_{t-1})} \epsilon_{t-1} + \sqrt{1 - \alpha_t} \epsilon_t$$

The two noise terms are independent Gaussians, so their sum is Gaussian with variance $\alpha_t (1 - \alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t \alpha_{t-1}$. Repeating down to $x_0$ gives signal $\sqrt{\bar{\alpha} _t} x_0$ and noise variance $1 - \bar{\alpha} _t$.

</details>

**The noise schedule decides how fast the signal disappears.**

![Noise schedules: with the linear schedule the signal is nearly gone by step 600; the cosine schedule removes it more evenly](../assets/diffusion-schedule.png)

With the linear schedule, many late steps are spent on almost pure noise. The cosine schedule (improved DDPM) spreads the destruction more evenly, which helps especially for small images.

### 2. Training: predict the noise

**The network learns to predict the noise that was added; the loss is a plain MSE.**

![Training: sample a clean example, a random step and noise, build the noisy sample in closed form, and train the network to predict the noise](../assets/diffusion-training.png)

$$\mathcal{L} = \mathbb{E} _{x_0, t, \epsilon} \big[ \lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2 \big]$$

| Step | What happens |
| --- | --- |
| 1 | Take a clean sample $x_0$ from the data |
| 2 | Pick a step $t$ uniformly from 1 to $T$, and noise $\epsilon \sim \mathcal{N}(0, I)$ |
| 3 | Build $x_t$ with the closed form |
| 4 | Predict $\epsilon_\theta(x_t, t)$ and minimize the squared error to $\epsilon$ |

**The network gets the step t as an input.**

The step is embedded (usually sinusoidally, as in transformers) and added inside the network, so one network handles every noise level. For images it is a U-Net; for other data, a transformer or an MLP.

**Predicting the noise is equivalent to predicting the clean sample.**

From $\epsilon_\theta$ and the closed form, $\hat{x} _0 = (x_t - \sqrt{1 - \bar{\alpha} _t} \cdot \epsilon_\theta) / \sqrt{\bar{\alpha} _t}$. Some models predict $x_0$ or a mix of the two (v-prediction) instead; Diffusion Policy predicts the noise.

### 3. Sampling: remove the noise step by step

**Start from pure noise and apply the network T times, each time removing a little noise.**

![One denoising step: the network predicts the noise in x_t, part of it is removed, and DDPM adds a little fresh noise](../assets/diffusion-step.png)

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \Big( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha} _t}} \epsilon_\theta(x_t, t) \Big) + \sigma_t z, \quad z \sim \mathcal{N}(0, I)$$

DDPM uses $\sigma_t^2 = \beta_t$; at the last step no noise is added.

**DDIM samples with far fewer steps, from the same trained network.**

![Sampling steps: DDPM uses all 1000 steps with fresh noise; DDIM uses 50 of them with no added noise](../assets/diffusion-sampling.png)

| | DDPM | DDIM |
| --- | --- | --- |
| Steps | All T, typically 1000 | A subsequence, typically 10–100 |
| Randomness | Fresh noise at every step (stochastic) | No added noise (deterministic): the same starting noise gives the same output |
| Training | Noise-prediction loss | The same network; only the sampler changes |
| Use | Original method | Standard when speed matters, e.g. 10 steps in Diffusion Policy for real-time control |

**The number of steps trades quality for speed.**

Each step is a full forward pass of the network, so sampling cost grows linearly with the steps. This is the main drawback of diffusion for real-time use.

### 4. Why diffusion captures several modes

**A regression model averages valid answers; diffusion picks one of them.**

![Two modes: MSE regression predicts the point between two clusters, while diffusion samples end in one cluster or the other, about half in each](../assets/diffusion-modes.png)

The figure is computed exactly: for data made of two clusters, the ideal noise predictor has a closed form, and DDIM sampling with it sends every sample into one cluster, about half to each. A regression model trained with MSE on the same data would predict the midpoint, which is in neither cluster.

**Each denoising step follows the gradient of the data density.**

The noise prediction is a scaled score: $\epsilon_\theta(x_t, t) \approx -\sqrt{1 - \bar{\alpha} _t} \cdot \nabla_{x} \log p_t(x_t)$. Removing it moves the sample uphill towards dense regions of the data. Early on, the noisy density has one broad peak; as the noise shrinks, the peak splits, and each sample follows whichever mode it is closer to.

In robotics: when demonstrations go around an obstacle on the left or on the right, a regression policy drives into the obstacle; a diffusion policy goes one way or the other.

### 5. Conditioning and guidance

**A conditional model takes the condition as an extra input.**

![Conditioning: the condition enters the network by concatenation, FiLM or cross-attention, and classifier-free guidance mixes conditional and unconditional predictions](../assets/diffusion-conditioning.png)

| Condition | Example | How it enters |
| --- | --- | --- |
| Class label | "dog" | An embedding added to the step embedding |
| Text | "a red cup on a table" | Cross-attention to text-encoder features |
| Robot observation | Camera images and joint positions | FiLM: the observation features scale and shift the network's feature maps (Diffusion Policy), or cross-attention |

**Classifier-free guidance strengthens the condition.**

During training, the condition is dropped at random (replaced by an empty token $\varnothing$), so one network learns both $\epsilon_\theta(x_t, t, c)$ and $\epsilon_\theta(x_t, t, \varnothing)$. At sampling:

$$\tilde{\epsilon} = \epsilon_\theta(x_t, t, \varnothing) + w \cdot \big(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing)\big)$$

$w = 1$ is the plain conditional model; $w > 1$ follows the condition more closely at some loss of diversity. It needs two forward passes per step.

### 6. Diffusion compared with other generative models

| | VAE | GAN | Diffusion |
| --- | --- | --- | --- |
| Training | Reconstruction + KL; stable | Generator against discriminator; unstable | Noise-prediction MSE; stable |
| Sample quality | Blurry | Sharp | Sharp |
| Diversity (all modes) | Good | Often misses modes (mode collapse) | Good |
| Sampling speed | One pass | One pass | Many passes (10–1000) |
| Likelihood | Lower bound | None | Lower bound |
| In robotics | ACT's CVAE | Rarely used | Diffusion Policy; flow matching in π0 |

**In practice:** use fewer sampling steps (DDIM, or distillation into one or a few steps) when latency matters, keep an exponential moving average of the weights for sampling, and normalize the data (for actions, to the range −1 to 1) so that it matches the scale of the noise.

## Interview questions

<details markdown="1">
<summary>What does a diffusion model learn, and what is its loss?</summary>

It learns to predict the noise $\epsilon$ that was added to a clean sample to make $x_t$, for a random noise level $t$. The loss is the mean squared error between the true and predicted noise, $\lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2$. The noisy sample is built directly with the closed form, so no chain is simulated during training.

</details>

<details markdown="1">
<summary>Why can the noisy sample at step t be computed in one shot?</summary>

Each step adds independent Gaussian noise and scales the signal, and sums of independent Gaussians are Gaussian. Composing $t$ steps gives $x_t = \sqrt{\bar{\alpha} _t} x_0 + \sqrt{1 - \bar{\alpha} _t} \epsilon$, with $\bar{\alpha} _t$ the product of $1 - \beta_s$ over the steps. Training can therefore pick any $t$ and build $x_t$ directly.

</details>

<details markdown="1">
<summary>What is the difference between DDPM and DDIM sampling?</summary>

DDPM runs all $T$ steps (typically 1000) and adds fresh noise at each, so sampling is stochastic and slow. DDIM uses the same trained network but a different, non-Markovian update that can skip steps and add no noise, so 10–100 steps suffice and the result is deterministic given the starting noise. Only the sampler changes, not the training.

</details>

<details markdown="1">
<summary>Why do diffusion models handle multimodal data better than regression?</summary>

Regression with MSE predicts the mean of the targets, which lies between modes when there are several valid answers. Diffusion learns the whole distribution: each denoising step moves the sample towards high-density regions, and as noise shrinks, the sample commits to one mode. For robot actions, this means choosing one valid way to do a task instead of an average that may be invalid.

</details>

<details markdown="1">
<summary>What is the role of the noise schedule?</summary>

It sets how much noise each step adds, and so how quickly the signal fraction $\bar{\alpha} _t$ falls. The linear schedule destroys the signal early, wasting many steps on nearly pure noise; the cosine schedule spreads the destruction more evenly. The schedule must end with $\bar{\alpha} _T$ close to 0, so that sampling can start from pure Gaussian noise.

</details>

<details markdown="1">
<summary>How does classifier-free guidance work?</summary>

The model is trained with the condition dropped at random, so it learns both conditional and unconditional noise predictions. At sampling, the difference between them is amplified by a weight $w$: $\tilde{\epsilon} = \epsilon_\varnothing + w (\epsilon_c - \epsilon_\varnothing)$. A larger $w$ follows the condition more closely but reduces diversity, and each step needs two forward passes.

</details>

<details markdown="1">
<summary>What is the main drawback of diffusion for real-time robotics, and how is it addressed?</summary>

Sampling needs many forward passes of the network, one per denoising step, so latency is high. Fixes include DDIM with about 10 steps, predicting a whole chunk of actions per sampling run so the controller runs faster than the model, distilling the model into one or a few steps (consistency models), and flow matching, which learns straighter paths that need fewer steps.

</details>

<details markdown="1">
<summary>How does diffusion compare with a VAE?</summary>

Both are latent-variable models trained with a likelihood bound. A VAE encodes in one step and decodes in one pass, but its samples tend to be blurry and its latent is low-dimensional. Diffusion has a fixed, non-learned "encoder" (adding noise), a latent of the same size as the data, and many decoding steps, which gives sharper samples and better coverage of all modes at a higher sampling cost.

</details>
