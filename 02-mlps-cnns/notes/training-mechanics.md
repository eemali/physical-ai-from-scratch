# Training mechanics

**Phase:** 2 · **Code:** [`training.py`](../code/training.py) · **Related:** [MLPs and backpropagation](mlp-backprop.md), [optimization](../../00-math/notes/optimization.md), [evaluation](../../01-classical-ml/notes/evaluation.md)

> [!NOTE]
> A network with the right architecture can still fail to train: its signal can vanish or explode, it can overfit, or a small bug can hide behind a loss that looks almost reasonable. This note covers the techniques that make deep networks train reliably: initialization, batch and layer normalization, dropout and other regularizers, gradient clipping and mixed precision, and a checklist for debugging a training run. Optimizers, weight decay and learning-rate schedules are in the [optimization](../../00-math/notes/optimization.md) note.

## Introduction

- **Initialization:** the scale of the starting weights decides whether the signal keeps its size through many layers.
- **Normalization:** batch and layer normalization re-center and rescale the values inside the network, which makes training faster and less sensitive to the learning rate and the initialization.
- **Regularization:** dropout, data augmentation, early stopping and label smoothing reduce overfitting.
- **Stability and debugging:** gradient clipping and mixed precision keep training stable and fast, and a few simple checks catch most bugs before they waste a long run.

## Core

### 1. Initialization

**Why the scale matters.** At the start of training, the weights are random. Each layer multiplies its input by a weight matrix, so the size of the signal changes from layer to layer by roughly the same factor. If that factor is a little below 1, the activations shrink exponentially with depth; if it is a little above 1, they grow exponentially. The gradients flow back through the same weights and behave the same way (see section 5 of the [MLP](mlp-backprop.md) note). Initialization chooses the variance of the random weights so that this factor is about 1.

**The variance of one layer.** For a neuron with $n$ inputs, $z = \sum_i w_i a_i$, where the weights are independent with mean zero and variance $\text{Var}(w)$:

$$
\text{Var}(z) = n \text{Var}(w) \mathbb{E}[a^2]
$$

For ReLU, about half of the previous layer's pre-activations are cut to zero, so $\mathbb{E}[a^2]$ is half their variance, and each layer multiplies the variance by $\frac{1}{2} n \text{Var}(w)$. Keeping this factor at 1 gives He initialization:

$$
\text{Var}(w) = \frac{2}{n _{\text{in}}}
$$

where $n _{\text{in}}$ is the number of inputs to the layer.

<details markdown="1">
<summary>Derivation of He and Xavier initialization</summary>

1. With independent, zero-mean weights, each term $w_i a_i$ of $z^{l}$ has mean zero:

    $$\mathbb{E}[w_i a_i] = \mathbb{E}[w_i] \mathbb{E}[a_i] = 0 \cdot \mathbb{E}[a_i] = 0$$

    Its variance is therefore the expectation of its square, and $\mathbb{E}[w_i^2] = \text{Var}(w)$ because the weights have mean zero:

    $$\text{Var}(w_i a_i) = \mathbb{E}[w_i^2] \mathbb{E}[a_i^2] = \text{Var}(w) \mathbb{E}[a^2]$$

    Different terms are uncorrelated, because each has its own independent, zero-mean weight:

    $$\text{Cov}(w_i a_i, w_j a_j) = \mathbb{E}[w_i] \mathbb{E}[w_j] \mathbb{E}[a_i a_j] = 0$$

    So the variances of the $n _{\text{in}}$ terms add: $\text{Var}(z^{l}) = n _{\text{in}} \text{Var}(w) \mathbb{E}[(a^{l-1})^2]$.

2. Zero-mean weights make $z^{l-1}$ symmetric around zero, so its positive and negative values contribute equally to $\mathbb{E}[(z^{l-1})^2]$. ReLU keeps only the positive values, and $\mathbb{E}[(z^{l-1})^2] = \text{Var}(z^{l-1})$ because $z^{l-1}$ has mean zero:

    $$\mathbb{E}[(a^{l-1})^2] = \frac{1}{2} \mathbb{E}[(z^{l-1})^2] = \frac{1}{2} \text{Var}(z^{l-1})$$

3. Then $\text{Var}(z^{l}) = \frac{1}{2} n _{\text{in}} \text{Var}(w) \text{Var}(z^{l-1})$, which stays constant when $\text{Var}(w) = 2 / n _{\text{in}}$: He initialization.

4. The backward pass multiplies the gradient by the transposed weights, so the same argument with the number of outputs gives $\text{Var}(w) = 2 / n _{\text{out}}$ for steady gradients. He initialization uses the forward version.

5. For tanh, which is close to the identity near zero, step 2 has no factor of $\frac{1}{2}$, so the variance should be $1 / n _{\text{in}}$ forward and $1 / n _{\text{out}}$ backward. Xavier (Glorot) initialization compromises between the two with $\text{Var}(w) = 2 / (n _{\text{in}} + n _{\text{out}})$.

</details>

**Example:** the figure follows the spread of the activations through 20 ReLU layers of width 256 at initialization, for three weight variances. With He initialization, the standard deviation stays near 0.38 at every layer. With variance $1 / n$, it halves in variance at every layer, falling from 0.27 to 0.011 at layer 10 and 0.0004 at layer 20. With $3 / n$, it grows by a factor of $\sqrt{1.5}$ per layer, to 22.6 at layer 20.

![Standard deviation of the ReLU activations through 20 layers at initialization, for weight variances 1/n, 2/n and 3/n](../assets/init-activations.png)

- **Use He initialization for ReLU-like activations and Xavier for tanh and sigmoid.**

    The right variance depends on the activation, because the activation decides how much of the signal survives each layer. GELU and leaky ReLU behave close enough to ReLU that He initialization is the usual choice for them.

- **PyTorch's default initialization for linear layers is smaller than He initialization.**

    `nn.Linear` draws its weights uniformly with variance $1 / (3 n _{\text{in}})$, a sixth of He's $2 / n _{\text{in}}$. With ReLU, each layer then multiplies the variance by about $1/6$. In a shallow network this hardly matters, but in a deep one the signal shrinks to almost nothing: the 10-layer network without batch normalization in section 2 uses this default and never starts learning. For deep networks without normalization, set the initialization explicitly.

- **Small weights in the last layer give a sensible starting loss.**

    If the logits start close to zero, the softmax predicts nearly uniform probabilities, and the first loss is about $\log K$ for $K$ classes. To start with logits close to zero, some networks scale the last layer's weights down at initialization, so that training does not begin with confident, random predictions (see the checklist in section 5).

### 2. Normalization

**Batch normalization.** Batch normalization (batch norm) standardizes each feature over the current mini-batch, then lets the network rescale it. For a batch of $m$ samples, each a feature vector $\mathbf{x} _i$ with $d$ features:

1. Compute the batch mean and the batch variance of every feature, as vectors with $d$ entries, where the square is taken entry by entry:

    $$\boldsymbol{\mu} = \frac{1}{m} \sum_{i=1}^{m} \mathbf{x} _i, \qquad \boldsymbol{\sigma}^2 = \frac{1}{m} \sum_{i=1}^{m} (\mathbf{x} _i - \boldsymbol{\mu})^2$$

2. Standardize each sample, entry by entry: $\hat{\mathbf{x}} _i = (\mathbf{x} _i - \boldsymbol{\mu}) / \sqrt{\boldsymbol{\sigma}^2 + \epsilon}$, where a small $\epsilon$ such as $10^{-5}$ avoids division by zero.

3. Rescale and shift with two learnable vectors of length $d$: $\mathbf{y} _i = \boldsymbol{\gamma} \odot \hat{\mathbf{x}} _i + \boldsymbol{\beta}$, starting at $\boldsymbol{\gamma} = \mathbf{1}$ and $\boldsymbol{\beta} = \mathbf{0}$.

Each feature is standardized with its own mean and variance, independently of the other features. In a convolutional network, the same steps run per channel, with the mean and variance taken over all samples and all positions of that channel.

Step 3 matters because a standardized feature with mean 0 and variance 1 may not be what the next layer needs. With $\gamma$ and $\beta$, the network can choose any mean and spread, and it can even undo the normalization if that is best.

**Training mode and evaluation mode.** At test time there may be a single sample, so batch statistics are not available, and the prediction for one sample should not depend on the others in its batch. During training, batch norm therefore keeps running averages of the mean and variance, updated after each batch as $\text{running} \leftarrow 0.9 \cdot \text{running} + 0.1 \cdot \text{batch value}$. In evaluation mode, it normalizes with these fixed running averages instead of the batch statistics. In PyTorch, `model.train()` and `model.eval()` switch between the two.

**Example:** the figure trains an MLP with 10 hidden layers of 128 ReLU units on the digits, with PyTorch's default initialization and SGD with momentum. Without batch norm, the signal vanishes through the layers, the loss stays at $\log 10 = 2.30$ and the accuracy stays at chance, about 10%. With a batch norm layer after every hidden linear layer, the same network reaches 92% test accuracy after 5 epochs and 98% after 25.

![Training loss and test accuracy of a 10-layer MLP with and without batch normalization](../assets/batchnorm-training.png)

- **Batch norm makes training faster and less sensitive to the learning rate and the initialization.**

    Whatever the earlier layers do to the scale of the signal, each batch norm layer brings it back to a controlled mean and spread, so a poor initialization or a large learning rate cannot make the activations vanish or explode. The original paper explained the benefit as reducing "internal covariate shift", the changing distribution of each layer's inputs. Later work found that a better explanation is that batch norm makes the loss surface smoother, so larger steps are safe.

- **Batch norm depends on the batch, which causes its main problems.**

    The batch statistics are noisy estimates, so very small batches, such as 2 to 8 samples in detection or segmentation, give poor normalization. The noise also acts as a mild regularizer. And the difference between the batch statistics in training and the running averages in evaluation is a frequent source of bugs: forgetting `model.eval()` at test time, or fine-tuning with tiny batches that corrupt the running averages.

<details markdown="1">
<summary>Backward pass of batch norm</summary>

For one feature over a batch of $m$ values $x_1, \dots, x_m$, batch norm computes the following, with $\epsilon$ left out because it does not change the steps:

$$\mu = \frac{1}{m} \sum_{k=1}^{m} x_k, \qquad \sigma^2 = \frac{1}{m} \sum_{k=1}^{m} (x_k - \mu)^2, \qquad \hat{x}_j = \frac{x_j - \mu}{\sigma}, \qquad y_j = \gamma \hat{x}_j + \beta$$

The incoming gradient is $g_j = \partial L / \partial y_j$, and the goal is $\partial L / \partial x_i$.

**Step 1, through the scale and shift:** $\partial L / \partial \hat{x}_j = \gamma g_j$.

**Step 2, every input affects every normalized value:** changing $x_i$ changes $\hat{x}_i$ directly, and also $\mu$ and $\sigma$, which appear in every $\hat{x}_j$, so the chain rule sums over all $j$:

$$\frac{\partial L}{\partial x_i} = \sum_{j=1}^{m} \frac{\partial L}{\partial \hat{x}_j} \frac{\partial \hat{x}_j}{\partial x_i} = \gamma \sum_j g_j \frac{\partial \hat{x}_j}{\partial x_i}$$

**Step 3, the derivatives of the statistics:** the mean gives $\partial \mu / \partial x_i = 1/m$. For the variance, the term $k = i$ contributes through $x_i$ itself, and every term contributes through $\mu$; the second part vanishes because the deviations from the mean sum to zero:

$$\frac{\partial \sigma^2}{\partial x_i} = \frac{2}{m} (x_i - \mu) - \frac{2}{m} \sum_k (x_k - \mu) \cdot \frac{1}{m} = \frac{2}{m} (x_i - \mu)$$

Then, since $\partial \sigma / \partial \sigma^2 = 1 / (2\sigma)$:

$$\frac{\partial \sigma}{\partial x_i} = \frac{1}{2\sigma} \cdot \frac{2}{m} (x_i - \mu) = \frac{\hat{x}_i}{m}$$

**Step 4, the derivative of each normalized value:** the quotient rule on $\hat{x} _j = (x_j - \mu) / \sigma$, with $\delta _{ij}$ equal to 1 if $i = j$ and 0 otherwise, gives three routes from $x_i$ to $\hat{x}_j$: directly, through the mean and through the spread:

$$\frac{\partial \hat{x}_j}{\partial x_i} = \frac{1}{\sigma} \Big( \delta_{ij} - \frac{\partial \mu}{\partial x_i} \Big) - \frac{x_j - \mu}{\sigma^2} \frac{\partial \sigma}{\partial x_i} = \frac{1}{\sigma} \Big( \delta_{ij} - \frac{1}{m} - \frac{\hat{x}_j \hat{x}_i}{m} \Big)$$

**Step 5, put together:** inserting Step 4 into Step 2 and summing each term over $j$, where the $\delta_{ij}$ keeps only the term $j = i$:

$$\frac{\partial L}{\partial x_i} = \frac{\gamma}{\sigma} \sum_j g_j \Big( \delta_{ij} - \frac{1}{m} - \frac{\hat{x}_i \hat{x}_j}{m} \Big) = \frac{\gamma}{\sigma} \Big( g_i - \frac{1}{m} \sum_j g_j - \hat{x}_i \frac{1}{m} \sum_j g_j \hat{x}_j \Big)$$

**Example:** with $m = 4$, $\gamma = 1$, $\mathbf{x} = [0 \enspace 0 \enspace 2 \enspace 2]^\top$ and $\mathbf{g} = [1 \enspace 0 \enspace 0 \enspace 0]^\top$, the statistics are $\mu = 1$ and $\sigma = 1$, so $\hat{\mathbf{x}} = [-1 \enspace {-1} \enspace 1 \enspace 1]^\top$. The two averages in the bracket are $\frac{1}{m} \sum_j g_j = 0.25$ and $\frac{1}{m} \sum_j g_j \hat{x}_j = -0.25$, so the bracket for each $i$ is $g_i - 0.25 + 0.25 \hat{x}_i$, and the gradient is $[0.5 \enspace {-0.5} \enspace 0 \enspace 0]^\top$. For $\mathbf{x} = [0 \enspace 0 \enspace 20 \enspace 20]^\top$, $\hat{\mathbf{x}}$ and the bracket are unchanged but $\sigma = 10$, so the gradient becomes $[0.05 \enspace {-0.05} \enspace 0 \enspace 0]^\top$, 10 times smaller.

Two things follow. The factor $1 / \sigma$ makes the gradient inversely proportional to the spread of the inputs, so the size of the backward pass is set by the forward statistics, not by the scale of the weights. And the bracket sums to zero and is orthogonal to $\hat{\mathbf{x}}$: the gradient cannot shift all the inputs together or scale them all, the two changes that batch norm would undo anyway.

</details>

**Layer normalization.** Layer normalization (layer norm) applies the same three steps, but over the features of each sample instead of over the batch. For one sample with features $x_1, \dots, x_d$:

1. Compute the mean and the variance over its features, two numbers per sample: $\mu = \frac{1}{d} \sum_{j=1}^{d} x_j$ and $\sigma^2 = \frac{1}{d} \sum_{j=1}^{d} (x_j - \mu)^2$.

2. Standardize each feature: $\hat{x} _j = (x_j - \mu) / \sqrt{\sigma^2 + \epsilon}$.

3. Rescale and shift with a learnable $\gamma_j$ and $\beta_j$ per feature: $y_j = \gamma_j \hat{x} _j + \beta_j$.

Batch norm computes one mean per feature, shared by the samples of the batch; layer norm computes one mean per sample, shared by its features. Each sample is normalized on its own, so the result does not depend on the batch size or the other samples, and training and evaluation behave identically. It is the standard normalization in transformers and recurrent networks, where batch statistics are awkward because sequences have different lengths.

**Instance normalization.** Instance normalization (instance norm) applies the same steps to each channel of each sample on its own: the mean and variance are taken over that channel's $H \times W$ positions only, and each channel has a learnable $\gamma$ and $\beta$. Removing each image's channel statistics removes its overall contrast and color, its "style", which is why instance norm is used in style transfer and image generation. It has the fewest values to average of the four methods, and on a $1 \times 1$ feature map it fails completely, because a single value has zero variance.

**Group normalization.** Group normalization splits the channels of each sample into groups and normalizes within each group. Like layer norm it does not depend on the batch, and it works well in convolutional networks trained with small batches. With a single group it equals layer norm, and with one channel per group it equals instance norm.

For activations with $N$ samples, $C$ channels and $H \times W$ spatial positions, with the channels split into $G$ groups for group norm, the figure shows which values each method normalizes together. Each box is the activation tensor of one batch, and the shaded block marks the values that share one mean and variance. Only batch norm's block covers several samples, which is why only batch norm depends on the batch.

![The activation tensor drawn as a box for batch, layer, instance and group norm, with the values that share one mean and variance shaded](../assets/normalization-regions.png)

The table compares the four methods:

| Method | Averages over | Separate statistics for each | Number of means | Values averaged for each mean | Depends on the batch | Typical use |
| --- | --- | --- | --- | --- | --- | --- |
| Batch norm | all samples and all positions | channel | $C$ | $N \cdot H \cdot W$ | yes; running averages at test time | CNNs with reasonably large batches |
| Layer norm | all channels and all positions | sample | $N$ | $C \cdot H \cdot W$ | no | transformers, recurrent networks |
| Instance norm | all positions | sample and channel | $N \cdot C$ | $H \cdot W$ | no | style transfer, image generation |
| Group norm | a group of channels and all positions | sample and group | $N \cdot G$ | $(C / G) \cdot H \cdot W$ | no | CNNs with small batches |

### 3. Regularization

**Dropout.** During training, dropout sets each activation to zero with probability $p$, independently for every sample and every step, and multiplies the surviving activations by $1 / (1 - p)$. At test time it does nothing. To see where the factor comes from, write dropout as a random mask $m_i$ that is 1 with probability $1 - p$ and 0 otherwise, so $\mathbb{E}[m_i] = 1 - p$. Without scaling, a neuron in the next layer would receive $z = \sum_i w_i m_i a_i$, whose average over the masks is:

$$
\mathbb{E}[z] = \sum_i w_i a_i \mathbb{E}[m_i] = (1 - p) \sum_i w_i a_i
$$

which is $1 - p$ times its input at test time, when every activation is present. Dividing each surviving activation by $1 - p$ cancels this factor, so every activation keeps its expected value, $(1 - p) \cdot a / (1 - p) = a$, and the next layer sees inputs of the same average size in training and at test time. This version is called inverted dropout, and it is what PyTorch's `nn.Dropout` implements.

- **Dropout prevents neurons from relying on each other and acts like an ensemble.**

    A neuron cannot depend on any particular other neuron being present, so it must learn features that are useful on their own, which reduces co-adaptation. Each training step uses a different random sub-network, all sharing the same weights. With $n$ units that dropout can drop, each kept or dropped, there are $2^n$ possible sub-networks, and the full network at test time behaves approximately like their average. Typical rates are 0.5 in large fully connected layers and 0.1 in transformers. Convolutional layers rarely use dropout, because batch norm and data augmentation already regularize them.

**Example:** an MLP with two hidden layers of 1024 units is trained on only 200 digit images, so it can memorize them. Without dropout, the training loss falls toward zero, while the test loss reaches its lowest value, 0.172, after 28 epochs and then rises steadily to 0.230 by epoch 400: the network keeps improving on the training data while getting worse on new data, which is overfitting. With dropout of 0.5, memorizing is harder, so the training loss falls more slowly. The best test loss is lower, 0.160 instead of 0.172, it is reached later, at epoch 92 instead of 28, and it barely rises afterwards, ending at 0.176 instead of 0.230. The test accuracy ends at 95.6% instead of 94.7%. The loss shows the overfitting more clearly than the accuracy, because an overfitted network becomes overconfident in its mistakes. Without dropout, the model is good only if training stops near epoch 28; with dropout, the result hardly depends on when training stops.

![Training and test loss, and test accuracy, of a wide MLP on 200 images with and without dropout](../assets/dropout-overfitting.png)

- **Data augmentation creates new training samples by transforming the existing ones.**

    For images, the usual transformations are random crops and shifts, horizontal flips, small rotations, and changes of brightness, contrast and color. Each one must keep the label valid: a flipped cat is still a cat, but a flipped image of a robot turning left shows it turning right. Augmentation is often the most effective regularizer for vision, because it teaches the network which changes should not matter.

- **Early stopping keeps the weights from the epoch with the lowest validation loss.**

    In the dropout figure, the network without dropout is best at epoch 28 and gets worse afterwards. Early stopping tracks the validation loss during training and keeps the best checkpoint, usually stopping once the loss has not improved for a set number of epochs. It is simple and works with any other regularizer.

- **Label smoothing stops the network from becoming overconfident.**

    Instead of the one-hot target, the loss uses $(1 - \epsilon)$ on the true class plus $\epsilon / K$ spread over all $K$ classes. With $K = 10$ and $\epsilon = 0.1$, the target is 0.91 for the true class and 0.01 for each other class. A one-hot target can only be matched by pushing the true logit toward infinity; the smoothed target is reached with finite logits, which tends to improve calibration (see the [evaluation](../../01-classical-ml/notes/evaluation.md) note) and generalization.

<details markdown="1">
<summary>Why label smoothing hurts knowledge distillation</summary>

**A one-hot loss sees only the true class, so it leaves the wrong classes free to keep their ranking.**

With $t_y = 1$ and $t_k = 0$ for every other class, the cross-entropy $-\sum_k t_k \log p_k$ keeps only the true-class term:

$$L = -\log p_y = -z_y + \log \sum_j e^{z_j}$$

The wrong-class logits enter only through the sum $\sum_{j \ne y} e^{z_j}$, so every split of that sum among the wrong classes gives the same loss. The ranking among them is left to the features: a dog image shares fur, ears and legs with a cat, so the cat logit stays above the truck logit. The gradient for a wrong class $j$ is $p_j$, which fades as $p_j$ gets small, so training never forces the wrong classes to equal values.

**A smoothed loss gives each wrong class its own target, and it prefers them equal.**

The gradient for a wrong class becomes $p_j - \epsilon / K$: a class above $\epsilon / K$ is pushed down, and a class below it is pushed up. Equivalently, the loss contains the term $-\frac{\epsilon}{K} \sum_{j \ne y} \log p_j$, which for a fixed total of the wrong-class probabilities is smallest when they are all equal.

**Example:** with $K = 10$ and $\epsilon = 0.1$, each wrong class has the smoothed target 0.01. For a dog image with $p_{\text{dog}} = 0.9$, compare two ways of splitting 0.0801 between cat and truck:

| Split | One-hot loss | Smoothed loss, cat and truck terms |
| --- | --- | --- |
| Unequal: cat 0.08, truck 0.0001 | $-\log 0.9 \approx 0.105$ | $-0.01 (\log 0.08 + \log 0.0001) \approx 0.117$ |
| Equal: 0.04005 each | $-\log 0.9 \approx 0.105$ | $-0.01 \cdot 2 \log 0.04005 \approx 0.064$ |

The one-hot loss is the same for both splits, while the smoothed loss is lower for the equal split, so smoothing pushes the model to erase the ranking.

**Why this matters for distillation:** the student, which is trained to minimize the KL divergence to the teacher's outputs (see the [probability](../../00-math/notes/probability.md) note), learns mainly from the teacher's wrong-class probabilities, softened with a temperature $T > 1$. A teacher trained with label smoothing has made them nearly equal, so its students are worse, even when the teacher's own accuracy is higher (Müller et al., 2019).

</details>

### 4. Keeping training stable

**Gradient clipping.** A single unusual batch can produce a huge gradient and throw the weights far away. Clipping by norm rescales the whole gradient when its norm $\lVert \mathbf{g} \rVert$ exceeds a threshold $c$:

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\Big( 1, \frac{c}{\lVert \mathbf{g} \rVert} \Big)
$$

The direction of the gradient is kept, and only its length is capped. **Example:** with $c = 1$ and a gradient of norm 50, every entry is multiplied by $1 / 50 = 0.02$. Clipping is standard for recurrent networks and transformers, with $c = 1$ a common choice, and it is cheap insurance against rare loss spikes.

**Mixed precision.** Training in 16-bit floats halves the memory of the activations and runs much faster on modern GPUs. There are two 16-bit formats, and they differ in the trade-off between range and precision:

| Format | Exponent bits | Mantissa bits | Largest value | Smallest positive value | Needs loss scaling |
| --- | --- | --- | --- | --- | --- |
| fp32 | 8 | 23 | about $3.4 \times 10^{38}$ | about $10^{-45}$ | — |
| fp16 | 5 | 10 | 65,504 | about $6 \times 10^{-8}$ | yes |
| bf16 | 8 | 7 | about $3.4 \times 10^{38}$ | about $10^{-40}$ | no |

fp16 has a small range: gradients below about $6 \times 10^{-8}$ round to zero, and many gradients in deep networks are that small. Loss scaling fixes this by multiplying the loss by a large factor $S$, such as 1024, before the backward pass, so that every gradient is $S$ times larger and stays representable; the gradients are divided by $S$ again before the weight update. **Example:** a gradient of $10^{-8}$ is stored as 0 in fp16, but $1024 \times 10^{-8} \approx 10^{-5}$ survives. Libraries adjust $S$ automatically and skip any step whose scaled gradients overflow. bf16 keeps the full range of fp32 with less precision, so it needs no loss scaling, and it has become the default on hardware that supports it. In both cases, a 32-bit master copy of the weights receives the updates, because small updates to 16-bit weights would round away.

### 5. Debugging a training run

Most training failures are not subtle. A few checks, done in order before a long run, catch the large majority of them:

```mermaid
flowchart TD
    A["Initial loss close to log K?"] -->|yes| B["Can it overfit one small batch?"]
    A -->|no| A1["Check the output layer, the loss and the initialization"]
    B -->|yes| C["Training loss falls steadily on the full data?"]
    B -->|no| B1["Bug in the model, the loss or the labels"]
    C -->|yes| D["Validation loss close to training loss?"]
    C -->|no| C1["Tune the learning rate; check normalization and initialization"]
    D -->|yes| E["Train longer or use a larger model"]
    D -->|no| D1["Overfitting: regularize, augment or get more data"]
```

- **The initial loss should be close to $\log K$.**

    Before any training, the predictions should be close to uniform, so the cross-entropy should be about $\log K$: $\log 10 = 2.30$ for 10 classes. The code's digits MLP starts at 2.31. A much larger value means the network starts out confidently wrong, usually because the logits are too large, and a much smaller one can mean that the labels leak into the inputs.

- **Overfit a single small batch first.**

    A correct network can memorize a handful of samples. The code's MLP drives the loss on 32 images below 0.001 within 200 steps. If the loss on one small batch will not go to nearly zero, there is a bug: the labels do not match the inputs, the loss receives probabilities instead of logits, a layer is frozen, or the gradients do not reach the weights. This test takes seconds and rules out most mistakes in the code.

- **The shape of the loss curve shows whether the learning rate is right.**

    A learning rate that is too low makes the loss fall very slowly in a straight line. A good one makes it fall quickly at first and then flatten. One that is too high makes the loss jump, stay near $\log K$ or become NaN. The figure shows all three for the digits MLP with plain SGD: with 0.002 the loss falls only from 2.31 to 2.18 in 40 epochs, with 0.1 it reaches 0.12 and 96% test accuracy, and with 3.0 it spikes and stays around 2.4 with chance accuracy.

![Training loss of the same MLP with learning rates 0.002, 0.1 and 3.0](../assets/learning-rate-curves.png)

- **Switch dropout and batch norm to evaluation mode for validation and testing.**

    Forgetting `model.eval()` leaves dropout active and makes batch norm use the statistics of the test batch, which gives noisy, too-low test scores. Forgetting `model.train()` afterwards stops batch norm from updating its statistics and turns dropout off during training. Validation should also run under `torch.no_grad()`, which saves memory.

- **Watch the gradient norms, the activations and the data.**

    Logging the gradient norm of each layer shows vanishing or exploding gradients early, and NaN values point to an overflow or a division by zero. The fraction of dead ReLUs (see the [MLP](mlp-backprop.md) note) and the spread of the activations show whether the signal survives the layers. Looking at a few training samples after preprocessing, with their labels, catches broken augmentation, wrong normalization and shuffled labels, which no amount of tuning can fix.

**In practice:** in robot learning, vision encoders pretrained with batch norm are often kept in evaluation mode, or their batch norm layers frozen, when a policy is fine-tuned with small batches, because small batches would corrupt the running averages; diffusion policies commonly use group norm instead. Transformer policies use layer norm, random crops and shifts of camera images are a standard augmentation for visuomotor policies, and large vision-language-action models are trained in bf16 with gradient clipping.

## Code

[`training.py`](../code/training.py) implements batch normalization, layer normalization, inverted dropout, gradient clipping by norm and label smoothing by hand, checks them against PyTorch, and runs the experiments behind the four figures on the digits. It contains its own tests.

Batch normalization in training mode normalizes with the batch statistics and updates the running averages; in evaluation mode it uses the running averages:

```python
if training:
    mean, var = x.mean(0), x.var(0, unbiased=False)
    running_mean.mul_(0.9).add_(0.1 * mean)
    running_var.mul_(0.9).add_(0.1 * x.var(0, unbiased=True))
else:
    mean, var = running_mean, running_var
y = gamma * (x - mean) / torch.sqrt(var + eps) + beta
```

The tests check that the hand-written batch norm matches `nn.BatchNorm1d` in training and evaluation mode, including the running averages, that layer norm matches `nn.LayerNorm`, that dropout keeps the mean and is off in evaluation, that He initialization keeps the activation spread steady while smaller and larger variances shrink or grow it, that the initial loss is within 0.1 of $\log 10$, that the network overfits one batch, that clipping and label smoothing match PyTorch, and that a gradient of $10^{-8}$ underflows in fp16 but survives with loss scaling and in bf16.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. Don't end a paragraph or table cell with text in curly braces outside math, because the site reads it as HTML attributes and hides it. -->

<details markdown="1">
<summary>How does batch normalization work, and why does it help?</summary>

**It standardizes each feature with the mean and variance of the current mini-batch, then applies a learnable scale and shift, which keeps every layer's inputs at a controlled scale.**

- The steps are $\hat{x} = (x - \mu) / \sqrt{\sigma^2 + \epsilon}$, then $y = \gamma \hat{x} + \beta$.
- It allows larger learning rates, makes training much less sensitive to initialization, and adds a mild regularizing noise from the batch statistics.
- The original explanation was reduced internal covariate shift; later work points instead to a smoother loss surface.

</details>

<details markdown="1">
<summary>What does batch normalization do differently at test time, and what bugs does this cause?</summary>

**At test time it uses running averages of the mean and variance collected during training, instead of the statistics of the test batch.**

- This makes each prediction independent of the other samples in its batch, and works for a single sample.
- Forgetting `model.eval()` uses the test batch's statistics, which gives noisy, wrong predictions.
- Fine-tuning with very small batches corrupts the running averages, so batch norm layers are often frozen, or replaced by group norm.

</details>

<details markdown="1">
<summary>How do batch normalization and layer normalization differ?</summary>

**Batch norm normalizes each feature across the samples of a batch; layer norm normalizes all features within each sample.**

- Layer norm does not depend on the batch, so it behaves the same in training and testing and works with any batch size or sequence length.
- Batch norm suits CNNs with reasonably large batches; layer norm is standard in transformers and recurrent networks.
- Group norm, which normalizes groups of channels within each sample, is the usual choice for CNNs with small batches.

</details>

<details markdown="1">
<summary>Why does dropout scale the kept activations by 1 / (1 - p)?</summary>

**So that the expected value of every activation is the same in training and at test time, when dropout is off.**

- Each value is kept with probability $1 - p$ and multiplied by $1 / (1 - p)$, so its expected value is $(1 - p) \cdot a / (1 - p) = a$.
- Without the scaling, the next layer would see inputs that are smaller by a factor of $1 - p$ during training, and the test-time outputs would have to be rescaled instead.
- Dropout reduces co-adaptation and acts like an average over many sub-networks that share weights.

</details>

<details markdown="1">
<summary>Derive He initialization. When would you use Xavier instead?</summary>

**For ReLU, each layer multiplies the activation variance by $\frac{1}{2} n _{\text{in}} \text{Var}(w)$, because ReLU zeroes half the inputs, so $\text{Var}(w) = 2 / n _{\text{in}}$ keeps the variance constant.**

- From $\text{Var}(z) = n _{\text{in}} \text{Var}(w) \mathbb{E}[a^2]$ and $\mathbb{E}[a^2] = \frac{1}{2} \text{Var}(z _{\text{prev}})$ for ReLU.
- Xavier, $2 / (n _{\text{in}} + n _{\text{out}})$, is derived for tanh-like activations that keep the whole signal, averaging the forward and backward conditions.
- With the wrong variance, the activation spread shrinks or grows exponentially with depth; in the note's 20-layer example, $1 / n$ shrinks it 700-fold.

</details>

<details markdown="1">
<summary>What should the loss be at initialization, and why check it?</summary>

**About $\log K$ for $K$ classes, because an untrained network should predict nearly uniform probabilities.**

- For 10 classes, $\log 10 = 2.30$; the note's digits MLP starts at 2.31.
- A much higher loss means confident random predictions, usually logits that are too large, and wastes the first part of training.
- A much lower loss before training suggests that the labels leak into the inputs.

</details>

<details markdown="1">
<summary>Why should you first try to overfit a single batch?</summary>

**A correct model can memorize a few samples, so failing to drive the loss on one small batch to nearly zero reveals a bug rather than a tuning problem.**

- Typical bugs: labels misaligned with inputs, probabilities instead of logits passed to the loss, frozen layers, or gradients not reaching the weights.
- The check takes seconds, while a full training run can hide such bugs behind a loss that decreases slowly.

</details>

<details markdown="1">
<summary>What is gradient clipping, and when is it used?</summary>

**It rescales the gradient when its norm exceeds a threshold $c$, keeping its direction but capping its length: $\mathbf{g} \leftarrow \mathbf{g} \cdot \min(1, c / \lVert \mathbf{g} \rVert)$.**

- It prevents a single unusual batch from producing a huge update that throws the weights far away.
- It is standard in recurrent networks, where gradients can explode through time, and in transformers, often with $c = 1$.
- Clipping by norm is preferred to clipping each entry by value, which changes the gradient's direction.

</details>

<details markdown="1">
<summary>Why does fp16 training need loss scaling, and why does bf16 not?</summary>

**fp16 has only 5 exponent bits, so gradients below about $6 \times 10^{-8}$ round to zero; bf16 has fp32's 8 exponent bits and the same range.**

- Loss scaling multiplies the loss by a factor $S$ before the backward pass and divides the gradients by $S$ before the update, so small gradients stay representable.
- The scale is adjusted automatically, and steps whose scaled gradients overflow are skipped.
- bf16 trades precision, 7 mantissa bits against fp16's 10, for range, so it needs no scaling. Both keep a 32-bit master copy of the weights.

</details>

<details markdown="1">
<summary>What is label smoothing, and what does it change?</summary>

**It replaces the one-hot target with $(1 - \epsilon)$ on the true class plus $\epsilon / K$ on every class, so the network is never asked to be fully certain.**

- With a one-hot target, the loss keeps pushing the true logit toward infinity; with smoothing, finite logits reach the target.
- It tends to improve calibration and generalization; $\epsilon = 0.1$ is common.
- It slightly hurts tasks that need the exact predicted probabilities, such as knowledge distillation from the smoothed model: every wrong class gets the same target, so the model stops ranking them by similarity (a dog image no longer scores "cat" above "truck"), and the student loses the information it learns most from.

</details>

## References

- [Ioffe and Szegedy, *Batch Normalization*](https://arxiv.org/abs/1502.03167) (2015): batch normalization and its training and inference modes.
- [Santurkar et al., *How Does Batch Normalization Help Optimization?*](https://arxiv.org/abs/1805.11604) (2018): the smoother-loss-surface explanation.
- [Ba, Kiros and Hinton, *Layer Normalization*](https://arxiv.org/abs/1607.06450) (2016) and [Wu and He, *Group Normalization*](https://arxiv.org/abs/1803.08494) (2018).
- [Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*](https://jmlr.org/papers/v15/srivastava14a.html) (2014).
- [He et al., *Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852) (2015) and [Glorot and Bengio, *Understanding the difficulty of training deep feedforward neural networks*](https://proceedings.mlr.press/v9/glorot10a.html) (2010): He and Xavier initialization.
- [Micikevicius et al., *Mixed Precision Training*](https://arxiv.org/abs/1710.03740) (2017): fp16 training with loss scaling.
- [Szegedy et al., *Rethinking the Inception Architecture for Computer Vision*](https://arxiv.org/abs/1512.00567) (2016): label smoothing.
- [Müller, Kornblith and Hinton, *When Does Label Smoothing Help?*](https://arxiv.org/abs/1906.02629) (2019): why smoothed teachers distill worse.
- [Karpathy, *A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/) (2019): a practical debugging checklist.
