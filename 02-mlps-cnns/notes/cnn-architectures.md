# CNN architectures

**Phase:** 2 · **Code:** [`architectures.py`](../code/architectures.py) · **Related:** [convolutions](convolutions.md), [training mechanics](training-mechanics.md), [MLPs and backpropagation](mlp-backprop.md)

> [!NOTE]
> The history of CNN architectures is a sequence of a few ideas: go deeper with small kernels (VGG), make deep networks trainable with residual connections (ResNet), and make them cheaper with bottlenecks, depthwise convolutions and balanced scaling (MobileNet, EfficientNet). This note covers these ideas, the standard layout that almost every CNN follows, and when to choose a CNN or a vision transformer as a robot's vision encoder. Residual connections are the most important part: they appear in every deep network today, including transformers.

## Introduction

- **What an architecture specifies:** how the layers of a network are arranged, such as the kernel sizes, the number of channels, where the resolution is reduced and how blocks are connected.
- **Why it matters:** with the same training method, the architecture decides how deep a network can be trained, how much compute and memory it needs, and how well it transfers to new tasks.
- **Where it is used:** a pretrained CNN is the standard backbone, or vision encoder, for detection, segmentation and robot policies; the task-specific head is added on top.

## Core

### 1. From LeNet to VGG

The first successful CNNs established the basic recipe: convolutions with nonlinearities, pooling to reduce the resolution, and fully connected layers at the end.

| Network | Year | Weight layers | Parameters | ImageNet top-5 error | Key idea |
| --- | --- | --- | --- | --- | --- |
| LeNet-5 | 1998 | 5 | 60 thousand | (digits only) | Convolution, pooling and backpropagation |
| AlexNet | 2012 | 8 | 60 million | 15.3% | ReLU, dropout, data augmentation, GPUs |
| VGG-16 | 2014 | 16 | 138 million | 7.3% | Only stacked 3 × 3 convolutions |
| GoogLeNet | 2014 | 22 | about 7 million | 6.7% | Inception modules, no large fully connected layers |
| ResNet-152 | 2015 | 152 | 60 million | 3.6% | Residual connections |

The errors are those of the ImageNet challenge entries, which often averaged the predictions of several models, so a single network's error is higher: for example, 15.3% for AlexNet's entry of 7 networks against about 18% for one.

- **AlexNet showed that a deep CNN trained on a GPU beats hand-designed features by a wide margin.**

    Its top-5 error was 15.3%, against 26.2% for the next entry. Most of its ingredients are still standard: ReLU instead of sigmoid or tanh for faster training, dropout and data augmentation against overfitting, and training on GPUs.

- **VGG showed that depth with small kernels works better than large kernels.**

    It uses only $3 \times 3$ convolutions, which see the same region as larger kernels with fewer weights and more nonlinearities (see the [convolutions](convolutions.md) note). Most of its 138 million parameters are in the fully connected layers at the end: the first of them alone has $7 \cdot 7 \cdot 512 \cdot 4096 \approx 103$ million weights. Later networks replace these layers with global average pooling.

### 2. Residual connections

**The degradation problem.** Making a network deeper should not make it worse: the extra layers could simply learn the identity and copy their input. In practice, a deep plain network trains worse than a shallower one, with a higher training error, not just a higher test error. So this is not overfitting but an optimization problem: the optimizer fails to find a good solution for the deeper network.

**The fix.** A residual block adds its input to the output of a few layers:

$$
\mathbf{y} = \mathbf{x} + F(\mathbf{x})
$$

The layers learn only the change $F(\mathbf{x})$, the residual, relative to the identity. Copying the input is now the default: it only requires $F(\mathbf{x}) = 0$, which is easy to reach by driving the weights toward zero. The connection that carries $\mathbf{x}$ past the layers is called the shortcut or skip connection.

- **The shortcut gives the gradient a direct path to every layer.**

    Differentiating $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ gives:

    $$
    \frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} \Big( \mathbf{I} + \frac{\partial F}{\partial \mathbf{x}} \Big)
    $$

    The identity term passes the gradient through unchanged, whatever the layers inside $F$ do. Across many blocks, the gradient at any layer contains the gradient at the output directly, plus the terms that go through the blocks, instead of only a long product of layer Jacobians that can shrink or grow exponentially.

- **With batch norm, the plain network's problem is badly scaled gradients rather than vanishing ones.**

    Batch norm keeps the activations well scaled, but in a deep plain network the gradients still change size by orders of magnitude from layer to layer. In the experiment below, they grow about 2,600 times from the last convolution back to the first, so the layers learn at very different rates and no single learning rate suits all of them. With residual connections, the gradient sizes stay within a factor of about 10. In short: without normalization, deep plain networks suffer from vanishing gradients; with batch norm, from gradients that grow layer by layer. In both cases the cause is a long product of per-layer factors that are not exactly 1, and residual connections fix both by adding the identity to every factor.

**Example:** plain and residual CNNs with 10 and 50 layers, all with batch norm and 16 channels, are trained on the 8 × 8 digits for 30 epochs with the same settings. The 10-layer networks reach a training loss of about 0.014 with or without shortcuts, and 99.3% test accuracy. The 50-layer plain network is worse than the 10-layer one: its training loss ends at 0.79 and its test accuracy at 65.8%. The 50-layer residual network reaches a training loss of 0.033 and 98.2% test accuracy.

![Training loss of plain and residual networks with 10 and 50 layers, and the gradient sizes of every layer in the 50-layer networks](../assets/plain-vs-residual.png)

**Basic and bottleneck blocks.** ResNet uses two kinds of block. The basic block, used in ResNet-18 and ResNet-34, has two $3 \times 3$ convolutions. The bottleneck block, used in ResNet-50 and deeper, first reduces the channels with a $1 \times 1$ convolution, applies the $3 \times 3$ convolution on the reduced channels, and expands them again with a second $1 \times 1$ convolution.

![The basic block with two 3 by 3 convolutions and the bottleneck block with 1 by 1, 3 by 3 and 1 by 1 convolutions, each with an identity shortcut](../assets/residual-blocks.png)

- **The bottleneck makes wide blocks affordable.**

    On 256 channels, the bottleneck block has $256 \cdot 64 + 9 \cdot 64 \cdot 64 + 64 \cdot 256 = 69{,}632$ convolution weights, about as many as a basic block on 64 channels (73,728). Two $3 \times 3$ convolutions on 256 channels would need 1,179,648, about 17 times more.

- **When a block changes the shape, the shortcut becomes a 1 × 1 convolution.**

    The addition needs $\mathbf{x}$ and $F(\mathbf{x})$ to have the same shape. When a block halves the resolution or changes the number of channels, the shortcut is a $1 \times 1$ convolution with the same stride, called a projection shortcut. Everywhere else it is the identity, which has no parameters.

- **Initializing the last batch norm scale of each block to zero makes every block start as the identity.**

    Then $F(\mathbf{x}) = 0$ at the start, so a deep network initially behaves like a shallow one and trains stably from the first step. This "zero-init residual" trick is common when training large ResNets. A later variant, the pre-activation ResNet, moves batch norm and ReLU before each convolution so that the shortcut path contains no operation at all.

<details markdown="1">
<summary>Why a zero batch norm scale makes a block the identity</summary>

**The branch outputs zero.** A residual block computes $\mathbf{y} = \text{ReLU}(\mathbf{x} + F(\mathbf{x}))$, and the branch $F$ ends with batch norm, $\gamma \hat{\mathbf{z}} + \beta$, where $\hat{\mathbf{z}}$ is the normalized output of the last convolution. The shift $\beta$ starts at 0, so setting $\gamma = 0$ gives:

$$F(\mathbf{x}) = 0 \cdot \hat{\mathbf{z}} + 0 = \mathbf{0}$$

**The block passes its input through.** The block then computes $\mathbf{y} = \text{ReLU}(\mathbf{x})$. Its input is the output of the previous block's ReLU, so it has no negative values, and $\text{ReLU}(\mathbf{x}) = \mathbf{x}$.

**The network starts shallow and well scaled.** With every block starting as the identity, ResNet-50 initially behaves like its stem followed directly by its head, which is easy to train, and each block then learns its change $F(\mathbf{x})$ gradually. The activations also keep their size through all the blocks, whereas with the usual initialization each block adds a branch output of similar size and the variance grows with the number of blocks.

**The branch still learns.** The gradient with respect to the scale is $\partial L / \partial \gamma = \sum_j g_j \hat{z}_j$, where $g_j$ is the gradient of the loss with respect to the batch norm output at value $j$ and the sum runs over all samples and positions of the channel. It is generally not zero, so $\gamma$ moves away from 0 after the first update. The branch's convolution weights receive no gradient at the very first step, because their effect is multiplied by $\gamma = 0$, but they start learning as soon as $\gamma$ is nonzero.

**Where it is used:** Goyal et al. (2017) used it to train ResNet-50 stably with very large batches, and torchvision offers it as `zero_init_residual`. ReZero and SkipInit instead multiply each branch by a learnable scalar that starts at 0, without batch norm, and transformers often zero-initialize or downscale the last layer of each residual branch for the same reason.

</details>

### 3. The standard layout

Almost every CNN since ResNet has the same overall layout:

- **Stem:** one or a few layers that quickly reduce the resolution, such as a $7 \times 7$ convolution with stride 2 followed by max pooling with stride 2, which together reduce $224 \times 224$ to $56 \times 56$.
- **Stages:** groups of blocks at a fixed resolution. Each new stage halves the height and width, usually with a stride-2 convolution in its first block, and doubles the channels, so the cost of each block stays roughly constant.
- **Head:** global average pooling, which turns the final feature maps into one vector, followed by a linear classifier.

![ResNet-50: input, stem, four stages and head, with the tensor shape after each part](../assets/resnet-layout.png)

**Example:** ResNet-50 has a stem, four stages with 3, 4, 6 and 3 bottleneck blocks, and a linear layer: $1 + 3 \cdot 16 + 1 = 50$ weight layers. The shape goes from $3 \times 224 \times 224$ to $2048 \times 7 \times 7$, an overall stride of 32. It has 25.6 million parameters and needs about 4 billion multiply-adds per image. ResNet-18 has the same layout with 2 basic blocks per stage and 11.7 million parameters.

The outputs of the stages are what later networks use as features: a detector or segmentation network takes the maps at strides 8, 16 and 32 and builds its own head on them, as the next notes show.

### 4. Other ideas worth knowing

- **Inception (GoogLeNet) runs several kernel sizes in parallel.**

    An Inception module applies $1 \times 1$, $3 \times 3$ and $5 \times 5$ convolutions and a max pooling to the same input and concatenates their outputs along the channels, so the network can use the scale that fits. $1 \times 1$ convolutions before the larger kernels reduce the channels and keep the cost down.

![GoogLeNet's Inception module 3a: four parallel branches on 192 input channels, concatenated to 256 channels](../assets/inception.png)

- **DenseNet connects each layer to all earlier layers in its block.**

    Instead of adding, each layer receives the concatenation of all previous feature maps in the block and adds a few new channels of its own, the growth rate. This reuses features and needs few parameters, but the growing concatenations use a lot of memory.

![A dense block with growth rate 32: every layer receives the outputs of all earlier layers](../assets/dense-block.png)

- **Squeeze-and-excitation reweights the channels.**

    The block averages each channel over the image (squeeze), passes the resulting vector through a small two-layer network ending in a sigmoid (excitation), and multiplies each channel by its output weight between 0 and 1. It lets the network emphasize the channels that matter for the current image, a simple form of attention, for a small extra cost.

![Squeeze-and-excitation on 256 channels: global pooling, two linear layers and a sigmoid give one weight per channel](../assets/squeeze-excitation.png)

- **ResNeXt splits a block into many parallel paths with grouped convolutions.**

    The $3 \times 3$ convolution of the bottleneck becomes a grouped convolution, for example with 32 groups. The paper calls the number of groups the cardinality. With the same extra compute, increasing the cardinality improved accuracy more than adding depth (more blocks) or width (more channels per layer).

![A ResNeXt-50 block: the 3 by 3 convolution split into 32 groups of 4 channels, with an identity shortcut](../assets/resnext-block.png)

### 5. Efficient networks

**MobileNet.** The first MobileNet builds a network almost entirely from depthwise separable convolutions, which need about 8 to 9 times less computation than standard $3 \times 3$ convolutions (see the [convolutions](convolutions.md) note). MobileNetV2 adds residual connections in an inverted form.

![The ResNet bottleneck, wide-narrow-wide, next to the MobileNetV2 inverted residual block, narrow-wide-narrow](../assets/inverted-residual.png)

- **The inverted residual block expands, filters and projects back.**

    A $1 \times 1$ convolution expands the channels, usually by a factor of 6, a depthwise $3 \times 3$ convolution filters each channel, and a $1 \times 1$ convolution projects back to few channels. The shortcut connects the narrow ends, the reverse of ResNet's bottleneck, which connects the wide ends. The depthwise convolution is cheap even on many channels, and the tensors that must be stored between blocks are small. For 24 channels and a factor of 6, the block has $24 \cdot 144 + 9 \cdot 144 + 144 \cdot 24 = 8{,}208$ convolution weights.

- **The last projection has no ReLU: it is a linear bottleneck.**

    A ReLU sets all negative values to zero. In a narrow layer with few channels, this destroys information that cannot be recovered, so MobileNetV2 leaves the projection to the narrow end linear. The wide layers keep their nonlinearity, where there are enough channels for the information to survive.

**EfficientNet.** A network can be scaled up in depth (more layers), width (more channels) or input resolution. Scaling only one of them saturates quickly: a deeper network gains little if the image is small, and a larger image needs more layers for a large enough receptive field and more channels for the extra detail. EfficientNet scales all three together with one coefficient $\phi$:

$$
d = \alpha^\phi, \qquad w = \beta^\phi, \qquad r = \gamma^\phi, \qquad \text{with } \alpha \beta^2 \gamma^2 \approx 2
$$

A convolution layer costs $H \cdot W \cdot C_{\text{out}} \cdot k^2 C_{\text{in}}$ multiply-adds, so each dimension affects the cost differently:

| Scale by a factor | What changes | Effect on the cost |
| --- | --- | --- |
| Depth $d$ | number of layers | $\times d$: every added layer costs the same again |
| Width $w$ | channels in every layer | $\times w^2$: both $C_{\text{in}}$ and $C_{\text{out}}$ grow |
| Resolution $r$ | height and width of the image | $\times r^2$: both $H$ and $W$ grow |

The cost therefore grows like $d \cdot w^2 \cdot r^2 = (\alpha \beta^2 \gamma^2)^\phi \approx 2^\phi$, so it about doubles for each step of $\phi$. A small grid search on the base network, EfficientNet-B0, gave $\alpha = 1.2$, $\beta = 1.1$ and $\gamma = 1.15$; larger values of $\phi$ give EfficientNet-B1 to B7. The base network itself is built from inverted residual blocks with squeeze-and-excitation and was found by an automated architecture search.

### 6. Modern CNNs and the choice of encoder

**ConvNeXt (2022).** When vision transformers began to beat CNNs, ConvNeXt asked how much of the gap came from the architecture itself. Starting from ResNet-50, it adopted the training recipe of transformers and then, step by step, their design choices: a stem that splits the image into $4 \times 4$ patches, more blocks in the third stage, $7 \times 7$ depthwise convolutions, inverted bottlenecks, layer norm instead of batch norm, GELU instead of ReLU, and fewer normalization and activation layers. The result, still a pure CNN, matched the Swin Transformer at the same cost. Much of the transformers' advantage came from better training and design details rather than from attention itself.

- **A CNN or a vision transformer as a robot's vision encoder depends on the data and the hardware.**

    CNNs build in locality and translation equivariance, so they learn well from small datasets, handle high resolutions efficiently and run well on embedded hardware. Vision transformers have weaker built-in assumptions, scale better with very large datasets and pretraining, and relate distant parts of the image from the first layer. Policies trained from a few hundred demonstrations often use a ResNet-18; large vision-language-action models use transformer encoders pretrained on internet-scale data.

**In practice:** ACT and Diffusion Policy encode each camera image with a ResNet-18. Diffusion Policy replaces its batch norm with group norm, which trains more stably together with the moving average of the weights that diffusion training keeps, and its global average pooling with a spatial softmax, which keeps where features are in the image. RT-1 uses an ImageNet-pretrained EfficientNet-B3, and OpenVLA uses pretrained vision transformers, DINOv2 and SigLIP.

## Code

[`architectures.py`](../code/architectures.py) implements the basic and bottleneck residual blocks, ResNet-18 and ResNet-50, and MobileNetV2's inverted residual block in PyTorch, runs the plain-versus-residual experiment on the digits, and draws this note's figures. It contains its own tests.

A residual block is a few lines (shown slightly simplified); the shortcut is the identity unless the shape changes:

```python
class BasicBlock(nn.Module):
    def __init__(self, c_in, c_mid, stride=1):
        super().__init__()
        self.f = nn.Sequential(conv_bn(c_in, c_mid, 3, stride), nn.ReLU(), conv_bn(c_mid, c_mid, 3))
        self.shortcut = shortcut(c_in, c_mid, stride)  # identity, or a 1 x 1 projection

    def forward(self, x):
        return F.relu(self.f(x) + self.shortcut(x))
```

The tests check that the hand-written ResNet-18 and ResNet-50 have exactly the parameter counts of the published models, 11,689,512 and 25,557,032, that ResNet-50's stages produce the shapes in the layout figure, the weight counts of the bottleneck and inverted residual blocks, that the shortcut is the identity or a projection as needed, that a block whose branch outputs zero is the identity, that the shortcuts keep the gradient sizes within a small range, and that a deep plain network trains much worse than the same network with shortcuts.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. Don't end a paragraph or table cell with text in curly braces outside math, because the site reads it as HTML attributes and hides it. -->

<details markdown="1">
<summary>What problem do residual connections solve?</summary>

**They solve the degradation problem: without them, deeper networks train worse than shallower ones.**

- A deep plain network has a higher training error than a shallower one, so the problem is optimization, not overfitting.
- A residual block computes $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$, so the layers only learn a change to the identity, and copying the input just needs $F = 0$.
- This made networks with 100 or more layers trainable, and residual connections are now in every deep architecture, including transformers.

</details>

<details markdown="1">
<summary>Why do residual connections help the gradient flow?</summary>

**The shortcut adds an identity term to each block's Jacobian, so the gradient reaches every layer directly.**

- From $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$: $\partial L / \partial \mathbf{x} = \partial L / \partial \mathbf{y} \cdot (\mathbf{I} + \partial F / \partial \mathbf{x})$.
- Without shortcuts, the gradient is a product of many layer Jacobians, which can shrink or grow exponentially with depth.
- With batch norm, plain networks have badly scaled rather than vanishing gradients; in this note's 50-layer example they vary by a factor of about 2,600 across layers, against about 10 with shortcuts.

</details>

<details markdown="1">
<summary>What is a bottleneck block, and why is it used?</summary>

**A 1x1 convolution reduces the channels, a 3x3 convolution works on the reduced channels, and a second 1x1 convolution expands them again.**

- For a block whose input and output have 256 channels, the bottleneck (a 1x1 convolution to 64 channels, a 3x3 convolution on 64, and a 1x1 convolution back to 256) has $256 \cdot 64 + 9 \cdot 64 \cdot 64 + 64 \cdot 256 = 69{,}632$ weights. A basic block with two 3x3 convolutions on all 256 channels would have $2 \cdot 9 \cdot 256 \cdot 256 = 1{,}179{,}648$, about 17 times more.
- It lets ResNet-50 and deeper networks use wide features at about the cost of a basic block on a quarter of the channels.
- The shortcut adds the block's 256-channel input to its 256-channel output, the wide ends; MobileNetV2's inverted residual does the opposite and connects the narrow ends.

</details>

<details markdown="1">
<summary>What happens at the shortcut when a block changes the shape?</summary>

**The shortcut becomes a 1x1 convolution with the block's stride, a projection shortcut, so that the two tensors can be added.**

- It is used in the first block of each stage, where the resolution halves or the number of channels changes; in ResNet-50 this includes stage 1, which keeps $56 \times 56$ but goes from 64 to 256 channels.
- Everywhere else the shortcut is the identity, which keeps the direct gradient path free of any operation.
- The ResNet paper compared two alternatives: padding the extra channels with zeros, which works slightly worse (25.03% against 24.52% top-1 error for ResNet-34), and projecting every shortcut, which is marginally better (24.19%) but adds parameters to every block and removes the identity path.

</details>

<details markdown="1">
<summary>Describe the overall layout of a ResNet.</summary>

**A stem reduces the resolution by 4, four stages each halve the resolution and double the channels, and global average pooling and a linear layer form the head.**

- ResNet-50: $3 \times 224 \times 224$ becomes $64 \times 56 \times 56$ after the stem and $2048 \times 7 \times 7$ after the last stage, an overall stride of 32.
- Doubling the channels when halving the resolution keeps the cost of each block roughly constant: the positions shrink by 4 and $C_{\text{in}} C_{\text{out}}$ grows by 4.
- Detection and segmentation networks take the feature maps of the later stages as their input.

</details>

<details markdown="1">
<summary>What is an inverted residual block, and why is its last layer linear?</summary>

**It expands the channels with a 1x1 convolution, filters them with a depthwise 3x3 convolution, and projects back with a 1x1 convolution; the shortcut connects the narrow ends.**

- It is the reverse of ResNet's bottleneck: narrow-wide-narrow instead of wide-narrow-wide.
- Depthwise convolutions are cheap on many channels, and only the narrow tensors are stored between blocks, which saves memory.
- The projection has no ReLU because zeroing negative values in a layer with few channels destroys information.

</details>

<details markdown="1">
<summary>How does EfficientNet scale a network?</summary>

**It scales depth, width and input resolution together, by fixed factors raised to one coefficient.**

- Depth $\alpha^\phi$, width $\beta^\phi$ and resolution $\gamma^\phi$, with $\alpha \beta^2 \gamma^2 \approx 2$ so that the cost doubles per step of $\phi$.
- Scaling only one dimension saturates, because a larger image needs both more depth and more width to use the extra detail.
- The factors 1.2, 1.1 and 1.15 were found by a grid search on the base network, EfficientNet-B0.

</details>

<details markdown="1">
<summary>Would you use a CNN or a vision transformer as a robot's vision encoder?</summary>

**A CNN for small datasets, high resolution or embedded hardware; a pretrained vision transformer when large-scale pretraining matters.**

- CNNs build in locality and translation equivariance, which helps when there are only hundreds of demonstrations; ACT and Diffusion Policy use a ResNet-18.
- Vision transformers scale better with data and relate distant image regions from the first layer; vision-language-action models such as OpenVLA use pretrained transformer encoders.
- ConvNeXt shows that a modern CNN can match a transformer of the same cost, so the training data and pretraining often matter more than the architecture.

</details>

## References

- [Krizhevsky, Sutskever and Hinton, *ImageNet Classification with Deep Convolutional Neural Networks*](https://doi.org/10.1145/3065386) (2012): AlexNet.
- [Simonyan and Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*](https://arxiv.org/abs/1409.1556) (2014): VGG.
- [Szegedy et al., *Going Deeper with Convolutions*](https://arxiv.org/abs/1409.4842) (2014): GoogLeNet and Inception.
- [He et al., *Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385) (2015): ResNet.
- [He et al., *Identity Mappings in Deep Residual Networks*](https://arxiv.org/abs/1603.05027) (2016): pre-activation ResNet and the analysis of gradient flow.
- [Huang et al., *Densely Connected Convolutional Networks*](https://arxiv.org/abs/1608.06993) (2016): DenseNet.
- [Xie et al., *Aggregated Residual Transformations for Deep Neural Networks*](https://arxiv.org/abs/1611.05431) (2016): ResNeXt.
- [Goyal et al., *Accurate, Large Minibatch SGD*](https://arxiv.org/abs/1706.02677) (2017): includes zero-initializing the last batch norm scale of each block.
- [Hu et al., *Squeeze-and-Excitation Networks*](https://arxiv.org/abs/1709.01507) (2017).
- [Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*](https://arxiv.org/abs/1801.04381) (2018).
- [Tan and Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*](https://arxiv.org/abs/1905.11946) (2019).
- [Liu et al., *A ConvNet for the 2020s*](https://arxiv.org/abs/2201.03545) (2022): ConvNeXt.
