# Convolutions

**Phase:** 2 · **Code:** [`conv.py`](../code/conv.py) · **Related:** [MLPs and backpropagation](mlp-backprop.md), [training mechanics](training-mechanics.md), [linear algebra](../../00-math/notes/linear-algebra.md)

> [!NOTE]
> A convolution layer slides a small set of learned weights, the kernel, over its input and computes the same weighted sum at every position. Compared with a fully connected layer, it needs far fewer weights and recognizes a pattern wherever it appears, which is why convolutional networks (CNNs) became the standard for images and remain the visual backbone of many robot policies. This note covers the operation itself, the formulas for output sizes, parameters and receptive fields that interviews ask for, the common variants, and backpropagation through a convolution.

## Introduction

- **What a convolution does:** it computes a weighted sum over a small window of the input, such as 3 by 3 pixels, and repeats it at every position with the same weights. Each kernel detects one pattern, such as an edge, and produces one output map.
- **Why it suits images:** nearby pixels are strongly related, and a pattern means the same thing wherever it appears. Local windows and shared weights build both facts into the layer.
- **How CNNs are built:** convolutions alternate with nonlinearities, and pooling or strided convolutions shrink the maps step by step. Early layers detect edges and textures; later layers, which see larger regions, detect parts and objects.

## Core

### 1. Why convolutions

A fully connected layer on images has two problems. It needs one weight per input pixel for every neuron: a $224 \times 224$ color image has 150,528 values, so a single layer of 1000 neurons needs about 150 million weights. And it treats every position separately, so a pattern learned in one corner must be learned again for every other position.

A convolution fixes both with two ideas:

- **Local connections:** each output depends only on a small window of the input, because nearby pixels carry most of the useful relations.
- **Weight sharing:** the same kernel is used at every position, so a pattern learned once is detected everywhere, and the number of weights does not depend on the image size.

Both are assumptions about the data, an inductive bias. They hold for images, audio and other signals on a grid, which is why convolutions work so well there, and they reduce the amount of data needed to learn.

- **A convolution is equivariant to shifts: shifting the input shifts the output by the same amount.**

    Because the same kernel is applied at every position, a pattern that moves by two pixels produces the same response two pixels further on. Written as an equation, $\text{conv}(\text{shift}(x)) = \text{shift}(\text{conv}(x))$, apart from the borders. A strided convolution or pooling keeps this only for shifts that are multiples of the stride.

- **Pooling turns equivariance into partial invariance.**

    Equivariance means the output moves with the input; invariance means the output does not change. A classifier needs invariance: a shifted digit is still the same digit. Pooling provides it by summarizing a region regardless of where in the region a feature appeared, and global pooling over the whole map makes the output fully independent of where the feature is. CNNs are not built to be invariant to rotation or scale, so those must be learned from data augmentation.

**Example:** an MLP with one hidden layer of 128 neurons and a small CNN, two $3 \times 3$ convolution layers with 16 and 32 channels followed by global max pooling and a linear layer, are trained on the 8 × 8 digits and tested on images shifted by up to 2 pixels. The CNN has 5,130 parameters, about half of the MLP's 9,610. On the unshifted test images both do well, with 99.1% for the CNN and 97.3% for the MLP. After a shift of 1 pixel, the MLP drops to 46.8% while the CNN keeps 89.2%; after 2 pixels, the MLP is at 16.9%, close to the 10% of guessing, and the CNN at 71.6%. The CNN still loses some accuracy because the digits fill the whole 8 × 8 image, so a shift pushes parts of them out of the frame.

![Test accuracy of an MLP and a CNN on digits shifted by 0, 1 and 2 pixels](../assets/conv-shift.png)

### 2. The convolution operation

**One channel.** A kernel $\mathbf{w}$ of size $k \times k$ slides over the input $\mathbf{x}$. At each position, the output is the sum of the products of the kernel weights with the input values under them, plus a bias:

$$
y_{ij} = b + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} w_{uv} x_{i+u, j+v}
$$

Here output $(i, j)$ is labelled by the top-left pixel of its window, as in PyTorch, which also works for even kernel sizes that have no center. For an odd $k$, labelling it by the center pixel instead, with $r = (k - 1)/2$, gives:

$$
y_{ij} = b + \sum_{u=-r}^{r} \sum_{v=-r}^{r} w_{uv} x_{i+u, j+v}
$$

which computes the same values; only their labels differ, since the centered output at $(i, j)$ is the top-left output at $(i - r, j - r)$. With "same" padding, described in section 3, the two views agree: each output's window is centered on the input pixel with the same position.

**Example:** the input below is dark on the left and bright on the right, a vertical edge. The kernel has $-1$ in its left column, 0 in the middle and $+1$ on the right, so it responds where the input gets brighter from left to right. At the top-left position, each row of the window contributes $-1 \cdot 0 + 0 \cdot 0 + 1 \cdot 1 = 1$, so the output is 3. Where the window lies entirely on the bright side, the two outer columns cancel and the output is 0. The output map is large exactly where the edge is.

![A 5 by 5 input with a vertical edge, a 3 by 3 edge kernel and the 3 by 3 output](../assets/conv-example.png)

**Several channels.** A color image has 3 input channels, and later layers have many more. A kernel then spans all $C_{\text{in}}$ input channels, with a separate $k \times k$ slice for each, and sums over them. A layer with $C_{\text{out}}$ such kernels produces $C_{\text{out}}$ output maps, one per kernel:

$$
y_{o,ij} = b_o + \sum_{c=1}^{C_{\text{in}}} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} w_{o,c,uv} x_{c, i+u, j+v}
$$

So the weights of a layer form a tensor of shape $C_{\text{out}} \times C_{\text{in}} \times k \times k$, which is exactly the shape of `nn.Conv2d(C_in, C_out, k).weight`. Each output map is called a feature map or channel.

- **What deep learning calls convolution is cross-correlation.**

    The mathematical convolution flips the kernel before sliding it, $\sum_{u} w_{u} x_{i-u}$. Deep learning libraries skip the flip. Since the weights are learned, the difference does not matter: the network simply learns the flipped kernel.

- **A convolution is a linear map with a special, sparse weight matrix.**

    Written as a matrix acting on the flattened input, each row has nonzero entries only in the window of one output position, and every row repeats the same kernel values. A convolution is therefore a fully connected layer with most weights fixed at zero and the rest tied together. Libraries often compute it this way, by unfolding the windows into the columns of a matrix (im2col) and doing one large matrix multiplication.

### 3. Output size, parameters and cost

**Padding and stride.** Without padding, the output is smaller than the input, because the kernel must fit inside it. Padding adds $p$ rows and columns of zeros around the border. The stride $s$ is the step between positions: stride 2 computes every second position and halves the output. The output length along each dimension is:

$$
n_{\text{out}} = \Big\lfloor \frac{n + 2p - k}{s} \Big\rfloor + 1
$$

With a dilation $d$, described in section 5, replace $k$ by its effective size $d(k - 1) + 1$.

**Example:** a $32 \times 32$ input with a $3 \times 3$ kernel and padding 1 gives $(32 + 2 - 3) / 1 + 1 = 32$, the same size. With stride 2, it gives $\lfloor 31 / 2 \rfloor + 1 = 16$. The first layer of ResNet uses a $7 \times 7$ kernel with stride 2 and padding 3 on a $224 \times 224$ image: $\lfloor 223 / 2 \rfloor + 1 = 112$.

- **Padding $p = (k - 1) / 2$ keeps the size unchanged at stride 1.**

    This is called "same" padding, and it is why odd kernel sizes such as 3, 5 and 7 are standard: they have a center pixel and need the same padding on both sides. Without padding ("valid"), each layer removes $k - 1$ pixels, and the border pixels take part in fewer windows.

- **A layer has $k^2 C_{\text{in}} C_{\text{out}}$ weights, independent of the image size.**

    Adding one bias per output channel gives $k^2 C_{\text{in}} C_{\text{out}} + C_{\text{out}}$ parameters. A $3 \times 3$ convolution from 64 to 128 channels has $9 \cdot 64 \cdot 128 + 128 = 73{,}856$ parameters, whether the image is $32 \times 32$ or $1024 \times 1024$.

- **Its cost is $k^2 C_{\text{in}}$ multiply-adds for every output value.**

    Each output value is a dot product of length $k^2 C_{\text{in}}$, so a layer costs $H_{\text{out}} W_{\text{out}} C_{\text{out}} \cdot k^2 C_{\text{in}}$ multiply-adds. A $3 \times 3$ convolution from 64 to 64 channels on a $56 \times 56$ map costs $56 \cdot 56 \cdot 64 \cdot 9 \cdot 64 \approx 116$ million multiply-adds for only 36,928 parameters. Unlike in an MLP, the cost in a CNN depends on the image size, and the early layers, with their large maps, usually dominate it.

### 4. Receptive field

The receptive field of an output is the region of the input it depends on. One $3 \times 3$ layer sees a $3 \times 3$ window. A second $3 \times 3$ layer on top combines 3 neighboring outputs of the first, each of which sees 3 pixels, and so sees 5 pixels; a third sees 7. For layers with kernel sizes $k_l$, strides $s_l$ and dilations $d_l$, starting from $r_0 = 1$:

$$
r_l = r_{l-1} + d_l (k_l - 1) \prod_{i=1}^{l-1} s_i
$$

Each layer adds $k_l - 1$ positions of its own input, and the strides of the layers below convert those positions into input pixels.

![Three stacked convolutions with kernel 3: one output of layer 3 depends on 7 input pixels](../assets/receptive-field.png)

**Example:** three $3 \times 3$ layers with stride 1 give $1 + 2 + 2 + 2 = 7$. If the first two layers have stride 2, the receptive field grows faster: $1 + 2 \cdot 1 + 2 \cdot 2 + 2 \cdot 4 = 15$.

- **Stacking small kernels beats one large kernel.**

    Three $3 \times 3$ layers see the same $7 \times 7$ region as one $7 \times 7$ layer, but with $3 \cdot 9 C^2 = 27 C^2$ weights instead of $49 C^2$, for $C$ channels in and out, and with three nonlinearities instead of one. This observation from VGG is why modern CNNs are built almost entirely from $3 \times 3$ convolutions.

- **Downsampling grows the receptive field quickly.**

    After a stride-2 layer, neighboring positions are 2 input pixels apart, so every later $3 \times 3$ layer adds twice as many input pixels as before; each further stride-2 layer doubles this again. Ten $3 \times 3$ layers with stride 1 reach 21 pixels, but the same ten layers arranged in five stages, each a stride-2 layer followed by a stride-1 layer, reach 187. A deep CNN with five stride-2 stages, such as ResNet, therefore has a receptive field covering the whole image. Not all of these pixels matter equally: a pixel near the center reaches the output through many more paths through the layers than a pixel at the edge, so its influence is much larger. The effective receptive field, where the influence is substantial, is therefore smaller than the formula suggests.

### 5. Pooling and other variants

**Pooling.** Max pooling outputs the largest value in each window, and average pooling outputs the mean, separately for every channel. The usual setting, a $2 \times 2$ window with stride 2, halves the height and width. Pooling has no parameters. Global average pooling averages each channel over the whole map, turning a $C \times H \times W$ tensor into a vector of length $C$. Modern networks use it before the classification layer instead of flattening, which removes most of the parameters and lets the network accept any image size.

- **A 1 × 1 convolution mixes the channels at each pixel separately.**

    It has no spatial extent, so it acts like the same small fully connected layer applied at every pixel, with $C_{\text{in}} C_{\text{out}}$ weights. It is used to change the number of channels cheaply, for example to shrink 256 channels to 64 before an expensive $3 \times 3$ convolution, as in ResNet's bottleneck blocks.

- **A depthwise separable convolution splits the spatial and the channel mixing.**

    A depthwise convolution applies one $k \times k$ kernel to each channel separately, with $k^2 C_{\text{in}}$ weights, and a $1 \times 1$ convolution then mixes the channels, with $C_{\text{in}} C_{\text{out}}$ weights. Dividing their total by the $k^2 C_{\text{in}} C_{\text{out}}$ weights of a standard convolution gives the fraction:

    $$
    \frac{k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}}{k^2 C_{\text{in}} C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{k^2}
    $$

    The multiply-adds shrink by the same fraction, because both parts are computed at every output position. For $3 \times 3$ and 128 channels, this gives 17,536 weights instead of 147,456, about 8.4 times fewer. MobileNet and other networks for phones and robots are built from these blocks. A grouped convolution is the middle ground: it splits the channels into groups and convolves each group separately.

- **A dilated convolution spreads its kernel out to see more at no extra cost.**

    With dilation $d$, the kernel's weights are applied to inputs $d$ pixels apart, so a $3 \times 3$ kernel with $d = 2$ covers a $5 \times 5$ region with 9 weights. Stacking dilations 1, 2, 4 and so on grows the receptive field exponentially without downsampling, which is useful for segmentation, where the output must keep the full resolution.

- **A transposed convolution increases the spatial size.**

    It reverses the shapes of a strided convolution: each input value is multiplied by the kernel and added into the output, with the copies placed $s$ pixels apart. Its output length is $(n - 1) s - 2p + k$, so a $4 \times 4$ kernel with stride 2 and padding 1 doubles the size. It is used in decoders for segmentation and image generation. Where the copies overlap unevenly, it can produce checkerboard patterns, so many networks instead upsample by interpolation and then apply an ordinary convolution.

<details markdown="1">
<summary>Why the transposed output length is (n − 1) s − 2p + k</summary>

**Without padding:** input value $i$ writes a copy of the kernel starting at output position $i s$, for $i = 0, 1, \dots, n - 1$:

- The first copy starts at position 0.
- The last copy starts at position $(n - 1) s$ and covers $k$ positions, ending at $(n - 1) s + k - 1$.

The output therefore runs from position 0 to $(n - 1) s + k - 1$, so it has $(n - 1) s + k$ positions. For example, 3 inputs with $s = 2$ and $k = 3$ give copies starting at 0, 2 and 4, and an output of length 7.

**Padding crops instead of adding:** a transposed convolution is defined to reverse the shapes of the ordinary convolution with the same $k$, $s$ and $p$. Solving $n = (m + 2p - k) / s + 1$ for the ordinary convolution's input length gives $m = (n - 1) s - 2p + k$, so padding $p$ removes $p$ values from each end. With $k = 4$, $s = 2$ and $p = 1$, an ordinary convolution maps 32 to 16, and the transposed one maps 16 back to 32.

**Output padding:** because of the floor in the ordinary formula, several input lengths can give the same output; with $k = 3$, $s = 2$ and $p = 1$, both 31 and 32 give 16. The transposed formula returns the smallest, 31, and the argument `output_padding`, between 0 and $s - 1$, adds positions at one end to reach the others. With dilation, $k$ is replaced by $d(k - 1) + 1$, as in the ordinary formula.

</details>

### 6. Backpropagation through a convolution

A convolution is linear, so its gradients follow from the chain rule as for a fully connected layer, with the sums running over positions. In one dimension, with $y_i = \sum_u w_u x_{i+u}$ and the incoming gradient $g_i = \partial L / \partial y_i$:

$$
\frac{\partial L}{\partial w_u} = \sum_i g_i x_{i+u}, \qquad \frac{\partial L}{\partial x_j} = \sum_u g_{j-u} w_u, \qquad \frac{\partial L}{\partial b} = \sum_i g_i
$$

The figure draws the example below as a graph. Each edge connects an input to an output through one weight; by the chain rule, it contributes $g_i x_j$ to that weight's gradient and $g_i w_u$ to that input's gradient. So a weight's gradient sums over all edges of its color, and an input's gradient sums over all edges that leave it.

![A 1D convolution as a graph: each output connects to two inputs, through the weights w0 and w1](../assets/conv-gradient.png)

- **The weight gradient correlates the input with the output gradient.**

    Because the kernel is shared, its gradient sums the contributions of every position where it was used. This is again a convolution, of the input with the output gradient.

- **The input gradient is a transposed convolution with the same kernel.**

    Each input value influenced several outputs, so its gradient collects the gradients of all of them, weighted by the kernel. This is a convolution of the output gradient with the flipped kernel, which is exactly the transposed convolution of section 5. The backward pass therefore costs about the same as the forward pass, for each of the two gradients.

**Example:** with $\mathbf{x} = [1 \enspace 2 \enspace 3 \enspace 4]^\top$ and $\mathbf{w} = [1 \enspace {-1}]^\top$, the output is $\mathbf{y} = [-1 \enspace {-1} \enspace {-1}]^\top$. For the incoming gradient $\mathbf{g} = [1 \enspace 0 \enspace 2]^\top$, the weight gradients are $\partial L / \partial w_0 = 1 \cdot 1 + 0 \cdot 2 + 2 \cdot 3 = 7$ and $\partial L / \partial w_1 = 1 \cdot 2 + 0 \cdot 3 + 2 \cdot 4 = 10$, and the input gradient is $[1 \enspace {-1} \enspace 2 \enspace {-2}]^\top$.

**In practice:** CNNs such as ResNet are the backbones of the detection and segmentation networks in the following notes. In robotics, visuomotor policies such as ACT and Diffusion Policy encode camera images with a ResNet-18, and Diffusion Policy also uses one-dimensional convolutions over time in the network that generates action sequences. Even vision transformers start with a convolution: their patch embedding is a convolution whose kernel size and stride both equal the patch size.

## Code

[`conv.py`](../code/conv.py) implements a 2D convolution with padding, stride and dilation, and max pooling, by hand in PyTorch, together with the formulas for output sizes, parameters, multiply-adds and receptive fields, and runs the MLP and CNN experiment on shifted digits. It contains its own tests.

The convolution loops over the kernel offsets rather than the output positions. Each offset multiplies a shifted, strided view of the whole input by one slice of the weights:

```python
for i in range(k):
    for j in range(k):
        r, c = i * dilation, j * dilation
        patch = x[:, :, r : r + stride * h_out : stride, c : c + stride * w_out : stride]
        out += torch.einsum("nchw,oc->nohw", patch, w[:, :, i, j])
```

The tests check that the hand-written convolution and max pooling match `F.conv2d` and `F.max_pool2d` for several strides, paddings and dilations, check the worked example of section 2, check the output-size formulas for ordinary and transposed convolutions and the parameter counts against PyTorch's layers, check the receptive-field formula against the input pixels that receive a gradient, check that the input gradient is a transposed convolution and the weight gradient a correlation, check shift equivariance, and check that the CNN is much more robust to shifts than the MLP.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. Don't end a paragraph or table cell with text in curly braces outside math, because the site reads it as HTML attributes and hides it. -->

<details markdown="1">
<summary>Why use convolutions instead of fully connected layers for images?</summary>

**Local connections and shared weights need far fewer parameters and detect a pattern wherever it appears.**

- A fully connected layer from a $224 \times 224 \times 3$ image to 1000 neurons needs about 150 million weights; a $3 \times 3$ convolution from 3 to 64 channels needs 1,792, for any image size.
- Shared weights make the layer equivariant to shifts, so a pattern learned in one place is recognized everywhere.
- These assumptions match images, so CNNs need less data and generalize better than MLPs on them.

</details>

<details markdown="1">
<summary>How do you compute the output size of a convolution layer?</summary>

**Along each dimension, the output length is $\lfloor (n + 2p - k) / s \rfloor + 1$.**

- $n$ is the input length, $k$ the kernel size, $p$ the padding and $s$ the stride; with dilation $d$, replace $k$ by $d(k - 1) + 1$.
- Example: $224 \times 224$ with $k = 7$, $s = 2$ and $p = 3$ gives $\lfloor 223 / 2 \rfloor + 1 = 112$.
- Padding $p = (k - 1) / 2$ with stride 1 keeps the size unchanged.

</details>

<details markdown="1">
<summary>How many parameters and multiply-adds does a convolution layer have?</summary>

**It has $k^2 C_{\text{in}} C_{\text{out}}$ weights plus $C_{\text{out}}$ biases, and costs $k^2 C_{\text{in}}$ multiply-adds for each output value.**

- A $3 \times 3$ layer from 64 to 128 channels has $9 \cdot 64 \cdot 128 + 128 = 73{,}856$ parameters, independent of the image size.
- The cost does depend on the image size: the same layer on a $56 \times 56$ output map costs $56^2 \cdot 128 \cdot 576 \approx 231$ million multiply-adds.
- So in CNNs, the early layers with large maps dominate the compute, and the late layers with many channels dominate the parameters.

</details>

<details markdown="1">
<summary>What is the receptive field, and how can you enlarge it?</summary>

**It is the region of the input that one output depends on; it grows with every layer, and faster after downsampling.**

- Each layer adds $d (k - 1)$ times the product of the strides of the layers below it; three $3 \times 3$ layers with stride 1 give 7.
- Enlarge it with more layers or larger kernels, which add weights and compute; with strided convolutions or pooling, which reduce the resolution; or with dilated convolutions, which keep the resolution and add no weights.
- The effective receptive field is smaller than the theoretical one, because the pixels near its center have the most influence.

</details>

<details markdown="1">
<summary>Why do modern CNNs stack 3x3 convolutions instead of using larger kernels?</summary>

**Stacked small kernels cover the same region with fewer weights and more nonlinearities.**

- Three $3 \times 3$ layers see a $7 \times 7$ region with $27 C^2$ weights, against $49 C^2$ for one $7 \times 7$ layer.
- The three ReLUs in between make the function more expressive than a single linear filter.
- This was the main design idea of VGG and carried over to ResNet and its successors.

</details>

<details markdown="1">
<summary>What does a 1x1 convolution do?</summary>

**It mixes the channels at each pixel separately, like the same small fully connected layer applied at every position.**

- It has $C_{\text{in}} C_{\text{out}}$ weights and does not look at neighboring pixels.
- It changes the number of channels cheaply, for example in ResNet's bottleneck blocks, which shrink the channels before a $3 \times 3$ convolution and expand them afterwards.
- It is the second half of a depthwise separable convolution: the depthwise convolution filters each channel on its own, and the $1 \times 1$ convolution then combines the channels.

</details>

<details markdown="1">
<summary>What is a depthwise separable convolution, and how much does it save?</summary>

**It replaces a standard convolution with a per-channel spatial convolution followed by a 1x1 convolution that mixes the channels.**

- The weights drop from $k^2 C_{\text{in}} C_{\text{out}}$ to $k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}$, a fraction of $1 / C_{\text{out}} + 1 / k^2$.
- For $3 \times 3$ and 128 channels: 17,536 weights instead of 147,456, about 8.4 times fewer, and the multiply-adds shrink by the same factor.
- MobileNet and similar networks for phones and embedded robots are built from these blocks, at a small cost in accuracy.

</details>

<details markdown="1">
<summary>Is a CNN translation invariant?</summary>

**A convolution is translation equivariant, not invariant; pooling and global pooling make the network approximately invariant.**

- Equivariance: shifting the input shifts the feature maps. Invariance: the output does not change.
- Strides and pooling keep equivariance only for shifts by multiples of the stride, so small shifts can still change the output; zero padding also tells the network where the border is.
- CNNs are not built to be invariant to rotation or scale, which is why data augmentation is still needed.

</details>

<details markdown="1">
<summary>How does backpropagation work through a convolution layer?</summary>

**The weight gradient correlates the input with the output gradient, and the input gradient is a transposed convolution of the output gradient with the same kernel.**

- In one dimension: $\partial L / \partial w_u = \sum_i g_i x_{i+u}$ and $\partial L / \partial x_j = \sum_u g_{j-u} w_u$.
- The shared kernel collects gradients from every position where it was applied.
- Both gradients are convolutions, so the backward pass costs about twice the forward pass, and the stored activations dominate the memory.

</details>

## References

- [LeCun et al., *Gradient-Based Learning Applied to Document Recognition*](https://doi.org/10.1109/5.726791) (1998): LeNet, the first successful CNN.
- [Dumoulin and Visin, *A guide to convolution arithmetic for deep learning*](https://arxiv.org/abs/1603.07285) (2016): output sizes, padding, strides and transposed convolutions, with figures.
- [Simonyan and Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*](https://arxiv.org/abs/1409.1556) (2014): VGG and stacked 3x3 convolutions.
- [Lin, Chen and Yan, *Network In Network*](https://arxiv.org/abs/1312.4400) (2013): 1x1 convolutions and global average pooling.
- [Howard et al., *MobileNets*](https://arxiv.org/abs/1704.04861) (2017): depthwise separable convolutions.
- [Yu and Koltun, *Multi-Scale Context Aggregation by Dilated Convolutions*](https://arxiv.org/abs/1511.07122) (2015).
- [Luo et al., *Understanding the Effective Receptive Field in Deep Convolutional Neural Networks*](https://arxiv.org/abs/1701.04128) (2016).
- [Odena, Dumoulin and Olah, *Deconvolution and Checkerboard Artifacts*](https://distill.pub/2016/deconv-checkerboard/) (2016).
