# Segmentation

**Phase:** 2 · **Code:** [`segmentation.py`](../code/segmentation.py) · **Related:** [object detection](object-detection.md), [convolutions](convolutions.md), [CNN architectures](cnn-architectures.md)

> [!NOTE]
> A segmentation network labels every pixel of an image. This note covers the three kinds of segmentation, the encoder–decoder networks that produce full-resolution outputs (FCN, U-Net and DeepLab), the losses that handle small objects, instance masks with Mask R-CNN and Mask2Former, promptable segmentation with SAM, and the metrics mIoU, mask AP and panoptic quality.

## Introduction

- **Detection against segmentation:** a detector draws a box around each object; segmentation gives its exact outline, pixel by pixel.
- **The output:** a map of the same size as the image, or one mask per object, instead of a list of boxes.
- **Where it is used:** drivable area and lanes in autonomous driving, grasp and placement regions in manipulation, medical images, and labelling data.

## Core

### 1. The task

| Kind | Output | Answers | Example models |
| --- | --- | --- | --- |
| Semantic | One class per pixel: a $K \times H \times W$ map of scores | Which class is at each pixel? | FCN, U-Net, DeepLab |
| Instance | One binary mask, class and score per object | Which pixels belong to each object? | Mask R-CNN, YOLACT |
| Panoptic | One class per pixel, and an object id for pixels of countable objects | Both, with no overlaps | Panoptic FPN, Mask2Former |

![One scene labelled three ways: semantic, instance and panoptic](../assets/seg-tasks.png)

**Semantic segmentation does not separate objects of the same class; instance segmentation does not label the background.**

In the figure, both discs get the same semantic label, so a robot could not tell them apart. Instance segmentation separates them but says nothing about sky and grass. Panoptic segmentation combines the two.

**"Things" are countable objects; "stuff" is amorphous regions.**

Cars, people and cups are things, and each gets its own id. Road, sky and grass are stuff, labelled by class only. The distinction comes from the panoptic task.

### 2. Encoder–decoder networks

**A segmentation network is a classifier applied at every pixel.**

The fully convolutional network (FCN) took a classification CNN, replaced its fully connected layers with convolutions, and added a $1 \times 1$ convolution that gives $K$ class scores at every position. The loss is cross-entropy at every pixel. Because the network has only convolutions, it accepts any image size.

**The encoder reduces the resolution to see context; the decoder restores it.**

The backbone downsamples by 32, so a $512 \times 512$ image gives a $16 \times 16$ map of scores. Upsampling it by 32 at once gives blurred, blocky boundaries. FCN improved this by adding scores from earlier stages at strides 16 and 8 (FCN-16s and FCN-8s).

| Upsampling | How | Notes |
| --- | --- | --- |
| Bilinear interpolation | Fixed weights from the four nearest values | No parameters; usually followed by a convolution |
| Transposed convolution | Learned weights; each input writes a weighted copy of the kernel into the output | Can produce checkerboard patterns where copies overlap unevenly |
| Max unpooling | Puts each value back where the encoder's max pooling found it | SegNet; needs the pooling indices |

**U-Net copies each encoder map to the decoder level of the same size.**

![U-Net: the encoder halves the size and doubles the channels; the decoder upsamples and concatenates the encoder map of the same size](../assets/unet.png)

Each decoder level upsamples by 2, concatenates the encoder map of the same resolution, and applies two $3 \times 3$ convolutions. The encoder maps carry the fine detail, such as exact edges, that the downsampling lost. The decoder maps carry the context of what the region is. The concatenation lets the next convolutions combine the two.

**U-Net concatenates the skip rather than adding it.**

Addition, as in FPN and ResNet, forces the two maps to share channels and mixes them before any layer can weigh them. Concatenation keeps them separate, and the following convolution learns how to combine them, at the cost of more channels.

**Example:** the original U-Net has about 31 million parameters (31,031,810 in the code, with padded convolutions and transposed-convolution upsampling). It was trained on about 30 microscopy images, with heavy augmentation. U-Net is still the default for medical images, and a U-Net is the denoising network of many image diffusion models.

### 3. Keeping resolution: dilated convolutions

**DeepLab keeps the feature map at stride 8 or 16 by replacing downsampling with dilation.**

The last one or two stages of the backbone drop their stride, and their convolutions use dilation 2 or 4 instead, so the receptive field grows as if they still downsampled. The ratio of image size to feature-map size is the output stride.

| Output stride | Map for a $512 \times 512$ image | Cost | Accuracy |
| --- | --- | --- | --- |
| 32 (plain backbone) | $16 \times 16$ | 1× | Blurred boundaries |
| 16 | $32 \times 32$ | Last stage on 4× more positions | Common default |
| 8 | $64 \times 64$ | Last two stages on 4× and 16× more positions | Best, but slow and memory-heavy |

**ASPP looks at the same map with several dilation rates in parallel.**

![DeepLab's ASPP: four convolutions with different dilations and a global pooling branch, concatenated](../assets/aspp.png)

Atrous spatial pyramid pooling has a $1 \times 1$ convolution, three $3 \times 3$ convolutions with dilations 6, 12 and 18, and a global average pooling branch for the whole image's context. Their outputs are concatenated and mixed by a $1 \times 1$ convolution. Objects of different sizes are each covered by some branch. The rates double at output stride 8.

**DeepLabv3+ adds a light decoder.**

It upsamples the ASPP output by 4, concatenates the backbone's stride-4 features (reduced by a $1 \times 1$ convolution), refines them with two $3 \times 3$ convolutions, and upsamples by 4 again. This combines DeepLab's context with U-Net's sharp boundaries.

### 4. Losses

**The standard loss is cross-entropy averaged over the pixels that are not ignored.**

$$
L_{\text{CE}} = -\frac{1}{|\Omega|} \sum_{i \in \Omega} \log p_i(y_i)
$$

$\Omega$ is the set of labelled pixels and $p_i(y_i)$ the predicted probability of pixel $i$'s true class. Pixels with an ignore label, usually 255, are left out of $\Omega$: unlabelled regions and uncertain object borders, as in Pascal VOC. Rare classes can be given larger weights.

**Cross-entropy is an average over pixels, so a small object barely affects it.**

![A 4 by 4 object in a 32 by 32 image: missing it changes the mean cross-entropy by 0.07 but the Dice loss by 0.7](../assets/ce-vs-dice.png)

**Example:** a $4 \times 4$ object in a $32 \times 32$ image is 1.6% of the pixels. Missing it entirely gives a mean cross-entropy of only 0.082, against 0.012 when it is found, because the 1,008 correct background pixels dominate the average.

**The Dice loss measures the overlap of the predicted and true masks of each class, whatever their size.**

$$
L_{\text{Dice}} = 1 - \frac{2 \sum_i p_i g_i}{\sum_i p_i + \sum_i g_i}
$$

$p_i$ is the predicted probability of the class at pixel $i$ and $g_i$ is 1 if the pixel belongs to it. The fraction is a soft version of the Dice coefficient $2|A \cap B| / (|A| + |B|)$, which is related to IoU by $\text{Dice} = 2 \cdot \text{IoU} / (1 + \text{IoU})$. In the example, the Dice loss is 0.99 for the missed object and 0.29 for the found one.

**In practice, cross-entropy and Dice are often added.**

The Dice loss treats every class equally, but its gradient is noisy when a class has few pixels. Cross-entropy gives smooth gradients for every pixel. The sum is the usual choice for medical images and other tasks with small structures.

### 5. Instance and panoptic segmentation

**Mask R-CNN adds a mask branch to Faster R-CNN.**

Each proposal is cropped with RoIAlign; the box head classifies it and refines its box, as in the [object detection](object-detection.md) note. A third branch, a small fully convolutional network, predicts a mask inside the box.

![Mask R-CNN's mask branch: RoIAlign, four convolutions, a transposed convolution to 28 by 28 and one mask per class; the mask is resized into its box](../assets/mask-head.png)

| Step | Training | Inference |
| --- | --- | --- |
| Masks out | $K$ masks of $28 \times 28$ per RoI, one per class, each with a sigmoid | Same, for the top 100 detections after NMS |
| Which mask is used | The mask of the RoI's true class | The mask of the class from the box head |
| Target | The object's mask cropped to the RoI and resized to $28 \times 28$ | None |
| Loss | Mean binary cross-entropy over the $28 \times 28$ pixels of that mask only | None |
| Result | None | Mask resized to the box, thresholded at 0.5 and pasted into the image |

**The masks of the classes do not compete.**

A softmax across classes at every pixel would make the mask branch also decide the class. With one sigmoid mask per class, the box head decides the class and the mask branch only decides the shape. In the Mask R-CNN paper, this gave a mask AP of 30.3 against 24.8 with a softmax.

**A $28 \times 28$ mask is enough because it is drawn relative to the box.**

The box already gives the position and size, so the mask only describes the shape inside it. It is cheap to predict for 100 detections, but the boundaries of large objects are coarse after resizing.

**Other instance methods avoid boxes and crops.**

| Method | Idea | Strength |
| --- | --- | --- |
| YOLACT (2019) | A set of whole-image prototype masks, combined with coefficients predicted for each detection | Real time |
| SOLO (2020) | Each cell of a grid predicts the mask of the object whose center falls in it | No boxes |
| Mask2Former (2022) | Queries each predict a class and a mask, as in DETR | One network for all three tasks |

**Mask2Former treats every kind of segmentation as a set of masks, each with a class.**

A pixel decoder produces a per-pixel embedding map. A transformer decoder, like DETR's, refines $N$ query vectors. Each query predicts a class, including "no object", and a mask, given by the dot product of the query with each pixel's embedding, followed by a sigmoid. Training matches queries to objects with the Hungarian algorithm. For semantic segmentation, each query covers one class; for panoptic segmentation, one thing or one stuff region. Its masked attention lets each query attend only to the pixels inside its current mask.

### 6. Promptable segmentation

**The Segment Anything Model (SAM) segments whatever a prompt points at, without classes.**

![SAM: a heavy image encoder runs once; a light prompt encoder and mask decoder give three masks for each prompt](../assets/sam.png)

| Part | What it does |
| --- | --- |
| Image encoder | A large ViT, pretrained with masked autoencoding, maps a $1024 \times 1024$ image to a $256 \times 64 \times 64$ embedding, once per image |
| Prompt encoder | Turns points, boxes or a rough mask into tokens |
| Mask decoder | Two light transformer layers that let the prompt tokens and the image embedding attend to each other; about 50 ms per prompt on a CPU |
| Output | Three masks and a predicted IoU for each |

**SAM outputs three masks because a prompt is ambiguous.**

A point on a person's shirt could mean the shirt, the person, or the whole group. SAM predicts three masks, roughly a part, a larger part and the whole object, and the loss is taken on the best of the three only. The predicted IoU ranks them.

**SAM was trained on 1.1 billion masks over 11 million images, collected with the model in the loop.**

Annotators first corrected SAM's masks; later, SAM labelled images automatically. It has no class labels, so on its own it cannot say what the mask is.

**For classes, SAM is combined with a detector.**

An open-vocabulary detector such as Grounding DINO turns a text prompt into boxes, and SAM turns each box into a mask. SAM 2 (2024) extends SAM to video with a memory of earlier frames, so an object prompted once is tracked through the video.

### 7. Evaluation

**Pixel accuracy is misleading, because large classes dominate it.**

A network that labels everything "road" can reach a high pixel accuracy on a driving dataset while finding no pedestrians.

**IoU per class compares the predicted and true pixels of a class; mIoU averages it over classes.**

$$
\text{IoU}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c + \text{FN}_c} \qquad \text{mIoU} = \frac{1}{K} \sum_c \text{IoU}_c
$$

All three counts come from the confusion matrix: TP is its diagonal entry, FN the rest of the class's row, and FP the rest of its column.

![Confusion matrix with three classes: the person class has 14 true positives, 6 false negatives and 4 false positives](../assets/miou.png)

**Example:** for the person class, $\text{IoU} = 14 / (14 + 4 + 6) = 0.58$. With road at 0.77 and car at 0.74, the mIoU is 0.70. Every class counts equally, however few pixels it has.

**The confusion matrices of all images are added first, then IoU is computed once.**

Averaging per-image IoUs gives a different number: an image in which a class covers two pixels would count as much as one in which it covers half the image, and a class that is absent from an image has no defined IoU there.

| Metric | Task | Measures |
| --- | --- | --- |
| mIoU | Semantic | Average over classes of the per-class IoU, over the whole dataset |
| Dice / F1 | Semantic, medical | $2 \text{TP} / (2 \text{TP} + \text{FP} + \text{FN})$ per class |
| Mask AP | Instance | COCO's AP, with mask IoU in place of box IoU for matching |
| PQ | Panoptic | Segment quality times recognition quality |

**Panoptic quality multiplies how well matched segments overlap by how many are matched.**

$$
\text{PQ} = \underbrace{\frac{\sum_{(p, g) \in \text{TP}} \text{IoU}(p, g)}{|\text{TP}|}} _{\text{SQ}} \times \underbrace{\frac{|\text{TP}|}{|\text{TP}| + \frac{1}{2} |\text{FP}| + \frac{1}{2} |\text{FN}|}} _{\text{RQ}}
$$

A predicted and a true segment of the same class match when their IoU exceeds 0.5, which makes every match unique. SQ (segmentation quality) is the mean IoU of the matches, and RQ (recognition quality) is an F1 score of the matching. PQ is computed for each class and averaged.

**Example:** if two of the three objects in the figure of section 1 are segmented perfectly and the third is missed, SQ is 1, RQ is $2 / (2 + 0 + 0.5) = 0.8$, and PQ is 0.8.

**In practice:** robots use segmentation where a box is too coarse: a grasp planner needs the object's outline and the points on its surface, which a mask selects from a depth image. Semantic segmentation of the drivable area, lanes and sidewalks runs on camera images in driving, and bird's-eye-view networks segment the space around the vehicle from several cameras. SAM, often with Grounding DINO, is widely used to label data and to give a robot masks of objects named in an instruction. Lightweight networks, such as DeepLabv3+ with a MobileNet encoder, run in real time on embedded GPUs.

## Code

[`segmentation.py`](../code/segmentation.py) implements the confusion matrix and mIoU, the Dice loss, a small U-Net, the pasting of a Mask R-CNN mask into its box and panoptic quality by hand in PyTorch, and draws this note's figures. It contains its own tests.

The confusion matrix and IoU per class take a few lines:

```python
def confusion_matrix(pred, target, n_classes, ignore_index=255):
    keep = target != ignore_index
    idx = target[keep] * n_classes + pred[keep]
    return torch.bincount(idx, minlength=n_classes**2).reshape(n_classes, n_classes)


def iou_per_class(cm):
    tp = cm.diag().float()
    return tp / (cm.sum(0) + cm.sum(1) - tp)  # TP / (TP + FP + FN)
```

The tests check mIoU against worked examples, including the one of section 7, that the dataset mIoU differs from the average of per-image mIoUs, the Dice loss and the example of section 4, the U-Net's output shape and parameter count, the pasted mask's position, and PQ when one object is missed.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. Don't end a paragraph or table cell with text in curly braces outside math, because the site reads it as HTML attributes and hides it. -->

<details markdown="1">
<summary>What is the difference between semantic, instance and panoptic segmentation?</summary>

**Semantic labels every pixel with a class; instance gives a mask for each object; panoptic does both.**

- Semantic segmentation does not separate two objects of the same class.
- Instance segmentation ignores background regions such as road and sky, and its masks may overlap.
- Panoptic segmentation gives every pixel a class, and pixels of countable objects also an object id, with no overlaps.

</details>

<details markdown="1">
<summary>Why does U-Net need skip connections, and why does it concatenate them?</summary>

**The skips bring back the spatial detail that downsampling lost.**

- The deep, low-resolution maps know what a region is but not exactly where its edges are; the early maps have the edges but little context.
- Concatenation keeps both maps' channels separate, and the next convolution learns how to combine them; addition would mix them before any layer could weigh them.
- Without skips, the decoder must recreate edges from a $16 \times 16$ map, and boundaries come out blurred.

</details>

<details markdown="1">
<summary>How do you upsample in a decoder, and what are checkerboard artifacts?</summary>

**Bilinear interpolation followed by a convolution, or a learned transposed convolution.**

- A transposed convolution with stride 2 writes a copy of its kernel for each input value. When the kernel size is not divisible by the stride, some outputs receive more copies than others, which shows as a checkerboard pattern.
- Bilinear upsampling has no parameters and no such pattern; the convolution after it adds the learning. Many networks prefer it for this reason.
- Max unpooling, used by SegNet, puts values back at the positions the encoder's max pooling recorded.

</details>

<details markdown="1">
<summary>Why does DeepLab use dilated convolutions, and what does output stride 8 cost?</summary>

**Dilation grows the receptive field without reducing the resolution.**

- The last stages drop their stride and use dilation 2 or 4 instead, so the feature map stays at 1/16 or 1/8 of the image, with the same receptive field and the same weights.
- At output stride 8, the last two stages process 4 and 16 times more positions than in the plain backbone, so computation and memory rise sharply; output stride 16 is the common compromise.
- ASPP adds parallel dilations of 6, 12 and 18 and a global pooling branch, to cover objects of several sizes.

</details>

<details markdown="1">
<summary>When would you use a Dice loss instead of cross-entropy?</summary>

**When the classes of interest are small, as in medical images or thin structures.**

- Cross-entropy averages over pixels, so a missed small object barely changes it: in this note's example, missing a 16-pixel object in a 1,024-pixel image gives a mean CE of only 0.08.
- The Dice loss is computed per class on the overlap, so the same miss gives a loss of 0.99.
- Dice gradients are noisy when a class has few pixels, so the two losses are usually added.
- Weighting rare classes in the cross-entropy, or the focal loss, are other options.

</details>

<details markdown="1">
<summary>Why does Mask R-CNN predict one sigmoid mask per class, and why only 28 by 28?</summary>

**Separate sigmoid masks let the box head decide the class and the mask branch only the shape.**

- In training, only the mask of the true class receives a loss: binary cross-entropy averaged over its pixels. At inference, the mask of the class predicted by the box head is used.
- A softmax over classes at each pixel makes the classes compete; the paper measured a mask AP of 24.8 with it against 30.3 with sigmoids.
- The mask is drawn relative to the box, which already gives the position and size, so $28 \times 28$ is enough for the shape and keeps the branch cheap. Large objects get coarse boundaries after resizing.

</details>

<details markdown="1">
<summary>How is mIoU computed, and why over the whole dataset rather than per image?</summary>

**Add the confusion matrices of all images, compute TP / (TP + FP + FN) for each class, and average over classes.**

- TP is the diagonal entry of the class, FN the rest of its row and FP the rest of its column.
- Per-image IoUs would weight an image in which a class covers two pixels as much as one in which it covers half the image, and are undefined for classes absent from an image.
- Every class counts equally in the mean, so rare classes such as pedestrians matter as much as road; pixel accuracy, by contrast, is dominated by large classes.

</details>

<details markdown="1">
<summary>How does Mask2Former turn segmentation into set prediction?</summary>

**A fixed number of queries each predict a class and a mask, and training matches them to the true segments.**

- Each mask is the sigmoid of the dot product of the query's embedding with every pixel's embedding from a pixel decoder.
- Queries are matched one to one to the true segments with the Hungarian algorithm, as in DETR; unmatched queries learn "no object".
- The same network does semantic, instance and panoptic segmentation, because each is a set of masks with classes; only the training labels differ.

</details>

<details markdown="1">
<summary>How does SAM work, and why does it output three masks?</summary>

**A heavy image encoder runs once per image, and a light decoder turns each prompt into masks.**

- A ViT encodes the image into a $64 \times 64$ embedding. Points, boxes or masks are encoded as tokens, and a two-layer transformer decoder combines them with the embedding in about 50 ms on a CPU, so many prompts can be tried interactively.
- One point is ambiguous: it may mean a part, an object or a group. SAM predicts three masks with a predicted IoU each, and in training only the best of the three receives the loss.
- SAM gives no classes; for named objects it is combined with an open-vocabulary detector such as Grounding DINO.

</details>

<details markdown="1">
<summary>Which segmentation approach would you use for robot grasping?</summary>

**Instance masks, because the grasp planner needs each object's outline separately.**

- For a fixed set of known objects: a trained instance segmentation network such as Mask R-CNN, or a real-time one such as YOLACT or a YOLO segmentation model.
- For objects named in instructions or never seen in training: Grounding DINO for boxes and SAM for masks, accepting a lower speed.
- The mask selects the object's points in the depth image, from which grasp poses are computed.
- For support surfaces and free space, a semantic network is enough.

</details>

## References

- [Long et al., *Fully Convolutional Networks for Semantic Segmentation*](https://arxiv.org/abs/1411.4038) (2015): FCN.
- [Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*](https://arxiv.org/abs/1505.04597) (2015).
- [Badrinarayanan et al., *SegNet*](https://arxiv.org/abs/1511.00561) (2017): max unpooling.
- [Milletari et al., *V-Net*](https://arxiv.org/abs/1606.04797) (2016): the Dice loss.
- [Chen et al., *Rethinking Atrous Convolution for Semantic Image Segmentation*](https://arxiv.org/abs/1706.05587) (2017): DeepLabv3 and ASPP.
- [Chen et al., *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation*](https://arxiv.org/abs/1802.02611) (2018): DeepLabv3+.
- [He et al., *Mask R-CNN*](https://arxiv.org/abs/1703.06870) (2017).
- [Kirillov et al., *Panoptic Segmentation*](https://arxiv.org/abs/1801.00868) (2019): the task and PQ.
- [Bolya et al., *YOLACT: Real-time Instance Segmentation*](https://arxiv.org/abs/1904.02689) (2019).
- [Cheng et al., *Masked-attention Mask Transformer for Universal Image Segmentation*](https://arxiv.org/abs/2112.01527) (2022): Mask2Former.
- [Kirillov et al., *Segment Anything*](https://arxiv.org/abs/2304.02643) (2023): SAM.
- [Ravi et al., *SAM 2: Segment Anything in Images and Videos*](https://arxiv.org/abs/2408.00714) (2024).
