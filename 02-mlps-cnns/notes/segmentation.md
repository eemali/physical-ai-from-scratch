# Segmentation

**Phase:** 2 · **Code:** [`segmentation.py`](../code/segmentation.py) · **Related:** [object detection](object-detection.md), [convolutions](convolutions.md), [CNN architectures](cnn-architectures.md)

> [!NOTE]
> A segmentation network labels every pixel of an image. This note covers the three kinds of segmentation, the building blocks that recover full resolution (upsampling, skip connections, dilated convolutions and ASPP), the semantic networks built from them (FCN, U-Net and DeepLab), instance masks with Mask R-CNN, transformer and promptable segmentation with Mask2Former and SAM, and the losses and metrics: cross-entropy and Dice, mIoU, mask AP and panoptic quality.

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

**"Things" are countable objects; "stuff" is amorphous (shapeless) regions.**

Cars, people and cups are things, and each gets its own id. Road, sky and grass are stuff, labelled by class only. The distinction comes from the panoptic task.

**The core difficulty: recognizing a region needs context, which needs low resolution, but its boundary needs high resolution.**

A classification backbone halves the resolution five times, which gives each feature a receptive field large enough to see a whole object and its surroundings. But a $512 \times 512$ image then becomes a $16 \times 16$ map, in which each cell covers a $32 \times 32$ block of pixels. A class predicted per cell can only say "this block is mostly car". It can't say where inside the block the car's edge lies, so the boundaries come out blocky.

| Need | Requires | Plain backbone gives |
| --- | --- | --- |
| What the region is | Context: a large receptive field | Yes, from downsampling by 32 |
| Where its boundary is | Resolution: features at or near pixel level | No, one value per $32 \times 32$ block |

Segmentation networks get both. Section 2 gives the building blocks: upsampling and skip connections recover the lost resolution, and dilated convolutions avoid losing it. Sections 3 to 5 combine these blocks into networks.

### 2. Building blocks

**Per-pixel classifier.** A $1 \times 1$ convolution on the last feature map gives $K$ class scores at every position, and the loss is cross-entropy at every pixel. This was the idea of the fully convolutional network (FCN): with only convolutions, the network accepts any image size.

**Upsampling.** The decoder brings the low-resolution maps back to the image size:

| Upsampling | How | Notes |
| --- | --- | --- |
| Bilinear interpolation | Fixed weights from the four nearest values | No parameters; usually followed by a convolution |
| Transposed convolution | Learned weights; each input writes a weighted copy of the kernel into the output | Can produce checkerboard patterns where copies overlap unevenly |
| Max unpooling | Puts each value back where the encoder's max pooling found it | SegNet; needs the pooling indices |

**Skip connections.** Upsampling alone gives blurred, blocky boundaries, because the detail was lost in the encoder. Skips bring in the encoder's map of the same resolution, which still has the exact edges:

| Combine by | How | Used by | Trade-off |
| --- | --- | --- | --- |
| Addition | Add the upsampled map and the encoder map (after a $1 \times 1$ convolution to match channels) | FCN, FPN | Cheap; the two maps are mixed before any layer can weigh them |
| Concatenation | Stack the two maps' channels, then convolve | U-Net, DeepLabv3+ | The next convolution learns how to combine them; more channels |

**Dilated convolutions and output stride.** Instead of recovering the resolution, a network can avoid losing it: the last one or two stages of the backbone drop their stride and use dilation 2 or 4, so the receptive field grows as if they still downsampled. The ratio of image size to feature-map size is the output stride.

| Output stride | Map for a $512 \times 512$ image | Cost | Accuracy |
| --- | --- | --- | --- |
| 32 (plain backbone) | $16 \times 16$ | 1× | Blurred boundaries |
| 16 | $32 \times 32$ | Last stage on 4× more positions | Common default |
| 8 | $64 \times 64$ | Last two stages on 4× and 16× more positions | Best, but slow and memory-heavy |

**ASPP.** Atrous spatial pyramid pooling looks at the same map at several scales in parallel, so objects of different sizes are each covered by some branch:

![DeepLab's ASPP: four convolutions with different dilations and a global pooling branch, concatenated](../assets/aspp.png)

Each branch is a convolution with 256 filters, so each outputs $256 \times 32 \times 32$ for a $512 \times 512$ image:

| Branch | Extra region each branch adds (output stride 16) | Good for |
| --- | --- | --- |
| $1 \times 1$ convolution | None: one position, a $16 \times 16$ block | Small objects, local detail |
| $3 \times 3$, dilation 6 | 13 positions: about 208 pixels | Medium objects |
| $3 \times 3$, dilation 12 | 25 positions: about 400 pixels | Large objects |
| $3 \times 3$, dilation 18 | 37 positions: about 592 pixels | Very large objects and their surroundings |
| Image pooling | The whole image | Global context, such as the type of scene |

Each position already carries the backbone's receptive field of hundreds of pixels; the branches add their reach on top of it.

The five outputs are concatenated into 1280 channels, and a $1 \times 1$ convolution mixes them back to 256: this is where the network learns which scales matter at each position.

**The image-pooling branch replaces very large dilations.** At dilation 18 on a $32 \times 32$ map, most of the kernel's taps fall into the zero padding, so near the border it acts like a $1 \times 1$ convolution. Global average pooling gives the image-level context directly.

**At output stride 8, the dilation rates double from 6, 12 and 18 to 12, 24 and 36.** Each position then covers 8 pixels instead of 16, so the same rates would reach only half as far in the image; doubling them keeps the regions the same.

### 3. Semantic segmentation networks

| Network | Year | Added | Recovers resolution by |
| --- | --- | --- | --- |
| FCN | 2015 | Classification CNN made fully convolutional; per-pixel loss | Upsampling and adding scores from strides 16 and 8 (FCN-8s) |
| U-Net | 2015 | Symmetric encoder and decoder; concatenated skips at every level | A full decoder |
| SegNet | 2015 | Decoder upsamples with the encoder's pooling indices | Max unpooling |
| DeepLabv3 | 2017 | Dilated backbone and ASPP | Not losing it: output stride 16 or 8 |
| DeepLabv3+ | 2018 | A light decoder on top of DeepLabv3 | Dilation plus one stride-4 skip |

#### FCN

**FCN's three versions share the encoder and differ only in how many skips the decoder adds.**

![FCN: the VGG-16 encoder and one decoder; FCN-32s exits after the score layer, FCN-16s after the pool4 skip, FCN-8s after the pool3 skip](../assets/fcn.png)

VGG-16's fully connected layers become convolutions with the same weights:

| Layer | In VGG-16 (for a $224 \times 224$ image) | In FCN |
| --- | --- | --- |
| fc6 | Fully connected: pool5's $512 \times 7 \times 7$ map flattened to 25,088 inputs, 4096 outputs | $7 \times 7$ convolution: 4096 filters of $512 \times 7 \times 7$ |
| fc7 | Fully connected: 4096 inputs, 4096 outputs | $1 \times 1$ convolution: 4096 filters of $4096 \times 1 \times 1$ |
| fc8 | Fully connected: 4096 inputs, 1000 ImageNet classes | Replaced by the score layer: $1 \times 1$ convolution with $K$ filters |

Each row of fc6's $4096 \times 25{,}088$ weight matrix is reshaped into one $512 \times 7 \times 7$ filter. On a $7 \times 7$ map, the convolution fits in exactly one place and gives the same 4096 outputs as the fully connected layer; on a larger map, it slides and gives one output per $7 \times 7$ window.

The skips add class scores, not features: each finer stage is first reduced to $K$ channels by a $1 \times 1$ convolution. The ×2 upsamplings are transposed convolutions initialized to bilinear interpolation. On VOC 2011 val, the mIoU rises from 59.4 (32s) to 62.4 (16s) but only to 62.7 (8s): each finer skip helps less, which motivated full decoders (U-Net) and dilated backbones (DeepLab).

#### U-Net

**U-Net copies each encoder map to the decoder level of the same size.**

![U-Net as in the paper: a 572 by 572 input tile, unpadded 3 by 3 convolutions, cropped skips, and a 388 by 388 output with 2 classes](../assets/unet-paper.png)

**The paper uses unpadded convolutions, so the output is smaller than the input.**

Each $3 \times 3$ convolution trims 1 pixel per side, so a $572 \times 572$ input tile gives a $388 \times 388$ output. The encoder maps are larger than the decoder maps they are concatenated with, so each skip copies only their centre. Upsampling is a $2 \times 2$ transposed convolution with stride 2, which doubles the size and halves the channels. The network has 23 convolution layers: 10 in the encoder, and 4 up-convolutions, 8 convolutions and the final $1 \times 1$ in the decoder.

**Overlap-tile strategy:** because the output is smaller than the input, large images are segmented tile by tile. Each $388 \times 388$ output tile needs a $572 \times 572$ input tile around it, and at the image border, the missing context is filled by mirroring the image.

**Weighted loss:** the pixels on the thin borders between touching cells get a large weight in the cross-entropy, so the network learns to separate touching objects.

**Most implementations today pad the $3 \times 3$ convolutions instead,** so every map keeps its size, the skips need no cropping, and the output has the same size as the input; they usually also add batch norm. The U-Net in the code is of this kind.

**Example:** U-Net has about 31 million parameters (31,031,810 in the code; padding does not change the count). It was trained on about 30 microscopy images, with heavy augmentation. U-Net is still the default for medical images, and a U-Net is the denoising network of many image diffusion models.

#### SegNet

**SegNet's decoder upsamples with the encoder's max-pooling indices instead of copying feature maps.**

![SegNet: a VGG-16 encoder, a mirrored decoder that unpools with the stored max-pooling indices, and a 4 by 4 example of pooling and unpooling](../assets/segnet.png)

**Encoder:** the 13 convolution layers of VGG-16, each a $3 \times 3$ convolution with batch norm and ReLU. Each of the 5 stages ends with $2 \times 2$ max pooling with stride 2, which also stores where each maximum came from. Dropping VGG-16's fully connected layers cuts the encoder from 134 million to 14.7 million parameters.

**Decoder:** a mirror of the encoder. Each stage unpools with the indices of the matching encoder stage, which gives a sparse map with each value at its maximum's position and zeros elsewhere; $3 \times 3$ convolutions then fill in the zeros. A per-pixel softmax classifier ends the network.

**Only the indices travel across:** 2 bits per $2 \times 2$ window, instead of whole feature maps. This keeps memory low at inference, which was SegNet's goal for road scenes, and the unpooling itself has no parameters.

| | FCN | U-Net | SegNet |
| --- | --- | --- | --- |
| What crosses from encoder to decoder | Class scores of pool3 and pool4 | Whole feature maps | Max-pooling indices |
| Combined by | Addition | Concatenation | Unpooling at the stored positions |
| Upsampling | Transposed convolution | Transposed convolution | Max unpooling, no parameters |
| Memory for the skips | Small | Large | Very small |

#### DeepLabv3 and DeepLabv3+

**DeepLabv3+ combines DeepLab's context with U-Net's sharp boundaries.**

![DeepLabv3 and DeepLabv3+: an encoder of a dilated backbone and ASPP, and a decoder that adds stride-4 features; DeepLabv3 stops after the encoder](../assets/deeplab.png)

**DeepLabv3 is the encoder alone:** a backbone whose last stage is dilated to keep output stride 16, then ASPP and a $1 \times 1$ convolution, as in section 2. Its $32 \times 32$ scores are upsampled by 16 in one step, which blurs boundaries and thin structures.

**DeepLabv3+ adds a light decoder:** it upsamples the encoder output by 4, concatenates the backbone's stride-4 features, refines them with two $3 \times 3$ convolutions, and upsamples by 4 again. The stride-4 features bring back the detail that output stride 16 lost.

**The stride-4 features are reduced to 48 channels first,** so that their 256 channels of low-level detail do not outweigh the 256 channels of context from the encoder.

### 4. Instance segmentation

**Instance segmentation gives one mask per detected object; the methods differ in how the masks are produced.**

| Method | Year | Masks from | Needs boxes? | Strength |
| --- | --- | --- | --- | --- |
| Mask R-CNN | 2017 | A small network on each box's RoIAlign crop | Yes | Accurate; the standard baseline |
| YOLACT | 2019 | Whole-image prototype masks, combined with coefficients for each detection | Yes, for cropping | Real time |
| SOLO | 2020 | One mask channel for each grid cell that holds an object's centre | No | No boxes and no crops |

#### Mask R-CNN

**Mask R-CNN adds a mask branch to Faster R-CNN.**

![Mask R-CNN's heads: the box head and the mask head on RoIAlign crops of the FPN features, and the mask of the predicted class pasted into its box](../assets/mask-rcnn.png)

| Step | Operation | Output |
| --- | --- | --- |
| 1. Backbone and FPN | ResNet with a feature pyramid, as in [object detection](object-detection.md) | Maps at strides 4 to 64 |
| 2. RPN | Proposals from anchors | About 1,000 boxes |
| 3. Box head | RoIAlign to $7 \times 7$, then class scores and box offsets | $K + 1$ scores and $4K$ offsets per box |
| 4. Mask branch | RoIAlign to $14 \times 14$, then a small fully convolutional network | $K$ masks of $28 \times 28$ per box |
| 5. Paste | The mask of the predicted class is resized to its box, thresholded at 0.5, and placed at the box's position in an empty image | One binary mask of the image's size per detection: the object inside its box, zeros elsewhere |

| | Training | Inference |
| --- | --- | --- |
| Boxes the mask branch sees | Positive proposals | The top 100 detections after NMS |
| Which mask is used | The mask of the box's true class | The mask of the class from the box head |
| Target | The object's mask cropped to the box and resized to $28 \times 28$ | None |
| Loss | Mean binary cross-entropy over the $28 \times 28$ pixels of that mask only | None |

**The masks of the classes do not compete.**

A softmax across classes at every pixel would make the mask branch also decide the class. With one sigmoid mask per class, the box head decides the class and the mask branch only decides the shape. In the Mask R-CNN paper, this gave a mask AP of 30.3 against 24.8 with a softmax.

**A $28 \times 28$ mask is enough because it is drawn relative to the box.**

The box already gives the position and size, so the mask only describes the shape inside it. It is cheap to predict for 100 detections, but the boundaries of large objects are coarse after resizing.

#### YOLACT

**YOLACT builds every mask from the same small set of whole-image prototype masks.**

![YOLACT: a protonet gives prototype masks for the whole image, a prediction head gives mask coefficients for every detection, and each mask is the combination of the prototypes, cropped to its box](../assets/yolact.png)

| Step | Operation | Output for a $550 \times 550$ image |
| --- | --- | --- |
| 1. Backbone and FPN | ResNet-101 with a feature pyramid | Levels P3 to P7, 256 channels, from $69 \times 69$ down to $5 \times 5$ |
| 2. Protonet | A small fully convolutional network on P3, upsampled ×2 | $k = 32$ prototype masks of $138 \times 138$, shared by all detections |
| 3. Prediction head | On every level, for each of 3 anchors per position: class scores, box offsets and $k$ mask coefficients | 19,248 anchors, each with 81 scores, 4 offsets and 32 coefficients |
| 4. NMS | Removes duplicates and keeps the best | At most 100 detections, each with 32 coefficients |
| 5. Assembly | Each detection's mask is a weighted sum of the prototypes, then a sigmoid | One $138 \times 138$ mask per detection |
| 6. Crop and threshold | Zero outside the detection's box, upsample to the image, threshold at 0.5 | One binary $550 \times 550$ mask per detection |

**Each mask is a weighted sum of the prototypes:** $M = \sigma\left(\sum_{j=1}^{k} c_j \text{proto}_j\right)$, where $c_j$ is the detection's $j$-th coefficient, between −1 and 1, so a prototype can be added or subtracted.

**Example:** in the figure, proto 1 covers both discs, proto 2 the square and proto 3 the sky. The left disc's coefficients $[1 \ {-1} \ {-1} \ 0]^\top$ add proto 1 and subtract protos 2 and 3, which leaves both discs; the crop to the left disc's box keeps only that disc.

**Why it is fast:** the prototypes are computed once per image, and a detection's own mask information is just its 32 coefficients, predicted with its box. Its mask then costs only one weighted sum of the prototypes, with no network per box as in Mask R-CNN. YOLACT runs at about 30 frames per second, at a mask AP of 29.8 against about 36 for Mask R-CNN.

**In practice:** the YOLO segmentation models (YOLOv5-seg, YOLOv8-seg and later) use the same design: 32 prototypes, 32 mask coefficients per detection, and a crop to the box.

### 5. Transformer and promptable segmentation

**Transformer segmenters predict a set of masks with learned queries, as DETR does for boxes; promptable segmenters mask whatever a prompt points at.**

| Model | Year | Input | Output | Classes |
| --- | --- | --- | --- | --- |
| Mask2Former | 2022 | Image | $N$ masks, each with a class; semantic, instance or panoptic | Fixed in training |
| SAM | 2023 | Image and a prompt: points, a box or a mask | 3 masks with a predicted IoU each | None |
| SAM 2 | 2024 | Video and a prompt on one frame | The object's mask in every frame | None |
| Grounding DINO + SAM | 2023 | Image and a text prompt | A mask for each named object | Any, from text |

#### Mask2Former

**Mask2Former treats every kind of segmentation as a set of masks, each with a class.**

![Mask2Former: a backbone, a pixel decoder giving multi-scale features and per-pixel embeddings, and a transformer decoder whose queries each predict a class and a mask](../assets/mask2former.png)

| Step | Operation | Output for a $512 \times 512$ image |
| --- | --- | --- |
| 1. Backbone | ResNet-50 or Swin | C2: $256 \times 128^2$ to C5: $2048 \times 16^2$ |
| 2. Pixel decoder | C3 to C5 reduced to 256 channels; 6 layers of multi-scale deformable attention over their 5,376 tokens | Maps at 1/32, 1/16 and 1/8: $256 \times 16^2$, $256 \times 32^2$, $256 \times 64^2$ |
| 3. Per-pixel embeddings | The 1/8 map upsampled ×2 and added to C2 (after a $1 \times 1$ convolution), then $3 \times 3$ and $1 \times 1$ convolutions | $E$: $256 \times 128^2$ |
| 4. Transformer decoder | 100 learned queries through 9 layers: masked cross-attention to one scale, self-attention, feed-forward | $100 \times 256$ |
| 5. Heads | Class: linear; mask: MLP, then a dot product with $E$ | $100 \times (K + 1)$ classes and $100 \times 128^2$ masks |
| 6. Output | Classes and masks combined for the task, upsampled ×4 | A semantic, instance or panoptic result, $512 \times 512$ |

**A mask is the dot product of a query's mask embedding with every pixel's embedding.**

Each query's 256-dimensional embedding $\mathbf{e}_q$ acts as a template: the mask logit at pixel $(i, j)$ is $m_q(i, j) = \mathbf{e}_q^\top \mathbf{E}(i, j)$, so the mask covers the pixels whose embeddings point in a similar direction to the template (a positive dot product). This equals a $1 \times 1$ convolution on $E$ whose filter is made by the query.

**Example:** with 3 dimensions, if disc pixels have embeddings near $[2 \ 0 \ 1]^\top$ and sky pixels near $[-1 \ 2 \ 0]^\top$, the template $[1 \ {-1} \ 0]^\top$ gives logits 2 and −3, so sigmoids of 0.88 and 0.05: the disc is in the mask and the sky is not.

**Each decoder layer reads one scale, in turn.**

Layers 1 to 9 attend to 1/32, 1/16 and 1/8, three times over (256, 1,024 and 4,096 tokens): coarse scales give context cheaply, fine ones add detail. Cross-attention comes before self-attention, because the learned queries hold no image information at the start.

**Masked attention lets each query look only at its own segment.**

The previous layer's masks are resized to the layer's scale and thresholded at 0.5; tokens outside a query's mask get $-\infty$ before the softmax, so they receive zero weight. This is the main change from MaskFormer: training converges in about 50 epochs on COCO, and a small object's few tokens are no longer outweighed by the many background tokens in the softmax.

**Example:** at a 1/16 layer, a query for a disc attends to about 30 of the 1,024 tokens, those inside its mask, instead of all of them.

**The heads run after every layer, with shared weights.**

Their masks give the next layer's attention mask, and in training every layer's prediction is matched and supervised separately (deep supervision). Only the last layer's output is the result.

**Training:** the 100 predictions are matched one-to-one to the true segments with the Hungarian algorithm, as in DETR. The losses are cross-entropy for the class (weight 2, with "no object" down-weighted to 0.1), and binary cross-entropy (weight 5) and Dice (weight 5) for the mask, computed on about 12,544 sampled points per mask.

**One network does all three tasks; only the training labels and the output step change.**

| Task | Each query covers | The result is formed by |
| --- | --- | --- |
| Semantic | One class | For each pixel and class, the sum over queries of class probability × mask probability; each pixel takes the highest class |
| Instance | One object | The top 100 (query, class) pairs; masks thresholded at 0.5 |
| Panoptic | One thing or one stuff region | Queries with a confident class; each pixel goes to the query with the highest score × mask probability |

<details markdown="1">
<summary>The three outputs as formulas</summary>

With $p_q(k)$ the probability of class $k$ for query $q$ and $m_q(i, j)$ its mask probability at pixel $(i, j)$:

**Semantic:** every query votes for every class at every pixel.

$$\hat{y}(i, j) = \arg\max_{k \in \lbrace 1, \dots, K \rbrace} \sum_{q=1}^{N} p_q(k) m_q(i, j)$$

**Instance:** for each of the top 100 pairs $(q, k) \in \mathcal{T}$ by $p_q(k)$, the mask is $M_q = \mathbb{1}[m_q > 0.5]$ and the score is

$$s_{q,k} = p_q(k) \cdot \frac{\sum_{i,j} m_q(i, j) M_q(i, j)}{\sum_{i,j} M_q(i, j)}$$

The output is the set of up to 100 instances $\lbrace (k, M_q, s_{q,k}) : (q, k) \in \mathcal{T} \rbrace$: a class, a binary mask and a score each; masks may overlap.

**Panoptic:** among the confident queries $\mathcal{Q} = \lbrace q : c_q \ne \varnothing, \ s_q > 0.8 \rbrace$, with $c_q = \arg\max_k p_q(k)$ and $s_q = p_q(c_q)$, every pixel goes to

$$q^\star(i, j) = \arg\max_{q \in \mathcal{Q}} s_q m_q(i, j)$$

and each query's segment is the set of pixels it wins where its own mask is above 0.5:

$$R_q = \lbrace (i, j) : q^\star(i, j) = q, \ m_q(i, j) > 0.5 \rbrace$$

A segment is kept only if it retains at least 80% of the query's own mask:

$$\frac{|R_q|}{\left|\lbrace (i, j) : m_q(i, j) > 0.5 \rbrace\right|} \ge 0.8$$

The output is a map in which every pixel belongs to at most one segment: each thing query keeps its own segment and id, and the segments of the same stuff class are merged, $R_c = \bigcup_{q : c_q = c} R_q$.

</details>

#### SAM

**The Segment Anything Model (SAM) segments whatever a prompt points at, without classes.**

![SAM: a heavy image encoder runs once per image; a prompt encoder turns points, boxes and masks into tokens; a two-way transformer decoder gives four masks by dot products and predicts their IoUs](../assets/sam.png)

| Step | Operation | Runs | Output for a $1024 \times 1024$ image |
| --- | --- | --- | --- |
| 1. Image encoder | ViT-H (632 million parameters), pretrained as a masked autoencoder: $16 \times 16$ patches; 32 blocks, mostly windowed attention for speed, with every 8th block global for whole-image context; a neck to 256 channels | Once per image, about 0.15 s on an A100 | Image embedding: $256 \times 64 \times 64$ |
| 2. Prompt encoder | Points and boxes become tokens; an optional rough mask becomes a dense map | Once per prompt | $n \times 256$ tokens; $256 \times 64 \times 64$, added to the image embedding |
| 3. Mask decoder | A two-way transformer on the tokens and the 4,096 image tokens, then upsampling and dot products | Once per prompt, about 50 ms on a CPU | 4 masks of $256 \times 256$ and 4 predicted IoUs |
| 4. Output | 3 masks for one ambiguous prompt, 1 for several prompts; upsampled to the image and thresholded at 0 | | Binary masks at the image size |

**Prompts become 256-dimensional tokens.**

A point is a positional encoding of its $(x, y)$ plus a learned "foreground" or "background" embedding; a box is two such tokens, one per corner. A rough mask, such as the previous prediction, is downsampled by convolutions to $256 \times 64 \times 64$ and added to the image embedding.

**The decoder's attention is two-way.**

Five learned output tokens (4 mask tokens and an IoU token) join the prompt tokens. In each of its 2 layers, the tokens attend to each other, then to the image; then every image position attends back to the tokens, so the image embedding itself is updated for the prompt.

**Masks are made by dot products, as in Mask2Former.**

The image embedding is upsampled to $32 \times 256 \times 256$. Each mask token becomes a 32-dimensional template through its own MLP, and its dot product with every pixel gives that mask. The IoU token predicts each mask's IoU.

**SAM outputs three masks because a prompt is ambiguous.**

A point on a person's shirt could mean the shirt, the person, or the whole group. SAM predicts three masks, roughly a part, a larger part and the whole object, and the loss is taken on the best of the three only. The predicted IoU ranks them.

**Training simulates a user.**

Each mask gets 11 rounds of prompts: a random point or box first, then points in the error region of the last prediction, which is also fed back as the mask prompt. The losses are a focal loss and a Dice loss (weighted 20 to 1) on the best of the three masks, and a mean squared error on the predicted IoU.

**SAM was trained on 1.1 billion masks over 11 million images, collected with the model in the loop.**

Annotators first corrected SAM's masks; later, SAM labelled images automatically. It has no class labels, so on its own it cannot say what the mask is.

**Limits:** no classes; thin structures and fine boundaries are weaker; and the encoder is too heavy for many real-time robots, so lighter versions such as MobileSAM and EfficientSAM replace it with a small encoder.

**SAM 2 (2024) extends SAM to video.** It stores the features and masks of earlier frames in a memory, and each new frame attends to that memory, so an object prompted once is tracked through the video.

#### Open-vocabulary segmentation: Grounding DINO + SAM

**Grounding DINO finds the objects named in a text prompt; SAM turns each of its boxes into a mask.**

![Grounding DINO turns an image and a text prompt into boxes with phrase labels, and SAM turns each box into a mask](../assets/grounded-sam.png)

Grounding DINO is a DETR-style detector that reads the text with a language model and matches its queries to phrases instead of to fixed classes, so it detects any object a phrase describes. Each detected box is then given to SAM as a box prompt.

**In practice:** a robot can segment the objects named in an instruction, such as "the red cup", without being trained on them, at the cost of running two large models.

**The families compared:**

| | U-Net, DeepLab | Mask R-CNN | Mask2Former | SAM |
| --- | --- | --- | --- | --- |
| Output | A class per pixel | A mask and class per object | Masks with classes, for any of the three tasks | Masks for a prompt, no classes |
| Classes | Fixed in training | Fixed in training | Fixed in training | None; any object a prompt points at |
| Speed | Real time with a light encoder | Moderate | Slower | Heavy encoder once, fast decoder per prompt |
| Typical use | Drivable area, medical images | Grasping known objects | Best accuracy, panoptic | Labelling, objects never seen in training |

### 6. Training and evaluation

#### Losses

| Loss | Computes | Good for | Weakness |
| --- | --- | --- | --- |
| Cross-entropy | The mean of $-\log p$ of the true class over the labelled pixels | The default; smooth gradients at every pixel | Dominated by large classes |
| Weighted cross-entropy | The same, with each class's pixels weighted, for example by inverse frequency | Rare classes | Weights need tuning; can over-predict rare classes |
| Focal loss | Cross-entropy scaled by $(1 - p)^\gamma$, so easy pixels count less | Many easy background pixels | One more hyperparameter |
| Dice | One minus the overlap of predicted and true masks, per class | Small objects, class imbalance | Noisy gradients for classes with few pixels |
| Binary cross-entropy, per mask | Cross-entropy on one binary mask | Instance masks (Mask R-CNN; Mask2Former, with Dice) | The same imbalance as cross-entropy |

**The standard loss is cross-entropy averaged over the pixels that are not ignored.**

$$
L_{\text{CE}} = -\frac{1}{|\Omega|} \sum_{i \in \Omega} \log p_i(y_i)
$$

$\Omega$ is the set of labelled pixels and $p_i(y_i)$ the predicted probability of pixel $i$'s true class.

**Pixels with the ignore label, usually 255, are left out.** These are unlabelled regions and uncertain object borders, as in Pascal VOC; they count for neither the loss nor the metric.

**Rare classes can be weighted up.** Multiplying each pixel's loss by a weight for its class, such as the inverse of the class's frequency, keeps large classes from dominating.

**Cross-entropy is an average over pixels, so a small object barely affects it.**

![A 4 by 4 object in a 32 by 32 image: missing it changes the mean cross-entropy by 0.07 but the Dice loss by 0.7](../assets/ce-vs-dice.png)

**Example:** a $4 \times 4$ object in a $32 \times 32$ image covers 16 of the 1,024 pixels (1.6%). Compare two predictions that differ only on those 16 pixels; every background pixel gets an object probability of 0.01 in both:

| Prediction | Object probability on the object's pixels | Mean cross-entropy |
| --- | --- | --- |
| Object missed | 0.01 | 0.082 |
| Object found | 0.9 | 0.012 |

Missing the object puts a large loss on its 16 pixels, but the mean spreads that loss over all 1,024 pixels, so the cross-entropy rises by only 0.07.

**The Dice loss measures the overlap of the predicted and true masks of each class, whatever their size.**

$$
L_{\text{Dice}} = 1 - \frac{2 \sum_i p_i g_i}{\sum_i p_i + \sum_i g_i}
$$

$p_i$ is the predicted probability of the class at pixel $i$ and $g_i$ is 1 if the pixel belongs to it. The fraction is a soft version of the Dice coefficient $2|A \cap B| / (|A| + |B|)$, which is related to IoU by $\text{Dice} = 2 \cdot \text{IoU} / (1 + \text{IoU})$. In the example, the Dice loss is 0.99 for the missed object and 0.29 for the found one.

**In practice, cross-entropy and Dice are often added.**

The Dice loss treats every class equally, but its gradient is noisy when a class has few pixels. Cross-entropy gives smooth gradients for every pixel. The sum is the usual choice for medical images and other tasks with small structures, and Mask2Former uses it for its masks.

**The focal loss is another answer to imbalance:** it scales each pixel's cross-entropy by $(1 - p)^\gamma$, so the many easy pixels count for little, as in the [object detection](object-detection.md) note.

#### Training recipe

**A typical recipe for semantic segmentation:**

| Part | Common choice | Why |
| --- | --- | --- |
| Backbone | Pretrained on ImageNet | Segmentation datasets are small |
| Augmentation | Random scaling (0.5 to 2), random crops, horizontal flips, colour jitter | Objects at many sizes; more variety from few images |
| Crop size | Large, for example $512 \times 512$ or $512 \times 1024$ | Context matters; the whole image rarely fits in memory |
| Optimizer and schedule | SGD with momentum (AdamW for transformers); "poly" schedule, $\text{lr} \cdot (1 - t / T)^{0.9}$ | Smooth decay to zero over training |
| Batch norm | Synchronized across GPUs | Large crops leave only a few images per GPU, too few for reliable batch statistics |
| Inference | Sliding windows on large images; optionally several scales and flips, averaged | Test-time augmentation adds 1 to 2 points of mIoU, at several times the cost |

#### Metrics

**Each task has its own main metric:**

| Metric | Task | Measures |
| --- | --- | --- |
| mIoU | Semantic | Average over classes of the per-class IoU, over the whole dataset |
| Dice / F1 | Semantic, medical | $2 \text{TP} / (2 \text{TP} + \text{FP} + \text{FN})$ per class |
| Mask AP | Instance | COCO's AP, with mask IoU in place of box IoU for matching |
| PQ | Panoptic | Segment quality times recognition quality |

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

**Mask AP is COCO's AP with masks in place of boxes.**

Predictions are matched to true objects by mask IoU, the overlap of the pixel sets, instead of box IoU, and AP is averaged over IoU thresholds from 0.5 to 0.95 as for boxes. Mask AP is usually lower than box AP for the same model, because matching pixel sets is stricter than matching rectangles.

**Panoptic quality multiplies how well matched segments overlap by how many are matched.**

$$
\text{PQ} = \underbrace{\frac{\sum_{(p, g) \in \text{TP}} \text{IoU}(p, g)}{|\text{TP}|}} _{\text{SQ}} \times \underbrace{\frac{|\text{TP}|}{|\text{TP}| + \frac{1}{2} |\text{FP}| + \frac{1}{2} |\text{FN}|}} _{\text{RQ}}
$$

A predicted and a true segment of the same class match when their IoU exceeds 0.5, which makes every match unique. SQ (segmentation quality) is the mean IoU of the matches, and RQ (recognition quality) is an F1 score of the matching. PQ is computed for each class and averaged.

**Example:** if two of the three objects in the figure of section 1 are segmented perfectly and the third is missed, SQ is 1, RQ is $2 / (2 + 0 + 0.5) = 0.8$, and PQ is 0.8.

### 7. In practice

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

The tests check mIoU against worked examples, including the one of section 6, that the dataset mIoU differs from the average of per-image mIoUs, the Dice loss and the cross-entropy example of section 6, the U-Net's output shape and parameter count, the pasted mask's position, and PQ when one object is missed.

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
