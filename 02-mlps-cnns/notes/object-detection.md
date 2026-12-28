# Object detection

**Phase:** 2 · **Code:** [`detection.py`](../code/detection.py) · **Related:** [CNN architectures](cnn-architectures.md), [convolutions](convolutions.md), [evaluation](../../01-classical-ml/notes/evaluation.md)

> [!NOTE]
> An object detector finds every object of interest in an image and returns, for each, a class, a box and a confidence score. This note covers how boxes are compared (IoU) and cleaned up (NMS), the building blocks that most detectors share (anchors and feature pyramids), the three families of detectors (two-stage, one-stage and transformer-based), and how detectors are trained and evaluated with mAP. A tiny detector trained in the code shows every step working.

## Introduction

- **Classification versus detection:** a classifier answers "what is in this image"; a detector answers "what is where", for any number of objects.
- **The output:** a list of boxes, each with a class and a score. The number of objects is not known in advance, which is what makes detection harder than classification.
- **Where it is used:** perception in autonomous driving, picking and manipulation in robotics, and as the first step of segmentation and tracking.

## Core

### 1. The task: boxes and IoU

**Box formats.** The same box can be written in three common ways, and mixing them up is a frequent bug:

| Format | Values | Used by |
| --- | --- | --- |
| Corners | $x_1, y_1, x_2, y_2$: top-left and bottom-right corners | PyTorch's box operations, Pascal VOC |
| Corner and size | $x_1, y_1, w, h$ | COCO annotation files |
| Center and size | $c_x, c_y, w, h$, often divided by the image size | YOLO, DETR |

**IoU.** Intersection over union measures how well two boxes overlap: the area they share divided by the area they cover together. It is 1 for identical boxes and 0 for boxes that do not touch.

$$
\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}
$$

![Two 4 by 4 boxes overlapping in a 2 by 2 square: IoU 4 / 28](../assets/iou.png)

**Example:** the boxes $A = [1 \enspace 1 \enspace 5 \enspace 5]^\top$ and $B = [3 \enspace 3 \enspace 7 \enspace 7]^\top$ each have area 16 and share a $2 \times 2$ square, so $\text{IoU} = 4 / (16 + 16 - 4) = 0.143$. Shifting a box by half its size in both directions brings IoU down to 1/7, and in one direction only to 1/3. IoU falls quickly with small misalignments, which is why a detection already counts as correct above an IoU of 0.5.

- **IoU is used in three places: matching predictions to objects in training, removing duplicates with NMS, and deciding correct detections in evaluation.**

#### Generalized IoU

To train boxes directly on their overlap, the loss $1 - \text{IoU}$ seems natural: it is 0 for a perfect box. But IoU is 0 for every pair of boxes that do not overlap, however far apart, which causes two problems:

- **No gradient:** if the predicted box doesn't touch the target, the loss doesn't change when the box moves, so its gradient is zero and the box never learns to move toward the target.
- **No ranking:** a nearly correct but disjoint box and a box on the other side of the image get the same loss.

The generalized IoU (GIoU) fixes both. With $C$ the smallest box enclosing $A$ and $B$, it subtracts the fraction of $C$ that neither box covers:

$$
\text{GIoU}(A, B) = \text{IoU}(A, B) - \frac{|C| - |A \cup B|}{|C|}
$$

![Three pairs of boxes with their smallest enclosing box: a close and a far pair that both have IoU 0 but different GIoU, and an overlapping pair](../assets/giou.png)

The two separate pairs both have IoU 0, but GIoU ranks the close pair, at −0.33, above the far pair, at −0.67. So as a loss, $1 - \text{GIoU}$ pulls a predicted box toward its target even before the two overlap.

| Property | GIoU |
| --- | --- |
| Range | $-1$ to 1: 1 for identical boxes, approaching $-1$ for small boxes far apart |
| Equal to IoU | whenever the union fills the enclosing box, for example when one box contains the other |
| Scale | unchanged when both boxes and their distance are enlarged by the same factor |
| Successors | DIoU adds the distance between the box centers; CIoU also adds the difference in aspect ratios |

### 2. Building blocks

**Anchors.** Predicting a box from scratch is hard, so many detectors start from a fixed set of reference boxes, the anchors, placed at every cell of a feature map in several sizes and aspect ratios. For each anchor, the network predicts whether it contains an object and how to adjust it into the object's box.

![Nine anchors of three sizes and three aspect ratios at one cell of an 8 by 8 feature map](../assets/anchors.png)

The adjustment is encoded relative to the anchor, so that the targets have a similar scale for small and large boxes. For an anchor with center $(x_a, y_a)$ and size $w_a \times h_a$ and a target box $(x, y, w, h)$:

$$
t_x = \frac{x - x_a}{w_a}, \qquad t_y = \frac{y - y_a}{h_a}, \qquad t_w = \log \frac{w}{w_a}, \qquad t_h = \log \frac{h}{h_a}
$$

At test time, the predicted offsets are turned back into a box by inverting the formulas:

$$
x = x_a + t_x w_a, \qquad y = y_a + t_y h_a, \qquad w = w_a e^{t_w}, \qquad h = h_a e^{t_h}
$$

**Example:** two anchors that need the same relative correction, a shift right by an eighth of the width and a width 25% larger, get identical targets, although the pixel corrections differ by a factor of 8:

| | Small anchor | Large anchor |
| --- | --- | --- |
| Anchor center, size | $(100, 100)$, $32 \times 32$ | $(300, 300)$, $256 \times 256$ |
| Target center, size | $(104, 100)$, $40 \times 32$ | $(332, 300)$, $320 \times 256$ |
| Correction in pixels | shift 4, width +8 | shift 32, width +64 |
| Encoded $(t_x, t_y, t_w, t_h)$ | $(0.125, 0, 0.223, 0)$ | $(0.125, 0, 0.223, 0)$ |

| Why encode relative to the anchor | Reason |
| --- | --- |
| One head for all sizes | the same kind of correction gives the same numbers on small and large anchors |
| A fair loss | an L1 loss on pixels would charge a 10% error on a large box 8 times more than on a small one, so training would neglect small objects |
| Logarithm for the size | doubling and halving give $+0.69$ and $-0.69$, and decoding with $e^{t}$ always gives a positive size |

**Non-maximum suppression (NMS).** A detector predicts many overlapping boxes for each object, because neighboring cells and anchors all see it. NMS keeps one box per object:

| Step | Action |
| --- | --- |
| 1 | Sort the boxes of one class by score |
| 2 | Keep the highest-scoring box |
| 3 | Compare every remaining box with the box just kept, and remove those whose IoU with it is above a threshold, usually 0.5 |
| 4 | Repeat from step 2 with the boxes that are left |

![The tiny detector's boxes for one image: 15 boxes before NMS and 2 after](../assets/nms.png)

**Example:** on the test images, the tiny detector produces 63.5 boxes per image with a score above 0.05, for an average of 2.05 objects. NMS reduces this to 7.0 boxes per image, and its mAP at IoU 0.5 (mean average precision, defined in section 6) rises from 0.70 to 1.00, because the duplicates had counted as false positives.

- **NMS fails in crowded scenes.**

    Two people standing close together overlap strongly, so NMS can remove the correct box of one of them as a duplicate of the other. Soft-NMS lowers the scores of overlapping boxes instead of removing them; transformer detectors avoid NMS entirely (section 5).

**Feature pyramid network (FPN).** Objects range from a few pixels to the whole image, but no single feature map suits all sizes: deep maps have strong features at low resolution, which loses small objects, and early maps have fine resolution but weak features. An FPN gives every resolution strong features by combining two paths, named after picturing the maps as a pyramid with the large maps at the bottom:

| Path | Direction | What it does |
| --- | --- | --- |
| Bottom-up | from C3 (stride 8) up to C5 (stride 32) | The backbone's ordinary forward pass: the resolution halves and the features get stronger at each level |
| Top-down | from P5 down to P3 | Each level is upsampled by 2 and added to the backbone map of the same resolution, which a $1 \times 1$ convolution, the lateral connection, first reduces to 256 channels |

$$
P_5 = \text{conv}_{1 \times 1}(C_5), \qquad P_4 = \text{conv}_{1 \times 1}(C_4) + \text{up}_2(P_5), \qquad P_3 = \text{conv}_{1 \times 1}(C_3) + \text{up}_2(P_4)
$$

![A feature pyramid network: backbone levels C3 to C5, top-down pyramid levels P3 to P5 with lateral connections, and one head with the same weights on each level](../assets/fpn.png)

**Example:** for ResNet-50 on a $224 \times 224$ image, C3, C4 and C5 have shapes $512 \times 28 \times 28$, $1024 \times 14 \times 14$ and $2048 \times 7 \times 7$, and P3, P4 and P5 have $256 \times 28 \times 28$, $256 \times 14 \times 14$ and $256 \times 7 \times 7$.

Small objects are detected on the fine levels and large ones on the coarse levels. One head, with the same weights, runs on every level; this works because all levels have 256 channels and similar features.

### 3. Two-stage detectors

Two-stage detectors split detection into two questions:

| Stage | Question | Output |
| --- | --- | --- |
| 1. Region proposals | Where might there be an object, of any class? | About 300 to 2,000 candidate boxes per image, cheap and approximate |
| 2. Per-region head | What is in each candidate, and where exactly is it? | A class and a refined box for each candidate |

The first stage only has to find everything that looks like an object, so it can be fast and generous. The second stage looks at each candidate individually, at a fixed resolution, so it can be accurate.

**How the design evolved:**

| Model | Year | What changed | Problem it solved | Remaining bottleneck |
| --- | --- | --- | --- | --- |
| R-CNN | 2014 | About 2,000 proposals from selective search, a classical algorithm that groups similar pixels; each region is cropped from the image, resized and passed through a CNN | Used deep features for detection for the first time | 2,000 CNN runs per image: about 47 seconds per image |
| Fast R-CNN | 2015 | The CNN runs once on the whole image; each proposal's features are cropped from this shared feature map with RoI pooling; one network outputs classes and boxes | Removed the repeated CNN runs | Selective search, about 2 seconds per image on a CPU |
| Faster R-CNN | 2015 | A region proposal network (RPN) on the shared feature map replaces selective search | Made the proposals part of the network, nearly free | The per-region head, run on every proposal |
| Mask R-CNN | 2017 | RoIAlign instead of RoI pooling, and a mask branch | Aligned crops; adds instance segmentation | |

**Faster R-CNN step by step**, for an $800 \times 800$ image and a ResNet backbone with a single feature map at stride 16:

![The Faster R-CNN pipeline with the tensor shape at each step](../assets/faster-rcnn.png)

| Step | What happens | Shape |
| --- | --- | --- |
| 1. Backbone | The CNN computes one feature map for the whole image | $1024 \times 50 \times 50$ |
| 2. RPN | A $3 \times 3$ convolution followed by two $1 \times 1$ convolutions predicts, at each of the $50 \times 50$ positions and for each of 9 anchors, an objectness score and 4 box offsets | $50 \cdot 50 \cdot 9 = 22{,}500$ anchors, each with a score and a refined box |
| 3. Proposals | The refined anchors are sorted by objectness; NMS with IoU 0.7 removes duplicates; the best ones are kept | About 300 to 2,000 proposals |
| 4. RoIAlign | Each proposal's region of the feature map is resampled to a fixed grid; the original paper used RoI pooling, and today's implementations use RoIAlign from Mask R-CNN | $1024 \times 7 \times 7$ per proposal |
| 5. Box head | For each proposal, a few layers output a softmax over $K$ classes plus background, and 4 box offsets for each class, relative to the proposal | $K + 1$ scores and $4K$ offsets per proposal |
| 6. Post-processing | Per-class NMS with IoU 0.5, keeping the best 100 boxes | Final detections |

Each box is refined twice: the RPN adjusts an anchor into a proposal, and the box head adjusts the proposal into the final box, with the same offset encoding both times.

**Training.** Both stages are trained together, with four losses added up:

| | RPN | Second stage |
| --- | --- | --- |
| Examples per image | 256 anchors, up to half of them positive | 512 proposals, up to a quarter of them positive |
| Positive | IoU above 0.7 with an object, or the best anchor for an object | IoU of at least 0.5 with an object |
| Negative | IoU below 0.3 | IoU below 0.5 |
| Classification loss | object or background, binary cross-entropy | $K$ classes or background, softmax cross-entropy |
| Box loss | smooth L1 on the offsets from the anchor, positives only | smooth L1 on the offsets from the proposal, for the true class, positives only |

Sampling a fixed share of positives is how two-stage detectors handle the imbalance between objects and background; one-stage detectors use the focal loss instead (section 4).

- **RoIAlign crops features without rounding.**

    ![RoI pooling rounds the proposal and its bins to whole feature cells; RoIAlign keeps exact bins and samples 4 points in each](../assets/roi-align.png)

    **Example:** a proposal from $x = 103$ to $x = 245$ pixels covers feature positions 6.44 to 15.31 at stride 16. RoI pooling rounds these to 6 and 15, shifting the region by 0.44 cells, about 7 pixels, and rounds again when it splits the region into 7 bins of 1.27 cells. RoIAlign keeps 6.44 to 15.31, splits it into 7 bins of exactly 1.27 cells, samples each bin at 4 points with bilinear interpolation, and averages them. The rounding errors matter most for small objects and for pixel-accurate masks.

- **Two stages are accurate but slower.**

    The second stage sees every candidate at the same resolution, refines each box a second time, and trains on balanced samples, which gives precise boxes. But it runs once per proposal, hundreds of times per image, so Faster R-CNN reaches about 5 images per second, against 45 for the first YOLO.

### 4. One-stage detectors

One-stage detectors skip the proposals and predict classes and boxes directly at every position of the feature maps. They are simpler and faster, and since RetinaNet they are as accurate as two-stage detectors.

![Two-stage and one-stage detector pipelines](../assets/detector-pipelines.png)

| Model | Year | What it predicts | Problem it solved | Remaining weakness |
| --- | --- | --- | --- | --- |
| YOLO | 2016 | A $7 \times 7$ grid on the image; each cell predicts 2 boxes with confidences and one set of class probabilities | Detection in a single pass, at 45 images per second | Coarse grid: small objects and objects close together are missed |
| SSD | 2016 | A score per class and box offsets for anchors on six feature maps of decreasing resolution | Objects of different sizes, each on a suitable resolution, at 59 images per second | The high-resolution maps come from early layers with weak features, so small objects remain hard |
| RetinaNet | 2017 | A score per class and box offsets for 9 anchors at every position of an FPN | Matched two-stage accuracy, with the FPN for small objects and the focal loss for the imbalance | Anchor sizes and thresholds must be tuned; slower than YOLO |
| FCOS, CenterNet | 2019 | Anchor-free: at every position, the distances to the four box sides (FCOS), or object centers as heatmap peaks with the box size (CenterNet) | Removed the anchors and their settings; CenterNet also needs no NMS | Assigning objects to positions still needs rules |
| YOLOv2 to YOLOv8 | 2017 to 2023 | Anchors from v2, three pyramid levels from v3, anchor-free heads from v8 | Real-time detection with accuracy close to the best detectors | |

**RetinaNet step by step**, for an $800 \times 800$ image and $K$ classes:

| Step | What happens | Shape |
| --- | --- | --- |
| 1. Backbone + FPN | ResNet-50 computes C3 to C5; the FPN turns them into P3 to P5, and two stride-2 convolutions add P6 and P7 for large objects | P3: $256 \times 100 \times 100$ down to P7: $256 \times 7 \times 7$ |
| 2. Dense head | On every level, with the same weights: a class subnetwork and a box subnetwork, each four $3 \times 3$ convolutions | per position: $9K$ class scores (sigmoid) and $9 \cdot 4$ box offsets |
| 3. Candidates | All anchors with a class score above 0.05, at most 1,000 per level | about 120,000 anchors in total, most of them background |
| 4. Post-processing | The candidates of all levels are merged; per-class NMS with IoU 0.5 keeps the best 100 boxes | final detections |

Unlike Faster R-CNN, there are no proposals and no crops: every anchor is classified directly, once, by the same convolutional head.

**The focal loss.** A one-stage detector evaluates around 100,000 anchors or positions per image, and almost all of them are easy background. With cross-entropy, their many small losses add up and dominate training. The focal loss scales the cross-entropy by $(1 - p_t)^\gamma$, where $p_t$ is the predicted probability of the true class:

$$
\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log p_t
$$

A well-classified example with $p_t = 0.9$ has its loss multiplied by $0.1^2 = 0.01$ for $\gamma = 2$, so training concentrates on the hard examples. RetinaNet uses $\gamma = 2$ and $\alpha = 0.25$, the weight of the positive class.

![Focal loss for several values of gamma against cross-entropy](../assets/focal-loss.png)

<details markdown="1">
<summary>Why easy negatives dominate cross-entropy, in numbers</summary>

Take 100,000 easy background positions with $p_t = 0.99$ and 100 hard object positions with $p_t = 0.5$, and leave out $\alpha$:

| | Easy negatives | Hard positives | Share of the easy negatives |
| --- | --- | --- | --- |
| Cross-entropy | $100{,}000 \cdot 0.01005 = 1005$ | $100 \cdot 0.693 = 69.3$ | 94% |
| Focal loss, $\gamma = 2$ | $100{,}000 \cdot 0.0001 \cdot 0.01005 = 0.10$ | $100 \cdot 0.25 \cdot 0.693 = 17.3$ | 0.6% |

With cross-entropy, the gradient is mostly about making easy background even more certain. With the focal loss, almost all of it comes from the hard examples. Two-stage detectors avoid the problem differently: the RPN removes most background, and the second stage samples a fixed ratio of positives and negatives.

</details>

**Example:** the tiny detector in the code is anchor-free like FCOS. At every cell of a stride-4 grid, it predicts a score for each class (squares and discs) and the distances from the cell center to the four sides of the box. Cells near an object's center are positives. It is trained with the focal loss for the scores and an L1 loss for the distances, starting from a score of 0.01 everywhere so that the many background cells do not dominate the first steps.

### 5. Transformer detectors

**DETR** treats detection as predicting a set. A CNN backbone and a transformer encoder process the image; a transformer decoder turns a fixed number $N$ of learned object queries, for example 100, into $N$ predictions, each a class and a box or "no object".

![The DETR pipeline: backbone, encoder, decoder with object queries, and Hungarian matching to the ground truth](../assets/detr.png)

**DETR step by step**, for an $800 \times 800$ image, $K$ classes and $N = 100$ queries:

| Step | What happens | Shape |
| --- | --- | --- |
| 1. Backbone | ResNet-50 computes its last feature map, at stride 32 | $2048 \times 25 \times 25$ |
| 2. Tokens | A $1 \times 1$ convolution reduces the channels, and the map is flattened into a sequence, with positional encodings added | 625 tokens of size 256 |
| 3. Encoder | Six transformer layers of self-attention among the 625 tokens, so every position can use the context of the whole image | 625 tokens of size 256 |
| 4. Decoder | Six transformer layers turn 100 learned object queries into 100 object descriptions: the queries attend to each other and to the encoder's tokens | 100 vectors of size 256 |
| 5. Heads | For each of the 100: a softmax over $K$ classes plus "no object", and a small network that outputs a box $(c_x, c_y, w, h)$, divided by the image size | 100 predictions |

At test time, the predictions classified as "no object" are dropped; there is no NMS.

- **Object queries are learned slots, each producing at most one object.**

    A query is a learned vector; through cross-attention, it gathers features from the part of the image it attends to. Because the queries also attend to each other, a query can see that another one already covers an object and predict "no object" instead. With 100 queries, DETR can detect at most 100 objects per image.

- **Hungarian matching assigns each object to exactly one prediction.**

    In training, a cost is computed for every pair of prediction and ground-truth object, from the class probability and the L1 and GIoU distances of the boxes. The Hungarian algorithm finds the one-to-one assignment with the lowest total cost; matched predictions learn their object, and all others learn "no object". Since duplicates are penalized, the model learns not to produce them, and no NMS or anchors are needed.

**Example:** three queries and two objects, a cat and a dog, with these matching costs (lower is better):

| | cat | dog |
| --- | --- | --- |
| Query 1 | 0.2 | 0.9 |
| Query 2 | 0.3 | 0.4 |
| Query 3 | 0.8 | 0.7 |

The one-to-one assignment with the lowest total is query 1 to the cat and query 2 to the dog, with a total of $0.2 + 0.4 = 0.6$; query 3 learns "no object". Query 2 is also close to the cat, but the cat already has a better match, so query 2 is trained to predict the dog.

**The loss.** For each matched pair, cross-entropy on the class plus the box losses; for each unmatched query, cross-entropy on "no object":

$$
L = \sum_{i=1}^{N} \Big[ -\log \hat{p} _{\sigma(i)}(c_i) + \mathbb{1} _{c_i \ne \varnothing} \big( \lambda _{L1} \lVert b_i - \hat{b} _{\sigma(i)} \rVert_1 + \lambda _{\text{GIoU}} (1 - \text{GIoU}(b_i, \hat{b} _{\sigma(i)})) \big) \Big]
$$

where $\sigma$ is the matching, $c_i$ and $b_i$ are the class and box of ground-truth object $i$, or "no object" $\varnothing$ for the padding up to $N$, and $\lambda _{L1} = 5$, $\lambda _{\text{GIoU}} = 2$. The "no object" class is down-weighted by a factor of 10, since most queries are unmatched. The same loss is also applied after every decoder layer, which helps training.

**How the design evolved:**

| Model | Year | What changed | Problem it solved |
| --- | --- | --- | --- |
| DETR | 2020 | Set prediction with object queries and Hungarian matching | Removed anchors and NMS; 42 AP on COCO, like Faster R-CNN, but needed about 500 epochs, ten times more, and was weak on small objects |
| Deformable DETR | 2020 | Each query attends to only a few sampled points, on several feature map levels | About ten times faster training and better small objects |
| RT-DETR | 2023 | An efficient encoder for multi-scale features | Real-time speed, 53 AP at 108 images per second on a T4 GPU, competitive with YOLO |
| OWL-ViT, Grounding DINO | 2022, 2023 | A vision-language model gives the classes as text | Open vocabulary: objects named at test time |

- **Open-vocabulary detectors find objects described by text.**

    OWL-ViT and Grounding DINO combine a detector with a vision-language model, so the classes are given as text prompts at test time, such as "red mug" or "screwdriver", instead of being fixed in training.

**The three families compared:**

| | Two-stage | One-stage | Transformer |
| --- | --- | --- | --- |
| Examples | Faster R-CNN, Mask R-CNN | YOLO, SSD, RetinaNet, FCOS | DETR, Deformable DETR, RT-DETR |
| Anchors | Yes, in the RPN | Older ones yes, newer ones no | No |
| NMS | Yes | Yes | No |
| Strengths | Accurate, precise boxes, extends to masks | Simple and fast | End to end, good with large objects and context |
| Weaknesses | Slower, more complex | Class imbalance, hence the focal loss | Slow training in its original form |

### 6. Training and evaluation

**Assigning targets.** Before computing the loss, every anchor or position must be assigned to an object or to the background:

| Detector | Positive | Negative |
| --- | --- | --- |
| Faster R-CNN's RPN | IoU with an object above 0.7 | IoU below 0.3 |
| RetinaNet | IoU of at least 0.5 | IoU below 0.4 |
| FCOS | Position inside the box, at the right pyramid level for the box size | All other positions |
| DETR | The prediction matched by the Hungarian algorithm | All other predictions |

Anchors between the two thresholds are ignored. The loss then combines a classification loss on all assigned positions with a box loss on the positives: smooth L1 on the encoded offsets in Faster R-CNN, or an IoU or GIoU loss, $1 - \text{GIoU}$, which measures the overlap directly and does not depend on the box size.

**Precision, recall and AP.** For one class, the detections over the whole test set are sorted by score. Going down the list, each detection is a true positive if it matches a not-yet-matched object with IoU above the threshold, and a false positive otherwise. After each detection:

$$
\text{precision} = \frac{\text{TP}}{\text{detections so far}}, \qquad \text{recall} = \frac{\text{TP}}{\text{objects in the test set}}
$$

The average precision (AP) is the area under this precision–recall curve, after replacing each precision by the highest precision at that recall or higher. The mean average precision (mAP) averages AP over the $K$ classes, so every class counts equally, however many objects it has:

$$
\text{mAP} = \frac{1}{K} \sum_{k=1}^{K} \text{AP}_k
$$

**Example:** six detections for 4 objects, ranked by score as hit, hit, miss, hit, miss, hit:

| Detection | Result | Precision | Recall |
| --- | --- | --- | --- |
| 1 | hit | 1/1 = 1.00 | 1/4 = 0.25 |
| 2 | hit | 2/2 = 1.00 | 2/4 = 0.50 |
| 3 | miss | 2/3 = 0.67 | 0.50 |
| 4 | hit | 3/4 = 0.75 | 3/4 = 0.75 |
| 5 | miss | 3/5 = 0.60 | 0.75 |
| 6 | hit | 4/6 = 0.67 | 4/4 = 1.00 |

![Precision and recall after each of six ranked detections, the curve made non-increasing, and the area under it, which is the AP](../assets/ap-definition.png)

The raw curve zigzags: each miss lowers the precision and the next hit raises it again. Replacing each precision by the best precision at that recall or higher gives the staircase: 1 up to recall 0.5, 0.75 up to 0.75, and 0.67 up to 1. AP is the area under it: $0.5 \cdot 1 + 0.25 \cdot 0.75 + 0.25 \cdot 0.67 = 0.854$.

![Precision-recall curves of the tiny detector for squares and discs, at IoU 0.5 and 0.75](../assets/pr-curve.png)

**The COCO metrics:**

| Metric | Meaning |
| --- | --- |
| AP, or mAP@[0.5:0.95] | mAP averaged over the IoU thresholds 0.5, 0.55, …, 0.95; the main COCO number |
| AP50, AP75 | mAP at a single IoU threshold of 0.5 or 0.75 |
| AP small, medium, large | AP for objects below $32^2$ pixels, between $32^2$ and $96^2$, and above $96^2$ |

**Example:** the tiny detector reaches an AP50 of 1.00 for both classes, but only 0.46 for squares and 0.60 for discs at IoU 0.75, and 0.56 averaged over all thresholds. It finds every object, but its boxes are not precise enough for the strict thresholds; the COCO average rewards precise localization.

**In practice:** robot manipulation often starts with a detector: find the object, then crop or segment it and plan the grasp. YOLO models run in real time on embedded GPUs on the robot itself. Open-vocabulary detectors such as Grounding DINO, combined with the Segment Anything Model, let a robot find objects named in a language instruction without training on them. Autonomous driving uses the same ideas in 3D, with boxes in the bird's-eye view around the vehicle predicted from cameras and lidar.

## Code

[`detection.py`](../code/detection.py) implements IoU, GIoU, NMS, the anchors and their box coding, the focal loss and AP by hand in PyTorch, trains the tiny anchor-free detector on synthetic images of squares and discs, and draws this note's figures. It contains its own tests.

NMS is a short loop:

```python
def nms(boxes, scores, iou_threshold=0.5):
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(i.item())
        ious = box_iou(boxes[i][None], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]  # drop the boxes that overlap the kept one
    return torch.tensor(keep)
```

The tests check IoU against a worked example and against counting pixels, GIoU for separate boxes, NMS against a slow reference implementation, the anchor sizes and the round trip of the box coding, that the focal loss with $\gamma = 0$ equals cross-entropy and scales an easy example by 0.01, the AP worked example of section 6, and that the tiny detector learns and that NMS removes most of its duplicate boxes.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. Don't end a paragraph or table cell with text in curly braces outside math, because the site reads it as HTML attributes and hides it. -->

<details markdown="1">
<summary>How do you compute IoU, and where is it used?</summary>

**IoU is the area of the intersection of two boxes divided by the area of their union.**

- With corners: the intersection runs from the larger of the two top-left corners to the smaller of the two bottom-right corners, clamped at zero; the union is the sum of the areas minus the intersection.
- It is used to assign training targets, to remove duplicates in NMS, and to decide correct detections in evaluation.
- It is 0 for all non-overlapping boxes, so losses often use GIoU, which still measures how far apart they are.

</details>

<details markdown="1">
<summary>How does non-maximum suppression work, and what are its limits?</summary>

**Per class: keep the highest-scoring box, remove the boxes that overlap it above an IoU threshold, and repeat.**

- A threshold of 0.5 is typical; the RPN uses 0.7.
- In crowded scenes, it can remove correct boxes of objects that overlap each other.
- Soft-NMS lowers scores instead of removing boxes; DETR-style detectors avoid NMS by matching one prediction to each object in training.

</details>

<details markdown="1">
<summary>What is mAP, and how does COCO's AP differ from AP50?</summary>

**AP is the area under the precision-recall curve of one class; mAP averages it over the classes.**

- Detections are ranked by score; each is a true positive if it matches an unmatched object above an IoU threshold.
- AP50 uses an IoU threshold of 0.5; COCO's AP averages ten thresholds from 0.5 to 0.95, so it also rewards precise boxes.
- In this note's tiny detector, AP50 is 1.00 but COCO's AP is 0.56, because its boxes are not tight enough for the strict thresholds.

</details>

<details markdown="1">
<summary>What are anchors, and how are box offsets encoded?</summary>

**Anchors are fixed reference boxes of several sizes and aspect ratios at every feature map cell; the network predicts adjustments to them.**

- The offsets are $t_x = (x - x_a) / w_a$, $t_y = (y - y_a) / h_a$, $t_w = \log(w / w_a)$ and $t_h = \log(h / h_a)$.
- This normalization makes the targets similar in scale for small and large objects.
- Anchor-free detectors such as FCOS and CenterNet predict distances to the box sides or box centers instead, avoiding the anchor settings.

</details>

<details markdown="1">
<summary>What are the differences between one-stage and two-stage detectors?</summary>

**Two-stage detectors propose regions first and then classify each one; one-stage detectors predict classes and boxes directly at every position.**

- Two-stage (Faster R-CNN): an RPN proposes regions, RoIAlign crops their features, and a second head classifies and refines them; precise but slower.
- One-stage (YOLO, RetinaNet, FCOS): one dense head, simpler and faster, but it must handle the extreme imbalance between object and background positions.
- Since RetinaNet's focal loss, one-stage detectors match the accuracy of two-stage ones.

</details>

<details markdown="1">
<summary>What problem does the focal loss solve?</summary>

**The flood of easy background examples in one-stage detectors, whose many small losses otherwise dominate training.**

- It multiplies cross-entropy by $(1 - p_t)^\gamma$, so an example with $p_t = 0.9$ contributes 100 times less for $\gamma = 2$.
- With 100,000 easy negatives and 100 hard positives, the negatives' share of the loss drops from 94% to under 1%.
- RetinaNet uses $\gamma = 2$ and $\alpha = 0.25$, and initializes the classifier to predict 0.01 for every class.

</details>

<details markdown="1">
<summary>Why do detectors use a feature pyramid network?</summary>

**To detect objects of all sizes with features that are both strong and high-resolution.**

- Deep feature maps have strong features but coarse resolution; early maps have fine resolution but weak features.
- The FPN's top-down path upsamples deep features and adds them to earlier maps through lateral connections.
- Small objects are then detected on the fine levels and large ones on the coarse levels, with one shared head.

</details>

<details markdown="1">
<summary>Why did Mask R-CNN replace RoI pooling with RoIAlign?</summary>

**RoI pooling rounds the region coordinates to whole feature cells, which misaligns the features; RoIAlign samples at the exact positions with bilinear interpolation.**

- At stride 16, rounding can shift the features by several pixels in the image.
- The misalignment hurts small objects and pixel-accurate masks most.
- RoIAlign has no parameters and costs little extra.

</details>

<details markdown="1">
<summary>How does DETR detect objects without anchors or NMS?</summary>

**It predicts a fixed set of boxes from learned object queries and, in training, matches them one-to-one to the objects with the Hungarian algorithm.**

- The matching cost combines the class probability with the L1 and GIoU distances between boxes.
- Unmatched predictions learn "no object", so duplicates are penalized and the model learns not to produce them.
- The original trains slowly, about 500 epochs on COCO; Deformable DETR and RT-DETR fix the speed of training and inference.

</details>

<details markdown="1">
<summary>Which detector would you use on a robot?</summary>

**It depends on the speed budget and on whether the object classes are fixed.**

- For fixed classes in real time on embedded hardware: a one-stage detector such as a recent YOLO, or RT-DETR.
- For objects named in instructions: an open-vocabulary detector such as Grounding DINO, often with a segmentation model for masks, accepting a lower speed.
- When masks or precise boxes matter more than speed: Mask R-CNN.

</details>

## References

- [Girshick et al., *Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation*](https://arxiv.org/abs/1311.2524) (2014): R-CNN.
- [Girshick, *Fast R-CNN*](https://arxiv.org/abs/1504.08083) (2015).
- [Ren et al., *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*](https://arxiv.org/abs/1506.01497) (2015).
- [Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*](https://arxiv.org/abs/1506.02640) (2016): YOLO.
- [Liu et al., *SSD: Single Shot MultiBox Detector*](https://arxiv.org/abs/1512.02325) (2016).
- [Lin et al., *Feature Pyramid Networks for Object Detection*](https://arxiv.org/abs/1612.03144) (2017): FPN.
- [Lin et al., *Focal Loss for Dense Object Detection*](https://arxiv.org/abs/1708.02002) (2017): RetinaNet.
- [He et al., *Mask R-CNN*](https://arxiv.org/abs/1703.06870) (2017): RoIAlign.
- [Rezatofighi et al., *Generalized Intersection over Union*](https://arxiv.org/abs/1902.09630) (2019): GIoU.
- [Tian et al., *FCOS: Fully Convolutional One-Stage Object Detection*](https://arxiv.org/abs/1904.01355) (2019).
- [Carion et al., *End-to-End Object Detection with Transformers*](https://arxiv.org/abs/2005.12872) (2020): DETR.
- [Zhu et al., *Deformable DETR*](https://arxiv.org/abs/2010.04159) (2020).
- [Liu et al., *Grounding DINO*](https://arxiv.org/abs/2303.05499) (2023): open-vocabulary detection.
