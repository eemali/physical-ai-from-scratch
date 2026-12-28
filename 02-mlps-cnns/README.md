# Phase 2: MLPs and CNNs

This phase builds neural networks from the ground up, at the depth that interviews test: the multilayer perceptron and backpropagation first, then the mechanics that make deep networks train, convolutional networks and ResNets, and the main vision tasks built on them. Each note ends with its own interview questions.

| Note | Covers | Code |
| --- | --- | --- |
| [MLPs and backpropagation](notes/mlp-backprop.md) | Layers and the forward pass, why nonlinearities matter, activation functions, output layers and losses, backpropagation by hand, universal approximation, vanishing gradients | [`mlp.py`](code/mlp.py) |
| [Training mechanics](notes/training-mechanics.md) | He and Xavier initialization, batch, layer and group normalization, dropout, data augmentation, early stopping, label smoothing, gradient clipping, mixed precision, debugging a training run | [`training.py`](code/training.py) |
| [Convolutions](notes/convolutions.md) | Why convolutions, the operation with several channels, output sizes, parameters and cost, receptive fields, pooling, 1x1, depthwise separable, dilated and transposed convolutions, backpropagation through a convolution | [`conv.py`](code/conv.py) |
| [CNN architectures](notes/cnn-architectures.md) | LeNet to VGG, residual connections and the degradation problem, basic and bottleneck blocks, the standard CNN layout, Inception, DenseNet, squeeze-and-excitation, MobileNet, EfficientNet, ConvNeXt, choosing a vision encoder | [`architectures.py`](code/architectures.py) |
| [Object detection](notes/object-detection.md) | Box formats, IoU and GIoU, anchors and box coding, NMS, feature pyramids, two-stage, one-stage and transformer detectors, the focal loss, target assignment, precision, recall, AP and the COCO metrics | [`detection.py`](code/detection.py) |
| [Segmentation](notes/segmentation.md) | Semantic, instance and panoptic segmentation, FCN, U-Net, upsampling, dilated convolutions and DeepLab's ASPP, cross-entropy and Dice losses, Mask R-CNN's mask branch, Mask2Former, SAM, mIoU, mask AP and panoptic quality | [`segmentation.py`](code/segmentation.py) |

## Notes still to write

| Note | Covers |
| --- | --- |
| Self-supervised vision | Contrastive learning, masked image modelling, learned representations for robotics |
