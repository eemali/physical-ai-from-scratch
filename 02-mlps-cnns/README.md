# Phase 2: MLPs and CNNs

This phase builds neural networks from the ground up, at the depth that interviews test: the multilayer perceptron and backpropagation first, then the mechanics that make deep networks train, convolutional networks and ResNets, and the main vision tasks built on them. Each note ends with its own interview questions.

| Note | Covers | Code |
| --- | --- | --- |
| [MLPs and backpropagation](notes/mlp-backprop.md) | Layers and the forward pass, why nonlinearities matter, activation functions, output layers and losses, backpropagation by hand, universal approximation, vanishing gradients | [`mlp.py`](code/mlp.py) |
| [Training mechanics](notes/training-mechanics.md) | He and Xavier initialization, batch, layer and group normalization, dropout, data augmentation, early stopping, label smoothing, gradient clipping, mixed precision, debugging a training run | [`training.py`](code/training.py) |

## Notes still to write

| Note | Covers |
| --- | --- |
| Convolutions | Convolution and pooling layers, receptive fields, parameter sharing, output sizes |
| CNN architectures | From LeNet and VGG to ResNet, residual connections, efficient networks |
| Object detection | Anchors, two-stage and one-stage detectors, non-maximum suppression, IoU and mAP |
| Segmentation | Semantic and instance segmentation, encoder–decoder networks, U-Net, Mask R-CNN |
| Self-supervised vision | Contrastive learning, masked image modelling, learned representations for robotics |
