# Physical AI from Scratch

> From classical ML to vision-language-action models: from-scratch PyTorch implementations, paper notes, and edge deployment on the path to Physical AI.

This repo is my structured path from machine-learning fundamentals to robot foundation models. Every core model is implemented from scratch, every key paper is summarized in a fixed format, and the path ends with a vision-language-action (VLA) model deployed on edge hardware.

## The path

```mermaid
flowchart TB
    subgraph F[Foundations]
        direction LR
        P0[0. Math] --> P1[1. Classical ML] --> P2[2. CNNs] --> P3[3. Transformers]
    end
    subgraph G[Language and generative models]
        direction LR
        P4[4. LLMs and VLMs] --> P5[5. Generative models]
    end
    subgraph R[Robot learning]
        direction LR
        P6[6. RL and imitation] --> P7[7. VLAs and world models] --> P8[8. Edge deployment]
    end
    F --> G --> R
```

## Progress

| Phase | Focus | Key builds | Status |
| --- | --- | --- | --- |
| [0. Math foundations](00-math/README.md) | Linear algebra, probability, optimization | Gradient descent, momentum and Adam on a quadratic | Done: 3 notes |
| [1. Classical ML](01-classical-ml/README.md) | Regression, trees, SVM, evaluation | NumPy linear and logistic regression, MLP with backprop, PCA, k-means, decision tree | In progress: 2 of 6 builds |
| 2. CNNs | Training mechanics, ResNet, detection, segmentation, self-supervised vision | ResNet-18, U-Net, DINOv2 linear probe | Not started |
| 3. Transformers | Attention, positional encoding, efficiency, ViT | GPT from scratch, ViT, KV cache | Not started |
| 4. LLMs and VLMs | Scaling, fine-tuning, DPO, CLIP, VLM architectures, distributed training | LoRA fine-tune of a small VLM | Not started |
| 5. Generative models | VAE, diffusion, flow matching | VAE, DDPM, flow matching on MNIST | Not started |
| 6. RL and imitation | PPO, SAC, behaviour cloning, ACT, Diffusion Policy | PPO, ACT vs Diffusion Policy in LeRobot | Not started |
| 7. VLAs and world models | RT-2, OpenVLA, π0, GR00T, world-action models | Fine-tuned VLA in simulation | Not started |
| 8. Edge deployment | TensorRT, quantization, ROS 2, real-time inference | VLA on Jetson Orin, latency vs success | Not started |

## How notes are written

Every note starts from a template in `templates/`. The templates are guides rather than fixed structures: a section such as Code or Diagram is left out when it does not help to explain the topic.

- [`paper-summary.md`](templates/paper-summary.md): one per paper, with the problem, key idea, architecture, objective, results and limitations
- [`concept-note.md`](templates/concept-note.md): one per concept, with the intuition, math, a diagram, code and interview questions

Diagrams use [Mermaid](https://mermaid.js.org/), which GitHub renders directly. Equations use LaTeX.

## Repo layout

Each phase has its own folder, which is created when the phase starts:

```
NN-phase-name/
├── README.md         # goals, build list, results
├── interview-qa.md   # interview questions
├── notes/            # concept notes
├── papers/           # paper summaries
├── code/             # from-scratch implementations
└── assets/           # diagrams and figures
```
