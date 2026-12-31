# Physical AI from Scratch

> Concepts, interview questions and minimal code, from classical machine learning to vision-language-action models.

**Read online:** [eemali.github.io/physical-ai-from-scratch](https://eemali.github.io/physical-ai-from-scratch/)

This repository covers the concepts that Physical AI interviews commonly test, ordered from mathematical foundations to recent model families. Phases 0 to 5 cover general AI topics, and Phases 6 to 8 focus on Physical AI. Each topic is explained at four levels, from a first introduction to interview-ready detail, and key papers are summarized in each phase's `papers/` folder.

## Learning path

```mermaid
flowchart TB
    subgraph F[Foundations]
        direction LR
        P0[0. Math] --> P1[1. Classical ML]
    end
    subgraph A[Deep learning architectures]
        direction LR
        P2[2. MLPs and CNNs] --> P3[3. Transformers]
    end
    subgraph M[Foundation models]
        direction LR
        P4[4. LLMs and VLMs] --> P5[5. Generative models]
    end
    subgraph P[Physical AI]
        direction LR
        P6[6. RL and imitation] --> P7[7. VLAs and world models] --> P8[8. Deployment]
    end
    F --> A --> M --> P
```

## Contents

| Phase | Topics |
| --- | --- |
| [0. Math foundations](00-math/README.md) | Linear algebra, probability, optimization |
| [1. Classical ML](01-classical-ml/README.md) | Regression, trees, SVM, evaluation, clustering |
| 2. MLPs and CNNs | MLP and backpropagation, training mechanics, CNNs and ResNet, detection, segmentation, self-supervised vision |
| 3. Transformers | Attention, positional encoding, efficiency, ViT |
| 4. LLMs and VLMs | Scaling, fine-tuning, DPO, CLIP, VLM architectures |
| [5. Generative models](05-generative-models/README.md) | VAE, diffusion, flow matching |
| [6. RL and imitation](06-rl-imitation/README.md) | PPO, SAC, behaviour cloning, ACT, Diffusion Policy |
| [7. VLAs and world models](07-vlas-world-models/README.md) | RT-2, OpenVLA, π0, GR00T, world models |
| 8. Deployment | Quantization, ONNX and TensorRT, latency and throughput, real-time inference |

## How each note is organized

1. **Introduction:** the idea in plain language, with a diagram where it helps
2. **Core:** formulas, key results and worked numbers, written as a cheatsheet
3. **Interview:** questions with answers, short derivations of commonly asked results, and pitfalls
4. **Code:** a minimal PyTorch implementation in the phase's `code/` folder, with the key lines shown in the note, for topics that are commonly asked in coding rounds

Sections that do not help a topic are left out. New notes start from the guides in `templates/`.

## Repo layout

```
NN-phase-name/
├── README.md         # index of the notes, and cross-topic interview questions
├── notes/            # one note per topic
├── papers/           # paper summaries
├── code/             # minimal PyTorch implementations, with their tests
└── assets/           # figures
templates/            # starting points for notes and paper summaries
```

## Using the repository

```bash
uv sync                                  # install Python and the dependencies
uv run pytest                            # run the tests in every code file
uv run pytest <phase>                    # run the tests of one phase folder
uv run python <phase>/code/<file>.py     # run a file's demo; add --save to rewrite its figures
uv run mkdocs serve                      # preview the website at http://127.0.0.1:8000
```
