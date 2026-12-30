# RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

| | |
| --- | --- |
| **Authors** | Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen and 47 others (Google DeepMind) |
| **Year / venue** | 2023 (arXiv, July), CoRL 2023 |
| **Link** | [arXiv](https://arxiv.org/abs/2307.15818) |
| **Date read** | 2026-12-30 |
| **Phase** | 7 |

## One-line summary

RT-2 fine-tunes a large vision-language model (VLM) to write robot actions as text tokens, so that the knowledge the model learned from the web carries over to robot control. It introduced the name vision-language-action (VLA) model.

## Problem

**Robot data is small, so robot policies do not generalize.**

RT-1, the previous model from the same team, was trained only on robot demonstrations: about 130k episodes, collected with 13 robots over 17 months in an office kitchen. It succeeds on the tasks it was trained on, but it fails on objects, backgrounds and instructions that the robot data does not contain. Web data, in contrast, covers billions of images and concepts, but a VLM trained on it can only answer in words.

![RT-1 can act but does not generalize; a VLM knows the web but cannot act; RT-2 combines the two](../assets/rt2-problem.png)

| | Robot policy (RT-1) | VLM (PaLI-X, PaLM-E) | RT-2 |
| --- | --- | --- | --- |
| Training data | Robot demonstrations | Web image-text pairs | Both, mixed |
| Output | Actions | Text | Text or actions |
| Unseen objects and scenes | Weak | Recognizes them | Recognizes them and acts on them |

## Key idea

**Write actions as text, so that one model, one vocabulary and one loss cover both web data and robot data.**

Each action becomes a string of 8 integers, such as "0 179 102 128 128 153 76 255". A robot demonstration then looks like any other visual question-answering example: an image and a question as the input, and a short string as the answer. The VLM is fine-tuned on robot data and web data together (co-fine-tuning), and no new layers or action heads are added.

![Overview: web and robot data as question-answer text, co-fine-tuned into one VLA model that controls the robot in a closed loop](../assets/rt2-overview.png)

## Architecture

**RT-2 is an unchanged VLM; only the meaning of some output tokens is new.**

![Architecture: camera image through a ViT and the prompt through the tokenizer, into the language model, which writes 8 action tokens that are de-tokenized into a robot command](../assets/rt2-architecture.png)

| Step | What happens |
| --- | --- |
| 1. Image | The current robot camera frame passes through the VLM's vision encoder (a ViT), which outputs image tokens |
| 2. Prompt | The instruction is wrapped in a question, "Q: What action should the robot take to [instruction]? A:", and tokenized |
| 3. Language model | Image tokens and text tokens go into the language model, which writes the answer one token at a time |
| 4. Action tokens | For a robot prompt, the answer is 8 tokens, one per action dimension |
| 5. De-tokenize | Each token is mapped back from its bin to a continuous value, giving the end-effector command |

**Two backbones were tested.**

| Model | Backbone | Vision encoder | Language model |
| --- | --- | --- | --- |
| RT-2-PaLI-X | PaLI-X, 5B and 55B | ViT-22B (for the 55B model) | 32B encoder-decoder (for the 55B model) |
| RT-2-PaLM-E | PaLM-E, 12B | ViT-4B | Decoder-only PaLM |

## Action tokenization

**Each of the 8 action dimensions is cut into 256 uniform bins, and the bin index is written as a token.**

![Action tokenization: 8 action values, each mapped to one of 256 bins, give the token string; decoding returns the bin centre](../assets/rt2-action-tokens.png)

| Dimension | Meaning |
| --- | --- |
| Terminate | Whether the episode is finished |
| Δx, Δy, Δz | Change in the end-effector position |
| Δroll, Δpitch, Δyaw | Change in the end-effector rotation |
| Gripper | How far the gripper is opened |

**The precision is limited by the bin width.**

Decoding returns the centre of the bin, so the error is at most half a bin: the range divided by 256, then halved.

Example: with a Δx range of ±0.05 m, one bin is 0.1 / 256 ≈ 0.39 mm wide, so the error is at most about 0.2 mm.

**Each backbone needs 256 tokens to stand for the bins.**

| Backbone | How the bins get tokens |
| --- | --- |
| PaLI-X | Every integer up to 1000 already has its own token, so bin 179 is simply the token "179" |
| PaLM-E | The 256 least frequently used tokens of the vocabulary are reassigned to the bins |

## Objective

**The loss is the VLM's ordinary next-token cross-entropy, applied to the answer tokens.**

$$
\mathcal{L} = -\sum_{t=1}^{T} \log p_\theta(y_t \mid \text{image}, \text{prompt}, y_{<t})
$$

For a web example, $y_1, \dots, y_T$ are the words of the answer. For a robot example, $T = 8$ and $y_t$ is the bin of action dimension $t$. No regression loss and no separate action head are used.

## Training and data

**Co-fine-tuning mixes robot data and web data in every batch.**

![Co-fine-tuning: each batch mixes web examples and robot examples, which go through the same VLM and the same loss](../assets/rt2-cofinetune.png)

| Item | Detail |
| --- | --- |
| Robot data | The RT-1 dataset: 13 robots, 17 months, an office kitchen, skills such as picking objects and opening drawers |
| Web data | The backbones' own vision-language data, such as WebLI (about 10B image-text pairs, filtered to 1B examples) |
| Mixture | Robot data is about 50% of the PaLI-X mixture and about 66% of the PaLM-E mixture |
| Hyperparameters | 55B: learning rate 1e-3, batch 2048, 80K steps. PaLM-E 12B: learning rate 4e-4, batch 512, 1M steps |

**Why co-fine-tune instead of fine-tuning on robot data alone?**

Fine-tuning on the small robot dataset alone gradually overwrites what the model learned from the web. Keeping web examples in every batch preserves that knowledge, and the ablation below shows that it generalizes better.

## Inference

**The model runs in the cloud, and the output is limited to action tokens.**

![Inference loop: the robot sends a frame to a TPU service, the model decodes only action tokens, and the de-tokenized command is executed before the next frame](../assets/rt2-inference.png)

| Item | Detail |
| --- | --- |
| Where | A multi-TPU cloud service, queried by the robot over the network |
| Speed | 55B model: 1–3 Hz. 5B model: about 5 Hz |
| Constrained decoding | For a robot prompt, only the 256 action tokens may be sampled, so every output is a valid action. For a vision-language prompt, the full vocabulary stays allowed, so the same model still answers in words |
| Loop | Execute the command, take a new frame and repeat, until the terminate flag is set |

## Results

**RT-2 matches RT-1 on seen tasks and roughly doubles its success on unseen ones.**

![Results: success on seen and unseen tasks for six models, and on emergent-skill tasks for four models](../assets/rt2-results.png)

| Model | Seen tasks | Unseen objects (easy / hard) | Unseen backgrounds (easy / hard) | Unseen environments (easy / hard) | Unseen average |
| --- | --- | --- | --- | --- | --- |
| R3M | 45 | 32 / 14 | 13 / 9 | 0 / 2 | 12 |
| VC-1 | 63 | 34 / 10 | 13 / 3 | 0 / 0 | 10 |
| RT-1 | 92 | 31 / 43 | 71 / 9 | 26 / 14 | 32 |
| MOO | 75 | 58 / 48 | 38 / 41 | 19 / 3 | 35 |
| RT-2-PaLI-X-55B | 91 | 70 / 62 | 96 / 48 | 63 / 35 | 62 |
| RT-2-PaLM-E-12B | 93 | 84 / 76 | 75 / 71 | 36 / 33 | 62 |

The paper reports about 6,000 evaluation trials in total.

**Emergent skills: RT-2 acts on concepts that appear only in the web data.**

| Category | Example of the kind of command | RT-1 | RT-2-PaLI-X-55B | RT-2-PaLM-E-12B |
| --- | --- | --- | --- | --- |
| Symbol understanding | Move an object onto a drawn symbol or number | 16 | 82 | 36 |
| Reasoning | Math, logos, nutrition, colours | 16 | 46 | 43 |
| Person recognition | Move an object towards a named person | 20 | 53 | 43 |
| Average | | 17 | 60 | 40 |

The robot data contains none of these concepts, so the skill must come from web pre-training.

**Ablation: model size and co-fine-tuning both matter (RT-2-PaLI-X, unseen average).**

| Size | Training | Unseen average (%) |
| --- | --- | --- |
| 5B | From scratch | 9 |
| 5B | Fine-tuning on robot data | 42 |
| 5B | Co-fine-tuning | 44 |
| 55B | Fine-tuning on robot data | 52 |
| 55B | Co-fine-tuning | 63 |

Pre-training on the web is essential (9% against 42%), a larger model generalizes better, and co-fine-tuning adds most at the large size.

**Simulation (Language-Table):** a smaller RT-2 with a PaLI-3B backbone reaches 90 ± 10%, against 74 ± 13% for RT-1 and 77 ± 4% for LAVA.

## Chain-of-thought variant

**Writing a short plan before the action helps with multi-step semantic commands.**

![Chain of thought: the model first writes a plan in words, then the action tokens, conditioned on the plan](../assets/rt2-cot.png)

The authors added a "Plan" step to the robot data and briefly fine-tuned the PaLM-E variant on it. The answer then has the form "Plan: … Action: …", so the model reasons in words, for example about which object suits an instruction, before it writes the action.

## Limitations

**RT-2 learns no new motions.**

The web data teaches the model what to act on, but not how to move. The robot can only perform the skills that appear in the robot data, applied to new objects and situations.

**It is too large and slow for fast control.**

At 1–3 Hz from a cloud TPU service, the 55B model cannot run on the robot, and its rate is far below what dexterous or dynamic tasks need.

**Discrete tokens limit the actions.**

One action per step, at a precision of 256 bins, gives coarse and jerky motion compared with policies that output continuous action chunks.

**It needs a large VLM that few groups can access.**

The backbones (PaLI-X, PaLM-E) were not public, so others could not reproduce or build on the model directly.

## How it connects

![Where RT-2 led: Open X-Embodiment for cross-robot data, OpenVLA as an open model, and π0 for continuous, fast actions](../assets/rt2-lineage.png)

| Direction | Paper | What it changed |
| --- | --- | --- |
| Builds on | RT-1 (2022) | Same robot data, same discretized action space |
| Builds on | PaLI-X, PaLM-E (2023) | The pretrained VLM backbones |
| Led to | Open X-Embodiment / RT-X (2023) | Robot data pooled from many robot types |
| Led to | OpenVLA (2024) | An open 7B VLA with the same 256-bin action tokens |
| Led to | π0 (2024) | A VLM with a separate action expert that outputs continuous action chunks by flow matching |

## Interview questions

<details markdown="1">
<summary>What is a VLA model, and how does RT-2 turn a VLM into one?</summary>

A vision-language-action model takes images and a language instruction and outputs robot actions. RT-2 makes a VLM into one without changing its architecture: each action is discretized into 8 integers and written as tokens, robot demonstrations are written as question-answer pairs, and the VLM is fine-tuned on them together with its web data. At inference, decoding is limited to the action tokens.

</details>

<details markdown="1">
<summary>Why does RT-2 discretize actions into tokens instead of adding a regression head?</summary>

Tokens let the robot data use exactly the same output, loss and training code as the web data, so the pretrained model is reused unchanged and web knowledge transfers directly to the action outputs. A regression head would be a new, randomly initialized part trained only on the small robot dataset. The cost is precision: 256 bins per dimension and one action per step.

</details>

<details markdown="1">
<summary>What is co-fine-tuning, and why does it help?</summary>

Co-fine-tuning trains on a mixture of robot data and the original web vision-language data in every batch, instead of on robot data alone. The web examples prevent the model from forgetting its web knowledge while it learns actions. In the ablation, the 55B model reaches 63% on unseen tasks with co-fine-tuning, against 52% with robot data alone.

</details>

<details markdown="1">
<summary>How does RT-2 guarantee that the output is a valid action?</summary>

When the prompt asks for a robot action, decoding is constrained so that only the 256 action tokens can be sampled, and exactly 8 are generated. Each token is then mapped back to its bin centre, so every output is a valid command within the action range.

</details>

<details markdown="1">
<summary>RT-2 recognizes new objects, so why can it not learn new motions?</summary>

The web data contains images and text, not movements. It teaches the model which object an instruction refers to, but the mapping from that decision to joint or end-effector motion comes only from the robot demonstrations. RT-2 therefore applies the skills in the robot data, such as picking and placing, to new objects, but it cannot invent a skill that is absent from that data.

</details>

<details markdown="1">
<summary>How would you make an RT-2-style model run on a robot in real time?</summary>

Use a smaller backbone (a few billion parameters, as in OpenVLA), quantize it (INT8 or INT4) and run it with an optimized inference engine on an on-board GPU. Predict a chunk of future actions per forward pass instead of one action, so that the controller runs faster than the model. Alternatively, split the system: a slow VLM for understanding and planning, and a small fast policy or action expert for control, as π0 does.

</details>

<details markdown="1">
<summary>What does the chain-of-thought variant add?</summary>

The model first writes a short plan in words, such as which object to pick, and then the action tokens. Because the action is conditioned on the plan, the model can use its language reasoning for commands that need an extra step, such as choosing an object that suits a need. It was trained by adding plan annotations to the robot data and fine-tuning briefly.

</details>

<details markdown="1">
<summary>What are the main limitations of RT-2, and which later work addressed each?</summary>

It learns no new motions, it is too large and slow for on-robot, high-frequency control (1–3 Hz in the cloud), its discrete one-step actions are coarse, and it depends on private VLMs trained on a single robot type's data. Open X-Embodiment pooled data from many robots, OpenVLA released an open 7B VLA, and π0 replaced discrete tokens with continuous action chunks produced by flow matching.

</details>
