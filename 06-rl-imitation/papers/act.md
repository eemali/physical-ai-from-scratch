# ACT: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware

| | |
| --- | --- |
| **Authors** | Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn (Stanford, UC Berkeley, Meta) |
| **Year / venue** | 2023 (arXiv, April), RSS 2023 |
| **Link** | [arXiv](https://arxiv.org/abs/2304.13705) · [project page](https://tonyzhaozh.github.io/aloha) |
| **Date read** | 2026-12-30 |
| **Phase** | 7 |

## One-line summary

The paper introduces ALOHA (A Low-cost Open-source Hardware System for Bimanual Teleoperation), a two-arm teleoperation system costing under $20k, and ACT (Action Chunking with Transformers), a policy that predicts chunks of future actions with a transformer trained as a conditional VAE, which reduces compounding errors. From about 10 minutes of demonstrations per task, ACT learns fine two-arm tasks such as slotting a battery or opening a cup, with 84–96% success on four of the six real tasks.

## Problem

**Fine manipulation needs precision, and imitation learning drifts.**

Tasks such as threading a cable tie or slotting a battery need millimetre precision and closed-loop visual feedback, which usually means expensive robots and sensors. Imitation learning from demonstrations is a cheaper route, but it has two difficulties.

![Compounding errors: a per-step policy drifts out of the demonstrated states, while a chunked policy stays close](../assets/act-compounding.png)

| Difficulty | What happens |
| --- | --- |
| Compounding errors | Each small mistake moves the robot to a state the demonstrations never covered, where the next mistake is larger |
| Varied human demonstrations | People perform the same task differently and pause at different moments, so the same observation can be followed by different actions |

**Earlier fixes for compounding errors do not suit fine manipulation.**

| Approach | Idea | How it works | Why it falls short here |
| --- | --- | --- | --- |
| Expert corrections (DAgger and its variants) | Collect data in the states the policy itself reaches | Run the learned policy on the robot, have the expert label the correct action in the states it visits (or take over when it goes wrong), add these to the data and retrain; repeat | Expert annotation is slow, and awkward to do through teleoperation |
| Noise injection during collection (DART) | Make the demonstrations include recoveries | Add small random noise to the robot's commands while the expert teleoperates; the robot drifts slightly, and the expert's corrections are recorded | Small errors cause outright failure in fine tasks and reduce the operator's dexterity |
| Offline synthetic corrections | Create recovery data without the robot | Take states from the recorded demonstrations, perturb them artificially, generate the matching observations and label each with the action back to the demonstrated path | Works only with low-dimensional states or for specific task types such as grasping |
| **Action chunking (ACT)** | Make fewer decisions, so fewer errors accumulate | Predict the next k actions from the current observation in one pass and average the overlapping chunks (temporal ensembling) | Needs only the original demonstrations |

## ALOHA hardware

**ALOHA records demonstrations by letting the operator move small leader arms that the robot's arms copy.**

![ALOHA: the leader arms set target joints for a PID controller that drives the follower arms; the action label is the leader's joint positions, the observation is the follower's joint positions and four camera images](../assets/act-aloha.png)

**ALOHA uses joint-space mapping: the follower copies the leader's joint angles.**

| | Joint-space mapping | Task-space mapping |
| --- | --- | --- |
| What is copied | Each joint angle of the leader, to the same joint of the follower | The position and orientation of the gripper |
| Input device | A replica of the robot arm (the leader arm) | A VR controller, a SpaceMouse or any other device |
| Inverse kinematics | Not needed | Needed at every step, to turn the gripper pose into joint angles |

**Why joint space works better for fine manipulation, according to the paper:**

| Reason | Explanation |
| --- | --- |
| No IK failures near singularities | Fine tasks often bring the 6-DoF arm, which has no redundant joints, close to singular poses, where standard inverse kinematics often fails. Copying joint angles always works within the joint limits |
| Fast control | Without IK, each step needs less computation, so latency is lower and control can run at a high rate |
| Steadier motion | The leader arm's weight keeps the operator from moving too fast and damps small hand tremors |

The authors saw better results on precise tasks with joint-space mapping than with a hand-held VR controller.

**The action is the leader's joint positions, not an end-effector pose.**

The joint positions of the leader arms, which are the human operator's input, are recorded and used as the actions: 14 values per step (6 joints and a gripper for each arm), at 50 Hz. Using the leader's joint positions rather than the follower's is important: the force applied is implicitly set by the difference between them, through the low-level PID controller. The observations are the follower arms' current joint positions and the images from the 4 cameras.

## Action chunking

**Predict the next k actions at once, so the policy makes k times fewer decisions.**

![Action chunking: a per-step policy decides 24 times, a chunked policy with k = 6 decides 4 times over the same steps](../assets/act-chunking.png)

The policy models $\pi_\theta(a_{t:t+k} \mid s_t)$ instead of $\pi_\theta(a_t \mid s_t)$. With fewer decisions, errors have fewer chances to compound. A chunk also covers pauses and other time-dependent behaviour in human demonstrations, which a single-step policy that sees only the current observation cannot represent.

ACT uses k = 100, that is 2 seconds of actions at 50 Hz.

## Temporal ensembling

**Predict a chunk at every step and average the overlapping predictions.**

Executing each chunk to its end before looking again would make motion jerky at chunk boundaries and slow to react. Instead, the policy is queried at every step, so each time step receives several predictions from overlapping chunks.

![Temporal ensembling: chunks predicted at t = 0 to 3 all contain a prediction for t = 3, and the executed action is their weighted average](../assets/act-ensembling.png)

The executed action is the weighted average $\sum_i w_i A_t[i] / \sum_i w_i$, with weights $w_i = \exp(-m \cdot i)$, where $w_0$ belongs to the oldest prediction. This gives smooth motion without extra training cost.

## Model (training and testing)

**A latent "style" variable z lets the policy represent different ways of doing the task.**

With a plain regression loss, a policy trained on varied human demonstrations learns their average, which can be a motion nobody performed. ACT trains the policy as the decoder of a conditional VAE (CVAE), so z can capture how this particular demonstration was performed.

![ACT model: in training, a CVAE encoder turns the joints and the action sequence into z, and the policy predicts the action sequence from four camera images, the joints and z; in testing, the CVAE encoder is dropped and z = 0](../assets/act-model.png)

The figure follows the layout of the paper's detailed architecture figure, redrawn; the paper numbers its linear layers 1, 2, 4, 5, 6, 7, renumbered here 1 to 6.

| Part | Training | Testing |
| --- | --- | --- |
| CVAE encoder | A transformer reads a [CLS] token, the joint positions and the k future actions, and outputs the mean and variance of z. Images are left out for speed | Discarded |
| z | Sampled from that Gaussian | Set to 0, the mean of the prior, so the output is deterministic |
| Decoder (the policy) | Reconstructs the action chunk from the images, the joints and z | Predicts the action chunk from the images, the joints and z = 0 |

**Each input gets its own linear projection to the 512-dimensional embedding.**

| Linear layer | Part | Maps | Shape |
| --- | --- | --- | --- |
| 1 | CVAE encoder | Each action of the action sequence | 14 → 512 |
| 2 | CVAE encoder | Joint positions | 14 → 512 |
| 3 | CVAE encoder | [CLS] output → z_mean and z_std | 512 → 64 |
| 4 | Policy | Image features of each camera | 512 → 512 |
| 5 | Policy | Joint positions | 14 → 512 |
| 6 | Policy | z | 32 → 512 |

**The policy is a DETR-style transformer: ResNet features in, a fixed set of queries out.**

The decoder's k inputs are fixed position embeddings, as in DETR, where each query becomes one object box. Through cross-attention to the encoder output, query i produces the action for step t + i, and all k actions come out in one forward pass.

## Objective

**L1 reconstruction of the action chunk, plus a weighted KL term.**

$$\mathcal{L} = \lVert \hat{a} _{t:t+k} - a_{t:t+k} \rVert_1 + \beta \cdot D_{KL}\big(q_\phi(z \mid a_{t:t+k}, \bar{o} _t) \parallel \mathcal{N}(0, I)\big)$$

Here $\bar{o} _t$ is the observation without images (the joint positions), and β = 10. The paper found L1 more precise than L2 for actions.

**Training hyperparameters**

| Item | Value |
| --- | --- |
| Learning rate, batch size | 1e-5, 8 |
| Encoder / decoder layers | 4 / 7 |
| Hidden size, heads, feed-forward size | 512, 8, 3200 |
| Chunk size k, β, dropout | 100, 10, 0.1 |

## Tasks and data

**Six real tasks and two simulated ones, each learned from about 50 demonstrations.**

| Setting | Tasks |
| --- | --- |
| Real | Slide Ziploc, Slot Battery, Open Cup, Thread Velcro, Prep Tape, Put On Shoe |
| Simulated (MuJoCo) | Transfer Cube, Bimanual Insertion, each with scripted and with human demonstrations |

Real tasks use 50 demonstrations each (100 for Thread Velcro). Episodes last 8–14 seconds (400–700 steps), so most tasks have about 10 minutes of data. One policy is trained per task.

## Results

**ACT succeeds where all baselines fail.**

The baselines are BC-ConvMLP (a simple behaviour-cloning network), BeT (discretized actions with offsets), RT-1 and VINN (nearest neighbours in a learned feature space).

![Simulation: ACT reaches 86% and 50% on Transfer Cube and 32% and 20% on Insertion, against at most 27% for the baselines](../assets/act-results-sim.png)

![Real tasks: ACT reaches 88, 96, 84, 20, 64 and 92%, while every baseline scores 0%](../assets/act-results-real.png)

**Thread Velcro is the hard case.**

The black cable tie has little contrast with the background and is small in the images, so perception limits success to 20%.

## Ablations

**Chunking is the key design choice.**

![Chunk size: success rises from about 1% with k = 1 to about 44% with k = 100](../assets/act-ablation-chunk.png)

Success rises steadily with k up to about 100 and dips slightly at 200 and 400, likely because the policy then reacts too slowly to new observations. Chunking also helps other methods, so the gain comes from chunking itself, not only from ACT's architecture.

**Temporal ensembling adds a few points.**

It adds about 3.3 points to ACT and about 4 to BC-ConvMLP, but it hurts VINN.

**The CVAE matters only for human demonstrations.**

![CVAE: on human demonstrations, success falls from 35.3% to 2% without it](../assets/act-ablation-cvae.png)

Scripted demonstrations are deterministic, so there is no variation for z to capture, and the CVAE makes no difference there.

**High-frequency control matters for fine tasks.**

![Control frequency: at 5 Hz, people need 33 s instead of 20 s to thread a zip tie and 16 s instead of 10 s to separate cups](../assets/act-control-frequency.png)

In a user study with 6 people, lowering teleoperation from 50 Hz to 5 Hz made the tasks 62% slower. This is the reason for ALOHA's 50 Hz control, and for predicting chunks, which keep that rate affordable.

## Limitations

**Hardware limits**

The low-cost motors cannot provide high forces, and the parallel-jaw grippers cannot handle tasks that need several fingers or fingernails, such as child-proof pill bottles or lifting the edge of packing tape.

**Policy limits**

ACT failed to unwrap candy and to open a small, flat ziploc bag in mid-air, which the authors attribute to difficult perception, too little data and sensitivity to the exact grasp.

**Scope**

Each policy learns one task from scratch, with no language input and no pretraining.

## How it connects

![Where ACT led: Diffusion Policy for chunks by denoising, Mobile ALOHA and ALOHA 2 for more tasks and hardware, and π0 for language-conditioned chunks across many robots](../assets/act-lineage.png)

| Direction | Paper | What it changed |
| --- | --- | --- |
| Builds on | DETR (2020) | Transformer encoder-decoder with fixed queries, one per output |
| Builds on | Conditional VAEs | A latent variable for the variation between demonstrations |
| Concurrent | Diffusion Policy (2023) | Also predicts action sequences, but generates them by denoising |
| Led to | Mobile ALOHA, ALOHA 2 (2024) | Mobile and improved hardware, with ACT as a standard baseline |
| Led to | π0 (2024) | Action chunks from a VLM with an action expert, conditioned on language |

## Interview questions

<details markdown="1">
<summary>What is action chunking, and why does it help?</summary>

The policy predicts the next k actions from the current observation instead of one action. It makes k times fewer decisions, so errors have fewer chances to compound, and a chunk can represent time-dependent behaviour, such as pauses in human demonstrations, that a single-step policy cannot. In ACT's ablation, success rose from about 1% with k = 1 to about 44% with k = 100.

</details>

<details markdown="1">
<summary>What does temporal ensembling add on top of chunking?</summary>

Executing each chunk fully before looking again would make motion jerky at the boundaries and slow to react. With temporal ensembling, the policy predicts a chunk at every step, and each executed action is an exponentially weighted average of all predictions for that step. Motion becomes smooth and still uses the latest observations, without any extra training.

</details>

<details markdown="1">
<summary>Why train ACT as a conditional VAE?</summary>

Human demonstrations of the same task vary. A regression policy learns their average, which may be a motion nobody performed. The CVAE's latent z captures the style of each demonstration, so the decoder can reconstruct each one exactly in training. On human demonstrations, removing the CVAE dropped success from 35.3% to 2%; on deterministic scripted data, it made no difference.

</details>

<details markdown="1">
<summary>Why is z set to 0 at test time?</summary>

The KL term pushes the distribution of z towards the prior N(0, I), and there is no future action sequence at test time to encode. Setting z to the prior's mean gives one deterministic, typical style of motion, which is what a robot should execute reliably. Sampling z would make the robot act differently each time it sees the same scene, which makes its behaviour less repeatable.

</details>

<details markdown="1">
<summary>How does the decoder produce all k actions in one pass?</summary>

As in DETR, the decoder's input is a fixed set of k learned position embeddings, one query per future step. Each query cross-attends to the encoded images and joints and is mapped by an MLP to one 14-dimensional action. Because the queries are processed in parallel, the whole chunk comes out at once, unlike RT-2's token-by-token decoding.

</details>

<details markdown="1">
<summary>Why L1 instead of L2 for the actions?</summary>

The paper found L1 gives more precise action modelling. L2 penalizes large errors strongly and pulls predictions towards the mean of varied targets, while L1 is less sensitive to outliers and tends towards the median, which keeps predictions sharper. For millimetre-level tasks this precision matters.

</details>

<details markdown="1">
<summary>How would you choose the chunk size k?</summary>

A larger k means fewer decisions and smoother motion, but slower reaction to changes in the scene, because each chunk is based on an older observation. ACT's sweep found success rising up to about k = 100 (2 seconds at 50 Hz) and dipping slightly at 200 and 400. In practice, k should cover the time over which the task is predictable, and temporal ensembling or replanning keeps the robot reactive.

</details>

<details markdown="1">
<summary>What are ACT's main limitations, and how did later work address them?</summary>

Each policy learns one task from scratch, without language or pretraining, and a single latent z represents only limited variation. Diffusion Policy generates action chunks by denoising, which captures many modes. π0 combines a pretrained VLM with an action expert that outputs chunks, so one model follows language instructions across tasks and robots.

</details>
