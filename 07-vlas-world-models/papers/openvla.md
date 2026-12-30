# OpenVLA: An Open-Source Vision-Language-Action Model

| | |
| --- | --- |
| **Authors** | Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna and 13 others (Stanford, UC Berkeley, Toyota Research Institute, Google DeepMind, Physical Intelligence, MIT) |
| **Year / venue** | 2024 (arXiv, June), CoRL 2024 |
| **Link** | [arXiv](https://arxiv.org/abs/2406.09246) · [project page](https://openvla.github.io) |
| **Date read** | 2026-12-30 |
| **Phase** | 7 |

## One-line summary

OpenVLA is an open 7B vision-language-action model that follows the RT-2 recipe (a VLM fine-tuned to write 256-bin action tokens), trained on 970k robot trajectories from Open X-Embodiment. It beats the 55B RT-2-X, can be fine-tuned for a new robot with LoRA on one GPU, and runs in 4-bit on a consumer GPU.

## Problem

**The best VLA, RT-2, was closed, huge and could not be adapted.**

RT-2 and its successor RT-2-X (trained on Open X-Embodiment data) have 55B parameters, unreleased weights and a multi-TPU cloud service for inference. Nobody outside Google could fine-tune them for a new robot or task, or study how to do it efficiently.

![RT-2-X: closed, 55B, cloud-only; OpenVLA: open, 7B, fine-tunable and runs on one GPU](../assets/openvla-problem.png)

## Architecture

**OpenVLA is the Prismatic-7B VLM with its output tokens reused as actions.**

![Architecture: the image goes through DINOv2 and SigLIP, the features are concatenated and projected into Llama 2 7B together with the prompt, which writes 7 action tokens](../assets/openvla-architecture.png)

| Step | Shape | What happens |
| --- | --- | --- |
| 1. Image | 224 × 224 × 3 | One third-person camera frame; no history |
| 2. Two vision encoders | 256 × 1024 and 256 × 1152 | DINOv2 ViT-L/14 and SigLIP So400m/14 each cut the image into 16 × 16 = 256 patches |
| 3. Concatenate | 256 × 2176 | The two features of each patch are joined channel-wise |
| 4. MLP projector | 256 × 4096 | A 2-layer MLP maps each patch to Llama's embedding size: 256 image tokens |
| 5. Llama 2 7B | | Reads the image tokens and the prompt "In: What action should the robot take to [instruction]? Out:" |
| 6. Output | 7 tokens | One token per action dimension, then de-tokenized into the end-effector command |

**Two encoders give complementary features.**

DINOv2 is trained without labels and keeps fine spatial detail, such as where object edges are. SigLIP is trained on image-text pairs and captures what objects are. In the paper's comparison, the Prismatic VLM outperformed LLaVA by about 10 points on language grounding.

**The vision encoder is fine-tuned, not frozen.**

Freezing it, as is common for VLMs, worked worse: the features learned for web images lack the fine spatial detail that control needs.

## Action tokenization

**Same 256 bins per dimension as RT-2, but the range is set by percentiles.**

![Action bins: 256 uniform bins between the 1st and 99th percentile of the training actions; outliers are clipped into the end bins](../assets/openvla-action-bins.png)

| Item | RT-2 | OpenVLA |
| --- | --- | --- |
| Dimensions | 8 (with a terminate flag) | 7: Δx, Δy, Δz, Δroll, Δpitch, Δyaw, gripper |
| Bin range | The full range of each dimension | The 1st to 99th percentile of the training actions |
| Tokens used | Number tokens (PaLI-X) or 256 rare tokens (PaLM-E) | The last 256 tokens of the Llama vocabulary |

**Why percentiles?**

A few extreme actions would stretch a min-max range, so every bin would become wider and the common small actions would lose precision. With the 1st–99th percentile, rare outliers are simply clipped into bin 0 or bin 255.

**Why the last 256 tokens?**

![Llama 2 vocabulary: 32,000 tokens, of which the last 256 are overwritten with action bins](../assets/openvla-action-vocab.png)

The Llama tokenizer reserves only 100 special tokens, too few for 256 bins. The tokens at the end of the vocabulary are the least used, so overwriting them costs the model the least.

## Objective

**The loss is next-token cross-entropy on the action tokens only.**

$$
\mathcal{L} = -\sum_{d=1}^{7} \log p_\theta(a_d \mid \text{image}, \text{prompt}, a_{<d})
$$

Here $a_d$ is the bin of action dimension $d$. Unlike RT-2, there is no co-fine-tuning with web data: training uses robot data only.

## Training data

**970k robot trajectories from Open X-Embodiment, filtered and weighted.**

![Data pipeline: Open X-Embodiment, filtered to manipulation with a third-person camera and single-arm end-effector control, gives 970k trajectories weighted with Octo's mixture](../assets/openvla-data.png)

| Item | Detail |
| --- | --- |
| Source | Open X-Embodiment: more than 70 datasets and 2M trajectories from many robot types |
| Filter | Manipulation only, at least one third-person camera, single-arm end-effector control |
| Mixture | Octo's dataset weights; DROID added at 10% and removed for the last third of training |
| Compute | 64 A100 GPUs for 14 days (21,500 A100-hours), batch size 2048 |
| Schedule | 27 epochs, fixed learning rate 2e-5 with no warm-up |

**Training ran for many more epochs than is usual for an LLM or VLM.**

The authors kept training until the action-token accuracy on the training data passed 95%. Real-robot success kept rising with it.

**Other design choices the paper tested**

| Choice | Finding |
| --- | --- |
| Image resolution | 384 × 384 gave no gain over 224 × 224 but took about 3× longer to train, so 224 was kept |
| Vision encoder | Fine-tuning it beat freezing it |
| Learning rate | 2e-5 was best in a sweep over orders of magnitude |

## Results

**OpenVLA beats the 55B RT-2-X with 7B parameters.**

Across 29 tasks on two robots, OpenVLA's success is 16.5 points higher than RT-2-X's. RT-1-X and Octo, the small open policies, are far behind.

![BridgeData V2 on a WidowX robot: RT-1-X 18.5%, Octo 20.0%, RT-2-X 50.6%, OpenVLA 70.6%](../assets/openvla-results-bridge.png)

![Google robot: RT-1-X 33.3%, Octo 26.7%, RT-2-X 78.3%, OpenVLA 85.0%](../assets/openvla-results-google.png)

OpenVLA wins in every Bridge category except semantic generalization, where RT-2-X's larger model and web co-fine-tuning still help.

## Fine-tuning for a new robot

**Fine-tuned OpenVLA beats Diffusion Policy trained from scratch on a new robot.**

The authors fine-tuned on small demonstration sets for a Franka arm, in two setups. Diffusion Policy is a strong policy trained from scratch on each task; "matched" means given the same inputs and outputs as OpenVLA.

![Fine-tuning on a Franka arm: OpenVLA fine-tuned reaches 67.2% and 58.3%, ahead of Diffusion Policy, Octo and OpenVLA trained from scratch](../assets/openvla-finetune.png)

OpenVLA is the only method with at least 50% success on every task. Diffusion Policy is still competitive on narrow, single-instruction tasks that need precise, smooth motion; OpenVLA's advantage is largest on tasks with several objects and language instructions.

**LoRA matches full fine-tuning at a fraction of the cost.**

![Parameter-efficient fine-tuning: LoRA rank 32 reaches 68.2% with 97.6M trainable parameters and 59.7 GB, against 69.7% for full fine-tuning with 7,188M parameters on two GPUs](../assets/openvla-peft.png)

| Method | What is trained |
| --- | --- |
| Full fine-tuning | All 7.2B parameters |
| Last layer only | The last transformer layer of Llama and the token embeddings |
| Frozen vision | Everything except the vision encoder |
| Sandwich | The vision encoder, the token embeddings and the output layer |
| LoRA | Small low-rank matrices added to every linear layer |

With LoRA, a new task can be learned in 10–15 hours on a single A100 GPU. Freezing the vision encoder again hurts (47.0%), confirming that the visual features must adapt.

## Deployment

**int4 quantization halves the memory with no loss of success.**

![Quantization: bfloat16 71.3% at 16.8 GB, int8 58.1% at 10.2 GB, int4 71.9% at 7.0 GB](../assets/openvla-quantization.png)

| Item | Detail |
| --- | --- |
| bfloat16 | About 15 GB of GPU memory; about 6 Hz on one RTX 4090, without compilation or speculative decoding |
| int4 | Same success as bfloat16 at less than half the memory |
| int8 | Lower success because it ran at only 1.2 Hz on an A5000, which changed the robot's dynamics compared with the training data |
| Serving | A REST server lets a robot query a model that runs on a separate GPU machine |

**Lesson: control frequency matters as much as accuracy.**

The int8 model was not less accurate; it was slower, and the robot's behaviour depends on how fast new actions arrive.

## Limitations

**It sees one image and nothing else.**

There is no history, no wrist camera and no proprioception, so it cannot use earlier frames or the robot's own state.

**It is too slow for high-frequency control.**

At about 6 Hz with one action per pass, it cannot drive setups such as ALOHA that need 50 Hz.

**It is not reliable enough for deployment.**

Success is typically below 90% even on the tested tasks.

**Open questions remain.**

The effect of the base VLM's size, and several other design choices, were left for future work.

## How it connects

![Where OpenVLA led: OpenVLA-OFT for parallel decoding of action chunks, and π0 for continuous action chunks by flow matching](../assets/openvla-lineage.png)

| Direction | Paper | What it changed |
| --- | --- | --- |
| Builds on | RT-2 (2023) | The recipe: VLM plus 256-bin action tokens |
| Builds on | Prismatic VLMs (2024) | The fused DINOv2 + SigLIP encoder and Llama 2 backbone |
| Builds on | Open X-Embodiment, Octo (2023–2024) | The training data and its mixture weights |
| Compared with | Diffusion Policy (2023) | The strongest from-scratch policy for a single task |
| Led to | OpenVLA-OFT (2025) | Fine-tuning recipe with parallel decoding of action chunks and continuous actions, for much faster control |
| Related | π0 (2024) | A VLM with an action expert that outputs continuous action chunks by flow matching |

## Interview questions

<details markdown="1">
<summary>How does OpenVLA differ from RT-2?</summary>

The recipe is the same: a pretrained VLM fine-tuned to write 256-bin action tokens. OpenVLA is open, 7B instead of 55B, built on Llama 2 with a fused DINOv2 + SigLIP encoder, trained on 970k Open X-Embodiment trajectories from many robots, and trained on robot data only, without co-fine-tuning on web data. It sets bins by the 1st–99th percentile and overwrites the last 256 Llama tokens. Despite being 8× smaller, it beats RT-2-X by 16.5 points.

</details>

<details markdown="1">
<summary>Why does OpenVLA fuse DINOv2 and SigLIP features?</summary>

SigLIP, trained on image-text pairs, knows what objects are, which helps language grounding. DINOv2, trained without labels, keeps fine spatial detail, such as exact positions and edges, which control needs. Concatenating their features per patch gives both, and the Prismatic VLM built on this encoder outperformed LLaVA in the paper's comparison.

</details>

<details markdown="1">
<summary>Why are the action bins set by the 1st and 99th percentile?</summary>

A min-max range is set by the most extreme action in the data. A few outliers would stretch it, every bin would become wider, and the common small actions would lose precision. Using the 1st–99th percentile keeps the bins narrow where the data actually is, and clips the rare outliers into the end bins.

</details>

<details markdown="1">
<summary>Why fine-tune the vision encoder, when VLMs usually freeze it?</summary>

A frozen encoder keeps features learned for web images, which describe what is in the image but not precisely where. Robot control needs fine spatial information, such as the gripper's position relative to an object. The paper found fine-tuning the encoder crucial: freezing it dropped fine-tuning success from 69.7% to 47.0%.

</details>

<details markdown="1">
<summary>How would you adapt OpenVLA to a new robot with limited compute?</summary>

Collect demonstrations on the new robot, map its actions to the 7-dimensional end-effector format and compute new percentile ranges for the bins. Fine-tune with LoRA (rank 32): it matches full fine-tuning (68.2% against 69.7%) while training 97.6M instead of 7.2B parameters, and fits on one GPU in 10–15 hours. Then quantize to int4 for deployment and check the control frequency on the target hardware.

</details>

<details markdown="1">
<summary>Why did int8 quantization reduce success while int4 did not?</summary>

The int8 model was not less accurate; it was slower. On the A5000 used for that test, int8 ran at about 1.2 Hz against about 3 Hz for int4, so actions arrived less often than in the training data, which changes the robot's dynamics. The lesson for deployment is to measure the closed-loop control frequency, not only the model's accuracy.

</details>

<details markdown="1">
<summary>When would you choose Diffusion Policy instead of OpenVLA?</summary>

For a narrow task with a single instruction that needs precise, smooth, high-frequency motion, such as pouring or insertion, and when there is no need for language or for generalization to new objects. Diffusion Policy is small, outputs continuous action chunks and runs fast. OpenVLA is better for tasks with several objects and varied language instructions, where its pretraining helps.

</details>

<details markdown="1">
<summary>What would you change to make OpenVLA faster and smoother?</summary>

Predict a chunk of actions per pass and decode all its tokens in parallel instead of one at a time, and output continuous actions instead of 256-bin tokens, as OpenVLA-OFT does. Add a wrist camera and proprioception as inputs, and quantize to int4. Alternatively, use a VLM with a separate action expert that generates continuous chunks, as π0 does.

</details>
