# Phase 7: VLAs and world models

This phase covers the models that connect vision and language to robot actions: vision-language-action (VLA) models, which turn a pretrained vision-language model into a robot policy, and world models, which predict how a scene will change. Each paper summary ends with its own interview questions.

## Paper summaries

| Paper | Covers |
| --- | --- |
| [RT-2](papers/rt-2.md) | The first VLA: actions written as text tokens, co-fine-tuning on web and robot data, constrained decoding, generalization and emergent skills, limitations |
| [OpenVLA](papers/openvla.md) | An open 7B VLA: fused DINOv2 + SigLIP encoder, percentile action bins, Open X-Embodiment data, LoRA fine-tuning, int4 deployment |
| [ACT](papers/act.md) | ALOHA hardware, action chunking, temporal ensembling, the conditional VAE, a DETR-style policy, ablations |

## Still to write

| Topic | Covers |
| --- | --- |
| π0 | A VLM with an action expert, continuous action chunks by flow matching |
| GR00T | A humanoid foundation model with a slow reasoning system and a fast action system |
| World models | Learning to predict future observations, and planning or training policies with them |
