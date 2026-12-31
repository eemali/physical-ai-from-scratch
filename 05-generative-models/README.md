# Phase 5: Generative models

This phase covers models that learn to generate data: variational autoencoders, diffusion models and flow matching. In robotics they generate actions, as in ACT's conditional VAE, Diffusion Policy and π0's flow-matching action expert. Each note ends with its own interview questions.

| Note | Covers |
| --- | --- |
| [Diffusion models](notes/diffusion.md) | Forward and reverse processes, the noise-prediction loss, noise schedules, DDPM and DDIM sampling, multimodality and the score view, conditioning and classifier-free guidance, comparison with VAEs and GANs |

## Notes still to write

| Note | Covers |
| --- | --- |
| VAE | Encoder, decoder and latent variable, the reparameterization trick, the ELBO, conditional VAEs |
| Flow matching | Learning a velocity field from noise to data, straight paths, fewer sampling steps, its use in π0 |
