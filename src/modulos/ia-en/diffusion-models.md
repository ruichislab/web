# Diffusion Models: How AI Learns to Create Images by Removing Noise

For years, generating images with artificial intelligence produced distortions or blurry faces. Diffusion models transformed the field, becoming the engine behind tools such as Midjourney, Stable Diffusion, and DALL-E, while also opening pioneering applications in molecular biology and medicine.

> **In short:** A diffusion model generates images, audio, or molecular structures by learning to strip away noise step by step: it starts from a chaotic pattern of static and gradually cleans it until a crisp figure emerges that matches the user's instructions.

---

## 1. Where It Comes From and How to Understand It Easily

To understand diffusion, picture a glass of clear water into which a drop of ink falls. Within seconds, random collisions between molecules dissolve the initial shape until the water is tinted evenly. Destroying the original structure is easy and follows the natural laws of disorder. Getting that cloudy liquid to spontaneously gather every particle of ink back together into the intact drop, by contrast, would look like magic.

Diffusion models perform precisely that reverse reconstruction:
1. They take a real image and inject digital static (mathematical noise) over hundreds of steps until it is unrecognizable.
2. They train a neural network to subtract the small dose of noise applied at each intermediate step.
3. When generating a new image, the network starts from pure noise and, guided by text, runs the cleanup in reverse until an ordered scene appears.

The idea emerged in 2015, when Jascha Sohl-Dickstein and his team at Stanford and Berkeley proposed applying non-equilibrium thermodynamics to machine learning. In 2020, Jonathan Ho, Ajay Jain, and Pieter Abbeel formalized *Denoising Diffusion Probabilistic Models* (DDPMs) at NeurIPS. They showed that this method outperformed Generative Adversarial Networks (GANs), avoiding *mode collapse*, where a network gets stuck repeatedly producing the same pattern.

In 2022, Robin Rombach, Patrick Esser, and Björn Ommer's research group introduced *Latent Diffusion Models* (LDMs). By compressing images with a Variational Autoencoder (VAE) before processing them, they sharply cut memory consumption, allowing diffusion to run on consumer GPUs with the original Stable Diffusion.

---

## 2. How It Works Under the Hood

The generative cycle consists of two mathematical phases and control mechanisms that steer the result:

### The Forward Process (Adding Noise to Data)
Given an image x(0), Gaussian noise is added over T steps. Because the normal distribution composes cleanly, there is no need to compute each step one by one; any point t can be sampled directly with a closed-form formula:

```text
x(t) = √(ᾱ(t)) × x(0) + √(1 - ᾱ(t)) × ε
```

Where `ε` is pure random noise and `ᾱ(t)` is a coefficient that decreases over time until the original image disappears entirely.

### The Reverse Process (Guided Denoising)
The neural network receives the noisy image `x(t)` and the time step `t`. Instead of trying to draw the final image in a single jump, it predicts only the noise component `ε` present at that moment:

```text
Loss = Mean || ε - ε_θ(x(t), t) ||²
```

By subtracting the estimated noise `ε_θ`, the image regains sharpness step by step.

### Classifier-Free Guidance (CFG)
Proposed by Jonathan Ho and Tim Salimans in 2021, this technique steers generation with text without requiring external classifiers. The network evaluates the prediction both with and without the user's text prompt and combines them with a scale factor `s`:

```text
Final_noise = Uncond_noise + s × (Cond_noise - Uncond_noise)
```

A moderate value of `s` (between 5 and 8) keeps the result faithful to the prompt without oversaturating colors or introducing artifacts.

### Flow Matching and Diffusion Transformers (DiT)
Modern models such as Stable Diffusion 3 and Flux (created in 2024 by Black Forest Labs) replace convolutional backbones with Transformer blocks (DiTs, proposed by William Peebles and Saining Xie in 2023) and adopt **Flow Matching**. Rather than following curved random trajectories, Flow Matching traces a straight path directly between noise and a clean image, finishing the process in as few as 4 to 15 steps.

```python
import torch

@torch.no_grad()
def euler_flow_step(model, z_t, t, dt, text_cond, uncond, cfg_scale=7.0):
    """Advances one straight-line step (Flow Matching) with CFG guidance."""
    z_double = torch.cat([z_t, z_t], dim=0)
    t_double = torch.cat([t, t], dim=0)
    cond_double = torch.cat([text_cond, uncond], dim=0)

    v_pred = model(z_double, t_double, cond_double)
    v_cond, v_uncond = v_pred.chunk(2, dim=0)
    v_guided = v_uncond + cfg_scale * (v_cond - v_uncond)

    return z_t + v_guided * dt
```

---

## 3. Where It Is Used Today in the Real World

- **Drug design:** **RFdiffusion**, created in 2023 by David Baker's lab at the University of Washington (2024 Nobel Prize in Chemistry), uses three-dimensional molecular diffusion to design novel therapeutic proteins targeting viruses and tumors.
- **Visual industries:** Platforms like Midjourney, Adobe Firefly, and Flux generate illustrations, backgrounds, and 3D textures in minutes for artistic pre-production.
- **Robotics:** With *Diffusion Policy* (Columbia and Stanford, 2023), robotic arms learn continuous tasks such as handling fragile objects or folding laundry.
- **Medical imaging:** Reconstructs high-resolution MRI scans from rapid acquisitions, reducing the time patients spend inside the scanner.
- **Generative video:** Models such as Sora (OpenAI) and Runway Gen-3 extend diffusion to temporally coordinated sequences of frames.

---

## 4. What It Does Well, Where It Fails, and What Risks It Poses

### Comparison of Generative Models

| Approach | Stability | Diversity | Visual quality | Typical steps | Guided control |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GAN (Adversarial)** | Fragile | Medium (collapse) | Very high | 1 step | Moderate |
| **Traditional VAE** | Very high | Full | Medium (blurry) | 1 step | Low |
| **DDPM (Pixel-space)** | Very high | Full | Outstanding | 250 to 1,000 | Medium |
| **Latent Diffusion (LDM)** | Very high | Full | Outstanding | 20 to 50 | Very high (ControlNet) |
| **Flow Matching + DiT** | Optimal | Full | Photorealistic | 4 to 15 | Outstanding |

### Challenges and Ethical Risks

1. **Energy consumption:** Even with fewer steps, running models with billions of parameters demands powerful hardware and draws substantial electricity.
2. **Lack of physical common sense:** The network ignores laws such as gravity and biomechanics, which explains errors in hands, shadows, or impossible reflections.
3. **Intellectual property:** Repeated images in training datasets can lead to unintended memorization of copyrighted works.
4. **Disinformation:** Photographic realism makes deception easier. Accordingly, the EU AI Act (2024) and the C2PA standard call for cryptographic watermarks and mandatory provenance tracking.

---

## 5. Related Topics

- **Variational Autoencoders (VAEs):** Compress images into latent space to lower the compute cost of diffusion.
- **Generative Adversarial Networks (GANs):** A single-step generative approach useful for low-latency tasks.
- **ControlNet:** A technique that injects strict geometric constraints (such as sketches or poses) into a model without retraining it.
- **C2PA Standard:** A cryptographic certification protocol for verifying the legitimate origin of digital content.
