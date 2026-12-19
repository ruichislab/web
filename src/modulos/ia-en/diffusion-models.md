# Diffusion Models, Score-Based SDEs, and Flow Matching

How does an artificial intelligence paint a breathtaking photograph, compose a realistic soundtrack, or sketch a never-before-seen molecule just from a short sentence you type? Modern diffusion and flow-based models pull off this magic by learning how to turn pure, meaningless static into sharp, detailed creations one gentle step at a time. In this lesson, we start with simple, everyday intuition—zero equations needed—before climbing step by step into the full graduate-level mathematics of denoising diffusion, score-based stochastic differential equations, latent Transformers, and optimal-transport flow matching.

> **Key Insight:** Denoising diffusion, score-based stochastic differential equations, and optimal-transport flow matching are mathematically unified instances of continuous-time measure transport: a neural network learns either the Stein score $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ or the marginal velocity field $v_t(\mathbf{x})$ whose differential equation deterministically or stochastically maps Gaussian noise onto the data manifold.

---

## 0. From Zero: Explained Simply (No Math Required)

Imagine turning on an old television with no signal. The screen is filled with flickering black-and-white snow—pure random static. Now imagine a master sculptor staring at that wall of static and gently wiping away tiny specks of snow, bit by bit. First, vague shapes appear: a warm sky, the curve of a hill. A few passes later, sharper outlines emerge: pine trees, a wooden cabin, glowing windows. By the final pass, every trace of static is gone, leaving behind a crisp, lifelike photograph that never existed before.

That is the core secret behind **diffusion models**—the engines powering tools like Midjourney, Stable Diffusion, and Flux. Instead of trying to paint a complex masterpiece in one giant, risky leap, a diffusion model breaks creation into dozens of tiny, manageable cleanup steps. And even better, it learns how to clean up static by watching the exact opposite process first: taking real pictures and slowly burying them under snow until nothing recognizable remains.

### How It Works in 3 Simple Steps

1. **Practice ruining pictures on purpose (Forward Noising):** During training, the AI takes millions of real images—say, a golden retriever on a beach—and sprinkles a little bit of random static on top, then a little more, and a little more, until the photo turns into total television snow. Because the AI sees every stage of the mess, it knows exactly what static was added at each moment.
2. **Learn to be an expert cleanup artist (Reverse Denoising):** Next, the AI practices the reverse game. We hand it a messy, half-fuzzy photo and ask: "Which specks here are just random static, and how do we nudge the picture back toward clarity?" After practicing millions of times alongside text descriptions, the model becomes astonishingly good at spotting static and steering blurred shapes into recognizable fur, waves, and sunlight.
3. **Create from thin air using your words (Guided Generation):** When you type a prompt like "an astronaut riding a horse on Mars," we start the AI with a brand-new screen of pure random static. Step by step, the AI removes what looks like static while gently nudging the emerging shapes to match your description. Newer upgrades called **flow matching** even teach the AI to take a straight, direct highway from static to final picture—making generation dramatically faster without losing quality.

### Real-Life Everyday Example

Think about restoring an old, water-damaged family photograph, or cleaning fog off a bathroom mirror after a hot shower. You do not instantly guess every eyelash in one stroke. At first, wiping away a layer of fog reveals only the rough outline of a face. Another wipe brings out the eyes and hair. A final gentle polish makes every fine detail crystal clear. When you generate a poster for a school event or an illustration for a blog post with an AI image generator, the system is performing that exact fog-wiping loop dozens of times in just a few seconds—guided by your words so the face in the mirror matches whatever scene you imagined.

### What You Just Learned

- **Creation is cleanup in reverse:** Diffusion models learn to make brand-new images by practicing how to remove random static one small step at a time.
- **Small steps beat one giant guess:** Splitting a hard artistic task into many tiny refinements avoids blurry, distorted results and keeps details razor-sharp.
- **Text acts like a compass:** Your written prompt gently steers each cleanup step so the emerging image matches your idea instead of turning into a random picture.

:::quickcheck Why clean static in many tiny steps instead of one big jump?
Suppose you ask an AI image generator to turn a screen full of pure random snow into a detailed city skyline. Why does the model get dramatically sharper, more realistic results by cleaning up the static over 20 to 50 gradual steps instead of trying to guess the finished skyscraper photo in a single leap?
:::answer
Guessing an entire detailed scene from pure static in one shot is overwhelmingly ambiguous—there are millions of equally plausible cities, so a single guess tends to average them together into a muddy blur. By working in small steps, each round only has to solve a tiny, easy cleanup problem: first rough sky and horizon, then building silhouettes, then windows and streetlights. Every step locks in consistent choices so the final picture stays crisp and coherent.
:::

---

## 1. Historical Context & Formal Problem Statement

The probabilistic foundations of diffusion generative modeling trace back to two convergent threads. Sohl-Dickstein et al. (2015) drew from non-equilibrium statistical physics to propose destroying data structure via a forward Markov diffusion kernel and learning a reverse trajectory via variational inference. Independently, Hyvärinen (2005) and Vincent (2011) formulated score matching and denoising score matching, which Song and Ermon (2019) scaled to multi-noise Langevin dynamics.

Ho, Jain, and Abbeel (2020) unlocked dramatic visual quality with Denoising Diffusion Probabilistic Models (DDPM), demonstrating that reparameterizing the variational bound to predict the injected Gaussian noise $\boldsymbol{\epsilon}$ vastly improves perceptual fidelity. Song et al. (2021) unified DDPM and score matching into continuous-time Stochastic Differential Equations (SDEs) and proved the existence of a deterministic Probability Flow Ordinary Differential Equation (ODE) sharing identical marginal densities. Two architectural shifts then enabled production scale: Latent Diffusion Models (Rombach et al., 2022) compressed images into perceptual VAE latents before diffusing, and Diffusion Transformers (Peebles & Xie, 2023) replaced convolutional U-Nets with scalable Transformer backbones. Most recently, Conditional Flow Matching (Lipman et al., 2023) and Rectified Flows (Liu et al., 2023; Esser et al., 2024) straightened the generative trajectories into near-linear optimal-transport paths, slashing sampling steps by an order of magnitude.

Formally, given i.i.d. observations $\{\mathbf{x}^{(i)}\}_{i=1}^N \sim p_{\text{data}}$ on $\mathbb{R}^d$ (optionally paired with conditioning signals $c$, such as text embeddings or spatial layouts), the generative modeling task is to learn a parameterized model $p_\theta(\mathbf{x} \mid c)$ that (1) accurately approximates $p_{\text{data}}(\mathbf{x} \mid c)$ across all modes and (2) supports fast, controllable sampling with minimal Number of Function Evaluations (NFEs).

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $\mathbf{x}_0, \mathbf{x}_t$ | $\mathbb{R}^d$ | Clean data sample and noisy state at time $t$ (DDPM convention) |
| $\beta_t, \alpha_t, \bar{\alpha}_t$ | $(0, 1)$ | Variance schedule, $\alpha_t = 1 - \beta_t$, cumulative signal $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$ |
| $\boldsymbol{\epsilon}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ | Standard isotropic Gaussian noise vector |
| $\mathbf{s}_\theta(\mathbf{x}_t, t)$ | $\mathbb{R}^d$ | Learned score network approximating $\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t)$ |
| $\mathbf{f}(\mathbf{x}, t), g(t)$ | $\mathbb{R}^d,\, \mathbb{R}_{>0}$ | Drift vector field and scalar diffusion coefficient of forward SDE |
| $\mathbf{w}_t, \bar{\mathbf{w}}_t$ | $\mathbb{R}^d$ | Standard forward and reverse-time Wiener processes (Brownian motion) |
| $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$ | $\mathbb{R}^{C_z \times H/f \times W/f}$ | Perceptual VAE latent representation with downsampling factor $f$ |
| $v_\theta(\mathbf{x}_t, t)$ | $\mathbb{R}^d$ | Learned time-dependent velocity field in Flow Matching |
| $w_{\text{cfg}}$ | $\mathbb{R}_{\ge 1}$ | Classifier-Free Guidance (CFG) scale parameter |

### DDPM Forward Process, Variational Bound, and Score Equivalence

> **Definition:** A discrete-time **DDPM forward diffusion process** over steps $t \in \{1, \dots, T\}$ is a fixed Gaussian Markov chain with variance schedule $\{\beta_t\}_{t=1}^T$:
> $$
> q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1},\; \beta_t \mathbf{I}\right)
> $$
> Defining $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$, the marginal at any arbitrary step $t$ admits a closed-form Gaussian kernel:
> $$
> q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right), \qquad \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}
> $$

To invert this chain, we parameterize a learned reverse Markov process $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I})$ starting from $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$. Applying Jensen's inequality yields the variational upper bound on negative log-likelihood (negative ELBO):

$$
\mathbb{E}_{q}\big[-\log p_\theta(\mathbf{x}_0)\big] \le \mathbb{E}_q \left[ \underbrace{D_{\text{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0) \,\|\, p(\mathbf{x}_T)\big)}_{\mathcal{L}_T} + \sum_{t=2}^{T} \underbrace{D_{\text{KL}}\big(q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \,\|\, p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)\big)}_{\mathcal{L}_{t-1}} - \log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1) \right]
$$

Crucially, conditioning on $\mathbf{x}_0$ makes the forward posterior $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0), \tilde{\beta}_t \mathbf{I})$ analytically tractable via Bayes' rule:

$$
\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\,\boldsymbol{\epsilon} \right), \qquad \tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\,\beta_t
$$

Parameterizing $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ in the exact same form with a noise-prediction network $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ collapses each KL divergence $\mathcal{L}_{t-1}$ into a weighted squared error. Dropping the time-dependent weighting yields the simplified DDPM objective:

$$
\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}\{1,\dots,T\},\, \mathbf{x}_0 \sim p_{\text{data}},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon},\; t\right) \right\|_2^2 \right]
$$

By differentiating the conditional log-density $\log q(\mathbf{x}_t \mid \mathbf{x}_0) = -\frac{\|\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0\|_2^2}{2(1 - \bar{\alpha}_t)} + \text{const}$, we recover the exact **Tweedie / Score-Matching equivalence**:

$$
\nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t \mid \mathbf{x}_0) = -\frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0}{1 - \bar{\alpha}_t} = -\frac{\boldsymbol{\epsilon}}{\sqrt{1 - \bar{\alpha}_t}} \implies \mathbf{s}_\theta(\mathbf{x}_t, t) = -\frac{\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{1 - \bar{\alpha}_t}}
$$

### Continuous-Time SDEs and the Probability Flow ODE

Taking the continuum limit $T \to \infty$ embeds DDPM (Variance-Preserving SDE) and Score Matching (Variance-Exploding SDE) into a single Itô stochastic differential equation over $t \in [0, 1]$:

$$
d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}_t
$$

> **Theorem (Anderson's Reverse-Time SDE and Probability Flow ODE):** For any forward Itô SDE $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}_t$ with smooth marginal densities $p_t(\mathbf{x})$, the time-reversed process satisfies the reverse SDE:
> $$
> d\mathbf{x} = \Big[ \mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) \Big] dt + g(t)\,d\bar{\mathbf{w}}_t
> $$
> Moreover, there exists a **deterministic Probability Flow ODE** whose solution trajectories induce the exact same marginal densities $\{p_t(\mathbf{x})\}_{t \in [0, 1]}$:
> $$
> d\mathbf{x} = \left[ \mathbf{f}(\mathbf{x}, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) \right] dt
> $$

*Proof sketch.* The forward marginal density $p_t(\mathbf{x})$ evolves according to the Fokker-Planck equation $\frac{\partial p_t}{\partial t} = -\nabla \cdot (\mathbf{f} p_t) + \frac{1}{2} g(t)^2 \Delta p_t$. Rewriting the Laplacian term via $\Delta p_t = \nabla \cdot (p_t \nabla \log p_t)$ converts Fokker-Planck into a pure continuity (Liouville) equation:

$$
\frac{\partial p_t}{\partial t} = -\nabla \cdot \left( \left[ \mathbf{f}(\mathbf{x}, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) \right] p_t(\mathbf{x}) \right)
$$

which is precisely the density evolution of the deterministic ODE above. This deterministic formulation enables high-order numerical ODE integrators (DDIM, DPM-Solver++, Heun) that generate sharp samples in 10–30 steps instead of 1,000, as well as exact log-likelihood evaluation via Hutchinson's trace estimator.

### Classifier-Free Guidance (CFG)

To enforce strong adherence to conditioning $c$ (e.g., a text prompt) without training a separate noisy-image classifier, **Classifier-Free Guidance** randomly drops $c \leftarrow \varnothing$ during training (typically with probability $0.1$) so one network learns both conditional and unconditional scores. At inference, the guided score extrapolates along the implicit classifier gradient $\nabla_{\mathbf{x}_t} \log p_t(c \mid \mathbf{x}_t) = \nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t \mid c) - \nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t)$:

$$
\tilde{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, t, c) = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) + w_{\text{cfg}} \Big( \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) \Big)
$$

Setting $w_{\text{cfg}} > 1$ effectively samples from the temperature-sharpened tilted posterior $\tilde{p}(\mathbf{x} \mid c) \propto p(\mathbf{x})\, p(c \mid \mathbf{x})^{w_{\text{cfg}}}$, trading diversity for prompt alignment.

### Conditional Flow Matching and Optimal-Transport Rectified Flows

Traditional diffusion SDEs trace curved paths between noise and data, forcing ODE solvers to take many small curvature-limited steps. **Flow Matching** (Lipman et al., 2023) directly regresses a continuous velocity field $v_\theta(\mathbf{x}_t, t)$ solving $\frac{d\mathbf{x}_t}{dt} = v_\theta(\mathbf{x}_t, t)$ from noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ at $t = 0$ to data $\mathbf{x}_1 \sim p_{\text{data}}$ at $t = 1$. Defining the straight-line **Optimal-Transport (Rectified Flow)** conditional interpolant:

$$
\mathbf{x}_t = (1 - t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{x}_0, \mathbf{x}_1) = \frac{d\mathbf{x}_t}{dt} = \mathbf{x}_1 - \mathbf{x}_0
$$

we train $v_\theta$ with the simple **Conditional Flow Matching (CFM)** objective:

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim p(t),\, \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),\, \mathbf{x}_1 \sim p_{\text{data}}} \left[ \left\| v_\theta\!\big((1 - t)\mathbf{x}_0 + t\mathbf{x}_1,\; t\big) - (\mathbf{x}_1 - \mathbf{x}_0) \right\|_2^2 \right]
$$

Because straight lines minimize path curvature (and iterative reflow straightening removes crossing trajectories), Rectified Flow models such as Stable Diffusion 3 and Flux achieve high visual fidelity in 15–28 Euler steps and distill cleanly into 1–4 steps.

### Asymptotic Complexity

* **Pixel-Space Diffusion:** Generating an $H \times W$ image with $S$ sampling steps and CFG requires $2 S$ forward passes (conditional + unconditional), costing $O(S \cdot C_{\text{net}}(H, W))$.
* **Latent Diffusion (VAE downsampling factor $f = 8$):** Encoding $512 \times 512 \times 3$ into $64 \times 64 \times 4$ (or $16$ channels in SD3/Flux) shrinks spatial area by $f^2 = 64\times$. In a Diffusion Transformer (DiT) with patch size $P$, token count drops by $f^2 = 64\times$, reducing self-attention FLOPs $O(N^2 D)$ by a factor of **$f^4 = 4096\times$** per step!

---

## 3. Systems Architecture & Production Implementation

Production image and video generators (SDXL, Stable Diffusion 3, Flux) combine four modular subsystems: (1) frozen multi-encoder text conditioning (e.g., CLIP + T5-XXL), (2) a perceptual KL-regularized VAE mapping pixels to standardized latents, (3) a Multimodal Diffusion Transformer (MM-DiT) using Adaptive LayerNorm (`adaLN-Zero`) to modulate weights by timestep $t$ and text embeddings, and (4) optional spatial adapters such as **ControlNet** (trainable encoder copies connected via zero-initialized $1 \times 1$ convolutions so initial training preserves pretrained behavior).

Below is a clean PyTorch implementation of both DDPM $\epsilon$-prediction and Optimal-Transport Conditional Flow Matching with a CFG-guided 2nd-order Heun ODE sampler.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable


def cosine_alpha_bar(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal cosine cumulative signal schedule for t in [0, 1]."""
    # t: [B]
    f_t = torch.cos(((t + s) / (1.0 + s)) * (math.pi / 2.0)).pow(2)
    f_0 = math.cos((s / (1.0 + s)) * (math.pi / 2.0)) ** 2
    return (f_t / f_0).clamp(1e-5, 0.9999)  # [B]


def ddpm_epsilon_loss(
    eps_model: nn.Module,
    x_0: torch.Tensor,        # [B, C, H, W] clean latent tensor
    cond: torch.Tensor,       # [B, L, D] conditioning embeddings
) -> torch.Tensor:
    """Continuous-time DDPM noise-prediction training objective."""
    B = x_0.shape[0]
    t = torch.rand(B, device=x_0.device, dtype=x_0.dtype)             # [B] in [0, 1]
    alpha_bar = cosine_alpha_bar(t).view(B, 1, 1, 1)                  # [B, 1, 1, 1]
    eps = torch.randn_like(x_0)                                       # [B, C, H, W]

    x_t = torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1.0 - alpha_bar) * eps
    eps_pred = eps_model(x_t, t, cond)                                # [B, C, H, W]
    return F.mse_loss(eps_pred, eps)


def rectified_flow_loss(
    vel_model: nn.Module,
    x_1: torch.Tensor,        # [B, C, H, W] clean data latent (t = 1)
    cond: torch.Tensor,       # [B, L, D]
    null_cond: torch.Tensor,  # [B, L, D]
    p_uncond: float = 0.1,
) -> torch.Tensor:
    """Optimal-Transport Conditional Flow Matching loss with logit-normal t sampling."""
    B = x_1.shape[0]
    # Logit-normal timestep sampling (Esser et al., 2024) focuses capacity on mid-range t
    t = torch.sigmoid(torch.randn(B, device=x_1.device, dtype=x_1.dtype))  # [B] in (0, 1)
    t_view = t.view(B, 1, 1, 1)                                            # [B, 1, 1, 1]

    x_0 = torch.randn_like(x_1)                                            # [B, C, H, W] noise
    x_t = (1.0 - t_view) * x_0 + t_view * x_1                              # [B, C, H, W]
    target_v = x_1 - x_0                                                   # [B, C, H, W]

    # Classifier-Free Guidance conditioning dropout
    drop_mask = (torch.rand(B, 1, 1, device=x_1.device) < p_uncond)        # [B, 1, 1]
    eff_cond = torch.where(drop_mask, null_cond, cond)                     # [B, L, D]

    pred_v = vel_model(x_t, t, eff_cond)                                   # [B, C, H, W]
    return F.mse_loss(pred_v, target_v)


@torch.no_grad()
def sample_heun_cfg(
    vel_model: nn.Module,
    shape: tuple,             # (B, C, H, W)
    cond: torch.Tensor,       # [B, L, D]
    null_cond: torch.Tensor,  # [B, L, D]
    num_steps: int = 25,
    cfg_scale: float = 5.0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """2nd-order Heun ODE integrator for Rectified Flow with Classifier-Free Guidance."""
    B = shape[0]
    x = torch.randn(shape, device=device)                             # [B, C, H, W] at t = 0
    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device)       # [num_steps + 1]

    def guided_vel(x_cur: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
        t_batch = t_scalar.expand(B)                                  # [B]
        # Batch conditional + unconditional passes for GPU Tensor Core utilization
        x_in = torch.cat([x_cur, x_cur], dim=0)                       # [2B, C, H, W]
        t_in = torch.cat([t_batch, t_batch], dim=0)                   # [2B]
        c_in = torch.cat([null_cond, cond], dim=0)                    # [2B, L, D]
        v_uncond, v_cond = vel_model(x_in, t_in, c_in).chunk(2, dim=0)
        return v_uncond + cfg_scale * (v_cond - v_uncond)             # [B, C, H, W]

    for i in range(num_steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v0 = guided_vel(x, t0)                                        # [B, C, H, W]
        x_euler = x + dt * v0                                         # Predictor step
        if i < num_steps - 1:
            v1 = guided_vel(x_euler, t1)                              # Corrector evaluation
            x = x + 0.5 * dt * (v0 + v1)                              # Trapezoidal update
        else:
            x = x_euler
    return x
```

**Production Stability and Systems Notes:**
* **Exponential Moving Average (EMA):** Maintain an FP32 shadow copy of model weights updated as $\theta_{\text{EMA}} \leftarrow 0.9999\,\theta_{\text{EMA}} + 0.0001\,\theta$. Raw SGD/AdamW diffusion checkpoints exhibit severe high-frequency artifacts without EMA smoothing.
* **Latent Standardization:** VAEs produce latents whose empirical standard deviation differs from $1.0$; multiplying by a calibrated scaling constant ensures unit variance at $t = 0/1$ so the noise schedule's signal-to-noise ratio matches theoretical assumptions.
* **Zero-Terminal-SNR & $v$-Prediction:** Standard discrete schedules leave a tiny residual signal $\bar{\alpha}_T \approx 0.004 > 0$, leaking low-frequency mean brightness into $\mathbf{x}_T$. Rescaling schedules so $\bar{\alpha}_T = 0$ and training with velocity ($v$-prediction) prevents washed-out medium-gray exposure bias.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

| Generative Paradigm | Training Objective | Typical NFEs | Mode Coverage | Training Stability | Latent/Pixel Scale Efficiency | Primary Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **VAEs** | Variational ELBO | 1 | High | High | Very fast | Blurry reconstructions under factorized Gaussian decoder |
| **GANs (StyleGAN3)** | Minimax adversarial | 1 | Low–Medium | Fragile | Fast inference | Mode collapse; weak open-domain text conditioning |
| **Pixel DDPM** | Noise MSE ($\mathcal{L}_{\text{simple}}$) | 500–1,000 | Very High | Very High | Prohibitive above $256^2$ | Extreme compute cost per step and high NFE latency |
| **Latent Diffusion (U-Net / SDXL)** | Latent $\epsilon$ / $v$-prediction | 25–50 (DPM-Solver) | Very High | Very High | High ($8\times$ VAE compression) | U-Net scaling saturates; VAE blurs tiny typography |
| **Latent Flow-Matching DiT (SD3 / Flux)** | OT Conditional Flow Matching | 15–30 (Euler/Heun) | Very High | Very High | High; clean transformer scaling | Large parameter count (2B–12B) + heavy T5 text encoder |
| **Distilled / Consistency Models** | Trajectory / adversarial distillation | 1–4 | Medium–High | Medium | Sub-second interactive generation | Slight loss of fine micro-texture and diversity vs teacher |

> **Failure Mode:** **Exposure Bias and Non-Zero Terminal SNR.** When a discrete diffusion variance schedule terminates at $\sqrt{\bar{\alpha}_T} > 0$, the denoiser never encounters pure isotropic Gaussian noise during training—it learns to extract the global DC image mean from the tiny leaked signal $\sqrt{\bar{\alpha}_T}\mathbf{x}_0$. At inference, sampling from exact $\mathcal{N}(\mathbf{0}, \mathbf{I})$ has mean zero, trapping generated images near mid-gray luminance and preventing truly dark nocturnal or high-key white scenes. Enforcing Zero-Terminal-SNR (Lin et al., 2024) or using Flow Matching with exact boundary $t = 0$ resolves this completely.

> **Failure Mode:** **CFG Over-Saturation and Semantic Drift.** Raising $w_{\text{cfg}}$ beyond 7–10 amplifies the difference vector $\boldsymbol{\epsilon}_\theta(\cdot, c) - \boldsymbol{\epsilon}_\theta(\cdot, \varnothing)$, frequently pushing predicted latents outside the VAE decoder's valid manifold. The resulting images exhibit neon color clipping, plastic skin textures, and collapsed pose diversity. Mitigations include dynamic thresholding, rescaled CFG (normalizing guided standard deviation back to conditional standard deviation), and guidance distillation.

> **Failure Mode:** **Verbatim Training Data Memorization.** Carlini et al. (2023) demonstrated that diffusion models memorize and regenerate heavily duplicated training images (such as stock photographs or corporate logos paired with unique captions) with near-pixel fidelity. Mitigation requires strict perceptual deduplication (SSCD / pHash clustering) of pretraining corpora, caption diversity augmentation, and differential privacy or output-filtering safeguards.

**Open Research Frontiers:** Major research directions include **unified autoregressive-diffusion multimodal transformers** capable of seamless text reasoning and native image/video synthesis, **discrete masked diffusion models** bringing parallel non-autoregressive generation to text and biological sequence design, **1-step shortcut and mean-flow models** eliminating multi-step ODE integration without adversarial instability, and **spatiotemporal video world models** enforcing 3D physical consistency over minute-long horizons.

---

## 5. Graduate Seminar Self-Check

:::exercise Closed-Form Forward Marginal of DDPM by Induction
Using the Markov transition $q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\sqrt{\alpha_t}\mathbf{x}_{t-1}, (1 - \alpha_t)\mathbf{I})$ where $\alpha_t = 1 - \beta_t$, prove by mathematical induction that for every $t \ge 1$:
$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\bar{\boldsymbol{\epsilon}}_t, \qquad \bar{\boldsymbol{\epsilon}}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \qquad \bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s
$$
:::solution
**Base case ($t = 1$):** By definition of the first transition, $\mathbf{x}_1 = \sqrt{\alpha_1}\,\mathbf{x}_0 + \sqrt{1 - \alpha_1}\,\boldsymbol{\epsilon}_1$ with $\boldsymbol{\epsilon}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $\bar{\alpha}_1 = \alpha_1$. The claim holds.

**Inductive step:** Assume the identity holds for $t - 1$: $\mathbf{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}}\,\bar{\boldsymbol{\epsilon}}_{t-1}$ with $\bar{\boldsymbol{\epsilon}}_{t-1} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. Applying the step-$t$ transition with fresh independent noise $\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:

$$
\begin{aligned}
\mathbf{x}_t &= \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_t \\
&= \sqrt{\alpha_t \bar{\alpha}_{t-1}}\,\mathbf{x}_0 + \underbrace{\sqrt{\alpha_t(1 - \bar{\alpha}_{t-1})}\,\bar{\boldsymbol{\epsilon}}_{t-1} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_t}_{\mathbf{z}}
\end{aligned}
$$

Because $\bar{\boldsymbol{\epsilon}}_{t-1}$ and $\boldsymbol{\epsilon}_t$ are independent zero-mean isotropic Gaussians, their linear combination $\mathbf{z}$ is a zero-mean Gaussian whose isotropic variance equals the sum of squared coefficients:

$$
\sigma_z^2 = \alpha_t(1 - \bar{\alpha}_{t-1}) + (1 - \alpha_t) = \alpha_t - \alpha_t \bar{\alpha}_{t-1} + 1 - \alpha_t = 1 - \bar{\alpha}_t
$$

Thus $\mathbf{z} \stackrel{d}{=} \sqrt{1 - \bar{\alpha}_t}\,\bar{\boldsymbol{\epsilon}}_t$ with $\bar{\boldsymbol{\epsilon}}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, and $\sqrt{\alpha_t \bar{\alpha}_{t-1}} = \sqrt{\bar{\alpha}_t}$, completing the induction.
:::

:::exercise Exact Gradient Equivalence of Conditional and Marginal Flow Matching
Let $v_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$ denote the intractable marginal velocity field induced by conditioning variable $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1)$, and define the marginal objective $\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, \mathbf{x}_t}[\|v_\theta(\mathbf{x}_t, t) - v_t(\mathbf{x}_t)\|_2^2]$ and conditional objective $\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, \mathbf{z}, \mathbf{x}_t \mid \mathbf{z}}[\|v_\theta(\mathbf{x}_t, t) - \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\|_2^2]$. Prove that $\nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)$ for all $\theta$.
:::solution
Expand the squared Euclidean norm in $\mathcal{L}_{\text{CFM}}(\theta)$:

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, \mathbf{z}, \mathbf{x}_t} \Big[ \|v_\theta(\mathbf{x}_t, t)\|_2^2 - 2\langle v_\theta(\mathbf{x}_t, t),\, \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\rangle + \|\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\|_2^2 \Big]
$$

The third term does not depend on $\theta$. Applying the law of iterated expectations (tower property) to the cross-term by conditioning on $(t, \mathbf{x}_t)$:

$$
\begin{aligned}
\mathbb{E}_{t, \mathbf{z}, \mathbf{x}_t} \big[ \langle v_\theta(\mathbf{x}_t, t),\, \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\rangle \big] &= \mathbb{E}_{t, \mathbf{x}_t} \Big[ \big\langle v_\theta(\mathbf{x}_t, t),\; \mathbb{E}[\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z}) \mid \mathbf{x}_t] \big\rangle \Big] \\
&= \mathbb{E}_{t, \mathbf{x}_t} \big[ \langle v_\theta(\mathbf{x}_t, t),\, v_t(\mathbf{x}_t)\rangle \big]
\end{aligned}
$$

Comparing with the expansion of $\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, \mathbf{x}_t}[\|v_\theta(\mathbf{x}_t, t)\|_2^2 - 2\langle v_\theta(\mathbf{x}_t, t), v_t(\mathbf{x}_t)\rangle + \|v_t(\mathbf{x}_t)\|_2^2]$, we see that $\mathcal{L}_{\text{CFM}}(\theta) = \mathcal{L}_{\text{FM}}(\theta) + C$, where $C = \mathbb{E}[\|\mathbf{u}_t\|_2^2] - \mathbb{E}[\|v_t\|_2^2]$ is strictly independent of $\theta$. Taking gradients with respect to $\theta$ gives $\nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)$ identically.
:::

:::exercise Latent Space Attention Compression and CFG Inference Overhead
A Diffusion Transformer (DiT) uses patch size $P = 2$ and hidden dimension $D = 1152$.
1. Calculate the exact token count $N$ and the ratio of self-attention FLOPs ($\propto N^2 D$) when operating directly on a $512 \times 512$ pixel image versus an $8\times$-downsampled VAE latent tensor of spatial size $64 \times 64$.
2. If sampling with a 2nd-order Heun ODE solver takes $S = 25$ steps with Classifier-Free Guidance ($w_{\text{cfg}} = 5.0$), how many total neural network forward evaluations (per single image) are executed?
:::solution
1. **Token count and attention FLOPs ratio:**
   * Pixel-space $512 \times 512$ with $P = 2$: $N_{\text{pix}} = (512 / 2)^2 = 256^2 = 65{,}536$ tokens.
   * Latent-space $64 \times 64$ with $P = 2$: $N_{\text{lat}} = (64 / 2)^2 = 32^2 = 1{,}024$ tokens.
   * The token count drops by $65{,}536 / 1{,}024 = 64\times$. Because global self-attention scales as $O(N^2 D)$, the attention FLOPs ratio is:
     $$
     \frac{N_{\text{pix}}^2}{N_{\text{lat}}^2} = 64^2 = 4{,}096\times
     $$
   Latent compression makes high-resolution DiT training and inference computationally feasible by reducing attention cost by more than three orders of magnitude.

2. **Total NFEs for Heun + CFG:**
   A 2nd-order Heun solver evaluates the vector field twice per step (predictor + corrector), except on the final step where an Euler step suffices (1 evaluation), yielding $2(S - 1) + 1 = 2S - 1$ ODE vector-field evaluations. For $S = 25$, that is $49$ guided evaluations. Because Classifier-Free Guidance requires both a conditional and an unconditional pass per evaluation, the total number of single-image network forward passes is:
   $$
   \text{Total NFEs} = 2 \times (2 \cdot 25 - 1) = 98 \text{ forward passes}
   $$
   In practice, conditional and unconditional branches are stacked into a batch of size $2$ to execute in parallel on GPU Tensor Cores.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Vincent, P. (2011).** *A Connection Between Score Matching and Denoising Autoencoders.* Neural Computation, 23(7), 1661–1674. Proves that minimizing the denoising autoencoder objective is mathematically equivalent to matching the Stein score of a Parzen-smoothed data distribution. Essential theoretical bridge linking denoising neural networks to modern score-based generative modeling.
2. **Sohl-Dickstein, J., Weiss, E. A., Maheswaranathan, N., & Ganguli, S. (2015).** *Deep Unsupervised Learning Using Nonequilibrium Thermodynamics.* Proceedings of the 32nd International Conference on Machine Learning (ICML), PMLR 37, 2256–2265. Introduces the forward-diffusion and learned reverse-denoising framework inspired by nonequilibrium statistical physics, deriving the variational lower bound on data log-likelihood. Required reading for the original thermodynamic formulation of diffusion probabilistic models.
3. **Song, Y., & Ermon, S. (2019).** *Generative Modeling by Estimating Gradients of the Data Distribution.* Advances in Neural Information Processing Systems (NeurIPS), 32, 11895–11907. Proposes Noise Conditional Score Networks (NCSN) trained via multi-scale denoising score matching and sampled via annealed Langevin dynamics, overcoming score estimation collapse in low-density regions. Key paper uniting density-gradient estimation with iterative generative sampling.
4. **Ho, J., Jain, A., & Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* Advances in Neural Information Processing Systems (NeurIPS), 33, 6840–6851, [arXiv:2006.11239](https://arxiv.org/abs/2006.11239). Introduces the simplified $\epsilon$-prediction objective (a reweighted ELBO) and demonstrates high-fidelity image synthesis competitive with GANs. Indispensable reference for discrete-time DDPM parameterization and variance schedule design.
5. **Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021).** *Score-Based Generative Modeling through Stochastic Differential Equations.* International Conference on Learning Representations (ICLR), [arXiv:2011.13456](https://arxiv.org/abs/2011.13456). Unifies DDPM and NCSN as discretizations of continuous-time forward/reverse SDEs and introduces the Probability Flow ODE for exact log-likelihood evaluation and deterministic sampling. Cornerstone mathematical reference for continuous-time diffusion theory.

### Modern Architectures, Clinical & Physical Systems

6. **Ho, J., & Salimans, T. (2022).** *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications. Replaces external classifier gradients with joint conditional/unconditional training via label dropout, enabling tunable fidelity-versus-diversity trade-offs at inference. Standard conditioning mechanism across modern text-to-image, audio, and video diffusion models.
7. **Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022).** *High-Resolution Image Synthesis with Latent Diffusion Models.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 10684–10695, [arXiv:2112.10752](https://arxiv.org/abs/2112.10752). Moves diffusion from pixel space into a perceptually compressed autoencoder latent space with cross-attention conditioning, drastically lowering compute while preserving visual fidelity. Forms the architectural blueprint of Stable Diffusion and modern latent visual generators.
8. **Peebles, W., & Xie, S. (2023).** *Scalable Diffusion Models with Transformers.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 4195–4205, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748). Replaces convolutional U-Nets with patchified Vision Transformers conditioned via adaptive layer normalization (`adaLN-Zero`), establishing clean scaling laws between Gflops and FID. Foundational backbone for frontier image and video diffusion systems.
9. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023).** *Flow Matching for Generative Modeling.* International Conference on Learning Representations (ICLR), [arXiv:2210.02747](https://arxiv.org/abs/2210.02747). Formulates simulation-free training of Continuous Normalizing Flows by regressing vector fields along conditional optimal-transport probability paths. Yields straighter sampling trajectories requiring fewer function evaluations than curved VP-SDE paths.
10. **Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., et al. (2024).** *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235. Combines rectified flow training, logit-normal timestep sampling, and a Multimodal Diffusion Transformer (MMDiT) with separate modality weights for text and image tokens. Demonstrates state-of-the-art typography, prompt adherence, and scaling behavior in Stable Diffusion 3.

### Textbooks, Surveys & Regulatory Standards

11. **Karras, T., Aittala, M., Aila, T., & Laine, S. (2022).** *Elucidating the Design Space of Diffusion-Based Generative Models (EDM).* Advances in Neural Information Processing Systems (NeurIPS), 35, 26565–26577, [arXiv:2206.00364](https://arxiv.org/abs/2206.00364). Disentangles preconditioning, noise schedules, loss weighting, and second-order Heun ODE solvers into a modular engineering taxonomy. Serves as the definitive practical design guide for high-efficiency diffusion training and sampling.
12. **Carlini, N., Hayes, J., Nasr, M., Jagielski, M., Sehwag, V., Tramèr, F., Balle, B., Ippolito, D., & Wallace, E. (2023).** *Extracting Training Data from Diffusion Models.* 32nd USENIX Security Symposium, 5253–5270. Demonstrates that large-scale diffusion models memorize and can verbatim reproduce duplicated training images under targeted prompting, raising privacy and copyright risks. Essential reading for auditing memorization, deduplication, and responsible deployment.
13. **Yang, L., Zhang, Z., Song, Y., Hong, S., Xu, R., Zhao, Y., Zhang, W., Cui, B., & Yang, M.-H. (2023).** *Diffusion Models: A Comprehensive Survey of Methods and Applications.* ACM Computing Surveys, 56(4), Article 105, 1–39. Provides a systematic taxonomy of diffusion formulations, accelerated samplers, likelihood maximization, and cross-domain applications spanning vision, audio, molecules, and text. Ideal reference map for situating specialized papers within the broader literature.
