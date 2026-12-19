# Generative Video and Temporal Simulation: Spatiotemporal Diffusion, Transformers, and World Dynamics

Generating a single lifelike photograph with AI is already impressive—but generating a smooth video is an entirely different leap. In a video, objects must keep their shape as they move, shadows must follow the light, and a ball rolling behind a chair has to come out the other side looking like the exact same ball. Modern **generative video and world-simulation models** teach AI to dream coherent moving scenes that respect time, space, and everyday physics. In this lesson, we start with simple, math-free intuition before diving into the graduate-level engineering of 3D causal variational autoencoders, spacetime Diffusion Transformers (DiT), Rectified Flow, and neural world dynamics.

> **Key Insight:** Replacing fixed-resolution 2D U-Nets with 3D causal latent compression and full-attention Diffusion Transformers unifies images and videos of arbitrary duration and aspect ratio as variable-length sequences of spacetime patches, enabling emergent 3D geometric persistence and smooth camera motion at scale.

---

## 0. From Zero: Explained Simply (No Math Required)

Imagine drawing a classic paper **flipbook** by hand—the kind where you flip the corner of a thick notebook with your thumb and watch a little character run across the page. Painting one pretty picture is manageable. Now imagine trying to paint 120 pages in a row so smoothly that when someone flips through them, a coffee cup slides across a wooden table, splashes warm liquid into the air, casts a moving shadow, and never randomly turns into a teapot halfway through.

That is the challenge of **generative video**. A video is not just a pile of unrelated snapshots; it is a window into a living three-dimensional world that obeys memory, gravity, and perspective. Early video generators tried to stitch still images together one frame at a time, which caused flickering textures, melting hands, and morphing backgrounds. Modern video AI solves this by planning the entire flipbook at once—thinking about space and time together as one connected sculpture of motion.

### How It Works in 3 Simple Steps

1. **Shrink the movie into a compact blueprint:** High-definition video contains hundreds of millions of colored dots every few seconds—far too bulky to edit directly. First, a clever video compressor shrinks both the picture detail and neighboring frames into a tiny, neat 3D summary block, like turning a heavy film reel into an efficient digital storyboard.
2. **Cut the storyboard into space-and-time cubes:** Next, the AI slices that compact movie blueprint into little building blocks that span both space and time—tiny cubes capturing how a patch of sky, water, or fabric changes over a fraction of a second. Every cube gets a built-in GPS tag telling the AI exactly where it sits left-to-right, top-to-bottom, and early-to-late.
3. **Sculpt the whole motion smoothly out of static:** Starting from pure 3D static across the entire timeline, the AI refines all those space-and-time cubes together in parallel. Because cubes from the beginning, middle, and end of the clip can "talk" to each other at every step, the camera glides smoothly, faces stay consistent, and objects follow believable motion—before a final decoder unpacks the finished blueprint back into crisp high-definition video.

### Real-Life Everyday Example

Suppose an independent filmmaker or a science teacher wants a five-second clip of "a paper boat sailing gently down a sunlit rain puddle while a camera follows beside it." Instead of renting waterproof cameras and waiting for a sunny storm, they type that sentence into a video model. The model plans the entire five-second arc together: the boat keeps its exact folded corners as the camera glides alongside, ripples spread outward naturally behind the stern, and reflections of clouds drift consistently across the water surface. The same core engine can even act as a **world simulator**—letting game designers or robot trainers test "what happens if I turn left here?" inside an AI-imagined world.

### What You Just Learned

- **Video is space plus time, not just stacked photos:** Believable video requires object memory, smooth camera perspective, and consistent lighting across every single frame.
- **Compressing first makes big video possible:** Shrinking raw video into a compact 3D blueprint lets the AI focus on motion and storytelling instead of drowning in millions of raw pixels.
- **Planning the whole timeline together stops flicker:** Letting early and late moments coordinate during creation keeps shapes, faces, and physics steady from start to finish.

:::quickcheck Why does planning a whole clip together prevent melting or flickering objects?
Imagine two artists trying to create a five-second animated flipbook of a red bicycle riding past a lamppost. Artist A draws each page one by one, looking only at the single previous page, while Artist B sketches all pages together on a light table so the beginning, middle, and end stay coordinated. Why does Artist B's approach resemble modern video AI and avoid weird visual glitches?
:::answer
When Artist A looks only one page back, tiny errors pile up quickly: by page fifty the bicycle might lose a wheel, change color, or forget what was behind the lamppost. By coordinating the entire timeline together—just like modern video Transformers connecting space-and-time cubes across the whole clip—Artist B keeps the bicycle's shape, color, lighting, and path consistent from the first frame to the last.
:::

---

## 1. Historical Context & Formal Problem Statement

Generative video modeling evolved through four distinct architectural generations, moving from pixel-space extrapolation to scalable latent spacetime Transformers:

- **Recurrent Frame Prediction and Video GANs (2015–2020):** Early approaches trained ConvLSTMs and 3D Generative Adversarial Networks (VGAN, MoCoGAN, DVD-GAN) to factorize video into static content and dynamic motion codes. Pixel-space MSE losses averaged over multimodal futures, yielding blurry predictions after a few frames, while adversarial video objectives suffered severe mode collapse and temporal flicker.
- **Autoregressive Discrete Video Tokenizers (2021–2022):** Inspired by VQ-VAE and GPT, models such as VideoGPT and Phenaki quantized spacetime blocks into discrete visual codebooks and trained causal Transformers to predict future tokens. Although structurally clean, discrete token quantization imposed fidelity ceilings and accumulated exposure bias over long rollouts.
- **2D-Inflated U-Net Latent Video Diffusion (2022–2023):** Video Diffusion Models (Ho et al., 2022) and Stable Video Diffusion (SVD) adapted pretrained image Latent Diffusion Models by inserting factorized 1D temporal convolution and temporal attention layers between frozen or fine-tuned 2D spatial U-Net blocks. This unlocked photorealistic short clips ($2\text{–}4\,\text{s}$), but 2D spatial VAEs lacked temporal compression, causing high-frequency texture shimmering and limited global 3D motion coherence.
- **3D Causal VAEs, Spacetime DiT, and Rectified Flow World Models (2024–Present):** Architectures exemplified by Sora, CogVideoX, HunyuanVideo, and Wan replaced 2D U-Nets with 3D spatiotemporal VAEs (compressing time by $4\times$ and space by $8\times 8$) paired with pure Diffusion Transformers (DiT) trained under flow-matching / Rectified Flow objectives. Joint 3D spacetime attention coupled with 3D Rotary Positional Embeddings (3D RoPE) enabled coherent $5\text{–}20\,\text{s}$ HD trajectories, consistent multi-view camera orbits, and action-conditioned interactive world simulators.

Formally, let $\mathbf{V} \in \mathbb{R}^{T \times H \times W \times 3}$ denote a continuous RGB video clip of $T$ frames at spatial resolution $H \times W$, and let $\mathbf{c}$ denote conditioning information (text prompt embeddings, initial reference frames, camera pose trajectories, or agent control actions). The generative video problem seeks a conditional generative distribution $p_\theta(\mathbf{V} \mid \mathbf{c})$ that simultaneously maximizes:

1. **Per-frame perceptual fidelity** matching natural image statistics;
2. **Temporal coherence** preserving object identity, lighting, and smooth optical flow across $t \in \{1, \dots, T\}$; and
3. **Physical plausibility** respecting 3D projective geometry, occlusion permanence, and dynamical causality.

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $\mathbf{V}$ | $\mathbb{R}^{T \times H \times W \times 3}$ | Raw RGB video tensor ($T$ frames, height $H$, width $W$) |
| $\mathbf{z}_0 = E_\phi(\mathbf{V})$ | $\mathbb{R}^{T' \times H' \times W' \times C}$ | Compressed 3D VAE latent volume ($T' = \lceil T / c_t \rceil$, $H' = H/c_h$, $W' = W/c_w$) |
| $\mathbf{x} \in \mathbb{R}^{N \times d}$ | $\mathbb{R}^{N \times d}$ | Sequence of $N$ spacetime patch tokens entering DiT blocks |
| $(p_t, p_h, p_w)$ | $\mathbb{Z}_+^3$ | Temporal, height, and width patchification strides in DiT |
| $\mathbf{z}_t$ | $\mathbb{R}^{T' \times H' \times W' \times C}$ | Noisy latent state at continuous flow time $t \in [0, 1]$ |
| $\mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c})$ | $\mathbb{R}^{T' \times H' \times W' \times C}$ | Learned conditional velocity field parameterized by DiT weights $\theta$ |
| $w \ge 1$ | $\mathbb{R}_{\ge 1}$ | Classifier-Free Guidance (CFG) extrapolation scale |
| $\mathbf{u}_{t \to t+1}$ | $\mathbb{R}^{H \times W \times 2}$ | Dense 2D optical flow field mapping pixel coordinates from frame $t$ to $t+1$ |

### 3D Causal Spatiotemporal Variational Autoencoder (3D VAE)

Operating directly on pixel space for a $5\,\text{s}$, $24\,\text{fps}$, $1080\text{p}$ clip ($T=120, H=1080, W=1920$) involves $7.46 \times 10^8$ scalar values. A 3D causal VAE compresses $\mathbf{V}$ jointly along time and space by factors $(c_t, c_h, c_w)$ (commonly $(4, 8, 8)$) into a compact latent volume $\mathbf{z}_0 \in \mathbb{R}^{T' \times H' \times W' \times C}$ with $C \in \{16, 32\}$.

> **Definition:** A **3D Causal Convolution** with temporal kernel size $k_t$ pads strictly on the past side ($k_t - 1$ frames before $t = 0$) and zero frames in the future, guaranteeing that latent frame $t'$ depends exclusively on input frames $\le c_t t'$. Consequently, the first frame ($T = 1$) can be encoded independently without temporal leakage, unifying image and video latent spaces.

The 3D VAE is trained by minimizing a regularized perceptual-adversarial negative ELBO:

$$
\mathcal{L}_{\text{3D-VAE}}(\phi, \psi) = \mathbb{E}_{q_\phi(\mathbf{z}_0 \mid \mathbf{V})} \left[\lVert \mathbf{V} - D_\psi(\mathbf{z}_0) \rVert_1 + \lambda_{\text{perc}} \mathcal{L}_{\text{LPIPS}}(\mathbf{V}, D_\psi(\mathbf{z}_0)) + \lambda_{\text{adv}} \mathcal{L}_{\text{GAN}}(D_\psi(\mathbf{z}_0))\right] + \beta_{\text{KL}} D_{\text{KL}}\!\left(q_\phi(\mathbf{z}_0 \mid \mathbf{V}) \,\Vert\, \mathcal{N}(\mathbf{0}, \mathbf{I})\right)
$$

Setting $\beta_{\text{KL}} \in [10^{-6}, 10^{-5}]$ prevents posterior collapse while keeping latent marginals approximately unit-variance for downstream diffusion.

### Diffusion Transformer (DiT) Spacetime Patchification and adaLN-Zero

Given a latent tensor $\mathbf{z}_t \in \mathbb{R}^{T' \times H' \times W' \times C}$, a 3D convolutional patchifier with kernel and stride $(p_t, p_h, p_w)$ converts the volume into a flat sequence of $N$ spacetime tokens of hidden dimension $d$:

$$
N = \left\lfloor \frac{T'}{p_t} \right\rfloor \cdot \left\lfloor \frac{H'}{p_h} \right\rfloor \cdot \left\lfloor \frac{W'}{p_w} \right\rfloor, \qquad \mathbf{X} = \operatorname{Patchify}_{3\text{D}}(\mathbf{z}_t) \in \mathbb{R}^{N \times d}
$$

To support variable video lengths and aspect ratios without interpolating fixed positional grids, each attention head applies **3D Rotary Positional Embeddings (3D RoPE)** by partitioning head dimension $d_h$ into three orthogonal subspaces $(d_t, d_h^{(y)}, d_h^{(x)})$ rotated independently by coordinates $(t_i, y_i, x_i)$:

$$
\mathbf{R}_{3\text{D}}(t_i, y_i, x_i) = \operatorname{diag}\!\left(\mathbf{R}_{\Theta_t}(t_i),\, \mathbf{R}_{\Theta_y}(y_i),\, \mathbf{R}_{\Theta_x}(x_i)\right) \in \mathrm{SO}(d_h)
$$

Because $\mathbf{R}_{3\text{D}}(p_i)^\top \mathbf{R}_{3\text{D}}(p_j) = \mathbf{R}_{3\text{D}}(p_j - p_i)$, attention dot products depend strictly on relative 3D spacetime displacement $(\Delta t, \Delta y, \Delta x)$.

Timestep $t$ and global conditioning $\mathbf{c}_{\text{pool}}$ modulate each DiT block via **adaptive LayerNorm-Zero (adaLN-Zero)**, which regresses six modulation vectors $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2) = \operatorname{MLP}(\mathbf{e}_t + \mathbf{e}_c)$ with zero-initialized gates $\alpha_1, \alpha_2$:

$$
\mathbf{H}' = \mathbf{H} + \alpha_1 \odot \operatorname{MSA}\!\left((1 + \gamma_1) \odot \operatorname{LN}(\mathbf{H}) + \beta_1\right)
$$

$$
\mathbf{H}_{\text{out}} = \mathbf{H}' + \alpha_2 \odot \operatorname{FFN}\!\left((1 + \gamma_2) \odot \operatorname{LN}(\mathbf{H}') + \beta_2\right)
$$

Zero-initializing $\alpha_1, \alpha_2$ forces every DiT block to start training as the identity map, stabilizing optimization at multi-billion-parameter scale.

### Rectified Flow Latent Diffusion and Classifier-Free Guidance (CFG)

While early video models used variance-preserving DDPM schedules, frontier DiT video models adopt **Rectified Flow** (linear interpolant flow matching) between clean latent data $\mathbf{z}_0 \sim p_{\text{data}}$ and standard Gaussian noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:

$$
\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol{\epsilon}, \qquad t \in [0, 1]
$$

Taking the time derivative yields a constant target velocity $\mathbf{v}^* = \frac{d\mathbf{z}_t}{dt} = \boldsymbol{\epsilon} - \mathbf{z}_0$. The DiT network $\mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c})$ is trained under logit-normal timestep weighting $\pi_{\text{ln}}(t)$ (concentrating capacity on intermediate noise levels where global motion structure forms):

$$
\mathcal{L}_{\text{RF}}(\theta) = \mathbb{E}_{t \sim \pi_{\text{ln}},\, \mathbf{z}_0,\, \boldsymbol{\epsilon}} \left[ \left\lVert \mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c}) - (\boldsymbol{\epsilon} - \mathbf{z}_0) \right\rVert_2^2 \right]
$$

> **Proposition:** Under the Rectified Flow linear path $\mathbf{z}_t = (1-t)\mathbf{z}_0 + t\boldsymbol{\epsilon}$, the Bayes-optimal velocity $\mathbf{v}^*(\mathbf{z}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{z}_0 \mid \mathbf{z}_t]$ is algebraically equivalent to the score function $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$ via:

$$
\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = -\frac{\mathbf{z}_t + (1 - t)\,\mathbf{v}^*(\mathbf{z}_t, t)}{t}
$$

To enforce strong text-prompt alignment at inference, **Classifier-Free Guidance (CFG)** randomly drops $\mathbf{c} \leftarrow \varnothing$ during training (e.g., $10\%$ of steps) and extrapolates the conditional velocity away from the unconditional velocity during ODE integration from $t = 1$ down to $t = 0$:

$$
\tilde{\mathbf{v}}_\theta(\mathbf{z}_t, t, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{z}_t, t, \varnothing) + w \left(\mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{z}_t, t, \varnothing)\right)
$$

This corresponds to sampling from a sharpened implicit distribution proportional to $p_t(\mathbf{z}_t) \cdot p_t(\mathbf{c} \mid \mathbf{z}_t)^w$.

### Temporal Coherence and Physical Consistency Formalism

Pure generative denoising does not explicitly enforce Newtonian kinematics. Quantitative temporal consistency is evaluated and regularized via **optical-flow warping error** between adjacent decoded frames $\hat{\mathbf{I}}_t$ and $\hat{\mathbf{I}}_{t+1}$ using an occlusion mask $\mathbf{M}_{\text{occ}} \in \{0, 1\}^{H \times W}$:

$$
\mathcal{L}_{\text{warp}}(\hat{\mathbf{V}}) = \frac{1}{T - 1} \sum_{t=1}^{T-1} \frac{\left\lVert \mathbf{M}_{\text{occ}}^{(t)} \odot \left(\hat{\mathbf{I}}_t - \mathcal{W}(\hat{\mathbf{I}}_{t+1}, \mathbf{u}_{t \to t+1})\right) \right\rVert_1}{\lVert \mathbf{M}_{\text{occ}}^{(t)} \rVert_1}
$$

where $\mathcal{W}(\cdot, \mathbf{u})$ denotes backward bilinear warping along flow $\mathbf{u}_{t \to t+1}$. In action-conditioned world models predicting latent states $\mathbf{z}_{t+1}$ from control $\mathbf{a}_t$, physics consistency additionally tracks **epipolar geometry residuals** ($\mathbf{p}_{t+1}^\top \mathbf{F}_{t \to t+1} \mathbf{p}_t = 0$ for rigid static backgrounds under fundamental matrix $\mathbf{F}$) and multi-step rollout energy drift.

### Asymptotic Complexity: Full 3D vs Factorized Attention

Let $N_t = T'/p_t$ and $N_s = (H'/p_h)(W'/p_w)$, so total spacetime tokens are $N = N_t \cdot N_s$:

- **Full 3D Spacetime Self-Attention:** $\mathcal{O}(L \cdot (N_t N_s)^2 d + L \cdot N_t N_s d^2)$. Captures arbitrary long-range diagonal camera-object motion directly in a single layer, but scales quadratically with both resolution and duration.
- **Factorized Spatial + Temporal Attention:** Alternates spatial attention over $N_s$ tokens per frame and temporal attention over $N_t$ frames per spatial coordinate: $\mathcal{O}(L \cdot (N_t N_s^2 + N_s N_t^2) d)$. Dramatically lowers FLOPs when $N_t$ and $N_s$ are large, yet cannot directly link a fast-moving object at $(t, y_1, x_1)$ to $(t+\Delta t, y_2, x_2)$ without multi-layer message passing.
- **Memory Complexity with FlashAttention-2/3:** Reduces attention activation memory from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$ SRAM-tiled streaming, while multi-GPU **Ring Attention / DeepSpeed-Ulysses** distributes $N$ across $P$ GPUs to achieve $\mathcal{O}(N^2 / P)$ compute per device.

---

## 3. Systems Architecture & Production Implementation

Serving multi-billion-parameter video DiTs in production requires orchestrating four tightly coupled subsystems:

1. **Sequence Parallelism (Ulysses + Ring Attention):** A $10\,\text{s}$ HD latent sequence easily exceeds $N = 80{,}000$ tokens, overflowing single-GPU activation memory during both training and inference. DeepSpeed-Ulysses shards the sequence across $P$ GPUs and executes an all-to-all transpose onto attention heads, while Ring Attention pipelines KV blocks across nodes when $N$ exceeds head count.
2. **Temporal Tiling in 3D VAE Decoding:** Even though diffusion runs on compressed latents $\mathbf{z}_0$, decoding the full pixel tensor $\mathbf{V} \in \mathbb{R}^{120 \times 1080 \times 1920 \times 3}$ at once spikes VRAM above $40\,\text{GB}$. Production pipelines decode overlapping temporal slices of $8\text{–}16$ latent frames using causal feature caches and linear cross-fading at tile boundaries.
3. **Timestep Shift and Step Distillation:** High-resolution videos contain much higher spatial redundancy than low-resolution images; shifting the noise schedule via $t' = \frac{\alpha t}{1 + (\alpha - 1) t}$ with $\alpha \in [3, 7]$ allocates more ODE steps to high-noise macro-motion formation. Progressive / consistency distillation further compresses $50$-step CFG sampling down to $4\text{–}8$ deterministic steps.
4. **Prompt Re-Captioning and Multimodal Text Encoders:** Short user prompts are expanded by an LLM into dense cinematographic descriptions (camera lens, lighting, trajectory) encoded by dual text backbones (e.g., T5-XXL + CLIP or a frozen MLLM) injected via cross-attention or MMDiT joint attention.

The PyTorch reference implementation below builds a clean 3D Spacetime Patchifier, an adaLN-Zero DiT Block, and a Rectified Flow CFG Euler sampler with explicit tensor shape tracking.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpacetimePatchify3D(nn.Module):
    """Projects 3D VAE video latents into a sequence of spacetime DiT tokens."""

    def __init__(
        self,
        in_channels: int = 16,
        hidden_dim: int = 768,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, z: torch.Tensor):
        # z: [B, C, T', H', W']
        x = self.proj(z)  # [B, D, T_p, H_p, W_p]
        grid_shape = x.shape[2:]  # (T_p, H_p, W_p)
        tokens = x.flatten(2).transpose(1, 2)  # [B, N, D], N = T_p * H_p * W_p
        return tokens, grid_shape


class AdaLNZeroDiTBlock(nn.Module):
    """Diffusion Transformer block with adaptive LayerNorm-Zero conditioning."""

    def __init__(self, hidden_dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        # Regress (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        nn.init.zeros_(self.ada_mlp[1].weight)
        nn.init.zeros_(self.ada_mlp[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D], cond: [B, D] (timestep + pooled text embedding)
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_mlp(cond).chunk(6, dim=-1)
        # Unsqueeze to [B, 1, D] for broadcasting over N spacetime tokens
        h1 = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)  # [B, N, D]
        x = x + gate1.unsqueeze(1) * attn_out

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.ffn(h2)  # [B, N, D]
        return x


class MiniVideoDiT(nn.Module):
    """Minimal 3D Latent Video Diffusion Transformer with Rectified Flow CFG sampling."""

    def __init__(
        self,
        in_channels: int = 16,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patchify = SpacetimePatchify3D(in_channels, hidden_dim, patch_size)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.blocks = nn.ModuleList(
            [AdaLNZeroDiTBlock(hidden_dim, num_heads) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        patch_vol = patch_size[0] * patch_size[1] * patch_size[2]
        self.unpatch_proj = nn.Linear(hidden_dim, in_channels * patch_vol)
        nn.init.zeros_(self.unpatch_proj.weight)
        nn.init.zeros_(self.unpatch_proj.bias)

    def unpatchify(self, tokens: torch.Tensor, grid_shape: tuple[int, int, int]) -> torch.Tensor:
        # tokens: [B, N, C * p_t * p_h * p_w] -> [B, C, T', H', W']
        b = tokens.shape[0]
        tp, hp, wp = grid_shape
        pt, ph, pw = self.patch_size
        x = tokens.view(b, tp, hp, wp, self.in_channels, pt, ph, pw)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(b, self.in_channels, tp * pt, hp * ph, wp * pw)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        # z_t: [B, C, T', H', W'], t: [B, 1], text_emb: [B, D]
        tokens, grid_shape = self.patchify(z_t)  # [B, N, D]
        cond = self.time_mlp(t) + text_emb  # [B, D]
        for blk in self.blocks:
            tokens = blk(tokens, cond)
        vel_tokens = self.unpatch_proj(self.final_norm(tokens))  # [B, N, C*vol]
        return self.unpatchify(vel_tokens, grid_shape)  # [B, C, T', H', W']

    @torch.no_grad()
    def sample_rectified_flow_cfg(
        self,
        shape: tuple[int, int, int, int, int],
        cond_emb: torch.Tensor,
        uncond_emb: torch.Tensor,
        steps: int = 25,
        cfg_scale: float = 6.0,
        shift_alpha: float = 3.0,
    ) -> torch.Tensor:
        # Integrates from pure noise (t=1) to clean latent (t=0)
        device = cond_emb.device
        z = torch.randn(shape, device=device)  # [B, C, T', H', W']
        u = torch.linspace(1.0, 0.0, steps + 1, device=device)
        # Resolution-dependent timestep shift
        timesteps = (shift_alpha * u) / (1.0 + (shift_alpha - 1.0) * u)

        for i in range(steps):
            t_curr, t_next = timesteps[i], timesteps[i + 1]
            dt = t_next - t_curr  # negative step integrating 1 -> 0
            t_batch = torch.full((shape[0], 1), t_curr.item(), device=device)
            v_uncond = self.forward(z, t_batch, uncond_emb)
            v_cond = self.forward(z, t_batch, cond_emb)
            v_guided = v_uncond + cfg_scale * (v_cond - v_uncond)
            z = z + dt * v_guided
        return z  # [B, C, T', H', W']
```

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Generative video evaluation requires multi-dimensional benchmarks such as **VBench** (decomposing subject consistency, motion smoothness, aesthetic quality, and temporal flickering) alongside Frechet Video Distance (FVD), because FVD alone correlates poorly with human perception of physical correctness.

| Architecture Class | Representative Systems | Latent Compression | Temporal Coherence | 3D Physical Realism | Inference Cost (5s 720p) | Interactive Control |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **3D GAN / Recurrent Pixel** | DVD-GAN, MoCoGAN | None (pixel space) | Low ($< 2\,\text{s}$ before collapse) | Very low; blur & mode collapse | Very low | Limited latent vector |
| **2D-Inflated U-Net LDM** | Video LDM, Stable Video Diffusion | 2D VAE ($1\times 8 \times 8$) | Moderate; fine-texture flicker | Moderate; short camera pans | Moderate ($1\text{–}2$ A100-min eq.) | Image-to-video / camera LoRA |
| **Factorized Space-Time DiT** | Latte, Open-Sora 1.x | 3D Causal VAE ($4\times 8 \times 8$) | High across $4\text{–}8\,\text{s}$ | Moderate-high; struggles on fast occlusion | Moderate-high | Text + image conditioning |
| **Full 3D Spacetime DiT + RF** | Sora, CogVideoX, HunyuanVideo, Wan | 3D Causal VAE ($4\times 8 \times 8$) | Very high ($10\text{–}20\,\text{s}$ multi-shot) | High geometric persistence; emergent lighting | High ($\mathcal{O}(N^2)$ attention) | Text, keyframe, camera trajectory |
| **Causal Autoregressive World Model** | GameNGen, Genie, Oasis | Frame/chunk VAE + KV-cache | Streaming indefinite (drifts over time) | High locally; degrades in long rollouts | Real-time ($10\text{–}30\,\text{fps}$ distilled) | Frame-level action/keyboard input |

> **Failure Mode:** **Violation of Conservation Laws and Object Permanence.** Because standard Rectified Flow maximizes statistical visual likelihood rather than solving rigid-body or fluid PDEs, video DiTs routinely violate conservation of mass and momentum: a glass shatters without fluid spilling accurately, fingers merge or multiply during hand-object contact, or an occluded pedestrian transforms identity upon emerging from behind a pillar. Visual plausibility masks the absence of an explicit 3D physical state simulator.

> **Failure Mode:** **Autoregressive Rollout Drift and Long-Horizon Forgetting.** In interactive causal world models that condition each new frame on previously generated frames, tiny per-step distribution errors compound exponentially. Without explicit 3D scene memory or retrieval over past keyframes, turning a virtual camera $360^\circ$ frequently reveals a hallucinated room that contradicts the original geometry.

> **Failure Mode:** **CFG Oversaturation and High-Frequency Flicker.** Setting Classifier-Free Guidance $w > 9$ to force strict prompt adherence inflates the variance of predicted velocities, saturating color channels into cartoonish contrast and inducing temporal jitter across fine textures (foliage, water ripples, text signage). Dynamic CFG rescaling and APG (Adaptive Projected Guidance) are required to damp orthogonal overshoot.

### Open Research Frontiers

1. **Physics-Grounded World Simulators:** Integrating differentiable rigid-body engines, 3D Gaussian Splatting representations, or explicit camera/object pose conditioning to guarantee exact conservation laws and 3D geometric consistency across arbitrary camera trajectories.
2. **Sub-Quadratic Linear/Sparse Video Attention:** Replacing dense $\mathcal{O}(N^2)$ 3D attention with hardware-aware block-sparse spacetime attention (e.g., sliding 3D tile attention or state-space hybrids) to unlock native $4\text{K}$ $60\,\text{fps}$ minute-long generation.
3. **Joint Audio-Visual Synchronization:** Co-generating synchronized 3D video latents and neural audio codec latents inside a unified multimodal DiT so footsteps, speech lip-sync, and acoustic reverberation match visual collisions natively.

---

## 5. Graduate Seminar Self-Check

:::exercise Spacetime Token Count and Attention Scaling
Consider a $1080\text{p}$ ($H = 1088, W = 1920$, padded to multiples of $16$) video clip lasting $5\,\text{s}$ at $24\,\text{fps}$ ($T = 120$ frames). It is encoded by a 3D causal VAE with compression factors $(c_t, c_h, c_w) = (4, 8, 8)$ and fed into a DiT with patch size $(p_t, p_h, p_w) = (1, 2, 2)$ and hidden dimension $d = 2048$.
1. Calculate the latent tensor dimensions $(T', H', W')$ and the total number of spacetime tokens $N$.
2. Compute the ratio of attention dot-product operations between Full 3D Self-Attention ($N^2$) and Factorized Spatial+Temporal Attention ($N_t N_s^2 + N_s N_t^2$).
3. How many gigabytes would a single materialized FP16 attention score matrix ($N \times N$) per head occupy without FlashAttention?
:::solution
1. Applying the 3D VAE compression $(4, 8, 8)$:

$$
T' = \frac{120}{4} = 30, \qquad H' = \frac{1088}{8} = 136, \qquad W' = \frac{1920}{8} = 240
$$

Applying the DiT patchifier $(1, 2, 2)$ gives temporal tokens $N_t$ and per-frame spatial tokens $N_s$:

$$
N_t = \frac{30}{1} = 30, \qquad N_s = \frac{136}{2} \times \frac{240}{2} = 68 \times 120 = 8{,}160
$$

$$
N = N_t \cdot N_s = 30 \times 8{,}160 = 244{,}800 \text{ tokens}
$$

2. Comparing dot-product pair counts:
- Full 3D Self-Attention: $N^2 = (30 \times 8{,}160)^2 = 900 \cdot N_s^2 \approx 5.993 \times 10^{10}$ pairs.
- Factorized Attention: $N_t N_s^2 + N_s N_t^2 = 30 N_s^2 + 900 N_s \approx 30.11 \cdot N_s^2 \approx 2.005 \times 10^9$ pairs.
The speedup ratio in attention pairs is:

$$
\frac{N^2}{N_t N_s^2 + N_s N_t^2} = \frac{N_t N_s}{N_s + N_t} = \frac{30 \times 8{,}160}{8{,}160 + 30} \approx 29.89\times
$$

3. A single FP16 ($2\,\text{bytes}$) $N \times N$ score matrix requires:

$$
\text{Memory} = 244{,}800^2 \times 2\,\text{bytes} \approx 1.199 \times 10^{11}\,\text{bytes} \approx 111.6\,\text{GiB per head!}
$$

Even for a single attention head (out of $16\text{–}32$ heads), materializing the full score matrix exceeds an entire $80\,\text{GB}$ H100 GPU, explaining why FlashAttention (zero $N \times N$ HBM materialization) and Sequence Parallelism are mathematically mandatory for HD 3D video DiTs.
:::

:::exercise Rectified Flow Velocity and Score Equivalence
Let $\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ independent of $\mathbf{z}_0$.
1. Using Tweedie's formula for Gaussian noise corruption, derive the exact relation between the marginal score $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$ and the conditional expectation $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t]$.
2. Express the Bayes-optimal Rectified Flow velocity $\mathbf{v}^*(\mathbf{z}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{z}_0 \mid \mathbf{z}_t]$ purely in terms of $\mathbf{z}_t$, $t$, and $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$.
:::solution
1. Conditioned on $\mathbf{z}_0$, $\mathbf{z}_t \sim \mathcal{N}((1 - t)\mathbf{z}_0, t^2 \mathbf{I})$, so the conditional score is:

$$
\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t \mid \mathbf{z}_0) = -\frac{\mathbf{z}_t - (1 - t)\mathbf{z}_0}{t^2} = -\frac{\boldsymbol{\epsilon}}{t}
$$

Taking the posterior expectation over $\mathbf{z}_0 \mid \mathbf{z}_t$ (via Bayes' identity $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = \mathbb{E}[\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t \mid \mathbf{z}_0) \mid \mathbf{z}_t]$) gives:

$$
\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = -\frac{1}{t}\,\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] \implies \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] = -t\,\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)
$$

2. From $\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\boldsymbol{\epsilon}$, solve for $\mathbf{z}_0 = \frac{\mathbf{z}_t - t\boldsymbol{\epsilon}}{1 - t}$ (for $t \in (0, 1)$) and substitute into $\mathbf{v}^*(\mathbf{z}_t, t)$:

$$
\mathbf{v}^*(\mathbf{z}_t, t) = \mathbb{E}\!\left[\boldsymbol{\epsilon} - \frac{\mathbf{z}_t - t\boldsymbol{\epsilon}}{1 - t} \,\middle|\, \mathbf{z}_t\right] = \frac{\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] - \mathbf{z}_t}{1 - t}
$$

Substituting $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] = -t\,\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$ yields the exact identity:

$$
\mathbf{v}^*(\mathbf{z}_t, t) = -\frac{\mathbf{z}_t + t\,\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)}{1 - t} \iff \nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = -\frac{\mathbf{z}_t + (1 - t)\,\mathbf{v}^*(\mathbf{z}_t, t)}{t}
$$

This proves that Rectified Flow training directly recovers the probability flow ODE of score-based diffusion without singular weighting near $t \to 0$ or $t \to 1$.
:::

:::exercise Classifier-Free Guidance Variance Amplification
Suppose the unconditional velocity distribution at a fixed $(\mathbf{z}_t, t)$ has isotropic Gaussian prior $p(\mathbf{z}_0) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, while the conditional distribution given prompt $\mathbf{c}$ is $p(\mathbf{z}_0 \mid \mathbf{c}) = \mathcal{N}(\boldsymbol{\mu}_c, \sigma_c^2 \mathbf{I})$ with $\sigma_c^2 < 1$. Show how CFG guidance scale $w > 1$ modifies the effective mean and variance of the implicit target distribution $p_w(\mathbf{z}_0 \mid \mathbf{c}) \propto p(\mathbf{z}_0)^{1-w} p(\mathbf{z}_0 \mid \mathbf{c})^w$, and explain why large $w$ degrades video realism.
:::solution
Taking the log-density up to additive constants:

$$
\log p_w(\mathbf{z}_0 \mid \mathbf{c}) = -\frac{1 - w}{2}\lVert \mathbf{z}_0 \rVert_2^2 - \frac{w}{2\sigma_c^2}\lVert \mathbf{z}_0 - \boldsymbol{\mu}_c \rVert_2^2 + \text{const}
$$

Completing the square reveals that $p_w(\mathbf{z}_0 \mid \mathbf{c}) = \mathcal{N}(\boldsymbol{\mu}_w, \sigma_w^2 \mathbf{I})$ with effective precision (inverse variance) and mean:

$$
\frac{1}{\sigma_w^2} = (1 - w) + \frac{w}{\sigma_c^2} = 1 + w\left(\frac{1}{\sigma_c^2} - 1\right), \qquad \boldsymbol{\mu}_w = \frac{w / \sigma_c^2}{1 + w(1/\sigma_c^2 - 1)}\,\boldsymbol{\mu}_c
$$

As $w$ increases above $1$:
1. The effective variance $\sigma_w^2$ shrinks strictly toward $0$ (suppressing natural stochastic diversity in motion and texture).
2. If $\sigma_c^2 \approx 1$ (broad conditional modes), the mean is pushed past $\boldsymbol{\mu}_c$ along the conditioning direction toward extreme out-of-distribution norms ($\lVert \boldsymbol{\mu}_w \rVert > \lVert \boldsymbol{\mu}_c \rVert$), manifesting visually as oversaturated colors, unnatural high-contrast edges, and temporal shimmer when decoded through the 3D VAE.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Ha, D., & Schmidhuber, J. (2018).** *Recurrent World Models Facilitate Policy Evolution.* Advances in Neural Information Processing Systems (NeurIPS), 31, 2450–2462. Couples a variational autoencoder with a recurrent mixture-density dynamics model to learn compact latent world simulators where policies can be trained entirely "in dreams." Foundational paradigm connecting generative visual modeling to predictive world simulation.
2. **Ho, J., Jain, A., & Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* Advances in Neural Information Processing Systems (NeurIPS), 33, 6840–6851, [arXiv:2006.11239](https://arxiv.org/abs/2006.11239). Introduces the discrete-time denoising diffusion objective and iterative reverse sampling that underpin modern generative video architectures. Required theoretical starting point before extending diffusion from 2D spatial grids to 3D spatiotemporal tensors.
3. **Ho, J., & Salimans, T. (2022).** *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications. Demonstrates how interpolating conditional and unconditional denoising scores controls semantic prompt fidelity without an auxiliary classifier. Critical mechanism for steering long-horizon text-to-video synthesis while avoiding visual oversaturation.
4. **Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022).** *High-Resolution Image Synthesis with Latent Diffusion Models.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 10684–10695, [arXiv:2112.10752](https://arxiv.org/abs/2112.10752). Compresses high-dimensional visual data into a perceptual VAE latent manifold prior to diffusion, making high-resolution generation computationally tractable. Directly generalizes to the 3D causal spatio-temporal VAEs used in modern video generators.
5. **Ho, J., Salimans, T., Gritsenko, A., Chan, W., Norouzi, M., & Fleet, D. J. (2022).** *Video Diffusion Models.* Advances in Neural Information Processing Systems (NeurIPS), 35, 8633–8646. Extends 2D diffusion U-Nets to factorized 3D space-time architectures with joint image-video training and reconstruction-guided autoregressive extension. Seminal paper establishing the feasibility of diffusion-based video synthesis.

### Modern Architectures, Clinical & Physical Systems

6. **Peebles, W., & Xie, S. (2023).** *Scalable Diffusion Models with Transformers (DiT).* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 4195–4205, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748). Demonstrates that isotropic Vision Transformers conditioned with adaptive layer normalization scale predictably as diffusion backbones. Provided the core architectural shift enabling variable-resolution, variable-duration spacetime patch modeling.
7. **Liu, X., Gong, C., & Liu, Q. (2023).** *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* International Conference on Learning Representations (ICLR), [arXiv:2209.03003](https://arxiv.org/abs/2209.03003). Learns ordinary differential equation transport along straight linear interpolations between noise and data, and introduces reflow distillation to straighten trajectories further. Enables fast, stable sampling essential for high-compute video transformers.
8. **Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., et al. (2023).** *Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets.* Stability AI Technical Report. Establishes a three-stage video training recipe—text-to-image pretraining, large-scale curated video pretraining with optical-flow filtering, and high-resolution fine-tuning—showing that dataset curation dominates raw scale. Practical engineering reference for production video diffusion pipelines.
9. **Brooks, T., Peebles, B., Holmes, C., DePue, W., Guo, Y., Jing, L., et al. (2024).** *Video Generation Models as World Simulators.* OpenAI Technical Report. Introduces spacetime latent patches processed by a large-scale Diffusion Transformer (Sora) across native aspect ratios and durations, exhibiting emergent 3D geometric consistency and object permanence. Landmark report framing scaled video generators as general-purpose visual simulators.
10. **Bruce, J., Dennis, M. D., Edwards, A., Parker-Holder, J., Shi, Y., Hughes, E., et al. (2024).** *Genie: Generative Interactive Environments.* Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235. Trains an 11B-parameter spatiotemporal tokenizer, latent action model, and dynamics transformer unsupervised from internet video to synthesize playable, action-controllable worlds. Bridges passive video synthesis and interactive world simulation.

### Textbooks, Surveys & Regulatory Standards

11. **Unterthiner, T., van Steenkiste, S., Kurach, K., Marinier, R., Michalski, M., & Gelly, S. (2019).** *FVD: A New Metric for Video Generation.* ICLR 2019 Workshop on Deep Generative Models for Highly Structured Data. Introduces Fréchet Video Distance (FVD) using Inflated 3D ConvNet (I3D) spatiotemporal features to jointly evaluate per-frame quality and temporal coherence. Remains the standard distributional baseline metric alongside modern fine-grained video benchmarks.
12. **Huang, Z., He, Y., Yu, J., Zhang, F., Si, C., Jiang, Y., et al. (2024).** *VBench: Comprehensive Benchmark Suite for Video Generative Models.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 21807–21818. Decomposes video generation evaluation into 16 fine-grained dimensions—including subject consistency, motion smoothness, dynamic degree, and spatial relationships—validated against human preference ratings. Essential diagnostic standard exposing failure modes hidden by aggregate FVD scores.
13. **Coalition for Content Provenance and Authenticity (C2PA) (2024).** *C2PA Technical Specification (v2.1): Content Credentials for Media Provenance.* Joint Development Foundation Projects, LLC. Defines cryptographic manifest structures and hardware/software signing standards for binding provenance metadata to synthetic images, audio, and video. Industry-standard technical framework for media authenticity, watermarking interoperability, and governance of generative video.
