# Multimodal Artificial Intelligence: Contrastive Alignment, Cross-Modal Fusion, and Native Tokenization

Modern artificial intelligence is transitioning from unimodal text engines toward unified **multimodal foundation models** capable of jointly perceiving, reasoning over, and generating text, high-resolution imagery, streaming audio, video, and physical robot actions. Architectural evolution across this field reflects a steady collapse of modality silos—progressing from dual-encoder contrastive alignment (**CLIP**, **SigLIP**), through adapter-bridged vision-language models (**Flamingo**, **BLIP-2**, **LLaVA**), to **native early-fusion architectures** that map every sensory stream into a single shared token sequence and Transformer backbone. Understanding these systems requires mastering the information-theoretic foundations of contrastive learning, the geometry of cross-modal representation spaces, and the sequence-length complexity bottlenecks induced by dense visual and temporal signals.

> **Key Insight:** Early-fusion multimodal models eliminate the lossy transcription bottleneck of cascaded pipelines by projecting heterogeneous modalities into a single shared representation space before self-attention, enabling token-level cross-modal interactions from Layer 1—at the cost of severe visual token inflation and cross-modal optimization instability.

---

## 1. Historical Context & Formal Problem Statement

First-generation multimodal systems operated as brittle **cascaded pipelines**: an Automatic Speech Recognition (ASR) network transcribed audio to text, an object detector extracted bounding-box tags, a language model reasoned solely over text, and a Text-to-Speech (TTS) synthesizer vocalized the reply. Cascading discards prosody, spatial layout, and visual micro-details at every interface while compounding latency and error rates multiplicatively across stages.

The modern paradigm emerged in three distinct waves:
1. **Contrastive Dual-Encoder Alignment (2021–2023):** Radford et al. (2021) introduced **CLIP**, aligning a Vision Transformer (ViT) and a text Transformer via symmetric InfoNCE loss over 400 million web image-text pairs. This established zero-shot visual recognition and provided reusable vision backbones, later refined by **SigLIP** (Zhai et al., 2023) to eliminate global batch normalization dependencies.
2. **Late-Fusion Modular Connectors (2022–2023):** To endow frozen LLMs with visual reasoning, **Flamingo** (Alayrac et al., 2022) injected gated cross-attention layers conditioned on Perceiver Resampler visual tokens; **BLIP-2** (Li et al., 2023) bridged frozen vision and language models via a lightweight Querying Transformer (Q-Former); and **LLaVA** (Liu et al., 2023) proved that a simple two-layer MLP projecting ViT patch embeddings directly into the LLM's input token space achieves competitive multimodal instruction following.
3. **Native Early-Fusion & Omnidirectional Models (2024–present):** Systems such as **Chameleon** (Team et al., 2024), Gemini, GPT-4o, and **Vision-Language-Action (VLA)** models (Brohan et al., 2023) unify discrete or continuous tokenizers across text, images, audio, and robotic control into a single autoregressive (or hybrid autoregressive-diffusion) backbone trained end-to-end on interleaved sequences.

Formally, let $\mathcal{M} = \{\text{text}, \text{img}, \text{aud}, \text{vid}, \text{act}\}$ denote a set of sensory and motor modalities, each with modality-specific encoder/tokenizer $\mathcal{E}_m : \mathcal{X}_m \to \mathcal{S}_m$ producing a sequence of $N_m$ discrete tokens or continuous embeddings in $\mathbb{R}^d$. Given an interleaved multimodal sequence $X = (x^{(1)}, x^{(2)}, \dots, x^{(K)})$ with $x^{(k)} \in \mathcal{X}_{m_k}$, the unified multimodal modeling problem learns parameters $\theta$ maximizing either cross-modal mutual information $I(\mathcal{E}_{m_1}(x^{(1)}); \mathcal{E}_{m_2}(x^{(2)}))$ (alignment) or the joint interleaved autoregressive likelihood:

$$
\max_{\theta} \; \mathbb{E}_{X \sim \mathcal{D}_{\text{multi}}} \left[ \sum_{t=1}^{S} \log P_\theta\!\left(w_t \mid w_{<t}\right) \right], \qquad w_t \in \bigcup_{m \in \mathcal{M}} \mathcal{V}_m.
$$

---

## 2. Mathematical Foundations & Formalism

### Notation

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $(I_i, T_i)$ | $\mathbb{R}^{C \times H \times W} \times \mathcal{V}_{\text{txt}}^{S_t}$ | Paired image and text caption in a minibatch of size $N$ |
| $f_I, f_T$ | $\mathcal{X}_I \to \mathbb{R}^d, \; \mathcal{X}_T \to \mathbb{R}^d$ | Image and text encoder projection networks |
| $u_i, v_i$ | $\mathbb{S}^{d-1} \subset \mathbb{R}^d$ | $L_2$-normalized image and text embeddings ($\|u_i\|_2 = \|v_i\|_2 = 1$) |
| $\tau$ | $\mathbb{R}_{>0}$ | Learnable contrastive softmax temperature |
| $s_{ij}$ | $\mathbb{R}$ | Temperature-scaled cosine similarity $u_i^\top v_j / \tau$ |
| $H, W, P$ | $\mathbb{N}^3$ | Image height, width, and ViT patch side length |
| $N_p$ | $\mathbb{N}$ | Number of spatial patches $N_p = (H/P)(W/P)$ |
| $\mathcal{E} = \{e_k\}_{k=1}^K$ | $\mathbb{R}^{K \times d_z}$ | Discrete VQ-VAE / RVQ codebook of size $K$ |
| $z_e(x), z_q(x)$ | $\mathbb{R}^{d_z}$ | Continuous encoder latent and nearest codebook embedding |
| $S_{\text{vis}}, S_{\text{txt}}$ | $\mathbb{N}^2$ | Visual and textual token sequence lengths |
| $L, d$ | $\mathbb{N}^2$ | Transformer depth and hidden representation dimension |

### 2.1 Symmetric InfoNCE Contrastive Alignment (CLIP) and SigLIP

Given a batch of $N$ matched image-text pairs $\{(I_i, T_i)\}_{i=1}^{N}$, dual encoders compute unit-normalized embeddings $u_i = f_I(I_i) / \|f_I(I_i)\|_2$ and $v_j = f_T(T_j) / \|f_T(T_j)\|_2$, forming the scaled similarity matrix $S \in \mathbb{R}^{N \times N}$ with entries $s_{ij} = (u_i^\top v_j) / \tau$.

> **Definition:** **Symmetric InfoNCE Loss (CLIP, Radford et al., 2021).** The CLIP objective averages the image-to-text and text-to-image cross-entropy losses over the $N$ diagonal positive pairs against $N - 1$ in-batch negatives:
> $$
> \mathcal{L}_{\text{CLIP}} = -\frac{1}{2N} \sum_{i=1}^{N} \left[ \log \frac{\exp(s_{ii})}{\sum_{j=1}^{N} \exp(s_{ij})} + \log \frac{\exp(s_{ii})}{\sum_{j=1}^{N} \exp(s_{ji})} \right].
> $$

> **Theorem:** **Mutual Information Lower Bound of InfoNCE (van den Oord et al., 2018; Poole et al., 2019).** Let $(I, T) \sim p(I, T)$ be a positive pair and $\{T_j\}_{j=2}^{N}$ be $N - 1$ independent negatives drawn from the marginal $p(T)$. For any scoring critic $g(I, T)$ defining $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g) = -\mathbb{E}\!\left[\log \frac{e^{g(I, T)}}{\sum_{j=1}^N e^{g(I, T_j)}}\right]$, the mutual information satisfies:
> $$
> I(I; T) \ge \log N - \mathcal{L}_{\text{InfoNCE}}^{(N)}(g),
> $$
> with equality approached as $N \to \infty$ when the optimal critic recovers the log density ratio $g^*(I, T) = \log \frac{p(T \mid I)}{p(T)} + c(I)$.

Because $\log N$ upper-bounds the mutual information estimable by InfoNCE, CLIP requires massive global batch sizes ($N = 32{,}768$ to $65{,}536$), forcing costly synchronous AllGather operations across distributed accelerators. **SigLIP** (Zhai et al., 2023) replaces the batch-coupled softmax with independent pairwise binary logistic losses using labels $z_{ij} = +1$ if $i = j$ and $z_{ij} = -1$ if $i \neq j$, plus learnable scale $a > 0$ and negative bias $b \in \mathbb{R}$:

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \frac{1}{1 + \exp\!\left(-z_{ij}\!\left(a \, u_i^\top v_j + b\right)\right)}.
$$

Eliminating the global denominator $\sum_j \exp(s_{ij})$ allows chunked, memory-efficient distributed evaluation and strong performance at both small and huge batch sizes.

### 2.2 Cross-Modal Fusion: Late Connectors vs. Early-Fusion Discrete Tokenization

An image $I \in \mathbb{R}^{C \times H \times W}$ partitioned into non-overlapping $P \times P$ patches yields $N_p = \frac{H W}{P^2}$ patch vectors $X_p \in \mathbb{R}^{N_p \times (P^2 C)}$. Two dominant architectural paradigms integrate visual representations with autoregressive language decoders:

1. **Continuous Late-Fusion Projection (LLaVA / Resampler):** A pretrained ViT maps patches to contextual visual states $H_v = \operatorname{ViT}(I) \in \mathbb{R}^{N_p \times d_v}$. To reduce token count, a **Pixel-Shuffle / $2\times 2$ Spatial Merger** concatenates adjacent $2\times 2$ patch neighborhoods into $\frac{N_p}{4} \times 4 d_v$, followed by an MLP projector $W_2 \sigma(W_1 \cdot)$ into the LLM dimension $d$:
   $$
   E_{\text{vis}} = W_2 \, \operatorname{GELU}\!\left(W_1 \, \operatorname{Merge}_{2\times 2}(H_v)\right) \in \mathbb{R}^{(N_p/4) \times d}.
   $$
   Alternatively, **Q-Former / Perceiver Resampler** compresses $N_p$ visual states into a fixed set of $N_q \ll N_p$ learned queries $Q \in \mathbb{R}^{N_q \times d}$ via cross-attention $\operatorname{softmax}\!\left(\frac{Q K_v^\top}{\sqrt{d_k}}\right) V_v$. While late fusion preserves the pretrained LLM's text distribution, it cannot natively generate images or audio without external diffusion/vocoder decoders.

2. **Native Early-Fusion Discrete Tokenization (VQ-VAE / RVQ):** To generate any modality autoregressively, continuous sensory latents $z_e(x) \in \mathbb{R}^{d_z}$ are quantized onto a discrete codebook $\mathcal{E} = \{e_1, \dots, e_K\}$ via nearest-neighbor lookup:
   $$
   q(x) = \arg\min_{k \in \{1, \dots, K\}} \|z_e(x) - e_k\|_2^2, \qquad z_q(x) = e_{q(x)}.
   $$
   Because $\arg\min$ has zero gradient almost everywhere, training uses the **Straight-Through Estimator** $\hat{z}_q = z_e + \operatorname{sg}(z_q - z_e)$ minimizing the VQ-VAE objective:
   $$
   \mathcal{L}_{\text{VQ}} = \|x - \mathcal{D}(\hat{z}_q)\|_2^2 + \|\operatorname{sg}(z_e) - e_{q(x)}\|_2^2 + \beta \|z_e - \operatorname{sg}(e_{q(x)})\|_2^2.
   $$
   For high-fidelity streaming audio (e.g., EnCodec, SoundStream, Moshi), **Residual Vector Quantization (RVQ)** cascades $Q$ codebooks ($Q \in [8, 32]$), where codebook $c$ quantizes the residual $r^{(c)} = r^{(c-1)} - e_{q_c}$ at $12.5\text{--}75\text{ Hz}$, yielding an acoustic bit-rate of $f_s \cdot Q \cdot \log_2 K$ bits/second.

3. **Unified Autoregressive + Continuous Flow/Diffusion Hybrid (Transfusion):** Rather than discretizing images (which suffers high-frequency reconstruction artifacts), hybrid early-fusion models compute discrete cross-entropy loss on text tokens and continuous flow-matching / denoising diffusion loss on image patches within the exact same Transformer weights, using causal masks over text and bidirectional masks within each image block:
   $$
   \mathcal{L}_{\text{hybrid}} = \mathcal{L}_{\text{LM}}(w_{\text{text}}) + \lambda_{\text{diff}} \, \mathbb{E}_{t, \epsilon}\!\left[\left\| v_\theta\!\left(x_t, t, c_{\text{ctx}}\right) - (\epsilon - x_0) \right\|_2^2\right].
   $$

### 2.3 The Modality Gap Phenomenon

Liang et al. (2022) demonstrated that even after CLIP converges to high retrieval accuracy, image embeddings $\{u_i\}$ and text embeddings $\{v_j\}$ remain linearly separable on the unit hypersphere $\mathbb{S}^{d-1}$, occupying two narrow, disjoint cones separated by an average Euclidean distance $\Delta_{\text{gap}} = \|\bar{u} - \bar{v}\|_2 \approx 0.8\text{--}1.0$. This *cone effect* arises from deep neural network initialization geometry and is preserved by InfoNCE, which depends only on relative dot-product margins rather than absolute alignment of centroids.

### 2.4 Exact Asymptotic Complexity

Consider a multimodal Transformer with $L$ layers and hidden dimension $d$ processing $S_{\text{txt}}$ text tokens and $F$ video frames of resolution $H \times W$ with patch size $P$ and spatial merge factor $m^2$ (e.g., $m = 2$):
- **Visual Token Count:** $S_{\text{vis}} = F \cdot \frac{H W}{m^2 P^2}$. For a 60-second video at 2 fps ($F = 120$) and $448 \times 448$ frames with $P = 14, m = 2$, $S_{\text{vis}} = 120 \times \frac{1{,}024}{4} = 30{,}720$ tokens.
- **Self-Attention Prefill Complexity:** $O\!\left(L (S_{\text{txt}} + S_{\text{vis}})^2 d + L (S_{\text{txt}} + S_{\text{vis}}) d^2\right)$. Visual tokens rapidly dominate the quadratic attention term and KV-cache footprint $O(L (S_{\text{txt}} + S_{\text{vis}}) d_{\text{kv}})$.
- **Contrastive Batch Matrix Multiplication:** Computing $S = U V^\top / \tau$ for global batch $N$ requires $O(N^2 d)$ FLOPs and $O(N^2)$ memory for the logit matrix, which becomes prohibitive beyond $N > 65{,}536$ without chunked SigLIP tiling.

---

## 3. Systems Architecture & Production Implementation

Production multimodal systems solve three engineering challenges: (1) **Dynamic Aspect-Ratio Tiling (AnyRes / NaViT)** so OCR documents and ultra-wide images are neither squashed nor padded excessively; (2) **QK-Norm and Logit z-Loss Regularization** to prevent norm explosion when training early-fusion models over heterogeneous token entropies (Chameleon, Team et al., 2024); and (3) **Modality-Aware Caching & Vision Encoding Offload**, executing the ViT encoder asynchronously while streaming text tokens.

The PyTorch reference implementation below provides numerically stabilized CLIP InfoNCE and SigLIP losses alongside a 2x2 Pixel-Shuffle Multimodal Projector with explicit tensor shapes.

```python
from __future__ import annotations
import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveAlignmentLoss(nn.Module):
    """
    Implements both CLIP Symmetric InfoNCE and SigLIP Pairwise Sigmoid losses
    with clamped learnable log-temperature for numerical stability.
    """

    def __init__(self, init_temp: float = 0.07, max_logit_scale: float = 100.0) -> None:
        super().__init__()
        # Store log(1 / tau) directly, clamped <= ln(100) per Radford et al. (2021)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp)))
        self.max_log_scale = math.log(max_logit_scale)
        # Learnable negative bias for SigLIP to handle N*(N-1) negative imbalance
        self.siglip_bias = nn.Parameter(torch.tensor(-10.0))

    def clip_loss(
        self,
        image_emb: torch.Tensor,  # Shape: (N, D)
        text_emb: torch.Tensor,   # Shape: (N, D)
    ) -> torch.Tensor:
        u = F.normalize(image_emb, p=2, dim=-1)                           # (N, D)
        v = F.normalize(text_emb, p=2, dim=-1)                            # (N, D)

        scale = self.logit_scale.clamp(max=self.max_log_scale).exp()      # Scalar
        logits = scale * (u @ v.T)                                        # (N, N)
        targets = torch.arange(logits.shape[0], device=logits.device)     # (N,)

        loss_i2t = F.cross_entropy(logits, targets)
        loss_t2i = F.cross_entropy(logits.T, targets)
        return 0.5 * (loss_i2t + loss_t2i)

    def siglip_loss(
        self,
        image_emb: torch.Tensor,  # Shape: (N, D)
        text_emb: torch.Tensor,   # Shape: (N, D)
    ) -> torch.Tensor:
        N = image_emb.shape[0]
        u = F.normalize(image_emb, p=2, dim=-1)                           # (N, D)
        v = F.normalize(text_emb, p=2, dim=-1)                            # (N, D)

        scale = self.logit_scale.clamp(max=self.max_log_scale).exp()      # Scalar
        logits = scale * (u @ v.T) + self.siglip_bias                     # (N, N)

        # z_ij = +1 on diagonal, -1 off-diagonal
        labels = 2.0 * torch.eye(N, device=logits.device) - 1.0           # (N, N)
        # -log(sigmoid(z_ij * logits_ij)) = logsigmoid(-z_ij * logits_ij) negated
        loss_matrix = -F.logsigmoid(labels * logits)                      # (N, N)
        return loss_matrix.sum() / float(N)


class PixelShuffleVisionProjector(nn.Module):
    """
    Compresses a 2D grid of ViT patch embeddings by factor m x m (default 2x2 = 4x fewer tokens)
    via spatial channel concatenation, then projects into the LLM embedding space.
    """

    def __init__(self, d_vis: int, d_llm: int, merge_factor: int = 2) -> None:
        super().__init__()
        self.m = merge_factor
        in_dim = d_vis * (merge_factor ** 2)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_llm, bias=True),
            nn.GELU(),
            nn.Linear(d_llm, d_llm, bias=True),
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,  # Shape: (B, H_p * W_p, d_vis)
        grid_hw: Tuple[int, int],    # (H_p, W_p), both divisible by merge_factor
    ) -> torch.Tensor:
        """
        Returns compressed visual tokens of shape: (B, (H_p/m)*(W_p/m), d_llm)
        """
        B, N_p, d_vis = patch_tokens.shape
        H_p, W_p = grid_hw
        assert H_p * W_p == N_p, "Token count must match H_p * W_p."
        assert H_p % self.m == 0 and W_p % self.m == 0, "Grid dims must divide by merge_factor."

        # Reshape to 2D spatial grid and group m x m neighborhoods into channels
        x = patch_tokens.view(B, H_p, W_p, d_vis)                         # (B, H_p, W_p, d_vis)
        x = x.view(B, H_p // self.m, self.m, W_p // self.m, self.m, d_vis)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()                      # (B, H_p/m, W_p/m, m, m, d_vis)
        x = x.view(B, (H_p // self.m) * (W_p // self.m), self.m * self.m * d_vis)
        return self.mlp(x)                                                # (B, N_p / m^2, d_llm)
```

### Production Engineering Considerations

- **Early-Fusion Optimization Stability:** In Chameleon (Team et al., 2024), standard Pre-Norm Transformers diverged beyond 7B parameters because image and text tokens compete in the residual stream, inflating attention logits. Production early-fusion models apply **QK-Norm** (LayerNorm applied to $Q$ and $K$ projections inside every attention head), dropout after attention/MLP blocks, and auxiliary **z-loss** $\lambda_z (\log \sum_v e^{\ell_v})^2$ to anchor output logit scale.
- **Native Aspect Ratio & Sequence Packing:** Fixed $224 \times 224$ resizing destroys dense document text and UI screenshots. Modern vision encoders (Qwen2-VL, NaViT) adopt **2D Rotary Position Embeddings (2D-RoPE)** over variable-resolution patch sequences packed without distortion, preserving crisp OCR legibility.
- **Full-Duplex Streaming Audio:** Real-time speech-to-speech models interleave coarse semantic audio tokens (codebook 1) ahead of fine acoustic residual tokens (codebooks 2–8) using a staggered **delay pattern** (Copet et al., 2023), enabling $< 300\text{ ms}$ conversational turn-taking and barge-in interruption.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

### Architectural Comparison Across Multimodal Paradigms

| Architecture Class | Fusion Stage | Native Cross-Modal Generation | Visual Token Efficiency | Cross-Modal Alignment Fidelity | Training Stability | Primary Production Niche |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Dual-Encoder (CLIP / SigLIP) | Late (dot product) | No (retrieval only) | N/A (single vector) | Coarse global semantics | High | Zero-shot search, VLM vision backbones |
| Connector VLM (LLaVA / Qwen-VL) | Mid-input (MLP/merge) | Text only | Moderate ($64\text{--}1{,}024$ tok/img) | Strong OCR & visual QA | High (frozen/staged) | Document AI, GUI agents, captioning |
| Resampler / Cross-Attn (Flamingo / BLIP-2) | Cross-attention layers | Text only | High (fixed $32\text{--}64$ queries) | Can lose fine spatial OCR | High | High-throughput video & multi-image QA |
| Native Discrete Early-Fusion (Chameleon) | Layer 1 (unified vocab) | Yes (text + image) | Low ($1{,}024$ VQ tok/img) | Unified reasoning + gen | Fragile (needs QK-Norm) | Interleaved document & image generation |
| Native Hybrid Early-Fusion (Transfusion / Omni) | Layer 1 (AR + Diffusion) | Yes (high-fidelity) | Adaptive | Frontier across all tasks | Complex multi-loss | Real-time voice/video assistants |
| Vision-Language-Action (RT-2 / OpenVLA) | Unified w/ action bins | Text + 7-DoF actions | High (real-time control) | Grounded physical control | Moderate (data-limited) | Generalist robotic manipulation |

> **Failure Mode:** **Object Hallucination and Language-Prior Dominance.** Evaluated on benchmarks such as POPE and HallusionBench, multimodal LLMs frequently assert the presence of co-occurring objects absent from the image (e.g., claiming a keyboard is visible whenever a monitor appears). Because $P(y \mid I, x)$ is dominated by strong text-only language priors learned over trillions of text tokens, weak visual attention weights cause the decoder to "hallucinate by linguistic expectation" rather than visual grounding.

> **Failure Mode:** **Compositional Blindness in Contrastive Encoders.** Benchmarks such as Winoground and ARO (Yuksekgonul et al., 2023) reveal that CLIP-style dual encoders frequently behave like "bags of concepts," failing to distinguish *"the horse is eating the grass"* from *"the grass is eating the horse"* or misbinding color attributes across multiple objects. Because web captions rarely contain hard compositional negatives, contrastive alignment rewards object detection over relational syntax.

> **Failure Mode:** **Visual Token Explosion in Long-Context Video.** Representing 10 minutes of 1 fps video at $512$ tokens per frame generates $307{,}200$ tokens—saturating HBM KV caches and diluting attention weights. Production systems must deploy hierarchical temporal pooling, adaptive keyframe sampling, or memory-compressed recurrent state tokens.

### Open Research Frontiers

1. **Unified Autoregressive-Diffusion Foundations:** Jointly training discrete next-token prediction with continuous flow matching inside a single Transformer (Transfusion, Show-o) to combine LLM reasoning with photorealistic image/video synthesis.
2. **Spatial & 3D World Modeling:** Moving beyond 2D pixel patches toward camera-pose-conditioned 3D scene representations and physics-consistent predictive world models.
3. **Closed-Loop Embodied VLAs:** Scaling high-frequency ($20\text{--}50\text{ Hz}$) visuomotor action chunking policies that transfer zero-shot across distinct robot morphologies.

---

## 5. Graduate Seminar Self-Check

:::exercise Video Visual Token Explosion and Pixel-Shuffle Compression
A multimodal LLM processes a 30-second instructional video sampled at $2$ frames per second ($F = 60$ frames) at resolution $448 \times 448$ using a Vision Transformer with patch size $P = 14$.
1. Compute the raw number of visual tokens $S_{\text{vis}}^{\text{raw}}$ before spatial compression.
2. Compute the compressed visual token count $S_{\text{vis}}^{\text{merged}}$ after applying a $2 \times 2$ Pixel-Shuffle spatial merger ($m = 2$).
3. Because self-attention prefill FLOPs scale quadratically with sequence length $S^2$, compute the exact reduction factor in the self-attention matrix compute ($Q K^\top$ and $A V$) achieved by the $2 \times 2$ spatial merger (ignoring text prompt tokens).
:::solution
1. For each frame of size $448 \times 448$ with patch size $P = 14$:
$$
H_p = W_p = \frac{448}{14} = 32 \implies N_p = 32 \times 32 = 1{,}024 \text{ patches/frame.}
$$
Across $F = 60$ frames:
$$
S_{\text{vis}}^{\text{raw}} = 60 \times 1{,}024 = 61{,}440 \text{ visual tokens.}
$$
2. Applying a $2 \times 2$ spatial merger ($m^2 = 4$) reduces patches per frame to $N_p / 4 = 256$:
$$
S_{\text{vis}}^{\text{merged}} = 60 \times 256 = 15{,}360 \text{ visual tokens.}
$$
3. Since self-attention score computation scales as $O(S^2)$:
$$
\text{Reduction Factor} = \frac{\left(S_{\text{vis}}^{\text{raw}}\right)^2}{\left(S_{\text{vis}}^{\text{merged}}\right)^2} = \left(\frac{61{,}440}{15{,}360}\right)^2 = 4^2 = 16\times.
$$
A simple $2\times 2$ spatial compression shrinks KV-cache memory by $4\times$ and slashes quadratic attention FLOPs by $16\times$, which is why virtually every production VLM merges spatial patches prior to LLM ingestion.
:::

:::exercise InfoNCE Optimal Critic and Mutual Information Bound
Consider an InfoNCE batch containing one positive pair $(I, T_1) \sim p(I, T)$ and $N - 1$ independent negative captions $T_2, \dots, T_N \stackrel{\text{i.i.d.}}{\sim} p(T)$. Suppose the scoring function achieves its Bayes-optimal form $g^*(I, T) = \log \frac{p(T \mid I)}{p(T)}$.
1. Substitute $g^*$ into the InfoNCE loss $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*)$ and simplify the ratio inside the logarithm.
2. Using the approximation $\frac{1}{N-1}\sum_{j=2}^{N} \frac{p(T_j \mid I)}{p(T_j)} \approx \mathbb{E}_{T' \sim p(T)}\!\left[\frac{p(T' \mid I)}{p(T')}\right] = 1$ for large $N$, show that $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) \approx \log N - I(I; T)$.
:::solution
1. Let $r(I, T) = \frac{p(T \mid I)}{p(T)} = \exp(g^*(I, T))$. Substituting into the InfoNCE objective:
$$
\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) = -\mathbb{E}\!\left[\log \frac{r(I, T_1)}{r(I, T_1) + \sum_{j=2}^{N} r(I, T_j)}\right] = \mathbb{E}\!\left[\log\!\left(1 + \frac{1}{r(I, T_1)} \sum_{j=2}^{N} r(I, T_j)\right)\right].
$$
2. For each negative $T_j \sim p(T)$, note that:
$$
\mathbb{E}_{T_j \sim p(T)}\!\left[r(I, T_j)\right] = \int p(T_j) \frac{p(T_j \mid I)}{p(T_j)} \, dT_j = \int p(T_j \mid I) \, dT_j = 1.
$$
By the Law of Large Numbers, for large $N$, $\sum_{j=2}^{N} r(I, T_j) \approx N - 1$. Dropping the small $+1$ term inside the logarithm (which strictly lower-bounds the loss) yields:
$$
\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) \ge \mathbb{E}_{(I, T_1) \sim p(I, T)}\!\left[\log\!\left(\frac{N - 1}{r(I, T_1)}\right)\right] = \log(N - 1) - \mathbb{E}_{p(I, T)}\!\left[\log \frac{p(T \mid I)}{p(T)}\right].
$$
Recognizing the second term as the exact mutual information $I(I; T) = \mathbb{E}_{p(I, T)}\!\left[\log \frac{p(I, T)}{p(I)p(T)}\right]$, we obtain $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) \approx \log N - I(I; T)$, proving $I(I; T) \ge \log N - \mathcal{L}_{\text{InfoNCE}}^{(N)}$ (and showing why small $N$ caps the representable mutual information at $\log N$ nats).
:::

:::exercise Temperature Clamping Stability in CLIP
In CLIP, the image-to-text loss for anchor $i$ is $\ell_i = -\log p_{ii}$ where $p_{ij} = \frac{\exp((u_i^\top v_j)/\tau)}{\sum_k \exp((u_i^\top v_k)/\tau)}$.
1. Derive the gradient $\frac{\partial \ell_i}{\partial c_{ij}}$ with respect to raw cosine similarity $c_{ij} = u_i^\top v_j$ for both $j = i$ and $j \neq i$.
2. Explain mathematically why Radford et al. (2021) clamp the learnable inverse temperature $1 / \tau \le 100$ (i.e., $\tau \ge 0.01$).
:::solution
1. Writing $s_{ij} = c_{ij} / \tau$, we have $\ell_i = -s_{ii} + \log \sum_{k=1}^{N} \exp(s_{ik})$. Differentiating with respect to $s_{ij}$ gives $\frac{\partial \ell_i}{\partial s_{ij}} = p_{ij} - \delta_{ij}$, where $\delta_{ij} = 1$ if $j = i$ and $0$ otherwise. Applying the chain rule $\frac{\partial s_{ij}}{\partial c_{ij}} = \frac{1}{\tau}$:
$$
\frac{\partial \ell_i}{\partial c_{ij}} = \begin{cases} -\dfrac{1 - p_{ii}}{\tau} & \text{if } j = i, \\[8pt] +\dfrac{p_{ij}}{\tau} & \text{if } j \neq i. \end{cases}
$$
2. Observe two coupled failure mechanisms as $\tau \to 0^+$:
- **Gradient Explosion:** The prefactor $1/\tau$ diverges linearly, amplifying gradient norms on any misclassified or noisy web-scraped pair $(I_i, T_i)$ (where $1-p_{ii} \approx 1$) by $1/\tau$, destabilizing mixed-precision FP16/BF16 optimization.
- **Hard-Negative Collapse:** Softmax concentrates almost all gradient weight onto only the single hardest negative (often a false negative in noisy web batches), ignoring informative medium-hard negatives and degrading embedding uniformity on $\mathbb{S}^{d-1}$. Clamping $1/\tau \le 100$ bounds both gradient scale and softmax sharpness.
:::

---

## 6. Primary Literature & Peer-Reviewed References

1. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning Transferable Visual Models From Natural Language Supervision. *International Conference on Machine Learning (ICML)*, 8748–8763. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
2. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid Loss for Language Image Pre-Training. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 11975–11986.
3. Alayrac, J.-B., Donahue, J., Luc, P., Miech, A., Barr, I., Hasson, Y., ... & Simonyan, K. (2022). Flamingo: a Visual Language Model for Few-Shot Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 23716–23736.
4. Li, J., Li, D., Savarese, S., & Hoi, S. (2023). BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. *International Conference on Machine Learning (ICML)*, 19730–19742.
5. Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). Visual Instruction Tuning. *Advances in Neural Information Processing Systems (NeurIPS)*, 36.
6. Chameleon Team (2024). Chameleon: Mixed-Modal Early-Fusion Foundation Models. *Meta FAIR Technical Report*.
7. Brohan, A., Brown, N., Carbajal, J., Chebotar, Y., Chen, X., Choromanski, K., ... & Zitkovich, B. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. *Conference on Robot Learning (CoRL)*.
8. Liang, W., Zhang, Y., Kwon, Y., Yeung, S., & Zou, J. (2022). Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 17612–17625.
9. van den Oord, A., Li, Y., & Vinyals, O. (2018). Representation Learning with Contrastive Predictive Coding. *Preprint*.
