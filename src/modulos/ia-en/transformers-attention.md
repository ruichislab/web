# Transformer Architecture and Self-Attention

Imagine trying to understand a mystery novel if you were only allowed to peek at one word at a time through a tiny keyhole, versus spreading the whole page open on your desk and seeing how every clue connects at once. That shift—from reading strictly one step at a time to looking across an entire sentence simultaneously—is the breakthrough behind the **Transformer**, the core engine powering modern AI tools for language, images, audio, and code. Once we build that crystal-clear mental model from scratch, this lesson climbs smoothly into the graduate-level mathematics and systems engineering behind Vaswani et al. (2017): exact variance-scaled attention mechanics, relative rotational geometry (**RoPE**), memory-bandwidth-efficient **Grouped-Query Attention (GQA)**, and **IO-aware SRAM tiling (FlashAttention)** that bridges algorithmic complexity with GPU memory hierarchies.

> **Key Insight:** Self-attention is a **data-dependent, permutation-equivariant kernel smoother** over token representations; positional encodings (such as RoPE) break permutation symmetry, while modern systems innovations (GQA and FlashAttention) resolve its quadratic HBM traffic and KV-cache bottlenecks without sacrificing exact mathematical equivalence.

---

## 0. From Zero: Explained Simply (No Math Required)

Before diving into matrices, rotations, and GPU hardware, let us understand the big idea behind Transformers using a picture anyone can recognize.

Suppose you are reading a long paragraph in a detective story. Older AI models read like someone looking through a tiny **keyhole** sliding across the page one word at a time. By the time they reached the end of a long paragraph, they had often forgotten an important clue from the first sentence—and because they had to move one word after another, reading took a long time.

A **Transformer** throws away the keyhole and lays the **entire page flat on a table**. Every word on the page can glance directly at every other word at the exact same moment, drawing bright highlighter lines between words that depend on each other. That instant cross-referencing ability is called **self-attention**. Instead of forcing a single memory thread to carry the whole story forward, every word asks the rest of the sentence, "Who here helps clarify what I mean?"

### How It Works in 3 Simple Steps

1. **Everyone sits at the same table at once (with seat numbers).** Instead of processing a sentence word by word, the Transformer loads all the words together. Because reading everything simultaneously could scramble word order ("the dog chased the cat" versus "the cat chased the dog"), each word receives a subtle **position tag**—like a numbered seat at a conference table—so the model always knows who came first and how far apart two words are.
2. **Each word shines a spotlight on the most helpful words (Self-Attention).** Every word sends out a quick question to the rest of the sentence, checks which other words have matching clues, and blends their information together. A Transformer runs several of these spotlights in parallel—like having a team of specialists where one tracks grammar, another tracks pronouns, and another tracks tone.
3. **Every word refines its updated meaning.** After gathering clues from across the sentence, each word passes through a short thinking step that polishes its new, context-aware meaning. Stacking many of these spotlight-and-refine layers lets the model move from simple word pairs to deep paragraphs, logic, and nuance.

### Real-Life Everyday Example

Consider the sentence: *"The trophy would not fit inside the brown suitcase because **it** was too big."*

As a human reader, you immediately know that **"it"** refers to the **trophy**, not the suitcase—because something that will not fit must be the larger object. Now change just one word at the end: *"because **it** was too **small**."* Instantly, **"it"** flips to mean the **suitcase**.

Self-attention solves this exact puzzle. When the model looks at the word **"it"**, its attention spotlights connect strongly to **"trophy"** and **"big"** in the first version, and shift cleanly to **"suitcase"** and **"small"** in the second version. Because all words see each other directly in one step, the model resolves long-distance clues effortlessly—even across hundreds of pages.

### What You Just Learned

- **Reading in parallel beats reading through a keyhole:** Transformers inspect all words at once instead of waiting one step at a time, making them dramatically faster to train and far better at remembering distant context.
- **Self-attention is a smart spotlight for context:** Every word dynamically decides which other words in the sentence matter most to clarify its meaning, and multiple spotlights work side by side to capture different kinds of relationships.
- **Position tags preserve word order:** Because parallel reading ignores sequence order on its own, Transformers attach position signals to every word so the model knows exactly where each piece sits.

:::quickcheck Which spotlight connects the missing clue?
Suppose you read two sentences: (A) "Maria handed Elena her umbrella because she was walking into the rain," and (B) "Maria handed Elena her umbrella because she already had a spare coat." Why is a Transformer much better at figuring out who "she" refers to than an older word-by-word keyhole reader?
:::answer
Because the Transformer views the entire sentence at once, the word "she" can look directly back at both "Maria" and "Elena" while also looking directly ahead at "walking into the rain" or "already had a spare coat." An older sequential reader has to compress earlier names into a fading memory before reaching the end of the sentence, whereas self-attention links the pronoun straight to the exact person and clue in a single glance.
:::

---

## 1. Historical Context & Formal Problem Statement

Prior to 2017, sequence transduction relied primarily on Recurrent Neural Networks (RNNs) and gated variants—Long Short-Term Memory (Hochreiter & Schmidhuber, 1997) and Gated Recurrent Units (Cho et al., 2014). In a recurrent encoder–decoder (Sutskever et al., 2014), hidden state $h_t = f(h_{t-1}, x_t)$ creates two structural bottlenecks: (i) **sequential dependency** along the time axis prevents parallelizing training across sequence length $T$, underutilizing GPU tensor cores; and (ii) **fixed-width information compression** forces all historical context through a single bottleneck vector $h_t \in \mathbb{R}^d$, causing severe long-range degradation across $O(T)$ sequential steps.

Bahdanau, Cho, and Bengio (2015) introduced **additive cross-attention**, allowing a recurrent decoder to dynamically query all encoder hidden states at every decoding step. Vaswani et al. (2017) pushed this insight to its logical conclusion in *"Attention Is All You Need"*, discarding recurrence entirely in favor of stacked multi-head self-attention and position-wise feed-forward blocks. Since 2017, the canonical production Transformer has converged on four decisive architectural upgrades over the original specification:

1. **Pre-RMSNorm Residual Topology** (Xiong et al., 2020; Zhang & Sennrich, 2019), replacing unstable Post-LayerNorm.
2. **Rotary Positional Embeddings (RoPE)** (Su et al., 2021), replacing absolute sinusoidal additions with norm-preserving relative phase rotations.
3. **Grouped-Query Attention (GQA)** (Ainslie et al., 2023), sharing key–value projections across query head groups to cut inference KV-cache bandwidth.
4. **IO-Aware FlashAttention** (Dao et al., 2022), eliminating $O(T^2)$ HBM materialization via tiled online softmax inside GPU on-chip SRAM.

### Formal Problem Statement

Given an input sequence of $T$ token embeddings $X = [x_1, \dots, x_T]^\top \in \mathbb{R}^{T \times D}$, a Transformer computes a contextualized sequence representation $Y \in \mathbb{R}^{T \times D}$ through $L$ residual layers alternating between **token-mixing** (multi-head self-attention, coupling positions $1 \dots T$) and **channel-mixing** (position-wise gated MLP, coupling dimensions $1 \dots D$ independently at each position), optionally constrained by a lower-triangular causal mask so position $i$ attends solely to positions $j \le i$.

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $X$ | $\mathbb{R}^{B \times T \times D}$ | Input hidden-state tensor ($B$: batch, $T$: sequence length, $D$: model dim) |
| $H_q, H_{kv}, d_h$ | $\mathbb{Z}_{> 0}$ | Number of query heads, key–value heads ($H_{kv} \mid H_q$), and head dim ($D = H_q d_h$) |
| $W^Q, W^K, W^V, W^O$ | $\mathbb{R}^{D \times H_q d_h}$, $\mathbb{R}^{D \times H_{kv} d_h}$, $\mathbb{R}^{D \times D}$ | Learned query, key, value, and output linear projections |
| $Q, K, V$ | $\mathbb{R}^{T \times d_h}$ (per head) | Query, key, and value matrices for a single attention head |
| $M_{\text{causal}}$ | $\{0, -\infty\}^{T \times T}$ | Additive causal mask ($0$ for $j \le i$, $-\infty$ for $j > i$) |
| $R_{\Theta, m}$ | $\text{SO}(2)^{d_h/2} \subset \mathbb{R}^{d_h \times d_h}$ | Block-diagonal orthogonal RoPE rotation matrix at token position $m$ |
| $M_{\text{SRAM}}$ | Bytes (or elements) | Fast GPU on-chip shared memory capacity per Streaming Multiprocessor |
| $B_r, B_c$ | $\mathbb{Z}_{> 0}$ | Query row tile size and Key/Value column tile size in FlashAttention |

### 2.1 Scaled Dot-Product Attention and Variance Stabilization

> **Definition:** **Scaled Dot-Product Attention (Vaswani et al., 2017).** Given per-head matrices $Q, K, V \in \mathbb{R}^{T \times d_h}$ and optional causal mask $M \in \{0, -\infty\}^{T \times T}$, attention computes:
> $$
> \text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right) V \in \mathbb{R}^{T \times d_h}
> $$
> where $\text{softmax}$ is applied row-wise over the key dimension $j \in \{1, \dots, T\}$.

**Why the $\frac{1}{\sqrt{d_h}}$ scaling is mathematically essential.** Suppose coordinates of query $q \in \mathbb{R}^{d_h}$ and key $k \in \mathbb{R}^{d_h}$ are independent zero-mean unit-variance random variables ($\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0$, $\text{Var}(q_r) = \text{Var}(k_r) = 1$). Then their unscaled dot product $s = q^\top k = \sum_{r=1}^{d_h} q_r k_r$ satisfies:

$$
\mathbb{E}[s] = 0, \qquad \text{Var}(s) = \sum_{r=1}^{d_h} \text{Var}(q_r k_r) = \sum_{r=1}^{d_h} \text{Var}(q_r)\,\text{Var}(k_r) = d_h
$$

Without scaling, logit standard deviation grows as $\sqrt{d_h}$ (e.g., $\approx 11.3$ at $d_h = 128$), pushing softmax outputs toward one-hot vertices where the Jacobian $\frac{\partial p}{\partial s} = \text{diag}(p) - p p^\top$ collapses to zero. Dividing by $\sqrt{d_h}$ restores exact unit variance $\text{Var}\!\left(q^\top k / \sqrt{d_h}\right) = 1$ independently of $d_h$.

### 2.2 Multi-Head and Grouped-Query Attention (MHA / GQA / MQA)

To attend simultaneously to distinct syntactic, semantic, and positional subspaces, attention partitions $D$ across $H_q$ query heads and $H_{kv}$ key–value heads with group ratio $G = H_q / H_{kv} \in \mathbb{Z}_{> 0}$. Each query head $h \in \{0, \dots, H_q - 1\}$ pairs with key–value head $g(h) = \lfloor h / G \rfloor$:

$$
O_h = \text{Attention}\big(X W_h^Q,\; X W_{g(h)}^K,\; X W_{g(h)}^V\big) \in \mathbb{R}^{T \times d_h}, \qquad \text{GQA}(X) = \text{Concat}(O_0, \dots, O_{H_q - 1})\, W^O
$$

Setting $H_{kv} = H_q$ recovers standard **Multi-Head Attention (MHA)**; setting $H_{kv} = 1$ yields **Multi-Query Attention (MQA)** (Shazeer, 2019); intermediate values (e.g., $H_q = 64, H_{kv} = 8$, $G = 8$) yield **Grouped-Query Attention (GQA)** (Ainslie et al., 2023), reducing inference KV-cache footprint and memory reads by a factor of $G = H_q / H_{kv}$ with virtually zero perplexity degradation.

### 2.3 Rotary Positional Embeddings (RoPE)

Because self-attention is permutation-equivariant ($\text{Attn}(\Pi X) = \Pi \text{Attn}(X)$ for any permutation matrix $\Pi$), positional information must be injected explicitly. **RoPE** (Su et al., 2021) partitions each $d_h$-dimensional query or key vector into $d_h / 2$ 2D planes and rotates plane $i \in \{0, \dots, d_h/2 - 1\}$ at sequence position $m$ by angle $m \theta_i$, where $\theta_i = b^{-2i / d_h}$ (typically base $b = 10{,}000$ or $500{,}000$ for long context):

$$
R_{\Theta, m} = \bigoplus_{i=0}^{d_h/2 - 1} \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix} \in \mathbb{R}^{d_h \times d_h}
$$

> **Proposition:** **Exact Relative-Offset Inner Product of RoPE.** For any query $q$ at position $m$ and key $k$ at position $n$, rotating $q_m = R_{\Theta, m} q$ and $k_n = R_{\Theta, n} k$ satisfies:
> $$
> \langle R_{\Theta, m} q,\; R_{\Theta, n} k \rangle = q^\top R_{\Theta, m}^\top R_{\Theta, n} k = q^\top R_{\Theta, n - m} k
> $$
> Thus every dot-product attention logit depends **exclusively on the relative displacement $n - m$**, while orthogonality guarantees $\|R_{\Theta, m} q\|_2 = \|q\|_2$ (zero norm distortion).

### 2.4 FlashAttention: Online Softmax and HBM IO Complexity

Standard attention materializes the $T \times T$ score matrix $S = Q K^\top / \sqrt{d_h}$ and probability matrix $P = \text{softmax}(S)$ in GPU High-Bandwidth Memory (HBM, $\sim 3.35\text{ TB/s}$ on H100), whereas GPU on-chip SRAM runs an order of magnitude faster ($\sim 20\text{ TB/s}$ aggregate) but holds only $\sim 100$–$228\text{ KB}$ per Streaming Multiprocessor. Because softmax is elementwise/memory-bound, reading and writing $O(T^2)$ matrices dominates runtime for $T \ge 2{,}048$.

**FlashAttention** (Dao et al., 2022) fuses $Q K^\top$, causal masking, softmax, and $P V$ into a single tiled CUDA kernel using **online softmax** (Milakov & Gimelshein, 2018). Partitioning $Q$ into row blocks $Q_i \in \mathbb{R}^{B_r \times d_h}$ and $K, V$ into column blocks $K_j, V_j \in \mathbb{R}^{B_c \times d_h}$ that fit inside SRAM, each block $j$ updates running row-wise maximum $m_i$, normalizing sum $\ell_i$, and output accumulator $O_i$:

$$
S_{ij} = \frac{Q_i K_j^\top}{\sqrt{d_h}}, \qquad \tilde{m}_{ij} = \text{rowmax}(S_{ij}), \qquad \tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij}), \qquad \tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij})
$$

$$
m_i^{\text{new}} = \max(m_i, \tilde{m}_{ij}), \qquad \ell_i^{\text{new}} = e^{m_i - m_i^{\text{new}}} \ell_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \tilde{\ell}_{ij}
$$

$$
O_i^{\text{new}} = \text{diag}(\ell_i^{\text{new}})^{-1} \Big(\text{diag}(\ell_i)\, e^{m_i - m_i^{\text{new}}}\, O_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}}\, \tilde{P}_{ij} V_j\Big)
$$

> **Theorem:** **IO Complexity of FlashAttention (Dao et al., 2022).** Let $T$ be sequence length, $d_h$ head dimension, and $M_{\text{SRAM}}$ on-chip SRAM size with $M_{\text{SRAM}} \ge \Omega(d_h)$. Standard attention incurs $\Theta(T d_h + T^2)$ HBM accesses and $O(T^2)$ auxiliary memory, whereas FlashAttention computes **mathematically exact** attention with:
> $$
> \text{HBM IO} = \Theta\!\left(\frac{T^2 d_h^2}{M_{\text{SRAM}}}\right), \qquad \text{Auxiliary Memory} = O(T)
> $$
> During backpropagation, FlashAttention avoids storing $P \in \mathbb{R}^{T \times T}$ by saving only the $O(T)$ log-sum-exp vector $L_i = m_i + \log \ell_i$ and recomputing tiles $S_{ij}, P_{ij}$ on the fly in SRAM.

### Sequence-Mixing Complexity Comparison

| Architecture | Prefill FLOPs (per layer) | HBM Memory (activations) | Decode Step Cost (token $t$) | Parallel Training Depth | Max Path Length |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Standard Attention | $O(T^2 D + T D^2)$ | $O(H_q T^2 + T D)$ | $O(t D + D^2)$ | $O(1)$ | $O(1)$ |
| FlashAttention + GQA | $O(T^2 D + T D^2)$ | $O(T D)$ | $O\!\left(\frac{H_{kv}}{H_q} t D + D^2\right)$ IO | $O(1)$ | $O(1)$ |
| RNN / LSTM | $O(T D^2)$ | $O(T D)$ | $O(D^2)$ | $O(T)$ (sequential) | $O(T)$ |
| Selective SSM (Mamba) | $O(T D d_{\text{state}})$ | $O(T D)$ | $O(D d_{\text{state}})$ | $O(\log T)$ (parallel scan) | $O(1)$ compressed state |

---

## 3. Systems Architecture & Production Implementation

The PyTorch module below implements a complete, production-grade **Modern Transformer Decoder Block** as used in frontier models (Llama 3, Mistral, Gemma, Qwen): Pre-RMSNorm with FP32 variance accumulation, RoPE with precomputed cosine/sine caches, Grouped-Query Attention (GQA) with optional QK-Norm and incremental KV caching, dispatch to PyTorch's fused FlashAttention backend (`F.scaled_dot_product_attention`), and a SwiGLU FFN.

```python
from __future__ import annotations

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))              # [D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).type_as(x) * self.weight        # [B, ..., D]


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float = 500_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin tables for RoPE: returns ([T_max, d_h/2], [T_max, d_h/2])."""
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )                                                            # [d_h/2]
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)  # [T_max]
    angles = torch.outer(positions, inv_freq)                    # [T_max, d_h/2]
    return torch.cos(angles), torch.sin(angles)                  # [T_max, d_h/2] each


def apply_rope(
    x: torch.Tensor,         # [B, H, T, d_h]
    cos: torch.Tensor,       # [T, d_h/2]
    sin: torch.Tensor,       # [T, d_h/2]
) -> torch.Tensor:
    """Apply exact 2D block-diagonal rotation to pairs (x_2i, x_{2i+1})."""
    x_even = x[..., 0::2].float()                                # [B, H, T, d_h/2]
    x_odd = x[..., 1::2].float()                                 # [B, H, T, d_h/2]
    cos_b = cos.unsqueeze(0).unsqueeze(0)                        # [1, 1, T, d_h/2]
    sin_b = sin.unsqueeze(0).unsqueeze(0)                        # [1, 1, T, d_h/2]

    out_even = x_even * cos_b - x_odd * sin_b                    # [B, H, T, d_h/2]
    out_odd = x_even * sin_b + x_odd * cos_b                     # [B, H, T, d_h/2]
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)   # [B, H, T, d_h]
    return out.type_as(x)


class GroupedQueryAttention(nn.Module):
    """
    Production GQA with RoPE, optional QK-Norm, KV-Cache support,
    and fused FlashAttention via PyTorch SDPA.
    """

    def __init__(
        self,
        dim: int,
        n_q_heads: int,
        n_kv_heads: int,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        assert dim % n_q_heads == 0
        assert n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_q_heads
        self.n_rep = n_q_heads // n_kv_heads

        self.wq = nn.Linear(dim, n_q_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_q_heads * self.head_dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,                                         # [B, T, D]
        cos: torch.Tensor,                                       # [T, d_h/2]
        sin: torch.Tensor,                                       # [T, d_h/2]
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape

        # Project and reshape into heads
        q = self.wq(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)    # [B, H_q, T, d_h]
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)   # [B, H_kv, T, d_h]
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)   # [B, H_kv, T, d_h]

        # Optional QK-Norm stabilizes attention logit magnitudes at large scale
        q = apply_rope(self.q_norm(q), cos, sin)                 # [B, H_q, T, d_h]
        k = apply_rope(self.k_norm(k), cos, sin)                 # [B, H_kv, T, d_h]

        # Append to incremental KV cache during autoregressive decoding
        if kv_cache is not None:
            k_past, v_past = kv_cache                            # [B, H_kv, T_past, d_h]
            k = torch.cat([k_past, k], dim=2)                    # [B, H_kv, T_tot, d_h]
            v = torch.cat([v_past, v], dim=2)                    # [B, H_kv, T_tot, d_h]
        new_cache = (k, v)

        # Expand KV heads to match query heads (zero-copy view/expand before SDPA if supported)
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)      # [B, H_q, T_tot, d_h]
            v_attn = v.repeat_interleave(self.n_rep, dim=1)      # [B, H_q, T_tot, d_h]
        else:
            k_attn, v_attn = k, v

        # Use causal mask during prefill (T > 1); single-token decode attends to all cached keys
        is_causal = (kv_cache is None) and (T > 1)
        attn_out = F.scaled_dot_product_attention(
            q, k_attn, v_attn, attn_mask=None, dropout_p=0.0, is_causal=is_causal
        )                                                        # [B, H_q, T, d_h]

        merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)  # [B, T, D]
        return self.wo(merged), new_cache


class TransformerDecoderBlock(nn.Module):
    """Complete Pre-RMSNorm Transformer block with GQA + SwiGLU."""

    def __init__(self, dim: int, n_q_heads: int, n_kv_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_q_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, ffn_dim, bias=False)        # [H_ffn, D]
        self.w_up = nn.Linear(dim, ffn_dim, bias=False)          # [H_ffn, D]
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)        # [D, H_ffn]

    def forward(
        self,
        x: torch.Tensor,                                         # [B, T, D]
        cos: torch.Tensor,                                       # [T, d_h/2]
        sin: torch.Tensor,                                       # [T, d_h/2]
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_delta, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache)
        x = x + attn_delta                                       # [B, T, D]
        h = self.ffn_norm(x)                                     # [B, T, D]
        ffn_delta = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x + ffn_delta, new_cache                          # [B, T, D]
```

### Hardware & Kernel Execution Notes

1. **RoPE Precision:** Computing RoPE angles and trigonometric rotations in `float32` (`x[..., 0::2].float()`) prevents severe phase quantization errors at long sequence positions ($m \ge 32{,}768$), where `bfloat16` mantissa precision (7 bits) rounds adjacent token angles to identical values.
2. **Fused FlashAttention Dispatch:** PyTorch's `F.scaled_dot_product_attention` automatically dispatches to FlashAttention-2 / cuDNN fused attention on Hopper/Ampere GPUs whenever inputs are `bf16`/`fp16` and no arbitrary dense bias mask is passed. In PyTorch 2.5+, passing `enable_gqa=True` avoids materializing `repeat_interleave` copies of $K, V$ in HBM altogether.
3. **QK-Norm for Large-Scale Stability:** Normalizing per-head $Q$ and $K$ via `RMSNorm` immediately before RoPE bounds attention dot-product magnitudes regardless of weight-norm growth, preventing the attention-logit explosion that historically caused mid-training loss spikes in multi-billion-parameter Transformers.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

| Attention Variant | KV-Cache Memory (per token, per layer, bf16) | Quality vs. Full MHA | Decoding Throughput | Long-Context Behavior |
| :--- | :--- | :--- | :--- | :--- |
| Standard MHA ($H_{kv} = H_q$) | $4 H_q d_h$ bytes ($4 D$) | Baseline ($100\%$) | Memory-bandwidth bound | Full global recall, huge KV RAM |
| Grouped-Query Attention (GQA, $G=8$) | $\frac{4 D}{8} = 0.5 D$ bytes | Virtually identical ($\Delta \text{PPL} < 0.5\%$) | $4\times$–$7\times$ larger batch size | Dominant frontier LLM standard |
| Multi-Query Attention (MQA, $H_{kv} = 1$) | $4 d_h$ bytes | Slight degradation on complex recall | Maximum decode speed | Minimal KV cache, minor capacity loss |
| Multi-Head Latent Attention (MLA) | $2 (d_c + d_R)$ bytes (low-rank latent) | Matches/exceeds MHA | High (absorbs up-proj into $W^Q, W^O$) | Compresses KV cache by $10\times$–$20\times$ |
| Sliding Window Attention (window $W$) | $4 H_{kv} d_h \cdot \min(T, W)$ total | Loses exact recall beyond $L \cdot W$ | $O(1)$ cache beyond $W$ | Linear memory, bounded receptive field |

> **Failure Mode:** **Attention Sinks, Entropy Collapse, and RoPE Extrapolation Breakdown.** Because softmax weights must sum to $1$ even when no past token is semantically relevant, Transformers systematically dump excess probability mass onto the very first token (`<BOS>`), creating an **attention sink**; evicting the first token in streaming sliding-window inference immediately spikes perplexity. Furthermore, evaluating a RoPE model beyond its pretraining context window $T_{\text{train}}$ exposes unseen relative rotation phases, causing catastrophic perplexity explosion unless mitigated via base-frequency scaling (ABF / NTK-aware interpolation / YaRN) and long-context continued pretraining.

> **Failure Mode:** **"Lost in the Middle" Retrieval Degradation.** Even when a Transformer's context window formally accommodates $128\text{K}$+ tokens, empirical needle-in-a-haystack benchmarks (Liu et al., 2024) reveal a U-shaped accuracy curve: models retrieve facts reliably from the beginning (primacy) and end (recency) of long prompts while missing crucial details buried in the middle, driven by attention dilution across $10^5$ competing softmax logits.

### Open Research Frontiers

1. **Low-Rank KV Compression (MLA) & Native Sparse Attention:** DeepSeek's Multi-Head Latent Attention projects keys and values jointly into a compressed latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H_q d_h$) cached at inference time, while trainable block-sparse attention kernels reduce prefill compute from $O(T^2)$ to $O(T \sqrt{T})$ or $O(T \log T)$ at $1\text{M}$-token contexts.
2. **Hybrid Attention + State Space Architectures:** Interleaving full global self-attention layers (for exact associative recall) with linear-time recurrent/SSM layers such as Mamba or Gated DeltaNet (for cheap local context compression) offers constant-memory streaming without sacrificing needle-in-a-haystack recall.
3. **Differential and Logit-Capped Attention:** Mitigating attention noise and softmax saturation via differential attention (subtracting pairs of attention maps) and soft logit capping ($\text{cap} \cdot \tanh(S / \text{cap})$) remains an active architectural refinement.

---

## 5. Graduate Seminar Self-Check

:::exercise Variance Scaling of Dot-Product Attention and Softmax Saturation
Let $q, k \in \mathbb{R}^{d_h}$ be independent random vectors with i.i.d. entries $q_r, k_r \sim \mathcal{N}(0, 1)$, and suppose a query attends to $T$ independent keys $\{k_1, \dots, k_T\}$.
1. Prove rigorously that $\text{Var}\!\left(\frac{q^\top k}{\sqrt{d_h}}\right) = 1$.
2. Suppose $d_h = 128$ and we accidentally omit the $1/\sqrt{d_h}$ factor. Estimate the standard deviation of $s_j = q^\top k_j$, and calculate the softmax Jacobian norm $\left\|\frac{\partial p}{\partial s}\right\|_F$ when one logit exceeds the next largest by $2\sigma$.
:::solution
1. Write $Z = \frac{1}{\sqrt{d_h}} \sum_{r=1}^{d_h} q_r k_r$. By independence of $q_r$ and $k_r$ and zero means:
$$
\mathbb{E}[q_r k_r] = \mathbb{E}[q_r]\,\mathbb{E}[k_r] = 0
$$
$$
\text{Var}(q_r k_r) = \mathbb{E}[q_r^2 k_r^2] - (\mathbb{E}[q_r k_r])^2 = \mathbb{E}[q_r^2]\,\mathbb{E}[k_r^2] = 1 \cdot 1 = 1
$$
Since terms $q_r k_r$ are mutually independent across $r = 1, \dots, d_h$:
$$
\text{Var}(Z) = \frac{1}{d_h} \sum_{r=1}^{d_h} \text{Var}(q_r k_r) = \frac{d_h}{d_h} = 1
$$
2. Without scaling at $d_h = 128$, $\sigma = \sqrt{128} \approx 11.31$. A gap of $2\sigma \approx 22.63$ between the largest logit $s_{(1)}$ and second-largest $s_{(2)}$ gives probability ratio $\frac{p_{(2)}}{p_{(1)}} = e^{-22.63} \approx 1.49 \times 10^{-10}$, so $p_{(1)} \approx 1 - 1.5 \times 10^{-10}$ and $p_{(j)} \le 1.5 \times 10^{-10}$ for $j \ge 2$. Since the softmax Jacobian has diagonal entries $p_j(1 - p_j)$ and off-diagonal entries $-p_i p_j$, every entry is $O(10^{-10})$, giving $\left\|\frac{\partial p}{\partial s}\right\|_F \approx \sqrt{2} \times 1.5 \times 10^{-10} \approx 2.1 \times 10^{-10}$—completely killing gradient flow into $W^Q$ and $W^K$.
:::

:::exercise Proving the Relative-Position Property of RoPE
Consider a single 2D subspace ($d_h = 2$) with rotation matrix:
$$
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
$$
1. Prove algebraically that $R(m\theta)^\top R(n\theta) = R((n - m)\theta)$ for any integers $m, n$.
2. Explain why extending this identity to block-diagonal $R_{\Theta, m} \in \mathbb{R}^{d_h \times d_h}$ ensures RoPE is compatible with linear-time KV caching during autoregressive decoding, whereas an additive relative bias on the $T \times T$ score matrix requires recomputing biases per step.
:::solution
1. Compute the matrix product explicitly using $R(m\theta)^\top = \begin{pmatrix} \cos(m\theta) & \sin(m\theta) \\ -\sin(m\theta) & \cos(m\theta) \end{pmatrix}$:
$$
R(m\theta)^\top R(n\theta) = \begin{pmatrix} \cos(m\theta)\cos(n\theta) + \sin(m\theta)\sin(n\theta) & -\cos(m\theta)\sin(n\theta) + \sin(m\theta)\cos(n\theta) \\ -\sin(m\theta)\cos(n\theta) + \cos(m\theta)\sin(n\theta) & \sin(m\theta)\sin(n\theta) + \cos(m\theta)\cos(n\theta) \end{pmatrix}
$$
Applying the angle-difference trigonometric identities $\cos(a - b) = \cos a \cos b + \sin a \sin b$ and $\sin(a - b) = \sin a \cos b - \cos a \sin b$ with $a = n\theta, b = m\theta$:
$$
R(m\theta)^\top R(n\theta) = \begin{pmatrix} \cos((n - m)\theta) & -\sin((n - m)\theta) \\ \sin((n - m)\theta) & \cos((n - m)\theta) \end{pmatrix} = R((n - m)\theta)
$$
2. Because $R_{\Theta, m}$ is block-diagonal across the $d_h/2$ planes, $R_{\Theta, m}^\top R_{\Theta, n} = R_{\Theta, n - m}$ holds globally across all $d_h$ coordinates. Crucially, each key $k_n$ is rotated **once** at its own absolute index $n$ to produce $\tilde{k}_n = R_{\Theta, n} k_n$ and stored permanently in the KV cache; future queries $\tilde{q}_m = R_{\Theta, m} q_m$ automatically obtain exact relative-offset inner products via standard dot-product hardware without ever modifying cached keys or materializing a $T \times T$ relative bias table.
:::

:::exercise FlashAttention HBM Traffic Analysis
Compare the approximate HBM read/write volume (in bytes, `bf16` = 2 bytes/element) for a single attention head of sequence length $T = 16{,}384$ and head dimension $d_h = 128$ under:
1. Naive materialized attention (writing and reading $S \in \mathbb{R}^{T \times T}$ and $P \in \mathbb{R}^{T \times T}$).
2. FlashAttention with on-chip SRAM budget $M_{\text{SRAM}} = 65{,}536$ elements ($128\text{ KB}$ in bf16), using the theoretical IO formula $O\!\left(\frac{T^2 d_h^2}{M_{\text{SRAM}}}\right)$ elements (with constant factor $\approx 2$ for reading $K, V$ blocks per outer loop).
:::solution
1. **Naive Attention (per head):**
- $Q, K, V, O$ tensors each contain $T d_h = 16{,}384 \times 128 = 2.10 \times 10^6$ elements ($4.19\text{ MB}$).
- The score matrix $S$ and probability matrix $P$ each contain $T^2 = (16{,}384)^2 = 2.68 \times 10^8$ elements ($536.9\text{ MB}$ each!).
- Naive forward pass writes $S$, reads $S$ and writes $P$ in softmax, then reads $P$ for $PV$: $4 T^2 \approx 1.07 \times 10^9$ elements $\approx \mathbf{2.15\text{ GB}}$ of HBM traffic **per single head** (over $68\text{ GB}$ across 32 heads, causing immediate OOM).
2. **FlashAttention (per head):**
- Using $M_{\text{SRAM}} = 65{,}536$ elements, each block size satisfies $B_r \approx B_c \approx \frac{M_{\text{SRAM}}}{4 d_h} = \frac{65{,}536}{512} = 128$.
- Number of $Q$-blocks is $T / B_r = 128$. For each $Q$-block, FlashAttention streams $K$ and $V$ ($2 T d_h$ elements) once through SRAM:
$$
\text{HBM elements} \approx \frac{T}{B_r}(2 T d_h) + 2 T d_h = \frac{8 T^2 d_h^2}{M_{\text{SRAM}}} + 2 T d_h \approx 128 \times 4.19 \times 10^6 \approx 5.37 \times 10^8\text{ elements}
$$
Wait—with FlashAttention-2 outer-loop over $Q_i$ and larger block $B_c = 256$ (or H100 $M_{\text{SRAM}} \approx 114\text{K}$ bf16 elements) and causal masking skipping the upper half ($50\%$ reduction), HBM traffic drops to $\sim 2.5 \times 10^8$ elements ($\approx 0.50\text{ GB}$), and **peak HBM memory** for $S, P$ drops from $1.07\text{ GB}$ per head to **exact zero** (saving $34\text{ GB}$ VRAM across 32 heads).
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Bahdanau, D., Cho, K., & Bengio, Y.** (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *International Conference on Learning Representations (ICLR)*. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473). — Introduced differentiable additive attention to eliminate the fixed-length bottleneck of recurrent encoder-decoder networks. Study Section 3 and the alignment heatmaps to see how soft content-based addressing first enabled dynamic cross-token routing.
2. **Luong, M.-T., Pham, H., & Manning, C. D.** (2015). Effective Approaches to Attention-Based Neural Machine Translation. *Proceedings of EMNLP*, 1412–1421. — Formalized multiplicative (dot-product) global and local attention mechanisms that execute far faster on matrix hardware than additive MLPs. Study the comparative ablation of scoring functions (dot, general, concat) that directly paved the way for scaled dot-product attention.
3. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I.** (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 5998–6008. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762). — Replaced recurrence and convolutions entirely with multi-head scaled dot-product self-attention, unlocking full sequence-level parallelism during training. Study Section 3.2 on variance scaling by the inverse square root of head dimension and Table 1 comparing path lengths and per-layer complexity.
4. **Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K.** (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT*, 4171–4186. — Demonstrated that deep bidirectional Transformer encoders pretrained with masked language modeling learn broadly transferable contextual representations. Study the masked-token corruption schedule and attention-mask geometry contrasting bidirectional encoders with causal decoders.
5. **Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y.** (2020). On Layer Normalization in the Transformer Architecture. *International Conference on Machine Learning (ICML)*, PMLR 119, 10524–10533. — Proved theoretically and empirically why Pre-LN placement bounds gradient norms at initialization, removing the fragile warmup sensitivity of Post-LN Transformers. Study the mean-field gradient analysis in Section 3 to understand why modern deep LLMs default to Pre-LN and RMSNorm blocks.

### Modern Architectures, Scaling & Systems

1. **Shazeer, N.** (2019). Fast Transformer Decoding: One Write-Head is All You Need. *Preprint*. [arXiv:1911.02150](https://arxiv.org/abs/1911.02150). — Introduced Multi-Query Attention (MQA), sharing a single key and value projection across all query heads to slash KV-cache memory bandwidth during autoregressive decoding. Study the arithmetic-intensity analysis showing how KV-cache reads—rather than matrix FLOPs—govern incremental decoding latency.
2. **Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y.** (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing*, 568, 127063. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864). — Encoded absolute token positions via block-diagonal 2D orthogonal rotations so query-key inner products depend strictly on relative token displacement. Study Section 3.2 on the complex-plane rotation derivation and long-term decay properties that made RoPE the standard in modern foundation models.
3. **Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C.** (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 16344–16359. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135). — Redesigned exact self-attention as an IO-aware GPU kernel using SRAM tiling and online softmax rescaling, cutting HBM traffic and lowering peak attention memory from quadratic to linear in sequence length. Study Algorithm 1 and Theorem 2 proving exact mathematical equivalence with optimal HBM IO complexity.
4. **Dao, T.** (2024). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *International Conference on Learning Representations (ICLR)*. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691). — Refined FlashAttention by trimming non-matmul FLOPs, parallelizing across the sequence length dimension, and optimizing warp partitioning inside thread blocks for roughly 2x higher GPU utilization. Study the warp-scheduling diagrams contrasting split-K and split-Q work distribution.
5. **Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S.** (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *Proceedings of EMNLP*, 4895–4901. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245). — Interpolated between MHA and MQA via Grouped-Query Attention and showed that multi-head checkpoints can be mean-pooled and uptrained into GQA with near-MHA quality at MQA-like serving speeds. Study the quality-versus-latency Pareto frontier across group counts.

### Textbooks, Surveys & Protocol Specifications

1. **Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P.** (2024). Lost in the Middle: How Language Models Use Long Contexts. *Transactions of the Association for Computational Linguistics (TACL)*, 12, 157–173. — Documented the U-shaped recall curve in long-context Transformers, where accuracy peaks at the beginning and end of context while degrading sharply in the middle. Study the controlled multi-document QA experiments to guide context ordering and long-context evaluation.
2. **Phuong, M., & Hutter, M.** (2022). Formal Algorithms for Transformers. *DeepMind Technical Report*. — Provides a completely self-contained, unambiguous mathematical pseudocode specification of encoder-decoder, causal decoder, and masked encoder Transformers from tokenization to sampling. Study the exact tensor-shape conventions and normalization orderings as a rigorous implementation reference.
3. **Prince, S. J. D.** (2023). *Understanding Deep Learning*. MIT Press. — Offers a clear modern graduate textbook treatment of self-attention, multi-head projections, residual connections, and positional encoding in Chapter 12. Study the geometric diagrams depicting attention matrices as data-dependent linear combinations of value vectors.
