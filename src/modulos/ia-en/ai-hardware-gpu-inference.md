# AI Hardware, GPU Microarchitecture, and Efficient Inference Systems

When an AI chatbot replies to your message word by word, you might guess that the computer chip is sweating hard doing millions of tricky math problems—yet in reality, the chip spends most of its time sitting idle, waiting for data to arrive from memory. Understanding why moving information matters more than raw calculating speed is the secret behind fast, affordable AI at global scale. After building that intuition from scratch, this lesson climbs into the deep systems stack behind modern inference engineering: systolic and Tensor-Core microarchitecture, the Roofline model, IO-aware FlashAttention tiling, low-bit quantization (FP8, INT4/AWQ), PagedAttention virtual memory management, and mathematically exact speculative decoding.

> **Key Insight:** Autoregressive LLM inference consists of two physically opposite regimes: *prefill* (processing the prompt in parallel) is compute-bound with high arithmetic intensity, whereas *decode* (emitting tokens sequentially) is severely HBM-bandwidth-bound because every generated token must stream all $P$ model parameters from off-chip memory unless amortized across large concurrent batches.

---

## 0. From Zero: Explained Simply (No Math Required)

Before exploring chip architecture diagrams and performance bounds, let us picture why serving an AI model quickly feels like managing rush-hour traffic.

Imagine an ultra-modern factory capable of assembling ten thousand toys every minute—that is the **calculating brain of a graphics chip (GPU)**. Right next door sits a gigantic warehouse holding the millions of numbers that make up the AI's knowledge—that is **GPU memory**. Connecting the warehouse to the factory is a **road**.

If that connecting road is a **wide multi-lane highway** carrying huge packed trucks, the factory stays busy and churns out work at blazing speed. That happens when the AI reads your entire question all at once: every truck arrives loaded to the roof with useful work, keeping every lane and every machine humming.

Now picture what happens when the AI starts writing its answer **one word at a time**. To pick a single next word, the chip still has to haul the entire model's rulebook out of the warehouse across the road, do a tiny burst of math, emit one word, and then haul the whole rulebook all over again for the next word. Suddenly, the super-fast factory is waiting around like cars stuck on a **single-lane road**. The bottleneck is no longer how fast the factory can calculate—it is how fast the road can deliver data from memory.

### How It Works in 3 Simple Steps

1. **Reading your message is a full-highway sprint.** When you hit send, the chip processes all the words in your question in parallel. Because it reuses the same loaded numbers across hundreds of words at once, the calculating engines run near full power.
2. **Writing the reply turns into a memory traffic jam.** Because each new word depends on the word written right before it, the chip generates them sequentially. Loading billions of stored numbers from memory just to produce one single word leaves the fast calculators waiting on the delivery road.
3. **Engineers beat the traffic jam with three clever tricks.** First, they **pack numbers smaller** (storing rounded values instead of ultra-long decimals) so every truck carries twice or four times as much knowledge. Second, they **manage short-term conversation memory in neat reusable pages** instead of reserving giant half-empty blocks. Third, they **use a tiny speedy helper to guess several upcoming words at once**, letting the main model verify all of them in a single highway trip.

### Real-Life Everyday Example

Think about using a popular AI assistant at 8:00 PM when thousands of people are chatting simultaneously. First, you notice a brief pause before the very first word appears—that is the fast parallel reading stage digesting your prompt. Then words begin streaming onto your screen at a steady rhythm—that is the road-limited writing stage.

Instead of running one person's request alone on a single-lane road, modern AI servers **carpool dozens of users into the same trip**. Each time the chip hauls the model's numbers out of memory, it generates the next word for thirty different conversations at once. Everyone gets smooth, snappy replies while the cloud provider cuts energy and hardware costs dramatically.

### What You Just Learned

- **Memory speed often beats raw calculator speed:** Modern AI chips can calculate far faster than memory can feed them, making the data road—not arithmetic—the main speed limit during chat generation.
- **Reading and writing behave like opposite jobs:** Digesting your prompt in parallel keeps the chip busy, whereas generating words one by one clogs the memory highway.
- **Smarter packing and carpooling multiply speed:** Shrinking stored numbers, organizing conversation memory without waste, batching multiple users together, and checking several drafted words per trip unlock huge speedups without sacrificing quality.

:::quickcheck Why can upgrading to a faster calculator chip barely speed up a solo chatbot?
Suppose you buy a brand-new chip that can perform twice as many calculations per second as your old chip, but its memory highway transfers data at the exact same speed. When one person chats with a large AI model one word at a time, will replies suddenly arrive twice as fast?
:::answer
No—replies will arrive at almost the exact same speed. When generating one word at a time for a single user, the chip spends nearly all its time waiting for the model's stored numbers to travel from memory across the highway. Until you widen the memory road, shrink the numbers being moved, or group more work into each trip, a faster calculator simply finishes its tiny burst of work sooner and goes back to waiting.
:::

---

## 1. Historical Context & Formal Problem Statement

Over the past two decades, peak accelerator compute (FLOP/s) scaled by more than $1000\times$ through specialized matrix-multiply engines—Google's systolic-array **TPU** (Jouppi et al., 2017) and NVIDIA's **Tensor Cores** (Volta through Hopper H100 and Blackwell B200)—while High-Bandwidth Memory (HBM) transfer rates grew by only $\sim 30\times$. This widening **Memory Wall** (Gholami et al., 2024) rendered naive execution of Transformer attention and decode loops severely underutilized.

Four breakthroughs reshaped production inference systems between 2022 and 2025:
1. **IO-Aware Attention (FlashAttention, Dao et al., 2022):** Tiled self-attention inside fast on-chip SRAM ($O(20\text{--}50\text{ MB})$ at $\sim 20\text{ TB/s}$) using online softmax rescaling, eliminating quadratic $O(N^2)$ HBM materialization of attention matrices.
2. **Post-Training Quantization (LLM.int8(), GPTQ, AWQ, FP8):** Compressed weights and activations from 16-bit floating point to 8-bit or 4-bit formats while mitigating emergent outlier channels (Dettmers et al., 2022; Lin et al., 2024), directly multiplying effective HBM bandwidth.
3. **Virtual-Memory KV Management & Continuous Batching (Orca, vLLM/PagedAttention, Kwon et al., 2023):** Replaced static contiguous KV-cache reservation with OS-style non-contiguous memory paging and iteration-level scheduling, eliminating $> 60\%$ memory fragmentation and boosting serving throughput by $2\times\text{--}4\times$.
4. **Lossless Speculative Decoding (Leviathan et al., 2023; Chen et al., 2023):** Used a lightweight draft model to propose $\gamma$ candidate tokens verified in parallel by the target model in a single compute-rich forward pass, breaking the sequential 1-token-per-weight-read barrier without altering the exact output distribution.

Formally, an inference serving engine schedules a stochastic arrival stream of requests $\{r_i\}$ with prompt lengths $n_i$ and output lengths $T_i$ over a cluster of $G$ accelerators, optimizing three coupled Service-Level Objectives (SLOs):
- **Time-to-First-Token (TTFT):** Prefill + queueing latency $t_{\text{TTFT}} \le \tau_{\text{prefill}}$.
- **Time-Per-Output-Token (TPOT / Inter-Token Latency):** Mean decode step time $t_{\text{TPOT}} \le \tau_{\text{decode}}$.
- **System Goodput:** Total tokens per second per dollar/watt emitted by requests satisfying both SLOs simultaneously.

---

## 2. Mathematical Foundations & Formalism

### Notation

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $F_{\text{peak}}$ | $\mathbb{R}_{>0}$ (FLOP/s) | Peak accelerator matrix-multiply throughput for a given dtype |
| $\beta_{\text{HBM}}$ | $\mathbb{R}_{>0}$ (bytes/s) | Peak off-chip HBM memory bandwidth |
| $I_{\text{op}}, I^*$ | FLOPs/byte | Operational arithmetic intensity and hardware ridge point $F_{\text{peak}} / \beta_{\text{HBM}}$ |
| $P$ | $\mathbb{N}$ | Total number of model parameters |
| $b_w$ | $\mathbb{R}_{>0}$ (bytes) | Storage bytes per weight ($2$ for BF16, $1$ for FP8/INT8, $0.5$ for INT4) |
| $B, S$ | $\mathbb{N}^2$ | Concurrent batch size and sequence length |
| $L, n_{\text{kv}}, d_h$ | $\mathbb{N}^3$ | Layer count, KV head count (GQA), and head dimension |
| $M_{\text{SRAM}}$ | $\mathbb{R}_{>0}$ (bytes) | On-chip SRAM capacity per streaming multiprocessor / chip |
| $\Delta, b$ | $\mathbb{R}_{>0}, \mathbb{N}$ | Uniform quantization step size and bit-width |
| $p(x), q(x)$ | $\Delta(\mathcal{V})$ | Target and draft autoregressive next-token distributions |
| $\gamma, \alpha, c$ | $\mathbb{N}, [0,1], \mathbb{R}_{>0}$ | Speculative lookahead length, mean acceptance rate, draft/target time ratio |

### 2.1 The Roofline Model and Prefill vs. Decode Regimes

> **Definition:** **Roofline Model & Ridge Point (Williams et al., 2009).** For a computational kernel performing $W_{\text{flops}}$ floating-point operations while transferring $Q_{\text{bytes}}$ bytes between HBM and compute units, its **arithmetic intensity** is $I_{\text{op}} = W_{\text{flops}} / Q_{\text{bytes}}$. The attainable throughput is bounded by:
> $$
> P_{\text{att}}\!\left(I_{\text{op}}\right) = \min\!\left(F_{\text{peak}}, \; \beta_{\text{HBM}} \cdot I_{\text{op}}\right), \qquad I^* = \frac{F_{\text{peak}}}{\beta_{\text{HBM}}}.
> $$
> Kernels with $I_{\text{op}} < I^*$ are **memory-bandwidth-bound**; kernels with $I_{\text{op}} \ge I^*$ are **compute-bound**.

For an NVIDIA H100 SXM5 executing dense BF16 Tensor Core GEMMs, $F_{\text{peak}} = 989\text{ TFLOP/s}$ and $\beta_{\text{HBM}} = 3.35\text{ TB/s}$, yielding a ridge point of:

$$
I^*_{\text{H100, BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2 \text{ FLOPs/byte.}
$$

> **Proposition:** **Prefill vs. Decode Operational Intensity.** Consider a linear projection $Y = X W^\top$ with $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ stored at $b_w$ bytes/parameter and $T$ active tokens processed simultaneously ($T = B \cdot S$ in prefill; $T = B$ in decode). Neglecting bias terms, compute requires $W_{\text{flops}} = 2 T d_{\text{out}} d_{\text{in}}$ FLOPs and HBM traffic requires $Q_{\text{bytes}} = b_w d_{\text{out}} d_{\text{in}} + b_a T (d_{\text{in}} + d_{\text{out}})$ bytes. In the regime $T \ll \min(d_{\text{in}}, d_{\text{out}})$:
> $$
> I_{\text{op}}(T) = \frac{2 T d_{\text{out}} d_{\text{in}}}{b_w d_{\text{out}} d_{\text{in}} + b_a T (d_{\text{in}} + d_{\text{out}})} \approx \frac{2 T}{b_w}.
> $$

Consequences are immediate:
- **Single-Request Decode ($B = 1$, BF16 $b_w = 2$):** $I_{\text{op}} \approx 1\text{ FLOP/byte} \ll I^* \approx 295$. Over $99.6\%$ of the H100's Tensor Cores sit idle waiting on HBM!
- **Critical Decode Batch Size:** To saturate compute, decode requires $B^* \approx \frac{b_w}{2} I^*$. Reducing weights from BF16 ($b_w = 2$) to INT4 ($b_w = 0.5$) quadruples arithmetic intensity and cuts minimum decode latency by up to $4\times$:
  $$
  t_{\text{decode}}^{\min}(B, S) = \frac{b_w P + 2 b_{\text{kv}} B L S n_{\text{kv}} d_h}{\beta_{\text{HBM}}}.
  $$
- **Prefill ($T = B \cdot S \ge 512$):** $I_{\text{op}}$ readily exceeds $I^*$, fully saturating Tensor Cores.

### 2.2 Quantization Error and Activation-Aware Weight Quantization (AWQ)

Uniform symmetric $b$-bit quantization maps a real weight $w \in [-w_{\max}, w_{\max}]$ with step size $\Delta = \frac{w_{\max}}{2^{b-1} - 1}$ to $\hat{w} = \Delta \cdot \operatorname{clip}\!\left(\lfloor w / \Delta \rceil, -(2^{b-1}-1), 2^{b-1}-1\right)$. Modeling the rounding residual $\epsilon = \hat{w} - w$ as uniform on $[-\Delta/2, \Delta/2]$ gives mean-squared quantization noise:

$$
\mathbb{E}\!\left[\epsilon^2\right] = \frac{1}{\Delta} \int_{-\Delta/2}^{\Delta/2} u^2 \, du = \frac{\Delta^2}{12}, \qquad \operatorname{SQNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\mathbb{E}[w^2]}{\Delta^2 / 12}\right) \approx 6.02\, b + C_{\text{dist}}.
$$

Each lost bit increases quantization MSE by $4\times$ ($6.02\text{ dB}$). In LLMs above 6B parameters, emergent activation outliers concentrate massive magnitude in $< 1\%$ of input channels $j$. Because the output error of a linear layer is $\Delta y = \sum_j (\hat{W}_{:, j} - W_{:, j}) x_j$, quantizing weights multiplying huge $x_j$ causes catastrophic accuracy loss. **AWQ** (Lin et al., 2024) applies an algebraically invariant per-channel rescaling $s \in \mathbb{R}_{>0}^{d_{\text{in}}}$:

$$
y = W x = \left(W \operatorname{diag}(s)\right)\!\left(\operatorname{diag}(s)^{-1} x\right),
$$

choosing $s_j = \left(\frac{1}{N}\sum_n |x_{n,j}|\right)^\beta$ ($\beta \in [0, 1]$ tuned via grid search). Scaling up a salient weight column by $s_j > 1$ without increasing the group's max range $\Delta$ shrinks its effective output error by $1/s_j$ while retaining pure uniform INT4 GEMM kernels.

### 2.3 IO-Aware Attention (FlashAttention) & PagedAttention

Standard attention materializes $S = Q K^\top \in \mathbb{R}^{N \times N}$ and $P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}$ in HBM, incurring $\Theta(N d + N^2)$ HBM reads/writes. **FlashAttention** (Dao et al., 2022) partitions $Q, K, V$ into blocks fitting in on-chip SRAM of size $M_{\text{SRAM}}$, maintaining running row-wise maxima $m_i$ and denominators $\ell_i$ via online softmax rescaling:

$$
m_{\text{new}} = \max(m_{\text{old}}, \tilde{m}), \qquad \ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + e^{\tilde{m} - m_{\text{new}}} \tilde{\ell},
$$

reducing exact attention HBM traffic to $\Theta\!\left(\frac{N^2 d^2}{M_{\text{SRAM}}}\right)$—a $5\times\text{--}10\times$ IO reduction for long contexts.

During decode, **PagedAttention** (Kwon et al., 2023) divides each request's logical KV cache into fixed-size pages of $B_{\text{tok}}$ tokens (typically $B_{\text{tok}} = 16$) mapped via a logical-to-physical block table. Only the final partially filled page wastes space, bounding internal fragmentation to at most $B_{\text{tok}} - 1$ tokens per sequence ($< 4\%$ of KV memory) while enabling Copy-on-Write prefix sharing across parallel beam/CoT rollouts.

### 2.4 Speculative Decoding: Exactness Theorem and Expected Speedup

> **Theorem:** **Lossless Speculative Decoding (Leviathan et al., 2023; Chen et al., 2023).** Let $q(\cdot \mid x_{<t})$ be a fast draft distribution and $p(\cdot \mid x_{<t})$ be the target model distribution. Sample a candidate token $x \sim q$, accept it with probability $A(x) = \min\!\left(1, \frac{p(x)}{q(x)}\right)$, and upon rejection sample a replacement token from the residual distribution:
> $$
> p'(x) = \frac{\max\!\left(0, \, p(x) - q(x)\right)}{\sum_{v \in \mathcal{V}} \max\!\left(0, \, p(v) - q(v)\right)}.
> $$
> Then the resulting emitted token follows the target distribution $p(x)$ **identically**.

**Proof:** First observe that the overall acceptance probability is $\alpha = \sum_v q(v) \min\!\left(1, \frac{p(v)}{q(v)}\right) = \sum_v \min(p(v), q(v))$. Therefore the rejection probability equals:

$$
1 - \alpha = \sum_{v \in \mathcal{V}} \left(p(v) - \min(p(v), q(v))\right) = \sum_{v \in \mathcal{V}} \max(0, p(v) - q(v)),
$$

which is precisely the normalizing denominator of $p'(x)$. The total probability of emitting any token $x \in \mathcal{V}$ is the sum of accepting $x$ directly or rejecting the draft and resampling $x$ from $p'$:

$$
P_{\text{spec}}(x) = q(x) \min\!\left(1, \frac{p(x)}{q(x)}\right) + (1 - \alpha) \cdot \frac{\max(0, p(x) - q(x))}{1 - \alpha} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x). \quad \blacksquare
$$

Because one parallel verification pass of $\gamma$ draft tokens produces at least $1$ token (the resampled or bonus token) and up to $\gamma + 1$ tokens, under i.i.d. acceptance probability $\alpha$, the expected number of tokens generated per verification cycle is the truncated geometric sum:

$$
\mathbb{E}[N_{\text{tok}}] = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}.
$$

If each draft step takes time $c \cdot t_{\text{target}}$ ($c \ll 1$) and verifying $\gamma$ tokens in parallel takes $\approx t_{\text{target}}$ (still memory-bandwidth-bound for small $\gamma$), the expected wall-clock speedup is:

$$
\text{Speedup}(\gamma, \alpha, c) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}.
$$

---

## 3. Systems Architecture & Production Implementation

Production LLM serving engines (vLLM, TensorRT-LLM, SGLang) combine: (1) **Disaggregated Prefill/Decode Pools** (DistServe / Splitwise), isolating compute-heavy prefill nodes from latency-sensitive decode nodes and transferring KV caches over NVLink/InfiniBand RDMA; (2) **CUDA Graphs**, capturing static decode execution graphs to eliminate $5\text{--}20\,\mu\text{s}$ per-kernel CPU launch overhead; and (3) **Speculative Verification & Paged KV Allocators**.

Below is a clean, self-contained PyTorch implementation of exact **Speculative Decoding Verification** and a **Roofline Hardware Latency Analyzer** with explicit tensor shapes.

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import torch


def speculative_verify_step(
    draft_tokens: torch.Tensor,   # Shape: (gamma,), int64 proposed token IDs
    draft_probs: torch.Tensor,    # Shape: (gamma, V), q(v | prefix, x_{<i})
    target_probs: torch.Tensor,   # Shape: (gamma + 1, V), p(v | prefix, x_{<i})
) -> Tuple[torch.Tensor, int]:
    """
    Executes exact rejection sampling verification for gamma draft tokens
    per Leviathan et al. (2023). Returns accepted tokens plus one bonus/resampled
    token (length in [1, gamma + 1]) and the count of accepted draft tokens.
    """
    gamma, V = draft_probs.shape
    assert draft_tokens.shape == (gamma,)
    assert target_probs.shape == (gamma + 1, V)

    device = draft_tokens.device
    eps = 1e-12

    # Gather p(x_i) and q(x_i) along vocabulary axis: Shape (gamma,)
    idx = draft_tokens.unsqueeze(-1)                                      # (gamma, 1)
    p_x = torch.gather(target_probs[:gamma], dim=-1, index=idx).squeeze(-1)  # (gamma,)
    q_x = torch.gather(draft_probs, dim=-1, index=idx).squeeze(-1)           # (gamma,)

    accept_probs = torch.clamp(p_x / (q_x + eps), max=1.0)                # (gamma,)
    uniform_draws = torch.rand(gamma, device=device, dtype=p_x.dtype)     # (gamma,)
    accepted_mask = uniform_draws <= accept_probs                         # (gamma,)

    # Locate first rejection index (or gamma if all draft tokens accepted)
    reject_indices = torch.nonzero(~accepted_mask, as_tuple=False).flatten()
    if reject_indices.numel() > 0:
        first_reject = int(reject_indices[0].item())
        # Resample from normalized residual max(0, p - q) at position first_reject
        residual = torch.clamp(
            target_probs[first_reject] - draft_probs[first_reject], min=0.0
        )                                                                 # (V,)
        residual_sum = residual.sum()
        if residual_sum > eps:
            residual = residual / residual_sum
        else:
            residual = target_probs[first_reject]
        next_token = torch.multinomial(residual, num_samples=1)           # (1,)
        emitted = torch.cat([draft_tokens[:first_reject], next_token], dim=0)
        return emitted, first_reject
    else:
        # All gamma draft tokens accepted: sample bonus token from p_{gamma}
        bonus_token = torch.multinomial(target_probs[gamma], num_samples=1)  # (1,)
        emitted = torch.cat([draft_tokens, bonus_token], dim=0)
        return emitted, gamma


@dataclass(frozen=True)
class AcceleratorSpec:
    name: str
    peak_tflops: float      # Dense compute ceiling (TFLOP/s) for active dtype
    hbm_bw_tb_s: float      # Off-chip memory bandwidth (TB/s)
    hbm_capacity_gb: float  # Total HBM capacity (GB)

    @property
    def ridge_point(self) -> float:
        """Hardware ridge point I* in FLOPs/byte."""
        return self.peak_tflops / self.hbm_bw_tb_s


def estimate_decode_step_ms(
    spec: AcceleratorSpec,
    num_params_b: float,     # Billions of parameters (e.g., 70.0)
    bytes_per_weight: float, # 2.0 (BF16), 1.0 (FP8), 0.5 (INT4)
    batch_size: int,
    seq_len: int,
    num_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_kv: float = 2.0,
) -> Tuple[float, float, str]:
    """
    Computes Roofline lower bound on decode step latency (ms), arithmetic intensity,
    and active bottleneck regime ('memory-bound' vs 'compute-bound').
    """
    params = num_params_b * 1e9
    weight_bytes = params * bytes_per_weight
    kv_bytes = 2.0 * batch_size * num_layers * seq_len * n_kv_heads * head_dim * bytes_per_kv
    total_bytes = weight_bytes + kv_bytes

    # Approximate dense decode FLOPs: 2 * P * B + 4 * B * L * S * n_kv * d_h (attention)
    flops = 2.0 * params * batch_size + 4.0 * batch_size * num_layers * seq_len * n_kv_heads * head_dim
    intensity = flops / total_bytes

    t_mem_s = total_bytes / (spec.hbm_bw_tb_s * 1e12)
    t_comp_s = flops / (spec.peak_tflops * 1e12)
    regime = "memory-bound" if t_mem_s >= t_comp_s else "compute-bound"
    return max(t_mem_s, t_comp_s) * 1e3, intensity, regime
```

### Production Engineering Best Practices

- **Chunked Prefill and Disaggregation:** Mixing a 32K-token prefill with ongoing decode requests stalls every user's inter-token latency for hundreds of milliseconds. Modern schedulers either split long prefills into fixed 512–2,048 token chunks (*Chunked Prefill*, Sarathi-Serve) or route prefill and decode to separate GPU pools connected via high-speed RDMA.
- **FP8 GEMMs on Hopper/Blackwell:** Using E4M3 FP8 weights and activations doubles Tensor Core throughput ($1{,}979\text{ TFLOP/s}$ on H100) while halving HBM weight bandwidth, achieving near-lossless perplexity ($< 0.1\%$ degradation) with dynamic per-block scaling factors.
- **Tensor Parallelism vs. Pipeline Parallelism:** For latency-critical decode of 70B–405B models, intra-node NVLink **Tensor Parallelism (TP=4 or TP=8)** aggregates HBM bandwidth linearly across GPUs (e.g., $8 \times 3.35 = 26.8\text{ TB/s}$) while keeping AllReduce latency under $\sim 15\,\mu\text{s}$ per layer.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

### Accelerator Hardware & Inference Optimization Comparison

| Hardware / Technique | Key Mechanism | Compute / Bandwidth Profile | Latency Impact (TPOT / TTFT) | Throughput Gain | Primary Trade-Off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA H100 SXM5 (BF16 / FP8) | Hopper Tensor Cores + HBM3 | $989 / 1{,}979\text{ TFLOP/s}$; $3.35\text{ TB/s}$ | Baseline reference | High with FP8 + batching | High $I^* \approx 295\text{--}590$ FLOPs/B |
| NVIDIA B200 (FP8 / FP4) | Blackwell Tensor Cores + HBM3e | $\approx 4.5 / 9.0\text{ PFLOP/s}$; $8.0\text{ TB/s}$ | $\sim 2.4\times$ faster decode BW | Massive FP4 & NVLink5 scale | Power & liquid cooling envelope |
| Google TPU v5p / Trillium | Systolic MXU + 3D Torus ICI | High ICI bisection, HBM2e/3 | Strong deterministic latency | Leading TCO at mega-scale | XLA static-shape compiler constraints |
| SRAM-First ASICs (Groq / Cerebras) | On-chip SRAM eliminates HBM | $80\text{ TB/s+}$ on-chip BW | Ultra-low TPOT ($< 2\text{ ms}$) | High per-user speed | Many chips needed for 70B+ capacity |
| FlashAttention-2 / 3 | SRAM tiling + async TMA | $\Theta(N^2 d^2 / M)$ HBM IO | $2\times\text{--}4\times$ faster long prefill | Enables 128K+ context | Custom arch-specific CUDA kernels |
| PagedAttention + Continuous Batching | Virtual KV pages + iter sched | $< 4\%$ KV fragmentation | Slightly higher metadata lookup | $2\times\text{--}4\times$ request goodput | Added block-table indirection |
| INT4 Weight-Only (AWQ / GPTQ) | 4-bit weights, FP16 compute | $4\times$ weight BW compression | $2.5\times\text{--}3.5\times$ low-batch TPOT | Diminishes at high batch $B$ | Mild quality drop on hard math/code |
| Speculative Decoding (Draft / EAGLE) | Parallel $\gamma$-token verify | Trades idle FLOPs for tokens | $2\times\text{--}3.5\times$ TPOT speedup | Drops at large batch $B$ | Sensitive to acceptance rate $\alpha$ |

> **Failure Mode:** **Emergent Activation Outliers Breaking Naive INT8 Quantization.** Dettmers et al. (2022) discovered that Transformers above $\sim 6.7\text{B}$ parameters develop systematic feature dimensions with activation magnitudes $20\times\text{--}100\times$ larger than the median across all layers. Naive per-tensor INT8 quantization stretches the step size $\Delta$ to accommodate these outliers, collapsing the remaining $99.9\%$ of normal channels to zero and destroying model perplexity unless mitigated via SmoothQuant, AWQ channel scaling, or blockwise FP8.

> **Failure Mode:** **Speculative Decoding Overhead Collapse Under High Batch or High Temperature.** Because speculative verification processes $B \cdot (\gamma + 1)$ tokens simultaneously, once $B \cdot (\gamma + 1)$ exceeds the hardware ridge point $I^*$, verification ceases to be "free" and becomes compute-bound, eroding speedup. Similarly, high sampling temperature or domain mismatch lowers acceptance rate $\alpha$, making $\gamma c$ draft overhead slower than standard autoregressive decoding.

> **Failure Mode:** **KV-Cache Preemption Cascades.** Under sudden spikes in long-context requests, physical KV-cache pages saturate HBM, forcing schedulers to swap pages to host DRAM over PCIe or discard and recompute prefixes. Without strict admission control and prefix-aware routing, latency tails (p99 TTFT/TPOT) degrade catastrophically.

### Open Research Frontiers

1. **Microscaling Floating Point (MXFP4 / NVFP4):** Hardware-native 4-bit floating-point formats with shared 8-bit exponent scales per 16–32 elements, bringing near-FP8 accuracy to 4-bit Tensor Core GEMMs on Blackwell-class silicon.
2. **Feature-Level Speculative Heads (Medusa & EAGLE):** Replacing separate draft LLMs with lightweight heads predicting future tokens directly from the target model's penultimate hidden states, pushing acceptance rates $\alpha > 0.85$ with tree-structured verification.
3. **Sub-Quadratic & Hybrid State-Space Attention:** Interleaving full global attention layers with sliding-window attention or linear recurrent layers (Mamba-2 / Jamba) to bound KV-cache memory growth to $O(1)$ per sequence on million-token contexts.

---

## 5. Graduate Seminar Self-Check

:::exercise Roofline Decode Latency and Critical Batch Size on H100 SXM5
An NVIDIA H100 SXM5 delivers $F_{\text{peak}} = 989\text{ TFLOP/s}$ (BF16) and $\beta_{\text{HBM}} = 3.35\text{ TB/s}$. Consider serving a $P = 70\text{B}$ dense Transformer with negligible KV cache (short prompt) during autoregressive decode.
1. Compute the theoretical minimum Time-Per-Output-Token (TPOT) at batch size $B = 1$ (and maximum tokens/sec) if weights are stored in (a) BF16 ($b_w = 2$ bytes, across 2 GPUs with combined $6.70\text{ TB/s}$ assuming ideal TP=2 scaling) and (b) INT4 weight-only ($b_w = 0.5$ bytes, fitting on 1 GPU with $3.35\text{ TB/s}$).
2. Using the Roofline approximation $I_{\text{op}}(B) \approx \frac{2 B}{b_w}$, compute the critical batch size $B^*$ required to transition from memory-bound to compute-bound on a single H100 (BF16 Tensor Core math) for BF16 weights vs. INT4 weights.
:::solution
1. **Minimum decode latency at $B = 1$:**
- **(a) BF16 across 2 H100 GPUs (TP=2):** Weight volume is $2 \times 70\text{ GB} = 140\text{ GB}$, aggregate bandwidth is $6.70\text{ TB/s} = 6{,}700\text{ GB/s}$:
$$
t_{\text{TPOT}}^{\text{BF16}} \ge \frac{140\text{ GB}}{6{,}700\text{ GB/s}} \approx 20.90\text{ ms} \implies \text{max } 47.9\text{ tokens/s.}
$$
- **(b) INT4 weight-only on 1 H100 GPU:** Weight volume is $0.5 \times 70\text{ GB} = 35\text{ GB}$, bandwidth is $3{,}350\text{ GB/s}$:
$$
t_{\text{TPOT}}^{\text{INT4}} \ge \frac{35\text{ GB}}{3{,}350\text{ GB/s}} \approx 10.45\text{ ms} \implies \text{max } 95.7\text{ tokens/s.}
$$
Notice that 1 GPU in INT4 delivers **twice** the single-user decode speed of 2 GPUs in BF16 (at half the hardware cost) purely due to weight-bandwidth compression!

2. **Critical batch size $B^*$:**
The H100 BF16 ridge point is $I^* = \frac{989}{3.35} \approx 295.2\text{ FLOPs/byte}$. Setting $\frac{2 B^*}{b_w} = I^*$ gives $B^* = \frac{b_w}{2} I^*$:
- **BF16 weights ($b_w = 2$):** $B^* \approx 295$ concurrent sequences.
- **INT4 weights ($b_w = 0.5$, dequantized to BF16 in registers):** $B^* \approx 0.25 \times 295.2 \approx 74$ concurrent sequences.
Thus INT4 weight quantization loses its latency advantage over BF16 once batch size approaches $B \gtrsim 150\text{--}300$, because both saturate the identical BF16 Tensor Core compute ceiling (whereas native FP8 or FP4 Tensor Cores double or quadruple $F_{\text{peak}}$ as well).
:::

:::exercise Expected Speedup Optimization in Speculative Decoding
A speculative decoding system uses a 1B draft model and a 70B target model with draft-to-target latency ratio $c = 0.05$ and average per-token acceptance probability $\alpha = 0.80$.
1. Compute the expected number of accepted tokens per verification pass $\mathbb{E}[N_{\text{tok}}]$ and the wall-clock speedup for lookahead lengths $\gamma = 3$, $\gamma = 5$, and $\gamma = 10$.
2. Explain intuitively why speedup initially rises with $\gamma$ and then decreases for overly large $\gamma$.
:::solution
Recall $\mathbb{E}[N_{\text{tok}}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$ and $\text{Speedup} = \frac{\mathbb{E}[N_{\text{tok}}]}{\gamma c + 1}$, with $1 - \alpha = 0.20$:
1. Evaluating each lookahead length $\gamma$:
- **$\gamma = 3$:** $\alpha^4 = 0.8^4 = 0.4096$.
$$
\mathbb{E}[N_{\text{tok}}] = \frac{1 - 0.4096}{0.20} = 2.952, \qquad \text{Speedup} = \frac{2.952}{3(0.05) + 1} = \frac{2.952}{1.15} \approx 2.57\times.
$$
- **$\gamma = 5$:** $\alpha^6 = 0.8^6 = 0.262144$.
$$
\mathbb{E}[N_{\text{tok}}] = \frac{1 - 0.262144}{0.20} = 3.689, \qquad \text{Speedup} = \frac{3.689}{5(0.05) + 1} = \frac{3.689}{1.25} \approx 2.95\times.
$$
- **$\gamma = 10$:** $\alpha^{11} = 0.8^{11} \approx 0.08590$.
$$
\mathbb{E}[N_{\text{tok}}] = \frac{1 - 0.08590}{0.20} = 4.571, \qquad \text{Speedup} = \frac{4.571}{10(0.05) + 1} = \frac{4.571}{1.50} \approx 3.05\times.
$$
(For $\gamma = 15$, $\mathbb{E}[N_{\text{tok}}] \approx 4.859$, denominator $= 1.75$, speedup drops back to $2.78\times$.)
2. As $\gamma$ grows, the marginal expected yield of drafting one more token decays exponentially as $\alpha^{\gamma}$, bounded above by $\frac{1}{1-\alpha} = 5$ tokens, while the sequential draft time cost $\gamma c$ grows linearly without bound. Beyond the optimum ($\gamma^* \approx 8\text{--}10$ here), late draft tokens are almost always discarded because an earlier token in the sequence was already rejected.
:::

:::exercise FlashAttention HBM IO Complexity vs. Standard Attention
Consider a single attention head with sequence length $N = 16{,}384$, head dimension $d_h = 128$, stored in BF16 ($2$ bytes/element). Assume on-chip SRAM capacity available for tiling is $M_{\text{SRAM}} = 256\text{ KB}$ ($131{,}072$ BF16 elements).
1. Estimate the HBM read/write volume of **standard materialized attention** (writing and reading the $N \times N$ score and probability matrices $S$ and $P$ in BF16).
2. Using FlashAttention's HBM IO expression $\text{IO}_{\text{FA}} \approx 2 \cdot \left(\frac{N^2 d_h^2}{M_{\text{SRAM}}}\right)$ bytes (accounting for $d_h$ scaling and BF16), compute the order-of-magnitude reduction in HBM traffic.
:::solution
1. **Standard attention HBM traffic for $S$ and $P$:**
The attention matrix has $N^2 = (16{,}384)^2 \approx 2.684 \times 10^8$ entries. In BF16 ($2$ bytes/entry), a single $N \times N$ matrix occupies $\approx 536.9\text{ MB}$. Standard attention performs: write $S$ ($536.9\text{ MB}$), read $S$ + write $P$ for softmax ($1{,}073.7\text{ MB}$), and read $P$ for $PV$ ($536.9\text{ MB}$), totaling $\approx 4N^2 \times 2\text{ bytes} = 2.15\text{ GB}$ of HBM traffic for just **one head of one layer** (ignoring the negligible $4N d_h \times 2 \approx 16.8\text{ MB}$ for $Q, K, V, O$).
2. **FlashAttention HBM traffic:**
With tile sizes $B_c = B_r \approx \frac{M_{\text{SRAM}}}{4 d_h} = \frac{131{,}072}{512} = 256$ tokens, there are $N / B_c = 64$ outer passes streaming $Q, O$ ($\approx 2 N d_h$ elements each). More directly, the IO formula in elements is $\Theta\!\left(\frac{N^2 d_h^2}{M_{\text{SRAM}}}\right)$:
$$
\text{Elements}_{\text{FA}} \approx \frac{(16{,}384)^2 \times 128^2}{131{,}072} = \frac{2.684 \times 10^8 \times 16{,}384}{131{,}072} \approx 3.355 \times 10^7 \text{ elements} \implies \approx 67.1\text{ MB}
$$
(up to a small constant factor $\sim 2\text{--}4\times$ for loading $Q, K, V, O$ tiles, i.e., $\approx 134\text{--}268\text{ MB}$). Compared against $2.15\text{ GB}$, FlashAttention cuts HBM traffic by $\sim 8\times\text{--}16\times$ while requiring zero $O(N^2)$ memory allocation.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Williams, S., Waterman, A., & Patterson, D. (2009).** *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* Communications of the ACM, 52(4), 65–76. Introduces the visual Roofline model and arithmetic intensity to diagnose whether a kernel is compute-bound or memory-bandwidth-bound; forms the analytical backbone for distinguishing LLM prefill from decode.
2. **Jouppi, N. P., Young, C., Patil, N., Patterson, D., Agrawal, G., Bajwa, R., ... & Yoon, D. H. (2017).** *In-Datacenter Performance Analysis of a Tensor Processing Unit.* Proceedings of the 44th Annual International Symposium on Computer Architecture (ISCA), pp. 1–12. Details the systolic-array microarchitecture of Google's first TPU and demonstrates order-of-magnitude gains in performance per watt over contemporary CPUs and GPUs for neural network inference.
3. **Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022).** *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* Advances in Neural Information Processing Systems (NeurIPS), 35, 16344–16359. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135). Tiles exact self-attention inside fast on-chip SRAM using online softmax rescaling, eliminating quadratic HBM materialization and unlocking fast long-context Transformers.
4. **Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022).** *Orca: A Distributed Serving System for Transformer-Based Generative Models.* Proceedings of the 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 521–538. Introduces iteration-level continuous batching and selective batching, allowing completed requests to exit and new prompts to join on every decode step rather than stalling on the longest sequence in a static batch.

### Modern Systems, Scaling & Safety Research

5. **Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023).** *Efficient Memory Management for Large Language Model Serving with PagedAttention.* Proceedings of the 29th Symposium on Operating Systems Principles (SOSP), pp. 611–626. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180). Adapts OS virtual-memory paging to KV caches in vLLM, slashing memory fragmentation below 4% and boosting multi-tenant serving throughput by 2x–4x.
6. **Leviathan, Y., Kalman, M., & Matias, Y. (2023).** *Fast Inference from Transformers via Speculative Decoding.* Proceedings of the 40th International Conference on Machine Learning (ICML), PMLR 202, pp. 19274–19286. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192). Proves mathematically that drafting candidate tokens with a lightweight model and verifying them in parallel via modified rejection sampling delivers 2x–3x speedups with zero change to the exact target distribution.
7. **Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022).** *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* Advances in Neural Information Processing Systems (NeurIPS), 35, 30318–30332. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339). Identifies emergent high-magnitude outlier features above 6.7B parameters and introduces vector-wise mixed-precision decomposition to halve inference memory without accuracy degradation.
8. **Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023).** *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* International Conference on Learning Representations (ICLR). [arXiv:2210.17323](https://arxiv.org/abs/2210.17323). Scales second-order inverse-Hessian quantization to compress 175B-parameter models down to 3–4 bits in a few GPU-hours with minimal perplexity loss.
9. **Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024).** *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration.* Proceedings of Machine Learning and Systems (MLSys), 6. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978). Demonstrates that protecting roughly 1% of salient weights via activation-guided per-channel scaling enables hardware-efficient INT4 quantization without overfitting calibration sets.
10. **Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., & Zhang, H. (2024).** *DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized Large Language Model Serving.* Proceedings of the 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI). Eliminates prefill-decode interference by separating compute-bound prefill and bandwidth-bound decode onto distinct GPU pools, maximizing goodput under tight TTFT and TPOT SLOs.

### Textbooks, Benchmarks & Engineering References

11. **Dao, T. (2024).** *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* International Conference on Learning Representations (ICLR). [arXiv:2307.08691](https://arxiv.org/abs/2307.08691). Minimizes non-matmul FLOPs and refines sequence-level warp scheduling across GPU streaming multiprocessors, sustaining 50%–73% of theoretical peak Tensor Core utilization.
12. **Gholami, A., Yao, Z., Kim, S., Hooper, C., Mahoney, M. W., & Keutzer, K. (2024).** *AI and Memory Wall.* IEEE Micro, 44(3), 33–39. Quantifies the widening historical divergence between accelerator compute scaling and DRAM/HBM bandwidth, framing data movement as the defining hardware constraint of modern LLM inference.
13. **Hennessy, J. L., & Patterson, D. A. (2019).** *Computer Architecture: A Quantitative Approach* (6th ed.). Morgan Kaufmann. The authoritative reference on memory hierarchies, GPU SIMT microarchitecture, domain-specific accelerators, and quantitative Roofline modeling—essential reading for systems-level AI performance engineering.

