# Large Language Models (LLMs)

Every time your phone finishes a text message for you, you are seeing a tiny cousin of a **Large Language Model (LLM)**. Now scale that simple next-word guessing game up to a system that has read billions of pages of books, websites, manuals, and computer code, and something remarkable happens: to guess the next word accurately across every topic on Earth, the model has to learn grammar, facts, logic, and problem-solving along the way. Starting from that approachable intuition, this lesson climbs into the graduate-level science of LLMs as high-capacity autoregressive probability distributions over discrete token sequences, spanning four rigorous pillars: **information-theoretic language modeling objectives**, **subword tokenization geometry**, **post-training alignment and reasoning optimization**, and **memory-bandwidth-bound inference physics (KV caching, prefill/decode rooflines, and sparse Mixture-of-Experts)**.

> **Key Insight:** Next-token prediction is not shallow pattern matching—by Shannon's source coding duality, driving cross-entropy down toward the true entropy of human text forces an LLM to discover compact internal representations of logic, causality, and world structure; at serving time, however, autoregressive decoding is **strictly HBM memory-bandwidth bound**, making KV-cache geometry and precision the decisive systems bottleneck.

---

## 0. From Zero: Explained Simply (No Math Required)

It is easy to look at an AI chatbot writing poetry, debugging code, or explaining history and assume there must be a mysterious digital brain hidden inside. In reality, the core trick behind every Large Language Model starts with an everyday game you already know: **super-autocomplete**.

Imagine a friend who has spent a thousand lifetimes reading almost every public book, encyclopedia, recipe, repair manual, and conversation ever written. If you start a sentence—"To bake sourdough bread, first you..."—your friend does not look up a pre-written answer in a filing cabinet. Instead, they predict the single most sensible next word ("mix"), add it to the sentence, predict the next word ("flour"), and repeat that loop over and over until a complete, helpful guide appears.

Why does such a simple guessing game produce genuine intelligence? Think about a detective novel where the final sentence is: *"Therefore, the real thief must be..."* You cannot guess the right name by memorizing surface phrasing alone—you have to follow the plot, track the alibis, and reason about who was where. At massive scale, becoming world-class at predicting the next word forces the model to build an internal map of how the world works.

### How It Works in 3 Simple Steps

1. **Chop text into bite-sized word pieces (Tokens).** Before reading anything, the model slices sentences into common chunks called **tokens**—whole short words like "cat" or useful pieces like "un-", "believ", and "-able". This keeps its dictionary compact while letting it handle slang, new inventions, and dozens of languages without getting stuck.
2. **Read the library and practice guessing (Pretraining).** The model reads trillions of word pieces. For every single snippet, it covers up the next piece, tries to guess it, checks the real answer, and gently adjusts its internal settings to guess slightly better next time. After billions of rounds of practice, it absorbs grammar, facts, coding patterns, and reasoning habits.
3. **Learn good manners and helpful habits (Post-Training).** A raw autocomplete model just continues text—if you ask it a question, it might reply with five more questions like a quiz sheet! So trainers coach it with examples of clear, honest, helpful answers and reward responses that actually solve the user's problem safely, turning a raw predictor into a reliable assistant.

### Real-Life Everyday Example

Think about cooking dinner with a seasoned chef who has memorized thousands of recipes. You tell them: *"I have chicken, lemons, garlic, and rosemary—give me a 20-minute dinner plan."*

When you hit Send, the LLM first reads your entire request in one quick sweep—like the chef absorbing what is on your kitchen counter. Then it generates its reply **one word piece at a time**, re-reading what it has written so far at each beat so the steps stay consistent. If you dial its "creativity knob" low, it gives you the classic, dependable lemon-garlic skillet every time; if you dial it slightly higher, it explores fresher flavor combinations without losing the plot.

### What You Just Learned

- **LLMs are super-autocomplete scaled to the entire world's text:** They write answers one word piece at a time by predicting what naturally comes next given everything written so far.
- **Predicting well forces real understanding:** To guess the next word accurately in math, code, or mysteries, a model cannot just copy phrases—it must compress logic, facts, and cause-and-effect into its memory.
- **Coaching turns a predictor into an assistant:** Pretraining gives an LLM broad knowledge, while post-training teaches it to follow instructions, admit uncertainty, and hold a helpful conversation.

:::quickcheck Why does an LLM sometimes sound confident even when a fact is wrong?
Suppose you ask an LLM for the exact publication year of an obscure local newsletter it barely saw during training, and it replies smoothly with a plausible-sounding but incorrect date. Based on how next-word prediction works, why did that happen?
:::answer
Because an LLM generates text by picking the most plausible next word pieces given the pattern of the sentence, not by checking a verified filing cabinet. When it does not strongly remember a rare detail, a smooth, realistic-looking year still scores higher than stopping—which is why pairing LLMs with real search tools or grounding documents is so important for strict factual accuracy.
:::

---

## 1. Historical Context & Formal Problem Statement

The mathematical framing of language modeling originates with Claude Shannon (1948, 1951), who defined the entropy rate of English and modeled text as an $n$-th order Markov process. For half a century, statistical $n$-gram language models with backoff and Kneser–Ney smoothing dominated speech recognition and machine translation, yet suffered fatally from the **curse of dimensionality**: estimating transition tables over a vocabulary $|\mathcal{V}| = 50{,}000$ for context length $n = 5$ requires $|\mathcal{V}|^5 \approx 3.1 \times 10^{23}$ entries, assigning zero probability to almost all unseen phrasing.

Yoshua Bengio et al. (2003) overcame discrete sparsity by introducing **Neural Probabilistic Language Models**, mapping discrete tokens into continuous distributed embeddings $E \in \mathbb{R}^{|\mathcal{V}| \times D}$ so semantically similar words share statistical strength. Subsequent milestones transformed language models into general-purpose cognitive engines:

1. **Subword Tokenization (2016):** Sennrich, Haddow, and Birch adapted **Byte-Pair Encoding (BPE)** to open-vocabulary neural translation, eliminating out-of-vocabulary failures while keeping $|\mathcal{V}|$ compact ($32\text{K}$–$256\text{K}$).
2. **Unsupervised Autoregressive Pretraining (2018–2020):** Radford et al. (GPT-1, GPT-2) and Brown et al. (GPT-3, 175B parameters) demonstrated that scaling decoder-only Transformers produces emergent **in-context learning (ICL)**—adapting to novel tasks purely from prompt demonstrations without gradient updates.
3. **Compute-Optimal Scaling & Post-Training Alignment (2022–2023):** Hoffmann et al. (2022) established joint parameter–data scaling laws, while Ouyang et al. (2022, InstructGPT) introduced the modern post-training pipeline—**Supervised Fine-Tuning (SFT)** followed by **Reinforcement Learning from Human Feedback (RLHF)**—aligning raw next-token predictors with helpful, honest, and safe instruction following.
4. **Sparse MoE & Verifiable Reasoning RL (2024–Present):** Frontier LLMs decouple total knowledge capacity from inference FLOPs via **Sparse Mixture-of-Experts (MoE)** and extend capabilities beyond imitation via **Reinforcement Learning with Verifiable Rewards (RLVR)**, allocating dynamic test-time compute to multi-step chains of thought.

### Formal Problem Statement

Given a finite subword vocabulary $\mathcal{V}$ of size $V = |\mathcal{V}|$ and a tokenizer $\tau: \Sigma^* \to \mathcal{V}^*$ mapping raw UTF-8 byte strings to token sequences $x = (x_1, \dots, x_T) \in \mathcal{V}^T$, an autoregressive LLM defines a conditional probability distribution parameterized by $\theta \in \mathbb{R}^N$ via the exact chain rule of probability:

$$
p_\theta(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} p_\theta\big(x_t \mid x_1, \dots, x_{t-1}\big) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
$$

At each step $t$, the Transformer maps $x_{<t}$ to a final hidden state $h_t \in \mathbb{R}^D$, projects via the unembedding matrix $W_U \in \mathbb{R}^{V \times D}$ to logits $z_t = W_U h_t \in \mathbb{R}^V$, and outputs $p_\theta(x_t = v \mid x_{<t}) = \frac{\exp(z_{t, v})}{\sum_{v' \in \mathcal{V}} \exp(z_{t, v'})}$.

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $\mathcal{V}, V$ | Finite set, $\mathbb{Z}_{> 0}$ | Subword token vocabulary and its cardinality ($V \in [32\text{K}, 256\text{K}]$) |
| $x_{1:T}, x_{<t}$ | $\mathcal{V}^T, \mathcal{V}^{t-1}$ | Token sequence of length $T$ and strict causal prefix preceding token $t$ |
| $z_t$ | $\mathbb{R}^V$ | Next-token logit vector at step $t$ ($z_t = W_U h_t$) |
| $\mathcal{L}_{\text{NLL}}, \text{PPL}, \text{BPB}$ | $\mathbb{R}_{> 0}$ | Negative log-likelihood (nats/token), Perplexity, and Bits-per-Byte |
| $\tau, k, p$ | $\mathbb{R}_{> 0}, \mathbb{Z}_{> 0}, (0, 1]$ | Decoding temperature, Top-$k$ cutoff, and Nucleus Top-$p$ probability mass |
| $N, N_{\text{active}}$ | $\mathbb{Z}_{> 0}$ | Total model parameters and active parameters per token (MoE: $N_{\text{active}} \ll N$) |
| $L, H_{kv}, d_h$ | $\mathbb{Z}_{> 0}$ | Transformer depth, key–value heads per layer, and head dimension |
| $s_{\text{bytes}}, \text{BW}_{\text{HBM}}$ | Bytes, Bytes/sec | Numeric storage precision (2 for bf16, 1 for fp8) and GPU HBM bandwidth |
| $M_{\text{KV}}$ | Bytes | Total GPU VRAM consumed by cached key and value tensors |

### 2.1 Cross-Entropy, Perplexity, and Tokenizer-Invariant Bits-per-Byte

> **Definition:** **Autoregressive Cross-Entropy and Perplexity.** Over an evaluation corpus of $T$ tokens drawn from true language distribution $P_{\text{data}}$, the empirical negative log-likelihood (NLL) and **Perplexity (PPL)** are:
> $$
> \mathcal{L}_{\text{NLL}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t}), \qquad \text{PPL}(\theta) = \exp\!\big(\mathcal{L}_{\text{NLL}}(\theta)\big) = \left(\prod_{t=1}^{T} \frac{1}{p_\theta(x_t \mid x_{<t})}\right)^{1/T}
> $$

In expectation, $\mathbb{E}_{P_{\text{data}}}[\mathcal{L}_{\text{NLL}}(\theta)] = H(P_{\text{data}}, p_\theta) = H(P_{\text{data}}) + D_{\text{KL}}(P_{\text{data}} \,\|\, p_\theta)$. Because the intrinsic entropy $H(P_{\text{data}})$ is constant with respect to $\theta$, minimizing next-token NLL is strictly equivalent to minimizing the forward Kullback–Leibler divergence from the true language distribution.

**Crucial Pitfall — Perplexity Is Not Comparable Across Tokenizers:** A tokenizer with a larger vocabulary packs more characters per token, inflating token-level perplexity even when the model assigns *higher* probability to the exact same UTF-8 byte string! To compare models with different vocabularies fairly, graduate evaluations normalize by exact UTF-8 byte length $N_{\text{bytes}}$ using **Bits-per-Byte (BPB)**:

$$
\text{BPB}(\theta) = \frac{N_{\text{tokens}}}{N_{\text{bytes}}} \cdot \frac{\mathcal{L}_{\text{NLL}}(\theta)}{\ln 2} = -\frac{1}{N_{\text{bytes}}} \sum_{t=1}^{N_{\text{tokens}}} \log_2 p_\theta(x_t \mid x_{<t})
$$

> **Proposition:** **Lossless Compression Duality (Shannon Source Coding).** Combining any autoregressive LLM $p_\theta$ with an arithmetic coder produces a uniquely decodable lossless binary code whose compressed length for byte string $S$ satisfies $|C(S)| \le N_{\text{bytes}} \cdot \text{BPB}(\theta) + 2$ bits. Achieving lower BPB requires extracting deeper predictive regularities—grammar, mathematics, factual relations, and programmatic structure—directly inside $\theta$.

### 2.2 Decoding Geometry: Temperature, Top-$k$, Nucleus (Top-$p$), and Min-$p$

Greedy decoding ($\arg\max_v z_{t,v}$) maximizes local per-step likelihood yet frequently collapses into degenerate repetitive loops because high-probability flat modes lack typical-set entropy (Holtzman et al., 2020). Production sampling reshapes logits via temperature $\tau > 0$:

$$
p_\tau(v \mid x_{<t}) = \frac{\exp(z_{t,v} / \tau)}{\sum_{v' \in \mathcal{V}} \exp(z_{t,v'} / \tau)}
$$

As $\tau \to 0^+$, $p_\tau$ concentrates on the argmax; as $\tau \to \infty$, it approaches the uniform distribution $\text{Unif}(\mathcal{V})$. To truncate the unreliable heavy tail of $10^5$ low-probability tokens while adapting dynamically to model entropy, **Nucleus (Top-$p$) Sampling** restricts support to the smallest subset $\mathcal{V}^{(p)} \subseteq \mathcal{V}$ whose cumulative probability reaches threshold $p \in (0, 1]$:

$$
\mathcal{V}^{(p)} = \arg\min_{S \subseteq \mathcal{V}} |S| \quad \text{s.t.} \quad \sum_{v \in S} p_\tau(v \mid x_{<t}) \ge p
$$

Similarly, **Min-$p$ Sampling** retains every token satisfying $p_\tau(v \mid x_{<t}) \ge p_{\min} \cdot \max_{v'} p_\tau(v' \mid x_{<t})$, scaling the cutoff proportionally to the model's peak confidence.

### 2.3 Inference Systems Physics: KV-Cache Memory and Roofline Bounds

Autoregressive LLM serving splits into two sharply distinct physical regimes:

1. **Prefill Phase (Prompt Processing):** All $T_{\text{prompt}}$ input tokens are processed in parallel in a single forward pass. Each linear weight matrix $W \in \mathbb{R}^{D \times D}$ is read once from HBM and multiplied against $B \cdot T_{\text{prompt}}$ token vectors, achieving high arithmetic intensity $\text{AI}_{\text{prefill}} \approx \frac{2 B T_{\text{prompt}} D^2}{2 D^2 s_{\text{bytes}}} = \frac{B T_{\text{prompt}}}{s_{\text{bytes}}}$ FLOPs/byte—**compute-bound** on GPU tensor cores (H100 FP16/BF16 ridge point $\approx 989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295$ FLOPs/byte).
2. **Decode Phase (Autoregressive Token Generation):** Generating one new token per sequence ($T = 1$) reuses cached past keys and values instead of recomputing $O(T^2)$ attention from scratch. The total VRAM required by the **KV cache** across $L$ layers with $H_{kv}$ key–value heads is:

$$
M_{\text{KV}} = \underbrace{2}_{\text{K and V}} \cdot B \cdot T \cdot L \cdot H_{kv} \cdot d_h \cdot s_{\text{bytes}}
$$

During each decode step, the GPU must stream **all active model weights** ($N_{\text{active}} \cdot s_{\text{bytes}}$) plus the **entire KV cache** ($M_{\text{KV}}$) from HBM merely to perform $2 B N_{\text{active}}$ FLOPs. For small batches ($B \ll 295$), arithmetic intensity $\text{AI}_{\text{decode}} \approx \frac{B}{s_{\text{bytes}}}$ falls orders of magnitude below the hardware ridge point—**strictly memory-bandwidth bound**. This yields the exact theoretical single-step latency lower bound (time-per-output-token, TPOT):

$$
\text{TPOT}_{\min} \approx \frac{N_{\text{active}} \cdot s_{\text{bytes}} + M_{\text{KV}}}{\text{BW}_{\text{HBM}}}
$$

### 2.4 Sparse Mixture-of-Experts (MoE) Routing

To scale total parameter knowledge $N$ without linearly increasing $N_{\text{active}}$ (and hence prefill FLOPs and decode HBM traffic), Sparse MoE replaces each dense FFN with $E$ parallel expert FFNs $\{E_1, \dots, E_E\}$ and a lightweight router $G(x) = \text{softmax}(x W_g) \in \Delta^E$ that activates only the top-$k$ experts per token (typically $k = 2$ or $8$ out of $E = 64$–$256$):

$$
\text{MoE}(x) = \sum_{i \in \text{TopK}(G(x))} \frac{G_i(x)}{\sum_{j \in \text{TopK}(G(x))} G_j(x)}\, E_i(x)
$$

An auxiliary load-balancing loss $\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E f_i P_i$ (or bias-based auxiliary-loss-free balancing) prevents router collapse onto a handful of experts.

### LLM Serving & Architecture Cost Table

| System Regime | Bottleneck Resource | Asymptotic Cost per Generated Token | Primary Engineering Optimization |
| :--- | :--- | :--- | :--- |
| Prefill ($T_{\text{prompt}}$ tokens) | Tensor Core FLOPs | $O(T_{\text{prompt}} N_{\text{active}} + L T_{\text{prompt}}^2 D)$ total | FlashAttention, chunked prefill, FP8 GEMMs |
| Decode ($B = 1$, latency-critical) | HBM Bandwidth ($\text{BW}_{\text{HBM}}$) | $\Theta(N_{\text{active}} s_{\text{bytes}} + L T H_{kv} d_h s_{\text{bytes}})$ bytes | Weight/KV quantization (FP8/INT4), GQA/MLA, Speculative Decoding |
| High-Throughput Batched Decode | VRAM Capacity ($M_{\text{KV}}$) | $O(B \cdot T \cdot L \cdot H_{kv} \cdot d_h)$ bytes | Continuous batching, PagedAttention (vLLM), prefix caching |
| Sparse MoE Serving | All-to-All Interconnect & VRAM | $O(N_{\text{active}})$ FLOPs, $O(N_{\text{total}})$ weight VRAM | Expert parallelism across NVLink, FP8 weights |

---

## 3. Systems Architecture & Production Implementation

Production LLM inference engines (vLLM, SGLang, TensorRT-LLM) pair a two-phase **Prefill + KV-Cache Decode** loop with numerically stable log-domain sampling and explicit VRAM budgeting. The self-contained PyTorch implementation below provides (1) a vectorized **Temperature + Top-$k$ + Nucleus Top-$p$ + Min-$p$ Sampler**, (2) a clean two-phase **Autoregressive Generation Loop** using incremental KV caches, and (3) an exact **KV-Cache & HBM Roofline Estimator** for capacity planning.

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    active_params: int
    dtype_bytes: int = 2                 # 2 for bf16/fp16, 1 for fp8


def estimate_serving_physics(
    cfg: ModelConfig,
    batch_size: int,
    seq_len: int,
    hbm_bandwidth_tb_s: float = 3.35,    # NVIDIA H100 SXM5 = 3.35 TB/s
) -> dict[str, float]:
    """Compute exact KV-cache GB and theoretical decode TPOT ceiling."""
    kv_bytes = 2 * batch_size * seq_len * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * cfg.dtype_bytes
    weight_bytes = cfg.active_params * cfg.dtype_bytes
    total_bytes_per_step = weight_bytes + kv_bytes
    bw_bytes_s = hbm_bandwidth_tb_s * 1e12
    min_tpot_ms = (total_bytes_per_step / bw_bytes_s) * 1e3
    max_tok_per_s_per_user = 1000.0 / min_tpot_ms
    return {
        "weights_gb": weight_bytes / (1024 ** 3),
        "kv_cache_gb": kv_bytes / (1024 ** 3),
        "min_tpot_ms": min_tpot_ms,
        "max_user_tok_s": max_tok_per_s_per_user,
        "max_total_tok_s": max_tok_per_s_per_user * batch_size,
    }


def sample_next_token(
    logits: torch.Tensor,                # [B, V] raw next-token logits
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    min_p: float = 0.0,
) -> torch.Tensor:
    """
    Numerically stable vectorized sampler supporting greedy, temperature,
    Top-k, Nucleus (Top-p), and Min-p filtering.
    Returns:
        next_tokens: [B, 1] sampled vocabulary indices.
    """
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)        # [B, 1]

    # Work in FP32 to avoid bf16 probability rounding errors over large V (128K+)
    scaled = logits.float() / temperature                        # [B, V]

    # 1. Optional Top-k truncation
    if top_k > 0 and top_k < scaled.size(-1):
        kth_vals = torch.topk(scaled, top_k, dim=-1).values[:, -1:]  # [B, 1]
        scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))

    # 2. Optional Min-p truncation relative to peak probability
    if min_p > 0.0:
        probs_pre = F.softmax(scaled, dim=-1)                    # [B, V]
        max_probs = probs_pre.max(dim=-1, keepdim=True).values   # [B, 1]
        scaled = scaled.masked_fill(probs_pre < (min_p * max_probs), float("-inf"))

    # 3. Optional Nucleus (Top-p) truncation
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)  # [B, V]
        sorted_probs = F.softmax(sorted_logits, dim=-1)          # [B, V]
        cum_probs = torch.cumsum(sorted_probs, dim=-1)           # [B, V]

        # Shift right by 1 so the first token crossing top_p is ALWAYS kept
        remove_sorted = (cum_probs - sorted_probs) > top_p       # [B, V]
        remove_sorted[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_sorted, float("-inf"))

        # Scatter filtered logits back to original vocabulary positions
        scaled = torch.empty_like(scaled).scatter_(dim=-1, index=sorted_idx, src=sorted_logits)

    probs = F.softmax(scaled, dim=-1)                            # [B, V]
    return torch.multinomial(probs, num_samples=1)               # [B, 1]


@torch.inference_mode()
def autoregressive_generate(
    forward_fn: Callable[
        [torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]],
        Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]],
    ],
    prompt_ids: torch.Tensor,            # [B, T_prompt]
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> torch.Tensor:
    """
    Two-phase Prefill + Incremental KV-Cache Decode engine.
    Args:
        forward_fn: model(input_ids [B, T_step], kv_caches) -> (logits [B, T_step, V], new_caches)
    Returns:
        full_sequence: [B, T_prompt + T_gen]
    """
    B = prompt_ids.size(0)
    generated = prompt_ids                                       # [B, T_prompt]

    # Phase 1: Prefill (compute-bound, processes all T_prompt tokens in parallel)
    logits, kv_caches = forward_fn(prompt_ids, None)             # [B, T_prompt, V]
    next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_p=top_p)  # [B, 1]
    generated = torch.cat([generated, next_token], dim=1)        # [B, T_prompt + 1]
    finished = (next_token.squeeze(-1) == eos_token_id)          # [B]

    # Phase 2: Incremental Decode (HBM-bandwidth bound, T_step = 1 token per call)
    for _ in range(max_new_tokens - 1):
        if bool(finished.all()):
            break
        logits, kv_caches = forward_fn(next_token, kv_caches)    # [B, 1, V]
        next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_p=top_p)
        # Keep emitting EOS for already-finished sequences in the batch
        next_token = torch.where(
            finished.unsqueeze(-1),
            torch.full_like(next_token, eos_token_id),
            next_token,
        )
        generated = torch.cat([generated, next_token], dim=1)
        finished = finished | (next_token.squeeze(-1) == eos_token_id)

    return generated
```

### Production Serving Architecture Notes

1. **PagedAttention and Continuous Batching:** Naively pre-allocating contiguous KV-cache tensors for `max_seq_len` wastes $60$–$80\%$ of GPU VRAM to internal fragmentation. **PagedAttention** (Kwon et al., 2023, vLLM) partitions each request's KV cache into non-contiguous fixed-size virtual memory blocks (e.g., 16 tokens/block) mapped through a block table—eliminating fragmentation and enabling zero-copy shared prefix caching across requests with identical system prompts.
2. **Speculative Decoding (Lossless Latency Acceleration):** Because decode is memory-bandwidth bound, verifying $K = 4$–$8$ candidate tokens in parallel costs virtually the same HBM wall time as generating 1 token. Speculative decoding drafts $K$ tokens using a tiny draft model (or Multi-Token Prediction heads) and applies an exact rejection-sampling criterion against the target LLM, guaranteeing an **identical output distribution** while accelerating single-user generation by $2\times$–$3\times$.
3. **FP32 Logit Sampling:** Over modern vocabularies ($V = 128{,}000$–$256{,}000$), computing cumulative sums `cumsum(sorted_probs)` in `bfloat16` accumulates catastrophic rounding error where probabilities fail to sum to $1.0$. Upcasting the final `[B, V]` logits to `float32` before softmax and nucleus filtering is mandatory.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Modern frontier LLMs are constructed through a multi-stage lifecycle where each phase serves a distinct mathematical objective.

| Lifecycle Stage | Training Objective | Typical Data Scale | Primary Capability Gained | Key Failure Risk |
| :--- | :--- | :--- | :--- | :--- |
| Pretraining | Next-token cross-entropy (NLL) | $10^{12}$–$10^{14}$ raw tokens | World knowledge, syntax, broad priors | Toxicity, refusal to follow instructions, memorization |
| Long-Context Mid-Training | NLL with extended RoPE base | $10^{10}$–$10^{11}$ long docs | $128\text{K}$–$1\text{M}$ context coherence | Short-context regression if mixture unbalanced |
| Supervised Fine-Tuning (SFT) | Token-masked NLL on assistant turns | $10^4$–$10^6$ curated dialogues | Format adherence, chat persona, tool syntax | Imitation ceiling, shallow memorization |
| Preference Optimization (RLHF / DPO) | KL-regularized Bradley–Terry reward | $10^4$–$10^6$ preference pairs | Helpfulness, tone, safety calibration | Sycophancy, verbosity bias, reward hacking |
| Verifiable Reasoning RL (RLVR / GRPO) | Outcome reward (unit tests, math proofs) | $10^4$–$10^6$ verifiable prompts | Self-correction, multi-step planning, CoT | Unfaithful chains of thought, overthinking latency |

> **Failure Mode:** **Hallucination as a Structural Consequence of Maximum-Likelihood Calibration.** An LLM trained purely on next-token likelihood is rewarded for assigning nonzero probability to plausible continuations even when a queried fact was seen only once or never appeared in pretraining. Under standard cross-entropy without an explicit epistemic abstention objective, predicting a fluent fabrication yields lower training loss than abstaining—producing confident, syntactically flawless falsehoods (hallucinations) unless grounded via Retrieval-Augmented Generation (RAG), tool verification, or abstention-aware post-training.

> **Failure Mode:** **Tokenization Pathologies and Multilingual Fertility Tax.** Because BPE operates on statistical byte frequency rather than characters or digits, LLMs exhibit systematic blindness to character-level counting (e.g., letter counting inside subwords) and inconsistent multi-digit arithmetic depending on arbitrary number chunking (`1234` vs. `12` + `34`). Furthermore, English-heavy BPE vocabularies impose a **fertility tax** of $2\times$–$5\times$ more tokens per sentence on non-Latin scripts and low-resource languages—shrinking effective context length and inflating inference latency and API cost proportionally.

### Open Research Frontiers

1. **Test-Time Compute Scaling Laws:** Beyond scaling pretraining parameters $N$ and data $D$, allocating adaptive reasoning tokens and verifier-guided search at inference time opens an orthogonal scaling axis where smaller models out-reason larger static models on formal mathematics and software engineering.
2. **Byte-Level and Tokenizer-Free Architectures:** Eliminating static BPE tokenizers via dynamic patch-based byte models (e.g., entropy-driven byte patching) promises to eliminate character blindness, multilingual fertility inequity, and glitch tokens simultaneously.
3. **Calibrated Uncertainty and Faithful Reasoning:** Ensuring that an LLM's stated chain of thought faithfully reflects the internal causal computation producing its final answer—and that the model reliably abstains when epistemic uncertainty is high—remains an urgent frontier for scientific and high-stakes deployment.

---

## 5. Graduate Seminar Self-Check

:::exercise Exact KV-Cache Memory Budgeting: GQA vs. MHA
Consider a 70B-parameter Transformer LLM with $L = 80$ layers, $H_q = 64$ query heads, head dimension $d_h = 128$, stored in `bfloat16` ($s_{\text{bytes}} = 2$). Compare serving a batch of $B = 16$ concurrent users at context length $T = 32{,}768$ tokens under:
1. Standard Multi-Head Attention ($H_{kv} = 64$).
2. Grouped-Query Attention with group factor $G = 8$ ($H_{kv} = 8$).
Express both results in gigabytes ($\text{GiB} = 2^{30}$ bytes) and compare against an 8-GPU H100 node ($640\text{ GiB}$ total HBM, after reserving $\approx 130\text{ GiB}$ for the 70B `bf16` weights).
:::solution
Using $M_{\text{KV}} = 2 \cdot B \cdot T \cdot L \cdot H_{kv} \cdot d_h \cdot s_{\text{bytes}}$:
1. **Standard MHA ($H_{kv} = 64$):**
- Per token across all 80 layers:
$$
m_{\text{MHA}} = 2 \times 80 \times 64 \times 128 \times 2 = 2{,}621{,}440\text{ bytes} = 2.50\text{ MiB/token}
$$
- For $B = 16$ users at $T = 32{,}768$ tokens ($524{,}288$ total cached tokens):
$$
M_{\text{KV}}^{\text{MHA}} = 524{,}288 \times 2.50\text{ MiB} = 1{,}310{,}720\text{ MiB} = \mathbf{1{,}280\text{ GiB}}
$$
This exceeds the entire remaining HBM of an 8-GPU H100 node ($510\text{ GiB}$ free) by more than $2.5\times$, making batch size 16 impossible without offloading or aggressive quantization.
2. **GQA ($H_{kv} = 8$, $G = 8$):**
- Per token across all 80 layers: $m_{\text{GQA}} = m_{\text{MHA}} / 8 = 0.3125\text{ MiB/token}$ ($320\text{ KiB/token}$).
- Total KV cache for $B = 16, T = 32{,}768$:
$$
M_{\text{KV}}^{\text{GQA}} = \frac{1{,}280}{8} = \mathbf{160\text{ GiB}}
$$
Combined with $\sim 130\text{ GiB}$ of model weights ($290\text{ GiB}$ total), GQA fits comfortably inside an 8-GPU H100 node with $350\text{ GiB}$ of headroom for even larger batches or $128\text{K}$ contexts.
:::

:::exercise HBM Memory-Bandwidth Roofline for Autoregressive Decoding
Suppose you serve a dense 70B-parameter LLM ($N = 7 \times 10^{10}$) for a single user ($B = 1$) at short context (so $M_{\text{KV}} \ll N \cdot s_{\text{bytes}}$) on NVIDIA H100 GPUs, each providing $3.35\text{ TB/s}$ ($3.35 \times 10^{12}$ bytes/s) of HBM bandwidth and $989\text{ TFLOPS}$ of BF16 compute.
1. Compute the theoretical maximum generation speed (tokens/sec) for `bf16` weights ($s_{\text{bytes}} = 2$) tensor-parallelized ideally across 2 H100 GPUs (aggregate $\text{BW} = 6.70\text{ TB/s}$).
2. Calculate the GPU compute utilization (achieved TFLOPS divided by aggregate $1{,}978\text{ TFLOPS}$) at this theoretical memory-bandwidth ceiling, and explain why quantizing weights from `bf16` to `fp8` ($s_{\text{bytes}} = 1$) nearly doubles single-user decode speed.
:::solution
1. In `bf16`, total model weight bytes are $W_{\text{bytes}} = 7 \times 10^{10} \times 2 = 1.40 \times 10^{11}$ bytes ($140\text{ GB}$). Every single generated token must stream all $140\text{ GB}$ across HBM. Ignoring communication overhead across 2 H100s ($\text{BW}_{\text{agg}} = 6.70 \times 10^{12}$ bytes/s):
$$
\text{TPOT}_{\min} = \frac{1.40 \times 10^{11}}{6.70 \times 10^{12}} \approx 0.0209\text{ s} = 20.9\text{ ms/token}
$$
$$
\text{Throughput}_{\max} = \frac{1}{0.0209} \approx \mathbf{47.9\text{ tokens/sec}}
$$
2. Generating one token performs $2 N = 1.40 \times 10^{11}$ FLOPs ($0.14\text{ TFLOP}$). At $47.9\text{ tokens/sec}$, achieved compute is only:
$$
47.9 \times 0.14\text{ TFLOP} \approx 6.70\text{ TFLOPS}
$$
Compared against the $1{,}978\text{ TFLOPS}$ peak compute of 2 H100s, tensor-core utilization is merely $\frac{6.70}{1{,}978} \approx \mathbf{0.34\%}$! The GPUs spend $>99.6\%$ of single-user decode idle waiting on HBM reads. Quantizing weights to `fp8` halves $W_{\text{bytes}}$ to $70\text{ GB}$, halving HBM transfer time and nearly doubling single-user decode speed (to $\sim 95.7\text{ tokens/sec}$, even fitting on a single 80 GB H100).
:::

:::exercise Comparing Language Models Across Different Tokenizers via Bits-per-Byte
Two LLMs are evaluated on the exact same $10{,}000$-byte English benchmark passage:
- **Model A** uses a large vocabulary tokenizer splitting the passage into $2{,}500$ tokens ($4.0$ bytes/token) and achieves token-level perplexity $\text{PPL}_A = 12.0$.
- **Model B** uses a smaller vocabulary tokenizer splitting the same passage into $4{,}000$ tokens ($2.5$ bytes/token) and achieves token-level perplexity $\text{PPL}_B = 6.0$.

Compute the exact **Bits-per-Byte (BPB)** and total compressed bit length for both models. Which model is actually the superior language model on this passage?
:::solution
Recall $\text{BPB} = \frac{N_{\text{tokens}}}{N_{\text{bytes}}} \cdot \log_2(\text{PPL})$ (since $\mathcal{L}_{\text{NLL}} / \ln 2 = \ln(\text{PPL}) / \ln 2 = \log_2(\text{PPL})$).
- **Model A:**
$$
\text{BPB}_A = \frac{2{,}500}{10{,}000} \cdot \log_2(12.0) = 0.25 \times 3.58496 \approx \mathbf{0.8962\text{ bits/byte}}
$$
Total compressed length: $10{,}000 \times 0.8962 \approx 8{,}962$ bits.
- **Model B:**
$$
\text{BPB}_B = \frac{4{,}000}{10{,}000} \cdot \log_2(6.0) = 0.40 \times 2.58496 \approx \mathbf{1.0340\text{ bits/byte}}
$$
Total compressed length: $10{,}000 \times 1.0340 \approx 10{,}340$ bits.

Even though Model B reports a token perplexity **half** that of Model A ($6.0$ vs. $12.0$), **Model A is substantially superior**—assigning $2^{10340 - 8962} = 2^{1378}$ times higher probability to the exact same passage! Never compare raw token perplexities across models with different tokenizers.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Shannon, C. E.** (1948). A Mathematical Theory of Communication. *Bell System Technical Journal*, 27(3), 379–423. — Founded information theory, defining entropy, cross-entropy, and source-coding limits that directly govern next-token prediction and bits-per-byte evaluation in LLMs. Study Part I on discrete Markov sources and the duality between probabilistic modeling and lossless compression.
2. **Bengio, Y., Ducharme, R., Vincent, P., & Janvin, C.** (2003). A Neural Probabilistic Language Model. *Journal of Machine Learning Research (JMLR)*, 3, 1137–1155. — Pioneered continuous distributed word representations jointly trained with a neural next-word probability estimator, overcoming the curse of dimensionality inherent in discrete n-gram tables. Study Section 2 on how shared embedding geometry enables generalization to unseen word sequences.
3. **Sennrich, R., Haddow, B., & Birch, A.** (2016). Neural Machine Translation of Rare Words with Subword Units. *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL)*, 1715–1725. — Adapted Byte-Pair Encoding (BPE) from data compression to open-vocabulary neural language modeling, eliminating out-of-vocabulary failures while keeping vocabulary sizes compact. Study Algorithm 1 on iterative frequency-based symbol merging and its downstream effect on token fertility across languages.
4. **Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I.** (2019). Language Models are Unsupervised Multitask Learners. *OpenAI Technical Report*. — Introduced GPT-2 and byte-level BPE, showing that scaling causal next-token prediction on diverse web text induces zero-shot summarization, translation, and question answering without task-specific supervision. Study the byte-level tokenization design and zero-shot task transfer evaluation.
5. **Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., ... & Amodei, D.** (2020). Language Models are Few-Shot Learners. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 1877–1901. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165). — Demonstrated with 175B-parameter GPT-3 that scaled autoregressive models perform in-context learning directly from prompt demonstrations without gradient updates. Study Section 3 comparing zero-shot, one-shot, and few-shot scaling curves across reasoning and reading-comprehension benchmarks.

### Modern Architectures, Scaling & Systems

1. **Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D.** (2020). Scaling Laws for Neural Language Models. *Preprint*. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361). — Established smooth power-law relationships between cross-entropy test loss and model parameters, dataset size, and training compute across many orders of magnitude. Study the empirical scaling exponents and the distinction between compute-limited and data-limited pretraining regimes.
2. **Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., de Las Casas, D., ... & Sifre, L.** (2022). Training Compute-Optimal Large Language Models. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 30016–30030. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556). — Showed via Chinchilla (70B parameters trained on 1.4T tokens) that compute-optimal pretraining scales model parameters and training tokens roughly equally, overturning earlier parameter-heavy budgets. Study the isoFLOP curves in Section 3 and the practical shift toward inference-optimal over-training.
3. **Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., ... & Lowe, R.** (2022). Training Language Models to Follow Instructions with Human Feedback. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 27730–27744. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155). — Formalized the three-stage InstructGPT post-training pipeline—supervised fine-tuning, reward modeling, and KL-regularized PPO—to align pretrained base models with human intent. Study Section 3.5 on the KL penalty controlling reward hacking and alignment-tax trade-offs.
4. **Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Rozière, B., ... & Lample, G.** (2023). LLaMA: Open and Efficient Foundation Language Models. *Preprint*. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971). — Popularized the modern open-weights decoder blueprint combining RMSNorm, SwiGLU feed-forward blocks, and RoPE, while showing that smaller models trained well past Chinchilla optimality dominate inference economics. Study Section 2 for the exact architectural choices adopted across open-source LLMs.
5. **Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., & Stoica, I.** (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 611–626. — Borrowed virtual memory paging from operating systems to eliminate KV-cache fragmentation in vLLM, enabling near-zero memory waste and copy-on-write prefix sharing across batched requests. Study Section 4 on block tables and continuous iteration-level batching for high-throughput serving.

### Textbooks, Surveys & Protocol Specifications

1. **Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y.** (2020). The Curious Case of Neural Text Degeneration. *International Conference on Learning Representations (ICLR)*. — Diagnosed why likelihood-maximizing decoding falls into repetitive loops and introduced nucleus (top-p) sampling to truncate the unreliable probability tail dynamically. Study the probability-mass distribution plots comparing beam search, top-k, and nucleus sampling.
2. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C.** (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, 53728–53741. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290). — Derived a closed-form reparameterization of the KL-constrained RLHF objective that aligns LLMs directly from preference pairs via a binary cross-entropy loss without online RL rollouts. Study Section 4 for the analytical link between policy log-ratios and implicit Bradley-Terry rewards.
3. **Jurafsky, D., & Martin, J. H.** (2025). *Speech and Language Processing* (3rd ed. draft). Pearson / Open Textbook Edition. — Provides an authoritative, continuously updated graduate textbook covering subword tokenization, neural language modeling, perplexity, instruction tuning, and preference alignment. Study Chapters 7–10 for worked derivations linking classical language modeling to modern Transformer LLMs.
