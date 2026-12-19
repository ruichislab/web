# Open-Source AI and Local Inference: Weight Quantization, Memory-Bandwidth Roofline, and Sparse Routing

Imagine running a capable AI assistant right on your own laptop—on airplane mode, with zero per-message fees, and with not a single word of private data ever leaving your desk. Making multi-billion-parameter models run smoothly on everyday hardware looks like magic, yet it rests on clear physical and engineering principles. Once we build that plain-language intuition from scratch, this lesson climbs into the three mathematical and systems pillars of open-weight and on-device AI: sub-byte group-wise weight quantization (GGUF k-quants, GPTQ, AWQ), Roofline memory-bandwidth engineering (Grouped-Query Attention, fused dequantization kernels, and speculative decoding), and Sparse Mixture-of-Experts (MoE) architectures that decouple stored knowledge from per-token memory traffic.

> **Key Insight:** Single-user autoregressive LLM decoding has an arithmetic intensity near 1 FLOP per byte—orders of magnitude below modern GPU compute ridge points—meaning local token throughput is fundamentally bounded by memory bandwidth divided by active bytes read per token, not raw TFLOPs.

---

## 0. From Zero: Explained Simply (No Math Required)

Before exploring bit-packing formulas and bandwidth ceilings, let us understand how a massive AI model that once demanded a whole data center can now run smoothly inside a personal computer.

Think of a cloud AI as a **giant downtown skyscraper packed with libraries and supercomputers**: it is enormously powerful, yet you depend on an internet connection, pay per visit, and have to send your documents outside your building. Running an open-weight model locally on your own machine is like **packing a remarkably smart, compact encyclopedia into a carry-on suitcase**: it works completely offline, costs nothing extra per question, and keeps every file strictly private.

How does a giant library fit into a carry-on without losing its usefulness? Engineers combine three intuitive ideas. First, they **round off overly long stored numbers**—much like saving a gigantic raw photo as a crisp compressed image that uses a quarter of the storage while looking nearly identical. Second, they **shrink data traffic across the memory wire**, because on a personal computer your chat speed depends on how quickly memory hands numbers to the processor, not on raw calculating horsepower. Third, they **wake only the specialists needed**: picture a clinic with eight specialist doctors where a receptionist calls in just the two right experts for each question instead of waking the entire hospital.

### How It Works in 3 Simple Steps

1. **Compress the stored weights to fit in local memory.** Quantization converts sprawling decimal weights into compact four-bit or five-bit approximations organized into small blocks. That cuts RAM or VRAM usage by three to four times while keeping answers remarkably coherent.
2. **Speed up every word by cutting memory traffic.** When chatting locally, your machine must stream active model weights from memory to pick each new word. Shrinking weights, compressing short-term conversation memory, and optionally letting a tiny helper model draft upcoming words ahead keep responses flowing at a comfortable reading pace.
3. **Route each word through sparse specialists (Mixture of Experts).** Rather than lighting up every circuit for every word, a fast router sends each word to only a small slice of specialist sub-networks—giving you the broad knowledge of a large model at the memory speed of a smaller one.

### Real-Life Everyday Example

Picture a corporate attorney or an independent software engineer reviewing confidential contracts and private source code on a long flight with no Wi-Fi. Uploading sensitive client files to an external cloud API would violate strict privacy policies, and there is no internet connection anyway.

Instead, they launch an open-weight model running directly inside their laptop's unified memory. Because the model is quantized to four bits per number, it fits comfortably in memory with room to spare for long documents, responds smoothly at reading speed, charges zero per-token fees, and guarantees that not a single private sentence ever leaves the device.

### What You Just Learned

- **Local AI delivers privacy, offline reliability, and zero marginal fees:** Running open-weight models on your own hardware eliminates internet dependence and keeps confidential data entirely in-house.
- **Compressing weights improves both fit and speed:** On a single-user machine, shrinking how many bytes each number takes not only fits bigger models into memory, it directly multiplies words generated per second.
- **Waking only a few specialists breaks the size-versus-speed trade-off:** Sparse Mixture-of-Experts models store vast knowledge in memory while streaming only a fraction of parameters for each word.

:::quickcheck Why does a 4-bit quantized model feel nearly four times faster on a laptop than the exact same model stored in 16-bit precision?
Suppose you download the same open-weight model in two formats: an uncompressed version where every number takes 16 bits, and a quantized version where every number takes 4 bits. Assuming both fit inside your laptop's memory, why does the 4-bit version generate words dramatically faster during a solo chat?
:::answer
Because when generating one word at a time for a single user, the true bottleneck is how fast memory transfers the model's numbers to the processor. Since the 4-bit version moves roughly one-fourth as many bytes per generated word, memory traffic drops nearly fourfold and replies stream much faster.
:::

---

## 1. Historical Context & Formal Problem Statement

The democratization of local foundation models progressed through four pivotal shifts over five years:

- **Cloud-Exclusive Monoliths (2020–2022):** Following GPT-3 ($175\text{B}$ parameters requiring $\sim 350\,\text{GB}$ in FP16), frontier inference demanded multi-node datacenter HBM clusters. Early open releases (GPT-J, OPT-175B, BLOOM) replicated dense FP16 footprints that remained inaccessible to individual researchers or consumer workstations.
- **Weight Release Catalyst and CPU/Metal Quantized Inference (2023):** The release of LLaMA (7B–65B) coincided with Georgi Gerganov's `llama.cpp` (GGML/GGUF) and post-training 4-bit quantization algorithms (GPTQ, AWQ, QLoRA). Compressing weights from 16 bits to $\sim 4.5$ bits shrank a 7B model from $14\,\text{GB}$ to $\sim 4.2\,\text{GB}$, unlocking real-time local inference on Apple Silicon unified memory and single consumer GPUs.
- **Architectural Co-Design for Inference Efficiency (2023–2024):** Open-weight families (Llama 3, Mistral/Mixtral, Qwen2.5, Gemma, DeepSeek) adopted Grouped-Query Attention (GQA), Multi-Head Latent Attention (MLA), and Sparse Mixture-of-Experts (MoE). GQA compressed KV-cache footprints by $4\times\text{–}8\times$, while sparse MoE models achieved dense 70B-class quality while streaming only $12\text{B}\text{–}37\text{B}$ active parameters per token.
- **Open-Weight Reasoning and Edge-Native Ecosystems (2025–Present):** Distilled reasoning models (DeepSeek-R1 derivatives, Qwen3, Llama 4 MoE) combined with unified-memory workstations, FP4/INT4 hardware tensor cores, and standardized local runtimes (llama.cpp, Ollama, vLLM, MLX) turned local machines into private coding, research, and agentic reasoning engines.

Formally, given a pretrained Transformer with parameter count $N$, layer count $L$, and hardware constraints $(\text{VRAM}_{\max}, \text{BW}_{\text{mem}}, \text{FLOPs}_{\max})$, local deployment solves a constrained multi-objective optimization problem: find a quantization operator $\mathcal{Q}$, KV-cache precision $b_{\text{kv}}$, and sparse execution policy minimizing task perplexity degradation $\Delta \operatorname{PPL}(\mathcal{Q})$ while maximizing decoded tokens per second ($\text{tok/s}$) subject to total resident memory $M_{\text{total}} \le \text{VRAM}_{\max}$.

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $N, N_{\text{active}}$ | $\mathbb{Z}_+$ | Total model parameters and active parameters fetched per decoded token |
| $\mathbf{W}, \hat{\mathbf{W}}$ | $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | Full-precision weight matrix and dequantized approximation |
| $b_w, b_{\text{eff}}$ | $\mathbb{R}_+$ | Nominal weight bit-width and effective bits-per-weight (bpw) including metadata |
| $g, s, z$ | $\mathbb{Z}_+, \mathbb{R}_+, \mathbb{Z}$ | Quantization group size, block scale factor, and zero-point offset |
| $L, n_{\text{kv}}, d_h$ | $\mathbb{Z}_+$ | Number of layers, KV attention heads (GQA), and per-head dimension |
| $S, B$ | $\mathbb{Z}_+$ | Sequence context length (prompt + generated) and inference batch size |
| $\text{BW}_{\text{mem}}, F_{\text{peak}}$ | $\text{bytes/s}, \text{FLOPs/s}$ | Sustaining memory bandwidth and peak compute throughput of hardware |
| $I, I_{\text{ridge}}$ | $\text{FLOPs/byte}$ | Operational arithmetic intensity and hardware Roofline ridge point $F_{\text{peak}} / \text{BW}_{\text{mem}}$ |
| $E, k$ | $\mathbb{Z}_+$ | Total MoE experts per layer and Top-$k$ active experts routed per token |

### Group-Wise and GGUF K-Quantization Formalism

Uniform asymmetric quantization maps a contiguous block $\mathbf{w} \in \mathbb{R}^g$ of $g$ weights onto $b_w$-bit integers $q \in \{0, 1, \dots, 2^{b_w} - 1\}$ via scale $s$ and zero-point $z$:

$$
s = \frac{\max(\mathbf{w}) - \min(\mathbf{w})}{2^{b_w} - 1}, \qquad z = \operatorname{round}\!\left(-\frac{\min(\mathbf{w})}{s}\right), \qquad q_i = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w_i}{s}\right) + z,\, 0,\, 2^{b_w} - 1\right)
$$

Dequantization reconstructs $\hat{w}_i = s (q_i - z)$. Modeling quantization error $e_i = \hat{w}_i - w_i$ as uniform over $[-s/2, +s/2]$ yields the classic granular quantization MSE $\mathbb{E}[e_i^2] = s^2 / 12$, showing that each additional bit halves $s$ and improves Signal-to-Quantization-Noise Ratio (SQNR) by $10\log_{10}(4) \approx 6.02\,\text{dB}$.

> **Definition:** Because each block of $g$ weights must store scale and zero-point metadata consuming $b_{\text{meta}}$ total bits, the true storage cost is measured in **effective bits-per-weight (bpw)**:

$$
b_{\text{eff}} = b_w + \frac{b_{\text{meta}}}{g}
$$

GGUF **k-quantization** (e.g., `Q4_K_M`) further compresses metadata using two-level **super-blocks** of $G = 256$ weights subdivided into $8$ sub-blocks of $g = 32$ weights: sub-block scales and minima are themselves quantized to $6$ bits, anchored by two FP16 super-block scalars (`d`, `dmin`), yielding:

$$
b_{\text{eff}}(\text{Q4\_K}) = 4 + \frac{8 \times (6 + 6) + 2 \times 16}{256} = 4 + \frac{128}{256} = 4.50\,\text{bpw}
$$

Mixed-precision recipes such as `Q4_K_M` selectively upgrade sensitive tensors (`attention.wv`, `feed_forward.w2`, output embeddings) to `Q6_K`, raising the global average to $\sim 4.85\,\text{bpw}$ while preserving $> 99\%$ of FP16 perplexity.

To protect salient weight channels whose activations exhibit extreme outliers (Dettmers et al., 2022), **Activation-Aware Weight Quantization (AWQ)** introduces a per-channel scaling vector $\mathbf{s} \in \mathbb{R}_+^{d_{\text{in}}}$ solving:

$$
\min_{\mathbf{s}} \;\; \left\lVert \mathcal{Q}(\mathbf{W} \operatorname{diag}(\mathbf{s})) \left(\operatorname{diag}(\mathbf{s})^{-1} \mathbf{X}\right) - \mathbf{W} \mathbf{X} \right\rVert_F^2
$$

Scaling up salient weight columns prior to rounding reduces their relative quantization error without keeping mixed FP16 outlier paths at inference time. Similarly, **GPTQ** minimizes layer-wise Hessian-weighted output error $(\mathbf{W} - \hat{\mathbf{W}}) \mathbf{H} (\mathbf{W} - \hat{\mathbf{W}})^\top$ with $\mathbf{H} = 2\mathbf{X}\mathbf{X}^\top$, compensating for rounding errors by analytically updating remaining unquantized columns using $\mathbf{H}^{-1}$.

### VRAM Footprint and KV-Cache Scaling

Total resident memory for local inference sums static quantized weights, dynamic Key-Value (KV) caches across all $L$ layers, and temporary activation scratchpads:

$$
M_{\text{total}} = M_{\text{weights}} + M_{\text{KV}} + M_{\text{act}}
$$

$$
M_{\text{weights}} = N \cdot \frac{b_{\text{eff}}}{8}, \qquad M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b_{\text{kv}} \quad \text{[bytes]}
$$

Here the factor of $2$ accounts for both Key and Value tensors, and $b_{\text{kv}}$ is bytes per KV element ($2$ for FP16/BF16, $1$ for FP8/Q8\_0, $0.5$ for Q4\_0). Grouped-Query Attention (GQA) reduces $n_{\text{kv}}$ from $n_q$ (e.g., $64$) down to $8$, cutting $M_{\text{KV}}$ by $8\times$ and making $32\text{k}\text{–}128\text{k}$ local context windows tractable.

### Roofline Model and Memory-Bandwidth Token Throughput

Let $\text{FLOPs}(B, S_{\text{step}})$ and $\text{Bytes}(B, S_{\text{step}})$ denote total arithmetic operations and HBM/DRAM traffic required to process $S_{\text{step}}$ tokens in parallel at batch size $B$. The **operational arithmetic intensity** is $I = \text{FLOPs} / \text{Bytes}$.

> **Theorem:** **Decode Memory-Bandwidth Ceiling.** During single-batch ($B = 1$) autoregressive decoding, generating $1$ token requires $\approx 2 N_{\text{active}}$ FLOPs while streaming all active weights ($N_{\text{active}} \cdot b_{\text{eff}} / 8$ bytes) plus the KV cache ($M_{\text{KV}}$ bytes) from memory. Ignoring KV traffic for short contexts, decode arithmetic intensity is bounded strictly by quantization density:

$$
I_{\text{decode}}(B) \approx \frac{2 B \cdot N_{\text{active}}}{N_{\text{active}} \cdot (b_{\text{eff}} / 8)} = \frac{16 B}{b_{\text{eff}}} \quad \text{[FLOPs/byte]}
$$

For FP16 ($b_{\text{eff}} = 16$) at $B = 1$, $I_{\text{decode}} = 1\,\text{FLOP/byte}$; even at 4-bit ($b_{\text{eff}} = 4.5$), $I_{\text{decode}} \approx 3.56\,\text{FLOPs/byte}$. Because modern accelerators have Roofline ridge points $I_{\text{ridge}} = F_{\text{peak}} / \text{BW}_{\text{mem}} \in [100, 350]\,\text{FLOPs/byte}$ (e.g., RTX 4090 FP16 Tensor Core peak $\sim 330\,\text{TFLOP/s}$ over $1.008\,\text{TB/s}$ gives $I_{\text{ridge}} \approx 327$), single-user decoding sits deep inside the **memory-bandwidth-bound** regime, imposing the exact throughput ceiling:

$$
\text{tok/s}_{\max} \le \frac{\text{BW}_{\text{mem}}}{N_{\text{active}} \cdot (b_{\text{eff}} / 8) + M_{\text{KV}}}
$$

By contrast, **prefill** processes $S_{\text{prompt}}$ tokens simultaneously via matrix-matrix multiplication (GEMM), raising arithmetic intensity to $I_{\text{prefill}} \approx \frac{16 S_{\text{prompt}}}{b_{\text{eff}}} \gg I_{\text{ridge}}$, placing prompt ingestion squarely in the **compute-bound** regime.

### Sparse Mixture-of-Experts (MoE) Routing

A Sparse MoE Transformer replaces dense FFN layers with $E$ parallel expert networks $\{f_1, \dots, f_E\}$ governed by a learned linear router $\mathbf{W}_g \in \mathbb{R}^{E \times d}$ that activates only the Top-$k$ experts ($k \ll E$, e.g., $k=2$ of $8$ or $k=8$ of $64$) per token $\mathbf{x} \in \mathbb{R}^d$:

$$
\mathbf{p}(\mathbf{x}) = \operatorname{softmax}(\mathbf{W}_g \mathbf{x}), \qquad \mathbf{y} = \sum_{i \in \operatorname{TopK}(\mathbf{p}(\mathbf{x}), k)} \tilde{p}_i(\mathbf{x})\, f_i(\mathbf{x})
$$

where $\tilde{p}_i$ are renormalized gating weights over the selected set. To prevent **routing collapse** (where the router sends every token to a single expert), training adds a differentiable auxiliary load-balancing loss (Switch Transformer / Mixtral) over batch $\mathcal{B}$:

$$
\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^{E} f_i \cdot P_i, \qquad f_i = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{\mathbf{x} \in \mathcal{B}} \mathbb{I}(i \in \operatorname{TopK}(\mathbf{x})), \qquad P_i = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{\mathbf{x} \in \mathcal{B}} p_i(\mathbf{x})
$$

Minimizing $\sum_i f_i P_i$ drives uniform expert utilization ($f_i = P_i = 1/E$). For local inference, MoE decouples VRAM capacity ($\propto N_{\text{total}}$) from bandwidth-bound decode speed ($\propto N_{\text{active}}$): a quantized $8\times 7\text{B}$ MoE ($47\text{B}$ total, $13\text{B}$ active) streams $3.6\times$ fewer bytes per token than a dense $47\text{B}$ model once resident in RAM/VRAM.

### Asymptotic Complexity and Speculative Decoding

- **Dense Autoregressive Decode:** $\mathcal{O}(N)$ bytes/token memory traffic and $\mathcal{O}(L S d)$ KV scan per token.
- **MoE Autoregressive Decode:** $\mathcal{O}(N_{\text{active}})$ bytes/token traffic with $\mathcal{O}(N_{\text{total}})$ resident footprint.
- **Lossless Speculative Decoding:** A tiny draft model proposes $\gamma$ tokens verified in one parallel target forward pass (raising target arithmetic intensity from $B=1$ to $B=\gamma+1$ at almost zero extra latency!). With mean accepted tokens $\mathbb{E}[\tau] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$ (acceptance rate $\alpha$) and draft-to-target latency ratio $c = t_{\text{draft}} / t_{\text{target}}$, exact wall-clock speedup is:

$$
\text{Speedup}_{\text{spec}} = \frac{\mathbb{E}[\tau]}{1 + \gamma \cdot c}
$$

---

## 3. Systems Architecture & Production Implementation

High-performance local inference engines (`llama.cpp`, `MLX`, `vLLM`, `ExLlamaV2`) implement four critical low-level systems optimizations:

1. **Zero-Copy Memory Mapping (`mmap`) and Fused Dequant-GEMV Kernels:** GGUF files store aligned tensor payloads with full metadata headers, allowing the OS to `mmap` multi-gigabyte models directly into virtual memory. Custom CUDA/Metal/AVX-512 kernels load packed 4-bit integers into GPU registers, unpack scales on the fly inside registers, and multiply-accumulate in FP16/BF16 without ever writing dequantized FP16 weights back to HBM.
2. **Unified Memory vs PCIe Offloading:** Discrete GPUs offer ultra-high HBM/GDDR6X bandwidth ($\sim 1.0\,\text{TB/s}$ on RTX 4090) but limited VRAM ($24\,\text{GB}$); spilling layers over PCIe 4.0 x16 ($\sim 25\,\text{GB/s}$) creates a $40\times$ bandwidth cliff. Unified-memory SoCs (Apple M-series Ultra/Max, AMD Strix Halo) expose $64\text{–}512\,\text{GB}$ directly to the GPU at $400\text{–}800\,\text{GB/s}$, enabling local 70B–405B quantized models without PCIe bottlenecks.
3. **PagedAttention and Prefix KV Caching:** Continuous batching engines (`vLLM`, `SGLang`) virtualize KV memory into fixed-size physical blocks, eliminating internal fragmentation and sharing system-prompt KV pages across concurrent local agent workflows.
4. **Constrained Grammar / Structured JSON Decoding:** Local runtimes compile Context-Free Grammars (GBNF) or JSON schemas into deterministic finite-state logit masks applied before sampling, guaranteeing $100\%$ syntactically valid tool calls even from compact 7B–14B models.

The Python/NumPy implementation below builds a group-wise 4-bit block quantizer (measuring effective bpw and quantization SQNR) alongside a hardware Roofline, VRAM, and KV-cache decode throughput simulator.

```python
import math
import numpy as np


def groupwise_quantize_4bit(
    weight: np.ndarray, group_size: int = 32, scale_bits: int = 16, zero_bits: int = 16
) -> dict:
    """Asymmetric group-wise 4-bit weight quantization with SQNR & effective bpw metrics."""
    # weight: [out_dim, in_dim]
    orig_shape = weight.shape
    flat = weight.astype(np.float32).reshape(-1)
    pad = (-flat.size) % group_size
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant")
    groups = flat.reshape(-1, group_size)  # [num_groups, g]

    w_min = groups.min(axis=1, keepdims=True)  # [num_groups, 1]
    w_max = groups.max(axis=1, keepdims=True)  # [num_groups, 1]
    scales = np.maximum((w_max - w_min) / 15.0, 1e-8)  # 2^4 - 1 = 15
    zeros = np.round(-w_min / scales).clip(0, 15)  # [num_groups, 1]

    q_int = np.clip(np.round(groups / scales) + zeros, 0, 15).astype(np.uint8)  # [G, g]
    # Simulate FP16 storage of per-group scales
    scales_fp16 = scales.astype(np.float16).astype(np.float32)
    dequant = (q_int.astype(np.float32) - zeros) * scales_fp16
    reconstructed = dequant.reshape(-1)[: weight.size].reshape(orig_shape)

    signal_power = float(np.mean(weight.astype(np.float32) ** 2))
    noise_power = float(np.mean((weight.astype(np.float32) - reconstructed) ** 2))
    sqnr_db = 10.0 * math.log10(signal_power / max(noise_power, 1e-12))
    effective_bpw = 4.0 + (scale_bits + zero_bits) / group_size

    return {
        "q_int": q_int,
        "scales": scales_fp16,
        "zeros": zeros.astype(np.uint8),
        "reconstructed": reconstructed,
        "sqnr_db": sqnr_db,
        "effective_bpw": effective_bpw,
    }


def estimate_local_llm_roofline(
    total_params_b: float,
    active_params_b: float,
    effective_bpw: float,
    num_layers: int,
    n_kv_heads: int,
    head_dim: int,
    context_len: int,
    kv_bytes_per_elem: float,
    mem_bandwidth_gbs: float,
    peak_tflops: float,
    vram_gb: float,
    efficiency: float = 0.78,
) -> dict:
    """Computes VRAM footprint, KV cache size, arithmetic intensity, and decode tok/s."""
    # Memory footprint in GB (decimal 1e9 bytes to match hardware BW specs)
    weights_gb = (total_params_b * 1e9) * (effective_bpw / 8.0) / 1e9
    active_weights_gb = (active_params_b * 1e9) * (effective_bpw / 8.0) / 1e9
    kv_cache_gb = (2.0 * num_layers * n_kv_heads * head_dim * context_len * kv_bytes_per_elem) / 1e9
    activation_overhead_gb = 0.8  # scratchpad & CUDA/Metal runtime buffers
    total_vram_gb = weights_gb + kv_cache_gb + activation_overhead_gb

    bytes_per_token_gb = active_weights_gb + kv_cache_gb
    flops_per_token_tflops = (2.0 * active_params_b * 1e9) / 1e12
    arith_intensity = (flops_per_token_tflops * 1e12) / (bytes_per_token_gb * 1e9)
    ridge_point = (peak_tflops * 1e12) / (mem_bandwidth_gbs * 1e9)

    bw_ceiling_tps = (mem_bandwidth_gbs / bytes_per_token_gb) * efficiency
    compute_ceiling_tps = (peak_tflops / flops_per_token_tflops) * efficiency
    achievable_tps = min(bw_ceiling_tps, compute_ceiling_tps)

    return {
        "fits_in_vram": total_vram_gb <= vram_gb,
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_cache_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
        "decode_arithmetic_intensity": round(arith_intensity, 2),
        "hardware_ridge_point": round(ridge_point, 1),
        "regime": "memory-bandwidth-bound" if arith_intensity < ridge_point else "compute-bound",
        "est_decode_tok_s": round(achievable_tps, 1),
    }
```

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Quantization formats and model topologies trade off perplexity fidelity, VRAM budget, and sustained decode speed across consumer hardware (NVIDIA RTX 4090 $24\,\text{GB}$ at $1008\,\text{GB/s}$, Apple M3/M4 Max $128\,\text{GB}$ at $400\text{–}546\,\text{GB/s}$).

| Precision / Topology | Effective BPW | 70B Model Weight Size | Perplexity Delta (vs FP16) | Relative Single-User Speed | Hardware Compatibility | Best Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FP16 / BF16 Dense** | $16.0\,\text{bpw}$ | $140.0\,\text{GB}$ | $0.00$ (reference) | $1.0\times$ | Multi-GPU / large unified RAM | Reference eval & fine-tuning |
| **INT8 / FP8 (W8A8)** | $8.0\text{–}8.5\,\text{bpw}$ | $70.0\text{–}74.4\,\text{GB}$ | $< +0.02$ (virtually lossless) | $\sim 1.8\times$ | H100/Ada Tensor Cores / CPU | High-stakes enterprise serving |
| **4-bit Group (`Q4_K_M` / AWQ)** | $4.5\text{–}4.9\,\text{bpw}$ | $39.4\text{–}42.9\,\text{GB}$ | $+0.05\text{–}0.15$ (negligible) | $\sim 3.0\text{–}3.3\times$ | Universal (CUDA, Metal, CPU) | Default Pareto optimum for local AI |
| **Extreme 2-bit / 1.58-bit (`IQ2` / BitNet)** | $1.6\text{–}2.5\,\text{bpw}$ | $14.0\text{–}21.9\,\text{GB}$ | $+0.5\text{–}2.5$ (PTQ); low if QAT | $\sim 4.5\text{–}6.0\times$ | Custom lookup / ternary kernels | Ultra-constrained mobile & edge RAM |
| **Sparse MoE + 4-bit (`Q4_K_M`)** | $4.8\,\text{bpw}$ | High total, low active | Matches dense $2\times\text{–}3\times$ active | $\sim 2.5\text{–}5.0\times$ vs same-quality dense | High-RAM unified / multi-GPU | Fast local coding & reasoning agents |

> **Failure Mode:** **Activation Outlier Amplification in Naive Quantization.** Dettmers et al. discovered that Transformers above $\sim 6.7\text{B}$ parameters develop emergent systematic outlier features ($> 100\times$ typical magnitude) concentrated in $< 0.1\%$ of hidden dimensions across every layer. Naive Round-to-Nearest (RTN) per-tensor quantization stretches the dynamic range to accommodate those outliers, collapsing $99.9\%$ of normal weights into a handful of integer levels and causing catastrophic perplexity spikes. Group-wise scaling ($g \le 128$), AWQ channel smoothing, or Hadamard rotation transforms (QuaRot) are essential.

> **Failure Mode:** **Long-Context KV-Cache OOM Cliff and Bandwidth Starvation.** Users frequently size local hardware solely from static weight files, overlooking that a $128\text{k}$-token context in FP16 can exceed $20\text{–}40\,\text{GB}$ of KV cache on a 70B model. Worse, even if it fits, scanning a $20\,\text{GB}$ KV cache on every generated token adds $20\,\text{GB}$ of memory reads per step, halving decode speed unless KV cache quantization (Q8\_0/Q4\_0) or Multi-Head Latent Attention (MLA) compression is enabled.

> **Failure Mode:** **Open-Weights Licensing Confusion and Alignment Stripping.** "Open-weight" releases (custom community licenses restricting commercial revenue or derivative use) are distinct from true OSI open-source licenses (Apache 2.0, MIT). Moreover, once raw weights are publicly distributed, safety refusal fine-tuning can be reversed cheaply via LoRA or representation ablation ("abliteration"), shifting safety enforcement from weight secrecy to application-layer sandboxing and legal accountability.

### Open Research Frontiers

1. **Native 1.58-Bit Quantization-Aware Pretraining (BitNet b1.58):** Training weights natively in $\{-1, 0, +1\}$ replaces floating-point multiplications with integer additions, slashing energy consumption and memory traffic by an order of magnitude without post-training degradation.
2. **Heterogeneous CPU-GPU-NPU MoE Offloading:** Dynamically caching "hot" MoE experts in high-bandwidth GPU VRAM while streaming rarely routed "cold" experts from DDR5/LPDDR5X host RAM via predictive prefetching.
3. **Zero-Overhead On-Device Speculative Decoding (Medusa / EAGLE):** Attaching lightweight multi-head draft predictors directly to the target model's penultimate hidden states to double local decode speeds without loading a separate draft model.

---

## 5. Graduate Seminar Self-Check

:::exercise Local VRAM Budget and Roofline Throughput for a 70B Model
Consider a 70B-parameter GQA Transformer ($N = 70 \times 10^9$, $L = 80$ layers, $n_{\text{kv}} = 8$ KV heads, $d_h = 128$) quantized to `Q4_K_M` at $b_{\text{eff}} = 4.85\,\text{bpw}$, running single-user ($B = 1$) generation at context length $S = 16{,}384$ tokens with FP16 KV cache ($b_{\text{kv}} = 2\,\text{bytes}$).
1. Compute the weight footprint $M_{\text{weights}}$ and KV-cache footprint $M_{\text{KV}}$ in GB ($10^9$ bytes).
2. Does this configuration fit inside a single $24\,\text{GB}$ consumer GPU? Does it fit inside a $64\,\text{GB}$ Apple M3 Max unified-memory workstation ($\text{BW}_{\text{mem}} = 400\,\text{GB/s}$)?
3. Calculate the theoretical maximum decode speed ($\text{tok/s}_{\max}$) and realistic speed at $80\%$ bandwidth efficiency on the $400\,\text{GB/s}$ workstation.
:::solution
1. Static quantized weight memory:

$$
M_{\text{weights}} = 70 \times 10^9 \times \frac{4.85}{8} = 42.44 \times 10^9\,\text{bytes} = 42.44\,\text{GB}
$$

Dynamic KV-cache memory for $S = 16{,}384$ tokens in FP16 ($2\,\text{bytes}$):

$$
M_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 16{,}384 \times 2 = 5.369 \times 10^9\,\text{bytes} \approx 5.37\,\text{GB}
$$

Total resident memory (plus $\sim 1\,\text{GB}$ activation scratchpad) is $\approx 48.8\,\text{GB}$.

2. It cannot fit on a single $24\,\text{GB}$ GPU (it would require two $24\text{–}32\,\text{GB}$ GPUs or heavy CPU offloading over PCIe, crippling throughput). It fits cleanly inside a $64\,\text{GB}$ unified-memory workstation (with standard macOS GPU wired-memory allocation $\sim 48\text{–}54\,\text{GB}$).

3. Every generated token must stream all active weights plus the entire $16\text{k}$ KV cache: $M_{\text{step}} = 42.44 + 5.37 = 47.81\,\text{GB/token}$.

$$
\text{tok/s}_{\max} = \frac{400\,\text{GB/s}}{47.81\,\text{GB/token}} \approx 8.37\,\text{tok/s}, \qquad \text{tok/s}_{\text{real}} \approx 0.80 \times 8.37 \approx 6.7\,\text{tok/s}
$$

Quantizing the KV cache from FP16 to Q8\_0 halves $M_{\text{KV}}$ to $2.68\,\text{GB}$, freeing $2.7\,\text{GB}$ of RAM and nudging throughput up to $\sim 7.1\,\text{tok/s}$.
:::

:::exercise Effective Bits-Per-Weight and Quantization SQNR Trade-Off
A 4-bit asymmetric quantizer partitions weights into groups of size $g$. Each group stores one FP16 scale factor ($16\,\text{bits}$) and one 4-bit zero-point ($4\,\text{bits}$).
1. Compute the effective bits-per-weight $b_{\text{eff}}$ for $g = 32$ and $g = 128$.
2. Suppose we upgrade to two-level super-block quantization (blocks of $256$ weights containing $8$ sub-blocks of $g = 32$) where each sub-block stores a $6$-bit quantized scale and $6$-bit minimum, anchored by two FP16 super-block scalars. Compute the exact $b_{\text{eff}}$ and memory savings over flat $g = 32$ quantization on a 70B model.
:::solution
1. Using $b_{\text{eff}} = b_w + \frac{b_{\text{meta}}}{g}$ with $b_{\text{meta}} = 16 + 4 = 20\,\text{bits}$:
- For $g = 32$: $b_{\text{eff}} = 4 + \frac{20}{32} = 4 + 0.625 = 4.625\,\text{bpw}$.
- For $g = 128$: $b_{\text{eff}} = 4 + \frac{20}{128} = 4 + 0.15625 = 4.156\,\text{bpw}$.

2. For the two-level super-block ($G = 256$ weights), total metadata bits per super-block are $8 \times (6 + 6) + 2 \times 16 = 96 + 32 = 128\,\text{bits}$:

$$
b_{\text{eff}}^{\text{super}} = 4 + \frac{128}{256} = 4.500\,\text{bpw}
$$

On a 70B model, reducing $b_{\text{eff}}$ from $4.625$ to $4.500\,\text{bpw}$ saves $0.125\,\text{bits/param} \times 70 \times 10^9 / 8 \approx 1.09\,\text{GB}$ of VRAM while preserving fine-grained $g = 32$ quantization accuracy.
:::

:::exercise Roofline Crossover Batch Size for Local Serving
An RTX 4090 delivers $F_{\text{peak}} = 330\,\text{TFLOP/s}$ in FP16 tensor compute and $\text{BW}_{\text{mem}} = 1{,}008\,\text{GB/s}$ of memory bandwidth. Suppose we serve an 8B dense LLM quantized to $b_{\text{eff}} = 4.5\,\text{bpw}$ (weights stored in 4-bit, matmul accumulated in FP16) at short context length (ignoring KV cache).
1. Compute the hardware Roofline ridge point $I_{\text{ridge}}$ in FLOPs/byte.
2. What minimum concurrent batch size $B^*$ is required during autoregressive decoding to transition from memory-bandwidth-bound to compute-bound operation?
:::solution
1. The hardware ridge point is the ratio of peak compute to sustaining memory bandwidth:

$$
I_{\text{ridge}} = \frac{330 \times 10^{12}\,\text{FLOP/s}}{1{,}008 \times 10^9\,\text{bytes/s}} \approx 327.4\,\text{FLOPs/byte}
$$

2. For batch size $B$ during decode, each active weight is read once ($4.5 / 8 = 0.5625\,\text{bytes}$) and reused across $B$ vectors for $2B$ FLOPs:

$$
I_{\text{decode}}(B) = \frac{2 B}{0.5625} \approx 3.556 B \;\ge\; 327.4 \implies B^* = \left\lceil \frac{327.4}{3.556} \right\rceil = 93 \text{ concurrent sequences}
$$

At $B = 1$, the GPU's tensor cores are utilized at barely $1 / 93 \approx 1.1\%$ of peak FLOPs! This proves why batching or speculative decoding ($\gamma$ parallel verification tokens) dramatically multiplies total system throughput for almost zero extra wall-clock latency per step.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017).** *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* International Conference on Learning Representations (ICLR). Introduces conditionally activated sparse MoE layers with noisy top-k gating and load-balancing losses, decoupling total stored parameter capacity from per-token compute and memory traffic.
2. **Fedus, W., Zoph, B., & Shazeer, N. (2022).** *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* Journal of Machine Learning Research (JMLR), 23(120), pp. 1–39. Simplifies sparse routing to top-1 expert selection with capacity factors and auxiliary balancing losses, proving trillion-parameter sparse models can train stably at a fraction of dense compute.
3. **Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022).** *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* Advances in Neural Information Processing Systems (NeurIPS), 35, pp. 30318–30332. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339). Uncovers emergent high-magnitude activation outliers in large Transformers and introduces mixed-precision decomposition to enable lossless 8-bit inference on consumer hardware.
4. **Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023).** *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 4895–4901. Interpolates between Multi-Head and Multi-Query Attention by sharing key-value heads across query groups, shrinking local KV-cache memory footprints by 4x–8x with near-MHA quality.

### Modern Systems, Scaling & Safety Research

5. **Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Rozière, B., Goyal, N., Hambro, E., Azhar, F., Rodriguez, A., Joulin, A., Grave, E., & Lample, G. (2023).** *LLaMA: Open and Efficient Foundation Language Models.* Meta AI Technical Report. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971). Catalyzes the open-weights local AI ecosystem by proving that smaller, over-trained models built on public data can match much larger proprietary models and run on single workstations.
6. **Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., ... & Scialom, T. (2023).** *Llama 2: Open Foundation and Fine-Tuned Chat Models.* Meta AI Technical Report. [arXiv:2307.09288](https://arxiv.org/abs/2307.09288). Adopts Grouped-Query Attention at 70B scale and releases commercially usable open chat weights, establishing practical blueprints for enterprise self-hosting and local alignment.
7. **Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023).** *GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers.* International Conference on Learning Representations (ICLR). [arXiv:2210.17323](https://arxiv.org/abs/2210.17323). Provides fast second-order Hessian-guided post-training quantization to 3–4 bits, making 70B-class models deployable on single workstations with finite VRAM.
8. **Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024).** *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* Proceedings of Machine Learning and Systems (MLSys), 6. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978). Preserves salient weight channels identified via activation magnitudes through per-channel scaling, delivering fast fused INT4 kernels and superior generalization for on-device deployment.
9. **Leviathan, Y., Kalman, M., & Matias, Y. (2023).** *Fast Inference from Transformers via Speculative Decoding.* Proceedings of the 40th International Conference on Machine Learning (ICML), PMLR 202, pp. 19274–19286. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192). Breaks the single-user memory-bandwidth ceiling by pairing a compact draft model with exact parallel verification, multiplying local decode speed without altering output probabilities.
10. **Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., ... & El Sayed, W. (2024).** *Mixtral of Experts.* Mistral AI Technical Report. [arXiv:2401.04088](https://arxiv.org/abs/2401.04088). Releases an open-weight 8x7B Sparse MoE model activating only 12.9B parameters per token, demonstrating how sparse routing delivers 70B-class capability at 13B-class local memory bandwidth.

### Textbooks, Benchmarks & Engineering References

11. **Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., Casas, D. d. L., ... & Sayed, W. E. (2023).** *Mistral 7B.* Mistral AI Technical Report. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825). Combines Grouped-Query Attention and Sliding Window Attention in a compact Apache-2.0 7B model that outperforms much larger checkpoints, setting a benchmark for edge and laptop deployments.
12. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs.* Advances in Neural Information Processing Systems (NeurIPS), 36. Introduces 4-bit NormalFloat quantization, double quantization, and paged optimizers so practitioners can fine-tune 65B open-weight models on a single 48 GB workstation GPU.
13. **Williams, S., Waterman, A., & Patterson, D. (2009).** *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* Communications of the ACM, 52(4), 65–76. Supplies the foundational bandwidth-versus-compute Roofline framework required to predict exact tokens-per-second bounds on consumer GPUs and unified-memory laptops.

