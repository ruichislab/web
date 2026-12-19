# Training Data Engineering: Scaling Laws, Large-Scale Deduplication, and Synthetic Data Dynamics

At frontier scale, the capabilities, factual reliability, and safety boundaries of a foundation model are governed as strongly by the statistical geometry of its training corpus as by its neural architecture. Modern data engineering treats corpus construction as a formal optimization problem spanning compute-optimal scaling laws, sub-quadratic near-deduplication via Locality-Sensitive Hashing, classifier-driven educational filtering, and the stochastic stability of recursive synthetic data generation. This monograph develops the mathematical foundations, distributed petabyte-scale data pipelines, empirical trade-offs, and statistical failure modes of large-scale training data curation.

> **Key Insight:** Under compute-optimal scaling laws, parameter count and unique token count must grow proportionally ($N \propto C^{0.5}, D \propto C^{0.5}$); once high-quality public human text saturates, gains depend on maximizing information density per token through rigorous deduplication, mixture optimization, and verifier-grounded synthetic data that avoids recursive model collapse.

---

## 1. Historical Context & Formal Problem Statement

The role of training data in artificial intelligence shifted from static curated benchmarks to industrial-scale web harvesting and mathematical data selection across four stages:

- **Curated Academic Corpora (1990–2018):** Supervised machine learning relied on hand-labeled datasets such as Penn Treebank, ImageNet (14M labeled images), and Wikipedia. Dataset creation was manual, small-scale, and tightly bound to specific evaluation metrics.
- **Unfiltered Web-Scale Crawling (2019–2021):** Models like GPT-2, T5 (C4), and GPT-3 scaled pretraining to hundreds of billions of tokens extracted from Common Crawl snapshots using heuristic filters (language ID, line-length thresholds, blocklists). However, raw web crawls contain massive boilerplate duplication, SEO spam, and toxic content that waste FLOPs and degrade generalization.
- **Compute-Optimal Scaling and Deduplication Science (2022–2023):** Hoffmann et al. (Chinchilla) overturned earlier parameter-heavy scaling prescriptions (Kaplan et al., 2020), proving that most contemporary LLMs were severely undertrained relative to their size. Simultaneously, Lee et al. (2022) showed that removing exact substrings and near-duplicates via MinHash LSH and suffix arrays lowered validation perplexity while cutting verbatim memorization by an order of magnitude.
- **Model-Filtered Curricula and Verifier-Grounded Synthetic Data (2024–Present):** With public high-quality web text approaching an estimated ceiling of $10^{13}\text{–}10^{14}$ unique tokens, pipelines such as FineWeb-Edu, DCLM, and Phi demonstrated that classifier-based quality scoring, optimal domain reweighting (DoReMi), and formally verified synthetic data (math proofs, executable unit-tested code) yield dramatic data-efficiency multipliers while preventing the statistical collapse observed under naive recursive synthetic training.

Formally, given a raw multi-source document pool $\mathcal{D}_{\text{raw}} = \bigcup_{k=1}^K \mathcal{D}_k$, a fixed pretraining compute budget $C$ (in FLOPs), and a target validation distribution $P_{\text{eval}}$, training data engineering seeks a curated dataset $\mathcal{D}^* = \mathcal{F}(\mathcal{D}_{\text{raw}})$ of $D$ tokens and domain mixing weights $\boldsymbol{\alpha} \in \Delta^{K-1}$ minimizing expected downstream cross-entropy loss:

$$
\min_{N,\, \mathcal{F},\, \boldsymbol{\alpha}} \;\; \mathbb{E}_{x \sim P_{\text{eval}}} \left[ -\log p_{\theta^*(N, \mathcal{F}, \boldsymbol{\alpha})}(x) \right] \qquad \text{s.t.} \quad 6 N D(\mathcal{F}) \le C
$$

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $N, D, C$ | $\mathbb{R}_+$ | Non-embedding parameter count $N$, training tokens $D$, compute budget $C \approx 6ND$ FLOPs |
| $L(N, D)$ | $\mathbb{R}_+$ | Pretraining validation cross-entropy loss (nats per token) |
| $E, A, B, \alpha, \beta$ | $\mathbb{R}_+$ | Irreducible text entropy $E$ and empirical Chinchilla power-law constants |
| $S_k(d)$ | $\mathcal{P}(\Sigma^k)$ | Set of contiguous $k$-gram character or token shingles extracted from document $d$ |
| $J(A, B)$ | $[0, 1]$ | Exact Jaccard similarity $\lvert A \cap B \rvert / \lvert A \cup B \rvert$ between shingle sets |
| $b, r$ | $\mathbb{Z}_+$ | Number of LSH bands ($b$) and hash rows per band ($r$), signature length $m = b r$ |
| $\boldsymbol{\alpha} \in \Delta^{K-1}$ | $\mathbb{R}_{\ge 0}^K$ | Simplex vector of domain sampling probabilities ($\sum_{k=1}^K \alpha_k = 1$) |
| $\hat{\mu}_n, \hat{\sigma}_n^2$ | $\mathbb{R}, \mathbb{R}_{\ge 0}$ | Sample mean and variance at synthetic generation $n$ with sample size $M$ per generation |

### Compute-Optimal Scaling Laws (Chinchilla Derivation)

Hoffmann et al. (2022) modeled the irreducible entropy plus finite-capacity and finite-data approximation errors of autoregressive Transformers via the parametric scaling law:

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

For dense Transformer pretraining (counting forward pass $2ND$ and backward pass $4ND$), total compute obeys $C \approx 6 N D$.

> **Theorem:** **Compute-Optimal Chinchilla Frontier.** Minimizing $L(N, D)$ subject to the compute constraint $C = 6 N D$ yields unique compute-optimal model size $N_{\text{opt}}(C)$ and dataset size $D_{\text{opt}}(C)$ scaling as power laws of compute $C$:

$$
N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^b
$$

where the exponents and prefactor are determined analytically by Lagrange multipliers:

$$
a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
$$

**Derivation:** Substituting $D = \frac{C}{6N}$ into $L(N, D)$ gives $f(N) = E + A N^{-\alpha} + B (C/6)^{-\beta} N^{\beta}$. Setting $\frac{df}{dN} = 0$:

$$
-\alpha A N^{-\alpha - 1} + \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta - 1} = 0 \implies N^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^{\beta}
$$

Taking the $(\alpha + \beta)$-th root immediately yields $N_{\text{opt}}(C) = G (C/6)^{\beta / (\alpha + \beta)}$ and $D_{\text{opt}}(C) = (C/6) / N_{\text{opt}}(C)$. Empirically, Hoffmann et al. measured $\alpha \approx 0.34, \beta \approx 0.28$ (refined fits give $\alpha \approx \beta \approx 0.50$), yielding $a \approx b \approx 0.50$ and the classic Chinchilla ratio of roughly $20$ tokens per parameter for pure pretraining optimality. In practice, inference-heavy production models deliberately *overtrain* far past Chinchilla ($100\text{–}1000+$ tokens/parameter) to shrink serving cost at inference time.

When unique high-quality tokens $U_D$ are exhausted and repeated across $R_D = D / U_D - 1$ epochs, Muennighoff et al. (2023) showed that effective unique tokens decay exponentially with repetition:

$$
D' = U_D + U_D R_D^* \left(1 - \exp\!\left(-\frac{R_D}{R_D^*}\right)\right)
$$

with empirical half-life constant $R_D^* \approx 15$, meaning repeating high-quality data up to $\sim 4$ epochs causes negligible degradation compared to fresh tokens, whereas excessive repetition yields rapidly vanishing returns.

### MinHash Locality-Sensitive Hashing (LSH) for Near-Deduplication

Exact hash deduplication misses web pages differing by a single timestamp or navigation banner. Near-deduplication represents each document $d$ as its set of $k$-shingles $S_k(d)$ (typically $k = 5$ words or $k = 13$ characters) and targets pairs exceeding a Jaccard similarity threshold $s^* \in [0.7, 0.85]$:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}
$$

> **Proposition:** **MinHash Unbiasedness.** For any random permutation $\pi$ drawn uniformly from the symmetric group over the shingle universe, define the MinHash signature $h_\pi(A) = \min_{x \in A} \pi(x)$. Then $\Pr_{\pi}[h_\pi(A) = h_\pi(B)] = J(A, B)$ exactly.

Computing $m = b \cdot r$ independent MinHash functions produces a compact integer signature $\mathbf{s}(d) \in \mathbb{Z}^{b \cdot r}$. Partitioning the signature into $b$ bands of $r$ rows each and hashing each band into a bucket flags two documents as a candidate duplicate pair if they collide in **at least one** of the $b$ bands. For a pair with true Jaccard similarity $s = J(A, B)$, the probability of matching all $r$ rows in a specific band is $s^r$, so the candidate collision probability obeys the sharp S-curve:

$$
P_{\text{cand}}(s) = 1 - \left(1 - s^r\right)^b, \qquad s^* \approx \left(\frac{1}{b}\right)^{1/r}
$$

Choosing $(b, r)$ tunes the steepness and inflection point $s^*$ of the S-curve, converting an intractable $\mathcal{O}(\lvert \mathcal{D} \rvert^2)$ all-pairs comparison into a linear-time streaming index.

### Recursive Synthetic Data and Model Collapse

As AI-generated text proliferates across the public web, training Generation $n$ on data sampled from Generation $n-1$ induces **Model Collapse** (Shumailov et al., 2024): low-probability tails vanish first, followed by convergence to a degenerate delta distribution.

> **Theorem:** **Variance Decay in Recursive Gaussian Resampling.** Consider a 1D Gaussian data distribution $\mathcal{N}(\mu_0, \sigma_0^2)$. At each generation $n = 1, 2, \dots$, draw $M$ i.i.d. samples $X_1^{(n)}, \dots, X_M^{(n)} \sim \mathcal{N}(\hat{\mu}_{n-1}, \hat{\sigma}_{n-1}^2)$ and fit the next generation via Maximum Likelihood Estimation (MLE):

$$
\hat{\mu}_n = \frac{1}{M} \sum_{i=1}^{M} X_i^{(n)}, \qquad \hat{\sigma}_n^2 = \frac{1}{M} \sum_{i=1}^{M} \left(X_i^{(n)} - \hat{\mu}_n\right)^2
$$

By Cochran's theorem, conditioned on $\hat{\sigma}_{n-1}^2$, $\frac{M \hat{\sigma}_n^2}{\hat{\sigma}_{n-1}^2} \sim \chi^2_{M-1}$, whose expectation is $M - 1$. Applying the law of iterated expectations inductively over $n$ generations proves exact exponential variance collapse:

$$
\mathbb{E}\!\left[\hat{\sigma}_n^2\right] = \left(\frac{M - 1}{M}\right)^n \sigma_0^2 \xrightarrow[n \to \infty]{} 0
$$

Additionally, since $\operatorname{Var}(\hat{\mu}_n \mid \hat{\mu}_{n-1}, \hat{\sigma}_{n-1}^2) = \hat{\sigma}_{n-1}^2 / M$, the total variance of the drifting mean across $n$ generations is:

$$
\operatorname{Var}(\hat{\mu}_n) = \sum_{k=0}^{n-1} \frac{\mathbb{E}[\hat{\sigma}_k^2]}{M} = \frac{\sigma_0^2}{M} \sum_{k=0}^{n-1} \left(\frac{M - 1}{M}\right)^k = \sigma_0^2 \left[1 - \left(\frac{M - 1}{M}\right)^n\right] \xrightarrow[n \to \infty]{} \sigma_0^2
$$

Even with unbiased Bessel correction $\frac{1}{M-1}$, $\hat{\sigma}_n^2$ forms a nonnegative martingale that converges almost surely to $0$ (by Doob's martingale convergence theorem) whenever fresh real data is discarded! Crucially, Gerstgrasser et al. (2024) proved that **accumulating** synthetic data alongside original real data (rather than replacing real data) bounds test error and prevents collapse.

### Asymptotic Complexity Analysis

- **Exact Pairwise Jaccard Comparison:** $\mathcal{O}(\lvert \mathcal{D} \rvert^2 \cdot \bar{L})$ — completely infeasible for $\lvert \mathcal{D} \rvert = 10^9$ web pages ($10^{18}$ comparisons).
- **MinHash LSH Near-Deduplication:** $\mathcal{O}(\lvert \mathcal{D} \rvert \cdot (\bar{L} \cdot b r) + \lvert \mathcal{P}_{\text{cand}} \rvert)$ — linear in corpus size using parallel MapReduce / Spark / Datatrove bucket shuffling.
- **Suffix-Array Substring Deduplication:** $\mathcal{O}(N_{\text{bytes}} \log N_{\text{bytes}})$ construction, finding every exact repeated $50$-token substring across terabytes of text in linear scan time.

---

## 3. Systems Architecture & Production Implementation

Petabyte-scale pretraining pipelines (exemplified by HuggingFace FineWeb, RefinedWeb, and DCLM) execute as deterministic multi-stage Directed Acyclic Graphs (DAGs) over object storage:

1. **Text Extraction & URL Filtering:** Extract clean text from raw WARC snapshots via trafilatura/Resiliparse, discarding adult/malware domains and non-target scripts via fastText language classifiers.
2. **Multi-Granularity Deduplication:** Combine exact URL/SHA-256 deduplication, document-level MinHash LSH (typically $b = 14\text{–}20, r = 8$ over $5$-grams), and cross-document exact substring suffix-array deduplication to eliminate repeated templates, licenses, and boilerplate.
3. **Model-Based Quality & Educational Scoring:** Distill a high-capacity LLM annotator (scoring documents $0\text{–}5$ on reasoning clarity and pedagogical value) into an ultra-fast encoder or fastText classifier ($\sim 10^5$ docs/s per CPU core) to filter the top $10\text{–}20\%$ of web text.
4. **PII Scrubbing & Benchmark Decontamination:** Redact emails, phone numbers, and IP addresses via deterministic regex/NER passes, and filter $13$-gram overlaps against held-out test sets (MMLU, GSM8K, HumanEval) to prevent evaluation leakage.

The Python/NumPy reference implementation below implements both a complete universal-hashing MinHash LSH near-deduplicator and a Monte Carlo verifier of recursive Gaussian Model Collapse versus data accumulation.

```python
import hashlib
import re
from collections import defaultdict
import numpy as np


class MinHashLSHDeduplicator:
    """Streaming MinHash + LSH near-deduplicator using universal linear hashing."""

    def __init__(
        self,
        num_bands: int = 20,
        rows_per_band: int = 5,
        shingle_size: int = 5,
        seed: int = 42,
    ):
        self.b = num_bands
        self.r = rows_per_band
        self.m = num_bands * rows_per_band  # total MinHash permutations
        self.k = shingle_size
        self.prime = (1 << 61) - 1  # Mersenne prime > 2^60

        rng = np.random.default_rng(seed)
        # Universal hash family: h_i(x) = (a_i * x + c_i) mod prime
        self.a = rng.integers(1, self.prime - 1, size=(self.m,), dtype=np.uint64)
        self.c = rng.integers(0, self.prime - 1, size=(self.m,), dtype=np.uint64)
        self.buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(self.b)]

    def _shingles(self, text: str) -> np.ndarray:
        tokens = re.findall(r"\w+", text.lower())
        if len(tokens) < self.k:
            grams = [" ".join(tokens)]
        else:
            grams = [" ".join(tokens[i : i + self.k]) for i in range(len(tokens) - self.k + 1)]
        # Map each unique k-shingle to a 64-bit integer
        hashes = [
            int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
            % self.prime
            for g in set(grams)
        ]
        return np.array(hashes, dtype=np.uint64)  # [num_shingles]

    def signature(self, text: str) -> np.ndarray:
        # Computes MinHash signature of shape [m] in vectorized NumPy
        sh = self._shingles(text)[:, None]  # [S, 1]
        # Note: use object/uint64 safe modular arithmetic via Python ints for exact 61-bit mod
        sig = np.full(self.m, self.prime, dtype=np.uint64)
        for x in sh[:, 0].tolist():
            vals = (self.a.astype(object) * x + self.c.astype(object)) % self.prime
            sig = np.minimum(sig, np.array(vals, dtype=np.uint64))
        return sig  # [b * r]

    def index_and_find_duplicates(self, docs: list[str], verify_threshold: float = 0.75) -> set[tuple[int, int]]:
        sigs = [self.signature(d) for d in docs]
        candidates: set[tuple[int, int]] = set()
        for doc_id, sig in enumerate(sigs):
            bands = sig.reshape(self.b, self.r)  # [b, r]
            for band_idx in range(self.b):
                key = bands[band_idx].tobytes()
                for prev_id in self.buckets[band_idx][key]:
                    candidates.add((min(prev_id, doc_id), max(prev_id, doc_id)))
                self.buckets[band_idx][key].append(doc_id)

        # Verify candidates via exact signature Jaccard estimate
        verified = set()
        for i, j in candidates:
            est_jaccard = float(np.mean(sigs[i] == sigs[j]))
            if est_jaccard >= verify_threshold:
                verified.add((i, j))
        return verified


def simulate_model_collapse(
    generations: int = 60,
    samples_per_gen: int = 100,
    trials: int = 500,
    accumulate: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulates 1D Gaussian MLE variance decay under replacement vs accumulation."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(trials)  # [trials]
    var = np.ones(trials)  # [trials], sigma_0^2 = 1.0
    mean_var_history = np.zeros(generations + 1)
    theory_var_history = np.zeros(generations + 1)
    mean_var_history[0] = 1.0
    theory_var_history[0] = 1.0

    # Store original human sample pool if accumulating
    pool_sum = np.zeros(trials)
    pool_sq_sum = np.zeros(trials)
    pool_count = 0

    if accumulate:
        x0 = rng.normal(0.0, 1.0, size=(trials, samples_per_gen))  # [trials, M]
        pool_sum += x0.sum(axis=1)
        pool_sq_sum += (x0 ** 2).sum(axis=1)
        pool_count += samples_per_gen
        mu = pool_sum / pool_count
        var = np.maximum(pool_sq_sum / pool_count - mu ** 2, 1e-12)

    for g in range(1, generations + 1):
        x = rng.normal(mu[:, None], np.sqrt(var)[:, None], size=(trials, samples_per_gen))
        if accumulate:
            pool_sum += x.sum(axis=1)
            pool_sq_sum += (x ** 2).sum(axis=1)
            pool_count += samples_per_gen
            mu = pool_sum / pool_count
            var = np.maximum(pool_sq_sum / pool_count - mu ** 2, 1e-12)
        else:
            mu = x.mean(axis=1)
            var = x.var(axis=1)  # MLE denominator M

        mean_var_history[g] = var.mean()
        theory_var_history[g] = ((samples_per_gen - 1.0) / samples_per_gen) ** g

    return mean_var_history, theory_var_history
```

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Controlled pretraining ablations (fixing model architecture and FLOPs while varying only the training corpus) demonstrate that data quality routinely delivers $2\times\text{–}5\times$ compute-efficiency multipliers on reasoning benchmarks (MMLU, ARC, GSM8K).

| Corpus Regime | Representative Datasets | Typical Scale (Tokens) | Token Information Density | Verbatim Memorization Risk | Compute Multiplier (vs Raw CC) | Primary Bottleneck |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw Common Crawl** | Unfiltered WARC extracts | $> 100\,\text{T}$ | Very low (spam, HTML, duplicates) | Very high (template repetition) | $1.0\times$ (baseline) | Massive wasted FLOPs on noise |
| **Heuristic + Deduplicated Web** | C4, RefinedWeb, Dolma | $1\text{–}5\,\text{T}$ | Moderate; clean prose | Low-moderate | $\sim 1.5\text{–}2.0\times$ | Lacks reasoning/STEM density |
| **Classifier-Filtered Educational Web** | FineWeb-Edu, DCLM-Baseline | $1.3\text{–}4\,\text{T}$ | High; strong encyclopedic & STEM | Low | $\sim 3.0\text{–}4.0\times$ | Classifier bias can prune niche domains |
| **Curated Textbooks + Verified Synthetic** | Phi-series, DeepSeek-R1 math/code | $0.1\text{–}2\,\text{T}$ (mid/post-train) | Very high; dense step-by-step logic | Very low | $> 5.0\times$ on reasoning | Verifier availability & diversity ceiling |
| **Unfiltered Recursive Synthetic Web** | Self-retrained web scrapings | Unbounded | Collapsing (tail truncation) | Low diversity / mode loops | $< 0.5\times$ (negative return) | Irreversible statistical Model Collapse |

> **Failure Mode:** **Duplicate-Amplified Verbatim Memorization and Privacy Leakage.** Carlini et al. and Lee et al. demonstrated that memorization probability scales super-linearly with duplication count: a passage repeated $100$ times in a training corpus is orders of magnitude more likely to be regurgitated verbatim than a unique passage, exposing copyrighted material, API keys, and personally identifiable information (PII) under extraction attacks.

> **Failure Mode:** **Silent Benchmark Contamination.** Even after document-level deduplication, evaluation questions from MMLU, GSM8K, or coding competitions leak into Common Crawl via blog posts, GitHub repositories, and paraphrased study guides. Unfiltered contamination inflates benchmark scores without improving genuine out-of-distribution generalization; strict $n$-gram decontamination and dynamic private test sets are mandatory.

> **Failure Mode:** **Classifier Quality-Filter Homogenization.** Aggressive filtering using an educational classifier trained on a single LLM's preferences systematically discards valid conversational dialogue, low-resource dialects, creative fiction, and non-English cultural knowledge, producing high benchmark scores alongside brittle real-world breadth.

### Open Research Frontiers

1. **Verifier-Grounded Synthetic Data Generation:** Pairing generative models with formal verifiers (Lean theorem provers, unit-test sandboxes, physics simulators) filters out hallucinated synthetic rollouts, breaking the Model Collapse barrier by injecting external ground-truth signal.
2. **Online Active Data Selection (RHO-1 / JEST):** Moving from static offline corpus filtering to training-time token-level scoring that skips already-mastered or irreducible-noise tokens in each batch, cutting pretraining FLOPs by $30\text{–}50\%$.
3. **Scalable Training Data Attribution (TRAK / Influence Functions):** Quantifying the exact counterfactual impact of individual training documents on model predictions to support copyright auditing, data valuation, and targeted unlearning.

---

## 5. Graduate Seminar Self-Check

:::exercise Chinchilla Compute-Optimal Allocation
Using Hoffmann et al.'s parametric scaling law $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ with $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, and $\beta = 0.28$, consider a pretraining compute budget of $C = 6 \times 10^{23}\,\text{FLOPs}$ (so $C / 6 = 10^{23}$).
1. Compute the scaling exponents $a$ and $b$ and the prefactor $G$.
2. Calculate the compute-optimal parameter count $N_{\text{opt}}$ and token count $D_{\text{opt}}$, along with the optimal token-to-parameter ratio $D_{\text{opt}} / N_{\text{opt}}$.
3. Why do production open-weight models like 8B-parameter Transformers intentionally train on $15\,\text{T}$ tokens ($\sim 1{,}875$ tokens/parameter) despite deviating sharply from $N_{\text{opt}}$?
:::solution
1. Using the Lagrange multiplier derivation:

$$
a = \frac{\beta}{\alpha + \beta} = \frac{0.28}{0.34 + 0.28} = \frac{0.28}{0.62} \approx 0.4516, \qquad b = \frac{\alpha}{\alpha + \beta} = \frac{0.34}{0.62} \approx 0.5484
$$

Computing the prefactor $G$:

$$
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}} = \left(\frac{0.34 \times 406.4}{0.28 \times 410.7}\right)^{\frac{1}{0.62}} = \left(\frac{138.176}{114.996}\right)^{1.6129} \approx (1.2016)^{1.6129} \approx 1.344
$$

2. For $C / 6 = 10^{23}$:

$$
N_{\text{opt}} = 1.344 \times (10^{23})^{0.4516} = 1.344 \times 10^{10.387} \approx 3.28 \times 10^{10} \text{ parameters } (\approx 32.8\text{B})
$$

$$
D_{\text{opt}} = \frac{10^{23}}{3.28 \times 10^{10}} \approx 3.05 \times 10^{12} \text{ tokens } (\approx 3.05\text{T})
$$

The optimal ratio at this scale is $D_{\text{opt}} / N_{\text{opt}} \approx 93$ tokens/parameter (note that with the symmetric fit $\alpha \approx \beta \approx 0.5$, the classic rule of thumb is $\sim 20$ tokens/parameter).

3. Chinchilla minimizes *training* FLOPs alone, ignoring *inference* FLOPs. Once a model is deployed to millions of users, total lifecycle compute is $C_{\text{total}} = 6 N D + 2 N D_{\text{inf}}$. When total served inference tokens $D_{\text{inf}} \gg 3 D$, overtraining a smaller $8\text{B}$ model on $15\,\text{T}$ tokens dramatically lowers serving latency, VRAM cost, and total lifecycle FLOPs for a given accuracy target.
:::

:::exercise MinHash LSH Band and Row Design
A web deduplication pipeline uses $m = 100$ MinHash functions organized into $b = 20$ bands of $r = 5$ rows each.
1. Compute the approximate S-curve inflection threshold $s^* = (1 / b)^{1/r}$.
2. Compute the exact probability $P_{\text{cand}}(s)$ that two documents collide in at least one LSH band when their true Jaccard similarity is (a) $s = 0.80$ (near-duplicate) and (b) $s = 0.25$ (unrelated pair).
3. If we re-partition the same $m = 100$ hashes into $b = 10$ bands of $r = 10$ rows, how do false positives and false negatives change?
:::solution
1. The approximate threshold is:

$$
s^* = \left(\frac{1}{20}\right)^{1/5} = (0.05)^{0.2} \approx 0.549
$$

2. Using $P_{\text{cand}}(s) = 1 - (1 - s^r)^b$:
- For $s = 0.80$: $s^5 = 0.80^5 = 0.32768$, so:

$$
P_{\text{cand}}(0.80) = 1 - (1 - 0.32768)^{20} = 1 - (0.67232)^{20} \approx 1 - 0.00035 = 0.99965 \text{ (99.97\% recall)}
$$

- For $s = 0.25$: $s^5 = 0.25^5 = 0.0009766$, so:

$$
P_{\text{cand}}(0.25) = 1 - (1 - 0.0009766)^{20} \approx 20 \times 0.0009766 \approx 0.0193 \text{ (1.93\% false-candidate rate)}
$$

3. Switching to $b = 10, r = 10$ raises the inflection threshold sharply to $s^* = (0.1)^{0.1} \approx 0.794$. False positives at $s = 0.25$ collapse to $\approx 10 \times 0.25^{10} \approx 9.5 \times 10^{-6}$ (essentially zero), while recall at $s = 0.80$ drops to $1 - (1 - 0.8^{10})^{10} \approx 1 - (0.8926)^{10} \approx 0.679$ (higher false negatives). Thus increasing $r$ trades recall for precision and faster verification.
:::

:::exercise Exact Variance Decay under Model Collapse
In the 1D recursive Gaussian resampling model with sample size $M = 100$ per generation and initial variance $\sigma_0^2 = 1.0$:
1. Compute the exact expected variance $\mathbb{E}[\hat{\sigma}_n^2]$ after $n = 50$ and $n = 200$ generations of pure synthetic replacement.
2. Compute the variance of the drifting mean $\operatorname{Var}(\hat{\mu}_n)$ at $n = 200$.
3. How many generations $n_{1/2}$ does it take for the expected variance to lose half of its original spread?
:::solution
1. Using $\mathbb{E}[\hat{\sigma}_n^2] = \left(\frac{M-1}{M}\right)^n \sigma_0^2 = (0.99)^n$:
- At $n = 50$: $\mathbb{E}[\hat{\sigma}_{50}^2] = (0.99)^{50} \approx 0.6050$.
- At $n = 200$: $\mathbb{E}[\hat{\sigma}_{200}^2] = (0.99)^{200} \approx 0.1340$ (losing $86.6\%$ of the distribution's original variance!).

2. The variance of the drifting generation mean at $n = 200$ is:

$$
\operatorname{Var}(\hat{\mu}_{200}) = \sigma_0^2 \left[1 - (0.99)^{200}\right] \approx 1.0 \times (1 - 0.1340) = 0.8660
$$

The individual model has collapsed to a narrow spike ($\hat{\sigma}_{200}^2 \approx 0.134$) centered at a random location drifted far from $\mu_0 = 0$.

3. Solving $(0.99)^{n_{1/2}} = 0.5$:

$$
n_{1/2} = \frac{\ln(0.5)}{\ln(0.99)} \approx \frac{-0.69315}{-0.01005} \approx 69 \text{ generations}
$$

More generally, for large $M$, $n_{1/2} \approx M \ln 2 \approx 0.693 M$.
:::

---

## 6. Primary Literature & Peer-Reviewed References

1. **Broder, A. Z. (1997).** *On the Resemblance and Containment of Documents.* Proceedings of Compression and Complexity of SEQUENCES 1997, IEEE, pp. 21–29.
2. **Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D. (2020).** *Scaling Laws for Neural Language Models.* [arXiv:2001.08361](https://arxiv.org/abs/2001.08361).
3. **Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022).** *Deduplicating Training Data Makes Language Models Better.* Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL), Vol. 1, pp. 8424–8445.
4. **Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., Casas, D. d. L., Hendricks, L. A., Welbl, J., Clark, A., Hennigan, T., Noland, E., Millican, K., van den Driessche, G., Damoc, B., Guy, A., Osindero, S., Simonyan, K., Elsen, E., Rae, J. W., Vinyals, O., & Sifre, L. (2022).** *Training Compute-Optimal Large Language Models (Chinchilla).* Advances in Neural Information Processing Systems (NeurIPS), 35, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556).
5. **Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Tazi, N., Piktus, A., Pyysalo, S., Wolf, T., & Raffel, C. (2023).** *Scaling Data-Constrained Language Models.* Advances in Neural Information Processing Systems (NeurIPS), 36.
6. **Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024).** *AI Models Collapse When Trained on Recursively Generated Data.* Nature, 631, pp. 755–759.
7. **Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., & Wolf, T. (2024).** *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.* Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track.
8. **Gerstgrasser, M., Schaeffer, R., Dey, A., Rafailov, R., Korbak, T., Sleight, H., Agrawal, R., Hughes, J., Pai, D. B., Gromov, A., Roberts, D., Yang, D., Donoho, D. L., & Koyejo, S. (2024).** *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data.* Conference on Language Modeling (COLM).
