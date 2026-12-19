# Ethics, Privacy, and Regulation in Artificial Intelligence

When an AI system recommends a song, a mistake is harmless. When an AI helps decide who gets a home loan, a job interview, or urgent medical care, fairness and privacy suddenly matter to everyone's life and dignity. This lesson breaks down AI ethics, privacy, and modern regulations in plain everyday language first—so you can recognize your rights and spot real risks—before guiding you step by step into the formal privacy mathematics, fairness theorems, and global legal frameworks used by engineers and policymakers.

> **Key Insight:** Privacy, fairness, and predictive utility do not fail independently—they obey sharp mathematical trade-offs. Differential privacy bounds individual memorization at an irreducible sample-complexity cost scaling with dimension $\sqrt{d}/(n\varepsilon)$, while unequal base rates across demographic groups make simultaneous calibration and equalized error rates algebraically impossible for any imperfect predictor.

---

## 0. From Zero: Explained Simply (No Math Required)

Think about how society keeps **food and buildings safe**. When a restaurant opens in your neighborhood, we do not just cross our fingers and hope the owner is honest. We rely on clear ingredient labels, clean-kitchen inspections, and common-sense rules scaled to the stakes: a hospital cafeteria preparing meals for fragile patients faces far stricter inspections than a child's neighborhood lemonade stand.

AI ethics, privacy, and regulation follow that exact same logic. Because AI systems learn from millions of real people's records, two everyday dangers can creep in silently. First, a system trained on private records can accidentally memorize and leak details about a specific person. Second, if past human decisions in the training records were unfair, the AI can absorb those old habits and repeat them automatically at huge scale. Modern AI rules exist to prevent both harms—without banning helpful everyday tools.

### How It Works in 3 Simple Steps

1. **Protect personal data so no single person stands out:** Simply erasing your name from a spreadsheet is rarely enough to keep you anonymous, because your birthday, postal code, and shopping habits can still point straight back to you. Stronger privacy techniques add carefully measured random blur during training so the AI learns broad population trends without memorizing any individual person's private story.
2. **Test decisions for hidden unfairness:** Before letting software screen applications or score risk, responsible teams check whether the system makes far more false alarms or missed opportunities for one group of people than another—and recognize that choosing what "fair" means is ultimately a human value judgment, not just a math setting.
3. **Match the rules to the real-world stakes:** Modern AI laws divide systems into risk tiers. Everyday helpers like spam filters or movie recommenders face minimal rules, chatbots must tell you clearly that you are talking to AI, and high-stakes tools in healthcare, hiring, banking, or justice require strict testing, clear documentation, and real human oversight.

### Real-Life Everyday Example

Imagine applying online for an **apartment lease or a bank loan**. Behind the scenes, an automated system may scan your application in milliseconds. If that tool was trained on decades of older lending records where certain neighborhoods were unfairly rejected, the AI might silently penalize good applicants from those areas—even if race or gender was never typed into the form—simply by using postal codes or job history as stand-ins.

Meanwhile, think about **medical records or private chats** you type into an online assistant. Without strong privacy rules, confidential details you enter today could end up stored, reused, or even echoed back in future training runs. Knowing how privacy protections and risk-based regulations work helps you ask the right questions both as a citizen and as a professional adopting AI at work.

### What You Just Learned

- **Deleting names is not real privacy:** Personal records can still identify you through combinations of everyday details, which is why modern privacy safeguards blur individual fingerprints during training.
- **Fairness is a human decision backed by careful testing:** Software reflects the data it learns from, and balancing different kinds of errors requires human accountability, not blind trust in an algorithm.
- **Good AI laws scale with risk:** Everyday convenience tools stay light and flexible, while systems affecting health, livelihoods, credit, or legal rights face strict transparency and human-review requirements.

:::quickcheck Why Do Different AI Tools Face Different Rules?
A hospital deploys an AI tool to help doctors spot early signs of tumors on chest X-rays, while a music app uses an AI tool to build your Friday evening workout playlist. Under modern risk-based AI regulation, why does the hospital tool face strict testing, audit trails, and mandatory human oversight while the music app does not?
:::answer
Because the real-world harm of a mistake is completely different. If the music app gets a song wrong, you tap "skip" and lose two seconds. If the hospital tool misses a tumor or raises constant false alarms, a patient's health and life are on the line. Risk-based regulation focuses heavy safeguards where mistakes can seriously affect people's safety, rights, or livelihood.
:::

---

## 1. Historical Context & Formal Problem Statement

The institutional lineage of algorithmic governance predates modern deep learning by half a century. In the United States, the Fair Credit Reporting Act (1970) and the Equal Credit Opportunity Act (1974) established early statutory mandates for adverse-action explanations and disparate-impact scrutiny in automated credit scoring, while the Belmont Report (1979) codified beneficence, respect for persons, and justice for human-subjects research. For three decades, however, statistical decision systems relied on low-dimensional generalized linear models whose coefficients could be audited directly by domain regulators.

Two developments shattered that equilibrium in the mid-2010s. First, the 2016 ProPublica investigation of the COMPAS recidivism risk score (Angwin et al.) exposed a profound mathematical clash: the vendor demonstrated that COMPAS was well-calibrated across racial groups (equal Positive Predictive Value), whereas ProPublica showed that Black defendants who did not reoffend were nearly twice as likely to be misclassified as high-risk compared to white defendants (unequal False Positive Rates). Within a year, Chouldechova (2017) and Kleinberg, Mullainathan, and Raghavan (2017) proved that this tension was not merely a software bug, but a fundamental theorem of probability whenever group base rates differ. Second, high-capacity neural networks trained on web-scale corpora exhibited verbatim memorization and vulnerability to Membership Inference Attacks (Shokri et al., 2017), rendering ad hoc anonymization (such as removing direct identifiers or $k$-anonymity) cryptographically fragile against auxiliary-information linkage attacks.

Regulatory regimes evolved in parallel from data-protection statutes to lifecycle AI governance:

- **GDPR (Regulation (EU) 2016/679):** Codified data minimization, purpose limitation, lawful basis, Data Protection Impact Assessments (DPIAs), and qualified rights regarding solely automated decision-making (Article 22).
- **NIST AI Risk Management Framework (AI RMF 1.0, 2023):** Established a socio-technical lifecycle taxonomy organized around four continuous operational functions: *Govern*, *Map*, *Measure*, and *Manage*.
- **EU AI Act (Regulation (EU) 2024/1689):** Introduced a binding, four-tier risk-based product-safety architecture: (i) *Unacceptable Risk* (prohibited practices such as social scoring and untargeted facial scraping), (ii) *High-Risk Systems* (biometrics, critical infrastructure, credit, employment, medical devices, law enforcement—subject to mandatory conformity assessments, data governance, logging, and human oversight), (iii) *Limited Risk* (transparency obligations for synthetic media and conversational systems), and (iv) *Minimal Risk*, complemented by a dedicated regime for General-Purpose AI (GPAI) models with systemic risk triggered by cumulative training compute exceeding $10^{25}$ floating-point operations (FLOPs).

Formally, the governance-constrained learning problem asks for a randomized training mechanism $\mathcal{M}: \mathcal{D} \to \Theta$ producing parameters $\theta \in \Theta$ and a decision policy $\hat{Y} = f_\theta(X)$ that minimizes expected population loss while satisfying simultaneous privacy, group-fairness, and regulatory auditability constraints:

$$
\min_{\mathcal{M},\, f_\theta} \; \mathbb{E}_{(X, A, Y) \sim \mathcal{P},\, \theta \sim \mathcal{M}(D)} \left[ \ell\big(f_\theta(X), Y\big) \right]
$$

subject to:

$$
\mathcal{M} \text{ satisfies } (\varepsilon, \delta)\text{-DP}, \qquad \Phi_{\text{fair}}(f_\theta, \mathcal{P}, A) \le \tau_{\text{fair}}, \qquad \mathcal{A}_{\text{audit}}(D, \theta) \in \mathcal{C}_{\text{reg}}.
$$

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $X$ | $\mathcal{X} \subseteq \mathbb{R}^d$ | Observed non-sensitive (or full) feature vector of an individual |
| $A$ | $\mathcal{A} = \{0, 1\}$ | Protected demographic attribute (e.g., group membership) |
| $Y, \hat{Y}$ | $\{0, 1\}$ | True binary outcome and binary model decision |
| $S$ | $[0, 1]$ | Continuous risk score output by the model |
| $p_a$ | $[0, 1]$ | Group base rate, $p_a = \mathbb{P}(Y = 1 \mid A = a)$ |
| $D, D'$ | $\mathcal{Z}^n$ | Neighboring datasets differing in at most one individual record |
| $\mathcal{M}$ | $\mathcal{Z}^n \to \mathcal{R}$ | Randomized training or query mechanism |
| $\varepsilon, \delta$ | $\mathbb{R}_{\ge 0} \times [0, 1)$ | Privacy loss parameter and failure probability in $(\varepsilon, \delta)$-DP |
| $\Delta_2 f$ | $\mathbb{R}_{\ge 0}$ | Global $\ell_2$-sensitivity of query $f$: $\sup_{D \sim D'} \lVert f(D) - f(D') \rVert_2$ |
| $C, \sigma$ | $\mathbb{R}_{>0}$ | Per-sample gradient clipping norm and Gaussian noise multiplier |
| $q, T$ | $(0, 1] \times \mathbb{N}$ | Poisson mini-batch sampling rate $B/n$ and number of SGD steps |
| $\alpha$ | $(1, \infty)$ | Rényi divergence order in Rényi Differential Privacy (RDP) |

### Differential Privacy and DP-SGD Formalism

> **Definition:** ($(\varepsilon, \delta)$-Differential Privacy; Dwork et al., 2006) A randomized mechanism $\mathcal{M}: \mathcal{Z}^n \to \mathcal{R}$ satisfies $(\varepsilon, \delta)$-differential privacy if for every pair of neighboring datasets $D, D' \in \mathcal{Z}^n$ differing in a single record and every measurable subset of outputs $E \subseteq \mathcal{R}$,
> $$
> \mathbb{P}\big[\mathcal{M}(D) \in E\big] \le e^{\varepsilon}\,\mathbb{P}\big[\mathcal{M}(D') \in E\big] + \delta.
> $$

Differential privacy satisfies two structural properties that make it suitable for modular ML pipelines: *post-processing invariance* (applying any data-independent function $h$ to $\mathcal{M}(D)$ cannot degrade $(\varepsilon, \delta)$) and *composition*. For a real-valued query $f: \mathcal{Z}^n \to \mathbb{R}^d$ with global $\ell_2$-sensitivity $\Delta_2 f$, adding isotropic Gaussian noise $\mathcal{M}(D) = f(D) + \mathcal{N}(0, \sigma_{\text{abs}}^2 I_d)$ achieves $(\varepsilon, \delta)$-DP whenever:

$$
\sigma_{\text{abs}} \ge \frac{\Delta_2 f \sqrt{2 \ln(1.25 / \delta)}}{\varepsilon} \qquad \text{for } \varepsilon \in (0, 1).
$$

To track privacy tightly across thousands of stochastic gradient descent iterations, modern systems use **Rényi Differential Privacy (RDP)** (Mironov, 2017). A mechanism satisfies $(\alpha, \rho)$-RDP if for all neighboring $D \sim D'$, the Rényi divergence of order $\alpha > 1$ between output distributions satisfies:

$$
D_\alpha\big(\mathcal{M}(D) \,\|\, \mathcal{M}(D')\big) = \frac{1}{\alpha - 1} \ln \mathbb{E}_{z \sim \mathcal{M}(D')} \left[ \left( \frac{\mathbb{P}[\mathcal{M}(D) = z]}{\mathbb{P}[\mathcal{M}(D') = z]} \right)^\alpha \right] \le \rho.
$$

For a Gaussian mechanism with noise multiplier $\sigma = \sigma_{\text{abs}} / \Delta_2 f$, the exact RDP guarantee is $\rho(\alpha) = \frac{\alpha}{2\sigma^2}$. Under adaptive composition of $T$ identical steps, RDP values add linearly: $\rho_{\text{total}}(\alpha) = T \cdot \rho(\alpha)$. When each step uses Poisson subsampling at rate $q = B/n$ (as in DP-SGD with per-sample clipping threshold $C$ so that $\Delta_2 = C$), privacy amplification by subsampling scales the per-step divergence asymptotically as $O\big(q^2 \alpha / \sigma^2\big)$ for moderate $\alpha$, yielding a total composed privacy cost of:

$$
\varepsilon_{\text{total}} = O\!\left( \frac{q \sqrt{T \ln(1/\delta)}}{\sigma} \right).
$$

Converting any $(\alpha, \rho_{\text{total}}(\alpha))$-RDP guarantee back to standard $(\varepsilon, \delta)$-DP for a target $\delta \in (0, 1)$ requires minimizing over $\alpha > 1$:

$$
\varepsilon(\delta) = \min_{\alpha > 1} \left\{ \rho_{\text{total}}(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1} \right\}.
$$

Crucially, $(\varepsilon, \delta)$-DP directly bounds the success of an optimal Membership Inference Attack (MIA), in which an adversary tries to distinguish whether a target point $z^*$ was included in $D$ (hypothesis $H_1$) versus excluded (hypothesis $H_0$).

> **Proposition:** (Bayes-Optimal Membership Inference Bound) For any mechanism $\mathcal{M}$ satisfying $(\varepsilon, \delta)$-DP and any binary membership test $\phi: \mathcal{R} \to \{0, 1\}$ under uniform prior $\mathbb{P}(H_0) = \mathbb{P}(H_1) = 1/2$, the adversary's advantage $\mathrm{Adv}_{\mathrm{MIA}} = \mathbb{P}(\phi(\mathcal{M}(D)) = 1 \mid H_1) - \mathbb{P}(\phi(\mathcal{M}(D)) = 1 \mid H_0)$ satisfies:
> $$
> \mathrm{Adv}_{\mathrm{MIA}} \le \frac{e^{\varepsilon} - 1 + 2\delta}{e^{\varepsilon} + 1}.
> $$

*Proof sketch:* Let $\mathrm{TPR} = \mathbb{P}(\phi = 1 \mid H_1)$ and $\mathrm{FPR} = \mathbb{P}(\phi = 1 \mid H_0)$. By the $(\varepsilon, \delta)$-DP inequalities applied to both the acceptance region $E = \{\phi = 1\}$ and its complement $E^c = \{\phi = 0\}$, we have $\mathrm{TPR} \le e^\varepsilon \mathrm{FPR} + \delta$ and $1 - \mathrm{FPR} \le e^\varepsilon (1 - \mathrm{TPR}) + \delta$. Summing the two inequalities gives $(1 + e^\varepsilon)(\mathrm{TPR} - \mathrm{FPR}) \le e^\varepsilon - 1 + 2\delta$, from which the bound follows immediately. For $\varepsilon = 1.0$ and $\delta = 10^{-5}$, $\mathrm{Adv}_{\mathrm{MIA}} \le 0.462$; for $\varepsilon = 10$, the bound vacates to $0.9999$, illustrating why large $\varepsilon$ offers weak empirical privacy protection against targeted attacks.

### Statistical Fairness Criteria and Impossibility Theorems

> **Definition:** (Canonical Group Fairness Criteria) Let $\hat{Y} \in \{0, 1\}$ be a binary predictor and $S \in [0, 1]$ a score with protected attribute $A \in \{0, 1\}$:
> 1. **Demographic (Statistical) Parity:** $\hat{Y} \perp A$, i.e., $\mathbb{P}(\hat{Y} = 1 \mid A = 0) = \mathbb{P}(\hat{Y} = 1 \mid A = 1)$.
> 2. **Equalized Odds (Separation):** $\hat{Y} \perp A \mid Y$, requiring equal $\mathrm{FPR}_a = \mathbb{P}(\hat{Y} = 1 \mid Y = 0, A = a)$ and equal $\mathrm{FNR}_a = \mathbb{P}(\hat{Y} = 0 \mid Y = 1, A = a)$ across all $a \in \mathcal{A}$.
> 3. **Predictive Parity / Calibration within Groups (Sufficiency):** $Y \perp A \mid \hat{Y}$ (or $Y \perp A \mid S$), requiring equal Positive Predictive Value $\mathrm{PPV}_a = \mathbb{P}(Y = 1 \mid \hat{Y} = 1, A = a)$ across all $a \in \mathcal{A}$.

> **Theorem:** (Fairness Impossibility Theorem; Chouldechova, 2017; Kleinberg et al., 2017) For any binary predictor $\hat{Y}$ evaluated on group $a \in \{0, 1\}$ with base rate $p_a \in (0, 1)$, positive predictive value $\mathrm{PPV}_a \in (0, 1)$, false positive rate $\mathrm{FPR}_a$, and false negative rate $\mathrm{FNR}_a$, the following exact algebraic identity holds:
> $$
> \mathrm{FPR}_a = \frac{p_a}{1 - p_a} \cdot \frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} \cdot (1 - \mathrm{FNR}_a).
> $$
> Consequently, whenever group base rates differ ($p_0 \neq p_1$) and the predictor is imperfect ($\mathrm{PPV}_a < 1$ and $\mathrm{FNR}_a < 1$), it is mathematically impossible to satisfy Predictive Parity ($\mathrm{PPV}_0 = \mathrm{PPV}_1$) and Equalized Odds ($\mathrm{FPR}_0 = \mathrm{FPR}_1$ and $\mathrm{FNR}_0 = \mathrm{FNR}_1$) simultaneously.

*Derivation:* Fix group $a$ and suppress conditioning on $A = a$ for legibility. By definition of conditional probability and Bayes' theorem, the odds of a false positive given $\hat{Y} = 1$ are:

$$
\frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} = \frac{\mathbb{P}(Y = 0 \mid \hat{Y} = 1)}{\mathbb{P}(Y = 1 \mid \hat{Y} = 1)} = \frac{\mathbb{P}(\hat{Y} = 1 \mid Y = 0)\,\mathbb{P}(Y = 0)}{\mathbb{P}(\hat{Y} = 1 \mid Y = 1)\,\mathbb{P}(Y = 1)} = \frac{\mathrm{FPR}_a \cdot (1 - p_a)}{(1 - \mathrm{FNR}_a) \cdot p_a}.
$$

Rearranging terms directly yields:

$$
\mathrm{FPR}_a = \frac{p_a}{1 - p_a} \cdot \frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} \cdot (1 - \mathrm{FNR}_a).
$$

If $\mathrm{PPV}_0 = \mathrm{PPV}_1 = v \in (0, 1)$ and $\mathrm{FNR}_0 = \mathrm{FNR}_1 = \beta \in [0, 1)$, then the ratio of false positive rates between groups is strictly fixed by the ratio of their prior odds:

$$
\frac{\mathrm{FPR}_1}{\mathrm{FPR}_0} = \frac{p_1 / (1 - p_1)}{p_0 / (1 - p_0)} \neq 1 \quad \text{whenever } p_1 \neq p_0.
$$

Thus, enforcing calibration across groups with different base rates *forces* higher false positive rates in the higher-base-rate group unless $\mathrm{FNR}_a$ is deliberately skewed or prediction becomes error-free.

### Quantitative Complexity and Privacy-Utility Scaling

In $L$-Lipschitz convex empirical risk minimization over a $d$-dimensional parameter space with $n$ samples, Bassily, Smith, and Thakurta (2014) established that the minimax optimal excess empirical risk of any $(\varepsilon, \delta)$-DP algorithm scales as:

$$
\mathbb{E}\big[\hat{L}(\theta_{\text{priv}})\big] - \hat{L}(\theta^*) = \Theta\!\left( \frac{\sqrt{d \ln(1/\delta)}}{n \varepsilon} \right).
$$

This bound explains two critical systems phenomena. First, training full-parameter billion-scale models from scratch with strong DP ($\varepsilon \le 2$) incurs severe accuracy degradation unless $n$ is huge or effective dimensionality $d$ is reduced via parameter-efficient fine-tuning (such as LoRA, shrinking $d$ by $100\times$–$1000\times$). Second, naive DP-SGD requires computing per-sample gradients $g_i = \nabla_\theta \ell(\theta; z_i)$ before clipping, increasing activation memory by $O(B)$ relative to standard mini-batch backpropagation unless *ghost clipping* or *Book Keeping* (BK) techniques are used to compute per-sample gradient norms directly from forward activations and backpropagated output gradients in $O(1)$ extra memory overhead.

---

## 3. Systems Architecture & Production Implementation

A production trustworthy-AI pipeline separates governance into two verifiable software planes: (1) a **private training engine** implementing per-sample clipping, noise calibration, and exact Rényi DP accounting, and (2) a **post-deployment fairness and calibration auditor** integrated into CI/CD release gates to measure group disparities and verify theoretical impossibility residuals before deployment.

```python
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class DPSGDConfig:
    clip_norm: float = 1.0          # C: L2 clipping bound per sample
    noise_multiplier: float = 1.1   # sigma: std = sigma * C
    learning_rate: float = 0.05
    batch_size: int = 256
    dataset_size: int = 50_000
    target_delta: float = 1e-5


class RDPAccountant:
    """Analytical RDP accountant using subsampled Gaussian upper bounds."""

    def __init__(self, orders: List[float] | None = None) -> None:
        self.orders = orders or [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, 32.0, 64.0]
        self.rdp_totals = np.zeros(len(self.orders), dtype=np.float64)

    def step(self, q: float, sigma: float, steps: int = 1) -> None:
        """Accumulate RDP under Poisson subsampling (upper bound valid for q <= 0.1)."""
        for idx, alpha in enumerate(self.orders):
            if q >= 1.0:
                per_step = alpha / (2.0 * sigma ** 2)
            else:
                # Tight upper bound via log-moment expansion for integer/real alpha
                # For rigorous production audits, use Opacus / dp-accounting numerical quadrature.
                term1 = (q ** 2) * alpha * (alpha - 1.0) / (2.0 * (sigma ** 2))
                # Higher-order correction ensuring non-optimistic tracking when sigma is small
                per_step = min(alpha / (2.0 * sigma ** 2), term1 / (alpha - 1.0) * (1.0 + 2.0 * q))
            self.rdp_totals[idx] += steps * per_step

    def get_epsilon(self, delta: float) -> Tuple[float, float]:
        """Convert accumulated RDP to tightest (epsilon, delta)-DP guarantee."""
        eps_candidates = [
            rdp + math.log(1.0 / delta) / (alpha - 1.0)
            for alpha, rdp in zip(self.orders, self.rdp_totals)
        ]
        best_idx = int(np.argmin(eps_candidates))
        return float(eps_candidates[best_idx]), float(self.orders[best_idx])


def dp_sgd_logistic_step(
    weights: np.ndarray,       # shape: (d,)
    bias: float,
    x_batch: np.ndarray,       # shape: (B, d)
    y_batch: np.ndarray,       # shape: (B,)
    cfg: DPSGDConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    """Single DP-SGD update for binary logistic regression with per-sample clipping."""
    B, d = x_batch.shape
    logits = x_batch @ weights + bias                     # shape: (B,)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    errors = probs - y_batch                              # shape: (B,)

    # Per-sample gradients: shape (B, d + 1)
    grad_w = errors[:, None] * x_batch                    # shape: (B, d)
    grad_b = errors[:, None]                              # shape: (B, 1)
    per_sample_grads = np.concatenate([grad_w, grad_b], axis=1)

    # Per-sample L2 clipping: g_bar_i = g_i / max(1, ||g_i||_2 / C)
    norms = np.linalg.norm(per_sample_grads, axis=1, keepdims=True)
    clip_factors = np.minimum(1.0, cfg.clip_norm / np.maximum(norms, 1e-12))
    clipped_grads = per_sample_grads * clip_factors
    clip_fraction = float(np.mean(norms.squeeze() > cfg.clip_norm))

    # Sum clipped gradients and add calibrated Gaussian noise N(0, (sigma * C)^2 I)
    noisy_sum = clipped_grads.sum(axis=0) + rng.normal(
        loc=0.0, scale=cfg.noise_multiplier * cfg.clip_norm, size=(d + 1,)
    )
    mean_noisy_grad = noisy_sum / B

    new_weights = weights - cfg.learning_rate * mean_noisy_grad[:-1]
    new_bias = bias - cfg.learning_rate * float(mean_noisy_grad[-1])
    return new_weights, new_bias, clip_fraction


def audit_group_fairness(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Compute DP parity, Equalized Odds, PPV, ECE, and Chouldechova identity residuals."""
    y_pred = (y_score >= threshold).astype(int)
    report: Dict[str, Dict[str, float]] = {}

    for g in sorted(np.unique(group).tolist()):
        mask = group == g
        yt, yp, ys = y_true[mask], y_pred[mask], y_score[mask]

        tp = float(np.sum((yt == 1) & (yp == 1)))
        fp = float(np.sum((yt == 0) & (yp == 1)))
        tn = float(np.sum((yt == 0) & (yp == 0)))
        fn = float(np.sum((yt == 1) & (yp == 0)))

        base_rate = float(np.mean(yt))
        pos_rate = float(np.mean(yp))
        fpr = fp / max(fp + tn, 1.0)
        fnr = fn / max(fn + tp, 1.0)
        ppv = tp / max(tp + fp, 1.0)

        # Group-wise Expected Calibration Error (ECE)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            in_bin = (ys >= lo) & (ys < hi if hi < 1.0 else ys <= hi)
            if np.any(in_bin):
                ece += float(np.mean(in_bin)) * abs(float(np.mean(yt[in_bin])) - float(np.mean(ys[in_bin])))

        # Verify Chouldechova algebraic identity: FPR == (p/(1-p)) * ((1-PPV)/PPV) * (1-FNR)
        if 0.0 < base_rate < 1.0 and 0.0 < ppv < 1.0:
            implied_fpr = (base_rate / (1.0 - base_rate)) * ((1.0 - ppv) / ppv) * (1.0 - fnr)
            identity_residual = abs(fpr - implied_fpr)
        else:
            identity_residual = 0.0

        report[f"group_{g}"] = {
            "base_rate": base_rate,
            "selection_rate": pos_rate,
            "fpr": fpr,
            "fnr": fnr,
            "ppv": ppv,
            "ece": ece,
            "chouldechova_residual": identity_residual,
        }

    g0, g1 = report["group_0"], report["group_1"]
    report["disparities"] = {
        "demographic_parity_diff": abs(g0["selection_rate"] - g1["selection_rate"]),
        "equalized_odds_fpr_diff": abs(g0["fpr"] - g1["fpr"]),
        "equalized_odds_fnr_diff": abs(g0["fnr"] - g1["fnr"]),
        "ppv_diff": abs(g0["ppv"] - g1["ppv"]),
    }
    return report
```

In production deployments (such as Opacus for PyTorch or JAX Privacy), this auditing architecture is paired with **cryptographic provenance logs** (recording dataset snapshots, clipping norms, random seeds, and privacy budgets), **Model Cards** (Mitchell et al., 2019), and **Datasheets for Datasets** (Gebru et al., 2021) to satisfy Articles 10–15 of the EU AI Act for high-risk systems.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Choosing a privacy-preserving or fairness-mitigating architecture involves explicit engineering trade-offs across statistical utility, formal guarantees, compute overhead, and residual attack surfaces.

| Mechanism / Governance Control | Formal Mathematical Guarantee | Typical Utility Impact | Compute / Latency Overhead | Primary Residual Vulnerability |
| :--- | :--- | :--- | :--- | :--- |
| Standard SGD + Data Scrubbing | None (heuristic de-identification) | Baseline ($0\%$) | $1\times$ | Linkage attacks, verbatim extraction, MIA |
| DP-SGD ($\varepsilon = 1.0, \delta = 10^{-5}$) | Worst-case $(\varepsilon, \delta)$-DP per record | Moderate-to-high ($3$–$15\%$ drop from scratch; $1$–$3\%$ with LoRA) | $1.5\times$–$3\times$ (ghost clipping) | Disparate accuracy loss on minority tails |
| DP-SGD ($\varepsilon = 8.0, \delta = 10^{-5}$) | Weak worst-case DP; strong empirical MIA defense | Low ($<2\%$ with pretrained backbones) | $1.5\times$–$3\times$ | Worst-case canary extraction at high $\varepsilon$ |
| PATE (Teacher Ensemble + Noisy Aggregation) | $(\varepsilon, \delta)$-DP on student labels | Low-to-moderate when public unlabeled data exists | High ($K$ teacher models) | Requires public unlabeled domain corpus |
| Federated Averaging + Secure Aggregation | Hides individual client updates from server | Matches centralized SGD under IID; degrades under non-IID | High network I/O + MPC crypto | Server still sees aggregated gradient leakage without user-level DP |
| Post-Processing Threshold Optimization (Hardt et al.) | Exact Equalized Odds on validation distribution | $1$–$5\%$ accuracy reduction; breaks group calibration | Negligible ($O(N \log N)$ once) | Distribution shift breaks thresholds; requires $A$ at test time (legally restricted in some jurisdictions) |
| EU AI Act High-Risk Compliance Stack | Procedural & statutory accountability (Art. 9–15) | Indirect (restricts opaque/uncalibrated models) | High organizational & audit cost | Compliance theater if metrics ignore deployment drift |

> **Failure Mode:** **Disparate Impact of Differential Privacy (Bagdasaryan et al., 2019).** Because minority subgroups and tail classes occur less frequently in training batches, their gradients point in distinct directions and exhibit larger norms than majority-group gradients. Uniform per-sample clipping at norm $C$ disproportionately truncates minority-class updates while isotropic Gaussian noise overwhelms their smaller aggregate signal. Consequently, enforcing DP-SGD can widen accuracy disparities between majority and minority populations even while formally protecting individual privacy.

> **Failure Mode:** **Fairness Through Unawareness and Proxy Redlining.** Simply dropping the protected attribute $A$ from the feature vector $X$ provides zero fairness guarantee. In high-dimensional socio-economic datasets, zip codes, browsing behavior, device metadata, and spending sequences reconstruct $A$ with high mutual information $I(X; A) \approx H(A)$. Worse, prohibiting collection of $A$ prevents engineers from auditing disparate impact or measuring $\Delta\mathrm{FPR}$ and $\Delta\mathrm{FNR}$ in production.

> **Failure Mode:** **Label Bias and Measurement Distortion.** All statistical fairness definitions assume that the observed label $Y$ represents true ground truth. In practice, proxy labels (such as historical arrest records instead of actual reoffending, or healthcare expenditure instead of physiological illness severity, as documented by Obermeyer et al., 2019) encode systemic bias. Optimizing any classifier—even one satisfying Equalized Odds with respect to the biased proxy $\tilde{Y}$—systematically perpetuates allocation harm against underrepresented populations.

### Open Research Frontiers

1. **Certified Machine Unlearning:** Fulfilling GDPR Article 17 ("Right to Erasure") without full retraining from scratch requires algorithms whose parameter distribution after deleting a subset $S \subset D$ is $(\varepsilon, \delta)$-indistinguishable from retraining on $D \setminus S$. For non-convex deep networks and LLMs, exact unlearning remains open, and heuristic gradient-ascent unlearning frequently suffers from catastrophic forgetting or re-learning under adversarial prompts.
2. **Confidential Computing and Verifiable Governance:** Combining Trusted Execution Environments (TEEs) with zero-knowledge proofs of training or inference (zkML) seeks to let regulators verify that a deployed model actually underwent declared DP-SGD bounds, bias audits, and safety evaluations without forcing enterprises to expose proprietary model weights.
3. **Frontier GPAI Compute Thresholds vs. Capability Thresholds:** The EU AI Act's $10^{25}$ FLOPs systemic-risk trigger is a static proxy. Algorithmic efficiency gains (doubling effective capability per FLOP roughly every 8–10 months) and inference-time test-time compute scaling imply that future regulatory frameworks must transition toward capability-based red-teaming evaluations rather than pure pre-training FLOP counts.

---

## 5. Graduate Seminar Self-Check

:::exercise Quantifying the Chouldechova Fairness Impossibility Gap
Consider a clinical or credit risk classifier deployed across two demographic populations with true base rates $p_0 = 0.20$ and $p_1 = 0.40$. Suppose the engineering team enforces strict Predictive Parity such that $\mathrm{PPV}_0 = \mathrm{PPV}_1 = 0.60$, and also enforces Equal Opportunity (equal True Positive Rates, hence equal False Negative Rates) at $\mathrm{FNR}_0 = \mathrm{FNR}_1 = 0.25$.
1. Using Chouldechova's identity, compute the exact False Positive Rates $\mathrm{FPR}_0$ and $\mathrm{FPR}_1$ forced by these constraints.
2. What is the resulting $\mathrm{FPR}_1 / \mathrm{FPR}_0$ ratio, and why can no feature engineering or neural architecture eliminate this discrepancy without relaxing either PPV equality or FNR equality (short of achieving perfect classification)?
:::solution
1. Recall Chouldechova's exact identity for group $a \in \{0, 1\}$:
$$
\mathrm{FPR}_a = \frac{p_a}{1 - p_a} \cdot \frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} \cdot (1 - \mathrm{FNR}_a).
$$
First compute the shared factor across both groups:
$$
\frac{1 - \mathrm{PPV}}{\mathrm{PPV}} \cdot (1 - \mathrm{FNR}) = \frac{1 - 0.60}{0.60} \cdot (1 - 0.25) = \frac{0.40}{0.60} \cdot 0.75 = \frac{2}{3} \cdot \frac{3}{4} = 0.50.
$$
Now multiply by each group's base-rate odds $\frac{p_a}{1 - p_a}$:
- For group $0$ ($p_0 = 0.20$):
$$
\mathrm{FPR}_0 = \frac{0.20}{0.80} \cdot 0.50 = 0.25 \cdot 0.50 = 0.125 \quad (12.5\%).
$$
- For group $1$ ($p_1 = 0.40$):
$$
\mathrm{FPR}_1 = \frac{0.40}{0.60} \cdot 0.50 = \frac{2}{3} \cdot 0.50 \approx 0.3333 \quad (33.33\%).
$$
2. The false positive rate ratio is:
$$
\frac{\mathrm{FPR}_1}{\mathrm{FPR}_0} = \frac{0.3333}{0.125} = \frac{2/3}{1/4} = \frac{8}{3} \approx 2.667.
$$
Group $1$ suffers a $2.67\times$ higher false positive rate solely as an algebraic consequence of its higher prior odds ($2/3$ vs. $1/4$). Because the identity follows purely from Bayes' rule on the $2 \times 2$ confusion matrix, no model family, regularization scheme, or neural architecture can escape it unless either (a) $\mathrm{PPV}_0 = \mathrm{PPV}_1 = 1$ and $\mathrm{FNR}_0 = \mathrm{FNR}_1 = 0$ (perfect prediction, yielding $\mathrm{FPR}_0 = \mathrm{FPR}_1 = 0$), or (b) one of the fairness constraints is explicitly relaxed based on normative domain priorities.
:::

:::exercise Gaussian Mechanism Calibration and Membership Inference Bound
An analytics team wants to publish a noisy mean vector $f(D) = \frac{1}{n}\sum_{i=1}^n x_i \in \mathbb{R}^d$ over $n = 10{,}000$ user records where every record is clipped to $\|x_i\|_2 \le 2.0$.
1. Compute the exact global $\ell_2$-sensitivity $\Delta_2 f$ under add/remove (or replacement) neighboring datasets (specify which adjacency definition you use).
2. Calculate the minimum Gaussian noise standard deviation $\sigma_{\text{abs}}$ required to satisfy $(\varepsilon = 0.5, \delta = 10^{-5})$-DP.
3. Compute the corresponding upper bound on the Bayes-optimal Membership Inference Attack advantage $\mathrm{Adv}_{\mathrm{MIA}}$.
:::solution
1. Under **replacement adjacency** ($D$ and $D'$ have equal size $n$ and differ in one record $x_k$ vs. $x'_k$), the maximum $\ell_2$ change occurs when $x_k = -x'_k$ at the boundary $\|x_k\|_2 = \|x'_k\|_2 = 2.0$:
$$
\Delta_2 f = \sup_{D \sim D'} \left\| \frac{1}{n}(x_k - x'_k) \right\|_2 = \frac{2 \cdot 2.0}{10{,}000} = 4.0 \times 10^{-4}.
$$
(Under **add/remove adjacency**, replacing the denominator by fixed $n$ gives $\Delta_2 f = 2.0 / 10{,}000 = 2.0 \times 10^{-4}$.)
2. Using the Gaussian mechanism calibration formula for $\varepsilon \in (0, 1)$:
$$
\sigma_{\text{abs}} \ge \frac{\Delta_2 f \sqrt{2 \ln(1.25 / \delta)}}{\varepsilon}.
$$
Compute $\ln(1.25 / 10^{-5}) = \ln(1.25 \times 10^5) \approx 11.7361$. Thus:
$$
\sqrt{2 \times 11.7361} = \sqrt{23.4721} \approx 4.8448.
$$
For replacement adjacency ($\Delta_2 f = 4.0 \times 10^{-4}$) and $\varepsilon = 0.5$:
$$
\sigma_{\text{abs}} \ge \frac{4.0 \times 10^{-4} \times 4.8448}{0.5} \approx 3.876 \times 10^{-3}.
$$
3. Applying the Bayes-optimal MIA bound:
$$
\mathrm{Adv}_{\mathrm{MIA}} \le \frac{e^{0.5} - 1 + 2 \times 10^{-5}}{e^{0.5} + 1} \approx \frac{1.64872 - 1 + 0.00002}{1.64872 + 1} \approx \frac{0.64874}{2.64872} \approx 0.2449.
$$
Thus, an adversary attempting to infer whether any individual record contributed to the published aggregate has an advantage strictly below $24.5\%$ above random guessing (maximum balanced accuracy $\le 62.25\%$).
:::

:::exercise Parameter Dimensionality and DP-SGD Scaling in Foundation Models
Using the Bassily-Smith-Thakurta minimax excess empirical risk scaling $\Theta\!\left(\frac{\sqrt{d \ln(1/\delta)}}{n \varepsilon}\right)$, explain quantitatively why applying DP-SGD to fine-tune a $7\text{B}$-parameter LLM via LoRA adapters with $d_{\text{LoRA}} = 1.6 \times 10^7$ trainable parameters yields dramatically higher accuracy at fixed $(\varepsilon, \delta, n)$ than full-parameter DP-SGD, and compute the theoretical noise-to-signal reduction factor.
:::solution
In DP-SGD, isotropic Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 I_d)$ is injected independently into every trainable coordinate. The expected squared $\ell_2$-norm of the injected noise vector scales linearly with the number of trainable parameters $d$:
$$
\mathbb{E}\big[\|\eta\|_2^2\big] = d\,\sigma^2 C^2 \implies \sqrt{\mathbb{E}\big[\|\eta\|_2^2\big]} = \sigma C \sqrt{d}.
$$
Meanwhile, the true signal gradient norm is bounded by at most $C$ regardless of $d$. Under full fine-tuning, $d_{\text{full}} = 7 \times 10^9$; under LoRA fine-tuning, $d_{\text{LoRA}} = 1.6 \times 10^7$. Because excess risk scales with $\sqrt{d}$ at fixed $(n, \varepsilon, \delta)$, freezing the pretrained backbone (which depends only on public pretraining data and therefore incurs zero privacy loss on the private fine-tuning dataset) reduces the effective excess-risk factor by:
$$
\sqrt{\frac{d_{\text{full}}}{d_{\text{LoRA}}}} = \sqrt{\frac{7 \times 10^9}{1.6 \times 10^7}} = \sqrt{437.5} \approx 20.92\times.
$$
Achieving an equivalent excess risk with full-parameter DP-SGD would require either collecting $20.9\times$ more private training records $n$ or relaxing the privacy budget $\varepsilon$ by $20.9\times$—destroying meaningful privacy protection.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Dwork, C., McSherry, F., Nissim, K., & Smith, A. (2006).** *Calibrating Noise to Sensitivity in Private Data Analysis.* Proceedings of the Third Theory of Cryptography Conference (TCC 2006), Lecture Notes in Computer Science, Vol. 3876, pp. 265–284.
   Introduces the mathematical definition of Differential Privacy and the Laplace mechanism calibrated to global query sensitivity. Establishes the rigorous formal foundation for bounding individual privacy leakage regardless of an adversary's auxiliary knowledge.

2. **Hardt, M., Price, E., & Srebro, N. (2016).** *Equality of Opportunity in Supervised Learning.* Advances in Neural Information Processing Systems (NeurIPS 2016), Vol. 29, pp. 3315–3323.
   Formalizes equality of opportunity and equalized odds as supervised fairness criteria alongside optimal post-processing procedures for thresholding classifiers. Serves as a core reference for translating anti-discrimination goals into verifiable error-rate constraints.

3. **Chouldechova, A. (2017).** *Fair Prediction with Disparate Impact: A Study of Bias in Recidivism Prediction Instruments.* Big Data, 5(2), 153–163.
   Proves algebraically that whenever base rates differ across demographic groups, a well-calibrated risk instrument cannot simultaneously equalize false-positive and false-negative rates. Clarifies the core mathematical conflict underlying high-stakes algorithmic fairness debates.

4. **Kleinberg, J., Mullainathan, S., & Raghavan, M. (2017).** *Inherent Trade-Offs in the Fair Determination of Risk Scores.* Proceedings of the 8th Innovations in Theoretical Computer Science Conference (ITCS 2017), LIPIcs Vol. 67, pp. 43:1–43:23.
   Establishes the general impossibility theorem demonstrating that within-group calibration, balance for the positive class, and balance for the negative class cannot coexist except in degenerate settings. Essential reading for understanding why choosing a fairness metric always embeds an explicit normative trade-off.

### Modern Architectures, Empirical Studies & Production Systems

5. **Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016).** *Deep Learning with Differential Privacy.* Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS 2016), pp. 308–318. [arXiv:1607.00133](https://arxiv.org/abs/1607.00133).
   Introduces DP-SGD (per-example gradient clipping plus Gaussian noise) and the moments accountant for training deep neural networks under formal privacy guarantees. Enables scalable private optimization while tightly tracking cumulative $(\varepsilon, \delta)$ privacy loss.

6. **Mironov, I. (2017).** *Rényi Differential Privacy.* Proceedings of the 30th IEEE Computer Security Foundations Symposium (CSF 2017), pp. 263–275.
   Formulates Rényi Differential Privacy (RDP), yielding dramatically tighter and analytically cleaner composition bounds for repeated Gaussian mechanisms than classical advanced composition. Underpins modern privacy accounting engines in production frameworks such as Opacus and TensorFlow Privacy.

7. **Buolamwini, J., & Gebru, T. (2018).** *Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification.* Proceedings of the 1st Conference on Fairness, Accountability and Transparency (FAT* 2018), PMLR 81, pp. 77–91.
   Performs a landmark intersectional audit of commercial facial analysis classifiers, exposing error-rate disparities exceeding thirty percentage points across demographic subgroups. Demonstrates why aggregate accuracy benchmarks mask severe systemic harms unless disaggregated evaluation is mandated.

8. **Bagdasaryan, E., Poursaeed, O., & Shmatikov, V. (2019).** *Differential Privacy Has Disparate Impact on Model Accuracy.* Advances in Neural Information Processing Systems (NeurIPS 2019), Vol. 32.
   Shows empirically that per-example gradient clipping and noise injection in DP-SGD disproportionately degrade accuracy on underrepresented subgroups and long-tail classes. Exposes a fundamental real-world engineering tension between formal privacy protection and demographic fairness.

9. **Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019).** *Dissecting Racial Bias in an Algorithm Used to Manage the Health of Populations.* Science, 366(6464), 447–453.
   Audits a widely deployed healthcare risk-management algorithm and discovers that using historical healthcare expenditure as a proxy label for medical need induced severe racial bias. Stands as the most instructive empirical case study on how target-label selection governs real-world algorithmic equity.

### Textbooks, Surveys & Technical Standards

10. **Dwork, C., & Roth, A. (2014).** *The Algorithmic Foundations of Differential Privacy.* Foundations and Trends in Theoretical Computer Science, 9(3–4), 211–407.
    The definitive mathematical monograph on differential privacy, systematically covering Laplace and Gaussian mechanisms, composition theorems, post-processing invariance, and privacy-utility lower bounds. Indispensable for mastering the proofs behind formal privacy guarantees.

11. **Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019).** *Model Cards for Model Reporting.* Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT* 2019), pp. 220–229.
    Defines the practical Model Cards documentation standard detailing intended uses, disaggregated subgroup performance, out-of-scope warnings, and ethical considerations prior to deployment. Widely adopted across research labs, open-weight repositories, and regulatory audits.

12. **Barocas, S., Hardt, M., & Narayanan, A. (2023).** *Fairness and Machine Learning: Limitations and Opportunities.* MIT Press.
    Comprehensive graduate-level textbook uniting statistical fairness criteria, causal inference, measurement validity, and anti-discrimination law. Essential reading for moving beyond isolated metrics to evaluate full socio-technical ML systems.

13. **National Institute of Standards and Technology (NIST). (2023).** *Artificial Intelligence Risk Management Framework (AI RMF 1.0, NIST AI 100-1).* U.S. Department of Commerce.
    Establishes the leading operational technical standard for managing AI risk across four continuous functions—Govern, Map, Measure, and Manage. Offers a structured engineering blueprint for auditing privacy, fairness, explainability, and robustness throughout the system lifecycle.

14. **European Parliament and Council of the European Union (2024).** *Regulation (EU) 2024/1689 Laying Down Harmonised Rules on Artificial Intelligence (Artificial Intelligence Act).* Official Journal of the European Union, OJ L, 2024/1689.
    The world's first comprehensive, binding horizontal regulation on artificial intelligence, establishing risk tiers alongside technical governance mandates for high-risk systems and general-purpose AI (GPAI) models. Serves as the primary statutory reference for global AI compliance engineering.

