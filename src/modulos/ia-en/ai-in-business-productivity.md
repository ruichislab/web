# AI in Business and Productivity: Automation, Workflows, and Real Return

Translating frontier machine learning capabilities into durable corporate financial returns is fundamentally an operations-research and microeconomic design problem, not merely a model-selection exercise. Across industries, organizations routinely observe striking speedups on isolated benchmarks alongside stagnant enterprise-wide productivity—a modern recurrence of Robert Solow's classic Productivity Paradox. Evaluating and engineering genuinely positive return on investment (ROI) requires formalizing end-to-end workflow bottlenecks via a generalized Amdahl's Law, modeling quadratic token economics in multi-turn agent loops, optimizing Cost-Quality-Latency Pareto frontiers through model cascades, and accounting explicitly for human verification overhead and downstream error liabilities.

> **Key Insight:** Accelerating an isolated cognitive subtask by $10\times$ does not yield a $10\times$ enterprise productivity gain. By generalized Amdahl's Law, total workflow speedup is strictly bounded by non-automatable coordination stages and human verification overhead; whenever checking AI output takes longer than the time saved generating it, net productivity turns strictly negative.

---

## 1. Historical Context & Formal Problem Statement

In 1987, Nobel laureate Robert Solow famously remarked, *"You can see the computer age everywhere but in the productivity statistics."* Decades of subsequent economic research—synthesized by Brynjolfsson, Rock, and Syverson (2021) as the **Productivity J-Curve**—explained why general-purpose technologies (electricity, IT, and now foundation models) exhibit delayed aggregate returns: realizing productivity gains requires massive complementary intangible investments in process redesign, data governance, organizational workflows, and workforce retraining, which initially depress measured output before compounding into total factor productivity (TFP) growth.

Prior to generative AI, enterprise automation relied primarily on **Robotic Process Automation (RPA)**—deterministic scripts executing brittle rule-based UI clicks across legacy ERP and CRM systems—and specialized discriminative ML models for churn prediction, fraud scoring, and demand forecasting. Large Language Models expanded automation into unstructured cognitive work (drafting, triage, code synthesis, document extraction, legal review), prompting rigorous randomized field experiments in live firms:

- **Customer Support (Brynjolfsson, Li, & Raymond, 2025, *QJE*):** Studying over $5{,}000$ support agents, generative AI assistance raised issues resolved per hour by $14\%$ on average—and by $34\%$ among novice and lower-skilled workers—while having negligible impact on top-decile veterans, documenting a *skill-compression* effect through tacit knowledge diffusion.
- **Professional Writing (Noy & Zhang, 2023, *Science*):** College-educated professionals using ChatGPT reduced writing time by $40\%$ while external evaluators rated output quality $18\%$ higher.
- **Management Consulting (Dell'Acqua et al., 2023, HBS/BCG):** Revealed the **Jagged Technological Frontier**—consultants using GPT-4 on tasks *inside* the model's capability frontier finished $25\%$ faster with $>40\%$ higher quality, yet on subtly harder tasks *outside* the frontier, AI-assisted consultants were $19$ percentage points *less* likely to produce correct recommendations than unassisted peers due to over-reliance.

Formally, the enterprise AI architecture problem seeks a routing policy $\pi$, model tier assignment $m \in \mathcal{M}$, and human-in-the-loop verification threshold $\tau$ that maximize risk-adjusted **Net Present Value (NPV)** subject to p95 latency SLAs and reliability floors:

$$
\max_{\pi,\, \tau} \; \mathrm{NPV}(\pi, \tau) \qquad \text{subject to} \quad \mathbb{P}\big(L_{\text{e2e}} \le L_{\text{SLA}}\big) \ge 0.95, \quad \mathbb{P}(\text{critical error}) \le \delta_{\text{risk}}.
$$

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $f$ | $[0, 1]$ | Fraction of baseline workflow time executed by the AI-accelerated subtask |
| $s$ | $[1, \infty)$ | Intrinsic speedup factor of the AI model on the automatable subtask |
| $\gamma_{\text{rev}}$ | $\mathbb{R}_{\ge 0}$ | Human verification and rework time expressed as a fraction of baseline task time |
| $S_{\text{eff}}$ | $\mathbb{R}_{>0}$ | Effective end-to-end workflow speedup factor |
| $n_{\text{in}}, n_{\text{out}}$ | $\mathbb{N}$ | Input prompt tokens and generated output tokens per inference request |
| $c_{\text{in}}, c_{\text{out}}$ | $\mathbb{R}_{>0}$ | Unit API or serving cost per input token and per output token (in USD) |
| $p_{\text{hit}}, r_{\text{cache}}$ | $[0, 1]^2$ | KV-prefix cache hit fraction and cached-token price multiplier (e.g., $0.10$) |
| $M, \Delta n$ | $\mathbb{N}^2$ | Number of sequential agent turns and average token growth per turn |
| $\alpha$ | $[0, 1]$ | Fraction of incoming queries resolved by the fast/cheap tier-1 model in a cascade |
| $q_m, C_m$ | $[0, 1] \times \mathbb{R}_{>0}$ | Expected task accuracy and direct compute cost of model tier $m$ |
| $C_{\text{err}}, C_{\text{rev}}$ | $\mathbb{R}_{\ge 0}$ | Expected financial liability of an undetected error vs. human escalation review cost |
| $\mathrm{EV}_{\text{unit}}$ | $\mathbb{R}$ | Risk-adjusted net economic value generated per workflow unit |

### Generalized Amdahl's Law for Human-in-the-Loop Workflows

> **Theorem:** (Workflow Amdahl's Law with Verification Overhead) Consider a business workflow with baseline human completion time $T_0 = 1$ partitioned into an automatable cognitive subtask of duration $f \in [0, 1]$ and non-automatable coordination, data gathering, and sign-off stages of duration $1 - f$. If AI accelerates the subtask by factor $s > 1$ while introducing expected human verification and error-remediation overhead $\gamma_{\text{rev}} \ge 0$ (normalized to $T_0$), then the effective end-to-end speedup is:
> $$
> S_{\text{eff}}(f, s, \gamma_{\text{rev}}) = \frac{1}{(1 - f) + \dfrac{f}{s} + \gamma_{\text{rev}}}.
> $$
> Net positive productivity ($S_{\text{eff}} > 1$) holds if and only if:
> $$
> \gamma_{\text{rev}} < f \left( 1 - \frac{1}{s} \right).
> $$

*Derivation and operational corollary:* Total new cycle time is the sum of unchanged workflow stages $(1 - f)$, AI execution time $f / s$, and verification/remediation time $\gamma_{\text{rev}}$. Taking the reciprocal of normalized cycle time directly yields $S_{\text{eff}}$. Setting $S_{\text{eff}} > 1$ requires $(1 - f) + f/s + \gamma_{\text{rev}} < 1 \iff \gamma_{\text{rev}} < f(1 - 1/s)$. Notice two sharp managerial implications:
1. **Asymptotic Speedup Ceiling:** Even as model inference becomes infinitely fast ($s \to \infty$), speedup saturates strictly at $S_{\max} = \frac{1}{1 - f + \gamma_{\text{rev}}}$. Investing engineering budget to shrink $1 - f$ (eliminating manual copy-paste via API/ERP integration) or shrink $\gamma_{\text{rev}}$ (structured citations, deterministic schema checks) yields dramatically larger gains than chasing faster raw token throughput.
2. **Negative-Productivity Regime:** When AI outputs are plausible yet subtly error-prone (high-stakes legal briefs or complex legacy code), checking every claim drives $\gamma_{\text{rev}} > f(1 - 1/s)$, making the AI-assisted workflow strictly *slower* than human execution alone.

### Token Unit Economics and Quadratic Agentic Scaling

For a single LLM invocation with KV-prefix caching (fraction $p_{\text{hit}}$ of input tokens hitting a warm prefix cache discounted by factor $r_{\text{cache}} \in (0, 1]$) and external tool API calls, direct inference cost is:

$$
C_{\text{req}} = n_{\text{in}} \Big[ (1 - p_{\text{hit}}) + p_{\text{hit}} \, r_{\text{cache}} \Big] c_{\text{in}} + n_{\text{out}} \, c_{\text{out}} + \sum_{k=1}^{K_{\text{tool}}} C_{\text{tool}, k}.
$$

In **multi-step autonomous agent workflows** spanning $M$ sequential turns (tool invocation, error trace reading, iterative refinement), stateless API architectures re-send the full accumulated conversation history on every turn. If initial system/task context is $n_0$ tokens and each turn appends $\Delta n$ tokens (reasoning + tool outputs), total input tokens processed across the trajectory grow **quadratically** with $M$:

$$
N_{\text{in, total}}(M) = \sum_{t=0}^{M-1} (n_0 + t\,\Delta n) = M n_0 + \frac{M(M - 1)}{2}\,\Delta n = \Theta(M^2 \Delta n).
$$

Without prefix caching ($p_{\text{hit}} = 0$), a $25$-turn agent loop pays $\approx 300\,\Delta n$ input tokens—multiplying unit inference costs by more than an order of magnitude compared to single-turn completions and driving KV-cache memory pressure under concurrent serving.

### Cost-Quality Pareto Frontier, Model Cascades, and Risk-Adjusted ROI

> **Proposition:** (Two-Tier Model Cascade Economics; Chen, Zaharia, & Zou, 2024) Suppose incoming enterprise queries are first processed by a fast Tier-1 model $m_1$ (cost $C_1$, base accuracy $q_1$) paired with a calibrated confidence scorer. A fraction $\alpha \in [0, 1]$ of high-confidence queries are accepted directly with conditional accuracy $q_1^{\text{kept}} > q_1$, while the remaining fraction $1 - \alpha$ are escalated to a frontier Tier-2 model $m_2$ (cost $C_2 \gg C_1$, accuracy $q_2$). Then the cascade expected cost and expected accuracy are:
> $$
> C_{\text{cascade}}(\alpha) = C_1 + (1 - \alpha) C_2, \qquad Q_{\text{cascade}}(\alpha) = \alpha \, q_1^{\text{kept}} + (1 - \alpha) q_2.
> $$
> Sweeping the confidence threshold traces a strictly concave Cost-Quality Pareto frontier that dominates pure frontier serving whenever $C_1 < \alpha C_2$ and $q_1^{\text{kept}} \approx q_2$.

Embedding inference cost, human escalation rate $p_{\text{esc}}$, human review cost $C_{\text{rev}}$, and undetected error liability $C_{\text{err}}$ into a single **Risk-Adjusted Unit Economic Value** equation yields:

$$
\mathrm{EV}_{\text{unit}} = V_{\text{labor}} - C_{\text{req}} - p_{\text{esc}} C_{\text{rev}} - (1 - p_{\text{esc}})\big(1 - q_{\text{auto}}\big) C_{\text{err}},
$$

where $V_{\text{labor}}$ is the monetized human labor saved per completed unit. Over a deployment horizon of $H$ months with initial integration CapEx $I_{\text{init}}$, monthly volume $N_t$, fixed platform/monitoring OpEx $F_{\text{ops}, t}$, and discount rate $r_d$, investment viability is governed by Net Present Value:

$$
\mathrm{NPV} = -I_{\text{init}} + \sum_{t=1}^{H} \frac{N_t \cdot \mathrm{EV}_{\text{unit}, t} - F_{\text{ops}, t}}{(1 + r_d)^t}.
$$

### Queuing and Serving Capacity Complexity

In self-hosted or provisioned-throughput deployments, latency obeys **Little's Law** ($L_{\text{queue}} = \lambda W$) and M/G/1 queuing dynamics: as arrival rate $\lambda$ approaches GPU KV-cache service capacity $\mu_{\text{cap}}$ (utilization $\rho = \lambda / \mu_{\text{cap}} \to 1$), tail latency explodes nonlinearly as $W_q \propto \frac{\rho}{1 - \rho}$. Consequently, production SLAs typically cap sustained cluster utilization at $\rho \le 0.70$–$0.75$, increasing effective unit compute cost by $33\%$–$43\%$ over theoretical peak GPU FLOP pricing.

---

## 3. Systems Architecture & Production Implementation

Enterprise AI engineering teams should simulate unit economics, Amdahl workflow ceilings, and cascade routing thresholds *before* writing production integration code. The Python/NumPy simulator below computes exact multi-turn cached token costs, Amdahl speedups, optimal two-tier cascade Pareto frontiers, and $24$-month risk-adjusted NPV.

```python
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class ModelTier:
    name: str
    cost_in_per_m: float   # USD per 1M input tokens
    cost_out_per_m: float  # USD per 1M output tokens
    cache_discount: float  # e.g., 0.10 means 90% discount on cached prefix tokens
    p95_latency_s: float
    base_accuracy: float


def agentic_trajectory_cost(
    tier: ModelTier,
    n_turns: int,
    base_prompt_tokens: int,
    delta_tokens_per_turn: int,
    out_tokens_per_turn: int,
    cache_hit_rate: float = 0.0,
) -> Dict[str, float]:
    """Compute exact quadratic multi-turn token volume and USD cost with prefix caching."""
    # Sum_{t=0}^{M-1} (n_0 + t * delta_n) = M*n_0 + M*(M-1)/2 * delta_n
    total_in = n_turns * base_prompt_tokens + (n_turns * (n_turns - 1) // 2) * delta_tokens_per_turn
    total_out = n_turns * out_tokens_per_turn

    # First turn incurs full uncached prefill; subsequent turns benefit from prefix cache
    first_turn_in = base_prompt_tokens
    subsequent_in = total_in - first_turn_in
    effective_in = first_turn_in + subsequent_in * (
        (1.0 - cache_hit_rate) + cache_hit_rate * tier.cache_discount
    )

    cost_in = (effective_in / 1e6) * tier.cost_in_per_m
    cost_out = (total_out / 1e6) * tier.cost_out_per_m
    return {
        "total_in_tokens": float(total_in),
        "total_out_tokens": float(total_out),
        "cost_usd": cost_in + cost_out,
    }


def workflow_amdahl_speedup(f_auto: float, ai_speedup: float, gamma_review: float) -> float:
    """Generalized Amdahl's Law with human verification and rework overhead."""
    cycle_time = (1.0 - f_auto) + (f_auto / ai_speedup) + gamma_review
    return 1.0 / max(cycle_time, 1e-9)


def simulate_cascade_pareto(
    tier1: ModelTier,
    tier2: ModelTier,
    avg_in_tokens: int,
    avg_out_tokens: int,
    error_liability_usd: float,
    labor_value_usd: float,
    confidence_scores: np.ndarray,  # shape: (N,) calibrated Tier-1 confidences in [0, 1]
    tier1_correct: np.ndarray,      # shape: (N,) binary correctness of Tier-1
    tier2_correct: np.ndarray,      # shape: (N,) binary correctness of Tier-2
) -> List[Dict[str, float]]:
    """Sweep confidence threshold tau to trace Cost-Quality-EV Pareto frontier for a 2-tier cascade."""
    c1 = (avg_in_tokens / 1e6) * tier1.cost_in_per_m + (avg_out_tokens / 1e6) * tier1.cost_out_per_m
    c2 = (avg_in_tokens / 1e6) * tier2.cost_in_per_m + (avg_out_tokens / 1e6) * tier2.cost_out_per_m

    frontier: List[Dict[str, float]] = []
    for tau in np.linspace(0.50, 0.99, 11):
        keep_mask = confidence_scores >= tau
        alpha = float(np.mean(keep_mask))  # fraction handled solely by Tier-1

        # Combined correctness: Tier-1 where kept, Tier-2 where escalated
        combined_correct = np.where(keep_mask, tier1_correct, tier2_correct)
        cascade_acc = float(np.mean(combined_correct))
        cascade_cost = c1 + (1.0 - alpha) * c2
        expected_error_cost = (1.0 - cascade_acc) * error_liability_usd
        net_ev = labor_value_usd - cascade_cost - expected_error_cost

        frontier.append({
            "threshold_tau": float(tau),
            "tier1_retention_alpha": alpha,
            "accuracy": cascade_acc,
            "inference_cost_usd": cascade_cost,
            "total_cost_incl_errors_usd": cascade_cost + expected_error_cost,
            "net_ev_per_unit_usd": net_ev,
        })
    return frontier


def compute_project_npv(
    initial_capex_usd: float,
    monthly_volume: int,
    net_ev_per_unit_usd: float,
    monthly_ops_usd: float,
    horizon_months: int = 24,
    annual_discount_rate: float = 0.12,
) -> Tuple[float, float]:
    """Compute risk-adjusted NPV and discounted payback period (in months)."""
    r_m = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    cumulative = -initial_capex_usd
    payback_month = float("inf")

    for month in range(1, horizon_months + 1):
        cash_flow = monthly_volume * net_ev_per_unit_usd - monthly_ops_usd
        pv = cash_flow / ((1.0 + r_m) ** month)
        cumulative += pv
        if cumulative >= 0.0 and payback_month == float("inf"):
            payback_month = float(month)

    return cumulative, payback_month
```

In mature enterprise stacks, this economic engine drives a live **AI Gateway & Routing Control Plane**: requests are dynamically scored for complexity, routed to fine-tuned small models or cached semantic responses when confidence exceeds $\tau^*$, escalated to frontier models only on hard tails, and logged continuously into automated evaluation pipelines measuring drift in $q_{\text{auto}}$ and $\gamma_{\text{rev}}$.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Different enterprise deployment patterns occupy distinct points on the cost, latency, reliability, and organizational risk frontier.

| Enterprise Architecture Pattern | Typical Unit Cost (USD / Task) | End-to-End p95 Latency | Reliability & Auditability | Amdahl Speedup Potential | Primary Organizational Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Deterministic RPA / Workflow API | $0.0001$–$0.001$ | $<0.5\text{ s}$ | $99.9\%+$ on fixed schemas | High on structured tasks ($5\times$–$20\times$) | Breaks immediately on unstructured inputs or UI drift |
| Single-Turn RAG Copilot (Human-in-Loop) | $0.005$–$0.03$ | $1.5$–$4.0\text{ s}$ | High with grounded citations | Moderate ($1.3\times$–$2.2\times$) | Retrieval misses & human verification fatigue ($\gamma_{\text{rev}}$) |
| Confidence-Routed Model Cascade (Small + Frontier) | $0.003$–$0.015$ | $0.8$–$3.5\text{ s}$ | Matches frontier accuracy at $60$–$85\%$ lower cost | High ($2\times$–$5\times$) | Uncalibrated router misrouting hard edge cases |
| Fine-Tuned Distilled Specialist ($7\text{B}$–$14\text{B}$) | $0.0005$–$0.003$ | $0.2$–$0.8\text{ s}$ | Very high on narrow high-volume schemas | Very high ($5\times$–$15\times$) | Maintenance burden under domain/policy shifts |
| Autonomous Multi-Step Enterprise Agent | $0.10$–$2.00+$ | $15$–$180\text{ s}$ | Variable; compounding per-step error $1 - p^M$ | Potentially transformative ($>10\times$) | Quadratic token bills, looping, unauthorized tool actions |

> **Failure Mode:** **The Jagged Frontier and "Falling Asleep at the Wheel" (Dell'Acqua et al., 2023).** Because LLM capability boundaries do not follow human intuition—excelling at complex creative synthesis while stumbling on subtle multi-constraint spreadsheet logic—workers struggle to predict where the model is reliable. Without explicit uncertainty calibration and task-boundary guardrails, employees rubber-stamp erroneous outputs, incurring severe downstream liabilities ($C_{\text{err}}$) that erase labor savings.

> **Failure Mode:** **Compounding Multi-Step Reliability Collapse and Token Explosion.** In an autonomous agent executing $M$ sequential dependent actions each with independent step reliability $p = 0.95$, end-to-end trajectory reliability decays exponentially as $p^M$: over $M = 20$ steps, success collapses to $0.95^{20} \approx 35.8\%$. When retry loops are triggered without strict budget caps, quadratic context growth ($O(M^2 \Delta n)$) simultaneously inflates inference spend and saturates rate limits.

> **Failure Mode:** **Pilot Purgatory and Unredesigned Workflows.** Organizations frequently deploy standalone chat interfaces alongside unchanged legacy approval chains. Because $(1 - f)$ remains $>0.70$ (manual approvals, siloed CRM data entry, unstructured email handoffs), Amdahl's Law caps organizational throughput gains below $25\%$, failing to recover platform, security, and change-management fixed costs ($I_{\text{init}}, F_{\text{ops}}$).

### Open Research Frontiers

1. **Online Contextual-Bandit Model Routing:** Dynamically learning optimal routing policies across dozens of commercial and open-weight models as prices, latency distributions, and model versions evolve weekly.
2. **Process-Level Economic Attribution and Causal Telemetry:** Applying difference-in-differences and randomized rollout designs inside enterprises to separate true marginal TFP improvements from superficial activity inflation (e.g., longer emails or redundant tickets).
3. **Verifiable Guardrails and Economic Risk Bonding for Autonomous Agents:** Combining deterministic policy engines (formal access control, spend caps, reversible transactions) with probabilistic risk scoring to safely raise autonomy ceilings in finance, procurement, and supply-chain operations.

---

## 5. Graduate Seminar Self-Check

:::exercise Workflow Amdahl's Law and the Negative-Productivity Threshold
A legal operations team spends $T_0 = 100\text{ minutes}$ per contract review: $f = 60\%$ ($60\text{ minutes}$) is spent drafting redlines (the AI-automatable stage) and $1 - f = 40\%$ ($40\text{ minutes}$) is spent in client negotiation and ERP approval routing (non-automatable). Deploying an LLM accelerates drafting by $s = 10\times$, but attorneys spend $\gamma_{\text{rev}} = 15\%$ ($15\text{ minutes}$) auditing AI redlines for hallucinated clauses.
1. Compute the effective end-to-end workflow speedup $S_{\text{eff}}$ and new total cycle time.
2. Suppose upgrading to a faster inference cluster increases drafting speed from $s = 10\times$ to $s = 100\times$ (leaving $f$ and $\gamma_{\text{rev}}$ unchanged). What is the new speedup $S_{\text{eff}}$, and why is it nearly indistinguishable?
3. At $s = 10\times$ and $f = 0.60$, what is the critical human verification overhead $\gamma_{\text{crit}}$ above which deploying AI makes the team strictly *slower* than before?
:::solution
1. Applying generalized Amdahl's Law:
$$
T_{\text{new}} = (1 - f) + \frac{f}{s} + \gamma_{\text{rev}} = 0.40 + \frac{0.60}{10} + 0.15 = 0.40 + 0.06 + 0.15 = 0.61 \quad (61 \text{ minutes}).
$$
The effective end-to-end speedup is:
$$
S_{\text{eff}} = \frac{1}{0.61} \approx 1.639\times.
$$
2. Increasing drafting speed $10$-fold from $s = 10\times$ to $s = 100\times$ yields:
$$
T'_{\text{new}} = 0.40 + \frac{0.60}{100} + 0.15 = 0.40 + 0.006 + 0.15 = 0.556 \implies S'_{\text{eff}} = \frac{1}{0.556} \approx 1.799\times.
$$
A $10\times$ improvement in raw AI speed adds only $9.7\%$ extra end-to-end throughput because $90\%$ of remaining cycle time sits in non-AI coordination ($40\text{ min}$) and human verification ($15\text{ min}$).
3. Break-even ($S_{\text{eff}} = 1$) occurs at:
$$
\gamma_{\text{crit}} = f\left(1 - \frac{1}{s}\right) = 0.60 \times \left(1 - \frac{1}{10}\right) = 0.60 \times 0.90 = 0.54 \quad (54 \text{ minutes}).
$$
If auditing and remediating AI errors exceeds $54\text{ minutes}$ per contract, the AI workflow takes longer than the original $100\text{ minutes}$ and produces negative net productivity.
:::

:::exercise Quadratic Multi-Turn Token Scaling and Prefix Cache Economics
An autonomous enterprise support agent executes $M = 20$ sequential LLM turns per complex ticket. The initial system prompt and ticket context contain $n_0 = 2{,}000$ tokens, each turn appends $\Delta n = 1{,}000$ tokens of tool outputs and reasoning to the conversation history, and each turn generates $n_{\text{out}} = 300$ output tokens. Pricing is $\text{USD } 3.00$ per $10^6$ uncached input tokens and $\text{USD } 15.00$ per $10^6$ output tokens.
1. Compute total input tokens, total output tokens, and total API cost per ticket **without** prefix caching ($p_{\text{hit}} = 0$).
2. Now suppose prompt architecture is refactored so static prefixes achieve $p_{\text{hit}} = 0.85$ cache hit rate on turns $2$ through $20$ at a $90\%$ discount ($r_{\text{cache}} = 0.10$). Compute the new cost per ticket and percentage savings.
:::solution
1. Using the quadratic summation identity for $M = 20$:
$$
N_{\text{in, total}} = M n_0 + \frac{M(M - 1)}{2}\,\Delta n = 20(2{,}000) + \frac{20 \times 19}{2}(1{,}000) = 40{,}000 + 190{,}000 = 230{,}000 \text{ tokens.}
$$
Total output tokens across $20$ turns:
$$
N_{\text{out, total}} = 20 \times 300 = 6{,}000 \text{ tokens.}
$$
Without caching:
- Input cost: $\frac{230{,}000}{10^6} \times \text{USD } 3.00 = \text{USD } 0.690$.
- Output cost: $\frac{6{,}000}{10^6} \times \text{USD } 15.00 = \text{USD } 0.090$.
- Total cost per ticket: $\text{USD } 0.780$ (of which $88.5\%$ is quadratic input re-prefilling!).
2. With prefix caching on turns $2$–$20$:
- Turn $1$ input ($2{,}000$ tokens) is uncached; turns $2$–$20$ carry $230{,}000 - 2{,}000 = 228{,}000$ input tokens.
- Effective billed multiplier on turns $2$–$20$: $(1 - 0.85) + 0.85 \times 0.10 = 0.15 + 0.085 = 0.235$.
- Effective billed input tokens: $2{,}000 + 228{,}000 \times 0.235 = 2{,}000 + 53{,}580 = 55{,}580$ tokens.
- New input cost: $\frac{55{,}580}{10^6} \times \text{USD } 3.00 = \text{USD } 0.16674$.
- New total cost: $\text{USD } 0.16674 + \text{USD } 0.090 = \text{USD } 0.25674$ per ticket—a **$67.1\%$ reduction** in unit cost achieved purely through cache-aligned prompt engineering without changing model weights.
:::

:::exercise Risk-Adjusted Total Cost of Ownership in Model Cascades
A fintech firm processes automated invoice-dispute triage where an undetected classification error carries an expected downstream financial liability of $C_{\text{err}} = \text{USD } 1.50$ per invoice. Compare three architectures on expected **total cost per invoice** (inference cost $+$ expected error liability):
- **Small Model Only:** inference $C_1 = \text{USD } 0.002$, error rate $8.0\%$ ($q_1 = 0.92$).
- **Frontier Model Only:** inference $C_2 = \text{USD } 0.030$, error rate $1.0\%$ ($q_2 = 0.99$).
- **Confidence Cascade:** invokes Small Model first; accepts $\alpha = 75\%$ of high-confidence cases with residual error rate $1.2\%$ on kept cases ($q_1^{\text{kept}} = 0.988$), and escalates the remaining $25\%$ to the Frontier Model (which retains a $1.0\%$ error rate on escalated cases).
Compute the total cost per invoice for all three options and identify the economic winner.
:::solution
Compute $\mathrm{TC} = C_{\text{inf}} + (1 - q) \cdot C_{\text{err}}$ for each architecture:
1. **Small Model Only:**
$$
\mathrm{TC}_{\text{small}} = 0.002 + 0.080 \times 1.50 = 0.002 + 0.120 = \text{USD } 0.1220 \text{ / invoice.}
$$
Despite costing $15\times$ less in API fees, error liability dominates ($98.4\%$ of total cost), making the "cheap" model by far the most expensive!
2. **Frontier Model Only:**
$$
\mathrm{TC}_{\text{frontier}} = 0.030 + 0.010 \times 1.50 = 0.030 + 0.015 = \text{USD } 0.0450 \text{ / invoice.}
$$
3. **Confidence Cascade ($\alpha = 0.75$):**
- Expected inference cost: $C_{\text{cascade}} = C_1 + (1 - \alpha) C_2 = 0.002 + 0.25 \times 0.030 = \text{USD } 0.0095$.
- Expected error rate: $e_{\text{cascade}} = 0.75 \times 0.012 + 0.25 \times 0.010 = 0.0090 + 0.0025 = 0.0115$ ($1.15\%$).
- Expected error liability: $0.0115 \times 1.50 = \text{USD } 0.01725$.
- Total cost per invoice:
$$
\mathrm{TC}_{\text{cascade}} = 0.0095 + 0.01725 = \text{USD } 0.02675 \text{ / invoice.}
$$
The Confidence Cascade strictly dominates both pure baselines, reducing total risk-adjusted cost by $40.6\%$ relative to Frontier-only and $78.1\%$ relative to Small-only.
:::

---

## 6. Primary Literature & Peer-Reviewed References

1. **Amdahl, G. M. (1967).** *Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities.* Proceedings of the AFIPS Spring Joint Computer Conference, Vol. 30, pp. 483–485.
2. **Solow, R. M. (1987).** *We'd Better Watch Out.* New York Times Book Review, July 12, 1987, p. 36.
3. **Brynjolfsson, E., Rock, D., & Syverson, C. (2021).** *The Productivity J-Curve: How Intangibles Complement General Purpose Technologies.* American Economic Journal: Macroeconomics, 13(1), 333–372.
4. **Noy, S., & Zhang, W. (2023).** *Experimental Evidence on the Productivity Effects of Generative Artificial Intelligence.* Science, 381(6654), 187–192.
5. **Dell'Acqua, F., McFowland III, E., Mollick, E. R., Lifshitz-Assaf, H., Kellogg, K., Rajendran, S., et al. (2023).** *Navigating the Jagged Technological Frontier: Field Experimental Evidence of the Effects of AI on Knowledge Worker Productivity and Quality.* Harvard Business School Technology & Operations Management Unit Working Paper No. 24-013.
6. **Eloundou, T., Manning, S., Mishkin, P., & Rock, D. (2024).** *GPTs are GPTs: Labor Market Impact Potential of LLMs.* Science, 384(6702), 1306–1308.
7. **Chen, L., Zaharia, M., & Zou, J. (2024).** *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.* Transactions on Machine Learning Research (TMLR).
8. **Brynjolfsson, E., Li, D., & Raymond, L. (2025).** *Generative AI at Work.* The Quarterly Journal of Economics, 140(2), 889–942.
