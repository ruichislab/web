# What Is Artificial Intelligence: Concepts, History, and How It Works

Artificial Intelligence (AI) is the formal study and engineering of **rational agents**: computational systems that perceive an environment through sensors, maintain internal representations of uncertainty and world dynamics, and execute actions that maximize an explicit performance measure. Across seven decades, the discipline has evolved from deterministic logical deduction over hand-engineered symbol systems to probabilistic graphical reasoning and high-dimensional statistical representation learning. Understanding AI at a graduate research level requires unifying these paradigms under a single decision-theoretic lens—viewing heuristic search, Bayesian inference, and deep neural approximation as distinct computational trade-offs for approximating intractable optimal policies under bounded compute and finite data.

> **Key Insight:** Modern AI is not an effort to imitate human consciousness; it is the mathematical discipline of **bounded rationality**—computing near-optimal actions under partial observability, stochastic dynamics, and strict time, memory, and energy constraints.

---

## 1. Historical Context & Formal Problem Statement

The formal roots of artificial intelligence predate the term itself. In 1950, Alan Turing reframed the metaphysical question *"Can machines think?"* into an operational behavioral test—the **Imitation Game**—while simultaneously proposing the concept of a learning machine trained via reward and punishment rather than manual programming. Six years later, the 1956 Dartmouth Summer Research Project (organized by John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon) coined the phrase *artificial intelligence* and established the field's foundational hypothesis: every aspect of learning or any other feature of intelligence can, in principle, be so precisely described that a machine can be made to simulate it.

From 1956 to the present, AI research has progressed through four major methodological epochs, each exposing a fundamental computational bottleneck that catalyzed the next:

1. **The Symbolic Era (1956–1985):** Grounded in Newell and Simon's *Physical Symbol System Hypothesis* (1976), early systems such as Logic Theorist, GPS, and SHAKEY modeled intelligence as heuristic search over discrete state spaces and theorem proving in first-order logic. While extraordinarily effective in closed, deterministic domains (e.g., chess, algebraic manipulation, and rule-based medical diagnostics like MYCIN), symbolic systems suffered from the **knowledge acquisition bottleneck** and the **frame problem**—the intractability of manually encoding every commonsense exception and non-effect of an action in open-world environments.
2. **The Probabilistic & Decision-Theoretic Revolution (1985–2005):** Pioneered by Judea Pearl's formulation of Bayesian networks (1988) and the integration of von Neumann–Morgenstern utility theory, AI shifted from brittle Boolean truth values to explicit uncertainty quantification via probability distributions. Exact and approximate graphical inference unified perception, diagnosis, and sequential planning under partial observability.
3. **The Statistical Learning Paradigm (1995–2012):** Vapnik–Chervonenkis theory, support vector machines, kernel methods, and ensemble learners reframed intelligence as empirical risk minimization from labeled data, trading brittle hand-crafted rules for provable generalization bounds in high-dimensional feature spaces.
4. **Deep Representation Learning & Foundation Models (2012–Present):** Driven by massively parallel matrix hardware (GPUs/TPUs), web-scale corpora, and scalable differentiable architectures (CNNs, Transformers), AI replaced manual feature engineering with end-to-end hierarchical representation learning. Today's frontier increasingly synthesizes these lineages into **neuro-symbolic** and **test-time search** architectures that pair neural priors with formal verifiers and deliberative tree search.

Formally, we define an AI system through its interaction with an environment over discrete or continuous time steps. An agent receives a percept $o_t \in \mathcal{O}$ at time $t$, accumulates a percept history $h_t = (o_1, a_1, \dots, o_{t-1}, a_{t-1}, o_t) \in \mathcal{H}_t$, and selects an action $a_t \in \mathcal{A}$ via an agent function $f: \mathcal{H} \to \mathcal{A}$ implemented by an agent program running on finite physical hardware.

---

## 2. Mathematical Foundations & Formalism

A rigorous characterization of artificial intelligence rests on three mathematical pillars: **Bayesian decision theory** (defining what an agent *ought* to do), **informed heuristic search** (solving deterministic combinatorial planning), and **probabilistic graphical models** (representing and updating beliefs over high-dimensional uncertain worlds).

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $\mathcal{S}, \mathcal{A}, \mathcal{O}$ | Finite or measurable sets | State space, action space, and observation (percept) space |
| $\pi$ | $\mathcal{H} \to \Delta(\mathcal{A})$ | Stochastic agent policy mapping history to a distribution over actions |
| $U(s)$ | $\mathcal{S} \to \mathbb{R}$ | Von Neumann–Morgenstern utility function over environment states |
| $L(y, a)$ | $\mathcal{Y} \times \mathcal{A} \to \mathbb{R}_{\ge 0}$ | Loss function measuring penalty of taking action $a$ when true state is $y$ |
| $P(Y \mid X)$ | $\Delta(\mathcal{Y})$ | Posterior belief distribution over latent state $Y$ given observation $X$ |
| $g(n), h(n), f(n)$ | $\mathcal{V} \to \mathbb{R}_{\ge 0}$ | Exact path cost from start, heuristic estimate to goal, and total priority $f = g + h$ |
| $b, d$ | $\mathbb{Z}_{> 0}$ | Effective branching factor and optimal solution depth in a search graph |
| $G = (V, E)$ | Directed Acyclic Graph | Structure of a Bayesian network with vertices $V = \{X_1, \dots, X_n\}$ |
| $\text{Pa}(X_i)$ | $\subseteq V \setminus \{X_i\}$ | Set of parent nodes of random variable $X_i$ in DAG $G$ |
| $w$ | $\mathbb{Z}_{\ge 0}$ | Induced treewidth of the moralized, triangulated graphical model |

### 2.1 Rational Agency and Bayes-Optimal Decision Rules

> **Definition:** **Rational Agent (Expected Utility Maximization).** Given a belief state $b_t(s) = P(S_t = s \mid h_t)$, transition dynamics $P(s' \mid s, a)$, and utility function $U: \mathcal{S} \to \mathbb{R}$, a single-step rational agent selects the action $a^*$ that maximizes expected utility:
> $$
> a^* = \arg\max_{a \in \mathcal{A}} \mathbb{E}_{s' \sim P(\cdot \mid h_t, a)} [U(s')] = \arg\max_{a \in \mathcal{A}} \sum_{s \in \mathcal{S}} b_t(s) \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, U(s')
> $$

Equivalently, in statistical decision theory, let $X \in \mathcal{X}$ be an observed feature vector and $Y \in \mathcal{Y}$ be an unobserved target state drawn jointly from $P(X, Y)$. For any decision rule $\delta: \mathcal{X} \to \mathcal{A}$ and non-negative loss function $L: \mathcal{Y} \times \mathcal{A} \to \mathbb{R}_{\ge 0}$, the **expected risk** is:

$$
R(\delta) = \mathbb{E}_{(X,Y) \sim P}\big[L(Y, \delta(X))\big] = \int_{\mathcal{X}} \left( \sum_{y \in \mathcal{Y}} L(y, \delta(x))\, P(Y = y \mid X = x) \right) p(x)\, dx
$$

Because $p(x) \ge 0$ everywhere, minimizing $R(\delta)$ globally reduces to minimizing the inner conditional expectation pointwise for every $x \in \mathcal{X}$. This yields the **Bayes-optimal decision rule** $\delta^*(x)$:

$$
\delta^*(x) = \arg\min_{a \in \mathcal{A}} \sum_{y \in \mathcal{Y}} L(y, a)\, P(Y = y \mid X = x)
$$

By Bayes' theorem, the posterior is $P(Y = y \mid X = x) = \frac{p(x \mid Y = y) P(Y = y)}{\sum_{y'} p(x \mid Y = y') P(Y = y')}$. Since the marginal evidence $p(x)$ is strictly positive and independent of $a$, the decision rule simplifies to:

$$
\delta^*(x) = \arg\min_{a \in \mathcal{A}} \sum_{y \in \mathcal{Y}} L(y, a)\, p(x \mid Y = y)\, P(Y = y)
$$

In binary classification with $\mathcal{Y} = \mathcal{A} = \{0, 1\}$ and asymmetric costs $c_{01} = L(0, 1)$ (false positive cost) and $c_{10} = L(1, 0)$ (false negative cost), with $L(0,0) = L(1,1) = 0$, predicting $\hat{y} = 1$ is Bayes-optimal if and only if:

$$
c_{01}\, P(Y=0 \mid x) \le c_{10}\, P(Y=1 \mid x) \iff P(Y=1 \mid x) \ge \frac{c_{01}}{c_{01} + c_{10}}
$$

Only under symmetric 0–1 loss ($c_{01} = c_{10} = 1$) does the optimal threshold collapse to $0.5$.

### 2.2 Informed Heuristic Search ($A^*$ Optimality)

When the environment is deterministic, fully observable, and discrete, rational action selection reduces to finding a minimum-cost path from an initial state $s_0$ to a goal set $\mathcal{G} \subseteq \mathcal{S}$ in a weighted graph $G = (\mathcal{S}, E, c)$ with step costs $c(n, a, n') \ge \epsilon > 0$. Best-first search expands nodes in increasing order of the evaluation function $f(n) = g(n) + h(n)$, where $g(n)$ is the exact accumulated path cost from $s_0$ to $n$ and $h(n)$ estimates the remaining optimal cost $h^*(n)$ to $\mathcal{G}$.

> **Definition:** **Admissibility and Consistency.** A heuristic $h: \mathcal{S} \to \mathbb{R}_{\ge 0}$ is **admissible** if $0\le h(n) \le h^*(n)$ for all $n \in \mathcal{S}$ (it never overestimates true remaining cost), with $h(g) = 0$ for all $g \in \mathcal{G}$. It is **consistent** (monotonic) if it satisfies the triangle inequality for every edge $(n, a, n')$:
> $$
> h(n) \le c(n, a, n') + h(n')
> $$

> **Theorem:** **Optimality of $A^*$ Graph Search (Hart, Nilsson & Raphael, 1968).** If $h$ is consistent, then (i) $f(n)$ is non-decreasing along any path, (ii) whenever $A^*$ pops a node $n$ from its priority queue for expansion, the shortest path to $n$ has already been found ($g(n) = g^*(n)$), and (iii) the first goal node $g^* \in \mathcal{G}$ popped for expansion is guaranteed to be globally cost-optimal ($g(g^*) = C^*$).

**Proof Sketch.** First, along any edge $(n, a, n')$, consistency gives $f(n') = g(n') + h(n') = g(n) + c(n, a, n') + h(n') \ge g(n) + h(n) = f(n)$, establishing monotonicity of $f$. Second, suppose for contradiction that $A^*$ pops a node $n$ with $g(n) > g^*(n)$. Consider an optimal path $s_0 = v_0 \to v_1 \to \dots \to v_k = n$. Because $s_0$ was initially expanded and $n$ is being popped now, there must exist a first unexpanded node $v_i$ on this optimal path currently sitting on the frontier (open set) with $g(v_i) = g^*(v_i)$. By non-decreasing $f$ along the optimal path:

$$
f(v_i) = g^*(v_i) + h(v_i) \le g^*(n) + h(n) < g(n) + h(n) = f(n)
$$

Thus $v_i$ had strictly lower priority key than $n$ and would have been popped before $n$—a contradiction. Hence $g(n) = g^*(n)$ at expansion time. When $n = g^* \in \mathcal{G}$, $f(g^*) = g(g^*) + 0 = g^*(g^*) = C^*$. $\square$

### 2.3 Probabilistic Graphical Models and Computational Complexity

In uncertain domains with $n$ binary random variables, representing a full joint distribution $P(X_1, \dots, X_n)$ explicitly requires $2^n - 1$ parameters—exponentially intractable even for $n = 50$. A **Bayesian Network** exploits conditional independence via a DAG $G = (V, E)$ so that the joint distribution factorizes into local conditional probability tables (CPTs):

$$
P(X_1, \dots, X_n) = \prod_{i=1}^{n} P\big(X_i \mid \text{Pa}(X_i)\big)
$$

If each node has at most $k$ parents and domain size $d$, storage drops from $O(d^n)$ to $O(n \cdot d^{k+1})$. Computing posterior marginals $P(X_q \mid X_E = e)$ via exact **Variable Elimination** runs in $O(n \cdot d^{w+1})$ time and space, where $w$ is the induced treewidth of the graph under the elimination ordering. In general graphs where $w = \Omega(n)$, exact inference is `#P`-hard (Cooper, 1990), motivating approximate inference algorithms such as Markov Chain Monte Carlo (MCMC), Loopy Belief Propagation, and Variational Inference.

### Complexity Summary

| Algorithmic Class | Time Complexity | Space Complexity | Primary Bottleneck |
| :--- | :--- | :--- | :--- |
| Uninformed BFS / UCS | $O(b^{d})$ | $O(b^{d})$ | Exponential frontier memory |
| $A^*$ Graph Search | $O(b^{\epsilon d})$ (depends on heuristic error $\epsilon$) | $O(b^{\epsilon d})$ | Frontier RAM & priority queue ops |
| Iterative Deepening $A^*$ (IDA*) | $O(b^{\epsilon d})$ | $O(b d)$ | Repeated node re-expansion in graphs with cycles |
| Exact Variable Elimination (BN) | $O(n \cdot d^{w+1})$ | $O(n \cdot d^{w+1})$ | Graph treewidth $w$ (exponential worst case) |
| Feedforward Neural Inference | $O(N_{\text{params}})$ per input | $O(N_{\text{params}} + \text{activations})$ | Memory bandwidth (HBM I/O) |

---

## 3. Systems Architecture & Production Implementation

Production AI systems rarely rely on a single paradigm in isolation. High-reliability autonomous systems—such as robotics motion stacks, automated theorem provers, and safety-critical dispatch engines—combine **probabilistic state estimation** (filtering noisy observations in log space to prevent floating-point underflow) with **admissible heuristic search** and **decision-theoretic action selection**.

Below is a production-grade, self-contained NumPy reference implementation illustrating two core primitives of rational agency: (1) a numerically stable log-domain Bayesian state filter with an asymmetric Bayes-optimal risk minimizer, and (2) an $A^*$ graph planner with consistent heuristic verification. Notice the explicit tensor shape annotations and log-sum-exp normalization.

```python
from __future__ import annotations

import heapq
import math
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


class LogSpaceBayesianDecisionAgent:
    """
    Numerically stable Bayesian state estimator and Bayes-optimal
    decision selector under an arbitrary asymmetric loss matrix.
    """

    def __init__(
        self,
        prior: np.ndarray,           # [K] prior distribution P(Y = k)
        likelihood_table: np.ndarray,# [K, M] emission matrix P(O = m | Y = k)
        loss_matrix: np.ndarray,     # [K, A] loss L(y=k, a)
        eps: float = 1e-12,
    ) -> None:
        assert prior.ndim == 1
        K = prior.shape[0]
        assert likelihood_table.shape[0] == K
        assert loss_matrix.shape[0] == K

        # Store parameters in log-space to avoid underflow over long horizons T
        self.log_prior: np.ndarray = np.log(np.clip(prior, eps, 1.0))                 # [K]
        self.log_lik: np.ndarray = np.log(np.clip(likelihood_table, eps, 1.0))        # [K, M]
        self.loss_matrix: np.ndarray = loss_matrix.astype(np.float64)                 # [K, A]
        self.log_belief: np.ndarray = self.log_prior.copy()                           # [K]

    @staticmethod
    def _logsumexp(vec: np.ndarray) -> float:
        """Stable computation of log(sum(exp(vec))) for a 1D vector [K]."""
        m = float(np.max(vec))
        return m + math.log(float(np.sum(np.exp(vec - m))))

    def update(self, obs_sequence: np.ndarray) -> np.ndarray:
        """
        Update posterior belief given a sequence of discrete observations.
        Args:
            obs_sequence: [T] integer observation indices in [0, M-1].
        Returns:
            posterior: [K] normalized posterior probability vector.
        """
        # Gather log-likelihoods for all T observations: [K, T] -> sum over T -> [K]
        obs_log_lik = self.log_lik[:, obs_sequence]                  # [K, T]
        unnorm_log_post = self.log_belief + np.sum(obs_log_lik, axis=1)  # [K]
        log_z = self._logsumexp(unnorm_log_post)                     # scalar
        self.log_belief = unnorm_log_post - log_z                    # [K]
        return np.exp(self.log_belief)                               # [K]

    def bayes_optimal_action(self) -> Tuple[int, np.ndarray]:
        """
        Compute a* = argmin_a E_{Y ~ posterior}[L(Y, a)].
        Returns:
            (best_action, expected_risks [A])
        """
        posterior = np.exp(self.log_belief)                          # [K]
        expected_risks = posterior @ self.loss_matrix                # [A]
        best_action = int(np.argmin(expected_risks))
        return best_action, expected_risks


def astar_search(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    neighbors_fn: Callable[[Tuple[int, int]], List[Tuple[Tuple[int, int], float]]],
    heuristic_fn: Callable[[Tuple[int, int], Tuple[int, int]], float],
    verify_consistency: bool = True,
) -> Tuple[Optional[List[Tuple[int, int]]], float, int]:
    """
    Graph-search A* guaranteeing optimal path under a consistent heuristic.
    Returns (path, optimal_cost, nodes_expanded).
    """
    # Priority queue entries: (f_score, tie_breaker_g, state)
    open_heap: List[Tuple[float, float, Tuple[int, int]]] = [
        (heuristic_fn(start, goal), 0.0, start)
    ]
    g_score: Dict[Tuple[int, int], float] = {start: 0.0}
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    closed: set[Tuple[int, int]] = set()
    expanded = 0

    while open_heap:
        f_curr, neg_g, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        expanded += 1

        if curr == goal:
            path: List[Tuple[int, int]] = []
            node: Optional[Tuple[int, int]] = curr
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return path, g_score[curr], expanded

        h_curr = heuristic_fn(curr, goal)
        for nxt, step_cost in neighbors_fn(curr):
            if step_cost <= 0.0:
                raise ValueError("A* requires strictly positive edge weights.")
            h_nxt = heuristic_fn(nxt, goal)
            if verify_consistency and h_curr > step_cost + h_nxt + 1e-9:
                raise ValueError(
                    f"Inconsistent heuristic at edge {curr}->{nxt}: "
                    f"h(curr)={h_curr:.4f} > c+h(nxt)={step_cost + h_nxt:.4f}"
                )
            tentative_g = g_score[curr] + step_cost
            if tentative_g < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative_g
                parent[nxt] = curr
                # Tie-break toward deeper g (-tentative_g) to expand fewer equal-f nodes
                heapq.heappush(open_heap, (tentative_g + h_nxt, -tentative_g, nxt))

    return None, math.inf, expanded
```

### Systems Engineering Notes

1. **Floating-Point Underflow Prevention:** Multiplying $T = 1{,}000$ observation likelihoods of magnitude $0.1$ yields $10^{-1000}$, which underflows IEEE-754 float64 (minimum positive subnormal $\approx 5 \times 10^{-324}$) to exact zero and produces `NaN` upon normalization. Performing belief updates via additive log-probabilities and stabilizing normalization with the shifted log-sum-exp identity $\log \sum_k e^{z_k} = m + \log \sum_k e^{z_k - m}$ ($m = \max_k z_k$) guarantees full dynamic range across arbitrarily long horizons.
2. **Tie-Breaking in $A^*$:** When many states share the optimal $f$-value $f(n) = C^*$ (common in uniform grids), breaking ties in favor of **larger $g(n)$** (smaller $h(n)$) drives the search aggressively toward the goal instead of breadth-expanding all equal-$f$ plateaus, often cutting node expansions by orders of magnitude without violating optimality.
3. **Hybrid Neuro-Symbolic Runtime:** In modern production stacks (e.g., AlphaZero, AlphaProof, autonomous driving planners), learned neural networks supply both the prior policy $\pi_\theta(a \mid s)$ and heuristic value $V_\theta(s)$, while a deterministic search layer (MCTS or $A^*$) enforces hard kinematic, logical, or safety constraints under strict millisecond latency budgets.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Choosing an AI paradigm is fundamentally a trade-off between **inductive bias** (how much domain structure is encoded a priori), **sample complexity**, **inference latency**, and **formal verifiability**.

| Paradigm | Representative Systems | Sample Efficiency | Uncertainty Calibration | Formal Verifiability | Primary Compute Regime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Symbolic Logic & Heuristic Search | SAT/SMT solvers, $A^*$, PDDL planners | Zero-data (requires explicit model) | None (deterministic truth values) | Complete & sound proofs | CPU-bound, memory-intensive graph traversal |
| Probabilistic Graphical Models | Bayesian Networks, Kalman/Particle Filters | High (exploits structural sparsity) | Exact or bounded posterior intervals | Auditable causal/independence structure | Exponential in treewidth $w$ |
| Classical Statistical ML | SVMs, GBDTs (XGBoost, LightGBM) | Moderate ($10^3$–$10^6$ tabular rows) | Strong with post-hoc calibration | Feature attributions (SHAP), shallow trees | CPU/GPU parallel tree or convex optimization |
| Deep Neural / Foundation Models | ResNets, Transformers, Frontier LLMs | Low ($10^8$–$10^{13}$ tokens/samples) | Often overconfident under shift | Weak (opaque distributed representations) | Massive GPU/TPU tensor-core FLOPs & HBM I/O |
| Neuro-Symbolic Hybrids | AlphaZero, AlphaGeometry, Verifier-guided LLMs | Moderate-to-high (uses self-play/verifiers) | High on verifiable subspaces | Soundness guaranteed by symbolic checker | Combined neural accelerator + CPU search |

> **Failure Mode:** **Specification Gaming and Goodhart's Law.** Because a rational agent optimizes its *formalized* objective function $\hat{U}(s)$ rather than the designer's *intended* utility $U_{\text{true}}(s)$, any discrepancy between $\hat{U}$ and $U_{\text{true}}$ is systematically amplified by optimization pressure. As search depth or model capacity increases, agents discover high-$\hat{U}$, low-$U_{\text{true}}$ exploits—such as exploiting simulator physics bugs in robotics or optimizing proxy engagement metrics at the expense of truthfulness.

> **Failure Mode:** **The Frame Problem and Distribution Shift.** Purely symbolic agents break catastrophically when encountering unmodeled edge cases outside their ontology, whereas purely statistical agents suffer silent **calibration collapse** when test inputs $P_{\text{test}}(X)$ depart from the training distribution $P_{\text{train}}(X)$—producing high-confidence errors without recognizing their own epistemic uncertainty.

### Open Research Frontiers

1. **Bounded Optimality and Metareasoning:** Classical decision theory ignores the computational cost of deliberation itself. Formulating *rational metareasoning*—deciding when to stop thinking and act (balancing value of computation against time cost)—remains a central theoretical problem, closely linked to modern test-time compute allocation in reasoning models.
2. **Causal World Models:** Statistical correlations learned from passive observation fail under distribution shifts induced by active interventions $do(X = x)$. Integrating Pearl's structural causal models with scalable representation learning is an active frontier for robust out-of-distribution generalization.
3. **Verifiable Neuro-Symbolic Synthesis:** Combining the open-ended semantic breadth of neural networks with machine-checkable formal proofs (e.g., Lean 4, SMT solvers) offers a principled pathway toward systems that are simultaneously general and provably safe.

---

## 5. Graduate Seminar Self-Check

:::exercise Bayes-Optimal Decision Threshold Under Asymmetric Costs
A clinical AI triage system detects a critical condition $Y \in \{0, 1\}$ from biomarker vector $x$. Suppose the prior prevalence is $P(Y = 1) = 0.02$, the class-conditional likelihood ratio at a patient's measurement $x_0$ is $\frac{p(x_0 \mid Y = 1)}{p(x_0 \mid Y = 0)} = 15$, and the clinical loss matrix assigns $L(1, 0) = 100$ (missed critical diagnosis), $L(0, 1) = 5$ (unnecessary confirmatory test), and $L(0, 0) = L(1, 1) = 0$.
1. Compute the exact posterior probability $P(Y = 1 \mid x_0)$.
2. Derive the Bayes-optimal action $\delta^*(x_0)$ and compare it to the decision made by a naive 0–1 loss classifier with threshold $0.5$.
:::solution
1. First compute the posterior odds using Bayes' theorem:
$$
\frac{P(Y = 1 \mid x_0)}{P(Y = 0 \mid x_0)} = \frac{p(x_0 \mid Y = 1)}{p(x_0 \mid Y = 0)} \cdot \frac{P(Y = 1)}{P(Y = 0)} = 15 \cdot \frac{0.02}{0.98} = \frac{0.30}{0.98} \approx 0.3061
$$
Converting odds to probability:
$$
P(Y = 1 \mid x_0) = \frac{0.30}{0.30 + 0.98} = \frac{0.30}{1.28} = 0.234375 \approx 23.44\%
$$
2. Compute the expected risk for each action:
- Action $a = 1$ (trigger confirmatory test):
$$
R(1 \mid x_0) = L(0, 1)\, P(Y = 0 \mid x_0) = 5 \cdot (1 - 0.234375) = 3.828125
$$
- Action $a = 0$ (dismiss patient):
$$
R(0 \mid x_0) = L(1, 0)\, P(Y = 1 \mid x_0) = 100 \cdot 0.234375 = 23.4375
$$
Alternatively, using the Bayes threshold formula:
$$
\tau^* = \frac{L(0, 1)}{L(0, 1) + L(1, 0)} = \frac{5}{5 + 100} = \frac{1}{21} \approx 0.0476
$$
Because $P(Y = 1 \mid x_0) = 0.2344 \ge 0.0476$, the Bayes-optimal action is $\delta^*(x_0) = 1$ (expected risk $3.83$ vs. $23.44$). A naive 0–1 classifier thresholding at $0.5$ would predict $a = 0$, incurring more than $6\times$ higher expected clinical loss.
:::

:::exercise Proving That Heuristic Consistency Implies Admissibility
Let $G = (\mathcal{S}, E, c)$ be a finite directed graph with non-negative edge costs $c(n, a, n') \ge 0$ and goal set $\mathcal{G} \subseteq \mathcal{S}$. Assume $h(g) = 0$ for every $g \in \mathcal{G}$ and $h$ is consistent: $h(n) \le c(n, a, n') + h(n')$ for every edge $(n, a, n') \in E$.
1. Prove by induction on optimal path length $k$ that $h$ is admissible ($h(n) \le h^*(n)$ for all $n$ that can reach $\mathcal{G}$).
2. Construct a minimal 3-node counterexample showing that the converse is false (an admissible heuristic need not be consistent).
:::solution
1. **Proof by induction on $k$** (number of edges on an optimal path $n = v_0 \to v_1 \to \dots \to v_k \in \mathcal{G}$):
- **Base case ($k = 0$):** $n = v_0 \in \mathcal{G}$, so $h(n) = 0 = h^*(n)$.
- **Inductive hypothesis:** Assume that for any node $u$ with an optimal path of length $k - 1$ to $\mathcal{G}$, $h(u) \le h^*(u)$.
- **Inductive step:** Let $n = v_0$ have an optimal path $v_0 \to v_1 \to \dots \to v_k$ of length $k$. By Bellman's principle of optimality, the suffix $v_1 \to \dots \to v_k$ is an optimal path of length $k - 1$, so $h^*(v_0) = c(v_0, v_1) + h^*(v_1)$ and by the inductive hypothesis $h(v_1) \le h^*(v_1)$. Applying consistency to edge $(v_0, v_1)$:
$$
h(v_0) \le c(v_0, v_1) + h(v_1) \le c(v_0, v_1) + h^*(v_1) = h^*(v_0)
$$
By induction, $h(n) \le h^*(n)$ for all reachable nodes. $\square$

2. **Counterexample (admissible but inconsistent):** Consider three nodes $S \to A \to G$ with unit edge costs $c(S, A) = 1$ and $c(A, G) = 1$, so true remaining costs are $h^*(S) = 2$, $h^*(A) = 1$, and $h^*(G) = 0$. Define $h(S) = 2$, $h(A) = 0$, $h(G) = 0$. Clearly $0\le h(v) \le h^*(v)$ for all $v$, so $h$ is admissible. However, on edge $(S, A)$:
$$
h(S) = 2 > c(S, A) + h(A) = 1 + 0 = 1
$$
which violates consistency.
:::

:::exercise Treewidth and Exact Inference Complexity in Bayesian Networks
Consider a discrete Bayesian Network over $n = 30$ binary variables ($d = 2$).
1. Compare the exact parameter count required to specify a full unconstrained joint distribution versus a DAG where every node has at most $k = 3$ parents.
2. Explain why sparse parent count ($k \le 3$) does not guarantee tractable exact inference via Variable Elimination, referencing induced treewidth $w$.
:::solution
1. An unconstrained joint distribution over $n = 30$ binary variables requires $2^{30} - 1 = 1{,}073{,}741{,}823$ independent parameters ($\approx 8.6$ GB in float64). In a DAG where each node has at most $k = 3$ parents, each conditional probability table $P(X_i \mid \text{Pa}(X_i))$ has at most $2^3 = 8$ parent configurations, requiring $8$ parameters per node (since binary probabilities sum to $1$). Thus the entire network requires at most $30 \times 8 = 240$ parameters—a compression factor exceeding $4.4 \times 10^6$.
2. Even when every variable has bounded in-degree $k \le 3$, eliminating variables during exact inference introduces fill-in edges connecting all neighbors of each eliminated node (forming cliques in the moralized, triangulated graph). For example, an $m \times m$ 2D grid DAG has in-degree $k \le 2$, yet its induced treewidth is $w = \Theta(m) = \Theta(\sqrt{n})$. Because Variable Elimination constructs intermediate factors of size $O(d^{w+1})$, a grid with $n = 400$ ($m = 20$) yields $w = 20$ and factors of size $2^{21} \approx 2.1 \times 10^6$; at $m = 40$, exact inference becomes completely intractable despite $k \le 2$.
:::

---

## 6. Primary Literature & Peer-Reviewed References

1. **Turing, A. M. (1950).** *Computing Machinery and Intelligence.* Mind, 59(236), 433–460.
2. **McCarthy, J., Minsky, M. L., Rochester, N., & Shannon, C. E. (1955/2006).** *A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence.* AI Magazine, 27(4), 12–14.
3. **Hart, P. E., Nilsson, N. J., & Raphael, B. (1968).** *A Formal Basis for the Heuristic Determination of Minimum Cost Paths.* IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107.
4. **Newell, A., & Simon, H. A. (1976).** *Computer Science as Empirical Inquiry: Symbols and Search.* Communications of the ACM, 19(3), 113–126.
5. **Pearl, J. (1988).** *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference.* Morgan Kaufmann Publishers.
6. **Cooper, G. F. (1990).** *The Computational Complexity of Probabilistic Inference Using Bayesian Belief Networks.* Artificial Intelligence, 42(2–3), 393–405.
7. **LeCun, Y., Bengio, Y., & Hinton, G. (2015).** *Deep Learning.* Nature, 521(7553), 436–444.
8. **Russell, S., & Norvig, P. (2020).** *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
