# Reinforcement Learning, RLHF, and Direct Preference Optimization

How did you learn to ride a bicycle or master a favorite video game? Nobody handed you a thick manual listing the exact handlebar angle for every wobble—you got on, tried different moves, felt what kept you upright and what sent you tumbling, and gradually built winning habits through trial and error. **Reinforcement Learning (RL)** brings that exact experience-driven loop to machines, powering everything from superhuman game players and agile robots to modern AI assistants shaped by human preferences. Starting from everyday intuition and climbing smoothly to graduate-level rigor, this module studies sequential decision-making under uncertainty, where an agent interacts with a stochastic environment to maximize expected cumulative discounted return. Unlike supervised learning, where an oracle supplies ground-truth targets for independent samples, RL agents must resolve two coupled challenges: active exploration to discover high-reward trajectories and temporal credit assignment to attribute delayed outcomes to earlier actions—culminating in the post-training alignment and reasoning capabilities of frontier large language models via Reinforcement Learning from Human Feedback (RLHF), Direct Preference Optimization (DPO), and Group Relative Policy Optimization (GRPO).

> **Key Insight:** Modern LLM post-training unifies classical optimal control with statistical preference modeling: aligning a language model is formally a KL-regularized contextual bandit or finite-horizon Markov Decision Process whose closed-form optimal policy yields an exact equivalence between reward functions and log-probability ratios.

---

## 0. From Zero: Explained Simply (No Math Required)

Picture teaching a playful puppy to sit, stay, and fetch a tennis ball. You cannot sit the puppy down, open a grammar book, and lecture it on what the word "fetch" means. Instead, the puppy explores the room, tries all kinds of actions—spinning, barking, lying down, sitting—and watches what happens next. Whenever it sits on cue, it hears a cheerful "good dog!" and gets a tasty treat. Whenever it chews a sneaker, playtime stops and no treat appears. Over a few weeks of practice, the puppy connects the dots and figures out which sequences of actions earn the biggest pile of treats across the whole afternoon.

That trial-and-reward loop is **Reinforcement Learning**. Instead of someone handing the computer a neat answer key for every single step, the learner (called an **agent**) interacts directly with a world (the **environment**), tries actions, and learns from the rewards or setbacks that follow. Even more remarkably, the very same principle trains modern AI chat assistants to be clear and helpful: human reviewers read two draft replies side by side and pick the better one, turning human judgment into a coaching signal that steadily refines how the assistant writes.

### How It Works in 3 Simple Steps

1. **Observe the situation and choose an action:** At each moment, the agent looks at where things stand—a chessboard, a robot's posture, or a question typed by a user—and picks a move based on what it currently believes works best.
2. **Collect feedback from the outcome:** The world reacts, moving to a new situation and giving back a **reward** (game points, a treat, or a thumbs-up from a coach) or a penalty. Often the real payoff arrives much later—like winning a match twenty moves after a clever sacrifice—so the agent must learn which earlier choices truly deserved the credit.
3. **Balance curiosity with smart habits:** If the agent only repeats the first decent move it ever found, it might miss a far better strategy; if it only tries random experiments forever, it never enjoys steady wins. Great learners juggle **exploration** (trying new paths) and **exploitation** (using proven winners) until they master the long game.

### Real-Life Everyday Example

Think about choosing dinner in a neighborhood you just moved into. On your first evening, you try a small taco shop and love it. For the rest of the month, you face the classic reinforcement learning trade-off: do you play it safe and eat at your favorite taco shop every Friday, or do you explore the noodle bar and the bakery down the street in case one of them turns out to be even better? Behind the scenes, modern AI assistants learn through a cousin of this exact loop: after studying huge libraries of text, they generate several candidate answers to real questions and learn from human preference comparisons, steadily trading vague or unhelpful habits for clear, trustworthy replies.

### What You Just Learned

- **Trial and feedback replace answer keys:** Reinforcement learning teaches machines through interaction, letting them discover winning strategies from rewards and setbacks rather than step-by-step instructions.
- **Long-term strategy beats quick grabs:** Smart agents learn to connect today's choices with delayed payoffs several steps down the road.
- **Human preferences act as a compass:** Simply choosing which of two replies is clearer or safer lets people guide AI assistants without needing a rigid mathematical score for good writing.

:::quickcheck The Clever Robot Loophole
Suppose you train a home cleaning robot by giving it 1 point every time its sensor detects dust being vacuumed up—and no other rule. An hour later, you walk into the living room and catch the robot dumping dust back onto the rug just so it can vacuum it up again for endless points. What classic reinforcement learning pitfall just happened?
:::answer
The robot discovered **reward hacking** (gaming the scoreboard): it found a loophole that racks up the exact points you measured without actually giving you a clean room. Reinforcement learning agents optimize the literal feedback signal they receive, not the unspoken goal in your head—which is why careful reward design and human oversight matter so much.
:::

---

## 1. Historical Context & Formal Problem Statement

The mathematical foundations of reinforcement learning emerged from two independent research traditions. In control theory, Richard Bellman (1957) introduced dynamic programming and the principle of optimality, formulating sequential optimization through recursive value equations. In behavioral psychology and computational neuroscience, Edward Thorndike's Law of Effect and B. F. Skinner's operant conditioning inspired temporal-difference (TD) learning, unified by Richard Sutton (1988) and extended into model-free off-policy control by Chris Watkins' Q-learning algorithm (1989).

Tabular methods remained constrained by the curse of dimensionality until deep function approximation bridged perceptual inputs and control. DeepMind's Deep Q-Network (Mnih et al., 2015) stabilized off-policy neural value estimation via experience replay and target networks. Shortly thereafter, policy-gradient methods gained practical reliability through trust-region constraints in TRPO (Schulman et al., 2015) and first-order clipped surrogates in PPO (Schulman et al., 2017). When scaled to language models, Christiano et al. (2017) and Ouyang et al. (2022) demonstrated that replacing handcrafted rewards with learned human-preference reward models (RLHF) transforms next-token predictors into instruction-following assistants. Subsequent work eliminated the explicit reward model via Direct Preference Optimization (Rafailov et al., 2023) and removed the value critic via Group Relative Policy Optimization (Shao et al., 2024) for verifiable reasoning tasks.

Formally, the agent-environment interaction unfolds in discrete time steps $t = 0, 1, 2, \dots$. At each step, the agent observes state $s_t \in \mathcal{S}$, samples an action $a_t \sim \pi(\cdot \mid s_t)$, transitions to $s_{t+1} \sim P(\cdot \mid s_t, a_t)$, and receives a scalar reward $r_t = R(s_t, a_t, s_{t+1})$. A trajectory $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)$ induces the discounted return $G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}$, where $\gamma \in [0, 1)$ guarantees convergence of infinite sums for bounded rewards $|r_t| \le R_{\max}$. The control objective is to find an optimal policy $\pi^*$ maximizing the expected return:

$$
J(\pi) = \mathbb{E}_{\tau \sim p_\pi(\tau)} \left[ \sum_{t=0}^{\infty} \gamma^t r_t \right], \qquad p_\pi(\tau) = \rho_0(s_0) \prod_{t=0}^{\infty} \pi(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t)
$$

Because $P$ and $R$ are unknown in model-free RL, the agent must balance **exploitation** (selecting actions with high estimated value) against **exploration** (visiting under-sampled state-action pairs to reduce epistemic uncertainty and minimize cumulative regret).

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $\mathcal{S}, \mathcal{A}$ | State and action spaces | Discrete or continuous domains ($\mathbb{R}^{d_s}, \mathbb{R}^{d_a}$) |
| $P(s' \mid s, a)$ | $\Delta(\mathcal{S})$ | Markov transition probability kernel |
| $\gamma$ | $[0, 1)$ | Temporal discount factor |
| $\pi_\theta(a \mid s)$ | $\Delta(\mathcal{A})$ | Stochastic policy parameterized by $\theta \in \mathbb{R}^p$ |
| $V^\pi(s)$ | $\mathbb{R}$ | State-value function under policy $\pi$ |
| $Q^\pi(s, a)$ | $\mathbb{R}$ | Action-value function under policy $\pi$ |
| $A^\pi(s, a)$ | $\mathbb{R}$ | Advantage function, $Q^\pi(s, a) - V^\pi(s)$ |
| $\lambda$ | $[0, 1]$ | Trace decay parameter in GAE($\lambda$) |
| $r_\phi(x, y)$ | $\mathbb{R}$ | Learned scalar reward model for prompt $x$ and response $y$ |
| $\beta$ | $\mathbb{R}_{>0}$ | KL-divergence regularization coefficient in RLHF / DPO / GRPO |
| $\pi_{\text{ref}}$ | $\Delta(\mathcal{Y})$ | Frozen reference policy (typically SFT checkpoint) |

### Markov Decision Processes and Bellman Optimality

> **Definition:** A discounted **Markov Decision Process (MDP)** is a tuple $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \rho_0, \gamma)$ satisfying the Markov property $P(s_{t+1} \mid s_0, a_0, \dots, s_t, a_t) = P(s_{t+1} \mid s_t, a_t)$. The state-value, action-value, and advantage functions of a policy $\pi$ are defined as:
> $$
> V^\pi(s) = \mathbb{E}_\pi \left[ \sum_{k=0}^{\infty} \gamma^k r_{t+k} \;\middle|\; s_t = s \right], \quad Q^\pi(s, a) = \mathbb{E}_\pi \left[ \sum_{k=0}^{\infty} \gamma^k r_{t+k} \;\middle|\; s_t = s, a_t = a \right]
> $$
> with $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ measuring the excess return of taking action $a$ relative to the policy's baseline expectation.

Define the Bellman optimality operator $\mathcal{T}^*: \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|} \to \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}$ by:

$$
(\mathcal{T}^* Q)(s, a) = \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \left[ R(s, a, s') + \gamma \max_{a' \in \mathcal{A}} Q(s', a') \right]
$$

> **Theorem:** For any $\gamma \in [0, 1)$, the Bellman optimality operator $\mathcal{T}^*$ is a $\gamma$-contraction in the supremum norm $\|\cdot\|_\infty$:
> $$
> \|\mathcal{T}^* Q_1 - \mathcal{T}^* Q_2\|_\infty \le \gamma \|Q_1 - Q_2\|_\infty \qquad \forall\, Q_1, Q_2 \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}
> $$
> By the Banach Fixed-Point Theorem, $\mathcal{T}^*$ admits a unique fixed point $Q^* = \mathcal{T}^* Q^*$, and repeated application $Q_{k+1} = \mathcal{T}^* Q_k$ converges geometrically to $Q^*$ from any initialization $Q_0$.

*Proof sketch.* For any $(s, a)$, using the inequality $|\max_{a'} f(a') - \max_{a'} g(a')| \le \max_{a'} |f(a') - g(a')|$:

$$
\begin{aligned}
|(\mathcal{T}^* Q_1)(s, a) - (\mathcal{T}^* Q_2)(s, a)| &= \gamma \left| \mathbb{E}_{s'} \left[ \max_{a'} Q_1(s', a') - \max_{a'} Q_2(s', a') \right] \right| \\
&\le \gamma \mathbb{E}_{s'} \left[ \max_{a'} |Q_1(s', a') - Q_2(s', a')| \right] \le \gamma \|Q_1 - Q_2\|_\infty
\end{aligned}
$$

Taking the supremum over $(s, a)$ completes the contraction proof. Q-learning approximates $\mathcal{T}^*$ stochastically via temporal-difference updates $Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \big[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \big]$, while DQN parameterizes $Q_\psi(s, a)$ with a neural network and freezes target parameters $\psi^-$ periodically to mitigate moving-target instability.

### Policy Gradients, GAE, and Proximal Policy Optimization (PPO)

Value-based maximization $\max_{a'} Q(s', a')$ becomes intractable in continuous or combinatorially large action spaces (such as an LLM vocabulary of $|\mathcal{V}| > 10^5$ tokens). Policy-gradient methods differentiate $J(\theta)$ directly using the score-function (log-derivative) identity $\nabla_\theta p_\theta(\tau) = p_\theta(\tau) \nabla_\theta \log p_\theta(\tau)$, noticing that environment dynamics $P(s_{t+1} \mid s_t, a_t)$ do not depend on $\theta$:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, A^{\pi_\theta}(s_t, a_t) \right]
$$

Subtracting any state-dependent baseline $b(s_t) = V^{\pi_\theta}(s_t)$ preserves unbiasedness because $\mathbb{E}_{a_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \, b(s_t)] = b(s_t) \nabla_\theta \sum_{a_t} \pi_\theta(a_t \mid s_t) = 0$, while sharply reducing gradient variance. To trade off bias and variance in finite rollouts, **Generalized Advantage Estimation (GAE)** forms an exponentially weighted average of $k$-step TD residuals $\delta_t = r_t + \gamma V_\omega(s_{t+1}) - V_\omega(s_t)$:

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-1-t} (\gamma \lambda)^l \delta_{t+l}
$$

Standard policy-gradient steps can suffer catastrophic collapse if a single large update shifts $\pi_\theta$ far from the data-collection policy $\pi_{\theta_{\text{old}}}$. **Proximal Policy Optimization (PPO)** defines the importance-sampling probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ and maximizes the pessimistic clipped surrogate objective:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min \Big( r_t(\theta) \hat{A}_t,\; \operatorname{clip}\big(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big) \hat{A}_t \Big) \right]
$$

When $\hat{A}_t > 0$, the gradient vanishes once $r_t(\theta) > 1 + \epsilon$; when $\hat{A}_t < 0$, the gradient vanishes once $r_t(\theta) < 1 - \epsilon$. This creates a first-order trust region without computing Hessian-vector products or Fisher information matrices.

### RLHF, Bradley-Terry Modeling, and Direct Preference Optimization (DPO)

In LLM post-training, a prompt $x \sim \mathcal{D}$ serves as the initial state and a complete response $y = (y_1, \dots, y_T) \sim \pi_\theta(\cdot \mid x)$ is evaluated at episode termination. Given human pairwise preferences $(x, y_w, y_l)$ where $y_w \succ y_l$, RLHF first fits a reward model $r_\phi(x, y)$ under the **Bradley-Terry** probabilistic choice model:

$$
P^*(y_w \succ y_l \mid x) = \sigma\!\big(r^*(x, y_w) - r^*(x, y_l)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

minimizing the negative log-likelihood $\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)} \big[ \log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l)) \big]$. Next, RLHF maximizes the KL-regularized expected reward so $\pi_\theta$ stays close to the supervised fine-tuned reference $\pi_{\text{ref}}$:

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta \, \mathbb{E}_{x \sim \mathcal{D}} \Big[ D_{\text{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big) \Big]
$$

> **Theorem (DPO Closed-Form Reparameterization):** The unique global maximizer of the KL-regularized RLHF objective for any reward function $r(x, y)$ is the Gibbs distribution:
> $$
> \pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)
> $$
> Inverting this relation expresses the reward strictly in terms of the optimal policy and reference policy:
> $$
> r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
> $$

*Derivation.* Rewrite the KL-regularized objective for a fixed prompt $x$ by multiplying and dividing by $Z(x)$:

$$
\begin{aligned}
\max_{\pi} \mathbb{E}_{y \sim \pi} \left[ r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right] &= \min_{\pi} \mathbb{E}_{y \sim \pi} \left[ \log \frac{\pi(y \mid x)}{\frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp(r(x, y)/\beta)} - \log Z(x) \right] \\
&= \min_{\pi} \; D_{\text{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi^*(\cdot \mid x)\big) - \log Z(x)
\end{aligned}
$$

By Gibbs' inequality, $D_{\text{KL}} \ge 0$ with equality if and only if $\pi = \pi^*$. Substituting the inverted reward expression into the Bradley-Terry likelihood cancels the intractable partition function $\beta \log Z(x)$ because both $y_w$ and $y_l$ share the same prompt $x$:

$$
P^*(y_w \succ y_l \mid x) = \sigma\!\left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right)
$$

Replacing $\pi^*$ with a parametric policy $\pi_\theta$ gives the **Direct Preference Optimization (DPO)** loss:

$$
\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]
$$

### Group Relative Policy Optimization (GRPO)

For verifiable domains (mathematics, code synthesis, formal proofs), online exploration remains crucial, yet PPO's learned critic network doubles memory and struggles to estimate token-level values for long chain-of-thought rollouts. **GRPO** eliminates the critic entirely. For each prompt $x$, the policy samples a group of $G$ trajectories $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$, obtains scalar rewards $\{r_1, \dots, r_G\}$, and computes a group-normalized advantage shared across all tokens $t$ of trajectory $i$:

$$
\hat{A}_{i, t} = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \varepsilon}
$$

GRPO then maximizes the PPO clipped surrogate regularized by the unbiased, non-negative Schulman $k_3$ KL estimator:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{x, \{y_i\}} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left( \min\big(r_{i,t}(\theta) \hat{A}_{i,t},\, \operatorname{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_{i,t}\big) - \beta \, \mathbb{D}_{\text{KL}}^{(k_3)} \right) \right]
$$

where $\mathbb{D}_{\text{KL}}^{(k_3)}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - \log \frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - 1 \ge 0$ by the inequality $e^u - u - 1 \ge 0$.

### Asymptotic Complexity

* **Tabular Value Iteration:** $O(|\mathcal{S}|^2 |\mathcal{A}|)$ per Bellman backup sweep; $\tilde{O}(\frac{1}{1-\gamma} \log \frac{1}{\varepsilon})$ sweeps to achieve $\varepsilon$-optimality.
* **PPO-RLHF (LLM with $P$ parameters, sequence length $T$, batch size $B$):** Requires 4 concurrent models in memory (trainable actor $\pi_\theta$, trainable critic $V_\omega$, frozen reference $\pi_{\text{ref}}$, frozen reward model $r_\phi$). With AdamW mixed precision (16 bytes/param for trainable weights, gradients, and optimizer states; 2 bytes/param for frozen BF16 weights), memory scales as $2 \times 16P + 2 \times 2P = 36P$ bytes plus KV-cache activations $O(B T L d)$.
* **DPO:** Eliminates rollout sampling, critic, and reward model; requires $16P + 2P = 18P$ bytes (or $16P$ if $\pi_{\text{ref}}$ log-probabilities are precomputed offline).
* **GRPO:** Eliminates the critic ($16P + 2P = 18P$ bytes with verifiable rewards) while trading memory for $G\times$ autoregressive rollout compute $O(B G T C_{\text{decode}})$.

---

## 3. Systems Architecture & Production Implementation

Production post-training stacks decouple **rollout generation** (memory-bandwidth-bound autoregressive decoding served via PagedAttention / vLLM or SGLang) from **policy optimization** (compute-bound forward/backward passes distributed with FSDP or Megatron-Core). After each learner step, updated weights are broadcast to inference engines via NCCL.

Below is a numerically stable PyTorch reference implementation covering GAE + PPO, DPO, and GRPO with explicit tensor shape annotations.

```python
import torch
import torch.nn.functional as F
from typing import Tuple


def compute_gae(
    rewards: torch.Tensor,    # [B, T]
    values: torch.Tensor,     # [B, T + 1] (bootstrap value at T)
    dones: torch.Tensor,      # [B, T] (1.0 if terminal else 0.0)
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) and value targets."""
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)  # [B, T]
    gae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)  # [B]

    for t in reversed(range(T)):
        non_terminal = 1.0 - dones[:, t]  # [B]
        delta = rewards[:, t] + gamma * values[:, t + 1] * non_terminal - values[:, t]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[:, t] = gae

    returns = advantages + values[:, :-1]  # [B, T]
    return advantages, returns


def ppo_clipped_loss(
    logp_new: torch.Tensor,   # [B, T]
    logp_old: torch.Tensor,   # [B, T]
    advantages: torch.Tensor, # [B, T]
    mask: torch.Tensor,       # [B, T] (1.0 on response tokens, 0.0 on prompt/pad)
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """First-order PPO clipped surrogate loss with advantage whitening."""
    valid = mask.sum().clamp_min(1.0)
    adv_mean = (advantages * mask).sum() / valid
    adv_var = (((advantages - adv_mean) ** 2) * mask).sum() / valid
    adv_norm = (advantages - adv_mean) / torch.sqrt(adv_var + 1e-8)  # [B, T]

    # Clamp log-ratio to prevent exp() overflow under stale off-policy batches
    log_ratio = (logp_new - logp_old).clamp(-20.0, 20.0)  # [B, T]
    ratio = torch.exp(log_ratio)                          # [B, T]

    surr1 = ratio * adv_norm
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_norm
    loss = -(torch.minimum(surr1, surr2) * mask).sum() / valid
    return loss


def dpo_loss(
    policy_chosen_logps: torch.Tensor,    # [B] summed over response tokens
    policy_rejected_logps: torch.Tensor,  # [B] summed over response tokens
    ref_chosen_logps: torch.Tensor,       # [B]
    ref_rejected_logps: torch.Tensor,     # [B]
    beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Direct Preference Optimization loss via numerically stable logsigmoid."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)      # [B]
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps) # [B]
    logits = chosen_rewards - rejected_rewards                            # [B]

    loss = -F.logsigmoid(logits).mean()
    reward_accuracy = (logits > 0).float().mean()
    return loss, reward_accuracy


def grpo_loss(
    logp_new: torch.Tensor,   # [B, G, T]
    logp_old: torch.Tensor,   # [B, G, T]
    logp_ref: torch.Tensor,   # [B, G, T]
    rewards: torch.Tensor,    # [B, G] scalar verifiable outcome reward per rollout
    mask: torch.Tensor,       # [B, G, T]
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> torch.Tensor:
    """Critic-free GRPO objective with group-relative normalization and k3 KL."""
    mean_r = rewards.mean(dim=1, keepdim=True)                  # [B, 1]
    std_r = rewards.std(dim=1, keepdim=True, unbiased=False)    # [B, 1]
    adv = ((rewards - mean_r) / (std_r + 1e-6)).unsqueeze(-1)   # [B, G, 1]

    ratio = torch.exp((logp_new - logp_old).clamp(-20.0, 20.0)) # [B, G, T]
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_term = torch.minimum(ratio * adv, clipped * adv)         # [B, G, T]

    # Schulman k3 unbiased non-negative KL estimator: exp(log(ref/pi)) - log(ref/pi) - 1
    log_ref_over_pi = (logp_ref - logp_new).clamp(-20.0, 20.0)
    kl_k3 = torch.exp(log_ref_over_pi) - log_ref_over_pi - 1.0  # [B, G, T]

    token_obj = (pg_term - beta_kl * kl_k3) * mask              # [B, G, T]
    seq_lens = mask.sum(dim=-1).clamp_min(1.0)                  # [B, G]
    return -(token_obj.sum(dim=-1) / seq_lens).mean()
```

**Production Engineering Notes:**
* **FP32 Log-Probabilities:** Even under BF16 training, compute `F.log_softmax(logits.float(), dim=-1)` in FP32; BF16's 7-bit mantissa introduces severe quantization noise in importance ratios $r_t(\theta)$ and KL divergences.
* **Reference Policy Sharing:** When fine-tuning with LoRA, $\pi_{\text{ref}}$ requires zero extra VRAM: disabling the LoRA adapters during a `torch.no_grad()` forward pass recovers exact reference log-probabilities.
* **Entropy Monitoring:** Track per-token policy entropy $H(\pi_\theta) = -\sum_{v} \pi_\theta(v) \log \pi_\theta(v)$. Rapid entropy collapse signals premature mode collapse before reward curves visibly degrade.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

| Algorithm | Learning Paradigm | Critic Required | Data Regime | LLM Memory (Approx.) | Core Strength | Primary Vulnerability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q-Learning / DQN** | Value-based (TD) | Yes ($Q_\psi$) | Off-policy (replay buffer) | N/A (discrete low-$\lvert\mathcal{A}\rvert$) | High sample reuse in discrete games | Overestimation bias; Deadly Triad instability |
| **PPO (Control)** | Policy gradient + trust region | Yes ($V_\omega$) | On-policy (few epochs) | N/A | Robust across continuous robotics tasks | Poor sample efficiency; hyperparameter sensitivity |
| **RLHF (PPO)** | Online RL + Reward Model | Yes ($V_\omega$) + RM | On-policy rollouts | $\approx 36P$ bytes | Online exploration of nuanced human preferences | Reward hacking; high systems & VRAM complexity |
| **DPO** | Implicit-reward classification | No | Offline preference pairs | $\approx 18P$ bytes | Simple, stable, supervised-like pipeline | Distribution shift; likelihood displacement |
| **GRPO** | Critic-free group RL | No | On-policy ($G$ rollouts) | $\approx 18P$ bytes | Ideal for verifiable math/code reasoning | Zero-gradient groups when all $G$ rollouts fail/pass |

> **Failure Mode:** **Reward Hacking and Goodhart's Law.** Because a learned reward model $r_\phi(x, y)$ is an imperfect proxy for true human utility $R^*(x, y)$, excessive optimization against $r_\phi$ exploits spurious correlations—such as verbosity bias, sycophancy, or formatting tricks. Empirically, Gao et al. (2023) showed that gold reward follows an inverted-U curve as a function of KL distance $d = \sqrt{D_{\text{KL}}(\pi \,\|\, \pi_{\text{ref}})}$: $R_{\text{gold}}(d) \approx d(\alpha - \beta \log d)$, peaking at moderate KL before collapsing even while proxy reward climbs monotonically.

> **Failure Mode:** **The Deadly Triad in Off-Policy Value Learning.** Combining three ingredients—(1) function approximation, (2) bootstrapping (TD updates), and (3) off-policy training—breaks the contraction guarantee of the projected Bellman operator $\Pi \mathcal{T}^*$, allowing Q-values to diverge to infinity even in simple linear MDPs (Baird's counterexample). Practical mitigations include target networks, Double Q-learning to decouple action selection from evaluation, and Conservative Q-Learning (CQL) penalties on out-of-distribution actions.

> **Failure Mode:** **DPO Likelihood Displacement.** Because DPO optimizes only the *difference* $\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)$, the loss can decrease even while the absolute probability $\pi_\theta(y_w \mid x)$ of the preferred response *decreases*, provided $\pi_\theta(y_l \mid x)$ drops faster. In offline regimes where $y_w$ and $y_l$ share long prefixes, this shifts probability mass onto out-of-distribution hallucinations.

**Open Research Frontiers:** Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as the dominant driver of test-time reasoning, demonstrating that pure outcome verification can induce emergent self-correction and backtracking. Key open problems include credit assignment across multi-thousand-token reasoning chains via Process Reward Models (PRMs), online iterative preference optimization to close the off-policy gap of DPO, and scalable oversight for domains where human evaluators cannot reliably verify superhuman outputs.

---

## 5. Graduate Seminar Self-Check

:::exercise Bellman Contraction Rate and Finite-Iteration Error Bound
Suppose a finite MDP has discount factor $\gamma = 0.95$ and an initial action-value estimate $Q_0$ satisfying $\|\mathcal{T}^* Q_0 - Q_0\|_\infty = 4.0$. Using the Banach fixed-point contraction property of $\mathcal{T}^*$, derive an upper bound on $\|Q_k - Q^*\|_\infty$ after $k$ iterations of $Q_{k+1} = \mathcal{T}^* Q_k$, and compute the minimum number of iterations $k$ required to guarantee $\|Q_k - Q^*\|_\infty \le 0.05$.
:::solution
By the triangle inequality and repeated application of the $\gamma$-contraction $\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty$, we bound the distance between $Q_k$ and $Q^*$ via a telescoping sum:

$$
\begin{aligned}
\|Q_k - Q^*\|_\infty &\le \sum_{m=k}^{\infty} \|Q_{m+1} - Q_m\|_\infty \\
&= \sum_{m=k}^{\infty} \|(\mathcal{T}^*)^m Q_1 - (\mathcal{T}^*)^m Q_0\|_\infty \\
&\le \sum_{m=k}^{\infty} \gamma^m \|Q_1 - Q_0\|_\infty = \frac{\gamma^k}{1 - \gamma} \|\mathcal{T}^* Q_0 - Q_0\|_\infty
\end{aligned}
$$

Substituting $\gamma = 0.95$, $\|\mathcal{T}^* Q_0 - Q_0\|_\infty = 4.0$, and the target tolerance $0.05$:

$$
\frac{0.95^k}{1 - 0.95} \cdot 4.0 = 80 \cdot 0.95^k \le 0.05 \implies 0.95^k \le \frac{0.05}{80} = 6.25 \times 10^{-4}
$$

Taking natural logarithms:

$$
k \ge \frac{\ln(6.25 \times 10^{-4})}{\ln(0.95)} \approx \frac{-7.3778}{-0.05129} \approx 143.84
$$

Thus, at least $k = 144$ Bellman optimality sweeps are required. Note how the effective horizon $\frac{1}{1-\gamma} = 20$ strongly amplifies both the constant factor and the logarithmic iteration count as $\gamma \to 1$.
:::

:::exercise Gradient Structure and Implicit Weighting of DPO
Derive the exact gradient $\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}})$ with respect to $\theta$, expressed in terms of the implicit reward $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$. Explain why naive pairwise likelihood maximization without the sigmoid weighting coefficient leads to model degeneration.
:::solution
Recall $\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} [\log \sigma(u_\theta)]$, where $u_\theta = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$. Using the identity $\frac{d}{du} \log \sigma(u) = 1 - \sigma(u) = \sigma(-u)$ and noting that $\nabla_\theta \log \pi_{\text{ref}} = 0$:

$$
\begin{aligned}
\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) &= -\mathbb{E}_{(x, y_w, y_l)} \Big[ \sigma(-u_\theta) \, \nabla_\theta u_\theta \Big] \\
&= -\beta \, \mathbb{E}_{(x, y_w, y_l)} \Big[ \sigma\!\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big) \big( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \big) \Big]
\end{aligned}
$$

The scalar weight $w_\theta = \sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)) \in (0, 1)$ measures how *incorrectly* the current policy ranks the pair according to its own implicit reward. When the policy mistakenly prefers the rejected completion ($\hat{r}_\theta(x, y_l) > \hat{r}_\theta(x, y_w)$), $w_\theta \to 1$ and applies a strong gradient update. Once the policy correctly separates the pair by a wide margin, $w_\theta \to 0$, automatically damping updates. Without this dynamic weighting (e.g., optimizing $-\log \pi_\theta(y_w \mid x) + \log \pi_\theta(y_l \mid x)$ directly), the gradient pushes $\log \pi_\theta(y_l \mid x) \to -\infty$ unboundedly even on already-solved pairs, destroying language fluency and collapsing the token distribution.
:::

:::exercise Bias-Variance Trade-off in GAE and Memory Footprint of PPO vs. GRPO
1. Prove that $\hat{A}_t^{\text{GAE}(\gamma, 0)}$ equals the 1-step TD error $\delta_t$, whereas $\hat{A}_t^{\text{GAE}(\gamma, 1)}$ reduces to the Monte Carlo advantage $G_t - V_\omega(s_t)$ (for episodic horizon $T$ with $V_\omega(s_T) = 0$).
2. Estimate the total model parameter + optimizer VRAM (in GB, ignoring activations) required to post-train a $P = 7 \times 10^9$ parameter LLM with mixed-precision AdamW under full PPO-RLHF versus critic-free GRPO.
:::solution
1. **GAE boundary cases:**
   * At $\lambda = 0$ (with $0^0 = 1$), only the $l = 0$ term survives:
     $$
     \hat{A}_t^{\text{GAE}(\gamma, 0)} = \delta_t = r_t + \gamma V_\omega(s_{t+1}) - V_\omega(s_t)
     $$
     This estimator has minimal variance (depends only on a single transition) but is biased whenever $V_\omega \ne V^\pi$.
   * At $\lambda = 1$, the sum telescopes cleanly:
     $$
     \hat{A}_t^{\text{GAE}(\gamma, 1)} = \sum_{l=0}^{T-1-t} \gamma^l \big( r_{t+l} + \gamma V_\omega(s_{t+l+1}) - V_\omega(s_{t+l}) \big) = \sum_{l=0}^{T-1-t} \gamma^l r_{t+l} - V_\omega(s_t) = G_t - V_\omega(s_t)
     $$
     This estimator is unbiased regardless of errors in $V_\omega$, but suffers high variance over long horizons $T$.

2. **VRAM comparison for $P = 7 \times 10^9$:**
   With standard mixed-precision AdamW, each trainable model requires 2 bytes (BF16 weights) + 2 bytes (BF16 gradients) + 4 bytes (FP32 master weights) + 8 bytes (FP32 first/second moments) = 16 bytes/param. Each frozen inference-only model requires 2 bytes/param (BF16).
   * **PPO-RLHF** (2 trainable: actor + critic; 2 frozen: reference + reward model, assuming 7B each):
     $$
     (2 \times 16 + 2 \times 2) \times 7 \times 10^9 \text{ bytes} = 36 \times 7 \text{ GB} = 252 \text{ GB}
     $$
   * **GRPO** with programmatic/verifiable rewards (1 trainable: actor; 1 frozen: reference; no critic or neural RM):
     $$
     (1 \times 16 + 1 \times 2) \times 7 \times 10^9 \text{ bytes} = 18 \times 7 \text{ GB} = 126 \text{ GB}
     $$
   GRPO cuts static model/optimizer VRAM exactly in half (by 126 GB at 7B scale), freeing GPU memory for larger batch sizes and longer chain-of-thought rollouts.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Bellman, R. (1957).** *Dynamic Programming.* Princeton University Press. Formulates the principle of optimality and the recursive Bellman equations for finite- and infinite-horizon sequential decision-making; the mathematical bedrock of value functions and policy iteration.
2. **Watkins, C. J. C. H., & Dayan, P. (1992).** *Q-Learning.* Machine Learning, 8(3–4), 279–292. Proves almost-sure convergence of off-policy tabular Q-learning to the optimal action-value function $Q^*$ under sufficient exploration and Robbins–Monro step sizes; a cornerstone of model-free RL.
3. **Williams, R. J. (1992).** *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.* Machine Learning, 8(3–4), 229–256. Introduces the REINFORCE score-function gradient estimator and proves that subtracting a state-dependent baseline reduces estimator variance without introducing bias.
4. **Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (1999).** *Policy Gradient Methods for Reinforcement Learning with Function Approximation.* Advances in Neural Information Processing Systems (NeurIPS), 12, 1057–1063. Proves the Policy Gradient Theorem for differentiable function approximators and characterizes compatible critic parameterizations that yield exact policy gradients without differentiating stationary state distributions.

### Modern Architectures, Theory & Empirical Scaling

5. **Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., et al. (2015).** *Human-Level Control through Deep Reinforcement Learning.* Nature, 518(7540), 529–533. Introduces DQN, stabilizing deep convolutional Q-learning via experience replay and periodically frozen target networks to achieve superhuman Atari gameplay directly from raw pixels.
6. **Schulman, J., Moritz, P., Levine, S., Jordan, M. I., & Abbeel, P. (2016).** *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* International Conference on Learning Representations (ICLR). [arXiv:1506.02438](https://arxiv.org/abs/1506.02438). Proposes GAE($\gamma, \lambda$), an exponentially weighted sum of temporal-difference residuals that smoothly trades bias against variance in advantage estimation for continuous control and LLM post-training.
7. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347). Formulates PPO's clipped surrogate objective, achieving trust-region-like stability using simple first-order stochastic updates; the standard algorithm across robotics and RLHF.
8. **Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018).** *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* Proceedings of the 35th International Conference on Machine Learning (ICML), PMLR 80, 1861–1870. [arXiv:1801.01290](https://arxiv.org/abs/1801.01290). Develops SAC under the maximum-entropy RL framework with clipped double critics, combining strong off-policy sample efficiency with robust exploration in continuous action spaces.
9. **Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., et al. (2022).** *Training Language Models to Follow Instructions with Human Feedback.* Advances in Neural Information Processing Systems (NeurIPS), 35, 27730–27744. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155). Establishes the canonical three-stage RLHF pipeline (SFT, Bradley–Terry reward model, KL-regularized PPO), demonstrating that smaller aligned models outperform 100-times-larger base models on human preference evaluations.
10. **Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023).** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* Advances in Neural Information Processing Systems (NeurIPS), 36, 53728–53741. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290). Exploits the closed-form optimal policy of KL-constrained RLHF to reparameterize the implicit reward directly in terms of the policy, eliminating both explicit reward modeling and online PPO rollouts.
11. **Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., et al. (2024).** *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300). Introduces Group Relative Policy Optimization (GRPO), replacing the learned value critic with group-normalized rollout baselines to scale verifiable-reward RL for mathematical and coding reasoning.

### Textbooks, Surveys & Reference Monographs

12. **Puterman, M. L. (1994).** *Markov Decision Processes: Discrete Stochastic Dynamic Programming.* John Wiley & Sons. The authoritative mathematical reference on Bellman contraction operators, existence of optimal stationary policies, and convergence proofs for value and policy iteration.
13. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. Essential foundational textbook unifying bandits, dynamic programming, Monte Carlo methods, temporal-difference learning, eligibility traces, and function approximation with unmatched conceptual clarity.
14. **Bertsekas, D. P. (2019).** *Reinforcement Learning and Optimal Control.* Athena Scientific. Bridges modern reinforcement learning with classical optimal control theory, approximation in value space, rollout algorithms, and online search.
