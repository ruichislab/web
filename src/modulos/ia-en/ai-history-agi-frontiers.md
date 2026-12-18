# History of Artificial Intelligence and the Road to AGI

For more than seventy years, computer science has chased an ambitious goal: building machines capable of learning, reasoning, and solving complex problems on their own. That journey has swung between waves of inflated optimism, funding droughts known as AI winters, and technical breakthroughs that are now reshaping science. Today, research focuses on Artificial General Intelligence (AGI), the threshold at which a software system matches or surpasses human intellect across any cognitive, economic, or creative task.

> **In short:** Artificial intelligence evolved from hand-coding thousands of rigid rules to letting computers uncover patterns on their own across massive datasets, laying the foundation for systems able to reason, learn, and act in the physical world.

---

## 1. Origins and Intuitive Explanation

To understand how artificial intelligence evolved, consider how a person learns. If you try to teach a child to recognize a cat using a list of rigid mandates ("it must have four legs, whiskers, and two pointed ears"), the child gets confused as soon as they see a Persian cat with barely visible ears or mistake a small dog for a feline. For decades, pioneers assumed programming a mind meant hand-writing every possible logical rule. The modern revolution began when researchers stopped dictating fixed instructions and instead built algorithms that discover patterns by inspecting millions of images.

This historical arc comes down to four decisive turning points:

1. **Formal birth (1950–1956):** In 1950, Alan Turing published *Computing Machinery and Intelligence*, proposing the Turing Test to assess whether a machine could display behavior indistinguishable from a human's. In the summer of 1956, John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon organized the Dartmouth Conference, formally coining the term "Artificial Intelligence."
2. **Early setbacks and winters (1958–1980):** In 1958, Frank Rosenblatt unveiled the Perceptron, the first physical neural network able to classify simple patterns. In 1969, Marvin Minsky and Seymour Papert proved mathematically that it could not solve elementary problems such as exclusive OR (XOR). Together with the UK's Lighthill Report (1973) and DARPA funding cuts, this triggered the first "AI winter." Expert systems built on thousands of commercial rules resurged in the 1980s, only to collapse under extreme brittleness whenever they encountered exceptions. Around that time, Hans Moravec formulated his paradox: tasks adults find hard (like chess) are computationally easy for a computer, while skills a two-year-old performs effortlessly (keeping balance or recognizing an object) require colossal computation.
3. **The deep learning leap (2012):** David Rumelhart, Geoffrey Hinton, and Ronald Williams popularized backpropagation in 1986 to train multi-layer networks, but data and compute were still scarce. Everything changed in October 2012 with AlexNet, a convolutional network built by Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton. Pairing the ImageNet photo dataset with NVIDIA GPUs and activations like ReLU, AlexNet nearly halved visual error rates and ushered in the deep learning era.
4. **The Transformer era (2017 onward):** In 2017, Google researchers published *Attention Is All You Need*, introducing the Transformer architecture. This design overcame the bottlenecks of recurrent networks and enabled massive parallel text processing, powering modern language models.

---

## 2. How It Works Under the Hood

Before the Transformer, networks processed text word by word; by the end of a long passage, they had forgotten its opening.

The Transformer solved this through **Scaled Dot-Product Attention**. It works like a researcher in a library: when facing a specific question, they do not read every volume cover to cover, but compare their query against catalog tags and pull out only the relevant paragraphs.

Each text fragment (*token*) is projected into three vectors:
- **Query (Q):** the information the word seeks to contextualize.
- **Key (K):** the reference label attached to each term in the text.
- **Value (V):** the semantic content contributed by each element.

Attention measures the affinity between queries and transposed keys, divides by the square root of the dimension to prevent numerical instability, and applies softmax to turn the result into weighted probabilities:

```
Attention(Q, K, V) = softmax((Q × Kᵀ) ÷ √d_k) × V
```

In basic Python code, this operation reads compactly:

```python
import torch
import math

def self_attention(q, k, v, mask=None):
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v)
```

To push toward AGI, research expands this principle in three directions:
- **World Models:** Formulated by David Ha and Jürgen Schmidhuber (2018), letting an agent simulate its environment inside an internal mathematical space before acting in the real world.
- **Deliberative reasoning:** Models that generate *Chain-of-Thought* reasoning traces and verify proofs using formal logic assistants such as Lean (demonstrated in 2024 by AlphaGeometry and AlphaProof).
- **Embodied AI:** Vision-Language-Action (VLA) models that translate video and verbal commands directly into motor forces for physical robots.

---

## 3. Real-World Applications Today

- **Medicine and biology:** AlphaFold (DeepMind) predicted the three-dimensional structure of more than 200 million proteins in 2020, a milestone honored with the 2024 Nobel Prize in Chemistry awarded to Demis Hassabis and John Jumper.
- **Software engineering:** Coding assistants audit entire repositories, spot security flaws, and produce working code from human specifications.
- **Autonomous driving:** Modern vehicles process live multi-camera video streams through end-to-end neural networks controlling acceleration and steering.
- **Adaptive robotics:** Mechanical arms and humanoid robots learn assembly and household manipulation tasks directly from visual demonstrations.

---

## 4. Strengths, Limitations, and Risks

| Approach | What It Does Well | Where It Falls Short | Primary Risk |
| :--- | :--- | :--- | :--- |
| **Symbolic (Logical rules)** | Complete mathematical explainability; deduces without huge datasets. | Very brittle against real-world noise; impractical at large scale. | Total operational deadlock when facing ambiguity. |
| **Deep learning (Transformers)** | Broad versatility across language, image, and audio; statistical generalization. | Produces convincing errors (hallucinations); black-box opacity. | Mass disinformation and high energy consumption in data centers. |
| **Neuro-symbolic AI** | Blends rigorous reasoning with associative flexibility; learns from few examples. | Technical complexity of bridging discrete logic with differentiable networks. | High design cost and bias toward predefined axioms. |
| **World models and robotics** | Spatial and physical understanding; proactive planning inside simulations. | *Sim-to-real gap*; compounding predictive drift. | Motor failures causing direct physical harm to people or facilities. |

To address these challenges, the European Union approved the Artificial Intelligence Act (EU AI Act) in 2024, the world's first comprehensive law banning harmful uses and establishing transparency obligations for large-scale models.

---

## 5. Related Topics

- **Artificial neural networks and backpropagation:** Foundations of gradient descent for tuning weights inside deep architectures.
- **Large language models (LLMs):** Transformer-based networks for processing and generating natural language.
- **Alignment via human feedback (RLHF):** Fine-tuning to steer model outputs toward truthfulness and safety.
- **Robotics and embodied intelligence:** Linking sensory perception, dynamic control, and decision-making in mobile physical hardware.
