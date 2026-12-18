# Large Language Models (LLMs)

Large language models (commonly known as LLMs) are advanced software systems designed to understand, summarize, translate, and generate fluent text. Rather than looking up pre-written answers in a static database, these programs analyze vast volumes of digitized writing and operate by predicting, step by step, the most probable next piece of text given everything written so far.

> **In short:** A large language model is a software system that learns by reading entire libraries so it can communicate by calculating which word fits best next.

---

## 1. Where It Comes From and How to Understand It Easily

An LLM works much like predictive text on a smartphone keyboard. When someone types "Good...", the screen suggests "afternoon" or "evening." An LLM builds on that same principle, but at a monumental scale: instead of looking only at the last two words, it examines thousands of terms at once to determine which fragment fits next. To accurately decide whether to complete source code, draft a contract, or continue a scientific explanation, the model indirectly absorbs grammatical rules, logical relationships, and world knowledge.

For decades, computational linguistics relied on statistical n-gram models, formulated from Claude Shannon's work in 1948. These systems counted how often certain words appeared together in printed archives. Their main limitation was rigidity: for any novel phrase, the calculation broke down for lack of exact matches. In 2003, Yoshua Bengio and his team introduced the first neural language models, assigning each word continuous numerical coordinates (*word embeddings*). In the 2010s, recurrent neural networks (RNNs) and Long Short-Term Memory units (LSTMs, created by Sepp Hochreiter and Jürgen Schmidhuber in 1997) made it possible to process longer sentences, though their word-by-word sequential reading prevented parallel computation on graphics processing units (GPUs) and diluted context over long texts.

The decisive leap came in 2017 with the Transformer architecture (*Attention Is All You Need*, Vaswani et al.), which replaced recurrence with the self-attention mechanism to analyze all words in a text in parallel. In 2018, OpenAI introduced GPT-1 (*Generative Pre-trained Transformer*), demonstrating that predicting the next token across millions of documents creates a versatile foundation for solving many linguistic tasks. Scaling laws were soon formalized: Jared Kaplan and his team showed in 2020 that model accuracy improves predictably according to power laws as parameter count, data, and compute increase. In 2022, the Chinchilla study (Hoffmann et al., DeepMind) demonstrated that for optimal performance, training data and model size must grow in tandem, requiring roughly 20 text tokens per trained parameter.

---

## 2. How It Works Under the Hood

The technical lifecycle of an LLM is divided into three stages: text tokenization, autoregressive pretraining, and decoding during inference.

```text
Original text --> Tokenization (BPE) --> Transformer blocks --> Logits and Softmax --> Sampling --> Generated response
```

### 1. Tokenization with Byte Pair Encoding (BPE)
Neural networks process numbers, not letters. Assigning a number to every whole word would create an unmanageable vocabulary; using individual characters would make sequences far too long. The standard solution is to split text into subwords using the *Byte Pair Encoding* (BPE) algorithm, created by Philip Gage in 1994 and adapted to natural language processing in 2016 by Rico Sennrich et al. BPE scans the text and repeatedly merges the most frequent adjacent pairs of symbols:

```python
from collections import Counter

def merge_frequent_pair(vocabulary):
    """Finds the most frequent adjacent pair and merges it into a new token."""
    pairs = Counter()
    for tokens, freq in vocabulary.items():
        for i in range(len(tokens) - 1):
            pairs[(tokens[i], tokens[i + 1])] += freq
    if not pairs:
        return vocabulary
    best_pair = pairs.most_common(1)[0][0]
    new_vocab = {}
    pattern = " ".join(best_pair)
    merged = "".join(best_pair)
    for tokens, freq in vocabulary.items():
        new_text = " ".join(tokens).replace(pattern, merged)
        new_vocab[tuple(new_text.split())] = freq
    return new_vocab
```

Models such as GPT-4 and LLaMA use the byte-level variant (*byte-level BPE*), starting from the 256 elementary bytes of UTF-8. This allows them to process any language, source code, or symbol without producing unknown-word errors. On average, one token corresponds to about four characters, or roughly three-quarters of a word in English.

### 2. Autoregressive Pretraining
Once the text is tokenized, the network is trained autoregressively: it predicts the next token using only the preceding ones. A triangular attention mask hides future tokens to prevent information leakage during parallel computation. The joint probability of a sequence of T tokens is computed as the product of its successive conditional probabilities:

```text
P(token_1, ..., token_T) = P(token_1) × P(token_2 | token_1) × ... × P(token_T | token_1, ..., token_{T-1})
```

At the output of the Transformer, the model produces raw scores (*logits*) for every token in the vocabulary (typically between 32,000 and 128,000 terms). The softmax function converts those scores into probabilities that sum to 1:

```text
Probability(token_i) = exp(logit_i) ÷ ∑ exp(logit_j)
```

Using a cross-entropy loss function and the AdamW optimizer, the model's weights are gradually adjusted to raise the probability of the correct token.

### 3. Decoding and Sampling
Always choosing the highest-probability word (*greedy search*) yields repetitive and monotonous text. To balance coherence and variety, three sampling parameters are commonly used:

- **Temperature:** A positive divisor applied to the logits before the softmax function. Low values (such as 0.2) concentrate probability on the top choices, which is ideal for programming or math. High values (such as 0.8) flatten the distribution, encouraging lexical creativity.
- **Top-k:** Filters the selection to the k most probable candidates (for example, the top 40), discarding unlikely terms (Angela Fan et al., 2018).
- **Top-p (nucleus sampling):** Selects the smallest set of tokens whose cumulative probability reaches the threshold p, typically 0.90 (Ari Holtzman et al., 2019). When a word is highly predictable, the shortlist shrinks immediately; when the context is open-ended, it expands.

---

## 3. Where It Is Used Today in the Real World

- **Software engineering:** Coding assistants (such as GitHub Copilot, Cursor, or Claude Code) that suggest functions, write unit tests, and translate code across languages.
- **Enterprise search and RAG:** Retrieval-Augmented Generation systems that query legal regulations, medical records, or corporate manuals to answer with grounded sources.
- **Customer support and translation:** Multilingual assistants capable of handling operational inquiries, summarizing meetings, and adapting text to specific formal registers.
- **Computational biology:** Models adapted to molecular sequences (such as Meta's ESM) that treat amino acids as tokens to predict protein folding and design new drugs.
- **Autonomous agents:** Models integrated with external tools to query SQL databases, execute API calls, and coordinate complex digital workflows without step-by-step supervision.

---

## 4. What It Does Well, Where It Fails, and What Risks It Poses

| Dimension | What it does well | Where it fails or is limited | Primary risk |
| :--- | :--- | :--- | :--- |
| **Expressive capability** | Fluent writing, rapid synthesis, and adaptation across many linguistic registers. | Lacks physical common sense; cannot verify the truth of its statements on its own. | Mass spread of convincing but false disinformation. |
| **Formal reasoning** | Step-by-step problem decomposition (*Chain-of-Thought*) and logical translation. | Sensitive to subtle changes in premises and prone to elementary arithmetic errors. | Inadvertent introduction of security vulnerabilities in software code. |
| **Operational efficiency** | Multitask versatility from a single base model without programming each feature separately. | High VRAM consumption to store the key-value history (*KV cache*). | Concentration of technology in a small number of compute and infrastructure providers. |
| **Safety and control** | Adoption of ethical guidelines and refusal of harmful requests via RLHF and DPO. | Mathematical impossibility of guaranteeing safe outputs for every unforeseen input. | Vulnerability to *prompt injection* attacks that bypass filters. |

### Critical Limitations and Practical Risks

- **Factual hallucinations:** LLMs optimize statistical likelihood in language, not objective truth. As a result, they can fabricate false facts in a confident tone when not backed by external verification.
- **Context memory overhead (*KV Cache*):** As a conversation grows longer, keeping prior representations in GPU memory substantially increases the compute cost per query.
- **Prompt injection attacks:** Because system directives and user text flow through the same channel, an attacker can disguise commands to alter the model's behavior and extract confidential information.

---

## 5. Related Topics

- **Transformer Architecture and Self-Attention:** The neural design that enabled massive parallel processing of sequences.
- **Fine-Tuning and Efficient Adaptation (LoRA):** Techniques for specializing language models by optimizing only a fraction of their parameters.
- **Retrieval-Augmented Generation (RAG):** A method that connects generative models to external document stores to ground their answers.
- **Prompt Engineering:** Best practices for crafting instructions to elicit accurate, well-structured responses.
- **AI Alignment and Safety:** Methodologies such as RLHF and DPO for aligning model outputs with ethical standards and human utility.
