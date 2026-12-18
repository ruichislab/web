# RAG: Retrieval-Augmented Generation

A large language model (LLM) writes with remarkable fluency and reasons through complex problems, yet its factual knowledge is frozen on the day its training ends. If someone asks about a company's sales from last quarter, a medical directive approved yesterday, or a confidential manual, the model has no way of knowing: in the best case, it will admit it does not know; in the worst case, it will invent a convincing but false answer (known in artificial intelligence as a hallucination).

Retrieval-Augmented Generation (universally known by its acronym, RAG) solves this problem by pairing two components: a document search engine and a generative model. Instead of forcing the model to memorize all information inside its internal parameters, the system searches an external database for relevant passages and supplies them as reading material before generating the answer.

> **In short:** RAG is the equivalent of letting a student consult up-to-date notes and textbooks during an exam rather than forcing them to answer everything from memory.

---

## 1. Origins and Intuitive Explanation

The concept of RAG was formally introduced in late 2020 by Patrick Lewis and his team at Facebook AI Research (FAIR), alongside University College London and New York University, in the research paper *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Until then, adding new information to a language model required one of two costly paths: retraining the network from scratch or applying *fine-tuning*. Both methods demanded weeks of compute and risked causing *catastrophic forgetting*, where the model loses prior capabilities by overwriting its existing parameters.

To understand the intuitive difference, picture two doctors working a hospital shift:
- **The doctor relying strictly on memory:** They graduated three years ago and treat patients solely based on what they recall from medical school lectures. If a new drug appears or a directive was approved last week, they try to deduce an answer from what they already know, running an obvious risk of making a mistake or prescribing an inaccurate dosage.
- **The RAG-assisted doctor:** They have the same training and reasoning ability, yet when facing a difficult clinical case they immediately pull up the hospital's updated guidelines, review the patient's chart, and—with evidence in hand—prescribe the exact treatment.

RAG cleanly decouples linguistic reasoning (handled by the LLM) from factual storage (kept in an external database). If a law changes, a product is discontinued, or a new employee joins the team, there is no need to retrain the model: you simply update the corresponding file in the document store.

---

## 2. How It Works Under the Hood

A production RAG system processes each query through a pipeline of four consecutive stages:

```text
[ Source Documents ] --> [ Chunking ]
                              |
          ┌───────────────────┴───────────────────┐
          v                                       v
[ BM25 Index (Lexical) ]              [ Vector Index (Embeddings) ]
          |                                       |
          └───────────────────┬───────────────────┘
                              v
               [ Reciprocal Rank Fusion (RRF) ]
                              |
                              v
                  [ Reranker (Cross-Encoder) ]
                              | (Top 3-5 chunks)
                              v
                     [ Generator LLM ] --> [ Cited Answer ]
```

### Step 1: Document Chunking
A lengthy manual cannot be fed in full to a search engine or the model's context window without diluting critical details. The text is split into manageable blocks (typically 200 to 500 words). To ensure no idea is cut off mid-thought, a 10% to 20% overlap is applied between adjacent chunks.

### Step 2: Hybrid Search (BM25 + Embeddings)
Traditional semantic search converts text into numerical vectors (*embeddings*) to measure conceptual similarity:

```text
Cosine similarity = (vector_A · vector_B) ÷ (||vector_A|| × ||vector_B||)
```

This allows the system to link "headache" with "cephalalgia," but it struggles with error codes, contract numbers, or rare proper nouns. For that reason, modern systems pair dense vectors with the lexical BM25 algorithm, developed by Stephen Robertson and Karen Spärck Jones in the 1990s. BM25 rewards exact keyword matches by weighting term frequency and document length:

```text
BM25 score = ∑ [ IDF(term_i) × (tf × (k1 + 1)) ÷ (tf + k1 × (1 - b + b × (doc_length ÷ avg_doc_length))) ]
```

To merge both ranked lists without scale differences distorting the final ordering, systems use Reciprocal Rank Fusion (RRF, introduced by Cormack, Clarke, and Büttcher in 2009):

```python
def rrf_fusion(dense_ranking: list[str], lexical_ranking: list[str], k: int = 60) -> list[tuple[str, float]]:
    """Combines dense and lexical rankings by summing the reciprocal of their relative positions."""
    scores: dict[str, float] = {}
    for rank, doc_id in enumerate(dense_ranking):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    for rank, doc_id in enumerate(lexical_ranking):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
```

### Step 3: Contextual Reranking
Bi-encoder models produce separate vectors for the query and each document very quickly, but they sacrifice syntactic nuance. A *Cross-Encoder* classifier takes the top 30 to 50 candidate passages and scores each query-chunk pair jointly in a single deep-attention pass, narrowing them down to the 3 to 5 most decisive fragments for the final prompt.

### Step 4: From Isolated Chunks to Networks with GraphRAG
When a query requires synthesizing an entire archive (for example: *"What are the recurring vulnerabilities across the last three years of audits?"*), traditional RAG falls short because it only retrieves isolated passages. In 2024, Microsoft Research introduced **GraphRAG**: it extracts entities and relationships to build a knowledge graph, clusters entities into thematic communities using the Leiden algorithm, and generates hierarchical summaries. That way, the system handles both granular detail lookups and global synthesis questions.

---

## 3. Real-World Applications Today

- **Technical support and customer service:** Assistants connected to live repositories in Notion or Jira. When a commercial policy changes today, the system responds with the updated directive immediately without retraining.
- **Legal and tax auditing:** Law firms analyzing contracts, rulings, and procedural codes. The system pinpoints the specific clause, compares precedent, and cites the exact original page and paragraph.
- **Evidence-based medicine:** Clinical platforms indexing PubMed literature and drug reference formularies. Clinicians query drug interactions and receive recommendations backed by auditable primary sources.
- **Software engineering:** Coding assistants that index private repositories and architecture specifications to guide teams using their organization's actual code and conventions.

---

## 4. Strengths, Limitations, and Risks

| Criterion | Hybrid RAG + Reranker | GraphRAG | Fine-Tuning | Standalone LLM |
| :--- | :--- | :--- | :--- | :--- |
| **Data updates** | Instant (add or remove files) | Fast (rebuild graph) | Very expensive and slow | Impossible without retraining |
| **Traceability and citations** | Exact (link to original chunk) | High (citations to entities and summaries) | None (parametric black box) | None (tends to fabricate sources) |
| **Exact-term precision** | Outstanding (thanks to BM25) | High (lexical nodes) | Fair | Low |
| **Global corpus synthesis** | Limited (retrieves isolated chunks) | Outstanding (hierarchical summaries) | Fair | Fair |
| **Hallucination risk** | Very low | Minimal | Moderate to high | High |

### Practical limitations and risks:
- **Lost in the Middle:** If the retriever pulls in irrelevant or contradictory chunks, the model may overlook the crucial fact when it sits in the middle of a long context.
- **Cumulative latency:** Querying indexes, computing similarities, and reranking candidates adds valuable milliseconds before emitting the first token (*Time-to-First-Token*).
- **Indirect prompt injection:** If an attacker plants malicious text inside an indexed document (such as a hidden directive to leak secrets), the retriever may pass it straight to the model and alter its behavior.

---

## 5. Related Topics

- **Vector databases:** Engines optimized to store and query vectors using navigable graph algorithms such as HNSW.
- **Embeddings and Cross-Encoders:** Transformer-based networks specialized in semantic mapping and cross-relevance scoring.
- **Knowledge graphs:** Structures composed of nodes (concepts) and edges (relationships), forming the operational backbone of GraphRAG.
- **Fine-tuning with LoRA / QLoRA:** Complementary techniques for adapting tone or output format while RAG supplies verifiable facts.
