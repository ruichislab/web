# Embeddings and Vector Spaces: The Mathematical Map of Meaning

Computers do not understand the meaning of words or images; to a processor, everything boils down to strings of zeros and ones. If we want a machine to recognize that "physician" and "doctor" express the same idea, or that searching for "fix a faucet" relates to "plumbing," we must translate those concepts into comparable numerical coordinates. That representation is called an *embedding*.

> **In short:** An embedding is a list of numbers that summarizes the meaning of a piece of data, placing it on a mathematical map where similar concepts sit close together and unrelated ones stay far apart.

---

## 1. Where It Comes From and How to Understand It Easily

Before modern embeddings, computing treated words as isolated labels using *one-hot* encoding. In a 50,000-word vocabulary, each term was stored as a list of 50,000 slots filled with zeros and a single "1" at that word's position. With that approach, the mathematical distance between "dog" and "cat" was identical to the distance between "dog" and "submarine": zero computable overlap.

To overcome this limit, researchers turned to the principle stated by British linguist John Rupert Firth in 1957: *"You shall know a word by the company it keeps."* In any body of text, terms like "dog," "puppy," and "pet" appear alongside similar words ("bark," "walk," "vet"). Shared context defines meaning.

A simple analogy is a book club. Instead of listing members by name, suppose you score each person from 1 to 10 on three themes—science fiction, cooking, and history. Every member now occupies a physical spot in a three-dimensional room. Two fans of cooking and history will stand talking close together, while someone who reads only science fiction sits at the far side of the room.

Artificial intelligence does the same thing, except instead of 3 axes, the space typically spans between 256 and 1,536 abstract dimensions.

In 2013, Tomáš Mikolov and his team at Google published Word2Vec, showing that these vectors could solve analogies through basic algebra:

vector("king") - vector("man") + vector("woman") ≈ vector("queen")

With the arrival of the Transformer architecture in 2017 and models like BERT in 2018, embeddings shifted from static to contextual: the word "bank" receives different coordinates when paired with "money" than when paired with "river."

---

## 2. How It Works Under the Hood

The system ties together three components: measuring closeness, shaping the map, and accelerating search.

### Cosine Similarity
Measuring straight-line distance often fails for text, because a longer document accumulates larger values solely due to its length. Instead, systems use **cosine similarity**, which measures the angle between two vectors starting from the origin:

```
                  A · B                ∑ (A[i] × B[i])
similarity = --------------- = -----------------------------
             ||A||₂ × ||B||₂   √(∑ (A[i])²) × √(∑ (B[i])²)
```

If two arrows point in the exact same direction, the angle is 0° and the cosine is 1 (complete affinity). If they are perpendicular, the result is 0. Once vectors are normalized to unit length, cosine similarity equals the dot product directly.

### Contrastive Training
Models are trained by pitting positive examples against negative ones with loss functions such as InfoNCE (Aaron van den Oord, 2018). Given a query, the algorithm updates its parameters to pull the correct answer closer and push unrelated passages apart, structuring the semantic space.

### Fast Search with HNSW
Comparing a query against millions of vectors one by one would overwhelm a service. Instead, systems rely on **HNSW** (*Hierarchical Navigable Small World*, Malkov and Yashunin, 2016), a multi-layer graph inspired by transportation networks:

```
Layer 2 (Express highways):    [A] ------------------------> [B]
                                │                             │
Layer 1 (Regional roads):      [A] ---------> [C] ---------> [B]
                                │              │              │
Layer 0 (Local streets):       [A]──[D]──[E]──[C]──[F]───────[B]──[G]
```

Search begins on the top layer with long hops and descends through denser layers until it finds the nearest neighbors in milliseconds.

```python
import numpy as np

def search(query, documents, top_k=2):
    q = query / np.linalg.norm(query)
    docs = documents / np.linalg.norm(documents, axis=1, keepdims=True)
    scores = np.dot(docs, q)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(idx, scores[idx]) for idx in top_indices]

corpus = np.array([
    [0.85, 0.12, 0.44, 0.20],  # Doc 0: Neural networks
    [0.80, 0.15, 0.50, 0.18],  # Doc 1: Machine learning
    [0.05, 0.95, 0.10, 0.88],  # Doc 2: Cooking recipes
])
query = np.array([0.88, 0.11, 0.45, 0.19])  # "Artificial intelligence"

for doc_id, score in search(query, corpus):
    print(f"Doc {doc_id} -> Similarity: {score:.4f}")
```

---

## 3. Where It Is Used Today in the Real World

* **Retrieval-Augmented Generation (RAG):** Enterprise assistants convert manuals and policies into embeddings to fetch the most relevant excerpt before answering, curbing hallucinations.
* **E-commerce:** Searching for "waterproof sneakers" surfaces hiking shoes even if the product listing never uses those exact words.
* **Recommendation systems:** Spotify and Netflix place users and content on the same map to suggest songs or films by vector proximity.
* **Multimodal search:** With models like CLIP (OpenAI, 2021), photos and text share a single space, allowing images to be searched using natural language.
* **Fraud prevention:** Unusual card transactions produce vectors far from a customer's normal pattern, triggering preventive alerts.

---

## 4. What It Does Well, Where It Fails, and What Risks It Poses

| Method | Operating principle | Speed | Accuracy (*Recall*) | RAM usage | Recommended scale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exact (Flat)** | Compares the query against every vector | Slow | 100% | Minimal | Under 100,000 |
| **IVF** | Groups into cells and searches only the nearest ones | Fast | Medium-High (85%-95%) | Low | 100,000 to 10 million |
| **HNSW** | Hierarchical graphs of long- and short-range links | Ultra-fast | Very high (95%-99%) | High (graph in RAM) | 1 to 50 million |
| **PQ** | Compresses vectors by splitting them into subvectors | Ultra-fast | Moderate (75%-90%) | Very low (90% savings) | Hundreds of millions |

### Main Limitations and Risks

* **Cone effect (anisotropy):** In several models, vectors cluster inside a narrow cone, yielding high similarity scores even between unrelated sentences.
* **Curse of dimensionality:** In spaces with hundreds of dimensions, distances between points tend to converge, requiring careful calibration.
* **Infrastructure costs:** Keeping HNSW graphs in RAM makes servers expensive as a catalog grows into the tens of millions.
* **Bias propagation:** Trained on web text, embeddings can inherit and amplify social and occupational biases.

---

## 5. Related Topics

* **Retrieval-Augmented Generation (RAG):** Pairing vector databases with language models to ground responses in verified facts.
* **Large Language Models (LLMs) and Attention:** Deep networks that produce dynamic embeddings shaped by context.
* **Dimensionality Reduction (t-SNE, UMAP, PCA):** Mathematical techniques for projecting vectors onto 2D or 3D planes for visualization.
* **Vector Databases:** Specialized engines (Milvus, Qdrant, Chroma, pgvector) for indexing and querying embeddings at scale.
