# Tenso-Metric: Einstein Field Equation-Inspired Memory Retrieval

## The Premise

Einstein's Field Equations describe how mass-energy curves spacetime, and how curved spacetime tells mass-energy how to move. This same structural pattern maps to an unsolved problem in AI agent memory: retrieval geometry should respond to content importance, and content importance should shape retrieval geometry.

Standard RAG does cosine similarity. Flat. Static. Context-blind. Tenso-Metric makes retrieval adaptive, context-sensitive, and self-improving.

```
G_μν + Λg_μν = (8πG/c⁴) T_μν

Where:
  G_μν  →  Context Curvature Layer    (conversation warps retrieval)
  g_μν  →  Learned Metric Layer       (similarity evolves from feedback)
  Λg_μν →  Lambda Layer               (persistent knowledge as retrieval bias)
  T_μν  →  Stress-Energy Layer        (token importance / information density)
```

Three mappings survived formal adversarial falsification (5-agent tagteam analysis). The Lambda pattern (persistent knowledge encoded INTO the retrieval function, not prepended as context tokens) has no published precedent.

---

## What This Builds

A Python proof-of-concept that benchmarks physics-inspired memory retrieval against standard cosine RAG, with a visual demo showing space literally curving around your conversation.

**Core hypothesis:** Adaptive, context-sensitive retrieval beats static similarity. Specifically:
- Learned metric: recall@5 improves >= 10% after 50 feedback rounds
- Context curvature: precision@5 improves >= 15% on topic-specific queries

---

## System Requirements

| Resource | Requirement |
|----------|------------|
| Python | 3.13 |
| GPU | RTX 3090 24GB (for Ollama embeddings) |
| Ollama | Running with `nomic-embed-text` model (768d, ~20ms/embed) |
| OS | Ubuntu Linux |
| Disk | ~500MB for env + data |

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                    TENSO-METRIC SYSTEM                     │
│                                                            │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────┐  │
│  │  T_μν        │  │  G_μν        │  │  Query Pipeline   │  │
│  │  Stress-     │──▶  Curvature   │──▶  (Geodesic        │  │
│  │  Energy      │  │  Layer       │  │   Retriever)      │  │
│  │  (importance │  │  (context    │  │                    │  │
│  │   weights)   │  │   warping)   │  │  q ──▶ Λ ──▶ G   │  │
│  └─────────────┘  └─────────────┘  │    ──▶ g ──▶ DB   │  │
│                                      └──────────────────┘  │
│  ┌─────────────┐  ┌─────────────┐          │              │
│  │  Λ Lambda    │  │  g_μν        │          │              │
│  │  (persistent │  │  Metric      │◀─feedback─┘              │
│  │   bias)      │  │  (learned    │                          │
│  │              │  │   distance)  │  ┌──────────────────┐  │
│  └─────────────┘  └─────────────┘  │  Compactor         │  │
│                                      │  (gravitational    │  │
│                                      │   collapse)        │  │
│                                      └──────────────────┘  │
└──────────────────────────────────────────────────────────┘
```

**Retrieval pipeline:** Embed query → Lambda transform → Curvature warp → Metric search → Rank by importance → Return results

---

## Project Structure

```
tenso-metric/
├── tensor_memory/
│   ├── __init__.py              # Version, top-level imports
│   ├── types.py                 # Dataclasses: Memory, Query, RetrievalResult, Feedback
│   ├── embeddings.py            # Ollama HTTP client + content-hash cache
│   ├── store.py                 # NumPy vector store (brute-force cosine, <10K vectors)
│   ├── metric.py                # Learned Mahalanobis distance (g_μν)
│   ├── curvature.py             # Context covariance warping (G_μν)
│   ├── lambda_layer.py          # Persistent retrieval biases (Λg_μν)
│   ├── stress_energy.py         # Multi-signal importance scoring (T_μν)
│   ├── geodesic.py              # Multi-hop iterative retrieval with momentum
│   ├── compaction.py            # Importance-threshold context partitioning
│   └── engine.py                # Orchestrator — wires all layers into pipeline
├── api/
│   ├── __init__.py
│   ├── server.py                # FastAPI app
│   └── routes.py                # REST endpoints
├── cli/
│   ├── __init__.py
│   └── main.py                  # Click CLI
├── web/
│   ├── index.html               # Single-page demo dashboard
│   ├── app.js                   # Plotly 2D UMAP + geodesic path viz
│   └── style.css                # Styling
├── benchmarks/
│   ├── generate_data.py         # Synthetic 8-topic conversation generator
│   ├── run_benchmarks.py        # Automated A/B hypothesis testing
│   └── visualize.py             # Matplotlib/Plotly result charts
├── tests/
│   ├── test_metric.py
│   ├── test_curvature.py
│   ├── test_lambda.py
│   └── test_engine.py
├── data/                        # Generated test data (gitignored)
├── results/                     # Benchmark output + charts
├── requirements.txt
├── pyproject.toml
├── run-source-linux.sh          # Dev launcher
├── changelog.md
└── README.md
```

---

## Dependencies

```bash
# Environment setup
conda create -n tensor-memory python=3.13 -y
conda activate tensor-memory

# Core dependencies
pip install numpy scipy scikit-learn fastapi "uvicorn[standard]" httpx rich click matplotlib plotly umap-learn
```

| Package | Purpose |
|---------|---------|
| numpy, scipy | Vector math, SVD, eigendecomposition |
| scikit-learn | UMAP preprocessing, evaluation metrics |
| fastapi, uvicorn | API server |
| httpx | Async HTTP client for Ollama embeddings |
| rich | Terminal UI, formatted output |
| click | CLI framework |
| matplotlib, plotly | Benchmark charts, interactive 2D viz |
| umap-learn | Dimensionality reduction for demo visualization |

---

## Component Specifications

### 1. Embedding Client (`embeddings.py`)

Wraps Ollama's HTTP API for `nomic-embed-text` embeddings.

```python
# Interface
class OllamaEmbedder:
    def __init__(self, model="nomic-embed-text", base_url="http://localhost:11434"):
        ...

    async def embed(self, text: str) -> np.ndarray:
        """Single text → 768-dim vector. Cached by content hash."""
        ...

    async def embed_batch(self, texts: list[str], concurrency=10) -> np.ndarray:
        """Batch embed with connection pooling. Returns (N, 768) array."""
        ...

    def save_cache(self, path: str): ...
    def load_cache(self, path: str): ...
```

**Key details:**
- Content-hash cache (SHA256 → embedding) — re-embeds are instant
- Async httpx client with connection pooling (10 concurrent)
- Disk cache persistence (pickle) for development iteration
- Embeddings returned as normalized unit vectors (dot product = cosine)
- Expected latency: ~20ms per embed, ~50ms for batch of 10

### 2. Vector Store (`store.py`)

NumPy brute-force similarity search. Handles up to ~50K vectors comfortably.

```python
class VectorStore:
    def __init__(self, dim: int = 768):
        self.embeddings: np.ndarray  # (N, dim), contiguous float32
        self.memories: list[Memory]  # Parallel metadata list

    def add(self, memory: Memory, embedding: np.ndarray): ...

    def search(self, query_vec: np.ndarray, k: int = 5,
               metric_fn=None) -> list[RetrievalResult]:
        """
        Default: cosine similarity via dot product on normalized vectors.
        Optional metric_fn overrides distance computation.
        """
        # Core operation: scores = self.embeddings @ query_vec  (< 1ms for 10K)
        ...

    def save(self, path: str): ...  # np.save + JSON metadata
    def load(self, path: str): ...
```

**Why not FAISS:** 10K vectors x 768 dims x 4 bytes = 29MB. NumPy `@` operator does brute-force cosine in <1ms. FAISS adds a dependency for zero measurable gain at this scale. Switch to FAISS if scaling past 100K.

### 3. Learned Metric (`metric.py`) — g_μν

The similarity function that evolves from feedback.

```python
class MetricLayer:
    """
    Learned Mahalanobis distance: d(x,y) = ||x-y||² + ||L^T(x-y)||²

    L is a (dim, rank) matrix, starts as zeros (= standard Euclidean).
    Updated via contrastive feedback: (query, positive, negative) triplets.
    """

    def __init__(self, dim: int = 768, rank: int = 16):
        self.L = np.zeros((dim, rank), dtype=np.float32)
        self.learning_rate = 0.01

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Metric-adjusted distance. Never materializes full dim x dim matrix."""
        diff = a - b
        base = np.dot(diff, diff)
        projection = self.L.T @ diff  # (rank,) — cheap
        correction = np.dot(projection, projection)
        return np.sqrt(max(base + correction, 0.0))

    def batch_distance(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Vectorized: (N, dim) candidates → (N,) distances"""
        diffs = candidates - query[np.newaxis, :]
        base = np.sum(diffs**2, axis=1)
        projections = diffs @ self.L  # (N, rank)
        correction = np.sum(projections**2, axis=1)
        return np.sqrt(np.maximum(base + correction, 0.0))

    def update(self, anchor: np.ndarray, positive: np.ndarray,
               negative: np.ndarray):
        """
        Contrastive update: make d(anchor, positive) < d(anchor, negative).
        Rank-1 update to L.
        """
        ...

    def compress(self):
        """SVD compression when effective rank exceeds max_rank."""
        ...

    def save(self, path: str): ...  # np.save(L)
    def load(self, path: str): ...
```

**How it learns — three feedback signal sources:**
1. **Explicit:** User marks retrieval results as relevant/irrelevant → direct triplet
2. **Implicit behavioral:** Agent retrieves 5 memories, quotes 2 in response, ignores 3 → quoted = positive, ignored = weak negative
3. **Synonym registration:** User teaches "error = corruption in this domain" → synthetic contrastive pair

### 4. Context Curvature (`curvature.py`) — G_μν

Current conversation warps what gets retrieved.

```python
class CurvatureLayer:
    """
    Computes retrieval curvature from active context.

    The curvature is the weighted covariance of context message
    embeddings, truncated to low rank. It amplifies query components
    aligned with the current conversation's dominant themes.
    """

    def __init__(self, dim: int = 768, context_rank: int = 16):
        self.basis: np.ndarray | None = None   # (dim, rank)
        self.weights: np.ndarray | None = None  # (rank,)

    def compute_from_context(self, context_embeddings: np.ndarray,
                              importance_weights: np.ndarray):
        """
        Derive curvature from current conversation.
        Weighted covariance → truncated SVD → principal directions.
        """
        # Weighted mean
        w = importance_weights / (importance_weights.sum() + 1e-8)
        mean = (w[:, None] * context_embeddings).sum(axis=0)
        centered = context_embeddings - mean[None, :]
        weighted = centered * np.sqrt(w[:, None])

        U, S, Vt = np.linalg.svd(weighted, full_matrices=False)
        k = min(self.context_rank, len(S))
        self.basis = Vt[:k].T
        self.weights = S[:k]**2
        self.weights /= (self.weights.max() + 1e-8)

    def warp_query(self, query: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """
        q' = q + strength * Σ_k w_k (q · v_k) v_k

        Amplifies query components aligned with conversation themes.
        """
        if self.basis is None:
            return query
        proj = self.basis.T @ query
        boost = self.basis @ (self.weights * proj * strength)
        warped = query + boost
        return warped / (np.linalg.norm(warped) + 1e-8)

    def coherence_score(self) -> float:
        """Average pairwise similarity of context. Gate: only warp if > 0.3"""
        ...
```

**Example effect:**
```
Context: ["race condition in worker pool", "thread A locks mutex", "deadlock under load"]
Curvature principal directions: concurrency (0.9), performance (0.5), errors (0.3)

Query: "How do we handle timeouts?"

Without curvature: retrieves HTTP timeout configs, deployment settings
With curvature:    retrieves mutex timeout patterns, deadlock detection strategies
```

### 5. Lambda Layer (`lambda_layer.py`) — Λg_μν

**THE NOVEL CONTRIBUTION.** Persistent knowledge encoded INTO retrieval geometry, not prepended as context tokens.

```python
class LambdaLayer:
    """
    Three mechanisms for encoding persistent knowledge as retrieval biases:

    1. Concept Anchors — Gaussian attractors in embedding space
    2. Category Biases — per-category score multipliers
    3. Query Projection — learned low-rank rotation of query space
    """

    def __init__(self, dim: int = 768):
        # Concept anchors: persistent "attractors"
        self.anchors: list[dict] = []  # {center, radius, boost, label, decay}

        # Category biases: global boost/penalty per category
        self.category_biases: dict[str, float] = {}

        # Query projection: I + UV^T (low-rank)
        self.proj_U: np.ndarray | None = None
        self.proj_V: np.ndarray | None = None

    def encode_rule(self, rule_text: str, embedding: np.ndarray,
                    boost: float = 0.15):
        """
        Encode a persistent rule as a concept anchor.

        Instead of: prepend "Always check for SQL injection" to every conversation
        Do: place an attractor near the security embedding region.

        The rule is not in context. It's in the geometry.
        """
        self.anchors.append({
            "center": embedding,
            "radius": 0.3,
            "boost": boost,
            "label": rule_text[:80],
            "decay": "gaussian"
        })

    def encode_skill(self, skill_embedding: np.ndarray,
                     keyword_embeddings: np.ndarray,
                     strength: float = 0.02):
        """
        Encode a skill as a directional bias in query projection.
        Queries near this skill's keywords get pulled toward skill-related memories.
        """
        ...  # Rank-1 update to proj_U, proj_V

    def transform_query(self, query: np.ndarray) -> np.ndarray:
        """Apply Lambda projection: q' = q + U @ (V^T @ q)"""
        if self.proj_U is not None:
            activation = self.proj_V.T @ query
            delta = self.proj_U @ activation
            return query + delta
        return query

    def compute_anchor_boost(self, memory_embedding: np.ndarray) -> float:
        """Score boost from proximity to concept anchors."""
        total = 0.0
        for anchor in self.anchors:
            dist = np.linalg.norm(memory_embedding - anchor["center"])
            influence = np.exp(-(dist**2) / (2 * anchor["radius"]**2))
            total += anchor["boost"] * influence
        return total
```

**What moves from context to Lambda:**

| Knowledge Type | Standard RAG | Tenso-Metric |
|---|---|---|
| "Always validate user input" | System prompt token (competes for attention) | Concept anchor near "validation" (zero attention cost) |
| "Use Python 3.12 conventions" | System prompt token | Query projection bias toward Python patterns |
| Tool/skill descriptions | 1000+ tokens in system prompt | Skills encoded as keyword-activated projections |
| Domain terminology | System prompt token | Metric layer synonym contractions |
| Conversation personality | System prompt token | Stays as minimal prompt (affects generation, not retrieval) |

### 6. Stress-Energy Layer (`stress_energy.py`) — T_μν

Multi-signal importance scoring. Sources the curvature computation.

```python
class StressEnergyLayer:
    """
    Importance weights for context tokens/messages.

    High-mass: recent, relevant, referenced, from user
    Low-mass: old, tangential, boilerplate, from system
    """

    def __init__(self, recency_halflife: int = 10):
        self.recency_halflife = recency_halflife  # messages

    def compute_importance(self, messages: list[dict],
                           current_turn: int) -> np.ndarray:
        """
        Score each message. Factors:
        1. Recency — exponential decay
        2. Role — user > assistant > system
        3. Reference count — cited by later messages
        4. Semantic density — unique terms / total terms
        5. Explicit markers — questions, emphasis, error keywords

        Returns (N,) array normalized to [0, 1].
        """
        ...

    def identify_vacuum(self, scores: np.ndarray,
                         threshold: float = 0.1) -> list[int]:
        """Messages approaching vacuum state — compaction candidates."""
        return [i for i, s in enumerate(scores) if s < threshold]
```

### 7. Geodesic Retrieval (`geodesic.py`)

Multi-hop iterative retrieval through curved embedding space.

```python
class GeodesicRetriever:
    """
    Instead of single-hop nearest-neighbor, follows geodesics.

    Hop 0: direct query results
    Hop 1: results related to hop-0 results (momentum-based)
    Hop 2: hidden connections two steps away

    Standard RAG only does hop 0.
    """

    def __init__(self, store, metric, lambda_layer, curvature,
                 max_hops: int = 3, beam_width: int = 5):
        ...

    def retrieve(self, query_embed: np.ndarray,
                 goal_embed: np.ndarray | None = None,
                 top_k: int = 10) -> list[RetrievalResult]:
        """
        Walk through embedding space collecting memories.

        At each hop:
        1. Retrieve beam_width candidates at current position
        2. Score with metric + lambda + curvature
        3. Compute momentum: weighted centroid of top results
        4. New position: 0.4*centroid + 0.4*current + 0.2*momentum
        5. Apply curvature warp at new position

        Quality gate: reject hop-N results scoring < 0.5x hop-0 average.
        Early termination: stop if > 80% overlap with previous hop.
        """
        ...

    def trace_reasoning_path(self, start: np.ndarray,
                              end: np.ndarray) -> list[RetrievalResult]:
        """
        Find the chain of memories between two concepts.
        "How do we get from problem X to solution Y?"
        """
        ...
```

### 8. Context Compaction (`compaction.py`)

Gravitational collapse when context approaches capacity.

```python
class ContextCompactor:
    """
    Importance-threshold partitioning:

    Active set:     high importance, kept verbatim in context
    Compressed set: medium importance, stored as cluster centroids + exemplars
    Archived set:   low importance, only findable via geodesic search
    """

    def __init__(self, max_tokens: int = 128000,
                 collapse_threshold: float = 0.75):
        ...

    def should_compact(self, current_tokens: int) -> bool:
        return current_tokens > self.max_tokens * self.collapse_threshold

    def compact(self, messages: list[dict],
                importance_scores: np.ndarray,
                embed_fn, summarize_fn) -> tuple[list[dict], list[dict]]:
        """
        Returns (core_messages, horizon_summaries).

        Core: high-importance messages preserved verbatim.
        Horizon: compressed summaries with metadata preserved.
        Original messages archived in long-term store.
        """
        ...
```

### 9. Engine (`engine.py`)

Orchestrates all layers into a single retrieval pipeline.

```python
class TensoMetricEngine:
    """
    The complete retrieval pipeline.

    Pipeline: embed → lambda_transform → curvature_warp → search → rank
    """

    def __init__(self, config: dict):
        self.embedder = OllamaEmbedder(model=config.get("model", "nomic-embed-text"))
        self.store = VectorStore(dim=config.get("dim", 768))
        self.metric = MetricLayer(dim=config.get("dim", 768))
        self.curvature = CurvatureLayer(dim=config.get("dim", 768))
        self.lambda_layer = LambdaLayer(dim=config.get("dim", 768))
        self.stress_energy = StressEnergyLayer()
        self.geodesic = GeodesicRetriever(
            self.store, self.metric, self.lambda_layer, self.curvature
        )
        self.compactor = ContextCompactor()

    async def add_memory(self, text: str, metadata: dict = None): ...

    async def query(self, text: str, context: list[str] = None,
                    use_geodesic: bool = True, hops: int = 3,
                    top_k: int = 10) -> list[RetrievalResult]: ...

    async def feedback(self, query: str, good_ids: list[str],
                       bad_ids: list[str]): ...

    def save_state(self, path: str): ...
    def load_state(self, path: str): ...
```

---

## API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| POST | /memories | Add memories (text or pre-embedded) |
| POST | /query | Full pipeline retrieval |
| POST | /feedback | Submit contrastive training signal |
| GET | /metrics | Current metric/curvature/lambda state |
| GET | /health | Status check |
| POST | /compact | Trigger compaction with token budget |
| GET | /memories/{id} | Retrieve specific memory with scores |
| WS | /stream | Streaming retrieval results |

## CLI Commands

```bash
tensor-memory add "text"                          # Add a memory
tensor-memory query "text" --hops 3 --context "topic"  # Full pipeline query
tensor-memory feedback --query "q" --good id1 --bad id2  # Training signal
tensor-memory bench                               # Run benchmark suite
tensor-memory demo                                # Interactive terminal demo
tensor-memory serve                               # Start FastAPI server
```

---

## Benchmark Design

### Test Data: 5,000 Synthetic Memories

8 topic clusters, ~625 memories each:

1. **Python programming** — classes, decorators, async, packaging
2. **Machine learning** — training, loss functions, architectures
3. **System administration** — networking, systemd, security
4. **Physics** — mechanics, thermo, electromagnetism, quantum
5. **Cooking** — techniques, ingredients, recipes
6. **Music** — theory, instruments, production
7. **Finance** — markets, portfolios, risk
8. **Medicine** — anatomy, pharmacology, diagnostics

Deliberately includes adjacent topics (ML/physics, sysadmin/python) and distant ones (cooking/finance). ~10% cross-topic memories for testing geodesic paths.

### Ground Truth

- 50 test queries per topic with known relevant memory IDs
- 20 "bridge" queries spanning two topics (geodesic test)
- 200 adversarial (query, positive, negative) triples for metric training
  - Example adversarial negative: query "How to tune learning rate" → negative "Learning to play guitar requires rate practice schedules" (high lexical overlap, wrong domain)

### Measurements

| Metric | Target | Method |
|--------|--------|--------|
| recall@5 (metric vs cosine) | >= 10% improvement | A/B after 50 feedback rounds |
| precision@5 (curvature on/off) | >= 15% improvement | Same queries, context on vs off |
| Metric convergence | Loss decreasing by round 50 | Plot learning curve |
| Geodesic chain recall | Finds C in A→B→C chains | Purpose-built chain test data |
| Latency overhead | < 50ms total pipeline | Profile with cProfile |
| Lambda token savings | Measurable context reduction | Compare with/without system prompt |
| Ablation | Each layer adds value | Enable layers incrementally |

**Statistical rigor:** Paired t-test across 100 random query sets, report p-values.

---

## Demo Dashboard

Single-page web app served from FastAPI. Vanilla HTML + JS + plotly.js. No build system.

**Features:**
- Query input → results with per-layer score breakdown
- 2D UMAP projection of all embeddings with query point animated
- Geodesic paths drawn as lines through the 2D projection
- Curvature shown as contour overlay ("gravity wells" around current context)
- Live feedback: thumbs up/down on results, watch the space shift
- Before/after toggle: standard cosine vs full Tenso-Metric pipeline on same query

---

## Build Phases

| Phase | Scope | Days | Gate |
|-------|-------|------|------|
| 1. Foundation | Scaffold, embedder, vector store, baseline | 1 | UMAP shows 8 topic clusters |
| 2. Metric + Curvature | Core innovations | 2 | Metric loss decreasing by round 20 |
| 3. Lambda + Stress-Energy | Novel contribution | 2 | Ablation shows additive benefit |
| 4. Geodesic + Compaction | Advanced retrieval | 2 | Finds chain memories single-hop misses |
| 5. API + CLI | User interfaces | 1 | Endpoints respond correctly |
| 6. Benchmarks | Hypothesis testing | 1 | Statistical significance |
| 7. Demo | Visual proof | 1 | "Whoa" factor |

**Critical path:** Phases 1-2. If learned metric and curvature show measurable improvement by day 3, the rest is engineering. If not, pivot at the day-3 gate.

---

## Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| nomic-embed-text clustering too loose | Phase 1 gate check. Swap to `mxbai-embed-large` (1024d) |
| Metric doesn't converge in 50 rounds | Reduce rank to 8, add L2 regularization, allow 100+ rounds |
| Curvature amplifies noise | Coherence gate: only warp when avg similarity > 0.3 |
| Geodesic drifts after hop 1 | Score gate: reject < 0.5x hop-0 average. Momentum decay 0.7/hop |
| Hypotheses don't validate | Ablation still valuable. Partial wins publishable. Demo viz works regardless |

---

## Key Formulas

```
Learned distance:
  d(x, y) = ||x-y||² + ||L^T(x-y)||²
  where L is (dim, rank), starts as zeros = standard Euclidean

Curvature warp:
  q' = q + α · Σ_k w_k (q · v_k) v_k
  where v_k, w_k from SVD of weighted context covariance, α = 0.1

Lambda anchor boost:
  boost = Σ_anchors b_i · exp(-||e - c_i||² / 2r_i²)
  Gaussian attractor, always-on, zero context cost

Lambda query projection:
  q' = q + U @ (V^T @ q)
  Low-rank rotation toward persistent interests

Importance (T_μν):
  score = recency_decay × role_weight × reference_count × semantic_density
  Normalized to [0, 1]

Geodesic momentum:
  pos_next = 0.4·centroid + 0.4·current + 0.2·momentum
  momentum = current - previous (decays 0.7/hop)
```

---

## Published Precedent

| Reference | Relevance |
|-----------|-----------|
| Amari (1985), *Differential-Geometrical Methods in Statistics* | Fisher information matrix IS a Riemannian metric on probability distributions |
| RiemannInfer (2026), *Nature Scientific Reports* | Maps transformer inference to Riemannian manifolds |
| MemOS (2025) | Memory-as-OS-resource, but still prepends as context (Lambda goes further) |
| Nickel & Kiela (2017), *Poincare Embeddings* | Non-Euclidean embedding spaces for hierarchical data |
| Bronstein et al. (2021), *Geometric Deep Learning* | Unified framework for differential geometry in neural networks |

**The Lambda pattern (persistent knowledge encoded as retrieval bias) has no published precedent.**

---

## What Makes This Different From Standard RAG

| Feature | Standard RAG | Tenso-Metric |
|---------|-------------|-------------|
| Similarity function | Fixed cosine | Learned, evolves from feedback |
| Context awareness | None (each query independent) | Curvature warps retrieval by conversation |
| Persistent knowledge | Prepended as tokens (attention cost) | Encoded in geometry (zero cost) |
| Importance weighting | None or recency-only | Multi-signal (recency, role, references, density) |
| Retrieval path | Single-hop nearest neighbor | Multi-hop geodesic with momentum |
| Compaction | Naive truncation or summarization | Importance-threshold partitioning |
| Self-improvement | None | Contrastive learning from feedback |
