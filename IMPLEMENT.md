# TENSOR MEMORY — IMPLEMENTATION PLAN

**Generated:** 2026-03-08
**Source:** TAGTEAM_REPORT.md (Einstein Field Equations ↔ AI Agent Memory)
**Status:** Ready for MVP build

---

## Phase 1: Weekend MVP (Single File)

**Goal:** Prove or disprove two hypotheses with minimal code.

**File:** `tensor_memory_mvp.py`
**Stack:** Python 3.12, NumPy, FAISS, OpenAI API (or local e5-large), SQLite

### Hypothesis 1: Learned Metric

Does contrastive feedback on the similarity function improve retrieval over fixed cosine similarity?

- [ ] Implement `MetricLayer` class with low-rank Mahalanobis distance (I + UV^T)
- [ ] Implement triplet update: (query, good_result, bad_result) → adjust U, V
- [ ] Periodic SVD compression to keep rank bounded (max rank 32)
- [ ] Store/load learned metric to disk (JSON serialization of U, V matrices)
- [ ] A/B benchmark: 100 queries, fixed cosine vs learned metric, measure recall@5

### Hypothesis 2: Context Curvature

Does conversation-aware retrieval warping beat static similarity?

- [ ] Implement `CurvatureLayer` class: weighted covariance of current context embeddings
- [ ] Truncated SVD to rank-k (k=8) for efficiency
- [ ] Warp query: `q_warped = q + alpha * C @ q` where C is the curvature matrix
- [ ] A/B benchmark: retrieval with and without curvature warping, measure relevance

### Shared Infrastructure

- [ ] `MemoryStore` class: FAISS index + SQLite metadata (text, timestamp, importance, source)
- [ ] `embed()` function: OpenAI text-embedding-3-small (or local e5-large via sentence-transformers)
- [ ] `importance_score()`: recency decay × role weight × reference count × semantic density
- [ ] CLI interface: `store`, `query`, `feedback`, `benchmark` commands
- [ ] Benchmark harness: synthetic conversation dataset (20 conversations, 50 messages each)

### Success Criteria

- [ ] Learned metric: recall@5 improvement ≥ 10% over cosine after 50 feedback rounds
- [ ] Context curvature: retrieval relevance score ≥ 15% improvement on topic-specific queries
- [ ] Latency: < 50ms overhead per query on top of base FAISS search

---

## Phase 2: Lambda Layer (If MVP Validates)

**Goal:** Encode persistent knowledge as retrieval biases, not context tokens.

**Files:** `lambda_layer.py`, `lambda_compiler.py`

### Lambda Mechanisms

- [ ] **Concept Anchors:** Gaussian attractors in embedding space. Each anchor = (center_embedding, radius, boost_factor). Memories near an anchor get retrieval boost without being in context
- [ ] **Category Biases:** Global boost/penalty per semantic category. "Always prioritize security findings" = +0.3 boost to security-tagged memories
- [ ] **Query Projection:** Learned low-rank matrix (I + UV^T) that rotates queries toward persistent interests. Trained from long-term usage patterns

### Lambda Compiler

- [ ] Parse system prompt into semantic chunks
- [ ] Embed each chunk
- [ ] Generate concept anchors from high-importance chunks
- [ ] Extract category keywords → category biases
- [ ] Train query projection from (prompt_query, expected_relevant_memory) pairs
- [ ] Serialize compiled Lambda state to disk

### Benchmark

- [ ] Compare: (a) system prompt prepended as context vs (b) Lambda biases with no system prompt in context
- [ ] Measure: retrieval quality at conversation turns 1, 10, 50, 100
- [ ] Hypothesis: Lambda maintains quality as conversation grows; prepended prompt degrades due to attention dilution

---

## Phase 3: Full System Integration (If Lambda Validates)

**Goal:** Wire all components into a production-ready memory service.

**Structure:**
```
tensor-memory/
├── core/
│   ├── metric.py          # Learned similarity (g_μν)
│   ├── lambda_layer.py    # Persistent retrieval biases (Λg_μν)
│   ├── curvature.py       # Context-dependent warping (G_μν)
│   ├── stress_energy.py   # Importance scoring (T_μν)
│   ├── geodesic.py        # Multi-hop iterative retrieval
│   └── compaction.py      # Gravitational collapse
├── api/
│   └── server.py          # FastAPI REST endpoints
├── compiler/
│   └── lambda_compiler.py # System prompt → Lambda biases
├── storage/
│   ├── faiss_store.py     # Vector index
│   └── sqlite_meta.py     # Metadata + importance scores
├── benchmarks/
│   ├── datasets/          # Synthetic conversation data
│   └── harness.py         # A/B testing framework
├── tensor_memory.py       # Main system class
└── README.md
```

### Components

- [ ] Geodesic reasoning: momentum-based iterative retrieval (walk through embedding space)
- [ ] Compaction engine: importance-threshold partitioning + horizon encoding
- [ ] REST API: store, retrieve, feedback, add_context, add_rule, add_synonym, export/import
- [ ] State serialization: full system state to/from disk
- [ ] Integration tests: end-to-end conversation simulation

---

## Phase 4: Paper (If Results Are Significant)

**Title (working):** "Lambda Memory: Information-Geometry-Inspired Persistent Knowledge Encoding for AI Agent Systems"

**Key contributions to document:**
1. Lambda-as-retrieval-bias: encoding persistent knowledge into the similarity function
2. Context curvature: dynamic retrieval warping from conversation state
3. Formal connection to information geometry (Fisher metric, statistical manifold curvature)
4. Benchmark results vs standard RAG, MemOS, and prepended-prompt baselines

**Target venue:** NeurIPS 2026 Workshop on Memory in AI Systems (or similar)

---

## Verification Commands

```bash
# Run MVP benchmarks
python tensor_memory_mvp.py benchmark --trials 100 --feedback-rounds 50

# Run Lambda comparison
python lambda_compiler.py compile --input system_prompt.txt --output lambda_state.json
python tensor_memory_mvp.py benchmark --lambda lambda_state.json --conversations 20

# Run full system tests
pytest tests/ -v --cov=core --cov-report=term-missing

# Latency profiling
python -m cProfile -s cumtime tensor_memory_mvp.py benchmark --trials 100
```

---

**IMPLEMENTATION PLAN COMPLETE. END OF LINE.**
