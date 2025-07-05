# 4. Experimental Setup

We evaluate the Tensor Memory retrieval pipeline on a domain-classified technical knowledge corpus. The evaluation measures whether each layer of the tensor pipeline (learned metric, curvature warping, persistent bias, importance scoring) contributes meaningful retrieval gains over a vanilla cosine similarity baseline.

## 4.1 Dataset

The corpus consists of 270 technical knowledge memories spanning 6 domains: **programming**, **devops**, **security**, **data\_science**, **architecture**, and **debugging**, with exactly 45 memories per domain. Each memory is a concise, factual technical statement written to resemble the kind of knowledge an AI coding agent accumulates during real interactions. Examples include language-specific idioms ("Python's `functools.lru_cache` stores results keyed by function arguments"), operational recipes ("K8s liveness probes restart stuck containers; readiness probes remove pods from service endpoints"), and security rules ("bcrypt auto-salts passwords and includes the salt in the output hash").

Ground truth relevance is defined by domain membership: a memory is relevant to a query if and only if they share the same domain tag. Each memory carries both a domain label and a set of topical tags (e.g., `["python", "caching", "programming"]`). This domain-based relevance definition provides a clean, unambiguous ground truth that avoids the subjectivity of manual annotation while still testing the system's ability to distinguish semantically related but distinct technical topics.

| Statistic | Value |
|---|---|
| Total memories | 270 |
| Domains | 6 |
| Memories per domain | 45 |
| Relevant memories per query | 45 (one full domain) |
| Training queries | 50 |
| Evaluation queries | 80 |
| Context sessions | 15 |
| Lambda concept anchors | 15 |

## 4.2 Training Protocol

Training uses 50 queries distributed evenly across all 6 domains (approximately 8 per domain). Each query is a natural-language technical question such as "How do I cache function results in Python?" or "What is the circuit breaker pattern?"

The training loop runs for 1,000 contrastive feedback rounds. In each round, the system embeds the current query, retrieves the top 10 results under the active metric, and partitions them into positives (same domain as the query) and negatives (different domain). The system then submits the top 3 positive IDs and top 3 negative IDs as a single feedback event to the engine, which constructs multiple triplet combinations from these partitions and applies gradient updates to the metric tensor.

Every 100 rounds, a hard negative mining pass runs across all 50 training queries. For each query, the system retrieves the top 20 results and identifies the highest-scoring wrong-domain result (the hardest negative) paired with the highest-scoring correct-domain result. These maximally informative triplets are submitted as additional feedback events. This procedure produced 1,152 total feedback events and 4,862 metric gradient steps over the 1,000 rounds. The average triplet loss decreased from 0.436 (first 50 events) to 0.284 (last 50 events), confirming convergence. Total training time was 6.82 seconds.

## 4.3 Evaluation Protocol

Evaluation uses 80 queries that are entirely disjoint from the 50 training queries. The evaluation set contains 14 queries for programming, 14 for devops, 13 for security, 13 for data\_science, 13 for architecture, and 13 for debugging. Each query targets a specific subtopic within its domain (e.g., "Python tracemalloc for memory allocation tracking" targets the memory subtopic within debugging).

For context-sensitivity evaluation, 15 context sessions simulate multi-turn conversations. Each session has a topic (e.g., "k8s\_deployment"), a domain label, a sequence of user/assistant message pairs establishing conversational context, and 2 test queries. Each query is evaluated both with and without the session context active, allowing measurement of the curvature warping layer's effect on retrieval.

We report four metrics:

- **Recall@5** and **Recall@10** (primary): fraction of the 45 relevant memories retrieved in the top 5 or top 10 results.
- **NDCG@10**: normalized discounted cumulative gain, measuring ranking quality.
- **MRR**: mean reciprocal rank of the first relevant result.

Statistical significance is assessed with paired t-tests on per-query Recall@10 scores between adjacent ablation configurations. All 80 evaluation queries contribute paired observations.

## 4.4 Ablation Configurations

To isolate the contribution of each pipeline layer, we define six configurations that incrementally activate components:

1. **baseline**: Vanilla cosine similarity only. No learned metric, no curvature, no persistent bias, no importance scoring. This is the control condition.
2. **+metric**: Adds the learned Mahalanobis distance. The low-rank metric tensor trained via contrastive feedback replaces raw cosine similarity for scoring.
3. **+curvature**: Adds context-dependent covariance warping. Conversation context modulates the metric space through a coherence-gated covariance adjustment.
4. **+lambda**: Adds persistent bias through the lambda layer. Fifteen concept anchors and six category biases inject prior knowledge about domain importance.
5. **+importance**: Adds stress-energy importance scoring. Memory access patterns and temporal decay influence retrieval ranking.
6. **full**: All layers active, including geodesic distance computation.

Each configuration adds exactly one layer on top of the previous one, enabling clean attribution of performance changes to specific components.

## 4.5 Implementation Details

All experiments use a single embedding model and run on a single machine. Embeddings are generated by **nomic-embed-text** served through Ollama, producing 768-dimensional vectors. The embedding cache eliminates redundant API calls across evaluation rounds.

| Hyperparameter | Value |
|---|---|
| Embedding model | nomic-embed-text (Ollama) |
| Embedding dimensions | 768 |
| Metric rank (low-rank factorization) | 32 |
| Metric learning rate | 0.05 |
| Triplet margin | 0.5 |
| Curvature strength | 0.1 |
| Curvature coherence gate | 0.3 |
| Context rank | 16 |
| Lambda anchors | 15 |
| Lambda boost range | 0.05 -- 0.10 |
| Lambda radius | 0.3 |
| Training rounds | 1,000 |
| Hard negative mining interval | every 100 rounds |
| Random seed | 42 |

The metric tensor is parameterized as a rank-32 factorization of the full 768 x 768 Mahalanobis matrix, keeping the parameter count at 2 x 768 x 32 = 49,152 rather than 589,824 for the full matrix. The curvature layer uses a rank-16 context covariance estimate with a coherence gate threshold of 0.3, meaning context adjustments are suppressed when conversation embeddings lack directional agreement. The lambda layer encodes 15 concept anchors with boost values ranging from 0.05 to 0.10, plus 6 category-level biases (security: 0.08, programming: 0.05, devops: 0.04, architecture: 0.04, data\_science: 0.03, debugging: 0.03).

The full evaluation pipeline, from memory seeding through training and all ablation evaluations, completes in 13.15 seconds. Phase timings break down as: memory seeding 1.15s, lambda encoding 0.22s, contrastive training 6.82s, context session evaluation 2.57s, and ablation evaluation 2.37s.
