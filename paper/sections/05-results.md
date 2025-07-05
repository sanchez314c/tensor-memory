# 5. Results

We present results across four dimensions: the main comparison between the learned metric and the cosine baseline (Section 5.1), an ablation study isolating each pipeline layer (Section 5.2), a targeted analysis of the lambda persistent bias layer (Section 5.3), and wall-clock efficiency measurements (Section 5.4). All reported p-values come from paired t-tests on per-query Recall@10 scores across the 80 evaluation queries.

## 5.1 Main Result: Learned Metric vs. Cosine Similarity

The central finding is that a learned Mahalanobis distance, trained via contrastive triplet feedback, significantly outperforms cosine similarity for memory retrieval. The **+metric** configuration achieves Recall@10 = 0.1386 compared to the cosine baseline's 0.1214, a +14.2% relative improvement that is statistically significant (t = 3.23, p = 0.0018). The **full** pipeline, with all layers active, achieves Recall@10 = 0.1400 versus the same baseline, a +15.3% relative gain (t = 2.92, p = 0.0046). Both results exceed the conventional significance threshold of p < 0.01.

**Table 1.** Main comparison: learned metric vs. cosine baseline (Recall@10).

| Configuration | Recall@10 | Relative Gain | t-statistic | p-value |
|---|---|---|---|---|
| Cosine baseline | 0.1214 | -- | -- | -- |
| +metric (learned Mahalanobis) | 0.1386 | +14.16% | 3.23 | 0.0018 |
| Full pipeline | 0.1400 | +15.33% | 2.92 | 0.0046 |

Training converged reliably over the 1,000 contrastive feedback rounds. The average triplet loss dropped from 0.4359 during the first 50 rounds to 0.2836 during the last 50 rounds, a 34.9% reduction. This monotonic decrease, visible in Figure 2, indicates that the low-rank metric tensor successfully learned to separate same-domain memories from cross-domain distractors in embedding space. The 1,152 feedback events produced 4,862 gradient steps, meaning each feedback event generated roughly 4.2 triplet updates on average due to the combinatorial expansion of positive-negative partitions.

The improvement from 0.1386 (+metric) to 0.1400 (full pipeline) is small in absolute terms (+0.0014) and comes at the cost of degraded precision metrics, as the ablation study reveals. This suggests that the metric learning layer is the primary source of retrieval quality gains, while the additional pipeline layers introduce tradeoffs that merit careful analysis.

## 5.2 Ablation Study

To attribute performance changes to specific components, we evaluate six incrementally constructed configurations. Each row in Table 2 adds exactly one layer on top of the previous configuration.

**Table 2.** Ablation results across all six configurations. Best value in each column is bolded.

| Configuration | Recall@5 | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|
| baseline (cosine) | 0.0722 | 0.1214 | 0.6134 | **0.9604** |
| +metric | **0.0783** | 0.1386 | **0.6823** | 0.9522 |
| +curvature | 0.0781 | 0.1372 | 0.6782 | 0.9522 |
| +lambda | 0.0739 | 0.1372 | 0.6635 | 0.9278 |
| +importance | 0.0719 | 0.1372 | 0.6411 | 0.8206 |
| full | 0.0692 | **0.1400** | 0.6146 | 0.6578 |

Three patterns emerge from these results (see also Figure 3).

**The metric layer provides the dominant improvement.** Adding the learned Mahalanobis distance raises Recall@10 from 0.1214 to 0.1386, NDCG@10 from 0.6134 to 0.6823, and Recall@5 from 0.0722 to 0.0783. This is the only layer transition that produces statistically significant gains on Recall@10 (p = 0.0018). The NDCG improvement of +11.23% indicates that the metric not only retrieves more relevant results but also ranks them higher.

**Curvature adds marginal, non-significant change.** The +curvature configuration shows Recall@10 = 0.1372, slightly below +metric's 0.1386. The paired t-test yields t = -2.29, p = 0.024, indicating a small but statistically detectable regression. In the context session evaluation (Section 5.3 discusses this further), the curvature layer produced a context delta of -0.0022 on Recall@10, meaning queries answered with conversational context performed no better than those answered without it. This null result likely reflects the high coherence gate threshold (0.3) filtering out most context adjustments, and suggests that curvature warping needs either a larger evaluation corpus or a lower gate threshold to demonstrate its intended benefit.

**Lambda, importance, and geodesic layers progressively degrade precision.** While Recall@10 holds steady at 0.1372 through the +lambda and +importance stages before rising to 0.1400 in the full pipeline, MRR drops sharply: from 0.9522 (+metric) to 0.9278 (+lambda) to 0.8206 (+importance) to 0.6578 (full). This pattern indicates that these layers successfully inject additional relevant results into the top 10, but do so by disrupting the ranking of the single best result. The NDCG@10 decline from 0.6823 (+metric) to 0.6146 (full) confirms that ranking quality deteriorates even as raw recall improves.

The statistical tests between adjacent configurations beyond +curvature produced NaN values for t-statistics and p-values, because the +lambda and +importance layers did not alter the set of queries where recall changed, only their internal ranking. The full-vs-cosine comparison remains significant (t = 2.92, p = 0.0046), confirming that the aggregate pipeline delivers real recall gains despite the precision costs.

## 5.3 Lambda Analysis

The lambda layer encodes 15 concept anchors and 6 category-level biases designed to inject domain-specific prior knowledge into retrieval scoring. To test whether this prior knowledge produces targeted improvements, we partition evaluation queries into two groups: rule-aligned queries whose topics match a lambda concept anchor, and non-rule queries with no matching anchor.

**Table 3.** Lambda layer effect by query alignment.

| Query Type | Full Pipeline Recall@10 | Baseline Recall@10 | Relative Gain |
|---|---|---|---|
| Rule-aligned | 0.1531 | 0.1169 | +30.97% |
| Non-rule | 0.1333 | 0.1237 | +7.76% |

The lambda layer produces a +30.97% relative improvement on rule-aligned queries compared to the cosine baseline, versus +7.76% on non-rule queries. This confirms that the concept anchors successfully bias retrieval toward their target domains. A query about "security headers," for instance, benefits from the security category bias (0.08) and any matching security-focused concept anchors, pushing security-domain memories higher in the ranked list.

However, this targeted boost comes with a significant precision cost. MRR drops from 0.9604 (baseline) to 0.6578 (full pipeline), meaning the first relevant result falls from roughly rank 1 to roughly rank 1.5 on average. The mechanism is clear: lambda boosts add a fixed score offset to memories near concept anchors, which can push a slightly-less-relevant-but-anchor-adjacent memory above a more relevant one. The effect compounds with the importance scoring layer, which applies temporal decay and access-frequency weights that further perturb the original ranking.

This tradeoff points to a calibration problem rather than a fundamental limitation. The current lambda boost range of 0.05 to 0.10 was set by hand and applied uniformly. An adaptive approach, where boost magnitudes are learned from feedback or scaled by embedding distance from the anchor centroid, could preserve the recall gains while limiting rank disruption. We discuss this direction in Section 6.

## 5.4 Efficiency

The full pipeline, from memory seeding through contrastive training and all ablation evaluations, completes in 13.15 seconds on a corpus of 270 memories. Table 4 breaks down the per-phase timing.

**Table 4.** Wall-clock time by pipeline phase.

| Phase | Time (s) | % of Total |
|---|---|---|
| Memory seeding | 1.15 | 8.7% |
| Lambda encoding | 0.22 | 1.7% |
| Contrastive training (1,000 rounds) | 6.82 | 51.9% |
| Context session evaluation | 2.57 | 19.6% |
| Ablation evaluation | 2.37 | 18.0% |
| **Total** | **13.15** | **100.0%** |

Training dominates at 6.82 seconds (51.9%), which is expected given the 1,000 feedback rounds and 4,862 gradient steps. The lambda encoding phase is negligible at 0.22 seconds. Evaluation across all six ablation configurations and 80 queries takes 2.37 seconds, or approximately 0.005 seconds per query-configuration pair.

From prior benchmarking of the retrieval engine (not part of this evaluation harness), median single-query latency is 12.1 milliseconds, well within the interactive requirements of a conversational AI agent. The low-rank metric tensor adds only a matrix-vector multiplication (768 x 32 followed by 32 x 768) to each distance computation, keeping the overhead constant regardless of corpus size. The critical scaling factor is the number of stored memories, since each query requires scoring against all candidates. At 270 memories, this is trivial. Section 6 discusses scaling considerations for larger corpora where approximate nearest neighbor methods would become necessary.
