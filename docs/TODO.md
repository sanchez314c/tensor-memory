# TODO

## Known Issues

**Lambda MRR regression**
The Lambda layer improves Recall but degrades MRR (Mean Reciprocal Rank). The Gaussian boost radius (0.3 default) is broad enough to pull irrelevant memories up in ranking even when the exact match is already #1. Needs per-anchor radius calibration or a narrower default.
Tracking: `results/eval_harness_results.json` — compare lambda_recall vs lambda_mrr.

**UMAP endpoint latency**
On stores > 10K memories, `/api/umap` takes 5-15+ seconds. The result is cached by store hash, so it only recomputes on new memories, but the first-call latency is noticeable.
Options: background precompute, pagination, or disable for large stores.

**State save is not atomic**
Files are saved one by one (store.json, then store_embeddings.npy, etc.). A crash mid-save can leave inconsistent state. Workaround: backup `data/state/` before major changes.

**Embedding cache uses pickle**
`embed_cache.pkl` uses Python pickle for serialization. Unsafe for untrusted sources, not portable across Python versions. Should migrate to `numpy.savez` for the vectors + JSON for the SHA256 keys.

**No rate limiting**
The API has no rate limiting. The `/api/umap` endpoint in particular can be used to DoS a machine via CPU-intensive UMAP computation.

## Research Work Remaining

- [ ] Finish the NeurIPS 2026 workshop paper draft (`paper/tensor-memory-paper.md`)
- [ ] Formalize the Fisher-Rao / Mahalanobis connection more rigorously (`paper/sections/math-formalization.md`)
- [ ] Calibrate Lambda boost radius to fix MRR regression
- [ ] Test with different embedding dimensions (e.g., 1536 for text-embedding-3-small)
- [ ] Evaluate whether curvature coherence threshold should be learnable
- [ ] Run ablation on the saddle-point escape strategy (is seeding 4 columns optimal?)

## Feature Work

- [ ] `--state-dir` CLI flag (currently only configurable via `TENSO_STATE_DIR` env var)
- [ ] Proper token counting (current compactor uses chars/4 heuristic, not a real tokenizer)
- [ ] Streaming query results via Server-Sent Events
- [ ] Web UI search history
- [ ] Configurable Lambda auto-detect patterns (current list is hardcoded in `auto_tagger.py`)

## Technical Debt

- Test coverage for `api/chat.py` is thin. The unit tests focus on the core engine; the chat endpoints are only tested manually.
- `_sanitize_for_json()` is duplicated in `api/routes.py` and `api/chat.py`. Should be in a shared util module.
- No CI/CD. Tests run manually.
- `benchmarks/generate_data.py` generates data deterministically with seed 42, but the eval harness uses its own seeded data. These could be unified.

## Ideas (Not Committed)

- FAISS backend option for > 100K vectors (VectorStore swap-out)
- WebSocket streaming for benchmark progress
- Integration as a custom retriever in LangChain
- Visual embedding space explorer with curvature overlay
- Multi-user session isolation for demo deployment
