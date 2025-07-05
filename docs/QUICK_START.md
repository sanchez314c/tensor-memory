# Quick Start

## 1. Prerequisites

You need Ollama running locally with the embedding model:

```bash
# Install Ollama: https://ollama.ai
ollama pull nomic-embed-text
ollama serve   # or it may already be running
```

Verify: `curl http://localhost:11434/api/tags`

## 2. Set Up the Environment

```bash
git clone https://github.com/sanchez314c/tensor-memory.git
cd tensor-memory

conda create -n tensor-memory python=3.13 -y
conda activate tensor-memory
pip install -e ".[dev]"
```

## 3. Start the Server

```bash
./run-source-linux.sh serve
```

Open http://localhost:8765 — you'll see the web dashboard.

## 4. Add Your First Memories

Via the web UI, or from the CLI:

```bash
conda activate tensor-memory

tensor-memory add "Python decorators are syntactic sugar for higher-order functions"
tensor-memory add "Kubernetes pods are the smallest deployable unit"
tensor-memory add "SQL injection is prevented by parameterized queries"
tensor-memory add "CSRF tokens verify that requests come from your own forms"
tensor-memory add "The GIL prevents true Python thread parallelism on CPU"
```

## 5. Run a Query

```bash
tensor-memory query "how do I prevent web security vulnerabilities" --hops 3
```

You'll see results ranked by the full tensor pipeline, with a score breakdown showing how much each layer (base similarity, lambda boost, importance) contributed.

## 6. Try the Chat Interface

In the web UI, click the "Chat" tab. Ask questions — the system retrieves relevant memories and sends them to your local LLM as context.

Or via API:

```bash
curl -s -X POST http://localhost:8765/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What security practices should I follow?"}' \
  | python -m json.tool
```

## 7. Give Feedback to Train the Metric

After a query, note the IDs of results that were good and bad:

```bash
tensor-memory feedback \
  --query "web security vulnerabilities" \
  --good abc123 def456 \
  --bad ghi789
```

After 20-30 rounds of feedback, query quality measurably improves.

## 8. Encode a Persistent Rule

Rules become Gaussian attractors in embedding space — no context tokens consumed:

```bash
tensor-memory rule "Always prioritize security considerations in code"
```

From now on, security-related memories get a retrieval boost for all queries.

## 9. Check Engine Status

```bash
tensor-memory status
```

Shows memory count, metric training steps, lambda anchors, curvature state, cache stats.

## Run the Benchmarks

To validate the system against synthetic data:

```bash
./run-source-linux.sh generate   # ~30 seconds, creates data/*.json
python -m benchmarks.eval_harness   # ~12 seconds, validates hypotheses
```

Expected results:
- Full pipeline Recall@10: +15.3% vs baseline (p=0.0046)
- Metric alone: +14.2% Recall@10 (p=0.0018)
- Latency: 12.1ms median
