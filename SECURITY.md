# Security Policy

## Supported Versions

This is a research project at v0.4.0. Only the current version receives security attention.

## Threat Model

Tenso-Metric runs as a local service backed by Ollama. The API server (`api/server.py`) binds to `0.0.0.0:8765` by default. CORS is restricted to localhost origins by default, configurable via the `TENSO_CORS_ORIGINS` environment variable.

### What this system controls

- The embedding cache (`data/state/embed_cache.pkl`) is loaded via `pickle`. Deserializing pickled data from untrusted sources is unsafe. Don't load state files from untrusted parties.
- The vector store persists arbitrary text to `data/state/store.json`. There is no text sanitization on ingested memories. If the web UI is exposed publicly, users can store arbitrary strings.
- The LLM chat endpoint at `POST /api/chat` relays user input directly to the Ollama LLM client. Prompt injection is possible if you expose this endpoint publicly.

### What this system does NOT do

- No authentication on any endpoint.
- No rate limiting.
- No input length limits on memory text (other than Ollama's embedding timeout of 60s).
- No encryption of persisted state.

## Known Issues

**Pickle deserialization in embedding cache**
`embeddings.py` uses `pickle` to save and load the embedding cache (`save_cache` / `load_cache`). Python's `pickle` module can execute arbitrary code during deserialization. Never load a cache file you didn't generate yourself.

**Arbitrary port binding**
The server defaults to `0.0.0.0:8765`. On a machine with a public interface this exposes the full API to any network client.

**UMAP endpoint resource use**
`GET /api/umap` runs UMAP reduction on the full embedding matrix, cached by store hash. With tens of thousands of memories this can spike CPU and memory significantly.

## Recommendations

For local research use, the defaults are fine. If you put this behind any kind of public access:

1. Run the server on `127.0.0.1` instead of `0.0.0.0`.
2. Restrict CORS to your own origin.
3. Add an authentication layer in front (nginx basic auth, or a FastAPI dependency).
4. Don't load state files from untrusted sources.
5. If you fork this into production, replace pickle with a safe serialization format for the embedding cache.

## Reporting Issues

Open an issue on GitHub: https://github.com/sanchez314c/tensor-memory

For security-sensitive reports, contact J. Michaels directly via GitHub.
