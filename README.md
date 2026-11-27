# Multimodal RAG over technical manuals

Retrieve-by-text, answer-with-artefact. Returns the real figure or table rows with a
`document > page > unit` citation. Brief: `Multi-Modal-RAG-V2.pdf`.

## Layout
- `rag/`: Python service (config, model calls, ingest, index, retrieve, generate, eval)
- `web/`: Next.js UI (thin client over the API)
- `docker-compose.yml`: Qdrant (REST and dashboard on 6333, gRPC on 6334)

## Models
| Role | Provider | Default |
|---|---|---|
| Embeddings | OpenRouter (free) | `nvidia/nemotron-3.5-embed-1b:free`, 1024 dims |
| Vision captions, figure answers, text answers, judge | Anthropic | `claude-haiku-5-5` |

Every provider and model comes from `rag/.env`. Anthropic has no embeddings API, so
embeddings always go through OpenRouter. Free OpenRouter endpoints are only for public
datasets.

## Run

```bash
# terminal 1: vector DB
docker compose up -d                       # dashboard: http://localhost:6333/dashboard

# terminal 2: service setup (from rag/)
uv venv --python 3.12 .venv
uv pip install -p .venv -r requirements.txt
cp .env.example .env                       # then fill in OPENROUTER_API_KEY and ANTHROPIC_API_KEY
.venv/Scripts/python -m pytest -q          # wiring tests, no network
.venv/Scripts/python -m scripts.check_qdrant
.venv/Scripts/python -m scripts.check_models   # T1 readiness log -> data/readiness_log.json

# data (tier A + smallest tier B PDF)
.venv/Scripts/hf download enginuity2025/enginuity-bench --repo-type dataset \
  --include "task-2-question-answering/*" --local-dir data/enginuity
.venv/Scripts/hf download enginuity2025/enginuity-bench --repo-type dataset \
  --include "task-1-component-identification/pdfs/data-7.pdf" --local-dir data/enginuity
```
