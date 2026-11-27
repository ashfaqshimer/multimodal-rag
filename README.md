# Multimodal RAG over technical manuals

Retrieve-by-text, answer-with-artefact. You ask a question and get the real figure, or the
table rows with the ones used highlighted, plus a `document > page > unit` citation. If no
sourced unit supports an answer, the system says so instead of guessing.

Lab report and evidence: [`docs/REPORT.md`](docs/REPORT.md).

## Layout
| Path | What |
|---|---|
| `rag/app/config.py` | the only module that reads the environment |
| `rag/app/llm.py` | the only module that calls model APIs (embeddings, chat, vision) |
| `rag/app/ingest.py` | page routing, OCR gate, figure/table/text units with provenance |
| `rag/app/enrich.py` | figure captions (vision model) and table linearisation, which together form the `search_text` |
| `rag/app/store.py` | Qdrant or in-memory store; units without provenance are refused at write time |
| `rag/app/retrieve.py`, `generate.py` | vector or hybrid retrieval; answer with artefact or abstain |
| `rag/app/server.py` | FastAPI: `/query`, `/health`, `/examples`, `/artefact/{unit}` |
| `rag/eval/` | gold-set metrics and the one-command evaluation (Layers A, B, C) |
| `rag/scripts/` | readiness checks, data fetch, routing report, index build, gold build |
| `web/` | Next.js UI, a thin client over the API |
| `docker-compose.yml` | Qdrant (REST and dashboard on 6333) |

## Models
| Role | Provider | Default |
|---|---|---|
| Embeddings | OpenRouter (free) | `nvidia/nemotron-3.5-embed-1b:free`, 1024 dims |
| Vision captions, figure answers, text answers, judge | Anthropic | `claude-haiku-5-5` |

Every provider and model comes from `rag/.env`; nothing is hard-coded. Anthropic has no
embeddings API, so embeddings always go through OpenRouter. Free OpenRouter endpoints are
only for public datasets: every corpus used here is public.

## Run

After the one-time setup below, `.\dev.ps1` (PowerShell) or `./dev.sh` (bash) from the repo root starts Qdrant, the API (:8000,
auto-reload) and the UI (:3000) together; Ctrl+C stops the API and UI.

Prerequisites: Docker, [uv](https://docs.astral.sh/uv/), Node 20+. Commands use Git Bash
paths on Windows; on macOS or Linux, use `.venv/bin/python` instead.

```bash
# 1. vector DB
docker compose up -d                              # dashboard: http://localhost:6333/dashboard

# 2. Python service (from rag/)
cd rag
uv venv --python 3.12 .venv
uv pip install -p .venv -r requirements.txt
cp .env.example .env                              # fill in OPENROUTER_API_KEY and ANTHROPIC_API_KEY
.venv/Scripts/python -m pytest -q                 # 27 wiring tests, no network
.venv/Scripts/python -m scripts.check_qdrant
.venv/Scripts/python -m scripts.check_models      # T1 readiness log -> data/readiness_log.json

# 3. data (all public)
.venv/Scripts/hf download enginuity2025/enginuity-bench --repo-type dataset \
  --include "task-2-question-answering/*" --local-dir data/enginuity
.venv/Scripts/hf download enginuity2025/enginuity-bench --repo-type dataset \
  --include "task-1-component-identification/pdfs/data-7.pdf" --local-dir data/enginuity
.venv/Scripts/python -m scripts.fetch_vidore      # 7 PDFs + queries/qrels, pinned revision

# 4. build the index and the gold set
.venv/Scripts/python -m scripts.route_report      # optional: Stage 1 evidence for data-7.pdf
.venv/Scripts/python -m scripts.build_index       # ingest -> captions -> embed -> Qdrant
.venv/Scripts/python -m scripts.build_gold        # data/qa.json (134 questions) + data/examples.json

# 5. API and UI
.venv/Scripts/python -m uvicorn app.server:app --port 8000
cd ../web && cp .env.example .env.local && npm install && npm run dev   # http://localhost:3000

# 6. evaluation (from rag/)
.venv/Scripts/python -m eval.run_eval --name baseline                        # Layer A + C
.venv/Scripts/python -m eval.run_eval --name baseline-b --layers B C --sample 20
.venv/Scripts/python -m eval.run_eval --name hybrid --mode hybrid
.venv/Scripts/python -m eval.run_eval --compare baseline hybrid             # ids that moved
```

Reports go to `rag/data/eval/<name>/report.json`, with per-question results.

### Cost and rate limits
- The index has **3,251 units** (2,713 text, 352 figures, 186 tables). Embedding them at
  `EMBED_BATCH=32` takes about 102 OpenRouter calls, more than the free tier's 50 calls a
  day; with 10 credits the cap rises to 1,000 a day. Raise `EMBED_BATCH` to shrink the call
  count, or build one corpus at a time (`--corpus enginuity-t2`).
  The measured build used `EMBED_BATCH=128`: 26 calls, 267 s end to end.
- Captioning costs 352 Haiku vision calls, made once: captions are cached by image, prompt
  version and model.
- Every result is cached (ingest, captions, embeddings), so a rebuild that changes nothing costs 0 model calls.
- A query costs 1 OpenRouter call (query embedding) and 1 Anthropic call (answer).

### When something is wrong
`GET /health` and the status badge in the UI list each problem with the fix: a missing key,
no index, or an index built with a different embedding model or dimension (rebuild it). A
model that is retired or rate-limited returns HTTP 502 naming the role and model; a
configuration problem returns 503.

## Data handling
- `rag/.env` and `rag/data/` (PDFs, caches, index, eval reports) are git-ignored.
- Only public datasets are sent to the free OpenRouter endpoints.
- The course brief PDF is kept out of the repository.
