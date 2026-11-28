"""HTTP API for the UI and the evaluator.

POST /query   GET /health   GET /examples   GET /artefact/{unit_id}
Configuration problems -> 503 {error_kind: "config"}; model problems -> 502 {error_kind: "upstream"}.

Run (from rag/):  uvicorn app.server:app --port 8000
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import llm
from .config import ConfigError, settings
from .generate import answer
from .retrieve import check_index
from .store import get_store

app = FastAPI(title="Multimodal manual RAG")
app.add_middleware(CORSMiddleware, allow_origins=settings().cors_origins, allow_methods=["*"], allow_headers=["*"])

_last_model_error: dict | None = None
_lock = threading.Lock()


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(5, ge=1, le=20)
    type_filter: str | None = Field(None, pattern="^(text|figure|table)$")
    mode: str | None = Field(None, pattern="^(vector|hybrid)$")


@app.exception_handler(ConfigError)
async def _config_error(_: Request, e: ConfigError):
    return JSONResponse(status_code=503, content={"error_kind": "config", "message": str(e)})


@app.exception_handler(llm.ModelError)
async def _model_error(_: Request, e: llm.ModelError):
    global _last_model_error
    with _lock:
        _last_model_error = {"role": e.role, "model": e.model, "kind": e.kind, "reason": e.reason[:300],
                             "at": time.time()}
    fix = {"retired": "The slug is retired or has no endpoints: change it in rag/.env and restart.",
           "rate_limited": "Rate limited: wait a minute, or switch the role to another model.",
           "auth": "The API key was rejected: check the key in rag/.env.",
           "empty": "The model returned nothing: raise max_tokens or switch reasoning off."}.get(e.kind,
                                                                                                "Upstream model error: retry, or switch model.")
    return JSONResponse(status_code=502, content={"error_kind": "upstream", "role": e.role, "model": e.model,
                                                  "kind": e.kind, "message": e.reason[:300], "fix": fix})


@app.post("/query")
def query(q: QueryIn):
    return answer(q.question, k=q.k, unit_type=q.type_filter, mode=q.mode)


@app.get("/health")
def health():
    s = settings()
    problems = []
    index = None
    try:
        s.require_keys()
    except ConfigError as e:
        problems.append({"kind": "missing_key", "message": str(e), "fix": "Add the key to rag/.env and restart."})
    try:
        rep = check_index()
        index = {"embed_model": rep["embed_model"], "embed_dimensions": rep["embed_dimensions"],
                 "units": get_store().count(), "units_per_type": rep.get("units_per_type"),
                 "built_at": rep.get("built_at")}
    except ConfigError as e:
        problems.append({"kind": "index", "message": str(e), "fix": "python -m scripts.build_index"})
    except Exception as e:  # noqa: BLE001 - e.g. Qdrant down
        problems.append({"kind": "vector_db", "message": f"{type(e).__name__}: {e}",
                         "fix": "Start Qdrant: docker compose up -d (or VECTOR_BACKEND=memory)."})
    if _last_model_error and time.time() - _last_model_error["at"] < 600:
        e = _last_model_error
        problems.append({"kind": "model", "message": f"[{e['role']}] {e['model']}: {e['kind']}: {e['reason']}",
                         "fix": "Check the slug in rag/.env, or run python -m scripts.check_models."})
    return {"status": "ok" if not problems else "degraded", "problems": problems, "index": index,
            "models": {"embeddings": s.embed_model, **{r: f"{m.provider}:{m.model}" for r, m in s.roles.items()}},
            "retrieval_mode": s.retrieval_mode}


@app.get("/examples")
def examples():
    """Curated demo questions, one per answer path, each checked against the built index.
    data/examples.json, if present, overrides them (e.g. for a different corpus)."""
    p = settings().data_dir / "examples.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return DEMO_EXAMPLES


DEMO_EXAMPLES = [
    # answered with the exploded diagram; its two parts tables are linked in as sources
    {"type": "figure", "question": "For the stabilizer and cap-brace pieces at the bottom of the block (items 36, 37, "
                                   "38), do those come with the mounting hardware, or do I need to purchase the "
                                   "bolts and washers from the parts list as well?"},
    # answered with the parts table; row 7 (MS35338-48, qty 2) is highlighted
    {"type": "table", "question": "What is the part number and quantity of the lock washer on the cylinder block "
                                  "plates?"},
    # answered from TO_00-25-172CL-5 p.45: 50 ft preferred, 35 ft minimum, ARFF vehicle required below 50 ft
    {"type": "text", "question": "What is the minimum wing tip separation during rapid defueling, and what is "
                                 "required if it is less than 50 feet?"},
    # not in any indexed manual: the system abstains and says why
    {"type": "refusal", "question": "What is the takeoff thrust rating of the F-35 engine?"},
]


@app.get("/artefact/{unit_id:path}")
def artefact(unit_id: str):
    u = get_store().get(unit_id)
    if u is None:
        raise HTTPException(404, f"no unit {unit_id!r}")
    rel = u.artefact.image_path or u.artefact.table_image_path
    if not rel:
        raise HTTPException(404, f"unit {unit_id!r} has no file artefact")
    data_dir = settings().data_dir.resolve()
    path = (data_dir / rel).resolve()
    if not path.is_relative_to(data_dir) or not path.is_file():  # guard: never read outside data/
        raise HTTPException(403, "artefact path outside the data folder")
    return FileResponse(path)
