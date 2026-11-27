"""build_index: ingest > enrich > embed > upsert, then write the index report.

The index report records which embedding model built the index (checked at query time),
unit counts per type, rejected units, OCR-failed pages and timings (Layer C).
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import enrich as enrich_mod
from . import llm
from .config import settings
from .ingest import EnginuityT2Loader, IngestResult, PdfLoader
from .schemas import Artefact, Provenance, Unit
from .store import get_store

INGEST_VERSION = "v4"  # bump when ingest logic changes, to invalidate the ingest cache


def corpus_sources(name: str) -> list[tuple[str, Path]]:
    """('pdf', path) or ('enginuity-t2', root) entries for a corpus name."""
    d = settings().data_dir
    if name == "enginuity-t2":
        return [("enginuity-t2", d / "enginuity" / "task-2-question-answering")]
    if name == "data-7":
        return [("pdf", d / "enginuity" / "task-1-component-identification" / "pdfs" / "data-7.pdf")]
    if name == "vidore":
        return [("pdf", p) for p in sorted((d / "vidore" / "pdfs").glob("*.pdf"))]
    raise ValueError(f"unknown corpus {name!r} (known: enginuity-t2, data-7, vidore)")


def _ingest_one(kind: str, path: str, data_dir: str) -> IngestResult:
    """Run in a worker process. Cached on disk by file hash + INGEST_VERSION."""
    path, data_dir = Path(path), Path(data_dir)
    if kind == "enginuity-t2":
        return EnginuityT2Loader(path, data_dir / "artefacts").load()
    h = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cache = data_dir / "cache" / "ingest" / f"{path.stem}-{h}-{INGEST_VERSION}.json"
    if cache.exists():
        return _result_from_json(json.loads(cache.read_text(encoding="utf-8")))
    res = PdfLoader(path, path.stem, data_dir / "artefacts").load()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(_result_to_json(res)))
    return res


def _result_to_json(res: IngestResult) -> dict:
    return {"units": [u.model_dump(mode="json") for u in res.units],
            "pages": [asdict(p) for p in res.pages],
            "review_queue": [asdict(r) for r in res.review_queue]}


def _result_from_json(d: dict) -> IngestResult:
    from .ingest import PageSignals, ReviewItem
    return IngestResult(units=[Unit.model_validate(u) for u in d["units"]],
                        pages=[PageSignals(**p) for p in d["pages"]],
                        review_queue=[ReviewItem(**r) for r in d["review_queue"]])


def ingest_corpora(corpora: list[str], workers: int = 4, log=print) -> list[IngestResult]:
    s = settings()
    jobs = [(kind, str(p), str(s.data_dir)) for c in corpora for kind, p in corpus_sources(c)]
    missing = [j[1] for j in jobs if not Path(j[1]).exists()]
    if missing:
        raise FileNotFoundError(f"corpus files missing: {missing} (see README for download commands)")
    log(f"ingesting {len(jobs)} source(s) with {workers} workers (cached after the first run)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_ingest_one, *zip(*jobs)))
    for (_, path, _), r in zip(jobs, results):
        log(f"  {Path(path).name}: units {r.unit_type_counts()} pages {r.page_class_counts()} "
            f"review {len(r.review_queue)}")
    return results


def build_index(corpora: list[str], inject_bad_unit: bool = False, workers: int = 4, log=print) -> dict:
    s = settings()
    s.require_keys()
    store = get_store()
    calls0, hits0 = llm.STATS.calls, llm.STATS.cache_hits
    t_all = time.perf_counter()

    # ---- ingest (parallel over files, cached)
    t0 = time.perf_counter()
    results = ingest_corpora(corpora, workers, log)
    units = [u for r in results for u in r.units]
    pages = [p for r in results for p in r.pages]
    review = [rv for r in results for rv in r.review_queue]
    t_ingest = time.perf_counter() - t0
    log(f"  {len(units)} raw units from {len(pages)} pages in {t_ingest:.0f}s")

    # ---- enrich
    t0 = time.perf_counter()
    units, enrich_rejected = enrich_mod.enrich(units, log=log)
    t_enrich = time.perf_counter() - t0
    calls_enrich = llm.STATS.calls - calls0
    log(f"  enriched {len(units)} units, rejected {len(enrich_rejected)} in {t_enrich:.0f}s ({calls_enrich} model calls)")

    if inject_bad_unit:  # E4.2: show the write-time provenance fence rejecting a unit
        units.append(Unit(type="text", search_text="Orphan paragraph with no page number.",
                          artefact=Artefact(text="Orphan paragraph with no page number."),
                          provenance=Provenance(document_id="injected", page=None, unit_id="injected:no-page")))

    # ---- embed
    t0 = time.perf_counter()
    c1 = llm.STATS.calls
    vectors = llm.embed([u.search_text for u in units])
    dim = len(vectors[0])
    t_embed = time.perf_counter() - t0
    calls_embed = llm.STATS.calls - c1
    log(f"  embedded {len(units)} units, dim={dim}, in {t_embed:.0f}s ({calls_embed} calls)")

    # ---- upsert (provenance enforced here, fail closed)
    t0 = time.perf_counter()
    store.reset(dim)
    store_rejected = store.upsert(units, vectors)
    t_upsert = time.perf_counter() - t0
    n = store.count()
    log(f"  upserted {n} units, rejected at write: {len(store_rejected)}")

    by_type: dict[str, int] = {}
    by_doc: dict[str, int] = {}
    written = {r.unit_id for r in store_rejected}
    for u in units:
        if u.id in written:
            continue
        by_type[u.type] = by_type.get(u.type, 0) + 1
        by_doc[u.provenance.document_id.split("/")[0]] = by_doc.get(u.provenance.document_id.split("/")[0], 0) + 1

    from collections import Counter
    report = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "embed_model": s.embed_model,
        "embed_dimensions": dim,
        "embed_mode": "image" if s.embed_images else "caption",
        "caption_model": s.role("vision").model,
        "caption_prompt_version": enrich_mod.CAPTION_PROMPT_VERSION,
        "vector_backend": s.vector_backend,
        "collection": s.qdrant_collection,
        "corpora": corpora,
        "units_indexed": n,
        "units_per_type": by_type,
        "units_per_document": by_doc,
        "pages_total": len(pages),
        "page_classes": dict(Counter(p.cls for p in pages)),
        "ocr_outcomes": dict(Counter(p.ocr["status"] for p in pages if p.ocr)),
        "failed_ocr_pages": [{"document_id": r.document_id, "page": r.page, **r.detail} for r in review],
        "rejected_enrich": [asdict(r) for r in enrich_rejected],
        "rejected_store": [asdict(r) for r in store_rejected],
        "timings_s": {"ingest": round(t_ingest, 1), "enrich": round(t_enrich, 1), "embed": round(t_embed, 1),
                      "upsert": round(t_upsert, 1), "total": round(time.perf_counter() - t_all, 1)},
        "model_calls": {"enrich": calls_enrich, "embed": calls_embed,
                        "cache_hits": llm.STATS.cache_hits - hits0},
    }
    s.index_report_path.write_text(json.dumps(report, indent=2))
    log(f"index report -> {s.index_report_path}")
    return report
