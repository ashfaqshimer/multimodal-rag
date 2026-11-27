"""Retrieve: embed the query, search with an optional type filter, return cited units.

Refuses to query an index built with a different embedding model or dimension.
Optional hybrid mode fuses BM25 over the same search texts (reciprocal-rank fusion),
so exact part numbers are not smeared by dense vectors.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from . import llm
from .config import ConfigError, settings
from .store import Hit, get_store


class IndexError_(ConfigError):
    """The index is missing, stale, or was built with a different embedding model."""


@dataclass
class RetrievalResult:
    hits: list[Hit]
    timings_ms: dict = field(default_factory=dict)


def index_report() -> dict:
    p = settings().index_report_path
    if not p.exists():
        raise IndexError_("No index found. Build it first:  python -m scripts.build_index")
    return json.loads(p.read_text(encoding="utf-8"))


def check_index() -> dict:
    s = settings()
    rep = index_report()
    if rep["embed_model"] != s.embed_model:
        raise IndexError_(f"Index was built with {rep['embed_model']!r} but EMBED_MODEL is {s.embed_model!r}. "
                          "Rebuild the index (python -m scripts.build_index) or restore the old setting.")
    if s.embed_dimensions and rep["embed_dimensions"] != s.embed_dimensions:
        raise IndexError_(f"Index has {rep['embed_dimensions']} dims but EMBED_DIMENSIONS is {s.embed_dimensions}. "
                          "Rebuild the index.")
    if get_store().count() == 0:
        raise IndexError_("The vector store is empty. Rebuild the index (python -m scripts.build_index).")
    return rep


# ---------------------------------------------------------------- BM25

_TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
_bm25 = None


def _tokens(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    # also index hyphen-free forms so "2840-01-246-4322" matches "2840012464322"
    return toks + [t.replace("-", "") for t in toks if "-" in t]


def _bm25_index():
    global _bm25
    if _bm25 is None:
        from rank_bm25 import BM25Okapi
        units = get_store().all_units()
        _bm25 = (BM25Okapi([_tokens(u.search_text) for u in units]), units)
    return _bm25


def _bm25_search(question: str, k: int, unit_type: str | None) -> list[Hit]:
    bm, units = _bm25_index()
    scores = bm.get_scores(_tokens(question))
    order = sorted(range(len(units)), key=lambda i: -scores[i])
    out = []
    for i in order:
        if scores[i] <= 0:
            break
        if unit_type and units[i].type != unit_type:
            continue
        out.append(Hit(units[i], float(scores[i])))
        if len(out) == k:
            break
    return out


def _fuse(vec: list[Hit], lex: list[Hit], k: int, w_lex: float) -> list[Hit]:
    """Normalised score fusion: (1-w)*minmax(cosine) + w*(bm25/max_bm25).

    A unit found only by BM25 gets the lowest vector score in the candidate list.
    """
    keep: dict[str, Hit] = {h.unit.id: h for h in lex}
    keep.update({h.unit.id: h for h in vec})
    vs = {h.unit.id: h.score for h in vec}
    vmin, vmax = (min(vs.values()), max(vs.values())) if vs else (0.0, 0.0)
    vrange = vmax - vmin
    lmax = max((h.score for h in lex), default=0.0) or 1.0
    ls = {h.unit.id: h.score / lmax for h in lex}
    fused = {}
    for uid in keep:
        v = (vs.get(uid, vmin) - vmin) / vrange if vrange > 0 else 0.0
        fused[uid] = (1 - w_lex) * v + w_lex * ls.get(uid, 0.0)
    ranked = sorted(fused, key=lambda uid: -fused[uid])[:k]
    return [Hit(keep[uid].unit, round(fused[uid], 4)) for uid in ranked]


# ---------------------------------------------------------------- figure -> table linking

_siblings = None
MAX_LINKED_PER_FIGURE = 2


def _table_siblings() -> dict[tuple[str, int], list]:
    """(document_id, page) -> table units on that page. A parts illustration and its parts list
    share a page, so a retrieved figure brings its table with it."""
    global _siblings
    if _siblings is None:
        _siblings = {}
        for u in get_store().all_units():
            if u.type == "table" and u.provenance.is_sourced:
                _siblings.setdefault((u.provenance.document_id, u.provenance.page), []).append(u)
    return _siblings


def _link_tables(hits: list[Hit], k: int) -> list[Hit]:
    sib = _table_siblings()
    seen = {h.unit.id for h in hits}
    out: list[Hit] = []
    for h in hits:
        out.append(h)
        if h.unit.type != "figure":
            continue
        p = h.unit.provenance
        for t in sib.get((p.document_id, p.page), [])[:MAX_LINKED_PER_FIGURE]:
            if t.id not in seen:
                seen.add(t.id)
                linked = t.model_copy(update={"meta": {**t.meta, "linked_from": h.unit.id}})
                out.append(Hit(linked, h.score))
    return out[:k]


# ---------------------------------------------------------------- public API

def retrieve(question: str, k: int = 5, unit_type: str | None = None, mode: str | None = None) -> RetrievalResult:
    return retrieve_batch([question], k, unit_type, mode)[0]


def retrieve_batch(questions: list[str], k: int = 5, unit_type: str | None = None,
                   mode: str | None = None) -> list[RetrievalResult]:
    """Embeds all questions in batched calls, then searches each one."""
    s = settings()
    mode = (mode or s.retrieval_mode).lower()
    check_index()
    t0 = time.perf_counter()
    vecs = llm.embed(questions)
    embed_ms = (time.perf_counter() - t0) * 1000 / max(1, len(questions))
    store = get_store()
    out = []
    for q, v in zip(questions, vecs):
        t1 = time.perf_counter()
        if mode == "hybrid":
            depth = max(50, k)
            hits = _fuse(store.search(v, depth, unit_type), _bm25_search(q, depth, unit_type), k, s.bm25_weight)
        else:
            hits = store.search(v, k, unit_type)
        # fail closed: an unsourced unit is never a result
        hits = [h for h in hits if h.unit.provenance.is_sourced]
        if s.link_figure_tables and unit_type is None:
            hits = _link_tables(hits, k)
        out.append(RetrievalResult(hits, {"embed_ms": round(embed_ms, 1),
                                          "search_ms": round((time.perf_counter() - t1) * 1000, 1),
                                          "mode": mode}))
    return out
