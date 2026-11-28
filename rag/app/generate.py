"""Answer with the artefact.

Retrieve > drop unsourced > the top sourced hit decides the type >
  figure: the real image + page, plus a short grounded answer from the vision model
  table:  the exact structured rows (cited rows highlighted) + page, plus a grounded answer
  text:   the span + page, plus a grounded answer
If no sourced hit is left, or the sources do not contain the answer: ABSTAIN and say why.
"""
from __future__ import annotations

import re
import time

from . import llm
from .config import settings
from .retrieve import retrieve
from .schemas import Unit
from .store import Hit

NOT_FOUND = "NOT_IN_SOURCES"
SUPPORT_UNITS = 3
SUPPORT_CHARS = 1800

SYSTEM = f"""You help a field maintenance engineer using ONLY the sources provided.
Rules:
- Answer in at most 80 words, plainly, as an engineer would want it on a tablet.
- Every factual sentence ends with the id of the source it came from in square brackets, e.g. [{{id}}].
- Use only facts present in the sources (the figure image counts as a source). No outside knowledge.
- If the sources do not contain enough to answer, reply with exactly {NOT_FOUND} and nothing else."""


def _citation(u: Unit) -> dict:
    p = u.provenance
    return {"document_id": p.document_id, "page": p.page, "unit_id": p.unit_id, "label": p.citation(),
            "source_path": p.source_path}


def _source_entry(h: Hit, rank: int, cited_id: str | None) -> dict:
    u = h.unit
    preview = u.meta.get("caption") or u.search_text
    return {"rank": rank, "unit_id": u.id, "type": u.type, "score": round(h.score, 4),
            "citation": _citation(u), "cited": u.id == cited_id,
            "preview": re.sub(r"\s+", " ", preview)[:240]}


def _format_table(rows: list[list[str]], max_rows: int = 80) -> str:
    out = ["[header] " + " | ".join(rows[0])]
    for i, r in enumerate(rows[1:max_rows + 1], 1):
        out.append(f"[r{i}] " + " | ".join(r))
    return "\n".join(out)


def _support_block(hits: list[Hit], skip_id: str) -> str:
    parts = []
    for h in hits:
        if h.unit.id == skip_id:
            continue
        parts.append(f"<source id=\"{h.unit.id}\" type=\"{h.unit.type}\">\n{h.unit.search_text[:SUPPORT_CHARS]}\n</source>")
        if len(parts) == SUPPORT_UNITS:
            break
    return "\n".join(parts)


_CITE = re.compile(r"\[([^\[\]]+?)\]")


def _strip_not_found(text: str) -> str:
    """The model is told to reply NOT_IN_SOURCES alone, but sometimes gives a partial, cited answer and
    then appends the token. Only the token is dropped; an answer that is nothing but the token becomes ''
    (abstain). The partial answer still goes through the citation check."""
    return re.sub(rf"\s*\b{NOT_FOUND}\b\.?\s*", " ", text).strip()


def _first_sentences(text: str, limit: int = 220) -> str:
    """Whole sentences up to `limit` chars (at least one), never a cut mid-word."""
    out = ""
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if out and len(out) + 1 + len(s) > limit:
            break
        out = f"{out} {s}".strip()
    if len(out) > limit * 2:  # a single very long sentence
        out = out[:limit].rsplit(" ", 1)[0] + "…"
    return out


_SENTENCE = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z0-9\"(])")


def _check_citations(text: str, allowed: set[str]) -> tuple[str, list[str], list[str]]:
    """Returns (text, cited_ids, unknown_ids).

    Unknown ids are removed. A sentence whose citations were ALL unknown is dropped entirely:
    stripping the id alone would leave an unsupported claim that merely looks uncited.
    """
    cited, unknown = [], []
    kept = []
    for sent in _SENTENCE.split(text.strip()):
        s_good, s_bad = [], []

        def sub(m):
            ids = [x.strip() for x in m.group(1).split(",")]
            good = [i for i in ids if i in allowed]
            bad = [i for i in ids if i not in allowed and ":" in i]
            s_good.extend(good)
            s_bad.extend(bad)
            if good:
                return "[" + ", ".join(good) + "]"
            return "" if bad else m.group(0)
        new = _CITE.sub(sub, sent)
        unknown.extend(s_bad)
        if s_bad and not s_good:
            continue
        cited.extend(s_good)
        kept.append(re.sub(r"\s+([.,;])", r"\1", new).strip())
    return " ".join(k for k in kept if k), list(dict.fromkeys(cited)), unknown


def abstain(reason: str, hits: list[Hit], timings: dict, question: str) -> dict:
    return {"status": "abstained", "question": question, "answer_type": None, "answer": None,
            "abstain_reason": reason, "artefact": None, "citation": None,
            "sources": [_source_entry(h, i + 1, None) for i, h in enumerate(hits)], "timings_ms": timings}


def answer(question: str, k: int = 5, unit_type: str | None = None, mode: str | None = None) -> dict:
    t0 = time.perf_counter()
    calls0 = llm.STATS.calls
    r = retrieve(question, k=k, unit_type=unit_type, mode=mode)
    t_ret = (time.perf_counter() - t0) * 1000
    hits = r.hits
    timings = {"retrieval": round(t_ret, 1), **{k_: v for k_, v in r.timings_ms.items() if k_ != "mode"}}

    sourced = [h for h in hits if h.unit.provenance.is_sourced]  # retrieve already enforces; belt and braces
    if not sourced:
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        return abstain("No retrieved unit can name its document and page, so there is nothing to cite.",
                       hits, timings, question)

    top = sourced[0].unit
    allowed = {h.unit.id for h in sourced}
    support = _support_block(sourced, top.id)
    s = settings()
    t1 = time.perf_counter()
    artefact: dict
    highlight: list[int] = []

    if top.type == "figure":
        image = (s.data_dir / top.artefact.image_path).read_bytes()
        from .enrich import _downscale_png
        prompt = (f"Question: {question}\n\nThe attached image is source id \"{top.id}\" "
                  f"({top.provenance.citation()}).\nIts index caption: {top.meta.get('caption', '')}\n\n"
                  f"Other sources:\n{support}\n\nAnswer the question.")
        text = llm.chat("figure", prompt, system=SYSTEM.replace("{id}", top.id), image=_downscale_png(image),
                        max_tokens=400)
        printed = top.meta.get("page_caption")
        artefact = {"type": "figure", "image_url": f"/artefact/{top.id}",
                    "caption": printed or _first_sentences(top.meta.get("caption", "")),
                    # the UI must not present model-written text as the manual's own caption
                    "caption_source": "printed" if printed else "generated"}
    elif top.type == "table":
        rows = top.artefact.table_rows or []
        prompt = (f"Question: {question}\n\n<source id=\"{top.id}\" type=\"table\">\n{_format_table(rows)}\n</source>\n"
                  f"{support}\n\nAnswer the question. Then, on a final line, list the table rows you used as "
                  f"ROWS: r1, r2 (or ROWS: none).")
        text = llm.chat("text", prompt, system=SYSTEM.replace("{id}", top.id), max_tokens=500)
        m = re.search(r"ROWS:\s*(.*)$", text, re.IGNORECASE | re.MULTILINE)
        if m:
            highlight = [int(x) for x in re.findall(r"r?(\d+)", m.group(1)) if 0 < int(x) < len(rows)]
            text = text[:m.start()].strip()
        artefact = {"type": "table", "rows": rows, "highlight_rows": highlight,
                    "image_url": f"/artefact/{top.id}" if top.artefact.table_image_path else None,
                    "caption": top.meta.get("heading") or top.meta.get("page_caption", "")}
    else:
        prompt = (f"Question: {question}\n\n<source id=\"{top.id}\" type=\"text\">\n{top.artefact.text}\n</source>\n"
                  f"{support}\n\nAnswer the question.")
        text = llm.chat("text", prompt, system=SYSTEM.replace("{id}", top.id), max_tokens=400)
        artefact = {"type": "text", "text": top.artefact.text}

    timings["generation"] = round((time.perf_counter() - t1) * 1000, 1)
    timings["total"] = round((time.perf_counter() - t0) * 1000, 1)

    text = _strip_not_found(text)
    if not text:
        res = abstain("The retrieved sources do not contain the answer, so the system will not guess.",
                      hits, timings, question)
        res["calls"] = llm.STATS.calls - calls0
        return res

    text, cited, unknown = _check_citations(text, allowed)
    if not text:
        res = abstain("Every claim in the drafted answer cited a source that was not retrieved, so it was "
                      "withheld.", hits, timings, question)
        res["calls"] = llm.STATS.calls - calls0
        res["unknown_citations"] = unknown
        return res
    return {
        "status": "answered", "question": question, "answer_type": top.type, "answer": text,
        "abstain_reason": None, "artefact": artefact, "citation": _citation(top),
        "cited_units": cited, "unknown_citations": unknown,
        "sources": [_source_entry(h, i + 1, top.id) for i, h in enumerate(hits)],
        "timings_ms": timings, "calls": llm.STATS.calls - calls0,
    }
