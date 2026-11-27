"""Retrieval and grounding metrics.

A retrieved unit is relevant to a target when:
- the target lists unit ids (Enginuity): the unit id is one of them (unit-level, strict);
- otherwise (ViDoRe, page-level gold): the unit's (document, page) is a gold page AND its
  type matches the target type. `lenient=True` drops the type check (page-only match),
  reported separately so a page-only hit is never silently counted as a unit hit.
"""
from __future__ import annotations

from statistics import mean


def is_relevant(hit: dict, target: dict, lenient: bool = False) -> bool:
    if target.get("unit_ids"):
        return hit["unit_id"] in target["unit_ids"]
    on_page = [hit["document_id"], hit["page"]] in target["pages"]
    return on_page if lenient else on_page and hit["type"] == target["type"]


def first_rank(hits: list[dict], target: dict, lenient: bool = False) -> int | None:
    for i, h in enumerate(hits, 1):
        if is_relevant(h, target, lenient):
            return i
    return None


def target_scores(hits: list[dict], target: dict, ks=(1, 3, 5), lenient: bool = False) -> dict:
    r = first_rank(hits, target, lenient)
    out = {f"recall@{k}": int(r is not None and r <= k) for k in ks}
    out["mrr"] = 1.0 / r if r else 0.0
    k = max(ks)
    out[f"precision@{k}"] = sum(is_relevant(h, target, lenient) for h in hits[:k]) / k
    out["first_rank"] = r
    return out


def aggregate(rows: list[dict], ks=(1, 3, 5)) -> dict:
    """rows: one per (question, target) with keys type + metric fields. Returns per-type and overall."""
    keys = [f"recall@{k}" for k in ks] + ["mrr", f"precision@{max(ks)}"]
    out = {}
    for t in ("text", "figure", "table", "all"):
        sel = [r for r in rows if t == "all" or r["target_type"] == t]
        if sel:
            out[t] = {"n": len(sel), **{k: round(mean(r[k] for r in sel), 3) for k in keys}}
    return out


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return round(xs[i], 1)
