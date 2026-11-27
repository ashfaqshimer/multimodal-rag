"""One command for Layers A, B and C. Saves a report with per-question results.

  python -m eval.run_eval --name baseline                 # Layer A (+ C from the index report)
  python -m eval.run_eval --name final --layers A B C --sample 20
  python -m eval.run_eval --compare baseline final        # which question ids moved

Layer A runs with the generator out of the loop (retrieval only, batched query embeddings).
Layer B calls the same answer() the API serves, then scores it with an LLM judge (temp-free,
fixed prompt) plus deterministic citation/artefact checks against the gold.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app import llm
from app.config import settings
from app.retrieve import index_report, retrieve_batch
from eval.metrics import aggregate, is_relevant, percentile, target_scores

K_EVAL = 10


def _hit_dict(h) -> dict:
    p = h.unit.provenance
    return {"unit_id": p.unit_id, "document_id": p.document_id, "page": p.page, "type": h.unit.type,
            "score": round(h.score, 4)}


def load_gold(split: str | None, source: str | None) -> list[dict]:
    gold = json.loads((settings().data_dir / "qa.json").read_text(encoding="utf-8"))
    if split and split != "all":
        gold = [g for g in gold if g["split"] == split]
    if source:
        gold = [g for g in gold if g["source"] == source]
    return gold


# ---------------------------------------------------------------- Layer A

def layer_a(gold: list[dict], mode: str | None) -> dict:
    t0 = time.perf_counter()
    calls0 = llm.STATS.calls
    results = retrieve_batch([g["question"] for g in gold], k=K_EVAL, mode=mode)
    rows, per_q = [], []
    for g, r in zip(gold, results):
        hits = [_hit_dict(h) for h in r.hits]
        q = {"id": g["id"], "source": g["source"], "type": g["type"], "split": g["split"],
             "top5": [h["unit_id"] for h in hits[:5]], "targets": []}
        for t in g["targets"]:
            sc = target_scores(hits, t)
            sc_len = target_scores(hits, t, lenient=True)
            rows.append({"qid": g["id"], "target_type": t["type"], **sc})
            q["targets"].append({"type": t["type"], **sc, "lenient_recall@5": sc_len["recall@5"]})
        per_q.append(q)
    lenient_rows = [{"target_type": t["type"], **{k: v for k, v in t.items() if k != "type"}}
                    for q in per_q for t in q["targets"]]
    return {
        "by_type": aggregate(rows),
        "page_only_recall@5_by_type": {
            t: round(sum(r["lenient_recall@5"] for r in lenient_rows if r["target_type"] == t)
                     / max(1, sum(1 for r in lenient_rows if r["target_type"] == t)), 3)
            for t in ("text", "figure", "table") if any(r["target_type"] == t for r in lenient_rows)},
        "by_source": {src: aggregate([r for r, g in zip(rows, [x for x in gold for _ in x["targets"]])
                                      if g["source"] == src]) for src in {g["source"] for g in gold}},
        "per_question": per_q,
        "seconds": round(time.perf_counter() - t0, 1),
        "embed_calls": llm.STATS.calls - calls0,
    }


# ---------------------------------------------------------------- Layer B

JUDGE_PROMPT = """You grade answers from a maintenance-manual assistant. Be strict and literal.

Question: {question}
Reference answer: {reference}
Reference rationale: {context}

System answer: {answer}

Sources the system showed (the only evidence it was allowed to use):
{sources}

Grade two things:
1. correct: does the system answer agree with the reference on the key facts the question asks for? Partial credit is not allowed: 1 if the essential fact(s) match, 0 otherwise.
2. faithful: is every factual claim in the system answer supported by the sources shown? 1 if yes, 0 if any claim is unsupported.

Reply with exactly one line of JSON: {{"correct": 0 or 1, "faithful": 0 or 1, "reason": "<15 words>"}}"""


def _judge(g: dict, res: dict, sources_text: str) -> dict:
    prompt = JUDGE_PROMPT.format(question=g["question"], reference=g["answer"], context=g.get("context") or "-",
                                 answer=res.get("answer") or "", sources=sources_text[:6000])
    raw = llm.chat("judge", prompt, max_tokens=200)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return {"correct": int(d.get("correct", 0)), "faithful": int(d.get("faithful", 0)),
                "reason": str(d.get("reason", ""))[:200]}
    except (ValueError, TypeError):
        return {"correct": 0, "faithful": 0, "reason": f"unparseable judge output: {raw[:80]}"}


def layer_b(gold: list[dict], sample: int | None, seed: int, mode: str | None) -> dict:
    from app.generate import answer
    from app.store import get_store
    qs = list(gold)
    if sample and sample < len(qs):
        qs = random.Random(seed).sample(qs, sample)
    store = get_store()
    per_q = []
    for i, g in enumerate(qs, 1):
        calls0 = llm.STATS.calls
        try:
            res = answer(g["question"], k=5, mode=mode)
        except llm.ModelError as e:
            per_q.append({"id": g["id"], "type": g["type"], "status": "error", "error": str(e)[:200]})
            continue
        row = {"id": g["id"], "source": g["source"], "type": g["type"], "status": res["status"],
               "answer_type": res.get("answer_type"), "answer": res.get("answer"),
               "timings_ms": res["timings_ms"], "calls": llm.STATS.calls - calls0}
        if res["status"] == "answered":
            cited = res["citation"]
            ch = {"unit_id": cited["unit_id"], "document_id": cited["document_id"], "page": cited["page"],
                  "type": res["answer_type"]}
            # citation accuracy: cited unit matches ANY gold target (unit-level, or page+type)
            row["citation_correct"] = int(any(is_relevant(ch, t) for t in g["targets"]))
            row["citation_page_correct"] = int(any(is_relevant(ch, t, lenient=True) for t in g["targets"])
                                               or [ch["document_id"], ch["page"]] in g.get("all_pages", []))
            # artefact correctness: for figure/table questions, the returned artefact is a gold unit of that type
            tt = [t for t in g["targets"] if t["type"] in ("figure", "table")]
            if tt:
                row["artefact_correct"] = int(any(is_relevant(ch, t) for t in tt))
            srcs = []
            for s in res["sources"][:5]:
                u = store.get(s["unit_id"])
                if u:
                    srcs.append(f"[{u.id}] ({u.type}) {u.search_text[:1200]}")
            jcalls = llm.STATS.calls
            row.update(_judge(g, res, "\n".join(srcs)))
            row["judge_calls"] = llm.STATS.calls - jcalls
            row["wrong_source"] = int(row["citation_correct"] == 0)
        per_q.append(row)
        print(f"  B {i}/{len(qs)} {g['id']}: {row['status']} "
              f"cite={row.get('citation_correct')} correct={row.get('correct')} faithful={row.get('faithful')}",
              flush=True)

    answered = [r for r in per_q if r["status"] == "answered"]

    def rate(key, rows):
        vals = [r[key] for r in rows if key in r]
        return {"value": round(sum(vals) / len(vals), 3) if vals else None, "n": len(vals)}
    summary = {
        "n": len(per_q), "answered": len(answered),
        "abstained": sum(r["status"] == "abstained" for r in per_q),
        "errors": sum(r["status"] == "error" for r in per_q),
        "answer_correctness": rate("correct", answered),
        "faithfulness": rate("faithful", answered),
        "citation_accuracy": rate("citation_correct", answered),
        "citation_page_accuracy": rate("citation_page_correct", answered),
        "wrong_source_rate": rate("wrong_source", answered),
        "artefact_correctness": rate("artefact_correct", answered),
        "by_type": {t: {"n": len([r for r in answered if r["type"] == t]),
                        "correct": rate("correct", [r for r in answered if r["type"] == t])["value"],
                        "citation_accuracy": rate("citation_correct", [r for r in answered if r["type"] == t])["value"]}
                    for t in ("text", "figure", "table")},
    }
    return {"summary": summary, "per_question": per_q}


# ---------------------------------------------------------------- Layer C

def layer_c(b: dict | None, a: dict | None) -> dict:
    s = settings()
    rep = index_report()
    idx_bytes = sum(p.stat().st_size for p in (s.data_dir / "artefacts").rglob("*") if p.is_file()) \
        if (s.data_dir / "artefacts").exists() else 0
    out = {
        "ingestion_seconds": rep["timings_s"], "ingestion_model_calls": rep["model_calls"],
        "units_indexed": rep["units_indexed"], "vector_floats": rep["units_indexed"] * rep["embed_dimensions"],
        "vector_index_mb_est": round(rep["units_indexed"] * rep["embed_dimensions"] * 4 / 1e6, 1),
        "artefacts_mb": round(idx_bytes / 1e6, 1),
    }
    if b:
        rows = [r for r in b["per_question"] if "timings_ms" in r]
        ret = [r["timings_ms"].get("retrieval", 0) for r in rows]
        gen = [r["timings_ms"].get("generation", 0) for r in rows if "generation" in r["timings_ms"]]
        tot = [r["timings_ms"].get("total", 0) for r in rows]
        calls = [r["calls"] for r in rows]
        out["latency_ms"] = {"retrieval_p50": percentile(ret, 50), "retrieval_p95": percentile(ret, 95),
                             "generation_p50": percentile(gen, 50), "generation_p95": percentile(gen, 95),
                             "total_p50": percentile(tot, 50), "total_p95": percentile(tot, 95)}
        cpq = sum(calls) / len(calls) if calls else 0
        out["calls_per_query"] = round(cpq, 2)
        # each query = 1 embeddings call on OpenRouter (free cap) + 1 generation call on Anthropic
        or_calls_per_query = 1.0
        out["queries_per_minute_under_free_cap"] = round(s.openrouter_rpm / or_calls_per_query, 1)
        p50 = percentile(tot, 50) or 1
        out["queries_per_minute_single_worker"] = round(60000 / p50, 1)
        out["rate_limit_headroom"] = ("Each answered query spends 1 OpenRouter embeddings call (capped at "
                                      f"{s.openrouter_rpm}/min, 1,000/day with credits) and 1 Anthropic call. "
                                      "Repeated questions hit the embedding cache and cost 0 OpenRouter calls.")
    if a:
        out["layer_a_seconds"] = a["seconds"]
        out["layer_a_embed_calls"] = a["embed_calls"]
    return out


# ---------------------------------------------------------------- report

def _fmt_a(a: dict) -> str:
    lines = ["| Type | n | Recall@1 | Recall@3 | Recall@5 | MRR | P@5 |", "|---|---|---|---|---|---|---|"]
    for t in ("text", "figure", "table", "all"):
        if t in a["by_type"]:
            m = a["by_type"][t]
            lines.append(f"| {t} | {m['n']} | {m['recall@1']} | {m['recall@3']} | {m['recall@5']} | {m['mrr']} | "
                         f"{m['precision@5']} |")
    return "\n".join(lines)


def compare(a_name: str, b_name: str) -> None:
    d = settings().data_dir / "eval"
    A = json.loads((d / a_name / "report.json").read_text(encoding="utf-8"))["layer_a"]
    B = json.loads((d / b_name / "report.json").read_text(encoding="utf-8"))["layer_a"]
    print(f"Layer A: {a_name} -> {b_name}")
    for t in ("text", "figure", "table", "all"):
        if t in A["by_type"] and t in B["by_type"]:
            x, y = A["by_type"][t], B["by_type"][t]
            print(f"  {t:<6} n={y['n']:<3} R@1 {x['recall@1']:.3f}->{y['recall@1']:.3f}  "
                  f"R@5 {x['recall@5']:.3f}->{y['recall@5']:.3f}  MRR {x['mrr']:.3f}->{y['mrr']:.3f}")
    before = {(q["id"], t["type"]): t["first_rank"] for q in A["per_question"] for t in q["targets"]}
    after = {(q["id"], t["type"]): t["first_rank"] for q in B["per_question"] for t in q["targets"]}
    gained = sorted(k for k in after if after[k] and after[k] <= 5 and not (before.get(k) and before[k] <= 5))
    lost = sorted(k for k in after if before.get(k) and before[k] <= 5 and not (after[k] and after[k] <= 5))
    print(f"  entered top-5 ({len(gained)}):", ", ".join(f"{q}[{t}]" for q, t in gained) or "-")
    print(f"  left top-5    ({len(lost)}):", ", ".join(f"{q}[{t}]" for q, t in lost) or "-")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--layers", nargs="+", default=["A", "C"])
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--source", default=None, choices=[None, "enginuity-t2", "vidore"])
    ap.add_argument("--sample", type=int, default=None, help="Layer B: random sample size")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mode", default=None, choices=[None, "vector", "hybrid"])
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
        return 0

    s = settings()
    gold = load_gold(a.split, a.source)
    out_dir = s.data_dir / "eval" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"name": a.name, "at": datetime.now(timezone.utc).isoformat(), "split": a.split, "source": a.source,
              "retrieval_mode": a.mode or s.retrieval_mode, "index": {k: index_report()[k] for k in
                                                                      ("embed_model", "embed_dimensions", "embed_mode",
                                                                       "units_per_type", "built_at")}}
    A = B = None
    if "A" in a.layers:
        A = layer_a(gold, a.mode)
        report["layer_a"] = A
        print(f"\nLayer A ({len(gold)} questions, generator out of the loop, {A['embed_calls']} embed calls)")
        print(_fmt_a(A))
        print("page-only recall@5 (lenient, for reference):", A["page_only_recall@5_by_type"])
    if "B" in a.layers:
        B = layer_b(gold, a.sample, a.seed, a.mode)
        report["layer_b"] = B
        print("\nLayer B:", json.dumps(B["summary"], indent=1))
    if "C" in a.layers:
        report["layer_c"] = layer_c(B, A)
        print("\nLayer C:", json.dumps(report["layer_c"], indent=1))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    if A:
        (out_dir / "layer_a.md").write_text(_fmt_a(A) + "\n", encoding="utf-8")
    print(f"\nsaved {out_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
