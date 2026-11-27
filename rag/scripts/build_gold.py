"""Build the held-out gold file data/qa.json from Enginuity Task 2 and ViDoRe v3 Industrial.

Each question: id, source, type (text|figure|table), split (dev|test), question,
reference answer, and gold targets.
- Enginuity: the figure and its TSV table(s) are gold *units*, so a question has both a
  figure target and a table target (figure and table recall are reported separately).
- ViDoRe: gold is page-level (document, page) with a content type per qrel; a hit needs a
  unit of the matching type on a gold page. English only, and only queries whose relevant
  pages all fall inside the PDFs we indexed.

Usage (from rag/):  python -m scripts.build_gold
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from app.config import settings
from app.ingest import EnginuityT2Loader

FIGURE_TYPES = {"Image", "Infographic", "Chart"}


def _split(qid: str) -> str:
    return "dev" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 2 == 0 else "test"


def clean_context(c: str) -> str:
    """Several Enginuity records end with stray caption text from other figures."""
    return re.split(r"\s*Figure \d+ of \d+\s+[—-]", c)[0].strip()


def enginuity(root: Path) -> list[dict]:
    recs = json.loads((root / "qa_dataset.json").read_text(encoding="utf-8"))
    out, per_fig = [], {}
    for r in recs:
        g = EnginuityT2Loader.group_of(r["figure"])
        per_fig[g] = per_fig.get(g, 0) + 1
        qid = f"eng-{g}-q{per_fig[g]}"
        doc = f"enginuity-t2/{g}"
        targets = [{"type": "figure", "unit_ids": [f"{doc}:figure"], "pages": [[doc, 1]]}]
        tables = [f"{doc}:table{Path(t).stem.split('_')[-1]}" for t in r["tsv"]]
        if tables:
            targets.append({"type": "table", "unit_ids": tables, "pages": [[doc, 1]]})
        out.append({"id": qid, "source": "enginuity-t2", "type": "figure", "split": _split(qid),
                    "question": r["question"], "answer": r["answer"], "context": clean_context(r["context"]),
                    "targets": targets})
    return out


def vidore(root: Path) -> list[dict]:
    q = pd.read_parquet(root / "queries" / "test-00000-of-00001.parquet")
    q = q[q.language == "english"]
    r = pd.read_parquet(root / "qrels" / "test-00000-of-00001.parquet")
    c = pd.read_csv(root / "corpus_index.csv")
    docs = {p.stem for p in (root / "pdfs").glob("*.pdf")}
    r = r.merge(c, on="corpus_id")
    r = r[r.query_id.isin(q.query_id)]
    out = []
    for qid, grp in r.groupby("query_id"):
        if not set(grp.doc_id) <= docs:
            continue
        by_type: dict[str, set] = {"text": set(), "figure": set(), "table": set()}
        for _, row in grp.iterrows():
            ct = set(row.content_type)
            t = "figure" if ct & FIGURE_TYPES else "table" if "Table" in ct else "text"
            by_type[t].add((row.doc_id, int(row.page_number_in_doc) + 1))  # corpus pages are 0-based
        qtype = "figure" if by_type["figure"] else "table" if by_type["table"] else "text"
        all_pages = sorted({p for s in by_type.values() for p in s})
        row = q[q.query_id == qid].iloc[0]
        rid = f"vid-{qid}"
        out.append({"id": rid, "source": "vidore", "type": qtype, "split": _split(rid),
                    "question": row.query, "answer": row.answer, "context": "",
                    "targets": [{"type": qtype, "unit_ids": [], "pages": [list(p) for p in sorted(by_type[qtype])]}],
                    "all_pages": [list(p) for p in all_pages],
                    "query_format": row.query_format, "query_types": list(row.query_types)})
    return out


def main() -> None:
    s = settings()
    gold = enginuity(s.data_dir / "enginuity" / "task-2-question-answering")
    vdir = s.data_dir / "vidore"
    if (vdir / "corpus_index.csv").exists():
        gold += vidore(vdir)
    (s.data_dir / "qa.json").write_text(json.dumps(gold, indent=1, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(f"{len(gold)} questions ->", s.data_dir / "qa.json")
    print("by source/type:", dict(Counter((g["source"], g["type"]) for g in gold)))
    print("by split:", dict(Counter(g["split"] for g in gold)))

    # three clickable examples for the UI, one per type
    pick = {}
    for g in gold:
        if g["split"] != "dev":
            continue
        t = "table" if g["source"] == "enginuity-t2" and re.search(r"part number|NSN|stock number", g["question"], re.I) \
            else g["type"]
        pick.setdefault(t, g["question"])
    examples = [{"type": t, "question": pick[t]} for t in ("figure", "table", "text") if t in pick]
    (s.data_dir / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")
    print("examples:", [e["type"] for e in examples])


if __name__ == "__main__":
    main()
