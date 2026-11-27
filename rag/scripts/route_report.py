"""Stage 1 evidence: route a PDF, report page classes, OCR gate results, and unit counts.

Usage (from rag/):  python -m scripts.route_report [pdf] [--doc-id ID]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from app.config import settings
from app.ingest import PdfLoader, save_ingest_report

DEFAULT_PDF = "data/enginuity/task-1-component-identification/pdfs/data-7.pdf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="?", default=DEFAULT_PDF)
    ap.add_argument("--doc-id", default=None)
    a = ap.parse_args()
    pdf = Path(a.pdf)
    doc_id = a.doc_id or pdf.stem
    s = settings()
    t0 = time.perf_counter()
    res = PdfLoader(pdf, doc_id, s.data_dir / "routing" / doc_id / "artefacts").load()
    secs = time.perf_counter() - t0

    print(f"{pdf.name}: {len(res.pages)} pages in {secs:.1f}s")
    print("pages per class:", res.page_class_counts())
    print("units per type: ", res.unit_type_counts())
    from collections import Counter
    ocr = Counter(p.ocr["status"] for p in res.pages if p.ocr)
    print(f"OCR pages: {sum(ocr.values())} -> {dict(ocr)}; review queue: {len(res.review_queue)}")
    for r in res.review_queue[:10]:
        print(f"  p{r.page}: {r.detail.get('reason')}")
    out = s.data_dir / "routing" / doc_id / "route_report.json"
    save_ingest_report(res, out, {"pdf": pdf.name, "seconds": round(secs, 1)})
    print("saved", out)


if __name__ == "__main__":
    main()
