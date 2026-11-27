"""Run the indexing pipeline. Resets the collection first (clean rebuild).

Usage (from rag/):
  python -m scripts.build_index                         # enginuity-t2 + vidore + data-7
  python -m scripts.build_index --corpus enginuity-t2   # quick, 27 units
  python -m scripts.build_index --inject-bad-unit       # show the provenance fence rejecting a unit
"""
from __future__ import annotations

import argparse
import logging
import sys

from app.config import ConfigError
from app.llm import ModelError
from app.pipeline import build_index  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", default=["enginuity-t2", "vidore", "data-7"])
    ap.add_argument("--inject-bad-unit", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ingest-only", action="store_true", help="parse/route/extract only (no keys needed)")
    a = ap.parse_args()
    if a.ingest_only:
        from app.pipeline import ingest_corpora
        ingest_corpora(a.corpus, a.workers)
        return 0
    try:
        rep = build_index(a.corpus, inject_bad_unit=a.inject_bad_unit, workers=a.workers)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}")
        return 2
    except ModelError as e:
        print(f"MODEL ERROR: {e}")
        return 3
    print("\nunits per type:", rep["units_per_type"])
    print("rejected: enrich", len(rep["rejected_enrich"]), "| store", len(rep["rejected_store"]))
    print("timings:", rep["timings_s"], "| calls:", rep["model_calls"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
