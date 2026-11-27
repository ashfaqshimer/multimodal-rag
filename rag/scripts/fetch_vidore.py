"""Fetch the ViDoRe v3 Industrial subset we evaluate on, pinned to one revision.

Downloads queries, qrels, document metadata and the 7 smallest public-domain PDFs, then
builds data/vidore/corpus_index.csv (corpus_id -> doc_id, page_number_in_doc) by reading
only the non-image parquet columns remotely, so the page images are never downloaded.

Usage (from rag/):  python -m scripts.fetch_vidore
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, snapshot_download

from app.config import settings

REPO = "vidore/vidore_v3_industrial"
REVISION = "233d20721f4deb392a09a86cca01761adbc91157"
PDFS = ["TO_00-25-172CL-1", "TO_00-25-172CL-3", "TO_00-25-172CL-4", "TO_00-25-172CL-5",
        "TO_00-25-234", "TO_1-1-3", "TO_1-1-8"]


def main() -> None:
    out = settings().data_dir / "vidore"
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=out,
                      allow_patterns=["queries/*", "qrels/*", "documents_metadata/*", "pdfs/metadata.csv",
                                      *[f"pdfs/{p}.pdf" for p in PDFS]])
    fs = HfFileSystem()
    files = fs.glob(f"datasets/{REPO}@{REVISION}/corpus/*.parquet")
    frames = []
    for fn in files:
        pf = pq.ParquetFile(fs.open(fn))
        cols = [c for c in pf.schema_arrow.names if c not in ("image", "markdown")]
        frames.append(pf.read(columns=cols).to_pandas())
    df = pd.concat(frames)
    df.to_csv(out / "corpus_index.csv", index=False)
    print(f"{len(PDFS)} PDFs and {len(df)} corpus rows -> {out}")


if __name__ == "__main__":
    main()
