# Lab report: Multimodal retrieval over technical manuals

Evidence for each stage, filled in as the build progresses. Template numbers (T1 to T5) follow the brief.

## Stage 0: Setup

### Prediction, recorded before any metric was run
**Figures will retrieve worst.** A figure has no text of its own; it can only be found
through the caption we generate for it. Enginuity questions name components by role ("the
O-rings and sealing rings on the cylinder liner"), while diagrams show callout numbers. If a
caption misses even one component name, that figure becomes unreachable. Tables carry the
part names verbatim, so they should be easier to find.

### T1: Model readiness log
Run `python -m scripts.check_models`; output is saved to `rag/data/readiness_log.json`.

| Role | Slug | Call OK? | Time (ms) | Notes |
|---|---|---|---|---|
| Embeddings | `nvidia/nemotron-3.5-embed-1b:free` | _pending key_ | | |
| Vision / captioning | `claude-haiku-5-5` | _pending key_ | | |
| Text generation | `claude-haiku-5-5` | _pending key_ | | |
| Figure answers | `claude-haiku-5-5` | _pending key_ | | |

Vector DB: Qdrant 1.x in Docker. `scripts.check_qdrant` passed create, upsert, count and delete.

## Stage 1: Routing and the OCR gate

Corpus: `data-7.pdf` (TM 55-2840-241-23P, 182 pages). Command: `python -m scripts.route_report`.

| Page class | Pages |
|---|---|
| native (text layer) | 99 |
| mixed (text + figure image) | 38 |
| scanned (page-filling image, ≤100 chars of text) | 24 |
| blank | 21 |

**OCR gate (RapidOCR, CPU).** Text is scored after removing running headers and footers.
| OCR outcome | Pages | Meaning |
|---|---|---|
| passed | 1 | mean confidence ≥ 0.80 and garbled ratio ≤ 0.35; indexed |
| no_text | 22 | only header, caption and page number: scanned special-tool drawings. The figure is still extracted. |
| failed → review queue | 1 | p136: garbled 0.50 > 0.35; never indexed |

**Units extracted:** 159 text chunks, 71 figures, 49 tables. Ingest takes about 220 s, of which roughly 190 s is OCR.

**Threshold choice.** On the first run every scanned page "passed", because the running
header and caption alone met the 40-character minimum. Scoring only the content left after
removing those lines splits the pages correctly into figure-only, real text, and garbage. We checked the
flagged page (p136) and the passed page (p17) by eye.

**Which loader we would have reached for first, and what it drops.** Our first choice would have been
`page.get_text()` on every page. It drops all 71 figures entirely, including the 22 scanned
special-tool drawings, which have no text layer at all. It also flattens the 49 parts-list tables into a
column-by-column stream, which breaks the link between a part number and its description.
The built-in table finders get the table outline right but put a whole column into one
cell, so we rebuild rows from word positions.

**Traps handled.**
- **Running headers and page numbers:** lines that repeat on at least 25% of pages are removed.
- **Icons and rules:** figures must cover at least 4% of the page area and be at least 1 inch on each side.
- **Scanned pages without captions:** these are treated as text, not as a figure.
- **Speed:** PyMuPDF's `find_tables` took 5–13 s per page, so table detection uses pdfplumber (0.3 s).

**Unruled tables (ViDoRe PDFs).** The Air Force technical orders draw their tables without
rules, so pdfplumber finds no outline and the first ingest produced zero tables from them.
A table caption ("Table 4-1. …") now anchors the search: the next line with 2–10 groups of
words separated by gaps of at least 12 pt is taken as the header, and its gaps define the
columns. After this change: TO_00-25-234 has 64 tables, TO_1-1-3 has 31, and TO_1-1-8 has 27.

## Stage 2: Units, enrichment and the index

Command: `python -m scripts.build_index`. It writes `rag/data/index/index_report.json`.

| Source | Text | Figure | Table | Pages (native / mixed / scanned / blank) |
|---|---|---|---|---|
| Enginuity T2 (12 figures, 15 TSVs) | 0 | 12 | 15 | n/a (image files) |
| data-7.pdf | 159 | 71 | 49 | 99 / 38 / 24 / 21 |
| TO_00-25-172CL-1 | 41 | 0 | 0 | 25 / 0 / 0 / 3 |
| TO_00-25-172CL-3 | 83 | 21 | 0 | 40 / 21 / 0 / 7 |
| TO_00-25-172CL-4 | 131 | 4 | 0 | 71 / 4 / 0 / 17 |
| TO_00-25-172CL-5 | 101 | 7 | 0 | 66 / 0 / 0 / 16 |
| TO_00-25-234 | 631 | 92 | 64 | 146 / 66 / 0 / 14 |
| TO_1-1-3 | 804 | 108 | 31 | 179 / 75 / 9 / 7 |
| TO_1-1-8 | 763 | 37 | 27 | 152 / 59 / 0 / 11 |
| **Total** | **2,713** | **352** | **186** | |

**The fence.** `build_index --inject-bad-unit` adds a unit with no page number. The store
refuses it at write time and lists it under `rejected_store` in the index report; the query
path also drops any hit that is missing provenance. Tested in `tests/test_store_retrieve.py`.

_Pending keys:_ caption rejections, embedding calls and build time come from `index_report.json`.

## Stage 3: Retrieval baseline (Layer A, generator out of the loop)

Gold set: `rag/data/qa.json`, 134 questions, built by `scripts.build_gold`.
- **Enginuity T2 (60 questions).** Each question has a figure target and a table target. The
  gold is at unit level: the figure unit and its TSV table units.
- **ViDoRe v3 Industrial (74 questions).** English only, limited to queries whose relevant
  pages all fall in the 7 PDFs we indexed. The gold is at page level, with a content type: a
  hit needs a unit of that type on a gold page. Page-only recall is reported separately so it
  never inflates the unit-level number.
- Targets: 61 text, 69 figure, 64 table. The split is deterministic (hash of the id): 71 dev
  and 63 test. Fixes are chosen on dev and reported on both splits.

Command: `python -m eval.run_eval --name baseline`

| Type | n | Recall@1 | Recall@3 | Recall@5 | MRR | P@5 |
|---|---|---|---|---|---|---|
| text | 61 | _pending_ | | | | |
| figure | 69 | _pending_ | | | | |
| table | 64 | _pending_ | | | | |

Was the Stage 0 prediction right? _pending the run._

## Stage 4: Two fixes, measured before and after

`run_eval --compare BEFORE AFTER` prints the change per type and the question ids that entered or left the top 5.

| Fix | Failure it targets | Metric before → after | Questions that moved |
|---|---|---|---|
| Hybrid retrieval (`RETRIEVAL_MODE=hybrid`, BM25 weight 0.5) | Part numbers, NSNs and table titles that dense embeddings blur together | _pending_ | |
| _second fix, chosen from the baseline failures_ | | _pending_ | |

## Stage 5: Answers and system cost (Layers B and C)

Command: `python -m eval.run_eval --name final --layers A B C --sample 20`

| Layer B metric | Value |
|---|---|
| Answer correctness (LLM judge, strict) | _pending_ |
| Faithfulness (claims supported by the sources shown) | _pending_ |
| Citation accuracy (cited unit is a gold unit or a gold page of the right type) | _pending_ |
| Wrong-source rate | _pending_ |
| Artefact correctness (figure and table questions) | _pending_ |
| Abstentions | _pending_ |

| Layer C metric | Value |
|---|---|
| Latency p50 / p95, end to end | _pending_ |
| Model calls per query | 2 (1 embedding + 1 answer); the judge is extra and runs only in evaluation |
| Queries a minute under the free cap | about 18 (embedding-bound); repeated questions hit the cache |
| Ingestion time | about 220 s for data-7 (mostly OCR); every step is cached |
| Vector index size | 3,251 × 1,024 float32 ≈ 13.3 MB |

**Faithfulness spot check (5 answers, read by hand).** _pending_

## Provenance and data handling
- Every unit carries a document, a 1-based page and a unit id. Units missing any of these
  are rejected at ingest, at enrichment and at write time, and dropped again at query time.
- The cited unit must be one of the retrieved ones. Unknown ids the model invents are
  removed and shown to the user.
- Enginuity T2 has no page numbers, so each figure becomes its own document
  (`enginuity-t2/figNN`, page 1). That is reported as is; we do not invent page numbers.
- All corpora are public. Keys live only in `rag/.env`, which is git-ignored.

## Reflection
_To write after the measured runs: what the numbers say about the prediction, which fix
earned its place, and what we would do next (row-level table units, image embeddings for
figures with poor captions)._
