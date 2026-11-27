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
