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
| Embeddings | `nvidia/nemotron-3.5-embed-1b:free` | yes | 4,374 | 1,024 dims returned |
| Vision / captioning | `claude-haiku-5-5` | yes | 1,175 | named the colour of a test image correctly |
| Text generation | `claude-haiku-5-5` | yes | 785 | |
| Figure answers | `claude-haiku-5-5` | yes | 630 | |
| Judge | `claude-haiku-5-5` | yes | 822 | |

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

**Build cost (measured).** 267 s in total: ingest 13 s (cached from the routing run), captions
146 s (352 Haiku vision calls, 6 in parallel), embeddings 102 s (26 calls at batch 128), upsert
6 s. No unit was rejected at enrichment or at write time. The figure and table artefacts take
36.7 MB on disk; the vectors take about 13.3 MB.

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
| text | 61 | 0.475 | 0.738 | 0.770 | 0.596 | 0.305 |
| figure | 69 | 0.565 | 0.710 | 0.768 | 0.648 | 0.157 |
| table | 64 | **0.031** | 0.219 | **0.344** | 0.156 | 0.075 |
| all | 194 | 0.361 | 0.557 | 0.629 | 0.469 | 0.176 |

Tagged `eval-baseline`. Report: `rag/data/eval/baseline/report.json`.

**Was the Stage 0 prediction right? No.** Figures were not the worst; tables were, by a wide
margin. The generated captions made figures findable (Enginuity figure Recall@5 is 0.83). Tables
failed because a whole parts list, linearised into one `col=value; ...` string, embeds as a blur
of generic part names. It loses to the many other parts lists and text chunks that use the same
words ("SCREW, CAP, HEX", "WASHER, LOCK"). The pattern in the failures was consistent: the
**right figure ranked first, and its own parts table was missing from the top 5**.

ViDoRe figures (n=9, Recall@5 0.33) and tables (n=4, 0.00) are weak too, but the samples are too
small to rank fixes on.

## Stage 4: Two fixes, measured before and after

`run_eval --compare BEFORE AFTER` prints the change per type and the question ids that entered or left the top 5.

| Fix | Failure it targets | Metric before → after | Questions that moved |
|---|---|---|---|
| 1. Hybrid retrieval (vector + BM25, weight 0.5) | Exact part names and numbers that dense embeddings blur | Table R@5 **0.344 -> 0.172**; text 0.770 -> 0.820; figure MRR 0.648 -> 0.722; all R@5 0.629 -> 0.598 | 11 entered, 17 left (15 of the 17 are Enginuity tables) |
| 2. Figure -> table linking (`LINK_FIGURE_TABLES`) | Right figure retrieved, its parts list missing | Table R@5 **0.344 -> 0.734**, MRR 0.156 -> 0.328; text unchanged; figure 0.768 -> 0.754; all R@5 **0.629 -> 0.753** | 26 entered, 2 left |

**Fix 1 is a negative result, and we kept it off.** BM25 helped where words are distinctive
(text, and figure captions), but generic parts words matched every parts list in data-7, so
tables got worse. It stays available (`RETRIEVAL_MODE=hybrid`, or the UI's retrieval menu); the
default is `vector`.

**Fix 2 is the one we adopted.** In a parts manual the illustration and its parts list are one
thing, so when a figure is retrieved, up to 2 tables from the same document and page are placed
directly after it (the k limit still holds, and an explicit type filter turns linking off).

| Recall@5 by split | dev table | test table | dev figure | test figure |
|---|---|---|---|---|
| baseline | 0.29 | 0.39 | 0.74 | 0.80 |
| hybrid | 0.16 | 0.18 | 0.82 | 0.77 |
| linked (final) | **0.71** | **0.76** | 0.74 | 0.77 |

The gain holds on the held-out test split, so it is not a dev-split artefact. **Caveats:** all 26 gains are Enginuity
questions, where the dataset pairs every figure with its tables. The 4 ViDoRe table questions
did not move (still 0). Table Recall@1 is unchanged (0.03), because a linked table ranks behind
its figure; in the answer path the figure becomes the artefact and the table rows go to the
model as supporting evidence.

## Stage 5: Answers and system cost (Layers B and C)

Command: `python -m eval.run_eval --name final --layers A B C --sample 20`

| Layer B metric | Value |
|---|---|
| Answer correctness (LLM judge, strict) | 0.39 (9 of 23 answered); text 0.54, figure questions 0.20 |
| Faithfulness (LLM judge) | 0.83 (19 of 23) |
| Citation accuracy (cited unit is a gold unit, or a gold page of the right type) | 0.57 |
| Wrong-source rate | 0.43 |
| Artefact correctness (figure questions: the returned figure is the gold one) | 0.60 (6 of 10) |
| Abstentions | 7 of 30 |

Sample: 30 questions (seed 7), vector retrieval with linking. Report: `rag/data/eval/final/report.json`.
Before the citation fix below, the same sample scored 0.30 correctness and 0.74 faithfulness.
Haiku 5.5 does not accept a temperature setting, so generation varies between runs; read that
change as indicative, not exact.

| Layer C metric | Value |
|---|---|
| Latency p50 / p95, end to end | 1.56 s / 3.45 s (retrieval 68 / 91 ms; generation 1.50 / 3.38 s) |
| Model calls per query | 2 (1 embedding + 1 answer); the judge is extra and runs only in evaluation |
| Queries a minute under the free cap | about 18 (embedding-bound); repeated questions hit the cache |
| Ingestion time | about 220 s for data-7 (mostly OCR); every step is cached |
| Vector index size | 3,251 × 1,024 float32 ≈ 13.3 MB |

**What the numbers hide: we read the failures.**
- **All 7 abstentions** are Enginuity serviceability questions ("Can the turbocharger be
  repaired?"). In every case the right figure and parts list were in the top 5, but the reference answers
  come from general knowledge ("typically replaced as a complete assembly") that the parts list
  does not contain. Declining to answer is the intended fail-closed behaviour.
- **The judge is too strict on correctness.** vid-37 answered "reduced to a minimum of 35 feet"
  for a reference of "35 feet", and vid-132 contained the reference's key fact (MIL-DTL-81772
  Type I), yet both were marked incorrect. Treat 0.39 as a lower bound.

**Faithfulness spot check (5 answers, read by hand against the cited unit text).**

| Question | By hand | Judge | Note |
|---|---|---|---|
| vid-37 | faithful | faithful | every claim is in TO_00-25-172CL-5 p45 |
| vid-31 | faithful | **unfaithful** | each claim is in the 2 cited units; the judge confused faithfulness with agreement with the reference |
| vid-132 | faithful | faithful | |
| eng-fig08-q4 | **unfaithful** | unfaithful | "Yes, the pulley is included" is unsupported, and the answer contradicts itself |
| eng-fig02-q3 | **unfaithful** | unfaithful | claims about fig01 table1 had cited a unit that was never retrieved |

We agreed with the judge on 4 of 5. The eng-fig02-q3 case exposed a bug: when the model cited a
unit that was not retrieved, we stripped the id but **kept the sentence**, leaving an unsupported
claim that only looked uncited. Now a sentence whose citations are all invented is dropped; if
nothing is left, the system abstains (`tests/test_generate_server.py`).

## Provenance and data handling
- Every unit carries a document, a 1-based page and a unit id. Units missing any of these
  are rejected at ingest, at enrichment and at write time, and dropped again at query time.
- The cited unit must be one of the retrieved ones. Unknown ids the model invents are
  removed and shown to the user.
- Enginuity T2 has no page numbers, so each figure becomes its own document
  (`enginuity-t2/figNN`, page 1). That is reported as is; we do not invent page numbers.
- All corpora are public. Keys live only in `rag/.env`, which is git-ignored.

## Reflection
**The prediction was wrong, and the reason matters.** We expected figures to fail, because they
have no text of their own. Once a vision model writes a search-oriented caption, figures were
the easy case. Tables were the hard one, which is the opposite of what we assumed: a table has
plenty of text, but it is the *same* text as every other parts list. The lesson is that the
retrieval key has to be distinctive, not just present.

**The fix that worked used structure, not a better model.** Hybrid search is the textbook
answer for part numbers, and on this corpus it made tables worse. What fixed them was using a
fact about the documents: an illustration and its parts list belong together. It cost no model
calls and about 30 lines of code. Its weakness is the same as its strength: it depends on that
layout. For ViDoRe's narrative manuals it did nothing.

**Evaluating the evaluation.** The LLM judge was wrong on 1 of 5 faithfulness calls and too
strict on correctness. Some Enginuity reference answers are general knowledge the manuals do
not contain. A system that abstains correctly is scored as a miss there, so Layer B numbers
need the per-question reading next to them.

**Next, in order of expected value:**
1. Row-level table units (one unit per part row, with the table and page as provenance), so a
   part-number question can find the row itself (table Recall@1 is 0.03 today).
2. Answer-time grounding for the figure path: the eng-fig08-q4 failure came from the model
   reading the illustration and overreaching. Prefer the table rows when both are present.
3. A larger ViDoRe sample for figures and tables (n=9 and n=4 cannot rank fixes).
4. ~~Truncated figure caption in the UI.~~ Done: when a page has no printed caption, the UI shows whole sentences of the generated caption, labelled "Generated description", so model-written text is never shown as if it were the manual's own caption.

![Table answer](img/table-answer.jpg)
![Figure answer](img/figure-answer.jpg)
