"""Parse and route: PDF pages -> text / figure / table units with provenance.

Every page gets signals (text chars, image coverage, tables), a class
(blank | native | scanned | mixed), and, if scanned, goes through an OCR quality
gate. Pages that fail the gate go to a review queue and are never indexed.

Loaders share one contract: `load() -> IngestResult`.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

from .schemas import Artefact, Provenance, Unit

# ---------------------------------------------------------------- thresholds (tunable)

SCANNED_MIN_COVERAGE = 0.80     # a page-filling image...
SCANNED_MAX_CHARS = 100         # ...with (almost) no text layer
BLANK_MAX_CHARS = 20
FIGURE_MIN_AREA_FRAC = 0.04     # ignore icons, logos and rules below 4% of page area
FIGURE_MIN_SIDE_PT = 72         # and anything narrower/shorter than 1 inch
OCR_MIN_CONF = 0.80             # mean line confidence
OCR_MAX_GARBLED = 0.35          # share of garbage tokens
OCR_MIN_CHARS = 40              # an OCR'd page with less text has nothing to index
TEXT_CHUNK_CHARS = 900
RUNNING_LINE_MIN_SHARE = 0.25   # a line on >=25% of pages is a running header/footer
RENDER_DPI = 150
TABLE_MIN_DRAWINGS = 5          # only look for tables on pages with ruling lines (find_tables is slow)

FIGURE_CAPTION_RE = re.compile(r"^\s*(figure|fig\.)\s*[A-Z]?\d+[A-Z]?\b.*", re.IGNORECASE)


# ---------------------------------------------------------------- data shapes

@dataclass
class PageSignals:
    page: int
    chars: int
    n_images: int
    image_coverage: float
    n_drawings: int
    n_tables: int
    cls: str = ""
    ocr: dict | None = None


@dataclass
class ReviewItem:
    document_id: str
    page: int
    reason: str
    detail: dict = field(default_factory=dict)


@dataclass
class IngestResult:
    units: list[Unit]
    pages: list[PageSignals] = field(default_factory=list)
    review_queue: list[ReviewItem] = field(default_factory=list)

    def page_class_counts(self) -> dict[str, int]:
        return dict(Counter(p.cls for p in self.pages))

    def unit_type_counts(self) -> dict[str, int]:
        return dict(Counter(u.type for u in self.units))


class Loader:
    """One contract for every corpus."""
    name = "base"

    def load(self) -> IngestResult:  # pragma: no cover - interface
        raise NotImplementedError


# ---------------------------------------------------------------- page signals + routing

def page_signals(page: pymupdf.Page, page_no: int) -> PageSignals:
    area = page.rect.width * page.rect.height
    imgs = page.get_image_info()
    cov = 0.0
    for b in imgs:
        r = pymupdf.Rect(b["bbox"]) & page.rect
        cov += r.width * r.height
    return PageSignals(
        page=page_no,
        chars=len(page.get_text().strip()),
        n_images=len(imgs),
        image_coverage=round(min(cov / area, 1.0), 3),
        n_drawings=len(page.get_drawings()),
        n_tables=0,  # filled in by find_page_tables (slow, so only run where rules exist)
    )


def classify(sig: PageSignals) -> str:
    if sig.chars <= BLANK_MAX_CHARS and sig.n_images == 0 and sig.n_drawings == 0:
        return "blank"
    if sig.image_coverage >= SCANNED_MIN_COVERAGE and sig.chars <= SCANNED_MAX_CHARS:
        return "scanned"
    if sig.n_images > 0 and sig.image_coverage >= FIGURE_MIN_AREA_FRAC:
        return "mixed"
    return "native"


# ---------------------------------------------------------------- OCR + quality gate

_ocr_engine = None


def _rapidocr():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    return _ocr_engine


def garbled_ratio(text: str) -> float:
    """Share of tokens that look like OCR garbage: no letters/digits, or long runs of mixed junk."""
    toks = text.split()
    if not toks:
        return 1.0
    bad = 0
    for t in toks:
        alnum = sum(c.isalnum() for c in t)
        if alnum == 0:
            bad += 1
        elif len(t) >= 4 and alnum / len(t) < 0.5:
            bad += 1
        elif re.search(r"[^\x20-\x7E]", t):
            bad += 1
    return bad / len(toks)


def ocr_page(page: pymupdf.Page, backend: str = "rapidocr", running: set[str] | None = None) -> dict:
    """Returns {text, mean_conf, garbled, chars, status, passed, reason, backend}.

    status: 'passed' (index it), 'failed' (review queue, never indexed) or 'no_text'
    (nothing but running headers/captions/page numbers, e.g. a scanned drawing).
    Scores are computed after removing running headers and footers.
    """
    png = page.get_pixmap(dpi=RENDER_DPI).tobytes("png")
    if backend == "vision":
        from . import llm
        text = llm.chat("vision", "Transcribe all text on this scanned manual page exactly, in reading "
                        "order. Output only the text.", image=png, max_tokens=4000)
        conf = None
    else:
        result, _ = _rapidocr()(png)
        lines = result or []
        text = "\n".join(l[1] for l in lines)
        conf = sum(float(l[2]) for l in lines) / len(lines) if lines else 0.0
    running = running or set()
    content = "\n".join(l for l in text.splitlines()
                        if l.strip() and _norm_line(l) not in running and not FIGURE_CAPTION_RE.match(l))
    g = garbled_ratio(content) if content.strip() else 0.0
    reasons = []
    if conf is not None and conf < OCR_MIN_CONF:
        reasons.append(f"mean_conf {conf:.2f} < {OCR_MIN_CONF}")
    if g > OCR_MAX_GARBLED:
        reasons.append(f"garbled {g:.2f} > {OCR_MAX_GARBLED}")
    if reasons:
        status = "failed"
    elif len(content.strip()) < OCR_MIN_CHARS:
        status, reasons = "no_text", [f"only {len(content.strip())} content chars after removing headers"]
    else:
        status = "passed"
    return {"text": text, "mean_conf": None if conf is None else round(conf, 3), "garbled": round(g, 3),
            "chars": len(content.strip()), "status": status, "passed": status == "passed",
            "reason": "; ".join(reasons), "backend": backend}


# ---------------------------------------------------------------- text helpers

_DOT_LEADER = re.compile(r"(?:\s*\.){3,}\s*")
_SPACED = re.compile(r"^(?:\S ){3,}\S$")


def clean_cell(s: str | None) -> str:
    if not s:
        return ""
    s = s.replace("\n", " ")
    s = _DOT_LEADER.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if _SPACED.match(s):  # "2 8 4 0 - 0 1 - 2 4 6" -> "2840-01-246"
        s = s.replace(" ", "")
    return s


def _norm_line(s: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", s.strip().lower()))


def running_lines(doc: pymupdf.Document) -> set[str]:
    """Lines (digits normalised) repeated on many pages: headers, footers, page numbers."""
    counts: Counter[str] = Counter()
    for page in doc:
        seen = {_norm_line(l) for l in page.get_text().splitlines() if l.strip()}
        counts.update(seen)
    n = max(1, len(doc))
    return {l for l, c in counts.items() if c / n >= RUNNING_LINE_MIN_SHARE and len(l) < 60}


# ---------------------------------------------------------------- tables

@dataclass
class TableRegion:
    bbox: tuple[float, float, float, float]
    col_x0: list[float]
    header: list[str]
    header_bottom: float
    grid: list[list[str]]  # pdfplumber's own cell grid, used if word bucketing finds nothing
    key_cols: int = 2      # a line with these leading columns empty continues the row above
    title: str = ""


TABLE_CAPTION_RE = re.compile(r"^\s*table\s+[A-Z]?\d+(?:[-.]\d+)*\.?(?:\s+\S.*)?$", re.IGNORECASE)


def _word_lines(words: list, tol: float = 2.5) -> list[list]:
    words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list] = []
    for w in words:
        yc = (w[1] + w[3]) / 2
        if lines and abs(lines[-1][0] - yc) <= tol:
            lines[-1][1].append(w)
        else:
            lines.append([yc, [w]])
    return [sorted(ws, key=lambda w: w[0]) for _, ws in lines]


def _unruled_tables(page: pymupdf.Page, plumber_page=None) -> list[TableRegion]:
    """Tables with only a header rule: find a 'Table N-M.' caption, take the next line as the
    column header, and split columns at the midpoints of the gaps between header groups."""
    out = []
    words = page.get_text("words")
    lines = _word_lines(words)
    for i, ws in enumerate(lines):
        text = " ".join(w[4] for w in ws)
        if not TABLE_CAPTION_RE.match(text):
            continue
        # skip the title line(s) right under the caption until a line with >=2 gapped groups
        for hdr in lines[i + 1:i + 4]:
            groups: list[list] = []
            for w in hdr:
                if groups and w[0] - groups[-1][-1][2] < 12:
                    groups[-1].append(w)
                else:
                    groups.append([w])
            if 2 <= len(groups) <= 10:
                break
        else:
            continue
        x_left = 0.0  # headers are centred over their column, so the first column starts at the margin
        col_x0 = [x_left] + [round((groups[j - 1][-1][2] + groups[j][0][0]) / 2, 1)
                                       for j in range(1, len(groups))]
        header = [clean_cell(" ".join(w[4] for w in g)) for g in groups]
        top = max(w[3] for w in hdr)
        bottom = page.rect.height - 36
        bbox = (x_left, min(w[1] for w in hdr), page.rect.width, bottom)
        out.append(TableRegion(bbox, col_x0, header, top, [header], key_cols=1, title=text))
    return out


def find_page_tables(plumber_page, sig: PageSignals, page: pymupdf.Page | None = None) -> list[TableRegion]:
    """Detect ruled tables with pdfplumber (~20x faster than PyMuPDF's finder on these pages).

    Parts lists are drawn as a short header row (or two) above one tall body cell per
    column, so the header is everything above the tallest row, and that row's cells
    give the column boundaries.
    """
    if sig.cls == "scanned" or plumber_page is None:
        return []
    tabs = []
    if sig.n_drawings >= TABLE_MIN_DRAWINGS:
        try:
            tabs = plumber_page.find_tables()
        except Exception:  # noqa: BLE001 - table finder can choke on odd pages
            tabs = []
    out = []
    for t in tabs:
        grid = [[c or "" for c in r] for r in t.extract()]
        if not t.rows or not grid:
            continue
        height = t.bbox[3] - t.bbox[1]
        tallest = max(range(len(t.rows)), key=lambda i: t.rows[i].bbox[3] - t.rows[i].bbox[1])
        trow = t.rows[tallest]
        if len(t.rows) > 1 and (trow.bbox[3] - trow.bbox[1]) > 0.5 * height:
            n_hdr, header_bottom, col_src = tallest, trow.bbox[1], trow
        else:
            n_hdr, header_bottom, col_src = 1, t.rows[0].bbox[3], t.rows[0]
        col_x0 = sorted({round(c[0], 1) for c in col_src.cells if c})
        ncol = len(col_x0)
        if ncol < 2:
            continue
        header = []
        for ci in range(len(grid[0])):
            parts = [grid[r][ci] for r in range(min(n_hdr, len(grid))) if ci < len(grid[r]) and grid[r][ci]]
            header.append(clean_cell(" ".join(parts)))
        if len(header) != ncol:
            header = [h for h in header if h][:ncol]
        if len(header) != ncol:
            header = [f"col{i+1}" for i in range(ncol)]
        out.append(TableRegion(tuple(t.bbox), col_x0, header, header_bottom,
                               [[clean_cell(c) for c in r] for r in grid]))
    if not out and page is not None:
        out = _unruled_tables(page, plumber_page)
    sig.n_tables = len(out)
    return out


def table_rows(page: pymupdf.Page, tab: TableRegion) -> list[list[str]]:
    """Rebuild rows from word positions inside the table bbox.

    Table finders put a whole column of a parts list into one cell. We bucket words by
    line (y) and column (x) instead, and merge continuation lines into the row above.
    """
    words = page.get_text("words", clip=pymupdf.Rect(tab.bbox))
    words = [w for w in words if (w[1] + w[3]) / 2 > tab.header_bottom + 0.5]
    if not words:
        return tab.grid
    col_x0 = tab.col_x0

    def col_of(xc: float) -> int:
        i = 0
        for j, x0 in enumerate(col_x0):
            if xc >= x0 - 1:
                i = j
        return i

    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list] = []
    for w in words:
        yc = (w[1] + w[3]) / 2
        if lines and abs(lines[-1][0] - yc) <= 2.5:
            lines[-1][1].append(w)
        else:
            lines.append([yc, [w]])

    rows: list[list[str]] = []
    ncol = len(col_x0)
    for _, ws in lines:
        cells = [""] * ncol
        for w in sorted(ws, key=lambda w: w[0]):
            c = col_of((w[0] + w[2]) / 2)
            cells[c] = (cells[c] + " " + w[4]).strip()
        cells = [clean_cell(c) for c in cells]
        if not any(cells):
            continue
        # a continuation line has nothing in the leading key columns -> merge into previous row
        key_cols = cells[: min(tab.key_cols, ncol)]
        if rows and not any(key_cols):
            prev = rows[-1]
            for i, c in enumerate(cells):
                if c:
                    prev[i] = (prev[i] + " " + c).strip()
            continue
        rows.append(cells)
    return [tab.header] + rows


# ---------------------------------------------------------------- figures

def _figure_rects(page: pymupdf.Page, exclude: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """Raster images and clusters of vector drawings big enough to be a figure."""
    area = page.rect.width * page.rect.height
    cands: list[pymupdf.Rect] = []
    for b in page.get_image_info():
        cands.append(pymupdf.Rect(b["bbox"]) & page.rect)
    try:
        cands += [pymupdf.Rect(r) for r in page.cluster_drawings()]
    except Exception:  # noqa: BLE001
        pass

    def big(r: pymupdf.Rect) -> bool:
        return (r.width * r.height) / area >= FIGURE_MIN_AREA_FRAC and min(r.width, r.height) >= FIGURE_MIN_SIDE_PT

    cands = [r for r in cands if big(r) and not any((r & e).get_area() > 0.5 * r.get_area() for e in exclude)]
    # merge overlapping candidates
    merged: list[pymupdf.Rect] = []
    for r in sorted(cands, key=lambda r: -r.get_area()):
        for m in merged:
            if m.intersects(r):
                m |= r
                break
        else:
            merged.append(pymupdf.Rect(r))
    return merged


def _caption_for(page: pymupdf.Page) -> str:
    for line in page.get_text().splitlines():
        if FIGURE_CAPTION_RE.match(line):
            return re.sub(r"\s+", " ", line).strip()
    # captions are sometimes split over lines ("Figure\nE13.\nSpecial Tools")
    flat = re.sub(r"\s+", " ", page.get_text())
    m = re.search(r"(Figure\s+[A-Z]?\d+[A-Z]?\.?\s+[^\n]{3,80}?)(?:\s+\d+\s*$|$)", flat)
    return m.group(1).strip() if m else ""


# ---------------------------------------------------------------- PDF loader

class PdfLoader(Loader):
    name = "pdf"

    def __init__(self, pdf_path: Path, document_id: str, artefacts_dir: Path, ocr_backend: str = "rapidocr",
                 pages: list[int] | None = None):
        self.pdf_path = Path(pdf_path)
        self.document_id = document_id
        self.artefacts_dir = Path(artefacts_dir)
        self.ocr_backend = ocr_backend
        self.pages = pages  # optional 1-based subset

    def load(self) -> IngestResult:
        import pdfplumber
        doc = pymupdf.open(self.pdf_path)
        plumber = pdfplumber.open(self.pdf_path)
        running = running_lines(doc)
        res = IngestResult(units=[])
        fig_dir = self.artefacts_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        for idx, page in enumerate(doc):
            pno = idx + 1
            if self.pages and pno not in self.pages:
                continue
            sig = page_signals(page, pno)
            sig.cls = classify(sig)
            res.pages.append(sig)
            if sig.cls == "blank":
                continue

            base = dict(document_id=self.document_id, page=pno, source_path=str(self.pdf_path.name))
            caption = _caption_for(page)

            # ---- scanned pages: OCR first, behind the quality gate
            ocr = None
            if sig.cls == "scanned":
                ocr = ocr_page(page, self.ocr_backend, running)
                sig.ocr = {k: v for k, v in ocr.items() if k != "text"}
                if not caption:
                    caption = next((l.strip() for l in ocr["text"].splitlines() if FIGURE_CAPTION_RE.match(l)), "")

            # ---- tables
            table_rects: list[pymupdf.Rect] = []
            for ti, tab in enumerate(find_page_tables(plumber.pages[idx], sig, page)):
                rows = table_rows(page, tab)
                if len(rows) < 2:
                    continue
                table_rects.append(pymupdf.Rect(tab.bbox))
                heading = tab.title or _table_heading(rows)
                res.units.append(Unit(
                    type="table", search_text="",  # linearised in enrich
                    artefact=Artefact(table_rows=rows),
                    provenance=Provenance(unit_id=f"{self.document_id}:p{pno}:tab{ti+1}",
                                          bbox=tuple(tab.bbox), **base),
                    meta={"heading": heading, "page_caption": caption}))

            # ---- figures (a scanned page is only a figure if it carries a figure caption)
            if sig.cls != "scanned" or caption:
                for fi, rect in enumerate(_figure_rects(page, table_rects)):
                    uid = f"{self.document_id}:p{pno}:fig{fi+1}"
                    out = fig_dir / f"{_safe(uid)}.png"
                    page.get_pixmap(dpi=RENDER_DPI, clip=rect).save(out)
                    res.units.append(Unit(
                        type="figure", search_text="",  # captioned in enrich
                        artefact=Artefact(image_path=out.relative_to(self.artefacts_dir.parent).as_posix()),
                        provenance=Provenance(unit_id=uid, bbox=tuple(rect), **base),
                        meta={"page_caption": caption, "page_class": sig.cls}))

            # ---- text (native layer, or OCR that passed the gate)
            if ocr is not None:
                if ocr["status"] == "failed":
                    res.review_queue.append(ReviewItem(
                        self.document_id, pno, "ocr_gate_failed",
                        {**sig.ocr, "figure_page": bool(caption)}))
                    continue
                if ocr["status"] == "no_text":
                    continue
                blocks = [ocr["text"]]
                text_source = "ocr"
            else:
                blocks = []
                for b in page.get_text("blocks", sort=True):
                    r = pymupdf.Rect(b[:4])
                    if any((r & t).get_area() > 0.5 * r.get_area() for t in table_rects):
                        continue  # table text lives in the table unit
                    blocks.append(b[4])
                text_source = "native"

            lines = [l for blk in blocks for l in blk.splitlines()]
            lines = [l.strip() for l in lines if l.strip() and _norm_line(l) not in running]
            for ci, chunk in enumerate(_chunks(lines)):
                if len(chunk) < 40:
                    continue
                res.units.append(Unit(
                    type="text", search_text=chunk, artefact=Artefact(text=chunk),
                    provenance=Provenance(unit_id=f"{self.document_id}:p{pno}:txt{ci+1}", **base),
                    meta={"text_source": text_source}))
        plumber.close()
        return res


def _chunks(lines: list[str]) -> list[str]:
    chunks, cur = [], ""
    for l in lines:
        if cur and len(cur) + len(l) + 1 > TEXT_CHUNK_CHARS:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{l}" if cur else l
    if cur:
        chunks.append(cur)
    return chunks


def _table_heading(rows: list[list[str]]) -> str:
    for r in rows[1:4]:
        for c in r:
            if re.match(r"^(GROUP|FIGURE|FIG\.?)\s", c, re.IGNORECASE):
                return c
    return ""


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


# ---------------------------------------------------------------- Enginuity Bench Task 2 loader

class EnginuityT2Loader(Loader):
    """Ready-made figure/table files. The source page is unknown, so each figure group is a
    document ('enginuity-t2/fig01') with page 1, and the file path is kept as source_path."""
    name = "enginuity-t2"

    def __init__(self, root: Path, artefacts_dir: Path):
        self.root = Path(root)
        self.artefacts_dir = Path(artefacts_dir)

    @staticmethod
    def group_of(path: str) -> str:
        m = re.search(r"(?:figure|table)_(\d+)", path)
        return f"fig{m.group(1)}" if m else "unknown"

    def load(self) -> IngestResult:
        res = IngestResult(units=[])
        data_dir = self.artefacts_dir.parent
        for fig in sorted((self.root / "figures").iterdir()):
            g = self.group_of(fig.name)
            res.units.append(Unit(
                type="figure", search_text="",
                artefact=Artefact(image_path=fig.relative_to(data_dir).as_posix()),
                provenance=Provenance(document_id=f"enginuity-t2/{g}", page=1, unit_id=f"enginuity-t2/{g}:figure",
                                      source_path=f"figures/{fig.name}"),
                meta={"page_caption": ""}))
        for tsv in sorted((self.root / "table_data").glob("*.tsv")):
            g = self.group_of(tsv.name)
            n = tsv.stem.split("_")[-1]
            with tsv.open(encoding="utf-8", newline="") as f:
                rows = [[clean_cell(c) for c in r] for r in csv.reader(f, delimiter="\t")]
            rows = [r for r in rows if any(r)]
            img = self.root / "tables" / f"{tsv.stem}.png"
            res.units.append(Unit(
                type="table", search_text="",
                artefact=Artefact(table_rows=rows,
                                  table_image_path=img.relative_to(data_dir).as_posix() if img.exists() else None),
                provenance=Provenance(document_id=f"enginuity-t2/{g}", page=1, unit_id=f"enginuity-t2/{g}:table{n}",
                                      source_path=f"table_data/{tsv.name}"),
                meta={"heading": ""}))
        return res


def save_ingest_report(res: IngestResult, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        **(extra or {}),
        "page_classes": res.page_class_counts(),
        "unit_types": res.unit_type_counts(),
        "ocr_pages": [asdict(p) for p in res.pages if p.ocr],
        "review_queue": [asdict(r) for r in res.review_queue],
    }, indent=2))
