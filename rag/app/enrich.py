"""Enrich: make figures and tables retrievable without touching the artefact.

- Figures: a search-oriented caption from the vision model, cached on disk by
  (image bytes, prompt version, model). Re-runs never pay twice.
- Tables: linearised to `column=value` rows for search; structured cells stay as the artefact.
- Units that cannot be made retrievable are rejected with a reason, never indexed.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from PIL import Image

from . import llm
from .config import settings
from .schemas import Unit

CAPTION_PROMPT_VERSION = "v1"
CAPTION_PROMPT = """You are indexing a figure from a technical maintenance manual so a field engineer can find it with a text search.

Describe the figure in about 100 words, as plain text with no markdown. Include:
- the system, assembly or component shown (use the exact names printed on the figure)
- every legible label, callout number, part number, figure number and sheet number
- the type of figure (exploded view, wiring diagram, schematic, flow chart, photo, chart, table image)
- what an engineer would use it for (removal, installation, inspection, wiring, troubleshooting)
Do not guess names that are not visible.{hint}"""

GENERIC_CAPTION = re.compile(r"^\W*(a|an|the)?\s*(technical|engineering|mechanical)?\s*(diagram|drawing|image|figure)\W*$",
                             re.IGNORECASE)
MIN_CAPTION_CHARS = 60
MAX_IMAGE_SIDE = 1600
TABLE_MAX_CHARS = 6000


@dataclass
class EnrichRejection:
    unit_id: str | None
    type: str
    reason: str


def _downscale_png(raw: bytes) -> bytes:
    img = Image.open(io.BytesIO(raw))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def _caption_cache_path(image: bytes, hint: str):
    s = settings()
    model = s.role("vision").model
    key = hashlib.sha256(image + f"|{CAPTION_PROMPT_VERSION}|{model}|{hint}".encode()).hexdigest()
    return s.cache_dir / "captions" / key[:2] / f"{key}.json"


def caption_figure(u: Unit) -> tuple[str, bool]:
    """Returns (caption, from_cache). Raises llm.ModelError on model failure."""
    s = settings()
    raw = (s.data_dir / u.artefact.image_path).read_bytes()
    image = _downscale_png(raw)
    page_caption = u.meta.get("page_caption") or ""
    hint = f"\nThe printed caption near this figure reads: \"{page_caption}\"." if page_caption else ""
    p = _caption_cache_path(image, hint)
    if p.exists():
        llm.STATS.cache_hits += 1
        return json.loads(p.read_text(encoding="utf-8"))["caption"], True
    text = llm.chat("vision", CAPTION_PROMPT.format(hint=hint), image=image, max_tokens=400)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"caption": text, "unit_id": u.id, "model": s.role("vision").model,
                             "prompt_version": CAPTION_PROMPT_VERSION}))
    return text, False


def linearise_table(u: Unit) -> str:
    rows = u.artefact.table_rows or []
    if len(rows) < 2:
        return ""
    header = [h or f"col{i+1}" for i, h in enumerate(rows[0])]
    parts = [x for x in (u.meta.get("page_caption"), u.meta.get("heading")) if x]
    parts.append("Table columns: " + " | ".join(header))
    for r in rows[1:]:
        cells = [f"{header[i] if i < len(header) else f'col{i+1}'}={c}" for i, c in enumerate(r) if c]
        if cells:
            parts.append("; ".join(cells))
    text = re.sub(r"[ \t]+", " ", "\n".join(parts)).strip()
    return text[:TABLE_MAX_CHARS]


def enrich(units: list[Unit], workers: int = 6, log=print) -> tuple[list[Unit], list[EnrichRejection]]:
    """Fill search_text for figures and tables. Text units pass through."""
    ok: list[Unit] = []
    rejected: list[EnrichRejection] = []

    def reject(u: Unit, reason: str):
        rejected.append(EnrichRejection(u.provenance.unit_id, u.type, reason))

    candidates = []
    for u in units:
        missing = u.provenance.missing_fields()
        if missing:
            reject(u, "missing provenance: " + ", ".join(missing))
        else:
            candidates.append(u)

    figures = [u for u in candidates if u.type == "figure"]

    def do_caption(u: Unit):
        try:
            return u, *caption_figure(u), None
        except llm.ModelError as e:
            return u, "", False, f"caption failed: {e.kind}: {e.reason[:120]}"
        except FileNotFoundError:
            return u, "", False, "figure image missing on disk"

    captions: dict[str, tuple[str, bool, str | None]] = {}
    if figures:
        log(f"captioning {len(figures)} figures ({workers} workers)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (u, cap, cached, err) in enumerate(ex.map(do_caption, figures), 1):
                captions[u.id] = (cap, cached, err)
                if i % 25 == 0:
                    log(f"  {i}/{len(figures)}")

    for u in candidates:
        if u.type == "figure":
            cap, cached, err = captions[u.id]
            if err:
                reject(u, err)
                continue
            if len(cap) < MIN_CAPTION_CHARS or GENERIC_CAPTION.match(cap):
                reject(u, f"unusable caption ({len(cap)} chars): {cap[:60]!r}")
                continue
            page_caption = u.meta.get("page_caption") or ""
            u.search_text = f"{page_caption}\n{cap}".strip()
            u.meta["caption"] = cap
            u.meta["caption_cached"] = cached
        elif u.type == "table":
            text = linearise_table(u)
            if not text:
                reject(u, "table has no data rows")
                continue
            u.search_text = text
        elif not u.search_text.strip():
            reject(u, "empty text")
            continue
        ok.append(u)
    return ok, rejected
