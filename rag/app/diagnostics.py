"""Model-readiness check: one tiny call per configured role."""
from __future__ import annotations

import io
import time
from dataclasses import dataclass

from PIL import Image, ImageDraw

from . import llm
from .config import settings


@dataclass
class CheckResult:
    role: str
    provider: str
    model: str
    ok: bool
    ms: int
    note: str


def _tiny_image() -> bytes:
    img = Image.new("RGB", (64, 64), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([12, 12, 52, 52], fill=(220, 30, 30))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _timed(fn):
    t0 = time.perf_counter()
    try:
        note = fn()
        return True, int((time.perf_counter() - t0) * 1000), note
    except llm.ModelError as e:
        return False, int((time.perf_counter() - t0) * 1000), f"{e.kind}: {e.reason[:200]}"
    except Exception as e:  # noqa: BLE001
        return False, int((time.perf_counter() - t0) * 1000), f"{type(e).__name__}: {str(e)[:200]}"


def run_checks() -> list[CheckResult]:
    s = settings()
    s.require_keys()
    results: list[CheckResult] = []

    def emb():
        v = llm.embed(["torque specification for the drive shaft bolt"], use_cache=False)[0]
        if s.embed_dimensions and len(v) != s.embed_dimensions:
            raise RuntimeError(f"expected {s.embed_dimensions} dims, got {len(v)}")
        return f"dim={len(v)}"
    ok, ms, note = _timed(emb)
    results.append(CheckResult("embeddings", "openrouter", s.embed_model, ok, ms, note))

    img = _tiny_image()
    for role in ("vision", "text", "figure", "judge"):
        rm = s.role(role)
        if role in ("vision", "figure"):
            fn = lambda r=role: llm.chat(r, "What colour is the square? Answer in one word.", image=img, max_tokens=20)
        else:
            fn = lambda r=role: llm.chat(r, "Reply with the single word: OK", max_tokens=10)
        ok, ms, note = _timed(fn)
        results.append(CheckResult(role, rm.provider, rm.model, ok, ms, note if not ok else f"reply={note!r}"))
    return results
