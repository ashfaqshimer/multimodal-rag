"""The only module that calls model APIs.

- Embeddings: OpenRouter (OpenAI-compatible), batched, cached on disk by content.
- Chat / vision: per-role provider, Anthropic (Claude) or OpenRouter.
Errors always name the role and model.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from dataclasses import dataclass

import anthropic
import openai

from .config import RoleModel, Settings, settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class ModelError(Exception):
    """An upstream model call failed. `kind` is 'retired', 'rate_limited', 'auth', 'empty' or 'upstream'."""

    def __init__(self, role: str, model: str, kind: str, reason: str):
        self.role, self.model, self.kind, self.reason = role, model, kind, reason
        super().__init__(f"[{role}] {model}: {kind}: {reason}")


@dataclass
class CallStats:
    calls: int = 0
    cache_hits: int = 0


STATS = CallStats()


# ---------------------------------------------------------------- clients / throttle

_clients: dict[str, object] = {}
_lock = threading.Lock()
_last_or_call = 0.0


def _openrouter(s: Settings) -> openai.OpenAI:
    if "or" not in _clients:
        _clients["or"] = openai.OpenAI(base_url=OPENROUTER_BASE_URL, api_key=s.openrouter_api_key, max_retries=4)
    return _clients["or"]  # type: ignore[return-value]


def _anthropic(s: Settings) -> anthropic.Anthropic:
    if "an" not in _clients:
        _clients["an"] = anthropic.Anthropic(api_key=s.anthropic_api_key, max_retries=4)
    return _clients["an"]  # type: ignore[return-value]


def _throttle_openrouter(s: Settings) -> None:
    """Keep under the free-tier per-minute cap."""
    global _last_or_call
    gap = 60.0 / max(1, s.openrouter_rpm)
    with _lock:
        wait = _last_or_call + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_or_call = time.monotonic()


def _classify_openai_error(role: str, model: str, e: Exception) -> ModelError:
    if isinstance(e, openai.NotFoundError):
        return ModelError(role, model, "retired", f"404 (slug retired or no endpoints found): {e}")
    if isinstance(e, openai.RateLimitError):
        return ModelError(role, model, "rate_limited", str(e))
    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return ModelError(role, model, "auth", str(e))
    return ModelError(role, model, "upstream", f"{type(e).__name__}: {e}")


def _classify_anthropic_error(role: str, model: str, e: Exception) -> ModelError:
    if isinstance(e, anthropic.NotFoundError):
        return ModelError(role, model, "retired", f"404 model not found: {e}")
    if isinstance(e, anthropic.RateLimitError):
        return ModelError(role, model, "rate_limited", str(e))
    if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return ModelError(role, model, "auth", str(e))
    return ModelError(role, model, "upstream", f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- embeddings

def _embed_cache_path(s: Settings, text: str):
    key = hashlib.sha256(f"{s.embed_model}|{s.embed_dimensions}|{text}".encode()).hexdigest()
    return s.cache_dir / "embeddings" / key[:2] / f"{key}.json"


def embed(texts: list[str], use_cache: bool = True) -> list[list[float]]:
    """Embed texts with EMBED_MODEL. Batched (EMBED_BATCH per call) and cached by content."""
    s = settings()
    s.require_keys()
    out: list[list[float] | None] = [None] * len(texts)
    todo: list[int] = []
    for i, t in enumerate(texts):
        p = _embed_cache_path(s, t)
        if use_cache and p.exists():
            out[i] = json.loads(p.read_text(encoding="utf-8"))
            STATS.cache_hits += 1
        else:
            todo.append(i)

    for start in range(0, len(todo), s.embed_batch):
        idx = todo[start:start + s.embed_batch]
        kwargs = {"model": s.embed_model, "input": [texts[i] for i in idx]}
        if s.embed_dimensions:
            kwargs["dimensions"] = s.embed_dimensions
        _throttle_openrouter(s)
        try:
            resp = _openrouter(s).embeddings.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - re-raised as a named ModelError
            raise _classify_openai_error("embeddings", s.embed_model, e) from e
        STATS.calls += 1
        data = sorted(resp.data, key=lambda d: d.index)
        if len(data) != len(idx):
            raise ModelError("embeddings", s.embed_model, "upstream",
                             f"asked for {len(idx)} vectors, got {len(data)}")
        for i, d in zip(idx, data):
            vec = list(d.embedding)
            if s.embed_dimensions and len(vec) > s.embed_dimensions:
                vec = vec[: s.embed_dimensions]  # client-side truncation if the API ignored `dimensions`
            out[i] = vec
            p = _embed_cache_path(s, texts[i])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(vec))
    return out  # type: ignore[return-value]


# ---------------------------------------------------------------- chat / vision

def _sniff_media_type(img: bytes) -> str:
    if img[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if img[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if img[:4] == b"RIFF" and img[8:12] == b"WEBP":
        return "image/webp"
    if img[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    raise ValueError("unsupported image format (expected png/jpeg/webp/gif)")


def chat(role: str, prompt: str, *, system: str | None = None, image: bytes | None = None,
         max_tokens: int = 1024) -> str:
    """One chat call for a configured role ('vision', 'text', 'figure', 'judge').

    Thinking/reasoning is switched off: these are short, bounded tasks, and reasoning
    tokens can silently eat the budget and leave an empty answer.
    """
    s = settings()
    s.require_keys()
    rm: RoleModel = s.role(role)
    text = _chat_anthropic(s, rm, prompt, system, image, max_tokens) if rm.provider == "anthropic" \
        else _chat_openrouter(s, rm, prompt, system, image, max_tokens)
    STATS.calls += 1
    if not text.strip():
        raise ModelError(role, rm.model, "empty", "model returned an empty answer (reasoning budget? max_tokens?)")
    return text.strip()


def _chat_anthropic(s, rm: RoleModel, prompt, system, image, max_tokens) -> str:
    content: list[dict] = []
    if image is not None:
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": _sniff_media_type(image),
            "data": base64.standard_b64encode(image).decode("ascii")}})
    content.append({"type": "text", "text": prompt})
    kwargs = dict(model=rm.model, max_tokens=max_tokens, messages=[{"role": "user", "content": content}],
                  thinking={"type": "disabled"})
    if system:
        kwargs["system"] = system
    try:
        resp = _anthropic(s).messages.create(**kwargs)
    except Exception as e:  # noqa: BLE001
        raise _classify_anthropic_error(rm.role, rm.model, e) from e
    if resp.stop_reason == "refusal":
        raise ModelError(rm.role, rm.model, "upstream", "model refused the request")
    return "".join(b.text for b in resp.content if b.type == "text")


def _chat_openrouter(s, rm: RoleModel, prompt, system, image, max_tokens) -> str:
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    if image is not None:
        uri = f"data:{_sniff_media_type(image)};base64,{base64.standard_b64encode(image).decode('ascii')}"
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": prompt}]})
    else:
        messages.append({"role": "user", "content": prompt})
    _throttle_openrouter(s)
    try:
        resp = _openrouter(s).chat.completions.create(
            model=rm.model, messages=messages, max_tokens=max_tokens, temperature=0,
            extra_body={"reasoning": {"enabled": False}})
    except Exception as e:  # noqa: BLE001
        raise _classify_openai_error(rm.role, rm.model, e) from e
    if not resp.choices:
        raise ModelError(rm.role, rm.model, "upstream", "no choices returned")
    return resp.choices[0].message.content or ""
