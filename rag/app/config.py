"""Single source of truth for configuration. Nothing else reads the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

RAG_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(RAG_ROOT / ".env", override=False)

PROVIDERS = {"anthropic", "openrouter"}
CHAT_ROLES = ("vision", "text", "figure", "judge")


class ConfigError(Exception):
    """Configuration problem (missing key, bad value). Distinct from upstream model errors."""


def _get(name: str, default: str = "") -> str:
    # strip whitespace and accidental quotes around values (a common .env mistake)
    return os.getenv(name, default).strip().strip('"').strip("'")


def _bool(name: str, default: bool = False) -> bool:
    v = _get(name, str(default)).lower()
    return v in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RoleModel:
    role: str
    provider: str
    model: str


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    anthropic_api_key: str
    embed_model: str
    embed_dimensions: int | None
    embed_images: bool
    embed_batch: int
    roles: dict[str, RoleModel]
    openrouter_rpm: int
    vector_backend: str
    qdrant_url: str
    qdrant_collection: str
    cors_origins: list[str]
    retrieval_mode: str
    bm25_weight: float
    link_figure_tables: bool = False
    data_dir: Path = field(default=RAG_ROOT / "data")

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def artefacts_dir(self) -> Path:
        return self.data_dir / "artefacts"

    @property
    def index_report_path(self) -> Path:
        return self.data_dir / "index_report.json"

    def role(self, name: str) -> RoleModel:
        return self.roles[name]

    def require_keys(self) -> None:
        """Fail before any network call if a needed key is missing."""
        needed = {"openrouter"} | {r.provider for r in self.roles.values()}
        missing = []
        if "openrouter" in needed and not self.openrouter_api_key:
            missing.append("OPENROUTER_API_KEY (needed for embeddings"
                           + "".join(f", {r.role}" for r in self.roles.values() if r.provider == "openrouter")
                           + ")")
        if "anthropic" in needed and not self.anthropic_api_key:
            missing.append("ANTHROPIC_API_KEY (needed for "
                           + ", ".join(r.role for r in self.roles.values() if r.provider == "anthropic")
                           + ")")
        if missing:
            raise ConfigError(
                "Missing API key(s): " + "; ".join(missing)
                + f". Set them in {RAG_ROOT / '.env'} (copy .env.example)."
            )


def load_settings() -> Settings:
    roles: dict[str, RoleModel] = {}
    for role in CHAT_ROLES:
        provider = _get(f"{role.upper()}_PROVIDER", "anthropic").lower()
        if provider not in PROVIDERS:
            raise ConfigError(f"{role.upper()}_PROVIDER must be one of {sorted(PROVIDERS)}, got {provider!r}")
        model = _get(f"{role.upper()}_MODEL")
        if not model:
            raise ConfigError(f"{role.upper()}_MODEL is not set")
        roles[role] = RoleModel(role, provider, model)

    dims_raw = _get("EMBED_DIMENSIONS")
    try:
        dims = int(dims_raw) if dims_raw else None
    except ValueError as e:
        raise ConfigError(f"EMBED_DIMENSIONS must be an integer, got {dims_raw!r}") from e

    backend = _get("VECTOR_BACKEND", "qdrant").lower()
    if backend not in {"qdrant", "memory"}:
        raise ConfigError(f"VECTOR_BACKEND must be 'qdrant' or 'memory', got {backend!r}")

    embed_model = _get("EMBED_MODEL")
    if not embed_model:
        raise ConfigError("EMBED_MODEL is not set")

    return Settings(
        openrouter_api_key=_get("OPENROUTER_API_KEY"),
        anthropic_api_key=_get("ANTHROPIC_API_KEY"),
        embed_model=embed_model,
        embed_dimensions=dims,
        embed_images=_bool("EMBED_IMAGES"),
        embed_batch=int(_get("EMBED_BATCH", "32") or 32),
        roles=roles,
        openrouter_rpm=int(_get("OPENROUTER_RPM", "18") or 18),
        vector_backend=backend,
        qdrant_url=_get("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=_get("QDRANT_COLLECTION", "manuals"),
        cors_origins=[o.strip() for o in _get("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()],
        retrieval_mode=_get("RETRIEVAL_MODE", "vector").lower(),
        bm25_weight=float(_get("BM25_WEIGHT", "0.5") or 0.5),
        link_figure_tables=(_get("LINK_FIGURE_TABLES", "false") or "false").lower() in ("1", "true", "yes"),
    )


_settings: Settings | None = None


def settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings
