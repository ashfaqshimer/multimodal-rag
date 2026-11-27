import pytest

from app import config


def _env(monkeypatch, **kv):
    base = dict(OPENROUTER_API_KEY="or-key", ANTHROPIC_API_KEY="an-key",
                EMBED_MODEL="nvidia/nemotron-3.5-embed-1b:free", EMBED_DIMENSIONS="1024",
                VECTOR_BACKEND="memory")
    for r in config.CHAT_ROLES:
        base[f"{r.upper()}_PROVIDER"] = "anthropic"
        base[f"{r.upper()}_MODEL"] = "claude-haiku-5-5"
    base.update(kv)
    for k, v in base.items():
        monkeypatch.setenv(k, v)


def test_loads_and_strips_quotes(monkeypatch):
    _env(monkeypatch, EMBED_MODEL=' "nvidia/x:free" ')
    s = config.load_settings()
    assert s.embed_model == "nvidia/x:free"
    assert s.embed_dimensions == 1024
    s.require_keys()


def test_missing_openrouter_key_stops(monkeypatch):
    _env(monkeypatch, OPENROUTER_API_KEY="")
    with pytest.raises(config.ConfigError, match="OPENROUTER_API_KEY"):
        config.load_settings().require_keys()


def test_missing_anthropic_key_only_matters_if_used(monkeypatch):
    _env(monkeypatch, ANTHROPIC_API_KEY="")
    with pytest.raises(config.ConfigError, match="ANTHROPIC_API_KEY"):
        config.load_settings().require_keys()
    overrides = {f"{r.upper()}_PROVIDER": "openrouter" for r in config.CHAT_ROLES}
    _env(monkeypatch, ANTHROPIC_API_KEY="", **overrides)
    config.load_settings().require_keys()  # no anthropic role -> fine


def test_bad_provider_rejected(monkeypatch):
    _env(monkeypatch, TEXT_PROVIDER="openai")
    with pytest.raises(config.ConfigError, match="TEXT_PROVIDER"):
        config.load_settings()
