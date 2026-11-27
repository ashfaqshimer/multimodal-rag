import pytest

from app import enrich, llm
from app.ingest import PdfLoader
from app.schemas import Artefact, Provenance, Unit


@pytest.fixture(scope="session")
def _ingested(synthetic_pdf, tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    return data_dir, PdfLoader(synthetic_pdf, "synth", data_dir / "artefacts").load().units


@pytest.fixture
def units(_ingested, monkeypatch):
    import shutil

    from app import config
    data_dir, us = _ingested
    shutil.rmtree(data_dir / "cache", ignore_errors=True)  # fresh caption cache per test
    s = config.Settings(**{**config.load_settings().__dict__, "data_dir": data_dir})
    monkeypatch.setattr(config, "_settings", s)
    return [u.model_copy(deep=True) for u in us]


def test_caption_cached_and_table_linearised(units, monkeypatch):
    calls = []

    def fake_chat(role, prompt, image=None, **kw):
        calls.append(role)
        assert image and "Figure 3" in prompt  # page caption passed as a hint
        return "Exploded view of the gearbox cover assembly showing cover, shoulder pin and stepped studs, callouts 1-3."

    monkeypatch.setattr(llm, "chat", fake_chat)
    ok, rejected = enrich.enrich(units, workers=1, log=lambda *_: None)
    assert not rejected
    fig = next(u for u in ok if u.type == "figure")
    assert "gearbox cover" in fig.search_text.lower()
    assert fig.artefact.image_path  # artefact untouched
    tab = next(u for u in ok if u.type == "table")
    assert "PART NUMBER=6828843" in tab.search_text
    assert tab.artefact.table_rows[2] == ["2", "6828843", "PIN, SHOULDER"]  # structure kept

    # second run is served from cache: no new model call
    ok2, _ = enrich.enrich(units, workers=1, log=lambda *_: None)
    assert calls == ["vision"]
    assert next(u for u in ok2 if u.type == "figure").meta["caption_cached"] is True


def test_rejects_generic_caption(units, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "A technical diagram.")
    ok, rejected = enrich.enrich(units, workers=1, log=lambda *_: None)
    assert [r.type for r in rejected] == ["figure"]
    assert not [u for u in ok if u.type == "figure"]


def test_rejects_failed_caption_naming_the_model(units, monkeypatch):
    def boom(*a, **k):
        raise llm.ModelError("vision", "some/model:free", "retired", "404 No endpoints found")
    monkeypatch.setattr(llm, "chat", boom)
    ok, rejected = enrich.enrich(units, workers=1, log=lambda *_: None)
    assert len(rejected) == 1 and "retired" in rejected[0].reason
    assert {u.type for u in ok} == {"text", "table"}


def test_rejects_unit_without_page():
    u = Unit(type="text", search_text="hello world " * 10, artefact=Artefact(text="x"),
             provenance=Provenance(document_id="d", page=None, unit_id="d:x"))
    ok, rejected = enrich.enrich([u], log=lambda *_: None)
    assert not ok and "page" in rejected[0].reason
