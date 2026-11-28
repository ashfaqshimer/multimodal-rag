import json

import pytest
from fastapi.testclient import TestClient

from app import config, generate, llm, retrieve, store
from app.schemas import Artefact, Provenance, Unit

REAL_EMBED = llm.embed  # captured before fixtures patch it


@pytest.fixture
def env(tmp_path, monkeypatch):
    s = config.Settings(**{**config.load_settings().__dict__, "data_dir": tmp_path, "vector_backend": "memory",
                           "embed_model": "fake", "embed_dimensions": 2, "openrouter_api_key": "x",
                           "anthropic_api_key": "x"})
    monkeypatch.setattr(config, "_settings", s)
    m = store.MemoryStore(tmp_path / "idx.json")
    monkeypatch.setattr(store, "_store", m)
    monkeypatch.setattr(llm, "embed", lambda texts, use_cache=True: [[1.0, 0.0] for _ in texts])
    (tmp_path / "artefacts").mkdir()
    from PIL import Image
    Image.new("RGB", (40, 30), "white").save(tmp_path / "artefacts" / "f.png")
    s.index_report_path.write_text(json.dumps({"embed_model": "fake", "embed_dimensions": 2}))
    return s, m


def _put(m, units):
    m.reset(2)
    m.upsert(units, [[1.0, 0.0]] * len(units))


FIG = Unit(type="figure", search_text="gearbox cover exploded view", artefact=Artefact(image_path="artefacts/f.png"),
           provenance=Provenance(document_id="tm", page=7, unit_id="tm:p7:fig1"), meta={"caption": "gearbox"})
TAB = Unit(type="table", search_text="PART NUMBER=6828843", provenance=Provenance(document_id="tm", page=8, unit_id="tm:p8:tab1"),
           artefact=Artefact(table_rows=[["ITEM", "PART"], ["1", "23008019"], ["2", "6828843"]]))


def test_figure_answer_returns_real_image_and_citation(env, monkeypatch):
    _, m = env
    _put(m, [FIG, TAB])
    monkeypatch.setattr(llm, "chat", lambda role, prompt, **k: "Item 2 is the shoulder pin [tm:p7:fig1] [made:up:id].")
    r = generate.answer("show the gearbox cover")
    assert r["status"] == "answered" and r["answer_type"] == "figure"
    assert r["artefact"]["image_url"] == "/artefact/tm:p7:fig1"
    assert r["citation"]["label"] == "tm > p.7 > tm:p7:fig1"
    assert "made:up:id" not in r["answer"] and r["unknown_citations"] == ["made:up:id"]
    assert [s["cited"] for s in r["sources"]] == [True, False]


def test_table_answer_keeps_rows_and_highlights(env, monkeypatch):
    _, m = env
    _put(m, [TAB])
    monkeypatch.setattr(llm, "chat", lambda role, prompt, **k: "Part 6828843 is item 2 [tm:p8:tab1].\nROWS: r2")
    r = generate.answer("part number 6828843?")
    assert r["artefact"]["rows"][2] == ["2", "6828843"] and r["artefact"]["highlight_rows"] == [2]
    assert "ROWS" not in r["answer"]


def test_abstains_when_sources_lack_answer(env, monkeypatch):
    _, m = env
    _put(m, [TAB])
    monkeypatch.setattr(llm, "chat", lambda *a, **k: generate.NOT_FOUND)
    r = generate.answer("what colour is the sky?")
    assert r["status"] == "abstained" and r["citation"] is None and r["sources"]


def test_abstains_with_no_sourced_hit(env, monkeypatch):
    _, m = env
    m.reset(2)  # empty
    monkeypatch.setattr(retrieve, "check_index", lambda: {})
    r = generate.answer("anything")
    assert r["status"] == "abstained" and "page" in r["abstain_reason"]


def test_api_errors_and_artefact_guard(env, monkeypatch):
    _, m = env
    _put(m, [FIG])
    from app import server
    c = TestClient(server.app)
    assert c.get("/artefact/tm:p7:fig1").status_code == 200
    evil = FIG.model_copy(deep=True)
    evil.artefact.image_path = "../../../../Windows/win.ini"
    evil.provenance.unit_id = "tm:p7:evil"
    m.upsert([evil], [[1.0, 0.0]])
    assert c.get("/artefact/tm:p7:evil").status_code == 403

    def boom(*a, **k):
        raise llm.ModelError("figure", "dead/model:free", "retired", "404 No endpoints found")
    monkeypatch.setattr(llm, "chat", boom)
    r = c.post("/query", json={"question": "show the gearbox"})
    assert r.status_code == 502 and r.json()["error_kind"] == "upstream" and r.json()["model"] == "dead/model:free"
    h = c.get("/health").json()
    assert h["status"] == "degraded" and any(p["kind"] == "model" for p in h["problems"])

    s = config.Settings(**{**config.settings().__dict__, "openrouter_api_key": ""})
    monkeypatch.setattr(config, "_settings", s)
    monkeypatch.setattr(llm, "embed", REAL_EMBED)  # real path: key check happens before any network call
    r = c.post("/query", json={"question": "show the gearbox"})
    assert r.status_code == 503 and r.json()["error_kind"] == "config"


def test_sentence_citing_only_unretrieved_units_is_dropped():
    from app.generate import _check_citations
    allowed = {"d:p1:tab1"}
    text = ("Item 4 is a gasket [d:p1:tab1]. In fig01, item 3 is part 5138659 [x:p9:tab1]. "
            "Items 11 and 12 are also gaskets [d:p1:tab1, x:p9:tab1].")
    out, cited, unknown = _check_citations(text, allowed)
    assert "5138659" not in out                      # the unsupported claim is gone, not just un-cited
    assert out == "Item 4 is a gasket [d:p1:tab1]. Items 11 and 12 are also gaskets [d:p1:tab1]."
    assert cited == ["d:p1:tab1"] and unknown == ["x:p9:tab1", "x:p9:tab1"]
    assert _check_citations("Only this [x:p9:tab1].", allowed)[0] == ""


def test_generated_caption_is_whole_sentences():
    from app.generate import _first_sentences
    cap = ("TM 9-2320-360-24P, Figure 3. Cylinder Block (Sheet 3 of 3). Page 2-8. This is an exploded-view "
           "illustration of an engine cylinder block assembly. Callout numbers 1 through 38 are shown, "
           "including the stabilizer and cap-brace pieces.")
    out = _first_sentences(cap)
    assert out.endswith(".") and len(out) <= 220 and "Callout number" not in out.rstrip(".")[-15:]
    assert _first_sentences("One very long sentence " * 40).endswith("…")


def test_not_in_sources_token_never_leaks_into_an_answer():
    from app.generate import _strip_not_found
    assert _strip_not_found("NOT_IN_SOURCES") == ""                       # -> abstain
    assert _strip_not_found("  NOT_IN_SOURCES.\n") == ""
    partial = "The sources list plugs by part number [a:p1:tab1]. NOT_IN_SOURCES"
    assert _strip_not_found(partial) == "The sources list plugs by part number [a:p1:tab1]."


def test_demo_examples_cover_every_answer_path(tmp_path, monkeypatch):
    import dataclasses
    from app import config, server
    monkeypatch.setattr(config, "_settings", dataclasses.replace(config.settings(), data_dir=tmp_path))
    types = [e["type"] for e in server.examples()]
    assert types == ["figure", "table", "text", "refusal"]
