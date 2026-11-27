import json

import pytest

from app import config, llm, retrieve, store
from app.schemas import Artefact, Provenance, Unit


def _u(uid, typ, text, page=1):
    return Unit(type=typ, search_text=text, artefact=Artefact(text=text),
                provenance=Provenance(document_id="doc", page=page, unit_id=uid))


@pytest.fixture
def mem(tmp_path, monkeypatch):
    s = config.Settings(**{**config.load_settings().__dict__, "data_dir": tmp_path, "vector_backend": "memory",
                           "embed_model": "fake-embed", "embed_dimensions": 3, "openrouter_api_key": "x",
                           "anthropic_api_key": "x"})
    monkeypatch.setattr(config, "_settings", s)
    m = store.MemoryStore(tmp_path / "idx.json")
    monkeypatch.setattr(store, "_store", m)
    monkeypatch.setattr(retrieve, "_bm25", None)
    vocab = {"relay": [1, 0, 0], "torque": [0, 1, 0], "pump": [0, 0, 1]}

    def fake_embed(texts, use_cache=True):
        out = []
        for t in texts:
            v = [0.01, 0.01, 0.01]
            for w, vec in vocab.items():
                if w in t.lower():
                    v = [a + b for a, b in zip(v, vec)]
            out.append(v)
        return out
    monkeypatch.setattr(llm, "embed", fake_embed)
    return s, m


def test_write_time_provenance_fence(mem):
    _, m = mem
    m.reset(3)
    good = _u("doc:p1:t1", "text", "relay wiring")
    bad = _u("doc:pX:t2", "text", "orphan torque text", page=None)
    rejected = m.upsert([good, bad], [[1, 0, 0], [0, 1, 0]])
    assert [r.unit_id for r in rejected] == ["doc:pX:t2"]
    assert "page" in rejected[0].reason
    assert m.count() == 1


def _report(s, model="fake-embed", dims=3):
    s.index_report_path.write_text(json.dumps({"embed_model": model, "embed_dimensions": dims}))


def test_retrieve_with_type_filter_and_citation(mem):
    s, m = mem
    units = [_u("doc:p1:t1", "text", "relay control wiring"), _u("doc:p2:f1", "figure", "relay diagram"),
             _u("doc:p3:tab1", "table", "torque table")]
    m.reset(3)
    m.upsert(units, llm.embed([u.search_text for u in units]))
    _report(s)
    r = retrieve.retrieve("show the relay", k=3)
    assert r.hits[0].unit.type in {"text", "figure"}
    assert all(h.unit.provenance.citation().startswith("doc > p.") for h in r.hits)
    figs = retrieve.retrieve("show the relay", k=3, unit_type="figure").hits
    assert [h.unit.id for h in figs] == ["doc:p2:f1"]


def test_refuses_mismatched_embedding_model(mem):
    s, m = mem
    m.reset(3)
    m.upsert([_u("doc:p1:t1", "text", "relay")], [[1, 0, 0]])
    _report(s, model="some-other-embedder")
    with pytest.raises(retrieve.IndexError_, match="Rebuild"):
        retrieve.retrieve("relay")
    _report(s, dims=1024)
    with pytest.raises(retrieve.IndexError_, match="dims"):
        retrieve.retrieve("relay")


def test_hybrid_finds_exact_part_number(mem):
    s, m = mem
    units = [_u(f"doc:p{i}:tab1", "table", f"PART NUMBER=AN15{i:04d} DESCRIPTION=STUD, STEPPED") for i in range(1, 30)]
    units.append(_u("doc:p99:tab1", "table", "PART NUMBER=6828843 DESCRIPTION=PIN, SHOULDER"))
    m.reset(3)
    m.upsert(units, llm.embed([u.search_text for u in units]))  # all vectors identical: dense search is blind
    _report(s)
    hits = retrieve.retrieve("which item is part 6828843?", k=3, mode="hybrid").hits
    assert hits[0].unit.id == "doc:p99:tab1"


def test_figure_brings_its_page_table_without_mutating_the_store(monkeypatch):
    from app import retrieve as R
    from app.schemas import Artefact, Provenance, Unit
    from app.store import Hit

    def U(t, doc, page, uid):
        return Unit(type=t, search_text=uid, artefact=Artefact(text=uid),
                    provenance=Provenance(document_id=doc, page=page, unit_id=uid, source_path="x.pdf"))
    fig, tab, other = U("figure", "d", 3, "d:p3:fig1"), U("table", "d", 3, "d:p3:tab1"), U("text", "e", 1, "e:p1:txt1")
    monkeypatch.setattr(R, "_siblings", {("d", 3): [tab]})
    out = R._link_tables([Hit(fig, 0.9), Hit(other, 0.8)], k=5)
    assert [h.unit.id for h in out] == ["d:p3:fig1", "d:p3:tab1", "e:p1:txt1"]
    assert out[1].unit.meta["linked_from"] == "d:p3:fig1"
    assert "linked_from" not in tab.meta  # the cached unit is untouched
    # k still caps the list, and a table already retrieved is not duplicated
    assert len(R._link_tables([Hit(fig, 0.9), Hit(tab, 0.85), Hit(other, 0.8)], k=2)) == 2
