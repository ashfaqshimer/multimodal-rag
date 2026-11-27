from eval.metrics import aggregate, is_relevant, target_scores
from scripts.build_gold import clean_context

H = lambda uid, doc, page, typ: {"unit_id": uid, "document_id": doc, "page": page, "type": typ}  # noqa: E731


def test_unit_level_target_is_strict():
    t = {"type": "figure", "unit_ids": ["e/fig01:figure"], "pages": [["e/fig01", 1]]}
    assert is_relevant(H("e/fig01:figure", "e/fig01", 1, "figure"), t)
    assert not is_relevant(H("e/fig01:table1", "e/fig01", 1, "table"), t)  # same page, wrong unit


def test_page_level_target_needs_type_unless_lenient():
    t = {"type": "table", "unit_ids": [], "pages": [["TO_1-1-8", 104]]}
    txt = H("TO_1-1-8:p104:txt1", "TO_1-1-8", 104, "text")
    assert not is_relevant(txt, t)
    assert is_relevant(txt, t, lenient=True)
    assert is_relevant(H("TO_1-1-8:p104:tab1", "TO_1-1-8", 104, "table"), t)


def test_scores_and_aggregate():
    t = {"type": "figure", "unit_ids": ["g"], "pages": []}
    hits = [H("a", "d", 1, "text"), H("b", "d", 1, "text"), H("g", "d", 1, "figure")]
    sc = target_scores(hits, t)
    assert sc["recall@1"] == 0 and sc["recall@3"] == 1 and abs(sc["mrr"] - 1 / 3) < 1e-9
    agg = aggregate([{"target_type": "figure", **sc}, {"target_type": "figure", **target_scores([], t)}])
    assert agg["figure"]["n"] == 2 and agg["figure"]["recall@5"] == 0.5


def test_clean_context_strips_stray_captions():
    c = "The sampling valve is auxiliary. Figure 03 of 10  —  Fuel System Figure 27. Fuel Injector"
    assert clean_context(c) == "The sampling valve is auxiliary."
