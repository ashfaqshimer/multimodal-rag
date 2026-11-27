from app.ingest import PdfLoader, clean_cell, garbled_ratio


def test_clean_cell():
    assert clean_cell("2 8 4 0 - 0 1 - 2 4 6 - 4 3 2 2") == "2840-01-246-4322"
    assert clean_cell(".PIN, SHOULDER . . . . . . . .") == ".PIN, SHOULDER"
    assert clean_cell(None) == ""


def test_garbled_ratio():
    assert garbled_ratio("Remove the pump inlet fitting") == 0.0
    assert garbled_ratio("~~ ;; ||| ::") == 1.0


def test_routes_synthetic_pdf(synthetic_pdf, tmp_path):
    res = PdfLoader(synthetic_pdf, "synth", tmp_path / "artefacts").load()
    classes = {p.page: p.cls for p in res.pages}
    assert classes[1] in {"native", "mixed"}
    assert classes[2] == "scanned"

    by_type = {}
    for u in res.units:
        by_type.setdefault(u.type, []).append(u)
        assert u.provenance.is_sourced, u.provenance  # every unit names doc > page > id

    # figure: exported to disk, on page 1, with the page caption
    figs = by_type["figure"]
    assert len(figs) == 1 and figs[0].provenance.page == 1
    assert (tmp_path / figs[0].artefact.image_path).exists()
    assert figs[0].meta["page_caption"].startswith("Figure 3")

    # table: structured rows, not a flat string
    tabs = by_type["table"]
    assert len(tabs) == 1
    rows = tabs[0].artefact.table_rows
    assert rows[0] == ["ITEM", "PART NUMBER", "DESCRIPTION"]
    assert ["2", "6828843", "PIN, SHOULDER"] in rows

    # text: native text on page 1 (without table text), OCR'd text on page 2
    texts = by_type["text"]
    p1 = " ".join(u.search_text for u in texts if u.provenance.page == 1)
    assert "relay control" in p1.lower()
    assert "6828843" not in p1
    p2 = [u for u in texts if u.provenance.page == 2]
    assert p2 and p2[0].meta["text_source"] == "ocr"
    assert "pump" in p2[0].search_text.lower()


def test_ocr_gate_flags_garbage(tmp_path):
    import io

    import random

    import pymupdf
    from PIL import Image, ImageDraw

    # scribbles: a page-filling image that is "text-like" ink but not words
    rnd = random.Random(0)
    img = Image.new("RGB", (600, 800), "white")
    d = ImageDraw.Draw(img)
    for _ in range(40):
        x, y = rnd.randint(0, 560), rnd.randint(0, 780)
        d.line([(x, y), (x + rnd.randint(5, 40), y + rnd.randint(-3, 3))], fill="black", width=2)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    doc = pymupdf.open()
    p = doc.new_page(width=612, height=792)
    p.insert_image(p.rect, stream=buf.getvalue())
    path = tmp_path / "noise.pdf"
    doc.save(path)

    res = PdfLoader(path, "noise", tmp_path / "artefacts").load()
    assert res.pages[0].cls == "scanned"
    assert len(res.review_queue) == 1
    assert not [u for u in res.units if u.type == "text"]  # nothing from a failed page is indexed
