import io

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont


def _text_image(lines, size=(1240, 1754)) -> bytes:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    y = 120
    for line in lines:
        d.text((100, y), line, fill="black", font=font)
        y += 60
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _diagram_png() -> bytes:
    img = Image.new("RGB", (600, 400), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([50, 50, 550, 350], outline="black", width=4)
    d.ellipse([200, 120, 400, 280], outline="black", width=4)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def synthetic_pdf(tmp_path_factory):
    """Page 1: native text + a figure + a ruled parts table. Page 2: scanned (image only)."""
    path = tmp_path_factory.mktemp("pdf") / "synthetic.pdf"
    doc = pymupdf.open()

    p = doc.new_page(width=612, height=792)
    p.insert_text((72, 60), "TM 99-0000-SYNTH", fontsize=9)
    p.insert_text((72, 90), "Section 1. Relay control wiring and gearbox maintenance.", fontsize=11)
    body = ("Inspect the relay control harness before removing the gearbox cover. "
            "Torque the cover bolts to 25 inch-pounds in a cross pattern.")
    p.insert_textbox(pymupdf.Rect(72, 100, 540, 160), body, fontsize=10)
    p.insert_image(pymupdf.Rect(72, 170, 372, 370), stream=_diagram_png())
    p.insert_text((72, 385), "Figure 3. Gearbox Cover Assembly", fontsize=10)

    # ruled table: 3 columns x (header + 3 rows)
    x = [72, 150, 300, 540]
    y0, rh = 420, 20
    rows = [["ITEM", "PART NUMBER", "DESCRIPTION"],
            ["1", "23008019", "COVER, GEARBOX"],
            ["2", "6828843", "PIN, SHOULDER"],
            ["3", "AN151132", "STUD, STEPPED"]]
    for i in range(len(rows) + 1):
        p.draw_line((x[0], y0 + i * rh), (x[-1], y0 + i * rh))
    for xi in x:
        p.draw_line((xi, y0), (xi, y0 + len(rows) * rh))
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            p.insert_text((x[ci] + 4, y0 + ri * rh + 14), cell, fontsize=9)

    p2 = doc.new_page(width=612, height=792)
    p2.insert_image(p2.rect, stream=_text_image([
        "SECTION 2. HYDRAULIC PUMP SERVICE",
        "Remove the pump inlet fitting and drain the reservoir.",
        "Replace the preformed packing with a new one.",
        "Tighten the fitting to the torque shown in table 4.",
    ]))
    doc.save(path)
    return path
