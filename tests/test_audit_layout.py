"""Regression tests for the structured_text layout audit findings.

The two PNG fixtures are committed under tests/fixtures/ and can be regenerated
from the functions below, so the images stay reproducible.
"""

import io
import os

import pytest
import readrs
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.abspath(os.path.join(HERE, "..", "models"))
WIDTH, HEIGHT = 1200, 520

# rec_batch batching is ORT-only: OV static buckets force singleton batches.
BACKENDS = tuple(getattr(readrs, "__backends__", ("ort",)))
requires_ort = pytest.mark.skipif(
    "ort" not in BACKENDS, reason="this wheel has no ONNX Runtime backend"
)


def _draw_table():
    im = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=28)
    rows = [
        ("Setting", "Value"),
        ("max_connections", "128"),
        ("timeout", "30"),
        ("enabled", "true"),
        ("retries", "5"),
    ]
    for i, (left, right) in enumerate(rows):
        y = 40 + i * 80
        draw.text((40, y), left, fill="black", font=font)
        draw.text((820, y), right, fill="black", font=font)
    return im


def _draw_prose():
    im = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=20)
    left = [
        "Left prose paragraph line number one is long.",
        "Left prose paragraph line number two is long.",
        "Left prose paragraph line number three is long.",
    ]
    right = [
        "Right prose paragraph line number one is long.",
        "Right prose paragraph line number two is long.",
        "Right prose paragraph line number three is long.",
    ]
    for i, line in enumerate(left):
        draw.text((40, 40 + i * 110), line, fill="black", font=font)
    for i, line in enumerate(right):
        draw.text((680, 40 + i * 110), line, fill="black", font=font)
    return im


FIXTURES = {"table-1200x520.png": _draw_table, "prose-1200x520.png": _draw_prose}


def _fixture(name):
    with open(os.path.join(HERE, "fixtures", name), "rb") as f:
        return f.read()


@pytest.fixture(scope="module")
def engine():
    return readrs.OcrEngine(model_size="tiny", model_dir=MODELS_DIR, threads=2)


@pytest.mark.parametrize("name,drawer", list(FIXTURES.items()))
def test_fixtures_are_reproducible(name, drawer):
    committed = Image.open(io.BytesIO(_fixture(name))).convert("RGB")
    assert committed.size == (WIDTH, HEIGHT)
    assert committed.tobytes() == drawer().tobytes()


def test_wide_table_rows_are_row_aligned(engine):
    result = engine.ocr(_fixture("table-1200x520.png"))
    lines = result["structured_text"].splitlines()
    assert any("Setting" in line and "Value" in line for line in lines)
    assert any("128" in line and line.index("128") > 20 for line in lines)
    # C4: single-character value cells survive in both views.
    assert any("5" in line for line in lines)
    assert any(b["text"] == "5" for b in result["bounds"].values())


def test_two_column_prose_stays_pane_major(engine):
    result = engine.ocr(_fixture("prose-1200x520.png"))
    lines = result["structured_text"].splitlines()
    left_line = next((i for i, line in enumerate(lines) if "Left prose" in line), None)
    right_line = next((i for i, line in enumerate(lines) if "Right prose" in line), None)
    assert left_line is not None and right_line is not None
    assert left_line < right_line


@requires_ort
def test_rec_batch_batched_and_singleton_reads_match():
    data = _fixture("table-1200x520.png")
    single_eng = readrs.OcrEngine(
        model_size="tiny", model_dir=MODELS_DIR, threads=2, rec_batch=1
    )
    batched_eng = readrs.OcrEngine(
        model_size="tiny", model_dir=MODELS_DIR, threads=2, rec_batch=6
    )
    assert single_eng.config["rec_batch"] == 1
    assert batched_eng.config["rec_batch"] == 6
    single = single_eng.ocr(data)
    batched = batched_eng.ocr(data)
    # The table draws 10 cells, so rec_batch=6 runs the batched tensor path
    # with more crops than one batch holds. Text and boxes must match the
    # singleton run exactly. Confidence is not compared: batch grouping
    # changes padded widths and shifts scores (observed up to ~0.04).
    assert len(single["bounds"]) == 10
    assert batched["text"] == single["text"]
    assert len(batched["bounds"]) == len(single["bounds"])
    for got, want in zip(batched["bounds"].values(), single["bounds"].values()):
        assert got["text"] == want["text"]
        assert got["topLeftCoord"] == want["topLeftCoord"]
        assert got["bottomRightCoord"] == want["bottomRightCoord"]
