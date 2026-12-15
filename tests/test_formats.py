"""Input-format, colorspace and prepare-branch coverage for readrs (C30).

The shared suite only exercises PNG and JPEG; this file covers the other
advertised decoder formats, the BGR path on every entry point, and the
``prepare``/EXIF branches that had no behavioral assertion.
"""
import io
import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import readrs
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixtures", "document.png")

# Cargo feature per advertised format. A decoder feature is compiled into the
# extension even when PIL on the test machine cannot encode that format.
CARGO_FEATURE = {
    "PNG": "png",
    "JPEG": "jpeg",
    "TIFF": "tiff",
    "WEBP": "webp",
    "GIF": "gif",
    "BMP": "bmp",
}


def _small():
    with open(FIXTURE, "rb") as f:
        return f.read()


def _engine():
    # Resolution comes from READRS_MODEL_DIR / OV_IR_DIR as in the shared suite;
    # no engine is constructed at import time.
    return readrs.OcrEngine(model_size="tiny", threads=2)


def _norm(text):
    return "".join(ch for ch in text.upper() if ch.isalnum())


def _signature(result):
    return [
        (b["topLeftCoord"], b["bottomRightCoord"], b["text"])
        for b in result["bounds"].values()
    ]


def _decoder_features():
    cargo = os.path.join(HERE, "..", "Cargo.toml")
    with open(cargo, encoding="utf-8") as f:
        text = f.read()
    match = re.search(r"^image\s*=.*?features\s*=\s*\[([^\]]+)\]", text, re.MULTILINE)
    assert match, "image dependency features not found in Cargo.toml"
    return set(re.findall(r'"([^"]+)"', match.group(1)))


@pytest.mark.parametrize("fmt", sorted(CARGO_FEATURE))
def test_advertised_format_matrix(fmt):
    """Every documented format decodes to the known fixture text."""
    # The decoder feature is compiled in independently of PIL's encoders.
    assert CARGO_FEATURE[fmt] in _decoder_features(), fmt
    image = Image.open(FIXTURE).convert("RGB")
    buf = io.BytesIO()
    try:
        if fmt == "JPEG":
            image.save(buf, format=fmt, quality=95)
        elif fmt == "WEBP":
            image.save(buf, format=fmt, lossless=True)
        else:
            image.save(buf, format=fmt)
    except (KeyError, ValueError, OSError) as exc:
        pytest.skip(f"PIL cannot encode {fmt}: {exc}")
    data = buf.getvalue()
    # Prove the bytes are really in the requested format before handing them
    # to the decoder; a PIL fallback to PNG would make this test vacuous.
    assert Image.open(io.BytesIO(data)).format == fmt
    result = _engine().ocr(data)
    assert "INFRAESTRUTURA" in _norm(result["text"]), fmt


def test_bgr_across_all_entry_points():
    """colorspace='bgr' must work on ocr, det, rec, prepare and ocr_batch."""
    engine = _engine()
    rgb = np.asarray(Image.open(FIXTURE).convert("RGB"))
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])

    assert _signature(engine.ocr(bgr, colorspace="bgr")) == _signature(
        engine.ocr(rgb)
    )
    assert engine.det(bgr, colorspace="bgr") == engine.det(rgb)

    # Line crops for rec, swapped into BGR as arrays.
    data = _small()
    src = Image.open(io.BytesIO(data)).convert("RGB")
    crops_rgb, crops_bgr = [], []
    for box in list(engine.ocr(data)["bounds"].values())[:2]:
        x1, y1 = box["topLeftCoord"]
        x2, y2 = box["bottomRightCoord"]
        crop = src.crop((max(0, x1), max(0, y1), max(x1 + 1, x2), max(y1 + 1, y2)))
        crops_rgb.append(np.asarray(crop))
        crops_bgr.append(np.ascontiguousarray(np.asarray(crop)[:, :, ::-1]))
    assert engine.rec(crops_bgr, colorspace="bgr") == engine.rec(crops_rgb)

    prepared_bgr = engine.prepare(bgr, colorspace="bgr", return_array=True)
    prepared_rgb = engine.prepare(rgb, return_array=True)
    assert isinstance(prepared_bgr, np.ndarray)
    assert np.array_equal(prepared_bgr, prepared_rgb)

    assert engine.ocr_batch([bgr, bgr], colorspace="bgr", batch_size=2) == (
        engine.ocr_batch([rgb, rgb], batch_size=2)
    )


def test_prepare_no_flag_and_array_branches():
    """No-flag bytes pass through; array input is always an array."""
    engine = _engine()
    data = _small()

    # Encoded bytes with no orientation tag and no options: byte pass-through.
    assert engine.prepare(data) == data
    assert readrs.prepare(data) == data
    # The pass-through returns the caller's bytes object, not a copy.
    assert engine.prepare(data) is data
    assert readrs.prepare(data) is data

    # No flag but return_array=True: the decoded, layout-converted array.
    out = engine.prepare(data, return_array=True)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3
    assert np.array_equal(out, np.asarray(Image.open(io.BytesIO(data)).convert("RGB")))

    # Array input is returned as an array regardless of return_array.
    rgb = np.asarray(Image.open(FIXTURE).convert("RGB"))
    assert isinstance(engine.prepare(rgb), np.ndarray)
    assert isinstance(engine.prepare(rgb, return_array=False), np.ndarray)
    assert np.array_equal(engine.prepare(rgb), rgb)


def test_module_prepare_needs_no_models(tmp_path):
    """Module-level prepare is preprocessing-only: it must never resolve or
    download weights. With a missing model dir and a cache root that is a
    regular file (any download attempt would fail), it still works, driven
    by a fresh subprocess whose OCR_THREADS=1 sizes its shared pool."""
    cache_file = tmp_path / "cache-root-is-a-file"
    cache_file.write_text("not a directory")
    code = textwrap.dedent(f"""
        import numpy as np
        import readrs
        from PIL import Image

        data = open({FIXTURE!r}, "rb").read()
        out = readrs.prepare(data, binarize=True)
        assert out[1:4] == b"PNG", out[:8]
        arr = np.asarray(Image.open({FIXTURE!r}).convert("RGB"))
        prepared = readrs.prepare(arr, denoise=True, return_array=True)
        assert prepared.ndim == 3 and prepared.shape[2] == 3
        assert readrs.prepare(data) is data
        print("module prepare OK")
    """)
    env = {
        **os.environ,
        "READRS_MODEL_DIR": str(tmp_path / "missing-models"),
        "READRS_CACHE_DIR": str(cache_file),
        "OCR_THREADS": "1",
    }
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=os.path.dirname(HERE),
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "module prepare OK" in out.stdout


def test_rec_applies_exif_orientation_on_tagged_bytes():
    """rec() honors the EXIF tag on encoded crops, like ocr/det/batch/base64."""
    # Render one readable word instead of cropping the busy document corner:
    # the corner reads as a single low-confidence glyph whose exact character
    # flips with any numeric drift (JPEG artifacts, bf16, bucket padding),
    # which says nothing about orientation. A clean word reads identically
    # through the PNG and JPEG+EXIF paths on either backend.
    from PIL import ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 36)
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", 36)
        except OSError:
            font = ImageFont.load_default()
    canvas = Image.new("RGB", (320, 80), "white")
    ImageDraw.Draw(canvas).text((10, 20), "Hello", fill="black", font=font)
    upright = canvas.crop((0, 8, 220, 68))
    stored = upright.rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    stored.save(buf, format="JPEG", quality=95, exif=exif)
    tagged = buf.getvalue()

    plain = io.BytesIO()
    upright.save(plain, format="PNG")
    engine = _engine()
    expected = _norm(engine.rec([plain.getvalue()])[0]["text"])
    oriented = _norm(engine.rec([tagged])[0]["text"])
    raw = _norm(engine.rec([tagged], auto_orient=False)[0]["text"])
    assert expected and oriented == expected, (expected, oriented)
    assert oriented != raw, "EXIF orientation was ignored by rec()"


def test_binarize_and_denoise_change_prepared_output():
    """Preprocessing flags must change the pixels, not just be accepted."""
    engine = _engine()
    data = _small()
    base = engine.prepare(data, binarize=True, return_array=True)
    denoised = engine.prepare(data, binarize=True, denoise=True, return_array=True)
    assert base.shape == denoised.shape
    assert not np.array_equal(base, denoised), "denoise=True had no effect"
    # The prepared image still OCRs.
    assert "INFRAESTRUTURA" in _norm(engine.ocr(data, denoise=True)["text"])
