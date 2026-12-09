"""Input-safety regression tests (audit findings C2, C20, C25).

The crafted-image tests use the module-level ``prepare`` path, which decodes
input without constructing an OCR engine, so they isolate input handling.
"""
import io
import os
import struct
import zlib

import numpy as np
import pytest
import readrs
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixtures", "document.png")
MODELS_DIR = os.path.abspath(os.path.join(HERE, "..", "models"))
BACKENDS = tuple(getattr(readrs, "__backends__", ("ort",)))
requires_models = pytest.mark.skipif(
    not os.path.isfile(os.path.join(MODELS_DIR, "tiny", "det.onnx")),
    reason="local tiny model weights are not available",
)


def _fixture_bytes():
    with open(FIXTURE, "rb") as f:
        return f.read()


def _png(image, **kw):
    buf = io.BytesIO()
    image.save(buf, format="PNG", **kw)
    return buf.getvalue()


def _crafted_gray_png(w, h):
    """A valid 8-bit grayscale PNG whose RGB8 buffer exceeds 512 MiB."""
    return _png(Image.new("L", (w, h), 255))


def test_crafted_grayscale_png_over_rgb_cap_is_rejected():
    # C2: 14,000 x 14,000 grayscale decodes to ~187 MiB (under the decoder's
    # 512 MiB cap) but needs ~561 MiB as RGB8. The cap must fire before the
    # final buffer is allocated. This fails on 12127f0.
    data = _crafted_gray_png(14_000, 14_000)
    assert len(data) < 1_000_000  # crafted header, not a 1.2 GB payload
    with pytest.raises(RuntimeError) as exc:
        readrs.prepare(data, return_array=True)
    msg = str(exc.value)
    assert "RGB8" in msg, msg
    assert "cap 512 MiB" in msg, msg


def test_oversized_header_still_rejected():
    # The existing 20,000 px side limit must keep working after the new check.
    data = bytearray(_fixture_bytes())
    struct.pack_into(">II", data, 16, 100_000, 100_000)
    data[29:33] = struct.pack(">I", zlib.crc32(bytes(data[12:29])))
    with pytest.raises(RuntimeError, match="size exceeds limit"):
        readrs.prepare(bytes(data), return_array=True)  # forces the decode path


def test_array_path_matches_bytes_path():
    # C25: moving RawInput::Pixels instead of cloning it must not change the
    # pixels, layout or colorspace on the array path.
    arr = np.asarray(Image.open(FIXTURE).convert("RGB"))
    data = _fixture_bytes()
    out = np.asarray(readrs.prepare(data, return_array=True))
    assert out.shape == arr.shape
    assert np.array_equal(out, arr)
    out_arr = np.asarray(readrs.prepare(arr, return_array=True))
    assert np.array_equal(out_arr, arr)
    # With a preprocessing option, array input is encoded back to PNG bytes.
    png = readrs.prepare(arr, resize=True)
    assert isinstance(png, bytes)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(png)).convert("RGB")), arr)


@requires_models
def test_deskew_bounds_stay_in_original_image():
    # C20: a deskewed canvas is larger than the source, so mapped boxes near
    # the edge must be clamped to the dimensions the caller supplied.
    im = Image.new("L", (420, 320), 255)
    draw = ImageDraw.Draw(im)
    for y in (16, 64, 112, 160, 208, 256, 300):
        draw.rectangle((8, y, 412, y + 8), fill=0)
    im = im.rotate(6.0, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    w, h = im.size
    data = _png(im)
    eng = readrs.OcrEngine(model_size="tiny", threads=2, model_dir=MODELS_DIR)
    result = eng.ocr(data, deskew=True)
    for b in result["bounds"].values():
        tl, br = b["topLeftCoord"], b["bottomRightCoord"]
        assert 0 <= tl[0] <= w and 0 <= tl[1] <= h, (tl, w, h)
        assert 0 <= br[0] <= w and 0 <= br[1] <= h, (br, w, h)
