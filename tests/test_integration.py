"""Integration tests for readrs.

Self-contained — uses the bundled fixture image under tests/fixtures/.

    pip install pytest pillow && pytest tests -q
or directly:
    python tests/test_integration.py
"""
import base64
import functools
import http.server
import io
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
import zlib

import pytest
import readrs
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixtures", "document.png")  # two-pane UI screenshot
MODELS_DIR = os.path.abspath(os.path.join(HERE, "..", "models"))
# Release tag the runtime downloads weights from. models/models.json is the
# single source of truth shared with the Models workflow and the verifier.
with open(os.path.join(HERE, "..", "models", "models.json"), encoding="utf-8") as _f:
    MODELS_TAG = json.load(_f)["tag"]

# Wheels ship exactly one backend: "ort" (default) or "ov" (readrs-openvino).
# Older builds predate the module attribute and always include ORT.
BACKENDS = tuple(getattr(readrs, "__backends__", ("ort",)))
requires_ort = pytest.mark.skipif(
    "ort" not in BACKENDS, reason="this wheel has no ONNX Runtime backend"
)


def _small():
    with open(FIXTURE, "rb") as f:
        return f.read()


def _fixture(name):
    with open(os.path.join(HERE, "fixtures", name), "rb") as f:
        return f.read()


@requires_ort
def test_bundled_runtime():
    # Verify the linked native runtime, not just the Rust crate/package version.
    # `ort` 2.0.0-rc.15 ships ONNX Runtime 1.31.0.
    assert "1.31.0" in readrs.__runtime_build__


def _big():
    """An image larger than the 2100x3000 OCR canvas, so resize=True triggers."""
    im = Image.open(FIXTURE).convert("RGB").resize((2400, 3200))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_result_shape():
    r = readrs.OcrEngine().ocr(_small())
    assert set(r.keys()) == {"text", "structured_text", "bounds"}
    assert len(r["bounds"]) > 50
    b = next(iter(r["bounds"].values()))
    assert set(b.keys()) == {"topLeftCoord", "bottomRightCoord", "text", "confidence"}


def test_empty_results_have_documented_shape():
    """Empty inputs return the documented shapes: [] for batches, and a
    three-key dict with empty values for a no-text image (C30 row 13)."""
    eng = readrs.OcrEngine()
    assert eng.ocr_batch([]) == []
    assert eng.rec([]) == []
    assert readrs.ocr_batch([]) == []
    blank = io.BytesIO()
    Image.new("RGB", (400, 240), "white").save(blank, format="PNG")
    result = eng.ocr(blank.getvalue())
    assert set(result) == {"text", "structured_text", "bounds"}
    assert result["text"] == ""
    assert result["structured_text"] == ""
    assert result["bounds"] == {}


def test_known_text_detected():
    r = readrs.OcrEngine().ocr(_small())
    norm = "".join(ch for ch in r["text"].upper() if ch.isalnum())
    assert "INFRAESTRUTURA" in norm
    assert "IPCMAPSMUNICIPIO" in norm


def test_module_ocr_and_base64_match_engine():
    # module-level functions share one default engine; both must return exactly
    # what an explicit engine returns for the same input (T4)
    data = _small()
    expected = readrs.OcrEngine().ocr(data)
    assert readrs.ocr(data) == expected
    assert readrs.ocr_base64(base64.b64encode(data).decode()) == expected
    eng = readrs.OcrEngine()
    assert eng.ocr_base64(base64.b64encode(data).decode()) == expected


def test_ocr_base64_rejects_invalid_base64():
    # bad base64 is a ValueError that names the argument, not a crash or a
    # "could not determine image format" from the decoder (T4)
    for bad in ("not base64!!", "a", "===="):
        with pytest.raises(ValueError, match="invalid base64"):
            readrs.ocr_base64(bad)
        with pytest.raises(ValueError, match="invalid base64"):
            readrs.OcrEngine().ocr_base64(bad)


def test_rec_pool_is_deterministic():
    """Output must be identical regardless of the rec session-pool size."""
    data = _big()

    def run(pool):
        os.environ["REC_POOL"] = str(pool)
        r = readrs.OcrEngine().ocr(data)
        return [(b["topLeftCoord"], b["bottomRightCoord"], b["text"]) for b in r["bounds"].values()]

    try:
        a, b = run(1), run(4)
    finally:
        os.environ.pop("REC_POOL", None)
    assert a == b, "rec pool changed the result (must be deterministic)"


def test_bounds_in_original_coords_after_resize():
    """With resize=True the engine works on a smaller image, but bounds must be
    mapped back to the ORIGINAL image coordinate space (not the resized one)."""
    data = _big()
    eng = readrs.OcrEngine()

    def max_xy(**kw):
        r = eng.ocr(data, **kw)
        xs = [c for b in r["bounds"].values() for c in (b["topLeftCoord"][0], b["bottomRightCoord"][0])]
        ys = [c for b in r["bounds"].values() for c in (b["topLeftCoord"][1], b["bottomRightCoord"][1])]
        return max(xs), max(ys)

    base_x, base_y = max_xy()                 # no resize -> original coords
    res_x, res_y = max_xy(resize=True)        # resize -> must still be original coords
    # if bounds were left in the resized (<=2100x3000) space they'd be much smaller
    assert res_x > 0.8 * base_x, f"x looks resized: {res_x} vs {base_x}"
    assert res_y > 0.8 * base_y, f"y looks resized: {res_y} vs {base_y}"


def test_preprocessing_options_run():
    data = _small()
    eng = readrs.OcrEngine()
    for kw in (
        {"resize": True},
        {"denoise": True},
        {"deskew": True},
        {"binarize": True},
        {"resize": True, "denoise": True, "deskew": True, "binarize": True},
    ):
        r = eng.ocr(data, **kw)
        assert len(r["bounds"]) > 30, f"{kw} produced too few boxes"


def test_denoise_changes_prepared_pixels():
    """denoise=True must change the pixels, not merely be accepted (C30 row 8)."""
    np = pytest.importorskip("numpy")
    data = _small()
    eng = readrs.OcrEngine()
    base = eng.prepare(data, return_array=True)
    denoised = eng.prepare(data, denoise=True, return_array=True)
    assert base.shape == denoised.shape
    assert not np.array_equal(base, denoised), "denoise=True had no effect"
    result = eng.ocr(data, denoise=True)
    assert result["text"] and len(result["bounds"]) > 30


def test_prepare_returns_image_bytes():
    data = _small()
    eng = readrs.OcrEngine()

    # all options off -> original bytes returned unchanged
    assert eng.prepare(data) == data
    assert readrs.prepare(data) == data

    # resize -> a decodable (color) PNG
    p = eng.prepare(data, resize=True)
    assert isinstance(p, bytes)
    Image.open(io.BytesIO(p)).verify()

    # binarize -> grayscale PNG with only black/white pixels
    pb = eng.prepare(data, binarize=True)
    im = Image.open(io.BytesIO(pb))
    assert im.mode == "L"
    assert set(im.convert("L").tobytes()) <= {0, 255}

    # deskew expands the canvas of a rotated input
    rot = Image.open(FIXTURE).convert("RGB").rotate(8, expand=True, fillcolor=(255, 255, 255))
    buf = io.BytesIO(); rot.save(buf, format="PNG")
    pd = Image.open(io.BytesIO(eng.prepare(buf.getvalue(), deskew=True)))
    assert pd.size[0] >= rot.size[0] and pd.size[1] >= rot.size[1]

    # a prepared image still OCRs
    r = eng.ocr(pb)
    norm = "".join(c for c in r["text"].upper() if c.isalnum())
    assert "INFRAESTRUTURA" in norm


def _bar_slope_deg(img):
    """Least-squares tilt of the dark horizontal bars in the image."""
    g = img.convert("L")
    w, h = g.size
    px = g.load()
    xs, ys = [], []
    for x in range(w):
        rows = [y for y in range(h) if px[x, y] < 128]
        if len(rows) >= 3:
            xs.append(x)
            ys.append(sum(rows) / len(rows))
    if len(xs) < 10:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    var = sum((x - mx) ** 2 for x in xs)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return math.degrees(math.atan2(cov, var))


@pytest.mark.parametrize("angle", (8, -6, 0))
def test_deskew_straightens_and_uses_the_right_sign(angle):
    """Deskew must leave the bars level for either tilt direction; the old
    canvas-size check passed even when the rotation sign was wrong."""
    im = Image.new("L", (900, 300), 255)
    draw = ImageDraw.Draw(im)
    for k in range(6):
        draw.rectangle([80, 90 + k * 30, 820, 94 + k * 30], fill=0)
    im = im.convert("RGB")
    rot = im.rotate(angle, expand=True, fillcolor=(255, 255, 255))
    buf = io.BytesIO()
    rot.save(buf, format="PNG")

    raw = _bar_slope_deg(rot)
    # PIL rotates counter-clockwise for positive angles; the measured dark-row
    # slope in image coordinates runs the other way
    assert raw is not None and abs(raw + angle) < 2, f"tilt not set up: {raw}"
    prepared = Image.open(io.BytesIO(readrs.prepare(buf.getvalue(), deskew=True)))
    residual = _bar_slope_deg(prepared)
    assert residual is not None and abs(residual) < 0.5, (
        f"deskew left {residual:.2f} deg of {raw:.2f} deg tilt"
    )


def test_auto_orient_applies_exif_and_can_be_disabled():
    """EXIF orientation is applied by default; auto_orient=False reads stored pixels."""
    upright = Image.open(FIXTURE).convert("RGB")
    stored = upright.rotate(90, expand=True)  # needs a 90-degree clockwise turn to display
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    stored.save(buf, format="JPEG", quality=95, exif=exif)
    data = buf.getvalue()

    eng = readrs.OcrEngine()

    def norm(result):
        return "".join(ch for ch in result["text"].upper() if ch.isalnum())

    auto = eng.ocr(data)
    raw = eng.ocr(data, auto_orient=False)
    assert "INFRAESTRUTURA" in norm(auto)
    assert "INFRAESTRUTURA" not in norm(raw)

    # prepare follows the same switch and keeps the byte pass-through when off
    assert Image.open(io.BytesIO(eng.prepare(data))).size == upright.size
    assert Image.open(io.BytesIO(eng.prepare(data, auto_orient=False))).size == stored.size
    assert eng.prepare(data, auto_orient=False) == data
    assert eng.prepare(data, auto_orient=False) is data

    # batch, base64 and det share the option
    assert "INFRAESTRUTURA" in norm(eng.ocr_batch([data])[0])
    assert "INFRAESTRUTURA" in norm(eng.ocr_base64(base64.b64encode(data).decode()))
    boxes = eng.det(data)
    assert max(b["bottomRightCoord"][1] for b in boxes) <= upright.size[1] + 1


@pytest.mark.slow
def test_latency_smoke():
    # Gross smoke limit only; compare benchmark JSONL on the same hardware for
    # meaningful performance regression measurements. Shared CI runners are
    # noisy, so this is a nightly/manual check, not a release gate (D14).
    data = _big()
    eng = readrs.OcrEngine()
    eng.ocr(data)  # warm up
    times = []
    for _ in range(3):
        t = time.time()
        eng.ocr(data)
        times.append(time.time() - t)
    median = sorted(times)[len(times) // 2]
    assert median < 6.0, f"OCR too slow: {median:.2f}s"



def test_batch_matches_single_and_preserves_order():
    blank = io.BytesIO()
    Image.new("RGB", (300, 180), "white").save(blank, format="PNG")
    crop = Image.open(FIXTURE).crop((0, 0, 320, 240))
    cropped = io.BytesIO()
    crop.save(cropped, format="PNG")
    inputs = [_small(), blank.getvalue(), cropped.getvalue(), _small(), blank.getvalue()]
    for size in ("tiny", "small"):
        eng = readrs.OcrEngine(model_size=size, threads=2)
        expected = [eng.ocr(x) for x in inputs]
        _assert_outputs_match(eng.ocr_batch(inputs, batch_size=3), expected)
        _assert_outputs_match(eng.ocr_batch(inputs[:2], batch_size=1), expected[:2])
        assert eng.ocr_batch([]) == []
        # Exercise reused input buffers across shapes and then a single call.
        assert eng.ocr(inputs[0]) == expected[0]
    assert readrs.ocr_batch([]) == []


def test_batch_preprocessing_maps_each_image_separately():
    eng = readrs.OcrEngine(threads=2)
    data = [_small(), _big()]
    expected = [eng.ocr(b, resize=True) for b in data]
    _assert_outputs_match(eng.ocr_batch(data, resize=True), expected)


def test_invalid_options_and_batch_errors():
    for kw in ({"threads": 0}, {"rec_batch": 0}, {"det_max_side": 16},
               {"det_min_side": -1}, {"rec_min_width": 32}):
        with pytest.raises(ValueError):
            readrs.OcrEngine(**kw)
    eng = readrs.OcrEngine(threads=2)
    with pytest.raises(ValueError):
        eng.ocr_batch([], batch_size=0)
    with pytest.raises(ValueError):
        readrs.ocr_batch([], batch_size=0)
    with pytest.raises(RuntimeError, match="image 1"):
        eng.ocr_batch([_small(), b"invalid"], batch_size=1)
    assert eng.ocr(_small())["bounds"]  # an error must not poison the engine


def test_oversized_image_rejected_before_decode():
    # F8: a crafted header must not make the decoder allocate a huge buffer.
    data = bytearray(_small())
    struct.pack_into(">II", data, 16, 100_000, 100_000)  # PNG IHDR width/height
    data[29:33] = struct.pack(">I", zlib.crc32(bytes(data[12:29])))
    with pytest.raises(RuntimeError, match="size exceeds limit"):
        readrs.ocr(bytes(data))


@requires_ort
def test_resolved_cpu_budget_and_batch_cap():
    from unittest.mock import patch
    with patch.dict(os.environ, {"REC_POOL": "100", "OCR_DET_THREADS": "100", "RAYON_NUM_THREADS": "100"}):
        eng = readrs.OcrEngine(threads=2, rec_batch=3)
        cfg = eng.config
        assert cfg["threads"] == 2
        assert cfg["det_threads"] <= 2
        assert cfg["rec_workers"] * cfg["rec_threads"] <= 2
        assert cfg["rayon_threads"] <= 2
        assert cfg["rec_batch"] == 3
    with patch.dict(os.environ, {"OCR_THREADS": "1"}):
        assert readrs.OcrEngine().config["threads"] == 1


def test_affinity_is_respected():
    """The resolved CPU budgets follow the process affinity mask.

    ``os.sched_setaffinity`` does not exist on Windows, so the old test
    returned without checking anything there. Use the Win32 API in a
    subprocess so the mask is applied before readrs is imported.
    """
    import subprocess

    budgets = """
import readrs
c = readrs.OcrEngine().config
assert c['threads'] == c['det_threads'] == c['rec_workers'] == c['rayon_threads'] == 1, c
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR_", "REC_", "RAYON_"))}
    if os.name == "nt":
        code = """
import ctypes
k32 = ctypes.windll.kernel32
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
handle = k32.GetCurrentProcess()
allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
assert k32.GetProcessAffinityMask(handle, ctypes.byref(allowed), ctypes.byref(system))
# Restrict to the lowest allowed CPU (mask 1 when CPU 0 is available).
assert k32.SetProcessAffinityMask(handle, allowed.value & -allowed.value)
applied, system = ctypes.c_size_t(), ctypes.c_size_t()
assert k32.GetProcessAffinityMask(handle, ctypes.byref(applied), ctypes.byref(system))
assert applied.value.bit_count() == 1, hex(applied.value)
""" + budgets
    elif hasattr(os, "sched_setaffinity"):
        code = """
import os
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
""" + budgets
    else:
        pytest.skip("no affinity API on this platform")
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True,
        timeout=60, check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_concurrent_calls_are_safe():
    from concurrent.futures import ThreadPoolExecutor
    eng = readrs.OcrEngine(threads=2)
    image = _small()
    expected = eng.ocr(image)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(eng.ocr, image), pool.submit(eng.ocr_batch, [image, image]),
                   pool.submit(lambda: eng.config)]
        assert futures[0].result(timeout=60) == expected
        assert futures[1].result(timeout=60) == [expected, expected]
        assert futures[2].result(timeout=60)["threads"] == 2


def test_short_labels_with_model_specific_padding():
    from collections import Counter
    data = _fixture("labels.png")
    labels = "A B C X Y Z 1 2 3 4 5 6 7 8 9 0 RF RE OK ID Yes No SIM NAO CEP ZIP ABC 123 USD EUR R$ 42"
    for size, width in (("tiny", 64), ("small", 96)):
        eng = readrs.OcrEngine(model_size=size, threads=2)
        assert eng.config["rec_min_width"] == width
        assert Counter(eng.ocr(data)["text"].split()) == Counter(labels.split())


def test_ocr_batch_text_score_keeps_pages_aligned():
    """Regression: when `text_score` filters reads, every page of `ocr_batch`
    must still receive only its own boxes. The document pages have filtered
    crops, so a filtered recognition stream would push the label page's boxes
    onto them (and strip them from the label page). A three-page batch also
    catches a page stealing from a non-adjacent page."""
    doc = _small()
    labels = _fixture("labels.png")
    eng = readrs.OcrEngine(model_size="tiny", threads=2, text_score=0.5)

    texts = lambda r: [b["text"] for b in r["bounds"].values()]
    doc_single, label_single = texts(eng.ocr(doc)), texts(eng.ocr(labels))
    assert doc_single and label_single
    label_only = set(label_single) - set(doc_single)
    assert label_only, "fixtures no longer have page-distinct tokens"

    pages = eng.ocr_batch([doc, labels, doc])
    assert len(pages) == 3
    batch_doc, batch_labels, batch_doc2 = (texts(p) for p in pages)
    assert not (label_only & set(batch_doc)), "document page stole label-page boxes"
    assert not (label_only & set(batch_doc2)), "second document page stole label-page boxes"
    assert len(batch_labels) == len(label_single), "label page lost boxes to the document page"
    assert batch_doc == batch_doc2, "identical pages must stay identical in one batch"


@requires_ort
def test_sparse_wide_jobs_match_batch_text_and_boxes():
    data = _fixture("long-line.png")
    signature = lambda r: [(b["topLeftCoord"], b["bottomRightCoord"], b["text"]) for b in r["bounds"].values()]
    for size in ("tiny", "small"):
        eng = readrs.OcrEngine(model_size=size, threads=4)
        expected = signature(eng.ocr(data))
        assert expected
        assert list(map(signature, eng.ocr_batch([data] * 3))) == [expected] * 3
        cfg = eng.config
        assert cfg["wide_rec_workers"] * cfg["wide_rec_threads"] <= cfg["threads"]


@requires_ort
def test_wide_pool_is_lazy_until_first_long_line(monkeypatch):
    monkeypatch.delenv("REC_POOL", raising=False)
    eng = readrs.OcrEngine(model_size="tiny", threads=4)
    # No wide sessions exist at init; ordinary work never builds them.
    assert eng.config["wide_rec_workers"] == 0
    eng.ocr(_fixture("labels.png"))
    assert eng.config["wide_rec_workers"] == 0
    out = eng.ocr(_fixture("long-line.png"))
    assert out["bounds"]
    assert eng.config["wide_rec_workers"] >= 1


def _signature(r):
    return [(b["topLeftCoord"], b["bottomRightCoord"], b["text"]) for b in r["bounds"].values()]


def _assert_outputs_match(actual, expected, conf_tol=1e-3):
    """Batch output vs single calls: text, structured text, and boxes must
    match exactly; confidence may differ by floating-point batching noise."""
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got["text"] == want["text"]
        assert got["structured_text"] == want["structured_text"]
        assert len(got["bounds"]) == len(want["bounds"])
        for g, w in zip(got["bounds"].values(), want["bounds"].values()):
            assert g["text"] == w["text"]
            assert g["topLeftCoord"] == w["topLeftCoord"]
            assert g["bottomRightCoord"] == w["bottomRightCoord"]
            assert g["confidence"] == pytest.approx(w["confidence"], abs=conf_tol)


def test_det_defaults_match_explicit():
    data = _small()
    for size, box in (("tiny", 0.40), ("small", 0.45)):
        default = _signature(readrs.OcrEngine(model_size=size, threads=2).ocr(data))
        explicit = _signature(
            readrs.OcrEngine(
                model_size=size, threads=2,
                det_thresh=0.2, det_box_thresh=box, det_unclip_ratio=1.4,
                det_max_candidates=3000, text_score=0.0,
            ).ocr(data)
        )
        assert default == explicit
        assert len(default) > 50


def test_det_knobs_shift_output():
    data = _small()
    eng_default = readrs.OcrEngine(model_size="tiny", threads=2)
    eng_custom = readrs.OcrEngine(
        model_size="tiny", threads=2,
        det_thresh=0.3, det_box_thresh=0.5, det_unclip_ratio=1.6,
        det_max_candidates=1000, text_score=0.5,
    )
    assert _signature(eng_default.ocr(data)) != _signature(eng_custom.ocr(data))


def test_det_config_round_trips():
    eng = readrs.OcrEngine(
        model_size="tiny", threads=2,
        det_thresh=0.3, det_box_thresh=0.5, det_unclip_ratio=1.6,
        det_max_candidates=1000, text_score=0.5,
    )
    cfg = eng.config
    assert cfg["det_thresh"] == pytest.approx(0.3)
    assert cfg["det_box_thresh"] == pytest.approx(0.5)
    assert cfg["det_unclip_ratio"] == pytest.approx(1.6)
    assert cfg["det_max_candidates"] == 1000
    assert cfg["text_score"] == pytest.approx(0.5)
    defaults = readrs.OcrEngine(model_size="tiny", threads=2).config
    assert defaults["det_thresh"] == pytest.approx(0.2)
    assert defaults["det_box_thresh"] == pytest.approx(0.40)
    assert defaults["det_unclip_ratio"] == pytest.approx(1.4)
    assert defaults["det_max_candidates"] == 3000
    assert defaults["text_score"] == pytest.approx(0.0)


def test_det_invalid_values():
    for kw in ({"det_thresh": -0.1}, {"det_thresh": 1.5},
               {"det_box_thresh": -0.1}, {"det_box_thresh": 1.5},
               {"det_unclip_ratio": -1.0}, {"det_unclip_ratio": 5.5},
               {"det_max_candidates": 0}, {"det_max_candidates": 10001},
               {"text_score": -0.1}, {"text_score": 1.5}):
        with pytest.raises(ValueError):
            readrs.OcrEngine(**kw)


def test_det_batch_respects_knobs():
    # batch and single share inference but may differ by trace floating-point
    # confidence (see README), so under score-cliff knobs only assert the knobs
    # take effect in each path instead of exact cross-path equality.
    data = _small()
    knobs = {
        "det_thresh": 0.3,
        "det_box_thresh": 0.5,
        "det_unclip_ratio": 1.6,
        "det_max_candidates": 1000,
        "text_score": 0.5,
    }
    eng = readrs.OcrEngine(model_size="tiny", threads=2, **knobs)
    default = readrs.OcrEngine(model_size="tiny", threads=2)
    assert _signature(eng.ocr(data)) != _signature(default.ocr(data))
    assert _signature(eng.ocr_batch([data, data])[0]) != _signature(
        default.ocr_batch([data, data])[0]
    )


def test_det_max_candidates_limits_boxes():
    data = _small()
    full = readrs.OcrEngine(model_size="tiny", threads=2).ocr(data)
    tiny = readrs.OcrEngine(
        model_size="tiny", threads=2, det_max_candidates=10,
    ).ocr(data)
    assert len(tiny["bounds"]) <= 10
    assert len(tiny["bounds"]) < len(full["bounds"])


def test_text_score_filters_low_conf():
    data = _small()
    full = readrs.OcrEngine(model_size="tiny", threads=2).ocr(data)
    filtered = readrs.OcrEngine(
        model_size="tiny", threads=2, text_score=0.5,
    ).ocr(data)
    assert len(filtered["bounds"]) <= len(full["bounds"])
    assert _signature(filtered) != _signature(full)
    for b in filtered["bounds"].values():
        assert b["confidence"] >= 0.5 - 1e-6
        assert b["text"].strip() != ""


def test_det_use_dilation_config_and_batch():
    data = _small()
    default = readrs.OcrEngine(model_size="tiny", threads=2)
    assert default.config["det_use_dilation"] == 0
    explicit = readrs.OcrEngine(model_size="tiny", threads=2, det_use_dilation=False)
    assert _signature(explicit.ocr(data)) == _signature(default.ocr(data))
    eng = readrs.OcrEngine(model_size="tiny", threads=2, det_use_dilation=True)
    assert eng.config["det_use_dilation"] == 1
    expected = eng.ocr(data)
    assert expected["bounds"]
    _assert_outputs_match(eng.ocr_batch([data, data]), [expected, expected])


@pytest.mark.parametrize(
    "env,value,key,expected",
    (
        ("OCR_DET_THRESH", "0.35", "det_thresh", 0.35),
        ("OCR_DET_BOX_THRESH", "0.60", "det_box_thresh", 0.60),
        ("OCR_DET_UNCLIP_RATIO", "2.5", "det_unclip_ratio", 2.5),
        ("OCR_DET_MAX_CANDIDATES", "7", "det_max_candidates", 7),
        ("OCR_TEXT_SCORE", "0.25", "text_score", 0.25),
        ("OCR_DET_USE_DILATION", "1", "det_use_dilation", 1),
        ("OCR_REC_MIN_WIDTH", "320", "rec_min_width", 320),
        ("OCR_DET_MIN_SIDE", "1024", "det_min_side", 1024),
    ),
)
def test_knob_env_overrides_default(monkeypatch, env, value, key, expected):
    monkeypatch.setenv(env, value)
    cfg = readrs.OcrEngine(model_size="tiny", threads=2).config
    assert cfg[key] == pytest.approx(expected)


def test_explicit_knobs_beat_env(monkeypatch):
    # an explicit argument is used before the env is even parsed: invalid env
    # values must not fail construction nor override a valid argument
    monkeypatch.setenv("OCR_DET_BOX_THRESH", "1.5")
    monkeypatch.setenv("OCR_DET_MAX_CANDIDATES", "0")
    monkeypatch.setenv("OCR_DET_USE_DILATION", "maybe")
    cfg = readrs.OcrEngine(
        model_size="tiny", threads=2,
        det_box_thresh=0.5, det_max_candidates=1000, det_use_dilation=False,
    ).config
    assert cfg["det_box_thresh"] == pytest.approx(0.5)
    assert cfg["det_max_candidates"] == 1000
    assert cfg["det_use_dilation"] == 0
    # a typo in a boolean env flag alone is ignored, not mapped to false
    monkeypatch.delenv("OCR_DET_BOX_THRESH")
    monkeypatch.delenv("OCR_DET_MAX_CANDIDATES")
    cfg = readrs.OcrEngine(model_size="tiny", threads=2).config
    assert cfg["det_use_dilation"] == 0


@requires_ort
def test_boolean_env_flags_treat_false_as_off(monkeypatch, capfd):
    for name in (
        "OCR_APPROX_GELU",
        "OCR_MEMPAT",
        "OCR_PREPACK",
        "OCR_REC_SPIN",
        "OCR_DET_SPIN",
    ):
        monkeypatch.setenv(name, "false")
    cfg = readrs.OcrEngine(model_size="tiny", threads=2).config
    assert cfg["approximate_gelu"] == 0
    assert cfg["det_spin"] == 0
    assert cfg["rec_spin"] == 0

    # an unknown value keeps a default-on flag on and prints a warning
    capfd.readouterr()
    monkeypatch.setenv("OCR_DET_SPIN", "banana")
    cfg = readrs.OcrEngine(model_size="tiny", threads=2).config
    assert cfg["det_spin"] == 1
    assert "ignoring OCR_DET_SPIN" in capfd.readouterr().err

    # OCR_MEMPAT / OCR_PREPACK have no config keys by design (return keys are
    # unchanged), so they cannot be asserted via config. The observable
    # contract is that readrs parses them at construction: the valid
    # "false" values above were accepted and the engine built, and an
    # unknown value now warns and keeps the default (MEMPAT off, PREPACK on).
    monkeypatch.setenv("OCR_MEMPAT", "banana")
    monkeypatch.setenv("OCR_PREPACK", "banana")
    readrs.OcrEngine(model_size="tiny", threads=2)
    err = capfd.readouterr().err
    assert "ignoring OCR_MEMPAT" in err
    assert "ignoring OCR_PREPACK" in err
    monkeypatch.delenv("OCR_MEMPAT", raising=False)
    monkeypatch.delenv("OCR_PREPACK", raising=False)


def test_each_det_knob_alone_shifts_output():
    # det_box_thresh, det_unclip_ratio and det_use_dilation each change the
    # end-to-end result on their own (they were previously only compared as a
    # combined set, and dilation was never compared True vs False)
    data = _small()
    base = _signature(readrs.OcrEngine(model_size="tiny", threads=2).ocr(data))
    strict = _signature(
        readrs.OcrEngine(model_size="tiny", threads=2, det_box_thresh=0.9).ocr(data)
    )
    assert 0 < len(strict) < len(base)
    expanded = _signature(
        readrs.OcrEngine(model_size="tiny", threads=2, det_unclip_ratio=3.5).ocr(data)
    )
    assert expanded != base
    merged = _signature(
        readrs.OcrEngine(model_size="tiny", threads=2, det_use_dilation=True).ocr(data)
    )
    assert merged != base


def test_rec_only_reads_precropped_lines():
    eng = readrs.OcrEngine(model_size="tiny", threads=2)
    assert eng.rec([]) == []
    data = _small()
    full = eng.ocr(data)
    items = list(full["bounds"].values())[:3]
    assert len(items) == 3
    # cut axis-aligned crops from the source image and read them without det
    src = Image.open(io.BytesIO(data)).convert("RGB")
    crops = []
    for b in items:
        x1, y1 = b["topLeftCoord"]
        x2, y2 = b["bottomRightCoord"]
        crop = src.crop((max(0, x1), max(0, y1), max(x1 + 1, x2), max(y1 + 1, y2)))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        crops.append(buf.getvalue())
    out = eng.rec(crops)
    assert len(out) == len(crops)
    for entry in out:
        assert set(entry.keys()) == {"text", "confidence"}
    got = [e["text"] for e in out]
    want = [b["text"] for b in items]
    assert len(got) == len(want)
    for got_text, want_text in zip(got, want):
        # A single glyph is sensitive to the axis-aligned crop cut above vs
        # the perspective warp used by ocr; compare longer lines exactly.
        if len(want_text) > 1:
            assert got_text == want_text
    assert out == eng.rec(crops)  # deterministic
    with pytest.raises(RuntimeError, match="crop 1"):
        eng.rec([crops[0], b"invalid"])


def test_det_only_matches_ocr_boxes():
    eng = readrs.OcrEngine(model_size="tiny", threads=2)
    data = _small()
    full = eng.ocr(data)
    boxes = eng.det(data)
    assert len(boxes) > 50
    assert len(boxes) == len(full["bounds"])
    for det_b, ocr_b in zip(boxes, full["bounds"].values()):
        assert set(det_b.keys()) == {"topLeftCoord", "bottomRightCoord"}
        assert det_b["topLeftCoord"] == ocr_b["topLeftCoord"]
        assert det_b["bottomRightCoord"] == ocr_b["bottomRightCoord"]
    assert boxes == eng.det(data)  # deterministic
    with pytest.raises(RuntimeError):
        eng.det(b"invalid")


def test_bounds_keys_are_detector_order_text_is_reading_order():
    """On the two-pane fixture, bounds keys stay in detector order while the
    reconstructed `text` reads both panes (C30 row 14)."""
    eng = readrs.OcrEngine(model_size="tiny", threads=2)
    result = eng.ocr(_small())
    bounds = list(result["bounds"].values())
    assert len(bounds) > 50
    assert list(result["bounds"].keys()) == list(range(len(bounds)))
    # Detector order, not y-sort order: bounds keys follow the same order as
    # det() (which groups near-equal lines and can swap their y by a few px).
    det_boxes = eng.det(_small())
    assert len(det_boxes) == len(bounds)
    for det_box, box in zip(det_boxes, bounds):
        assert det_box["topLeftCoord"] == box["topLeftCoord"]
        assert det_box["bottomRightCoord"] == box["bottomRightCoord"]
    # The reconstructed reading order still contains the text from both panes.
    def norm(value):
        return "".join(ch for ch in value.upper() if ch.isalnum())

    text = norm(result["text"])
    assert "INFRAESTRUTURA" in text
    assert "IPCMAPSMUNICIPIO" in text


def test_det_does_not_extract_crops(capfd, monkeypatch):
    # F3/T8: detection-only calls must not pay for recognition crops, and this
    # debug observable doubles as the regression guard.
    monkeypatch.setenv("OCR_DEBUG", "1")
    eng = readrs.OcrEngine(model_size="tiny", threads=2)
    data = _small()
    capfd.readouterr()
    eng.det(data)
    assert "[dbg] crops (" not in capfd.readouterr().err
    eng.ocr(data)
    assert "[dbg] crops (" in capfd.readouterr().err


def test_rec_returns_reads_ocr_text_score_would_drop():
    # `rec()` is documented as unfiltered: crops whose read is whitespace-only
    # or below `text_score` are still returned, while `ocr` drops them
    data = _small()
    unfiltered = readrs.OcrEngine(model_size="tiny", threads=2, text_score=0.0)
    filtered = readrs.OcrEngine(model_size="tiny", threads=2, text_score=0.5)
    full = unfiltered.ocr(data)
    dropped = [
        b
        for b in full["bounds"].values()
        if b["confidence"] < 0.5 or not b["text"].strip()
    ]
    assert dropped, "fixture no longer has reads a text_score of 0.5 would drop"

    src = Image.open(io.BytesIO(data)).convert("RGB")
    crops = []
    for b in dropped[:3]:
        x1, y1 = b["topLeftCoord"]
        x2, y2 = b["bottomRightCoord"]
        crop = src.crop((max(0, x1), max(0, y1), max(x1 + 1, x2), max(y1 + 1, y2)))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        crops.append(buf.getvalue())
    out = filtered.rec(crops)
    assert len(out) == len(crops)  # every crop read, none filtered out
    assert out == unfiltered.rec(crops)  # text_score does not reach rec()
    assert any(e["confidence"] < 0.5 or not e["text"].strip() for e in out)
    # the same threshold does apply to ocr()
    filtered_full = filtered.ocr(data)
    assert len(filtered_full["bounds"]) < len(full["bounds"])
    for b in filtered_full["bounds"].values():
        assert b["confidence"] >= 0.5 - 1e-6
        assert b["text"].strip()


def test_mixed_model_sizes():
    data = _small()
    # mixed engine: tiny det + small rec
    mixed = readrs.OcrEngine(
        model_size="tiny", det_model_size="tiny", rec_model_size="small", threads=2,
    )
    cfg = mixed.config
    assert cfg["det_model_size"] == "tiny"
    assert cfg["rec_model_size"] == "small"
    # det must match a pure tiny engine, rec must match a pure small engine
    tiny = readrs.OcrEngine(model_size="tiny", threads=2)
    assert mixed.det(data) == tiny.det(data)
    small = readrs.OcrEngine(model_size="small", threads=2)
    full = mixed.ocr(data)
    assert len(full["bounds"]) > 50
    crops_ok = list(full["bounds"].values())[:2]
    src = Image.open(io.BytesIO(data)).convert("RGB")
    crops = []
    for b in crops_ok:
        x1, y1 = b["topLeftCoord"]
        x2, y2 = b["bottomRightCoord"]
        crop = src.crop((max(0, x1), max(0, y1), max(x1 + 1, x2), max(y1 + 1, y2)))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        crops.append(buf.getvalue())
    assert mixed.rec(crops) == small.rec(crops)
    # defaults keep the plain model_size behavior
    plain = readrs.OcrEngine(model_size="small", threads=2)
    assert plain.config["det_model_size"] == "small"
    assert plain.config["rec_model_size"] == "small"
    with pytest.raises(ValueError):
        readrs.OcrEngine(det_model_size="huge")
    with pytest.raises(ValueError):
        readrs.OcrEngine(rec_model_size="huge")
    with pytest.raises(ValueError):
        readrs.OcrEngine(model_size="huge")


@requires_ort
def test_model_dir_loads_local_models_offline():
    # a code-only build stays fully offline when pointed at local weights
    eng = readrs.OcrEngine(model_size="tiny", threads=2, model_dir=MODELS_DIR)
    cfg = eng.config
    assert cfg["det_source"] == "local"
    assert cfg["rec_source"] == "local"
    assert cfg["model_dir"] == MODELS_DIR
    data = _small()
    expected = _signature(eng.ocr(data))
    assert len(expected) > 50
    # deterministic across constructions from the same directory
    again = readrs.OcrEngine(model_size="tiny", threads=2, model_dir=MODELS_DIR)
    assert _signature(again.ocr(data)) == expected
    # per-side sizes resolve independently from the same directory
    mixed = readrs.OcrEngine(
        model_size="tiny", det_model_size="tiny", rec_model_size="tiny",
        threads=2, model_dir=MODELS_DIR,
    )
    assert _signature(mixed.ocr(data)) == expected


@requires_ort
def test_model_dir_env_var_and_arg_precedence():
    from unittest.mock import patch

    data = _small()
    before = os.environ.get("READRS_MODEL_DIR")
    with patch.dict(os.environ, {"READRS_MODEL_DIR": MODELS_DIR}):
        eng = readrs.OcrEngine(model_size="tiny", threads=2)
        assert eng.config["det_source"] == "local"
        assert eng.config["model_dir"] == MODELS_DIR
        expected = _signature(eng.ocr(data))
        # explicit arg beats the env var (bogus size still fails, not silently ignored)
        with pytest.raises(ValueError):
            readrs.OcrEngine(model_size="huge", threads=2)
    assert os.environ.get("READRS_MODEL_DIR") == before
    assert expected


@requires_ort
def test_cache_dir_arg_and_env_precedence(tmp_path):
    import shutil
    from unittest.mock import patch

    def seed(directory):
        tiny = directory / "tiny"
        tiny.mkdir(parents=True)
        shutil.copy(os.path.join(MODELS_DIR, "tiny", "det.onnx"), tiny / "det.onnx")
        shutil.copy(os.path.join(MODELS_DIR, "tiny", "rec.onnx"), tiny / "rec.onnx")

    # A custom cache hit needs no network: seed it with the repo weights.
    cache = tmp_path / "cache"
    seed(cache)
    # An explicit empty model_dir keeps READRS_MODEL_DIR (set by the CI
    # wheel jobs) from shadowing the cache and resolves to a local miss; a
    # code-only wheel must then report 'cached'. A bundled-all wheel resolves
    # its bundled weights before the cache and legitimately reports 'bundled'.
    empty = tmp_path / "empty"
    empty.mkdir()
    expected_sources = ("cached", "bundled")

    eng = readrs.OcrEngine(
        model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(cache)
    )
    assert eng.config["cache_dir"] == str(cache)
    assert eng.config["det_source"] in expected_sources
    assert eng.config["rec_source"] == eng.config["det_source"]

    before = os.environ.get("READRS_CACHE_DIR")
    with patch.dict(os.environ, {"READRS_CACHE_DIR": str(cache)}):
        eng = readrs.OcrEngine(model_size="tiny", threads=2, model_dir=str(empty))
        assert eng.config["cache_dir"] == str(cache)
        assert eng.config["det_source"] in expected_sources
        # explicit arg beats the env var; seed its own cache so this stays
        # offline (an empty cache_dir would force a release download)
        other = tmp_path / "other"
        seed(other)
        eng = readrs.OcrEngine(
            model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(other)
        )
        assert eng.config["cache_dir"] == str(other)
        assert eng.config["det_source"] in expected_sources
    assert os.environ.get("READRS_CACHE_DIR") == before


@requires_ort
def test_truncated_cache_is_not_trusted(tmp_path, monkeypatch):
    # any cache file must pass a size/magic plausibility check, so a truncated
    # one is refetched instead of being trusted forever
    empty = tmp_path / "empty"
    empty.mkdir()
    cache = tmp_path / "cache" / "tiny"
    cache.mkdir(parents=True)
    for name in ("det.onnx", "rec.onnx"):
        (cache / name).write_bytes(b"\x08" + b"\x00" * 4096)
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    try:
        eng = readrs.OcrEngine(
            model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(tmp_path / "cache")
        )
    except RuntimeError as e:
        # code-only wheel: the truncated cache was rejected and refetched
        assert "failed to download" in str(e), e
    else:
        # bundled-all wheel: bundled weights shadow the cache
        assert eng.config["det_source"] == "bundled"


@requires_ort
def test_default_cache_dir_is_versioned(monkeypatch):
    # with no cache_dir argument and no env override the OS cache root is used,
    # namespaced per package version (an override is unversioned by contract)
    monkeypatch.delenv("READRS_CACHE_DIR", raising=False)
    monkeypatch.delenv("READRS_MODEL_DIR", raising=False)
    eng = readrs.OcrEngine(model_size="tiny", threads=2, model_dir=MODELS_DIR)
    cache = eng.config["cache_dir"]
    assert os.path.basename(cache) == "v" + readrs.__version__
    assert os.path.basename(os.path.dirname(cache)) == "readrs"


def _serve_directory(directory):
    """Serve `directory` over HTTP on a random loopback port."""

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Quiet, directory=str(directory))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@requires_ort
def test_mirror_download_lands_in_cache_and_is_reused(tmp_path, monkeypatch):
    """The code-only path against a local release mirror: the first engine
    reports `downloaded` and lands both files byte-identically in the cache
    (no temp residue), a second engine with the mirror unreachable reuses them
    (`cached`), and a plausible-size cache entry with the right 0x08 magic but
    the wrong bytes fails its checksum and is refetched instead of trusted."""
    asset_root = tmp_path / "mirror" / MODELS_TAG
    asset_root.mkdir(parents=True)
    served = {}
    for local_name, asset in (
        ("det.onnx", "ppocrv6_tiny_det.onnx"),
        ("rec.onnx", "ppocrv6_tiny_rec.onnx"),
    ):
        src = os.path.join(MODELS_DIR, "tiny", local_name)
        shutil.copy(src, asset_root / asset)
        with open(src, "rb") as f:
            served[local_name] = f.read()

    cache = tmp_path / "cache"
    empty = tmp_path / "empty"
    empty.mkdir()

    server = _serve_directory(asset_root.parent)
    try:
        # trailing slash on purpose: the base URL must be trimmed
        monkeypatch.setenv(
            "READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}/"
        )
        eng = readrs.OcrEngine(
            model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(cache)
        )
        if eng.config["det_source"] == "bundled":
            pytest.skip("bundled-all wheel resolves weights before the cache")
        assert eng.config["cache_dir"] == str(cache)
        assert (eng.config["det_source"], eng.config["rec_source"]) == (
            "downloaded",
            "downloaded",
        )
        assert sorted(p.name for p in (cache / "tiny").iterdir()) == ["det.onnx", "rec.onnx"]
        for name, expected in served.items():
            assert (cache / "tiny" / name).read_bytes() == expected

        # with the mirror unreachable the fully-populated cache must be reused
        monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
        again = readrs.OcrEngine(
            model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(cache)
        )
        assert (again.config["det_source"], again.config["rec_source"]) == ("cached", "cached")

        # corrupt entry (right magic and plausible size, wrong content) ->
        # checksum failure, refetched; rec stays cached
        (cache / "tiny" / "det.onnx").write_bytes(b"\x08" + b"\x00" * 1_999_999)
        monkeypatch.setenv(
            "READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}/"
        )
        repaired = readrs.OcrEngine(
            model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(cache)
        )
        assert repaired.config["det_source"] == "downloaded"
        assert repaired.config["rec_source"] == "cached"
        assert (cache / "tiny" / "det.onnx").read_bytes() == served["det.onnx"]
    finally:
        server.shutdown()
        server.server_close()
    assert sorted(p.name for p in (cache / "tiny").iterdir()) == ["det.onnx", "rec.onnx"]


@requires_ort
def test_zero_magic_cache_entry_is_refetched(tmp_path, monkeypatch):
    """A cache entry starting with 0x00 (not the ONNX 0x08 magic) must be
    rejected by the plausibility check and refetched (C30 row 12)."""
    asset_root = tmp_path / "mirror" / MODELS_TAG
    asset_root.mkdir(parents=True)
    for local_name, asset in (
        ("det.onnx", "ppocrv6_tiny_det.onnx"),
        ("rec.onnx", "ppocrv6_tiny_rec.onnx"),
    ):
        shutil.copy(os.path.join(MODELS_DIR, "tiny", local_name), asset_root / asset)

    cache = tmp_path / "cache"
    cached = cache / "tiny"
    cached.mkdir(parents=True)
    for name in ("det.onnx", "rec.onnx"):
        (cached / name).write_bytes(b"\x00" + b"\x00" * 1_999_999)
    empty = tmp_path / "empty"
    empty.mkdir()

    server = _serve_directory(asset_root.parent)
    try:
        monkeypatch.setenv(
            "READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}/"
        )
        eng = readrs.OcrEngine(
            model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(cache)
        )
        if eng.config["det_source"] == "bundled":
            pytest.skip("bundled-all wheel resolves weights before the cache")
        assert (eng.config["det_source"], eng.config["rec_source"]) == (
            "downloaded",
            "downloaded",
        )
        for name in ("det.onnx", "rec.onnx"):
            with open(os.path.join(MODELS_DIR, "tiny", name), "rb") as f:
                assert (cached / name).read_bytes() == f.read()
    finally:
        server.shutdown()
        server.server_close()


@requires_ort
def test_mirror_download_rejects_wrong_checksum(tmp_path, monkeypatch):
    """A plausible-size but wrong asset is rejected before it reaches the cache."""
    asset_root = tmp_path / "mirror" / MODELS_TAG
    asset_root.mkdir(parents=True)
    for asset in ("ppocrv6_tiny_det.onnx", "ppocrv6_tiny_rec.onnx"):
        # right ONNX magic and plausible size, wrong bytes
        (asset_root / asset).write_bytes(b"\x08" + b"\x00" * 1_999_999)

    cache = tmp_path / "cache"
    empty = tmp_path / "empty"
    empty.mkdir()
    server = _serve_directory(asset_root.parent)
    try:
        monkeypatch.setenv(
            "READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}/"
        )
        try:
            eng = readrs.OcrEngine(
                model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(cache)
            )
        except RuntimeError as e:
            assert "SHA-256" in str(e), e
        else:
            assert eng.config["det_source"] == "bundled", eng.config
            pytest.skip("bundled-all wheel resolves weights before the mirror")
    finally:
        server.shutdown()
        server.server_close()
    assert not (cache / "tiny" / "det.onnx").exists()
    assert not (cache / "tiny" / "rec.onnx").exists()


@requires_ort
def test_concurrent_first_fill_lands_one_complete_cache(tmp_path, monkeypatch):
    """Several engines racing on an empty cache must all resolve the weights and
    leave exactly one complete file set: unique temp names keep writers apart,
    and a rename never leaves a partial file under the real name."""
    from concurrent.futures import ThreadPoolExecutor

    asset_root = tmp_path / "mirror" / MODELS_TAG
    asset_root.mkdir(parents=True)
    for local_name, asset in (
        ("det.onnx", "ppocrv6_tiny_det.onnx"),
        ("rec.onnx", "ppocrv6_tiny_rec.onnx"),
    ):
        shutil.copy(os.path.join(MODELS_DIR, "tiny", local_name), asset_root / asset)

    cache = tmp_path / "cache"
    empty = tmp_path / "empty"
    empty.mkdir()
    server = _serve_directory(asset_root.parent)
    try:
        monkeypatch.setenv(
            "READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}/"
        )

        def build(_):
            eng = readrs.OcrEngine(
                model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(cache)
            )
            return eng.config["det_source"], eng.config["rec_source"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(build, range(4)))
        if any(src == "bundled" for pair in results for src in pair):
            pytest.skip("bundled-all wheel resolves weights before the cache")
        for pair in results:
            # a racing engine may reuse a file the other just wrote, so both
            # `cached` and `downloaded` are valid; anything else is a bug
            assert set(pair) <= {"downloaded", "cached"}, pair
    finally:
        server.shutdown()
        server.server_close()

    names = sorted(p.name for p in (cache / "tiny").iterdir())
    assert names == ["det.onnx", "rec.onnx"], f"temp residue in cache: {names}"
    for name in names:
        with open(os.path.join(MODELS_DIR, "tiny", name), "rb") as f:
            assert (cache / "tiny" / name).read_bytes() == f.read()


@requires_ort
def test_bundled_source_when_no_local_or_cache(tmp_path, monkeypatch):
    # a bundled-all wheel resolves embedded weights before cache/download; a
    # code-only wheel (needs a download) skips. `bundled` provenance is only
    # observable on a wheel that actually ships weights.
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    empty = tmp_path / "empty"
    empty.mkdir()
    try:
        eng = readrs.OcrEngine(
            model_size="tiny", threads=2, model_dir=str(empty), cache_dir=str(tmp_path / "cache")
        )
    except RuntimeError as e:
        assert "failed to download" in str(e), e
        pytest.skip("code-only wheel downloads instead of bundling")
    assert (eng.config["det_source"], eng.config["rec_source"]) == ("bundled", "bundled")


@requires_ort
def test_explicit_model_dir_beats_populated_env_dir(tmp_path, monkeypatch):
    # two populated directories: the explicit argument must win. The env dir
    # carries the real dictionary; the arg dir maps every class to "@", so the
    # decoded text proves which directory was used.
    env_dir = tmp_path / "env"
    arg_dir = tmp_path / "arg"
    for d in (env_dir, arg_dir):
        (d / "tiny").mkdir(parents=True)
        for name in ("det.onnx", "rec.onnx"):
            shutil.copy(os.path.join(MODELS_DIR, "tiny", name), d / "tiny" / name)
    shutil.copy(os.path.join(MODELS_DIR, "tiny", "char_dict.json"), env_dir / "tiny" / "char_dict.json")
    (arg_dir / "tiny" / "char_dict.json").write_text(json.dumps(["@"] * 7000))

    monkeypatch.setenv("READRS_MODEL_DIR", str(env_dir))
    eng = readrs.OcrEngine(model_size="tiny", threads=2, model_dir=str(arg_dir))
    assert eng.config["model_dir"] == str(arg_dir)
    assert (eng.config["det_source"], eng.config["rec_source"]) == ("local", "local")
    r = eng.ocr(_small())
    assert len(r["bounds"]) > 50
    assert "@" in r["text"]


def test_model_size_validated_even_when_overridden(tmp_path, monkeypatch):
    # a bogus model_size must fail even when both per-side sizes override it,
    # before any weight resolution
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    with pytest.raises(ValueError, match="unknown model_size"):
        readrs.OcrEngine(
            model_size="bogus", det_model_size="tiny", rec_model_size="tiny",
            model_dir=str(tmp_path), cache_dir=str(tmp_path),
        )


def test_knob_validation_precedes_download(tmp_path, monkeypatch):
    # with a dead release host, an invalid knob must still raise ValueError:
    # knobs are validated before weight resolution can touch the network
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    with pytest.raises(ValueError, match="det_box_thresh"):
        readrs.OcrEngine(
            model_size="tiny", det_box_thresh=1.5,
            model_dir=str(tmp_path), cache_dir=str(tmp_path),
        )


def test_rec_min_width_env_validated_like_arg(monkeypatch):
    # the env override gets the same range check as the argument (no silent clamp)
    for value in ("32", "9999"):
        monkeypatch.setenv("OCR_REC_MIN_WIDTH", value)
        with pytest.raises(ValueError, match="rec_min_width"):
            readrs.OcrEngine(model_size="tiny")


@requires_ort
def test_short_custom_dict_errors_instead_of_panicking(tmp_path):
    # a char_dict.json shorter than the model's class count must raise, not
    # crash the interpreter on an out-of-bounds class index
    import shutil

    tiny = tmp_path / "tiny"
    tiny.mkdir()
    for name in ("det.onnx", "rec.onnx"):
        shutil.copy(os.path.join(MODELS_DIR, "tiny", name), tiny / name)
    (tiny / "char_dict.json").write_text('["a", "b", "c", "d", "e"]')
    eng = readrs.OcrEngine(model_size="tiny", threads=2, model_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="dictionary"):
        eng.ocr(_small())


if __name__ == "__main__":
    # The old loop called test functions without their pytest fixtures.
    sys.exit(pytest.main([__file__, "-q"]))
