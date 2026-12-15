"""OpenVINO backend tests (opt-in wheel).

Skipped unless the extension was built with the OpenVINO backend
(`--no-default-features --features openvino-backend`) AND local IR weights are
present under `OV_IR_DIR` (`{OV_IR_DIR}/{size}/det.xml` etc). CI converts them
with `scripts/convert_ir.py`; nothing here touches the network.

Capability is decided from wheel metadata (`__backends__`) and the IR files on
disk — never by catching an error substring — so a construction failure is a
test failure, not a silent skip.

The OV backend trades bit-parity for speed: detector masks agree to ~1px
and recognizer numerics drift on CTC-fragile crops, so these tests assert
the output contract, determinism, and known-text tokens — not byte-identical
parity with the ORT backend.
"""
import os

import pytest

readrs = pytest.importorskip("readrs")

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixtures", "document.png")
BACKENDS = tuple(getattr(readrs, "__backends__", ("ort",)))
IR_DIR = os.environ.get("OV_IR_DIR")


def _has_ir(size):
    return bool(IR_DIR) and all(
        os.path.isfile(os.path.join(IR_DIR, size, name))
        for name in ("det.xml", "det.bin", "rec.xml", "rec.bin")
    )


HAS_TINY_IR = _has_ir("tiny")
HAS_SMALL_IR = _has_ir("small")
HAS_LOCAL_IR = HAS_TINY_IR and HAS_SMALL_IR
requires_ov_weights = pytest.mark.skipif(
    "ov" not in BACKENDS or not HAS_LOCAL_IR,
    reason="needs the OpenVINO backend and tiny+small local OV_IR_DIR IR weights",
)
requires_ov_tiny = pytest.mark.skipif(
    "ov" not in BACKENDS or not HAS_TINY_IR,
    reason="needs the OpenVINO backend and tiny local OV_IR_DIR IR weights",
)


def _small():
    with open(FIXTURE, "rb") as f:
        return f.read()


def _ov_engine(**kw):
    # no error-substring skipping: availability is enforced by the marker
    return readrs.OcrEngine(backend="ov", **kw)


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        readrs.OcrEngine(backend="nope")


@pytest.mark.skipif("ov" in BACKENDS, reason="build includes the OpenVINO backend")
def test_ov_request_on_ort_only_build_errors():
    with pytest.raises(RuntimeError, match="openvino-backend"):
        readrs.OcrEngine(backend="ov")


LABELS = os.path.join(HERE, "fixtures", "labels.png")
LONG_LINE = os.path.join(HERE, "fixtures", "long-line.png")
HAS_MEDIUM_IR = _has_ir("medium")


@requires_ov_tiny
def test_ov_config():
    e = _ov_engine(model_size="tiny")
    cfg = e.config
    assert cfg["backend"] == "ov"
    assert cfg["rec_batch"] == 1  # static bucket shapes force singleton batches
    # rec_buckets is the active compiled count (suffix >= rec_min_width),
    # not the global table length (11): tiny default compiles all, the
    # 320 floor compiles only the seven wide buckets.
    assert cfg["rec_buckets"] == 11
    assert _ov_engine(model_size="tiny", rec_min_width=320).config["rec_buckets"] == 7
    assert "ov_runtime" in cfg


@requires_ov_weights
def test_ov_active_buckets_by_size():
    # Small default (96) never compiles the unreachable 64 bucket; medium
    # default (320) stays on the 320-floor set; rec_min_width=320 restores
    # the seven-bucket set on every size.
    assert _ov_engine(model_size="small").config["rec_buckets"] == 10
    assert _ov_engine(model_size="small", rec_min_width=320).config["rec_buckets"] == 7
    if not HAS_MEDIUM_IR:
        pytest.skip("needs local medium IR weights under OV_IR_DIR")
    assert _ov_engine(model_size="medium").config["rec_buckets"] == 7
    assert _ov_engine(model_size="medium", rec_min_width=64).config["rec_buckets"] == 11


@requires_ov_weights
def test_ov_short_crops_match_320_floor():
    # Labels are all short crops: narrow buckets must read them exactly as
    # the 320 floor does, deterministically, on tiny and small.
    with open(LABELS, "rb") as f:
        data = f.read()
    for size in ("tiny", "small"):
        default = _ov_engine(model_size=size)
        floor = _ov_engine(model_size=size, rec_min_width=320)
        got = default.ocr(data)
        assert got["text"] == floor.ocr(data)["text"]
        assert default.ocr(data)["text"] == got["text"]
        assert len(got["bounds"]) == 32


@requires_ov_weights
def test_ov_synthetic_short_crops_deterministic():
    pil = pytest.importorskip("PIL.Image")
    pil_draw = pytest.importorskip("PIL.ImageDraw")
    pil_font = pytest.importorskip("PIL.ImageFont")
    np = pytest.importorskip("numpy")

    def render(word):
        try:
            font = pil_font.truetype("DejaVuSans.ttf", 28)
        except OSError:
            font = pil_font.load_default()
        img = pil.new("RGB", (400, 60), "white")
        draw = pil_draw.Draw(img)
        draw.text((8, 12), word, fill="black", font=font)
        bbox = draw.textbbox((8, 12), word, font=font)
        crop = img.crop((max(0, bbox[0] - 4), max(0, bbox[1] - 4), bbox[2] + 4, bbox[3] + 4))
        return np.ascontiguousarray(np.asarray(crop))

    words = ["RF", "Yes", "42", "ABC"]
    crops = [render(w) for w in words]
    for size in ("tiny", "small"):
        default = _ov_engine(model_size=size)
        floor = _ov_engine(model_size=size, rec_min_width=320)
        got = default.rec(crops)
        assert [g["text"] for g in got] == words
        assert [g["text"] for g in default.rec(crops)] == words  # deterministic
        assert [g["text"] for g in floor.rec(crops)] == words


@requires_ov_tiny
def test_ov_cache_dir_populates_and_invalid_path_is_ignored(tmp_path, monkeypatch):
    cache = tmp_path / "ovcache"
    monkeypatch.setenv("OV_CACHE_DIR", str(cache))
    eng = _ov_engine(model_size="tiny")
    assert eng.config["rec_buckets"] == 11
    assert list(cache.glob("*.blob")), "compile cache blobs written on first build"
    warm = _ov_engine(model_size="tiny")
    assert warm.config["rec_buckets"] == 11
    # An unusable path (a regular file) warns and disables the cache;
    # engine construction still succeeds without disk cache writes.
    bad = tmp_path / "not-a-dir"
    bad.write_bytes(b"x")
    monkeypatch.setenv("OV_CACHE_DIR", str(bad))
    assert _ov_engine(model_size="tiny").config["rec_buckets"] == 11
    monkeypatch.delenv("OV_CACHE_DIR", raising=False)


@requires_ov_tiny
def test_ov_num_streams_override_and_invalid_fallback(monkeypatch):
    with open(LABELS, "rb") as f:
        data = f.read()
    monkeypatch.setenv("OV_NUM_STREAMS", "2")
    assert len(_ov_engine(model_size="tiny").ocr(data)["bounds"]) == 32
    monkeypatch.setenv("OV_NUM_STREAMS", "abc")
    assert len(_ov_engine(model_size="tiny").ocr(data)["bounds"]) == 32
    monkeypatch.delenv("OV_NUM_STREAMS", raising=False)


@requires_ov_tiny
def test_ov_result_shape():
    r = _ov_engine(model_size="tiny").ocr(_small())
    assert set(r.keys()) == {"text", "structured_text", "bounds"}
    assert len(r["bounds"]) > 50
    b = next(iter(r["bounds"].values()))
    assert set(b.keys()) == {"topLeftCoord", "bottomRightCoord", "text", "confidence"}


@requires_ov_weights
def test_ov_known_text_detected():
    for size in ("tiny", "small"):
        r = _ov_engine(model_size=size).ocr(_small())
        norm = "".join(ch for ch in r["text"].upper() if ch.isalnum())
        assert "INFRAESTRUTURA" in norm
        assert "IPCMAPSMUNICIPIO" in norm


@requires_ov_tiny
def test_ov_deterministic():
    data = _small()
    e = _ov_engine(model_size="tiny")
    first = e.ocr(data)["text"]
    assert e.ocr(data)["text"] == first


@requires_ov_tiny
def test_ov_lazy_requests_grow_mid_sequence():
    # One engine: narrow label buckets first, then wider buckets are
    # created mid-sequence (document), then the widest (long-line 3200
    # bucket). Outputs must match a fresh engine and stay deterministic,
    # proving no stale state leaks across lazy slot creation.
    with open(LABELS, "rb") as f:
        labels = f.read()
    with open(LONG_LINE, "rb") as f:
        longline = f.read()
    eng = _ov_engine(model_size="tiny")
    first = eng.ocr(labels)
    assert len(first["bounds"]) == 32
    assert eng.ocr(labels)["text"] == first["text"]
    ll = eng.ocr(longline)
    assert ll["bounds"], "long-line produced no text"
    assert eng.ocr(longline)["text"] == ll["text"]
    doc = eng.ocr(_small())
    assert doc["text"] == _ov_engine(model_size="tiny").ocr(_small())["text"]
    assert eng.ocr(_small())["text"] == doc["text"]


@requires_ov_tiny
def test_ov_lazy_requests_with_pool_of_three(monkeypatch):
    # Warm-up fills slots for every worker: a pool wider than the
    # default must not deadlock, double-create, or change output.
    monkeypatch.setenv("REC_POOL", "3")
    with open(LABELS, "rb") as f:
        labels = f.read()
    eng = _ov_engine(model_size="tiny", threads=6)
    assert eng.config["rec_workers"] == 3
    first = eng.ocr(labels)
    assert len(first["bounds"]) == 32
    assert eng.ocr(labels)["text"] == first["text"]
    monkeypatch.delenv("REC_POOL", raising=False)


@requires_ov_tiny
def test_ov_ir_dir_is_the_default_local_dir(monkeypatch, tmp_path):
    # OV_IR_DIR beats the READRS_MODEL_DIR fallback: with both set, the
    # IR directory is the resolved model_dir and no download happens
    monkeypatch.setenv("OV_IR_DIR", IR_DIR)
    monkeypatch.setenv("READRS_MODEL_DIR", str(tmp_path))
    eng = _ov_engine(model_size="tiny")
    assert eng.config["model_dir"] == IR_DIR
    assert (eng.config["det_source"], eng.config["rec_source"]) == ("local", "local")


@requires_ov_tiny
def test_explicit_model_dir_beats_ov_ir_dir(tmp_path, monkeypatch):
    # constructor beats env: an explicit model_dir wins over OV_IR_DIR
    monkeypatch.setenv("OV_IR_DIR", str(tmp_path))  # empty; must not be used
    eng = _ov_engine(model_size="tiny", model_dir=IR_DIR)
    assert eng.config["model_dir"] == IR_DIR
    assert (eng.config["det_source"], eng.config["rec_source"]) == ("local", "local")


def test_ov_only_wheel_has_no_ort():
    """The OpenVINO wheel ships OpenVINO only; ORT builds never report "ov" as
    their default backend."""
    if "ort" in BACKENDS:
        pytest.skip("build also carries ONNX Runtime (local A/B build)")
    with pytest.raises(RuntimeError, match="OpenVINO-only"):
        readrs.OcrEngine(backend="ort")
    assert "OpenVINO" in readrs.__runtime_build__
    assert readrs.OcrEngine().config["backend"] == "ov"
