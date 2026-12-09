"""Regression tests for environment parsing, resource caps, backend labels and
empty-batch option validation (audit C12/C14/C28/C38).

These run against the compiled wheel; model weights are resolved from the
repository checkout so no network access is needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

readrs = pytest.importorskip("readrs")

pytestmark = pytest.mark.skipif(
    "ort" not in readrs.__backends__,
    reason="these probes use the default ORT backend",
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FIXTURE = ROOT / "tests" / "fixtures" / "labels.png"


def _engine(**kwargs):
    kwargs.setdefault("model_size", "tiny")
    kwargs.setdefault("model_dir", str(MODELS))
    kwargs.setdefault("threads", 2)
    return readrs.OcrEngine(**kwargs)


# ---- C38: empty batch still validates its options -------------------------


def test_empty_batch_validates_colorspace():
    with pytest.raises(ValueError, match="colorspace"):
        readrs.ocr_batch([], colorspace="bogus")
    with pytest.raises(ValueError, match="colorspace"):
        _engine().ocr_batch([], colorspace="bogus")
    assert readrs.ocr_batch([], colorspace="rgb") == []


def test_empty_batch_checks_batch_size_first():
    with pytest.raises(ValueError, match="batch_size"):
        readrs.ocr_batch([], batch_size=0, colorspace="bogus")


# ---- C12: negative unsigned constructor args are ValueError ---------------


@pytest.mark.parametrize(
    "name", ["threads", "rec_batch", "rec_min_width", "det_max_candidates"]
)
def test_negative_unsigned_arg_is_value_error(name):
    with pytest.raises(ValueError, match=name) as exc:
        readrs.OcrEngine(model_size="tiny", model_dir=str(MODELS), **{name: -1})
    assert type(exc.value) is ValueError


@pytest.mark.parametrize("name", ["threads", "rec_batch"])
def test_zero_arg_is_value_error(name):
    with pytest.raises(ValueError, match="must be positive"):
        readrs.OcrEngine(model_size="tiny", model_dir=str(MODELS), **{name: 0})


# ---- C14: constructor caps, boundary values, config reporting -------------


@pytest.mark.parametrize(
    "name,value",
    [
        ("threads", 1025),
        ("threads", 100000),
        ("rec_batch", 257),
        ("rec_batch", 100000),
    ],
)
def test_constructor_values_above_cap_are_rejected(name, value):
    kwargs = {"model_size": "tiny", "model_dir": str(MODELS), name: value}
    if name != "threads":
        kwargs["threads"] = 2
    with pytest.raises(ValueError, match="at most"):
        readrs.OcrEngine(**kwargs)


def test_boundary_rec_batch_accepted_and_caps_reported():
    cfg = _engine(rec_batch=256).config
    assert cfg["rec_batch"] == 256
    assert cfg["max_threads"] == 1024
    assert cfg["max_rec_batch"] == 256
    assert 1 <= cfg["threads"] <= cfg["max_threads"]


def test_env_value_above_cap_warns_and_clamps(monkeypatch, capfd):
    monkeypatch.setenv("OCR_REC_BATCH", "100000")
    capfd.readouterr()
    cfg = _engine().config
    assert cfg["rec_batch"] == 256
    assert "OCR_REC_BATCH=100000 exceeds cap 256" in capfd.readouterr().err


# ---- C12: env parse failures warn and fall back ---------------------------


@pytest.mark.parametrize(
    "env,value,key,expected",
    [
        ("OCR_DET_THRESH", "abc", "det_thresh", 0.2),
        ("OCR_DET_MIN_SIDE", "nope", "det_min_side", 736),
        ("OCR_DET_MIN_SIDE", "-5", "det_min_side", 736),
        ("OCR_DET_MAX_CANDIDATES", "0", "det_max_candidates", 3000),
        ("OCR_REC_MIN_WIDTH", "0", "rec_min_width", 64),
    ],
)
def test_invalid_env_warns_and_uses_default(
    monkeypatch, capfd, env, value, key, expected
):
    monkeypatch.setenv(env, value)
    capfd.readouterr()
    cfg = _engine().config
    assert cfg[key] == pytest.approx(expected)
    err = capfd.readouterr().err
    assert f"ignoring {env}" in err


def test_zero_threads_env_warns_and_uses_default(monkeypatch, capfd):
    monkeypatch.setenv("OCR_THREADS", "0")
    capfd.readouterr()
    # No explicit `threads`: the env value is the one being parsed.
    cfg = readrs.OcrEngine(model_size="tiny", model_dir=str(MODELS)).config
    assert cfg["threads"] >= 1
    assert "ignoring OCR_THREADS=0" in capfd.readouterr().err


def test_valid_env_and_explicit_precedence(monkeypatch):
    monkeypatch.setenv("OCR_DET_MIN_SIDE", "1024")
    assert _engine().config["det_min_side"] == 1024
    assert _engine(det_min_side=512).config["det_min_side"] == 512
    monkeypatch.setenv("OCR_DET_MIN_SIDE", "-1")
    assert _engine(det_min_side=512).config["det_min_side"] == 512


# ---- C12: OCR_DEBUG is a strict boolean ----------------------------------


@pytest.mark.parametrize(
    "value,on", [("0", False), ("false", False), ("1", True), ("true", True)]
)
def test_ocr_debug_is_strict_boolean(monkeypatch, capfd, value, on):
    monkeypatch.setenv("OCR_DEBUG", value)
    eng = _engine()
    capfd.readouterr()
    eng.ocr(FIXTURE.read_bytes())
    assert ("[dbg]" in capfd.readouterr().err) is on


def test_ocr_debug_unknown_warns_and_stays_off(monkeypatch, capfd):
    monkeypatch.setenv("OCR_DEBUG", "maybe")
    eng = _engine()
    capfd.readouterr()
    eng.ocr(FIXTURE.read_bytes())
    err = capfd.readouterr().err
    assert "[dbg]" not in err
    assert "ignoring OCR_DEBUG" in err


# ---- C28: one validated backend label -------------------------------------


def test_backend_label_comes_from_validation():
    assert _engine().config["backend"] == "ort"
    explicit = readrs.OcrEngine(
        model_size="tiny", model_dir=str(MODELS), threads=2, backend="ort"
    )
    assert explicit.config["backend"] == "ort"
    with pytest.raises(ValueError, match="unknown backend"):
        readrs.OcrEngine(
            model_size="tiny", model_dir=str(MODELS), threads=2, backend="bogus"
        )
