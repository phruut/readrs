"""OpenVINO IR cache integrity regressions.

Uses a loopback mirror of the pinned tiny IR assets. The source IR bytes come
from OV_IR_DIR (CI converts them with scripts/convert_ir.py); construction never
uses OV_IR_DIR here, so every IR file is resolved through cache/download.
"""
import functools
import http.server
import os
import shutil
import threading
from pathlib import Path

import pytest

readrs = pytest.importorskip("readrs")

BACKENDS = tuple(getattr(readrs, "__backends__", ("ort",)))
requires_ov = pytest.mark.skipif(
    "ov" not in BACKENDS, reason="build does not include the OpenVINO backend"
)
IR_DIR = os.environ.get("OV_IR_DIR")
HAS_IR = bool(IR_DIR) and all(
    (Path(IR_DIR) / "tiny" / name).is_file() for name in ("det.xml", "det.bin", "rec.xml", "rec.bin")
)
requires_ir = pytest.mark.skipif(not HAS_IR, reason="needs converted tiny IR in OV_IR_DIR")
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "document.png"
ASSETS = {
    "det.xml": "ppocrv6_tiny_det.xml",
    "det.bin": "ppocrv6_tiny_det.bin",
    "rec.xml": "ppocrv6_tiny_rec.xml",
    "rec.bin": "ppocrv6_tiny_rec.bin",
}


def _serve(directory):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Quiet, directory=str(directory))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _mirror(tmp_path):
    root = tmp_path / "mirror" / "models-v1"
    root.mkdir(parents=True)
    for local, asset in ASSETS.items():
        shutil.copy(Path(IR_DIR) / "tiny" / local, root / asset)
    return root


def _ov_engine(**kw):
    return readrs.OcrEngine(backend="ov", threads=2, **kw)


@requires_ov
@requires_ir
def test_corrupt_ov_cache_refetched_and_loads(tmp_path, monkeypatch):
    """A plausible-size but corrupt cached XML/BIN is refetched and loads."""
    asset_root = _mirror(tmp_path)
    cache = tmp_path / "cache"
    cached_tiny = cache / "tiny"
    cached_tiny.mkdir(parents=True)
    # Right shape for the plausibility check, wrong content: the checksum must
    # fail, triggering a refetch rather than a load of the corrupt bytes.
    (cached_tiny / "det.xml").write_bytes(b"<?xml" + b" " * (64 * 1024))
    (cached_tiny / "det.bin").write_bytes(b"\x00" * (256 * 1024))

    server = _serve(asset_root.parent)
    try:
        monkeypatch.setenv("READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.delenv("OV_IR_DIR", raising=False)
        engine = _ov_engine(
            model_size="tiny",
            model_dir=str(tmp_path / "empty-dir"),
            cache_dir=str(cache),
        )
        assert (engine.config["det_source"], engine.config["rec_source"]) == ("downloaded", "downloaded")
        for local, asset in ASSETS.items():
            assert (cached_tiny / local).read_bytes() == (asset_root / asset).read_bytes()
        if FIXTURE.is_file():
            result = engine.ocr(FIXTURE.read_bytes())
            assert set(result) == {"text", "structured_text", "bounds"}
    finally:
        server.shutdown()
        server.server_close()


@requires_ov
@requires_ir
def test_ov_wrong_hash_never_reaches_load(tmp_path, monkeypatch):
    """A wrong-hash XML is rejected before the IR can be compiled."""
    asset_root = _mirror(tmp_path)
    # Plausible XML (magic intact) with different content: a SHA-256 failure,
    # not a plausibility failure.
    source = (asset_root / "ppocrv6_tiny_det.xml").read_bytes()
    bad = bytearray(source)
    bad[200] ^= 0xFF
    (asset_root / "ppocrv6_tiny_det.xml").write_bytes(bad)
    cache = tmp_path / "cache"
    server = _serve(asset_root.parent)
    try:
        monkeypatch.setenv("READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.delenv("OV_IR_DIR", raising=False)
        with pytest.raises(RuntimeError, match="SHA-256"):
            _ov_engine(
                model_size="tiny",
                model_dir=str(tmp_path / "empty-dir"),
                cache_dir=str(cache),
            )
        assert not (cache / "tiny" / "det.xml").exists()
    finally:
        server.shutdown()
        server.server_close()


@requires_ov
@requires_ir
def test_ov_local_ir_stays_trusted(tmp_path, monkeypatch):
    """Local model_dir IR remains trusted: no hash is required for it."""
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    monkeypatch.delenv("OV_IR_DIR", raising=False)
    engine = _ov_engine(model_size="tiny", model_dir=IR_DIR, cache_dir=str(tmp_path / "cache"))
    assert (engine.config["det_source"], engine.config["rec_source"]) == ("local", "local")
