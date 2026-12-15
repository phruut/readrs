"""Audit T5 weight-pipeline regressions: download cap and local-file errors.

The download tests use a loopback HTTP mirror so no network access is needed.
The cache cap is enforced before plausibility, SHA-256 and the cache write;
local model_dir failures name the path instead of falling back silently.
"""
import functools
import http.server
import json
import shutil
import threading
from pathlib import Path

import pytest

readrs = pytest.importorskip("readrs")

BACKENDS = tuple(getattr(readrs, "__backends__", ("ort",)))
requires_ort = pytest.mark.skipif(
    "ort" not in BACKENDS, reason="local ONNX weights are an ORT-only path"
)
MODELS = Path(__file__).resolve().parents[1] / "models" / "tiny"
MODELS_TAG = json.loads(
    (Path(__file__).resolve().parents[1] / "models" / "models.json").read_text(
        encoding="utf-8"
    )
)["tag"]
CAP = 160 * 1024 * 1024


def _quiet_server(directory=None, handler=None):
    """Serve a directory (or use a custom handler) on a loopback port."""
    if handler is None:

        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass

        handler = functools.partial(Quiet, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _announce_oversize(announced, body=b""):
    """A mirror that lies about Content-Length and sends almost nothing."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(announced))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, *args):
            pass

    return Handler


def _engine(**kw):
    kw.setdefault("threads", 2)
    return readrs.OcrEngine(**kw)


def _empty_dir(tmp_path, name="empty"):
    directory = tmp_path / name
    directory.mkdir(exist_ok=True)
    return directory


def _with_local_onnx(model_dir):
    """Give det/rec plausible local files so dict parsing is reached."""
    if not all((MODELS / name).is_file() for name in ("det.onnx", "rec.onnx")):
        pytest.skip("tiny ONNX weights are not checked out")
    (model_dir / "tiny").mkdir(parents=True, exist_ok=True)
    for name in ("det.onnx", "rec.onnx"):
        shutil.copy(MODELS / name, model_dir / "tiny" / name)


def test_announced_oversize_rejected_before_read(tmp_path, monkeypatch):
    """A 200 MiB Content-Length is rejected immediately, not read first."""
    announced = 200 * 1024 * 1024
    server = _quiet_server(handler=_announce_oversize(announced, b"x" * 1024))
    try:
        monkeypatch.setenv("READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}")
        cache = tmp_path / "cache"
        try:
            engine = _engine(
                model_size="tiny",
                model_dir=str(_empty_dir(tmp_path)),
                cache_dir=str(cache),
            )
        except RuntimeError as exc:
            msg = str(exc)
        else:
            if "bundled" in (engine.config["det_source"], engine.config["rec_source"]):
                pytest.skip("bundled weights resolve before the mirror")
            raise AssertionError("oversize download was not rejected")
        assert "cap" in msg, msg
        assert str(announced) in msg, msg
        assert str(CAP) in msg, msg
        assert str(server.server_port) in msg, msg
        # No cache file was written (the cache directory itself is created
        # before the request, which is expected).
        assert not list((cache / "tiny").glob("*"))
    finally:
        server.shutdown()
        server.server_close()


def test_chunked_oversize_stops_at_cap(tmp_path, monkeypatch):
    """Without Content-Length the body is read through take(cap + 1) only."""
    target = CAP + 1 + 64 * 1024

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_GET(self):
            self.send_response(200)
            self.end_headers()  # no Content-Length: read until close
            chunk = b"\x08" + b"\x00" * (1024 * 1024 - 1)
            sent = 0
            try:
                while sent < target:
                    n = min(len(chunk), target - sent)
                    self.wfile.write(chunk[:n])
                    sent += n
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, *args):
            pass

    server = _quiet_server(handler=Handler)
    try:
        monkeypatch.setenv("READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}")
        cache = tmp_path / "cache"
        try:
            engine = _engine(
                model_size="tiny",
                model_dir=str(_empty_dir(tmp_path)),
                cache_dir=str(cache),
            )
        except RuntimeError as exc:
            msg = str(exc)
        else:
            if "bundled" in (engine.config["det_source"], engine.config["rec_source"]):
                pytest.skip("bundled weights resolve before the mirror")
            raise AssertionError("oversize download was not rejected")
        assert "cap" in msg, msg
        # Exactly cap + 1 logical bytes were read; not the whole stream.
        assert str(CAP + 1) in msg, msg
        assert "SHA-256" not in msg, msg
        assert not list((cache / "tiny").glob("*"))
    finally:
        server.shutdown()
        server.server_close()


@requires_ort
def test_valid_tiny_asset_still_downloads(tmp_path, monkeypatch):
    """A tiny asset below the cap is still accepted and cached."""
    if not all((MODELS / name).is_file() for name in ("det.onnx", "rec.onnx")):
        pytest.skip("tiny ONNX weights are not checked out")
    asset_root = tmp_path / "mirror" / MODELS_TAG
    asset_root.mkdir(parents=True)
    for local, asset in (
        ("det.onnx", "ppocrv6_tiny_det.onnx"),
        ("rec.onnx", "ppocrv6_tiny_rec.onnx"),
    ):
        shutil.copy(MODELS / local, asset_root / asset)
    server = _quiet_server(asset_root.parent)
    try:
        monkeypatch.setenv("READRS_RELEASE_BASE", f"http://127.0.0.1:{server.server_port}")
        cache = tmp_path / "cache"
        eng = _engine(
            model_size="tiny", model_dir=str(_empty_dir(tmp_path)), cache_dir=str(cache)
        )
        if "bundled" in (eng.config["det_source"], eng.config["rec_source"]):
            pytest.skip("bundled weights resolve before the mirror")
        assert (eng.config["det_source"], eng.config["rec_source"]) == ("downloaded", "downloaded")
        for local, asset in (
            ("det.onnx", "ppocrv6_tiny_det.onnx"),
            ("rec.onnx", "ppocrv6_tiny_rec.onnx"),
        ):
            assert (cache / "tiny" / local).read_bytes() == (asset_root / asset).read_bytes()
    finally:
        server.shutdown()
        server.server_close()


@requires_ort
def test_local_weights_directory_names_path(tmp_path, monkeypatch):
    """A directory where det.onnx should be is an I/O error, not a fallback."""
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    model_dir = _empty_dir(tmp_path, "model")
    bad = model_dir / "tiny" / "det.onnx"
    bad.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="failed to read local weights") as exc:
        _engine(model_size="tiny", model_dir=str(model_dir), cache_dir=str(tmp_path / "cache"))
    assert str(bad) in str(exc.value)


@requires_ort
def test_local_weights_wrong_magic_names_path(tmp_path, monkeypatch):
    """A plausible-size file with the wrong ONNX magic fails visibly."""
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    model_dir = _empty_dir(tmp_path, "model")
    bad = model_dir / "tiny" / "det.onnx"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"\x00" + b"\x01" * (2 * 1024 * 1024))
    with pytest.raises(RuntimeError, match="wrong magic") as exc:
        _engine(model_size="tiny", model_dir=str(model_dir), cache_dir=str(tmp_path / "cache"))
    assert str(bad) in str(exc.value)


@requires_ort
def test_local_dict_invalid_utf8_names_path(tmp_path, monkeypatch):
    """Invalid UTF-8 in a local dictionary is a ValueError naming the file."""
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    model_dir = _empty_dir(tmp_path, "model")
    bad = model_dir / "tiny" / "char_dict.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"\xff\xfe\x00")
    _with_local_onnx(model_dir)
    with pytest.raises(ValueError) as exc:
        _engine(model_size="tiny", model_dir=str(model_dir), cache_dir=str(tmp_path / "cache"))
    assert str(bad) in str(exc.value)


@requires_ort
def test_local_dict_invalid_json_names_path(tmp_path, monkeypatch):
    """Valid UTF-8 but invalid JSON is a ValueError naming the file."""
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    model_dir = _empty_dir(tmp_path, "model")
    bad = model_dir / "tiny" / "char_dict.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{not json")
    _with_local_onnx(model_dir)
    with pytest.raises(ValueError) as exc:
        _engine(model_size="tiny", model_dir=str(model_dir), cache_dir=str(tmp_path / "cache"))
    assert str(bad) in str(exc.value)


@requires_ort
def test_missing_local_file_still_falls_back(tmp_path, monkeypatch):
    """NotFound stays the one silent-fallback case."""
    monkeypatch.setenv("READRS_RELEASE_BASE", "http://127.0.0.1:1")
    cache = tmp_path / "cache"
    empty = _empty_dir(tmp_path)
    try:
        eng = _engine(model_size="tiny", model_dir=str(empty), cache_dir=str(cache))
    except RuntimeError as exc:
        assert "failed to download" in str(exc), exc  # code-only wheel
        return
    # A bundled wheel never needs the download; either way NotFound did not error.
    assert eng.config["det_source"] != "local"
