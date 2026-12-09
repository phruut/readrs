"""Regression tests for the model manifest and its asset verifier."""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "models" / "models.json"
VERIFIER_PATH = ROOT / "scripts" / "verify_model_manifest.py"

spec = importlib.util.spec_from_file_location("verify_model_manifest", VERIFIER_PATH)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)

MANIFEST = verifier.load_manifest(MANIFEST_PATH)
RUNTIME_NAMES = {
    f"ppocrv6_{size}_{stage}.{extension}"
    for size in ("tiny", "small", "medium")
    for stage in ("det", "rec")
    for extension in ("onnx", "xml", "bin")
}
LOWER_HEX = re.compile(r"[0-9a-f]{64}")


def _staged(tmp_path):
    """Write 18 dummy assets plus a manifest whose hashes match them."""
    directory = tmp_path / "staged"
    directory.mkdir()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for index, (name, meta) in enumerate(manifest["assets"].items()):
        data = bytes([(index + offset) % 256 for offset in range(64 + index)])
        (directory / name).write_bytes(data)
        meta["sha256"] = hashlib.sha256(data).hexdigest()
        meta["bytes"] = len(data)
    manifest_path = tmp_path / "models.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return directory, manifest_path


def test_manifest_is_complete_and_well_formed():
    def unique(pairs):
        assert len(pairs) == len(dict(pairs)), "duplicate asset names"
        return dict(pairs)

    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"), object_pairs_hook=unique)
    assert MANIFEST["tag"]
    assert MANIFEST["openvino_version"] == "2026.4.1"
    assert MANIFEST["publish_platform"] == "ubuntu-latest"
    assert len(raw["assets"]) == 18
    assert set(raw["assets"]) == RUNTIME_NAMES
    for name, meta in raw["assets"].items():
        assert LOWER_HEX.fullmatch(meta["sha256"]), name
        assert meta["bytes"] > 0, name


@pytest.mark.parametrize(
    ("asset", "path"),
    [
        ("ppocrv6_tiny_det.onnx", "models/tiny/det.onnx"),
        ("ppocrv6_tiny_rec.onnx", "models/tiny/rec.onnx"),
        ("ppocrv6_small_det.onnx", "models/small/det.onnx"),
        ("ppocrv6_small_rec.onnx", "models/small/rec.onnx"),
        ("ppocrv6_medium_det.onnx", "models/medium/det.onnx"),
        ("ppocrv6_medium_rec.onnx", "models/medium/rec.onnx"),
    ],
)
def test_manifest_onnx_hashes_match_repo_model_files(asset, path):
    data = (ROOT / path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == MANIFEST["assets"][asset]["sha256"]
    assert len(data) == MANIFEST["assets"][asset]["bytes"]


def test_verifier_accepts_a_matching_staged_set(tmp_path, capsys):
    directory, manifest_path = _staged(tmp_path)
    assert verifier.verify_directory(directory, verifier.load_manifest(manifest_path))
    assert capsys.readouterr().out.count("OK ") == 18


def test_verifier_rejects_a_missing_asset(tmp_path, capsys):
    directory, manifest_path = _staged(tmp_path)
    (directory / "ppocrv6_tiny_det.onnx").unlink()
    assert not verifier.verify_directory(directory, verifier.load_manifest(manifest_path))
    assert "MISSING ppocrv6_tiny_det.onnx" in capsys.readouterr().out


def test_verifier_rejects_an_extra_asset(tmp_path, capsys):
    directory, manifest_path = _staged(tmp_path)
    (directory / "unexpected.bin").write_bytes(b"x")
    assert not verifier.verify_directory(directory, verifier.load_manifest(manifest_path))
    assert "EXTRA unexpected.bin" in capsys.readouterr().out


def test_verifier_rejects_a_wrong_hash(tmp_path, capsys):
    directory, manifest_path = _staged(tmp_path)
    (directory / "ppocrv6_tiny_rec.xml").write_bytes(b"corrupted")
    assert not verifier.verify_directory(directory, verifier.load_manifest(manifest_path))
    out = capsys.readouterr().out
    assert "HASH MISMATCH ppocrv6_tiny_rec.xml" in out
    assert out.count("OK ") == 17  # every other asset still gets a result line


def test_verifier_main_exits_nonzero_on_mismatch(tmp_path):
    directory, manifest_path = _staged(tmp_path)
    args = [str(directory), "--manifest", str(manifest_path)]
    assert verifier.main(args) == 0
    (directory / "ppocrv6_medium_rec.bin").write_bytes(b"bad")
    assert verifier.main(args) == 1
