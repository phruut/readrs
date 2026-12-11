"""CI-gate and OV-weight-marker checks for the audit (C30/C31).

The static checks use only the standard library so they run on a bare wheel
install; the YAML itself is parsed by the release gate. They pin the C31 edits
so a revert is caught by the suite. The OV marker test requires both tiny and
small IR to be present, matching the ``small`` case the shared suite already
exercises.
"""
import os
import re

import pytest

readrs = pytest.importorskip("readrs")

HERE = os.path.dirname(os.path.abspath(__file__))
CI = os.path.join(HERE, "..", ".github", "workflows", "CI.yml")
IR_DIR = os.environ.get("OV_IR_DIR")
BACKENDS = tuple(getattr(readrs, "__backends__", ("ort",)))
HAS_BOTH_IR = bool(IR_DIR) and all(
    os.path.isfile(os.path.join(IR_DIR, size, name))
    for size in ("tiny", "small")
    for name in ("det.xml", "det.bin", "rec.xml", "rec.bin")
)
requires_ov_both = pytest.mark.skipif(
    "ov" not in BACKENDS or not HAS_BOTH_IR,
    reason="needs the OpenVINO backend and tiny+small IR under OV_IR_DIR",
)


def _ci():
    with open(CI, encoding="utf-8") as f:
        return f.read()


def _job_block(name):
    text = _ci()
    match = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z]|\Z)", text, re.MULTILINE | re.DOTALL)
    assert match, f"job {name} not found in CI.yml"
    return match.group(1)


def test_ci_actions_pinned_to_verified_shas():
    lines = [
        re.sub(r"^- ", "", line.strip())
        for line in _ci().splitlines()
        if re.match(r"^(- )?uses: ", line.strip())
    ]
    assert lines, "no uses: entries found"
    for line in lines:
        assert re.search(r"@[0-9a-f]{40} # \S+$", line), line
    artifact_versions = {
        re.search(r"# (v\d+)$", line).group(1)
        for line in lines
        if "actions/upload-artifact@" in line or "actions/download-artifact@" in line
    }
    assert artifact_versions == {"v7"}, artifact_versions


def test_ci_jobs_have_timeouts():
    for name in (
        "linux",
        "windows",
        "macos",
        "sdist",
        "version-check",
        "download-check",
        "ov-download-check",
        "python38",
        "model-assets-check",
    ):
        assert "timeout-minutes:" in _job_block(name), name


def test_ci_lint_scope_and_clippy_targets():
    text = _ci()
    assert "ruff check tests benchmarks python scripts" in text
    assert 'python -m pip install "ruff==0.16.3"' in text
    assert "cargo clippy --release --locked --all-targets" in text
    assert "--features openvino-backend --all-targets" in text


def test_ci_weekly_asset_check_and_python38_floor():
    text = _ci()
    assert re.search(r"schedule:\n(?:.*\n){1,6}?\s*- cron:", text)
    assets = _job_block("model-assets-check")
    assert 'gh release download "$tag"' in assets
    assert "GH_TOKEN: ${{ github.token }}" in assets
    assert "scripts/verify_model_manifest.py models-release" in assets
    assert "python-version: \"3.8\"" in _job_block("python38")
    assert "runs-on: ubuntu-22.04" in _job_block("python38")
    # The download checks stay tag-only; the schedule covers asset hashes.
    assert "startsWith(github.ref, 'refs/tags/v')" in _job_block("download-check")
    assert "startsWith(github.ref, 'refs/tags/v')" in _job_block("ov-download-check")
    # C1: the checkout supplies the manifest, which is the tag source of truth.
    download = _job_block("download-check")
    assert "actions/checkout@" in download
    assert 'json.loads(Path("models/models.json")' in download
    assert "src/lib.rs" not in text and "models-v1" not in text


@requires_ov_both
def test_ov_marker_requires_tiny_and_small_ir():
    with open(os.path.join(HERE, "fixtures", "document.png"), "rb") as f:
        data = f.read()
    for size in ("tiny", "small"):
        engine = readrs.OcrEngine(model_size=size, backend="ov", threads=2)
        cfg = engine.config
        assert cfg["backend"] == "ov"
        assert (cfg["det_source"], cfg["rec_source"]) == ("local", "local")
        result = engine.ocr(data)
        assert result["text"] and result["bounds"], size
