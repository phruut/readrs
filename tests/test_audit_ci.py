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
        "release",
    ):
        assert "timeout-minutes:" in _job_block(name), name


def test_ci_lint_scope_and_clippy_targets():
    text = _ci()
    assert "ruff check tests benchmarks python scripts" in text
    assert 'python -m pip install "ruff==0.16.3"' in text
    assert "cargo clippy --release --locked --all-targets" in text
    assert "--features openvino-backend --all-targets" in text


def test_ci_trigger_policy_no_schedule_and_smoke_gate():
    text = _ci()
    # No automatic scheduled runs: the schedule trigger is gone entirely.
    assert not re.search(r"^\s+schedule:", text, re.MULTILINE)
    assert "- cron:" not in text
    # Branch pushes run only the cheap smoke gate (no job-level `if:`).
    for name in ("tests", "lint", "version-check"):
        assert not re.search(r"^    if:", _job_block(name), re.MULTILINE), name
    # `rust-only` and `model-assets-check` run only on tag pushes or manual
    # dispatch -- never on branch pushes, PRs, or a schedule.
    tag_or_dispatch = (
        "github.event_name == 'workflow_dispatch' || "
        "(github.event_name == 'push' && github.ref_type == 'tag')"
    )
    for name in ("rust-only", "model-assets-check"):
        block = _job_block(name)
        assert tag_or_dispatch in block, name
        if_line = next(line for line in block.splitlines() if line.strip().startswith("if:"))
        assert "schedule" not in if_line, if_line
    assets = _job_block("model-assets-check")
    assert 'gh release download "$tag"' in assets
    assert "GH_TOKEN: ${{ github.token }}" in assets
    assert "scripts/verify_model_manifest.py models-release" in assets
    assert "python-version: \"3.8\"" in _job_block("python38")
    assert "runs-on: ubuntu-22.04" in _job_block("python38")
    # The download checks stay tag-only.
    assert "startsWith(github.ref, 'refs/tags/v')" in _job_block("download-check")
    assert "startsWith(github.ref, 'refs/tags/v')" in _job_block("ov-download-check")
    # C1: the checkout supplies the manifest, which is the tag source of truth.
    download = _job_block("download-check")
    assert "actions/checkout@" in download
    assert 'json.loads(Path("models/models.json")' in download
    assert "src/lib.rs" not in text and "models-v1" not in text


def test_ci_license_checks_wired_and_release_gate():
    text = _ci()
    # Every wheel job runs the license-notice check; OV jobs keep the runtime
    # check alongside it.
    for name in ("linux", "windows", "macos", "linux-ov", "windows-ov", "macos-ov"):
        assert "scripts/check_wheel_licenses.py dist/*.whl" in _job_block(name), name
    for name in ("linux-ov", "windows-ov", "macos-ov"):
        assert "scripts/check_wheel_runtime.py dist/*.whl" in _job_block(name), name
    # The sdist job verifies notices and rejects model-weight members.
    sdist = _job_block("sdist")
    assert "scripts/check_wheel_licenses.py dist/*.tar.gz" in sdist
    assert r"\.(onnx|xml|bin)$" in sdist
    # The release job is gated on the python38 floor, has a timeout, and
    # re-verifies license notices on the artifacts it attaches.
    release = _job_block("release")
    assert re.search(r"needs:.*python38", release)
    assert "timeout-minutes:" in release
    assert "scripts/check_wheel_licenses.py dist/*.whl dist/*.tar.gz" in release
    # The python38 job derives the expected version from the package
    # (Cargo.toml) instead of asserting a hardcoded release version.
    python38 = _job_block("python38")
    assert "Cargo.toml" in python38 and "EXPECTED_VERSION" in python38
    assert "2.0.1" not in python38
    assert not re.search(r"__version__ == '[0-9]", text)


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
