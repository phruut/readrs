"""Release checks for the third-party license notices (audit C7, C34).

These tests check the notice inventory itself, the check script's behavior on
synthetic wheels (including a stripped wheel), and, when real artifacts are
available, that the inventory covers the native binaries actually vendored.

Point the real-artifact test at built files with:
    set READRS_LICENSE_ARTIFACTS=dist\\*.whl;.temp\\audit-2.0.0\\dist-sdist\\*.tar.gz
"""

import glob
import importlib.util
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "THIRD_PARTY_LICENSES.md"
REDRS_LICENSE = ROOT / "LICENSE"
LIC_DIR = ROOT / "licenses"
SCRIPT = ROOT / "scripts" / "check_wheel_licenses.py"

NOTICES = {
    "ONNX Runtime": ("ONNXRuntime-LICENSE.txt", "MIT", "MIT License"),
    "OpenVINO": ("OpenVINO-LICENSE.txt", "Apache-2.0", "Apache License"),
    "oneTBB": ("TBB-LICENSE.txt", "Apache-2.0", "Apache License"),
    "hwloc": ("hwloc-LICENSE.txt", "BSD-3-Clause", "BSD-3-Clause"),
    "PaddleOCR": ("PaddleOCR-LICENSE.txt", "Apache-2.0", "Apache License"),
}
RETRIEVED = "2026-12-10"


def load_script():
    spec = importlib.util.spec_from_file_location("check_wheel_licenses", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_wheel(path, *, ov=False, strip=(), mit_openvino=False):
    """Create a synthetic wheel with the same notice layout as a real one."""
    dist_info = "readrs-2.0.0.dist-info/licenses"
    members = {
        "readrs/__init__.py": b"",
        "readrs/readrs.pyd": b"extension",
    }
    if ov:
        members.update(
            {
                "readrs/openvino.dll": b"ov",
                "readrs/plugins.xml": b"<plugins/>",
                "readrs/tbb12.dll": b"tbb",
            }
        )
    notices = {
        "LICENSE": REDRS_LICENSE.read_bytes(),
        "THIRD_PARTY_LICENSES.md": INDEX.read_bytes(),
    }
    for filename, _, _ in NOTICES.values():
        notices[filename] = (LIC_DIR / filename).read_bytes()
    if mit_openvino:
        notices["OpenVINO-LICENSE.txt"] = b"MIT License\n"
    for name in strip:
        notices.pop(name, None)
    for name, data in notices.items():
        members[f"{dist_info}/{name}"] = data
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def run_script(*paths):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, paths)],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )


def test_inventory_scope_and_upstream_texts():
    index = INDEX.read_text(encoding="utf-8")
    assert "covers the readrs code only" in index
    assert REDRS_LICENSE.read_text(encoding="utf-8").startswith("MIT License")

    for component, (filename, spdx, marker) in NOTICES.items():
        assert component in index, f"{component} missing from the index"
        assert f"`licenses/{filename}`" in index, f"{filename} not indexed"
        text = (LIC_DIR / filename).read_text(encoding="utf-8")
        assert f"# SPDX-License-Identifier: {spdx}" in text
        assert f"# Retrieved: {RETRIEVED}" in text
        assert marker in text, f"{filename} does not contain its upstream text"


def test_index_does_not_label_apache_components_mit():
    text = INDEX.read_text(encoding="utf-8")
    for label in ("OpenVINO", "oneTBB"):
        row = next(line for line in text.splitlines() if label in line)
        assert "Apache-2.0" in row
        assert "MIT" not in row


def test_check_script_passes_on_synthetic_wheels(tmp_path):
    ort = write_wheel(tmp_path / "readrs-ort.whl")
    ov = write_wheel(tmp_path / "readrs-ov.whl", ov=True)
    result = run_script(ort, ov)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "license notices OK" in result.stdout
    assert result.stdout.count("license notices OK") == 2


def test_check_script_fails_on_stripped_wheel(tmp_path):
    stripped = write_wheel(
        tmp_path / "readrs-ov-stripped.whl", ov=True, strip=("THIRD_PARTY_LICENSES.md",)
    )
    result = run_script(stripped)
    assert result.returncode != 0
    assert "THIRD_PARTY_LICENSES.md missing" in result.stdout


def test_check_script_fails_on_missing_ov_notice(tmp_path):
    stripped = write_wheel(
        tmp_path / "readrs-ov-no-tbb.whl", ov=True, strip=("TBB-LICENSE.txt",)
    )
    result = run_script(stripped)
    assert result.returncode != 0
    assert "TBB-LICENSE.txt" in result.stdout


def test_check_script_rejects_mit_labeled_ov_notice(tmp_path):
    mislabeled = write_wheel(tmp_path / "readrs-ov-mit.whl", ov=True, mit_openvino=True)
    result = run_script(mislabeled)
    assert result.returncode != 0
    assert "labeled MIT" in result.stdout


def test_inventory_matches_actual_wheel_contents():
    patterns = os.environ.get("READRS_LICENSE_ARTIFACTS", "")
    paths = [
        p
        for pattern in patterns.split(os.pathsep)
        if pattern
        for p in glob.glob(pattern)
        if p.endswith(".whl")
    ]
    if not paths:
        paths = sorted(str(p) for p in (ROOT / "dist").glob("*.whl"))
    if not paths:
        pytest.skip("no built wheels available; set READRS_LICENSE_ARTIFACTS")

    module = load_script()
    key_to_file = {
        "openvino": "OpenVINO-LICENSE.txt",
        "onetbb": "TBB-LICENSE.txt",
        "hwloc": "hwloc-LICENSE.txt",
    }
    for path in paths:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            bases = {os.path.basename(n).lower() for n in names}
            assert "license" in bases, f"{path}: readrs LICENSE missing"
            assert "third_party_licenses.md" in bases, f"{path}: index missing"
            for key in module.bundled_components(names):
                notice = key_to_file[key]
                assert notice.lower() in bases, f"{path}: {notice} missing for bundled {key}"


def test_sdist_carries_all_notices():
    patterns = os.environ.get("READRS_LICENSE_ARTIFACTS", "")
    paths = [
        p
        for pattern in patterns.split(os.pathsep)
        if pattern
        for p in glob.glob(pattern)
        if p.endswith(".tar.gz")
    ]
    if not paths:
        paths = sorted(str(p) for p in (ROOT / "dist").glob("*.tar.gz"))
    if not paths:
        pytest.skip("no built sdist available; set READRS_LICENSE_ARTIFACTS")
    for path in paths:
        with tarfile.open(path) as tf:
            names = tf.getnames()
            bases = {os.path.basename(n).lower() for n in names}
            assert "license" in bases
            assert "third_party_licenses.md" in bases
            for filename, _, _ in NOTICES.values():
                assert filename.lower() in bases, f"{path}: {filename} missing"
            weights = [n for n in names if n.lower().endswith((".onnx", ".xml", ".bin"))]
            assert not weights, f"{path}: sdist contains model weights: {weights}"
