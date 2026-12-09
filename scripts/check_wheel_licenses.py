#!/usr/bin/env python3
"""Verify that built readrs artifacts carry the third-party license notices.

This is the release-proof companion to THIRD_PARTY_LICENSES.md. It checks the
actual archive members with zipfile/tarfile, not a successful build log:

  * every wheel contains the readrs MIT LICENSE and THIRD_PARTY_LICENSES.md;
  * the ORT wheel contains the ONNX Runtime MIT text;
  * the OV wheel contains the OpenVINO and oneTBB Apache-2.0 texts, plus the
    hwloc text when a hwloc binary is present, and those Apache notices are
    not labeled MIT;
  * the sdist contains the index and every full upstream license text.

Usage: python scripts/check_wheel_licenses.py dist/*.whl dist/*.tar.gz
Exits 0 on success, 1 with a clear ::error:: line on the first failing artifact.
"""

import glob
import os
import re
import sys
import tarfile
import zipfile

INDEX = "THIRD_PARTY_LICENSES.md"
REDRS_LICENSE = "LICENSE"
NOTICES = {
    "onnxruntime": "ONNXRuntime-LICENSE.txt",
    "openvino": "OpenVINO-LICENSE.txt",
    "onetbb": "TBB-LICENSE.txt",
    "hwloc": "hwloc-LICENSE.txt",
    "paddleocr": "PaddleOCR-LICENSE.txt",
}
# Apache-2.0 components must never be described as MIT in the index or in the
# full text shipped in the OV wheel.
APACHE_KEYS = ("openvino", "onetbb")

# Vendored binaries inside the package directory, used to tie a notice to the
# component that is actually shipped (C7: inventory matches wheel contents).
BINARY_PATTERNS = {
    "openvino": re.compile(r"^readrs/(?:lib)?openvino[^/]*$", re.IGNORECASE),
    "onetbb": re.compile(r"^readrs/(?:lib)?tbb[^/]*$", re.IGNORECASE),
    "hwloc": re.compile(r"^readrs/(?:lib)?hwloc[^/]*$", re.IGNORECASE),
}
PLUGINS_XML = re.compile(r"^readrs/plugins\.xml$", re.IGNORECASE)


def bundled_components(names):
    """Return the set of notice keys whose native binary is present in a wheel."""
    found = set()
    for name in names:
        for key, pattern in BINARY_PATTERNS.items():
            if pattern.match(name):
                found.add(key)
    if any(PLUGINS_XML.match(name) for name in names):
        found.add("openvino")
    return found


def is_ov_wheel(names):
    return "openvino" in bundled_components(names)


def _basenames(names):
    return {os.path.basename(name).lower(): name for name in names}


def _find(base, wanted):
    return base.get(wanted.lower())


def _check_index(index_bytes, problems):
    """The OV/oneTBB rows must state Apache-2.0 and must not claim MIT."""
    if index_bytes is None:
        return
    text = index_bytes.decode("utf-8", "replace")
    for key in APACHE_KEYS:
        label = "oneTBB" if key == "onetbb" else "OpenVINO"
        rows = [line for line in text.splitlines() if label in line]
        if not rows:
            problems.append(f"{INDEX} has no {label} entry")
            continue
        row = rows[0]
        if "Apache-2.0" not in row:
            problems.append(f"{INDEX} {label} entry does not state Apache-2.0")
        if re.search(r"\bMIT\b", row):
            problems.append(f"{INDEX} labels {label} as MIT")


def _check_text(key, content, problems):
    if content is None:
        problems.append(f"missing {NOTICES[key]} notice")
        return
    text = content.decode("utf-8", "replace")
    if key in APACHE_KEYS:
        if "Apache License" not in text:
            problems.append(f"{NOTICES[key]} does not contain the Apache-2.0 text")
        if "MIT License" in text:
            problems.append(f"{NOTICES[key]} is labeled MIT")


def check_wheel(path):
    """Return a list of problems for one wheel (empty list means it passes)."""
    problems = []
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        base = _basenames(names)

        def read(member):
            return zf.read(member)

        if _find(base, REDRS_LICENSE) is None:
            problems.append("readrs LICENSE missing")
        index_member = _find(base, INDEX)
        if index_member is None:
            problems.append(f"{INDEX} missing")
        _check_index(read(index_member) if index_member else None, problems)

        components = bundled_components(names)
        required = {"onnxruntime"} if not is_ov_wheel(names) else set(components)
        required.update(key for key in components if key in NOTICES)
        if is_ov_wheel(names):
            required.update(("openvino", "onetbb"))
        for key in sorted(required):
            member = _find(base, NOTICES[key])
            _check_text(key, read(member) if member else None, problems)
    return problems


def check_sdist(path):
    """Return a list of problems for one source distribution."""
    problems = []
    with tarfile.open(path) as tf:
        names = tf.getnames()
        base = _basenames(names)

        def read(member):
            f = tf.extractfile(member)
            return f.read() if f else None

        if _find(base, REDRS_LICENSE) is None:
            problems.append("readrs LICENSE missing")
        index_member = _find(base, INDEX)
        if index_member is None:
            problems.append(f"{INDEX} missing")
        _check_index(read(index_member) if index_member else None, problems)
        for key, filename in NOTICES.items():
            member = _find(base, filename)
            if member is None:
                problems.append(f"missing {filename} notice")
            else:
                _check_text(key, read(member), problems)
    return problems


def main(argv):
    paths = [p for arg in argv for p in glob.glob(arg)]
    if not paths:
        print("::error::no wheel or sdist matched the given arguments")
        return 1
    failed = False
    for path in paths:
        tag = os.path.basename(path)
        if path.endswith(".whl"):
            problems = check_wheel(path)
            kind = "wheel"
        elif path.endswith(".tar.gz"):
            problems = check_sdist(path)
            kind = "sdist"
        else:
            print(f"::error::{tag}: unsupported archive type")
            failed = True
            continue
        if problems:
            failed = True
            print(f"::error::{kind} {tag}: " + "; ".join(problems))
        else:
            print(f"license notices OK: {kind} {tag}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
