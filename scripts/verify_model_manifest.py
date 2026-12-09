"""Verify staged or published model assets against models/models.json.

Usage:
    python scripts/verify_model_manifest.py staged
    python scripts/verify_model_manifest.py --base-url \
        https://github.com/phruut/readrs/releases/download

The directory form also fails on files that are not named in the manifest, so
the staged set and the manifest can never drift apart. Every asset gets one
result line; any missing, extra, wrong-size or wrong-hash asset exits nonzero.
"""

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "models" / "models.json"
MAX_READ = 256 * 1024 * 1024


def load_manifest(path):
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not manifest.get("tag"):
        raise ValueError(f"{path}: empty tag")
    if not isinstance(manifest.get("assets"), dict) or not manifest["assets"]:
        raise ValueError(f"{path}: missing assets")
    for name, meta in manifest["assets"].items():
        if len(meta.get("sha256", "")) != 64 or meta["bytes"] <= 0:
            raise ValueError(f"{path}: invalid metadata for {name}")
    return manifest


def check_asset(name, meta, read):
    """Return True if one read asset matches its manifest entry."""
    try:
        data = read(name)
    except (OSError, urllib.error.URLError) as exc:
        print(f"ERROR {name}: {exc}")
        return False
    actual = hashlib.sha256(data).hexdigest()
    if actual != meta["sha256"]:
        print(f"HASH MISMATCH {name}: expected {meta['sha256']}, got {actual}")
        return False
    if len(data) != meta["bytes"]:
        print(f"SIZE MISMATCH {name}: expected {meta['bytes']}, got {len(data)}")
        return False
    print(f"OK {name} ({len(data)} bytes)")
    return True


def verify_directory(directory, manifest):
    """Verify a staged directory, including the absence of extra files."""
    ok = True
    for name, meta in manifest["assets"].items():
        if not (directory / name).is_file():
            print(f"MISSING {name}")
            ok = False
            continue
        ok = check_asset(name, meta, lambda asset: (directory / asset).read_bytes()) and ok
    extra = sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.name not in manifest["assets"]
    )
    for name in extra:
        print(f"EXTRA {name}")
        ok = False
    return ok


def verify_release(base_url, manifest):
    """Download and verify every asset from a release base URL."""
    tag = manifest["tag"]
    base = base_url.rstrip("/")
    limit = max(meta["bytes"] for meta in manifest["assets"].values()) + 1

    def read(asset):
        url = f"{base}/{tag}/{asset}"
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read(min(limit, MAX_READ))

    ok = True
    for name, meta in manifest["assets"].items():
        ok = check_asset(name, meta, read) and ok
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="staged asset directory")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--base-url", help="release base URL to verify instead of a directory")
    args = parser.parse_args(argv)
    if args.directory is None and args.base_url is None:
        parser.error("provide a directory or --base-url")

    try:
        manifest = load_manifest(args.manifest)
    except (OSError, ValueError) as exc:
        print(f"MANIFEST ERROR: {exc}")
        return 1

    if args.base_url:
        ok = verify_release(args.base_url, manifest)
        source = f"{args.base_url.rstrip('/')}/{manifest['tag']}"
    else:
        if not args.directory.is_dir():
            print(f"DIRECTORY ERROR: {args.directory} is not a directory")
            return 1
        ok = verify_directory(args.directory, manifest)
        source = str(args.directory)

    print(
        f"{'PASS' if ok else 'FAIL'}: {len(manifest['assets'])} assets "
        f"checked against {source}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
