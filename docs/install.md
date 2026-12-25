# Install

readrs is published on PyPI as two distributions, `readrs` (ONNX Runtime) and
`readrs-openvino` (OpenVINO), with prebuilt wheels and an sdist. Each GitHub
release also attaches the wheels. The model weights live in a separate pinned
release, `models-v1`, and download on first use. `models-v1` is immutable; see
[Models release policy](#models-release-policy).

## Pick a wheel

Two distributions are built from the same code:

| wheel | runtime | download | platforms |
|---|---|---|---|
| `readrs-<version>-...whl` | ONNX Runtime | about 9 MB | Linux x86-64, Linux arm64, Windows x64, macOS arm64 |
| `readrs_openvino-<version>-...whl` | OpenVINO | about 20 MB (65 MB installed) | Linux x86-64, Windows x64, macOS arm64 |

Both need a 64-bit CPU. The ONNX Runtime wheel is the default: it has the
smallest download and works on every listed platform. The OpenVINO wheel
bundles the OpenVINO CPU runtime; pick it if you want to test lower latency on
your CPU. It is not faster on every CPU.

Platform coverage:

| platform | ONNX Runtime | OpenVINO | notes |
|---|---|---|---|
| Linux x86-64 | yes | yes | glibc 2.34+ (`manylinux_2_34`) |
| Linux arm64 | yes | no | glibc 2.28+ (`manylinux_2_28`); no PyPI OpenVINO wheel |
| Windows x64 | yes | yes | |
| macOS arm64 | yes | yes | Apple silicon |
| macOS x86-64 | no | no | |
| Windows arm64 | no | no | |

The `manylinux` tags are glibc floors: the x86-64 wheel needs glibc 2.34 or
newer, and the arm64 wheel needs 2.28 or newer.

On Windows, the OpenVINO wheel's native DLLs import `MSVCP140.dll` and
`VCRUNTIME140*.dll`. CPython supplies `vcruntime140` but not `msvcp140`, so a
clean machine may need the Visual C++ 2015-2022 redistributable installed
first. This has not been checked on a clean Windows machine in this repository;
treat the Windows OV wheel as needing that prerequisite until a clean-machine
result is recorded.

## Install

```bash
pip install readrs
# or the OpenVINO backend:
pip install readrs-openvino
```

`uv pip install` works too. The wheels are version-pinned on PyPI; prebuilt
wheels are also attached to the [releases page](https://github.com/phruut/readrs/releases)
if you prefer a file:

```bash
uv pip install <wheel-file>
# or
pip install <wheel-file>
```

Both wheels are self-contained: no `onnxruntime` or `openvino` Python package,
no `PATH` setup, no second install. ONNX Runtime is statically linked into the
extension. The OpenVINO wheel carries its own CPU runtime beside the extension.
The MIT license covers the readrs code; bundled runtimes and model weights have
their own terms. See `THIRD_PARTY_LICENSES.md` for the notices.

**Install exactly one readrs wheel per environment.** Both distributions ship
the same `readrs` package, so installing the other wheel overwrites the
extension and uninstalling either can break the installation. Uninstall one
before installing the other.

## Which backend runs

The wheel decides the default. The ONNX Runtime wheel runs ONNX Runtime; the
OpenVINO wheel runs OpenVINO. `readrs.__backends__` lists the runtimes a build
contains. A local build with both can choose with `OcrEngine(backend="ov")`; a
wheel built with one backend rejects the other with a clear error.
`engine.config["backend"]` reports the runtime in use.

## ONNX Runtime vs OpenVINO

Local A/B probes measured OpenVINO 20-70% faster end to end on the `small` and
`medium` models (`tiny` roughly tied). The difference comes with minor numeric
drift: about 1 px box shifts and occasional character flips on fragile lines,
the same kind of difference seen between ONNX Runtime and PaddlePaddle.
Labeled-corpus recall was unchanged in those probes.

These OpenVINO numbers are unverified in this repository: the raw probes were
not kept, and the committed benchmark harnesses run ONNX Runtime only. Treat the
range as a direction, not a guarantee. Run `benchmarks/cpu_latency.py` on your
own CPU before choosing.

OpenVINO recognition compiles one static model per active width bucket
(64/96/128/192/320/640/960/1280/1600/2240/3200 px; 256 and mid buckets were
measured and left out — see [performance.md](performance.md)). Only buckets
at or above the resolved `rec_min_width` compile: tiny (64) compiles all
eleven, small (96) compiles ten (never the unreachable 64), and medium (320,
the default) still compiles only the seven wide buckets. Set
`rec_min_width=320` on any size to restore the seven-bucket floor exactly.
`engine.config["rec_buckets"]` reports the active compiled count. Padding
sits on the right and CTC ignores trailing blanks, but narrower padding
changes context: clean short crops read identically, while a few fragile
glyphs on dense pages can flip — validate your documents if that matters.

The OpenVINO CPU plugin may select bfloat16 compute by default on supporting
hardware. That precision default, not bucket padding, is the main reason
OpenVINO text and confidences drift from the ONNX Runtime FP32 path.

Set `OV_CACHE_DIR` to a directory to cache compiled-model blobs on disk and
skip most recompilation on later starts (measured: tiny warm init about
half the cold time). Unset (the default) writes nothing. Blobs are keyed by
model, OpenVINO version, and compile properties, so upgrades and weight
changes recompile automatically and orphaned blobs just sit there until you
delete the directory; changing thread/stream settings can add fresh entries.
Budget roughly 28 MB for tiny and 115 MB more per additional size on disk,
and delete the directory to reclaim or reset it. An unusable path (for
example a regular file) warns and disables the cache instead of failing.

The ONNX Runtime build links ONNX Runtime 1.31.0. `readrs.__runtime_build__`
reports the linked runtime.

## Models and offline use

The code-only wheel downloads a model size on first use and caches it. Official
downloads and cache hits are checked against a pinned SHA-256 before use, and
each asset body is capped at 160 MiB. A custom `READRS_RELEASE_BASE` mirror must
serve the official assets byte-for-byte; put custom weights in `model_dir`
instead. Local `model_dir` files are trusted by design (no SHA-256 check) and
never rewritten; a broken local file must be fixed or removed, not silently
replaced by bundled or cached weights. The OpenVINO backend loads the verified
download/cache bytes rather than re-reading the cache path; local `OV_IR_DIR`
files keep the same trusted-by-design status.

To stay fully offline, put the files in a local folder and pass `model_dir`, or
set `READRS_MODEL_DIR`.

ONNX layout:

```
{model_dir}/{tiny,small,medium}/det.onnx
{model_dir}/{tiny,small,medium}/rec.onnx
```

For custom ONNX weights, the ONNX Runtime backend expects the PP-OCR tensor
contract: one input named `x` and one output named `fetch_name_0` per model.
A custom export with exactly one unambiguous input/output name also works;
the names are read from the ONNX Runtime session when the engine is created.
Multiple differently named tensors without the contract names fail at
construction with the observed names. The OpenVINO backend uses IR files and
addresses model inputs by index, so tensor names do not apply there.

OpenVINO layout:

```
{model_dir}/{tiny,small,medium}/det.xml
{model_dir}/{tiny,small,medium}/det.bin
{model_dir}/{tiny,small,medium}/rec.xml
{model_dir}/{tiny,small,medium}/rec.bin
```

An optional `char_dict.json` in a size folder replaces the built-in character
dictionary for that size. Local files win over bundled, cached and downloaded
weights. For OpenVINO, an explicit `model_dir` beats `OV_IR_DIR`, which beats
`READRS_MODEL_DIR`.

The default cache is `.../readrs/v<version>` under the OS cache folder.
`cache_dir` or `READRS_CACHE_DIR` changes the root; an override is unversioned
so upgrades reuse the files. `engine.config` reports `det_source` and
`rec_source` (`local`, `bundled`, `cached` or `downloaded`), the resolved
`model_dir`, and the resolved `cache_dir`.

### Models release policy

`models-v1` is immutable: every released wheel verifies downloads against the
SHA-256 table compiled into that wheel, so replacing an asset would break every
existing wheel until a new library release ships a new table. Any weight change
goes to a new tag (`models-v2`, then `models-v3`, ...): update the tag and all
asset hashes in the same commit, publish the assets, then release a library
version that carries the new manifest. Publish IR from Ubuntu with the pinned
OpenVINO version (2026.4.1); Windows-local conversions produce different XML
bytes (CRLF and edge ordering) and do not match the published hashes.

Bundled weights are **ONNX Runtime only**: `bundled-*` requires the
`ort-backend` feature, and the OpenVINO backend uses IR files instead. To embed
weights, build with `--features bundled-tiny`, `bundled-small`,
`bundled-medium` or `bundled-all` from a git clone. The release source archive
(sdist) includes only the character dictionaries and leaves out the `.onnx`
weights, so a bundled build from the sdist fails; a git clone is required. See
[development.md](development.md#building-from-source).

## Upgrading from faster-paddle

2.0 renames the Python distribution and module to `readrs`. The old
`faster_paddle` import no longer works. The environment variables are now
`READRS_MODEL_DIR`, `READRS_CACHE_DIR` and `READRS_RELEASE_BASE`; the old
`FASTER_PADDLE_*` names are ignored. The cache moved from
`.../faster_paddle/` to `.../readrs/`, so the first run downloads the weights
again unless you pass `model_dir`. Wheels from 1.x remain available on their
release pages under their old names.
