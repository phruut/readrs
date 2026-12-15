# Development

Pipeline internals, building from source, tests, and benchmarks. For measured
optimization history see [performance.md](performance.md).

## How it works

The pipeline faithfully mirrors PaddleOCR's lightweight path:

1. **Detection**: resize (min-side 736, cap the longer side at
   `det_max_side` = 1600 by default vs PaddleOCR's 4000, round to x32),
   normalize (BGR mean/std), run the DB detector. Lower detector resolution
   reduces work but can miss small text; recognition crops come from the
   working image (the resized image when `resize=True`), and returned bounds
   map back to the original input.
2. **DB post-process**: threshold 0.2 (configurable via `det_thresh`),
   connected components, `minAreaRect`, box score `>= det_box_thresh`,
   `unclip` ratio 1.4, rescale to source coordinates.
3. **Sort** boxes top-to-bottom / left-to-right; **crop** each via perspective
   warp.
4. **Recognition**: resize each crop to H=48, normalize, batch, run the CTC
   recognizer (6,906 output classes for tiny, 18,710 for small), greedy CTC
   decode.
5. **Reconstruct** reading-order text with dynamic column/line detection.

A one-time local comparison measured detection matching PaddlePaddle at
**96 % IoU>0.5** with **0.93 character-level similarity** on the recognized
text. The artifacts of that comparison are not kept in this repository, so
treat the numbers as unverified; the residual difference was ONNX Runtime vs
PaddlePaddle floating-point numerics, not the algorithm.

The PP-OCRv6 ONNX models are exported with `paddle2onnx`. The OpenVINO wheel's
IR weights are converted from those same files with the pinned OpenVINO
version (see the `Models` workflow), so both runtimes read equivalent
weights.

## Building from source

```bash
pip install maturin
maturin develop --release      # build + install into the current environment
# or
maturin build --release        # produce a wheel in target/wheels/
```

Add `--features bundled-tiny,python,pyo3/extension-module` (or
`bundled-small`, `bundled-medium`, or `bundled-all` in place of `bundled-tiny`)
to embed weights. A command that passes `--features` replaces the
`pyproject.toml` list, so repeat `python,pyo3/extension-module` or the wheel has
no bindings. Bundled features require `ort-backend`: the
OpenVINO backend uses IR files and cannot embed ONNX weights. The default wheel
bundles nothing (code-only; sizes download on first use, see the README).
Bundled builds need a git clone: the release source archive leaves out the
`.onnx` weights and keeps only the small character dictionaries. `build.rs` now
fails early with a tailored message if a bundled feature is enabled without
`ort-backend`, or if `models/{size}/det.onnx`/`rec.onnx` are missing (the sdist
case); the message tells you to use a git clone or disable `bundled-*` and
download weights at runtime.

Requires Rust 1.92 or newer (`ort`/`ort-sys` 2.0.0-rc.15 require it). ONNX
Runtime is fetched automatically by the `ort` crate at build time and bundled
into the wheel (statically linked into the extension on Windows).

The default crate is a pure Rust library. `cargo build --release`,
`cargo test --release`,
`cargo clippy --release --locked --all-targets -- -D warnings`,
`cargo doc --no-deps` and
`cargo run --example ocr -- tests/fixtures/document.png` run without Python. The
Python extension is opt-in with the `python` feature; `pyproject.toml` enables
it for `maturin`.

### Building the OpenVINO wheel

The OpenVINO wheel ships under a separate distribution name
(`readrs-openvino`) with `backend="ov"`, so both wheels can coexist as
release assets. It is built with `--no-default-features` (which drops the
`ort-backend` default) and
`--features openvino-backend,python,pyo3/extension-module`, with the OpenVINO
native libs available at build time. The `python` and `pyo3/extension-module`
features must be repeated on the command line: maturin ignores
`pyproject.toml`'s feature list when `--features` is passed.

```bash
# one-time: pip install "openvino==2026.4.1" libclang  (OV_VERSION pin in CI)
# Linux/macOS (bash): point the build and bindgen at the pip-installed libs
export OV_LIB_DIR=$(python -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['purelib'], 'openvino', 'libs'))")
export LIBCLANG_PATH=$(python -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['purelib'], 'clang', 'native'))")
# Windows PowerShell equivalents:
#   $env:OV_LIB_DIR = python -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['purelib'], 'openvino', 'libs'))"
#   $env:LIBCLANG_PATH = python -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['purelib'], 'clang', 'native'))"

# rename the distribution with the same sed -i.bak form CI uses, then drop the backup
sed -i.bak 's/^name = "readrs"$/name = "readrs-openvino"/' pyproject.toml
rm -f pyproject.toml.bak
# Windows PowerShell equivalent:
#   (Get-Content pyproject.toml) -replace '^name = "readrs"$', 'name = "readrs-openvino"' | Set-Content pyproject.toml

maturin build --release --locked --no-default-features --features openvino-backend,python,pyo3/extension-module
```

CI verifies the rename before building and removes the `.bak` file. On Linux it
also symlinks the versioned `libopenvino*.so` files to `libopenvino.so` and
`libopenvino_c.so` so `openvino-sys` can find them, and sets `LD_LIBRARY_PATH` to
`OV_LIB_DIR`; macOS uses the equivalent `.dylib` symlinks. On Windows the linker
finds `openvino.lib` via `PATH`, which CI adds alongside `OV_LIB_DIR` for
`build.rs` vendoring. A local build with both backends enabled must repeat these
steps; released wheels carry exactly one runtime.

For macOS OV builds, `otool` must be on `PATH`: a missing or failing `otool -L`
is now a fatal build error, because the `@rpath`/`@loader_path` vendoring proof
cannot be downgraded to a warning. The pinned `openvino==2026.4.1` macOS arm64
wheel ships its CPU plugin as `libopenvino_arm_cpu_plugin.so` (an ELF-style
suffix, not `.dylib`), which is what staging and the wheel-runtime check look
for. A green `macos-ov` run remains a release gate; it has not been run locally
in this worktree.

`build.rs` vendors the CPU-only OpenVINO runtime into the wheel, so the result
installs anywhere with no extra setup. IR weights are converted from the
`.onnx` files with the same pinned OpenVINO (`ov.convert_model` +
`ov.save_model`) and resolve from `OV_IR_DIR`/`model_dir`, cache, or release
download. Enabling both `ort-backend` and `openvino-backend` is possible for
local A/B builds; released wheels carry exactly one runtime.

## Tests

```bash
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo clippy --release --locked --features python,pyo3/extension-module --all-targets -- -D warnings
cargo test --release --locked          # Rust unit tests (geometry, resize, CTC)
# Windows PowerShell rustdoc gate:
#   $env:RUSTDOCFLAGS='-D warnings'; cargo doc --no-deps --locked
uv run --no-sync ruff check tests benchmarks python scripts
maturin develop --release              # then the Python integration tests:
python -m pytest tests -q
```

The `slow`-marked latency smoke test is excluded from CI. Run it manually with
`python -m pytest tests -q -m slow`.

For the OpenVINO feature set, set `OV_LIB_DIR`/`LIBCLANG_PATH` as above and run
the same gates with `--no-default-features --features openvino-backend`, for
example `cargo test --release --locked --no-default-features --features
openvino-backend` and the matching `cargo clippy ... --all-targets -- -D
warnings`.

`tests/build_support.rs` includes the build-script helpers from
`build-support/` by path, so the Mach-O rewrite/strip tests run with
`cargo test` (Cargo never compiles a build script's own tests). The staging
helpers also have tests through this target: same-length runtime files are
overwritten, stale versioned files are pruned, `plugins.xml` is written and
reused when identical, and both bundled-feature guard messages are checked.

The tests cover geometry equivalence, fused resize/padding, recognition caps,
known text, both small models, batch ordering and transforms, buffer reuse,
concurrent calls, error recovery, CPU affinity/budgets, detection knobs, and
preprocessing. CI also installs and runs the suite against each built wheel
(per platform, code-only and OpenVINO variants) before publishing. Install
`pytest`, `pillow`, and `numpy` for the Python suite.

The small bundled test corpus is not a comprehensive OCR accuracy benchmark.

## Benchmarks

Harnesses live in `benchmarks/` (`cpu_latency.py`, `batch_latency.py`, plus
graph and memory probes) and raw results land in `benchmarks/results/`. They
are the intended tool for judging overrides on a new CPU architecture; see
[api.md](api.md#environment-overrides) for the knobs. `scripts/convert_ir.py`
converts ONNX weights to OpenVINO IR for local OV testing (CI uses the same
script for its IR assets).
