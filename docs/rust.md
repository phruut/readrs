# Rust API

The `readrs` crate exposes the OCR engine directly. The Python wheel is the same
engine behind a PyO3 binding; neither requires Python packages for inference.

## Install

The crate requires Rust 1.92 or newer (`ort`/`ort-sys` 2.0.0-rc.15 require
it; `src/api.rs` also uses `slice::as_chunks`).

The crate is not published on crates.io yet (`2.0.0` was the first Rust
release; nothing since has changed that). Add the repository as a git
dependency pinned to the current release tag, or as a path dependency:

```toml
readrs = { git = "https://github.com/phruut/readrs", tag = "v2.1.0" }
```

Or run the example from a checkout:

```bash
cargo run --example ocr -- tests/fixtures/document.png
```

The default `ort-backend` build downloads the ONNX Runtime binaries at build
time through `download-binaries`. An offline builder must provide a local
runtime and set `ORT_LIB_LOCATION` to its library directory. The first engine
construction then downloads the default tiny model once unless local weights
are configured. To stay offline for both, run the repository example with local
weights:

```bash
READRS_MODEL_DIR=models cargo run --example ocr -- tests/fixtures/document.png
```

## Quick start

```rust
use readrs::{Engine, EngineOptions, ModelSize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut options = EngineOptions::default();
    options.model_size = ModelSize::Tiny;

    let engine = Engine::new(options)?;
    let bytes = std::fs::read("page.jpg")?;
    let output = engine.ocr_bytes(&bytes)?;

    println!("{}", output.text);
    for line in &output.lines {
        println!("{} {:?} {:.3}", line.text, line.bounds, line.confidence);
    }
    Ok(())
}
```

`EngineOptions` is `non_exhaustive`, so construct it with `Default` and set the
fields you need. The default model size is tiny and the default backend is the
one compiled into the build.

## Engine

`Engine` owns the loaded detector, recognizer and worker pools. Create one and
reuse it:

```rust
let engine = Engine::new(options)?;
let first = engine.ocr(image)?;
let second = engine.ocr(other_image)?;
```

The engine is `Send` and `Sync`. Calls on one engine are serialized; separate
engines can run in parallel. Share one with `Arc<Engine>`:

```rust
use std::sync::Arc;

let bytes = std::fs::read("page.jpg")?;
let engine = Arc::new(Engine::new(options)?);
let worker = Arc::clone(&engine);
std::thread::spawn(move || worker.ocr_bytes(&bytes));
```

`std::thread::spawn` needs a `'static` closure, so the owned bytes move into
it. If the worker needs a borrowed `ImageView`, use `std::thread::scope`.

| Method | Returns |
|---|---|
| `Engine::new(options)` | `Result<Engine, OcrError>` |
| `ocr(image)` | `Result<OcrOutput, OcrError>` |
| `ocr_bytes(bytes)` | `Result<OcrOutput, OcrError>` |
| `ocr_batch(images, options)` | `Result<Vec<OcrOutput>, OcrError>` |
| `detect(image)` | `Result<Vec<[i32; 4]>, OcrError>` |
| `recognize(crops)` | `Result<Vec<RecognizedText>, OcrError>` |
| `prepare(image, options)` | `Result<PreparedImage, OcrError>` |

`ocr` and `ocr_bytes` run without optional preprocessing. `ocr_bytes` decodes
JPEG, PNG, WebP, BMP, TIFF and GIF and applies EXIF, WebP and TIFF orientation
tags, so phone photos read upright. `detect` and `recognize` also run on the raw
pixels. To preprocess first, use `prepare` and pass `prepared.view()` to
`ocr`/`detect`.

## EngineOptions

| Field | Default | Meaning |
|---|---|---|
| `model_size` | `ModelSize::Tiny` | `Tiny`, `Small` or `Medium` for both stages |
| `det_model_size` | `None` | Detection size; falls back to `model_size` |
| `rec_model_size` | `None` | Recognition size; falls back to `model_size` |
| `backend` | `Backend::Default` | `Default`, `Ort` or `OpenVino` |
| `threads` | `None` | Total CPU budget; physical cores by default |
| `rec_batch` | `None` | Recognition batch cap |
| `det_max_side` | `None` | Detector longer-side cap (32-8192 when positive; `<= 0` restores 4000) |
| `det_min_side` | `None` | Detector minimum short side |
| `rec_min_width` | `None` | Recognition padding floor; on OpenVINO only buckets at or above the resolved floor compile (see [install.md](install.md)) |
| `det_thresh` | `None` | Detection probability-map threshold |
| `det_box_thresh` | `None` | Detection box-score threshold |
| `det_unclip_ratio` | `None` | Detection unclip expansion ratio |
| `det_max_candidates` | `None` | Detection component cap before scoring |
| `text_score` | `None` | Drop OCR reads below this confidence |
| `det_use_dilation` | `None` | Dilate the detection mask before components |
| `model_dir` | `None` | Local weights directory |
| `cache_dir` | `None` | Download cache root |

`None` means the engine default or the matching `OCR_*` override where one
exists. `model_dir` reads `READRS_MODEL_DIR`, `cache_dir` reads
`READRS_CACHE_DIR`, and `model_size` and `backend` have no environment
override.

## Images

`ImageView` borrows pixels supplied by the caller:

```rust
use readrs::{ImageView, PixelFormat};

let image = ImageView {
    data: rgb_bytes,
    width,
    height,
    stride: width * 3,
    format: PixelFormat::Rgb8,
};
let output = engine.ocr(image)?;
```

`stride` is the number of bytes between the starts of consecutive rows. A row
needs at least `width * channels` bytes; extra padding is skipped. Supported
formats are `Rgb8`, `Bgr8`, `Rgba8`, `Bgra8` and `Gray8`. `Bgr8` pixels are
swapped to RGB, alpha is dropped and gray is expanded to RGB. A zero width or
height, a short buffer, or a stride below the row width returns
`OcrError::InvalidArgument`.

`ocr_batch` takes `&[ImageView]` plus `BatchOptions`:

```rust
use readrs::{BatchOptions, PreprocessOptions};

let results = engine.ocr_batch(
    &images,
    BatchOptions {
        batch_size: 4,
        preprocess: PreprocessOptions::default(),
    },
)?;
```

`BatchOptions::default()` uses `batch_size: 4` and no preprocessing.
`batch_size` must be positive. Preprocessing flags are `resize`, `denoise`,
`deskew` and `binarize`, in that execution order.

## Results

```rust
let output = engine.ocr(image)?;
println!("{}", output.text);
println!("{}", output.structured_text);
for line in output.lines {
    println!("{} {} {:?}", line.index, line.text, line.bounds);
}
```

`OcrOutput`, `OcrLine`, `RecognizedText`, `PreparedImage` and `OcrError` are
`#[non_exhaustive]`: read their fields, do not construct them with struct
literals or match `OcrError` exhaustively. `EngineOptions`, `BatchOptions` and
`PreprocessOptions` stay exhaustive, so the struct-literal examples above and
below remain valid.

`OcrOutput.lines` is in detector order. `line.index` is the detector index for
this call. `line.bounds` is `[left, top, right, bottom]` in the coordinates of
the `ImageView` passed in; internal detection resizing maps back to that view.
`text` is reconstructed reading order; `structured_text` preserves columns and
indentation. Empty reads stay in `lines`, as they do in the Python bounds map.

`recognize` returns `RecognizedText { text, confidence }` in input order and
does not apply `text_score` filtering.

`prepare` returns a `PreparedImage`:

```rust
use readrs::PreprocessOptions;

let prepared = engine.prepare(
    image,
    PreprocessOptions {
        binarize: true,
        ..Default::default()
    },
)?;
std::fs::write("prepared.png", prepared.to_png()?)?;
let output = engine.ocr(prepared.view())?;
```

`PreparedImage` exposes `width()`, `height()`, `rgb()`, `into_rgb()`, `view()`
and `to_png()`. PNG output is grayscale when every channel is equal, otherwise
RGB.

`prepare` does not return the transform. When you OCR `prepared.view()`, its
bounds are in the prepared image's coordinates, not the source image's. Call
`ocr` on the original view when you need source coordinates.

## Models

Resolution order for ONNX weights:

1. `model_dir` argument
2. `READRS_MODEL_DIR`
3. weights embedded with `bundled-*`
4. cache hit
5. one-time download from the pinned GitHub release

The cache root is the `cache_dir` argument, then `READRS_CACHE_DIR`, then the OS
cache under `readrs/v<version>`. Downloads and cache hits are checked against the
SHA-256 table in `models/models.json`. The local layout is:

```text
{model_dir}/{size}/det.onnx
{model_dir}/{size}/rec.onnx
{model_dir}/{size}/char_dict.json   # optional
```

The OpenVINO backend reads IR files from the same layout:

```text
{model_dir}/{size}/det.xml
{model_dir}/{size}/det.bin
{model_dir}/{size}/rec.xml
{model_dir}/{size}/rec.bin
```

For OpenVINO, the resolution order is the constructor `model_dir`, then
`OV_IR_DIR`, then `READRS_MODEL_DIR`, then cache/download.

The crates.io package contains no `.onnx` or IR weights. A default install
downloads the tiny model once, or the caller sets `model_dir`/`READRS_MODEL_DIR`
for an offline install. Bundled weights are built from a git clone with
`bundled-tiny`, `bundled-small`, `bundled-medium` or `bundled-all`; the source
archive does not carry the weights.

Runtime libraries depend on the backend. ONNX Runtime is statically linked
into the binary (the `ort-backend` build downloads its binaries at build
time; an offline builder points `ORT_LIB_LOCATION` at a local copy, which is
still linked in), so a Rust binary using the default backend needs no
separate runtime install. The released OpenVINO wheel vendors its runtime
beside the extension module. Only a custom local OpenVINO build — linking
this crate against a system or pip-installed OpenVINO — needs those native
libraries available at build and run time.

## Threads

One engine holds a mutex around its backend sessions. Calls wait their turn
inside one engine; separate engines run in parallel. `threads` sets the total CPU
budget. The detector, recognizer pool and preprocessing share it.

## Errors

`OcrError` is the error type for construction and calls:

| Variant | Meaning | Python equivalent |
|---|---|---|
| `InvalidArgument` | Bad option, image view or dictionary | `ValueError` |
| `Engine` | Engine, model or backend failure | `RuntimeError` |
| `Io` | File or network failure | `RuntimeError` |

`OcrError` implements `Display`, `Debug` and `std::error::Error`, so `?` works
with `Box<dyn std::error::Error>`.

## Cargo features

| Feature | Default | Effect |
|---|---|---|
| `ort-backend` | yes | ONNX Runtime inference |
| `openvino-backend` | no | OpenVINO inference instead of ONNX Runtime |
| `python` | no | PyO3 and numpy; the Python extension module |
| `glibc-compat` | no | Older-glibc symbol shims for the wheel; enabled by `python` |
| `bundled-tiny` | no | Embed tiny ONNX weights |
| `bundled-small` | no | Embed small ONNX weights |
| `bundled-medium` | no | Embed medium ONNX weights |
| `bundled-all` | no | Embed all three sizes |

`cargo build --release` builds the pure Rust library. A wheel build uses
`python` and `pyo3/extension-module`:

```bash
maturin build --release --locked
maturin build --release --locked --no-default-features \
  --features openvino-backend,python,pyo3/extension-module
```

The first command reads `features = ["python", "pyo3/extension-module"]` from
`pyproject.toml`. A command that passes `--features` itself must repeat both,
because maturin ignores the `pyproject.toml` list in that case. The Python
`OcrEngine` API is unchanged by the Rust API.

`glibc-compat` (enabled by `python`) supplies the newer-glibc symbols the
prebuilt ONNX Runtime needs on Linux. A Rust binary that links the rlib on
glibc older than 2.38 and cannot upgrade should enable it explicitly.

On Apple silicon, the crate's own release builds link clang's runtime
(`-fapple-link-rtlib`) so ONNX Runtime's availability checks resolve under LTO.
A downstream binary that links the rlib may need the same flag:

```toml
[target.'cfg(target_vendor = "apple")']
rustflags = ["-Clink-arg=-fapple-link-rtlib"]
```

## Tests and examples

```bash
cargo test --release --locked
cargo clippy --release --locked --all-targets -- -D warnings
cargo doc --no-deps
READRS_MODEL_DIR=models cargo run --example ocr -- tests/fixtures/document.png
READRS_MODEL_DIR=models cargo test --release --test rust_api -- --ignored
```

The last test is ignored by default and returns early when
`READRS_MODEL_DIR` is not set, so it never downloads weights.
