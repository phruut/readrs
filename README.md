# readrs

CPU OCR for Rust and Python 3.8+. readrs runs PaddleOCR's PP-OCRv6 detector and
recognizer on ONNX Runtime or OpenVINO. The pipeline is Rust; the build has no
OpenCV, PaddlePaddle, or Python inference dependency.

## Features

- `Engine` and `EngineOptions` in Rust, `OcrEngine` in Python, over the same
  pipeline.
- Rust methods: `ocr`, `ocr_bytes`, `ocr_batch`, `detect`, `recognize`,
  `prepare`. Python methods: `ocr`, `ocr_batch`, `det`, `rec`, `prepare`,
  `ocr_base64`.
- PP-OCRv6 detection and recognition at `tiny`, `small`, `medium`, and mixed
  sizes per engine.
- RGB, BGR, RGBA, BGRA, or gray pixel views in Rust (`PixelFormat::Bgr8`
  swaps BGR to RGB), accepted as borrowed views and converted to the
  engine's RGB buffer internally.
- Python input as bytes, base64, or C-contiguous `uint8` arrays; arrays avoid
  the codec round trip. `prepare(..., return_array=True)` returns an array.
- `text` in reading order, `structured_text` keeping columns and indentation,
  and a box with confidence per line.
- Rust preprocessing: `resize`, `denoise`, `deskew`, `binarize`, with boxes
  mapped back to source coordinates.
- CPU scheduling over physical cores: process affinity and independent
  per-engine budgets.
- Wheels ship without weights. Resolution is local, bundled, cache, then
  download; `bundled-*` cargo features embed weights.
- Prebuilt wheels for Linux, Windows, and macOS; the per-wheel matrix is in
  [docs/install.md](docs/install.md).

## Install

### Rust

Install from crates.io:

```bash
cargo add readrs
```

Or add it to `Cargo.toml`:

```toml
readrs = "2.1.0"
```

ONNX Runtime is the default feature. Unless `model_dir` or `READRS_MODEL_DIR`
points at local weights, the first `Engine` construction downloads the tiny
model once. The crate API is documented in [docs/rust.md](docs/rust.md).

### Python

Install from PyPI:

```bash
uv pip install readrs
# or
pip install readrs
```

For the OpenVINO backend, install the separate `readrs-openvino` distribution
instead:

```bash
uv pip install readrs-openvino
# or
pip install readrs-openvino
```

| distribution | runtime | download |
|---|---|---|
| `readrs` | ONNX Runtime | about 9 MB |
| `readrs-openvino` | OpenVINO | about 20 MB (65 MB installed) |

Prebuilt wheels are also attached to each
[GitHub release](https://github.com/phruut/readrs/releases). Both wheels bundle
their runtime; neither pulls `onnxruntime` or `openvino` from Python. The ONNX
Runtime wheel is the default. The OpenVINO wheel is optional and not faster on
every CPU. The platform matrix, glibc floors, and the measured comparison are
in [docs/install.md](docs/install.md).

Both wheels ship the same `readrs` package and overwrite each other's
extension, so install one per environment and uninstall one before installing
the other.

## Quick start

### Rust

```rust
use readrs::{Engine, EngineOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::new(EngineOptions::default())?;
    let output = engine.ocr_bytes(&std::fs::read("page.jpg")?)?;

    println!("{}", output.text);
    for line in &output.lines {
        println!("{} {:?}", line.text, line.bounds);
    }
    Ok(())
}
```

One `Engine` serves many calls. `ImageView`, batching, preprocessing, model
resolution, and errors are in [docs/rust.md](docs/rust.md).

### Python

```python
from pathlib import Path
import readrs

result = readrs.ocr(Path("page.jpg").read_bytes())
print(result["text"])
for box in result["bounds"].values():
    print(box["text"], box["confidence"])
```

An `OcrEngine` keeps one engine for repeated calls:

```python
from readrs import OcrEngine

engine = OcrEngine("small", threads=8)
result = engine.ocr(image_bytes)
results = engine.ocr_batch([page1, page2], batch_size=4)
```

Images are oriented from their EXIF tag by default; `auto_orient=False` reads
the stored pixels.

## Result

```python
{
    "text": "...",              # reading-order text
    "structured_text": "...",   # layout-preserving text
    "bounds": {
        0: {
            "text": "line text",
            "confidence": 0.97,
            "topLeftCoord": (x1, y1),
            "bottomRightCoord": (x2, y2),
        },
    },
}
```

`bounds` is keyed `0..n-1` in detection order (boxes sorted top-to-bottom,
left-to-right on near-equal lines). `text` is the reconstructed reading order,
which resolves columns differently, so it need not follow the key order.
`text` and `bounds` match the `paddle-ocr-api` JSON contract. See
[docs/api.md](docs/api.md).

The Rust API returns the same values as `OcrOutput { text, structured_text,
lines }`, where each `OcrLine` has `index`, `text`, `confidence` and `bounds`.
See [docs/rust.md](docs/rust.md#results).

## Models

| size | det + rec | notes |
|---|---|---|
| `tiny` | about 6 MB | default, fastest |
| `small` | about 31 MB | higher accuracy |
| `medium` | about 138 MB | highest accuracy |

Resolution order: `model_dir` (`READRS_MODEL_DIR`) > bundled > cache >
download. The default cache is `.../readrs/v<version>`; `cache_dir`
(`READRS_CACHE_DIR`) overrides it. `engine.config` reports the source per
model. Official downloads are checked against a pinned SHA-256 before they are
cached. The Rust crate uses the same layout and resolution order; see
[docs/rust.md](docs/rust.md#models).

A local `model_dir` holds:

```
{model_dir}/{size}/det.onnx
{model_dir}/{size}/rec.onnx
{model_dir}/{size}/char_dict.json   # optional
```

OpenVINO reads `det.xml`, `det.bin`, `rec.xml`, `rec.bin` from the same
folders. Bundled weights are ORT-only: `--features bundled-tiny`,
`bundled-small`, `bundled-medium` or `bundled-all` embed ONNX weights only with
the `ort-backend` feature; the OpenVINO backend uses IR files instead. A
bundled build needs a git clone because the source archive (sdist) ships only
the character dictionaries, not the `.onnx` weights. See
[docs/development.md](docs/development.md).

## Pipeline

The detector runs the PP-OCRv6 detection model on a resized image and turns the
detection map into quadrilateral boxes. It crops from the working image (the
resized image when `resize=True`) and maps the bounds back to the original
input. The recognizer reads each crop and decodes the character sequence. A
layout pass rebuilds reading order and `structured_text`. The Python layer
marshals input and output; the crate runs the image pipeline and
post-processing.

## Performance

Measurements, benchmark harnesses, and the changes behind them are in
[docs/performance.md](docs/performance.md). The committed harnesses target
ONNX Runtime; OpenVINO numbers are labeled where the repo cannot reproduce
them.

## Docs

| file | contents |
|---|---|
| [docs/rust.md](docs/rust.md) | Rust install, `Engine` API, images, models, threading, errors |
| [docs/api.md](docs/api.md) | signatures, defaults, environment overrides, result keys |
| [docs/usage.md](docs/usage.md) | numpy input, batching, preprocessing, `structured_text` |
| [docs/install.md](docs/install.md) | platform matrix, glibc floors, OpenVINO choice |
| [docs/development.md](docs/development.md) | pipeline internals, source builds, tests |
| [docs/performance.md](docs/performance.md) | measurement history and benchmark evidence |

## License

MIT covers the readrs code; bundled runtimes and model weights have their own
terms; see `THIRD_PARTY_LICENSES.md`. readrs began as a fork of
[cnmoro/faster-paddle](https://github.com/cnmoro/faster-paddle). The OCR
pipeline follows PaddleOCR's PP-OCRv6 models.
