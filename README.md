# readrs

CPU OCR for Python 3.8+. PaddleOCR's PP-OCRv6 detector and recognizer in a Rust
extension, running on ONNX Runtime or OpenVINO. No OpenCV, PaddlePaddle, or
Python inference package.

## Features

- **PP-OCRv6 det + rec.** `tiny`, `small`, `medium`, and mixed sizes per engine.
- **One API.** `ocr`, `ocr_batch`, `det` (boxes), `rec` (pre-cropped lines),
  `prepare`, `ocr_base64`.
- **Bytes, base64, or arrays.** C-contiguous `uint8` input; no codec round-trip
  for arrays. `prepare(..., return_array=True)` returns an array.
- **Two text views.** `text` in reading order, `structured_text` preserving
  columns and indentation, plus per-line boxes and confidence.
- **Rust preprocessing.** `resize`, `denoise`, `deskew`, `binarize`; boxes are
  mapped back to the source coordinates.
- **CPU scheduling.** Physical-core discovery, process affinity and
  independent per-engine budgets.
- **Code-only wheels.** Weight resolution local -> bundled -> cache -> download;
  `bundled-*` cargo features embed weights.
- **Prebuilt wheels.** Linux, Windows and macOS; per-wheel platform matrix in
  [docs/install.md](docs/install.md).

## Install

readrs is not on PyPI. Install a wheel from the
[releases page](https://github.com/phruut/readrs/releases):

```bash
uv pip install <wheel-file>
# or
pip install <wheel-file>
```

| wheel | runtime | download |
|---|---|---|
| `readrs-<version>-...whl` | ONNX Runtime | about 9 MB |
| `readrs_openvino-<version>-...whl` | OpenVINO | about 20 MB (65 MB installed) |

Both wheels bundle their runtime; neither pulls `onnxruntime` or `openvino` from
Python. The ONNX Runtime wheel is the default. The OpenVINO wheel is optional
and not faster on every CPU. Platform matrix, glibc floors and the measured
comparison are in [docs/install.md](docs/install.md).

**Install exactly one readrs wheel per environment.** Both wheels ship the same
`readrs` package and overwrite each other's extension; uninstall one before
installing the other.

## Quick start

```python
from pathlib import Path
import readrs

result = readrs.ocr(Path("page.jpg").read_bytes())
print(result["text"])
for box in result["bounds"].values():
    print(box["text"], box["confidence"])
```

Reuse an engine for repeated calls:

```python
from readrs import OcrEngine

engine = OcrEngine("small", threads=8)
result = engine.ocr(image_bytes)
results = engine.ocr_batch([page1, page2], batch_size=4)
```

Phone photos are oriented from their EXIF tag by default. Pass
`auto_orient=False` to OCR the stored pixels instead.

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
`text` and `bounds` match the
`paddle-ocr-api` JSON contract. See [docs/api.md](docs/api.md).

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
cached. Local layout:

```
{model_dir}/{size}/det.onnx
{model_dir}/{size}/rec.onnx
{model_dir}/{size}/char_dict.json   # optional
```

OpenVINO reads `det.xml`, `det.bin`, `rec.xml`, `rec.bin` from the same
folders. Bundled weights are ORT-only: `--features bundled-tiny`,
`bundled-small`, `bundled-medium` or `bundled-all` embed ONNX weights only with
the `ort-backend` feature; the OpenVINO backend uses IR files instead. A bundled
build needs a git clone because the source archive (sdist) ships only the
character dictionaries, not the `.onnx` weights. See
[docs/development.md](docs/development.md).

## How it works

The detector runs the PP-OCRv6 detection model on a resized image, turns the
detection map into quadrilateral boxes, and crops from the working image (the
resized image when `resize=True`); bounds are mapped back to the original
input. The recognizer reads each crop and decodes the character sequence. A
layout pass rebuilds reading order and `structured_text`. Python only marshals
input and output; the image pipeline and post-processing are Rust.

## Performance

Local measurements, benchmark harnesses and the changes behind them are in
[docs/performance.md](docs/performance.md). The committed harnesses target
ONNX Runtime; OpenVINO numbers are labeled where they are not reproducible from
the repo.

## Docs

| file | contents |
|---|---|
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
