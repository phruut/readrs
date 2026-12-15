# Usage details

Recipes that go beyond the README quickstart. Full signatures live in
[api.md](api.md).

## Raw pixel input (numpy)

`ocr`, `ocr_batch`, `det`, `rec`, and `prepare` also accept uint8 numpy arrays
directly. Useful for OpenCV frames, PIL images, and video loops, where encoding
to PNG/JPG just to decode it again is wasted work:

```python
import numpy as np
from PIL import Image

arr = np.asarray(Image.open("document.jpg").convert("RGB"))  # (H, W, 3) RGB
result = engine.ocr(arr)

bgr = cv2.imread("document.jpg")                 # (H, W, 3) BGR from OpenCV
result = engine.ocr(bgr, colorspace="bgr")

gray = np.asarray(Image.open("document.jpg").convert("L"))  # (H, W) grayscale
result = engine.ocr(gray)  # (H, W, 4) RGBA also works; 4-channel uses BGRA order with colorspace="bgr"
```

Arrays must be `uint8` and C-contiguous (`np.ascontiguousarray` if needed).
`colorspace="rgb"` (default) or `"bgr"` applies to 3-channel (and 4-channel)
arrays; encoded bytes are always decoded as RGB. `prepare(...,
return_array=True)` returns a `(H, W, 3)` array instead of PNG bytes, so its
output can go straight back into `ocr` with no codec round-trip.

## Phone photos and orientation

Phone cameras often store pixels sideways and add an EXIF orientation tag that
viewers apply. `ocr`, `ocr_batch`, `ocr_base64`, `det`, `rec`, and `prepare`
apply that tag by default, so a portrait photo is read upright and the returned
boxes refer to the upright image.

Pass `auto_orient=False` to read the stored pixel orientation instead. Use this
when your own pipeline already rotated the pixels. Numpy arrays carry no
orientation tag, so the flag does nothing for them.

```python
upright = engine.ocr(phone_jpeg)                    # default: apply the tag
stored = engine.ocr(phone_jpeg, auto_orient=False)  # raw stored pixels
```

## Multiple images

`ocr_batch` takes a list of encoded image bytes or numpy arrays (see
[raw pixel input](#raw-pixel-input-numpy)) and returns one result dictionary per
image, in the same order:

```python
from pathlib import Path
from readrs import OcrEngine

paths = [Path("page1.png"), Path("page2.jpg"), Path("page3.png")]
images = [path.read_bytes() for path in paths]

engine = OcrEngine(model_size="small")
results = engine.ocr_batch(images, batch_size=4)
for path, result in zip(paths, results):
    print(path.name, result["text"])
```

The shared default tiny engine also supports batches:

```python
import readrs

results = readrs.ocr_batch(images, batch_size=4, resize=True)
```

`ocr_batch(images, *, batch_size=4, resize=False, denoise=False, deskew=False,
binarize=False, colorspace="rgb", auto_orient=True)` processes bounded windows
of **images**. It decodes and preprocesses in parallel and schedules recognition
crops across pages. Each page keeps its own detector resolution and coordinate transform.
`batch_size` controls the number of decoded pages resident in a window; it is
independent of `rec_batch`. Input bytes are borrowed when possible, and numpy
arrays are copied one window at a time, so peak copy memory grows with
`batch_size`, not with the length of the input list. An empty
list returns `[]`; invalid images raise an error with their zero-based input
index.

Batching helps fill recognition workers on sparse pages and can improve
throughput. It is not guaranteed to accelerate dense pages, and the caller
waits for the complete result list. Use `ocr` for minimum time to the first
page's result. Minor floating-point confidence differences can occur between
the single-line and multi-page execution paths.

## Optional preprocessing

`ocr`, `ocr_base64`, and `ocr_batch` take four optional flags (all default
`False`), applied, when enabled, in the optimal order, all in fast parallel
Rust:

```python
result = engine.ocr(
    image_bytes,
    resize=True,     # 1. downscale source to <= 2100x3000 (aspect preserved) if larger
    denoise=True,    # 2. fast Non-Local-Means denoise (grayscale)
    deskew=True,     # 3. detect skew (Canny + Hough) and rotate to straighten
    binarize=True,   # 4. Sauvola adaptive thresholding (clean black/white)
)
```

Order rationale: resize first (everything downstream is then faster), denoise
before angle detection and thresholding, deskew on the cleaned image, binarize
last to produce the final B/W. `resize` can reduce source/crop work, but may
add an extra resampling pass when detection already hits its size cap;
benchmark it on your input. Any of `denoise`/`deskew`/`binarize` converts the
image to grayscale.

Returned `bounds` are always in the **original image's coordinate space**. Even
when `resize` or `deskew` changes the working image, the boxes are mapped back
so they line up with your input.

## Preprocess only (no OCR)

`prepare` runs the same preprocessing in one pass and returns the prepared
image as **PNG bytes**: an 8-bit grayscale PNG when every pixel has equal
channels (denoise/deskew/binarize always produce gray; `resize` alone keeps
the input's own colors), RGB otherwise. With every option `False`, encoded bytes
without an orientation tag are returned unchanged, or decoded to the
`(H, W, 3)` array when `return_array=True`; tagged bytes are rotated upright by
default (pass `auto_orient=False` to keep the stored pixels). A numpy array is
returned as the layout-converted `(H, W, 3)` array regardless of
`return_array` (see [api.md](api.md#module-functions)).

```python
prepared = engine.prepare(image_bytes, resize=True, denoise=True, deskew=True, binarize=False)
# or module-level:  readrs.prepare(image_bytes, resize=True, ...)

with open("prepared.png", "wb") as f:
    f.write(prepared)
# you can also feed it straight back in:
result = engine.ocr(prepared)
```

## structured_text

A spatial reconstruction that reads **left-to-right, top-to-bottom** while
preserving the visual layout: vertical whitespace gaps split the page into
columns/panes, and within each one the rows are laid out as a monospace grid,
so indentation (tree nesting) is kept. When two panes look like a wide key/value
table, rows on opposite sides of the gutter are merged: a key and its value on
the same line stay together instead of all keys being read before all values.
Only small, isolated single-glyph UI icon noise is dropped; single-character
alphanumeric cells (for example `5` or `A`) and code punctuation (for example
`{` and `}`) are kept. `text` and `bounds` always retain every item.

Use **`structured_text`** for screenshots, forms, table/tree UIs, and code:
anything where spatial structure carries meaning. Use **`text`** for dense
multi-column prose: there the absolute pixel spacing of `structured_text`
produces very wide lines, so the column-merging `text` reconstruction reads
better. Both are always returned, so you can pick per use case.

Example `structured_text` for a two-pane file-tree + settings UI:

```
Project
 src (14)
   main.rs
   parser.rs
   utils.rs
 tests
 docs

Setting                                            Value
        max_connections                            128
        request_timeout_seconds                    30
        cache_size_mb                              512
```

## Design decisions and limits

These are deliberate tradeoffs, not defects:

- **OpenVINO buckets are gated by `rec_min_width`.** Tiny compiles buckets
  from 64 px, small from 96 px, and medium (the default) only from 320 px, so
  short crops on tiny/small no longer pad all the way to 320. CTC ignores the
  trailing blanks, but shorter padding changes context and can flip a fragile
  glyph; set `rec_min_width=320` to restore the old seven-bucket behavior on
  any size. `engine.config["rec_buckets"]` reports how many compiled.
- **`det_max_candidates` is a raster-order pre-score cap** (default 3000), not a
  top-N by score. On very noisy pages a later high-score box may never be
  examined; raising the cap is the user-side remedy.
- **Weights live in git, not Git LFS.** A clone pays about 168 MB of ONNX data;
  the sdist excludes every `.onnx` file, so a bundled build needs a git clone.
- **glibc compatibility shims** forward `__isoc23_strtol*` to the older `strtol`
  on pre-2.38 glibc. One theoretical divergence remains: C23 `0b` base-0
  prefixes are not honored. Only ONNX Runtime's internal parsing can reach it;
  the alternative is not loading on older glibc.
- **Animated and multi-page inputs decode the first frame or page only.** GIF
  and TIFF are listed as supported, but later frames or pages are ignored.
- **One backend per released wheel.** Building with both features enabled
  defaults to ONNX Runtime (`__runtime_build__` reports ORT), while
  `config["ov_runtime"]` can still be present. Install exactly one wheel per
  environment (see [install.md](install.md)).
- **`bounds` keys follow detector order**, which can differ from the reading
  order used by `text`; both views are always returned so callers can choose.
- **`rec_batch` defaults to 1.** Larger values only group crops as a tuning
  feature and are not a latency guarantee.
- **Local `model_dir` weights are trusted** and not checksum-pinned; downloads
  and cache hits are SHA-256 verified before use.
- **The cache is versioned by `v<version>`** under the OS cache folder unless
  `cache_dir`/`READRS_CACHE_DIR` overrides it, in which case the same location
  is reused across upgrades.
- **No PyPI release.** Wheels are GitHub release assets only.
- **Layout is a heuristic port** of the paddle-ocr-api reading-order logic
  (center-x gaps and median heights), not a general layout engine. `text` and
  `structured_text` can disagree, and both are returned.
- **Wide-gap tables are merged row-aligned** instead of being read pane-major,
  so the key/value example above is reproducible. See
  [`structured_text`](#structured_text).
- **The ORT and OV wheels share the `readrs` package name**, so installing both
  in one environment overwrites the extension; install exactly one and
  uninstall one before the other.
