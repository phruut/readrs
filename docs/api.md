# API reference

Signatures and defaults verified against the compiled extension. Usage
recipes live in [usage.md](usage.md).

## Module functions

| | |
|---|---|
| `readrs.ocr(image, resize=False, denoise=False, deskew=False, binarize=False, colorspace="rgb", auto_orient=True) -> dict` | OCR encoded image bytes or a uint8 numpy array (shared default engine). |
| `readrs.ocr_batch(images, *, batch_size=4, resize=False, denoise=False, deskew=False, binarize=False, colorspace="rgb", auto_orient=True) -> list[dict]` | OCR multiple encoded images/arrays; results preserve input order. |
| `readrs.ocr_base64(image_base64, resize=False, denoise=False, deskew=False, binarize=False, auto_orient=True) -> dict` | OCR a base64 image string. |
| `readrs.prepare(image, resize=False, denoise=False, deskew=False, binarize=False, colorspace="rgb", return_array=False, auto_orient=True) -> bytes or numpy.ndarray` | Preprocess only; PNG bytes by default, `(H, W, 3)` numpy array with `return_array=True`. Encoded bytes without an orientation tag pass through unchanged when no option is set; array input is returned as the layout-converted `(H, W, 3)` array regardless of `return_array`. |

## OcrEngine

| | |
|---|---|
| `OcrEngine(...)` | Construct a reusable engine (see below for every argument). |
| `OcrEngine.ocr(image, resize=False, denoise=False, deskew=False, binarize=False, colorspace="rgb", auto_orient=True) -> dict` | OCR encoded image bytes or a uint8 numpy array. |
| `OcrEngine.ocr_batch(images, *, batch_size=4, resize=False, denoise=False, deskew=False, binarize=False, colorspace="rgb", auto_orient=True) -> list[dict]` | OCR multiple encoded images/arrays; results preserve input order. |
| `OcrEngine.rec(crops, colorspace="rgb", auto_orient=True) -> list[{"text": str, "confidence": float}]` | Recognize pre-cropped line images (bytes or arrays), skipping detection; input order preserved. Every read is returned: `text_score` filtering applies to `ocr`/`ocr_batch` and `ocr_base64`, never to `rec`. |
| `OcrEngine.det(image, colorspace="rgb", auto_orient=True) -> list[{"topLeftCoord": (x1, y1), "bottomRightCoord": (x2, y2)}]` | Detect text boxes without recognizing; only detection runs per call, but the engine still loads both model sets at construction. This method has no `resize`/`denoise`/`deskew`/`binarize` flags and reports boxes on the raw decoded input; if preprocessing matters, call `ocr(...)` or use `prepare(..., return_array=True)` and pass the prepared image to `det`. |
| `OcrEngine.ocr_base64(image_base64, resize=False, denoise=False, deskew=False, binarize=False, auto_orient=True) -> dict` | OCR a base64 image string. |
| `OcrEngine.prepare(image, resize=False, denoise=False, deskew=False, binarize=False, colorspace="rgb", return_array=False, auto_orient=True) -> bytes or numpy.ndarray` | Preprocess only; PNG bytes by default, `(H, W, 3)` numpy array with `return_array=True`. Encoded bytes without an orientation tag pass through unchanged when no option is set; array input is returned as the layout-converted `(H, W, 3)` array regardless of `return_array`. |
| `OcrEngine.config` | Read-only dict of resolved settings (see Diagnostics). |

## Inputs

`image`/`images`/`crops` accept encoded `bytes`
(jpeg/png/webp/bmp/tiff/gif) or a C-contiguous `uint8` numpy array:
`(H, W, 3)` RGB/BGR, `(H, W)` gray, or `(H, W, 4)` RGBA/BGRA
(see [usage.md](usage.md#raw-pixel-input-numpy)).

Encoded images are decoded with a 20,000 px per-side limit and a 512 MiB cap
on both decoder allocation and the final RGB8 buffer, so an oversized or
crafted header fails before the large pixel buffer is allocated. A source that
decodes under 512 MiB but needs more than 512 MiB as RGB8 is rejected with a
`RuntimeError` that states the required size in GiB and the cap; resize or crop
the source first. NumPy array input is not subject to the decoder caps.

`ocr_base64` accepts the standard base64 alphabet with `=` padding only: no
whitespace, no URL-safe alphabet, and no `data:image/...;base64,` URI prefix.
Strip a prefix and whitespace before calling; otherwise decoding fails with an
invalid-base64 error.

`resize`/`denoise`/`deskew`/`binarize` are the optional preprocessing flags;
details and the execution order are in
[usage.md](usage.md#optional-preprocessing).

`auto_orient=True` (the default) applies the orientation tag in encoded bytes
(EXIF in JPEG/TIFF, plus WebP metadata) before OCR, so phone photos are read
upright. Returned boxes then refer to the upright image. Pass
`auto_orient=False` to read the stored pixel orientation. Numpy arrays carry no
orientation tag and are unaffected.

## Result

`ocr`, `ocr_batch` and `ocr_base64` return:

```python
{
  "text": "full text in reading order",
  "structured_text": "layout-preserving text",
  "bounds": {
      0: {
          "topLeftCoord": (x1, y1),
          "bottomRightCoord": (x2, y2),
          "text": "line text",
          "confidence": 0.97,
      },
  },
}
```

`bounds` keys are box indices `0..n-1` in detection order: boxes sorted
top-to-bottom, left-to-right on near-equal lines. `text` is the reconstructed
reading order and can differ from key order (e.g. side-by-side columns).
`text` and `bounds` match the JSON contract of the original `paddle-ocr-api`
service, so existing consumers of that service can use readrs as a drop-in
replacement.

## Constructor

```python
OcrEngine(
    model_size="tiny", threads=None, rec_batch=None, det_max_side=None,
    *,
    det_model_size=None, rec_model_size=None, model_dir=None, cache_dir=None,
    det_min_side=None, rec_min_width=None,
    det_thresh=None, det_box_thresh=None, det_unclip_ratio=None,
    det_max_candidates=None, text_score=None, det_use_dilation=None,
    backend=None,
)
```

| argument | default | meaning |
|---|---|---|
| `model_size` | `"tiny"` | `"tiny"`, `"small"`, or `"medium"`. Sizes not built into this wheel are downloaded once and cached (see [install.md](install.md)). |
| `threads` | auto | Total CPU budget: physical cores available to the process, intersected with CPU affinity and any cgroup v1/v2 CPU quota, and capped by logical cores; when cgroup files are absent or unreadable, affinity/physical cores are used. A positive value overrides discovery. Maximum 1024: a larger constructor value raises `ValueError`, while a larger `OCR_THREADS` value warns and is clamped to 1024. |
| `rec_batch` | `1` | Actual maximum crops per recognition tensor. Independent crops share the worker pool. Larger caps are available for tuning, up to 256; a larger constructor value raises `ValueError`, while a larger `OCR_REC_BATCH` value warns and is clamped to 256. The `ov` backend always uses 1. |
| `det_max_side` | `1600` | Detector long-side limit; recognition crops come from the working image (the resized image when `resize=True`). Lower values can miss small text. Values <= 0 restore the reference 4000; positive values must be between 32 and 8192 (a larger value raises `ValueError`). The cap bounds the detector input tensor, which is sized `3 * W * H` floats. |
| `det_model_size` | `model_size` | Detection model size. |
| `rec_model_size` | `model_size` | Recognition model size. Mixing sizes (e.g. `OcrEngine("tiny", rec_model_size="small")`) loads a fast detector with a more accurate recognizer in one engine. |
| `model_dir` | `READRS_MODEL_DIR` | Directory with local weights. Each needed size falls back to bundled weights (if built in), then cache, then a one-time download. Local files win and are trusted as-is (not checksum-pinned); official downloads and cache hits are SHA-256 verified before use. |
| `cache_dir` | `READRS_CACHE_DIR` | Download cache root (`{cache_dir}/{size}/`, unversioned). Defaults to the OS cache (`.../readrs/v<VERSION>`). |
| `det_min_side` | `736` | Minimum detector short side (nonnegative). Set `0` to disable minimum-side upscaling. Dimensions are still rounded to multiples of 32. |
| `rec_min_width` | 64 tiny, 96 small, 320 medium | Recognition padding floor. Set `320` for the reference padding behavior. Shorter padding changes context and can change text/confidence; validate your languages and documents when migrating. Valid range 64-3200. On OpenVINO builds only buckets at or above this floor compile (tiny 11, small 10, medium 7 at defaults; `320` restores the seven-bucket set on any size), and `config["rec_buckets"]` reports that active count. ONNX Runtime has no buckets and always uses the exact floor width. |
| `det_thresh` | `0.2` | Detection probability-map threshold, `0.0`-`1.0`. |
| `det_box_thresh` | 0.40 tiny, 0.45 small/medium | Minimum box score for a detected box, `0.0`-`1.0`. |
| `det_unclip_ratio` | `1.4` | Box expansion ratio (`unclip`), `0.0`-`5.0`. |
| `det_max_candidates` | `3000` | Maximum detection components examined before box scoring, `1`-`10000`. The scan stops at the cap; this is a work bound, not a top-N by score. Raise it on very noisy pages if later high-score boxes matter. |
| `text_score` | `0.0` (keep all) | Drop reads whose confidence is below this, `0.0`-`1.0`. Applies to `ocr`/`ocr_batch` and `ocr_base64`; when set above zero, whitespace-only reads are dropped as well. `rec` never filters. |
| `det_use_dilation` | `False` | 2x2 OR-dilate the detection mask before connected components. Merges components with small gaps between them. |
| `backend` | wheel's runtime | `"ort"` (default wheel) or `"ov"` (OpenVINO wheel). Passing a backend the wheel wasn't built with raises a clear error. `"ov"` reads IR weights: explicit `model_dir` beats `OV_IR_DIR`, which beats `READRS_MODEL_DIR`; always uses singleton `rec_batch`. |

Out-of-range values (or an unknown `model_size`/`backend`) raise `ValueError`;
negative values for unsigned arguments also raise `ValueError` (not
`OverflowError`). Validation happens before any weight lookup or download.

Custom ONNX (`ort`) weights must expose the PP-OCR input/output names `x` /
`fetch_name_0`, or a single unambiguous input and output name; ambiguous names
raise `RuntimeError` at construction. Detector outputs must have positive
height and width, and recognizer output batch must equal the number of crops
(1 for the `ov` backend). Recognizer outputs must have exactly three
dimensions `[n, T, C]` with positive `T` and `C`; extra trailing dimensions
raise `RuntimeError` instead of being silently decoded. OpenVINO addresses
inputs by index, so its tensor names are not used.

## Environment overrides

Most variables are read once at engine construction (`OCR_DEBUG` is the
exception: it is read on every call, so changing it takes effect immediately).
Constructor arguments take precedence over
the matching variable; detector/worker/Rayon counts are capped by the total
CPU budget. The CPU-count defaults are measured heuristics, not online
autotuning; benchmark other CPU architectures with
`benchmarks/cpu_latency.py` before overriding them.

Unless marked otherwise, a variable applies to both wheels; entries marked
"ORT builds" are read by the ONNX Runtime backend only, "OV builds" by the
OpenVINO backend only. Boolean flags accept `1`/`0` or `true`/`false`,
case-insensitive; any other value is ignored with a warning and the flag's
default applies. For parsed numeric variables, an unparseable value warns
and uses the default, and zero for a `usize` variable warns and uses the
default. `OCR_THREADS` and `OCR_REC_BATCH` warn and clamp above their caps
(1024 and 256); `REC_BUDGET` warns and clamps above 8192. Any other
out-of-range numeric value raises `ValueError` at engine construction.
`RAYON_NUM_THREADS` is parsed and warned on by readrs for the engine-local
pool: an unparseable or zero value warns and uses the default, and a value
above the total CPU budget is clamped down to that budget (it never widens
the engine's pool past `threads`).

| variable | overrides |
|---|---|
| `OCR_THREADS` | total CPU budget (`threads`); values above 1024 warn and clamp to 1024 |
| `OCR_REC_BATCH` | recognition batch cap (`rec_batch`); values above 256 warn and clamp to 256 |
| `OCR_DET_THREADS` | detector threads (default at most 8; may be raised within the budget) |
| `REC_POOL` | recognition worker pool size (ORT builds; each worker is a full recognizer session, so larger pools raise RSS roughly linearly — lower it on memory-tight hosts. Measured on a 12-physical-core host at defaults: tiny is ~137 MB RSS after init and ~396 MB after the first document page; small is ~373 MB and ~1.0 GiB. `REC_POOL=4` roughly halves the small-model figures) |
| `REC_BUDGET` | recognition scheduling budget (ORT builds); values above 8192 warn and clamp to 8192, bounding each recognition batch tensor |
| `RAYON_NUM_THREADS` | engine-local image/geometry pool; parsed by readrs (unparseable/zero warns and uses the default), clamped to the total CPU budget |
| `OCR_REC_MIN_WIDTH` | padding floor (`rec_min_width`) |
| `OCR_DET_MIN_SIDE` | minimum detector short side (`det_min_side`); `0` disables upscaling; negative or unparseable values warn and use the default |
| `OCR_DET_THRESH` | probability-map threshold (`det_thresh`) |
| `OCR_DET_BOX_THRESH` | box score threshold (`det_box_thresh`) |
| `OCR_DET_UNCLIP_RATIO` | unclip ratio (`det_unclip_ratio`) |
| `OCR_DET_MAX_CANDIDATES` | components examined cap (`det_max_candidates`) |
| `OCR_TEXT_SCORE` | confidence floor (`text_score`) |
| `OCR_DET_USE_DILATION` | 2x2 mask dilation (`det_use_dilation`) |
| `OCR_MEMPAT` | memory allocation pattern probe (ORT builds) |
| `OCR_PREPACK` | weight prepacking (ORT builds) |
| `OCR_DET_SPIN` / `OCR_REC_SPIN` | worker spin during inference (ORT builds) |
| `OCR_APPROX_GELU` | approximate GELU (ORT builds). Stays off: its measured end-to-end benefit was inconsistent and it changed a detection. |
| `OCR_DEBUG` | `[dbg]` timing lines on stderr; strict boolean: `1`/`true` on, `0`/`false` off; an unknown value warns and stays off. Read on every call, not only at engine construction |
| `OV_NUM_STREAMS` | Recognition streams per compiled model (OV builds; default `min(pool, 4)`; invalid/zero warns and falls back). The detector always uses 1 stream and never reads this variable. |
| `READRS_MODEL_DIR` | default `model_dir` |
| `READRS_CACHE_DIR` | default `cache_dir` |
| `READRS_RELEASE_BASE` | download base URL (local mirror). Assets are fetched from `{base}/{models tag}/{asset}` (default tag `models-v1`), e.g. `ppocrv6_tiny_det.onnx` or `ppocrv6_tiny_det.xml`; a trailing `/` is ignored. Mirrors must serve the official assets byte-for-byte; downloads and cache hits are SHA-256 verified. Each asset body is capped at 160 MiB: an announced or streamed body above the cap is rejected before verification or cache write. |
| `OV_IR_DIR` | IR weight directory for `backend="ov"` (an explicit `model_dir` argument wins over it). Downloaded and cached IR bytes are SHA-256 verified and loaded directly from the verified bytes; local `model_dir`/`OV_IR_DIR` files are trusted by design and are not checksum-pinned. |
| `OV_CACHE_DIR` | OpenVINO compiled-model cache directory (OV builds; unset by default, writes nothing). Set to a writable directory to reuse compiled blobs across starts; the directory is created if missing. An unusable path warns and disables the cache. Blobs are keyed by model, OpenVINO version, and compile properties (thread/stream changes can add entries); delete the directory to clear it. Do not share one cache across machines or architectures. |

## Parallelism

- The default CPU budget intersects cgroup v1 (`cpu.cfs_quota_us`) and v2
  (`cpu.max`) quotas with process affinity and logical core count; absent or
  unreadable cgroup files fall back to affinity/physical cores.
- The detector defaults to at most **8** threads within the CPU budget;
  `OCR_DET_THREADS` can raise it (up to the budget) or lower it.
- Recognition uses up to one worker per available physical core, capped at 32
  (8 for medium) to limit model memory. Jobs are scheduled dynamically, largest
  estimated jobs first. Sparse long-line jobs use a separate pool of up to four
  sessions with up to four threads each, within the same CPU budget. That wide
  pool is built lazily on the first job sparse and wide enough to use it, so
  engines that never see a long line never pay its session memory; the
  `wide_rec_workers` config key reports the built count (0 until then).
  Session construction is parallel in bounded groups to reduce startup latency.
- An engine-local Rayon pool handles image and geometry work within the same
  CPU budget. Workers spin during inference to reduce wakeup latency, and stop
  spinning immediately when their inference call finishes.
- Input tensor buffers are reused. Recognition budgets include actual padding.
- The OpenVINO backend differs: recognition uses a worker pool (default 2,
  `REC_POOL`) with one statically compiled model per active width bucket and
  no sparse wide-line pool. Buckets at or above `rec_min_width` compile
  (defaults: tiny 11, small 10, medium 7); recognition streams come from
  `OV_NUM_STREAMS` (default `min(pool, 4)`), while the detector always uses
  one stream. Recognition infer requests are created lazily per
  (worker, bucket) on first use, not at construction, so an idle or
  labels-only engine does not resident-allocate request tensors for
  buckets it never runs; the first OCR needing a bucket pays a one-time
  creation of at most a few ms, and a creation failure there raises the
  `openvino rec request` error. The CPU plugin may select bfloat16 compute
  by default on supporting hardware, which is the main reason OV
  confidences drift from ORT FP32. Set `OV_CACHE_DIR` to reuse compiled
  blobs across starts.

Calls release the GIL. Inference on a shared engine is serialized; decode and
layout can overlap. Independent engines have independent CPU budgets, so set
`threads` explicitly when running several engines concurrently.

## Diagnostics

`engine.config` reports the resolved settings: thread counts, pool sizes and
input limits, the detection knob values in effect, `backend` (plus
`ov_runtime` on the OpenVINO wheel), `det_model_size`/`rec_model_size`,
`det_source`/`rec_source` (`local`, `bundled`, `cached`, `downloaded`), and
the resolved `model_dir`/`cache_dir`. Backend-specific keys are included when
relevant: ONNX Runtime adds `approximate_gelu`, `det_spin`, `rec_spin`,
`rec_budget`, `wide_rec_threads`, and `wide_rec_workers`; OpenVINO adds
`backend_ov` and `rec_buckets` (the active compiled bucket count for this
engine's `rec_min_width`, not the 11-entry global table). Useful for
diagnostics and reproducible benchmarks.

Module-level: `readrs.__version__` is the package version,
`readrs.__backends__` lists the compiled runtimes and
`readrs.__runtime_build__` the linked runtime version.
