# Performance

readrs uses ONNX Runtime 1.31.0 in the default wheel; the OpenVINO wheel is
optional. The sections below are historical measurement logs, kept with their
original dates, version numbers and caveats. They describe local runs, not a
speed guarantee for your CPU. The harnesses are in `../benchmarks/` and raw
artifacts are linked inline.

- [Baseline review](#baseline-review)
- [Implemented changes](#implemented-changes)
- [Follow-up investigation](#follow-up-investigation)

## Baseline review

CPU latency review of `772173c`, targeting `tiny` and `small`.

This is the historical baseline audit. See [the implemented changes](#implemented-changes)
for the current defaults, fixes, validation, and remaining experimental tradeoffs.

**The first priority is recognition width/batch policy and CPU scheduling.** The
existing implementation already does several useful things: native Rust image
processing, borrowed ONNX outputs, graph optimization level 3, shared prepacked
recognition weights, width sorting, parallel crops, and an integer rectangle
crop fast path. Replacing these wholesale is unlikely to be the shortest path
to lower latency.

No production code or model weights were changed for this review. The benchmark
harnesses and raw measurements are under [benchmarks](../benchmarks/).

### Measured end-to-end results
Host: Ryzen 9 9950X3D, 16 physical / 32 logical CPUs, Linux under a Microsoft
hypervisor. Release build with the checked-in Cargo.lock: ort/ort-sys rc.12,
downloaded ONNX Runtime 1.24.2. Defaults on this host mean 32 detector threads,
8 recognizer sessions with 2 threads each, and the default Rayon pool.

The candidate uses `OCR_DET_THREADS=8 REC_POOL=16 REC_BUDGET=1`, leaving the
constructor's `threads` argument unset. Budget 1 forces singleton batches in
the current planner; it does not shrink the recognizer's input width to 1.

| Input | Model | Default median | Candidate median | Latency reduction |
|---|---|---:|---:|---:|
| Bundled 804×505 screenshot | tiny | 186.4 ms | 110.4 ms | 40.8% |
| Bundled 804×505 screenshot | small | 497.0 ms | 332.8 ms | 33.0% |
| Synthetic 2400×3200 resize | tiny | 232.7 ms | 191.3 ms | 17.8% |
| Synthetic 2400×3200 resize | small | 456.8 ms | 365.2 ms | 20.1% |

These confirmation medians combine ten timed calls per setting: two fresh
processes, each with one warmup and five measurements, alternating default and
candidate. Engine initialization is excluded. OCR calls include decoding and
Python result construction. Debug logging is off. Output signatures match
between default and candidate for each input/model; signatures include ordered
box coordinates and text, **not confidence values**.

This is a local tuning result, not a universal default or an accuracy benchmark.
There is only one independent image. The enlarged input stretches the screenshot
and yields 61 boxes, versus 140 for tiny and 97 for small on the original; it is
not representative of a dense scanned page. CPU affinity and clocks were not
fixed, and these sample counts do not establish p95/p99 behavior.

The broader sweep also found that simply increasing the recognition pool from
8 to 16 made the screenshot slower: tiny 186→194 ms and small 474→558 ms in
that sweep. Increasing the pixel budget to 1600 was slower still. More threads
and bigger batches are not reliable latency improvements here.

Construction also matters: the singleton candidate's 16 sessions took roughly
175 ms for tiny and 530–560 ms for small in the followup, versus roughly
108 ms and 298 ms for the original sweep defaults. Reuse engines; the warm
winner need not win for one-shot cold requests.

### Pipeline and where time goes
`src/input.rs` decodes image bytes and applies the decode limits.
`src/bindings.rs` parses input, locks the engine and creates the Python
dictionaries; `src/engine.rs` runs OCR, reconstructs both text layouts and maps
boxes back to the source. `src/ocr.rs` resizes/normalizes for detection, runs the detector,
decodes DB components into quads, extracts all full-resolution crops, plans
recognition batches, runs them across a session pool, and greedily decodes CTC.
`src/cv.rs` supplies hulls, rectangles, scores, and warps. `src/preprocess.rs`
contains optional resize/NLM/deskew/Sauvola. `src/layout.rs` builds both texts,
and `src/weights.rs` resolves, verifies and caches model files.

Paths and line numbers in this historical log reflect the audited commit; the
current pipeline is split across those modules, so treat the old line numbers
as historical.

A separate instrumented baseline on the screenshot showed these approximate
warm stage times. They are diagnostic samples with logging, not the medians
above:

| Stage | tiny | small |
|---|---:|---:|
| Detector ORT inference | 78–80 ms | 116–118 ms |
| DB postprocessing and box sort | 7–18 ms | 10–11 ms |
| Crop extraction | 2–4 ms | 2–3 ms |
| Recognition stage | 85–97 ms | 345–380 ms |
| Image decode | ~1 ms | ~1 ms |
| Layout | <1 ms at logged precision | <1 ms at logged precision |

Optimize inference and the work fed into it first. Layout/string cleanups will
not produce comparable gains on this workload.

### 1. Fix the recognition width contract, then reduce padding
Locations: `src/ocr.rs:202–214`, `:278–294`, and `plan_rec_batches`.

The planner uses `ceil(48*w/h)` clamped to 3200, but the runner imposes a minimum
width of 320 and otherwise truncates its computed width. Thus the planner and
runner disagree both about the minimum and fractional rounding. `rec_batch`
is advertised as a cap but is multiplied by 16 internally; its default 4
actually allows up to 64 crops.

The baseline log contains a small-model batch with **16 crops at width 320**:
5120 width-units of work against a configured budget of 800. That batch took
about 300 ms in one logged run and helped determine the whole recognition
stage's completion time.

Implementation order:

1. Introduce one effective-width calculation used by sorting, budgeting,
   tensor allocation, and resizing. Initially retain the 320 floor to isolate
   scheduling effects. Make the public batch cap honest.
2. Benchmark singleton batches against small, correctly costed batches.
3. Remove or lower the 320 floor using validated width buckets, initially
   testing widths such as 64/128/192/256/320 and wider buckets. Preserve the
   current height, normalization, and crop geometry.
4. Reuse tensor buffers within each worker, accounting for padding that must
   be cleared when shapes change. Test memory patterns with recurring shapes.

Both bundled recognizers actually accept width 64, 128, and 192. Direct CPU
probes using ONNX Runtime 1.24.2, batch 1, one thread, random normalized input,
three warmups and ten samples produced:

| Width | tiny recognition only | small recognition only |
|---|---:|---:|
| 64 | 0.46 ms | 2.20 ms |
| 128 | 0.79 ms | 3.97 ms |
| 192 | 1.15 ms | 5.81 ms |
| 320 | 1.90 ms | 9.60 ms |
| 640 | 3.87 ms | 18.93 ms |

Width 64 is about 4× faster than 320 in this isolated probe. This is evidence
that the floor wastes work for short crops, **not a forecast of 4× faster OCR**.
Only short crops benefit, and detection is unchanged.

Changing padding can change text: tiny has width-dependent reductions, and
small additionally has attention. One high-budget tiny sweep configuration
already changed the text/box signature despite using the same weights and
detections. Compare text and confidence on real short words, punctuation,
non-Latin strings, and long lines before making width changes the default.

### 2. Replace static recognition assignment and tune CPU budgets
Locations (historical line numbers): `src/engine.rs` (worker pool and session
construction), `src/ocr.rs:76–104`, `:221–235` (recognition batch planning).

Batches are sorted by width and assigned round-robin to sessions. Workers do
not take remaining work from a slower worker. Since actual padded cost is
currently wrong, a supposedly cheap narrow batch can dominate one worker.
Use a shared job index/queue with one mutable session per worker, and consider
dispatching largest estimated jobs first. Scatter results back by crop index
to preserve output order. Benchmark queue overhead for sparse images.

Provide independent detector-thread, recognition-worker, and per-recognizer
thread controls. The then-current physical-core count read all of `/proc/cpuinfo`
and did not intersect CPU affinity or container quotas; off Linux it fell
back to logical parallelism. The default pool cap of 8 also means hosts with
more than 8 physical cores no longer get single-threaded recognizers.

Detector spinning is explicitly disabled, but recognizer spinning is always
enabled. With multithreaded recognizers, idle sessions can compete with active
ones or subsequent pipeline phases. Measure bounded/off spinning and shared
CPU budgets, including concurrent requests. ORT documents explicit thread
counts, affinity behavior, and contention between session pools in its
[threading guidance](https://onnxruntime.ai/docs/performance/tune-performance/threading.html).

The engine mutex serializes inference on one engine and currently remains
held during layout assembly. Release it immediately after `eng.run` returns.
That is a small concurrency improvement, not a single-image inference gain.
Creating many independent engines instead requires a process-wide CPU budget.

### 3. Make detector resolution an explicit speed/recall choice
Location: `det_resize_dims`, `src/ocr.rs:401` onward.

Despite the README's “never upscales” statement, a short side below 736 is
upscaled before the long-side cap. The 804×505 fixture becomes 1184×736:
about **2.15× as many detector pixels** as the original. A configurable
minimum side or no-upscale mode is a material opportunity for UI screenshots.

For large documents, test maximum sides 960, 1280, and 1600. Moving 1600→1280
nominally removes 36% of detector pixels at the same aspect ratio, before
rounding; the overall speedup depends on detector share and recall. A missed
box cannot be recovered by a high-resolution recognition crop. Do not assume
the README's negligible-loss assertion holds across datasets.

The optional `resize=True` works on the full OCR source. If both source sizes
already hit the same detector cap, it may add a resize without appreciably
reducing detector work, while degrading recognition detail. Keep optional
denoise/deskew/binarization off for the fastest baseline. For applications with
known text regions, a detect-free recognition API or ROI-only OCR could avoid
the detector altogether; those are application-specific API additions.

### 4. Optimize the actual model kernels: INT8 and runtime versions
The graphs contain convolutions, GELU patterns, and output projections;
small also has attention. Single-thread width-320 ORT profiles put convolutions
at roughly half of tiny's recorded node time and roughly two thirds of small's.
GELU and layout reorders also matter. This argues for profiling convolution
quantization and fusion, rather than optimizing only CTC.

Test static calibrated INT8 QDQ for detector and convolution-heavy recognizer
regions, then selectively quantize MatMul/head operations. Start with small,
where absolute inference cost is higher. Quantize detector and recognizer
separately so accuracy regressions can be attributed. Calibration needs actual
normalized document tensors and recognition crops at deployed widths. Measure
quantize/dequantize overhead and unsupported/fallback operations; smaller model
files do not prove faster execution. ORT recommends static quantization for
CNNs and S8S8 QDQ as a CPU starting point, with hardware-dependent caveats in
its [quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

Also benchmark a runtime upgrade. The same synthetic width-320 probe with
Python ORT 1.29.0 measured 1.58/8.81 ms versus 1.90/9.60 ms with 1.24.2 for
tiny/small. These separate short probes are a reason to run an end-to-end
runtime comparison, not proof of those gains in the Rust extension. Cargo.toml
mentions rc.10 but Cargo.lock resolves rc.12; record the actual binary version.

Do not start by manually deleting exported Identity nodes: level-3 optimization
is already enabled, and the profiles show optimized GELU, NCHWc, and fused
MatMul operations. Inspect the optimized graph for remaining missed fusions.
Offline optimized models can reduce startup work, but must match execution
provider and hardware constraints described by
[ORT graph optimization guidance](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html).

### 5. Specialize recognition outputs where the application permits it
Tiny's final weight matrix is 80×6906; small's is 120×18710. At width 320,
batch 1 emits 40 timesteps: approximately 1.10 MB and 2.99 MB of FP32
probabilities respectively. Outputs are already borrowed, but they still must
be computed, written, and scanned.

Options, in increasing semantic impact:

- Fuse argmax and winning-probability extraction into an optimized output
  kernel, returning only indices and scores. Merely adding standard ONNX
  ArgMax/ReduceMax can still materialize the large intermediate and add scans;
  benchmark it against the existing Rust decoder.
- Offer a text-only mode that removes the final softmax and takes argmax over
  logits. This preserves the mathematical winning class for finite logits,
  subject to numerical/tie validation, but does not preserve probability-based
  confidence. Exact confidence still needs the softmax denominator. Softmax
  was only a small share of the profile, so this alone has a limited ceiling.
- For a known language/domain, physically slice final projection columns and
  bias, remap CTC indices, and retain blank/space/required characters. Changing
  only `char_dict.json`, or filtering after inference, saves no head compute.
  This restricts supported text and changes probability normalization.
- Consider independently selectable detector/recognizer sizes, or tiny-first
  recognition with small fallback for difficult crops. Cascades can improve
  average latency but worsen difficult-case latency; confidence requires
  calibration and the extra engine consumes memory.

The large output head is a useful target, especially for small, but it is not
the majority of the measured network cost. Do not promise proportional
end-to-end gains from reducing the alphabet.

### 6. Improve Rust image/geometry work after the larger wins
Locations: `src/ocr.rs` detection normalization, `db_postprocess`, `crop_quad`,
`rec_batch_run`; `src/cv.rs` hulls, rectangle scoring, and `warp_crop`.

- Fuse resize, channel conversion, and normalization into tensor writes.
  Detector normalization currently makes only three Rayon tasks, one per
  channel. Use row/tile work and reusable scratch buffers. Preserving the
  intermediate u8 rounding matters for output equivalence.
- Sample crops directly into recognition-sized tensors. Currently the full
  crop is copied/warped, possibly rotated, then resized and normalized. A
  direct warp avoids large intermediate crops, but one resampling pass differs
  from the existing two-pass interpolation and requires quality validation.
- Replace pixel-by-pixel DFS components with a measured scanline/run-length
  implementation and collect component row extrema or boundary points for the
  hull. Current code stores every foreground pixel as two f64s, then copies
  and sorts all points. Preserve 8-connectivity, candidate limits, ordering,
  and box scoring semantics.
- `min_area_rect` is labeled rotating calipers, but projects every hull point
  for every hull edge: O(h²). True calipers can be O(h); profile actual hull
  sizes before investing. Avoid per-row heap allocation of four polygon
  intersections in `box_score_fast`.
- Use native CPU compilation/SIMD experiments for Rust hot loops. This does
  not recompile the prebuilt ONNX Runtime kernels. Keep portable wheels
  separate from machine-specific builds.

Crop extraction was only a few milliseconds in the fixture. Geometry becomes
more valuable on noisy maps and high-resolution/dense pages, which the current
fixture does not cover.

### Validation and implementation sequence
1. Retain this baseline and add independent real scans, receipts, screenshots,
   sparse images, long lines, rotated text, and the required languages. Record
   stage times, actual batch widths, padding ratio, box recall, CER/WER, peak
   RSS, initialization, and warm latency distributions. Separate latency from
   multi-request throughput.
2. Fix effective-width budgeting and batch cap; add dynamic work assignment;
   compare singleton and small batches with controlled CPU budgets.
3. Validate narrower recognition inputs and explicit detector resolution modes.
4. Benchmark runtime upgrades and calibrated INT8 against that leaner pipeline.
5. Pursue domain-specific heads/detect-free APIs and measured Rust hotspots.

`cargo build --release` and `cargo test --release` succeeded; all 17 Rust tests
passed. The full Python integration suite was not run in that review. Existing
tests mostly exercise tiny on one fixture, and the speed guard is an absolute
six-second limit. The current CI matrix does build wheels and run Rust and
Python tests before publishing on each platform, but those checks still cannot
validate the proposed changes or detect modest latency regressions on a shared
runner.

### Reproducing this audit
With a release-built extension importable and Pillow installed, run from the
repository root:

```bash
python benchmarks/cpu_latency.py > sweep.jsonl
OCR_DET_THREADS=8 REC_POOL=16 REC_BUDGET=1 \
  python benchmarks/cpu_latency.py tiny singleton 0
OCR_DET_THREADS=8 REC_POOL=16 REC_BUDGET=1 \
  python benchmarks/cpu_latency.py small singleton 1
python benchmarks/graph_probe.py > graph-probe.jsonl
```

The worker's last argument selects the original fixture (0) or enlarged one
(1). Worker mode honors environment settings; sweep mode clears tuning
variables before each configuration. Graph probes additionally require numpy
and onnxruntime; pin the runtime version when comparing results. Original
JSONL samples, output signatures, and diagnostic logs are saved as review
artifacts under `benchmarks/results/` (not performance assertions).

## Implemented changes

The CPU latency fixes from [the original review](#baseline-review) are
implemented. The default remains CPU-only FP32, with the original model weights
and character dictionaries. No GPU execution provider or driver configuration
was introduced.

For subsequent runtime, kernel, and memory-bandwidth investigation, see
[the optimization follow-up](#follow-up-investigation).

### v1.0.4 native runtime upgrade

v1.0.4 upgrades the production `ort` and `ort-sys` dependencies from rc.12 to
rc.13, replacing the linked ONNX Runtime 1.24.2 with **1.28.0**. This is the
runtime distributed by the latest released Rust bindings. The earlier 1.29.0
Python graph probes were exploratory; their timings are not substituted for
measurements of this production upgrade. v1.0.3 contained the investigation
only and did not change inference performance.

`readrs.__runtime_build__` now reports the native runtime's own build
information. An integration test verifies 1.31.0 is actually linked. CI now
installs and tests each Linux x86-64/ARM64, Windows, and macOS ARM64 wheel before
upload, and all platforms must pass before publication.
Linux ARM64 explicitly links GCC's outlined atomic helpers required by the
new native archive; the installed-wheel tests caught this import-time issue.

Local validation at the time (v1.0.4): 23 Rust tests and 16 installed-wheel
integration tests passed; the suite has grown since.
The published v1.0.3 wheel and locally built v1.0.4 wheel were compared on the
same 11 inputs for both tiny and small, using two CPU cores, low priority,
`OCR_THREADS=2`, one warmup and three timed full OCR calls per case. Model
weights, resolved configuration, ordered text and box coordinates matched in
all 22 cases; labeled token recall was unchanged. Confidence values are not
required to be bit-identical. The corpus is small and primarily Latin-script.

| Full OCR case | v1.0.3 median | v1.0.4 median | Reduction |
|---|---:|---:|---:|
| tiny screenshot | 167.90 ms | 147.52 ms | 12.1% |
| small screenshot | 700.19 ms | 613.59 ms | 12.4% |
| tiny large scan | 257.38 ms | 200.10 ms | 22.3% |
| small large scan | 738.25 ms | 664.59 ms | 10.0% |

These are bounded local measurements, not universal speed guarantees or the
earlier full-CPU benchmark configuration. Raw results include all inputs,
timings, recognized output, package version and candidate runtime build:
[v1.0.3](../benchmarks/results/upgrade-1.0.3.jsonl),
[v1.0.4](../benchmarks/results/upgrade-1.0.4.jsonl).
The remaining sections describe the v1.0.2 optimizations and historical probes.

### Resolved defaults
| Setting | Automatic behavior |
|---|---|
| Total CPU budget | Available physical cores, bounded by process affinity |
| Detector threads | Up to 8 within that budget |
| Normal recognition pool | One worker per core up to 32; medium capped at 8; intra-op threads split within budget |
| Sparse wide recognition | Up to four sessions with up to four threads each, used instead of the normal pool for a few long lines; built lazily on the first qualifying job, so engines that never see one pay no session memory for it |
| Image processing | Engine-local Rayon pool within the same CPU budget |
| Recognition batch cap | 1 crop; a supplied `rec_batch` is now an actual maximum |
| Recognition minimum width | tiny: 64; small: 96; medium: 320 |
| Detector size limits | Minimum short side 736, maximum long side 1600, rounded to multiples of 32 |
| ONNX spinning | Enabled during inference, forcibly stopped when each inference call returns |
| Approximate GELU | Disabled |

This table describes the ONNX Runtime backend. The OpenVINO backend differs:
its recognition pool defaults to 2 workers instead of one per core, recognition
batches are singletons, it compiles one static model per active width bucket
(only buckets at or above `rec_min_width`: tiny 11, small 10, medium 7 at
defaults), and recognition streams default to `min(pool, 4)` via
`OV_NUM_STREAMS` while the detector always uses one stream, instead of ORT's
spinning session setup. Recognition infer requests are allocated lazily
per (worker, bucket) on first use rather than at construction, so init
resident memory excludes request tensors for buckets never run (measured
2026.4.1 local savings at pool 2: about 86/212/204 MB on tiny/small/medium
at init); a workload that eventually touches every bucket pays the eager
total, with per-request creation of at most a few ms on first use. The CPU
plugin may select bfloat16 by default; see
[install.md](install.md) for the measured bucket tradeoff and the optional
`OV_CACHE_DIR` compile cache. See
[api.md](api.md#parallelism).

`engine.config` exposes the resolved settings. `threads` overrides detection of
the total budget. Environment overrides and the two new keyword arguments
`det_min_side` and `rec_min_width` are described in [api.md](api.md).
These defaults combine hardware discovery with measured workload heuristics;
they do not run a hidden calibration benchmark on the first request. Different
CPU architectures and document distributions can have different optima.

### Implementation
- Recognition planning and tensor allocation use the same effective width,
  including padding. The old sixteen-fold multiplier on `rec_batch` is gone.
- Workers dynamically claim jobs, starting with the largest estimated jobs.
  A separate bounded pool handles sparse long-line workloads; both pools never
  run concurrently, keeping active inference within the CPU budget.
- Detection and recognition tensors are reused. Fused resize/channel-conversion/
  normalization preserves the reference u8 resize rounding and clears padding
  on every reuse. Outputs remain borrowed from ONNX Runtime.
- Connected components use 8-connected scanline runs, retaining run endpoints
  rather than every foreground pixel. Their convex hulls are equivalent to the
  reference pixel flood fill. Larger hulls use rotating calipers; small hulls
  retain the cheaper exhaustive loop. Polygon scoring uses stack storage.
- Recognition failures propagate as errors instead of panicking inside Rayon.
  Layout runs after releasing the inference mutex. Shared-engine initialization
  is serialized without holding the GIL, avoiding redundant concurrent builds.
- Model sessions are initialized in parallel groups of at most four, sharing
  prepacked weights. This reduces startup cost while bounding concurrent graph
  optimization. PNG preparation consumes its RGB buffer instead of cloning it;
  base64 decoding runs without holding the GIL.
- CPU detection intersects Linux topology with allowed CPUs, including the last
  `/proc/cpuinfo` block, and respects available parallelism/quota. Other platforms
  use native physical-core discovery with the OS budget as an upper bound.
- Optional minimum detector size and recognition padding are explicit. A
  non-multiple-of-32 detector cap cannot be exceeded by rounding.
- Wheels no longer include a second copy of ONNX model files already embedded
  in the extension. Source distributions explicitly include the build script
  and compilation assets, excluding incidental test caches.
- The resolved ort version is pinned (rc.12 at the time of this work; rc.13 /
  ONNX Runtime 1.28.0 since v1.0.4); the unused direct ndarray version was
  removed. CI now runs Rust and Python tests before publishing.

### Multiple images
```python
from readrs import OcrEngine

engine = OcrEngine(model_size="small")
results = engine.ocr_batch(images, batch_size=4)
```

The return value is a list in input order. Each result has the same shape as
`ocr`. Input byte buffers are borrowed when possible. Each bounded window
decodes/preprocesses pages in parallel, retains their individual detector
dimensions and transforms, then shares recognition work across pages. No
padding of differently shaped detector images is needed. Both the engine and
module-level `ocr_batch` accept the existing preprocessing flags.

`batch_size` limits resident decoded pages; `rec_batch` limits crops per neural
input. They are independent. Batch mode is useful for throughput on sparse
pages, but it waits for the entire list and is not guaranteed to beat sequential
calls on dense pages. `ocr` remains the choice for the earliest individual-page
response. Invalid input reports its zero-based image index without poisoning
the engine; an empty list returns an empty list.

### Unverified measurements (raw artifacts not retained)
The numbers in this section are kept for context but are **not reproducible
from this repository**: the temporary implementation probes were lost when the
execution environment changed, and no committed artifact contains these
samples. Host: Ryzen 9 9950X3D, 16 physical / 32 logical CPUs, Linux under a
Microsoft hypervisor, release build, ONNX Runtime 1.24.2 CPU. The screenshot is
the bundled 804×505 fixture. The retained original baseline contains ten warm
samples per model; the revised spinning comparison also contained ten per
setting.

| Screenshot | Original audit median | Revised settings median |
|---|---:|---:|
| tiny | 186.4 ms | 68.9 ms |
| small | 497.0 ms | 263.6 ms |

These are separate local probes, not a paired universal speedup claim. The
revised probe used the settings now selected by default: 8 detector threads,
16 single-thread recognition workers, model-specific padding, and spinning
stopped on return. No additional full-CPU runs were made after the user's
report of GPU/system disruption. Validation afterward was restricted to two
CPU cores and low scheduling priority.

Earlier completed multi-image probes, with spinning disabled, showed four
long-line small-model pages taking approximately 304 ms sequentially versus
253 ms through `ocr_batch` (about 20% greater throughput). The text and box
signatures matched. Sparse-page and dense-page gains varied; these numbers
should not be treated as a guarantee for the final spinning defaults.

Synthetic validation covered short labels, receipts, rotated text, sparse
pages, paragraphs, small text, long lines, large scans, and blank input. The
selected padding defaults retained the expected tokens on the labeled cases.
This is a small Latin-script synthetic corpus, not a multilingual accuracy
certification. Padding changes can affect text/confidence, notably UI glyphs;
set `rec_min_width=320` for the reference padding behavior.

The initial audit's raw JSONL remains under `benchmarks/results/`. Temporary
implementation probes were no longer available after the execution environment
changed; the table above summarizes their recorded outputs. Reproducible
harnesses are provided rather than reconstructing missing raw samples:

```bash
python benchmarks/validate_cpu.py --repeat 5 > quality-and-latency.jsonl
python benchmarks/batch_latency.py --repeat 5 > batch-latency.jsonl
python benchmarks/cpu_latency.py > thread-sweep.jsonl
python benchmarks/graph_probe.py > graph-probe.jsonl
```

The synthetic generators require Pillow and default to a Linux DejaVu font;
use `--font` on other systems. Graph probes additionally require numpy and
onnxruntime. Use the same machine, release build, runtime, and representative
inputs when comparing variants. The integration suite's latency smoke test is
only a gross check, not a portable performance regression benchmark.

### Experiments deliberately not promoted to defaults
- Disabling detector upscaling reduced tiny's small-text token recall in a
  labeled case and changed screenshot detections substantially. It is exposed
  as `det_min_side=0`, rather than silently trading recall for speed.
- Width 64 changed a real small-model `RF` label to `RE`; width 96 restored it.
  Medium retains width 320 because it did not receive equivalent validation.
- Approximate GELU gave inconsistent end-to-end results and changed a tiny
  detection. `OCR_APPROX_GELU=1` is available for controlled experiments.
- A MatMul-only dynamic INT8 probe gave modest, shape-dependent gains; it did
  not address the convolution-dominated backbone. Shipping static INT8 needs
  representative calibration and accuracy validation. No quantized weights
  are substituted automatically.
- A newer Python ONNX Runtime showed promising isolated timings in the review,
  but that is not a validated cross-platform Rust wheel/runtime migration.
- Alphabet pruning and dropping softmax change language support or confidence
  semantics. Direct single-pass crop warping changes the current two-stage
  interpolation. They are not silently enabled as generic optimizations.

### Verification
Rust tests cover geometry against reference implementations, fused resizing,
padding reuse, batch caps, CPU affinity parsing, and CTC. Python tests cover
both tiny and small, short labels, sparse wide jobs, ordered multi-image output,
per-image coordinate transforms, mixed shapes, reused buffers, concurrent
calls, explicit CPU budgets, affinity, invalid input and recovery.

Final local validation at the time passed 23 release-mode Rust tests and all
15 Python integration tests against the installed release wheel; the suite has
grown since. Builds and inference
tests were restricted to two CPU cores at low scheduling priority. The wheel
and source distribution built successfully; archive checks confirmed no
duplicate model data in the wheel and the required build script, lockfile,
sources, and tiny/small model assets in the source distribution. Medium assets
and incidental test caches were excluded. Cross-platform wheel builds remain
for CI to validate.

## Follow-up investigation

CPU optimization follow-up to v1.0.2 (`9dda394`), 2026-09-06.

**Update:** the runtime upgrade is implemented in v1.0.4 using the released
Rust bindings' ONNX Runtime 1.28.0. See [production validation](#v104-native-runtime-upgrade).
The investigation below is retained as historical evidence; its 1.29 Python
probes are distinct from the actual packaged runtime upgrade.

The strongest measured next option is a newer ONNX Runtime, followed by
convolution-focused quantization and further operator/layout fusion. The current
pipeline is **not proven DRAM-bandwidth-bound**. Optimize time per image; reaching
a hardware limit is useful evidence, but increasing memory traffic to saturate
RAM would work against that objective.

### New measurements

Ryzen 9 9950X3D under a Microsoft hypervisor. All inference was confined to CPUs
0 and 2 at nice priority 10, with **one inference thread**, sequential calls,
and CPUExecutionProvider only. No GPU settings or drivers were touched.
Inputs were deterministic random FP32 tensors, batch one. These are graph
microbenchmarks, not full OCR or accuracy benchmarks.

The runtime comparison used two fresh processes per version, one warmup and
seven timed calls per shape per process (14 warm samples total). Process order
was new, old, old, new. Runtime profiling was collected separately from timed
calls. Model weights and graph inputs were identical; approximate GELU was off.

| Graph / shape | ORT 1.24.2 median | ORT 1.29.0 median | Reduction |
|---|---:|---:|---:|
| tiny detector, 736×1184 | 59.66 ms | 49.78 ms | 16.6% |
| small detector, 736×1184 | 147.31 ms | 127.84 ms | 13.2% |
| tiny recognizer, width 64 | 0.441 ms | 0.409 ms | 7.3% |
| tiny recognizer, width 320 | 1.914 ms | 1.626 ms | 15.0% |
| small recognizer, width 96 | 2.934 ms | 2.774 ms | 5.5% |
| small recognizer, width 320 | 9.131 ms | 8.624 ms | 5.6% |

On these six inputs, detector and tiny-recognizer arrays matched exactly.
Small-recognizer timestep argmax IDs matched; maximum probability differences
were 1.37e-6 at width 96 and 2.98e-6 at width 320. Random inputs are a weak check
of OCR quality: these results do not replace testing real documents, confidence
thresholds, multilingual text, and long lines.

An earlier diagnostic pass on 1.24.2 showed:

| Graph | Convolution kernel share | GELU share | Layout reorder share |
|---|---:|---:|---:|
| tiny detector | 41.8% | 12.6% | 23.5% |
| small detector | 49.2% | 10.3% | 25.3% |
| tiny recognizer, width 320 | 54.8% | 22.6% | 8.2% |
| small recognizer, width 320 | 66.6% | 12.5% | 5.3% |

Shares are instrumented kernel durations from one warm run, not end-to-end
stage shares or hardware-stall classifications. Convolution time itself may
include cache/memory stalls. The first 1.29 profile reduced detector reorder
share to approximately 13.5% / 16.7%, and GELU duration also fell. This aligns
with upstream improvements to the [NCHWc layout transformer](https://github.com/microsoft/onnxruntime/pull/27691)
and [activation handling](https://github.com/microsoft/onnxruntime/pull/27821).

### Priority order

1. **Upgrade the inference runtime and validate the complete Rust pipeline.**
   This is the best measured candidate that retains FP32 weights. The shipped
   Rust dependency embedded ORT 1.24.2 when this follow-up was written (1.28.0
   since v1.0.4, see the update above); installing a newer Python ORT does not
   upgrade the linked runtime. Integrate compatible native binaries/bindings, run real
   OCR comparisons, and build every supported platform before changing the
   package default. Recompiling Rust with `target-cpu=native` does not rebuild
   or retune the separately supplied ONNX Runtime kernels.

2. **Evaluate calibrated INT8 convolution plus MatMul.** The previous dynamic
   MatMul-only probe misses the dominant convolution backbone. W8A8 can reduce
   quantized weight/activation storage and use integer dot-product kernels; it
   does not guarantee a fourfold whole-pipeline speedup. The host exposes
   AVX512-VNNI. Start with per-channel S8S8 QDQ, then measure actual optimized
   kernels, conversion costs, detection recall, character error rate, and
   confidence behavior on representative calibration/holdout images. Keep FP32
   fallback on unsupported or slower hardware. ORT recommends static
   quantization for CNNs and S8S8 QDQ as the initial CPU configuration in its
   [quantization guidance](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
   Merely storing FP16/BF16 weights is not enough: the selected CPU provider
   needs efficient kernels for the entire operator chain.

3. **Keep convolution, activation, and residual operations in the same layout.**
   The measured reorder/GELU cost makes this a better target than Python or text
   formatting. First inspect what the newer runtime still leaves unfused.
   Further gains may require custom kernels or a CPU compiler/backend that
   fuses these operations and tiles intermediates into cache. Benchmark a whole
   subgraph: isolated fast kernels can lose their advantage to conversion and
   dispatch overhead. ORT already performs level-3 layout optimization, so
   another generic “enable optimizations” flag is insufficient. Hardware-specific
   optimized graphs must match the target environment, as described in the
   [graph optimization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html).

4. **Tune recognition concurrency for cache locality after the kernel changes.**
   The present shared prepacked weights and bounded worker pools are a good
   baseline. More active workers also mean more live activations and independent
   session arenas. A smaller pool or width-compatible batches could improve
   reuse; it needs representative page measurements on the actual host. Batch
   size increases arithmetic intensity by reusing weights, which can move a
   workload toward a compute limit while still making it faster. This VM's
   reported cache topology is not sufficient evidence for automatic CCD pinning.

5. **Consider a fused recognition projection/softmax/top-1 kernel only if its
   residual share warrants it.** At width 320 the current output is 1,104,960
   bytes for tiny or 2,993,600 bytes for small; IDs plus probabilities need only
   480 bytes. A fused kernel could avoid writing and rescanning the full
   probability tensor. All classes still participate in confidence normalization;
   removing softmax or pruning the alphabet changes the API semantics. This is
   a smaller target than the convolution backbone, especially for small.

### Options tested without a consistent win

The first probe compared dynamic shapes, exact fixed input shapes, compact
outputs, and both together. Five timed calls per variant alternated forward and
reverse execution order. Each variant had its own warmed session, so its
absolute times should not be compared to the single-session runtime table.

| Recognizer | Dynamic | Fixed shape | Compact output | Fixed + compact |
|---|---:|---:|---:|---:|
| tiny, width 64 | 0.557 ms | 0.613 ms | 0.635 ms | 0.570 ms |
| tiny, width 320 | 2.402 ms | 2.172 ms | 2.311 ms | 2.247 ms |
| small, width 96 | 3.275 ms | 3.390 ms | 3.559 ms | 3.410 ms |
| small, width 320 | 10.150 ms | 10.774 ms | 10.581 ms | 11.648 ms |

Compact output appends ONNX ArgMax and ReduceMax after the existing Softmax.
It preserves the tested IDs/probabilities exactly but **still materializes the
full internal probability tensor** and adds reduction kernels. It is not the
fused kernel proposed above. The production Rust path already borrows ORT
outputs without a full tensor copy. These results do not support shipping
compact output as a generic speed improvement.

Fixed shapes did not consistently improve recognizer timing. The small detector
improved in the initial five-sample test (186.3→171.5 ms), while tiny did not
(70.9→70.8 ms). This is a candidate for a recurring, fixed-resolution workload,
not justification for a session cache spanning arbitrary image sizes. That
cache could multiply memory consumption and startup costs. Recognition width
bucketing also introduces padding that can erase specialization gains.

### What would establish a bandwidth limit

Use a roofline measurement at the relevant memory level: cache and DRAM have
different attainable bandwidths. Compute and logical tensor sizes alone cannot
classify the bottleneck. The recognizer weights are approximately 4.21 MiB and
20.10 MiB; reuse from cache is plausible, although activations, packed weights,
other workers, and actual cache topology determine residency.

The probe reports resolved Conv/MatMul FLOPs and original-graph edge bytes.
Those bytes include identities and do not account for optimizer fusion, tiling,
packing, cache hits, or physical loads/stores. Some small-model shapes remain
unresolved and are explicitly counted. **Do not divide these logical bytes by
latency and label the result DRAM bandwidth.**

To demonstrate the target, collect actual memory-controller traffic and compare
with sustainable bandwidth measured on the same host/CPU allocation, alongside
cache misses, IPC, vector utilization, and thread-scaling curves. Cache-miss
counts alone are not a reliable byte counter. This guest has no exposed uncore
memory-controller event source and no installed `perf` executable; no direct
DRAM-bandwidth or stall measurement was obtained. No PMU permissions, drivers,
or host settings were changed. Virtualized counter availability depends on the
hypervisor, as documented by [AMD](https://docs.amd.com/r/en-US/57368-uProf-user-guide/Virtualization-Support).

A suitable success criterion is reduced p50/p95 OCR latency at unchanged agreed
accuracy, plus evidence that the remaining dominant kernels approach their
measured compute/cache/memory limit. Full-machine bandwidth saturation was not
attempted after the earlier system disruption.

### Reproduce and inspect

Added [memory_probe.py](../benchmarks/memory_probe.py); it modifies candidate graphs
only in memory. Install `numpy`, `onnx`, and the chosen `onnxruntime` version in
an isolated environment, then run from the repository root:

```bash
# Choose CPUs available to your process; these were available on this host.
taskset -c 0,2 nice -n 10 python benchmarks/memory_probe.py --detector
# Matched runtime comparison, with one candidate session at a time:
taskset -c 0,2 nice -n 10 python benchmarks/memory_probe.py \
    --detector --variants dynamic --repeat 7 --output-dir target/probe-arrays
```

Raw timed samples, graph estimates, profiles, and numerical comparisons are in:

- [Variant probe, ORT 1.24.2](../benchmarks/results/memory-probe-ort-1.24.2.jsonl)
- [Runtime baseline, ORT 1.24.2](../benchmarks/results/memory-runtime-1.24.2.jsonl)
- [Runtime candidate, ORT 1.29.0](../benchmarks/results/memory-runtime-1.29.0.jsonl)
- [Cross-runtime numerical comparison](../benchmarks/results/memory-runtime-numerics.jsonl)

No production defaults, dependencies, model files, or release tags were changed
in this follow-up. The probe executed successfully for both bundled models,
both stages, all listed variants, and both runtime versions.
