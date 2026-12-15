//! Opt-in OpenVINO inference backend (`openvino-backend` cargo feature).
//!
//! Build requirements: OpenVINO native libs (>= 2026.0; CI pins 2026.4.1)
//! plus libclang for bindgen. build.rs refuses to vendor a runtime that lacks
//! the 2026 `ov_core_set_properties` C entry point, which `set_core_properties`
//! below calls.
//! Two knobs, different jobs:
//!   PATH (or OV_INSTALL_DIR) — where openvino-sys finds libs to LINK
//!     against at compile time;
//!   OV_LIB_DIR — where build.rs copies the vendored runtime DLLs/so's from
//!     into the wheel (self-contained install, no user-side setup).
//! On Windows a `pip install openvino` covers both:
//!   $env:LIBCLANG_PATH='<python>/Lib/site-packages/clang/native'
//!   $env:PATH='<python>/Lib/site-packages/openvino/libs;' + $env:PATH
//!   $env:OV_LIB_DIR='<python>/Lib/site-packages/openvino/libs'
//! Default builds never compile this module; the `*-ov` CI jobs build and
//! test the OpenVINO wheels for linux x86_64, windows x64 and macOS arm64.
//!
//! Model format note: openvino-rs 0.11 reads IR (`.xml` + `.bin`), not ONNX.
//! IR assets are converted offline from the `.onnx` files
//! (`ov.convert_model` + `ov.save_model`) and pinned per OpenVINO version.
//! Layout mirrors the ONNX layout: `{dir}/{size}/det.xml`, `det.bin`,
//! `rec.xml`, `rec.bin`.
//!
//! Recognition uses one static-shape compile per active width bucket (see
//! `REC_BUCKETS`). Only buckets at or above the resolved `rec_min_width` are
//! compiled, so the medium default (320) never pays for narrow buckets and
//! `rec_min_width=320` restores the 320-floor set on any size. Dynamic
//! shapes cost OV its whole lead over ORT (benchmarked ~3% faster dynamic
//! vs ~35% static on tiny crops), so every crop runs at its bucket width
//! with zero padding on the right (trailing blanks under CTC).
//! Batches are always singletons (`rec_batch` is clamped to 1): batching
//! would need a compile per (batch, width) combination. Recognition
//! infer requests are created lazily per (worker, bucket) on first use
//! (see `recognize_texts`), not at construction: `openvino-rs` zero-fills
//! every request tensor at creation, so eager creation would resident
//! ~41-101 MiB/worker of tensors for buckets an engine may never run.
//! The detector request stays eager (one request, dynamic tensors).
//! The CPU plugin may select bfloat16 compute by default on supporting
//! hardware; that precision default (not bucket padding) is the main
//! reason OV text/confidences can drift from the ORT FP32 path.

use crate::cv;
use crate::ocr::{
    check_det_dims, check_det_planes, check_det_spatial, check_rec_batch, check_rec_rank,
    crop_boxes, crop_geometry, ctc_decode, det_input_dims, fill_det_input, filter_results,
    plan_rec_batches, postprocess_det, quad_to_box4, rec_width, resize_to_tensor, run_rec_jobs,
    split_page_results, stack_pages, DetParams, ImageRgb, OcrResult, REC_H,
};
use openvino::{
    CompiledModel, Core, DeviceType, ElementType, InferRequest, PartialShape, Shape, Tensor,
};
use std::sync::Arc;

/// Static rec width buckets, sorted ascending and covering the full
/// `rec_width` range (floor 64 .. `REC_MAX_W` 3200). CTC ignores trailing
/// blanks, so padding to the bucket width does not change text by itself;
/// narrow buckets exist to avoid running short crops on a 320-wide tensor.
/// The set is measured (Phase 6, `.research/phase6-ov-buckets.md`): 64/96/
/// 128/192 cut short-crop work several-fold, while 256 and mid buckets
/// (384/448/512/768) each bought only ~1-2 further points of document
/// recognition time for another compiled model, so they stay out. Only the
/// suffix at or above the resolved `rec_min_width` is compiled per engine;
/// this table stays the global ceiling table for `rec_bucket` helpers.
pub const REC_BUCKETS: [usize; 11] = [64, 96, 128, 192, 320, 640, 960, 1280, 1600, 2240, 3200];

/// Bucket index for a recognition width (ceiling into `REC_BUCKETS`).
pub fn rec_bucket_idx(w: usize) -> usize {
    for (i, &b) in REC_BUCKETS.iter().enumerate() {
        if w <= b {
            return i;
        }
    }
    REC_BUCKETS.len() - 1
}

/// Bucket width for a recognition width.
pub fn rec_bucket(w: usize) -> usize {
    REC_BUCKETS[rec_bucket_idx(w)]
}

/// Index of the first compiled bucket for a resolved `rec_min_width`: the
/// first bucket `>= rec_min_width`. `rec_width` clamps every crop to at
/// least `rec_min_width`, so no crop can select a bucket before this index
/// and the active compiled set is always the suffix from here. A minimum
/// above the widest bucket (rejected by engine validation) clamps to the
/// last bucket so the engine still compiles something runnable.
pub fn active_bucket_start(rec_min_width: usize) -> usize {
    for (i, &b) in REC_BUCKETS.iter().enumerate() {
        if b >= rec_min_width {
            return i;
        }
    }
    REC_BUCKETS.len() - 1
}

/// Number of buckets compiled for a resolved `rec_min_width`.
pub fn active_bucket_count(rec_min_width: usize) -> usize {
    REC_BUCKETS.len() - active_bucket_start(rec_min_width)
}

/// Loaded backend probe: OpenVINO runtime version string.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub fn runtime_version() -> String {
    let v = openvino::version();
    format!("{} ({})", v.description, v.build_number)
}

fn ov_err(ctx: &str, e: impl std::fmt::Debug) -> String {
    format!("openvino {ctx}: {e:?}")
}

/// Set CPU properties through the C API's non-variadic
/// `ov_core_set_properties(core, device_name, n, *const ov_property_t)`.
///
/// `openvino` 0.11's `Core::set_property`/`set_properties` route through an
/// `openvino-sys` binding that declares the *variadic*
/// `ov_core_set_property` with fixed arguments. That works on x86-64 by
/// luck (a variadic callee reads the register save area, which the fixed-arg
/// call still fills), but it is wrong on Darwin arm64, where variadic
/// arguments travel on the stack and the callee dereferences garbage
/// (observed as a segfault in CI). The `_properties` entry point exists
/// precisely for FFI callers: an ABI-stable struct array. The crate still
/// exposes no `Core` accessor, so recover the raw pointer from its
/// single-pointer representation. Drop once `openvino` wraps the
/// non-variadic call.
fn set_core_properties(core: &Core, device: &str, props: &[(&str, String)]) -> Result<(), String> {
    use std::ffi::CString;

    let ptr: *const openvino_sys::ov_core_t = unsafe { std::mem::transmute_copy(core) };
    let c_device = CString::new(device).map_err(|e| e.to_string())?;
    let owned: Vec<(CString, CString)> = props
        .iter()
        .map(|(k, v)| {
            Ok((
                CString::new(*k).map_err(|e| e.to_string())?,
                CString::new(v.as_str()).map_err(|e| e.to_string())?,
            ))
        })
        .collect::<Result<_, String>>()?;
    let ov_props: Vec<openvino_sys::ov_property_t> = owned
        .iter()
        .map(|(k, v)| openvino_sys::ov_property_t {
            key: k.as_ptr(),
            value: v.as_ptr().cast(),
        })
        .collect();
    let status = unsafe {
        openvino_sys::ov_core_set_properties(
            ptr,
            c_device.as_ptr(),
            ov_props.len(),
            ov_props.as_ptr(),
        )
    };
    if status == openvino_sys::ov_status_e::OK {
        Ok(())
    } else {
        Err(format!(
            "ov_core_set_properties on {device} failed: {status:?}"
        ))
    }
}

/// Minimum OpenVINO runtime this module supports. The bindings accept
/// `>= 2025.1`, but `set_core_properties` calls the non-variadic
/// `ov_core_set_properties` C entry point, which was added in 2026.x; the
/// vendored wheel runtime and the CI pin are 2026.4.1. build.rs probes the
/// vendored lib for the symbol; this guards runtime-linking/custom setups.
const MIN_RUNTIME: (usize, usize) = (2026, 0);

/// Error when the linked runtime is older than [`MIN_RUNTIME`].
fn ensure_runtime_supported() -> Result<(), String> {
    let version = openvino::version();
    let mut parts = version.build_number.split(['.', '-']);
    let (Some(year), Some(minor)) = (
        parts.next().and_then(|p| p.parse::<usize>().ok()),
        parts.next().and_then(|p| p.parse::<usize>().ok()),
    ) else {
        // Unrecognized version string: leave the check to the build probe.
        return Ok(());
    };
    if (year, minor) < MIN_RUNTIME {
        return Err(format!(
            "OpenVINO runtime {} is older than the required {}.{} (this build calls \
             ov_core_set_properties, which requires the 2026 API)",
            version.build_number, MIN_RUNTIME.0, MIN_RUNTIME.1
        ));
    }
    Ok(())
}

/// Validate one `OV_CACHE_DIR` value: empty means no cache; a path that
/// exists as a file, or cannot be created, warns and disables the cache
/// (same warn-and-fall-back rule as the other parsed env values) instead
/// of failing engine construction. A usable path is created if missing
/// so OpenVINO only has to write blobs into it.
fn validate_ov_cache_dir(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let path = std::path::Path::new(raw);
    if path.exists() && !path.is_dir() {
        eprintln!("[readrs] ignoring OV_CACHE_DIR={raw:?}: not a directory");
        return None;
    }
    if let Err(e) = std::fs::create_dir_all(path) {
        eprintln!("[readrs] ignoring OV_CACHE_DIR={raw:?}: cannot create directory ({e})");
        return None;
    }
    Some(raw.to_string())
}

/// Opt-in OpenVINO compile cache (`OV_CACHE_DIR`): `None` (unset or
/// unusable) writes nothing to disk; `Some` is passed as the `CACHE_DIR`
/// core property on both cores so warm starts reuse compiled blobs.
fn ov_cache_dir() -> Option<String> {
    let raw = std::env::var("OV_CACHE_DIR").ok()?;
    validate_ov_cache_dir(&raw)
}

fn new_core(threads: usize, streams: usize, cache_dir: Option<&str>) -> Result<Core, String> {
    ensure_runtime_supported()?;
    let core = Core::new().map_err(|e| ov_err("Core::new", e))?;
    let mut props: Vec<(&str, String)> = vec![
        ("PERFORMANCE_HINT", "LATENCY".to_string()),
        ("INFERENCE_NUM_THREADS", threads.max(1).to_string()),
        ("NUM_STREAMS", streams.max(1).to_string()),
    ];
    if let Some(dir) = cache_dir {
        props.push(("CACHE_DIR", dir.to_string()));
    }
    set_core_properties(&core, "CPU", &props).map_err(|e| ov_err("set CPU properties", e))?;
    Ok(core)
}

struct OvRecWorker {
    /// One slot per active bucket; index is the global bucket index minus
    /// the engine's `first_active`. Slots start empty and are filled
    /// lazily on first use (see `recognize_texts`); each filled request's
    /// own input tensor is filled in place per crop (see
    /// `rec_single_run`), so there is no staging buffer to keep in sync.
    requests: Vec<Option<InferRequest>>,
}

/// Active-bucket offsets (global bucket index minus `first_active`) for
/// the widths in one recognition call, sorted and deduplicated. Widths
/// come from `rec_width`, which clamps to at least the engine floor, so
/// every offset is inside the active slice.
fn needed_bucket_offsets(rec_widths: &[usize], first_active: usize) -> Vec<usize> {
    let active = REC_BUCKETS.len() - first_active;
    let mut seen = vec![false; active];
    for &w in rec_widths {
        seen[rec_bucket_idx(w) - first_active] = true;
    }
    (0..active).filter(|&i| seen[i]).collect()
}

/// Fill any empty `(worker, bucket)` slots for the buckets in `needed`
/// on every worker, sequentially, via `create(bucket_offset)`. A creation
/// failure returns immediately and leaves that slot empty (slots filled
/// earlier stay valid), so a later call retries the missing ones.
fn ensure_rec_requests<T>(
    slots: &mut [&mut Vec<Option<T>>],
    needed: &[usize],
    mut create: impl FnMut(usize) -> Result<T, String>,
) -> Result<(), String> {
    for worker_slots in slots.iter_mut() {
        for &bi in needed {
            if worker_slots[bi].is_none() {
                worker_slots[bi] = Some(create(bi)?);
            }
        }
    }
    Ok(())
}

/// OpenVINO twin of `ocr::Engine`: same pipeline stages, thresholds, and
/// output contract; only the inference calls differ. See module docs for the
/// bucketing and singleton-batch constraints.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct OvEngine {
    det_model: String,
    rec_model: String,
    det_request: InferRequest,
    /// Reused detector tensor + its dims; recreated when the shape changes.
    det_tensor: Option<Tensor>,
    det_tw: usize,
    det_th: usize,
    rec: Vec<OvRecWorker>,
    // Compiled models own the weights and must outlive every request.
    // Declared AFTER the workers so drops run requests-first.
    _det_compiled: CompiledModel,
    _rec_compiled: Vec<CompiledModel>,
    pub workers: Arc<rayon::ThreadPool>,
    /// Global `REC_BUCKETS` index of the first compiled bucket for this
    /// engine's resolved `rec_min_width`; per-worker request index is the
    /// global bucket index minus this offset.
    first_active: usize,
    rec_min_width: usize,
    det_min_side: i64,
    det_threads: usize,
    rec_threads: usize,
    threads: usize,
    chars: Vec<String>,
    box_thresh: f32,
    det_thresh: f32,
    det_unclip_ratio: f64,
    det_max_candidates: usize,
    text_score: f32,
    det_use_dilation: bool,
    det_max_side: i64,
}

impl OvEngine {
    /// Build from IR files (`{xml,bin}` pairs converted offline from ONNX).
    /// `rec_batch` is always clamped to singleton batches (see module docs).
    pub fn from_files(
        det_xml: (&str, &[u8]),
        det_bin: (&str, &[u8]),
        rec_xml: (&str, &[u8]),
        rec_bin: (&str, &[u8]),
        char_dict: Vec<String>,
        resolved: &crate::engine::ResolvedEngineConfig,
    ) -> Result<Self, String> {
        let threads = resolved.threads;
        let det_threads = resolved.det_threads;
        let rec_pool = resolved.rec_pool;
        let pool = rec_pool.clamp(1, threads.max(1));
        let per = (threads / pool).max(1);
        let workers = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(
                    crate::engine::env_usize("RAYON_NUM_THREADS")
                        .unwrap_or(threads)
                        .min(threads)
                        .max(1),
                )
                .build()
                .map_err(|e| format!("rayon pool: {e}"))?,
        );
        // Load IR from the bytes that were already verified by the caller.
        // Re-reading a path here would leave a window in which a writable
        // cache could be swapped for different content after verification.
        let read_ir = |core: &mut Core, ctx: String, xml: (&str, &[u8]), bin: (&str, &[u8])| {
            let shape = Shape::new(&[bin.1.len() as i64]).map_err(|e| ov_err(&ctx, e))?;
            let mut weights = Tensor::new(ElementType::U8, &shape).map_err(|e| ov_err(&ctx, e))?;
            weights
                .get_raw_data_mut()
                .map_err(|e| ov_err(&ctx, e))?
                .copy_from_slice(bin.1);
            core.read_model_from_buffer(xml.1, Some(&weights))
                .map_err(|e| ov_err(&ctx, e))
        };
        // One optional compile cache for both cores (see `ov_cache_dir`).
        let cache_dir = ov_cache_dir();
        // Detector: one dynamic compile (per-image shapes vary; benchmarked
        // still far below ORT). Single request, so exactly one stream;
        // OV_NUM_STREAMS never reaches the detector core.
        let mut core_det = new_core(det_threads.max(1), 1, cache_dir.as_deref())?;
        let det_ir = read_ir(
            &mut core_det,
            format!("read det IR {}", det_xml.0),
            det_xml,
            det_bin,
        )?;
        let mut det_compiled = core_det
            .compile_model(&det_ir, DeviceType::CPU)
            .map_err(|e| ov_err("compile det", e))?;
        let det_request = det_compiled
            .create_infer_request()
            .map_err(|e| ov_err("det request", e))?;
        // Recognizer: one static compile per active bucket, with a lazily
        // filled request slot per (worker, bucket) warmed up before each
        // dispatch (see `recognize_texts`) so dynamic job claiming never
        // blocks on shape. One stream per worker by default; the pool (not
        // per-request threading) is the parallelism mechanism, mirroring
        // the ORT backend's design. AUTO would give every bucket compile
        // its own full stream set and oversubscribe badly, so the count is
        // capped unless OV_NUM_STREAMS overrides it (invalid/zero values
        // warn and fall back via `env_usize`).
        let rec_streams = crate::engine::env_usize("OV_NUM_STREAMS")
            .unwrap_or_else(|| pool.min(4))
            .max(1);
        let mut core_rec = new_core(per, rec_streams, cache_dir.as_deref())?;
        // Parse the IR once; each active bucket reshapes the same model
        // and compiles from it (compile does not consume the model). Only
        // buckets at or above the resolved `rec_min_width` compile: crops
        // clamp to that width, so narrower buckets are unreachable.
        let first_active = active_bucket_start(resolved.rec_min_width);
        let active_buckets = &REC_BUCKETS[first_active..];
        let mut rec_ir = read_ir(
            &mut core_rec,
            format!("read rec IR {}", rec_xml.0),
            rec_xml,
            rec_bin,
        )?;
        let mut rec_compiled = Vec::with_capacity(active_buckets.len());
        for &b in active_buckets {
            rec_ir
                .reshape_single_input(
                    &PartialShape::new_static(4, &[1, 3, REC_H as i64, b as i64])
                        .map_err(|e| ov_err("bucket shape", e))?,
                )
                .map_err(|e| ov_err("reshape rec", e))?;
            rec_compiled.push(
                core_rec
                    .compile_model(&rec_ir, DeviceType::CPU)
                    .map_err(|e| ov_err("compile rec", e))?,
            );
        }
        let mut rec = Vec::with_capacity(pool);
        for _ in 0..pool {
            // No infer requests yet: slots are filled lazily on first use
            // (see `recognize_texts`), so construction resident-allocates
            // only the compiled bucket models, not per-bucket tensors
            // for widths this engine may never run.
            let requests = (0..active_buckets.len()).map(|_| None).collect();
            rec.push(OvRecWorker { requests });
        }
        // CHARS = ["blank"] + dict + [" "]
        let mut chars = Vec::with_capacity(char_dict.len() + 2);
        chars.push("blank".to_string());
        chars.extend(char_dict);
        chars.push(" ".to_string());
        Ok(OvEngine {
            det_model: resolved.det_size.clone(),
            rec_model: resolved.rec_size.clone(),
            det_request,
            det_tensor: None,
            det_tw: 0,
            det_th: 0,
            rec,
            _det_compiled: det_compiled,
            _rec_compiled: rec_compiled,
            workers,
            first_active,
            rec_min_width: resolved.rec_min_width,
            det_min_side: resolved.det_min_side,
            det_threads,
            rec_threads: per,
            threads,
            chars,
            box_thresh: resolved.det_params.box_thresh,
            det_thresh: resolved.det_params.det_thresh,
            det_unclip_ratio: resolved.det_params.det_unclip_ratio,
            det_max_candidates: resolved.det_params.det_max_candidates,
            text_score: resolved.text_score,
            det_use_dilation: resolved.det_params.det_use_dilation,
            det_max_side: resolved.det_max_side,
        })
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub fn settings(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("threads", self.threads),
            ("backend_ov", 1),
            ("det_threads", self.det_threads),
            ("rec_workers", self.rec.len()),
            ("rec_threads", self.rec_threads),
            ("rayon_threads", self.workers.current_num_threads()),
            ("rec_batch", 1),
            // Active compiled bucket count for this engine (suffix of
            // REC_BUCKETS at/above rec_min_width), not the table length.
            ("rec_buckets", active_bucket_count(self.rec_min_width)),
            ("rec_min_width", self.rec_min_width),
            ("det_min_side", self.det_min_side as usize),
            ("det_max_side", self.det_max_side as usize),
            ("det_max_candidates", self.det_max_candidates),
            ("det_use_dilation", usize::from(self.det_use_dilation)),
        ]
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub fn model_names(&self) -> Vec<(&'static str, String)> {
        vec![
            ("det_model_size", self.det_model.clone()),
            ("rec_model_size", self.rec_model.clone()),
        ]
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub fn det_settings(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("det_thresh", self.det_thresh as f64),
            ("det_box_thresh", self.box_thresh as f64),
            ("det_unclip_ratio", self.det_unclip_ratio),
            ("text_score", self.text_score as f64),
        ]
    }

    pub fn run(&mut self, img: &ImageRgb) -> Result<Vec<OcrResult>, String> {
        let workers = Arc::clone(&self.workers);
        workers.install(|| {
            let (crops, boxes) = self.detect_crops(img)?;
            Ok(self
                .recognize(&crops, &boxes)?
                .into_iter()
                .flatten()
                .collect())
        })
    }

    pub fn run_many(&mut self, images: Vec<ImageRgb>) -> Result<Vec<Vec<OcrResult>>, String> {
        let workers = Arc::clone(&self.workers);
        workers.install(|| {
            // Each page is dropped as soon as its crops exist, so full-page
            // RGB buffers do not stay resident through shared recognition.
            let mut pages = Vec::with_capacity(images.len());
            for img in images {
                pages.push(self.detect_crops(&img)?);
            }
            let (crops, boxes, counts) = stack_pages(pages);
            let recognized = self.recognize(&crops, &boxes)?;
            Ok(split_page_results(recognized, &counts))
        })
    }

    /// Read pre-cropped lines without detecting; `(text, confidence)` per crop, in order.
    pub fn rec(&mut self, crops: &[ImageRgb]) -> Result<Vec<(String, f32)>, String> {
        let workers = Arc::clone(&self.workers);
        workers.install(|| self.recognize_texts(crops))
    }

    /// Find text boxes without reading; axis-aligned `[l, t, r, b]`, source coords.
    pub fn det(&mut self, img: &ImageRgb) -> Result<Vec<[i32; 4]>, String> {
        let workers = Arc::clone(&self.workers);
        workers.install(|| {
            let boxes = self.detect_boxes(img)?;
            // Boxes whose crop would be empty are dropped from `ocr` output, so
            // keep `det` aligned with it without extracting the crops.
            Ok(boxes
                .iter()
                .filter(|q| crop_geometry(q).is_some())
                .map(quad_to_box4)
                .collect())
        })
    }

    fn detect_crops(
        &mut self,
        img: &ImageRgb,
    ) -> Result<(Vec<ImageRgb>, Vec<[cv::Pt; 4]>), String> {
        let boxes = self.detect_boxes(img)?;
        Ok(crop_boxes(img, &boxes))
    }

    fn detect_boxes(&mut self, img: &ImageRgb) -> Result<Vec<[cv::Pt; 4]>, String> {
        let dbg = crate::engine::debug_enabled();
        let t0 = std::time::Instant::now();
        let (rw, rh) = det_input_dims(img, self.det_max_side, self.det_min_side);
        let tinf = std::time::Instant::now();
        // (Re)create the tensor only when the shape changes, then fill its
        // slice directly: no second full-size staging buffer or copy.
        let shape_changed = self.det_tensor.is_none() || self.det_tw != rw || self.det_th != rh;
        if shape_changed {
            let shape =
                Shape::new(&[1, 3, rh as i64, rw as i64]).map_err(|e| ov_err("det shape", e))?;
            self.det_tensor =
                Some(Tensor::new(ElementType::F32, &shape).map_err(|e| ov_err("det tensor", e))?);
            self.det_tw = rw;
            self.det_th = rh;
        }
        let tensor = self.det_tensor.as_mut().expect("det tensor set above");
        {
            let data = tensor
                .get_data_mut::<f32>()
                .map_err(|e| ov_err("det fill", e))?;
            fill_det_input(img, rw, rh, data);
        }
        let params = DetParams {
            box_thresh: self.box_thresh,
            det_thresh: self.det_thresh,
            det_unclip_ratio: self.det_unclip_ratio,
            det_max_candidates: self.det_max_candidates,
            det_use_dilation: self.det_use_dilation,
        };
        self.det_request
            .set_input_tensor(tensor)
            .map_err(|e| ov_err("det set_input", e))?;
        self.det_request
            .infer()
            .map_err(|e| ov_err("det infer", e))?;
        let out = self
            .det_request
            .get_output_tensor()
            .map_err(|e| ov_err("det output", e))?;
        let dims = out.get_shape().map_err(|e| ov_err("det out shape", e))?;
        let dims = dims.get_dimensions();
        check_det_dims(dims.len())?;
        check_det_planes(dims[0], dims[1])?;
        check_det_spatial(dims[2], dims[3])?;
        let (ph, pw) = (dims[2] as usize, dims[3] as usize);
        if dbg {
            eprintln!("[dbg]   det OV infer: {:.3}s", tinf.elapsed().as_secs_f64());
            eprintln!(
                "[dbg] det total ({}x{}): {:.3}s",
                rw,
                rh,
                t0.elapsed().as_secs_f64()
            );
        }
        let data = out.get_data::<f32>().map_err(|e| ov_err("det read", e))?;
        postprocess_det(img, data, pw, ph, params)
    }

    fn recognize(
        &mut self,
        crops: &[ImageRgb],
        kept_boxes: &[[cv::Pt; 4]],
    ) -> Result<Vec<Option<OcrResult>>, String> {
        let texts = self.recognize_texts(crops)?;
        Ok(filter_results(texts, kept_boxes, self.text_score))
    }

    fn recognize_texts(&mut self, crops: &[ImageRgb]) -> Result<Vec<(String, f32)>, String> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let dbg = crate::engine::debug_enabled();
        let t3 = std::time::Instant::now();
        let min_width = self.rec_min_width;
        let rec_widths: Vec<usize> = crops
            .iter()
            .map(|c| rec_width(c.w, c.h, min_width))
            .collect();
        // Singleton batches only: static bucket shapes make multi-crop
        // batches a (batch, width) compile matrix, so every crop runs alone
        // and the worker pool supplies the parallelism.
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by_key(|&i| rec_widths[i]);
        let batches = plan_rec_batches(&order, &rec_widths, usize::MAX, 1);
        let mut jobs: Vec<usize> = (0..batches.len()).collect();
        jobs.sort_by_key(|&i| std::cmp::Reverse(rec_widths[batches[i][0]]));
        // Pre-dispatch warm-up: sequentially create any missing requests
        // for the buckets this call uses, on every worker (jobs are
        // claimed dynamically, so any worker may take any bucket).
        // Creation needs `&mut CompiledModel`, which workers do not
        // hold, so it happens here on the calling thread instead of
        // inside the parallel run; a failure surfaces now, before any
        // job runs, with the same `rec request` context construction
        // used to raise at engine build time. Cost is a few ms per new
        // (worker, bucket) request, once per engine.
        let first_active = self.first_active;
        let needed = needed_bucket_offsets(&rec_widths, first_active);
        {
            let compiled = &mut self._rec_compiled;
            let mut slots: Vec<&mut Vec<Option<InferRequest>>> =
                self.rec.iter_mut().map(|w| &mut w.requests).collect();
            ensure_rec_requests(&mut slots, &needed, |bi| {
                compiled[bi]
                    .create_infer_request()
                    .map_err(|e| ov_err("rec request", e))
            })?;
        }
        let chars = &self.chars;
        let texts = run_rec_jobs(crops.len(), &mut self.rec, &batches, &jobs, |worker, bi| {
            debug_assert_eq!(batches[bi].len(), 1);
            let idx = batches[bi][0];
            rec_single_run(worker, crops, idx, rec_widths[idx], first_active, chars)
                .map(|r| vec![r])
        })?;
        if dbg {
            eprintln!(
                "[dbg] rec ({} crops): {:.3}s",
                crops.len(),
                t3.elapsed().as_secs_f64()
            );
        }
        Ok(texts)
    }
}

/// Run one singleton recognition crop on a worker's bucket request and CTC-decode it.
/// `w` already includes the engine's `rec_min_width` floor, so its global
/// bucket index is never before `first_active`.
fn rec_single_run(
    worker: &mut OvRecWorker,
    crops: &[ImageRgb],
    idx: usize,
    w: usize,
    first_active: usize,
    chars: &[String],
) -> Result<(String, f32), String> {
    let dbg = crate::engine::debug_enabled();
    let tp = std::time::Instant::now();
    let bucket = rec_bucket(w);
    let bi = rec_bucket_idx(w) - first_active;
    let c = &crops[idx];
    // resized width mirrors the ORT runner (ceil ratio, clamped to the tensor
    // width); buckets cover the full range so `bucket >= w` always holds.
    let ratio = c.w as f64 / c.h as f64;
    let resized_w = ((REC_H as f64 * ratio).ceil() as usize).min(bucket).max(1);
    // Fill the request's own input tensor in place: no per-crop tensor
    // allocation, staging copy, or set_input step. `resize_to_tensor`
    // rewrites every row and zeroes the padding tail on each call, so a
    // reused request never leaks a previous crop's pixels or padding.
    // The dispatch warm-up fills every slot this call can reach before
    // any job runs, so a missing slot is an internal bug: report it with
    // its bucket instead of creating one here (workers hold no compiled
    // models to create from).
    let req = worker.requests[bi]
        .as_mut()
        .ok_or_else(|| format!("openvino rec request: bucket {bucket} (slot {bi}) not created"))?;
    let mut tensor = req
        .get_input_tensor()
        .map_err(|e| ov_err("rec input tensor", e))?;
    {
        let data = tensor
            .get_data_mut::<f32>()
            .map_err(|e| ov_err("rec fill", e))?;
        resize_to_tensor(
            c,
            resized_w,
            REC_H,
            bucket,
            data,
            |v, _| (v as f32 / 255.0 - 0.5) / 0.5,
            false,
        );
    }
    let prep_s = tp.elapsed().as_secs_f64();
    let ti = std::time::Instant::now();
    req.infer().map_err(|e| ov_err("rec infer", e))?;
    let out = req
        .get_output_tensor()
        .map_err(|e| ov_err("rec output", e))?;
    let dims = out.get_shape().map_err(|e| ov_err("rec out shape", e))?;
    let dims = dims.get_dimensions();
    check_rec_rank(dims)?;
    // OpenVINO compiles singleton batches only; a batch > 1 would be decoded
    // as the first plane by CTC.
    check_rec_batch(dims[0], 1)?;
    let (t, cls) = (dims[1] as usize, dims[2] as usize);
    let infer_s = ti.elapsed().as_secs_f64();
    let tc = std::time::Instant::now();
    let data = out.get_data::<f32>().map_err(|e| ov_err("rec read", e))?;
    let res = ctc_decode(chars, data, t, cls)?;
    if dbg {
        eprintln!(
            "[dbg]     rec crop w={w} bucket={bucket}: prep {prep_s:.3}s infer {infer_s:.3}s ctc {:.3}s",
            tc.elapsed().as_secs_f64()
        );
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_cover_full_rec_range() {
        // Ceilings for the chosen set [64,96,128,192,320,640,...]:
        // 256 is deliberately absent and ceilings to 320.
        for (w, bucket) in [
            (0usize, 64usize),
            (64, 64),
            (65, 96),
            (96, 96),
            (97, 128),
            (128, 128),
            (129, 192),
            (192, 192),
            (193, 320),
            (256, 320),
            (320, 320),
            (321, 640),
            (640, 640),
            (641, 960),
            (1261, 1280),
            (1280, 1280),
            (1281, 1600),
            (3200, 3200),
            (3201, 3200),
            (99999, 3200),
        ] {
            assert_eq!(rec_bucket(w), bucket, "rec_bucket({w})");
            assert_eq!(REC_BUCKETS[rec_bucket_idx(w)], bucket, "idx({w})");
        }
        // widest bucket always fits the widest tensor the ORT path computes
        assert!(REC_BUCKETS.contains(&crate::ocr::REC_MAX_W));
        assert!(REC_BUCKETS.windows(2).all(|p| p[0] < p[1]), "sorted");
    }

    #[test]
    fn active_suffix_gates_by_rec_min_width() {
        // Defaults: tiny 64 compiles all, small 96 never compiles 64,
        // medium 320 compiles only the 320-floor suffix.
        assert_eq!(active_bucket_start(64), 0);
        assert_eq!(active_bucket_count(64), REC_BUCKETS.len());
        assert_eq!(active_bucket_start(96), 1);
        assert_eq!(active_bucket_count(96), REC_BUCKETS.len() - 1);
        assert_eq!(active_bucket_start(320), 4);
        assert_eq!(active_bucket_count(320), 7);
        // Non-bucket floors start at the next bucket up; the 320 floor
        // set is restored exactly by rec_min_width=320 on any size.
        assert_eq!(active_bucket_start(65), 1);
        assert_eq!(active_bucket_start(100), 2);
        assert_eq!(active_bucket_start(193), 4);
        assert_eq!(active_bucket_start(321), 5);
        assert_eq!(active_bucket_start(3200), REC_BUCKETS.len() - 1);
        assert_eq!(active_bucket_start(99999), REC_BUCKETS.len() - 1);
        // Every width at/above the floor maps inside the active slice.
        for floor in [64usize, 96, 320] {
            let start = active_bucket_start(floor);
            for w in [floor, 320, 321, 640, 3200] {
                let gi = rec_bucket_idx(w.max(floor));
                assert!(
                    gi >= start,
                    "floor {floor} width {w} idx {gi} before active {start}"
                );
                assert!(gi - start < active_bucket_count(floor));
            }
        }
    }

    #[test]
    fn ov_cache_dir_validation_disables_bad_paths() {
        assert_eq!(validate_ov_cache_dir(""), None);
        let base =
            std::env::temp_dir().join(format!("readrs-phase6-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let nested = base.join("nested/cache");
        assert_eq!(
            validate_ov_cache_dir(nested.to_str().unwrap()),
            Some(nested.to_string_lossy().into_owned())
        );
        assert!(nested.is_dir(), "usable cache dir is created");
        // A regular file is not a directory: warn-and-disable, no panic.
        let file = base.join("afile");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(validate_ov_cache_dir(file.to_str().unwrap()), None);
        let _ = std::fs::remove_dir_all(&base);
    }

    fn solid_crop(w: usize, h: usize, v: u8) -> ImageRgb {
        ImageRgb {
            w,
            h,
            data: vec![v; w * h * 3],
        }
    }

    #[test]
    fn reused_request_tensor_clears_padding_between_crops() {
        // Recognition fills each bucket request's tensor in place and reuses
        // it for the next crop (possibly a different width, possibly the
        // next bucket's request). The fill must leave no trace of the
        // previous crop: image area rewritten, padding tail zeroed.
        let norm = |v: u8, _: usize| (v as f32 / 255.0 - 0.5) / 0.5;
        let wide = solid_crop(200, REC_H, 255); // resized_w = 200 in bucket 320
        let narrow = solid_crop(40, REC_H, 0); // resized_w = 40 in bucket 320

        let mut reused = vec![123.0f32; 3 * REC_H * 320];
        resize_to_tensor(&wide, 200, REC_H, 320, &mut reused, norm, false);
        resize_to_tensor(&narrow, 40, REC_H, 320, &mut reused, norm, false);
        let mut fresh = vec![123.0f32; 3 * REC_H * 320];
        resize_to_tensor(&narrow, 40, REC_H, 320, &mut fresh, norm, false);
        assert_eq!(reused, fresh, "previous crop leaked into reused tensor");

        // Same check across a bucket switch: fill the 640-wide tensor after
        // a full-width 320 crop; result must equal a fresh fill.
        let full = solid_crop(320, REC_H, 255);
        let mut reused640 = vec![123.0f32; 3 * REC_H * 640];
        resize_to_tensor(
            &full,
            320,
            REC_H,
            320,
            &mut reused640[..3 * REC_H * 320],
            norm,
            false,
        );
        resize_to_tensor(&narrow, 40, REC_H, 640, &mut reused640, norm, false);
        let mut fresh640 = vec![123.0f32; 3 * REC_H * 640];
        resize_to_tensor(&narrow, 40, REC_H, 640, &mut fresh640, norm, false);
        assert_eq!(reused640, fresh640, "bucket switch leaked stale pixels");
    }

    #[test]
    fn needed_offsets_are_active_relative_sorted_and_deduplicated() {
        // Tiny floor (first_active 0): widths ceiling into global buckets.
        assert_eq!(needed_bucket_offsets(&[], 0), Vec::<usize>::new());
        assert_eq!(
            needed_bucket_offsets(&[64, 65, 100, 320, 330], 0),
            vec![0, 1, 2, 4, 5]
        );
        // Input order and duplicates do not matter; offsets stay sorted.
        assert_eq!(
            needed_bucket_offsets(&[3200, 64, 320, 64, 320], 0),
            vec![0, 4, 10]
        );
        // Small floor (first_active 1, bucket 64 unreachable): the same
        // widths map to active-relative offsets, never slot 0 for 64-wide
        // work (rec_width floors crops at 96 before this runs).
        assert_eq!(
            needed_bucket_offsets(&[96, 100, 128, 3200], 1),
            vec![0, 1, 9]
        );
        // Medium floor (first_active 4): 320/1280/3200 -> slots 0/3/6.
        assert_eq!(
            needed_bucket_offsets(&[320, 1280, 3200, 320], 4),
            vec![0, 3, 6]
        );
    }

    #[test]
    fn lazy_rec_slots_start_empty_and_grow_on_demand() {
        // `ensure_rec_requests` is generic over the request type, so a
        // fake `usize` token exercises the exact slot logic production
        // runs with `InferRequest` (which needs a real compiled model).
        use std::cell::Cell;

        let mut w0: Vec<Option<usize>> = vec![None; 4];
        let mut w1: Vec<Option<usize>> = vec![None; 4];
        // Engine construction creates no recognition requests.
        assert!(w0.iter().all(Option::is_none));
        assert!(w1.iter().all(Option::is_none));

        let created = Cell::new(0usize);

        // Labels-like call: only the used buckets, on both workers.
        {
            let mut slots: Vec<&mut Vec<Option<usize>>> = vec![&mut w0, &mut w1];
            ensure_rec_requests(&mut slots, &[0, 1], |bi| {
                created.set(created.get() + 1);
                Ok(bi)
            })
            .unwrap();
        }
        assert_eq!(w0, vec![Some(0), Some(1), None, None]);
        assert_eq!(w1, vec![Some(0), Some(1), None, None]);
        assert_eq!(created.get(), 4);

        // Repeat call reuses slots: nothing new is created.
        {
            let mut slots: Vec<&mut Vec<Option<usize>>> = vec![&mut w0, &mut w1];
            ensure_rec_requests(&mut slots, &[0, 1], |bi| {
                created.set(created.get() + 1);
                Ok(bi)
            })
            .unwrap();
        }
        assert_eq!(created.get(), 4);

        // Later wider call grows only the new bucket, on both workers;
        // the never-used bucket 2 slot stays empty.
        {
            let mut slots: Vec<&mut Vec<Option<usize>>> = vec![&mut w0, &mut w1];
            ensure_rec_requests(&mut slots, &[1, 3], |bi| {
                created.set(created.get() + 1);
                Ok(bi)
            })
            .unwrap();
        }
        assert_eq!(w0, vec![Some(0), Some(1), None, Some(3)]);
        assert_eq!(w1, vec![Some(0), Some(1), None, Some(3)]);
        assert_eq!(created.get(), 6);
    }

    #[test]
    fn lazy_slot_creation_failure_leaves_slot_empty_for_retry() {
        use std::cell::Cell;

        let mut w0: Vec<Option<usize>> = vec![None; 3];
        let mut w1: Vec<Option<usize>> = vec![None; 3];
        let fail_bucket_one = Cell::new(true);
        {
            let mut slots: Vec<&mut Vec<Option<usize>>> = vec![&mut w0, &mut w1];
            let err = ensure_rec_requests(&mut slots, &[0, 1, 2], |bi| {
                if bi == 1 && fail_bucket_one.get() {
                    Err("openvino rec request: boom".to_string())
                } else {
                    Ok(bi)
                }
            })
            .unwrap_err();
            assert!(err.contains("rec request"), "error keeps context: {err}");
        }
        // Worker 0 filled bucket 0 before the failure; the failed slot
        // stays empty, later buckets/workers were not attempted.
        assert_eq!(w0, vec![Some(0), None, None]);
        assert_eq!(w1, vec![None, None, None]);

        // Retry creates only the missing slots and reuses bucket 0.
        let created = Cell::new(0usize);
        {
            let mut slots: Vec<&mut Vec<Option<usize>>> = vec![&mut w0, &mut w1];
            ensure_rec_requests(&mut slots, &[0, 1, 2], |bi| {
                created.set(created.get() + 1);
                Ok(bi)
            })
            .unwrap();
        }
        assert_eq!(w0, vec![Some(0), Some(1), Some(2)]);
        assert_eq!(w1, vec![Some(0), Some(1), Some(2)]);
        assert_eq!(created.get(), 5);
    }
}
