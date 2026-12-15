//! Engine construction and the ORT/OpenVINO dispatch behind `OcrEngine`.

use crate::error::OcrError;
use crate::hardware;
#[cfg(feature = "python")]
use crate::input::{raw_to_image, RawInput};
use crate::layout;
use crate::ocr;
#[cfg(feature = "ort-backend")]
use crate::ocr::Engine;
use crate::ocr::ImageRgb;
use crate::output::{OcrLine, OcrOutput, RecognizedText};
#[cfg(feature = "openvino-backend")]
use crate::ov_backend;
use crate::preprocess;
#[cfg(feature = "openvino-backend")]
use crate::weights::{
    cache_dir_for, fetch_cached_with_hint, local_dict, parse_dict, BIG_DICT, TINY_DICT,
};
use crate::weights::{cache_root, check_size, resolve_cache_dir, resolve_model_dir};
#[cfg(feature = "ort-backend")]
use crate::weights::{resolve_det, resolve_rec};
#[cfg(feature = "python")]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex, MutexGuard};

/// Hard caps for user-supplied resource budgets. Constructor values above
/// these fail with `ValueError`; env values warn and clamp instead.
/// `MAX_DET_MAX_SIDE` bounds the detector input tensor (`3 * W * H` floats
/// with both sides at the cap).
pub(crate) const MAX_THREADS: usize = 1024;
pub(crate) const MAX_REC_BATCH: usize = 256;
pub(crate) const MAX_DET_MAX_SIDE: i64 = 8192;

/// Raw owned inputs for one engine construction, before any validation,
/// env override, or default is applied. `new_engine` resolves these once.
pub(crate) struct EngineConfig {
    pub(crate) backend: String,
    pub(crate) model_size: String,
    pub(crate) det_model_size: Option<String>,
    pub(crate) rec_model_size: Option<String>,
    pub(crate) model_dir: Option<std::path::PathBuf>,
    pub(crate) cache_dir: Option<std::path::PathBuf>,
    pub(crate) threads: Option<usize>,
    pub(crate) rec_batch: Option<usize>,
    pub(crate) det_max_side: Option<i64>,
    pub(crate) det_min_side: Option<i64>,
    pub(crate) rec_min_width: Option<usize>,
    pub(crate) det_thresh: Option<f32>,
    pub(crate) det_box_thresh: Option<f32>,
    pub(crate) det_unclip_ratio: Option<f64>,
    pub(crate) det_max_candidates: Option<usize>,
    pub(crate) text_score: Option<f32>,
    pub(crate) det_use_dilation: Option<bool>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            backend: default_backend().to_string(),
            model_size: "tiny".to_string(),
            det_model_size: None,
            rec_model_size: None,
            model_dir: None,
            cache_dir: None,
            threads: None,
            rec_batch: None,
            det_max_side: None,
            det_min_side: None,
            rec_min_width: None,
            det_thresh: None,
            det_box_thresh: None,
            det_unclip_ratio: None,
            det_max_candidates: None,
            text_score: None,
            det_use_dilation: None,
        }
    }
}

impl From<crate::api::EngineOptions> for EngineConfig {
    fn from(options: crate::api::EngineOptions) -> Self {
        Self {
            backend: options.backend.as_str().to_string(),
            model_size: options.model_size.as_str().to_string(),
            det_model_size: options.det_model_size.map(|s| s.as_str().to_string()),
            rec_model_size: options.rec_model_size.map(|s| s.as_str().to_string()),
            model_dir: options.model_dir,
            cache_dir: options.cache_dir,
            threads: options.threads,
            rec_batch: options.rec_batch,
            det_max_side: options.det_max_side,
            det_min_side: options.det_min_side,
            rec_min_width: options.rec_min_width,
            det_thresh: options.det_thresh,
            det_box_thresh: options.det_box_thresh,
            det_unclip_ratio: options.det_unclip_ratio,
            det_max_candidates: options.det_max_candidates,
            text_score: options.text_score,
            det_use_dilation: options.det_use_dilation,
        }
    }
}

/// Validated, normalized values shared by both backend constructors:
/// per-stage sizes, thread/pool budget, detector/recognition knobs, and the
/// resolved input limits. `rec_min_width` is included so OpenVINO bucket
/// gating can use it at construction.
pub(crate) struct ResolvedEngineConfig {
    pub(crate) det_size: String,
    pub(crate) rec_size: String,
    pub(crate) threads: usize,
    pub(crate) det_threads: usize,
    pub(crate) rec_pool: usize,
    pub(crate) det_params: ocr::DetParams,
    pub(crate) text_score: f32,
    pub(crate) det_max_side: i64,
    pub(crate) det_min_side: i64,
    pub(crate) rec_min_width: usize,
}

/// Construction result: engine, validated backend label, detection source,
/// recognition source, resolved model dir, resolved cache dir. The label and
/// provenance fields feed the Python `config` getter, which is feature-gated.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) struct EngineParts {
    pub(crate) engine: BackendEngine,
    pub(crate) backend: &'static str,
    pub(crate) det_source: &'static str,
    pub(crate) rec_source: &'static str,
    pub(crate) model_dir: Option<String>,
    pub(crate) cache_dir: String,
}

/// Inference backend behind an engine. One backend is compiled per released
/// wheel: ORT in the default wheel, OpenVINO in the `readrs-openvino`
/// wheel (`--no-default-features --features openvino-backend`). Enabling both
/// features at once is possible for local A/B builds.
#[cfg_attr(
    not(any(feature = "ort-backend", feature = "openvino-backend")),
    allow(dead_code)
)]
pub(crate) enum BackendEngine {
    #[cfg(feature = "ort-backend")]
    Ort(Engine),
    #[cfg(feature = "openvino-backend")]
    Ov(ov_backend::OvEngine),
    // Keeps the matches exhaustive so an unsupported build reports the
    // `compile_error!` in lib.rs instead of six E0004 errors.
    #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
    Unsupported,
}

#[cfg_attr(
    not(any(feature = "ort-backend", feature = "openvino-backend")),
    allow(unused_variables)
)]
impl BackendEngine {
    pub(crate) fn workers(&self) -> Arc<rayon::ThreadPool> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.workers.clone(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.workers.clone(),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }

    fn run(&mut self, img: &ImageRgb) -> Result<Vec<ocr::OcrResult>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.run(img).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.run(img),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }

    fn run_many(&mut self, images: Vec<ImageRgb>) -> Result<Vec<Vec<ocr::OcrResult>>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.run_many(images).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.run_many(images),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }

    fn rec(&mut self, crops: &[ImageRgb]) -> Result<Vec<(String, f32)>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.rec(crops).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.rec(crops),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }

    fn det(&mut self, img: &ImageRgb) -> Result<Vec<[i32; 4]>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.det(img).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.det(img),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }

    #[cfg(feature = "python")]
    pub(crate) fn settings(&self) -> Vec<(&'static str, usize)> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.settings(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.settings(),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }

    #[cfg(feature = "python")]
    pub(crate) fn model_names(&self) -> Vec<(&'static str, String)> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.model_names(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.model_names(),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }

    #[cfg(feature = "python")]
    pub(crate) fn det_settings(&self) -> Vec<(&'static str, f64)> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.det_settings(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.det_settings(),
            #[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
            BackendEngine::Unsupported => unreachable!("readrs requires a backend feature"),
        }
    }
}

/// One parser for every typed env value: a missing variable is silent, an
/// unparseable value warns once and falls back to the caller's default.
pub(crate) fn env_parsed<T: std::str::FromStr>(name: &str) -> Option<T> {
    let raw = std::env::var(name).ok()?;
    match raw.parse::<T>() {
        Ok(v) => Some(v),
        Err(_) => {
            eprintln!("[readrs] ignoring {name}={raw:?}: invalid value");
            None
        }
    }
}

/// Positive `usize` env: zero is rejected with a warning so it can never
/// silently become a default without the user noticing.
pub(crate) fn env_usize(name: &str) -> Option<usize> {
    match env_parsed::<usize>(name) {
        Some(0) => {
            eprintln!("[readrs] ignoring {name}=0: must be positive; using default");
            None
        }
        other => other,
    }
}

/// Float env: a parse failure warns instead of silently using the default.
fn env_float(name: &str) -> Option<f64> {
    env_parsed::<f64>(name)
}

/// Signed env (`OCR_DET_MIN_SIDE`); range validation belongs to the caller.
pub(crate) fn env_i64(name: &str) -> Option<i64> {
    env_parsed::<i64>(name)
}

/// Bounded env value for a capped setting: zero is rejected with a warning,
/// a value above `cap` warns and clamps to `cap`.
pub(crate) fn env_usize_capped(name: &str, cap: usize) -> Option<usize> {
    match env_usize(name) {
        Some(v) if v > cap => {
            eprintln!("[readrs] {name}={v} exceeds cap {cap}; using {cap}");
            Some(cap)
        }
        other => other,
    }
}

/// Canonical spellings only: `1`/`true`/`0`/`false` (case-insensitive).
fn parse_bool(raw: &str) -> Option<bool> {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" => Some(true),
        "0" | "false" => Some(false),
        _ => None,
    }
}

/// Reads a boolean env flag strictly: an unrecognized value is ignored with a
/// warning so a typo can neither flip nor silently disable a flag.
pub(crate) fn env_bool(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    match parse_bool(&raw) {
        Some(v) => Some(v),
        None => {
            eprintln!("[readrs] ignoring {name}={raw:?}: expected 1/0/true/false");
            None
        }
    }
}

/// Debug output is a strict boolean: `0`/`false` off, `1`/`true` on, and any
/// other value warns and stays off. Read per call so an env change (including
/// a test's `monkeypatch.setenv`) takes effect immediately.
pub(crate) fn debug_enabled() -> bool {
    env_bool("OCR_DEBUG").unwrap_or(false)
}

/// Map a backend string to exactly one canonical label. The returned value is
/// the single source of truth for `OcrEngine.backend` and `config["backend"]`.
pub(crate) fn validate_backend(backend: &str) -> Result<&'static str, OcrError> {
    match backend {
        "ort" => Ok("ort"),
        "ov" => Ok("ov"),
        other => Err(OcrError::invalid_argument(format!(
            "unknown backend {other:?}; expected 'ort' or 'ov'"
        ))),
    }
}

/// The one lock entry point for an engine mutex. A panic while the lock is
/// held poisons it permanently; fail with an actionable message instead of
/// leaking the raw `PoisonError` on every later call.
pub(crate) fn lock_engine<T>(engine: &Mutex<T>) -> Result<MutexGuard<'_, T>, String> {
    engine.lock().map_err(|_| {
        "the OCR engine is poisoned by an earlier panic; recreate the engine".to_string()
    })
}

/// Backend used when the caller passes none: the wheel's compiled runtime.
pub(crate) fn default_backend() -> &'static str {
    #[cfg(feature = "ort-backend")]
    {
        "ort"
    }
    #[cfg(not(feature = "ort-backend"))]
    {
        "ov"
    }
}

pub(crate) fn new_engine(config: EngineConfig) -> Result<EngineParts, OcrError> {
    let EngineConfig {
        backend,
        model_size,
        det_model_size,
        rec_model_size,
        model_dir,
        cache_dir,
        threads,
        rec_batch,
        det_max_side,
        det_min_side,
        rec_min_width,
        det_thresh,
        det_box_thresh,
        det_unclip_ratio,
        det_max_candidates,
        text_score,
        det_use_dilation,
    } = config;
    // sizes first: a bad model_size must fail even when both per-side sizes
    // override it, and every knob is validated before any cache/download work
    check_size(&model_size)?;
    let det_size = det_model_size.as_deref().unwrap_or(&model_size);
    let rec_size = rec_model_size.as_deref().unwrap_or(&model_size);
    check_size(det_size)?;
    check_size(rec_size)?;
    for (name, value, cap) in [
        ("threads", threads, MAX_THREADS),
        ("rec_batch", rec_batch, MAX_REC_BATCH),
    ] {
        match value {
            Some(0) => {
                return Err(OcrError::invalid_argument(format!(
                    "{name} must be positive"
                )))
            }
            Some(v) if v > cap => {
                return Err(OcrError::invalid_argument(format!(
                    "{name} must be at most {cap}; got {v}"
                )))
            }
            _ => {}
        }
    }
    if det_max_side.is_some_and(|v| v > 0 && v < 32) || det_min_side.is_some_and(|v| v < 0) {
        return Err(OcrError::invalid_argument(
            "det_max_side must be at least 32 (or <=0 for 4000); det_min_side must be nonnegative",
        ));
    }
    if let Some(v) = det_max_side.filter(|&v| v > MAX_DET_MAX_SIDE) {
        return Err(OcrError::invalid_argument(format!(
            "det_max_side must be at most {MAX_DET_MAX_SIDE} (or <=0 for 4000); got {v}"
        )));
    }
    // The env override for the detector floor is resolved exactly once here,
    // with the same nonnegativity rule as the argument. An unusable value
    // warns and falls back to `LIMIT_SIDE_LEN` in the resolved config below.
    let det_min_side = det_min_side.or_else(|| {
        let v = env_i64("OCR_DET_MIN_SIDE")?;
        if v < 0 {
            eprintln!("[readrs] ignoring OCR_DET_MIN_SIDE={v}: must be nonnegative");
            None
        } else {
            Some(v)
        }
    });
    // Short-label validation supports smaller tensors for tiny/small. Medium
    // retains the reference floor until it has equivalent coverage. The env
    // override gets the same range check as the argument (no silent clamp).
    let width = rec_min_width
        .or_else(|| env_usize("OCR_REC_MIN_WIDTH"))
        .unwrap_or(match rec_size {
            "tiny" => 64,
            "small" => 96,
            _ => 320,
        });
    if !(64..=3200).contains(&width) {
        return Err(OcrError::invalid_argument(format!(
            "rec_min_width must be between 64 and 3200; got {width}"
        )));
    }
    let det_thresh = det_thresh
        .or_else(|| env_float("OCR_DET_THRESH").map(|v| v as f32))
        .unwrap_or(ocr::DET_THRESH);
    if !(0.0..=1.0).contains(&det_thresh) {
        return Err(OcrError::invalid_argument(
            "det_thresh must be between 0.0 and 1.0",
        ));
    }
    let det_unclip_ratio = det_unclip_ratio
        .or_else(|| env_float("OCR_DET_UNCLIP_RATIO"))
        .unwrap_or(ocr::DET_UNCLIP_RATIO);
    if !(0.0..=5.0).contains(&det_unclip_ratio) {
        return Err(OcrError::invalid_argument(
            "det_unclip_ratio must be between 0.0 and 5.0",
        ));
    }
    let det_max_candidates = det_max_candidates
        .or_else(|| env_usize("OCR_DET_MAX_CANDIDATES"))
        .unwrap_or(ocr::DET_MAX_CANDIDATES);
    if !(1..=10000).contains(&det_max_candidates) {
        return Err(OcrError::invalid_argument(
            "det_max_candidates must be between 1 and 10000",
        ));
    }
    let text_score = text_score
        .or_else(|| env_float("OCR_TEXT_SCORE").map(|v| v as f32))
        .unwrap_or(ocr::TEXT_SCORE);
    if !(0.0..=1.0).contains(&text_score) {
        return Err(OcrError::invalid_argument(
            "text_score must be between 0.0 and 1.0",
        ));
    }
    let backend = validate_backend(&backend)?;
    let det_use_dilation = det_use_dilation
        .or_else(|| env_bool("OCR_DET_USE_DILATION"))
        .unwrap_or(false);
    // the per-size box default is known before any lookup; resolving the knob
    // here means an invalid value can never trigger a download first
    let box_default = if det_size == "tiny" { 0.40 } else { 0.45 };
    let det_box_thresh = det_box_thresh
        .or_else(|| env_float("OCR_DET_BOX_THRESH").map(|v| v as f32))
        .unwrap_or(box_default);
    if !(0.0..=1.0).contains(&det_box_thresh) {
        return Err(OcrError::invalid_argument(
            "det_box_thresh must be between 0.0 and 1.0",
        ));
    }
    let t = threads
        .unwrap_or_else(|| {
            env_usize_capped("OCR_THREADS", MAX_THREADS).unwrap_or_else(hardware::physical_cores)
        })
        .max(1);
    let dir = resolve_model_dir(model_dir.as_deref());
    let cache = cache_root(resolve_cache_dir(cache_dir.as_deref()).as_deref())?;
    let det_t = env_usize("OCR_DET_THREADS").unwrap_or(t.min(8)).clamp(1, t);
    // The one `det_max_side` normalization: unset keeps the 1600 default and
    // an explicit non-positive value restores the 4000 reference cap.
    let det_max = match det_max_side.unwrap_or(ocr::DEFAULT_DET_MAX_SIDE) {
        v if v <= 0 => ocr::MAX_SIDE_LIMIT,
        v => v,
    };
    let pool = env_usize("REC_POOL")
        .unwrap_or(if backend == "ov" {
            // Measured: the OV worker pool scales inversely past ~2 workers
            // (per-model stream contention across bucket compiles), while ORT
            // sessions scale with cores. Backend-specific default; override
            // with REC_POOL.
            2
        } else {
            t.min(if rec_size == "medium" { 8 } else { 32 })
        })
        .clamp(1, t);
    let resolved = ResolvedEngineConfig {
        det_size: det_size.to_string(),
        rec_size: rec_size.to_string(),
        threads: t,
        det_threads: det_t,
        rec_pool: pool,
        det_params: ocr::DetParams {
            box_thresh: det_box_thresh,
            det_thresh,
            det_unclip_ratio,
            det_max_candidates,
            det_use_dilation,
        },
        text_score,
        det_max_side: det_max,
        det_min_side: det_min_side.unwrap_or(ocr::LIMIT_SIDE_LEN),
        rec_min_width: width,
    };
    if backend == "ov" {
        #[cfg(feature = "openvino-backend")]
        return new_ov_engine(
            &resolved,
            model_dir.as_deref(),
            dir.as_deref(),
            cache.as_path(),
        );
        #[cfg(not(feature = "openvino-backend"))]
        return Err(OcrError::engine(
            "backend=\"ov\" needs a rebuild with `--features openvino-backend` \
             (plus OpenVINO native libs at build time)",
        ));
    }
    #[cfg(not(feature = "ort-backend"))]
    return Err(OcrError::engine(
        "backend=\"ort\" is not available in this OpenVINO-only build; \
         install the default readrs wheel for ONNX Runtime",
    ));
    #[cfg(feature = "ort-backend")]
    {
        let (det_bytes, det_source) = resolve_det(det_size, dir.as_deref(), cache.as_path())?;
        let (rec_bytes, dict, rec_source) = resolve_rec(rec_size, dir.as_deref(), cache.as_path())?;
        let rb = rec_batch.unwrap_or_else(|| {
            env_usize_capped("OCR_REC_BATCH", MAX_REC_BATCH).unwrap_or(ocr::DEFAULT_REC_BATCH)
        });
        let engine = BackendEngine::Ort(
            Engine::from_memory(&det_bytes, &rec_bytes, dict, rb, &resolved)
                .map_err(|e| OcrError::engine(format!("failed to init OCR engine: {e}")))?,
        );
        let dir_str = dir.map(|p| p.to_string_lossy().into_owned());
        let cache_str = cache.to_string_lossy().into_owned();
        Ok(EngineParts {
            engine,
            backend,
            det_source,
            rec_source,
            model_dir: dir_str,
            cache_dir: cache_str,
        })
    }
}

/// OpenVINO twin of the ORT construction path: same knobs, IR weights instead
/// of ONNX bytes. `rec_batch` is always singleton here (static bucket
/// shapes), so any user value is ignored and `config` reports 1.
#[cfg(feature = "openvino-backend")]
fn new_ov_engine(
    resolved: &ResolvedEngineConfig,
    explicit_dir: Option<&std::path::Path>,
    model_dir: Option<&std::path::Path>,
    cache_root: &std::path::Path,
) -> Result<EngineParts, OcrError> {
    // Weights resolve local-first, then cache/download — same contract as
    // ONNX. Explicit `model_dir` beats `OV_IR_DIR` (constructor beats env),
    // which beats the `READRS_MODEL_DIR` fallback.
    let ir_dir = resolve_ir_dir(explicit_dir, model_dir);
    let dict = match local_dict(ir_dir.as_deref(), &resolved.rec_size)? {
        Some(dict) => dict,
        None => parse_dict(if resolved.rec_size == "tiny" {
            TINY_DICT
        } else {
            BIG_DICT
        }),
    };
    let (det_xml_asset, det_bin_asset) = ir_det_assets(&resolved.det_size);
    let (rec_xml_asset, rec_bin_asset) = ir_rec_assets(&resolved.rec_size);
    let (det_xml, det_xml_bytes, det_xml_src) = ir_file_resolved(
        ir_dir.as_deref(),
        &resolved.det_size,
        "det.xml",
        det_xml_asset,
        cache_root,
    )?;
    let (det_bin, det_bin_bytes, det_bin_src) = ir_file_resolved(
        ir_dir.as_deref(),
        &resolved.det_size,
        "det.bin",
        det_bin_asset,
        cache_root,
    )?;
    let (rec_xml, rec_xml_bytes, rec_xml_src) = ir_file_resolved(
        ir_dir.as_deref(),
        &resolved.rec_size,
        "rec.xml",
        rec_xml_asset,
        cache_root,
    )?;
    let (rec_bin, rec_bin_bytes, rec_bin_src) = ir_file_resolved(
        ir_dir.as_deref(),
        &resolved.rec_size,
        "rec.bin",
        rec_bin_asset,
        cache_root,
    )?;
    let det_src = combine_sources(det_xml_src, det_bin_src);
    let rec_src = combine_sources(rec_xml_src, rec_bin_src);
    let det_xml_path = det_xml.to_string_lossy();
    let det_bin_path = det_bin.to_string_lossy();
    let rec_xml_path = rec_xml.to_string_lossy();
    let rec_bin_path = rec_bin.to_string_lossy();
    let engine = BackendEngine::Ov(
        ov_backend::OvEngine::from_files(
            (det_xml_path.as_ref(), det_xml_bytes.as_slice()),
            (det_bin_path.as_ref(), det_bin_bytes.as_slice()),
            (rec_xml_path.as_ref(), rec_xml_bytes.as_slice()),
            (rec_bin_path.as_ref(), rec_bin_bytes.as_slice()),
            dict,
            resolved,
        )
        .map_err(|e| OcrError::engine(format!("failed to init OV engine: {e}")))?,
    );
    let dir_str = ir_dir.map(|d| d.to_string_lossy().into_owned());
    let cache_str = cache_root.to_string_lossy().into_owned();
    Ok(EngineParts {
        engine,
        backend: "ov",
        det_source: det_src,
        rec_source: rec_src,
        model_dir: dir_str,
        cache_dir: cache_str,
    })
}

/// IR release asset names mirror the ONNX ones, with IR extensions. Published
/// to the pinned weights release by the `Models` workflow; downloaded on
/// demand exactly like ONNX weights.
#[cfg(feature = "openvino-backend")]
fn ir_det_assets(size: &str) -> (&'static str, &'static str) {
    match size {
        "tiny" => ("ppocrv6_tiny_det.xml", "ppocrv6_tiny_det.bin"),
        "small" => ("ppocrv6_small_det.xml", "ppocrv6_small_det.bin"),
        _ => ("ppocrv6_medium_det.xml", "ppocrv6_medium_det.bin"),
    }
}

#[cfg(feature = "openvino-backend")]
fn ir_rec_assets(size: &str) -> (&'static str, &'static str) {
    match size {
        "tiny" => ("ppocrv6_tiny_rec.xml", "ppocrv6_tiny_rec.bin"),
        "small" => ("ppocrv6_small_rec.xml", "ppocrv6_small_rec.bin"),
        _ => ("ppocrv6_medium_rec.xml", "ppocrv6_medium_rec.bin"),
    }
}

/// IR weight directory: explicit `model_dir` beats `OV_IR_DIR`, which beats
/// the `READRS_MODEL_DIR` fallback. Layout mirrors the ONNX layout:
/// `{dir}/{size}/{det.xml,det.bin,rec.xml,rec.bin}`. `None` means straight to
/// cache/download (first OV use fetches the release IR once, like ONNX).
#[cfg(feature = "openvino-backend")]
fn resolve_ir_dir(
    explicit: Option<&std::path::Path>,
    fallback: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    if let Some(path) = explicit.filter(|path| !path.as_os_str().is_empty()) {
        return Some(path.to_path_buf());
    }
    if let Ok(raw) = std::env::var("OV_IR_DIR") {
        if !raw.is_empty() {
            return Some(std::path::PathBuf::from(raw));
        }
    }
    fallback.map(std::path::Path::to_path_buf)
}

/// One IR file: local layout first, else the shared cache or a one-time
/// release download. Returns its path, the verified bytes, and
/// `local`/`cached`/`downloaded` with a single cache probe deciding the label.
/// The bytes are what gets loaded, so a writable cache cannot be swapped
/// between verification and model load. Local `model_dir` files are trusted by
/// design and are read once here, with I/O errors naming the path.
#[cfg(feature = "openvino-backend")]
fn ir_file_resolved(
    dir: Option<&std::path::Path>,
    size: &str,
    filename: &str,
    asset: &str,
    cache_root: &std::path::Path,
) -> Result<(std::path::PathBuf, Vec<u8>, &'static str), OcrError> {
    if let Some(path) = dir.map(|d| d.join(size).join(filename)) {
        if path.is_file() {
            let bytes = std::fs::read(&path).map_err(|e| {
                OcrError::io(format!("failed to read local IR {}: {e}", path.display()))
            })?;
            return Ok((path, bytes, "local"));
        }
    }
    let cache = cache_dir_for(size, cache_root);
    let (bytes, source) = fetch_cached_with_hint(
        &cache,
        filename,
        asset,
        size,
        "pass OV_IR_DIR or model_dir with local IR weights for offline use",
    )?;
    Ok((cache.join(filename), bytes, source))
}

/// One provenance value for a model whose XML and BIN files resolve
/// separately: the weaker source wins, so a downloaded half cannot hide
/// behind a cached or local one.
#[cfg(any(feature = "openvino-backend", test))]
fn combine_sources(a: &'static str, b: &'static str) -> &'static str {
    let rank = |s: &str| match s {
        "local" => 0,
        "cached" => 1,
        _ => 2,
    };
    if rank(a) >= rank(b) {
        a
    } else {
        b
    }
}

pub(crate) fn run_ocr_image(
    engine: &Mutex<BackendEngine>,
    img: ImageRgb,
    opts: preprocess::PreprocessOptions,
) -> Result<OcrOutput, String> {
    // Preprocessing may resize/rotate the image; `transform` maps detected boxes
    // back to the ORIGINAL image coordinates so returned bounds stay aligned.
    let workers = lock_engine(engine)?.workers();
    let (img, transform) = workers.install(|| preprocess::preprocess(img, &opts));
    let mut eng = lock_engine(engine)?;
    let res = eng.run(&img)?;
    drop(eng);
    drop(img);
    Ok(finish_ocr(res, transform))
}

/// Python wrapper: decode one raw input, then run the pure image path.
#[cfg(feature = "python")]
pub(crate) fn run_ocr(
    engine: &Mutex<BackendEngine>,
    raw: RawInput,
    opts: preprocess::PreprocessOptions,
) -> Result<OcrOutput, String> {
    let dbg = debug_enabled();
    let t0 = std::time::Instant::now();
    let img = raw_to_image(raw)?;
    if dbg {
        eprintln!(
            "[dbg] decode ({}x{}): {:.3}s",
            img.w,
            img.h,
            t0.elapsed().as_secs_f64()
        );
    }
    run_ocr_image(engine, img, opts)
}

fn finish_ocr(res: Vec<ocr::OcrResult>, transform: preprocess::Transform) -> OcrOutput {
    let dbg = debug_enabled();
    let tl = std::time::Instant::now();
    // Text/layout run in the (straightened, scaled) preprocessed space.
    let (text, bounds) = layout::extract_text_and_bounds(&res);
    let structured = layout::structured_text(&res);
    if dbg {
        eprintln!("[dbg] layout: {:.3}s", tl.elapsed().as_secs_f64());
    }
    // Bounds are mapped back to original-image coordinates for the caller.
    let lines = bounds
        .into_iter()
        .map(|(index, b)| {
            let bounds = transform.clamp_mapped(transform.map_box([
                b.top_left[0],
                b.top_left[1],
                b.bottom_right[0],
                b.bottom_right[1],
            ]));
            OcrLine {
                index,
                text: b.text,
                confidence: b.confidence,
                bounds,
            }
        })
        .collect();
    OcrOutput {
        text,
        structured_text: structured,
        lines,
    }
}

/// Preprocess and run one already-decoded window, sharing recognition workers.
/// Callers own the windowing loop (one loop per input type); this runs exactly
/// the window it is given.
pub(crate) fn run_batch_images(
    engine: &Mutex<BackendEngine>,
    images: Vec<ImageRgb>,
    opts: preprocess::PreprocessOptions,
) -> Result<Vec<OcrOutput>, String> {
    use rayon::prelude::*;
    let workers = lock_engine(engine)?.workers();
    let prepared: Vec<_> = workers.install(|| {
        images
            .into_par_iter()
            .map(|img| preprocess::preprocess(img, &opts))
            .collect()
    });
    let (imgs, transforms): (Vec<_>, Vec<_>) = prepared.into_iter().unzip();
    // `run_many` owns the page buffers and drops each after cropping, so no
    // full-page RGB stays resident through layout below.
    let results = lock_engine(engine)?.run_many(imgs)?;
    Ok(workers.install(|| {
        results
            .into_par_iter()
            .zip(transforms)
            .map(|(res, tr)| finish_ocr(res, tr))
            .collect::<Vec<_>>()
    }))
}

/// Python wrapper for one batch window: decode this window's inputs in
/// parallel (errors carry the zero-based global index `base_index + i`), then
/// share recognition work across its pages. The binding owns the window loop
/// so numpy copies stay bounded to one window; array inputs skip decoding and
/// bytes decode here without the GIL.
#[cfg(feature = "python")]
pub(crate) fn run_ocr_window(
    engine: &Mutex<BackendEngine>,
    raws: Vec<RawInput>,
    opts: preprocess::PreprocessOptions,
    base_index: usize,
) -> Result<Vec<OcrOutput>, String> {
    use rayon::prelude::*;
    let workers = lock_engine(engine)?.workers();
    let imgs: Result<Vec<ImageRgb>, String> = workers.install(|| {
        raws.into_par_iter()
            .enumerate()
            .map(|(i, raw)| raw_to_image(raw).map_err(|e| format!("image {}: {e}", base_index + i)))
            .collect()
    });
    run_batch_images(engine, imgs?, opts)
}

/// Recognize already-decoded crops in order. Every read is returned.
pub(crate) fn run_rec_images(
    engine: &Mutex<BackendEngine>,
    images: &[ImageRgb],
) -> Result<Vec<RecognizedText>, String> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    lock_engine(engine)?.rec(images).map(|reads| {
        reads
            .into_iter()
            .map(|(text, confidence)| RecognizedText { text, confidence })
            .collect()
    })
}

/// Python wrapper: decode crops, then read each one in order.
#[cfg(feature = "python")]
pub(crate) fn run_rec(
    engine: &Mutex<BackendEngine>,
    raws: Vec<RawInput>,
) -> Result<Vec<RecognizedText>, String> {
    use rayon::prelude::*;
    if raws.is_empty() {
        return Ok(Vec::new());
    }
    let workers = lock_engine(engine)?.workers();
    let imgs: Result<Vec<ImageRgb>, String> = workers.install(|| {
        raws.into_par_iter()
            .enumerate()
            .map(|(i, raw)| raw_to_image(raw).map_err(|e| format!("crop {i}: {e}")))
            .collect()
    });
    run_rec_images(engine, &imgs?)
}

/// Detect text boxes in one owned image without recognizing.
pub(crate) fn run_det_image(
    engine: &Mutex<BackendEngine>,
    img: &ImageRgb,
) -> Result<Vec<[i32; 4]>, String> {
    lock_engine(engine)?.det(img)
}

/// Python wrapper: decode one raw input, then detect.
#[cfg(feature = "python")]
pub(crate) fn run_det(
    engine: &Mutex<BackendEngine>,
    raw: RawInput,
) -> Result<Vec<[i32; 4]>, String> {
    let img = raw_to_image(raw)?;
    run_det_image(engine, &img)
}

// ---- module-level convenience using a lazily-built default engine ----
// The default engine is the same state type as every other engine
// (`api::Engine`, built through `Engine::from_config`); the module functions
// borrow its backend mutex for the shared run helpers.
#[cfg(feature = "python")]
static DEFAULT_ENGINE: OnceLock<crate::api::Engine> = OnceLock::new();
#[cfg(feature = "python")]
static DEFAULT_INIT: Mutex<()> = Mutex::new(());

#[cfg(feature = "python")]
pub(crate) fn default_engine() -> Result<&'static crate::api::Engine, OcrError> {
    if let Some(e) = DEFAULT_ENGINE.get() {
        return Ok(e);
    }
    let _init = DEFAULT_INIT
        .lock()
        .map_err(|e| OcrError::engine(e.to_string()))?;
    if let Some(e) = DEFAULT_ENGINE.get() {
        return Ok(e);
    }
    let built = crate::api::Engine::from_config(EngineConfig::default())?;
    Ok(DEFAULT_ENGINE.get_or_init(|| built))
}

/// Shared pool for module-level `prepare`: sized by the same CPU budget rule
/// as `new_engine` (`OCR_THREADS`, else physical cores), so a
/// preprocessing-only call respects the engine budget without resolving or
/// downloading any models. `OcrEngine::prepare` keeps its engine-local pool.
#[cfg(feature = "python")]
static PREPARE_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
#[cfg(feature = "python")]
static PREPARE_INIT: Mutex<()> = Mutex::new(());

#[cfg(feature = "python")]
pub(crate) fn prepare_pool() -> Result<&'static rayon::ThreadPool, String> {
    if let Some(pool) = PREPARE_POOL.get() {
        return Ok(pool);
    }
    let _init = PREPARE_INIT.lock().map_err(|e| e.to_string())?;
    if let Some(pool) = PREPARE_POOL.get() {
        return Ok(pool);
    }
    let threads = env_usize_capped("OCR_THREADS", MAX_THREADS)
        .unwrap_or_else(hardware::physical_cores)
        .max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    Ok(PREPARE_POOL.get_or_init(|| pool))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bool_accepts_only_canonical_spellings() {
        assert_eq!(parse_bool("1"), Some(true));
        assert_eq!(parse_bool("true"), Some(true));
        assert_eq!(parse_bool("TRUE"), Some(true));
        assert_eq!(parse_bool("0"), Some(false));
        assert_eq!(parse_bool("false"), Some(false));
        assert_eq!(parse_bool("False"), Some(false));
        // a typo must not map to `false`; it is ignored (with a warning) instead
        assert_eq!(parse_bool("yes"), None);
        assert_eq!(parse_bool(""), None);
    }

    #[test]
    fn provenance_uses_the_weaker_of_xml_and_bin() {
        assert_eq!(combine_sources("local", "local"), "local");
        assert_eq!(combine_sources("local", "cached"), "cached");
        assert_eq!(combine_sources("cached", "downloaded"), "downloaded");
        assert_eq!(combine_sources("downloaded", "local"), "downloaded");
    }

    #[test]
    fn det_max_side_bounds_are_checked_before_any_weight_lookup() {
        // Above the cap (including the old 2**40 hole) and below the floor
        // both fail in validation, so no model resolution is reached.
        for (value, needle) in [
            (8193i64, "at most 8192"),
            (1i64 << 40, "at most 8192"),
            (16, "at least 32"),
        ] {
            let result = new_engine(EngineConfig {
                backend: "ort".to_string(),
                threads: Some(2),
                det_max_side: Some(value),
                ..EngineConfig::default()
            });
            let err = match result {
                Err(e) => e,
                Ok(_) => panic!("expected det_max_side={value} to be rejected"),
            };
            match err {
                OcrError::InvalidArgument(message) => {
                    assert!(message.contains(needle), "{message}");
                    assert!(message.contains("det_max_side"), "{message}");
                }
                other => panic!("expected InvalidArgument, got {other:?}"),
            }
        }
    }

    #[test]
    fn validation_order_and_messages_are_unchanged() {
        // Sizes first, then knob caps, then ranges, then the backend label:
        // each case carries two faults and must report the earlier one.
        let cases: Vec<(EngineConfig, &str)> = vec![
            (
                EngineConfig {
                    model_size: "bogus".to_string(),
                    threads: Some(0),
                    ..EngineConfig::default()
                },
                "unknown model_size",
            ),
            (
                EngineConfig {
                    backend: "bogus".to_string(),
                    threads: Some(2),
                    det_thresh: Some(2.0),
                    ..EngineConfig::default()
                },
                "det_thresh must be between 0.0 and 1.0",
            ),
            (
                EngineConfig {
                    threads: Some(2),
                    det_max_side: Some(8193),
                    det_thresh: Some(2.0),
                    ..EngineConfig::default()
                },
                "det_max_side must be at most 8192",
            ),
        ];
        for (config, needle) in cases {
            let err = match new_engine(config) {
                Err(e) => e,
                Ok(_) => panic!("expected validation to fail with {needle}"),
            };
            assert!(err.to_string().contains(needle), "{err}");
        }
    }

    #[test]
    fn backend_mapper_returns_one_canonical_label() {
        assert_eq!(validate_backend("ort").unwrap(), "ort");
        assert_eq!(validate_backend("ov").unwrap(), "ov");
        assert!(validate_backend("bogus").is_err());
        assert!(validate_backend("").is_err());
    }

    #[test]
    fn env_parsers_warn_and_fall_back_on_bad_values() {
        const NAME: &str = "READRS_TEST_ENV_PARSE";
        std::env::set_var(NAME, "nope");
        assert_eq!(env_parsed::<i64>(NAME), None);
        std::env::set_var(NAME, "-7");
        assert_eq!(env_parsed::<i64>(NAME), Some(-7));
        std::env::remove_var(NAME);
    }

    #[test]
    fn capped_env_rejects_zero_and_clamps_above_cap() {
        const NAME: &str = "READRS_TEST_ENV_CAP";
        std::env::set_var(NAME, "0");
        assert_eq!(env_usize_capped(NAME, 4), None);
        std::env::set_var(NAME, "9");
        assert_eq!(env_usize_capped(NAME, 4), Some(4));
        std::env::set_var(NAME, "3");
        assert_eq!(env_usize_capped(NAME, 4), Some(3));
        std::env::remove_var(NAME);
    }

    #[test]
    fn poisoned_engine_lock_has_an_actionable_error() {
        let lock = std::sync::Arc::new(Mutex::new(1u8));
        let thief = lock.clone();
        let join = std::thread::spawn(move || {
            let _guard = thief.lock().unwrap();
            panic!("simulated panic while holding the engine lock");
        });
        assert!(join.join().is_err());
        let err = lock_engine(&lock).unwrap_err();
        assert!(err.contains("poisoned by an earlier panic"), "{err}");
        assert!(err.contains("recreate the engine"), "{err}");
    }

    /// The module `prepare` pool takes the engine CPU budget (`OCR_THREADS`)
    /// and is built once. Nothing else in the test binary inits it, so the
    /// first call here observes the env value set above.
    #[cfg(feature = "python")]
    #[test]
    fn prepare_pool_respects_the_ocr_threads_budget() {
        std::env::set_var("OCR_THREADS", "2");
        let pool = prepare_pool().unwrap();
        assert_eq!(pool.current_num_threads(), 2);
        std::env::remove_var("OCR_THREADS");
    }
}
