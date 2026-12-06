//! Python bindings for readrs — a fast, CPU-only OCR engine for
//! PaddleOCR's PP-OCRv6 detection + recognition models.
//!
//! Model weights are optional at build time (cargo features `bundled-tiny`,
//! `bundled-small`, `bundled-medium`; default wheel bundles nothing). Sizes
//! that aren't embedded load from `model_dir`, the local cache, or a one-time
//! download from the GitHub release. The character dictionaries are kilobytes
//! and always embedded.

mod cv;
mod hardware;
mod layout;
mod ocr;
#[cfg(feature = "openvino-backend")]
mod ov_backend;
mod preprocess;

// Older-glibc compatibility shims. Prebuilt components (ONNX Runtime, Rust std)
// reference a few symbols from newer glibc; we provide them ourselves so the
// references resolve at link time and the wheels run on older glibc:
//   - __isoc23_strto{l,ll,ull} (glibc 2.38) — ONNX Runtime's strtol* redirects.
//   - __libc_single_threaded   (glibc 2.32) — Rust std's atomics fast-path.
#[cfg(target_os = "linux")]
mod glibc_compat {
    use std::os::raw::{c_char, c_int, c_long, c_longlong, c_ulonglong};
    extern "C" {
        fn strtol(s: *const c_char, e: *mut *mut c_char, b: c_int) -> c_long;
        fn strtoll(s: *const c_char, e: *mut *mut c_char, b: c_int) -> c_longlong;
        fn strtoull(s: *const c_char, e: *mut *mut c_char, b: c_int) -> c_ulonglong;
    }
    #[no_mangle]
    pub unsafe extern "C" fn __isoc23_strtol(
        s: *const c_char,
        e: *mut *mut c_char,
        b: c_int,
    ) -> c_long {
        strtol(s, e, b)
    }
    #[no_mangle]
    pub unsafe extern "C" fn __isoc23_strtoll(
        s: *const c_char,
        e: *mut *mut c_char,
        b: c_int,
    ) -> c_longlong {
        strtoll(s, e, b)
    }
    #[no_mangle]
    pub unsafe extern "C" fn __isoc23_strtoull(
        s: *const c_char,
        e: *mut *mut c_char,
        b: c_int,
    ) -> c_ulonglong {
        strtoull(s, e, b)
    }

    // glibc 2.32 introduced `__libc_single_threaded` (a byte that Rust's std reads
    // to skip atomics in single-threaded processes). The prebuilt std references
    // it, so on glibc < 2.32 the extension fails with
    // `undefined symbol: __libc_single_threaded` (hit on aarch64 wheels, whose
    // other symbols top out at glibc 2.28 — e.g. Debian 11 / Ubuntu 20.04 arm64).
    // Provide it as 0 ("not single-threaded" — always-safe: std just keeps using
    // atomics), so the wheel loads on glibc 2.28+. It must live in writable .data
    // (glibc's real one is a writable global), hence `static mut`: in an
    // executable context glibc may write through this symbol, which would fault
    // on a read-only static.
    #[no_mangle]
    pub static mut __libc_single_threaded: u8 = 0;
}

use base64::Engine as _;
use numpy::{
    PyArray, PyArrayDescrMethods as _, PyArrayDyn, PyArrayMethods as _, PyUntypedArray,
    PyUntypedArrayMethods as _,
};
#[cfg(feature = "ort-backend")]
use ocr::Engine;
use ocr::ImageRgb;
/// Inference backend behind an engine. One backend is compiled per released
/// wheel: ORT in the default wheel, OpenVINO in the `readrs-openvino`
/// wheel (`--no-default-features --features openvino-backend`). Enabling both
/// features at once is possible for local A/B builds.
enum BackendEngine {
    #[cfg(feature = "ort-backend")]
    Ort(Engine),
    #[cfg(feature = "openvino-backend")]
    Ov(ov_backend::OvEngine),
}

impl BackendEngine {
    fn workers(&self) -> Arc<rayon::ThreadPool> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.workers.clone(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.workers.clone(),
        }
    }

    fn run(&mut self, img: &ImageRgb) -> Result<Vec<ocr::OcrResult>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.run(img).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.run(img),
        }
    }

    fn run_many(&mut self, images: &[ImageRgb]) -> Result<Vec<Vec<ocr::OcrResult>>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.run_many(images).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.run_many(images),
        }
    }

    fn rec(&mut self, crops: &[ImageRgb]) -> Result<Vec<(String, f32)>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.rec(crops).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.rec(crops),
        }
    }

    fn det(&mut self, img: &ImageRgb) -> Result<Vec<[i32; 4]>, String> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.det(img).map_err(|e| e.to_string()),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.det(img),
        }
    }

    fn set_input_limits(&mut self, det_min: Option<i64>, rec_min: Option<usize>) {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.set_input_limits(det_min, rec_min),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.set_input_limits(det_min, rec_min),
        }
    }

    fn settings(&self) -> Vec<(&'static str, usize)> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.settings(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.settings(),
        }
    }

    fn model_names(&self) -> Vec<(&'static str, String)> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.model_names(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.model_names(),
        }
    }

    fn det_settings(&self) -> Vec<(&'static str, f64)> {
        match self {
            #[cfg(feature = "ort-backend")]
            BackendEngine::Ort(e) => e.det_settings(),
            #[cfg(feature = "openvino-backend")]
            BackendEngine::Ov(e) => e.det_settings(),
        }
    }
}
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyTuple};
#[cfg(feature = "ort-backend")]
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// ---- model weights (optional at build time) ----
// The default wheel bundles nothing. Each size resolves as: local `model_dir`
// file > embedded bytes (built with the matching `bundled-<size>` feature) >
// cache hit > one-time GitHub release download (see `model_bytes`).
// Dictionaries are kilobytes, so they stay always embedded. ONNX weight
// resolution exists only in ORT builds; the OV backend resolves IR files.
#[cfg(all(feature = "ort-backend", feature = "bundled-tiny"))]
const TINY_DET: &[u8] = include_bytes!("../models/tiny/det.onnx");
#[cfg(all(feature = "ort-backend", feature = "bundled-tiny"))]
const TINY_REC: &[u8] = include_bytes!("../models/tiny/rec.onnx");
const TINY_DICT: &str = include_str!("../models/tiny/char_dict.json");
#[cfg(all(feature = "ort-backend", feature = "bundled-small"))]
const SMALL_DET: &[u8] = include_bytes!("../models/small/det.onnx");
#[cfg(all(feature = "ort-backend", feature = "bundled-small"))]
const SMALL_REC: &[u8] = include_bytes!("../models/small/rec.onnx");
// small and medium share the same (larger) character dictionary
const BIG_DICT: &str = include_str!("../models/small/char_dict.json");
#[cfg(all(feature = "ort-backend", feature = "bundled-medium"))]
const MEDIUM_DET: &[u8] = include_bytes!("../models/medium/det.onnx");
#[cfg(all(feature = "ort-backend", feature = "bundled-medium"))]
const MEDIUM_REC: &[u8] = include_bytes!("../models/medium/rec.onnx");

const VERSION: &str = env!("CARGO_PKG_VERSION");
// Release hosting the downloadable weights, published by the manual Models
// workflow (.github/workflows/models.yml). The tag is deliberately NOT tied to
// the crate version: weight assets are shared by every library version, so
// version releases stay wheels-only. Bump this tag if weights ever change.
const RELEASE_BASE: &str = "https://github.com/phruut/readrs/releases/download";
const MODELS_TAG: &str = "models-v1";

/// SHA-256 of every asset in the pinned `models-v1` release. Downloads and
/// cache hits must match before use. Update this table whenever the Models
/// workflow publishes new assets.
const MODEL_SHA256: &[(&str, &str)] = &[
    (
        "ppocrv6_tiny_det.onnx",
        "1130258b70c53bfd52c69cb330f4bb327387f6ae866715426696bda682c6d8bd",
    ),
    (
        "ppocrv6_tiny_rec.onnx",
        "63e9e23c26f77daf61ade813ad3b3b25283a4ddd229adfe227ff9ad48b68da75",
    ),
    (
        "ppocrv6_small_det.onnx",
        "e329e5ded07217ead4b2f7130dd64de51efb9582cf76fa2970e980dcaa4a03e1",
    ),
    (
        "ppocrv6_small_rec.onnx",
        "606468a6c4702e3e54ebef96bca85a5be0f83a48eadf89b28256f701693d0242",
    ),
    (
        "ppocrv6_medium_det.onnx",
        "ff6cc6b15f11ce78bc93d3e13e6d838e6b95d693b7eeec83a85bd525019abb9a",
    ),
    (
        "ppocrv6_medium_rec.onnx",
        "4078550da8485aaef1aac6fcb7078ff829150b3297b4ec0bee004127558ea887",
    ),
    (
        "ppocrv6_tiny_det.xml",
        "955b0a99a532e0a8170a225c82e0d561ae54b3ae39a6a2ef82f5f2cf54368634",
    ),
    (
        "ppocrv6_tiny_det.bin",
        "cedfa625a6e309b326edba0d23feab1b8b31db2550105dc5831a17c6dcf5f2a7",
    ),
    (
        "ppocrv6_tiny_rec.xml",
        "c8c3f054ede50eec439d72a1e414ffee2852b021089dfdd9de6ab14266070c5f",
    ),
    (
        "ppocrv6_tiny_rec.bin",
        "54d0579cf27669c97ed9c1766c04492a6481b5c6a76127c2b17aa5f6d7641b44",
    ),
    (
        "ppocrv6_small_det.xml",
        "0cd843e0f52a35e39b386bc28cdb59c8612e56ba362a4cacc611b269c57f2926",
    ),
    (
        "ppocrv6_small_det.bin",
        "08e7d5c883d85504372653fdf4fa6dc1c5a018c9713b674a2e7b4987861d32fd",
    ),
    (
        "ppocrv6_small_rec.xml",
        "cbf5b7578a05467a8c89581adf4f89c2d6775112ba6eed5dc46c18f78bdd3bc0",
    ),
    (
        "ppocrv6_small_rec.bin",
        "7c18f842f899a80cf538c04e60602e7e9c8ad3ba927262073fb714821003009d",
    ),
    (
        "ppocrv6_medium_det.xml",
        "24aa2206113584ca20eb6101d3d0f26386871bfae05dccff4d24355cf6cd4fb8",
    ),
    (
        "ppocrv6_medium_det.bin",
        "80c79fe16f6d2926011c6398374ba267115a13f428caafc371ac65ee8eed3184",
    ),
    (
        "ppocrv6_medium_rec.xml",
        "74dee59102d15ddb7cd19575fbc580d4b12c7efb64ed5b5ff36abfe2395b35bc",
    ),
    (
        "ppocrv6_medium_rec.bin",
        "d76bb3a0f4497a83af1e9180c9ed680f7c8df71353f40b4b72c361790f5804d7",
    ),
];

/// Pinned digest for one release asset, or `None` for an unknown asset.
fn expected_sha256(asset: &str) -> Option<&'static str> {
    MODEL_SHA256
        .iter()
        .find(|(name, _)| *name == asset)
        .map(|(_, hash)| *hash)
}

/// Lowercase hex SHA-256 of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut out = String::with_capacity(64);
    for byte in digest.as_ref() {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Fail closed on an unknown asset or a digest mismatch.
fn verify_weights(asset: &str, bytes: &[u8]) -> Result<(), String> {
    let expected =
        expected_sha256(asset).ok_or_else(|| format!("no pinned SHA-256 for asset {asset}"))?;
    let actual = sha256_hex(bytes);
    if actual == expected {
        Ok(())
    } else {
        Err(format!("expected {expected}, got {actual}"))
    }
}

fn parse_dict(json: &str) -> Vec<String> {
    serde_json::from_str(json).expect("embedded char_dict.json is valid")
}

fn parse_dict_owned(json: &str, size: &str) -> PyResult<Vec<String>> {
    serde_json::from_str(json).map_err(|e| {
        PyValueError::new_err(format!(
            "invalid char_dict.json for {size:?} in model_dir: {e}"
        ))
    })
}

fn check_size(size: &str) -> PyResult<()> {
    match size {
        "tiny" | "small" | "medium" => Ok(()),
        other => Err(PyValueError::new_err(format!(
            "unknown model_size {other:?}; expected 'tiny', 'small', or 'medium'"
        ))),
    }
}

/// Embedded det weights, if this build bundles `size`.
#[cfg(feature = "ort-backend")]
fn bundled_det(size: &str) -> Option<&'static [u8]> {
    match size {
        #[cfg(feature = "bundled-tiny")]
        "tiny" => Some(TINY_DET),
        #[cfg(feature = "bundled-small")]
        "small" => Some(SMALL_DET),
        #[cfg(feature = "bundled-medium")]
        "medium" => Some(MEDIUM_DET),
        _ => None,
    }
}

/// Embedded rec weights, if this build bundles `size`.
#[cfg(feature = "ort-backend")]
fn bundled_rec(size: &str) -> Option<&'static [u8]> {
    match size {
        #[cfg(feature = "bundled-tiny")]
        "tiny" => Some(TINY_REC),
        #[cfg(feature = "bundled-small")]
        "small" => Some(SMALL_REC),
        #[cfg(feature = "bundled-medium")]
        "medium" => Some(MEDIUM_REC),
        _ => None,
    }
}

/// Explicit model directory: constructor arg wins, else READRS_MODEL_DIR.
fn resolve_model_dir(explicit: Option<&str>) -> Option<std::path::PathBuf> {
    let raw = explicit
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| std::env::var("READRS_MODEL_DIR").ok())
        .filter(|s| !s.is_empty())?;
    Some(std::path::PathBuf::from(raw))
}

/// Local `{model_dir}/{size}/{filename}` override, when present and plausible.
/// A file too small to be real weights (a placeholder or git-lfs pointer) is
/// ignored with a warning instead of silently shadowing bundled/cached weights.
#[cfg(feature = "ort-backend")]
fn local_model_bytes(dir: Option<&std::path::Path>, size: &str, filename: &str) -> Option<Vec<u8>> {
    let path = dir?.join(size).join(filename);
    let bytes = std::fs::read(&path).ok()?;
    if bytes.len() > 1024 {
        return Some(bytes);
    }
    eprintln!(
        "[readrs] ignoring {} ({} bytes): too small for model weights",
        path.display(),
        bytes.len()
    );
    None
}

/// Optional `{model_dir}/{size}/char_dict.json` for custom recognizers.
fn local_dict(dir: Option<&std::path::Path>, size: &str) -> Option<String> {
    std::fs::read_to_string(dir?.join(size).join("char_dict.json"))
        .ok()
        .filter(|s| !s.trim().is_empty())
}

/// Release asset names must match the files in the pinned weights release
/// (published by the `Models` workflow).
#[cfg(feature = "ort-backend")]
fn det_asset(size: &str) -> &'static str {
    match size {
        "tiny" => "ppocrv6_tiny_det.onnx",
        "small" => "ppocrv6_small_det.onnx",
        _ => "ppocrv6_medium_det.onnx",
    }
}

#[cfg(feature = "ort-backend")]
fn rec_asset(size: &str) -> &'static str {
    match size {
        "tiny" => "ppocrv6_tiny_rec.onnx",
        "small" => "ppocrv6_small_rec.onnx",
        _ => "ppocrv6_medium_rec.onnx",
    }
}

/// Per-side model lookups so det and rec sizes can be mixed in one engine.
/// Also returns where the weights came from (`local`, `bundled`, `cached`,
/// `downloaded`) for `config` diagnostics. Sizes are validated by `new_engine`
/// before any lookup.
#[cfg(feature = "ort-backend")]
fn resolve_det(
    size: &str,
    model_dir: Option<&std::path::Path>,
    cache_root: &std::path::Path,
) -> PyResult<(Cow<'static, [u8]>, &'static str)> {
    if let Some(bytes) = local_model_bytes(model_dir, size, "det.onnx") {
        return Ok((Cow::Owned(bytes), "local"));
    }
    if let Some(bytes) = bundled_det(size) {
        return Ok((Cow::Borrowed(bytes), "bundled"));
    }
    let (bytes, source) = model_bytes(size, "det.onnx", det_asset(size), cache_root)?;
    Ok((Cow::Owned(bytes), source))
}

#[cfg(feature = "ort-backend")]
type ResolvedRec = (Cow<'static, [u8]>, Vec<String>, &'static str);

#[cfg(feature = "ort-backend")]
fn resolve_rec(
    size: &str,
    model_dir: Option<&std::path::Path>,
    cache_root: &std::path::Path,
) -> PyResult<ResolvedRec> {
    let dict = match local_dict(model_dir, size) {
        Some(json) => parse_dict_owned(&json, size)?,
        None => parse_dict(if size == "tiny" { TINY_DICT } else { BIG_DICT }),
    };
    if let Some(bytes) = local_model_bytes(model_dir, size, "rec.onnx") {
        return Ok((Cow::Owned(bytes), dict, "local"));
    }
    if let Some(bytes) = bundled_rec(size) {
        return Ok((Cow::Borrowed(bytes), dict, "bundled"));
    }
    let (bytes, source) = model_bytes(size, "rec.onnx", rec_asset(size), cache_root)?;
    Ok((Cow::Owned(bytes), dict, source))
}

/// Release host for one-time model downloads. Overridable for testing via
/// `READRS_RELEASE_BASE` (e.g. a local mirror); production uses the
/// GitHub release. Trailing slashes are trimmed so the
/// `{base}/{MODELS_TAG}/...` URL never gains a double slash.
fn release_base() -> String {
    std::env::var("READRS_RELEASE_BASE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_string())
        .unwrap_or_else(|| RELEASE_BASE.to_string())
}

/// Cache root override: constructor arg wins, else READRS_CACHE_DIR.
/// `None` means the default OS cache root.
fn resolve_cache_dir(explicit: Option<&str>) -> Option<std::path::PathBuf> {
    let raw = explicit
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| std::env::var("READRS_CACHE_DIR").ok())
        .filter(|s| !s.is_empty())?;
    Some(std::path::PathBuf::from(raw))
}

/// Cache root shared by ONNX and IR weights. An override is used as-is
/// (unversioned: `{root}/{size}/`); otherwise the default versioned OS
/// cache root (`.../readrs/v<VERSION>`) applies.
fn cache_root(custom: Option<&std::path::Path>) -> PyResult<std::path::PathBuf> {
    if let Some(p) = custom {
        return Ok(p.to_path_buf());
    }
    dirs::cache_dir()
        .ok_or_else(|| PyRuntimeError::new_err("cannot determine a cache directory for models"))
        .map(|d| d.join("readrs").join(format!("v{VERSION}")))
}

/// Per-size cache directory under `root`.
fn cache_dir_for(size: &str, root: &std::path::Path) -> std::path::PathBuf {
    root.join(size)
}

/// Cache hit or one-time download of a non-bundled ONNX file. Returns the
/// bytes and the provenance for `config` (`cached`/`downloaded`).
#[cfg(feature = "ort-backend")]
fn model_bytes(
    size: &str,
    filename: &str,
    asset: &str,
    cache_root: &std::path::Path,
) -> PyResult<(Vec<u8>, &'static str)> {
    fetch_cached_with_hint(
        &cache_dir_for(size, cache_root),
        filename,
        asset,
        size,
        &format!(
            "pass model_dir with local weights or rebuild with \
             `--features bundled-{size}` for offline use"
        ),
    )
}

/// Per-format plausibility floor for cached/downloaded weights. Real assets are
/// well above these (smallest shipped: ~157 KB IR xml, ~857 KB IR bin, 1.8 MB
/// ONNX), so anything smaller is treated as truncated and refetched.
fn min_weights_bytes(filename: &str) -> usize {
    match std::path::Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
    {
        Some("xml") => 64 * 1024,
        Some("bin") => 256 * 1024,
        _ => 512 * 1024,
    }
}

/// Whether bytes could be real weights: above the per-format floor, and with a
/// format magic where one exists. Truncated or garbage files fail so a cache
/// entry can never be trusted just for being large.
fn plausible_weights(filename: &str, bytes: &[u8]) -> bool {
    if bytes.len() < min_weights_bytes(filename) {
        return false;
    }
    match std::path::Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
    {
        // ONNX ModelProto always starts with field 1 (ir_version), tag 0x08
        Some("onnx") => bytes.first() == Some(&0x08),
        // OpenVINO IR xml starts with an xml declaration
        Some("xml") => bytes.starts_with(b"<?xml"),
        _ => true,
    }
}

/// Shared agent for weight downloads: bounded connect and per-read stalls so a
/// dead mirror cannot hang engine construction forever.
fn download_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::builder()
            .timeout_connect(std::time::Duration::from_secs(30))
            .timeout_read(std::time::Duration::from_secs(60))
            .timeout_write(std::time::Duration::from_secs(30))
            .build()
    })
}

/// Atomic cache write: unique temp file in the same directory, then rename.
/// `create_new` keeps concurrent writers off each other's temp path; a failed
/// rename removes the temp file and surfaces as an error instead of a
/// "downloaded" file that never landed.
fn write_cache_file(cache_dir: &std::path::Path, filename: &str, bytes: &[u8]) -> PyResult<()> {
    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = cache_dir.join(format!(
        ".{filename}.{}.{nanos}.{}.tmp",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| -> std::io::Result<()> {
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(PyRuntimeError::new_err(format!("cannot write cache: {e}")));
    }
    if let Err(e) = std::fs::rename(&tmp, cache_dir.join(filename)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(PyRuntimeError::new_err(format!(
            "cannot move cached weights into place: {e}"
        )));
    }
    Ok(())
}

/// Cache hit or one-time download of one weights file. Returns the bytes and
/// `cached`/`downloaded` from a single cache probe, so a concurrent writer's
/// file can never masquerade as a fresh download in `config`. Cache hits and
/// downloads must match the pinned SHA-256 for `asset`.
fn fetch_cached_with_hint(
    cache_dir: &std::path::Path,
    filename: &str,
    asset: &str,
    size: &str,
    offline_hint: &str,
) -> PyResult<(Vec<u8>, &'static str)> {
    let path = cache_dir.join(filename);
    if let Ok(bytes) = std::fs::read(&path) {
        if plausible_weights(filename, &bytes) {
            match verify_weights(asset, &bytes) {
                Ok(()) => return Ok((bytes, "cached")),
                Err(e) => eprintln!(
                    "[readrs] ignoring cached {} ({} bytes): {e}; refetching",
                    path.display(),
                    bytes.len()
                ),
            }
        } else {
            eprintln!(
                "[readrs] ignoring invalid cached {} ({} bytes): refetching",
                path.display(),
                bytes.len()
            );
        }
    }
    std::fs::create_dir_all(cache_dir)
        .map_err(|e| PyRuntimeError::new_err(format!("cannot create cache dir: {e}")))?;
    let url = format!("{}/{MODELS_TAG}/{asset}", release_base());
    let resp = download_agent().get(&url).call().map_err(|e| {
        PyRuntimeError::new_err(format!(
            "failed to download {size} model from {url}: {e}; {offline_hint}"
        ))
    })?;
    let expected_len: Option<usize> = resp
        .header("Content-Length")
        .and_then(|v| v.trim().parse().ok());
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes)
        .map_err(|e| PyRuntimeError::new_err(format!("failed reading {size} model: {e}")))?;
    if let Some(expected) = expected_len {
        if bytes.len() != expected {
            return Err(PyRuntimeError::new_err(format!(
                "downloaded {size} model from {url} is truncated: {} of {expected} bytes",
                bytes.len()
            )));
        }
    }
    if !plausible_weights(filename, &bytes) {
        return Err(PyRuntimeError::new_err(format!(
            "downloaded {size} model from {url} looks invalid ({} bytes)",
            bytes.len()
        )));
    }
    if let Err(e) = verify_weights(asset, &bytes) {
        return Err(PyRuntimeError::new_err(format!(
            "downloaded {size} model from {url} failed SHA-256 verification: {e}"
        )));
    }
    write_cache_file(cache_dir, filename, &bytes)?;
    Ok((bytes, "downloaded"))
}

/// Decode encoded image bytes (jpeg/png/...) into an RGB buffer. The network
/// wants BGR planes (cv2.imread order), but rather than swapping every pixel
/// here, the channel index is flipped where the NCHW tensors are filled — so a
/// JPEG/PNG that decodes straight to RGB8 needs no extra pass at all.
///
/// With `auto_orient`, apply the container's orientation tag (EXIF, WebP, TIFF)
/// so phone photos are read upright. Bounds then refer to the oriented image.
fn decode_rgb(bytes: &[u8], auto_orient: bool) -> Result<ImageRgb, String> {
    use image::ImageDecoder as _;
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let img = if auto_orient {
        let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
        let orientation = decoder.orientation().map_err(|e| e.to_string())?;
        let mut img = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
        img.apply_orientation(orientation);
        img
    } else {
        reader.decode().map_err(|e| e.to_string())?
    };
    let rgb = img.into_rgb8(); // move (no copy) when already RGB8
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    Ok(ImageRgb {
        w,
        h,
        data: rgb.into_raw(),
    })
}

/// True when encoded bytes carry no orientation transform. Reads container
/// metadata only, so `prepare` can keep its byte pass-through for ordinary
/// images.
fn encoded_orientation_is_identity(bytes: &[u8]) -> Result<bool, String> {
    use image::ImageDecoder as _;
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_decoder()
        .map_err(|e| e.to_string())?;
    Ok(decoder.orientation().map_err(|e| e.to_string())?
        == image::metadata::Orientation::NoTransforms)
}

/// Channel order of a 3-channel array input.
#[derive(Clone, Copy, PartialEq)]
enum ColorSpace {
    Rgb,
    Bgr,
}

fn parse_colorspace(s: &str) -> Result<ColorSpace, String> {
    match s {
        "rgb" => Ok(ColorSpace::Rgb),
        "bgr" => Ok(ColorSpace::Bgr),
        other => Err(format!(
            "unknown colorspace {other:?}; expected 'rgb' or 'bgr'"
        )),
    }
}

/// One OCR input, already separated (under the GIL) into encoded bytes or raw
/// pixels. Bytes still decode in parallel without the GIL; pixels skip decode.
/// The bool is `auto_orient` and only affects encoded bytes.
enum RawInput {
    Encoded(PyBackedBytes, bool),
    Pixels(ImageRgb),
}

/// Whether the `numpy` module is importable. pyo3-numpy's array downcasts
/// panic (not error) when the capsule is unavailable, so the array paths must
/// check first; bytes-only use works on a bare install with no numpy at all.
/// Only success is cached: a transient import failure stays retryable.
fn numpy_available(py: Python<'_>) -> bool {
    static AVAILABLE: OnceLock<()> = OnceLock::new();
    if AVAILABLE.get().is_some() {
        return true;
    }
    if py.import("numpy").is_ok() {
        let _ = AVAILABLE.set(());
        return true;
    }
    false
}

/// Split a `bytes | numpy.ndarray` argument. The ndarray branch is checked
/// first so buffer-like arrays never fall through to the bytes path.
fn extract_input(
    obj: &Bound<'_, PyAny>,
    colorspace: ColorSpace,
    auto_orient: bool,
) -> Result<RawInput, String> {
    if numpy_available(obj.py()) && obj.downcast::<PyUntypedArray>().is_ok() {
        return image_from_numpy(obj, colorspace).map(RawInput::Pixels);
    }
    match obj.extract::<PyBackedBytes>() {
        Ok(bytes) => Ok(RawInput::Encoded(bytes, auto_orient)),
        Err(_) => Err(
            "expected image bytes (jpeg/png/webp/bmp/tiff/gif) or a uint8 numpy array \
             with shape (H, W, 3), (H, W), or (H, W, 4)"
                .to_string(),
        ),
    }
}

/// Copy a uint8 array into an RGB buffer: `(H, W, 3)` is moved (or BGR-swapped),
/// `(H, W)` gray is expanded, `(H, W, 4)` drops alpha (BGRA when bgr).
fn image_from_numpy(obj: &Bound<'_, PyAny>, colorspace: ColorSpace) -> Result<ImageRgb, String> {
    let untyped = obj
        .downcast::<PyUntypedArray>()
        .map_err(|_| "expected a numpy array".to_string())?;
    if !untyped.dtype().is_equiv_to(&numpy::dtype::<u8>(obj.py())) {
        return Err("expected a uint8 numpy array (dtype uint8)".to_string());
    }
    let shape = untyped.shape().to_vec();
    let (h, w, channels) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] if *c == 3 || *c == 4 => (*h, *w, *c),
        _ => {
            return Err(format!(
                "expected array shape (H, W, 3), (H, W), or (H, W, 4); got {shape:?}"
            ))
        }
    };
    if h == 0 || w == 0 {
        return Err("array must have nonzero height and width".to_string());
    }
    let n = h
        .checked_mul(w)
        .and_then(|n| n.checked_mul(3))
        .ok_or("array dimensions are too large".to_string())?;
    let arr = obj
        .downcast::<PyArrayDyn<u8>>()
        .map_err(|e| e.to_string())?;
    let view = arr.readonly();
    // ndarray's `as_slice` also accepts Fortran order, which would be read as
    // a different (transposed) image; only C order matches the documented
    // contract and means the flat slice is row-major pixels
    if !view.is_c_contiguous() {
        return Err("array must be C-contiguous; try np.ascontiguousarray(arr)".to_string());
    }
    let flat = view
        .as_slice()
        .map_err(|_| "array must be C-contiguous; try np.ascontiguousarray(arr)".to_string())?;
    if flat.len() != h * w * channels {
        return Err(format!(
            "array data length {} does not match shape {shape:?}",
            flat.len()
        ));
    }
    let bgr = colorspace == ColorSpace::Bgr;
    let data = match channels {
        1 => {
            let mut data = vec![0u8; n];
            for (px, &g) in data.as_chunks_mut::<3>().0.iter_mut().zip(flat.iter()) {
                px[0] = g;
                px[1] = g;
                px[2] = g;
            }
            data
        }
        3 if !bgr => flat.to_vec(),
        3 => {
            let mut data = flat.to_vec();
            for px in data.as_chunks_mut::<3>().0 {
                px.swap(0, 2);
            }
            data
        }
        _ => {
            let mut data = Vec::with_capacity(n);
            for px in flat.as_chunks::<4>().0 {
                if bgr {
                    data.extend_from_slice(&[px[2], px[1], px[0]]);
                } else {
                    data.extend_from_slice(&px[..3]);
                }
            }
            data
        }
    };
    Ok(ImageRgb { w, h, data })
}

/// Own the pixels behind a RawInput (decoding bytes when needed).
fn raw_to_image(raw: &RawInput) -> Result<ImageRgb, String> {
    match raw {
        RawInput::Encoded(bytes, auto_orient) => decode_rgb(bytes, *auto_orient),
        RawInput::Pixels(img) => Ok(ImageRgb {
            w: img.w,
            h: img.h,
            data: img.data.clone(),
        }),
    }
}

/// Export an RGB image as a C-contiguous `(H, W, 3)` uint8 array.
fn image_to_pyarray<'py>(
    py: Python<'py>,
    img: &ImageRgb,
) -> PyResult<Bound<'py, PyArray<u8, numpy::ndarray::Ix3>>> {
    if !numpy_available(py) {
        return Err(PyRuntimeError::new_err(
            "return_array=True requires numpy; install numpy or pass return_array=False",
        ));
    }
    let arr = PyArray::<u8, numpy::ndarray::Ix3>::zeros(py, (img.h, img.w, 3), false);
    arr.readwrite()
        .as_slice_mut()
        .expect("fresh C-order array is contiguous")
        .copy_from_slice(&img.data);
    Ok(arr)
}

/// Encode an RGB image to PNG bytes. If the image is grayscale (all channels
/// equal, e.g. after denoise/deskew/binarize) it is written as a smaller 8-bit
/// grayscale PNG; otherwise as RGB.
fn encode_png(img: ImageRgb) -> Result<Vec<u8>, String> {
    let n = img.w * img.h;
    let is_gray = (0..n).all(|i| {
        img.data[i * 3] == img.data[i * 3 + 1] && img.data[i * 3 + 1] == img.data[i * 3 + 2]
    });
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    if is_gray {
        let gray: Vec<u8> = (0..n).map(|i| img.data[i * 3]).collect();
        let buf = image::GrayImage::from_raw(img.w as u32, img.h as u32, gray)
            .ok_or("failed to build grayscale image")?;
        image::DynamicImage::ImageLuma8(buf)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?;
    } else {
        let buf = image::RgbImage::from_raw(img.w as u32, img.h as u32, img.data)
            .ok_or("failed to build RGB image")?;
        image::DynamicImage::ImageRgb8(buf)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Prepared image, either as PNG bytes (default) or raw pixels when the
/// caller asked for an array (avoids a PNG round-trip before `ocr`).
enum Prepared {
    Bytes(Vec<u8>),
    Pixels(ImageRgb),
}

/// Run the (enabled) preprocessing steps. With no option enabled, bytes without
/// an orientation tag pass through unchanged and arrays only convert layouts
/// (no resampling).
fn prepare_raw(
    raw: &RawInput,
    opts: preprocess::PreOpts,
    return_array: bool,
) -> Result<Prepared, String> {
    if !opts.any() {
        return match raw {
            RawInput::Encoded(bytes, auto_orient) if !return_array => {
                if !*auto_orient || encoded_orientation_is_identity(bytes)? {
                    Ok(Prepared::Bytes(bytes.to_vec()))
                } else {
                    raw_to_image(raw).and_then(encode_png).map(Prepared::Bytes)
                }
            }
            raw => raw_to_image(raw).map(Prepared::Pixels),
        };
    }
    let img = raw_to_image(raw)?;
    let (processed, _transform) = preprocess::preprocess(img, &opts);
    if return_array {
        Ok(Prepared::Pixels(processed))
    } else {
        encode_png(processed).map(Prepared::Bytes)
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()?
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
}

fn env_float(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.parse::<f64>().ok()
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

/// Backend used when the caller passes none: the wheel's compiled runtime.
fn default_backend() -> &'static str {
    #[cfg(feature = "ort-backend")]
    {
        "ort"
    }
    #[cfg(not(feature = "ort-backend"))]
    {
        "ov"
    }
}

#[allow(clippy::too_many_arguments)]
fn new_engine(
    backend: &str,
    model_size: &str,
    det_model_size: Option<&str>,
    rec_model_size: Option<&str>,
    model_dir: Option<&str>,
    cache_dir: Option<&str>,
    threads: Option<usize>,
    rec_batch: Option<usize>,
    det_max_side: Option<i64>,
    det_min_side: Option<i64>,
    rec_min_width: Option<usize>,
    det_thresh: Option<f32>,
    det_box_thresh: Option<f32>,
    det_unclip_ratio: Option<f64>,
    det_max_candidates: Option<usize>,
    text_score: Option<f32>,
    det_use_dilation: Option<bool>,
) -> PyResult<(
    BackendEngine,
    &'static str,
    &'static str,
    Option<String>,
    String,
)> {
    // sizes first: a bad model_size must fail even when both per-side sizes
    // override it, and every knob is validated before any cache/download work
    check_size(model_size)?;
    let det_size = det_model_size.unwrap_or(model_size);
    let rec_size = rec_model_size.unwrap_or(model_size);
    check_size(det_size)?;
    check_size(rec_size)?;
    if threads == Some(0) || rec_batch == Some(0) {
        return Err(PyValueError::new_err(
            "threads and rec_batch must be positive",
        ));
    }
    if det_max_side.is_some_and(|v| v > 0 && v < 32) || det_min_side.is_some_and(|v| v < 0) {
        return Err(PyValueError::new_err(
            "det_max_side must be at least 32 (or <=0 for 4000); det_min_side must be nonnegative",
        ));
    }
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
        return Err(PyValueError::new_err(format!(
            "rec_min_width must be between 64 and 3200; got {width}"
        )));
    }
    let det_thresh = det_thresh
        .or_else(|| env_float("OCR_DET_THRESH").map(|v| v as f32))
        .unwrap_or(ocr::DET_THRESH);
    if !(0.0..=1.0).contains(&det_thresh) {
        return Err(PyValueError::new_err(
            "det_thresh must be between 0.0 and 1.0",
        ));
    }
    let det_unclip_ratio = det_unclip_ratio
        .or_else(|| env_float("OCR_DET_UNCLIP_RATIO"))
        .unwrap_or(ocr::DET_UNCLIP_RATIO);
    if !(0.0..=5.0).contains(&det_unclip_ratio) {
        return Err(PyValueError::new_err(
            "det_unclip_ratio must be between 0.0 and 5.0",
        ));
    }
    let det_max_candidates = det_max_candidates
        .or_else(|| env_usize("OCR_DET_MAX_CANDIDATES"))
        .unwrap_or(ocr::DET_MAX_CANDIDATES);
    if !(1..=10000).contains(&det_max_candidates) {
        return Err(PyValueError::new_err(
            "det_max_candidates must be between 1 and 10000",
        ));
    }
    let text_score = text_score
        .or_else(|| env_float("OCR_TEXT_SCORE").map(|v| v as f32))
        .unwrap_or(ocr::TEXT_SCORE);
    if !(0.0..=1.0).contains(&text_score) {
        return Err(PyValueError::new_err(
            "text_score must be between 0.0 and 1.0",
        ));
    }
    let backend: &'static str = match backend {
        "ort" => "ort",
        "ov" => "ov",
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown backend {other:?}; expected 'ort' or 'ov'"
            )))
        }
    };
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
        return Err(PyValueError::new_err(
            "det_box_thresh must be between 0.0 and 1.0",
        ));
    }
    let t = threads
        .or_else(|| env_usize("OCR_THREADS"))
        .unwrap_or_else(hardware::physical_cores)
        .max(1);
    let dir = resolve_model_dir(model_dir);
    let cache = cache_root(resolve_cache_dir(cache_dir).as_deref())?;
    let det_t = env_usize("OCR_DET_THREADS").unwrap_or(t.min(8)).clamp(1, t);
    let det_max = det_max_side.unwrap_or(ocr::DEFAULT_DET_MAX_SIDE);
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
    if backend == "ov" {
        #[cfg(feature = "openvino-backend")]
        return new_ov_engine(
            det_size,
            rec_size,
            model_dir,
            dir.as_deref(),
            cache.as_path(),
            t,
            det_t,
            pool,
            det_max,
            det_box_thresh,
            det_thresh,
            det_unclip_ratio,
            det_max_candidates,
            text_score,
            det_use_dilation,
            det_min_side,
            width,
        );
        #[cfg(not(feature = "openvino-backend"))]
        return Err(PyRuntimeError::new_err(
            "backend=\"ov\" needs a rebuild with `--features openvino-backend` \
             (plus OpenVINO native libs at build time)",
        ));
    }
    #[cfg(not(feature = "ort-backend"))]
    return Err(PyRuntimeError::new_err(
        "backend=\"ort\" is not available in this OpenVINO-only build; \
         install the default readrs wheel for ONNX Runtime",
    ));
    #[cfg(feature = "ort-backend")]
    {
        let (det_bytes, det_source) = resolve_det(det_size, dir.as_deref(), cache.as_path())?;
        let (rec_bytes, dict, rec_source) = resolve_rec(rec_size, dir.as_deref(), cache.as_path())?;
        let rb = rec_batch.unwrap_or(ocr::DEFAULT_REC_BATCH);
        let mut engine = BackendEngine::Ort(
            Engine::from_memory(
                det_size,
                rec_size,
                &det_bytes,
                &rec_bytes,
                dict,
                t,
                det_t,
                rb,
                det_box_thresh,
                det_thresh,
                det_unclip_ratio,
                det_max_candidates,
                text_score,
                det_use_dilation,
                pool,
                det_max,
            )
            .map_err(|e| PyRuntimeError::new_err(format!("failed to init OCR engine: {e}")))?,
        );
        engine.set_input_limits(det_min_side, Some(width));
        let dir_str = dir.map(|p| p.to_string_lossy().into_owned());
        let cache_str = cache.to_string_lossy().into_owned();
        Ok((engine, det_source, rec_source, dir_str, cache_str))
    }
}

/// OpenVINO twin of the ORT construction path: same knobs, IR weights instead
/// of ONNX bytes. `rec_batch` is always singleton here (static bucket
/// shapes), so any user value is ignored and `config` reports 1.
#[cfg(feature = "openvino-backend")]
#[allow(clippy::too_many_arguments)]
fn new_ov_engine(
    det_size: &str,
    rec_size: &str,
    explicit_dir: Option<&str>,
    model_dir: Option<&std::path::Path>,
    cache_root: &std::path::Path,
    threads: usize,
    det_threads: usize,
    pool: usize,
    det_max: i64,
    det_box_thresh: f32,
    det_thresh: f32,
    det_unclip_ratio: f64,
    det_max_candidates: usize,
    text_score: f32,
    det_use_dilation: bool,
    det_min_side: Option<i64>,
    rec_min_width: usize,
) -> PyResult<(
    BackendEngine,
    &'static str,
    &'static str,
    Option<String>,
    String,
)> {
    // Weights resolve local-first, then cache/download — same contract as
    // ONNX. Explicit `model_dir` beats `OV_IR_DIR` (constructor beats env),
    // which beats the `READRS_MODEL_DIR` fallback.
    let ir_dir = resolve_ir_dir(explicit_dir, model_dir);
    let dict = match ir_dir
        .as_deref()
        .and_then(|d| local_dict(Some(d), rec_size))
    {
        Some(json) => parse_dict_owned(&json, rec_size)?,
        None => parse_dict(if rec_size == "tiny" {
            TINY_DICT
        } else {
            BIG_DICT
        }),
    };
    let (det_xml_asset, det_bin_asset) = ir_det_assets(det_size);
    let (rec_xml_asset, rec_bin_asset) = ir_rec_assets(rec_size);
    let (det_xml, det_src) = ir_file_resolved(
        ir_dir.as_deref(),
        det_size,
        "det.xml",
        det_xml_asset,
        cache_root,
    )?;
    let (det_bin, _) = ir_file_resolved(
        ir_dir.as_deref(),
        det_size,
        "det.bin",
        det_bin_asset,
        cache_root,
    )?;
    let (rec_xml, rec_src) = ir_file_resolved(
        ir_dir.as_deref(),
        rec_size,
        "rec.xml",
        rec_xml_asset,
        cache_root,
    )?;
    let (rec_bin, _) = ir_file_resolved(
        ir_dir.as_deref(),
        rec_size,
        "rec.bin",
        rec_bin_asset,
        cache_root,
    )?;
    let mut engine = BackendEngine::Ov(
        ov_backend::OvEngine::from_files(
            det_size,
            rec_size,
            &det_xml.to_string_lossy(),
            &det_bin.to_string_lossy(),
            &rec_xml.to_string_lossy(),
            &rec_bin.to_string_lossy(),
            dict,
            threads,
            det_threads,
            det_box_thresh,
            det_thresh,
            det_unclip_ratio,
            det_max_candidates,
            text_score,
            det_use_dilation,
            pool,
            det_max,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("failed to init OV engine: {e}")))?,
    );
    engine.set_input_limits(det_min_side, Some(rec_min_width));
    let dir_str = ir_dir.map(|d| d.to_string_lossy().into_owned());
    let cache_str = cache_root.to_string_lossy().into_owned();
    Ok((engine, det_src, rec_src, dir_str, cache_str))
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
    explicit: Option<&str>,
    fallback: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    if let Some(raw) = explicit.filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(raw));
    }
    if let Ok(raw) = std::env::var("OV_IR_DIR") {
        if !raw.is_empty() {
            return Some(std::path::PathBuf::from(raw));
        }
    }
    fallback.map(std::path::Path::to_path_buf)
}

/// One IR file: local layout first, else the shared cache or a one-time
/// release download. Returns the path and `local`/`cached`/`downloaded` with a
/// single cache probe deciding the label.
#[cfg(feature = "openvino-backend")]
fn ir_file_resolved(
    dir: Option<&std::path::Path>,
    size: &str,
    filename: &str,
    asset: &str,
    cache_root: &std::path::Path,
) -> PyResult<(std::path::PathBuf, &'static str)> {
    if let Some(path) = dir.map(|d| d.join(size).join(filename)) {
        if path.is_file() {
            return Ok((path, "local"));
        }
    }
    let cache = cache_dir_for(size, cache_root);
    let (_, source) = fetch_cached_with_hint(
        &cache,
        filename,
        asset,
        size,
        "pass OV_IR_DIR or model_dir with local IR weights for offline use",
    )?;
    Ok((cache.join(filename), source))
}

/// Plain-Rust OCR output (GIL-free), assembled into a Python dict afterwards.
type RawResult = (
    String,
    String,
    Vec<(usize, [i32; 2], [i32; 2], String, f32)>,
);

fn run_ocr(
    engine: &Mutex<BackendEngine>,
    raw: &RawInput,
    opts: preprocess::PreOpts,
) -> Result<RawResult, String> {
    let dbg = std::env::var("OCR_DEBUG").is_ok();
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
    // Preprocessing may resize/rotate the image; `transform` maps detected boxes
    // back to the ORIGINAL image coordinates so returned bounds stay aligned.
    let workers = engine.lock().map_err(|e| e.to_string())?.workers();
    let (img, transform) = workers.install(|| preprocess::preprocess(img, &opts));
    let mut eng = engine.lock().map_err(|e| e.to_string())?;
    let res = eng.run(&img)?;
    drop(eng);
    Ok(finish_ocr(res, transform))
}

fn finish_ocr(res: Vec<ocr::OcrResult>, transform: preprocess::Transform) -> RawResult {
    let dbg = std::env::var("OCR_DEBUG").is_ok();
    let tl = std::time::Instant::now();
    // Text/layout run in the (straightened, scaled) preprocessed space.
    let (text, bounds) = layout::extract_text_and_bounds(&res);
    let structured = layout::structured_text(&res);
    if dbg {
        eprintln!("[dbg] layout: {:.3}s", tl.elapsed().as_secs_f64());
    }
    // Bounds are mapped back to original-image coordinates for the caller.
    let items = bounds
        .into_iter()
        .map(|(i, b)| {
            let mapped = transform.map_box([
                b.top_left[0],
                b.top_left[1],
                b.bottom_right[0],
                b.bottom_right[1],
            ]);
            (
                i,
                [mapped[0], mapped[1]],
                [mapped[2], mapped[3]],
                b.text,
                b.confidence,
            )
        })
        .collect();
    (text, structured, items)
}

/// Decode bounded windows in parallel, then share recognition work across pages.
/// Array inputs skip decoding; bytes decode here without the GIL.
fn run_ocr_batch(
    engine: &Mutex<BackendEngine>,
    raws: &[RawInput],
    opts: preprocess::PreOpts,
    batch_size: usize,
) -> Result<Vec<RawResult>, String> {
    use rayon::prelude::*;
    let workers = engine.lock().map_err(|e| e.to_string())?.workers();
    let mut output = Vec::with_capacity(raws.len());
    for chunk in raws.chunks(batch_size) {
        let prepared: Result<Vec<_>, String> = workers.install(|| {
            chunk
                .par_iter()
                .enumerate()
                .map(|(i, raw)| {
                    let img = raw_to_image(raw)
                        .map_err(|e| format!("image {}: {e}", output.len() + i))?;
                    Ok(preprocess::preprocess(img, &opts))
                })
                .collect()
        });
        let (imgs, transforms): (Vec<_>, Vec<_>) = prepared?.into_iter().unzip();
        let results = engine.lock().map_err(|e| e.to_string())?.run_many(&imgs)?;
        output.extend(workers.install(|| {
            results
                .into_par_iter()
                .zip(transforms)
                .map(|(res, tr)| finish_ocr(res, tr))
                .collect::<Vec<_>>()
        }));
    }
    Ok(output)
}

/// Decode crops and read each one in order; `(text, confidence)` per crop, unfiltered.
fn run_rec(engine: &Mutex<BackendEngine>, raws: &[RawInput]) -> Result<Vec<(String, f32)>, String> {
    use rayon::prelude::*;
    if raws.is_empty() {
        return Ok(Vec::new());
    }
    let workers = engine.lock().map_err(|e| e.to_string())?.workers();
    let imgs: Result<Vec<ImageRgb>, String> = workers.install(|| {
        raws.par_iter()
            .enumerate()
            .map(|(i, raw)| raw_to_image(raw).map_err(|e| format!("crop {i}: {e}")))
            .collect()
    });
    engine.lock().map_err(|e| e.to_string())?.rec(&imgs?)
}

/// Detect text boxes without recognizing; boxes are in source-image coordinates.
fn run_det(engine: &Mutex<BackendEngine>, raw: &RawInput) -> Result<Vec<[i32; 4]>, String> {
    let img = raw_to_image(raw)?;
    engine.lock().map_err(|e| e.to_string())?.det(&img)
}

fn build_dict<'py>(py: Python<'py>, raw: RawResult) -> PyResult<Bound<'py, PyDict>> {
    let (text, structured, items) = raw;
    let out = PyDict::new(py);
    out.set_item("text", text)?;
    out.set_item("structured_text", structured)?;
    let bounds = PyDict::new(py);
    for (i, tl, br, t, conf) in items {
        let entry = PyDict::new(py);
        entry.set_item("topLeftCoord", PyTuple::new(py, [tl[0], tl[1]])?)?;
        entry.set_item("bottomRightCoord", PyTuple::new(py, [br[0], br[1]])?)?;
        entry.set_item("text", t)?;
        entry.set_item("confidence", conf)?;
        bounds.set_item(i, entry)?;
    }
    out.set_item("bounds", bounds)?;
    Ok(out)
}

/// A reusable OCR engine holding the loaded inference sessions. Construct once
/// and reuse across images. Thread-safe: calls are serialized internally and
/// the GIL is released during inference.
#[pyclass]
struct OcrEngine {
    inner: Mutex<BackendEngine>,
    backend: &'static str,
    det_source: &'static str,
    rec_source: &'static str,
    model_dir: Option<String>,
    cache_dir: String,
}

#[pymethods]
impl OcrEngine {
    /// Create an engine.
    ///
    /// Args:
    ///     model_size: "tiny" (default), "small", or "medium". Sizes not
    ///         bundled in this build are downloaded once and cached on first use.
    ///     det_model_size: detection model size; defaults to model_size.
    ///     rec_model_size: recognition model size; defaults to model_size.
    ///         Mixing sizes (e.g. tiny det + small rec) loads one of each.
    ///     model_dir: optional directory with local weights
    ///         (`{model_dir}/{tiny,small,medium}/{det.onnx,rec.onnx}`, plus an
    ///         optional `char_dict.json` per size). Falls back to
    ///         `READRS_MODEL_DIR`. Local files beat bundled, cached, and
    ///         downloaded weights, so a code-only build stays fully offline.
    ///     cache_dir: optional download cache root (`{cache_dir}/{size}/`).
    ///         Falls back to `READRS_CACHE_DIR`, else the OS cache
    ///         (`.../readrs/v<VERSION>`). An override is unversioned so
    ///         upgrades reuse the same files.
    ///     threads: total CPU budget; defaults to available physical cores,
    ///         respecting affinity and container limits.
    ///     rec_batch: actual recognition batch cap (default 1).
    ///     det_max_side: detector longer-side cap (default 1600).
    ///     det_min_side: detector minimum short side (default 736; 0 disables
    ///         minimum-side upscaling, with multiple-of-32 rounding retained).
    ///     rec_min_width: padding floor (tiny=64, small=96, medium=320).
    ///         Use 320 for reference padding. Changes can affect recognition.
    ///     det_thresh: prob-map threshold (default 0.2).
    ///     det_box_thresh: box-score threshold (default 0.40 tiny, 0.45 small/medium).
    ///     det_unclip_ratio: unclip expansion ratio (default 1.4).
    ///     det_max_candidates: max detection components examined before box
    ///         scoring (default 3000). The scan stops at the cap, so this is a
    ///         work bound, not a top-N by score.
    ///     text_score: drop reads below this conf (default 0.0 keep-all).
    ///     det_use_dilation: 2x2 mask dilate before components (default False).
    ///     backend: inference runtime; defaults to the wheel's compiled
    ///         backend ("ort" in the default wheel, "ov" in the OpenVINO
    ///         wheel). "ov" needs IR weights (`{dir}/{size}/det.xml`,
    ///         `det.bin`, `rec.xml`, `rec.bin` in `OV_IR_DIR` or `model_dir`);
    ///         its `rec_batch` is always singleton regardless of the argument.
    #[new]
    #[pyo3(signature = (model_size="tiny", threads=None, rec_batch=None, det_max_side=None, *, det_model_size=None, rec_model_size=None, model_dir=None, cache_dir=None, det_min_side=None, rec_min_width=None, det_thresh=None, det_box_thresh=None, det_unclip_ratio=None, det_max_candidates=None, text_score=None, det_use_dilation=None, backend=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        model_size: &str,
        threads: Option<usize>,
        rec_batch: Option<usize>,
        det_max_side: Option<i64>,
        det_model_size: Option<&str>,
        rec_model_size: Option<&str>,
        model_dir: Option<&str>,
        cache_dir: Option<&str>,
        det_min_side: Option<i64>,
        rec_min_width: Option<usize>,
        det_thresh: Option<f32>,
        det_box_thresh: Option<f32>,
        det_unclip_ratio: Option<f64>,
        det_max_candidates: Option<usize>,
        text_score: Option<f32>,
        det_use_dilation: Option<bool>,
        backend: Option<&str>,
    ) -> PyResult<Self> {
        // Model construction and downloads run without holding the GIL.
        let backend_static: &'static str = match backend {
            Some("ov") => "ov",
            Some(_) => "ort",
            None => default_backend(),
        };
        let backend: &str = match backend {
            Some(name) => name,
            None => default_backend(),
        };
        let size = model_size.to_string();
        let det_size = det_model_size.map(str::to_string);
        let rec_size = rec_model_size.map(str::to_string);
        let dir = model_dir.map(str::to_string);
        let cache = cache_dir.map(str::to_string);
        let (engine, det_source, rec_source, resolved_dir, resolved_cache) =
            py.allow_threads(|| {
                new_engine(
                    backend,
                    &size,
                    det_size.as_deref(),
                    rec_size.as_deref(),
                    dir.as_deref(),
                    cache.as_deref(),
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
                )
            })?;
        Ok(Self {
            inner: Mutex::new(engine),
            backend: backend_static,
            det_source,
            rec_source,
            model_dir: resolved_dir,
            cache_dir: resolved_cache,
        })
    }

    /// OCR several images (encoded bytes or uint8 numpy arrays), preserving
    /// order. A bounded window shares recognition workers across pages;
    /// detection retains each page's shape.
    #[pyo3(signature = (images, *, batch_size=4, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", auto_orient=true))]
    #[allow(clippy::too_many_arguments)]
    fn ocr_batch<'py>(
        &self,
        py: Python<'py>,
        images: Vec<Bound<'py, PyAny>>,
        batch_size: usize,
        resize: bool,
        denoise: bool,
        deskew: bool,
        binarize: bool,
        colorspace: &str,
        auto_orient: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size must be positive"));
        }
        let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
        let opts = preprocess::PreOpts {
            resize,
            denoise,
            deskew,
            binarize,
        };
        let raws: Vec<RawInput> = images
            .iter()
            .enumerate()
            .map(|(i, obj)| {
                extract_input(obj, cs, auto_orient)
                    .map_err(|e| PyValueError::new_err(format!("image {i}: {e}")))
            })
            .collect::<PyResult<_>>()?;
        let raw = py
            .allow_threads(|| run_ocr_batch(&self.inner, &raws, opts, batch_size))
            .map_err(PyRuntimeError::new_err)?;
        raw.into_iter().map(|r| build_dict(py, r)).collect()
    }

    /// Read pre-cropped line images (encoded bytes or uint8 numpy arrays);
    /// `[{"text", "confidence"}]` in input order. Every read is returned:
    /// `text_score` filtering (including whitespace-only drops) applies only
    /// to `ocr`/`ocr_batch`.
    #[pyo3(signature = (crops, colorspace="rgb", auto_orient=true))]
    fn rec<'py>(
        &self,
        py: Python<'py>,
        crops: Vec<Bound<'py, PyAny>>,
        colorspace: &str,
        auto_orient: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
        let raws: Vec<RawInput> = crops
            .iter()
            .enumerate()
            .map(|(i, obj)| {
                extract_input(obj, cs, auto_orient)
                    .map_err(|e| PyValueError::new_err(format!("crop {i}: {e}")))
            })
            .collect::<PyResult<_>>()?;
        let out = py
            .allow_threads(|| run_rec(&self.inner, &raws))
            .map_err(PyRuntimeError::new_err)?;
        out.into_iter()
            .map(|(t, conf)| {
                let d = PyDict::new(py);
                d.set_item("text", t)?;
                d.set_item("confidence", conf)?;
                Ok(d)
            })
            .collect()
    }

    /// Find text boxes without reading; only detection runs per call, but the
    /// engine still resolves both detection and recognition weights at
    /// construction.
    /// Mix model sizes in one engine with det_model_size/rec_model_size.
    #[pyo3(signature = (image, colorspace="rgb", auto_orient=true))]
    fn det<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        colorspace: &str,
        auto_orient: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
        let raw = extract_input(image, cs, auto_orient).map_err(PyValueError::new_err)?;
        let boxes = py
            .allow_threads(|| run_det(&self.inner, &raw))
            .map_err(PyRuntimeError::new_err)?;
        boxes
            .into_iter()
            .map(|b| {
                let d = PyDict::new(py);
                d.set_item("topLeftCoord", PyTuple::new(py, [b[0], b[1]])?)?;
                d.set_item("bottomRightCoord", PyTuple::new(py, [b[2], b[3]])?)?;
                Ok(d)
            })
            .collect()
    }

    /// Resolved CPU and input-shape settings for diagnostics and reproducibility.
    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (settings, det_settings, models) = py
            .allow_threads(|| {
                self.inner
                    .lock()
                    .map(|e| (e.settings(), e.det_settings(), e.model_names()))
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        let out = PyDict::new(py);
        for (key, value) in models {
            out.set_item(key, value)?;
        }
        out.set_item("backend", self.backend)?;
        #[cfg(feature = "openvino-backend")]
        if self.backend == "ov" {
            out.set_item("ov_runtime", ov_backend::runtime_version())?;
        }
        out.set_item("det_source", self.det_source)?;
        out.set_item("rec_source", self.rec_source)?;
        out.set_item("model_dir", self.model_dir.clone())?;
        out.set_item("cache_dir", self.cache_dir.clone())?;
        for (key, value) in settings {
            out.set_item(key, value)?;
        }
        for (key, value) in det_settings {
            out.set_item(key, value)?;
        }
        Ok(out)
    }

    /// Run OCR on encoded image bytes (jpeg/png/webp/bmp/tiff/gif) or a uint8
    /// numpy array (`(H, W, 3)` RGB/BGR, `(H, W)` gray, `(H, W, 4)` RGBA/BGRA).
    ///
    /// Optional preprocessing (applied in this order): ``resize`` (down to
    /// ≤2100×3000), ``denoise`` (fast NLM), ``deskew``, ``binarize`` (Sauvola).
    /// ``colorspace`` (`"rgb"`/`"bgr"`) applies to 3-channel (and 4-channel)
    /// arrays; encoded bytes are always decoded as RGB. ``auto_orient`` (default
    /// True) applies EXIF/WebP/TIFF orientation tags to encoded bytes before
    /// OCR, so phone photos are read upright; bounds then refer to the upright
    /// image. Pass ``False`` to read the stored pixel orientation.
    /// Returns ``{"text": str, "structured_text": str, "bounds": {idx: {...}}}``.
    #[pyo3(signature = (image, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", auto_orient=true))]
    #[allow(clippy::too_many_arguments)]
    fn ocr<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        resize: bool,
        denoise: bool,
        deskew: bool,
        binarize: bool,
        colorspace: &str,
        auto_orient: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
        let opts = preprocess::PreOpts {
            resize,
            denoise,
            deskew,
            binarize,
        };
        let raw = extract_input(image, cs, auto_orient).map_err(PyValueError::new_err)?;
        let out = py
            .allow_threads(|| run_ocr(&self.inner, &raw, opts))
            .map_err(PyRuntimeError::new_err)?;
        build_dict(py, out)
    }

    /// Run OCR on a base64-encoded image string (same payload as the original
    /// paddle-ocr-api ``image_base64`` field). See ``ocr`` for the options.
    #[pyo3(signature = (image_base64, resize=false, denoise=false, deskew=false, binarize=false, auto_orient=true))]
    #[allow(clippy::too_many_arguments)]
    fn ocr_base64<'py>(
        &self,
        py: Python<'py>,
        image_base64: &str,
        resize: bool,
        denoise: bool,
        deskew: bool,
        binarize: bool,
        auto_orient: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let bytes = py
            .allow_threads(|| {
                base64::engine::general_purpose::STANDARD.decode(image_base64.as_bytes())
            })
            .map_err(|e| PyValueError::new_err(format!("invalid base64: {e}")))?;
        let opts = preprocess::PreOpts {
            resize,
            denoise,
            deskew,
            binarize,
        };
        let backing = PyBytes::new(py, &bytes);
        let raw = RawInput::Encoded(
            backing
                .extract::<PyBackedBytes>()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            auto_orient,
        );
        let out = py
            .allow_threads(|| run_ocr(&self.inner, &raw, opts))
            .map_err(PyRuntimeError::new_err)?;
        build_dict(py, out)
    }

    /// Apply the enabled preprocessing steps (resize, denoise, deskew, binarize)
    /// in one pass (this does not run OCR). By default returns the prepared
    /// image as PNG bytes; with ``return_array=True`` returns a uint8
    /// ``(H, W, 3)`` numpy array instead (no PNG round-trip before ``ocr``).
    /// If every option is ``False``, bytes without an orientation tag pass
    /// through unchanged while array input is returned as a layout-converted
    /// ``(H, W, 3)`` array regardless of ``return_array``. ``auto_orient``
    /// (default True) rotates tagged bytes upright, re-encoding them as PNG
    /// when no other option is set; pass ``False`` to keep the stored pixels.
    #[pyo3(signature = (image, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", return_array=false, auto_orient=true))]
    #[allow(clippy::too_many_arguments)]
    fn prepare<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        resize: bool,
        denoise: bool,
        deskew: bool,
        binarize: bool,
        colorspace: &str,
        return_array: bool,
        auto_orient: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
        let opts = preprocess::PreOpts {
            resize,
            denoise,
            deskew,
            binarize,
        };
        let raw = extract_input(image, cs, auto_orient).map_err(PyValueError::new_err)?;
        let out = py
            .allow_threads(|| {
                let workers = self.inner.lock().map_err(|e| e.to_string())?.workers();
                workers.install(|| prepare_raw(&raw, opts, return_array))
            })
            .map_err(PyRuntimeError::new_err)?;
        match out {
            Prepared::Bytes(bytes) => Ok(PyBytes::new(py, &bytes).into_any()),
            Prepared::Pixels(img) => Ok(image_to_pyarray(py, &img)?.into_any()),
        }
    }
}

// ---- module-level convenience using a lazily-built default engine ----
static DEFAULT_ENGINE: OnceLock<Mutex<BackendEngine>> = OnceLock::new();
static DEFAULT_INIT: Mutex<()> = Mutex::new(());

fn default_engine() -> PyResult<&'static Mutex<BackendEngine>> {
    if let Some(e) = DEFAULT_ENGINE.get() {
        return Ok(e);
    }
    let _init = DEFAULT_INIT
        .lock()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if let Some(e) = DEFAULT_ENGINE.get() {
        return Ok(e);
    }
    let built = new_engine(
        default_backend(),
        "tiny",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )?;
    Ok(DEFAULT_ENGINE.get_or_init(|| Mutex::new(built.0)))
}

/// OCR multiple images with the shared default engine. Each image may be
/// encoded bytes or a uint8 numpy array (see ``OcrEngine.ocr``).
#[pyfunction]
#[pyo3(name = "ocr_batch", signature = (images, *, batch_size=4, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", auto_orient=true))]
#[allow(clippy::too_many_arguments)]
fn py_ocr_batch<'py>(
    py: Python<'py>,
    images: Vec<Bound<'py, PyAny>>,
    batch_size: usize,
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
    colorspace: &str,
    auto_orient: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if batch_size == 0 {
        return Err(PyValueError::new_err("batch_size must be positive"));
    }
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
    let opts = preprocess::PreOpts {
        resize,
        denoise,
        deskew,
        binarize,
    };
    let raws: Vec<RawInput> = images
        .iter()
        .enumerate()
        .map(|(i, obj)| {
            extract_input(obj, cs, auto_orient)
                .map_err(|e| PyValueError::new_err(format!("image {i}: {e}")))
        })
        .collect::<PyResult<_>>()?;
    let engine = py.allow_threads(default_engine)?;
    let raw = py
        .allow_threads(|| run_ocr_batch(engine, &raws, opts, batch_size))
        .map_err(PyRuntimeError::new_err)?;
    raw.into_iter().map(|r| build_dict(py, r)).collect()
}

/// OCR encoded image bytes or a uint8 numpy array using a shared default engine.
#[pyfunction]
#[pyo3(name = "ocr", signature = (image, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", auto_orient=true))]
#[allow(clippy::too_many_arguments)]
fn py_ocr<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
    colorspace: &str,
    auto_orient: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
    let opts = preprocess::PreOpts {
        resize,
        denoise,
        deskew,
        binarize,
    };
    let raw = extract_input(image, cs, auto_orient).map_err(PyValueError::new_err)?;
    let engine = py.allow_threads(default_engine)?;
    let out = py
        .allow_threads(|| run_ocr(engine, &raw, opts))
        .map_err(PyRuntimeError::new_err)?;
    build_dict(py, out)
}

/// OCR a base64-encoded image using a shared default engine.
#[pyfunction]
#[pyo3(name = "ocr_base64", signature = (image_base64, resize=false, denoise=false, deskew=false, binarize=false, auto_orient=true))]
fn py_ocr_base64<'py>(
    py: Python<'py>,
    image_base64: &str,
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
    auto_orient: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let bytes = py
        .allow_threads(|| base64::engine::general_purpose::STANDARD.decode(image_base64.as_bytes()))
        .map_err(|e| PyValueError::new_err(format!("invalid base64: {e}")))?;
    let opts = preprocess::PreOpts {
        resize,
        denoise,
        deskew,
        binarize,
    };
    let engine = py.allow_threads(default_engine)?;
    let backing = PyBytes::new(py, &bytes);
    let raw = RawInput::Encoded(
        backing
            .extract::<PyBackedBytes>()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        auto_orient,
    );
    let out = py
        .allow_threads(|| run_ocr(engine, &raw, opts))
        .map_err(PyRuntimeError::new_err)?;
    build_dict(py, out)
}

/// Apply the enabled preprocessing steps (no OCR). Returns PNG bytes by
/// default, or a uint8 ``(H, W, 3)`` numpy array with ``return_array=True``.
/// Returns the input unchanged when no option is set and bytes carry no
/// orientation tag, except that array input is always returned as a
/// layout-converted ``(H, W, 3)`` array. ``auto_orient`` (default True) rotates
/// tagged bytes upright.
#[pyfunction]
#[pyo3(name = "prepare", signature = (image, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", return_array=false, auto_orient=true))]
#[allow(clippy::too_many_arguments)]
fn py_prepare<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
    colorspace: &str,
    return_array: bool,
    auto_orient: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let cs = parse_colorspace(colorspace).map_err(PyValueError::new_err)?;
    let opts = preprocess::PreOpts {
        resize,
        denoise,
        deskew,
        binarize,
    };
    let raw = extract_input(image, cs, auto_orient).map_err(PyValueError::new_err)?;
    let out = py
        .allow_threads(|| prepare_raw(&raw, opts, return_array))
        .map_err(PyRuntimeError::new_err)?;
    match out {
        Prepared::Bytes(bytes) => Ok(PyBytes::new(py, &bytes).into_any()),
        Prepared::Pixels(img) => Ok(image_to_pyarray(py, &img)?.into_any()),
    }
}

#[pymodule]
fn readrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    #[cfg(feature = "ort-backend")]
    m.add("__runtime_build__", ort::info())?;
    #[cfg(all(feature = "openvino-backend", not(feature = "ort-backend")))]
    m.add("__runtime_build__", ov_backend::runtime_version())?;
    // Compiled inference backends: the default wheel ships "ort", the
    // OpenVINO wheel ships "ov". A/B dev builds can carry both.
    let backends: Vec<&str> = [
        (cfg!(feature = "ort-backend"), "ort"),
        (cfg!(feature = "openvino-backend"), "ov"),
    ]
    .into_iter()
    .filter_map(|(enabled, name)| enabled.then_some(name))
    .collect();
    m.add("__backends__", backends)?;
    m.add_class::<OcrEngine>()?;
    m.add_function(wrap_pyfunction!(py_ocr, m)?)?;
    m.add_function(wrap_pyfunction!(py_ocr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_ocr_base64, m)?)?;
    m.add_function(wrap_pyfunction!(py_prepare, m)?)?;
    Ok(())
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
    fn plausible_weights_flags_truncated_and_garbage() {
        let mut onnx = vec![0u8; 1024 * 1024];
        onnx[0] = 0x08;
        assert!(plausible_weights("det.onnx", &onnx));
        assert!(!plausible_weights("det.onnx", &onnx[..4096]));
        assert!(!plausible_weights("det.onnx", &vec![0u8; 1024 * 1024]));
        let mut xml = Vec::with_capacity(64 * 1024);
        xml.extend_from_slice(b"<?xml version=\"1.0\"?>");
        xml.resize(64 * 1024, b' ');
        assert!(plausible_weights("det.xml", &xml));
        assert!(!plausible_weights("det.xml", b"<?xml version=\"1.0\"?>"));
        assert!(plausible_weights("det.bin", &vec![7u8; 256 * 1024]));
        assert!(!plausible_weights("det.bin", &vec![7u8; 1024]));
    }

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn model_checksums_are_complete_and_well_formed() {
        assert_eq!(MODEL_SHA256.len(), 18);
        for (asset, hash) in MODEL_SHA256 {
            assert!(asset.starts_with("ppocrv6_"), "{asset}");
            assert_eq!(hash.len(), 64, "{asset}");
            assert!(hash.chars().all(|c| c.is_ascii_hexdigit()), "{asset}");
            assert!(expected_sha256(asset).is_some(), "{asset}");
        }
    }

    #[test]
    fn verify_weights_rejects_unknown_assets_and_mismatches() {
        assert!(verify_weights("unknown.onnx", b"bytes").is_err());
        assert!(verify_weights("ppocrv6_tiny_det.onnx", b"bytes").is_err());
    }

    #[test]
    fn write_cache_file_replaces_atomically_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("readrs_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_cache_file(&dir, "det.onnx", b"first").unwrap();
        write_cache_file(&dir, "det.onnx", b"second").unwrap();
        assert_eq!(std::fs::read(dir.join("det.onnx")).unwrap(), b"second");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp files left behind: {leftovers:?}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
