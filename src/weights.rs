//! Model weights: embedded assets, pinned SHA-256 verification, resolution
//! from `model_dir`/bundles/cache, and the download cache.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
#[cfg(feature = "ort-backend")]
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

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
pub(crate) const TINY_DICT: &str = include_str!("../models/tiny/char_dict.json");
#[cfg(all(feature = "ort-backend", feature = "bundled-small"))]
const SMALL_DET: &[u8] = include_bytes!("../models/small/det.onnx");
#[cfg(all(feature = "ort-backend", feature = "bundled-small"))]
const SMALL_REC: &[u8] = include_bytes!("../models/small/rec.onnx");
// small and medium share the same (larger) character dictionary
pub(crate) const BIG_DICT: &str = include_str!("../models/small/char_dict.json");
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

/// Hard cap on the body of a single downloaded asset. The largest shipped
/// asset is about 76.5 MB, so 160 MiB leaves headroom while bounding memory.
const MAX_ASSET_BYTES: usize = 160 * 1024 * 1024;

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

pub(crate) fn parse_dict(json: &str) -> Vec<String> {
    serde_json::from_str(json).expect("embedded char_dict.json is valid")
}

pub(crate) fn check_size(size: &str) -> PyResult<()> {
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
pub(crate) fn resolve_model_dir(explicit: Option<&str>) -> Option<std::path::PathBuf> {
    let raw = explicit
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| std::env::var("READRS_MODEL_DIR").ok())
        .filter(|s| !s.is_empty())?;
    Some(std::path::PathBuf::from(raw))
}

/// Local `{model_dir}/{size}/{filename}` override, when present and plausible.
/// A missing file falls back to bundled/cached/downloaded weights. Any other
/// I/O error, or a file that is too small or has the wrong magic, is reported
/// with its path instead of being silently ignored. A file too small to be real
/// weights (a placeholder or git-lfs pointer) keeps the warning-only policy.
#[cfg(feature = "ort-backend")]
fn local_model_bytes(
    dir: Option<&std::path::Path>,
    size: &str,
    filename: &str,
) -> PyResult<Option<Vec<u8>>> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    let path = dir.join(size).join(filename);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(PyRuntimeError::new_err(format!(
                "failed to read local weights {}: {e}",
                path.display()
            )))
        }
    };
    if bytes.len() <= 1024 {
        eprintln!(
            "[readrs] ignoring {} ({} bytes): too small for model weights",
            path.display(),
            bytes.len()
        );
        return Ok(None);
    }
    if !plausible_weights(filename, &bytes) {
        return Err(PyRuntimeError::new_err(format!(
            "local weights {} ({} bytes) have the wrong magic or are truncated; \
             replace the file or remove it to use bundled/cached weights",
            path.display(),
            bytes.len()
        )));
    }
    Ok(Some(bytes))
}

/// Optional `{model_dir}/{size}/char_dict.json` for custom recognizers, parsed
/// once here so a broken local dictionary can name its path in the error.
/// Missing -> None (embedded dictionary); every other I/O or decode failure is
/// an error rather than a silent fallback.
pub(crate) fn local_dict(
    dir: Option<&std::path::Path>,
    size: &str,
) -> PyResult<Option<Vec<String>>> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    let path = dir.join(size).join("char_dict.json");
    let json = match std::fs::read_to_string(&path) {
        Ok(json) => json,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        // `read_to_string` reports invalid UTF-8 as InvalidData; that is a
        // decode error, not a missing file, and must name the path.
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            return Err(PyValueError::new_err(format!(
                "invalid UTF-8 in {}: {e}",
                path.display()
            )))
        }
        Err(e) => {
            return Err(PyRuntimeError::new_err(format!(
                "failed to read local dictionary {}: {e}",
                path.display()
            )))
        }
    };
    serde_json::from_str(&json).map(Some).map_err(|e| {
        PyValueError::new_err(format!(
            "invalid char_dict.json for {size:?} at {}: {e}",
            path.display()
        ))
    })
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
pub(crate) fn resolve_det(
    size: &str,
    model_dir: Option<&std::path::Path>,
    cache_root: &std::path::Path,
) -> PyResult<(Cow<'static, [u8]>, &'static str)> {
    if let Some(bytes) = local_model_bytes(model_dir, size, "det.onnx")? {
        return Ok((Cow::Owned(bytes), "local"));
    }
    if let Some(bytes) = bundled_det(size) {
        return Ok((Cow::Borrowed(bytes), "bundled"));
    }
    let (bytes, source) = model_bytes(size, "det.onnx", det_asset(size), cache_root)?;
    Ok((Cow::Owned(bytes), source))
}

#[cfg(feature = "ort-backend")]
pub(crate) type ResolvedRec = (Cow<'static, [u8]>, Vec<String>, &'static str);

#[cfg(feature = "ort-backend")]
pub(crate) fn resolve_rec(
    size: &str,
    model_dir: Option<&std::path::Path>,
    cache_root: &std::path::Path,
) -> PyResult<ResolvedRec> {
    let dict = match local_dict(model_dir, size)? {
        Some(dict) => dict,
        None => parse_dict(if size == "tiny" { TINY_DICT } else { BIG_DICT }),
    };
    if let Some(bytes) = local_model_bytes(model_dir, size, "rec.onnx")? {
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
pub(crate) fn resolve_cache_dir(explicit: Option<&str>) -> Option<std::path::PathBuf> {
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
pub(crate) fn cache_root(custom: Option<&std::path::Path>) -> PyResult<std::path::PathBuf> {
    if let Some(p) = custom {
        return Ok(p.to_path_buf());
    }
    dirs::cache_dir()
        .ok_or_else(|| PyRuntimeError::new_err("cannot determine a cache directory for models"))
        .map(|d| d.join("readrs").join(format!("v{VERSION}")))
}

/// Per-size cache directory under `root`.
pub(crate) fn cache_dir_for(size: &str, root: &std::path::Path) -> std::path::PathBuf {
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

/// Shared agent for weight downloads: bounded connect, per-read stalls and a
/// total request deadline, so a dead or trickling mirror cannot hold engine
/// construction open. The 5-minute cap still allows the 138 MB medium model at
/// about 4 Mbps.
fn download_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::builder()
            .timeout_connect(std::time::Duration::from_secs(30))
            .timeout_read(std::time::Duration::from_secs(60))
            .timeout_write(std::time::Duration::from_secs(30))
            .timeout(std::time::Duration::from_secs(300))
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
pub(crate) fn fetch_cached_with_hint(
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
    if let Some(announced) = expected_len {
        if announced > MAX_ASSET_BYTES {
            return Err(PyRuntimeError::new_err(format!(
                "asset {asset} from {url} announces {announced} bytes, \
                 exceeding the {MAX_ASSET_BYTES}-byte per-asset cap"
            )));
        }
    }
    let mut bytes = Vec::new();
    let mut bounded = std::io::Read::take(resp.into_reader(), (MAX_ASSET_BYTES + 1) as u64);
    std::io::Read::read_to_end(&mut bounded, &mut bytes)
        .map_err(|e| PyRuntimeError::new_err(format!("failed reading {size} model: {e}")))?;
    if bytes.len() > MAX_ASSET_BYTES {
        return Err(PyRuntimeError::new_err(format!(
            "asset {asset} from {url} exceeds the {MAX_ASSET_BYTES}-byte per-asset cap \
             ({} bytes read); no cache entry was written",
            bytes.len()
        )));
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
