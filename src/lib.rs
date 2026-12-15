//! readrs — a fast, CPU-only OCR engine for PaddleOCR's PP-OCRv6 detection and
//! recognition models.
//!
//! The default build is a pure Rust library. The `python` feature adds the
//! PyO3 extension module used by the readrs wheel.
//!
//! ```
//! use readrs::{Engine, EngineOptions, ImageView, ModelSize, PixelFormat};
//!
//! # fn run(rgb: &[u8], width: usize, height: usize) -> Result<(), readrs::OcrError> {
//! let mut options = EngineOptions::default();
//! options.model_size = ModelSize::Tiny;
//! let engine = Engine::new(options)?;
//!
//! let image = ImageView {
//!     data: rgb,
//!     width,
//!     height,
//!     stride: width * 3,
//!     format: PixelFormat::Rgb8,
//! };
//! let output = engine.ocr(image)?;
//! println!("{}", output.text);
//! # Ok(())
//! # }
//! ```
//!
//! [`ImageView`] accepts `Rgb8`, `Bgr8`, `Rgba8`, `Bgra8` and `Gray8` pixels;
//! BGR inputs are swapped to RGB during conversion.
//!
//! `OcrOutput`, `OcrLine`, `RecognizedText`, `PreparedImage` and `OcrError`
//! are `#[non_exhaustive]` — read their fields, do not construct them with
//! struct literals. `EngineOptions`, `BatchOptions` and `PreprocessOptions`
//! remain exhaustive. Resource bounds are validated at construction:
//! `det_max_side` accepts 32..=8192 when positive (`<= 0` restores 4000), and
//! the `REC_BUDGET` environment cap clamps at 8192.
//!
//! Model weights are optional at build time (cargo features `bundled-tiny`,
//! `bundled-small`, `bundled-medium`; default wheel bundles nothing). Sizes
//! that aren't embedded load from `model_dir`, the local cache, or a one-time
//! download from the GitHub release. The character dictionaries are kilobytes
//! and always embedded.

#[cfg(not(any(feature = "ort-backend", feature = "openvino-backend")))]
compile_error!("readrs requires the `ort-backend` or `openvino-backend` feature");

mod api;
#[cfg(feature = "python")]
mod bindings;
mod cv;
mod engine;
mod error;
mod hardware;
mod input;
mod layout;
mod ocr;
mod output;
#[cfg(feature = "openvino-backend")]
mod ov_backend;
mod preprocess;
mod weights;

pub use api::{
    Backend, BatchOptions, Engine, EngineOptions, ImageView, ModelSize, PixelFormat,
    PreprocessOptions,
};
pub use error::OcrError;
pub use output::{OcrLine, OcrOutput, PreparedImage, RecognizedText};

// Older-glibc compatibility shims for the Python wheel. Prebuilt components
// (ONNX Runtime, Rust std) reference a few symbols from newer glibc; we provide
// them ourselves so the references resolve at link time and the wheels run on
// older glibc:
//   - __isoc23_strto{l,ll,ull} (glibc 2.38) — ONNX Runtime's strtol* redirects.
//   - __libc_single_threaded   (glibc 2.32) — Rust std's atomics fast-path.
// Gated behind `glibc-compat` (enabled by `python`) so a downstream Rust binary
// does not get these global symbols from the rlib.
#[cfg(all(target_os = "linux", feature = "glibc-compat"))]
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

#[cfg(feature = "python")]
use bindings::{py_ocr, py_ocr_base64, py_ocr_batch, py_prepare, OcrEngine};
#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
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
