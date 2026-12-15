//! Python bindings: the `OcrEngine` class and module-level functions.

use crate::engine::{
    default_backend, default_engine, lock_engine, prepare_pool, run_det, run_ocr, run_ocr_window,
    run_rec, BackendEngine, EngineConfig, MAX_REC_BATCH, MAX_THREADS,
};
use crate::input::{
    extract_input, image_to_pyarray, parse_colorspace, prepare_raw, ColorSpace, Prepared, RawInput,
};
use crate::output::OcrOutput;
#[cfg(feature = "openvino-backend")]
use crate::ov_backend;
use crate::preprocess;
use base64::Engine as _;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use std::sync::Mutex;

/// Accept a signed integer at the pyo3 boundary for an unsigned option and
/// reject negatives as `ValueError` (pyo3 would otherwise raise `OverflowError`
/// while converting to `usize`).
fn opt_usize(name: &str, value: Option<i64>) -> PyResult<Option<usize>> {
    match value {
        Some(v) if v < 0 => Err(PyValueError::new_err(format!(
            "{name} must be non-negative; got {v}"
        ))),
        Some(v) => Ok(Some(v as usize)),
        None => Ok(None),
    }
}

/// `batch_size` is parsed signed at the boundary so a negative value raises
/// the documented `ValueError` (not pyo3's `OverflowError` from a `usize`
/// conversion), matching `docs/api.md`. Zero keeps its existing message.
fn parse_batch_size(value: i64) -> PyResult<usize> {
    if value <= 0 {
        Err(PyValueError::new_err("batch_size must be positive"))
    } else {
        Ok(value as usize)
    }
}

fn colorspace_arg(value: &str) -> PyResult<ColorSpace> {
    parse_colorspace(value).map_err(PyValueError::new_err)
}

fn pre_opts(
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
) -> preprocess::PreprocessOptions {
    preprocess::PreprocessOptions {
        resize,
        denoise,
        deskew,
        binarize,
    }
}

fn extract_one(obj: &Bound<'_, PyAny>, cs: ColorSpace, auto_orient: bool) -> PyResult<RawInput> {
    extract_input(obj, cs, auto_orient).map_err(PyValueError::new_err)
}

/// Batch/crop extraction: errors name the zero-based global input index.
fn extract_indexed(
    obj: &Bound<'_, PyAny>,
    label: &str,
    index: usize,
    cs: ColorSpace,
    auto_orient: bool,
) -> PyResult<RawInput> {
    extract_input(obj, cs, auto_orient)
        .map_err(|e| PyValueError::new_err(format!("{label} {index}: {e}")))
}

/// Run Rust work without the GIL; engine/runtime failures map to
/// `RuntimeError` (extraction/argument failures stay `ValueError` at their
/// own call sites, before any GIL release).
fn run_released<T: Send>(
    py: Python<'_>,
    work: impl FnOnce() -> Result<T, String> + Send,
) -> PyResult<T> {
    py.allow_threads(work).map_err(PyRuntimeError::new_err)
}

fn decode_base64(py: Python<'_>, value: &str) -> PyResult<Vec<u8>> {
    py.allow_threads(|| base64::engine::general_purpose::STANDARD.decode(value.as_bytes()))
        .map_err(|e| PyValueError::new_err(format!("invalid base64: {e}")))
}

fn prepared_to_py<'py>(py: Python<'py>, out: Prepared) -> PyResult<Bound<'py, PyAny>> {
    match out {
        Prepared::Bytes(bytes) => Ok(PyBytes::new(py, &bytes).into_any()),
        Prepared::PythonBytes(bytes) => Ok(bytes
            .into_pyobject(py)
            .expect("PyBackedBytes conversion is infallible")
            .into_any()),
        Prepared::Pixels(img) => Ok(image_to_pyarray(py, img)?.into_any()),
    }
}

fn build_dict<'py>(py: Python<'py>, raw: OcrOutput) -> PyResult<Bound<'py, PyDict>> {
    let OcrOutput {
        text,
        structured_text,
        lines,
    } = raw;
    let out = PyDict::new(py);
    out.set_item("text", text)?;
    out.set_item("structured_text", structured_text)?;
    let bounds = PyDict::new(py);
    for line in lines {
        let entry = PyDict::new(py);
        entry.set_item(
            "topLeftCoord",
            PyTuple::new(py, [line.bounds[0], line.bounds[1]])?,
        )?;
        entry.set_item(
            "bottomRightCoord",
            PyTuple::new(py, [line.bounds[2], line.bounds[3]])?,
        )?;
        entry.set_item("text", line.text)?;
        entry.set_item("confidence", line.confidence)?;
        bounds.set_item(line.index, entry)?;
    }
    out.set_item("bounds", bounds)?;
    Ok(out)
}

/// Shared `ocr_batch` path for the engine method and the module function.
/// Windows the input at `batch_size`: each window's inputs are extracted
/// (numpy copies stay bounded to one window instead of the whole list), then
/// the GIL is released for decode/preprocess/inference on that window, so
/// other Python threads are never blocked for the whole list. The engine is
/// resolved lazily after the first window extracts, so invalid input and the
/// empty list never build (or download for) the default engine. Global
/// zero-based error indices are preserved across windows.
fn ocr_batch_shared<'py, 'e>(
    py: Python<'py>,
    images: &[Bound<'py, PyAny>],
    batch_size: usize,
    opts: preprocess::PreprocessOptions,
    cs: ColorSpace,
    auto_orient: bool,
    get_engine: impl FnOnce() -> PyResult<&'e Mutex<BackendEngine>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(images.len());
    let mut get_engine = Some(get_engine);
    let mut engine: Option<&'e Mutex<BackendEngine>> = None;
    for (window_no, window) in images.chunks(batch_size).enumerate() {
        let base = window_no * batch_size;
        let raws: Vec<RawInput> = window
            .iter()
            .enumerate()
            .map(|(i, obj)| extract_indexed(obj, "image", base + i, cs, auto_orient))
            .collect::<PyResult<_>>()?;
        let engine = match engine {
            Some(engine) => engine,
            None => {
                let resolved = get_engine.take().expect("engine resolved once")()?;
                engine = Some(resolved);
                resolved
            }
        };
        let results = run_released(py, || run_ocr_window(engine, raws, opts, base))?;
        out.extend(
            results
                .into_iter()
                .map(|r| build_dict(py, r))
                .collect::<PyResult<Vec<_>>>()?,
        );
    }
    Ok(out)
}

/// A reusable OCR engine holding the loaded inference sessions. Construct once
/// and reuse across images. Thread-safe: calls are serialized internally and
/// the GIL is released during inference.
#[pyclass]
pub(crate) struct OcrEngine {
    /// The one engine state type, shared with the Rust API and the default
    /// engine; backend/provenance for `config` live on it.
    engine: crate::api::Engine,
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
    ///         respecting process affinity.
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
        threads: Option<i64>,
        rec_batch: Option<i64>,
        det_max_side: Option<i64>,
        det_model_size: Option<&str>,
        rec_model_size: Option<&str>,
        model_dir: Option<&str>,
        cache_dir: Option<&str>,
        det_min_side: Option<i64>,
        rec_min_width: Option<i64>,
        det_thresh: Option<f32>,
        det_box_thresh: Option<f32>,
        det_unclip_ratio: Option<f64>,
        det_max_candidates: Option<i64>,
        text_score: Option<f32>,
        det_use_dilation: Option<bool>,
        backend: Option<&str>,
    ) -> PyResult<Self> {
        // Model construction and downloads run without holding the GIL.
        // Negative unsigned options are rejected here as ValueError before
        // pyo3 tries (and fails) to convert them to usize.
        let threads = opt_usize("threads", threads)?;
        let rec_batch = opt_usize("rec_batch", rec_batch)?;
        let rec_min_width = opt_usize("rec_min_width", rec_min_width)?;
        let det_max_candidates = opt_usize("det_max_candidates", det_max_candidates)?;
        let backend: &str = match backend {
            Some(name) => name,
            None => default_backend(),
        };
        let config = EngineConfig {
            backend: backend.to_string(),
            model_size: model_size.to_string(),
            det_model_size: det_model_size.map(str::to_string),
            rec_model_size: rec_model_size.map(str::to_string),
            model_dir: model_dir.map(std::path::PathBuf::from),
            cache_dir: cache_dir.map(std::path::PathBuf::from),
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
        };
        let engine = py.allow_threads(|| crate::api::Engine::from_config(config))?;
        Ok(Self { engine })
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
        batch_size: i64,
        resize: bool,
        denoise: bool,
        deskew: bool,
        binarize: bool,
        colorspace: &str,
        auto_orient: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        // batch_size is validated before colorspace (existing contract).
        let batch_size = parse_batch_size(batch_size)?;
        let cs = colorspace_arg(colorspace)?;
        ocr_batch_shared(
            py,
            &images,
            batch_size,
            pre_opts(resize, denoise, deskew, binarize),
            cs,
            auto_orient,
            || Ok(&self.engine.inner),
        )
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
        let cs = colorspace_arg(colorspace)?;
        let raws: Vec<RawInput> = crops
            .iter()
            .enumerate()
            .map(|(i, obj)| extract_indexed(obj, "crop", i, cs, auto_orient))
            .collect::<PyResult<_>>()?;
        let out = run_released(py, || run_rec(&self.engine.inner, raws))?;
        out.into_iter()
            .map(|read| {
                let d = PyDict::new(py);
                d.set_item("text", read.text)?;
                d.set_item("confidence", read.confidence)?;
                Ok(d)
            })
            .collect()
    }

    /// Find text boxes without reading; only detection runs per call, but the
    /// engine still resolves both detection and recognition weights at
    /// construction.
    #[pyo3(signature = (image, colorspace="rgb", auto_orient=true))]
    fn det<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        colorspace: &str,
        auto_orient: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let cs = colorspace_arg(colorspace)?;
        let raw = extract_one(image, cs, auto_orient)?;
        let boxes = run_released(py, || run_det(&self.engine.inner, raw))?;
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
        let (settings, det_settings, models) = run_released(py, || {
            lock_engine(&self.engine.inner)
                .map(|e| (e.settings(), e.det_settings(), e.model_names()))
        })?;
        let out = PyDict::new(py);
        for (key, value) in models {
            out.set_item(key, value)?;
        }
        out.set_item("backend", self.engine.backend)?;
        out.set_item("max_threads", MAX_THREADS)?;
        out.set_item("max_rec_batch", MAX_REC_BATCH)?;
        #[cfg(feature = "openvino-backend")]
        if self.engine.backend == "ov" {
            out.set_item("ov_runtime", ov_backend::runtime_version())?;
        }
        out.set_item("det_source", self.engine.det_source)?;
        out.set_item("rec_source", self.engine.rec_source)?;
        out.set_item("model_dir", self.engine.model_dir.clone())?;
        out.set_item("cache_dir", self.engine.cache_dir.clone())?;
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
        let cs = colorspace_arg(colorspace)?;
        let opts = pre_opts(resize, denoise, deskew, binarize);
        let raw = extract_one(image, cs, auto_orient)?;
        let out = run_released(py, || run_ocr(&self.engine.inner, raw, opts))?;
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
        let bytes = decode_base64(py, image_base64)?;
        let opts = pre_opts(resize, denoise, deskew, binarize);
        let raw = RawInput::Owned(bytes, auto_orient);
        let out = run_released(py, || run_ocr(&self.engine.inner, raw, opts))?;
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
        let cs = colorspace_arg(colorspace)?;
        let opts = pre_opts(resize, denoise, deskew, binarize);
        let raw = extract_one(image, cs, auto_orient)?;
        // The engine-local pool stays under the engine lock (acquired without
        // the GIL) so this call never blocks Python threads on a running OCR.
        let out = run_released(py, || {
            let workers = lock_engine(&self.engine.inner)?.workers();
            workers.install(|| prepare_raw(raw, opts, return_array))
        })?;
        prepared_to_py(py, out)
    }
}

/// OCR multiple images with the shared default engine. Each image may be
/// encoded bytes or a uint8 numpy array (see ``OcrEngine.ocr``).
#[pyfunction]
#[pyo3(name = "ocr_batch", signature = (images, *, batch_size=4, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", auto_orient=true))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_ocr_batch<'py>(
    py: Python<'py>,
    images: Vec<Bound<'py, PyAny>>,
    batch_size: i64,
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
    colorspace: &str,
    auto_orient: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    // Validate options even when there are no images, matching the engine
    // method's contract (an invalid colorspace must never be silently
    // accepted); batch_size is checked first. The shared helper resolves the
    // default engine lazily, so an empty/invalid call builds nothing.
    let batch_size = parse_batch_size(batch_size)?;
    let cs = colorspace_arg(colorspace)?;
    ocr_batch_shared(
        py,
        &images,
        batch_size,
        pre_opts(resize, denoise, deskew, binarize),
        cs,
        auto_orient,
        || {
            let engine = py.allow_threads(default_engine)?;
            Ok(&engine.inner)
        },
    )
}

/// OCR encoded image bytes or a uint8 numpy array using a shared default engine.
#[pyfunction]
#[pyo3(name = "ocr", signature = (image, resize=false, denoise=false, deskew=false, binarize=false, colorspace="rgb", auto_orient=true))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_ocr<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
    colorspace: &str,
    auto_orient: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cs = colorspace_arg(colorspace)?;
    let opts = pre_opts(resize, denoise, deskew, binarize);
    let raw = extract_one(image, cs, auto_orient)?;
    let engine = py.allow_threads(default_engine)?;
    let out = run_released(py, || run_ocr(&engine.inner, raw, opts))?;
    build_dict(py, out)
}

/// OCR a base64-encoded image using a shared default engine.
#[pyfunction]
#[pyo3(name = "ocr_base64", signature = (image_base64, resize=false, denoise=false, deskew=false, binarize=false, auto_orient=true))]
pub(crate) fn py_ocr_base64<'py>(
    py: Python<'py>,
    image_base64: &str,
    resize: bool,
    denoise: bool,
    deskew: bool,
    binarize: bool,
    auto_orient: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let bytes = decode_base64(py, image_base64)?;
    let opts = pre_opts(resize, denoise, deskew, binarize);
    let engine = py.allow_threads(default_engine)?;
    let raw = RawInput::Owned(bytes, auto_orient);
    let out = run_released(py, || run_ocr(&engine.inner, raw, opts))?;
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
pub(crate) fn py_prepare<'py>(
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
    let cs = colorspace_arg(colorspace)?;
    let opts = pre_opts(resize, denoise, deskew, binarize);
    let raw = extract_one(image, cs, auto_orient)?;
    // Preprocessing-only: run on the shared CPU-budget pool, never through
    // the default engine (which would resolve/download models for this call).
    let out = run_released(py, || {
        prepare_pool()?.install(|| prepare_raw(raw, opts, return_array))
    })?;
    prepared_to_py(py, out)
}
