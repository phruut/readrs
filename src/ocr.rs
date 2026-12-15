//! PP-OCRv6 detection + recognition pipeline: shared preprocessing,
//! post-processing and CTC decode, plus the ONNX Runtime engine
//! (`ort-backend`; the OpenVINO twin lives in `ov_backend.rs`).

use crate::cv;
#[cfg(feature = "ort-backend")]
use ort::session::builder::{GraphOptimizationLevel, PrepackedWeights};
#[cfg(feature = "ort-backend")]
use ort::session::Session;
#[cfg(feature = "ort-backend")]
use ort::value::TensorRef;
#[cfg(feature = "ort-backend")]
use std::sync::{Arc, Mutex, OnceLock};

/// The process-wide ONNX Runtime environment. `ort` 2.0.0-rc.15 requires an
/// explicit `Environment` for every session, and ORT allows only one per
/// process. Build it once and share it across engines and threads.
#[cfg(feature = "ort-backend")]
fn environment() -> ort::Result<&'static ort::environment::Environment> {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());

    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let _guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init().with_name("readrs").build()?;
    Ok(ENV.get_or_init(|| env))
}

// ---- detection params (from PP-OCRv6 *_det inference.yml) ----
pub const DET_THRESH: f32 = 0.2;
pub const DET_UNCLIP_RATIO: f64 = 1.4;
pub const DET_MAX_CANDIDATES: usize = 3000;
pub const TEXT_SCORE: f32 = 0.0;
pub(crate) const DET_MIN_SIZE: f64 = 3.0;
pub(crate) const LIMIT_SIDE_LEN: i64 = 736;
pub(crate) const MAX_SIDE_LIMIT: i64 = 4000;
/// Detector long-side cap. Lowering it saves compute but can miss small text;
/// recognition still uses full-resolution source crops.
pub const DEFAULT_DET_MAX_SIDE: i64 = 1600;
pub(crate) const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub(crate) const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub(crate) const REC_H: usize = 48;
pub(crate) const REC_MAX_W: usize = 3200;
// Singleton crops minimize measured CPU latency; the worker pool supplies
// parallelism. The public override is a real cap, not a multiplier.
#[cfg(feature = "ort-backend")]
pub const DEFAULT_REC_BATCH: usize = 1;
/// Recognition batch budget: a batch grows until `count * max_rec_width` exceeds
/// this, so narrow crops batch together while wide line-crops run nearly alone
/// (avoiding wasted padding compute). Tuned empirically: with one session per
/// physical core, small batches (~1-2 average-width crops) minimise latency.
#[cfg(feature = "ort-backend")]
pub const REC_BATCH_BUDGET: usize = 800;
/// Cap for the `REC_BUDGET` env value: each recognition batch tensor holds
/// `count * max_rec_width <= budget` crops' worth of `3 * 48` floats, so
/// this bounds per-worker tensor memory. Above it, warn and clamp.
#[cfg(feature = "ort-backend")]
pub(crate) const MAX_REC_BUDGET: usize = 8192;

/// Resolve one model input/output name from the session's reported names.
///
/// The documented PP-OCR export uses `x` and `fetch_name_0`; a custom export
/// with exactly one unambiguous name is accepted too. Anything else fails at
/// construction with the observed names and the expected contract, instead of
/// panicking on `outputs["fetch_name_0"]` at inference time.
#[cfg(feature = "ort-backend")]
pub(crate) fn select_io_name(names: &[&str], expected: &str, role: &str) -> Result<String, String> {
    if names.contains(&expected) {
        return Ok(expected.to_owned());
    }
    if names.len() == 1 && !names[0].is_empty() {
        return Ok(names[0].to_owned());
    }
    let observed = names
        .iter()
        .map(|n| format!("'{n}'"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "custom model {role}: expected the PP-OCR contract name '{expected}' \
         or exactly one unambiguous name, but the session reported [{observed}]; \
         rename the tensor to '{expected}' or export a single {role}"
    ))
}

/// Require the recognizer's batch dimension to match the crops in this run.
///
/// A custom export emitting a different batch would otherwise be silently
/// decoded as its first plane; ORT batches `n` crops, OpenVINO uses singletons
/// and passes `expected = 1`.
pub(crate) fn check_rec_batch(shape0: i64, expected: usize) -> Result<(), String> {
    if shape0 != expected as i64 {
        return Err(format!(
            "recognizer output batch is {shape0}, expected {expected}; \
             the PP-OCR recognition contract requires shape [{expected}, T, C]"
        ));
    }
    Ok(())
}

/// Require the recognizer output to be exactly `[n, T, C]` with positive
/// `T` and `C`. Extra trailing dimensions would otherwise be silently
/// decoded as their first `T * C` values; a zero `T`/`C` would decode an
/// empty string instead of failing the custom model clearly.
pub(crate) fn check_rec_rank(shape: &[i64]) -> Result<(), String> {
    if shape.len() != 3 {
        return Err(format!(
            "recognizer output has {} dims, expected exactly 3 ([n, T, C])",
            shape.len()
        ));
    }
    if shape[1] <= 0 || shape[2] <= 0 {
        return Err(format!(
            "recognizer output shape [{}, {}, {}], expected positive T and C in [n, T, C]",
            shape[0], shape[1], shape[2]
        ));
    }
    Ok(())
}

/// Require a non-empty detector probability map. A zero H or W makes the
/// scanline flood fill divide by zero (`at / w`) or silently accept an empty
/// map, so reject the shape before post-processing.
pub(crate) fn check_det_spatial(h: i64, w: i64) -> Result<(), String> {
    if h <= 0 {
        return Err(format!(
            "detector output height H is {h} in shape [1, 1, {h}, {w}]; expected H > 0"
        ));
    }
    if w <= 0 {
        return Err(format!(
            "detector output width W is {w} in shape [1, 1, {h}, {w}]; expected W > 0"
        ));
    }
    Ok(())
}

pub struct OcrResult {
    pub text: String,
    pub score: f32,
    /// axis-aligned box [left, top, right, bottom]
    pub box4: [i32; 4],
}

#[cfg(feature = "ort-backend")]
struct RecWorker {
    session: Session,
    input: Vec<f32>,
    /// Names read from the session at construction, not hardcoded PP-OCR names.
    in_name: String,
    out_name: String,
}

/// Deferred sparse wide-line pool: everything needed to build those sessions
/// on first qualifying use. The model bytes are an owned copy (the caller
/// only lends them to `from_memory`); the copy and the shared prepacked
/// container are dropped as soon as the pool exists.
#[cfg(feature = "ort-backend")]
struct WideRecSpec {
    rec_bytes: Vec<u8>,
    count: usize,
    mempat: bool,
    prepack: bool,
    shared: PrepackedWeights,
}

#[cfg(feature = "ort-backend")]
fn build_session(
    env: &ort::environment::Environment,
    bytes: &[u8],
    intra_threads: usize,
    spin: bool,
    approximate_gelu: bool,
    mempat: bool,
    prepacked: Option<&PrepackedWeights>,
) -> ort::Result<Session> {
    let mut b = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_memory_pattern(mempat)?
        .with_intra_op_spinning(spin)?
        .with_config_entry("session.force_spinning_stop", "1")?
        .with_intra_threads(intra_threads.max(1))?;
    if approximate_gelu {
        b = b.with_approximate_gelu()?;
    }
    if let Some(pw) = prepacked {
        b = b.with_prepacked_weights(pw)?;
    }
    b.commit_from_memory(bytes)
}

/// Session-builder settings shared by every recognizer worker, eager or
/// lazy. Borrowed for the duration of one build call.
#[cfg(feature = "ort-backend")]
struct RecBuild<'a> {
    env: &'static ort::environment::Environment,
    approximate_gelu: bool,
    mempat: bool,
    prepack: bool,
    rec_spin: bool,
    shared: &'a PrepackedWeights,
    workers: &'a rayon::ThreadPool,
}

/// Build `count` recognizer sessions sharing one prepacked-weights
/// container, in bounded parallel groups so graph optimization does not
/// hold every model's transient memory at once.
#[cfg(feature = "ort-backend")]
fn build_rec_workers(
    build: &RecBuild<'_>,
    rec_bytes: &[u8],
    count: usize,
    intra_threads: usize,
) -> ort::Result<Vec<RecWorker>> {
    use rayon::prelude::*;
    let mut result = Vec::with_capacity(count);
    for start in (0..count).step_by(4) {
        let group: ort::Result<Vec<_>> = build.workers.install(|| {
            (start..(start + 4).min(count))
                .into_par_iter()
                .map(|_| {
                    let session = build_session(
                        build.env,
                        rec_bytes,
                        intra_threads,
                        build.rec_spin,
                        build.approximate_gelu,
                        build.mempat,
                        build.prepack.then_some(build.shared),
                    )?;
                    let in_names: Vec<&str> = session.inputs().iter().map(|o| o.name()).collect();
                    let out_names: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
                    Ok(RecWorker {
                        in_name: select_io_name(&in_names, "x", "recognizer input")
                            .map_err(ort::Error::new)?,
                        out_name: select_io_name(&out_names, "fetch_name_0", "recognizer output")
                            .map_err(ort::Error::new)?,
                        session,
                        input: Vec::new(),
                    })
                })
                .collect()
        });
        result.extend(group?);
    }
    Ok(result)
}

#[cfg(feature = "ort-backend")]
// The model/label fields feed the Python `config` getter, which is feature-gated.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct Engine {
    det_model: String,
    rec_model: String,
    det: Session,
    /// Tensor names resolved from the session at construction (C18).
    det_in_name: String,
    det_out_name: String,
    /// Pool of recognition sessions, run concurrently across batches so the many
    /// small rec matmuls keep all cores busy (a single session under-utilizes them).
    rec: Vec<RecWorker>,
    /// Sparse wide-line sessions, built lazily on first qualifying use;
    /// empty while `wide_pending` is set (see `build_wide_rec`).
    wide_rec: Vec<RecWorker>,
    wide_pending: Option<WideRecSpec>,
    wide_threads: usize,
    approximate_gelu: bool,
    det_spin: bool,
    rec_spin: bool,
    pub workers: Arc<rayon::ThreadPool>,
    rec_min_width: usize,
    rec_budget: usize,
    det_min_side: i64,
    det_input: Vec<f32>,
    det_threads: usize,
    rec_threads: usize,
    threads: usize,
    chars: Vec<String>,
    rec_batch: usize,
    box_thresh: f32,
    det_thresh: f32,
    det_unclip_ratio: f64,
    det_max_candidates: usize,
    text_score: f32,
    det_use_dilation: bool,
    det_max_side: i64,
}

/// Interleaved RGB u8 image. The PP-OCR networks expect BGR channel *planes*
/// (cv2.imread order); the flip happens at NCHW tensor-fill time (plane `c`
/// reads interleaved channel `2 - c`), so no pixel-swap pass is ever needed.
#[derive(Debug)]
pub struct ImageRgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

#[cfg(feature = "ort-backend")]
impl Engine {
    /// Build an engine from in-memory ONNX model bytes (bundled weights, local
    /// `model_dir` files, cache hits, or one-time downloads — resolved by the
    /// caller, so no files are needed here at runtime).
    pub fn from_memory(
        det_bytes: &[u8],
        rec_bytes: &[u8],
        char_dict: Vec<String>,
        rec_batch: usize,
        resolved: &crate::engine::ResolvedEngineConfig,
    ) -> ort::Result<Self> {
        let threads = resolved.threads;
        let det_threads = resolved.det_threads;
        let rec_pool = resolved.rec_pool;
        let approximate_gelu = crate::engine::env_bool("OCR_APPROX_GELU").unwrap_or(false);
        let mempat = crate::engine::env_bool("OCR_MEMPAT").unwrap_or(false);
        let prepack = crate::engine::env_bool("OCR_PREPACK").unwrap_or(true);
        let rec_spin = crate::engine::env_bool("OCR_REC_SPIN").unwrap_or(true);
        let det_spin = crate::engine::env_bool("OCR_DET_SPIN").unwrap_or(true);
        let env = environment()?;
        // Spin only while Run is active. force_spinning_stop prevents idle
        // detector/recognizer threads stealing CPU from subsequent phases.
        let det = build_session(
            env,
            det_bytes,
            det_threads.max(1),
            det_spin,
            approximate_gelu,
            mempat,
            None,
        )?;
        let det_in_names: Vec<&str> = det.inputs().iter().map(|o| o.name()).collect();
        let det_out_names: Vec<&str> = det.outputs().iter().map(|o| o.name()).collect();
        let det_in_name =
            select_io_name(&det_in_names, "x", "detector input").map_err(ort::Error::new)?;
        let det_out_name = select_io_name(&det_out_names, "fetch_name_0", "detector output")
            .map_err(ort::Error::new)?;
        // Pool of rec sessions; split the threads across them so concurrent
        // batches together saturate the cores. All pool sessions share one
        // prepacked-weights container so the packed weight buffers exist once,
        // not `pool` times (less memory, better cache reuse).
        let pool = rec_pool.clamp(1, threads.max(1));
        let per = (threads / pool).max(1);
        let shared = PrepackedWeights::new();
        let workers = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(
                    crate::engine::env_usize("RAYON_NUM_THREADS")
                        .unwrap_or(threads)
                        .min(threads)
                        .max(1),
                )
                .build()
                .map_err(|e| ort::Error::new(e.to_string()))?,
        );
        let rec = build_rec_workers(
            &RecBuild {
                env,
                approximate_gelu,
                mempat,
                prepack,
                rec_spin,
                shared: &shared,
                workers: &workers,
            },
            rec_bytes,
            pool,
            per,
        )?;
        // Sparse wide jobs use a small intra-op pool; dense jobs use the normal
        // crop pool. These pools are never active at the same time. The wide
        // pool is built lazily on its first qualifying job: most engines only
        // ever OCR ordinary documents, and three extra recognizer sessions
        // cost tens of MB of RSS at init for nothing. The recognizer input/
        // output names are already validated by the normal pool above (same
        // bytes, same contract), so deferring changes no validation outcome.
        let wide_threads = threads.clamp(1, 4);
        let wide_count = if wide_threads > per {
            (threads / wide_threads).clamp(1, 4)
        } else {
            0
        };
        let wide_pending = (wide_count > 0).then(|| WideRecSpec {
            rec_bytes: rec_bytes.to_vec(),
            count: wide_count,
            mempat,
            prepack,
            shared,
        });
        // CHARS = ["blank"] + dict + [" "]
        let mut chars = Vec::with_capacity(char_dict.len() + 2);
        chars.push("blank".to_string());
        chars.extend(char_dict);
        chars.push(" ".to_string());
        Ok(Engine {
            det_model: resolved.det_size.clone(),
            rec_model: resolved.rec_size.clone(),
            det,
            det_in_name,
            det_out_name,
            rec,
            wide_rec: Vec::new(),
            wide_pending,
            wide_threads,
            workers,
            approximate_gelu,
            det_spin,
            rec_spin,
            rec_min_width: resolved.rec_min_width,
            rec_budget: crate::engine::env_usize_capped("REC_BUDGET", MAX_REC_BUDGET)
                .unwrap_or(REC_BATCH_BUDGET),
            det_min_side: resolved.det_min_side,
            det_input: Vec::new(),
            det_threads,
            rec_threads: per,
            threads,
            chars,
            rec_batch: rec_batch.max(1),
            box_thresh: resolved.det_params.box_thresh,
            det_thresh: resolved.det_params.det_thresh,
            det_unclip_ratio: resolved.det_params.det_unclip_ratio,
            det_max_candidates: resolved.det_params.det_max_candidates,
            text_score: resolved.text_score,
            det_use_dilation: resolved.det_params.det_use_dilation,
            det_max_side: resolved.det_max_side,
        })
    }

    #[cfg(feature = "python")]
    pub fn settings(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("threads", self.threads),
            ("approximate_gelu", usize::from(self.approximate_gelu)),
            ("det_spin", usize::from(self.det_spin)),
            ("rec_spin", usize::from(self.rec_spin)),
            ("det_threads", self.det_threads),
            ("rec_workers", self.rec.len()),
            ("rec_threads", self.rec_threads),
            ("wide_rec_threads", self.wide_threads),
            ("wide_rec_workers", self.wide_rec.len()),
            ("rayon_threads", self.workers.current_num_threads()),
            ("rec_batch", self.rec_batch),
            ("rec_budget", self.rec_budget),
            ("rec_min_width", self.rec_min_width),
            ("det_min_side", self.det_min_side as usize),
            ("det_max_side", self.det_max_side as usize),
            ("det_max_candidates", self.det_max_candidates),
            ("det_use_dilation", usize::from(self.det_use_dilation)),
        ]
    }

    #[cfg(feature = "python")]
    pub fn model_names(&self) -> Vec<(&'static str, String)> {
        vec![
            ("det_model_size", self.det_model.clone()),
            ("rec_model_size", self.rec_model.clone()),
        ]
    }

    #[cfg(feature = "python")]
    pub fn det_settings(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("det_thresh", self.det_thresh as f64),
            ("det_box_thresh", self.box_thresh as f64),
            ("det_unclip_ratio", self.det_unclip_ratio),
            ("text_score", self.text_score as f64),
        ]
    }

    /// Build the deferred wide-line pool on first qualifying use. On failure
    /// the spec is restored, so a later call retries instead of silently
    /// losing the pool; the error itself propagates to the caller.
    fn build_wide_rec(&mut self) -> ort::Result<()> {
        let Some(spec) = self.wide_pending.take() else {
            return Ok(());
        };
        let built = (|| -> ort::Result<Vec<RecWorker>> {
            build_rec_workers(
                &RecBuild {
                    env: environment()?,
                    approximate_gelu: self.approximate_gelu,
                    mempat: spec.mempat,
                    prepack: spec.prepack,
                    rec_spin: self.rec_spin,
                    shared: &spec.shared,
                    workers: &self.workers,
                },
                &spec.rec_bytes,
                spec.count,
                self.wide_threads,
            )
        })();
        match built {
            Ok(workers) => {
                self.wide_rec = workers;
                Ok(())
            }
            Err(e) => {
                self.wide_pending = Some(spec);
                Err(e)
            }
        }
    }

    pub fn run(&mut self, img: &ImageRgb) -> ort::Result<Vec<OcrResult>> {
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

    pub fn run_many(&mut self, images: Vec<ImageRgb>) -> ort::Result<Vec<Vec<OcrResult>>> {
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
    pub fn rec(&mut self, crops: &[ImageRgb]) -> ort::Result<Vec<(String, f32)>> {
        let workers = Arc::clone(&self.workers);
        workers.install(|| self.recognize_texts(crops))
    }

    /// Find text boxes without reading; axis-aligned `[l, t, r, b]`, source coords.
    pub fn det(&mut self, img: &ImageRgb) -> ort::Result<Vec<[i32; 4]>> {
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

    fn detect_crops(&mut self, img: &ImageRgb) -> ort::Result<(Vec<ImageRgb>, Vec<[cv::Pt; 4]>)> {
        let boxes = self.detect_boxes(img)?;
        Ok(crop_boxes(img, &boxes))
    }

    fn detect_boxes(&mut self, img: &ImageRgb) -> ort::Result<Vec<[cv::Pt; 4]>> {
        let dbg = crate::engine::debug_enabled();
        let t0 = std::time::Instant::now();
        // ---------- detection ----------
        let (rw, rh) = det_input_dims(img, self.det_max_side, self.det_min_side);
        self.det_input.resize(3 * rw * rh, 0.0);
        fill_det_input(img, rw, rh, &mut self.det_input);
        let tinf = std::time::Instant::now();
        let tensor = TensorRef::from_array_view(([1usize, 3, rh, rw], self.det_input.as_slice()))?;
        let params = DetParams {
            box_thresh: self.box_thresh,
            det_thresh: self.det_thresh,
            det_unclip_ratio: self.det_unclip_ratio,
            det_max_candidates: self.det_max_candidates,
            det_use_dilation: self.det_use_dilation,
        };
        // post-process directly on the borrowed output tensor (the prob map is
        // several MB; no need to copy it out)
        let boxes = {
            let outputs = self
                .det
                .run(ort::inputs![self.det_in_name.as_str() => tensor])?;
            let (shape, pred) = outputs
                .get(self.det_out_name.as_str())
                .ok_or_else(|| {
                    ort::Error::new(format!(
                        "detector output '{}' missing from ORT results",
                        self.det_out_name
                    ))
                })?
                .try_extract_tensor::<f32>()?;
            check_det_dims(shape.len()).map_err(ort::Error::new)?;
            check_det_planes(shape[0], shape[1]).map_err(ort::Error::new)?;
            check_det_spatial(shape[2], shape[3]).map_err(ort::Error::new)?;
            let (ph, pw) = (shape[2] as usize, shape[3] as usize);
            if dbg {
                eprintln!(
                    "[dbg]   det ORT infer: {:.3}s",
                    tinf.elapsed().as_secs_f64()
                );
                eprintln!(
                    "[dbg] det total ({}x{}): {:.3}s",
                    rw,
                    rh,
                    t0.elapsed().as_secs_f64()
                );
            }
            postprocess_det(img, pred, pw, ph, params).map_err(ort::Error::new)?
        };
        Ok(boxes)
    }

    fn recognize(
        &mut self,
        crops: &[ImageRgb],
        kept_boxes: &[[cv::Pt; 4]],
    ) -> ort::Result<Vec<Option<OcrResult>>> {
        let texts = self.recognize_texts(crops)?;
        Ok(filter_results(texts, kept_boxes, self.text_score))
    }

    fn recognize_texts(&mut self, crops: &[ImageRgb]) -> ort::Result<Vec<(String, f32)>> {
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
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by_key(|&i| rec_widths[i]);
        let batches = plan_rec_batches(&order, &rec_widths, self.rec_budget, self.rec_batch);
        let mut jobs: Vec<usize> = (0..batches.len()).collect();
        // Start expensive jobs first; workers dynamically claim the next job.
        jobs.sort_by_key(|&i| {
            std::cmp::Reverse(batches[i].len() * rec_widths[*batches[i].last().unwrap()])
        });
        let wide_threshold = if self.chars.len() <= 6906 { 2048 } else { 1024 };
        let wide_count = match &self.wide_pending {
            Some(spec) => spec.count,
            None => self.wide_rec.len(),
        };
        let use_wide = jobs.len() <= wide_count
            && batches
                .iter()
                .all(|batch| rec_widths[*batch.last().unwrap()] >= wide_threshold);
        if use_wide && self.wide_pending.is_some() {
            self.build_wide_rec()?;
        }
        let chars = &self.chars;
        let workers = if use_wide {
            &mut self.wide_rec
        } else {
            &mut self.rec
        };
        let texts = run_rec_jobs(crops.len(), workers, &batches, &jobs, |worker, bi| {
            rec_batch_run(worker, crops, &batches[bi], chars, min_width)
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

/// Run one recognition batch on a given session and CTC-decode it.
#[cfg(feature = "ort-backend")]
fn rec_batch_run(
    worker: &mut RecWorker,
    crops: &[ImageRgb],
    idxs: &[usize],
    chars: &[String],
    min_width: usize,
) -> ort::Result<Vec<(String, f32)>> {
    let dbg = crate::engine::debug_enabled();
    let tp = std::time::Instant::now();
    let img_w = idxs
        .iter()
        .map(|&i| rec_width(crops[i].w, crops[i].h, min_width))
        .max()
        .unwrap_or(min_width);
    let n = idxs.len();
    let plane = REC_H * img_w;
    worker.input.resize(n * 3 * plane, 0.0);
    let data = &mut worker.input;
    for (bi, &i) in idxs.iter().enumerate() {
        let c = &crops[i];
        // resized width: ceil ratio clamped to the batch tensor width (which
        // `rec_width` already caps at REC_MAX_W)
        let resized_w = ((REC_H as f64 * c.w as f64 / c.h as f64).ceil() as usize)
            .min(img_w)
            .max(1);
        let base = bi * 3 * plane;
        resize_to_tensor(
            c,
            resized_w,
            REC_H,
            img_w,
            &mut data[base..base + 3 * plane],
            |v, _| (v as f32 / 255.0 - 0.5) / 0.5,
            false,
        );
    }
    let prep_s = tp.elapsed().as_secs_f64();
    let ti = std::time::Instant::now();
    let tensor = TensorRef::from_array_view(([n, 3, REC_H, img_w], data.as_slice()))?;
    // decode straight from the borrowed output tensor (logits are several MB
    // per batch; no need to copy them out)
    let outputs = worker
        .session
        .run(ort::inputs![worker.in_name.as_str() => tensor])?;
    let (shape, preds) = outputs
        .get(worker.out_name.as_str())
        .ok_or_else(|| {
            ort::Error::new(format!(
                "recognizer output '{}' missing from ORT results",
                worker.out_name
            ))
        })?
        .try_extract_tensor::<f32>()?;
    check_rec_rank(shape).map_err(ort::Error::new)?;
    check_rec_batch(shape[0], n).map_err(ort::Error::new)?;
    let (t, cls) = (shape[1] as usize, shape[2] as usize);
    let needed = n
        .checked_mul(t)
        .and_then(|v| v.checked_mul(cls))
        .ok_or_else(|| ort::Error::new("recognizer output shape overflows"))?;
    if preds.len() < needed {
        return Err(ort::Error::new(format!(
            "recognizer output tensor has {} values, expected at least {needed}",
            preds.len()
        )));
    }
    let infer_s = ti.elapsed().as_secs_f64();
    let tc = std::time::Instant::now();
    let mut res = Vec::with_capacity(n);
    for b in 0..n {
        res.push(
            ctc_decode(chars, &preds[b * t * cls..(b + 1) * t * cls], t, cls)
                .map_err(ort::Error::new)?,
        );
    }
    if dbg {
        eprintln!(
            "[dbg]     rec batch n={n} w={img_w}: prep {prep_s:.3}s infer {infer_s:.3}s ctc {:.3}s",
            tc.elapsed().as_secs_f64()
        );
    }
    Ok(res)
}

pub(crate) fn ctc_decode(
    chars: &[String],
    logits: &[f32],
    t: usize,
    cls: usize,
) -> Result<(String, f32), String> {
    // a custom char_dict.json shorter than the model's class count would
    // otherwise panic on chars[best]; fail with a fixable message instead
    if cls > chars.len() {
        return Err(format!(
            "recognizer output has {cls} classes but the character dictionary has \
             {} entries; the model and char_dict.json do not match",
            chars.len()
        ));
    }
    if logits.len() < t.saturating_mul(cls) {
        return Err(format!(
            "recognizer output has {} values, expected at least {}",
            logits.len(),
            t.saturating_mul(cls)
        ));
    }
    let mut last = usize::MAX;
    let mut s = String::new();
    let mut sum = 0.0f64;
    let mut cnt = 0u32;
    for ti in 0..t {
        let row = &logits[ti * cls..(ti + 1) * cls];
        // two-pass argmax: a lane-wise max reduction (vectorizes; the naive
        // index-tracking loop does not), then locate the first max
        let mut lanes = [f32::NEG_INFINITY; 8];
        let (chunks, remainder) = row.as_chunks::<8>();
        for ch in chunks {
            for (l, &v) in lanes.iter_mut().zip(ch) {
                *l = l.max(v);
            }
        }
        let mut bestv = lanes.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        for &v in remainder {
            bestv = bestv.max(v);
        }
        let best = row.iter().position(|&v| v >= bestv).unwrap_or(0);
        // remove duplicates + blank
        if best != last && best != 0 {
            s.push_str(&chars[best]);
            sum += bestv as f64;
            cnt += 1;
        }
        last = best;
    }
    let score = if cnt > 0 {
        (sum / cnt as f64) as f32
    } else {
        0.0
    };
    Ok((s, score))
}

/// Split an aligned recognition stream (one entry per crop, `None` for reads
/// dropped by the `text_score` filter) into per-image result lists using the
/// pre-filter crop count of each image. Entries must be consumed in image
/// order, so a filtered read can never shift a later page's boxes onto an
/// earlier one.
pub(crate) fn split_page_results(
    recognized: Vec<Option<OcrResult>>,
    counts: &[usize],
) -> Vec<Vec<OcrResult>> {
    let mut items = recognized.into_iter();
    counts
        .iter()
        .map(|&n| items.by_ref().take(n).flatten().collect())
        .collect()
}

/// Group `order` (crop indices, pre-sorted by rec width ascending) into batches
/// so that `batch_len * max_rec_width_in_batch <= budget` (a padding-compute
/// budget), with a hard `max_count` per batch. Narrow crops batch many together;
/// wide line-crops end up nearly alone.
pub(crate) fn plan_rec_batches(
    order: &[usize],
    rec_widths: &[usize],
    budget: usize,
    max_count: usize,
) -> Vec<Vec<usize>> {
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut cur_max = 0usize;
    for &idx in order {
        let w = rec_widths[idx];
        let new_max = cur_max.max(w);
        if !cur.is_empty() && ((cur.len() + 1) * new_max > budget || cur.len() >= max_count) {
            batches.push(std::mem::take(&mut cur));
            cur_max = 0;
        }
        cur_max = cur_max.max(w);
        cur.push(idx);
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

// Preserve the runner's historical floor rounding; planning and allocation must agree.
pub(crate) fn rec_width(w: usize, h: usize, min_width: usize) -> usize {
    ((REC_H as f64 * w as f64 / h as f64) as usize).clamp(min_width, REC_MAX_W)
}

#[cfg(test)]
fn det_resize_dims(w: usize, h: usize, max_side: i64) -> (usize, usize) {
    det_resize_dims_with_min(w, h, max_side, LIMIT_SIDE_LEN)
}

pub(crate) fn det_resize_dims_with_min(
    w: usize,
    h: usize,
    max_side: i64,
    min_side: i64,
) -> (usize, usize) {
    let (h, w) = (h as i64, w as i64);
    // A zero minimum disables the minimum-side upscale.

    let ratio = if w.min(h) < min_side {
        min_side as f64 / (if h < w { h } else { w }) as f64
    } else {
        1.0
    };
    let mut rh = (h as f64 * ratio) as i64;
    let mut rw = (w as f64 * ratio) as i64;
    if rh.max(rw) > max_side {
        let r2 = max_side as f64 / rh.max(rw) as f64;
        rh = (rh as f64 * r2) as i64;
        rw = (rw as f64 * r2) as i64;
    }
    let cap = (max_side / 32).max(1) * 32;
    rh = (((rh as f64 / 32.0).round() as i64) * 32).clamp(32, cap);
    rw = (((rw as f64 / 32.0).round() as i64) * 32).clamp(32, cap);
    (rw as usize, rh as usize)
}

/// Fuse byte-exact bilinear resize, BGR planar conversion and normalization.
/// Padding is reset on every use so reused buffers never leak a previous crop.
pub(crate) fn resize_to_tensor(
    src: &ImageRgb,
    dw: usize,
    dh: usize,
    stride: usize,
    out: &mut [f32],
    normalize: impl Fn(u8, usize) -> f32 + Sync,
    parallel: bool,
) {
    use rayon::prelude::*;
    let sx = src.w as f32 / dw as f32;
    let sy = src.h as f32 / dh as f32;
    let xmap: Vec<_> = (0..dw)
        .map(|x| {
            let v = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let lo = (v.floor() as usize).min(src.w - 1);
            (lo, (lo + 1).min(src.w - 1), v - v.floor())
        })
        .collect();
    let row = |i: usize, dst: &mut [f32]| {
        let (c, y) = (i / dh, i % dh);
        let v = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let y0 = (v.floor() as usize).min(src.h - 1);
        let y1 = (y0 + 1).min(src.h - 1);
        let ay = v - v.floor();
        let (r0, r1) = (y0 * src.w * 3, y1 * src.w * 3);
        let ch = 2 - c;
        for (x, &(x0, x1, ax)) in xmap.iter().enumerate() {
            let top = src.data[r0 + x0 * 3 + ch] as f32 * (1.0 - ax)
                + src.data[r0 + x1 * 3 + ch] as f32 * ax;
            let bot = src.data[r1 + x0 * 3 + ch] as f32 * (1.0 - ax)
                + src.data[r1 + x1 * 3 + ch] as f32 * ax;
            let byte = (top * (1.0 - ay) + bot * ay + 0.5) as u8;
            dst[x] = normalize(byte, c);
        }
        dst[dw..].fill(0.0);
    };
    if parallel && dw * dh >= 256 * 1024 {
        out.par_chunks_mut(stride)
            .enumerate()
            .for_each(|(i, dst)| row(i, dst));
    } else {
        for (i, dst) in out.chunks_exact_mut(stride).enumerate() {
            row(i, dst);
        }
    }
}

/// cv2 INTER_LINEAR-style bilinear resize for interleaved RGB u8.
/// Parallel over output rows for large outputs, with precomputed per-column x
/// weights so the inner loop is cheap (f32 math). Small outputs (recognition
/// line-crops) run sequentially: they are resized *inside* the parallel rec
/// workers, where nested rayon splitting only adds scheduling overhead.
pub fn resize_bilinear_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    use rayon::prelude::*;
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    // precompute x sampling once (reused for every row)
    let xmap: Vec<(usize, usize, f32)> = (0..dw)
        .map(|x| {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).max(0.0);
            let x0 = sx.floor();
            let ax = sx - x0;
            let x0i = (x0 as i64).clamp(0, sw as i64 - 1) as usize;
            let x1i = (x0i + 1).min(sw - 1);
            (x0i, x1i, ax)
        })
        .collect();

    let row_op = |y: usize, row: &mut [u8]| {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).max(0.0);
        let y0 = sy.floor();
        let ay = sy - y0;
        let y0i = (y0 as i64).clamp(0, sh as i64 - 1) as usize;
        let y1i = (y0i + 1).min(sh - 1);
        let r0 = y0i * sw * 3;
        let r1 = y1i * sw * 3;
        for (x, &(x0i, x1i, ax)) in xmap.iter().enumerate() {
            let i00 = r0 + x0i * 3;
            let i01 = r0 + x1i * 3;
            let i10 = r1 + x0i * 3;
            let i11 = r1 + x1i * 3;
            let o = x * 3;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - ax) + src[i01 + c] as f32 * ax;
                let bot = src[i10 + c] as f32 * (1.0 - ax) + src[i11 + c] as f32 * ax;
                row[o + c] = (top * (1.0 - ay) + bot * ay + 0.5) as u8;
            }
        }
    };

    let mut out = vec![0u8; dw * dh * 3];
    if dw * dh >= 256 * 1024 {
        out.par_chunks_mut(dw * 3)
            .enumerate()
            .for_each(|(y, row)| row_op(y, row));
    } else {
        for (y, row) in out.chunks_exact_mut(dw * 3).enumerate() {
            row_op(y, row);
        }
    }
    out
}

/// Scanline flood fill with 8-connectivity. Horizontal run endpoints have the
/// same convex hull as all foreground pixels, without storing/sorting interiors.
fn component_extrema(fg: &mut [u8], w: usize, h: usize, limit: usize) -> Vec<Vec<cv::Pt>> {
    let mut components = Vec::new();
    let mut stack = Vec::new();
    for seed in 0..fg.len() {
        if fg[seed] == 0 {
            continue;
        }
        if components.len() >= limit {
            break;
        }
        stack.push(seed);
        let mut points = Vec::new();
        let mut count = 0;
        while let Some(at) = stack.pop() {
            if fg[at] == 0 {
                continue;
            }
            let (y, x) = (at / w, at % w);
            let row = y * w;
            let mut left = x;
            let mut right = x;
            while left > 0 && fg[row + left - 1] != 0 {
                left -= 1;
            }
            while right + 1 < w && fg[row + right + 1] != 0 {
                right += 1;
            }
            fg[row + left..=row + right].fill(0);
            count += right - left + 1;
            points.push((left as f64, y as f64));
            if right != left {
                points.push((right as f64, y as f64));
            }
            for ny in [y.checked_sub(1), (y + 1 < h).then_some(y + 1)]
                .into_iter()
                .flatten()
            {
                let mut nx = left.saturating_sub(1);
                let end = (right + 1).min(w - 1);
                while nx <= end {
                    if fg[ny * w + nx] != 0 {
                        stack.push(ny * w + nx);
                        // One seed per neighboring run, claimed when popped.
                        while nx <= end && fg[ny * w + nx] != 0 {
                            nx += 1;
                        }
                    } else {
                        nx += 1;
                    }
                }
            }
        }
        if count >= 4 {
            components.push(points);
        }
    }
    components
}

/// 2x2 OR-dilate matching rapid's `use_dilation` (`cv2.dilate` with a
/// 2x2 ones kernel): each output pixel covers its 2x2 input neighbourhood.
fn dilate_2x2(fg: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; fg.len()];
    for y in 0..h {
        for x in 0..w {
            let mut v = fg[y * w + x];
            if x > 0 {
                v |= fg[y * w + x - 1];
            }
            if y > 0 {
                v |= fg[(y - 1) * w + x];
            }
            if x > 0 && y > 0 {
                v |= fg[(y - 1) * w + x - 1];
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// DB post-process. Returns quad boxes in source-image coordinates.
pub(crate) fn db_postprocess(
    pred: &[f32],
    pw: usize,
    ph: usize,
    src_w: usize,
    src_h: usize,
    params: DetParams,
) -> Vec<[cv::Pt; 4]> {
    use rayon::prelude::*;
    let mut fg: Vec<u8> = pred
        .par_iter()
        .map(|&v| u8::from(v > params.det_thresh))
        .collect();
    if params.det_use_dilation {
        fg = dilate_2x2(&fg, pw, ph);
    }
    // The cap bounds the component scan before box scores exist; it is a work
    // limit, not a top-N selection. Components after the cap are never scored.
    let components = component_extrema(&mut fg, pw, ph, params.det_max_candidates);

    let width_scale = src_w as f64 / pw as f64;
    let height_scale = src_h as f64 / ph as f64;
    // process components in parallel: minAreaRect -> score -> unclip -> scale
    components
        .par_iter()
        .filter_map(|comp| {
            let (box1, side1) = cv::min_area_rect(comp);
            if side1 < DET_MIN_SIZE {
                return None;
            }
            let score = cv::box_score_fast(pred, pw, ph, &box1);
            if params.box_thresh > score {
                return None;
            }
            let area = cv::poly_area(&box1);
            let perim = cv::poly_perimeter(&box1);
            if perim < 1e-6 {
                return None;
            }
            let dist = area * params.det_unclip_ratio / perim;
            let box2 = cv::unclip_rect(&box1, dist);
            let (box3, side3) = cv::min_area_rect(&box2);
            if side3 < DET_MIN_SIZE + 2.0 {
                return None;
            }
            let mut scaled = [(0.0, 0.0); 4];
            for i in 0..4 {
                let x = (box3[i].0 * width_scale).round().clamp(0.0, src_w as f64);
                let y = (box3[i].1 * height_scale).round().clamp(0.0, src_h as f64);
                scaled[i] = (x, y);
            }
            Some(scaled)
        })
        .collect()
}

/// Replicates SortQuadBoxes: top-to-bottom, left-to-right. `total_cmp` is a
/// total order, so a stray NaN coordinate can never panic the sort.
pub(crate) fn sort_boxes(mut boxes: Vec<[cv::Pt; 4]>) -> Vec<[cv::Pt; 4]> {
    boxes.sort_by(|a, b| a[0].1.total_cmp(&b[0].1).then(a[0].0.total_cmp(&b[0].0)));
    let n = boxes.len();
    for i in 0..n.saturating_sub(1) {
        let mut j = i as i64;
        while j >= 0 {
            let ju = j as usize;
            if (boxes[ju + 1][0].1 - boxes[ju][0].1).abs() < 10.0
                && boxes[ju + 1][0].0 < boxes[ju][0].0
            {
                boxes.swap(ju, ju + 1);
                j -= 1;
            } else {
                break;
            }
        }
    }
    boxes
}

/// Axis-aligned bounding box of a quad, in source-image coordinates.
pub(crate) fn quad_to_box4(q: &[cv::Pt; 4]) -> [i32; 4] {
    let left = q.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let right = q.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let top = q.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let bottom = q.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    [left as i32, top as i32, right as i32, bottom as i32]
}

/// Ordered corners and output size of the rotated crop; `None` when the crop
/// would be empty. Pixel extraction stays in `crop_quad`.
pub(crate) fn crop_geometry(quad: &[cv::Pt; 4]) -> Option<([cv::Pt; 4], usize, usize)> {
    // get_minarea_rect_crop: minAreaRect of the (already rectangular) quad, then order points.
    let (rect, _side) = cv::min_area_rect(quad);
    // order points like get_minarea_rect_crop: sort by x, pick a/b/c/d
    let mut pts = rect;
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (index_a, index_d) = if pts[1].1 > pts[0].1 { (0, 1) } else { (1, 0) };
    let (index_b, index_c) = if pts[3].1 > pts[2].1 { (2, 3) } else { (3, 2) };
    let ordered = [pts[index_a], pts[index_b], pts[index_c], pts[index_d]];
    // crop width/height (get_rotate_crop_image)
    let dist = |p: cv::Pt, q: cv::Pt| ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt();
    let cw = dist(ordered[0], ordered[1]).max(dist(ordered[2], ordered[3])) as usize;
    let ch = dist(ordered[0], ordered[3]).max(dist(ordered[1], ordered[2])) as usize;
    if cw == 0 || ch == 0 {
        return None;
    }
    Some((ordered, cw, ch))
}

/// get_minarea_rect_crop + get_rotate_crop_image.
pub(crate) fn crop_quad(img: &ImageRgb, quad: &[cv::Pt; 4]) -> Option<ImageRgb> {
    let (ordered, cw, ch) = crop_geometry(quad)?;
    // Fast path: an axis-aligned rectangle on integer coordinates (the common
    // case for clean scans — detected boxes are rounded to integers). The
    // perspective transform then degenerates to an integer translation and the
    // bilinear warp to an exact pixel copy, so copy rows directly.
    let axis_aligned = ordered[0].1 == ordered[1].1
        && ordered[1].0 == ordered[2].0
        && ordered[2].1 == ordered[3].1
        && ordered[3].0 == ordered[0].0
        && ordered
            .iter()
            .all(|p| p.0.fract() == 0.0 && p.1.fract() == 0.0)
        && (ordered[1].0 - ordered[0].0) as usize == cw
        && (ordered[3].1 - ordered[0].1) as usize == ch
        && ordered[0].0 >= 0.0
        && ordered[0].1 >= 0.0
        && (ordered[0].0 as usize + cw) <= img.w
        && (ordered[0].1 as usize + ch) <= img.h;
    let crop = if axis_aligned {
        let (x0, y0) = (ordered[0].0 as usize, ordered[0].1 as usize);
        let mut out = vec![0u8; cw * ch * 3];
        for (r, row) in out.chunks_exact_mut(cw * 3).enumerate() {
            let s = ((y0 + r) * img.w + x0) * 3;
            row.copy_from_slice(&img.data[s..s + cw * 3]);
        }
        out
    } else {
        cv::warp_crop(&img.data, img.w, img.h, &ordered, cw, ch)
    };
    let (data, w, h) = if ch as f64 / cw as f64 >= 1.5 {
        cv::rot90_ccw(&crop, cw, ch)
    } else {
        (crop, cw, ch)
    };
    Some(ImageRgb { w, h, data })
}

// ---- shared pipeline shell (ORT and OpenVINO) ----
// Detection post-process, crop extraction, the recognition filter and the page
// split are backend-independent. Each backend supplies only its tensor calls
// and session construction; everything after inference lives here once.

/// Detection knobs for one `detect_boxes` pass.
#[derive(Clone, Copy)]
pub(crate) struct DetParams {
    pub box_thresh: f32,
    pub det_thresh: f32,
    pub det_unclip_ratio: f64,
    pub det_max_candidates: usize,
    pub det_use_dilation: bool,
}

/// Detector input dims for `img` under the side limits; callers size their
/// buffer (a `Vec` for ORT, a tensor for OpenVINO) from these first.
pub(crate) fn det_input_dims(
    img: &ImageRgb,
    det_max_side: i64,
    det_min_side: i64,
) -> (usize, usize) {
    det_resize_dims_with_min(img.w, img.h, det_max_side, det_min_side)
}

/// Resize and normalize `img` into an existing detector input slice of
/// exactly `3 * rw * rh` floats (stride `rw`, no padding columns).
pub(crate) fn fill_det_input(img: &ImageRgb, rw: usize, rh: usize, out: &mut [f32]) {
    debug_assert_eq!(out.len(), 3 * rw * rh);
    let dbg = crate::engine::debug_enabled();
    let t = std::time::Instant::now();
    let alpha = [
        1.0 / (255.0 * DET_STD[0]),
        1.0 / (255.0 * DET_STD[1]),
        1.0 / (255.0 * DET_STD[2]),
    ];
    let beta = [
        -DET_MEAN[0] / DET_STD[0],
        -DET_MEAN[1] / DET_STD[1],
        -DET_MEAN[2] / DET_STD[2],
    ];
    resize_to_tensor(
        img,
        rw,
        rh,
        rw,
        out,
        |v, c| v as f32 * alpha[c] + beta[c],
        true,
    );
    if dbg {
        eprintln!(
            "[dbg]   det resize+normalize: {:.3}s",
            t.elapsed().as_secs_f64()
        );
    }
}

pub(crate) fn check_det_dims(dims: usize) -> Result<(), String> {
    if dims != 4 {
        return Err(format!(
            "detector output has {dims} dims, expected 4 ([1, 1, H, W])"
        ));
    }
    Ok(())
}

/// Require the PP-OCR single-page, single-channel planes the DB post-process
/// assumes; extra planes would be flattened into image rows and shift boxes.
pub(crate) fn check_det_planes(batch: i64, channels: i64) -> Result<(), String> {
    if batch != 1 || channels != 1 {
        return Err(format!(
            "detector output shape [{batch}, {channels}, H, W], expected [1, 1, H, W]"
        ));
    }
    Ok(())
}

/// Validate the detector output, run DB post-process and sort the boxes.
pub(crate) fn postprocess_det(
    img: &ImageRgb,
    pred: &[f32],
    pw: usize,
    ph: usize,
    params: DetParams,
) -> Result<Vec<[cv::Pt; 4]>, String> {
    let t = std::time::Instant::now();
    check_det_spatial(ph as i64, pw as i64)?;
    if pred.len() < ph.saturating_mul(pw) {
        return Err(format!(
            "detector output tensor has {} values, expected at least {}",
            pred.len(),
            ph.saturating_mul(pw)
        ));
    }
    let boxes = db_postprocess(pred, pw, ph, img.w, img.h, params);
    let boxes = sort_boxes(boxes);
    if crate::engine::debug_enabled() {
        eprintln!(
            "[dbg] db_postprocess ({} boxes): {:.3}s",
            boxes.len(),
            t.elapsed().as_secs_f64()
        );
    }
    Ok(boxes)
}

/// Crop every box in parallel and drop empty crops, keeping boxes aligned.
pub(crate) fn crop_boxes(
    img: &ImageRgb,
    boxes: &[[cv::Pt; 4]],
) -> (Vec<ImageRgb>, Vec<[cv::Pt; 4]>) {
    use rayon::prelude::*;
    let dbg = crate::engine::debug_enabled();
    let t = std::time::Instant::now();
    let cropped: Vec<Option<(ImageRgb, [cv::Pt; 4])>> = boxes
        .par_iter()
        .map(|b| {
            crop_quad(img, b)
                .filter(|c| c.w > 0 && c.h > 0)
                .map(|c| (c, *b))
        })
        .collect();
    let mut crops = Vec::with_capacity(boxes.len());
    let mut kept = Vec::with_capacity(boxes.len());
    for item in cropped.into_iter().flatten() {
        crops.push(item.0);
        kept.push(item.1);
    }
    if dbg {
        eprintln!(
            "[dbg] crops ({}): {:.3}s",
            crops.len(),
            t.elapsed().as_secs_f64()
        );
    }
    (crops, kept)
}

/// Drop low-confidence reads when `text_score > 0`, else keep all. `None`
/// keeps every entry aligned with its crop so pages can be split later.
pub(crate) fn filter_results(
    texts: Vec<(String, f32)>,
    kept_boxes: &[[cv::Pt; 4]],
    text_score: f32,
) -> Vec<Option<OcrResult>> {
    texts
        .into_iter()
        .zip(kept_boxes)
        .map(|((t, sc), q)| {
            if sc < text_score {
                return None;
            }
            if text_score > 0.0 && t.trim().is_empty() {
                return None;
            }
            Some(OcrResult {
                text: t,
                score: sc,
                box4: quad_to_box4(q),
            })
        })
        .collect()
}

/// Concatenate per-page crops and boxes, keeping each page's crop count so the
/// shared recognition run can be split back into page order.
pub(crate) fn stack_pages(
    pages: Vec<(Vec<ImageRgb>, Vec<[cv::Pt; 4]>)>,
) -> (Vec<ImageRgb>, Vec<[cv::Pt; 4]>, Vec<usize>) {
    let total: usize = pages.iter().map(|(crops, _)| crops.len()).sum();
    let mut counts = Vec::with_capacity(pages.len());
    let mut crops = Vec::with_capacity(total);
    let mut boxes = Vec::with_capacity(total);
    for (cs, bs) in pages {
        counts.push(cs.len());
        crops.extend(cs);
        boxes.extend(bs);
    }
    (crops, boxes, counts)
}

/// Run recognition batches on a worker pool and reassemble results by crop
/// index. Workers claim the next job, so wide jobs are started first and no
/// worker sits idle behind a slow batch. Backends supply only `run`.
pub(crate) fn run_rec_jobs<W, E, F>(
    crops_len: usize,
    workers: &mut [W],
    batches: &[Vec<usize>],
    jobs: &[usize],
    run: F,
) -> Result<Vec<(String, f32)>, E>
where
    W: Send,
    E: Send,
    F: Fn(&mut W, usize) -> Result<Vec<(String, f32)>, E> + Sync,
{
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let partial: Result<Vec<_>, E> = workers
        .par_iter_mut()
        .take(jobs.len())
        .map(|worker| {
            let mut local = Vec::new();
            loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                if job >= jobs.len() {
                    break;
                }
                let bi = jobs[job];
                local.push((bi, run(worker, bi)?));
            }
            Ok(local)
        })
        .collect();
    let mut texts = vec![(String::new(), 0.0); crops_len];
    for shard in partial? {
        for (bi, decoded) in shard {
            for (&idx, result) in batches[bi].iter().zip(decoded) {
                texts[idx] = result;
            }
        }
    }
    Ok(texts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dilation_merges_gapped_components() {
        // two 2x2 blocks with a one-pixel gap stay separate, merge with dilate
        let (w, h) = (5, 2);
        let fg = vec![1, 1, 0, 1, 1, 1, 1, 0, 1, 1];
        assert_eq!(
            component_extrema(&mut fg.clone(), w, h, usize::MAX).len(),
            2
        );
        let d = dilate_2x2(&fg, w, h);
        assert_eq!(component_extrema(&mut d.clone(), w, h, usize::MAX).len(), 1);
        // single pixel expands down-right into a 2x2 block
        let d3 = dilate_2x2(&[1, 0, 0, 0, 0, 0, 0, 0, 0], 3, 3);
        assert_eq!(d3, vec![1, 1, 0, 1, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn scanline_components_preserve_pixel_hulls() {
        // Exhaust every 3x3 map, including diagonal-only 8-connected regions,
        // then larger deterministic maps with holes, bridges and edge runs.
        for sample in 0..560u64 {
            let (w, h) = if sample < 512 { (3, 3) } else { (31, 19) };
            let mut state = sample + 1;
            let pixels: Vec<u8> = (0..w * h)
                .map(|i| {
                    if sample < 512 {
                        ((sample >> i) & 1) as u8
                    } else {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        ((state >> 32) % 3 != 0) as u8
                    }
                })
                .collect();
            let mut visited = vec![false; pixels.len()];
            let mut expected = Vec::new();
            for seed in 0..pixels.len() {
                if visited[seed] || pixels[seed] == 0 {
                    continue;
                }
                let mut pending = vec![seed];
                visited[seed] = true;
                let mut points = Vec::new();
                while let Some(at) = pending.pop() {
                    let (x, y) = (at % w, at / w);
                    points.push((x as f64, y as f64));
                    for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                        for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            let ni = ny * w + nx;
                            if !visited[ni] && pixels[ni] != 0 {
                                visited[ni] = true;
                                pending.push(ni);
                            }
                        }
                    }
                }
                if points.len() >= 4 {
                    expected.push(cv::convex_hull(&points));
                }
            }
            let actual: Vec<_> = component_extrema(&mut pixels.clone(), w, h, usize::MAX)
                .iter()
                .map(|p| cv::convex_hull(p))
                .collect();
            assert_eq!(actual, expected, "map {sample}");
            let limited = component_extrema(&mut pixels.clone(), w, h, 1);
            assert_eq!(limited.len(), expected.len().min(1));
        }
    }

    #[test]
    fn recognition_budget_accounts_for_padding_and_honors_cap() {
        let widths: Vec<_> = [(10, 48), (20, 48), (500, 48)]
            .into_iter()
            .map(|(w, h)| rec_width(w, h, 320))
            .collect();
        assert_eq!(widths, [320, 320, 500]);
        assert_eq!(
            plan_rec_batches(&[0, 1, 2], &widths, 800, 4),
            vec![vec![0, 1], vec![2]]
        );
        assert_eq!(
            plan_rec_batches(&[0, 1, 2], &widths, 800, 1),
            vec![vec![0], vec![1], vec![2]]
        );
        assert_eq!(rec_width(100000, 1, 64), REC_MAX_W);
        assert_eq!(rec_width(1, 10000, 64), 64);
    }

    #[test]
    fn detection_minimum_side_can_be_disabled() {
        assert_eq!(det_resize_dims_with_min(804, 505, 1600, 736), (1184, 736));
        assert_eq!(det_resize_dims_with_min(804, 505, 1600, 0), (800, 512));
        for cap in [32, 33, 63, 1000, 1599] {
            let (w, h) = det_resize_dims_with_min(2480, 3508, cap, 736);
            assert!(w.max(h) <= cap as usize);
            assert!(w % 32 == 0 && h % 32 == 0);
        }
    }

    #[test]
    fn fused_tensor_matches_resize_and_clears_old_padding() {
        let img = ImageRgb {
            w: 29,
            h: 13,
            data: (0..29 * 13 * 3)
                .map(|i| ((i * 37 + 7) % 256) as u8)
                .collect(),
        };
        for (dw, dh) in [(29, 13), (7, 9), (63, 48), (1, 1), (800, 736)] {
            let rgb = resize_bilinear_rgb(&img.data, img.w, img.h, dw, dh);
            let stride = dw + 11;
            let mut actual = vec![123.0; 3 * stride * dh];
            let normalize = |v: u8, _: usize| (v as f32 / 255.0 - 0.5) / 0.5;
            resize_to_tensor(&img, dw, dh, stride, &mut actual, normalize, true);
            for c in 0..3 {
                for y in 0..dh {
                    for x in 0..stride {
                        let expected = if x < dw {
                            normalize(rgb[(y * dw + x) * 3 + 2 - c], c)
                        } else {
                            0.0
                        };
                        assert_eq!(actual[(c * dh + y) * stride + x], expected);
                    }
                }
            }
        }
    }

    #[test]
    fn resize_identity() {
        let src: Vec<u8> = (0..(4 * 3 * 3)).map(|i| (i % 256) as u8).collect();
        let out = resize_bilinear_rgb(&src, 4, 3, 4, 3);
        assert_eq!(out, src);
    }

    #[test]
    fn resize_solid_color_preserved() {
        // a solid color image resized stays the same color everywhere
        let (w, h) = (7, 5);
        let mut src = vec![0u8; w * h * 3];
        for px in src.chunks_mut(3) {
            px[0] = 30;
            px[1] = 100;
            px[2] = 200;
        }
        let out = resize_bilinear_rgb(&src, w, h, 13, 9);
        for px in out.chunks(3) {
            assert_eq!((px[0], px[1], px[2]), (30, 100, 200));
        }
    }

    #[test]
    fn resize_downscale_dims() {
        let src = vec![128u8; 100 * 80 * 3];
        let out = resize_bilinear_rgb(&src, 100, 80, 50, 40);
        assert_eq!(out.len(), 50 * 40 * 3);
    }

    #[test]
    fn batcher_narrow_crops_group_wide_run_alone() {
        // widths sorted ascending: three narrow (100) then two wide (2000)
        let widths = vec![100usize, 100, 100, 2000, 2000];
        let order: Vec<usize> = (0..widths.len()).collect();
        let b = plan_rec_batches(&order, &widths, 2400, 64);
        // narrow: 2400/100 = up to 24 -> all 3 in one batch; wide: 2400/2000 -> 1 each
        assert_eq!(b[0], vec![0, 1, 2]);
        assert_eq!(b[1], vec![3]);
        assert_eq!(b[2], vec![4]);
    }

    #[test]
    fn batcher_covers_all_indices_once() {
        let widths: Vec<usize> = (0..37).map(|i| 50 + (i * 91) % 1500).collect();
        let mut order: Vec<usize> = (0..widths.len()).collect();
        order.sort_by_key(|&i| widths[i]);
        let b = plan_rec_batches(&order, &widths, 2400, 8);
        let mut seen: Vec<usize> = b.iter().flatten().copied().collect();
        seen.sort();
        assert_eq!(seen, (0..37).collect::<Vec<_>>());
        assert!(b.iter().all(|batch| batch.len() <= 8));
    }

    #[test]
    fn filtered_reads_keep_page_alignment() {
        let kept = |text: &str| {
            Some(OcrResult {
                text: text.to_string(),
                score: 1.0,
                box4: [0, 0, 1, 1],
            })
        };
        // page 1: two of three crops filtered; page 2: first crop filtered
        let pages = split_page_results(
            vec![kept("a0"), None, None, None, kept("b1"), kept("b2")],
            &[3, 3],
        );
        assert_eq!(
            pages[0].iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            ["a0"]
        );
        assert_eq!(
            pages[1].iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            ["b1", "b2"]
        );
        // a page whose reads are all filtered must not consume the next page's entries
        let pages = split_page_results(vec![None, None, kept("b0")], &[2, 1]);
        assert!(pages[0].is_empty());
        assert_eq!(pages[1].len(), 1);
    }

    #[test]
    fn stack_pages_preserves_counts_and_order_when_pages_are_consumed() {
        // run_many consumes each page image after cropping; the stacked
        // crops, boxes, and per-page counts must still split back in order.
        let crop = |fill: u8| ImageRgb {
            w: 1,
            h: 1,
            data: vec![fill; 3],
        };
        let pages = vec![
            (
                vec![crop(1), crop(2)],
                vec![
                    [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                    [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0)],
                ],
            ),
            (vec![], vec![]),
            (
                vec![crop(3)],
                vec![[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]],
            ),
        ];
        let (crops, boxes, counts) = stack_pages(pages);
        assert_eq!(counts, [2, 0, 1]);
        assert_eq!(boxes.len(), 3);
        assert_eq!(
            crops.iter().map(|c| c.data[0]).collect::<Vec<_>>(),
            [1, 2, 3]
        );
        let kept = |text: &str| {
            Some(OcrResult {
                text: text.to_string(),
                score: 1.0,
                box4: [0, 0, 1, 1],
            })
        };
        let split = split_page_results(vec![kept("a"), kept("b"), kept("c")], &counts);
        assert_eq!(split[0].len(), 2);
        assert!(split[1].is_empty());
        assert_eq!(split[2][0].text, "c");
    }

    #[test]
    fn det_resize_caps_long_side() {
        // large image: long side capped near max_side, rounded to a multiple of 32
        let (w, h) = det_resize_dims(2480, 3508, 1600);
        assert!(w.max(h) <= 1600 && w.max(h) >= 1568, "{w}x{h}");
        assert!(w % 32 == 0 && h % 32 == 0);
        // an image already within [736, max]: only /32 rounding, no large rescale
        let (w2, h2) = det_resize_dims(900, 800, 1600);
        assert!((w2 as i64 - 900).abs() <= 32 && (h2 as i64 - 800).abs() <= 32);
        assert!(w2 % 32 == 0 && h2 % 32 == 0);
    }

    #[test]
    fn det_shape_must_be_single_page_single_channel() {
        assert!(check_det_dims(4).is_ok());
        assert!(check_det_dims(5).is_err());
        assert!(check_det_planes(1, 1).is_ok());
        assert!(check_det_planes(2, 1).is_err());
        assert!(check_det_planes(1, 3).is_err());
    }

    #[test]
    fn rec_batch_dimension_must_match_crop_count() {
        assert!(check_rec_batch(1, 1).is_ok());
        assert!(check_rec_batch(4, 4).is_ok()); // ORT [n, T, C] path
        let err = check_rec_batch(2, 1).unwrap_err();
        assert!(err.contains("batch is 2"), "{err}");
        assert!(err.contains("PP-OCR"), "{err}");
        assert!(err.contains("[1, T, C]"), "{err}");
        let err = check_rec_batch(1, 3).unwrap_err();
        assert!(err.contains("expected 3"), "{err}");
    }

    #[test]
    fn det_zero_spatial_dimension_is_rejected() {
        // [1, 1, 10, 10] is valid; [1, 1, 10, 0] and [1, 1, 0, 10] are not.
        assert!(check_det_spatial(10, 10).is_ok());
        let err = check_det_spatial(10, 0).unwrap_err();
        assert!(err.contains("width W is 0"), "{err}");
        assert!(err.contains("shape [1, 1, 10, 0]"), "{err}");
        let err = check_det_spatial(0, 10).unwrap_err();
        assert!(err.contains("height H is 0"), "{err}");
        assert!(err.contains("shape [1, 1, 0, 10]"), "{err}");

        let img = ImageRgb {
            w: 8,
            h: 8,
            data: vec![0; 8 * 8 * 3],
        };
        let params = DetParams {
            box_thresh: 0.4,
            det_thresh: 0.2,
            det_unclip_ratio: 1.4,
            det_max_candidates: 3000,
            det_use_dilation: false,
        };
        // A zero width with non-empty backing data used to divide by zero in
        // component_extrema (`at / w`); a zero height returned an empty map.
        let err = postprocess_det(&img, &[1.0f32; 10], 0, 10, params).unwrap_err();
        assert!(err.contains("width W is 0"), "{err}");
        let err = postprocess_det(&img, &[], 10, 0, params).unwrap_err();
        assert!(err.contains("height H is 0"), "{err}");
        assert!(postprocess_det(&img, &[0.0f32; 100], 10, 10, params).is_ok());
    }

    #[cfg(feature = "ort-backend")]
    #[test]
    fn io_name_prefers_contract_or_single_unambiguous_name() {
        assert_eq!(select_io_name(&["x"], "x", "detector input").unwrap(), "x");
        assert_eq!(
            select_io_name(&["renamed_x"], "x", "detector input").unwrap(),
            "renamed_x"
        );
        assert_eq!(
            select_io_name(
                &["unused", "fetch_name_0"],
                "fetch_name_0",
                "recognizer output"
            )
            .unwrap(),
            "fetch_name_0"
        );
        let err =
            select_io_name(&["out_a", "out_b"], "fetch_name_0", "recognizer output").unwrap_err();
        assert!(err.contains("fetch_name_0"), "{err}");
        assert!(err.contains("out_a") && err.contains("out_b"), "{err}");
        let err = select_io_name(&[], "x", "detector input").unwrap_err();
        assert!(err.contains("expected the PP-OCR contract"), "{err}");
        assert!(select_io_name(&[""], "x", "detector input").is_err());
    }

    #[test]
    fn axis_aligned_crop_matches_warp() {
        // deterministic pseudo-random image
        let (w, h) = (64, 40);
        let data: Vec<u8> = (0..w * h * 3).map(|i| ((i * 31 + 7) % 256) as u8).collect();
        let img = ImageRgb { w, h, data };
        // axis-aligned integer quad (any corner order; crop_quad re-orders)
        let quad = [(5.0, 8.0), (37.0, 8.0), (37.0, 20.0), (5.0, 20.0)];
        let fast = crop_quad(&img, &quad).unwrap();
        // reference: force the generic warp on the same ordered quad
        let warped = cv::warp_crop(&img.data, w, h, &quad, 32, 12);
        assert_eq!(fast.w, 32);
        assert_eq!(fast.h, 12);
        assert_eq!(
            fast.data, warped,
            "fast path must equal the perspective warp"
        );
    }

    #[test]
    fn ctc_argmax_first_max_wins_ties() {
        // two equal maxima per row: index of the FIRST must win (matches the
        // strict `>` scan it replaced)
        let chars = vec![
            "blank".to_string(),
            "A".to_string(),
            "B".to_string(),
            "C".to_string(),
        ];
        let rows = [
            [0.1f32, 0.8, 0.8, 0.1], // tie A/B -> A
            [0.1, 0.1, 0.9, 0.9],    // tie B/C -> B
        ];
        let logits: Vec<f32> = rows.iter().flatten().copied().collect();
        let (text, _) = ctc_decode(&chars, &logits, 2, 4).unwrap();
        assert_eq!(text, "AB");
    }

    #[test]
    fn ctc_decode_removes_repeats_and_blank() {
        // chars: index0=blank, 1='A', 2='B'
        let chars = vec!["blank".to_string(), "A".to_string(), "B".to_string()];
        let cls = 3;
        // timesteps: A A blank B  -> "AB"
        let rows = [
            [0.1f32, 0.8, 0.1], // A
            [0.1, 0.8, 0.1],    // A (dup)
            [0.9, 0.05, 0.05],  // blank
            [0.1, 0.1, 0.8],    // B
        ];
        let logits: Vec<f32> = rows.iter().flatten().copied().collect();
        let (text, score) = ctc_decode(&chars, &logits, 4, cls).unwrap();
        assert_eq!(text, "AB");
        assert!(score > 0.7);
    }

    #[test]
    fn ctc_decode_rejects_short_dictionary() {
        // a custom dict with fewer entries than the model's classes must error
        // on the offending class instead of panicking
        let chars = vec!["blank".to_string(), "A".to_string()];
        let logits = [0.1f32, 0.1, 0.9];
        let err = ctc_decode(&chars, &logits, 1, 3).unwrap_err();
        assert!(err.contains("dictionary"), "{err}");
    }

    #[test]
    fn ctc_decode_rejects_short_logits() {
        let chars = vec!["blank".to_string(), "A".to_string()];
        let err = ctc_decode(&chars, &[0.1, 0.9], 3, 2).unwrap_err();
        assert!(err.contains("expected at least"), "{err}");
    }

    #[test]
    fn rec_rank_must_be_exactly_three_with_positive_t_and_c() {
        assert!(check_rec_rank(&[1, 10, 95]).is_ok());
        assert!(check_rec_rank(&[4, 10, 95]).is_ok()); // batch checked separately
        for shape in [&[1, 95][..], &[1, 10, 95, 1][..], &[1, 10, 95, 2, 2][..]] {
            let err = check_rec_rank(shape).unwrap_err();
            assert!(err.contains("expected exactly 3"), "{err}");
        }
        for shape in [&[1, 0, 95][..], &[1, 10, 0][..], &[1, -1, 95][..]] {
            let err = check_rec_rank(shape).unwrap_err();
            assert!(err.contains("positive T and C"), "{err}");
        }
    }

    #[test]
    fn fill_det_input_writes_exact_detector_slice() {
        // Both backends fill an exactly-sized `3 * rw * rh` slice (ORT Vec,
        // OpenVINO tensor); a solid image must stay solid at the normalized
        // black level in every plane, at boundary sizes too.
        for (w, h) in [(1usize, 1usize), (37, 11), (320, 200)] {
            let img = ImageRgb {
                w,
                h,
                data: vec![0; w * h * 3],
            };
            let (rw, rh) = det_input_dims(&img, 1600, 736);
            assert_eq!(rw % 32, 0);
            assert_eq!(rh % 32, 0);
            let mut out = vec![9.0f32; 3 * rw * rh];
            fill_det_input(&img, rw, rh, &mut out);
            for c in 0..3 {
                let want = -DET_MEAN[c] / DET_STD[c];
                assert!(
                    out[c * rw * rh..(c + 1) * rw * rh]
                        .iter()
                        .all(|&v| (v - want).abs() < 1e-6),
                    "plane {c} of {w}x{h} -> {rw}x{rh}"
                );
            }
        }
    }

    #[test]
    fn sort_boxes_tolerates_nan_coordinates() {
        let boxes = vec![
            [(f64::NAN, 1.0), (2.0, 1.0), (2.0, 2.0), (f64::NAN, 2.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        ];
        assert_eq!(sort_boxes(boxes).len(), 2);
    }
}
