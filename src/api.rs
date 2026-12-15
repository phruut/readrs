//! Public Rust engine, options and image input.

use crate::engine::{
    lock_engine, new_engine, run_batch_images, run_det_image, run_ocr_image, run_rec_images,
    EngineConfig,
};
use crate::error::OcrError;
use crate::input::decode_rgb;
use crate::ocr::ImageRgb;
use crate::output::{OcrOutput, PreparedImage, RecognizedText};
use crate::preprocess;

pub use crate::preprocess::PreprocessOptions;
use std::path::PathBuf;
use std::sync::Mutex;

/// Model size to load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelSize {
    #[default]
    Tiny,
    Small,
    Medium,
}

impl ModelSize {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Small => "small",
            Self::Medium => "medium",
        }
    }
}

/// Inference backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Backend {
    /// The backend compiled into this build (ONNX Runtime by default).
    #[default]
    Default,
    /// ONNX Runtime. Requires the `ort-backend` feature.
    Ort,
    /// OpenVINO. Requires the `openvino-backend` feature and IR weights.
    OpenVino,
}

impl Backend {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Default => crate::engine::default_backend(),
            Self::Ort => "ort",
            Self::OpenVino => "ov",
        }
    }
}

/// Channel layout of an [`ImageView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb8,
    Bgr8,
    Rgba8,
    Bgra8,
    Gray8,
}

impl PixelFormat {
    fn channels(self) -> usize {
        match self {
            Self::Rgb8 | Self::Bgr8 => 3,
            Self::Rgba8 | Self::Bgra8 => 4,
            Self::Gray8 => 1,
        }
    }
}

/// Borrowed pixels for one OCR call.
///
/// `data` holds `height` rows, each beginning `stride` bytes apart. A row needs
/// at least `width * channels` bytes; extra stride padding is skipped. The
/// caller keeps ownership of the buffer.
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    /// Bytes per row.
    pub stride: usize,
    pub format: PixelFormat,
}

/// Engine construction options.
///
/// Start from [`EngineOptions::default`] and set only the fields that differ.
/// Model sizes without bundled weights are downloaded once and cached; set
/// `model_dir` for a fully offline install.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineOptions {
    /// Model size for both stages unless a per-stage size overrides it.
    pub model_size: ModelSize,
    /// Detection model size; defaults to `model_size`.
    pub det_model_size: Option<ModelSize>,
    /// Recognition model size; defaults to `model_size`.
    pub rec_model_size: Option<ModelSize>,
    /// Inference backend; defaults to the one compiled into this build.
    pub backend: Backend,
    /// Total CPU budget; defaults to available physical cores.
    pub threads: Option<usize>,
    /// Recognition batch cap.
    pub rec_batch: Option<usize>,
    /// Detector longer-side cap.
    pub det_max_side: Option<i64>,
    /// Detector minimum short side.
    pub det_min_side: Option<i64>,
    /// Recognition padding floor.
    pub rec_min_width: Option<usize>,
    /// Detection probability-map threshold.
    pub det_thresh: Option<f32>,
    /// Detection box-score threshold.
    pub det_box_thresh: Option<f32>,
    /// Detection unclip expansion ratio.
    pub det_unclip_ratio: Option<f64>,
    /// Detection component cap examined before box scoring.
    pub det_max_candidates: Option<usize>,
    /// Drop reads below this confidence.
    pub text_score: Option<f32>,
    /// Dilate the detection mask before component search.
    pub det_use_dilation: Option<bool>,
    /// Local weights directory. Falls back to `READRS_MODEL_DIR`.
    pub model_dir: Option<PathBuf>,
    /// Download cache root. Falls back to `READRS_CACHE_DIR`, then the OS cache.
    pub cache_dir: Option<PathBuf>,
}

/// Options for [`Engine::ocr_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchOptions {
    /// Images run together per window. Default 4.
    pub batch_size: usize,
    /// Preprocessing applied to every image in the batch.
    pub preprocess: PreprocessOptions,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            batch_size: 4,
            preprocess: PreprocessOptions::default(),
        }
    }
}

/// A reusable OCR engine holding the loaded inference sessions.
///
/// Construct once, then reuse across images. The engine is `Send` and `Sync`;
/// calls on one engine are serialized, while separate engines can run in
/// parallel. Model downloads happen during [`Engine::new`] for sizes that are
/// not bundled or cached.
///
/// This is the one engine state type: the Python `OcrEngine` and the shared
/// default engine both store an `Engine`, and every construction goes through
/// the crate-private `from_config` path, which keeps the backend label and weight
/// provenance (`det_source`/`rec_source`/`model_dir`/`cache_dir`) with the
/// engine for the Python `config` report.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct Engine {
    pub(crate) inner: Mutex<crate::engine::BackendEngine>,
    pub(crate) backend: &'static str,
    pub(crate) det_source: &'static str,
    pub(crate) rec_source: &'static str,
    pub(crate) model_dir: Option<String>,
    pub(crate) cache_dir: String,
}

impl Engine {
    /// Load the models and build an engine.
    pub fn new(options: EngineOptions) -> Result<Self, OcrError> {
        Self::from_config(EngineConfig::from(options))
    }

    /// The one crate-private construction path: resolve `config` once in
    /// `new_engine` and keep its backend/provenance metadata on the engine.
    pub(crate) fn from_config(config: EngineConfig) -> Result<Self, OcrError> {
        let parts = new_engine(config)?;
        Ok(Self {
            inner: Mutex::new(parts.engine),
            backend: parts.backend,
            det_source: parts.det_source,
            rec_source: parts.rec_source,
            model_dir: parts.model_dir,
            cache_dir: parts.cache_dir,
        })
    }

    /// OCR an image view without optional preprocessing. RGB, BGR, RGBA, BGRA
    /// and gray8 pixels are accepted and converted to RGB.
    pub fn ocr(&self, image: ImageView<'_>) -> Result<OcrOutput, OcrError> {
        let image = image_to_rgb(&image)?;
        run_ocr_image(&self.inner, image, PreprocessOptions::default()).map_err(OcrError::engine)
    }

    /// Decode JPEG, PNG, WebP, BMP, TIFF or GIF bytes and OCR them without
    /// optional preprocessing. EXIF, WebP and TIFF orientation tags are always
    /// applied, so phone photos read upright; there is no Rust opt-out.
    pub fn ocr_bytes(&self, bytes: &[u8]) -> Result<OcrOutput, OcrError> {
        let image = decode_rgb(bytes, true).map_err(OcrError::engine)?;
        run_ocr_image(&self.inner, image, PreprocessOptions::default()).map_err(OcrError::engine)
    }

    /// OCR several images, preserving order. Recognition work is shared across
    /// each window of `options.batch_size` images.
    pub fn ocr_batch(
        &self,
        images: &[ImageView<'_>],
        options: BatchOptions,
    ) -> Result<Vec<OcrOutput>, OcrError> {
        if options.batch_size == 0 {
            return Err(OcrError::invalid_argument("batch_size must be positive"));
        }
        let opts = options.preprocess;
        let mut output = Vec::with_capacity(images.len());
        for chunk in images.chunks(options.batch_size) {
            let window = chunk
                .iter()
                .map(image_to_rgb)
                .collect::<Result<Vec<_>, _>>()?;
            output.extend(run_batch_images(&self.inner, window, opts).map_err(OcrError::engine)?);
        }
        Ok(output)
    }

    /// Find text boxes without recognizing them. Bounds are in source-image
    /// coordinates as `[left, top, right, bottom]`.
    pub fn detect(&self, image: ImageView<'_>) -> Result<Vec<[i32; 4]>, OcrError> {
        let image = image_to_rgb(&image)?;
        run_det_image(&self.inner, &image).map_err(OcrError::engine)
    }

    /// Recognize pre-cropped line images in input order. Every read is
    /// returned; `text_score` filtering applies only to `ocr` and `ocr_batch`.
    pub fn recognize(&self, crops: &[ImageView<'_>]) -> Result<Vec<RecognizedText>, OcrError> {
        let images = crops
            .iter()
            .map(image_to_rgb)
            .collect::<Result<Vec<_>, _>>()?;
        run_rec_images(&self.inner, &images).map_err(OcrError::engine)
    }

    /// Apply resize, denoise, deskew and binarize without running OCR. The
    /// result keeps RGB pixels and can encode itself as PNG.
    pub fn prepare(
        &self,
        image: ImageView<'_>,
        options: PreprocessOptions,
    ) -> Result<PreparedImage, OcrError> {
        let image = image_to_rgb(&image)?;
        let opts = options;
        let image = if opts.any() {
            let workers = lock_engine(&self.inner)
                .map_err(OcrError::engine)?
                .workers();
            workers.install(|| preprocess::preprocess(image, &opts)).0
        } else {
            image
        };
        Ok(PreparedImage::from_image(image))
    }
}

/// Validate and convert a borrowed image view into the engine's RGB buffer.
fn image_to_rgb(image: &ImageView<'_>) -> Result<ImageRgb, OcrError> {
    let (width, height) = (image.width, image.height);
    if width == 0 || height == 0 {
        return Err(OcrError::invalid_argument(
            "image width and height must be nonzero",
        ));
    }
    let channels = image.format.channels();
    let row_bytes = width
        .checked_mul(channels)
        .ok_or_else(|| OcrError::invalid_argument("image dimensions are too large"))?;
    if image.stride < row_bytes {
        return Err(OcrError::invalid_argument(format!(
            "stride {} is too small for {width}x{height} {:?}: need at least {row_bytes} bytes per row",
            image.stride, image.format
        )));
    }
    let needed = image
        .stride
        .checked_mul(height - 1)
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or_else(|| OcrError::invalid_argument("image dimensions are too large"))?;
    if image.data.len() < needed {
        return Err(OcrError::invalid_argument(format!(
            "image data is too short: need at least {needed} bytes for {height} rows at stride {}, got {}",
            image.stride,
            image.data.len()
        )));
    }
    let out_len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| OcrError::invalid_argument("image dimensions are too large"))?;
    let mut data = Vec::with_capacity(out_len);
    let row = |y: usize| {
        let start = y * image.stride;
        &image.data[start..start + row_bytes]
    };
    match image.format {
        PixelFormat::Rgb8 => {
            if image.stride == row_bytes {
                data.extend_from_slice(&image.data[..needed]);
            } else {
                for y in 0..height {
                    data.extend_from_slice(row(y));
                }
            }
        }
        PixelFormat::Bgr8 => {
            for y in 0..height {
                for px in row(y).as_chunks::<3>().0 {
                    data.extend_from_slice(&[px[2], px[1], px[0]]);
                }
            }
        }
        PixelFormat::Rgba8 => {
            for y in 0..height {
                for px in row(y).as_chunks::<4>().0 {
                    data.extend_from_slice(&px[..3]);
                }
            }
        }
        PixelFormat::Bgra8 => {
            for y in 0..height {
                for px in row(y).as_chunks::<4>().0 {
                    data.extend_from_slice(&[px[2], px[1], px[0]]);
                }
            }
        }
        PixelFormat::Gray8 => {
            for y in 0..height {
                for &gray in row(y) {
                    data.extend_from_slice(&[gray, gray, gray]);
                }
            }
        }
    }
    debug_assert_eq!(data.len(), out_len);
    Ok(ImageRgb {
        w: width,
        h: height,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err_text(err: OcrError) -> String {
        err.to_string()
    }

    #[test]
    fn rgb_rows_skip_stride_padding() {
        let data = [
            1, 2, 3, 4, 5, 6, 9, 9, 9, 9, // row 0, two pixels plus padding
            7, 8, 9, 10, 11, 12, 9, 9, 9, 9, // row 1
        ];
        let image = ImageView {
            data: &data,
            width: 2,
            height: 2,
            stride: 10,
            format: PixelFormat::Rgb8,
        };
        let rgb = image_to_rgb(&image).unwrap();
        assert_eq!(rgb.w, 2);
        assert_eq!(rgb.h, 2);
        assert_eq!(rgb.data, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    #[test]
    fn channel_formats_convert_to_rgb() {
        let bgr = [3, 2, 1, 6, 5, 4];
        let rgba = [1, 2, 3, 255, 4, 5, 6, 128];
        let bgra = [3, 2, 1, 255, 6, 5, 4, 128];
        let gray = [7u8, 8];
        let formats = [
            (PixelFormat::Bgr8, &bgr[..]),
            (PixelFormat::Rgba8, &rgba[..]),
            (PixelFormat::Bgra8, &bgra[..]),
            (PixelFormat::Gray8, &gray[..]),
        ];
        for (format, data) in formats {
            let image = ImageView {
                data,
                width: 2,
                height: 1,
                stride: data.len(),
                format,
            };
            let rgb = image_to_rgb(&image).unwrap();
            let expected: &[u8] = match format {
                PixelFormat::Bgr8 | PixelFormat::Rgba8 | PixelFormat::Bgra8 => &[1, 2, 3, 4, 5, 6],
                PixelFormat::Gray8 => &[7, 7, 7, 8, 8, 8],
                PixelFormat::Rgb8 => unreachable!(),
            };
            assert_eq!(rgb.data, expected, "{format:?}");
        }
    }

    #[test]
    fn bgr_rows_skip_stride_padding() {
        // BGR pixels swap to RGB per pixel; stride padding is skipped.
        let data = [
            3, 2, 1, 6, 5, 4, 9, 9, 9, 9, // row 0: two BGR pixels plus padding
            9, 8, 7, 12, 11, 10, 9, 9, 9, 9, // row 1
        ];
        let image = ImageView {
            data: &data,
            width: 2,
            height: 2,
            stride: 10,
            format: PixelFormat::Bgr8,
        };
        let rgb = image_to_rgb(&image).unwrap();
        assert_eq!(rgb.data, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    #[test]
    fn bgr_invalid_views_name_the_problem() {
        let data = [0u8; 12];
        let short_stride = ImageView {
            data: &data,
            width: 2,
            height: 1,
            stride: 5,
            format: PixelFormat::Bgr8,
        };
        let err = err_text(image_to_rgb(&short_stride).unwrap_err());
        assert!(err.contains("stride"), "{err}");
        assert!(err.contains("Bgr8"), "{err}");

        let short_data = ImageView {
            data: &data[..11],
            width: 2,
            height: 2,
            stride: 6,
            format: PixelFormat::Bgr8,
        };
        let err = err_text(image_to_rgb(&short_data).unwrap_err());
        assert!(err.contains("too short"), "{err}");
    }

    #[test]
    fn invalid_views_name_the_problem() {
        let data = [0u8; 6];
        let zero = ImageView {
            data: &data,
            width: 0,
            height: 1,
            stride: 0,
            format: PixelFormat::Rgb8,
        };
        assert!(err_text(image_to_rgb(&zero).unwrap_err()).contains("nonzero"));

        let short_stride = ImageView {
            data: &data,
            width: 2,
            height: 1,
            stride: 3,
            format: PixelFormat::Rgb8,
        };
        assert!(err_text(image_to_rgb(&short_stride).unwrap_err()).contains("stride"));

        let short_data = ImageView {
            data: &data,
            width: 2,
            height: 2,
            stride: 6,
            format: PixelFormat::Rgb8,
        };
        assert!(err_text(image_to_rgb(&short_data).unwrap_err()).contains("too short"));
    }

    #[test]
    fn engine_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Engine>();
    }

    #[test]
    fn default_options_match_the_python_defaults() {
        let options = EngineOptions::default();
        assert_eq!(options.model_size, ModelSize::Tiny);
        assert_eq!(options.backend, Backend::Default);
        assert_eq!(options.det_model_size, None);
        assert_eq!(options.model_dir, None);
        assert_eq!(BatchOptions::default().batch_size, 4);
        let preprocess = PreprocessOptions::default();
        assert!(!preprocess.resize);
        assert!(!preprocess.denoise);
        assert!(!preprocess.deskew);
        assert!(!preprocess.binarize);
    }

    #[test]
    fn prepared_image_encodes_png_and_views_pixels() {
        let prepared = PreparedImage::from_image(ImageRgb {
            w: 1,
            h: 1,
            data: vec![10, 20, 30],
        });
        assert_eq!(prepared.width(), 1);
        assert_eq!(prepared.height(), 1);
        assert_eq!(prepared.rgb(), [10, 20, 30]);
        let view = prepared.view();
        assert_eq!(view.width, 1);
        assert_eq!(view.stride, 3);
        let png = prepared.to_png().unwrap();
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));
        assert_eq!(prepared.into_rgb(), [10, 20, 30]);
    }

    #[test]
    fn prepared_image_gray_png_round_trips() {
        let prepared = PreparedImage::from_image(ImageRgb {
            w: 2,
            h: 1,
            data: vec![10, 10, 10, 20, 20, 20],
        });
        let png = prepared.to_png().unwrap();
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));
        let decoded = image::ImageReader::new(std::io::Cursor::new(png))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!((decoded.width(), decoded.height()), (2, 1));
        assert_eq!(decoded.to_luma8().into_raw(), [10, 20]);
    }
}
