//! Input decoding and conversion between Python objects, encoded bytes and
//! the internal RGB buffer.

use crate::ocr::ImageRgb;
use crate::preprocess;
use numpy::{
    PyArray, PyArrayDescrMethods as _, PyArrayDyn, PyArrayMethods as _, PyUntypedArray,
    PyUntypedArrayMethods as _,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use std::sync::OnceLock;

/// Encoded-image decode caps. A crafted header cannot make the decoder
/// allocate without bound: 20,000 px per side covers large scans, and 512 MiB
/// bounds total decoder allocation (the image crate default).
const MAX_DECODE_SIDE: u32 = 20_000;
const MAX_DECODE_ALLOC: u64 = 512 * 1024 * 1024;

fn decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DECODE_SIDE);
    limits.max_image_height = Some(MAX_DECODE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_ALLOC);
    limits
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
    let limits = decode_limits();
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    // Non-PNG decoders ignore the reader limits; set them on the decoder too.
    decoder.set_limits(limits).map_err(|e| e.to_string())?;
    let orientation = if auto_orient {
        Some(decoder.orientation().map_err(|e| e.to_string())?)
    } else {
        None
    };
    let mut img = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    if let Some(orientation) = orientation {
        img.apply_orientation(orientation);
    }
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
pub(crate) enum ColorSpace {
    Rgb,
    Bgr,
}

pub(crate) fn parse_colorspace(s: &str) -> Result<ColorSpace, String> {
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
pub(crate) enum RawInput {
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
pub(crate) fn extract_input(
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
pub(crate) fn raw_to_image(raw: &RawInput) -> Result<ImageRgb, String> {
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
pub(crate) fn image_to_pyarray<'py>(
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
pub(crate) enum Prepared {
    Bytes(Vec<u8>),
    Pixels(ImageRgb),
}

/// Run the (enabled) preprocessing steps. With no option enabled, bytes without
/// an orientation tag pass through unchanged and arrays only convert layouts
/// (no resampling).
pub(crate) fn prepare_raw(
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
