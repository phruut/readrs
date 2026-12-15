//! Input decoding and conversion between encoded bytes, borrowed views and
//! the internal RGB buffer.

use crate::ocr::ImageRgb;
#[cfg(feature = "python")]
use crate::preprocess;
#[cfg(feature = "python")]
use numpy::{
    PyArray, PyArrayDescrMethods as _, PyArrayDyn, PyArrayMethods as _, PyUntypedArray,
    PyUntypedArrayMethods as _,
};
#[cfg(feature = "python")]
use pyo3::exceptions::PyRuntimeError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::pybacked::PyBackedBytes;
#[cfg(feature = "python")]
use std::sync::OnceLock;

/// Encoded-image decode caps. A crafted header cannot make the decoder
/// allocate without bound: 20,000 px per side covers large scans, and 512 MiB
/// bounds total decoder allocation (the image crate default).
const MAX_DECODE_SIDE: u32 = 20_000;
const MAX_DECODE_ALLOC: u64 = 512 * 1024 * 1024;
/// Cap on the final RGB8 buffer. `image::Limits::max_alloc` is consulted while
/// decoding, not by `DynamicImage::into_rgb8`, so a grayscale/paletted source
/// can decode under 512 MiB and still ask for >512 MiB as RGB8.
const MAX_RGB_ALLOC: u64 = 512 * 1024 * 1024;

fn decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DECODE_SIDE);
    limits.max_image_height = Some(MAX_DECODE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_ALLOC);
    limits
}

/// Expected RGB8 byte count for `w x h`, checked against the 512 MiB cap with
/// `u64` arithmetic so a crafted header cannot overflow the multiplication.
fn checked_rgb_len(w: u32, h: u32) -> Result<usize, String> {
    let pixels = (w as u64)
        .checked_mul(h as u64)
        .ok_or_else(|| "decoded image dimensions are too large".to_string())?;
    let bytes = pixels
        .checked_mul(3)
        .ok_or_else(|| "decoded image dimensions are too large".to_string())?;
    if bytes > MAX_RGB_ALLOC {
        return Err(format!(
            "decoded image would need {:.1} GiB as RGB8 (cap 512 MiB); \
             resize or crop the source first",
            bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        ));
    }
    Ok(bytes as usize)
}

/// Decode encoded image bytes (jpeg/png/...) into an RGB buffer. The network
/// wants BGR planes (cv2.imread order), but rather than swapping every pixel
/// here, the channel index is flipped where the NCHW tensors are filled — so a
/// JPEG/PNG that decodes straight to RGB8 needs no extra pass at all.
///
/// With `auto_orient`, apply the container's orientation tag (EXIF, WebP, TIFF)
/// so phone photos are read upright. Bounds then refer to the oriented image.
pub(crate) fn decode_rgb(bytes: &[u8], auto_orient: bool) -> Result<ImageRgb, String> {
    use image::ImageDecoder as _;
    let limits = decode_limits();
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    // Non-PNG decoders ignore the reader limits; set them on the decoder too.
    decoder.set_limits(limits).map_err(|e| e.to_string())?;
    // The decoder's max_alloc does not cover the RGB8 conversion below, so
    // bound the final buffer before any pixel data is decoded/expanded.
    // Orientation only swaps width and height, so the pixel count is unchanged.
    let (dw, dh) = decoder.dimensions();
    checked_rgb_len(dw, dh)?;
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
#[cfg(feature = "python")]
fn encoded_orientation_is_identity(bytes: &[u8]) -> Result<bool, String> {
    use image::ImageDecoder as _;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.limits(decode_limits());
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    decoder
        .set_limits(decode_limits())
        .map_err(|e| e.to_string())?;
    Ok(decoder.orientation().map_err(|e| e.to_string())?
        == image::metadata::Orientation::NoTransforms)
}

/// Channel order of a 3-channel array input.
#[cfg(feature = "python")]
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ColorSpace {
    Rgb,
    Bgr,
}

#[cfg(feature = "python")]
pub(crate) fn parse_colorspace(s: &str) -> Result<ColorSpace, String> {
    match s {
        "rgb" => Ok(ColorSpace::Rgb),
        "bgr" => Ok(ColorSpace::Bgr),
        other => Err(format!(
            "unknown colorspace {other:?}; expected 'rgb' or 'bgr'"
        )),
    }
}

/// Borrowed Python `bytes` payload used by the binding input path.
#[cfg(feature = "python")]
pub(crate) type EncodedBytes = PyBackedBytes;

/// One OCR input, already separated (under the GIL) into encoded bytes or raw
/// pixels. Bytes still decode in parallel without the GIL; pixels skip decode.
/// `Owned` holds bytes produced inside Rust (base64), so no Python bytes
/// round trip is needed. The bool is `auto_orient` and only affects encoded
/// bytes.
#[cfg(feature = "python")]
pub(crate) enum RawInput {
    Encoded(EncodedBytes, bool),
    Owned(Vec<u8>, bool),
    Pixels(ImageRgb),
}

/// Whether the `numpy` module is importable. pyo3-numpy's array downcasts
/// panic (not error) when the capsule is unavailable, so the array paths must
/// check first; bytes-only use works on a bare install with no numpy at all.
/// Only success is cached: a transient import failure stays retryable.
#[cfg(feature = "python")]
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
#[cfg(feature = "python")]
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
#[cfg(feature = "python")]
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
#[cfg(feature = "python")]
pub(crate) fn raw_to_image(raw: RawInput) -> Result<ImageRgb, String> {
    match raw {
        RawInput::Encoded(bytes, auto_orient) => decode_rgb(&bytes, auto_orient),
        RawInput::Owned(bytes, auto_orient) => decode_rgb(&bytes, auto_orient),
        RawInput::Pixels(img) => Ok(img),
    }
}

/// Export an RGB image as a C-contiguous `(H, W, 3)` uint8 array.
#[cfg(feature = "python")]
pub(crate) fn image_to_pyarray<'py>(
    py: Python<'py>,
    img: ImageRgb,
) -> PyResult<Bound<'py, PyArray<u8, numpy::ndarray::Ix3>>> {
    if !numpy_available(py) {
        return Err(PyRuntimeError::new_err(
            "return_array=True requires numpy; install numpy or pass return_array=False",
        ));
    }
    let arr = numpy::ndarray::Array3::from_shape_vec((img.h, img.w, 3), img.data)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray::from_owned_array(py, arr))
}

/// Encode an RGB image to PNG bytes. If the image is grayscale (all channels
/// equal, e.g. after denoise/deskew/binarize) it is written as a smaller 8-bit
/// grayscale PNG; otherwise as RGB.
pub(crate) fn encode_png(w: usize, h: usize, data: &[u8]) -> Result<Vec<u8>, String> {
    use image::ImageEncoder as _;
    let n = w * h;
    if data.len() != n * 3 {
        return Err("pixel data length does not match image dimensions".to_string());
    }
    let is_gray =
        (0..n).all(|i| data[i * 3] == data[i * 3 + 1] && data[i * 3 + 1] == data[i * 3 + 2]);
    if is_gray {
        let gray: Vec<u8> = (0..n).map(|i| data[i * 3]).collect();
        return encode_png_gray(w, h, &gray);
    }
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    {
        let encoder = image::codecs::png::PngEncoder::new(&mut cursor);
        encoder
            .write_image(data, w as u32, h as u32, image::ExtendedColorType::Rgb8)
            .map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Encode single-channel pixels as an 8-bit grayscale PNG directly, without
/// expanding to RGB first. Bytes are identical to [`encode_png`] on the
/// expanded gray image.
pub(crate) fn encode_png_gray(w: usize, h: usize, data: &[u8]) -> Result<Vec<u8>, String> {
    use image::ImageEncoder as _;
    if data.len() != w * h {
        return Err("pixel data length does not match image dimensions".to_string());
    }
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    {
        let encoder = image::codecs::png::PngEncoder::new(&mut cursor);
        encoder
            .write_image(data, w as u32, h as u32, image::ExtendedColorType::L8)
            .map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Prepared image, either as PNG bytes (default) or raw pixels when the
/// caller asked for an array (avoids a PNG round-trip before `ocr`).
#[cfg(feature = "python")]
pub(crate) enum Prepared {
    Bytes(Vec<u8>),
    /// Original Python bytes, carried through the no-op pass-through so the
    /// binding can return the caller's object without copying it.
    PythonBytes(PyBackedBytes),
    Pixels(ImageRgb),
}

/// Run the (enabled) preprocessing steps. With no option enabled, bytes without
/// an orientation tag pass through unchanged and arrays only convert layouts
/// (no resampling).
#[cfg(feature = "python")]
pub(crate) fn prepare_raw(
    raw: RawInput,
    opts: preprocess::PreprocessOptions,
    return_array: bool,
) -> Result<Prepared, String> {
    if !opts.any() {
        return match raw {
            RawInput::Encoded(bytes, auto_orient) if !return_array => {
                if !auto_orient || encoded_orientation_is_identity(&bytes)? {
                    Ok(Prepared::PythonBytes(bytes))
                } else {
                    raw_to_image(RawInput::Encoded(bytes, auto_orient))
                        .and_then(|img| encode_png(img.w, img.h, &img.data))
                        .map(Prepared::Bytes)
                }
            }
            RawInput::Owned(bytes, auto_orient) if !return_array => {
                if !auto_orient || encoded_orientation_is_identity(&bytes)? {
                    Ok(Prepared::Bytes(bytes))
                } else {
                    raw_to_image(RawInput::Owned(bytes, auto_orient))
                        .and_then(|img| encode_png(img.w, img.h, &img.data))
                        .map(Prepared::Bytes)
                }
            }
            raw => raw_to_image(raw).map(Prepared::Pixels),
        };
    }
    let img = raw_to_image(raw)?;
    if return_array {
        let (processed, _transform) = preprocess::preprocess(img, &opts);
        Ok(Prepared::Pixels(processed))
    } else {
        // Gray-only steps stay single-channel: encode L8 directly instead of
        // expanding to RGB only for `encode_png` to scan and shrink back.
        let (processed, _transform) = preprocess::preprocess_image(img, &opts);
        match processed {
            preprocess::PreprocessedImage::Gray { w, h, data } => {
                encode_png_gray(w, h, &data).map(Prepared::Bytes)
            }
            preprocess::PreprocessedImage::Rgb(img) => {
                encode_png(img.w, img.h, &img.data).map(Prepared::Bytes)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_png_bytes_match_expanded_rgb_png() {
        let gray = [10u8, 20, 30, 40];
        let expanded: Vec<u8> = gray.iter().flat_map(|&g| [g, g, g]).collect();
        let direct = encode_png_gray(2, 2, &gray).unwrap();
        let via_rgb = encode_png(2, 2, &expanded).unwrap();
        assert_eq!(direct, via_rgb);
        let decoded = image::ImageReader::new(std::io::Cursor::new(direct))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(decoded.to_luma8().into_raw(), gray);
        assert!(encode_png_gray(2, 2, &gray[..3]).is_err());
    }

    #[test]
    fn rgb_len_rejects_20k_square() {
        let err = checked_rgb_len(20_000, 20_000).unwrap_err();
        assert!(err.contains("RGB8"), "{err}");
        assert!(err.contains("cap 512 MiB"), "{err}");
        assert!(err.contains("1.1 GiB"), "{err}");
    }

    #[test]
    fn rgb_len_accepts_just_below_cap() {
        // sqrt(512 MiB / 3) ~= 13377.5
        let n = checked_rgb_len(13_377, 13_377).unwrap();
        assert!(n <= MAX_RGB_ALLOC as usize);
        assert_eq!(n, 13_377usize.pow(2) * 3);
        assert!(checked_rgb_len(13_378, 13_378).is_err());
    }

    #[test]
    fn rgb_len_rejects_overflow() {
        assert!(checked_rgb_len(u32::MAX, u32::MAX).is_err());
        assert!(checked_rgb_len(u32::MAX, 2).is_err());
    }

    #[test]
    fn rgb_len_is_symmetric_under_orientation_swap() {
        assert_eq!(checked_rgb_len(3_000, 7_000), checked_rgb_len(7_000, 3_000));
    }

    #[test]
    fn crafted_grayscale_png_is_rejected_before_rgb_alloc() {
        // 14,000 x 14,000 8-bit grayscale: ~187 MiB decoded (under the
        // decoder's 512 MiB cap) but ~561 MiB as RGB8. A valid PNG exercises
        // the real decoder path; the cap must fire before into_rgb8 expands it.
        let (w, h) = (14_000u32, 14_000u32);
        let gray = vec![255u8; w as usize * h as usize];
        let luma = image::GrayImage::from_raw(w, h, gray).unwrap();
        let mut png = Vec::new();
        image::DynamicImage::ImageLuma8(luma)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let err = match decode_rgb(&png, false) {
            Ok(_) => panic!("oversized RGB8 buffer was allocated"),
            Err(e) => e,
        };
        assert!(err.contains("RGB8"), "{err}");
        assert!(err.contains("cap 512 MiB"), "{err}");
    }
}
