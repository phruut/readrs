//! Public OCR result types.

use crate::api::{ImageView, PixelFormat};
use crate::error::OcrError;
use crate::input::encode_png;
use crate::ocr::ImageRgb;

/// OCR output for one image.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrOutput {
    /// Text assembled in reconstructed reading order.
    pub text: String,
    /// Text assembled with the table/form layout preserved.
    pub structured_text: String,
    /// Every detected line in detector order.
    pub lines: Vec<OcrLine>,
}

/// One detected line.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    /// Stable index in detector order for this call. Not a reading-order rank.
    pub index: usize,
    pub text: String,
    pub confidence: f32,
    /// `[left, top, right, bottom]` in the original image coordinates.
    pub bounds: [i32; 4],
}

/// One recognized crop from [`Engine::recognize`](crate::Engine::recognize).
#[derive(Debug, Clone, PartialEq)]
pub struct RecognizedText {
    pub text: String,
    pub confidence: f32,
}

/// Result of [`Engine::prepare`](crate::Engine::prepare): an RGB image plus a
/// PNG encoder for saving or displaying it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl PreparedImage {
    pub(crate) fn from_image(img: ImageRgb) -> Self {
        Self {
            width: img.w,
            height: img.h,
            rgb: img.data,
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// Interleaved RGB8 pixels, `width * height * 3` bytes.
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }

    /// Take the pixels without copying.
    pub fn into_rgb(self) -> Vec<u8> {
        self.rgb
    }

    /// Borrow the pixels as an image view for another [`Engine`](crate::Engine) call.
    pub fn view(&self) -> ImageView<'_> {
        ImageView {
            data: &self.rgb,
            width: self.width,
            height: self.height,
            stride: self.width * 3,
            format: PixelFormat::Rgb8,
        }
    }

    /// Encode the prepared pixels as PNG. Grayscale content is written as an
    /// 8-bit grayscale PNG, everything else as RGB.
    pub fn to_png(&self) -> Result<Vec<u8>, OcrError> {
        let img = ImageRgb {
            w: self.width,
            h: self.height,
            data: self.rgb.clone(),
        };
        encode_png(img).map_err(OcrError::engine)
    }
}
