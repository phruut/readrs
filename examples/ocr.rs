//! OCR one image through the public Rust API.
//!
//! Run with local weights so no download is needed:
//!
//! ```bash
//! READRS_MODEL_DIR=models cargo run --example ocr -- tests/fixtures/document.png
//! ```

use readrs::{Engine, EngineOptions, ModelSize};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tests/fixtures/document.png".to_string());
    let bytes = std::fs::read(&path)?;

    let mut options = EngineOptions::default();
    options.model_size = ModelSize::Tiny;
    let engine = Engine::new(options)?;

    let output = engine.ocr_bytes(&bytes)?;
    println!("{}", output.text);
    Ok(())
}
