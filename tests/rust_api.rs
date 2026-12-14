//! Ignored end-to-end test for the public Rust API.
//!
//! Run it with local weights so nothing is downloaded:
//!
//! ```bash
//! READRS_MODEL_DIR=models cargo test --release --test rust_api -- --ignored
//! ```

use readrs::{BatchOptions, Engine, EngineOptions, ImageView, ModelSize, PixelFormat};
use std::path::PathBuf;

#[test]
#[ignore = "requires READRS_MODEL_DIR pointing at local weights"]
fn ocr_fixture_through_the_public_api() {
    if std::env::var_os("READRS_MODEL_DIR").is_none() {
        eprintln!("skipping: set READRS_MODEL_DIR=models");
        return;
    }

    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/document.png");
    let bytes = std::fs::read(&fixture).expect("read the OCR fixture");

    let mut options = EngineOptions::default();
    options.model_size = ModelSize::Tiny;
    let engine = Engine::new(options).expect("build the engine");
    let output = engine.ocr_bytes(&bytes).expect("OCR the fixture");

    assert!(!output.text.trim().is_empty(), "text is empty");
    assert!(
        !output.structured_text.trim().is_empty(),
        "structured_text is empty"
    );
    assert!(!output.lines.is_empty(), "no lines were detected");
    assert!(
        output.lines.iter().any(|line| !line.text.trim().is_empty()),
        "every line is empty"
    );
    assert!(
        output
            .lines
            .iter()
            .all(|line| line.bounds[2] >= line.bounds[0] && line.bounds[3] >= line.bounds[1]),
        "a line has an inverted bound"
    );
    assert!(
        output
            .lines
            .windows(2)
            .all(|pair| pair[0].index <= pair[1].index),
        "lines are not in detector order"
    );
}

#[test]
#[ignore = "requires READRS_MODEL_DIR pointing at local weights"]
fn ocr_batch_windows_match_single_calls() {
    if std::env::var_os("READRS_MODEL_DIR").is_none() {
        eprintln!("skipping: set READRS_MODEL_DIR=models");
        return;
    }

    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/document.png");
    let decoded = image::open(&fixture).expect("decode the OCR fixture");
    let rgb = decoded.to_rgb8();
    let view = ImageView {
        data: &rgb,
        width: rgb.width() as usize,
        height: rgb.height() as usize,
        stride: rgb.width() as usize * 3,
        format: PixelFormat::Rgb8,
    };

    let mut options = EngineOptions::default();
    options.model_size = ModelSize::Tiny;
    let engine = Engine::new(options).expect("build the engine");

    let singles: Vec<String> = (0..3)
        .map(|_| engine.ocr(view).expect("OCR one fixture").text)
        .collect();

    let batch_options = BatchOptions {
        batch_size: 2,
        ..BatchOptions::default()
    };
    let batched = engine
        .ocr_batch(&[view, view, view], batch_options)
        .expect("OCR the batch");

    assert_eq!(batched.len(), 3);
    for (output, single) in batched.iter().zip(&singles) {
        assert_eq!(
            &output.text, single,
            "batch text differs from the single call"
        );
    }

    let empty = engine
        .ocr_batch(&[], BatchOptions::default())
        .expect("OCR an empty batch");
    assert!(empty.is_empty(), "empty batch returned outputs");

    let zero = engine.ocr_batch(
        &[view],
        BatchOptions {
            batch_size: 0,
            ..BatchOptions::default()
        },
    );
    assert!(zero.is_err(), "zero batch_size was accepted");
}
