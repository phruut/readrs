//! Ignored end-to-end test for the public Rust API.
//!
//! Run it with local weights so nothing is downloaded:
//!
//! ```bash
//! READRS_MODEL_DIR=models cargo test --release --test rust_api -- --ignored
//! ```

use readrs::{Engine, EngineOptions, ModelSize};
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
