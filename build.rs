// Build script: Linux link flags for the ONNX Runtime wheel, plus OpenVINO
// runtime staging for `--features openvino-backend`. The OpenVINO and Mach-O
// helpers live in `build-support/` and are unit-tested by
// `tests/build_support.rs` (Cargo does not compile build-script tests).
#[path = "build-support/mod.rs"]
mod build_support;

use std::path::Path;

use build_support::staging::{prune_ov_staging, stage_ov_libs};

fn main() {
    // C27: bundled weights are ORT-only and live in the git repo; the sdist
    // ships only character dictionaries. Fail with a tailored message
    // instead of a raw include_bytes! error or a silently unbundled build.
    let bundled_sizes = build_support::staging::active_bundled_sizes();
    if let Some(message) = build_support::staging::bundled_weights_error(
        &bundled_sizes,
        std::env::var("CARGO_FEATURE_ORT_BACKEND").is_ok(),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .as_path(),
    ) {
        panic!("readrs build: {message}");
    }
    println!("cargo:rerun-if-env-changed=ORT_CXX_STDLIB");
    // On Linux wheel builds we statically link the C++ runtime (libstdc++) so the
    // wheel doesn't depend on the host's libstdc++.so.6 version: built on a newer
    // toolchain (manylinux GCC 11+) it would otherwise reference symbols like
    // `std::__throw_bad_array_new_length` (GLIBCXX_3.4.29) that are missing on
    // older systems (GCC 9/10).
    //
    // The build sets `ORT_CXX_STDLIB=` (empty) so ort-sys skips its own *dynamic*
    // stdc++ link; we then link it statically here. When the var is not set (a
    // normal `cargo build`/dev build), we leave the default dynamic link so the
    // build still works without a static libstdc++.a in the toolchain.
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let static_cxx = matches!(std::env::var("ORT_CXX_STDLIB").as_deref(), Ok(""));
    if target_os == "linux" && static_cxx {
        // Link libstdc++ statically at the *end* of the link line (as a link-arg,
        // which the linker places after all rlibs/archives) so it resolves the
        // C++ symbols referenced by the ONNX Runtime archive and pulls in all the
        // members it needs. `cargo:rustc-link-lib=static=stdc++` placed it too
        // early in the order, leaving the C++ runtime unresolved.
        println!("cargo:rustc-link-arg=-Wl,--push-state,-Bstatic");
        println!("cargo:rustc-link-arg=-lstdc++");
        println!("cargo:rustc-link-arg=-Wl,--pop-state");
    }
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "macos" && std::env::var("CARGO_FEATURE_ORT_BACKEND").is_ok() {
        // ONNX Runtime's Apple build calls clang's availability builtin
        // `__isPlatformVersionAtLeast`. With LTO, rustc does not link the
        // compiler runtime by default, so the wheel imports with
        // "symbol not found in flat namespace '___isPlatformVersionAtLeast'".
        // Link clang's runtime into the final binary.
        println!("cargo:rustc-link-arg=-fapple-link-rtlib");
    }
    if target_os == "linux" && target_arch == "aarch64" && target_env == "gnu" {
        // ORT's ARM64 archives call GCC's outlined atomic helpers. These are
        // provided by libgcc.a, not libgcc_s.so. Rust normally links only the
        // latter, leaving e.g. __aarch64_swp4_acq_rel unresolved at Python import.
        // Resolve them after the ORT and C++ archives have introduced references.
        println!("cargo:rustc-link-arg=-Wl,--push-state,-Bstatic");
        println!("cargo:rustc-link-arg=-lgcc");
        println!("cargo:rustc-link-arg=-Wl,--pop-state");
    }
    // OpenVINO wheel (`--features openvino-backend`): vendor the native
    // runtime into the wheel so it is self-contained — no system OpenVINO,
    // no PATH setup, no second package for the user. Default builds stage
    // nothing, so the minimal ORT wheel stays minimal.
    if std::env::var("CARGO_FEATURE_OPENVINO_BACKEND").is_ok() {
        // The extension dir is not on the loader's default search path on
        // ELF/Mach-O, so bake it in: installed beside the .so, the vendored
        // deps resolve without any env. (Windows searches the extension dir
        // first; no rpath needed there.)
        if target_os == "linux" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
            println!("cargo:rustc-link-arg=-Wl,-z,origin");
        } else if target_os == "macos" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
        }
        stage_ov_libs(&target_os, &target_arch);
    } else {
        // A feature-off build must not inherit files another OV build left in
        // OUT_DIR (the maturin include below packs the whole dir), so prune
        // defensively. Cargo hashes OUT_DIR per feature set, so this is
        // normally a no-op.
        prune_ov_staging(&target_os, &[]);
    }
}
