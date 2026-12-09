//! Helpers for `build.rs`, kept in ordinary modules so their tests run under
//! `cargo test`: Cargo never compiles build-script tests, but
//! `tests/build_support.rs` includes this same file by path. Both callers must
//! compile identical source, so nothing here may depend on build-script-only
//! context. Std only: the build script stays dependency-free.

pub mod macho;
pub mod staging;

use std::path::Path;
use std::process::Command;

/// The runtime name a shared library records for itself: ELF `SONAME`
/// (`readelf -d`), or the Mach-O install name (`otool -D`). `None` when the
/// file records none or the platform tool is unavailable.
pub(crate) fn recorded_library_name(path: &Path, target_os: &str) -> Option<String> {
    let out = match target_os {
        "linux" => Command::new("readelf").arg("-d").arg(path).output(),
        "macos" => Command::new("otool").arg("-D").arg(path).output(),
        _ => return None,
    }
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let name = match target_os {
        "linux" => text
            .lines()
            .find_map(|line| line.split("(SONAME)").nth(1))
            .and_then(|rest| rest.split('[').nth(1))
            .and_then(|rest| rest.split(']').next())?
            .trim(),
        // otool -D prints the file path, then the install name.
        "macos" => text.lines().nth(1)?.trim(),
        _ => return None,
    };
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

pub(crate) fn library_basename(raw: &str) -> &str {
    raw.rsplit('/').next().unwrap_or(raw)
}
