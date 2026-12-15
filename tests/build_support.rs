//! Unit tests for the build-script helpers in `build-support/` (audit T3).
//!
//! Cargo never compiles the `#[cfg(test)]` code of a build script, so this
//! integration target includes the same modules by path and runs their tests
//! like any other. `build.rs` includes `build-support/mod.rs` the same way.

// Both the Mach-O helpers and the OpenVINO staging helpers in
// `build-support/` are exercised through this target; `allow(dead_code)`
// covers entry points that only `build.rs` calls.
#![allow(dead_code)]

#[path = "../build-support/mod.rs"]
mod build_support;
