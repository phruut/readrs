//! Unit tests for the build-script helpers in `build-support/` (audit T3).
//!
//! Cargo never compiles the `#[cfg(test)]` code of a build script, so this
//! integration target includes the same modules by path and runs their tests
//! like any other. `build.rs` includes `build-support/mod.rs` the same way.

// Only the Mach-O helpers are exercised here; the OpenVINO staging entry
// points are compiled for build.rs and would otherwise read as unused.
#![allow(dead_code)]

#[path = "../build-support/mod.rs"]
mod build_support;
