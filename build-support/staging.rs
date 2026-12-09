//! OpenVINO runtime staging for `build.rs`: pick the vendored libs, copy them
//! into `OUT_DIR`, write `plugins.xml` and verify the staged runtime.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::{library_basename, recorded_library_name};

/// One vendored runtime lib: a filename prefix whose most specific match wins
/// (Linux/macOS ship versioned names like `libopenvino.so.2641`, where `2641`
/// tracks the OV release; Windows names are unversioned).
pub(crate) struct OvLib {
    pub(crate) prefix: &'static str,
    /// The C API library, probed for the `ov_core_set_properties` symbol. The
    /// symbol lives in `openvino_c` (the C API), not the C++ `openvino` core.
    pub(crate) core: bool,
}

pub(crate) fn is_arm(target_arch: &str) -> bool {
    matches!(target_arch, "aarch64" | "arm64")
}

/// Filename prefixes of the vendored runtime for a target OS: the common
/// libraries, then the Intel and ARM CPU plugin names. `None` for target OSes
/// without a vendoring strategy (feature-off cleanup must not panic).
pub(crate) fn ov_staging_names(
    target_os: &str,
) -> Option<(&'static [&'static str], [&'static str; 2])> {
    match target_os {
        // Windows names are unversioned and verified against the 2026.4.1 libs.
        "windows" => Some((
            &[
                "openvino.dll",
                "openvino_c.dll",
                "openvino_ir_frontend.dll",
                "tbb12.dll",
                "tbbbind_2_5.dll",
            ],
            [
                "openvino_intel_cpu_plugin.dll",
                "openvino_arm_cpu_plugin.dll",
            ],
        )),
        // Linux/macOS names below are verified against the pinned
        // `pip install openvino==OV_VERSION` layout (see CI): versioned core
        // libs (`libopenvino.so.2641`), unversioned plugins, tbb + hwloc.
        // Only linux x86_64 and macOS arm64 are verified — other targets need
        // a CI wheel run before release.
        "linux" => Some((
            &[
                "libopenvino.so.",
                "libopenvino_c.so.",
                "libopenvino_ir_frontend.so.",
                "libtbb.so.12",
                "libtbbbind_2_5.so.",
                "libhwloc.so.",
            ],
            [
                "libopenvino_intel_cpu_plugin.so",
                "libopenvino_arm_cpu_plugin.so",
            ],
        )),
        "macos" => Some((
            &[
                "libopenvino.",
                "libopenvino_c.",
                "libopenvino_ir_frontend.",
                "libtbb.12",
                "libtbbbind_2_5.",
                "libhwloc.",
            ],
            [
                "libopenvino_intel_cpu_plugin.so",
                "libopenvino_arm_cpu_plugin.so",
            ],
        )),
        _ => None,
    }
}

/// The files the current target requires in the wheel (the CPU plugin is
/// per-arch). `None` for unsupported target OSes.
pub(crate) fn ov_lib_patterns(target_os: &str, target_arch: &str) -> Option<Vec<OvLib>> {
    let (common, plugins) = ov_staging_names(target_os)?;
    let plugin = if is_arm(target_arch) {
        plugins[1]
    } else {
        plugins[0]
    };
    let mut libs: Vec<OvLib> = common
        .iter()
        .copied()
        .map(|prefix| OvLib {
            prefix,
            core: prefix.contains("openvino_c"),
        })
        .collect();
    libs.push(OvLib {
        prefix: plugin,
        core: false,
    });
    Some(libs)
}

/// True when `path` is a symlink whose canonical target stays inside `src`
/// and matches the same prefix — the archive-layout SONAME symlink.
pub(crate) fn is_matching_symlink(path: &Path, prefix: &str, src: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.file_type().is_symlink() {
        return false;
    }
    let Ok(target) = std::fs::canonicalize(path) else {
        return false;
    };
    target.starts_with(src)
        && target
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with(prefix))
}

/// Choose the file to vendor for `prefix`, most loader-correct first:
/// 1. a file already named like its recorded SONAME/install name;
/// 2. the shortest matching symlink (archive layouts name it after the SONAME);
/// 3. the longest matching filename (the pip layout ships only the real file).
pub(crate) fn pick_ov_file(
    available: &[String],
    prefix: &str,
    src: &Path,
    target_os: &str,
) -> Option<String> {
    let mut hits: Vec<&String> = available.iter().filter(|f| f.starts_with(prefix)).collect();
    hits.sort();
    if let Some(name) = hits.iter().find(|f| {
        recorded_library_name(&src.join(f.as_str()), target_os)
            .as_deref()
            .map(library_basename)
            == Some(f.as_str())
    }) {
        return Some((*name).clone());
    }
    let mut links: Vec<&String> = hits
        .iter()
        .copied()
        .filter(|f| is_matching_symlink(&src.join(f.as_str()), prefix, src))
        .collect();
    links.sort_by_key(|f| f.len());
    if let Some(name) = links.first() {
        return Some((*name).clone());
    }
    hits.sort_by_key(|f| std::cmp::Reverse(f.len()));
    hits.first().map(|f| (*f).clone())
}

/// Remove stale staged runtime files from `OUT_DIR`: anything matching the
/// vendored prefixes for this target, or `plugins.xml`, that is not in `keep`.
pub(crate) fn prune_ov_staging(target_os: &str, keep: &[String]) {
    let Some((common, plugins)) = ov_staging_names(target_os) else {
        return;
    };
    let dest = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let Ok(entries) = std::fs::read_dir(&dest) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let staged = name == "plugins.xml"
            || common
                .iter()
                .chain(plugins.iter())
                .any(|p| name.starts_with(p));
        if staged && !keep.contains(&name) {
            match std::fs::remove_file(entry.path()) {
                Ok(()) => println!("cargo:warning=openvino-backend: removed stale {name}"),
                Err(e) => {
                    println!("cargo:warning=openvino-backend: cannot remove stale {name}: {e}")
                }
            }
        }
    }
}

/// Copy the minimal CPU-only OpenVINO shared libs into `$OUT_DIR` (which the
/// build script owns entirely; maturin's out-dir include and the wheel's
/// package dir both need them flat, no subdirectory). pyproject's
/// `include = [{ path = "*", from = "out-dir", to = "readrs/" }]`
/// packs them beside the extension, where the OS loader finds them without
/// search-path configuration. Staging in OUT_DIR instead of the source tree
/// keeps rebuilds clean and the repo free of ~90MB artifacts. Source is
/// `OV_LIB_DIR`: a `pip install openvino==OV_VERSION`'s
/// `.../site-packages/openvino/libs`, or an official archive's runtime dir.
pub(crate) fn stage_ov_libs(target_os: &str, target_arch: &str) {
    println!("cargo:rerun-if-env-changed=OV_LIB_DIR");
    let src = std::env::var("OV_LIB_DIR")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| {
            panic!(
                "openvino-backend needs OV_LIB_DIR pointing at the OpenVINO native libs \
                 (`pip install openvino==<OV_VERSION>`, then `<python>/site-packages/openvino/libs`)"
            )
        });
    let src_canon = std::fs::canonicalize(&src).unwrap_or_else(|_| src.clone());
    let available: Vec<String> = std::fs::read_dir(&src)
        .unwrap_or_else(|e| panic!("openvino-backend: cannot list {}: {e}", src.display()))
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    let patterns = ov_lib_patterns(target_os, target_arch)
        .unwrap_or_else(|| panic!("openvino-backend: unsupported target OS {target_os:?}"));

    // Resolve every filename before touching OUT_DIR: this set drives the
    // stale-file pruning below, and a renamed file (SONAME) must be staged
    // under the name the loader will look for.
    let mut staged: Vec<(String, String)> = Vec::new();
    let mut staged_plugin: Option<String> = None;
    let mut core_name: Option<String> = None;
    for pat in &patterns {
        let Some(source_name) = pick_ov_file(&available, pat.prefix, &src_canon, target_os) else {
            panic!(
                "openvino-backend: nothing matching {:?} in OV_LIB_DIR={} (has: {}); \
                 expected the official OpenVINO runtime libs",
                pat.prefix,
                src.display(),
                available.join(", ")
            );
        };
        let staged_name = recorded_library_name(&src.join(&source_name), target_os)
            .map(|raw| library_basename(&raw).to_string())
            .filter(|n| !n.contains(['/', '\\']))
            .unwrap_or_else(|| source_name.clone());
        if staged_name.contains("cpu_plugin") {
            staged_plugin = Some(staged_name.clone());
        }
        if pat.core {
            core_name = Some(staged_name.clone());
        }
        staged.push((source_name, staged_name));
    }

    let dest = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    std::fs::create_dir_all(&dest).expect("create OV staging dir");
    let mut keep: Vec<String> = staged.iter().map(|(_, to)| to.clone()).collect();
    keep.push("plugins.xml".to_string());
    prune_ov_staging(target_os, &keep);

    for (from_name, to_name) in &staged {
        let from = src.join(from_name);
        let to = dest.join(to_name);
        // Skip unchanged copies so rebuilds stay cheap.
        let fresh = to
            .metadata()
            .map(|m| m.len() != from.metadata().map(|m| m.len()).unwrap_or(u64::MAX))
            .unwrap_or(true);
        if fresh {
            std::fs::copy(&from, &to).unwrap_or_else(|e| {
                panic!("openvino-backend: copy {} failed: {e}", from.display())
            });
            println!("cargo:warning=openvino-backend: staged {to_name}");
        } else {
            println!("cargo:warning=openvino-backend: reused {to_name}");
        }
    }
    stage_plugins_xml(&dest, staged_plugin);

    // Build-time proof that the vendored runtime is new enough for this code:
    // `set_core_properties` calls the non-variadic `ov_core_set_properties`,
    // which only exists from OpenVINO 2026.x.
    if let Some(name) = &core_name {
        verify_core_symbol(&dest.join(name), target_os);
    }
    if target_os == "macos" {
        super::macho::patch_macos_deps(&dest, &staged, target_os);
        super::macho::verify_macos_vendoring(&dest, &staged, target_os);
    }
}

/// Fail the build if the staged C API runtime does not export the
/// non-variadic `ov_core_set_properties` entry point (OpenVINO 2026.x API).
pub(crate) fn verify_core_symbol(path: &Path, target_os: &str) {
    let (args, symbol): (&[&str], &str) = match target_os {
        "linux" => (&["-D", "--defined-only"], "ov_core_set_properties"),
        "macos" => (&["-gU"], "_ov_core_set_properties"),
        // Windows: openvino-sys links the runtime's import lib at build time,
        // which fails already when the symbol is absent.
        _ => return,
    };
    let Ok(out) = Command::new("nm").args(args).arg(path).output() else {
        println!(
            "cargo:warning=openvino-backend: nm unavailable; cannot verify {symbol} in {}",
            path.display()
        );
        return;
    };
    if !out.status.success() {
        println!(
            "cargo:warning=openvino-backend: nm failed on {}; skipping runtime symbol probe",
            path.display()
        );
        return;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let found = text.lines().any(|line| {
        line.split_whitespace()
            .last()
            .map(|sym| sym.split('@').next().unwrap_or(sym) == symbol)
            .unwrap_or(false)
    });
    if !found {
        panic!(
            "openvino-backend: {} does not export {symbol}; the OV_LIB_DIR runtime predates \
             OpenVINO 2026.x, which this build's memory-safe `set_core_properties` requires. \
             Point OV_LIB_DIR at OpenVINO >= 2026.0 (CI pins 2026.4.1).",
            path.display()
        );
    }
    println!(
        "cargo:warning=openvino-backend: verified {symbol} in {}",
        path.display()
    );
}

/// True when `name` is one of the OpenVINO runtime files this build vendors
/// for `target_os` (the staged sibling set).
pub(crate) fn is_vendored_ov_lib(target_os: &str, name: &str) -> bool {
    let Some((common, plugins)) = ov_staging_names(target_os) else {
        return false;
    };
    common
        .iter()
        .chain(plugins.iter())
        .any(|p| name.starts_with(p))
}

/// Write a minimal `plugins.xml` beside the staged libs registering the CPU
/// plugin. Without it, `ov::Core` falls back to `register_compile_time_plugins`,
/// whose baked-in candidate names only resolve when they literally match the
/// filenames (plus CWD luck) — on Linux this yields `Device with "CPU" name is
/// not registered`. With the xml present, `find_plugins_xml` discovers it next
/// to `libopenvino` and registers the absolute plugin path; the `./` prefix
/// resolves relative to the xml dir with no filename mangling on any OS.
/// Already-registered names are skipped, so platforms whose compile-time
/// fallback works (Windows) are unaffected.
pub(crate) fn stage_plugins_xml(dest: &std::path::Path, staged_plugin: Option<String>) {
    let plugin = staged_plugin.unwrap_or_else(|| {
        panic!("openvino-backend: staged no cpu plugin file; cannot write plugins.xml")
    });
    let xml = format!(
        "<ie>\n    <plugins>\n        <plugin name=\"CPU\" location=\"./{plugin}\"/>\n    </plugins>\n</ie>\n"
    );
    let to = dest.join("plugins.xml");
    let same = std::fs::read_to_string(&to).is_ok_and(|s| s == xml);
    if !same {
        std::fs::write(&to, &xml)
            .unwrap_or_else(|e| panic!("openvino-backend: write {} failed: {e}", to.display()));
        println!("cargo:warning=openvino-backend: staged plugins.xml (CPU -> ./{plugin})");
    } else {
        println!("cargo:warning=openvino-backend: reused plugins.xml");
    }
}
