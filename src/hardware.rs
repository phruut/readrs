//! CPU budget discovery. Count only physical cores available to this process,
//! then intersect with any container CPU quota.

/// Ceiling of `n / d` as `usize` (`d > 0`).
#[cfg(any(target_os = "linux", test))]
fn ceil_div(n: u64, d: u64) -> usize {
    (n / d + u64::from(!n.is_multiple_of(d))) as usize
}

/// Parse a cgroup v2 `cpu.max` line (`"<quota> <period>"`, or `"max <period>"`
/// for no limit). A malformed line is treated as no quota.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_cgroup_v2(text: &str) -> Option<usize> {
    let mut fields = text.split_whitespace();
    let quota = fields.next()?;
    let period = fields.next()?;
    if fields.next().is_some() {
        return None;
    }
    if quota == "max" {
        return None;
    }
    let quota: i64 = quota.parse().ok()?;
    let period: u64 = period.parse().ok()?;
    if quota <= 0 || period == 0 {
        return None;
    }
    Some(ceil_div(quota as u64, period).max(1))
}

/// Parse cgroup v1 quota/period files. A non-positive quota or period means
/// no usable limit.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_cgroup_v1(quota: &str, period: &str) -> Option<usize> {
    let quota: i64 = quota.trim().parse().ok()?;
    let period: u64 = period.trim().parse().ok()?;
    if quota <= 0 || period == 0 {
        return None;
    }
    Some(ceil_div(quota as u64, period).max(1))
}

/// Locate the CPU controller in a `/proc/self/cgroup` dump and return
/// `(is_v2, path_without_leading_slash)`. A v1 `cpu:` entry wins over the
/// unified `0::` entry on hybrid hosts.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn proc_cgroup_cpu_path(text: &str) -> Option<(bool, String)> {
    let mut unified = None;
    for line in text.lines() {
        let parts: Vec<&str> = line.splitn(3, ':').collect();
        if parts.len() != 3 {
            continue;
        }
        let controllers = parts[1];
        let path = parts[2].trim().trim_start_matches('/').to_string();
        if controllers.split(',').any(|c| c == "cpu") {
            return Some((false, path));
        }
        if controllers.is_empty() && unified.is_none() {
            unified = Some(path);
        }
    }
    unified.map(|path| (true, path))
}

/// Read a cgroup file under the nested path reported by `/proc/self/cgroup`
/// when it is not at the cgroup root mount.
#[cfg(target_os = "linux")]
fn nested_cgroup_file(filename: &str) -> Option<String> {
    let dump = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let (v2, path) = proc_cgroup_cpu_path(&dump)?;
    let base = if v2 {
        "/sys/fs/cgroup"
    } else {
        "/sys/fs/cgroup/cpu"
    };
    let candidate = if path.is_empty() {
        std::path::Path::new(base).join(filename)
    } else {
        std::path::Path::new(base).join(path).join(filename)
    };
    std::fs::read_to_string(candidate).ok()
}

/// Whole-core CPU quota imposed by cgroup v2 (`cpu.max`) or v1
/// (`cpu.cfs_quota_us` / `cpu.cfs_period_us`), following a nested path when the
/// root file is absent. `None` means no quota or unreadable cgroup files, so
/// affinity/physical cores are used unchanged.
#[cfg(target_os = "linux")]
pub(crate) fn cgroup_cpu_limit() -> Option<usize> {
    let v2 = std::fs::read_to_string("/sys/fs/cgroup/cpu.max")
        .ok()
        .or_else(|| nested_cgroup_file("cpu.max"));
    if let Some(text) = v2 {
        if let Some(limit) = parse_cgroup_v2(&text) {
            return Some(limit);
        }
    }
    let quota = std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        .ok()
        .or_else(|| nested_cgroup_file("cpu.cfs_quota_us"))?;
    let period = std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        .ok()
        .or_else(|| nested_cgroup_file("cpu.cfs_period_us"))?;
    parse_cgroup_v1(&quota, &period)
}

/// Number of processors in a Windows process affinity mask.
#[cfg(any(windows, test))]
fn count_mask_bits(mask: usize) -> usize {
    mask.count_ones() as usize
}

/// Process affinity on Windows via `GetProcessAffinityMask`: the count of
/// allowed processors caps the reported CPU budget, so a process restricted
/// to one bit reports one core. `None` (call failed or empty mask) leaves
/// the host counts unchanged.
#[cfg(windows)]
fn process_affinity_count() -> Option<usize> {
    type Handle = *mut std::ffi::c_void;
    extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn GetProcessAffinityMask(
            process: Handle,
            process_affinity_mask: *mut usize,
            system_affinity_mask: *mut usize,
        ) -> i32;
    }
    let mut mask = 0usize;
    let mut system_mask = 0usize;
    // SAFETY: both out-pointers reference initialized locals and the
    // pseudo-handle from GetCurrentProcess needs no closing.
    let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut mask, &mut system_mask) };
    (ok != 0 && mask != 0).then(|| count_mask_bits(mask))
}

pub fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or_else(|_| num_cpus::get())
        .max(1);
    #[cfg(target_os = "linux")]
    let quota = cgroup_cpu_limit().unwrap_or(usize::MAX);
    #[cfg(windows)]
    let quota = process_affinity_count().unwrap_or(usize::MAX);
    #[cfg(not(any(target_os = "linux", windows)))]
    let quota = usize::MAX;
    #[cfg(target_os = "linux")]
    if let (Ok(status), Ok(cpuinfo)) = (
        std::fs::read_to_string("/proc/thread-self/status")
            .or_else(|_| std::fs::read_to_string("/proc/self/status")),
        std::fs::read_to_string("/proc/cpuinfo"),
    ) {
        if let Some(list) = status
            .lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
        {
            if let Some(count) = allowed_physical(&cpuinfo, list) {
                return count.min(logical).min(quota).max(1);
            }
        }
    }
    num_cpus::get_physical().min(logical).min(quota).max(1)
}

#[cfg(any(target_os = "linux", test))]
fn allowed_physical(cpuinfo: &str, allowed: &str) -> Option<usize> {
    let ranges: Option<Vec<(usize, usize)>> = allowed
        .trim()
        .split(',')
        .map(|v| {
            let (lo, hi) = v.split_once('-').unwrap_or((v, v));
            let (lo, hi) = (lo.parse().ok()?, hi.parse().ok()?);
            (lo <= hi).then_some((lo, hi))
        })
        .collect();
    let ranges = ranges?;
    let mut cores = std::collections::HashSet::new();
    for block in cpuinfo.split("\n\n") {
        let field = |key: &str| {
            block
                .lines()
                .filter_map(|l| l.split_once(':'))
                .find_map(|(k, v)| (k.trim() == key).then_some(v.trim()))
        };
        let Some(cpu) = field("processor").and_then(|v| v.parse::<usize>().ok()) else {
            continue;
        };
        if ranges.iter().any(|&(lo, hi)| (lo..=hi).contains(&cpu)) {
            // Missing topology (e.g. ARM) uses the platform fallback.
            cores.insert((field("physical id")?, field("core id")?));
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_mask_count_counts_allowed_processors() {
        assert_eq!(count_mask_bits(0), 0);
        assert_eq!(count_mask_bits(1), 1);
        assert_eq!(count_mask_bits(0b1010), 2);
        assert_eq!(count_mask_bits(usize::MAX), usize::BITS as usize);
    }

    #[test]
    fn affinity_counts_smt_siblings_once_and_handles_last_block() {
        let info = "processor: 0\nphysical id: 0\ncore id: 0\n\nprocessor: 1\nphysical id: 0\ncore id: 0\n\nprocessor: 2\nphysical id: 0\ncore id: 1";
        assert_eq!(allowed_physical(info, "0-2"), Some(2));
        assert_eq!(allowed_physical(info, "0-1"), Some(1));
        assert_eq!(allowed_physical(info, "1,2"), Some(2));
        assert_eq!(allowed_physical(info, "3-5"), None);
        assert_eq!(allowed_physical(info, "oops"), None);
        assert_eq!(allowed_physical("processor: 0", "0"), None);
    }

    #[test]
    fn cgroup_v2_rounds_up_to_whole_cores() {
        assert_eq!(parse_cgroup_v2("200000 100000\n"), Some(2));
        assert_eq!(parse_cgroup_v2("100000 100000"), Some(1));
        assert_eq!(parse_cgroup_v2("250000 100000"), Some(3));
        assert_eq!(parse_cgroup_v2("1 100000"), Some(1));
    }

    #[test]
    fn cgroup_v2_max_and_malformed_are_unlimited() {
        assert_eq!(parse_cgroup_v2("max 100000"), None);
        assert_eq!(parse_cgroup_v2(""), None);
        assert_eq!(parse_cgroup_v2("200000"), None);
        assert_eq!(parse_cgroup_v2("200000 100000 extra"), None);
        assert_eq!(parse_cgroup_v2("abc 100000"), None);
        assert_eq!(parse_cgroup_v2("200000 0"), None);
        assert_eq!(parse_cgroup_v2("0 100000"), None);
        assert_eq!(parse_cgroup_v2("-1 100000"), None);
    }

    #[test]
    fn cgroup_v1_rounds_up_and_rejects_unlimited() {
        assert_eq!(parse_cgroup_v1("200000", "100000"), Some(2));
        assert_eq!(parse_cgroup_v1("50000", "100000"), Some(1));
        assert_eq!(parse_cgroup_v1("250000\n", "100000\n"), Some(3));
        assert_eq!(parse_cgroup_v1("-1", "100000"), None);
        assert_eq!(parse_cgroup_v1("0", "100000"), None);
        assert_eq!(parse_cgroup_v1("100000", "0"), None);
        assert_eq!(parse_cgroup_v1("abc", "100000"), None);
        assert_eq!(parse_cgroup_v1("100000", "abc"), None);
    }

    #[test]
    fn nested_cgroup_path_prefers_cpu_controller() {
        assert_eq!(
            proc_cgroup_cpu_path("0::/\n4:cpu:/docker/abc\n"),
            Some((false, "docker/abc".to_string()))
        );
        assert_eq!(
            proc_cgroup_cpu_path("0::/user.slice\n"),
            Some((true, "user.slice".to_string()))
        );
        assert_eq!(proc_cgroup_cpu_path("0::/\n"), Some((true, String::new())));
        assert_eq!(proc_cgroup_cpu_path("4:memory:/x\n"), None);
        assert_eq!(proc_cgroup_cpu_path("garbage"), None);
    }
}
