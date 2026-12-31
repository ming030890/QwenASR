//! CPU core affinity detection and pinning for Linux / Android.

use std::sync::OnceLock;

static PERF_CORES: OnceLock<Vec<usize>> = OnceLock::new();
static SINGLE_FAST_CLUSTER: OnceLock<Vec<usize>> = OnceLock::new();

#[cfg(any(target_os = "android", target_os = "linux"))]
fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|p| !p.is_empty())
    {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
            if b >= a && b - a <= 1024 {
                out.extend(a..=b);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Returns the highest-frequency single cpufreq policy cluster with at least 2 cores.
///
/// On heterogeneous Android ARM64 SoCs (e.g. 2+6 Snapdragon 8 Elite or 1+3+4 DynamIQ),
/// pinning a parallel spin-pool to cores that all share a single cpufreq clock domain
/// (`related_cpus`) avoids cross-cluster frequency drops and enables `tinyasr::par`'s
/// `one_clock()` adaptive wake-time spinning (14-17% fewer cycles at equal or lower latency).
/// Falls back to `get_performance_cores()` when sysfs is unavailable.
#[cfg(any(target_os = "android", target_os = "linux"))]
pub fn get_single_fastest_cluster() -> &'static [usize] {
    SINGLE_FAST_CLUSTER.get_or_init(|| {
        let num_cpus = crate::kernels::get_num_cpus();
        let mut clusters: Vec<(u64, Vec<usize>)> = Vec::new();

        for cpu in 0..num_cpus {
            let freq_path = format!(
                "/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq",
                cpu
            );
            let rel_path = format!(
                "/sys/devices/system/cpu/cpu{}/cpufreq/related_cpus",
                cpu
            );
            let Ok(freq_s) = std::fs::read_to_string(&freq_path) else {
                continue;
            };
            let Ok(freq) = freq_s.trim().parse::<u64>() else {
                continue;
            };
            let cpus = std::fs::read_to_string(&rel_path)
                .map(|s| parse_cpu_list(&s))
                .unwrap_or_default();
            if cpus.len() >= 2 && !clusters.iter().any(|(_, c)| *c == cpus) {
                clusters.push((freq, cpus));
            }
        }

        // Prefer the highest-frequency cluster with >= 2 cores (e.g. 2 prime cores or 3-4 big cores).
        if let Some((_, best)) = clusters
            .into_iter()
            .max_by_key(|(freq, cpus)| (*freq, cpus.len()))
        {
            return best;
        }

        get_performance_cores().to_vec()
    })
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
pub fn get_single_fastest_cluster() -> &'static [usize] {
    SINGLE_FAST_CLUSTER.get_or_init(|| get_performance_cores().to_vec())
}

#[cfg(any(target_os = "android", target_os = "linux"))]
pub fn get_performance_cores() -> &'static [usize] {
    PERF_CORES.get_or_init(|| {
        let mut core_freqs: Vec<(usize, u64)> = Vec::new();
        let num_cpus = crate::kernels::get_num_cpus();

        for cpu in 0..num_cpus {
            let path = format!(
                "/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq",
                cpu
            );
            if let Ok(content) = std::fs::read_to_string(&path) {
                if let Ok(freq) = content.trim().parse::<u64>() {
                    core_freqs.push((cpu, freq));
                }
            }
        }

        if core_freqs.len() >= 4 {
            let min_freq = core_freqs.iter().map(|(_, f)| *f).min().unwrap_or(0);
            let max_freq = core_freqs.iter().map(|(_, f)| *f).max().unwrap_or(0);

            // If heterogeneous (big.LITTLE / DynamIQ cluster):
            if max_freq > min_freq {
                let perf_cores: Vec<usize> = core_freqs
                    .iter()
                    .filter(|(_, f)| *f > min_freq)
                    .map(|(c, _)| *c)
                    .collect();
                if !perf_cores.is_empty() {
                    return perf_cores;
                }
            }
        }

        // Fallback heuristic for 8-core ARM SoCs if sysfs is inaccessible:
        // Cores 0..2 are typically little cores; cores 2..8 are performance cores.
        if num_cpus >= 8 {
            return (2..num_cpus).collect();
        }

        (0..num_cpus).collect()
    })
}

#[cfg(any(target_os = "android", target_os = "linux"))]
pub fn pin_current_thread_to_cores(cores: &[usize]) -> bool {
    if cores.is_empty() {
        return false;
    }

    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &cpu in cores {
            if cpu < 1024 {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        let ret = libc::sched_setaffinity(
            0,
            std::mem::size_of::<libc::cpu_set_t>(),
            &set as *const libc::cpu_set_t,
        );
        ret == 0
    }
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
pub fn get_performance_cores() -> &'static [usize] {
    PERF_CORES.get_or_init(|| (0..crate::kernels::get_num_cpus()).collect())
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
pub fn pin_current_thread_to_cores(_cores: &[usize]) -> bool {
    true
}

thread_local! {
    static IS_PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ensures the calling thread is pinned away from efficiency (LITTLE) cores.
pub fn ensure_current_thread_pinned() {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        IS_PINNED.with(|pinned| {
            if !pinned.get() {
                let cores = get_performance_cores();
                pin_current_thread_to_cores(cores);
                pinned.set(true);
            }
        });
    }
}

/// Pins the calling thread to a single highest-frequency cpufreq cluster (>= 2 cores)
/// so worker threads spawned from it share one clock domain (`one_clock()`).
pub fn pin_current_thread_to_fastest_cluster() {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        let cores = get_single_fastest_cluster();
        if pin_current_thread_to_cores(cores) {
            IS_PINNED.with(|pinned| pinned.set(true));
        }
    }
}
