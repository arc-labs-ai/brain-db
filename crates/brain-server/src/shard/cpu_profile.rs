//! CPU sampling for one Linux shard executor.

use std::collections::HashMap;
use std::io;
use std::time::Instant;

use perf_event_open::config::{Cpu, Opts, Priv, Proc, SampleFormat, SampleOn};
use perf_event_open::count::Counter;
use perf_event_open::event::sw::Software;
use perf_event_open::sample::record::{Priv as SamplePrivilege, Record};
use perf_event_open::sample::Sampler;
use serde::Serialize;

const SAMPLE_PERIOD_NS: u64 = 10_000_000;
const MAX_SAMPLES: u32 = 1024;
// Eight data pages hold 1,024 sixteen-byte instruction-pointer records
// with room for auxiliary perf records even on 4 KiB pages.
const RING_PAGE_EXPONENT: u8 = 3;
const MAX_SYMBOL_BYTES: usize = 512;

#[derive(Debug, thiserror::Error)]
pub enum CpuProfileError {
    #[error("shard executor is unavailable for profiling")]
    ShardUnavailable,
    #[error("opening the shard's perf counter failed: {0}")]
    Open(#[source] io::Error),
    #[error("mapping the perf ring buffer failed: {0}")]
    Map(#[source] io::Error),
    #[error("enabling the perf counter failed: {0}")]
    Enable(#[source] io::Error),
    #[error("disabling the perf counter failed: {0}")]
    Disable(#[source] io::Error),
    #[error("perf ring buffer already has a reader")]
    Read,
}

impl CpuProfileError {
    pub fn is_unavailable(&self) -> bool {
        match self {
            Self::ShardUnavailable => true,
            Self::Open(error) | Self::Map(error) | Self::Enable(error) | Self::Disable(error) => {
                matches!(
                    error.kind(),
                    io::ErrorKind::PermissionDenied | io::ErrorKind::Unsupported
                )
            }
            Self::Read => false,
        }
    }
}

/// A disabled counter attached to its opening thread.
pub struct PendingCpuProfile(Counter);

/// Owns the counter and its ring buffer. Dropping the capture closes the
/// event and releases its sampling buffer.
pub struct ActiveCpuProfile {
    counter: Counter,
    sampler: Sampler,
    started_at: Instant,
}

/// Flat userspace CPU profile. Each collected sample belongs to one
/// symbol or contributes to the unresolved count.
#[derive(Serialize)]
pub struct CpuProfile {
    duration_ms: u128,
    sample_period_ns: u64,
    collected_samples: u64,
    unresolved_samples: u64,
    lost_samples: u64,
    sample_limit_reached: bool,
    hotspots: Vec<Hotspot>,
}

#[derive(Serialize)]
struct Hotspot {
    symbol: String,
    samples: u64,
}

pub fn open_current_thread() -> Result<PendingCpuProfile, CpuProfileError> {
    let opts = Opts {
        exclude: Priv {
            kernel: true,
            hv: true,
            guest: true,
            ..Priv::default()
        },
        sample_on: SampleOn::Count(SAMPLE_PERIOD_NS),
        sample_format: SampleFormat {
            code_addr: true,
            ..SampleFormat::default()
        },
        ..Opts::default()
    };
    Counter::new(Software::TaskClock, (Proc::CURRENT, Cpu::ALL), opts)
        .map(PendingCpuProfile)
        .map_err(CpuProfileError::Open)
}

impl PendingCpuProfile {
    /// Maps and enables the event. Run on a blocking worker.
    pub fn start(self) -> Result<ActiveCpuProfile, CpuProfileError> {
        let sampler = self
            .0
            .sampler(RING_PAGE_EXPONENT)
            .map_err(CpuProfileError::Map)?;
        let started_at = Instant::now();
        sampler
            .enable_counter_with(MAX_SAMPLES)
            .map_err(CpuProfileError::Enable)?;
        Ok(ActiveCpuProfile {
            counter: self.0,
            sampler,
            started_at,
        })
    }
}

impl ActiveCpuProfile {
    /// Stops sampling before draining records and resolving symbols.
    /// Run on a blocking worker.
    pub fn finish(self) -> Result<CpuProfile, CpuProfileError> {
        self.counter.disable().map_err(CpuProfileError::Disable)?;
        let duration_ms = self.started_at.elapsed().as_millis();
        let mut addresses = HashMap::new();
        let mut collected_samples = 0_u64;
        let mut unresolved_samples = 0_u64;
        let mut lost_samples = 0_u64;
        for (privilege, record) in self.sampler.iter().ok_or(CpuProfileError::Read)? {
            match record {
                Record::Sample(sample) => {
                    collected_samples += 1;
                    match sample.code_addr {
                        Some((ip, _)) if privilege == SamplePrivilege::User => {
                            *addresses.entry(ip).or_insert(0_u64) += 1;
                        }
                        _ => unresolved_samples += 1,
                    }
                }
                Record::LostRecords(lost) => {
                    lost_samples = lost_samples.saturating_add(lost.lost_records);
                }
                Record::LostSamples(lost) => {
                    lost_samples = lost_samples.saturating_add(lost.lost_samples);
                }
                _ => {}
            }
        }
        drop(self);

        let mut symbols = HashMap::new();
        for (ip, count) in addresses {
            if let Some(symbol) = resolve_symbol(ip) {
                *symbols.entry(symbol).or_insert(0_u64) += count;
            } else {
                unresolved_samples += count;
            }
        }
        if !symbols.is_empty() || unresolved_samples > 0 {
            backtrace::clear_symbol_cache();
        }
        let mut hotspots: Vec<_> = symbols
            .into_iter()
            .map(|(symbol, samples)| Hotspot { symbol, samples })
            .collect();
        hotspots.sort_unstable_by(|a, b| b.samples.cmp(&a.samples).then(a.symbol.cmp(&b.symbol)));

        Ok(CpuProfile {
            duration_ms,
            sample_period_ns: SAMPLE_PERIOD_NS,
            collected_samples,
            unresolved_samples,
            lost_samples,
            sample_limit_reached: collected_samples.saturating_add(lost_samples)
                >= u64::from(MAX_SAMPLES),
            hotspots,
        })
    }
}

fn resolve_symbol(ip: u64) -> Option<String> {
    // backtrace::resolve backs up one byte from a call's return address.
    // A sampled instruction pointer already names the instruction.
    let addr = usize::try_from(ip).ok()?.checked_add(1)?;
    let mut name = None;
    backtrace::resolve(addr as *mut std::ffi::c_void, |symbol| {
        if name.is_none() {
            name = symbol.name().map(|name| {
                let mut name = name.to_string();
                name.truncate(name.floor_char_boundary(MAX_SYMBOL_BYTES));
                name
            });
        }
    });
    name
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, thread, time::Duration};

    #[inline(never)]
    fn profile_test_workload() {
        let until = Instant::now() + Duration::from_millis(350);
        let mut value = black_box(1_u64);
        while Instant::now() < until {
            // Keep the sampled loop in this symbol in debug builds.
            let mut remaining = 65_536;
            while remaining > 0 {
                value ^= value << 13;
                value ^= value >> 7;
                value ^= value << 17;
                remaining -= 1;
            }
        }
        black_box(value);
    }

    #[test]
    fn profiler_samples_the_opening_thread() {
        let pending = match open_current_thread() {
            Ok(pending) => pending,
            Err(error) if error.is_unavailable() => {
                eprintln!("kernel refused CPU profiling: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        let active = thread::spawn(|| pending.start()).join().unwrap().unwrap();
        profile_test_workload();
        let profile = thread::spawn(|| active.finish()).join().unwrap().unwrap();
        assert!(profile.collected_samples > 0);
        assert_eq!(profile.lost_samples, 0);
        assert!(!profile.sample_limit_reached);
        assert!(profile
            .hotspots
            .iter()
            .any(|entry| entry.symbol.contains("profile_test_workload")));
        assert_eq!(
            profile.collected_samples,
            profile.unresolved_samples + profile.hotspots.iter().map(|e| e.samples).sum::<u64>()
        );
    }

    #[test]
    fn permission_denial_is_an_unavailable_profiler() {
        let error = CpuProfileError::Open(io::ErrorKind::PermissionDenied.into());
        assert!(error.is_unavailable());
    }
}
