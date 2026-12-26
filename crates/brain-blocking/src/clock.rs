//! The CPU clocks a pool measures its jobs and the process with.

use std::time::Duration;

/// CPU time the calling thread has run, or zero when the clock is unreadable.
#[must_use]
pub fn thread_cpu() -> Duration {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is a valid, writable timespec for the duration of the
    // call, and CLOCK_THREAD_CPUTIME_ID names the calling thread's clock.
    let read = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut now) };
    if read != 0 {
        return Duration::ZERO;
    }
    timespec(&now)
}

/// User and system CPU time every thread of this process has run, or zero
/// when it is unreadable.
#[must_use]
pub fn process_cpu() -> Duration {
    // SAFETY: rusage is plain old data, for which all-zero bytes are a valid
    // value.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid, writable rusage for the duration of the
    // call.
    let read = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    if read != 0 {
        return Duration::ZERO;
    }
    timeval(&usage.ru_utime) + timeval(&usage.ru_stime)
}

fn timespec(t: &libc::timespec) -> Duration {
    Duration::new(
        u64::try_from(t.tv_sec).unwrap_or(0),
        u32::try_from(t.tv_nsec).unwrap_or(0),
    )
}

fn timeval(t: &libc::timeval) -> Duration {
    Duration::from_secs(u64::try_from(t.tv_sec).unwrap_or(0))
        + Duration::from_micros(u64::try_from(t.tv_usec).unwrap_or(0))
}
