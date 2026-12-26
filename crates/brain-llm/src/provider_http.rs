//! The runtime provider HTTP runs on, and how a provider's answer to that
//! HTTP asks for a wait.
//!
//! `reqwest` is hyper-based, and `tokio::time::timeout` needs a timer. Both
//! panic with "there is no reactor running, must be called from the context of
//! a Tokio 1.x runtime" unless polled inside a Tokio runtime. A provider's
//! `complete()` is awaited from the LLM extractor tier and the HyPE generator,
//! which run on a **glommio** shard executor, so there is no such runtime at
//! the call site.
//!
//! A namespace with no stored credential never reaches this far: resolution
//! answers `Missing` and the write degrades before any provider client is
//! built. The first namespace to register a key is therefore the first to
//! exercise this path, which is why it carries every extraction and HyPE
//! generation on the shard rather than a trickle.
//!
//! Multi-threaded rather than current-thread on purpose: a current-thread
//! runtime only advances inside `block_on`, and nothing here calls that, so
//! work spawned onto it from a glommio thread would never run.
//!
//! Built once and leaked for the process lifetime. Dropping a Tokio runtime
//! blocks on its workers and panics if done from async context; a client
//! dropped on a shard thread would hit exactly that.
//!
//! How wide it is belongs to the machine, not to this file —
//! `brain_core::bounds` resolves this tier's width alongside the shard
//! executors, the connection runtime and the glommio-to-tokio bridge, and
//! refuses to start a process whose tiers together exceed its cores while any
//! tier is above its floor.

use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::task::JoinHandle;
use tokio::time::{self, Instant};

use crate::error::LlmError;

/// The longest a provider response may go without a byte before its call
/// fails: every chat provider reads its response under this bound.
pub const PROVIDER_READ_IDLE: Duration = Duration::from_secs(150);

/// Bounds one transport read while the caller's deadline bounds the call.
#[derive(Clone, Copy)]
pub struct ReadIdle(Duration);

impl ReadIdle {
    pub const fn new(timeout: Duration) -> Self {
        Self(timeout)
    }

    pub const fn duration(self) -> Duration {
        self.0
    }

    pub async fn read<T>(
        self,
        future: impl std::future::Future<Output = Result<T, reqwest::Error>>,
    ) -> Result<T, LlmError> {
        time::timeout(self.0, future)
            .await
            .map_err(|_| LlmError::Timeout)?
            .map_err(|error| {
                if error.is_timeout() {
                    LlmError::Timeout
                } else {
                    error.into()
                }
            })
    }

    pub async fn body(
        self,
        response: reqwest::Response,
        limit: usize,
    ) -> Result<Vec<u8>, LlmError> {
        self.observed_body(response, limit, None).await
    }

    pub async fn observed_body(
        self,
        mut response: reqwest::Response,
        limit: usize,
        observation: Option<&crate::client::ProviderCallDiagnostics>,
    ) -> Result<Vec<u8>, LlmError> {
        let mut body = Vec::new();
        while let Some(chunk) = self.read(response.chunk()).await? {
            if let Some(observation) = observation {
                observation.observe_body_bytes(chunk.len());
            }
            if chunk.len() > limit - body.len() {
                return Err(LlmError::OutputDecodeFailed {
                    reason: "provider response exceeded the body limit".into(),
                });
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }
}

pub fn transient_http_status(status: u16) -> bool {
    matches!(status, 408 | 409 | 429 | 500 | 502 | 503 | 504 | 529)
}

/// The wait before resend number `retry`, counted from zero: the provider's
/// own `Retry-After` when that is longer, else exponential backoff with equal
/// jitter from `base` — half of `base · 2^retry` plus a uniform draw from the
/// other half (M. Brooker, "Exponential Backoff And Jitter", AWS Architecture
/// Blog, 2015). `base` is the provider's own pace: its measured call latency,
/// or the failed attempt's duration when that is longer. Whether the resend
/// is sent at all is the caller's deadline's decision, not a count.
pub fn retry_delay(
    retry: u32,
    retry_after_ms: u64,
    base: Duration,
    jitter: &std::collections::hash_map::RandomState,
) -> Duration {
    use std::hash::BuildHasher;

    let ceiling = base.saturating_mul(1u32.checked_shl(retry).unwrap_or(u32::MAX));
    let half = ceiling / 2;
    let spread = u64::try_from(half.as_nanos()).unwrap_or(u64::MAX);
    let drawn = Duration::from_nanos(jitter.hash_one(retry) % spread.saturating_add(1));
    half.saturating_add(drawn)
        .max(Duration::from_millis(retry_after_ms))
}

/// Run schema compilation and validation off the network workers. Running
/// work holds its permit until it exits, even when the call is cancelled.
pub async fn run_schema_work<T: Send + 'static>(
    job: impl FnOnce() -> Result<T, LlmError> + Send + 'static,
) -> Result<T, LlmError> {
    static SLOTS: OnceLock<Arc<tokio::sync::Semaphore>> = OnceLock::new();
    let slots = SLOTS.get_or_init(|| {
        Arc::new(tokio::sync::Semaphore::new(
            brain_core::bounds::active().provider_worker_threads,
        ))
    });
    let permit = Arc::clone(slots)
        .acquire_owned()
        .await
        .map_err(|_| LlmError::ProviderRuntimeUnavailable)?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        job()
    })
    .await
    .map_err(|error| LlmError::RequestTaskFailed {
        reason: format!("provider schema task failed: {error}"),
    })?
}

/// The process-wide runtime for provider HTTP, or `None` when it could not be
/// built. The outcome is cached for the process lifetime, failure included:
/// once this answers `None`, it answers `None` for every later call in the
/// process, which is why callers treat that as permanent rather than
/// retryable.
fn provider_runtime() -> Option<&'static tokio::runtime::Runtime> {
    static RUNTIME: OnceLock<Option<tokio::runtime::Runtime>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            // This is the width the resolved sizing table carries for this
            // tier; the runtime is built at it on the first provider call in
            // the process.
            let worker_threads = brain_core::bounds::active().provider_worker_threads;
            match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(worker_threads)
                .thread_name("brain-llm-provider")
                .enable_all()
                .build()
            {
                Ok(rt) => {
                    tracing::info!(
                        target: "brain_llm::providers",
                        worker_threads,
                        "provider HTTP runtime started",
                    );
                    Some(rt)
                }
                Err(e) => {
                    tracing::error!(
                        target: "brain_llm::providers",
                        error = %e,
                        "could not build the provider runtime; LLM completions are disabled",
                    );
                    None
                }
            }
        })
        .as_ref()
}

struct ProviderTask<T>(JoinHandle<T>);

impl<T> Drop for ProviderTask<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Run `fut` on [`provider_runtime`] and await it from the caller's executor.
///
/// One deadline covers runtime scheduling, admission, retries, and body reads.
/// Expiry drops the request future on the provider runtime. Dropping the
/// caller's future cancels the task and releases its resources on that runtime.
/// Only the finished, owned response may cross back to the caller.
///
/// The caller's executor may be a glommio shard thread with no Tokio reactor.
/// `on_timeout` runs when the deadline passes, `on_unavailable` runs when
/// there is no provider runtime, and `on_join_failure` runs when the task
/// panics. A provider fault surfaces as an error and leaves the shard running.
pub async fn run_on_provider_runtime<T, E, F>(
    timeout: Duration,
    fut: F,
    on_timeout: impl FnOnce() -> E + Send + 'static,
    on_unavailable: impl FnOnce() -> E,
    on_join_failure: impl FnOnce(tokio::task::JoinError) -> E,
) -> Result<T, E>
where
    F: std::future::Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
{
    let deadline = Instant::now().checked_add(timeout);
    let Some(runtime) = provider_runtime() else {
        return Err(on_unavailable());
    };
    let mut task = ProviderTask(runtime.spawn(async move {
        let Some(deadline) = deadline else {
            return fut.await;
        };
        if deadline <= Instant::now() {
            return Err(on_timeout());
        }
        tokio::select! {
            biased;
            _ = time::sleep_until(deadline) => Err(on_timeout()),
            result = fut => result,
        }
    }));
    match (&mut task.0).await {
        Ok(result) => result,
        Err(e) => Err(on_join_failure(e)),
    }
}

/// The wait a provider asked for in its `retry-after` header, in
/// milliseconds.
///
/// The header carries either a delay in seconds or an HTTP-date. A delay is
/// whole or fractional seconds. A date is any of the three HTTP-date forms
/// (IMF-fixdate, RFC 850, asctime), all in UTC, and answers the time left until
/// it, measured on this host's clock; a date already passed answers 0. An
/// absent or unparseable header answers 0.
pub fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> u64 {
    headers
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(|s| retry_after_ms(s, SystemTime::now()))
        .unwrap_or(0)
}

/// The wait one `retry-after` value asks for, in milliseconds, as seen at
/// `now`. An unparseable value answers 0.
pub fn retry_after_ms(value: &str, now: SystemTime) -> u64 {
    let value = value.trim();
    if let Some(ms) = delay_ms(value) {
        return ms;
    }
    let Ok(now) = now.duration_since(UNIX_EPOCH) else {
        return 0;
    };
    let Some(at) = http_date_unix_secs(value, now.as_secs()) else {
        return 0;
    };
    let wait_ms = i128::from(at) * 1000 - i128::try_from(now.as_millis()).unwrap_or(i128::MAX);
    u64::try_from(wait_ms.max(0)).unwrap_or(u64::MAX)
}

/// A delay in seconds, digits with at most one decimal point, as milliseconds.
/// Saturates at `u64::MAX`.
fn delay_ms(value: &str) -> Option<u64> {
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    if whole.is_empty() || !digits(whole) || !digits(fraction) {
        return None;
    }
    let secs: f64 = value.parse().ok()?;
    Some((secs * 1000.0) as u64)
}

const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const DAY_NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const DAY_NAMES_LONG: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// An HTTP-date as seconds since the Unix epoch, or `None` when `value` is not
/// one. A two-digit RFC 850 year more than 50 years after the year of
/// `now_secs` names the most recent past year with the same last two digits.
fn http_date_unix_secs(value: &str, now_secs: u64) -> Option<i64> {
    let parts: Vec<&str> = value.split(' ').collect();
    let (year, month, day, time) = match parts.as_slice() {
        // IMF-fixdate: `Sun, 06 Nov 1994 08:49:37 GMT`
        [name, day, month, year, time, "GMT"] => {
            let name = name.strip_suffix(',')?;
            if !DAY_NAMES.contains(&name) || day.len() != 2 || year.len() != 4 {
                return None;
            }
            (number(year)?, month_number(month)?, number(day)?, *time)
        }
        // RFC 850: `Sunday, 06-Nov-94 08:49:37 GMT`
        [name, date, time, "GMT"] => {
            let name = name.strip_suffix(',')?;
            if !DAY_NAMES_LONG.contains(&name) {
                return None;
            }
            let mut fields = date.split('-');
            let (day, month, yy) = (fields.next()?, fields.next()?, fields.next()?);
            if fields.next().is_some() || day.len() != 2 || yy.len() != 2 {
                return None;
            }
            let (now_year, _, _) = civil_from_days(i64::try_from(now_secs / 86_400).ok()?);
            let mut year = now_year - now_year.rem_euclid(100) + number(yy)?;
            if year > now_year + 50 {
                year -= 100;
            }
            (year, month_number(month)?, number(day)?, *time)
        }
        // asctime: `Sun Nov  6 08:49:37 1994`, a one-digit day padded by a space
        [name, month, "", day, time, year] if day.len() == 1 => {
            asctime_fields(name, month, day, time, year)?
        }
        [name, month, day, time, year] if day.len() == 2 => {
            asctime_fields(name, month, day, time, year)?
        }
        _ => return None,
    };
    let mut clock = time.split(':');
    let (hour, minute, second) = (clock.next()?, clock.next()?, clock.next()?);
    if clock.next().is_some() || [hour, minute, second].iter().any(|f| f.len() != 2) {
        return None;
    }
    let (hour, minute, second) = (number(hour)?, number(minute)?, number(second)?);
    if !(1..=days_in_month(year, month)).contains(&day) || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let days = days_from_civil(year, month, day);
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

fn asctime_fields<'a>(
    name: &str,
    month: &str,
    day: &str,
    time: &'a str,
    year: &str,
) -> Option<(i64, i64, i64, &'a str)> {
    if !DAY_NAMES.contains(&name) || year.len() != 4 {
        return None;
    }
    Some((number(year)?, month_number(month)?, number(day)?, time))
}

/// A field of ASCII digits only, so no sign or space is accepted.
fn number(field: &str) -> Option<i64> {
    if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    field.parse().ok()
}

fn month_number(name: &str) -> Option<i64> {
    let index = MONTHS.iter().position(|m| *m == name)?;
    i64::try_from(index).ok().map(|i| i + 1)
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// An RFC 3339 timestamp (`2026-12-22T10:15:30Z`,
/// `2026-12-22T10:15:30.250+05:30`) as milliseconds since the Unix epoch, or
/// `None` when `value` is not one.
pub fn rfc3339_unix_ms(value: &str) -> Option<i64> {
    let value = value.trim();
    let bytes = value.as_bytes();
    if bytes.len() < 20 || !matches!(bytes[10], b'T' | b't' | b' ') {
        return None;
    }
    let field = |range: std::ops::Range<usize>| -> Option<i64> {
        let text = value.get(range)?;
        text.bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| text.parse().ok())
            .flatten()
    };
    if bytes[4] != b'-' || bytes[7] != b'-' || bytes[13] != b':' || bytes[16] != b':' {
        return None;
    }
    let (year, month, day) = (field(0..4)?, field(5..7)?, field(8..10)?);
    let (hour, minute, second) = (field(11..13)?, field(14..16)?, field(17..19)?);
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let mut rest = &value[19..];
    let mut millis = 0;
    if let Some(fraction) = rest.strip_prefix('.') {
        let digits = fraction.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            return None;
        }
        let kept = &fraction[..digits.min(3)];
        millis = kept.parse::<i64>().ok()? * 10_i64.pow(3 - kept.len() as u32);
        rest = &fraction[digits..];
    }
    let offset_secs = match rest.as_bytes() {
        [b'Z' | b'z'] => 0,
        [sign @ (b'+' | b'-'), _, _, b':', _, _] => {
            let hours: i64 = rest.get(1..3)?.parse().ok()?;
            let minutes: i64 = rest.get(4..6)?.parse().ok()?;
            if hours > 23 || minutes > 59 {
                return None;
            }
            let offset = hours * 3_600 + minutes * 60;
            if *sign == b'+' {
                offset
            } else {
                -offset
            }
        }
        _ => return None,
    };
    let secs = days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second
        - offset_secs;
    Some(secs * 1_000 + millis)
}

/// Days from 1970-01-01 to a proleptic Gregorian date.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month_from_march = (month + 9) % 12;
    let day_of_year = (153 * month_from_march + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// The proleptic Gregorian `(year, month, day)` a count of days from
/// 1970-01-01 falls on.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 {
        month_from_march + 3
    } else {
        month_from_march - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dropping_the_caller_cancels_the_provider_task() {
        let (started, wait_for_start) = tokio::sync::oneshot::channel();
        let (held, wait_for_drop) = tokio::sync::oneshot::channel::<()>();
        let caller = tokio::spawn(run_on_provider_runtime(
            Duration::from_secs(30),
            async move {
                let _held = held;
                started.send(()).expect("caller waiting for start");
                std::future::pending::<Result<(), ()>>().await
            },
            || (),
            || (),
            |_| (),
        ));

        time::timeout(Duration::from_secs(2), wait_for_start)
            .await
            .expect("provider task starts")
            .expect("provider signaled start");
        caller.abort();
        let dropped = time::timeout(Duration::from_secs(2), wait_for_drop)
            .await
            .expect("provider resources released on cancellation");
        assert!(dropped.is_err());
    }

    #[test]
    fn the_runtime_is_built_at_the_size_the_machine_was_given() {
        // The decision and the thing built must be the same number: this is
        // what makes the sizing observable on a real machine, including inside
        // a cgroup with fewer cpus than the host.
        let Some(runtime) = provider_runtime() else {
            // Preserved behaviour: a runtime that will not build disables
            // completions rather than failing the process.
            return;
        };
        assert_eq!(
            runtime.metrics().num_workers(),
            brain_core::bounds::active().provider_worker_threads
        );
    }

    #[test]
    fn parse_retry_after_integer_seconds_to_ms() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "3".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), 3_000);
    }

    #[test]
    fn parse_retry_after_fractional_seconds_to_ms() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "2.5".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), 2_500);
    }

    #[test]
    fn parse_retry_after_absent_returns_zero() {
        let headers = reqwest::header::HeaderMap::new();
        assert_eq!(parse_retry_after(&headers), 0);
    }

    #[test]
    fn parse_retry_after_reads_a_date_from_the_header() {
        let at = SystemTime::now() + Duration::from_secs(3_600);
        let secs = at.duration_since(UNIX_EPOCH).unwrap().as_secs();
        let (year, month, day) = civil_from_days(i64::try_from(secs / 86_400).unwrap());
        let of_day = secs % 86_400;
        let value = format!(
            "Mon, {day:02} {} {year} {:02}:{:02}:{:02} GMT",
            MONTHS[usize::try_from(month - 1).unwrap()],
            of_day / 3_600,
            of_day / 60 % 60,
            of_day % 60,
        );
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", value.parse().unwrap());
        let ms = parse_retry_after(&headers);
        assert!(
            (3_598_000..=3_600_000).contains(&ms),
            "{value} answered {ms}"
        );
    }

    /// 1994-11-06T08:49:37Z, the instant every RFC 9110 example names.
    const RFC_EXAMPLE_SECS: u64 = 784_111_777;

    fn at(secs: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(secs)
    }

    #[test]
    fn all_three_http_date_forms_name_the_same_instant() {
        let now = at(RFC_EXAMPLE_SECS - 90);
        for value in [
            "Sun, 06 Nov 1994 08:49:37 GMT",
            "Sunday, 06-Nov-94 08:49:37 GMT",
            "Sun Nov  6 08:49:37 1994",
        ] {
            assert_eq!(retry_after_ms(value, now), 90_000, "{value}");
        }
    }

    #[test]
    fn a_date_is_measured_to_the_millisecond_of_now() {
        let now = at(RFC_EXAMPLE_SECS) - Duration::from_millis(1_250);
        assert_eq!(retry_after_ms("Sun, 06 Nov 1994 08:49:37 GMT", now), 1_250);
    }

    #[test]
    fn a_date_already_passed_answers_zero() {
        let now = at(RFC_EXAMPLE_SECS + 1);
        assert_eq!(retry_after_ms("Sun, 06 Nov 1994 08:49:37 GMT", now), 0);
    }

    #[test]
    fn an_rfc_850_year_more_than_fifty_years_ahead_is_in_the_past_century() {
        // In 2026, `94` is 2094, more than 50 years ahead, so it names 1994.
        let mid_2026 = 1_782_864_000;
        assert_eq!(
            http_date_unix_secs("Sunday, 06-Nov-94 08:49:37 GMT", mid_2026),
            Some(784_111_777)
        );
        // `30` is 2030, within 50 years, so it stays in this century.
        assert_eq!(
            http_date_unix_secs("Monday, 01-Jan-30 00:00:00 GMT", mid_2026),
            Some(1_893_456_000)
        );
    }

    #[test]
    fn a_leap_day_is_a_date_only_in_a_leap_year() {
        assert_eq!(
            http_date_unix_secs("Thu, 29 Feb 2024 00:00:00 GMT", 0),
            Some(1_709_164_800)
        );
        assert_eq!(
            http_date_unix_secs("Thu, 29 Feb 2023 00:00:00 GMT", 0),
            None
        );
    }

    #[test]
    fn values_outside_the_grammar_answer_zero() {
        let now = at(RFC_EXAMPLE_SECS - 90);
        for value in [
            "",
            "soon",
            "-5",
            "+5",
            "inf",
            "NaN",
            "1e3",
            ".5",
            "1.2.3",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 6 Nov 1994 08:49:37 GMT",
            "sun, 06 Nov 1994 08:49:37 GMT",
            "Sun, 06 nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 24:00:00 GMT",
            "Sun, 31 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 8:49:37 GMT",
            "Sun, 06 Nov 1994 08:49:37 GMT extra",
            "Sun 06 Nov 1994 08:49:37 GMT",
            "Sun, 06-Nov-94 08:49:37 GMT",
            "Sun Nov 6 08:49:37 1994",
        ] {
            assert_eq!(retry_after_ms(value, now), 0, "{value:?}");
        }
    }

    /// An Anthropic attempt is never resent for 501 or 505, which describe the
    /// request rather than the server; 500, 502, 503 and 504 are resent.
    #[test]
    fn an_anthropic_attempt_is_not_resent_for_a_status_that_describes_the_request() {
        use brain_core::provider_status::ProviderRefusal;

        for status in [500, 502, 503, 504] {
            assert!(transient_http_status(status), "{status}");
        }
        for status in [501, 505] {
            assert_eq!(
                ProviderRefusal::of(status),
                Some(ProviderRefusal::Permanent)
            );
            assert!(!transient_http_status(status), "{status}");
        }
    }
}
