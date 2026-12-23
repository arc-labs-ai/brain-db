//! The said-at window of a recall: the spans of time the asked-about
//! memories were said in.
//!
//! A window comes from the request or from the cue, never both. A request
//! range is the window as given. Otherwise the cue's numeric dates form it,
//! read from structure alone in any language: digit groups joined by one
//! separator (`-`, `/` or `.`), standing apart from other letters and digits.
//!
//! - Year first (`2023-05-07`, `2023/5/7`): year, month, day.
//! - Year last (`07.05.2023`, `25/05/2023`): a part above 12 is the day; when
//!   both parts are 12 or less the cue does not say which is the day, and both
//!   readings are spans.
//! - Year and month (`2023-05`, `05/2023`): the month. A dotted pair with no
//!   trailing dot (`2023.5`) is a decimal number, not a month.
//! - No year (`07.05.`, `5/7`): placed at its latest occurrence on or before
//!   the request's reference instant, and only when the request gives one.
//!
//! A calendar date is read as UTC, the rule a said-at instant with no written
//! offset follows. Words are never read: month names, weekdays and relative
//! phrases form no span.

use brain_core::time::CivilDateTime;
use brain_protocol::ops::memory::RecallTimeWindowWire;

/// The most spans one window holds; dates past it in the cue are not read.
pub const MAX_SAID_AT_SPANS: usize = 8;

/// One half-open span of said-at instants, in signed Unix nanoseconds, with
/// at least one bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SaidAtSpan {
    from: Option<i64>,
    until: Option<i64>,
}

impl SaidAtSpan {
    /// `None` with no bound, or with `from` not before `until`.
    #[must_use]
    pub fn new(from: Option<i64>, until: Option<i64>) -> Option<Self> {
        match (from, until) {
            (None, None) => None,
            (Some(from), Some(until)) if from >= until => None,
            _ => Some(Self { from, until }),
        }
    }

    /// Inclusive lower bound.
    #[must_use]
    pub const fn from(self) -> Option<i64> {
        self.from
    }

    /// Exclusive upper bound.
    #[must_use]
    pub const fn until(self) -> Option<i64> {
        self.until
    }

    #[must_use]
    pub fn contains(self, instant: i64) -> bool {
        self.from.is_none_or(|from| from <= instant)
            && self.until.is_none_or(|until| instant < until)
    }
}

/// The spans a recall's memories were said in: one to [`MAX_SAID_AT_SPANS`]
/// distinct spans.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SaidAtWindow {
    spans: Vec<SaidAtSpan>,
}

impl SaidAtWindow {
    /// The window a RECALL asks for: the request's range when it gives one,
    /// else the cue's numeric dates, with dates written without a year placed
    /// against the request's reference instant. `None` when neither forms a
    /// span.
    #[must_use]
    pub fn of_request(cue: &str, window: Option<&RecallTimeWindowWire>) -> Option<Self> {
        let window = window.copied().unwrap_or_default();
        if window.from_unix_nanos.is_some() || window.until_unix_nanos.is_some() {
            return SaidAtSpan::new(window.from_unix_nanos, window.until_unix_nanos)
                .map(|span| Self { spans: vec![span] });
        }
        Self::of_cue(cue, window.reference_unix_nanos)
    }

    /// The window the cue's numeric dates form; `None` when it writes none.
    #[must_use]
    pub fn of_cue(cue: &str, reference_unix_nanos: Option<i64>) -> Option<Self> {
        let reference = reference_unix_nanos.and_then(civil_date_of);
        let mut spans = Vec::new();
        for group in numeric_groups(cue) {
            for span in group.spans(reference) {
                if spans.len() == MAX_SAID_AT_SPANS {
                    break;
                }
                if !spans.contains(&span) {
                    spans.push(span);
                }
            }
        }
        (!spans.is_empty()).then_some(Self { spans })
    }

    #[must_use]
    pub fn spans(&self) -> &[SaidAtSpan] {
        &self.spans
    }

    /// Whether `instant` falls in any span.
    #[must_use]
    pub fn contains(&self, instant: i64) -> bool {
        self.spans.iter().any(|span| span.contains(instant))
    }
}

/// Digit parts joined by one separator, as the cue writes them.
struct NumericGroup<'a> {
    parts: Vec<&'a str>,
    separator: char,
    trailing_separator: bool,
}

impl NumericGroup<'_> {
    fn spans(&self, reference: Option<(i32, u8, u8)>) -> Vec<SaidAtSpan> {
        let number = |part: &str| part.parse::<u32>().ok();
        let year = |part: &str| (part.len() == 4).then(|| number(part)).flatten();
        let short = |part: &str| (part.len() <= 2).then(|| number(part)).flatten();
        match self.parts.as_slice() {
            [y, m, d] if year(y).is_some() => {
                day_span(year(y), short(m), short(d)).into_iter().collect()
            }
            [a, b, y] if year(y).is_some() => {
                let (Some(a), Some(b)) = (short(a), short(b)) else {
                    return Vec::new();
                };
                day_month_readings(a, b)
                    .into_iter()
                    .filter_map(|(day, month)| day_span(year(y), Some(month), Some(day)))
                    .collect()
            }
            [y, m] if year(y).is_some() && self.reads_as_date() => {
                month_span(year(y), short(m)).into_iter().collect()
            }
            [m, y] if year(y).is_some() && self.reads_as_date() => {
                month_span(year(y), short(m)).into_iter().collect()
            }
            [a, b] if self.reads_as_date() => {
                let (Some(reference), Some(a), Some(b)) = (reference, short(a), short(b)) else {
                    return Vec::new();
                };
                day_month_readings(a, b)
                    .into_iter()
                    .filter_map(|(day, month)| yearless_span(reference, month, day))
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    /// A dotted pair is a date only with a trailing dot (`07.05.`); without
    /// one it is a decimal number.
    fn reads_as_date(&self) -> bool {
        self.separator != '.' || self.trailing_separator
    }
}

/// The (day, month) readings of two parts: a part above 12 is the day, and
/// two parts of 12 or less read both ways.
fn day_month_readings(a: u32, b: u32) -> Vec<(u32, u32)> {
    match (a > 12, b > 12) {
        (true, true) => Vec::new(),
        (true, false) => vec![(a, b)],
        (false, true) => vec![(b, a)],
        (false, false) if a == b => vec![(a, a)],
        (false, false) => vec![(a, b), (b, a)],
    }
}

fn day_span(year: Option<u32>, month: Option<u32>, day: Option<u32>) -> Option<SaidAtSpan> {
    let start = midnight(i32::try_from(year?).ok()?, month?, day?)?;
    let following = next_day(start.date())?;
    SaidAtSpan::new(Some(utc(start)?), Some(utc(following)?))
}

fn month_span(year: Option<u32>, month: Option<u32>) -> Option<SaidAtSpan> {
    let year = i32::try_from(year?).ok()?;
    let month = month?;
    let start = midnight(year, month, 1)?;
    let end = if month == 12 {
        midnight(year.checked_add(1)?, 1, 1)?
    } else {
        midnight(year, month + 1, 1)?
    };
    SaidAtSpan::new(Some(utc(start)?), Some(utc(end)?))
}

/// The latest `(month, day)` on or before `reference`; a February 29 goes
/// back to the last leap year.
fn yearless_span(reference: (i32, u8, u8), month: u32, day: u32) -> Option<SaidAtSpan> {
    let (year, ref_month, ref_day) = reference;
    let mut year = if (month, day) > (u32::from(ref_month), u32::from(ref_day)) {
        year.checked_sub(1)?
    } else {
        year
    };
    for _ in 0..8 {
        if let Some(span) = day_span(u32::try_from(year).ok(), Some(month), Some(day)) {
            return Some(span);
        }
        year = year.checked_sub(1)?;
    }
    None
}

fn midnight(year: i32, month: u32, day: u32) -> Option<CivilDateTime> {
    CivilDateTime::new(
        year,
        u8::try_from(month).ok()?,
        u8::try_from(day).ok()?,
        0,
        0,
        0,
        0,
    )
    .ok()
}

fn next_day((year, month, day): (i32, u8, u8)) -> Option<CivilDateTime> {
    midnight(year, u32::from(month), u32::from(day) + 1)
        .or_else(|| midnight(year, u32::from(month) + 1, 1))
        .or_else(|| midnight(year.checked_add(1)?, 1, 1))
}

fn utc(civil: CivilDateTime) -> Option<i64> {
    i64::try_from(civil.utc_nanos()).ok()
}

/// The UTC calendar date of `instant`.
fn civil_date_of(instant: i64) -> Option<(i32, u8, u8)> {
    const DAY: i64 = 86_400 * 1_000_000_000;
    let days = instant.div_euclid(DAY);
    // Days from 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's
    // civil_from_days).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    Some((
        i32::try_from(year).ok()?,
        u8::try_from(month).ok()?,
        u8::try_from(day).ok()?,
    ))
}

/// Every run of ASCII digits and separators that stands apart from other
/// letters and digits, split into its parts. A run with more than one kind of
/// separator, an empty part, or more than three parts is not a date. A run
/// may end in an ISO 8601 time designator (`2023-05-07T10:00`).
fn numeric_groups(cue: &str) -> Vec<NumericGroup<'_>> {
    let is_separator = |c: char| matches!(c, '-' | '/' | '.');
    let joins = |c: char| c.is_ascii_alphanumeric() || (c.is_numeric() && !c.is_ascii());
    let mut groups = Vec::new();
    let chars: Vec<(usize, char)> = cue.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        let (start, c) = chars[i];
        let joined = i > 0 && (joins(chars[i - 1].1) || is_separator(chars[i - 1].1));
        if !c.is_ascii_digit() || joined {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < chars.len() && (chars[j].1.is_ascii_digit() || is_separator(chars[j].1)) {
            j += 1;
        }
        let end = chars.get(j).map_or(cue.len(), |(at, _)| *at);
        let iso_time = chars.get(j).is_some_and(|(_, c)| *c == 'T')
            && chars.get(j + 1).is_some_and(|(_, c)| c.is_ascii_digit());
        let apart = chars.get(j).is_none_or(|(_, c)| !joins(*c)) || iso_time;
        if apart {
            if let Some(group) = numeric_group(&cue[start..end], is_separator) {
                groups.push(group);
            }
        }
        i = j.max(i + 1);
    }
    groups
}

fn numeric_group(run: &str, is_separator: impl Fn(char) -> bool) -> Option<NumericGroup<'_>> {
    let body = run.trim_end_matches(&is_separator);
    let trailing_separator = body.len() < run.len();
    let mut separators = body.chars().filter(|c| is_separator(*c));
    let separator = separators.next()?;
    if separators.any(|other| other != separator) {
        return None;
    }
    let parts: Vec<&str> = body.split(separator).collect();
    if !(2..=3).contains(&parts.len()) || parts.iter().any(|part| part.is_empty()) {
        return None;
    }
    Some(NumericGroup {
        parts,
        separator,
        trailing_separator,
    })
}

#[cfg(test)]
#[path = "said_at_window_tests.rs"]
mod tests;
