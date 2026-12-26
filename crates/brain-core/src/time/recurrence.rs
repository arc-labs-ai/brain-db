//! Recurrence rules in the RFC 5545 §3.3.10 `RECUR` form
//! (<https://www.rfc-editor.org/rfc/rfc5545#section-3.3.10>).
//!
//! A recurrence rule says how a time repeats, not when it happens once: "the
//! first Monday of each month" is `FREQ=MONTHLY;BYDAY=1MO`, never one dated
//! Monday. A rule carries no start (`DTSTART`); the period over which it holds
//! is the time it qualifies.

use std::fmt;

use super::CivilDateTime;

/// The longest rule text accepted, in bytes.
pub const MAX_RULE_BYTES: usize = 512;

/// The most values one `BYxxx` part may list (every day of a leap year).
const MAX_LIST: usize = 366;

/// Why a text is not a recurrence rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RecurrenceRuleError {
    #[error("recurrence rule must be nonempty and at most {MAX_RULE_BYTES} bytes")]
    Length,
    #[error("recurrence rule part is not NAME=VALUE")]
    Syntax,
    #[error("unknown recurrence rule part")]
    UnknownPart,
    #[error("recurrence rule part {0} occurs more than once")]
    DuplicatePart(&'static str),
    #[error("recurrence rule has no FREQ part")]
    MissingFrequency,
    #[error("recurrence rule part {0} has an invalid value")]
    Value(&'static str),
    #[error("recurrence rule parts conflict: {0}")]
    Conflict(&'static str),
}

/// How often the rule's interval steps (`FREQ`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Frequency {
    Secondly,
    Minutely,
    Hourly,
    Daily,
    Weekly,
    Monthly,
    Yearly,
}

impl Frequency {
    const fn name(self) -> &'static str {
        match self {
            Self::Secondly => "SECONDLY",
            Self::Minutely => "MINUTELY",
            Self::Hourly => "HOURLY",
            Self::Daily => "DAILY",
            Self::Weekly => "WEEKLY",
            Self::Monthly => "MONTHLY",
            Self::Yearly => "YEARLY",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "SECONDLY" => Self::Secondly, // protocol-token: RFC 5545 RRULE token
            "MINUTELY" => Self::Minutely, // protocol-token: RFC 5545 RRULE token
            "HOURLY" => Self::Hourly,     // protocol-token: RFC 5545 RRULE token
            "DAILY" => Self::Daily,       // protocol-token: RFC 5545 RRULE token
            "WEEKLY" => Self::Weekly,     // protocol-token: RFC 5545 RRULE token
            "MONTHLY" => Self::Monthly,   // protocol-token: RFC 5545 RRULE token
            "YEARLY" => Self::Yearly,     // protocol-token: RFC 5545 RRULE token
            _ => return None,
        })
    }
}

/// A day of the week, ordered Monday first as ISO 8601 numbers them.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Weekday {
    Monday,
    Tuesday,
    Wednesday,
    Thursday,
    Friday,
    Saturday,
    Sunday,
}

impl Weekday {
    /// The weekday with ISO 8601 number `day` (Monday 1 … Sunday 7).
    #[must_use]
    pub const fn from_iso(day: u8) -> Option<Self> {
        Some(match day {
            1 => Self::Monday,
            2 => Self::Tuesday,
            3 => Self::Wednesday,
            4 => Self::Thursday,
            5 => Self::Friday,
            6 => Self::Saturday,
            7 => Self::Sunday,
            _ => return None,
        })
    }

    const fn code(self) -> &'static str {
        match self {
            Self::Monday => "MO",
            Self::Tuesday => "TU",
            Self::Wednesday => "WE",
            Self::Thursday => "TH",
            Self::Friday => "FR",
            Self::Saturday => "SA",
            Self::Sunday => "SU",
        }
    }

    fn parse(code: &str) -> Option<Self> {
        Some(match code {
            "MO" => Self::Monday,    // protocol-token: RFC 5545 RRULE token
            "TU" => Self::Tuesday,   // protocol-token: RFC 5545 RRULE token
            "WE" => Self::Wednesday, // protocol-token: RFC 5545 RRULE token
            "TH" => Self::Thursday,  // protocol-token: RFC 5545 RRULE token
            "FR" => Self::Friday,    // protocol-token: RFC 5545 RRULE token
            "SA" => Self::Saturday,  // protocol-token: RFC 5545 RRULE token
            "SU" => Self::Sunday,    // protocol-token: RFC 5545 RRULE token
            _ => return None,
        })
    }
}

/// A `BYDAY` entry: a weekday, and for a monthly or yearly rule optionally
/// which occurrence of it (`1MO` the first Monday, `-1FR` the last Friday).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct WeekdayNum {
    ordinal: Option<i8>,
    weekday: Weekday,
}

impl WeekdayNum {
    #[must_use]
    pub const fn ordinal(self) -> Option<i8> {
        self.ordinal
    }

    #[must_use]
    pub const fn weekday(self) -> Weekday {
        self.weekday
    }
}

/// How the series ends: after a number of occurrences or at a last date.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum End {
    Count(u32),
    /// An RFC 5545 `DATE` (`20271231`) or `DATE-TIME` (`20271231T170000Z`).
    Until(Box<str>),
}

/// A checked RFC 5545 recurrence rule in one canonical form: parts in a fixed
/// order, list values sorted without repeats, `INTERVAL=1` and `WKST=MO`
/// left out. Two rules that repeat the same way read the same.
///
/// - Team calendar "design review on the first Monday of each month" →
///   `FREQ=MONTHLY;BYDAY=1MO`.
/// - Clinical note "dressing changed every 3 days" → `FREQ=DAILY;INTERVAL=3`.
/// - Lease "rent due on the 1st of every month" → `FREQ=MONTHLY;BYMONTHDAY=1`.
/// - Ops runbook "backups every Sunday at 02:00" →
///   `FREQ=WEEKLY;BYDAY=SU;BYHOUR=2;BYMINUTE=0`.
///
/// It refuses what RFC 5545 forbids: a rule without `FREQ`, a part given
/// twice, `COUNT` with `UNTIL`, a numbered `BYDAY` outside a monthly or
/// yearly rule, `BYMONTHDAY` in a weekly rule, `BYYEARDAY` in a daily, weekly
/// or monthly rule, `BYWEEKNO` outside a yearly rule, and `BYSETPOS` without
/// another `BYxxx` part.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RecurrenceRule {
    frequency: Frequency,
    interval: u32,
    end: Option<End>,
    by_second: Box<[u8]>,
    by_minute: Box<[u8]>,
    by_hour: Box<[u8]>,
    by_day: Box<[WeekdayNum]>,
    by_month_day: Box<[i8]>,
    by_year_day: Box<[i16]>,
    by_week_no: Box<[i8]>,
    by_month: Box<[u8]>,
    by_set_pos: Box<[i16]>,
    week_start: Weekday,
}

impl RecurrenceRule {
    fn every(frequency: Frequency) -> Self {
        Self {
            frequency,
            interval: 1,
            end: None,
            by_second: Box::new([]),
            by_minute: Box::new([]),
            by_hour: Box::new([]),
            by_day: Box::new([]),
            by_month_day: Box::new([]),
            by_year_day: Box::new([]),
            by_week_no: Box::new([]),
            by_month: Box::new([]),
            by_set_pos: Box::new([]),
            week_start: Weekday::Monday,
        }
    }

    /// The rule a `RECUR` value names, with or without the `RRULE:` property
    /// name in front; part names and values are read case-insensitively.
    pub fn parse(text: &str) -> Result<Self, RecurrenceRuleError> {
        let text = text.trim();
        if text.is_empty() || text.len() > MAX_RULE_BYTES {
            return Err(RecurrenceRuleError::Length);
        }
        if !text.is_ascii() {
            return Err(RecurrenceRuleError::Syntax);
        }
        let upper = text.to_ascii_uppercase();
        let body = upper.strip_prefix("RRULE:").unwrap_or(&upper);
        let mut frequency = None;
        let mut interval = None;
        let mut count = None;
        let mut until = None;
        let mut by_second = None;
        let mut by_minute = None;
        let mut by_hour = None;
        let mut by_day = None;
        let mut by_month_day = None;
        let mut by_year_day = None;
        let mut by_week_no = None;
        let mut by_month = None;
        let mut by_set_pos = None;
        let mut week_start = None;
        for part in body.split(';') {
            let (name, value) = part.split_once('=').ok_or(RecurrenceRuleError::Syntax)?;
            if value.is_empty() {
                return Err(RecurrenceRuleError::Syntax);
            }
            match name {
                // protocol-token: RFC 5545 RRULE token
                "FREQ" => once(&mut frequency, "FREQ", || {
                    Frequency::parse(value).ok_or(RecurrenceRuleError::Value("FREQ"))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "INTERVAL" => once(&mut interval, "INTERVAL", || positive(value, "INTERVAL"))?,
                // protocol-token: RFC 5545 RRULE token
                "COUNT" => once(&mut count, "COUNT", || positive(value, "COUNT"))?,
                // protocol-token: RFC 5545 RRULE token
                "UNTIL" => once(&mut until, "UNTIL", || end_date(value))?,
                // protocol-token: RFC 5545 RRULE token
                "BYSECOND" => once(&mut by_second, "BYSECOND", || {
                    list(value, "BYSECOND", |v| unsigned(v, 0, 60))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "BYMINUTE" => once(&mut by_minute, "BYMINUTE", || {
                    list(value, "BYMINUTE", |v| unsigned(v, 0, 59))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "BYHOUR" => once(&mut by_hour, "BYHOUR", || {
                    list(value, "BYHOUR", |v| unsigned(v, 0, 23))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "BYDAY" => once(&mut by_day, "BYDAY", || list(value, "BYDAY", weekday_num))?,
                // protocol-token: RFC 5545 RRULE token
                "BYMONTHDAY" => once(&mut by_month_day, "BYMONTHDAY", || {
                    list(value, "BYMONTHDAY", |v| signed(v, 31).and_then(narrow))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "BYYEARDAY" => once(&mut by_year_day, "BYYEARDAY", || {
                    list(value, "BYYEARDAY", |v| signed(v, 366))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "BYWEEKNO" => once(&mut by_week_no, "BYWEEKNO", || {
                    list(value, "BYWEEKNO", |v| signed(v, 53).and_then(narrow))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "BYMONTH" => once(&mut by_month, "BYMONTH", || {
                    list(value, "BYMONTH", |v| unsigned(v, 1, 12))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "BYSETPOS" => once(&mut by_set_pos, "BYSETPOS", || {
                    list(value, "BYSETPOS", |v| signed(v, 366))
                })?,
                // protocol-token: RFC 5545 RRULE token
                "WKST" => once(&mut week_start, "WKST", || {
                    Weekday::parse(value).ok_or(RecurrenceRuleError::Value("WKST"))
                })?,
                _ => return Err(RecurrenceRuleError::UnknownPart),
            }
        }
        let frequency = frequency.ok_or(RecurrenceRuleError::MissingFrequency)?;
        let end = match (count, until) {
            (Some(_), Some(_)) => return Err(RecurrenceRuleError::Conflict("COUNT with UNTIL")),
            (Some(count), None) => Some(End::Count(count)),
            (None, Some(until)) => Some(End::Until(until)),
            (None, None) => None,
        };
        let rule = Self {
            frequency,
            interval: interval.unwrap_or(1),
            end,
            by_second: by_second.unwrap_or_default(),
            by_minute: by_minute.unwrap_or_default(),
            by_hour: by_hour.unwrap_or_default(),
            by_day: by_day.unwrap_or_default(),
            by_month_day: by_month_day.unwrap_or_default(),
            by_year_day: by_year_day.unwrap_or_default(),
            by_week_no: by_week_no.unwrap_or_default(),
            by_month: by_month.unwrap_or_default(),
            by_set_pos: by_set_pos.unwrap_or_default(),
            week_start: week_start.unwrap_or(Weekday::Monday),
        };
        rule.checked()
    }

    /// Refuses the part combinations RFC 5545 §3.3.10 forbids.
    fn checked(self) -> Result<Self, RecurrenceRuleError> {
        use Frequency::{Daily, Monthly, Weekly, Yearly};
        let conflict = |reason| Err(RecurrenceRuleError::Conflict(reason));
        if self.by_day.iter().any(|day| day.ordinal.is_some())
            && !matches!(self.frequency, Monthly | Yearly)
        {
            return conflict("numbered BYDAY outside a MONTHLY or YEARLY rule");
        }
        if self.frequency == Monthly
            && self
                .by_day
                .iter()
                .any(|day| day.ordinal.is_some_and(|n| n.unsigned_abs() > 5))
        {
            return conflict("BYDAY ordinal beyond the fifth week of a month");
        }
        if self.frequency == Weekly && !self.by_month_day.is_empty() {
            return conflict("BYMONTHDAY in a WEEKLY rule");
        }
        if matches!(self.frequency, Daily | Weekly | Monthly) && !self.by_year_day.is_empty() {
            return conflict("BYYEARDAY in a DAILY, WEEKLY or MONTHLY rule");
        }
        if self.frequency != Yearly && !self.by_week_no.is_empty() {
            return conflict("BYWEEKNO outside a YEARLY rule");
        }
        let other_by = !(self.by_second.is_empty()
            && self.by_minute.is_empty()
            && self.by_hour.is_empty()
            && self.by_day.is_empty()
            && self.by_month_day.is_empty()
            && self.by_year_day.is_empty()
            && self.by_week_no.is_empty()
            && self.by_month.is_empty());
        if !self.by_set_pos.is_empty() && !other_by {
            return conflict("BYSETPOS without another BYxxx part");
        }
        if let ([month], [day]) = (&*self.by_month, &*self.by_month_day) {
            if *day > 0 && *day > days_in_month(*month) {
                return conflict("BYMONTHDAY past the end of its only BYMONTH");
            }
        }
        Ok(self)
    }

    /// Every week on `weekday`: an unplaced weekday that repeats
    /// (`XXXX-WXX-1`, "every Monday") → `FREQ=WEEKLY;BYDAY=MO`.
    #[must_use]
    pub fn weekly_on(weekday: Weekday) -> Self {
        let mut rule = Self::every(Frequency::Weekly);
        rule.by_day = Box::new([WeekdayNum {
            ordinal: None,
            weekday,
        }]);
        rule
    }

    /// Every month on day `day` (1–31): an unplaced month day that repeats
    /// (`XXXX-XX-15`, "on the 15th of each month") →
    /// `FREQ=MONTHLY;BYMONTHDAY=15`.
    #[must_use]
    pub fn monthly_on(day: u8) -> Option<Self> {
        let day = i8::try_from(day)
            .ok()
            .filter(|day| (1..=31).contains(day))?;
        let mut rule = Self::every(Frequency::Monthly);
        rule.by_month_day = Box::new([day]);
        Some(rule)
    }

    /// Every year in `month`, on `day` when one is given: an unplaced date
    /// that repeats (`XXXX-03-03`, "every March 3rd") →
    /// `FREQ=YEARLY;BYMONTH=3;BYMONTHDAY=3`.
    #[must_use]
    pub fn yearly_on(month: u8, day: Option<u8>) -> Option<Self> {
        if !(1..=12).contains(&month) {
            return None;
        }
        let mut rule = Self::every(Frequency::Yearly);
        rule.by_month = Box::new([month]);
        if let Some(day) = day {
            let day = i8::try_from(day)
                .ok()
                .filter(|day| *day >= 1 && *day <= days_in_month(month))?;
            rule.by_month_day = Box::new([day]);
        }
        Some(rule)
    }

    /// The rule a repeating EDTF value with unspecified parts names: a
    /// weekday without a week (`XXXX-WXX-D`) repeats weekly, a day without a
    /// month (`XXXX-XX-DD`) monthly, a month and day or a month without a
    /// year (`XXXX-MM-DD`, `XXXX-MM`) yearly. Any other value names no rule.
    #[must_use]
    pub fn from_unspecified(value: &str) -> Option<Self> {
        let rest = value.strip_prefix("XXXX-")?;
        if let Some(day) = rest.strip_prefix("WXX-") {
            let day = digits(day, 1)?;
            return Weekday::from_iso(day).map(Self::weekly_on);
        }
        let mut fields = rest.split('-');
        let month = fields.next()?;
        let day = match fields.next() {
            Some(day) => Some(digits(day, 2)?),
            None => None,
        };
        if fields.next().is_some() {
            return None;
        }
        // protocol-token: RFC 5545 RRULE token
        if month == "XX" {
            return day.and_then(Self::monthly_on);
        }
        Self::yearly_on(digits(month, 2)?, day)
    }

    /// The rule at a time of day: a rule that names no hour, minute or second
    /// of its own takes them from `clock` (hour, minute, second). A rule
    /// stepping by the hour or faster already names its times and is kept.
    ///
    /// - "every Monday" at `T09:30` → `FREQ=WEEKLY;BYDAY=MO;BYHOUR=9;BYMINUTE=30`.
    #[must_use]
    pub fn at_clock(mut self, hour: u8, minute: u8, second: u8) -> Self {
        let named =
            !(self.by_hour.is_empty() && self.by_minute.is_empty() && self.by_second.is_empty());
        if named || self.frequency <= Frequency::Hourly || hour > 23 || minute > 59 || second > 60 {
            return self;
        }
        self.by_hour = Box::new([hour]);
        self.by_minute = Box::new([minute]);
        if second != 0 {
            self.by_second = Box::new([second]);
        }
        self
    }

    #[must_use]
    pub const fn frequency(&self) -> Frequency {
        self.frequency
    }

    #[must_use]
    pub const fn interval(&self) -> u32 {
        self.interval
    }

    #[must_use]
    pub fn by_day(&self) -> &[WeekdayNum] {
        &self.by_day
    }

    #[must_use]
    pub fn by_month_day(&self) -> &[i8] {
        &self.by_month_day
    }

    #[must_use]
    pub fn by_month(&self) -> &[u8] {
        &self.by_month
    }
}

impl fmt::Display for RecurrenceRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FREQ={}", self.frequency.name())?;
        match &self.end {
            Some(End::Count(count)) => write!(f, ";COUNT={count}")?,
            Some(End::Until(until)) => write!(f, ";UNTIL={until}")?,
            None => {}
        }
        if self.interval != 1 {
            write!(f, ";INTERVAL={}", self.interval)?;
        }
        write_list(f, "BYMONTH", &self.by_month)?;
        write_list(f, "BYWEEKNO", &self.by_week_no)?;
        write_list(f, "BYYEARDAY", &self.by_year_day)?;
        write_list(f, "BYMONTHDAY", &self.by_month_day)?;
        if !self.by_day.is_empty() {
            f.write_str(";BYDAY=")?;
            for (index, day) in self.by_day.iter().enumerate() {
                if index > 0 {
                    f.write_str(",")?;
                }
                if let Some(ordinal) = day.ordinal {
                    write!(f, "{ordinal}")?;
                }
                f.write_str(day.weekday.code())?;
            }
        }
        write_list(f, "BYSETPOS", &self.by_set_pos)?;
        write_list(f, "BYHOUR", &self.by_hour)?;
        write_list(f, "BYMINUTE", &self.by_minute)?;
        write_list(f, "BYSECOND", &self.by_second)?;
        if self.week_start != Weekday::Monday {
            write!(f, ";WKST={}", self.week_start.code())?;
        }
        Ok(())
    }
}

fn write_list<T: fmt::Display>(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    values: &[T],
) -> fmt::Result {
    if values.is_empty() {
        return Ok(());
    }
    write!(f, ";{name}=")?;
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            f.write_str(",")?;
        }
        write!(f, "{value}")?;
    }
    Ok(())
}

fn once<T>(
    slot: &mut Option<T>,
    name: &'static str,
    parse: impl FnOnce() -> Result<T, RecurrenceRuleError>,
) -> Result<(), RecurrenceRuleError> {
    if slot.is_some() {
        return Err(RecurrenceRuleError::DuplicatePart(name));
    }
    *slot = Some(parse()?);
    Ok(())
}

fn list<T: Ord>(
    value: &str,
    name: &'static str,
    entry: impl Fn(&str) -> Option<T>,
) -> Result<Box<[T]>, RecurrenceRuleError> {
    let mut values = value
        .split(',')
        .map(|item| entry(item).ok_or(RecurrenceRuleError::Value(name)))
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() > MAX_LIST {
        return Err(RecurrenceRuleError::Value(name));
    }
    values.sort_unstable();
    values.dedup();
    Ok(values.into_boxed_slice())
}

fn is_digits(value: &str, max: usize) -> bool {
    (1..=max).contains(&value.len()) && value.bytes().all(|byte| byte.is_ascii_digit())
}

fn positive(value: &str, name: &'static str) -> Result<u32, RecurrenceRuleError> {
    is_digits(value, 9)
        .then(|| value.parse::<u32>().ok())
        .flatten()
        .filter(|value| *value >= 1)
        .ok_or(RecurrenceRuleError::Value(name))
}

fn unsigned(value: &str, min: u8, max: u8) -> Option<u8> {
    is_digits(value, 2)
        .then(|| value.parse::<u8>().ok())
        .flatten()
        .filter(|value| (min..=max).contains(value))
}

/// A nonzero signed number of at most `max` magnitude (`-1`, `+3`, `15`).
fn signed(value: &str, max: i16) -> Option<i16> {
    let (sign, digits) = match value.as_bytes().first() {
        Some(b'-') => (-1, &value[1..]),
        Some(b'+') => (1, &value[1..]),
        _ => (1, value),
    };
    is_digits(digits, 3)
        .then(|| digits.parse::<i16>().ok())
        .flatten()
        .filter(|magnitude| (1..=max).contains(magnitude))
        .map(|magnitude| sign * magnitude)
}

fn narrow(value: i16) -> Option<i8> {
    i8::try_from(value).ok()
}

fn weekday_num(value: &str) -> Option<WeekdayNum> {
    let split = value.len().checked_sub(2)?;
    let (ordinal, code) = value.split_at(split);
    let weekday = Weekday::parse(code)?;
    let ordinal = if ordinal.is_empty() {
        None
    } else {
        Some(signed(ordinal, 53).and_then(narrow)?)
    };
    Some(WeekdayNum { ordinal, weekday })
}

/// An RFC 5545 `DATE` (`YYYYMMDD`) or `DATE-TIME` (`YYYYMMDDTHHMMSS`, `Z`
/// for UTC) naming a real calendar day and clock.
fn end_date(value: &str) -> Result<Box<str>, RecurrenceRuleError> {
    let invalid = RecurrenceRuleError::Value("UNTIL");
    let (date, clock) = match value.split_once('T') {
        Some((date, clock)) => (date, Some(clock.strip_suffix('Z').unwrap_or(clock))),
        None => (value, None),
    };
    if date.len() != 8 || !date.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid);
    }
    let field = |text: &str| text.parse::<u8>().map_err(|_| invalid);
    let year = date[..4].parse::<i32>().map_err(|_| invalid)?;
    let (month, day) = (field(&date[4..6])?, field(&date[6..8])?);
    let (hour, minute, second) = match clock {
        Some(clock) if clock.len() == 6 && clock.bytes().all(|byte| byte.is_ascii_digit()) => (
            field(&clock[..2])?,
            field(&clock[2..4])?,
            field(&clock[4..])?,
        ),
        Some(_) => return Err(invalid),
        None => (0, 0, 0),
    };
    CivilDateTime::new(year, month, day, hour, minute, second, 0).map_err(|_| invalid)?;
    Ok(value.into())
}

fn digits(value: &str, len: usize) -> Option<u8> {
    (value.len() == len && value.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| value.parse().ok())
        .flatten()
}

/// The most days `month` can have, 29 for February.
fn days_in_month(month: u8) -> i8 {
    match month {
        2 => 29,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical(text: &str) -> String {
        RecurrenceRule::parse(text).unwrap().to_string()
    }

    #[test]
    fn rules_that_repeat_the_same_way_read_the_same() {
        // Team calendar, clinical rota, lease and ops runbook.
        for (written, rule) in [
            ("FREQ=MONTHLY;BYDAY=1MO", "FREQ=MONTHLY;BYDAY=1MO"),
            ("rrule:freq=monthly;byday=+1mo", "FREQ=MONTHLY;BYDAY=1MO"),
            ("FREQ=DAILY;INTERVAL=3", "FREQ=DAILY;INTERVAL=3"),
            ("FREQ=DAILY;INTERVAL=1", "FREQ=DAILY"),
            ("BYMONTHDAY=1;FREQ=MONTHLY", "FREQ=MONTHLY;BYMONTHDAY=1"),
            (
                "FREQ=WEEKLY;BYDAY=FR,MO,MO;WKST=MO",
                "FREQ=WEEKLY;BYDAY=MO,FR",
            ),
            (
                "FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1",
                "FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1",
            ),
            (
                "FREQ=YEARLY;BYMONTH=3;BYMONTHDAY=3",
                "FREQ=YEARLY;BYMONTH=3;BYMONTHDAY=3",
            ),
            (
                "FREQ=WEEKLY;UNTIL=20270331;BYDAY=TU",
                "FREQ=WEEKLY;UNTIL=20270331;BYDAY=TU",
            ),
            (
                "FREQ=WEEKLY;COUNT=6;BYDAY=TH",
                "FREQ=WEEKLY;COUNT=6;BYDAY=TH",
            ),
        ] {
            assert_eq!(canonical(written), rule, "{written}");
        }
    }

    #[test]
    fn what_rfc_5545_forbids_is_not_a_rule() {
        for written in [
            "",
            "BYDAY=MO",
            "FREQ=FORTNIGHTLY",
            "FREQ=DAILY;FREQ=WEEKLY",
            "FREQ=DAILY;COUNT=3;UNTIL=20270101",
            "FREQ=WEEKLY;BYDAY=1MO",
            "FREQ=MONTHLY;BYDAY=6MO",
            "FREQ=WEEKLY;BYMONTHDAY=3",
            "FREQ=MONTHLY;BYYEARDAY=100",
            "FREQ=MONTHLY;BYWEEKNO=3",
            "FREQ=MONTHLY;BYSETPOS=1",
            "FREQ=DAILY;INTERVAL=0",
            "FREQ=MONTHLY;BYMONTHDAY=0",
            "FREQ=MONTHLY;BYMONTHDAY=32",
            "FREQ=YEARLY;BYMONTH=13",
            "FREQ=YEARLY;BYMONTH=2;BYMONTHDAY=30",
            "FREQ=DAILY;BYHOUR=24",
            "FREQ=DAILY;UNTIL=20270230",
            "FREQ=DAILY;X-NAME=1",
            "FREQ=DAILY;",
            "the first Monday of each month",
        ] {
            assert!(RecurrenceRule::parse(written).is_err(), "{written}");
        }
    }

    #[test]
    fn an_unplaced_repeating_date_names_its_rule() {
        for (value, rule) in [
            ("XXXX-WXX-1", Some("FREQ=WEEKLY;BYDAY=MO")),
            ("XXXX-WXX-7", Some("FREQ=WEEKLY;BYDAY=SU")),
            ("XXXX-XX-15", Some("FREQ=MONTHLY;BYMONTHDAY=15")),
            ("XXXX-03-03", Some("FREQ=YEARLY;BYMONTH=3;BYMONTHDAY=3")),
            ("XXXX-02-29", Some("FREQ=YEARLY;BYMONTH=2;BYMONTHDAY=29")),
            ("XXXX-11", Some("FREQ=YEARLY;BYMONTH=11")),
            ("XXXX-WXX-8", None),
            ("XXXX-02-30", None),
            ("2026-12-21", None),
            ("T09:30", None),
        ] {
            assert_eq!(
                RecurrenceRule::from_unspecified(value)
                    .map(|rule| rule.to_string())
                    .as_deref(),
                rule,
                "{value}"
            );
        }
    }

    #[test]
    fn a_rule_without_its_own_clock_takes_the_stated_time_of_day() {
        let weekly = RecurrenceRule::weekly_on(Weekday::Monday).at_clock(9, 30, 0);
        assert_eq!(
            weekly.to_string(),
            "FREQ=WEEKLY;BYDAY=MO;BYHOUR=9;BYMINUTE=30"
        );
        let named = RecurrenceRule::parse("FREQ=DAILY;BYHOUR=6").unwrap();
        assert_eq!(named.clone().at_clock(9, 30, 0), named);
        let hourly = RecurrenceRule::parse("FREQ=HOURLY").unwrap();
        assert_eq!(hourly.clone().at_clock(9, 30, 0), hourly);
    }
}
