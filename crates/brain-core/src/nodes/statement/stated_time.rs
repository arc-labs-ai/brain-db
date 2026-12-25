use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::nodes::default_assertion::{is_time_value, AssertionTime};
use crate::time::RecurrenceRule;

/// A time stated as a value or as when an event happened, in the ISO 8601 /
/// EDTF form the assertion layer resolves times to:
///
/// - a time of day with no date: standup "at 9:30" → `T09:30`, a backup "at
///   02:00 UTC" → `T02:00Z`;
/// - a date, month or year, with `XXXX` for an unstated year: "March 3" →
///   `XXXX-03-03`, "next Monday" → `2026-12-21`;
/// - a date and time: `2026-12-21T10:00`;
/// - a period between two of these: an outage "10:05 to 10:19" →
///   `T10:05/T10:19`;
/// - a repeating time, as its RFC 5545 recurrence rule: a design review "on
///   the first Monday of each month" → `FREQ=MONTHLY;BYDAY=1MO`, a standup
///   "every Monday at 9:30" → `FREQ=WEEKLY;BYDAY=MO;BYHOUR=9;BYMINUTE=30`.
///   A repeating time is never one of its occurrences.
///
/// Two equal times have one form however the source wrote them: a clock time
/// reads `Thh:mm`, with seconds only when they are not zero ("7:30", "07:30"
/// and "07:30:00" → `T07:30`; "10" → `T10:00`). Anything else is no stated
/// time.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StatedTime(Box<str>);

impl StatedTime {
    /// The stated time `value` names, in its single form; `None` when the
    /// value is not a time.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        if let Ok(rule) = RecurrenceRule::parse(value) {
            return Some(Self::recurring(&rule));
        }
        let canonical = value
            .split('/')
            .map(canonical_part)
            .collect::<Option<Vec<_>>>()?
            .join("/");
        is_time_value(&canonical).then(|| Self(canonical.into_boxed_str()))
    }

    /// The repeating time `rule` names, in its canonical form.
    #[must_use]
    pub fn recurring(rule: &RecurrenceRule) -> Self {
        Self(rule.to_string().into_boxed_str())
    }

    /// The stated time a fact's time names: a repeating time as its rule, at
    /// the time of day its value states when the rule names none ("every
    /// Monday" at `T09:30`); otherwise its normalized value. A repeating time
    /// whose value is a zoned time of day keeps its rule alone, since a rule
    /// carries no zone.
    #[must_use]
    pub fn of(time: &AssertionTime) -> Option<Self> {
        let Some(rule) = time.rule() else {
            return time.value().and_then(Self::parse);
        };
        let clock = time
            .value()
            .and_then(Self::parse)
            .and_then(|stated| floating_clock(stated.as_str()));
        Some(Self::recurring(&match clock {
            Some((hour, minute, second)) => rule.clone().at_clock(hour, minute, second),
            None => rule.clone(),
        }))
    }

    /// How the time repeats, when it is a repeating time.
    #[must_use]
    pub fn recurrence(&self) -> Option<RecurrenceRule> {
        self.0
            .starts_with("FREQ=")
            .then(|| RecurrenceRule::parse(&self.0).ok())
            .flatten()
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether the time is a period between two times (`T10:05/T10:19`,
    /// `2026-12-15/..`) rather than one time.
    #[must_use]
    pub fn is_period(&self) -> bool {
        self.0.contains('/')
    }
}

impl fmt::Display for StatedTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Serialize for StatedTime {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for StatedTime {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value)
            .ok_or_else(|| serde::de::Error::custom(format!("not a stated time: {value:?}")))
    }
}

/// The hour, minute and second of a canonical time of day without a zone or
/// a fraction (`T09:30`, `T18:30:15`).
fn floating_clock(value: &str) -> Option<(u8, u8, u8)> {
    let clock = value.strip_prefix('T')?;
    if !clock
        .bytes()
        .all(|byte| byte.is_ascii_digit() || byte == b':')
    {
        return None;
    }
    let mut fields = clock.split(':').map(|field| field.parse::<u8>().ok());
    let hour = fields.next()??;
    let minute = fields.next()??;
    let second = fields.next().unwrap_or(Some(0))?;
    Some((hour, minute, second))
}

/// One end of a stated time in its single form: the clock part of a time
/// of day or of a date and time reads `hh:mm[:ss]`, seconds only when not
/// zero; an open (`..`) or unknown (empty) end and a date stay as written.
fn canonical_part(part: &str) -> Option<String> {
    let (date, clock) = match part.split_once('T') {
        Some((date, clock)) => (date, clock),
        None => return Some(part.to_owned()),
    };
    let (clock, qualifier) = match clock.as_bytes().last() {
        Some(b'?' | b'~' | b'%') => clock.split_at(clock.len() - 1),
        _ => (clock, ""),
    };
    let zone_at = clock.find(['Z', '+', '-']).unwrap_or(clock.len());
    let (fields, zone) = clock.split_at(zone_at);
    let (fields, fraction) = match fields.split_once(['.', ',']) {
        Some((fields, fraction)) => (fields, Some(fraction)),
        None => (fields, None),
    };
    let mut numbers = fields.split(':').map(|field| {
        ((1..=2).contains(&field.len()) && field.bytes().all(|b| b.is_ascii_digit()))
            .then(|| field.parse::<u8>().ok())
            .flatten()
    });
    let hour = numbers.next()??;
    let minute = numbers.next().unwrap_or(Some(0))?;
    let second = numbers.next().unwrap_or(Some(0))?;
    if numbers.next().is_some() {
        return None;
    }
    let mut out = format!("{date}T{hour:02}:{minute:02}");
    match fraction {
        Some(fraction) => out.push_str(&format!(":{second:02}.{fraction}")),
        None if second != 0 => out.push_str(&format!(":{second:02}")),
        None => {}
    }
    out.push_str(zone);
    out.push_str(qualifier);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{AssertionTime, StatedTime};

    fn form(value: &str) -> Option<String> {
        StatedTime::parse(value).map(|time| time.as_str().to_owned())
    }

    #[test]
    fn one_time_of_day_has_one_form_however_it_was_written() {
        for (written, stated) in [
            ("T9:30", "T09:30"),
            ("T09:30", "T09:30"),
            ("T09:30:00", "T09:30"),
            ("T10", "T10:00"),
            ("T18:30:15", "T18:30:15"),
            ("T02:00Z", "T02:00Z"),
            ("T02:00:00+02:00", "T02:00+02:00"),
        ] {
            assert_eq!(form(written).as_deref(), Some(stated), "{written}");
        }
    }

    #[test]
    fn dates_periods_and_date_times_are_stated_times() {
        for (written, stated) in [
            ("2026-12-21", "2026-12-21"),
            ("XXXX-03-03", "XXXX-03-03"),
            ("2026-03-03?", "2026-03-03?"),
            ("2026-11", "2026-11"),
            ("2026-12-21T10:00:00", "2026-12-21T10:00"),
            ("T10:05/T10:19", "T10:05/T10:19"),
            ("2026-12-15/..", "2026-12-15/.."),
        ] {
            assert_eq!(form(written).as_deref(), Some(stated), "{written}");
        }
    }

    #[test]
    fn words_and_malformed_clocks_are_no_stated_time() {
        for written in [
            "noon",
            "",
            "T25:00",
            "T09:75",
            "2026-13-01",
            "9:30",
            "T1:2:3:4",
        ] {
            assert_eq!(form(written), None, "{written}");
        }
    }

    #[test]
    fn a_repeating_time_is_its_rule_and_never_one_occurrence() {
        for (written, stated) in [
            ("FREQ=MONTHLY;BYDAY=1MO", "FREQ=MONTHLY;BYDAY=1MO"),
            ("RRULE:FREQ=WEEKLY;BYDAY=TU", "FREQ=WEEKLY;BYDAY=TU"),
            ("FREQ=DAILY;INTERVAL=2", "FREQ=DAILY;INTERVAL=2"),
        ] {
            let time = StatedTime::parse(written).unwrap();
            assert_eq!(time.as_str(), stated, "{written}");
            assert!(time.recurrence().is_some(), "{written}");
            assert!(!time.is_period(), "{written}");
        }
        assert_eq!(StatedTime::parse("2026-12-21").unwrap().recurrence(), None);
    }

    #[test]
    fn a_fact_time_states_its_rule_at_its_time_of_day() {
        use crate::nodes::Zone;
        use crate::time::{RecurrenceRule, TimePrecision, ZoneOffset};
        let time = |value: Option<&str>, zone: Zone, rule: &str| {
            AssertionTime::new(
                None,
                None,
                value.map(Into::into),
                TimePrecision::Minute,
                zone,
                false,
                None,
            )
            .unwrap()
            .with_rule(RecurrenceRule::parse(rule).unwrap())
            .unwrap()
        };
        let utc = || Zone::Offset(ZoneOffset::UTC);
        for (value, zone, rule, stated) in [
            (
                None,
                Zone::Floating,
                "FREQ=MONTHLY;BYDAY=1MO",
                "FREQ=MONTHLY;BYDAY=1MO",
            ),
            (
                Some("T09:30"),
                Zone::Floating,
                "FREQ=WEEKLY;BYDAY=MO",
                "FREQ=WEEKLY;BYDAY=MO;BYHOUR=9;BYMINUTE=30",
            ),
            (Some("T02:00Z"), utc(), "FREQ=DAILY", "FREQ=DAILY"),
            (
                Some("2026-12-01/.."),
                Zone::Floating,
                "FREQ=DAILY;INTERVAL=3",
                "FREQ=DAILY;INTERVAL=3",
            ),
        ] {
            assert_eq!(
                StatedTime::of(&time(value, zone, rule)).unwrap().as_str(),
                stated,
                "{value:?} {rule}"
            );
        }
    }

    #[test]
    fn a_zoned_time_of_day_needs_zone_evidence_that_agrees() {
        use crate::nodes::{AssertionTimeError, Zone};
        use crate::time::{TimePrecision, ZoneOffset};
        let time = |zone: Zone| {
            AssertionTime::new(
                None,
                None,
                Some("T02:00Z".into()),
                TimePrecision::Minute,
                zone,
                false,
                None,
            )
        };
        assert_eq!(time(Zone::Floating).err(), Some(AssertionTimeError::Zone));
        assert!(time(Zone::Offset(ZoneOffset::UTC)).is_ok());
    }

    #[test]
    fn a_period_is_told_apart_from_one_time() {
        for (value, period) in [
            ("T10:05/T10:19", true),
            ("2026-12-15/..", true),
            ("T09:30", false),
            ("2026-12-21T10:00", false),
            ("XXXX-03-03", false),
        ] {
            assert_eq!(
                StatedTime::parse(value).unwrap().is_period(),
                period,
                "{value}"
            );
        }
    }
}
