use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::nodes::default_assertion::is_time_value;

/// A time stated as a value or as when an event happened, in the ISO 8601 /
/// EDTF form the assertion layer resolves times to:
///
/// - a time of day with no date: standup "at 9:30" → `T09:30`, a backup "at
///   02:00 UTC" → `T02:00Z`;
/// - a date, month or year, with `XXXX` for an unstated year: "March 3" →
///   `XXXX-03-03`, "next Monday" → `2026-12-21`;
/// - a date and time: `2026-12-21T10:00`;
/// - a period between two of these: an outage "10:05 to 10:19" →
///   `T10:05/T10:19`.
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
        let canonical = value
            .split('/')
            .map(canonical_part)
            .collect::<Option<Vec<_>>>()?
            .join("/");
        is_time_value(&canonical).then(|| Self(canonical.into_boxed_str()))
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
    use super::StatedTime;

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
