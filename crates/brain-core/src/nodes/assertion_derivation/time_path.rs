use std::fmt;

use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

pub const MAX_TIME_PROPOSALS: usize = 3;

// The positions are persisted. Add new paths at the end.
const FIELDS: &[&str] = &[
    "",
    "absolute",
    "absolute.value",
    "absolute.value.civil",
    "absolute.value.civil.year",
    "absolute.value.civil.month",
    "absolute.value.civil.day",
    "absolute.value.civil.hour",
    "absolute.value.civil.minute",
    "absolute.value.civil.second",
    "absolute.value.civil.nanosecond",
    "absolute.value.instant",
    "absolute.precision",
    "absolute.use_as",
    "absolute.quote",
    "relative",
    "relative.anchor",
    "relative.offset",
    "relative.unit",
    "relative.align",
    "relative.direction",
    "relative.span",
    "relative.span.duration",
    "relative.span.duration.amount",
    "relative.span.duration.unit",
    "relative.approximate",
    "relative.use_as",
    "relative.quote",
    "between_assertions",
    "between_assertions.start",
    "between_assertions.end",
    "between_assertions.quote",
    "after_assertion",
    "after_assertion.anchor",
    "after_assertion.quote",
    "unknown",
    "unknown.quote",
];

/// A receipt path contains only declared time fields and a bounded proposal index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeRejectionPath {
    row: u8,
    field: u8,
}

impl TimeRejectionPath {
    pub const ARRAY: Self = Self { row: 0, field: 0 };

    pub fn for_proposal(index: usize, mut field: &str) -> Self {
        if index >= MAX_TIME_PROPOSALS {
            return Self::ARRAY;
        }
        loop {
            if let Some(field) = FIELDS.iter().position(|&known| known == field) {
                return Self {
                    row: index as u8 + 1,
                    field: field as u8,
                };
            }
            field = field.rsplit_once('.').map_or("", |(parent, _)| parent);
        }
    }

    pub const fn to_bytes(self) -> [u8; 2] {
        [self.row, self.field]
    }

    pub const fn from_bytes([row, field]: [u8; 2]) -> Option<Self> {
        if row as usize > MAX_TIME_PROPOSALS
            || field as usize >= FIELDS.len()
            || (row == 0 && field != 0)
        {
            return None;
        }
        Some(Self { row, field })
    }
}

impl fmt::Display for TimeRejectionPath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("times")?;
        if self.row != 0 {
            write!(formatter, "[{}]", self.row - 1)?;
        }
        if self.field != 0 {
            write!(formatter, ".{}", FIELDS[self.field as usize])?;
        }
        Ok(())
    }
}

impl Serialize for TimeRejectionPath {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for TimeRejectionPath {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let path = String::deserialize(deserializer)?;
        if path == "times" {
            return Ok(Self::ARRAY);
        }
        let invalid = || de::Error::custom("invalid time rejection path");
        let (index, field) = path
            .strip_prefix("times[")
            .and_then(|rest| rest.split_once(']'))
            .ok_or_else(invalid)?;
        let [digit @ b'0'..=b'9'] = index.as_bytes() else {
            return Err(invalid());
        };
        let row = digit - b'0' + 1;
        let field = if field.is_empty() {
            0
        } else {
            let field = field
                .strip_prefix('.')
                .filter(|part| !part.is_empty())
                .ok_or_else(invalid)?;
            FIELDS
                .iter()
                .position(|&known| known == field)
                .ok_or_else(invalid)? as u8
        };
        Self::from_bytes([row, field]).ok_or_else(invalid)
    }
}
