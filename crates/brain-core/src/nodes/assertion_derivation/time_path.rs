use std::fmt;

use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

use super::CandidateRef;
use crate::nodes::{AnchorOffset, AnchorRelation};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProposedTimeUse {
    Standalone,
    CreatedAt {
        relation: AnchorRelation,
        offset: Option<AnchorOffset>,
    },
    Assertion {
        target: CandidateRef,
        relation: AnchorRelation,
        offset: Option<AnchorOffset>,
    },
}

impl ProposedTimeUse {
    #[must_use]
    pub const fn target(&self) -> Option<CandidateRef> {
        match self {
            Self::Assertion { target, .. } => Some(*target),
            Self::Standalone | Self::CreatedAt { .. } => None,
        }
    }

    pub fn remap_reference(&mut self, map: impl FnOnce(CandidateRef) -> CandidateRef) {
        if let Self::Assertion { target, .. } = self {
            *target = map(*target);
        }
    }
}

const FIELDS: &[&str] = &[
    "",
    "text",
    "value",
    "span",
    "precision",
    "zone",
    "approximate",
    "anchor",
    "anchor.target",
    "anchor.relation",
    "anchor.offset",
];

/// Time diagnostics identify only declared fields.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeRejectionPath(u8);

impl TimeRejectionPath {
    pub const TIME: Self = Self(0);

    #[must_use]
    pub fn for_field(mut field: &str) -> Self {
        loop {
            if let Some(index) = FIELDS.iter().position(|&known| known == field) {
                return Self(index as u8);
            }
            field = field.rsplit_once('.').map_or("", |(parent, _)| parent);
        }
    }

    #[must_use]
    pub const fn to_byte(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn from_byte(field: u8) -> Option<Self> {
        if (field as usize) < FIELDS.len() {
            Some(Self(field))
        } else {
            None
        }
    }
}

impl fmt::Display for TimeRejectionPath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("time")?;
        if self.0 != 0 {
            write!(formatter, ".{}", FIELDS[self.0 as usize])?;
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
        if path == "time" {
            return Ok(Self::TIME);
        }
        let invalid = || de::Error::custom("invalid time rejection path");
        let field = path
            .strip_prefix("time.")
            .filter(|field| !field.is_empty())
            .ok_or_else(invalid)?;
        FIELDS
            .iter()
            .position(|&known| known == field)
            .map(|index| Self(index as u8))
            .ok_or_else(invalid)
    }
}
