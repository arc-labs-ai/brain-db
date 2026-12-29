//! Checked recall projections and the admitted sources that prove them.

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer, Serialize};

use super::{Capped, ClaimValueWire};
use crate::{StatementObjectWire, WireMemoryId};

/// Most distinct results carried by one checked list.
pub const MAX_CHECKED_ROWS: usize = 10;
/// Most distinct source memories cited across a checked result.
pub const MAX_CHECKED_SOURCES: usize = 10;

pub type CheckedSourcesWire = Capped<WireMemoryId, MAX_CHECKED_SOURCES>;
pub type CheckedRowsWire = Capped<CheckedRowWire, MAX_CHECKED_ROWS>;

/// A projection value with its citing sources.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckedRowWire {
    pub value: CheckedValueWire,
    pub sources: CheckedSourcesWire,
}

/// A checked value in its declared representation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CheckedValueWire {
    Claim {
        value: ClaimValueWire,
    },
    Boolean {
        value: bool,
    },
    /// A statement object whose identity or type requires its full wire form.
    Statement {
        value: StatementObjectWire,
    },
}

/// Why a checked projection could not establish or deliver an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckedStopWire {
    Unbound,
    BindingBudget,
    Unavailable,
    Deadline,
    RowBudget,
    WorkBudget,
    FrontierBudget,
    PageBudget,
    SourceUnavailable,
    UnsupportedProjection,
    PremiseUnproven,
    Execution,
}

/// The disposition of a checked relationship read.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CheckedAnswerWire {
    Value {
        row: CheckedRowWire,
    },
    List {
        rows: CheckedRowsWire,
    },
    Count {
        count: u64,
        sources: CheckedSourcesWire,
    },
    Absent,
    Ambiguous,
    Incomplete {
        reason: CheckedStopWire,
    },
}

impl<'de> Deserialize<'de> for CheckedAnswerWire {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        CheckedAnswerFields::deserialize(deserializer)?
            .try_into()
            .map_err(serde::de::Error::custom)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum CheckedStatus {
    Value,
    List,
    Count,
    Absent,
    Ambiguous,
    Incomplete,
}

// Decode source IDs directly at their full width.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckedAnswerFields {
    status: CheckedStatus,
    #[serde(default)]
    row: Option<CheckedRowWire>,
    #[serde(default)]
    rows: Option<CheckedRowsWire>,
    #[serde(default)]
    count: Option<u64>,
    #[serde(default)]
    sources: Option<CheckedSourcesWire>,
    #[serde(default)]
    reason: Option<CheckedStopWire>,
}

impl TryFrom<CheckedAnswerFields> for CheckedAnswerWire {
    type Error = &'static str;

    fn try_from(fields: CheckedAnswerFields) -> Result<Self, Self::Error> {
        use CheckedStatus::*;

        match (
            fields.status,
            fields.row,
            fields.rows,
            fields.count,
            fields.sources,
            fields.reason,
        ) {
            (Value, Some(row), None, None, None, None) => Ok(Self::Value { row }),
            (List, None, Some(rows), None, None, None) => {
                if rows.is_empty() {
                    return Err("a checked list must carry at least one row");
                }
                let sources: BTreeSet<_> = rows.iter().flat_map(|row| &row.sources).collect();
                if sources.len() > MAX_CHECKED_SOURCES {
                    return Err("a checked list cites too many distinct sources");
                }
                Ok(Self::List { rows })
            }
            (Count, None, None, Some(count), Some(sources), None) => {
                Ok(Self::Count { count, sources })
            }
            (Absent, None, None, None, None, None) => Ok(Self::Absent),
            (Ambiguous, None, None, None, None, None) => Ok(Self::Ambiguous),
            (Incomplete, None, None, None, None, Some(reason)) => Ok(Self::Incomplete { reason }),
            _ => Err("checked answer fields do not match its status"),
        }
    }
}
