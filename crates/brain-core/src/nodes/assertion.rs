use serde::{Deserialize, Serialize};

pub const MAX_PREDICATE_LEMMA_BYTES: usize = 256;
pub const MAX_PREDICATE_GLOSS_BYTES: usize = 256;
/// Longest normalized name of a property an assertion states a value of.
pub const MAX_PROPERTY_NAME_BYTES: usize = 256;
pub const MAX_QUANTITIES: usize = 8;
pub const MAX_SLOT_SPAN_BYTES: usize = 1024;
pub const MAX_PREDICATE_SPAN_BYTES: usize = 256;
pub const MAX_QUANTITY_UNIT_BYTES: usize = 64;

/// An ordinal in the assertion's ordered roles. For a declared predicate
/// the active declaration defines the ordinal.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SlotRole(u16);

impl SlotRole {
    #[must_use]
    pub const fn new(ordinal: u16) -> Self {
        Self(ordinal)
    }

    #[must_use]
    pub const fn ordinal(self) -> u16 {
        self.0
    }
}

/// The polarity of a relation outside the assertion projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    Affirmed,
    Denied,
}

/// The modality of a relation outside the assertion projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Actual,
    Habitual,
    Planned,
    Scheduled,
    Hypothetical,
    Permitted,
    Desired,
    Possible,
    Expected,
    Required,
    Counterfactual,
    Recommended,
    Asked,
}
