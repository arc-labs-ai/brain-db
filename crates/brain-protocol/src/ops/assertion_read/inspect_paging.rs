//! Native MEMORY_INSPECT continuation and page values.

use super::{AssertionReadError, BoundedRows, ASSERTION_INSPECT_MAX_ROWS};
use brain_core::nodes::assertion_derivation::{
    MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS, MAX_SLOT_DOWNGRADES,
};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

const VERSION: u8 = 1;
const BODY_BYTES: usize = 36;
const TAG_BYTES: usize = 16;
const TOKEN_BYTES: usize = BODY_BYTES + TAG_BYTES;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum InspectCollection {
    Assertions = 0,
    DetectFindings = 1,
    ComposeUsed = 2,
    ComposeUnused = 3,
    ComposeOutcomes = 4,
    AdmitOutcomes = 5,
    AdmitDowngrades = 6,
    AdmitDiagnostics = 7,
}

impl InspectCollection {
    pub const ALL: [Self; 8] = [
        Self::Assertions,
        Self::DetectFindings,
        Self::ComposeUsed,
        Self::ComposeUnused,
        Self::ComposeOutcomes,
        Self::AdmitOutcomes,
        Self::AdmitDowngrades,
        Self::AdmitDiagnostics,
    ];

    fn admits_position(self, position: u16) -> bool {
        let maximum = match self {
            Self::Assertions | Self::ComposeOutcomes | Self::AdmitOutcomes => {
                MAX_DERIVATION_CANDIDATES
            }
            Self::DetectFindings | Self::ComposeUsed | Self::ComposeUnused => MAX_DETECTED_SPANS,
            Self::AdmitDowngrades | Self::AdmitDiagnostics => MAX_SLOT_DOWNGRADES,
        };
        position != 0 && usize::from(position) < maximum
    }

    pub const fn field(self) -> &'static str {
        match self {
            Self::Assertions => "assertions",
            Self::DetectFindings => "detect_findings",
            Self::ComposeUsed => "compose_used",
            Self::ComposeUnused => "compose_unused",
            Self::ComposeOutcomes => "compose_outcomes",
            Self::AdmitOutcomes => "admit_outcomes",
            Self::AdmitDowngrades => "admit_downgrades",
            Self::AdmitDiagnostics => "admit_diagnostics",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MalformedInspectCursor;

impl fmt::Display for MalformedInspectCursor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("malformed inspect cursor")
    }
}

impl std::error::Error for MalformedInspectCursor {}

/// A continuation issued for one collection in one memory derivation.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct InspectCursor([u8; TOKEN_BYTES]);

impl InspectCursor {
    pub fn new(
        collection: InspectCollection,
        position: u16,
        owner: [u8; 16],
        snapshot: [u8; 16],
    ) -> Result<Self, MalformedInspectCursor> {
        if !collection.admits_position(position) {
            return Err(MalformedInspectCursor);
        }
        let mut bytes = [0; TOKEN_BYTES];
        bytes[0] = VERSION;
        bytes[1] = collection as u8;
        bytes[2..4].copy_from_slice(&position.to_be_bytes());
        bytes[4..20].copy_from_slice(&owner);
        bytes[20..BODY_BYTES].copy_from_slice(&snapshot);
        let tag = Self::tag(&bytes[..BODY_BYTES]);
        bytes[BODY_BYTES..].copy_from_slice(&tag);
        Ok(Self(bytes))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, MalformedInspectCursor> {
        let bytes: [u8; TOKEN_BYTES] = bytes.try_into().map_err(|_| MalformedInspectCursor)?;
        let cursor = Self(bytes);
        if bytes[0] != VERSION
            || usize::from(bytes[1]) >= InspectCollection::ALL.len()
            || !cursor.collection().admits_position(cursor.position())
            || Self::tag(&bytes[..BODY_BYTES]) != bytes[BODY_BYTES..]
        {
            return Err(MalformedInspectCursor);
        }
        Ok(cursor)
    }

    pub fn collection(self) -> InspectCollection {
        InspectCollection::ALL[self.0[1] as usize]
    }

    pub fn position(self) -> u16 {
        u16::from_be_bytes([self.0[2], self.0[3]])
    }

    pub fn belongs_to(self, owner: [u8; 16]) -> bool {
        self.0[4..20] == owner
    }

    pub fn resumes(self, snapshot: [u8; 16]) -> bool {
        self.0[20..BODY_BYTES] == snapshot
    }

    fn tag(body: &[u8]) -> [u8; TAG_BYTES] {
        let hash = blake3::derive_key("brain memory inspect cursor v1", body);
        hash[..TAG_BYTES].try_into().expect("fixed cursor tag size")
    }
}

impl fmt::Debug for InspectCursor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InspectCursor")
            .field("collection", &self.collection())
            .field("position", &self.position())
            .finish_non_exhaustive()
    }
}

impl Serialize for InspectCursor {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for InspectCursor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CursorVisitor;

        impl Visitor<'_> for CursorVisitor {
            type Value = InspectCursor;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a {TOKEN_BYTES}-byte inspect cursor")
            }

            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<InspectCursor, E> {
                InspectCursor::decode(bytes).map_err(E::custom)
            }
        }

        deserializer.deserialize_bytes(CursorVisitor)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectCursors {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assertions: Option<InspectCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detect_findings: Option<InspectCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compose_used: Option<InspectCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compose_unused: Option<InspectCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compose_outcomes: Option<InspectCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admit_outcomes: Option<InspectCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admit_downgrades: Option<InspectCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admit_diagnostics: Option<InspectCursor>,
}

impl InspectCursors {
    pub fn iter(&self) -> impl Iterator<Item = (InspectCollection, InspectCursor)> {
        InspectCollection::ALL
            .into_iter()
            .zip([
                self.assertions,
                self.detect_findings,
                self.compose_used,
                self.compose_unused,
                self.compose_outcomes,
                self.admit_outcomes,
                self.admit_downgrades,
                self.admit_diagnostics,
            ])
            .filter_map(|(collection, cursor)| cursor.map(|cursor| (collection, cursor)))
    }

    pub fn is_empty(&self) -> bool {
        self.iter().next().is_none()
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "PageFields<T>", bound(deserialize = "T: Deserialize<'de>"))]
pub struct InspectPage<T> {
    rows: BoundedRows<T, ASSERTION_INSPECT_MAX_ROWS>,
    total: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    next: Option<InspectCursor>,
}

impl<T> InspectPage<T> {
    pub fn new(
        rows: Vec<T>,
        total: u32,
        next: Option<InspectCursor>,
    ) -> Result<Self, AssertionReadError> {
        let rows = BoundedRows::new(rows)?;
        let len = rows.0.len() as u32;
        if len > total {
            return Err(AssertionReadError::Total);
        }
        if (len == 0 && total != 0)
            || next.is_some_and(|cursor| {
                let position = u32::from(cursor.position());
                len == 0 || position < len || position >= total
            })
        {
            return Err(AssertionReadError::Page);
        }
        Ok(Self { rows, total, next })
    }

    pub fn rows(&self) -> &[T] {
        &self.rows.0
    }

    pub fn returned(&self) -> u32 {
        self.rows.0.len() as u32
    }

    pub const fn total(&self) -> u32 {
        self.total
    }

    pub const fn next(&self) -> Option<InspectCursor> {
        self.next
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PageFields<T> {
    rows: BoundedRows<T, ASSERTION_INSPECT_MAX_ROWS>,
    total: u32,
    next: Option<InspectCursor>,
}

impl<T> TryFrom<PageFields<T>> for InspectPage<T> {
    type Error = AssertionReadError;

    fn try_from(fields: PageFields<T>) -> Result<Self, Self::Error> {
        Self::new(fields.rows.0, fields.total, fields.next)
    }
}
