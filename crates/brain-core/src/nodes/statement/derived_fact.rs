use std::cmp::Ordering;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use super::{StatedTime, StatementObject, StatementValue};
use crate::ids::{EntityId, MemoryId, PredicateId};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum FactValidationError {
    #[error("fact evidence must start before its end")]
    InvalidEvidenceRange,
    #[error("fact evidence offset is too large to represent")]
    EvidenceOffsetOverflow,
    #[error("fact evidence ends beyond its source text")]
    EvidenceOutOfBounds,
    #[error("fact evidence endpoints must be UTF-8 character boundaries")]
    EvidenceNotCharBoundary,
    #[error("a canonical fact requires at least one evidence span")]
    MissingEvidence,
    #[error("a canonical fact object must be an entity or a scalar")]
    UnsupportedObject,
    #[error("a canonical fact float must be finite")]
    NonFiniteFloat,
}

/// A nonempty, half-open UTF-8 byte range in a source memory.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EvidenceSpan {
    memory_id: MemoryId,
    start: u32,
    end: u32,
}

impl EvidenceSpan {
    pub fn new(
        memory: MemoryId,
        text: &str,
        start: u32,
        end: u32,
    ) -> Result<Self, FactValidationError> {
        if start >= end {
            return Err(FactValidationError::InvalidEvidenceRange);
        }

        let start_byte =
            usize::try_from(start).map_err(|_| FactValidationError::EvidenceOffsetOverflow)?;
        let end_byte =
            usize::try_from(end).map_err(|_| FactValidationError::EvidenceOffsetOverflow)?;
        if end_byte > text.len() {
            return Err(FactValidationError::EvidenceOutOfBounds);
        }
        if !text.is_char_boundary(start_byte) || !text.is_char_boundary(end_byte) {
            return Err(FactValidationError::EvidenceNotCharBoundary);
        }

        Ok(Self {
            memory_id: memory,
            start,
            end,
        })
    }

    pub fn whole(memory: MemoryId, text: &str) -> Result<Self, FactValidationError> {
        let end =
            u32::try_from(text.len()).map_err(|_| FactValidationError::EvidenceOffsetOverflow)?;
        Self::new(memory, text, 0, end)
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    #[must_use]
    pub const fn start(&self) -> u32 {
        self.start
    }

    #[must_use]
    pub const fn end(&self) -> u32 {
        self.end
    }
}

/// An entity assertion backed by distinct source citations in first-seen order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CanonicalFact {
    subject: EntityId,
    predicate: PredicateId,
    object: StatementObject,
    evidence: Vec<EvidenceSpan>,
}

impl CanonicalFact {
    pub fn new(
        subject: EntityId,
        predicate: PredicateId,
        object: StatementObject,
        mut evidence: Vec<EvidenceSpan>,
    ) -> Result<Self, FactValidationError> {
        ObjectKey::from_object(&object)?;
        if evidence.is_empty() {
            return Err(FactValidationError::MissingEvidence);
        }
        if evidence.len() > 1 {
            let mut seen = HashSet::with_capacity(evidence.len());
            evidence.retain(|span| seen.insert(*span));
        }

        Ok(Self {
            subject,
            predicate,
            object,
            evidence,
        })
    }

    #[must_use]
    pub const fn subject(&self) -> EntityId {
        self.subject
    }

    #[must_use]
    pub const fn predicate(&self) -> PredicateId {
        self.predicate
    }

    #[must_use]
    pub const fn object(&self) -> &StatementObject {
        &self.object
    }

    #[must_use]
    pub fn evidence(&self) -> &[EvidenceSpan] {
        &self.evidence
    }
}

/// Type-sensitive identity of a resolved entity or a schema-normalized scalar.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FactObjectKey(ObjectKey<String, Vec<u8>>);

impl TryFrom<&StatementObject> for FactObjectKey {
    type Error = FactValidationError;

    fn try_from(object: &StatementObject) -> Result<Self, Self::Error> {
        Ok(Self(match ObjectKey::from_object(object)? {
            ObjectKey::Entity(id) => ObjectKey::Entity(id),
            ObjectKey::Text(text) => ObjectKey::Text(text.to_owned()),
            ObjectKey::Integer(value) => ObjectKey::Integer(value),
            ObjectKey::Float(value) => ObjectKey::Float(value),
            ObjectKey::Bool(value) => ObjectKey::Bool(value),
            ObjectKey::UnixNanos(value) => ObjectKey::UnixNanos(value),
            ObjectKey::Blob(bytes) => ObjectKey::Blob(bytes.to_vec()),
            ObjectKey::Time(time) => ObjectKey::Time(time.clone()),
        }))
    }
}

impl From<FactObjectKey> for StatementObject {
    fn from(key: FactObjectKey) -> Self {
        let value = match key.0 {
            ObjectKey::Entity(id) => return Self::Entity(id),
            ObjectKey::Text(text) => StatementValue::Text(text),
            ObjectKey::Integer(value) => StatementValue::Integer(value),
            ObjectKey::Float(value) => StatementValue::Float(value.0),
            ObjectKey::Bool(value) => StatementValue::Bool(value),
            ObjectKey::UnixNanos(value) => StatementValue::UnixNanos(value),
            ObjectKey::Blob(bytes) => StatementValue::Blob(bytes),
            ObjectKey::Time(time) => StatementValue::Time(time),
        };
        Self::Value(value)
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum ObjectKey<Text, Blob> {
    Entity(EntityId),
    Text(Text),
    Integer(i64),
    Float(FiniteFloat),
    Bool(bool),
    UnixNanos(u64),
    Blob(Blob),
    Time(StatedTime),
}

impl<'a> ObjectKey<&'a str, &'a [u8]> {
    fn from_object(object: &'a StatementObject) -> Result<Self, FactValidationError> {
        let value = match object {
            StatementObject::Entity(id) => return Ok(Self::Entity(*id)),
            StatementObject::Value(value) => value,
            StatementObject::Memory(_) | StatementObject::Statement(_) => {
                return Err(FactValidationError::UnsupportedObject);
            }
        };
        Ok(match value {
            StatementValue::Text(text) => Self::Text(text),
            StatementValue::Integer(value) => Self::Integer(*value),
            StatementValue::Float(value) => Self::Float(FiniteFloat::new(*value)?),
            StatementValue::Bool(value) => Self::Bool(*value),
            StatementValue::UnixNanos(value) => Self::UnixNanos(*value),
            StatementValue::Blob(bytes) => Self::Blob(bytes),
            StatementValue::Time(time) => Self::Time(time.clone()),
        })
    }
}

/// A finite numeric identity with one representation for zero.
#[derive(Clone, Copy, Debug)]
struct FiniteFloat(f64);

impl FiniteFloat {
    fn new(value: f64) -> Result<Self, FactValidationError> {
        if !value.is_finite() {
            return Err(FactValidationError::NonFiniteFloat);
        }
        Ok(Self(if value == 0.0 { 0.0 } else { value }))
    }
}

impl PartialEq for FiniteFloat {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for FiniteFloat {}

impl PartialOrd for FiniteFloat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FiniteFloat {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Hash for FiniteFloat {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}
