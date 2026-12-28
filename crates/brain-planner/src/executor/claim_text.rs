use std::collections::HashMap;

use brain_core::nodes::{statement::EvidenceSpan, Assertion, PropertyValues};
use brain_core::{
    ClaimModality, EntityId, EntityTypeId, MemoryId, Polarity, PredicateId, StatementId,
    StatementKind, StatementObject, StatementValue,
};
use brain_metadata::sets::MemberCurrency;

/// An extracted statement that helped retrieve a memory, as rendered text.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchedStatement {
    /// The stored statement this renders.
    pub statement: StatementId,
    /// The rendered subject, predicate, and object.
    pub text: String,
    /// The subject spelling cited by the recalled memory.
    pub subject: String,
    /// Absolute event time when the statement supplies one.
    pub event_at_unix_nanos: Option<u64>,
    /// Whether the statement affirms or denies what `text` renders.
    pub polarity: brain_core::nodes::Polarity,
}

/// Most citing memories a described claim lists.
pub const MAX_LISTED_SOURCES: usize = 3;
/// Most classes an entity label carries.
pub const MAX_LABEL_CLASSES: usize = 2;

/// A stored statement as a recall reads it: who holds what under which
/// relation, how it is qualified, whether it is in force at the read time, and
/// which memories the reader may see citing it.
#[derive(Clone, Debug, PartialEq)]
pub struct StatedClaim {
    pub statement: StatementId,
    /// The subject entity; `None` for a subject that is not a resolved entity.
    pub holder: Option<EntityId>,
    pub predicate: PredicateId,
    pub value: StatementObject,
    pub kind: StatementKind,
    pub polarity: Polarity,
    pub modality: ClaimModality,
    /// The entity that stated the claim in its memory; `None` when the
    /// memory names no stating entity.
    pub stated_by: Option<EntityId>,
    pub event_at_unix_nanos: Option<u64>,
    pub assertion_times: Vec<brain_protocol::ops::statement::CitedAssertionTime>,
    pub currency: MemberCurrency,
    /// Citing memories the reader is admitted to, counted over at most
    /// [`MAX_SOURCE_READS`] citations.
    pub source_count: u32,
    /// The earliest-recorded of them, at most [`MAX_LISTED_SOURCES`].
    pub sources: Vec<MemoryId>,
}

/// Most citations of one claim whose memories a recall reads to count and
/// list its sources.
pub const MAX_SOURCE_READS: usize = 16;

/// What a relation is, as a claim reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelationClass {
    /// `brain:holds`: the holder stands in a lasting relation to the value: a
    /// possession, a kinship, a membership or a part.
    Holding,
    /// A stated property of the holder, one value at a time or many.
    Property(PropertyValues),
    /// A predicate sense the store coined from a source's wording.
    Sense,
    /// A predicate the space's schema declares.
    Declared,
}

/// A relation's readable label and class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationLabel {
    pub label: String,
    pub class: RelationClass,
}

/// An entity as a recall's reader may name it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EntityLabel {
    /// The spelling a memory the reader is admitted to cites it by; `None`
    /// when no such spelling was read.
    pub name: Option<String>,
    /// Its open, coarse kind (`person`, `thing`, ...).
    pub kind: Option<String>,
    /// Its classes (`dog`, `tournament`), at most [`MAX_LABEL_CLASSES`].
    pub classes: Vec<String>,
}

/// The labels the claims and sets of one recall refer to, each read once.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClaimLabels {
    pub entities: HashMap<EntityId, EntityLabel>,
    pub relations: HashMap<PredicateId, RelationLabel>,
    /// The name of every class a set span reads.
    pub classes: HashMap<EntityTypeId, String>,
    /// The session ordinal of every listed source and occurrence memory.
    pub ordinals: HashMap<MemoryId, Option<u64>>,
}

impl ClaimLabels {
    #[must_use]
    pub fn entity(&self, id: EntityId) -> Option<&EntityLabel> {
        self.entities.get(&id)
    }

    #[must_use]
    pub fn relation(&self, id: PredicateId) -> Option<&RelationLabel> {
        self.relations.get(&id)
    }

    #[must_use]
    pub fn class(&self, id: EntityTypeId) -> Option<&str> {
        self.classes.get(&id).map(String::as_str)
    }

    #[must_use]
    pub fn ordinal(&self, memory: MemoryId) -> Option<u64> {
        self.ordinals.get(&memory).copied().flatten()
    }
}

/// The modality a stored claim modality reports.
#[must_use]
pub const fn claim_modality(modality: ClaimModality) -> brain_core::nodes::Modality {
    use brain_core::nodes::Modality;
    match modality {
        ClaimModality::Actual => Modality::Actual,
        ClaimModality::Intended => Modality::Intended,
        ClaimModality::Scheduled => Modality::Scheduled,
        ClaimModality::Required => Modality::Required,
        ClaimModality::Permitted => Modality::Permitted,
        ClaimModality::Possible => Modality::Possible,
        ClaimModality::Expected => Modality::Expected,
        ClaimModality::Desired => Modality::Desired,
        ClaimModality::Counterfactual => Modality::Counterfactual,
        ClaimModality::Recommended => Modality::Recommended,
    }
}

/// The scalar display and optional entity reference of a claim object.
pub fn claim_object_display(object: &StatementObject) -> (String, Option<EntityId>) {
    let text = match object {
        StatementObject::Entity(id) => return (String::new(), Some(*id)),
        StatementObject::Memory(_) | StatementObject::Statement(_) => String::new(),
        StatementObject::Value(value) => match value {
            StatementValue::Text(text) => text.clone(),
            StatementValue::Integer(value) => value.to_string(),
            StatementValue::Float(value) => value.to_string(),
            StatementValue::Bool(value) => value.to_string(),
            StatementValue::UnixNanos(value) => value.to_string(),
            StatementValue::Blob(bytes) => format!("<{} bytes>", bytes.len()),
            StatementValue::Time(time) => time.to_string(),
        },
    };
    (text, None)
}

/// Assertion display text and its proof in the original memory.
pub struct CitedClaim<'a> {
    text: &'a str,
    witness: EvidenceSpan,
}

impl<'a> CitedClaim<'a> {
    pub fn new(assertion: &'a Assertion, memory: MemoryId, source: &str) -> Option<Self> {
        let span = assertion.span();
        let witness = EvidenceSpan::new(memory, source, span.start(), span.end()).ok()?;
        Some(Self {
            text: assertion.text(),
            witness,
        })
    }

    pub const fn text(&self) -> &'a str {
        self.text
    }

    pub const fn witness(&self) -> EvidenceSpan {
        self.witness
    }
}

/// A separately authored statement has a typed polarity and a structured object.
pub fn authored_fact_text(
    subject: &str,
    predicate: &str,
    object: &str,
    polarity: Polarity,
) -> String {
    match polarity {
        Polarity::Affirmed => format!("{subject} {predicate} {object}"),
        Polarity::Denied => format!("not ({subject} {predicate} {object})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::StatementId;

    #[test]
    fn matched_statements_render_cap_object_display() {
        for (value, expected) in [
            (StatementValue::Text("coffee".into()), "coffee"),
            (StatementValue::Integer(-12), "-12"),
            (StatementValue::Float(2.5), "2.5"),
            (StatementValue::Bool(true), "true"),
            (StatementValue::UnixNanos(42), "42"),
            (StatementValue::Blob(vec![1, 2, 3]), "<3 bytes>"),
        ] {
            assert_eq!(
                claim_object_display(&StatementObject::Value(value)),
                (expected.into(), None)
            );
        }
        for reference in [
            StatementObject::Memory(MemoryId::pack(7, 1, 1)),
            StatementObject::Statement(StatementId::from([1; 16])),
        ] {
            assert_eq!(claim_object_display(&reference), (String::new(), None));
        }
        let entity = EntityId::new();
        assert_eq!(
            claim_object_display(&StatementObject::Entity(entity)),
            (String::new(), Some(entity))
        );
    }
}
