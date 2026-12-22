use brain_core::nodes::{statement::EvidenceSpan, Assertion};
use brain_core::{EntityId, MemoryId, Polarity, StatementObject, StatementValue};

/// An extracted statement that helped retrieve a memory, as rendered text.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchedStatement {
    /// The rendered subject, predicate, and object.
    pub text: String,
    /// The subject spelling cited by the recalled memory.
    pub subject: String,
    /// Absolute event time when the statement supplies one.
    pub event_at_unix_nanos: Option<u64>,
    /// Whether the statement affirms or denies what `text` renders.
    pub polarity: brain_core::nodes::Polarity,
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
