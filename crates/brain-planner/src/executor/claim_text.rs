use brain_core::{EntityId, Polarity, StatementObject, StatementValue};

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
        },
    };
    (text, None)
}

/// Denial renders likes as “does not like”, has as “does not have”, and is as
/// “is not”. Every other denied predicate uses `not (subject predicate object)`.
pub fn fact_text(subject: &str, predicate: &str, object: &str, polarity: Polarity) -> String {
    let predicate = match (polarity, predicate) {
        (Polarity::Affirmed, predicate) => predicate,
        (Polarity::Denied, "likes") => "does not like",
        (Polarity::Denied, "has") => "does not have",
        (Polarity::Denied, "is") => "is not",
        (Polarity::Denied, predicate) => return format!("not ({subject} {predicate} {object})"),
    };
    format!("{subject} {predicate} {object}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryId, StatementId};

    #[test]
    fn matched_statements_render_cap_predicate_text() {
        for (predicate, object, polarity, expected) in [
            ("has", "a cat", Polarity::Denied, "Ana does not have a cat"),
            ("is", "tall", Polarity::Denied, "Ana is not tall"),
            ("likes", "coffee", Polarity::Affirmed, "Ana likes coffee"),
            (
                "likes",
                "coffee",
                Polarity::Denied,
                "Ana does not like coffee",
            ),
            ("passes", "salt", Polarity::Denied, "not (Ana passes salt)"),
        ] {
            assert_eq!(fact_text("Ana", predicate, object, polarity), expected);
        }
    }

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
