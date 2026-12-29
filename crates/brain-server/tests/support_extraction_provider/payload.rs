use serde_json::{json, Value};

pub const TURN: &str = "Zoë reports that Alice catalogued cobalt for family in Paris in 2024.";
pub const QUESTION: &str = "Which affiliation changed?";

pub fn extraction(malformed: bool, organized: bool) -> Value {
    json!({
        "version": 1, "records": [],
        "entities": [
            {"name": "Alice", "type": "fixture:Person", "confidence": 0.99},
            {"name": "family", "type": "fixture:Concept", "confidence": 0.99},
            {"name": "family", "type": "fixture:Organization", "confidence": 0.99}
        ],
        "statements": [{
            "subject": "Zoë", "predicate": "brain:catalogued", "object": "cobalt",
            "object_is_entity": false, "kind": "fact", "confidence": 0.99,
            "event_at": null, "subject_is_self": false, "retract": false, "is_stateful": false,
            "roles": {
                "actor": if malformed { "Bob" } else { "Alice" },
                "predicate": "catalogued", "object": "cobalt", "place": "Paris",
                "time": "2024", "time_precision": "year", "reporter": "Zoë"
            }
        }],
        "relations": if organized { json!([
            {"relation_type": "brain:related_to", "from": "Alice", "to": "family", "confidence": 0.99}
        ]) } else { json!([]) },
        "questions": if organized { json!([{"question": QUESTION, "answer": "catalogued cobalt"}]) } else { json!([]) },
        "hyde_questions": []
    })
}
