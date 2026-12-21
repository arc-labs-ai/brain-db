use serde_json::{json, Value};

pub fn quote_fact(quote: &str, predicate: &str, who: &str) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": predicate, "definition": predicate, "symmetric": false},
        "roles": [], "circumstances": [], "polarity": "positive", "modality": "actual",
        "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": who, "relayed_by": null}
    })
}
