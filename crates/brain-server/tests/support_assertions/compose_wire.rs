use serde_json::{json, Value};

/// Encode the existing assertion fixture descriptions as one provider reply.
pub fn lean_reply(prompt: &Value, candidates: Vec<Value>) -> Value {
    let window_start = prompt["window"]["start"].as_u64().unwrap_or(0);
    let utterance = prompt["utterance"].as_str().unwrap_or_default();
    let ids: Vec<_> = candidates.iter().map(|row| row["id"].as_u64()).collect();
    let mut predicates = Vec::new();
    let assertions: Vec<_> = candidates
        .into_iter()
        .map(|mut row| {
            let Some(fields) = row.as_object_mut() else {
                return row;
            };
            let fact = fields.remove("span").unwrap_or_default();
            let fact = if fact.get("span_id").is_some() {
                prompt["findings"].as_array().into_iter().flatten()
                    .find(|finding| finding["span_id"] == fact["span_id"])
                    .map_or_else(|| json!({"start": 0, "end": 0}), |finding| {
                        json!({"start": finding["start"], "end": finding["end"]})
                    })
            } else {
                shifted(fact, window_start)
            };
            if fields.remove("text").as_ref().and_then(Value::as_str) == Some("") {
                return Value::Null;
            }
            let mut predicate = fields.remove("predicate").unwrap_or_default();
            let mut parts = Vec::new();
            let key = if let Some(predicate) = predicate.as_object_mut() {
                if predicate.contains_key("lemma") {
                    fields.insert("lemma".into(), Value::Null);
                }
                if let Some(span) = predicate.remove("span").filter(|span| !span.is_null()) {
                    let span = if span.get("span_id").is_some() {
                        let finding = prompt["findings"].as_array().unwrap().iter()
                            .find(|row| row["span_id"] == span["span_id"]).unwrap();
                        json!({"start": finding["start"], "end": finding["end"]})
                    } else {
                        shifted(span, window_start)
                    };
                    parts.push(json!({"predicate_span": span}));
                }
                let mut sense = json!({"base_form": predicate["base_form"], "definition": predicate["definition"]});
                if let Some(id) = predicate["resolution"].get("declared") {
                    sense["declared_id"] = id.clone();
                }
                let index = predicates.iter().position(|entry| *entry == sense)
                    .unwrap_or_else(|| {
                        predicates.push(sense);
                        predicates.len() - 1
                    });
                json!(index + 1)
            } else {
                Value::Null
            };
            for mut link in take_array(fields, "links") {
                remap(&mut link["target"], &ids);
                parts.push(json!({"link": link}));
            }
            for mut attribution in take_array(fields, "attribution") {
                let span = shifted(attribution["span"].take(), window_start);
                if let Some(text) = attribution["agent"].get_mut("literal") {
                    *text = if surface(&span, utterance) == text.as_str() && !span.is_null() {
                        span.clone()
                    } else {
                        json!({"text": text})
                    };
                }
                attribution["span"] = span;
                parts.push(json!({"attribution": attribution}));
            }
            if fields.remove("nested") == Some(Value::Bool(true)) {
                parts.push(json!("nested"));
            }
            let mut slots = take_array(fields, "roles");
            slots.extend(take_array(fields, "circumstances"));
            for slot in &mut slots {
                lean_slot(&mut slot["value"], window_start, utterance, &ids);
            }
            fields.remove("id");
            fields.remove("schema_generation");
            fields.insert("predicate_key".into(), key);
            fields.insert("fact".into(), json!({"spans": [fact]}));
            fields.insert("slots".into(), json!(slots));
            fields.insert("parts".into(), json!(parts));
            row
        })
        .collect();
    for (index, row) in predicates.iter_mut().enumerate() {
        row["key"] = json!(index + 1);
    }
    json!({"predicates": predicates, "assertions": assertions})
}

fn take_array(fields: &mut serde_json::Map<String, Value>, key: &str) -> Vec<Value> {
    match fields.remove(key) {
        Some(Value::Array(values)) => values,
        _ => Vec::new(),
    }
}

fn shifted(mut span: Value, window_start: u64) -> Value {
    if window_start > 0 && span.get("start").is_some() {
        for key in ["start", "end"] {
            if let Some(offset) = span[key].as_u64() {
                span[key] = json!(offset
                    .checked_sub(window_start)
                    .unwrap_or(u64::from(u32::MAX)));
            }
        }
    }
    span
}

fn remap(target: &mut Value, ids: &[Option<u64>]) -> bool {
    if let Some(id) = target.as_u64() {
        if let Some(index) = ids.iter().position(|found| *found == Some(id)) {
            *target = json!(index + 1);
            return true;
        }
    }
    false
}

fn surface<'a>(span: &Value, text: &'a str) -> Option<&'a str> {
    text.get(span["start"].as_u64()? as usize..span["end"].as_u64()? as usize)
}

fn lean_slot(value: &mut Value, base: u64, text: &str, ids: &[Option<u64>]) {
    if let Some(entity) = value.get_mut("entity").and_then(Value::as_object_mut) {
        if entity.contains_key("span_id") {
            entity.entry("proposed_type").or_insert(Value::Null);
        }
    }
    if let Some(literal) = value.get_mut("literal").filter(|value| value.is_object()) {
        let citation = shifted(literal["citation"].take(), base);
        let quoted = citation.is_object();
        *literal = if quoted {
            citation
        } else {
            json!({"text": literal["text"], "citation": citation})
        };
    }
    if let Some(assertion) = value.get_mut("assertion").filter(|value| value.is_object()) {
        assertion["citation"] = shifted(assertion["citation"].take(), base);
        remap(&mut assertion["id"], ids);
    }
    if let Some(time) = value.get_mut("time").filter(|value| value.is_object()) {
        let text = time
            .as_object_mut()
            .unwrap()
            .remove("text")
            .unwrap_or_default();
        time["span"] = shifted(time["span"].take(), base);
        let mut parts = Vec::new();
        if time["span"].is_null() && !text.is_null() {
            parts.push(json!({"text": text}));
        }
        let mut anchor = time
            .as_object_mut()
            .unwrap()
            .remove("anchor")
            .unwrap_or_default();
        if anchor.is_object() {
            let target = &mut anchor["target"];
            if target.is_u64() && !remap(target, ids) && base > 0 {
                *target = json!({"carried": target});
            }
        }
        if !anchor.is_null() {
            parts.push(json!({"anchor": anchor}));
        }
        time["parts"] = json!(parts);
    }
    if let Some(quantity) = value.get_mut("quantity").filter(|value| value.is_object()) {
        let mut spans = quantity
            .as_object_mut()
            .unwrap()
            .remove("spans")
            .unwrap_or_default();
        let magnitude_span = shifted(spans["value"].take(), base);
        let unit_span = shifted(spans["unit"].take(), base);
        let unit = &mut quantity["unit"];
        if unit.is_object() {
            let unit_text = unit
                .as_object_mut()
                .unwrap()
                .remove("text")
                .unwrap_or_default();
            unit["surface"] = if unit_span.is_object() {
                unit_span
            } else {
                json!({"text": unit_text})
            };
        }
        let fields = quantity.as_object_mut().unwrap();
        if let Some(range) = fields.remove("range") {
            fields.insert("magnitude".into(), json!({"range": range}));
            fields.insert("value_span".into(), magnitude_span);
        } else if let Some(value) = fields.remove("value") {
            if magnitude_span.get("start").is_some()
                && surface(&magnitude_span, text) == value.as_str()
            {
                fields.insert("magnitude".into(), json!({"span": magnitude_span}));
                fields.insert("value_span".into(), Value::Null);
            } else {
                fields.insert("magnitude".into(), json!({"value": value}));
                fields.insert("value_span".into(), magnitude_span);
            }
        }
        quantity["of_span"] = shifted(spans["of"].take(), base);
        quantity["citation"] = shifted(quantity["citation"].take(), base);
        if quantity["subset_of"].is_object() {
            remap(&mut quantity["subset_of"]["assertion"], ids);
        }
    }
}
