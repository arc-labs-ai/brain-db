use serde_json::{json, Value};

pub fn fixture_prompt(request: &Value) -> Option<Value> {
    read_prompt(
        request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| message["content"].as_str()),
    )
}

pub fn read_prompt<'a>(messages: impl Iterator<Item = &'a str>) -> Option<Value> {
    let parts: Vec<Value> = messages
        .filter_map(|message| serde_json::from_str(message).ok())
        .collect();
    let memory = parts.iter().find(|value| value["sentences"].is_array())?;
    let task = parts
        .iter()
        .find(|value| value["instruction"].is_string())?;
    let text = memory["text"].as_str()?;
    let bytes: Vec<_> = text
        .char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(text.len()))
        .collect();
    let hints: Vec<_> = task["hints"].as_array().into_iter().flatten().enumerate().filter_map(|(index, hit)| {
        let start = *bytes.get(hit["span"]["start"].as_u64()? as usize)?;
        let end = *bytes.get(hit["span"]["end"].as_u64()? as usize)?;
        Some(json!({
            "span_id": index, "label": index, "start": start, "end": end, "text": hit["text"],
            "score": hit["confidence"], "entity_type": hit["entity_type"], "group": hit["group"],
        }))
    }).collect();
    let labels: Vec<_> = hints.iter().map(|hit| json!({"id": hit["label"], "entity_type": hit["entity_type"], "group": hit["group"]})).collect();
    Some(json!({
        "utterance": text, "source": memory,
        "findings": hints, "labels": labels, "predicates": task["predicates"].as_array().cloned().unwrap_or_default(),
        "followup": task["target_mentions"].is_array(),
    }))
}

/// Fixture declarations use native assertion fields. Provider replies use source quotes.
pub fn quote_reply(prompt: &Value, candidates: Vec<Value>) -> Value {
    if prompt["followup"] == true {
        return json!({"assertions": []});
    }
    let (mut names, candidates): (Vec<_>, Vec<_>) = candidates
        .into_iter()
        .partition(|row| row.get("name").is_some() && row.get("quote").is_none());
    let text = prompt["utterance"].as_str().unwrap_or_default();
    let creator = prompt["source"]["creator"]
        .as_str()
        .unwrap_or("unknown creator");
    let mut circumstance_names = Vec::new();
    let assertions: Vec<_> = candidates.into_iter().map(|row| {
        if !row.is_object() || row.get("quote").is_some() {
            return row;
        }
        let quote = row["text"].as_str().or_else(|| reference_text(prompt, text, &row["span"])).unwrap_or_default();
        let predicate = &row["predicate"];
        let mut time = json!({
            "value": null, "precision": "unknown", "anchor": "time unstated", "quote": null,
            "rule": null
        });
        let roles: Vec<_> = row["roles"].as_array().into_iter().flatten().filter_map(|slot| {
            let label = slot["label"].as_str().or_else(|| slot["slot"].as_str())?;
            let mut value = surface(prompt, text, &slot["value"])?;
            value["role"] = json!(label);
            // A quoted referring role states its description, null when it
            // gives none; a typed amount carries none.
            if value.get("quote").is_some() && value.get("quantity").is_none() {
                value["description"] = json!(null);
            }
            Some(value)
        }).collect();
        let mut circumstances = Vec::new();
        for slot in row["circumstances"].as_array().into_iter().flatten() {
            if let Some(source) = slot["value"].get("time") {
                time = json!({
                    "value": source["value"],
                    "precision": if source["value"].is_null() { json!("unknown") } else { source["precision"].clone() },
                    "anchor": source["anchor"].as_str().or_else(|| source["value"].is_null().then_some("time unstated")),
                    "quote": source["text"].as_str().or_else(|| reference_text(prompt, text, &source["span"])),
                    "rule": null,
                    "approximate": source["approximate"].as_bool().unwrap_or(false),
                });
            } else if let (Some(kind), Some(mut value)) = (slot["slot"].as_str(), surface(prompt, text, &slot["value"])) {
                // A circumstance carries its words and part; the referent it
                // names is listed among the memory's names with its kind.
                if let Some(fields) = value.as_object_mut() {
                    if let (Some(name), Some(referent)) = (fields.remove("name"), fields.remove("kind")) {
                        circumstance_names.push(json!({"name": name, "kind": referent}));
                    }
                }
                value["kind"] = json!(kind);
                circumstances.push(value);
                let quantity = &slot["value"]["quantity"];
                if let Some(role) = quantity["of"]["role"].as_str() {
                    circumstances.push(json!({"kind": "quantity_of", "value": role}));
                    if let Some(quote) = reference_text(prompt, text, &quantity["spans"]["of"]) {
                        circumstances.push(json!({"kind": "quantity_referent", "quote": quote}));
                    }
                }
            }
        }
        let mut who = creator;
        let mut relayed_by = None;
        let mut basis = "stated";
        for step in row["attribution"].as_array().into_iter().flatten() {
            if step["basis"] == "inferred" { basis = "inferred"; }
            if let Some(name) = step["agent"]["literal"].as_str().or_else(|| reference_text(prompt, text, &step["agent"]["entity"])) {
                who = name;
                if creator != name && creator != "unknown creator" {
                    relayed_by = Some(creator);
                }
            }
        }
        let links: Vec<_> = row["links"].as_array().into_iter().flatten().filter_map(|link| {
            Some(json!({"relation": link["kind"], "target": format!("local-{}", link["target"].as_u64()?)}))
        }).collect();
        json!({
            "id": row["id"].as_u64().map(|id| format!("local-{id}")),
            "quote": quote,
            "predicate": {
                "base_form": predicate["base_form"].as_str().unwrap_or("mention"),
                "definition": predicate["definition"].as_str().unwrap_or("mention a subject"),
                "symmetric": false,
            },
            "roles": roles, "circumstances": circumstances, "time": time,
            "source": {"who": who, "relayed_by": relayed_by},
            "polarity": row["polarity"], "modality": row["modality"], "recurrence": row["recurrence"], "property": null,
            "basis": basis, "links": links, "value_time": null,
        })
    }).collect();
    names.extend(circumstance_names);
    json!({"assertions": assertions, "names": names})
}

fn reference_text<'a>(prompt: &'a Value, text: &'a str, reference: &'a Value) -> Option<&'a str> {
    if let Some(quote) = reference["quote"].as_str() {
        return Some(quote);
    }
    if let Some(id) = reference["span_id"].as_u64() {
        return prompt["findings"][id as usize]["text"].as_str();
    }
    text.get(reference["start"].as_u64()? as usize..reference["end"].as_u64()? as usize)
}

fn surface(prompt: &Value, text: &str, slot: &Value) -> Option<Value> {
    if let Some(entity) = slot.get("entity") {
        if let Some(role) = entity.as_str().or_else(|| entity["source_role"].as_str()) {
            if role == "audience" {
                let mut primary = prompt["source"]["audience"]
                    .as_array()?
                    .iter()
                    .filter(|member| member["primary"] == true);
                let name = primary.next()?["agent"].as_str()?;
                return primary.next().is_none().then(|| json!({"value": name}));
            }
            return prompt["source"][role]
                .as_str()
                .map(|name| json!({"value": name}));
        }
        // A referent is named with the kind the fixture gives it, as the
        // composer names every referent it can place: the entity's own kind,
        // else the kind scripted for its detected name.
        return reference_text(prompt, text, entity).map(|name| {
            match entity["kind"]
                .as_str()
                .or_else(|| prompt["kinds"][name].as_str())
            {
                Some(kind) => json!({"quote": name, "name": name, "kind": kind}),
                None => json!({"quote": name}),
            }
        });
    }
    if let Some(literal) = slot.get("literal") {
        let mut surface = reference_text(prompt, text, &literal["citation"])
            .map(|quote| json!({"quote": quote}))
            .or_else(|| {
                literal["text"]
                    .as_str()
                    .map(|value| json!({"value": value}))
            })?;
        // A fixture types an amount the way the composer labels it.
        if let Some(typed) = slot.get("typed") {
            surface["quantity"] = typed.clone();
        }
        return Some(surface);
    }
    if let Some(quantity) = slot.get("quantity") {
        let mut surface = reference_text(prompt, text, &quantity["citation"])
            .map(|quote| json!({"quote": quote}))
            .or_else(|| Some(json!({"value": format!("{} {}", quantity["value"].as_str()?, quantity["unit"]["text"].as_str()?)})))?;
        surface["quantity"] = typed_quantity(quantity)?;
        return Some(surface);
    }
    None
}

/// The composer's typed label for a native quantity value.
fn typed_quantity(quantity: &Value) -> Option<Value> {
    let amount = &quantity["value"];
    let range = amount.get("range").unwrap_or(amount);
    let (value, high) = match amount.as_str().or_else(|| amount["value"].as_str()) {
        Some(value) => (value, None),
        None => (range["low"].as_str()?, Some(range["high"].as_str()?)),
    };
    let bound = match (high, quantity["bound"].as_str()) {
        (Some(_), _) => "range",
        (None, Some("approximate")) => "approx",
        (None, Some("at_least")) => "min",
        (None, Some("at_most")) => "max",
        (None, _) => "exact",
    };
    Some(json!({
        "value": value, "high": high, "unit": quantity["unit"]["text"], "bound": bound,
        "property": quantity["property"], "duration": null,
    }))
}
