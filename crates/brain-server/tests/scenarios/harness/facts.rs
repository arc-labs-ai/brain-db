//! Builders for compose documents in the provider's wire shape (the compose
//! response schema): facts with their roles, property, time and source; the
//! names a memory mentions; the questions it answers and contrast questions.
//!
//! A builder writes only what a model writes: quotes, names and kinds as
//! text. Brain validates the document as it would a model's.

use serde_json::{json, Value};

use super::composer::Reply;

/// A referent kind, as `name_kinds` lists the system referent labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Person,
    Organization,
    Place,
    Thing,
}

impl Kind {
    pub fn key(self) -> &'static str {
        match self {
            Self::Person => "person",
            Self::Organization => "organization",
            Self::Place => "place",
            Self::Thing => "thing",
        }
    }

    /// The detection prompt of the system label this kind names.
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Person => "named person",
            Self::Organization => "named organisation or group",
            Self::Place => "named place",
            Self::Thing => "named thing or product",
        }
    }
}

/// One role filler: quoted words, an optional referent name and kind, and
/// what the words refer to.
#[derive(Clone, Debug)]
pub struct Role {
    value: Value,
}

impl Role {
    /// Words quoted verbatim that name the referent `kind` by themselves.
    pub fn named(quote: &str, kind: Kind) -> Self {
        Self::called(quote, quote, kind)
    }

    /// Words quoted verbatim that name the referent `name` of `kind`: part of
    /// the name ("Priya" for `Priya Raman`), the name with the words around
    /// it ("the Harbor Clinic"), or another name the memory states beside it
    /// ("Bobby" for `Robert Mensah`).
    pub fn called(quote: &str, name: &str, kind: Kind) -> Self {
        Self {
            value: json!({"quote": quote, "name": name, "kind": kind.key(), "ref": "named"}),
        }
    }

    /// Words quoted verbatim that describe a known referent no name
    /// identifies ("the boat", "two ferrets"), by `description`, words of the
    /// memory text.
    pub fn described(quote: &str, description: &str) -> Self {
        Self {
            value: json!({"quote": quote, "description": description, "ref": "described",
                          "identity": "known"}),
        }
    }

    /// Words quoted verbatim that stand in for the referent `name` named
    /// elsewhere, in the memory or an earlier turn of its session.
    pub fn pro_form(quote: &str, name: &str, kind: Kind) -> Self {
        Self {
            value: json!({"quote": quote, "name": name, "kind": kind.key(), "ref": "pro_form",
                          "identity": "known"}),
        }
    }

    /// Words quoted verbatim that name no referent: a literal value, declared
    /// to mean no individual.
    pub fn literal(quote: &str) -> Self {
        Self {
            value: json!({"quote": quote, "ref": "described", "identity": "generic"}),
        }
    }

    /// A value the memory does not quote.
    pub fn value(text: &str) -> Self {
        Self {
            value: json!({"value": text}),
        }
    }

    /// The role exactly as `value` gives it, for shapes no builder writes.
    pub fn raw(value: Value) -> Self {
        Self { value }
    }

    /// The referent the role's own words `quote` mark as having the filler
    /// ("my", "Velk's", "your"), as `reference` labels them; `name` names it,
    /// `None` for a speaker or an addressee.
    pub fn held_by(mut self, quote: &str, reference: &str, name: Option<&str>) -> Self {
        self.value["holder"] = json!({"quote": quote, "ref": reference, "name": name});
        self
    }

    /// What kind of thing the named referent is, in words of the memory
    /// text ("ferries" for "the Fjordline ferries").
    pub fn describe(mut self, description: &str) -> Self {
        self.value["description"] = json!(description);
        self
    }

    /// Cites the known entity the compose call offered under `name`, as a
    /// composer reading the offer would; null when the call offered none.
    pub fn citing(mut self, name: &str) -> Self {
        self.value["known"] = json!(format!("cite:{name}"));
        self
    }

    /// The plainest generic noun for what the referent is ("ferret",
    /// "subsidiary").
    pub fn class(mut self, class: &str) -> Self {
        self.value["class"] = json!(class);
        self
    }

    /// Sets `field` to `value`, for shapes no builder writes.
    pub fn with(mut self, field: &str, value: Value) -> Self {
        self.value[field] = value;
        self
    }

    fn in_slot(&self, slot: &str) -> Value {
        let mut value = self.value.clone();
        value["role"] = json!(slot);
        // A quoted referring role states its description, null when it gives
        // none; a typed amount carries none.
        let referring = value.get("quote").is_some() && value.get("quantity").is_none();
        if referring && value.get("description").is_none() {
            value["description"] = json!(null);
        }
        value
    }
}

/// When a fact holds or happened, in the wire `time` object.
#[derive(Clone, Debug)]
pub struct Time(Value);

impl Time {
    /// No time is stated and none can be inferred.
    pub fn unstated() -> Self {
        Self(
            json!({"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null}),
        )
    }

    /// An EDTF day the text states in the words `quote`.
    pub fn day(value: &str, quote: &str) -> Self {
        Self(
            json!({"value": value, "precision": "day", "anchor": "explicit date", "quote": quote, "rule": null}),
        )
    }

    /// A state dated as of the memory's creation day.
    pub fn as_of(value: &str) -> Self {
        Self(
            json!({"value": value, "precision": "day", "anchor": "as of created_at", "quote": null, "rule": null}),
        )
    }

    /// A year the text states.
    pub fn year(value: &str, quote: &str) -> Self {
        Self(
            json!({"value": value, "precision": "year", "anchor": "explicit year", "quote": quote, "rule": null}),
        )
    }

    /// A repetition stated as an RFC 5545 rule with no single date.
    pub fn recurring(rule: &str, quote: &str) -> Self {
        Self(
            json!({"value": null, "precision": "unknown", "anchor": "repeats", "quote": quote, "rule": rule}),
        )
    }

    /// Time words the text states without a value the composer resolved.
    pub fn unresolved(quote: &str) -> Self {
        Self(
            json!({"value": null, "precision": "unknown", "anchor": "time unstated", "quote": quote, "rule": null}),
        )
    }

    /// The time object exactly as `value` gives it.
    pub fn raw(value: Value) -> Self {
        Self(value)
    }
}

/// How many values of a property its holder holds at once.
#[derive(Clone, Copy, Debug)]
pub enum Values {
    One,
    Many,
}

/// One composed fact.
#[derive(Clone, Debug)]
pub struct Fact {
    value: Value,
}

impl Fact {
    /// A positive, actual, single, stated fact quoting `quote`, with the
    /// predicate `base_form` meaning `definition`, at no stated time.
    pub fn new(quote: &str, base_form: &str, definition: &str) -> Self {
        Self {
            value: json!({
                "id": null, "quote": quote,
                "predicate": {"base_form": base_form, "definition": definition, "symmetric": false},
                "roles": [], "circumstances": [], "polarity": "positive",
                "modality": "actual", "recurrence": "single", "property": null,
                "basis": "stated", "links": [], "value_time": null,
                "time": Time::unstated().0,
                "source": {"who": null, "relayed_by": null}
            }),
        }
    }

    pub fn role(mut self, slot: &str, role: Role) -> Self {
        self.push("roles", role.in_slot(slot));
        self
    }

    pub fn subject(self, role: Role) -> Self {
        self.role("subject", role)
    }

    pub fn object(self, role: Role) -> Self {
        self.role("object", role)
    }

    pub fn symmetric(mut self) -> Self {
        self.value["predicate"]["symmetric"] = json!(true);
        self
    }

    pub fn property(mut self, name: &str, values: Values) -> Self {
        let values = match values {
            Values::One => "one",
            Values::Many => "many",
        };
        self.value["property"] = json!({"name": name, "values": values, "known": null});
        self
    }

    /// The fact states a value of the offered known property named `name`
    /// and cites it, as a composer reading the offer does.
    pub fn citing(mut self, name: &str) -> Self {
        self.value["property"] =
            json!({"name": name, "values": "one", "known": format!("cite:{name}")});
        self
    }

    /// The fact states that its subject stands in a lasting relation to its
    /// object: a possession, a kinship, a membership or a part.
    pub fn holding(mut self) -> Self {
        self.value["holding"] = json!(true);
        self
    }

    pub fn negative(mut self) -> Self {
        self.value["polarity"] = json!("negative");
        self
    }

    pub fn modality(mut self, modality: &str) -> Self {
        self.value["modality"] = json!(modality);
        self
    }

    pub fn inferred(mut self) -> Self {
        self.value["basis"] = json!("inferred");
        self
    }

    pub fn at(mut self, time: Time) -> Self {
        if time.0["rule"].is_string() {
            self.value["recurrence"] = json!("recurring");
        }
        self.value["time"] = time.0;
        self
    }

    /// Marks the fact recurring while its time stays as given.
    pub fn recurring(mut self) -> Self {
        self.value["recurrence"] = json!("recurring");
        self
    }

    pub fn id(mut self, id: &str) -> Self {
        self.value["id"] = json!(id);
        self
    }

    /// A link from this fact to the fact whose local id is `target`.
    pub fn link(mut self, relation: &str, target: &str) -> Self {
        self.push("links", json!({"relation": relation, "target": target}));
        self
    }

    /// Sets `field` to `value`, for shapes no builder writes.
    pub fn with(mut self, field: &str, value: Value) -> Self {
        self.value[field] = value;
        self
    }

    /// Removes `field`, for documents missing a required field.
    pub fn without(mut self, field: &str) -> Self {
        if let Some(fields) = self.value.as_object_mut() {
            fields.remove(field);
        }
        self
    }

    fn push(&mut self, field: &str, value: Value) {
        self.value[field]
            .as_array_mut()
            .expect("a list field")
            .push(value);
    }

    pub fn into_value(self) -> Value {
        self.value
    }
}

/// One compose document: the facts of a memory, the names it mentions, and
/// the questions it answers and does not answer.
#[derive(Clone, Debug, Default)]
pub struct Composition {
    facts: Vec<Value>,
    names: Vec<(String, Kind)>,
    /// Words the referent detector labels without the composer listing them.
    detected: Vec<(String, Kind)>,
    questions: Vec<(String, String)>,
    contrast: Vec<String>,
}

impl Composition {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fact(mut self, fact: Fact) -> Self {
        self.facts.push(fact.into_value());
        self
    }

    /// A proper name the memory mentions, exactly as written.
    pub fn name(mut self, name: &str, kind: Kind) -> Self {
        self.names.push((name.to_owned(), kind));
        self
    }

    /// Words the referent detector labels `kind` in the memory, as a live
    /// detector hints a pronoun or a common noun the composer never lists.
    pub fn detected(mut self, words: &str, kind: Kind) -> Self {
        self.detected.push((words.to_owned(), kind));
        self
    }

    /// Everything the referent detector finds in the memory: its listed
    /// names and the words it labels besides.
    pub fn hints(&self) -> Vec<(String, Kind)> {
        self.names.iter().chain(&self.detected).cloned().collect()
    }

    /// A question the memory answers and the verbatim words answering it.
    pub fn question(mut self, question: &str, answer: &str) -> Self {
        self.questions
            .push((question.to_owned(), answer.to_owned()));
        self
    }

    /// A question on a subject the memory does not mention.
    pub fn contrast(mut self, question: &str) -> Self {
        self.contrast.push(question.to_owned());
        self
    }

    pub fn names(&self) -> &[(String, Kind)] {
        &self.names
    }

    pub fn document(&self) -> Value {
        json!({
            "assertions": self.facts,
            "questions": self.questions.iter().map(|(question, answer)| json!({"question": question, "answer": answer})).collect::<Vec<_>>(),
            "contrast_questions": self.contrast,
            "names": self.names.iter().map(|(name, kind)| json!({"name": name, "kind": kind.key()})).collect::<Vec<_>>(),
        })
    }

    pub fn reply(&self) -> Reply {
        Reply::Document(self.document())
    }
}
