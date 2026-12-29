//! Brain's write and read decisions hold in any domain and language, from
//! the structure it stores and never from the words a memory uses.
//!
//! The corpora are a clinician's note, an incident chat between engineers, a
//! lease, a support ticket, a Spanish chat and a chat between friends, each
//! with the compose documents a live composer gave for them
//! (`fixtures/domain_corpora.json`), plus a Japanese note mirroring an
//! English one.
//!
//! - Every span a composed role cites is stored in its slot, as a referent,
//!   its own words or a value, except a pro-form no name resolves: the fact
//!   holding it is kept with the pro-form open: kept as its words or held by
//!   an open entity, never a confirmed entity and never found by its words
//!   as a name, whatever its slot.
//! - Respelling a domain's concept and pronoun words consistently, in the
//!   text and the composer's answer, changes no stored decision.
//! - A pro-form binds only the referent the composer names, never names an
//!   entity by its own words, and one nothing names stays open; a deictic reference binds only a declared
//!   source agent; every referent records how it was decided.
//! - A reference nothing resolved stays searchable by its words, a question
//!   or an unresolved reference is never premise support, and one name is
//!   one entity whatever kinds it is given.
//! - Japanese, with no analyzer, is decided as English is.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use brain_core::nodes::assertion_derivation::PlacementFailure;
use brain_core::nodes::SourceKind;
use brain_metadata::schema::predicate::OpenPredicateName;
use brain_metadata::tables::entity_mention::InventoryMatch;
use brain_metadata::EntityStanding;
use brain_protocol::ops::memory::{PremiseStateWire, PremiseUnknownWire};
use brain_protocol::{StatementObjectWire, StatementView};
use serde_json::{json, Value};

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Role, Setup, Written, OTHER, SPACE};
use crate::support_derived::Space;

static CORPORA: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../fixtures/domain_corpora.json"))
        .expect("the domain corpora are JSON")
});

const DOMAINS: [&str; 6] = ["medical", "code", "legal", "support", "spanish", "conv"];
const DAYS: [&str; 8] = [
    "2026-05-01",
    "2026-05-02",
    "2026-05-03",
    "2026-05-04",
    "2026-05-05",
    "2026-05-06",
    "2026-05-07",
    "2026-05-08",
];
/// The slots a composed role fills; qualifiers are Brain's own.
const ROLE_SLOTS: [&str; 6] = [
    "subject",
    "object",
    "recipient",
    "destination",
    "origin",
    "participant",
];

/// One domain's source and its memories with their recorded compose answers.
struct Corpus {
    value: &'static Value,
}

impl Corpus {
    fn of(name: &str) -> Self {
        Self {
            value: &CORPORA[name],
        }
    }

    fn field(&self, field: &str) -> &'static str {
        self.value[field].as_str().unwrap_or_default()
    }

    fn memories(&self) -> &'static [Value] {
        self.value["memories"].as_array().expect("memories")
    }

    /// Each concept or pronoun word of the domain and its same-length
    /// respelling.
    fn respellings(&self) -> Vec<(&'static str, &'static str)> {
        let pairs: Vec<_> = self.value["respell"]
            .as_array()
            .expect("respellings")
            .iter()
            .map(|pair| {
                (
                    pair[0].as_str().expect("a word"),
                    pair[1].as_str().expect("its respelling"),
                )
            })
            .collect();
        for (word, respelled) in &pairs {
            assert_eq!(word.len(), respelled.len(), "{word} keeps its byte length");
        }
        pairs
    }

    /// The `index`th memory as its source states it, its text `text`.
    fn memory(&self, index: usize, recorded: &'static Value, text: String) -> Memory {
        let memory = Memory::new(text)
            .lang(self.field("lang"))
            .said_on(DAYS[index]);
        match self.field("source") {
            "conversation_turn" => {
                let speaker = recorded["speaker"].as_str().expect("a speaker");
                let listener = self.value["participants"]
                    .as_array()
                    .expect("participants")
                    .iter()
                    .filter_map(Value::as_str)
                    .find(|participant| *participant != speaker)
                    .expect("the other participant");
                memory.turn(speaker, listener)
            }
            "note" => memory.authored_by(self.field("creator"), SourceKind::Note),
            "document" => memory.authored_by(self.field("creator"), SourceKind::Document),
            other => panic!("{other} is no corpus source"),
        }
    }

    /// Writes every memory into `space`, its words passed through `spell`,
    /// one after another.
    async fn write(
        &self,
        lab: &mut Lab,
        space: Space,
        spell: impl Fn(&str) -> String,
    ) -> Vec<Written> {
        let mut written = Vec::new();
        for (index, recorded) in self.memories().iter().enumerate() {
            let text = spell(recorded["text"].as_str().expect("a text"));
            let document: Value =
                serde_json::from_str(&spell(&recorded["composition"].to_string()))
                    .expect("a respelled answer stays JSON");
            let hints = recorded["detected"]
                .as_array()
                .into_iter()
                .flatten()
                .chain(
                    recorded["composition"]["names"]
                        .as_array()
                        .into_iter()
                        .flatten(),
                )
                .map(|found| {
                    let words = found["words"].as_str().or(found["name"].as_str());
                    (
                        spell(words.expect("detected words")),
                        kind(found["kind"].as_str().expect("a kind")),
                    )
                })
                .collect();
            let memory = self.memory(index, recorded, text);
            let end = lab
                .write_document_in(space, &memory, document, hints)
                .await
                .settled();
            written.push(end);
        }
        written
    }

    /// The composed facts of the `index`th memory.
    fn facts(&self, index: usize) -> &'static [Value] {
        self.memories()[index]["composition"]["assertions"]
            .as_array()
            .expect("facts")
    }

    /// The names of the memories' source agents: the creator and every
    /// participant.
    fn agents(&self) -> Vec<&'static str> {
        self.value["participants"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .chain(Some(self.field("creator")).filter(|creator| !creator.is_empty()))
            .collect()
    }

    /// Whether the composed `role` of a memory whose text is `text` is a
    /// pro-form no name resolves: it has no name, is named by its own words,
    /// or is named by a name neither the text nor a source agent spells.
    fn unresolved_pro_form(&self, text: &str, role: &Value) -> bool {
        if role["ref"].as_str() != Some("pro_form") {
            return false;
        }
        let words = role["quote"].as_str().unwrap_or_default();
        let Some(name) = role["name"]
            .as_str()
            .map(str::trim)
            .filter(|name| !name.is_empty())
        else {
            return true;
        };
        name.to_lowercase() == words.to_lowercase()
            || (find_words(text, name).is_none()
                && !self
                    .agents()
                    .iter()
                    .any(|agent| agent.eq_ignore_ascii_case(name)))
    }

    /// Whether the composed `fact` of a memory whose text is `text` holds a
    /// pro-form no name resolves, which the fact keeps open.
    fn holds_open_pro_form(&self, text: &str, fact: &Value) -> bool {
        fact["roles"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|role| self.unresolved_pro_form(text, role))
    }

    /// Whether some fact of the `index`th memory quoting `fact` holds a
    /// resolved role of `slot` quoting `quote`, so those words are stored. A
    /// fact holding a pro-form no name resolves is kept, its other roles
    /// stored.
    fn kept(&self, index: usize, text: &str, fact: &str, slot: &str, quote: &str) -> bool {
        self.facts(index).iter().any(|composed| {
            composed["quote"].as_str() == Some(fact)
                && composed["roles"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|role| {
                        role["role"].as_str() == Some(slot)
                            && role["quote"].as_str() == Some(quote)
                            && !self.unresolved_pro_form(text, role)
                    })
        })
    }

    /// Every composed role quoting words, with its fact's quote.
    fn roles(&self, index: usize) -> Vec<(&'static str, &'static Value)> {
        self.memories()[index]["composition"]["assertions"]
            .as_array()
            .expect("facts")
            .iter()
            .flat_map(|fact| {
                let quote = fact["quote"].as_str().expect("a fact quote");
                fact["roles"]
                    .as_array()
                    .expect("roles")
                    .iter()
                    .map(move |role| (quote, role))
            })
            .collect()
    }
}

fn kind(key: &str) -> Kind {
    match key {
        "person" => Kind::Person,
        "organization" => Kind::Organization,
        "place" => Kind::Place,
        _ => Kind::Thing,
    }
}

/// `text` with every whole word of `pairs` replaced by its respelling.
fn respell(text: &str, pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .fold(text.to_owned(), |text, (word, respelled)| {
            let mut out = String::with_capacity(text.len());
            let mut rest = text.as_str();
            while let Some(at) = rest.find(word) {
                out.push_str(&rest[..at]);
                let after = rest[at + word.len()..].chars().next();
                let bounded = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric());
                out.push_str(if bounded(out.chars().next_back()) && bounded(after) {
                    respelled
                } else {
                    word
                });
                rest = &rest[at + word.len()..];
            }
            out.push_str(rest);
            out
        })
}

/// The byte span of the words `quote` within the fact `fact` of `text`, or
/// their first occurrence in `text` when the composer cites them outside
/// the fact's quote.
fn span_of(text: &str, fact: &str, quote: &str) -> Option<(u64, u64)> {
    let start = text
        .find(fact)
        .and_then(|at| Some(at + find_words(fact, quote)?))
        .or_else(|| find_words(text, quote))?;
    Some((start as u64, (start + quote.len()) as u64))
}

/// The byte offset of the first occurrence of `words` in `text` that no
/// letter or digit adjoins ("it" is not inside "switched").
fn find_words(text: &str, words: &str) -> Option<usize> {
    let bounded = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric());
    text.match_indices(words).map(|(at, _)| at).find(|&at| {
        bounded(text[..at].chars().next_back()) && bounded(text[at + words.len()..].chars().next())
    })
}

/// Every filler of a stored assertion: its roles and circumstances.
fn fillers(assertion: &Value) -> impl Iterator<Item = &Value> {
    ["roles", "circumstances"]
        .into_iter()
        .flat_map(|field| assertion[field].as_array().into_iter().flatten())
}

/// The spans a stored filler cites: its citation and its reference's words.
fn cited_spans(filler: &Value) -> Vec<(u64, u64)> {
    [&filler["citation"]["span"], &filler["reference"]["span"]]
        .into_iter()
        .filter_map(|span| Some((span["start"].as_u64()?, span["end"].as_u64()?)))
        .collect()
}

fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The stored fillers of `slot`, among the assertions storing the fact
/// `fact`, that cite words overlapping `span`.
fn stored_for<'a>(
    assertions: &'a [Value],
    fact: &str,
    slot: &str,
    span: (u64, u64),
) -> Vec<&'a Value> {
    assertions
        .iter()
        .filter(|assertion| assertion["text"].as_str() == Some(fact))
        .flat_map(fillers)
        .filter(|filler| filler["slot"].as_str() == Some(slot))
        .filter(|filler| {
            cited_spans(filler)
                .into_iter()
                .any(|cited| overlaps(cited, span))
        })
        .collect()
}

/// Whether every stored filler among `kept` is kept as its words or binds
/// an open entity: none binds a confirmed entity.
fn held_open(lab: &Lab, kept: &[&Value]) -> bool {
    kept.iter().all(|filler| {
        serde_json::from_value::<Vec<u8>>(filler["value"]["entity"]["id"].clone())
            .ok()
            .and_then(|id| <[u8; 16]>::try_from(id).ok())
            .is_none_or(|id| lab.standing(id) == EntityStanding::Open)
    })
}

/// Whether no stored filler among `kept` binds an entity named by `words`.
fn binds_no_entity_named(
    entities: &[brain_protocol::EntityView],
    kept: &[&Value],
    words: &str,
) -> bool {
    kept.iter()
        .filter_map(|filler| bound_name(entities, filler))
        .all(|named| !named.eq_ignore_ascii_case(words))
}

/// The canonical name of the entity a stored filler binds.
fn bound_name(entities: &[brain_protocol::EntityView], filler: &Value) -> Option<String> {
    let id: Vec<u8> = serde_json::from_value(filler["value"]["entity"]["id"].clone()).ok()?;
    entities
        .iter()
        .find(|entity| entity.entity_id[..] == id[..])
        .and_then(|entity| entity.canonical_name.clone())
}

fn basis(filler: &Value) -> Option<&str> {
    filler["reference"]["resolution"]["basis"].as_str()
}

/// Stored assertions with minted ids left out, so two spaces' decisions compare.
fn decisions(mut stored: Vec<Value>) -> Vec<Value> {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                for minted in ["assertion_id", "schema_generation_id", "id", "memory_id"] {
                    fields.remove(minted);
                }
                fields.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    stored.iter_mut().for_each(strip);
    stored
}

/// The space's entities as (name, aliases, kind), names passed through
/// `spell`.
async fn identities(
    lab: &mut Lab,
    space: Space,
    spell: impl Fn(&str) -> String,
) -> BTreeSet<(String, Vec<String>, Option<String>)> {
    lab.entities_in(space)
        .await
        .into_iter()
        .map(|entity| {
            let mut aliases: Vec<String> =
                entity.aliases.iter().map(|alias| spell(alias)).collect();
            aliases.sort_unstable();
            (
                spell(entity.canonical_name.as_deref().unwrap_or_default()),
                aliases,
                entity.kind,
            )
        })
        .collect()
}

/// The space's claims as (subject, predicate, object, polarity, state),
/// entities by name and every word passed through `spell`.
/// An open predicate's digest depends on its base form and definition words,
/// so render those words from the stored assertion sense.
async fn claims(
    lab: &mut Lab,
    space: Space,
    assertions: &[Value],
    spell: impl Fn(&str) -> String,
) -> Vec<String> {
    let open_senses: BTreeMap<_, _> = assertions
        .iter()
        .filter_map(|assertion| {
            let predicate = &assertion["predicate"];
            let base_form = predicate["base_form"].as_str()?;
            let definition = predicate["definition"].as_str()?;
            let name = OpenPredicateName::new(base_form, definition);
            Some((format!("brain:{}", name.as_str()), (base_form, definition)))
        })
        .collect();
    let names: Vec<_> = lab
        .entities_in(space)
        .await
        .into_iter()
        .map(|entity| (entity.entity_id, entity.canonical_name.unwrap_or_default()))
        .collect();
    let name = |id: &[u8; 16]| {
        names
            .iter()
            .find(|(entity, _)| entity == id)
            .map_or_else(|| "?".to_owned(), |(_, name)| name.clone())
    };
    let mut out: Vec<String> = lab
        .statements_in(space)
        .await
        .iter()
        .map(|statement: &StatementView| {
            let predicate = open_senses.get(&statement.predicate).map_or_else(
                || statement.predicate.clone(),
                |(base_form, definition)| format!("brain:{base_form} ({definition})"),
            );
            let object = match &statement.object {
                StatementObjectWire::EntityRef(entity) => name(entity),
                StatementObjectWire::Value(value) => format!("{value:?}"),
                StatementObjectWire::MemoryRef(_) => "memory".to_owned(),
                StatementObjectWire::StatementRef(_) => "statement".to_owned(),
            };
            spell(&format!(
                "{} {} {} {:?} {:?}",
                name(&statement.subject),
                predicate,
                object,
                statement.polarity,
                statement.state
            ))
        })
        .collect();
    out.sort_unstable();
    out
}

async fn written(corpus: &Corpus) -> (Lab, Vec<Written>) {
    let mut lab = Lab::boot(Setup::default()).await;
    let written = corpus.write(&mut lab, SPACE, str::to_owned).await;
    (lab, written)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_span_a_kept_role_cites_is_stored_and_a_pro_form_no_name_resolves_stays_open_in_every_domain(
) {
    let mut unresolved = 0;
    let mut opened = 0;
    for name in DOMAINS {
        let corpus = Corpus::of(name);
        let (mut lab, written) = written(&corpus).await;
        let entities = lab.entities().await;
        for (index, write) in written.iter().enumerate() {
            let text = corpus.memories()[index]["text"].as_str().expect("a text");
            let stored = lab.assertions(write.memory).await;
            for (fact, role) in corpus.roles(index) {
                let Some(quote) = role["quote"].as_str() else {
                    continue;
                };
                let slot = role["role"].as_str().expect("a slot");
                let span = span_of(text, fact, quote).expect("a role quotes its fact");
                let kept = stored_for(&stored, fact, slot, span);
                if corpus.kept(index, text, fact, slot, quote) {
                    assert!(
                        !kept.is_empty(),
                        "{name}: {slot} {quote:?} of {fact:?} is not stored: {stored:#?}"
                    );
                }
                if corpus.unresolved_pro_form(text, role) {
                    unresolved += 1;
                    assert!(
                        binds_no_entity_named(&entities, &kept, quote),
                        "{name}: the unresolved pro-form {quote:?} of {fact:?} stays open and binds no entity by its words: {kept:#?}"
                    );
                    assert!(
                        held_open(&lab, &kept),
                        "{name}: the unresolved pro-form {quote:?} of {fact:?} is kept as its words or held open, never by a confirmed entity: {kept:#?}"
                    );
                    assert_eq!(
                        lab.findable(quote),
                        InventoryMatch::Unknown,
                        "{name}: the unresolved pro-form {quote:?} is never found by name"
                    );
                }
            }
            for composed in corpus.facts(index) {
                let fact = composed["quote"].as_str().expect("a fact quote");
                if corpus.holds_open_pro_form(text, composed) {
                    opened += 1;
                    assert!(
                        stored
                            .iter()
                            .any(|assertion| assertion["text"].as_str() == Some(fact)),
                        "{name}: {fact:?}, holding a pro-form no name resolves, is kept with the pro-form open: {stored:#?}"
                    );
                }
            }
        }
        lab.stop().await;
    }
    assert!(
        unresolved > 0,
        "the corpora hold pro-forms no name resolves"
    );
    assert!(
        opened > 0,
        "the corpora hold facts with a pro-form no name resolves"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn respelling_a_domains_concept_and_pronoun_words_changes_no_stored_decision() {
    for name in DOMAINS {
        let corpus = Corpus::of(name);
        let pairs = corpus.respellings();
        let spell = |text: &str| respell(text, &pairs);
        let mut lab = Lab::boot(Setup::default()).await;
        lab.create_other_space().await;
        let original = corpus.write(&mut lab, SPACE, str::to_owned).await;
        let respelled = corpus.write(&mut lab, OTHER, spell).await;
        let mut original_assertions = Vec::new();
        let mut respelled_assertions = Vec::new();
        for (index, (original, respelled)) in original.iter().zip(&respelled).enumerate() {
            let original = decisions(lab.assertions_in(SPACE, original.memory).await);
            let respelled = decisions(lab.assertions_in(OTHER, respelled.memory).await);
            let expected = spell(&serde_json::to_string(&original).expect("decisions serialize"));
            let got = serde_json::to_string(&respelled).expect("decisions serialize");
            assert_eq!(expected, got, "{name} memory {index}");
            original_assertions.extend(original);
            respelled_assertions.extend(respelled);
        }
        assert_eq!(
            identities(&mut lab, SPACE, spell).await,
            identities(&mut lab, OTHER, str::to_owned).await,
            "{name}: entities"
        );
        assert_eq!(
            claims(&mut lab, SPACE, &original_assertions, spell).await,
            claims(&mut lab, OTHER, &respelled_assertions, str::to_owned).await,
            "{name}: claims"
        );
        lab.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pro_form_binds_only_the_referent_named_for_it_and_never_names_an_entity_in_any_domain() {
    let mut bound = 0;
    let mut unresolved = 0;
    for name in DOMAINS {
        let corpus = Corpus::of(name);
        let (mut lab, written) = written(&corpus).await;
        let entities = lab.entities().await;
        let mut pro_forms = BTreeSet::new();
        for (index, write) in written.iter().enumerate() {
            let text = corpus.memories()[index]["text"].as_str().expect("a text");
            let stored = lab.assertions(write.memory).await;
            for (fact, role) in corpus.roles(index) {
                let (Some(quote), Some("pro_form")) =
                    (role["quote"].as_str(), role["ref"].as_str())
                else {
                    continue;
                };
                pro_forms.insert(quote.to_lowercase());
                let slot = role["role"].as_str().expect("a slot");
                let span = span_of(text, fact, quote).expect("a role quotes its fact");
                let kept = stored_for(&stored, fact, slot, span);
                if corpus.unresolved_pro_form(text, role) {
                    assert!(
                        binds_no_entity_named(&entities, &kept, quote),
                        "{name}: {quote:?}, which nothing names, stays open and binds no entity by its words: {kept:#?}"
                    );
                    assert!(
                        held_open(&lab, &kept),
                        "{name}: {quote:?}, which nothing names, is kept as its words or held open, never by a confirmed entity: {kept:#?}"
                    );
                    assert_eq!(
                        lab.findable(quote),
                        InventoryMatch::Unknown,
                        "{name}: {quote:?}, which nothing names, is never found by name"
                    );
                    unresolved += 1;
                    continue;
                }
                assert_eq!(
                    kept.is_empty(),
                    !corpus.kept(index, text, fact, slot, quote),
                    "{name}: {quote:?} is stored exactly when its fact is kept: {stored:#?}"
                );
                for filler in kept {
                    assert_eq!(
                        filler["reference"]["label"], "pro_form",
                        "{name}: {quote:?} keeps its label"
                    );
                    assert!(
                        filler["value"].get("entity").is_some(),
                        "{name}: a stored pro-form {quote:?} is a referent, never its words: {filler}"
                    );
                    let named = bound_name(&entities, filler).expect("a live entity");
                    assert!(
                        !named.eq_ignore_ascii_case(quote),
                        "{name}: {quote:?} names no entity by its own words: {filler}"
                    );
                    let composed = role["name"].as_str().expect("a named pro-form");
                    assert!(
                        named.eq_ignore_ascii_case(composed),
                        "{name}: {quote:?} binds {composed:?}, the referent named for it: {named:?}"
                    );
                    assert!(
                        matches!(basis(filler), Some("composer" | "identity")),
                        "{name}: {quote:?} binds by the composer's name: {filler}"
                    );
                    bound += 1;
                }
            }
        }
        for entity in entities {
            let named = entity.canonical_name.unwrap_or_default().to_lowercase();
            assert!(
                !pro_forms.contains(&named),
                "{name}: the pro-form {named:?} is no entity"
            );
        }
        lab.stop().await;
    }
    assert!(bound > 0, "some pro-form binds its named referent");
    assert!(unresolved > 0, "some pro-form nothing names stays open");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_referent_records_its_basis_and_a_deictic_one_binds_only_a_declared_agent() {
    let mut deictic = 0;
    for name in DOMAINS {
        let corpus = Corpus::of(name);
        let (mut lab, written) = written(&corpus).await;
        for write in &written {
            for assertion in lab.assertions(write.memory).await {
                for filler in fillers(&assertion) {
                    if !ROLE_SLOTS.contains(&filler["slot"].as_str().unwrap_or_default()) {
                        continue;
                    }
                    let label = filler["reference"]["label"].as_str();
                    if filler["value"].get("entity").is_some() {
                        assert!(
                            matches!(basis(filler), Some("declared" | "composer" | "identity")),
                            "{name}: a referent records how it was decided: {filler}"
                        );
                    }
                    if matches!(label, Some("speaker" | "addressee")) {
                        deictic += 1;
                        assert_eq!(
                            basis(filler),
                            Some("declared"),
                            "{name}: a deictic reference binds the declared agent: {filler}"
                        );
                    }
                }
            }
        }
        lab.stop().await;
    }
    assert!(deictic > 0, "the corpora hold deictic references");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reference_nothing_resolved_is_found_by_its_own_words() {
    for (name, memory, cue) in [
        ("medical", 4, "her sister"),
        ("support", 0, "My router"),
        ("spanish", 1, "el ADN de las plantas"),
        ("legal", 3, "notice terms"),
    ] {
        let corpus = Corpus::of(name);
        let (mut lab, written) = written(&corpus).await;
        let recalled = lab.recall(cue).await;
        recalled.assert_within(written[memory].memory, 3);
        lab.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn second_person_words_with_no_declared_audience_keep_the_fact_open_and_name_no_one() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "You should confirm the dose with the pharmacy.";
    let written = lab
        .write(
            &Memory::new(text)
                .authored_by("Dr. Okafor", SourceKind::Note)
                .said_on("2026-05-09"),
            &Composition::new().fact(
                Fact::new(
                    "You should confirm the dose with the pharmacy",
                    "confirm",
                    "make certain",
                )
                .subject(Role::raw(json!({"quote": "You", "ref": "addressee"})))
                .object(Role::literal("the dose"))
                .modality("required"),
            ),
        )
        .await
        .settled();
    let stored = lab.assertions(written.memory).await;
    assert!(
        stored
            .iter()
            .any(|assertion| assertion["text"] == "You should confirm the dose with the pharmacy"),
        "a fact whose subject names no one is kept with the subject open: {stored:#?}"
    );
    assert!(
        stored_for(
            &stored,
            "You should confirm the dose with the pharmacy",
            "subject",
            (0, 3),
        )
        .iter()
        .all(|filler| filler["value"].get("entity").is_none()),
        "the open subject binds no one: {stored:#?}"
    );
    assert!(lab.entities_named("You").await.is_empty());
    assert!(
        lab.opened_roles(written.memory)
            .await
            .iter()
            .any(|opened| opened.opening.cause() == PlacementFailure::NoAgent),
        "the subject is opened as an agent the source does not declare"
    );
    let entities: BTreeSet<_> = lab
        .entities()
        .await
        .iter()
        .map(|entity| entity.entity_id)
        .collect();
    for statement in lab.statements().await {
        assert!(
            !entities.contains(&statement.subject),
            "only the words said are on record, naming no one: {statement:?}"
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_surface_labelled_as_two_utterance_agents_binds_neither() {
    let mut lab = Lab::boot(Setup::default()).await;
    let labelled = |reference: &str| Role::raw(json!({"quote": "I", "ref": reference}));
    let written = lab
        .write(
            &Memory::new("I won the race. I thanked the crew.")
                .turn("Malik", "Theodora")
                .said_on("2026-05-10"),
            &Composition::new()
                .fact(
                    Fact::new("I won the race", "win", "be first in")
                        .subject(labelled("speaker"))
                        .object(Role::literal("the race")),
                )
                .fact(
                    Fact::new("I thanked the crew", "thank", "express gratitude to")
                        .subject(labelled("addressee"))
                        .object(Role::literal("the crew")),
                ),
        )
        .await
        .settled();
    for assertion in lab.assertions(written.memory).await {
        for filler in fillers(&assertion).filter(|filler| filler["slot"] == "subject") {
            assert!(
                filler["value"].get("entity").is_none(),
                "no one is bound: {filler}"
            );
        }
    }
    for person in ["Malik", "Theodora"] {
        for entity in lab.entities_named(person).await {
            assert!(
                lab.claims_of(entity.entity_id).await.is_empty(),
                "{person} is not on record"
            );
        }
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_asked_fact_and_an_unresolved_subject_are_never_premise_support() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new("Neria Lopez came in for her diabetes review.")
            .authored_by("Dr. Okafor", SourceKind::Note)
            .said_on("2026-05-01"),
        &Composition::new()
            .fact(
                Fact::new(
                    "Neria Lopez came in for her diabetes review",
                    "come in",
                    "visit",
                )
                .subject(Role::named("Neria Lopez", Kind::Person))
                .object(Role::literal("her diabetes review")),
            )
            .name("Neria Lopez", Kind::Person),
    )
    .await
    .settled();
    // A pro-form subject nothing names keeps its fact with the subject open.
    let opened = lab
        .write(
            &Memory::new("She started metformin last week.")
                .authored_by("Dr. Okafor", SourceKind::Note)
                .said_on("2026-05-02"),
            &Composition::new()
                .fact(
                    Fact::new("She started metformin", "start", "begin taking")
                        .subject(Role::raw(json!({"quote": "She", "ref": "pro_form"})))
                        .object(Role::named("metformin", Kind::Thing)),
                )
                .name("metformin", Kind::Thing),
        )
        .await
        .settled();
    let stored = lab.assertions(opened.memory).await;
    assert!(
        stored
            .iter()
            .any(|assertion| assertion["text"] == "She started metformin"),
        "a fact whose pro-form subject nothing names is kept with the subject open: {stored:#?}"
    );
    assert!(
        stored_for(&stored, "She started metformin", "subject", (0, 3))
            .iter()
            .all(|filler| filler["value"].get("entity").is_none()),
        "the open pro-form binds no one: {stored:#?}"
    );
    // A subject no declared audience resolves keeps its fact open too.
    let addressed = lab
        .write(
            &Memory::new("You started metformin last week.")
                .authored_by("Dr. Okafor", SourceKind::Note)
                .said_on("2026-05-02"),
            &Composition::new()
                .fact(
                    Fact::new("You started metformin", "start", "begin taking")
                        .subject(Role::raw(json!({"quote": "You", "ref": "addressee"})))
                        .object(Role::named("metformin", Kind::Thing)),
                )
                .name("metformin", Kind::Thing),
        )
        .await
        .settled();
    let stored = lab.assertions(addressed.memory).await;
    assert!(
        stored
            .iter()
            .any(|assertion| assertion["text"] == "You started metformin"),
        "a fact whose subject no declared audience resolves is kept with the subject open: {stored:#?}"
    );
    assert!(
        stored_for(&stored, "You started metformin", "subject", (0, 3))
            .iter()
            .all(|filler| filler["value"].get("entity").is_none()),
        "the open subject binds no one: {stored:#?}"
    );
    // A subject declared to mean no individual is stored as its words: the
    // fact matches the cue but resolves no subject.
    lab.write(
        &Memory::new("Someone started metformin last week.")
            .authored_by("Dr. Okafor", SourceKind::Note)
            .said_on("2026-05-02"),
        &Composition::new()
            .fact(
                Fact::new("Someone started metformin", "start", "begin taking")
                    .subject(Role::literal("Someone"))
                    .object(Role::named("metformin", Kind::Thing)),
            )
            .name("metformin", Kind::Thing),
    )
    .await
    .settled();
    lab.write(
        &Memory::new("Did Neria Lopez switch to insulin?")
            .authored_by("Dr. Okafor", SourceKind::Note)
            .said_on("2026-05-03"),
        &Composition::new()
            .fact(
                Fact::new(
                    "Neria Lopez switch to insulin",
                    "switch to",
                    "change over to",
                )
                .subject(Role::named("Neria Lopez", Kind::Person))
                .object(Role::named("insulin", Kind::Thing))
                .modality("asked"),
            )
            .name("Neria Lopez", Kind::Person)
            .name("insulin", Kind::Thing),
    )
    .await
    .settled();
    let neria = lab.entity("Neria Lopez").await.entity_id;
    assert!(
        lab.claims_of(neria)
            .await
            .iter()
            .all(|claim| !claim.predicate.contains("switch")),
        "a question files no claim"
    );
    for cue in [
        "When did Neria Lopez start metformin?",
        "When did Neria Lopez switch to insulin?",
    ] {
        let recalled = lab.recall(cue).await;
        if let Some(premise) = recalled.premise() {
            assert!(
                !matches!(
                    premise.state,
                    PremiseStateWire::Supported | PremiseStateWire::Contested
                ),
                "{cue:?}: {premise:?}"
            );
        }
    }
    let cue = "When did Neria Lopez start metformin?";
    let recalled = lab.recall(cue).await;
    let premise = recalled.premise().expect("the cue names stored entities");
    assert_eq!(
        premise.state,
        PremiseStateWire::Unknown,
        "{cue:?}: {premise:?}"
    );
    assert_eq!(
        premise.unknown,
        Some(PremiseUnknownWire::Unresolved),
        "{premise:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_name_given_two_kinds_is_one_entity_and_a_participants_short_name_stays_its_own() {
    let spanish = Corpus::of("spanish");
    let (mut lab, _) = written(&spanish).await;
    let rufo = lab.entity("Rufo").await;
    assert!(rufo.kind.is_some(), "{rufo:?}");
    lab.stop().await;

    let conv = Corpus::of("conv");
    let (mut lab, written) = written(&conv).await;
    let theodora = lab.entity("Theodora").await.entity_id;
    assert!(
        lab.entities_named("Theo")
            .await
            .iter()
            .all(|entity| entity.entity_id != theodora),
        "Theo is not joined to Theodora by spelling alone"
    );
    let theo = lab
        .assertions(written[2].memory)
        .await
        .iter()
        .flat_map(|assertion| fillers(assertion).cloned().collect::<Vec<_>>())
        .find(|filler| filler["value"]["entity"]["text"] == "Theo")
        .expect("Theo is cited");
    assert_ne!(
        theo["reference"]["resolution"]["basis"],
        json!("identity"),
        "no identity rule binds a short form: {theo}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_concept_most_notes_mention_stays_an_entity_holding_its_claims() {
    let medical = Corpus::of("medical");
    let (mut lab, _) = written(&medical).await;
    let mentioning = medical
        .memories()
        .iter()
        .filter(|memory| {
            memory["text"]
                .as_str()
                .is_some_and(|text| text.to_lowercase().contains("metformin"))
        })
        .count();
    assert!(mentioning >= 3, "metformin is in {mentioning} notes");
    let metformin = lab.entity("metformin").await;
    assert!(metformin.mention_count >= 2, "{metformin:?}");
    let claims = lab
        .statements()
        .await
        .into_iter()
        .filter(|claim| {
            claim.subject == metformin.entity_id
                || crate::harness::object_entity(claim) == Some(metformin.entity_id)
        })
        .count();
    assert!(claims >= 2, "metformin's claims bind it: {claims}");
    lab.stop().await;
}

/// A clinician's three notes in English or Japanese with the same composed
/// structure: a named patient and drug, pro-forms for both, a relative
/// described and unnamed, and a question about a concept.
fn notes(japanese: bool) -> Vec<(Memory, Composition)> {
    let (patient, drug, she, it, sister, variant, they, testing) = if japanese {
        (
            "ネリア・ロペス",
            "メトホルミン",
            "彼女",
            "それ",
            "彼女の姉妹",
            "その変異",
            "彼ら",
            "DNA検査",
        )
    } else {
        (
            "Neria Lopez",
            "metformin",
            "She",
            "it",
            "Her sister",
            "the variant",
            "They",
            "dna testing",
        )
    };
    let (started, tolerates, carries, helps, asked) = if japanese {
        (
            format!("{patient}は{drug}を始めた"),
            format!("{she}は{it}をよく耐えている"),
            format!("{sister}は{variant}を持っている"),
            format!("{testing}が役立つ"),
            format!("{they}は{testing}が役立つか尋ねた"),
        )
    } else {
        (
            format!("{patient} started {drug}"),
            format!("{she} tolerates {it} well"),
            format!("{sister} carries {variant}"),
            format!("{testing} helps"),
            format!("{they} asked whether {testing} helps"),
        )
    };
    let note = |text: String, day| {
        Memory::new(text)
            .authored_by("Dr. Sato", SourceKind::Note)
            .lang(if japanese { "ja" } else { "en" })
            .said_on(day)
    };
    let pro_form = |quote: &str, name: Option<&str>| match name {
        Some(name) => Role::raw(json!({"quote": quote, "name": name, "ref": "pro_form"})),
        None => Role::raw(json!({"quote": quote, "ref": "pro_form"})),
    };
    let joined = if japanese { "。" } else { ". " };
    vec![
        (
            note(format!("{started}{joined}{tolerates}。"), "2026-06-01"),
            Composition::new()
                .fact(
                    Fact::new(&started, "start", "begin taking")
                        .subject(Role::named(patient, Kind::Person))
                        .object(Role::named(drug, Kind::Thing)),
                )
                .fact(
                    Fact::new(&tolerates, "tolerate", "bear without harm")
                        .subject(pro_form(she, Some(patient)).with("kind", json!("person")))
                        .object(pro_form(it, Some(drug)).with("kind", json!("thing"))),
                )
                .name(patient, Kind::Person)
                .name(drug, Kind::Thing),
        ),
        (
            note(format!("{carries}。"), "2026-06-02"),
            Composition::new().fact(
                Fact::new(&carries, "carry", "have in the genes")
                    .subject(Role::literal(sister))
                    .object(Role::literal(variant)),
            ),
        ),
        (
            note(format!("{asked}。"), "2026-06-03"),
            Composition::new()
                .fact(Fact::new(&asked, "ask", "put a question").subject(pro_form(they, None)))
                .fact(
                    Fact::new(&helps, "help", "be of use")
                        .subject(Role::literal(testing))
                        .modality("asked"),
                ),
        ),
    ]
}

/// Each stored role of each note as (slot, value kind, label, basis), in
/// stored order: the decisions, without the words.
async fn shapes(lab: &mut Lab, written: &[Written]) -> Vec<Vec<(String, String, String, String)>> {
    let mut out = Vec::new();
    for write in written {
        let mut roles = Vec::new();
        for assertion in lab.assertions(write.memory).await {
            for filler in fillers(&assertion) {
                let slot = filler["slot"].as_str().unwrap_or_default();
                if !ROLE_SLOTS.contains(&slot) {
                    continue;
                }
                let value = filler["value"]
                    .as_object()
                    .and_then(|value| value.keys().next().cloned())
                    .unwrap_or_default();
                roles.push((
                    slot.to_owned(),
                    value,
                    filler["reference"]["label"]
                        .as_str()
                        .unwrap_or("-")
                        .to_owned(),
                    basis(filler).unwrap_or("-").to_owned(),
                ));
            }
            roles.push((
                "modality".to_owned(),
                assertion["modality"].to_string(),
                String::new(),
                String::new(),
            ));
        }
        out.push(roles);
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_japanese_note_is_decided_as_the_same_english_note_is() {
    let mut decided = Vec::new();
    for japanese in [false, true] {
        let mut lab = Lab::boot(Setup::default()).await;
        let mut written = Vec::new();
        for (memory, composition) in notes(japanese) {
            written.push(lab.write(&memory, &composition).await.settled());
        }
        let entities = lab.entities().await.len();
        let claims = lab.statements().await.len();
        decided.push((shapes(&mut lab, &written).await, entities, claims));
        lab.stop().await;
    }
    assert_eq!(decided[0], decided[1], "English, then Japanese");
}
