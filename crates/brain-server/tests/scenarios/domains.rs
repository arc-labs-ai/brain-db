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
//!   its own words or a value.
//! - Respelling a domain's concept and pronoun words consistently, in the
//!   text and the composer's answer, changes no stored decision.
//! - A pro-form binds only the referent the composer names and never names
//!   an entity by its own words; a deictic reference binds only a declared
//!   source agent; every referent records how it was decided.
//! - A reference nothing resolved stays searchable by its words, a question
//!   or an unresolved reference is never premise support, and one name is
//!   one entity whatever kinds it is given.
//! - Japanese, with no analyzer, is decided as English is.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use brain_core::nodes::SourceKind;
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

/// Each stored assertion of `memory` in `space` with the ids Brain mints
/// left out, so two spaces' decisions compare.
async fn decisions(lab: &mut Lab, space: Space, memory: u128) -> Vec<Value> {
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
    let mut stored = lab.assertions_in(space, memory).await;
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
async fn claims(lab: &mut Lab, space: Space, spell: impl Fn(&str) -> String) -> Vec<String> {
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
            let object = match &statement.object {
                StatementObjectWire::EntityRef(entity) => name(entity),
                StatementObjectWire::Value(value) => format!("{value:?}"),
                StatementObjectWire::MemoryRef(_) => "memory".to_owned(),
                StatementObjectWire::StatementRef(_) => "statement".to_owned(),
            };
            spell(&format!(
                "{} {} {} {:?} {:?}",
                name(&statement.subject),
                statement.predicate,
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
async fn every_span_a_composed_role_cites_is_stored_as_a_referent_or_its_words_in_every_domain() {
    for name in DOMAINS {
        let corpus = Corpus::of(name);
        let (mut lab, written) = written(&corpus).await;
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
                assert!(
                    !kept.is_empty(),
                    "{name}: {slot} {quote:?} of {fact:?} is not stored: {stored:#?}"
                );
            }
        }
        lab.stop().await;
    }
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
        for (index, (original, respelled)) in original.iter().zip(&respelled).enumerate() {
            let expected = spell(
                &serde_json::to_string(&decisions(&mut lab, SPACE, original.memory).await)
                    .expect("decisions serialize"),
            );
            let got = serde_json::to_string(&decisions(&mut lab, OTHER, respelled.memory).await)
                .expect("decisions serialize");
            assert_eq!(expected, got, "{name} memory {index}");
        }
        assert_eq!(
            identities(&mut lab, SPACE, spell).await,
            identities(&mut lab, OTHER, str::to_owned).await,
            "{name}: entities"
        );
        assert_eq!(
            claims(&mut lab, SPACE, spell).await,
            claims(&mut lab, OTHER, str::to_owned).await,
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
                for filler in stored_for(&stored, fact, slot, span) {
                    assert_eq!(
                        filler["reference"]["label"], "pro_form",
                        "{name}: {quote:?} keeps its label"
                    );
                    if filler["value"].get("entity").is_some() {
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
                    } else {
                        assert_eq!(
                            basis(filler),
                            Some("unresolved"),
                            "{name}: {quote:?} kept as its words is unresolved: {filler}"
                        );
                        unresolved += 1;
                    }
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
    assert!(
        unresolved > 0,
        "some pro-form nothing names stays its words"
    );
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
async fn second_person_words_with_no_declared_audience_stay_unresolved_and_name_no_one() {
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
    let subject = stored_for(
        &stored,
        "You should confirm the dose with the pharmacy",
        "subject",
        (0, 3),
    );
    assert!(!subject.is_empty(), "the words are kept: {stored:#?}");
    for filler in subject {
        assert_eq!(filler["value"]["literal"], "You", "{filler}");
        assert_eq!(basis(filler), Some("unresolved"), "{filler}");
    }
    assert!(lab.entities_named("You").await.is_empty());
    assert!(lab.statements().await.is_empty(), "no one is on record");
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
            assert_eq!(basis(filler), Some("unresolved"), "{filler}");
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
        &Memory::new("Maria Lopez came in for her diabetes review.")
            .authored_by("Dr. Okafor", SourceKind::Note)
            .said_on("2026-05-01"),
        &Composition::new()
            .fact(
                Fact::new(
                    "Maria Lopez came in for her diabetes review",
                    "come in",
                    "visit",
                )
                .subject(Role::named("Maria Lopez", Kind::Person))
                .object(Role::literal("her diabetes review")),
            )
            .name("Maria Lopez", Kind::Person),
    )
    .await
    .settled();
    lab.write(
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
    lab.write(
        &Memory::new("Did Maria Lopez switch to insulin?")
            .authored_by("Dr. Okafor", SourceKind::Note)
            .said_on("2026-05-03"),
        &Composition::new()
            .fact(
                Fact::new(
                    "Maria Lopez switch to insulin",
                    "switch to",
                    "change over to",
                )
                .subject(Role::named("Maria Lopez", Kind::Person))
                .object(Role::named("insulin", Kind::Thing))
                .modality("asked"),
            )
            .name("Maria Lopez", Kind::Person)
            .name("insulin", Kind::Thing),
    )
    .await
    .settled();
    let maria = lab.entity("Maria Lopez").await.entity_id;
    assert!(
        lab.claims_of(maria)
            .await
            .iter()
            .all(|claim| !claim.predicate.contains("switch")),
        "a question files no claim"
    );
    for cue in [
        "When did Maria Lopez start metformin?",
        "When did Maria Lopez switch to insulin?",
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
    let cue = "When did Maria Lopez start metformin?";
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
            "マリア・ロペス",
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
            "Maria Lopez",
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

/// One domain's relation chain: two memories joined at a bridge entity, a
/// distractor holding the last relation from another entity, the cue that
/// asks across both, and the entity that answers it.
struct Chain {
    domain: &'static str,
    lang: &'static str,
    memories: Vec<(Memory, Composition)>,
    cue: &'static str,
    answer: &'static str,
}

/// A memory `text` stating `quote`: `subject` `base_form` `object`, the
/// relation written as `words`.
fn chain_memory(
    text: &str,
    lang: &'static str,
    (quote, words, base_form, definition): (&str, &str, &str, &str),
    subject: (&str, Kind),
    object: (&str, Kind),
) -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(quote, base_form, definition)
                .with(
                    "predicate",
                    json!({
                        "base_form": base_form,
                        "definition": definition,
                        "symmetric": false,
                        "text": words,
                    }),
                )
                .subject(Role::named(subject.0, subject.1))
                .object(Role::named(object.0, object.1)),
        )
        .name(subject.0, subject.1)
        .name(object.0, object.1);
    (Memory::new(text).lang(lang), composition)
}

fn chains() -> Vec<Chain> {
    use Kind::{Organization, Person, Place, Thing};
    vec![
        Chain {
            domain: "medical",
            lang: "en",
            memories: vec![
                chain_memory(
                    "Dr. Brandt saw Maria on the ward.",
                    "en",
                    ("Dr. Brandt saw Maria", "saw", "see", "examine a patient"),
                    ("Dr. Brandt", Person),
                    ("Maria", Person),
                ),
                chain_memory(
                    "Dr. Brandt prescribed apixaban.",
                    "en",
                    (
                        "Dr. Brandt prescribed apixaban",
                        "prescribed",
                        "prescribe",
                        "order a medicine",
                    ),
                    ("Dr. Brandt", Person),
                    ("apixaban", Thing),
                ),
                chain_memory(
                    "Dr. Okafor prescribed ibuprofen.",
                    "en",
                    (
                        "Dr. Okafor prescribed ibuprofen",
                        "prescribed",
                        "prescribe",
                        "order a medicine",
                    ),
                    ("Dr. Okafor", Person),
                    ("ibuprofen", Thing),
                ),
            ],
            cue: "Which drug was prescribed by the doctor who saw Maria?",
            answer: "apixaban",
        },
        Chain {
            domain: "code",
            lang: "en",
            memories: vec![
                chain_memory(
                    "billing-api depends on orders-db.",
                    "en",
                    (
                        "billing-api depends on orders-db",
                        "depends on",
                        "depend on",
                        "need to work",
                    ),
                    ("billing-api", Thing),
                    ("orders-db", Thing),
                ),
                chain_memory(
                    "orders-db runs in eu-west-1.",
                    "en",
                    (
                        "orders-db runs in eu-west-1",
                        "runs in",
                        "run in",
                        "be hosted in a region",
                    ),
                    ("orders-db", Thing),
                    ("eu-west-1", Place),
                ),
                chain_memory(
                    "search-api runs in us-east-2.",
                    "en",
                    (
                        "search-api runs in us-east-2",
                        "runs in",
                        "run in",
                        "be hosted in a region",
                    ),
                    ("search-api", Thing),
                    ("us-east-2", Place),
                ),
            ],
            cue: "Which region does the database billing-api depends on run in?",
            answer: "eu-west-1",
        },
        Chain {
            domain: "conversation",
            lang: "en",
            memories: vec![
                chain_memory(
                    "Sam adopted Rufo last spring.",
                    "en",
                    (
                        "Sam adopted Rufo",
                        "adopted",
                        "adopt",
                        "take an animal home",
                    ),
                    ("Sam", Person),
                    ("Rufo", Thing),
                ),
                chain_memory(
                    "Sam works at Northgate Clinic.",
                    "en",
                    (
                        "Sam works at Northgate Clinic",
                        "works at",
                        "work at",
                        "be employed by",
                    ),
                    ("Sam", Person),
                    ("Northgate Clinic", Organization),
                ),
                chain_memory(
                    "Lena works at Harbor Bakery.",
                    "en",
                    (
                        "Lena works at Harbor Bakery",
                        "works at",
                        "work at",
                        "be employed by",
                    ),
                    ("Lena", Person),
                    ("Harbor Bakery", Organization),
                ),
            ],
            cue: "Where does the person who adopted Rufo work at?",
            answer: "Northgate Clinic",
        },
        Chain {
            domain: "japanese",
            lang: "ja",
            memories: vec![
                chain_memory(
                    "健太がルフォを引き取った。",
                    "ja",
                    (
                        "健太がルフォを引き取った",
                        "引き取った",
                        "引き取る",
                        "動物を家に迎える",
                    ),
                    ("健太", Person),
                    ("ルフォ", Thing),
                ),
                chain_memory(
                    "健太は青葉病院に勤めている。",
                    "ja",
                    (
                        "健太は青葉病院に勤めている",
                        "勤めている",
                        "勤める",
                        "雇われている",
                    ),
                    ("健太", Person),
                    ("青葉病院", Organization),
                ),
                chain_memory(
                    "美咲は港ベーカリーに勤めている。",
                    "ja",
                    (
                        "美咲は港ベーカリーに勤めている",
                        "勤めている",
                        "勤める",
                        "雇われている",
                    ),
                    ("美咲", Person),
                    ("港ベーカリー", Organization),
                ),
            ],
            cue: "ルフォを引き取った人が勤める病院は",
            answer: "青葉病院",
        },
    ]
}

/// A traced recall of `cue` in `space` with the graph read.
async fn graph_recall(lab: &mut Lab, space: Space, cue: &str) -> crate::harness::Recalled {
    let mut request = crate::harness::reads::recall_request(space, cue);
    request.include_graph = true;
    lab.recall_with(request).await
}

/// The entity a path's answer names, if it names one.
fn answered_entity(path: &brain_protocol::ops::memory::PathView) -> Option<[u8; 16]> {
    match path.answer()? {
        brain_protocol::ops::memory::ClaimValueWire::Entity { entity, .. } => Some(entity.id),
        _ => None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relation_chain_cue_is_answered_by_a_complete_path_in_every_domain() {
    let mut outcomes = Vec::new();
    for chain in chains() {
        let mut lab = Lab::boot(Setup::default()).await;
        let mut written = Vec::new();
        for (memory, composition) in &chain.memories {
            written.push(lab.write(memory, composition).await.settled().memory);
        }
        let answer = lab.entity(chain.answer).await.entity_id;
        let recalled = graph_recall(&mut lab, SPACE, chain.cue).await;
        let frame = &recalled.frame;
        let walk = frame.trace.as_ref().and_then(|trace| trace.walk.clone());
        let best = frame.paths.first();
        let reserved = walk
            .as_ref()
            .and_then(|walk| walk.paths.first())
            .map_or(0, |path| path.reserved);
        let answer_memory = written[1];
        eprintln!(
            "chain {}: lang={} paths={} complete={:?} answered={} reserved={} answer_rank={:?} stop={:?} reads={:?} rows={:?} walk_us={:?}",
            chain.domain,
            chain.lang,
            frame.paths.len(),
            best.map(|path| path.completion()),
            best.and_then(answered_entity) == Some(answer),
            reserved,
            recalled.rank(answer_memory),
            walk.as_ref().and_then(|walk| walk.stop),
            walk.as_ref().map(|walk| walk.reads),
            walk.as_ref()
                .map(|walk| walk.depths.iter().map(|depth| depth.rows_read).sum::<u32>()),
            walk.as_ref().map(|walk| walk.elapsed_us),
        );
        outcomes.push((
            chain.domain,
            best.is_some_and(|path| path.is_complete()),
            best.and_then(answered_entity) == Some(answer),
            recalled.rank(answer_memory).is_some(),
            best.map_or(0, |path| path.edges().len()),
        ));
        lab.stop().await;
    }
    for (domain, complete, answered, on_page, edges) in &outcomes {
        assert!(
            complete,
            "{domain}: the chain is walked to its end: {outcomes:?}"
        );
        assert!(
            answered,
            "{domain}: the path answers with the chain's far entity: {outcomes:?}"
        );
        assert!(
            on_page,
            "{domain}: the answer's evidence holds a page place: {outcomes:?}"
        );
        assert_eq!(*edges, 2, "{domain}: one edge per relation: {outcomes:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_walk_never_crosses_spaces() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.create_other_space().await;
    let chain = chains().remove(2);
    let (adopted, adopted_composition) = &chain.memories[0];
    let (works, works_composition) = &chain.memories[1];
    lab.write_in(OTHER, adopted, adopted_composition)
        .await
        .settled();
    lab.write_in(OTHER, works, works_composition)
        .await
        .settled();
    lab.write(adopted, adopted_composition).await.settled();
    let space_entities: BTreeSet<[u8; 16]> = lab
        .entities()
        .await
        .iter()
        .map(|entity| entity.entity_id)
        .collect();

    let recalled = graph_recall(&mut lab, SPACE, chain.cue).await;

    assert!(
        recalled.frame.paths.iter().all(|path| !path.is_complete()),
        "this space holds no second relation, so no path completes: {:?}",
        recalled.frame.paths
    );
    for path in recalled.frame.paths.iter() {
        assert!(space_entities.contains(&path.anchor().entity.id));
        for edge in path.edges() {
            assert!(
                space_entities.contains(&edge.from.id),
                "every edge starts at an entity of this space: {edge:?}"
            );
        }
    }
    lab.stop().await;
}
