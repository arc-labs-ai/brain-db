//! A description names an entity by what the composer's labels say about its
//! words. A bare role or kind with no holder ("friend", "customer") is no
//! particular person and stays its cited words; a held or singled-out
//! description ("Dr. Patel's nurse", "the defendant") and a proper name each
//! create one. Descriptions differing only by case or grammatical number
//! ("the turtle", "the Turtles") resolve to one entity of their kind, while a
//! distinguishing word ("the second draft") and a proper name ("Jones") keep
//! their own.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::own_account::{cites, statements};
use super::*;
use crate::entity::ops::entity_get;
use crate::schema::declared::ActiveVocabulary;
use crate::tables::entity::ENTITIES_TABLE;
use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot,
    CitationRef,
};
use brain_core::nodes::{
    AssertionKind, Determination, ReferenceLabel, ReferentNumber, StructuralSlot,
};
use brain_core::{EntityId, Statement, StatementObject, StatementValue};
use redb::ReadableTable;

/// A role's words naming a referent: the quote, the composer's name for it,
/// the referent label of its kind, the composer's reference label and its
/// determination of the referent.
#[derive(Clone, Copy)]
struct Words {
    quote: &'static str,
    name: &'static str,
    kind: &'static str,
    label: ReferenceLabel,
    determination: Determination,
}

impl Words {
    const fn determined(self, number: Option<ReferentNumber>, definite: Option<bool>) -> Self {
        Self {
            determination: Determination { number, definite },
            ..self
        }
    }
}

/// The holder the composer marks on the subject: its quote, name and kind.
type Held = Option<(&'static str, &'static str, &'static str)>;

/// One memory: its text, predicate surface, subject words, object quote and
/// the subject's holder.
#[derive(Clone, Copy)]
struct Told {
    text: &'static str,
    surface: &'static str,
    subject: Words,
    object: &'static str,
    held: Held,
}

const fn described(quote: &'static str, name: &'static str, kind: &'static str) -> Words {
    Words {
        quote,
        name,
        kind,
        label: ReferenceLabel::Described,
        determination: Determination::UNSTATED,
    }
}

const fn named(quote: &'static str, kind: &'static str) -> Words {
    Words {
        quote,
        name: quote,
        kind,
        label: ReferenceLabel::Named,
        determination: Determination::UNSTATED,
    }
}

const fn told(
    text: &'static str,
    surface: &'static str,
    subject: Words,
    object: &'static str,
) -> Told {
    Told {
        text,
        surface,
        subject,
        object,
        held: None,
    }
}

fn referent_label(
    vocabulary: &ActiveVocabulary,
    kind: &str,
) -> Option<brain_core::nodes::assertion_derivation::DetectionLabelId> {
    vocabulary
        .detection_labels()
        .groups()
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key.rsplit(':').next() == Some(kind))
        .map(|label| label.id)
}

/// Publishes `told` from `memory_id` at `lsn`.
fn publish(db: &crate::MetadataDb, memory_id: MemoryId, lsn: u64, told: &Told) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let vocabulary = vocabulary(db);
    let words = told.subject;
    let mut subject =
        CandidateEntity::named(citation(told.text, words.quote), words.name, None).unwrap();
    if let CandidateEntityRef::Named(mention) = &mut subject.reference {
        mention.label = referent_label(&vocabulary, words.kind);
    }
    let mut input = FixtureExtraction::new(&vocabulary, told.text, &[]);
    input.ingested_at(AT);
    input.push(
        AssertionKind::Event,
        told.surface,
        vec![
            CandidateRole::Slot {
                slot: StructuralSlot::Subject,
                value: CandidateSlot::Entity(subject),
            },
            CandidateRole::Slot {
                slot: StructuralSlot::Object,
                value: CandidateSlot::Literal {
                    text: told.object.into(),
                    citation: CandidateCitation::Quote(CitationRef::Text(citation(
                        told.text,
                        told.object,
                    ))),
                },
            },
        ],
        Vec::new(),
        None,
    );
    input.labelled_as(words.quote, words.label, words.determination);
    if let Some((quote, name, kind)) = told.held {
        input.held_by(words.quote, quote, name, kind);
        input.labelled(quote, ReferenceLabel::Named);
    }
    input.publish(db, memory_id, lsn);
}

/// The live entities of the space: their recorded names and kinds.
fn entities(db: &crate::MetadataDb) -> Vec<(String, Option<String>)> {
    let read = db.read_txn().unwrap();
    let ids: Vec<EntityId> = read
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| EntityId::from_bytes(entry.unwrap().0.value()))
        .collect();
    ids.into_iter()
        .filter_map(|id| entity_get(&read, &keys(), id).unwrap())
        .filter(|entity| entity.merged_into.is_none())
        .filter_map(|entity| {
            Some((
                entity.canonical_name?,
                entity.kind.map(|kind| kind.as_str().to_owned()),
            ))
        })
        .collect()
}

/// The live entity of the space whose recorded name is `name`.
fn entity_named(db: &crate::MetadataDb, name: &str) -> Option<EntityId> {
    let read = db.read_txn().unwrap();
    let ids: Vec<EntityId> = read
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| EntityId::from_bytes(entry.unwrap().0.value()))
        .collect();
    ids.into_iter().find(|id| {
        entity_get(&read, &keys(), *id)
            .unwrap()
            .is_some_and(|entity| {
                entity.merged_into.is_none() && entity.canonical_name.as_deref() == Some(name)
            })
    })
}

fn of_kind(db: &crate::MetadataDb, kind: &str) -> Vec<String> {
    entities(db)
        .into_iter()
        .filter(|(_, held)| held.as_deref() == Some(kind))
        .map(|(name, _)| name)
        .collect()
}

/// The subjects of the statements `memory_id` files.
fn subjects_of(db: &crate::MetadataDb, memory_id: MemoryId) -> Vec<SubjectRef> {
    statements(db)
        .into_iter()
        .filter(|statement| cites(statement, memory_id))
        .map(|statement| statement.subject)
        .collect()
}

/// The subject of the one statement `memory_id` files.
fn subject_of(db: &crate::MetadataDb, memory_id: MemoryId) -> SubjectRef {
    let [subject]: [SubjectRef; 1] = subjects_of(db, memory_id).try_into().unwrap();
    subject
}

#[test]
fn a_bare_description_of_a_person_stays_its_words_in_each_domain() {
    for told in [
        told(
            "friend recommended the novel.",
            "recommended",
            described("friend", "friend", "person"),
            "the novel",
        ),
        told(
            "customer returned the blender.",
            "returned",
            described("customer", "customer", "person"),
            "the blender",
        ),
        told(
            "woman reported dizziness.",
            "reported",
            described("woman", "woman", "person"),
            "dizziness",
        ),
    ] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &told);
        assert!(
            of_kind(&db, "person").is_empty(),
            "{}: no person entity for a bare description",
            told.text
        );
        let subjects = subjects_of(&db, first);
        assert!(
            !subjects.is_empty()
                && subjects
                    .iter()
                    .all(|subject| matches!(subject, SubjectRef::Literal(_))),
            "{}: the fact keeps the description's words: {subjects:?}",
            told.text
        );
    }
}

#[test]
fn a_held_singled_out_or_named_person_is_an_entity_in_each_domain() {
    let held = Told {
        held: Some(("Dr. Patel", "Dr. Patel", "person")),
        ..told(
            "Dr. Patel's nurse called the pharmacy.",
            "called",
            described("Dr. Patel's nurse", "nurse", "person"),
            "the pharmacy",
        )
    };
    let singled_out = told(
        "The defendant appealed the ruling.",
        "appealed",
        described("The defendant", "defendant", "person"),
        "the ruling",
    );
    let proper = told(
        "Sam recommended the novel.",
        "recommended",
        named("Sam", "person"),
        "the novel",
    );
    for (told, name) in [(held, "nurse"), (singled_out, "defendant"), (proper, "Sam")] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &told);
        assert!(
            of_kind(&db, "person").iter().any(|person| person == name),
            "{}: {name} is a person entity: {:?}",
            told.text,
            entities(&db)
        );
        assert!(
            subjects_of(&db, first)
                .iter()
                .any(|subject| matches!(subject, SubjectRef::Entity(_))),
            "{}",
            told.text
        );
    }
}

#[test]
fn a_bare_description_of_a_thing_still_names_an_entity_in_each_domain() {
    for told in [
        told(
            "turtle ate the lettuce.",
            "ate",
            described("turtle", "turtle", "thing"),
            "the lettuce",
        ),
        told(
            "router dropped packets.",
            "dropped",
            described("router", "router", "thing"),
            "packets",
        ),
    ] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &told);
        assert_eq!(of_kind(&db, "thing"), [told.subject.name], "{}", told.text);
    }
}

#[test]
fn descriptions_differing_only_by_case_or_number_name_one_entity_in_each_domain() {
    for (earlier, later) in [
        (
            told(
                "The turtle ate lettuce.",
                "ate",
                described("The turtle", "turtle", "thing"),
                "lettuce",
            ),
            told(
                "The Turtles slept all day.",
                "slept",
                described("The Turtles", "Turtles", "thing"),
                "all day",
            ),
        ),
        (
            told(
                "The failing build blocked the release.",
                "blocked",
                described("The failing build", "failing build", "thing"),
                "the release",
            ),
            told(
                "The failing builds delayed the hotfix.",
                "delayed",
                described("The failing builds", "failing builds", "thing"),
                "the hotfix",
            ),
        ),
        (
            told(
                "The blood panels showed anemia.",
                "showed",
                described("The blood panels", "blood panels", "thing"),
                "anemia",
            ),
            told(
                "The Blood Panel was repeated today.",
                "repeated",
                described("The Blood Panel", "Blood Panel", "thing"),
                "today",
            ),
        ),
    ] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &earlier);
        publish(&db, memory(2), 11, &later);
        assert_eq!(
            of_kind(&db, "thing").len(),
            1,
            "{} / {}: one entity: {:?}",
            earlier.text,
            later.text,
            entities(&db)
        );
        let subject = subject_of(&db, first);
        assert!(matches!(subject, SubjectRef::Entity(_)));
        assert_eq!(subject_of(&db, memory(2)), subject, "{}", later.text);
    }
}

#[test]
fn a_proper_name_is_matched_by_case_alone_and_never_stemmed_in_each_domain() {
    for (earlier, later) in [
        (
            told(
                "Jones called the clinic.",
                "called",
                named("Jones", "person"),
                "the clinic",
            ),
            told(
                "Jone called the clinic.",
                "called",
                named("Jone", "person"),
                "the clinic",
            ),
        ),
        (
            told(
                "Sensor Banks failed the audit.",
                "failed",
                named("Sensor Banks", "thing"),
                "the audit",
            ),
            told(
                "Sensor Bank passed the audit.",
                "passed",
                named("Sensor Bank", "thing"),
                "the audit",
            ),
        ),
    ] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &earlier);
        publish(&db, memory(2), 11, &later);
        assert_ne!(
            subject_of(&db, first),
            subject_of(&db, memory(2)),
            "{} / {}: two names, two entities",
            earlier.text,
            later.text
        );
        let shouted = Told {
            text: "JONES CALLED THE CLINIC.",
            surface: "CALLED",
            subject: named("JONES", "person"),
            object: "THE CLINIC",
            held: None,
        };
        if earlier.subject.kind == "person" {
            publish(&db, memory(3), 12, &shouted);
            assert_eq!(
                subject_of(&db, memory(3)),
                subject_of(&db, first),
                "a proper name matches across case"
            );
        }
    }
}

#[test]
fn a_distinguishing_word_keeps_descriptions_apart_in_each_domain() {
    for (earlier, later) in [
        (
            told(
                "The draft was rejected by counsel.",
                "rejected",
                described("The draft", "draft", "thing"),
                "counsel",
            ),
            told(
                "The second draft was approved by counsel.",
                "approved",
                described("The second draft", "second draft", "thing"),
                "counsel",
            ),
        ),
        (
            told(
                "The replica database lagged overnight.",
                "lagged",
                described("The replica database", "replica database", "thing"),
                "overnight",
            ),
            told(
                "The database restarted overnight.",
                "restarted",
                described("The database", "database", "thing"),
                "overnight",
            ),
        ),
    ] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &earlier);
        publish(&db, memory(2), 11, &later);
        let mut things = of_kind(&db, "thing");
        things.sort();
        let mut expected = vec![
            earlier.subject.name.to_owned(),
            later.subject.name.to_owned(),
        ];
        expected.sort();
        assert_eq!(things, expected, "{} / {}", earlier.text, later.text);
    }
}

const ONE: Option<ReferentNumber> = Some(ReferentNumber::One);
const SEVERAL: Option<ReferentNumber> = Some(ReferentNumber::Several);

#[test]
fn several_or_indefinite_descriptions_of_people_stay_their_words_in_each_domain() {
    let colleagues = Told {
        held: Some(("my", "Ana", "person")),
        ..told(
            "my colleagues loved the offsite.",
            "loved",
            described("my colleagues", "colleagues", "person").determined(SEVERAL, Some(true)),
            "the offsite",
        )
    };
    for told in [
        told(
            "a nurse checked the drip.",
            "checked",
            described("a nurse", "nurse", "person").determined(ONE, Some(false)),
            "the drip",
        ),
        told(
            "some engineers restarted the cluster.",
            "restarted",
            described("some engineers", "engineers", "person").determined(SEVERAL, None),
            "the cluster",
        ),
        told(
            "a customer returned the blender.",
            "returned",
            described("a customer", "customer", "person").determined(ONE, Some(false)),
            "the blender",
        ),
        colleagues,
    ] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &told);
        let people = of_kind(&db, "person");
        assert!(
            !people.iter().any(|person| person == told.subject.name),
            "{}: no person entity for {}: {people:?}",
            told.text,
            told.subject.quote
        );
        // A holder's own claim holding the description's words has the
        // holder as its subject; every other claim the memory files keeps
        // the description's words as its subject.
        let holder = told.held.map(|(_, name, _)| {
            entity_named(&db, name)
                .unwrap_or_else(|| panic!("{}: the holder {name} is an entity", told.text))
        });
        let filed: Vec<Statement> = statements(&db)
            .into_iter()
            .filter(|statement| cites(statement, first))
            .collect();
        let (held_claims, facts): (Vec<&Statement>, Vec<&Statement>) =
            filed.iter().partition(|statement| {
                holder.is_some_and(|holder| statement.subject == SubjectRef::Entity(holder))
            });
        assert!(
            !facts.is_empty()
                && facts
                    .iter()
                    .all(|fact| matches!(fact.subject, SubjectRef::Literal(_))),
            "{}: the fact keeps the description's words: {filed:?}",
            told.text
        );
        if holder.is_some() {
            assert!(
                !held_claims.is_empty()
                    && held_claims.iter().all(|claim| claim.object
                        == StatementObject::Value(StatementValue::Text(
                            told.subject.name.to_owned()
                        ))),
                "{}: the holder holds the description's words, not an entity: {held_claims:?}",
                told.text
            );
        }
    }
}

#[test]
fn one_definite_or_held_person_description_is_an_entity_in_each_domain() {
    let held = Told {
        held: Some(("Dr. Patel", "Dr. Patel", "person")),
        ..told(
            "Dr. Patel's nurse called the pharmacy.",
            "called",
            described("Dr. Patel's nurse", "nurse", "person").determined(ONE, Some(true)),
            "the pharmacy",
        )
    };
    // The quote is the name alone, yet the composer marks one definite
    // individual: the court's defendant and the shift's on-call engineer.
    let defendant = told(
        "defendant appealed the ruling.",
        "appealed",
        described("defendant", "defendant", "person").determined(ONE, Some(true)),
        "the ruling",
    );
    let on_call = told(
        "The on-call engineer paged the vendor.",
        "paged",
        described("The on-call engineer", "on-call engineer", "person").determined(ONE, Some(true)),
        "the vendor",
    );
    let proper = told(
        "Sam recommended the novel.",
        "recommended",
        named("Sam", "person").determined(SEVERAL, Some(false)),
        "the novel",
    );
    for told in [held, defendant, on_call, proper] {
        let (_dir, db, first) = fixture();
        publish(&db, first, 10, &told);
        assert!(
            of_kind(&db, "person")
                .iter()
                .any(|person| person == told.subject.name),
            "{}: {} is a person entity: {:?}",
            told.text,
            told.subject.name,
            entities(&db)
        );
        assert!(
            subjects_of(&db, first)
                .iter()
                .any(|subject| matches!(subject, SubjectRef::Entity(_))),
            "{}",
            told.text
        );
    }
}

#[test]
fn an_unstated_determination_keeps_the_word_comparison_in_each_domain() {
    // Chat "friend" stays its words; court "The defendant" is an entity.
    let (_dir, db, first) = fixture();
    publish(
        &db,
        first,
        10,
        &told(
            "friend recommended the novel.",
            "recommended",
            described("friend", "friend", "person"),
            "the novel",
        ),
    );
    assert!(of_kind(&db, "person").is_empty(), "{:?}", entities(&db));
    let (_dir, db, first) = fixture();
    publish(
        &db,
        first,
        10,
        &told(
            "The defendant appealed the ruling.",
            "appealed",
            described("The defendant", "defendant", "person"),
            "the ruling",
        ),
    );
    assert_eq!(of_kind(&db, "person"), ["defendant"]);
}
