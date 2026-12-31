//! A fact whose two entity-valued fillers bind the same entity from the same
//! cited words relates a mention to itself and states nothing: admission
//! refuses it as `self_relation`, stores none of it, and counts it as a
//! refused fact. Two mentions of one entity, each cited at its own words, are
//! a reflexive fact and are kept. An identity claim whose words are the very
//! words its target filler cites names nothing new and is dropped as
//! `same_as_malformed`, its fact kept.

use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::entity::ops::entity_get;
use crate::schema::declared::ActiveVocabulary;
use crate::tables::entity::ENTITIES_TABLE;
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason, AssertionSetRows,
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot,
    CitationRef, DetectionLabelId, IdentityTarget,
};
use brain_core::nodes::{AssertionKind, Role, StructuralSlot, Value};
use brain_core::time::Span;
use brain_core::EntityId;
use redb::ReadableTable;

/// One domain: a memory naming one referent twice around a verb, the
/// referent's name and kind, and the verb.
struct Reflexive {
    text: &'static str,
    name: &'static str,
    kind: &'static str,
    verb: &'static str,
}

const DOMAINS: [Reflexive; 3] = [
    Reflexive {
        text: "Halvorsen Freight invoiced Halvorsen Freight for the pallets.",
        name: "Halvorsen Freight",
        kind: "organization",
        verb: "invoiced",
    },
    Reflexive {
        text: "Ines Marlowe reviewed Ines Marlowe's own grant draft.",
        name: "Ines Marlowe",
        kind: "person",
        verb: "reviewed",
    },
    Reflexive {
        text: "Kessel Ridge drains into Kessel Ridge after the thaw.",
        name: "Kessel Ridge",
        kind: "place",
        verb: "drains",
    },
];

fn referent_label(vocabulary: &ActiveVocabulary, kind: &str) -> Option<DetectionLabelId> {
    vocabulary.detection_labels().referent_keyed(kind)
}

/// The named referent `name` cited at `at`, labelled `kind`.
fn named(vocabulary: &ActiveVocabulary, at: Span, name: &str, kind: &str) -> CandidateSlot {
    let mut entity = CandidateEntity::named(at, name, None).unwrap();
    if let CandidateEntityRef::Named(mention) = &mut entity.reference {
        mention.label = referent_label(vocabulary, kind);
    }
    CandidateSlot::Entity(entity)
}

/// The second occurrence of `words` in `text`.
fn second(text: &str, words: &str) -> Span {
    let first = text.find(words).unwrap() + words.len();
    let start = first + text[first..].find(words).unwrap();
    Span::new(start as u32, (start + words.len()) as u32).unwrap()
}

/// Publishes `domain`'s fact with its subject cited at the first mention and
/// its object cited at `object_at`.
fn publish_reflexive(
    db: &crate::MetadataDb,
    domain: &Reflexive,
    object_at: Span,
) -> (SpaceDerivationApplied, AssertionSetRows) {
    let vocabulary = vocabulary(db);
    let mut input = FixtureExtraction::new(&vocabulary, domain.text, &[]);
    let first = citation(domain.text, domain.name);
    input.push(
        AssertionKind::Event,
        domain.verb,
        vec![
            CandidateRole::Slot {
                slot: StructuralSlot::Subject,
                value: named(&vocabulary, first, domain.name, domain.kind),
            },
            CandidateRole::Slot {
                slot: StructuralSlot::Object,
                value: named(&vocabulary, object_at, domain.name, domain.kind),
            },
        ],
        Vec::new(),
        None,
    );
    input.publish(db, memory(1), 10)
}

fn dispositions(rows: &AssertionSetRows) -> Vec<AdmissionDisposition> {
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    admission
        .outcomes()
        .iter()
        .map(|row| row.disposition)
        .collect()
}

fn diagnostics(rows: &AssertionSetRows) -> Vec<AdmissionDiagnosticKind> {
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    admission
        .diagnostics()
        .as_slice()
        .iter()
        .map(|row| row.kind)
        .collect()
}

fn refused_facts(db: &crate::MetadataDb) -> u64 {
    crate::space_settlement::read_status(&db.read_txn().unwrap())
        .unwrap()
        .resolution()
        .refused_facts()
}

/// The entities of the space, live or not, recorded under `name`.
fn entities_named(db: &crate::MetadataDb, name: &str) -> Vec<EntityId> {
    let read = db.read_txn().unwrap();
    let ids: Vec<EntityId> = read
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| EntityId::from_bytes(entry.unwrap().0.value()))
        .collect();
    ids.into_iter()
        .filter(|id| {
            entity_get(&read, &keys(), *id)
                .unwrap()
                .is_some_and(|entity| entity.canonical_name.as_deref() == Some(name))
        })
        .collect()
}

#[test]
fn a_fact_binding_one_entity_twice_from_the_same_words_is_refused_and_never_stored() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let (_, rows) = publish_reflexive(&db, domain, citation(domain.text, domain.name));
        assert_eq!(
            dispositions(&rows),
            [AdmissionDisposition::Dropped(AdmissionReason::SelfRelation)],
            "{}",
            domain.text
        );
        assert_eq!(rows.rows().count(), 0, "{}: nothing stored", domain.text);
        assert!(
            entities_named(&db, domain.name).is_empty(),
            "{}: a refused fact creates no entity",
            domain.text
        );
        assert_eq!(refused_facts(&db), 1, "{}", domain.text);
    }
}

#[test]
fn a_reflexive_fact_citing_two_mentions_of_one_entity_is_kept() {
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let (_, rows) = publish_reflexive(&db, domain, second(domain.text, domain.name));
        let [AdmissionDisposition::Admitted(_)] = dispositions(&rows)[..] else {
            panic!("{}: {:?}", domain.text, dispositions(&rows));
        };
        let [entity] = entities_named(&db, domain.name)[..] else {
            panic!("{}: one entity", domain.text);
        };
        let row = rows.rows().next().unwrap();
        let bound: Vec<_> = row
            .assertion()
            .roles()
            .iter()
            .filter_map(|role| match role {
                Role::Subject(filler) | Role::Object(filler) => Some(filler),
                _ => None,
            })
            .map(|filler| match (&filler.value, filler.citation) {
                (Value::Entity { id, .. }, brain_core::nodes::Citation::Span(span)) => (*id, span),
                other => panic!("{}: {other:?}", domain.text),
            })
            .collect();
        assert_eq!(
            bound,
            [
                (entity, citation(domain.text, domain.name)),
                (entity, second(domain.text, domain.name)),
            ],
            "{}",
            domain.text
        );
        assert_eq!(refused_facts(&db), 0, "{}", domain.text);
    }
}

#[test]
fn a_mention_beside_the_roles_never_makes_a_self_relation() {
    // A `referent` qualifier naming the subject's own words is a mention,
    // not a role: the fact is kept.
    for domain in &DOMAINS {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, domain.text, &[]);
        let first = citation(domain.text, domain.name);
        input.push(
            AssertionKind::Event,
            domain.verb,
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: named(&vocabulary, first, domain.name, domain.kind),
                },
                CandidateRole::Qualifier {
                    label: "referent".into(),
                    value: named(&vocabulary, first, domain.name, domain.kind),
                },
            ],
            Vec::new(),
            None,
        );
        let (_, rows) = input.publish(&db, memory(1), 10);
        let [AdmissionDisposition::Admitted(_)] = dispositions(&rows)[..] else {
            panic!("{}: {:?}", domain.text, dispositions(&rows));
        };
    }
}

#[test]
fn naming_words_that_are_their_targets_own_words_are_a_malformed_claim_and_the_fact_is_kept() {
    // Ledger, field survey and registry: the claim's words are the words the
    // subject cites, so they name nothing new.
    for (text, name, kind, verb) in [
        (
            "Brightwater Cooperative audited the mill.",
            "Brightwater Cooperative",
            "organization",
            "audited",
        ),
        (
            "Osric Vale mapped the delta.",
            "Osric Vale",
            "person",
            "mapped",
        ),
        (
            "Pell Harbour flooded in March.",
            "Pell Harbour",
            "place",
            "flooded",
        ),
    ] {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &[]);
        let at = citation(text, name);
        input.push(
            AssertionKind::Event,
            verb,
            vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: named(&vocabulary, at, name, kind),
                },
                CandidateRole::Qualifier {
                    label: "called".into(),
                    value: CandidateSlot::Literal {
                        text: name.into(),
                        citation: CandidateCitation::Quote(CitationRef::Text(at)),
                    },
                },
            ],
            Vec::new(),
            None,
        );
        input.same_as(name, IdentityTarget::Cited(CitationRef::Text(at)), 1);
        let (_, rows) = input.publish(&db, memory(1), 10);
        let [AdmissionDisposition::Admitted(_)] = dispositions(&rows)[..] else {
            panic!("{text}: {:?}", dispositions(&rows));
        };
        assert_eq!(
            diagnostics(&rows),
            [AdmissionDiagnosticKind::SameAsMalformed],
            "{text}"
        );
    }
}
