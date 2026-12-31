//! An entity's kind comes from a declaration (the source's creator kind),
//! else from the kinds admitted facts give it, else it is unknown. A detector
//! label is never kind evidence: a span only the detector labels gives its
//! entity no kind, a composer kind outranks the label it disagrees with, and
//! detector-only mentions never vote among the kinds facts gave.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use crate::entity::ops::entity_get;
use crate::schema::declared::ActiveVocabulary;
use crate::tables::entity::ENTITIES_TABLE;
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AssertionSetRows, CandidateCitation, CandidateEntity, CandidateRole,
    CandidateSlot, CitationRef,
};
use brain_core::nodes::{AssertionEntityType, AssertionKind, EntityTypeResolution, StructuralSlot};
use brain_core::EntityId;
use redb::ReadableTable;

fn literal(text: &str, words: &str) -> CandidateSlot {
    CandidateSlot::Literal {
        text: words.into(),
        citation: CandidateCitation::Quote(CitationRef::Text(super::liveness::citation(
            text, words,
        ))),
    }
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

fn kind_of(db: &crate::MetadataDb, id: EntityId) -> Option<String> {
    entity_get(&db.read_txn().unwrap(), &keys(), id)
        .unwrap()
        .and_then(|entity| entity.kind.map(|kind| kind.as_str().to_owned()))
}

fn admitted(rows: &AssertionSetRows) -> bool {
    let StageState::Completed(admission) = rows.receipt().admit() else {
        return false;
    };
    admission
        .outcomes()
        .iter()
        .all(|row| matches!(row.disposition, AdmissionDisposition::Admitted(_)))
}

/// The type a composer proposes when it classifies a referent as `kind`.
fn composer_kind(vocabulary: &ActiveVocabulary, kind: &str) -> AssertionEntityType {
    let labels = vocabulary.detection_labels();
    let label = labels.get(labels.referent_keyed(kind).unwrap()).unwrap();
    AssertionEntityType::new(
        label.key.clone(),
        label.prompt.clone(),
        label
            .entity_type
            .map_or(EntityTypeResolution::Open, EntityTypeResolution::Declared),
    )
    .unwrap()
}

/// How the role citing the detected span is composed.
#[derive(Clone, Copy)]
enum Subject<'k> {
    /// Only the detector labels the span.
    DetectedOnly,
    /// The composer classifies the span as the given kind.
    Composed(&'k str),
}

/// Publishes `text`, whose one fact's subject cites `name`, detected with
/// the label `label` and composed as `subject`.
fn publish(
    db: &crate::MetadataDb,
    memory_id: MemoryId,
    lsn: u64,
    (text, name, label, verb, object): (&str, &str, &str, &str, &str),
    subject: Subject<'_>,
) -> AssertionSetRows {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let vocabulary = vocabulary(db);
    let mut input = FixtureExtraction::new(&vocabulary, text, &[(name, label)]);
    let value = match (subject, input.detected_only(name)) {
        (Subject::DetectedOnly, value) => value,
        (Subject::Composed(kind), CandidateSlot::Entity(entity)) => {
            CandidateSlot::Entity(CandidateEntity::new(
                entity.reference,
                Some(composer_kind(&vocabulary, kind)),
                false,
            ))
        }
        (Subject::Composed(_), other) => panic!("{text}: {other:?}"),
    };
    input.push(
        AssertionKind::Event,
        verb,
        vec![
            CandidateRole::Slot {
                slot: StructuralSlot::Subject,
                value,
            },
            CandidateRole::Slot {
                slot: StructuralSlot::Object,
                value: literal(text, object),
            },
        ],
        Vec::new(),
        None,
    );
    let (_, rows) = input.publish(db, memory_id, lsn);
    assert!(admitted(&rows), "{text}");
    rows
}

/// Memories in three domains whose subject's label declares an entity
/// type, so the span is an entity whatever its kind.
const TYPED: [(&str, &str, &str, &str, &str); 3] = [
    (
        "Saoirse Quill calibrated the seismograph.",
        "Saoirse Quill",
        "individual",
        "calibrated",
        "the seismograph",
    ),
    (
        "Brannock Mills recalled the flour batch.",
        "Brannock Mills",
        "employer",
        "recalled",
        "the flour batch",
    ),
    (
        "Tobiah Wren appealed the parking fine.",
        "Tobiah Wren",
        "individual",
        "appealed",
        "the parking fine",
    ),
];

#[test]
fn a_span_only_the_detector_labels_gives_its_entity_no_kind() {
    for case in TYPED {
        let (_dir, db, _) = fixture();
        publish(&db, memory(1), 10, case, Subject::DetectedOnly);
        let [entity] = entities_named(&db, case.1)[..] else {
            panic!("{}: the declared label's type makes it an entity", case.0);
        };
        assert_eq!(kind_of(&db, entity), None, "{}", case.0);
    }
}

#[test]
fn a_span_only_the_detector_labels_with_no_declared_type_is_no_entity() {
    for (text, name, label, verb, object) in [
        (
            "Fenwick Arbor pruned the hedges.",
            "Fenwick Arbor",
            "organization",
            "pruned",
            "the hedges",
        ),
        (
            "Lio Brandt filed the tax return.",
            "Lio Brandt",
            "person",
            "filed",
            "the tax return",
        ),
        (
            "Mount Ossery shed a glacier.",
            "Mount Ossery",
            "place",
            "shed",
            "a glacier",
        ),
    ] {
        let (_dir, db, _) = fixture();
        publish(
            &db,
            memory(1),
            10,
            (text, name, label, verb, object),
            Subject::DetectedOnly,
        );
        assert!(entities_named(&db, name).is_empty(), "{text}");
    }
}

#[test]
fn the_kind_a_fact_gives_sets_the_kind_and_outranks_a_disagreeing_label() {
    for (text, name, label, composed, verb, object) in [
        (
            "Harrow Array tracked the comet.",
            "Harrow Array",
            "organization",
            "thing",
            "tracked",
            "the comet",
        ),
        (
            "Juniper Vale hosted the seed swap.",
            "Juniper Vale",
            "person",
            "place",
            "hosted",
            "the seed swap",
        ),
        (
            "Corvane Supply restocked the clinic.",
            "Corvane Supply",
            "organization",
            "organization",
            "restocked",
            "the clinic",
        ),
    ] {
        let (_dir, db, _) = fixture();
        publish(
            &db,
            memory(1),
            10,
            (text, name, label, verb, object),
            Subject::Composed(composed),
        );
        let [entity] = entities_named(&db, name)[..] else {
            panic!("{text}: one entity");
        };
        assert_eq!(kind_of(&db, entity).as_deref(), Some(composed), "{text}");
    }
}

#[test]
fn conflicting_fact_kinds_follow_the_kind_evidence_rule_and_detector_labels_never_vote() {
    // Garden log, observatory log and ledger: the first memory classifies
    // the referent one way, the second another, the tie keeps the first;
    // detector-only mentions labelling it a third way change nothing, and a
    // third fact of the second kind outweighs the first.
    for (name, first, second, detected) in [
        ("Ashgrove", "place", "organization", "person"),
        ("Tern Relay", "thing", "organization", "place"),
        ("Odalys Fenn", "person", "organization", "place"),
    ] {
        let (_dir, db, _) = fixture();
        let text = format!("{name} reported the figures.");
        let at = |kind| (text.as_str(), name, kind, "reported", "the figures");
        publish(&db, memory(1), 10, at(first), Subject::Composed(first));
        publish(&db, memory(2), 20, at(second), Subject::Composed(second));
        let [entity] = entities_named(&db, name)[..] else {
            panic!("{name}: one entity");
        };
        assert_eq!(kind_of(&db, entity).as_deref(), Some(first), "{name}: tie");
        publish(&db, memory(3), 30, at(detected), Subject::DetectedOnly);
        publish(&db, memory(4), 40, at(detected), Subject::DetectedOnly);
        assert_eq!(
            kind_of(&db, entity).as_deref(),
            Some(first),
            "{name}: detector labels cast no vote"
        );
        publish(&db, memory(5), 50, at(second), Subject::Composed(second));
        assert_eq!(
            kind_of(&db, entity).as_deref(),
            Some(second),
            "{name}: the kind more facts give"
        );
    }
}
