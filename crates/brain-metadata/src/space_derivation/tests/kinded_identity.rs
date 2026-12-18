//! A person and a non-person spelled alike never share an identity, while
//! mentions of one kind (or untyped mentions of one entity) still converge;
//! a part of a person's or an organization's name designates the one entity
//! whose name holds it, and several leave it a new entity with candidates.

use super::liveness::vocabulary;
use super::*;
use crate::entity::merge_proposals_of;
use crate::entity::ops::entity_get;
use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionCandidateParts, CandidateEntity, CandidateEntityRef,
    CandidateOutcome, CandidatePredicate, CandidateRole, CandidateSlot, CitationRef, ComposeLimits,
    ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationGeneration,
    DerivationKey, DetectedSpans, DetectionLabelId, NamedMention,
};
use brain_core::nodes::{
    AssertionKind, AssertionPredicate, Modality, Polarity, PredicateResolution, Recurrence,
    StructuralSlot,
};
use brain_core::time::Span;
use std::sync::Arc;

use crate::assertion_ports::AdmissionInput;
use crate::schema::declared::ActiveVocabulary;
use crate::tables::memory_payload::put_text;

fn label(vocabulary: &ActiveVocabulary, key: &str) -> DetectionLabelId {
    vocabulary
        .detection_labels()
        .groups()
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key.rsplit(':').next() == Some(key))
        .unwrap()
        .id
}

/// A role naming `name` at the `nth` occurrence of it in `text`, of `kind`
/// (none: an untyped mention).
fn role(
    vocabulary: &ActiveVocabulary,
    text: &str,
    slot: StructuralSlot,
    name: &str,
    nth: usize,
    kind: Option<&str>,
) -> CandidateRole {
    let start = text.match_indices(name).nth(nth).unwrap().0;
    let span = Span::new(start as u32, (start + name.len()) as u32).unwrap();
    let mut entity = CandidateEntity::new(
        CandidateEntityRef::Named(NamedMention {
            span,
            label: kind.map(|kind| label(vocabulary, kind)),
        }),
        None,
        false,
    );
    entity.record_resolved_name(name).unwrap();
    CandidateRole::Slot {
        slot,
        value: CandidateSlot::Entity(entity),
    }
}

/// Publishes one memory with one fact `verb` over `roles`; returns the
/// entities its fact bound, in role order.
fn publish(
    db: &crate::MetadataDb,
    vocabulary: &Arc<ActiveVocabulary>,
    slot: u64,
    text: &str,
    verb: &str,
    roles: Vec<CandidateRole>,
) -> Vec<EntityId> {
    let assertion = AssertionCandidate::new(AssertionCandidateParts {
        id: 1,
        text: text.into(),
        span: CitationRef::Text(Span::new(0, text.len() as u32).unwrap()),
        predicate: Some(CandidatePredicate {
            sense: AssertionPredicate::new(
                verb.into(),
                "fixture predicate".into(),
                None,
                None,
                "en".into(),
                PredicateResolution::Open,
                text,
            )
            .unwrap(),
            citation: None,
        }),
        kind: AssertionKind::Event,
        roles,
        circumstances: Vec::new(),
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        recurrence: Recurrence::Single,
        property: None,
        attribution: Vec::new(),
        links: Vec::new(),
        nested: false,
        schema_generation: vocabulary.schema().schema_generation_id(),
    })
    .unwrap();
    let id = memory(slot);
    if slot != 1 {
        seed_memory(db, id, Some(SUBJECT));
    }
    let txn = db.statement_write_txn().unwrap();
    put_text(&txn, Some(&keys()), scope(), id, text.as_bytes()).unwrap();
    let row = txn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(id.to_be_bytes(), row.with_encoded_at_lsn(1))
        .unwrap();
    let attempt = DerivationAttemptContext::new(
        DerivationKey::new(id, DerivationGeneration::new(1).unwrap()).unwrap(),
        1,
        None,
        brain_core::nodes::IngestedAt::from_commit_clock(0),
        Arc::clone(vocabulary.schema()),
    )
    .unwrap();
    let findings = DetectedSpans::new(Vec::new(), vocabulary.detection_labels(), text, 0).unwrap();
    let compose = ComposedAssertions::new(
        vec![ComposedCandidate {
            ordinal: 1,
            outcome: CandidateOutcome::Decoded(assertion),
        }],
        ComposeLimits {
            max_candidates: 4,
            max_roles: 8,
        },
    )
    .unwrap();
    let input =
        AdmissionInput::new(identity(), scope(), &attempt, text, &findings, &compose).unwrap();
    let prepared = prepare_assertion_set(&txn, &keys(), vocabulary, input).unwrap();
    let bound: Vec<EntityId> = prepared
        .rows()
        .rows()
        .flat_map(|row| crate::space_assertion::fillers(row.assertion()))
        .filter_map(|(_, filler)| crate::space_assertion::entity(filler))
        .collect();
    let derivation = SpaceDerivation::new(
        identity(),
        NAMESPACE,
        DerivationOrigin::Extraction { memory_id: id },
        Some(SUBJECT),
        SessionId(4),
        AT,
        DerivationSettlement::Assertions(prepared),
    )
    .unwrap();
    commit_space_derivation(txn, &derivation, &keys(), Lsn(slot * 10)).unwrap();
    bound
}

fn kind_of(db: &crate::MetadataDb, id: EntityId) -> Option<String> {
    let read = db.read_txn().unwrap();
    entity_get(&read, &keys(), id)
        .unwrap()
        .unwrap()
        .kind
        .map(|kind| kind.as_str().to_owned())
}

#[test]
fn a_person_and_a_place_sharing_a_name_in_one_fact_are_two_entities() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Georgia moved to Georgia last spring.";
    let bound = publish(
        &db,
        &vocabulary,
        1,
        text,
        "move",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Georgia",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Destination,
                "Georgia",
                1,
                Some("place"),
            ),
        ],
    );
    let [person, place] = bound[..] else {
        panic!("{bound:?}")
    };
    assert_ne!(person, place);
    assert_eq!(kind_of(&db, person).as_deref(), Some("person"));
    assert_eq!(kind_of(&db, place).as_deref(), Some("place"));
}

#[test]
fn later_memories_bind_each_kind_to_its_own_entity_and_an_untyped_mention_to_the_only_one() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Paris flew to Paris.";
    let first = publish(
        &db,
        &vocabulary,
        1,
        text,
        "fly",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Paris",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Destination,
                "Paris",
                1,
                Some("place"),
            ),
        ],
    );
    let [person, place] = first[..] else {
        panic!("{first:?}")
    };
    assert_ne!(person, place);
    // A later memory of each kind converges on that kind's entity.
    let text = "Paris went back to Paris in May.";
    let later = publish(
        &db,
        &vocabulary,
        2,
        text,
        "go back",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Paris",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Destination,
                "Paris",
                1,
                Some("place"),
            ),
        ],
    );
    assert_eq!(later, vec![person, place]);
    // An untyped mention of a name two kinds share stays unresolved.
    let text = "Paris was mentioned.";
    let untyped = publish(
        &db,
        &vocabulary,
        3,
        text,
        "mention",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Subject,
            "Paris",
            0,
            None,
        )],
    );
    assert!(untyped.is_empty(), "{untyped:?}");
    // One kind only: same-kind and untyped mentions merge across memories.
    let text = "Leah Park joined Acme.";
    let leah = publish(
        &db,
        &vocabulary,
        4,
        text,
        "join",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Leah Park",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Object,
                "Acme",
                0,
                Some("organization"),
            ),
        ],
    );
    let text = "Leah Park met Acme again.";
    let again = publish(
        &db,
        &vocabulary,
        5,
        text,
        "meet",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Leah Park",
                0,
                Some("person"),
            ),
            role(&vocabulary, text, StructuralSlot::Object, "Acme", 0, None),
        ],
    );
    assert_eq!(again, leah);
}

#[test]
fn an_organization_and_a_thing_spelled_alike_stay_one_entity() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Acme shipped the order.";
    let first = publish(
        &db,
        &vocabulary,
        1,
        text,
        "ship",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Subject,
            "Acme",
            0,
            Some("organization"),
        )],
    );
    let text = "Acme was repaired.";
    let later = publish(
        &db,
        &vocabulary,
        2,
        text,
        "repair",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Object,
            "Acme",
            0,
            Some("thing"),
        )],
    );
    assert_eq!(later, first);
}

#[test]
fn a_first_name_or_a_short_company_name_binds_the_one_full_name_holding_it() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Margaret Okonkwo joined Brightline Logistics.";
    let full = publish(
        &db,
        &vocabulary,
        1,
        text,
        "join",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Margaret Okonkwo",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Object,
                "Brightline Logistics",
                0,
                Some("organization"),
            ),
        ],
    );
    let text = "Margaret thanked Brightline.";
    let short = publish(
        &db,
        &vocabulary,
        2,
        text,
        "thank",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Margaret",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Object,
                "Brightline",
                0,
                Some("organization"),
            ),
        ],
    );
    assert_eq!(short, full);
    // The first name is now a spelling of the person, so it binds directly.
    let text = "Margaret left early.";
    let again = publish(
        &db,
        &vocabulary,
        3,
        text,
        "leave",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Subject,
            "Margaret",
            0,
            Some("person"),
        )],
    );
    assert_eq!(again, full[..1]);
}

#[test]
fn a_first_name_two_full_names_hold_is_a_new_entity_with_both_as_candidates() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Margaret Liu met Margaret Okonkwo.";
    let full = publish(
        &db,
        &vocabulary,
        1,
        text,
        "meet",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Margaret Liu",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Object,
                "Margaret Okonkwo",
                0,
                Some("person"),
            ),
        ],
    );
    let text = "Margaret signed the invoices.";
    let short = publish(
        &db,
        &vocabulary,
        2,
        text,
        "sign",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Subject,
            "Margaret",
            0,
            Some("person"),
        )],
    );
    let [margaret] = short[..] else {
        panic!("{short:?}")
    };
    assert!(!full.contains(&margaret), "{full:?} {margaret:?}");
    let read = db.read_txn().unwrap();
    let mut proposed: Vec<EntityId> = merge_proposals_of(&read, margaret)
        .unwrap()
        .into_iter()
        .map(|proposal| proposal.candidate)
        .collect();
    proposed.sort_unstable_by_key(|id| id.to_bytes());
    let mut expected = full.clone();
    expected.sort_unstable_by_key(|id| id.to_bytes());
    assert_eq!(proposed, expected);
}

#[test]
fn a_place_named_by_part_of_a_longer_place_name_is_its_own_entity() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "The train reached Victoria Station.";
    let station = publish(
        &db,
        &vocabulary,
        1,
        text,
        "reach",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Destination,
            "Victoria Station",
            0,
            Some("place"),
        )],
    );
    let text = "The ferry reached Victoria.";
    let city = publish(
        &db,
        &vocabulary,
        2,
        text,
        "reach",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Destination,
            "Victoria",
            0,
            Some("place"),
        )],
    );
    assert_eq!(city.len(), 1);
    assert_ne!(city, station);
}

#[test]
fn a_code_binds_the_one_thing_whose_name_holds_it() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Sensor T-12 reads 37.5 C.";
    let sensor = publish(
        &db,
        &vocabulary,
        1,
        text,
        "read",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Subject,
            "Sensor T-12",
            0,
            Some("thing"),
        )],
    );
    let text = "T-12 was recalibrated.";
    let code = publish(
        &db,
        &vocabulary,
        2,
        text,
        "recalibrate",
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Object,
            "T-12",
            0,
            Some("thing"),
        )],
    );
    assert_eq!(code, sensor);
}
