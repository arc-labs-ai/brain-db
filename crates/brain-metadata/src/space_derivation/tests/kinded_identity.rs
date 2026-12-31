//! One name is one entity whatever kinds the model gives it, with each kind's
//! evidence recorded; a spelling one entity holds as its own name while a
//! memory cites it for another raises a review proposal; a part of a
//! person's or an organization's name designates the one entity whose name
//! holds it, and several leave it a new entity with candidates.

use super::liveness::vocabulary;
use super::*;
use crate::entity::merge_proposals_of;
use crate::entity::ops::entity_get;
use brain_core::conflict_key::{ConflictKeys, ResolutionTrace};
use brain_core::derivation_timing::{identity_path_results, IdentityPath};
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
    role_quoting(vocabulary, text, slot, name, nth, name, kind)
}

/// A role quoting the `nth` occurrence of `quote` in `text` whose referent the
/// composer names `name`, of `kind`.
fn role_quoting(
    vocabulary: &ActiveVocabulary,
    text: &str,
    slot: StructuralSlot,
    quote: &str,
    nth: usize,
    name: &str,
    kind: Option<&str>,
) -> CandidateRole {
    let start = text.match_indices(quote).nth(nth).unwrap().0;
    let span = Span::new(start as u32, (start + quote.len()) as u32).unwrap();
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
    publish_traced(db, vocabulary, slot, text, verb, roles).0
}

/// As [`publish`], with the conflict keys of the memory's prepared result.
fn publish_keyed(
    db: &crate::MetadataDb,
    vocabulary: &Arc<ActiveVocabulary>,
    slot: u64,
    text: &str,
    verb: &str,
    roles: Vec<CandidateRole>,
) -> ConflictKeys {
    publish_traced(db, vocabulary, slot, text, verb, roles).2
}

/// As [`publish`], with what the memory's preparation's resolutions read
/// that an earlier memory may change, and its result's conflict keys.
fn publish_traced(
    db: &crate::MetadataDb,
    vocabulary: &Arc<ActiveVocabulary>,
    slot: u64,
    text: &str,
    verb: &str,
    roles: Vec<CandidateRole>,
) -> (Vec<EntityId>, ResolutionTrace, ConflictKeys) {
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
    let trace = prepared.resolution_trace().clone();
    let conflict_keys = crate::result_keys(&prepared, &keys()).unwrap();
    let bound: Vec<EntityId> = prepared
        .rows()
        .rows()
        .flat_map(|row| crate::space_assertion::fillers(row.assertion()))
        .filter_map(|(_, filler)| crate::space_assertion::entity(filler))
        .collect();
    let derivation = {
        let settlement = DerivationSettlement::Assertions(prepared);
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id: id },
            Some(SUBJECT),
            SessionId(4),
            brain_core::derivation_order::DerivationStamp::new(
                brain_core::derivation_order::OriginKey::new(
                    settlement.source_revision().unwrap_or(1),
                )
                .unwrap(),
                AT,
            )
            .unwrap(),
            settlement,
        )
    }
    .unwrap();
    commit_space_derivation(txn, &derivation, &keys(), Lsn(slot * 10)).unwrap();
    (bound, trace, conflict_keys)
}

fn kind_of(db: &crate::MetadataDb, id: EntityId) -> Option<String> {
    let read = db.read_txn().unwrap();
    entity_get(&read, &keys(), id)
        .unwrap()
        .unwrap()
        .kind
        .map(|kind| kind.as_str().to_owned())
}

/// The kinds the entity's evidence gave it, each with how many memories gave
/// it, by kind.
fn kind_evidence(db: &crate::MetadataDb, id: EntityId) -> Vec<(String, u32)> {
    let read = db.read_txn().unwrap();
    let row = crate::entity::ops::entity_identity_get(&read, id)
        .unwrap()
        .unwrap();
    let mut evidence: Vec<(String, u32)> = row
        .kind_evidence()
        .iter()
        .map(|evidence| (evidence.kind.clone(), evidence.memories))
        .collect();
    evidence.sort_unstable();
    evidence
}

#[test]
fn a_name_labelled_a_person_and_a_thing_is_one_entity_of_its_most_evidenced_kind() {
    // A pet-sitter's notes: the model labels the dog Rufo a person once and a
    // thing twice. One entity, whose kind follows most of its evidence, with
    // every kind's evidence kept.
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let publish_one = |slot: u64, text: &str, kind: Option<&str>| {
        let bound = publish(
            &db,
            &vocabulary,
            slot,
            text,
            "act",
            vec![role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Rufo",
                0,
                kind,
            )],
        );
        let [rufo] = bound[..] else {
            panic!("{text}: {bound:?}")
        };
        rufo
    };
    let rufo = publish_one(1, "Rufo chewed the charger.", Some("person"));
    assert_eq!(kind_of(&db, rufo).as_deref(), Some("person"));
    assert_eq!(publish_one(2, "Rufo was groomed.", Some("thing")), rufo);
    assert_eq!(
        kind_of(&db, rufo).as_deref(),
        Some("person"),
        "a tie keeps the kind held"
    );
    assert_eq!(publish_one(3, "Rufo slept all day.", Some("thing")), rufo);
    assert_eq!(kind_of(&db, rufo).as_deref(), Some("thing"));
    assert_eq!(
        kind_evidence(&db, rufo),
        [("person".to_owned(), 1), ("thing".to_owned(), 2)]
    );
    assert_eq!(publish_one(4, "Rufo barked.", None), rufo);

    // One fact labelling one name two kinds binds one entity too.
    let text = "Kestrel rebooted Kestrel overnight.";
    let bound = publish(
        &db,
        &vocabulary,
        5,
        text,
        "reboot",
        vec![
            role(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                "Kestrel",
                0,
                Some("person"),
            ),
            role(
                &vocabulary,
                text,
                StructuralSlot::Object,
                "Kestrel",
                1,
                Some("thing"),
            ),
        ],
    );
    let [subject, object] = bound[..] else {
        panic!("{bound:?}")
    };
    assert_eq!(subject, object);
}

/// The pending reference proposals of the fixture's space, as `(source,
/// candidate)`.
fn reference_proposals(db: &crate::MetadataDb) -> Vec<(EntityId, EntityId)> {
    use crate::tables::merge_review_queue::{proposal_status, proposal_tier};
    let read = db.read_txn().unwrap();
    crate::entity::review::list_proposals_by_status_in_scope(
        &read,
        scope(),
        proposal_status::PENDING,
        16,
    )
    .unwrap()
    .into_iter()
    .filter(|proposal| proposal.tier_that_proposed == proposal_tier::REFERENCE)
    .map(|proposal| {
        (
            EntityId::from(proposal.source_entity),
            EntityId::from(proposal.candidate_entity),
        )
    })
    .collect()
}

#[test]
fn a_name_one_entity_holds_and_another_is_cited_by_raises_one_review_proposal() {
    // A lease: one memory names the role noun itself ("the Tenant" →
    // Tenant), another cites the same words for the named party ("The
    // Tenant" → Priya Shah). Neither is merged or dropped: one proposal to
    // merge Tenant into Priya Shah waits for review, whichever memory comes
    // first, and restating either memory raises no second one.
    for named_first in [true, false] {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let tenant_text = "the Tenant paid the rent late.";
        let party_text = "The Tenant, Priya Shah, renewed the lease.";
        let mut tenant = None;
        let mut party = None;
        let order: [u8; 3] = if named_first { [0, 1, 0] } else { [1, 0, 1] };
        for (slot, which) in order.into_iter().enumerate() {
            let slot = slot as u64 + 1;
            if which == 0 {
                let bound = publish(
                    &db,
                    &vocabulary,
                    slot,
                    tenant_text,
                    "pay",
                    vec![role_quoting(
                        &vocabulary,
                        tenant_text,
                        StructuralSlot::Subject,
                        "the Tenant",
                        0,
                        "Tenant",
                        Some("person"),
                    )],
                );
                tenant = Some(bound[0]);
            } else {
                let bound = publish(
                    &db,
                    &vocabulary,
                    slot,
                    party_text,
                    "renew",
                    vec![role_quoting(
                        &vocabulary,
                        party_text,
                        StructuralSlot::Subject,
                        "The Tenant",
                        0,
                        "Priya Shah",
                        Some("person"),
                    )],
                );
                party = Some(bound[0]);
            }
        }
        let (tenant, party) = (tenant.unwrap(), party.unwrap());
        assert_ne!(tenant, party, "nothing is merged silently");
        assert_eq!(
            reference_proposals(&db),
            [(tenant, party)],
            "named first: {named_first}"
        );
    }
}

#[test]
fn words_cited_for_several_entities_and_naming_none_raise_no_proposal() {
    // A clinical note, a chat and a review: "she" is cited for two different
    // people, "Neria" for Neria Chen and Neria Lopez, and "Leah's bakery" for
    // Rise and Crumb while Leah is an entity of her own. No entity is named
    // by the words that denote another, so nothing is proposed.
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    for (slot, text, quote, name) in [
        (1, "she started metformin.", "she", "Ana Ruiz"),
        (2, "she stopped insulin.", "she", "Lena Ortiz"),
        (3, "Neria called back.", "Neria", "Neria Chen"),
        (4, "Neria signed the form.", "Neria", "Neria Lopez"),
        (5, "Leah baked bread.", "Leah", "Leah"),
        (
            6,
            "Leah's bakery opened.",
            "Leah's bakery",
            "Rise and Crumb",
        ),
    ] {
        let bound = publish(
            &db,
            &vocabulary,
            slot,
            text,
            "act",
            vec![role_quoting(
                &vocabulary,
                text,
                StructuralSlot::Subject,
                quote,
                0,
                name,
                Some("person"),
            )],
        );
        assert_eq!(bound.len(), 1, "{text}");
    }
    assert!(reference_proposals(&db).is_empty());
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
fn a_first_name_bound_by_part_of_a_full_name_counts_as_non_exact_and_the_full_name_does_not() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let subject = |text: &str, name: &str| {
        vec![role(
            &vocabulary,
            text,
            StructuralSlot::Subject,
            name,
            0,
            Some("person"),
        )]
    };
    let text = "Margaret Okonkwo joined the board.";
    let (full, created, _) = publish_traced(
        &db,
        &vocabulary,
        1,
        text,
        "join",
        subject(text, "Margaret Okonkwo"),
    );
    assert_eq!(created.paths().count(IdentityPath::PartialNameMiss), 1);
    assert!(
        created.order_sensitive(),
        "a missed part-of-name lookup waits for the memories before it"
    );
    let words = crate::space_derivation::conflict_keys::word_keys(
        &keys(),
        crate::TagGeneration::FIRST,
        crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE,
        "Margaret Okonkwo",
    )
    .unwrap();
    let traced = created.keys().clone().finish();
    assert!(
        words.iter().all(|word| traced.reads().contains(word)),
        "the miss read each word of the name"
    );
    assert_eq!(
        created.paths().non_exact(),
        0,
        "a new name binds no entity non-exactly"
    );

    let counted = identity_path_results(IdentityPath::PartialName);
    let text = "Margaret thanked the board.";
    let (short, partial, _) = publish_traced(
        &db,
        &vocabulary,
        2,
        text,
        "thank",
        subject(text, "Margaret"),
    );
    assert_eq!(short, full);
    assert_eq!(partial.paths().count(IdentityPath::PartialName), 1);
    assert_eq!(partial.paths().non_exact(), 1);
    assert!(identity_path_results(IdentityPath::PartialName) > counted);

    let text = "Margaret Okonkwo left early.";
    let (again, exact, _) = publish_traced(
        &db,
        &vocabulary,
        3,
        text,
        "leave",
        subject(text, "Margaret Okonkwo"),
    );
    assert_eq!(again, full);
    assert!(
        !exact.order_sensitive(),
        "the full name binds by its own name"
    );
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

/// The subject role of a fact naming `name`, of kind `person`.
fn person_subject(vocabulary: &ActiveVocabulary, text: &str, name: &str) -> Vec<CandidateRole> {
    vec![role(
        vocabulary,
        text,
        StructuralSlot::Subject,
        name,
        0,
        Some("person"),
    )]
}

#[test]
fn one_memory_prepared_in_two_stores_carries_the_same_conflict_keys() {
    let keyed = || {
        let (_dir, db, _) = fixture();
        let vocabulary = vocabulary(&db);
        let text = "Rufo chewed the charger.";
        publish_keyed(
            &db,
            &vocabulary,
            1,
            text,
            "chew",
            person_subject(&vocabulary, text, "Rufo"),
        )
    };
    let first = keyed();
    assert!(!first.is_space());
    assert!(!first.writes().is_empty(), "a filed fact writes its cell");
    assert_eq!(first, keyed());
}

#[test]
fn facts_filing_the_same_subject_and_predicate_conflict_and_unrelated_facts_do_not() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Rufo chewed the charger.";
    let first = publish_keyed(
        &db,
        &vocabulary,
        1,
        text,
        "chew",
        person_subject(&vocabulary, text, "Rufo"),
    );
    let text = "Rufo chewed a slipper.";
    let same_cell = publish_keyed(
        &db,
        &vocabulary,
        2,
        text,
        "chew",
        person_subject(&vocabulary, text, "Rufo"),
    );
    let text = "Kestrel rebooted overnight.";
    let unrelated = publish_keyed(
        &db,
        &vocabulary,
        3,
        text,
        "reboot",
        person_subject(&vocabulary, text, "Kestrel"),
    );
    assert!(
        first
            .writes()
            .iter()
            .any(|key| same_cell.writes().contains(key)),
        "both facts write Rufo's chew cell: {first:?} {same_cell:?}"
    );
    assert!(first.conflicts_with(&same_cell));
    assert!(!first.conflicts_with(&unrelated), "{first:?} {unrelated:?}");
    assert!(!same_cell.conflicts_with(&unrelated));
}

#[test]
fn a_name_merged_into_a_removed_entity_waits_for_the_memories_before_it() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Rufo chewed the charger.";
    let rufo = publish(
        &db,
        &vocabulary,
        1,
        text,
        "chew",
        person_subject(&vocabulary, text, "Rufo"),
    )[0];
    let text = "Rufus chewed the cable.";
    let rufus = publish(
        &db,
        &vocabulary,
        2,
        text,
        "chew",
        person_subject(&vocabulary, text, "Rufus"),
    )[0];
    let wtxn = db.statement_write_txn().unwrap();
    crate::entity::merge::merge_entity(
        &wtxn,
        rufus,
        rufo,
        0.9,
        "duplicate".into(),
        crate::entity::merge::MergeActor::Space(scope().space_id_bytes),
        crate::entity::merge::MergeAuthority::Reviewer,
        3600,
        AT,
    )
    .unwrap();
    crate::entity::ops::entity_tombstone(&wtxn, &keys(), rufus).unwrap();
    wtxn.commit().unwrap();

    let text = "Rufo barked.";
    let (bound, trace, _) = publish_traced(
        &db,
        &vocabulary,
        3,
        text,
        "bark",
        person_subject(&vocabulary, text, "Rufo"),
    );
    assert!(
        !bound.contains(&rufo) && !bound.contains(&rufus),
        "a name whose survivor was removed binds neither entity: {bound:?}"
    );
    assert_eq!(
        trace.paths().count(IdentityPath::Ambiguous),
        2,
        "the role's resolution and the lookup of its name each read the removed name"
    );
    assert!(
        trace.order_sensitive(),
        "what the name binds depends on the memories committed before it"
    );
    let tag = crate::entity::ops::name_tag_of(
        &keys(),
        crate::TagGeneration::FIRST,
        crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE,
        "Rufo",
    )
    .unwrap();
    let reads = trace.keys().clone().finish();
    assert!(
        crate::space_derivation::conflict_keys::spelling_keys(
            crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE,
            tag,
        )
        .iter()
        .all(|key| reads.reads().contains(key)),
        "the lookup read the name's entries"
    );
}

#[test]
fn a_name_bound_exactly_reads_its_entries_without_waiting() {
    let (_dir, db, _) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Metformin lowered the glucose.";
    publish(
        &db,
        &vocabulary,
        1,
        text,
        "lower",
        person_subject(&vocabulary, text, "Metformin"),
    );
    let text = "Metformin raised the lactate.";
    let (_, trace, keys_of) = publish_traced(
        &db,
        &vocabulary,
        2,
        text,
        "raise",
        person_subject(&vocabulary, text, "Metformin"),
    );
    assert!(!trace.order_sensitive(), "an exact name binds in any order");
    let tag = crate::entity::ops::name_tag_of(
        &keys(),
        crate::TagGeneration::FIRST,
        crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE,
        "Metformin",
    )
    .unwrap();
    let name = crate::space_derivation::conflict_keys::name_key(
        crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE,
        tag,
    );
    assert!(
        keys_of.reads().contains(&name),
        "a memory creating or aliasing the name conflicts with this one"
    );
}
