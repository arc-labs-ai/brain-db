use super::*;
use crate::entity::duplicates::{merge_proposals_of, MergeProposal, ProposalRule};
use crate::entity::ops::{entity_get, entity_resolve_alias_all_types};
use crate::statement::statement_get;
use brain_core::nodes::statement::TombstoneReason;
use brain_core::truth::Currency;

const LATER: u64 = AT + 1_000;

/// A queued memory of the space written at `tier`.
fn seed_tiered(db: &crate::MetadataDb, id: MemoryId, tier: TrustTier) {
    let txn = db.write_txn().unwrap();
    {
        let row = MemoryMetadata::new_active(
            id,
            NAMESPACE,
            identity().space(),
            SessionId(4),
            id.slot(),
            id.version(),
            Some(MemorySubject::new(SUBJECT).unwrap()),
            tier,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            AT,
        );
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), row)
            .unwrap();
    }
    memory_scope_index_put(
        &txn,
        scope().namespace_id,
        scope().space_id_bytes,
        id.to_be_bytes(),
    )
    .unwrap();
    crate::extraction_queue_enqueue(&txn, id, AT).unwrap();
    txn.commit().unwrap();
}

fn retraction(subject: DerivedNode, predicate: &str, object: &str) -> DerivedRetraction {
    DerivedRetraction::new(subject, qn(predicate), DerivedObject::Text(object.into())).unwrap()
}

fn resolved(entity: DerivedEntity, verdict: FuzzyVerdict) -> DerivedEntity {
    entity.with_resolution(verdict).unwrap()
}

fn eid(byte: u8) -> EntityId {
    EntityId::from_bytes([byte; 16])
}

fn claim(db: &crate::MetadataDb, id: StatementId) -> Statement {
    statement_get(&db.read_txn().unwrap(), id).unwrap().unwrap()
}

#[test]
fn body_round_trips_the_cited_assertion_and_resolved_alias() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let text = "Priya likes tea.";
    let mut input = liveness::FixtureExtraction::new(&vocabulary, text, &[("Priya", "individual")])
        .with_resolved_subject("Priya Nair");
    input.candidate(AssertionKind::State, "likes", &["Priya", "tea"]);
    let derivation = input.prepare(&db, first, AT);
    let sealed = derivation.seal_body(&keys()).unwrap();
    let opened = SpaceDerivation::open(
        identity(),
        NAMESPACE,
        derivation.origin(),
        Some(SUBJECT),
        AT,
        DerivationSeal {
            bytes: &sealed,
            source_text: Some(text),
        },
        &keys(),
    )
    .unwrap();
    assert_eq!(opened, derivation);
    let applied = commit(&db, &opened, 2).unwrap();
    let entity = entity_get(&db.read_txn().unwrap(), &keys(), applied.entities()[0])
        .unwrap()
        .unwrap();
    assert_eq!(entity.canonical_name.as_deref(), Some("Priya"));
    assert_eq!(entity.aliases, ["Priya Nair"]);
}

#[test]
fn retractions_and_resolutions_refuse_invalid_shapes() {
    let person = || entity(0x41, "fixture:Person", "Priya");
    let refused = |verdict| {
        matches!(
            person().with_resolution(verdict),
            Err(SpaceDerivationInvalid::Resolution)
        )
    };
    assert!(refused(FuzzyVerdict::Attach(EntityId::from_bytes([0; 16]))));
    assert!(refused(FuzzyVerdict::Propose(vec![])));
    assert!(refused(FuzzyVerdict::Propose(vec![
        (eid(1), 1),
        (eid(1), 2)
    ])));
    assert!(refused(FuzzyVerdict::Propose(vec![(
        eid(1),
        SCORE_SCALE + 1
    )])));
    assert!(refused(FuzzyVerdict::Propose(
        (1..=9).map(|b| (eid(b), 1)).collect()
    )));
    assert!(!refused(FuzzyVerdict::Propose(
        (1..=8).map(|b| (eid(b), 1)).collect()
    )));

    assert!(matches!(
        DerivedRetraction::new(
            DerivedNode::Memory,
            qn("acme:works_at"),
            DerivedObject::Text("x".into())
        ),
        Err(SpaceDerivationInvalid::MemoryRetraction)
    ));
    assert!(matches!(
        DerivedRetraction::new(
            DerivedNode::Existing(eid(1)),
            qn("acme:works_at"),
            DerivedObject::Node(DerivedNode::Memory)
        ),
        Err(SpaceDerivationInvalid::MemoryObject)
    ));
    let empty = || DerivedGraph::new(vec![person()], vec![], vec![]).unwrap();
    assert!(matches!(
        empty().with_retractions(vec![retraction(DerivedNode::Derived(1), "acme:a", "x")]),
        Err(SpaceDerivationInvalid::NodeOutOfRange { ordinal: 1 })
    ));
    let seventeen = (0..=MAX_DERIVED_RETRACTIONS)
        .map(|_| retraction(DerivedNode::Derived(0), "acme:a", "x"))
        .collect();
    assert!(matches!(
        empty().with_retractions(seventeen),
        Err(SpaceDerivationInvalid::TooMany {
            what: "retractions",
            ..
        })
    ));

    let request_of = |graph| {
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Request {
                request_id: RequestId(uuid::Uuid::from_bytes([0x71; 16])),
                request_digest: [1; 32],
            },
            Some(SUBJECT),
            SessionId(5),
            AT,
            DerivationSettlement::Graph(graph),
        )
    };
    assert!(matches!(
        request_of(
            empty()
                .with_retractions(vec![retraction(DerivedNode::Derived(0), "acme:a", "x")])
                .unwrap()
        ),
        Err(SpaceDerivationInvalid::SettlementOrigin)
    ));
    let attached = DerivedGraph::new(
        vec![resolved(person(), FuzzyVerdict::Attach(eid(0x90)))],
        vec![],
        vec![],
    )
    .unwrap();
    assert!(matches!(
        request_of(attached),
        Err(SpaceDerivationInvalid::SettlementOrigin)
    ));
}

fn replace_with_empty_generation(
    db: &crate::MetadataDb,
    input: liveness::FixtureExtraction<'_>,
    memory: MemoryId,
    lsn: u64,
) -> (SpaceDerivation, SpaceDerivationApplied) {
    let txn = db.statement_write_txn().unwrap();
    crate::extraction_queue_enqueue(&txn, memory, LATER).unwrap();
    let (replacement, _) = input.record(&txn, memory, 2, LATER);
    let applied = commit_space_derivation(txn, &replacement, &keys(), Lsn(lsn)).unwrap();
    (replacement, applied)
}

#[test]
fn replacement_withdraws_unsupported_claims_and_keeps_independent_support() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let text = "Alice likes tea. Alice likes coffee.";
    let mut input = preference(&vocabulary, text, "Alice", "tea");
    input.candidate(AssertionKind::State, "likes", &["Alice", "coffee"]);
    let (applied, _) = input.publish(&db, first, 10);
    let documents = applied.into_documents();
    let find = |object| {
        documents
            .iter()
            .find(|doc| doc.object_text == object)
            .unwrap()
            .id
    };
    let tea = find("tea");
    let coffee = find("coffee");

    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));
    let (other, _) =
        preference(&vocabulary, "Alice likes coffee.", "Alice", "coffee").publish(&db, second, 11);
    assert_eq!(other.into_documents()[0].id, coffee);

    let third = memory(3);
    seed_tiered(&db, third, TrustTier::Asserted);
    let (higher, _) =
        preference(&vocabulary, "Alice likes cocoa.", "Alice", "cocoa").publish(&db, third, 12);
    let cocoa = higher.into_documents()[0].id;

    let empty = liveness::FixtureExtraction::new(&vocabulary, text, &[]);
    let (record, applied) = replace_with_empty_generation(&db, empty, first, 13);
    assert_eq!(applied.retracted(), &[tea]);
    let withdrawn = claim(&db, tea);
    assert_eq!(
        withdrawn.tombstone_reason,
        Some(TombstoneReason::ExtractorRetraction)
    );
    assert_eq!(withdrawn.currency, Currency::Retracted);
    assert_eq!(withdrawn.tombstoned_at_unix_nanos, Some(LATER));
    for id in [coffee, cocoa] {
        let kept = claim(&db, id);
        assert_eq!(kept.currency, Currency::Current);
        assert!(kept.tombstone_reason.is_none());
    }
    let reader = db.read_txn().unwrap();
    assert!(read_space_search_documents(&reader, scope(), first)
        .unwrap()
        .is_empty());
    assert_eq!(
        read_space_search_documents(&reader, scope(), second)
            .unwrap()
            .len(),
        1
    );
    let receipt = *applied.outcome().receipt();
    let replay = commit(&db, &record, 14).unwrap();
    assert_eq!(
        replay.outcome(),
        &SpaceDerivationOutcome::ExactRepeat(receipt)
    );
    assert!(replay.retracted().is_empty());
}

#[test]
fn an_unproven_fuzzy_match_keeps_cited_entities_distinct() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let (seeded, _) = preference(&vocabulary, "Priya Nair likes tea.", "Priya Nair", "tea")
        .publish(&db, first, 10);
    let original = seeded.entities()[0];
    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));
    let record =
        preference(&vocabulary, "Priya likes tea.", "Priya", "tea").prepare(&db, second, LATER);
    let distinct = commit(&db, &record, 11).unwrap().entities()[0];
    assert_ne!(distinct, original);
    let txn = db.read_txn().unwrap();
    for (id, spelling) in [(original, "Priya Nair"), (distinct, "Priya")] {
        let entity = entity_get(&txn, &keys(), id).unwrap().unwrap();
        assert_eq!(entity.canonical_name.as_deref(), Some(spelling));
        assert!(entity.aliases.is_empty());
        assert!(
            entity_resolve_alias_all_types(&txn, &keys(), scope(), spelling)
                .unwrap()
                .is_empty()
        );
    }
    assert_eq!(mention_aggregates(&db, original).1, 1);

    let third = memory(3);
    seed_memory(&db, third, Some(SUBJECT));
    let record = preference(&vocabulary, "Priya Nair likes tea.", "Priya Nair", "tea").prepare(
        &db,
        third,
        LATER + 1,
    );
    let exact = commit(&db, &record, 12).unwrap();
    assert_eq!(exact.entities(), &[original]);
    let (_, edges, count, last_seen) = mention_aggregates(&db, original);
    assert_eq!((edges, count, last_seen), (2, 2, LATER + 1));
}

#[test]
fn resolved_alias_collision_writes_a_proposal_for_the_live_owner() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let (seeded, _) = preference(
        &vocabulary,
        "Alice Johnson likes tea.",
        "Alice Johnson",
        "tea",
    )
    .publish(&db, first, 10);
    let owner = seeded.entities()[0];
    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));
    let mut input = liveness::FixtureExtraction::new(
        &vocabulary,
        "Alice likes coffee.",
        &[("Alice", "individual")],
    )
    .with_resolved_subject("Alice Johnson");
    input.candidate(AssertionKind::State, "likes", &["Alice", "coffee"]);
    let record = input.prepare(&db, second, LATER);
    let applied = commit(&db, &record, 11).unwrap();
    let cited = applied.entities()[0];
    assert_ne!(cited, owner);
    let txn = db.read_txn().unwrap();
    let entity = entity_get(&txn, &keys(), cited).unwrap().unwrap();
    assert_eq!(entity.canonical_name.as_deref(), Some("Alice"));
    assert!(entity.aliases.is_empty());
    assert_eq!(
        merge_proposals_of(&txn, cited).unwrap(),
        [MergeProposal {
            candidate: owner,
            score: SCORE_SCALE,
            rule: ProposalRule::ResolvedAlias,
            at_unix_nanos: LATER,
        }]
    );
}

#[test]
fn a_replacement_that_withdraws_an_assertion_creates_no_entities_from_findings() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let text = "Alice likes tea. Bob and Carol heard this.";
    let (applied, _) = preference(&vocabulary, text, "Alice", "tea").publish(&db, first, 10);
    let fact = applied.into_documents()[0].id;
    let empty = liveness::FixtureExtraction::new(
        &vocabulary,
        text,
        &[
            ("Alice", "individual"),
            ("Bob", "individual"),
            ("Carol", "individual"),
        ],
    );
    let (_, applied) = replace_with_empty_generation(&db, empty, first, 11);
    assert!(applied.entities().is_empty());
    assert_eq!(applied.retracted(), &[fact]);
    assert_eq!(applied.outcome().receipt().counts().retracted, 1);
    assert_eq!(len(&db, ENTITIES_TABLE), 1);
}
