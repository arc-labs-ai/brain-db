use super::*;
use crate::entity::duplicates::{merge_proposals_of, MergeProposal, ProposalRule};
use crate::entity::ops::{entity_get, entity_identity_get, entity_resolve_alias_all_types};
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

fn text_fact(id: u8, subject: DerivedNode, predicate: &str, object: &str) -> DerivedStatement {
    DerivedStatement::new(
        StatementId::from_bytes([id; 16]),
        StatementKind::Fact,
        subject,
        qn(predicate),
        DerivedObject::Text(object.into()),
        0.8,
        ExtractorId::from(3),
        false,
        None,
    )
    .unwrap()
}

fn retraction(subject: DerivedNode, predicate: &str, object: &str) -> DerivedRetraction {
    DerivedRetraction::new(subject, qn(predicate), DerivedObject::Text(object.into())).unwrap()
}

fn extraction_at(memory_id: MemoryId, at: u64, graph: DerivedGraph) -> SpaceDerivation {
    SpaceDerivation::new(
        identity(),
        NAMESPACE,
        DerivationOrigin::Extraction { memory_id },
        Some(SUBJECT),
        SessionId(4),
        at,
        DerivationSettlement::Graph(graph),
    )
    .unwrap()
}

fn resolved(entity: DerivedEntity, verdict: FuzzyVerdict) -> DerivedEntity {
    entity.with_resolution(verdict).unwrap()
}

fn eid(byte: u8) -> EntityId {
    EntityId::from_bytes([byte; 16])
}

fn claim(db: &crate::MetadataDb, id: u8) -> Statement {
    statement_get(&db.read_txn().unwrap(), StatementId::from_bytes([id; 16]))
        .unwrap()
        .unwrap()
}

#[test]
fn body_round_trips_retractions_and_resolutions() {
    let graph = DerivedGraph::new(
        vec![
            resolved(
                entity(0x41, "fixture:Person", "Priya"),
                FuzzyVerdict::Attach(eid(0x90)),
            ),
            resolved(
                entity(0x42, "fixture:Person", "Ravi"),
                FuzzyVerdict::Propose(vec![(eid(0x91), 6_000), (eid(0x92), SCORE_SCALE)]),
            ),
        ],
        vec![],
        vec![],
    )
    .unwrap()
    .with_retractions(vec![
        retraction(DerivedNode::Derived(0), "acme:works_at", "Google"),
        DerivedRetraction::new(
            DerivedNode::Existing(eid(0x93)),
            qn("acme:knows"),
            DerivedObject::Node(DerivedNode::Derived(1)),
        )
        .unwrap(),
    ])
    .unwrap();
    let derivation = extraction(memory(1), graph);
    let sealed = derivation.seal_body(&keys()).unwrap();
    let opened = SpaceDerivation::open(
        identity(),
        NAMESPACE,
        derivation.origin(),
        Some(SUBJECT),
        AT,
        DerivationSeal {
            bytes: &sealed,
            source_text: None,
        },
        &keys(),
    )
    .unwrap();
    assert_eq!(opened, derivation);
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
        Err(SpaceDerivationInvalid::ExtractionOnly {
            what: "retractions"
        })
    ));
    let attached = DerivedGraph::new(
        vec![resolved(person(), FuzzyVerdict::Attach(eid(0x90)))],
        vec![],
        vec![],
    )
    .unwrap();
    assert!(matches!(
        request_of(attached),
        Err(SpaceDerivationInvalid::ExtractionOnly {
            what: "entity resolutions"
        })
    ));
}

#[test]
fn retraction_tombstones_matching_current_claims_at_or_below_the_memory_tier() {
    let (_dir, db, first) = fixture();
    seed_tiered(&db, memory(2), TrustTier::Asserted);
    seed_memory(&db, memory(3), Some(SUBJECT));
    let alice = DerivedNode::Derived(0);
    let stated = commit(
        &db,
        &extraction(
            first,
            DerivedGraph::new(
                vec![entity(0x41, "fixture:Person", "Alice Johnson")],
                vec![
                    text_fact(0x51, alice, "acme:works_at", "Google"),
                    text_fact(0x52, alice, "acme:works_at", "Acme"),
                    text_fact(0x53, alice, "acme:likes", "Google"),
                ],
                vec![],
            )
            .unwrap(),
        ),
        10,
    )
    .unwrap();
    let alice_id = stated.entities()[0];
    commit(
        &db,
        &extraction(
            memory(2),
            DerivedGraph::new(
                vec![],
                vec![text_fact(
                    0x55,
                    DerivedNode::Existing(alice_id),
                    "acme:works_at",
                    "the Google search team",
                )],
                vec![],
            )
            .unwrap(),
        ),
        11,
    )
    .unwrap();

    let withdrawal = extraction_at(
        memory(3),
        LATER,
        DerivedGraph::new(
            vec![entity(0x44, "fixture:Person", "Alice Johnson")],
            vec![text_fact(0x54, alice, "acme:works_at", "Google")],
            vec![],
        )
        .unwrap()
        .with_retractions(vec![
            retraction(alice, "acme:works_at", "google"),
            retraction(alice, "acme:never_declared", "Google"),
        ])
        .unwrap(),
    );
    let applied = commit(&db, &withdrawal, 12).unwrap();
    assert_eq!(applied.entities(), &[alice_id]);
    assert_eq!(applied.retracted(), &[StatementId::from_bytes([0x51; 16])]);
    assert_eq!(applied.outcome().receipt().counts().retracted, 1);

    let withdrawn = claim(&db, 0x51);
    assert_eq!(
        withdrawn.tombstone_reason,
        Some(TombstoneReason::ExtractorRetraction)
    );
    assert_eq!(withdrawn.currency, Currency::Retracted);
    assert_eq!(withdrawn.tombstoned_at_unix_nanos, Some(LATER));
    // Another value, another predicate, a claim above the memory's tier and
    // the record's own claim all stay current.
    for kept in [0x52, 0x53, 0x55, 0x54] {
        let c = claim(&db, kept);
        assert_eq!(c.currency, Currency::Current, "claim {kept:#x}");
        assert!(c.tombstone_reason.is_none(), "claim {kept:#x}");
    }

    let receipt = *applied.outcome().receipt();
    let repeat = commit(&db, &withdrawal, 13).unwrap();
    assert_eq!(
        repeat.outcome(),
        &SpaceDerivationOutcome::ExactRepeat(receipt)
    );
    assert!(repeat.retracted().is_empty());
}

#[test]
fn an_unproven_fuzzy_attach_keeps_the_surface_distinct() {
    let (_dir, db, first) = fixture();
    seed_memory(&db, memory(2), Some(SUBJECT));
    let seeded = commit(
        &db,
        &extraction(
            first,
            DerivedGraph::new(
                vec![
                    entity(0x41, "fixture:Person", "Priya Nair"),
                    entity(0x42, "acme:Widget", "Sprocket"),
                ],
                vec![],
                vec![],
            )
            .unwrap(),
        ),
        10,
    )
    .unwrap();
    let (priya, sprocket) = (seeded.entities()[0], seeded.entities()[1]);

    let applied = commit(
        &db,
        &extraction_at(
            memory(2),
            LATER,
            DerivedGraph::new(
                vec![
                    resolved(
                        entity(0x43, "fixture:Person", "Priya"),
                        FuzzyVerdict::Attach(priya),
                    ),
                    resolved(
                        entity(0x44, "fixture:Person", "Ravi"),
                        FuzzyVerdict::Attach(eid(0x99)),
                    ),
                    resolved(
                        entity(0x45, "fixture:Organization", "Sprocket Labs"),
                        FuzzyVerdict::Attach(priya),
                    ),
                    resolved(
                        entity(0x46, "acme:Widget", "Sprock"),
                        FuzzyVerdict::Attach(sprocket),
                    ),
                ],
                vec![],
                vec![],
            )
            .unwrap(),
        ),
        11,
    )
    .unwrap();
    let distinct_ids = [eid(0x43), eid(0x44), eid(0x45), eid(0x46)];
    assert_eq!(applied.entities(), &distinct_ids);
    {
        let rtxn = db.read_txn().unwrap();
        let keys = keys();
        let spellings = ["Priya", "Ravi", "Sprocket Labs", "Sprock"];
        for (id, spelling) in distinct_ids.into_iter().zip(spellings) {
            let stored = entity_get(&rtxn, &keys, id).unwrap().unwrap();
            assert_eq!(stored.canonical_name.as_deref(), Some(spelling));
            assert!(
                entity_resolve_alias_all_types(&rtxn, &keys, scope(), spelling)
                    .unwrap()
                    .is_empty(),
                "unexpected alias index entry for {spelling}"
            );
        }
        for id in [priya, sprocket] {
            let original = entity_get(&rtxn, &keys, id).unwrap().unwrap();
            assert!(original.aliases.is_empty(), "{original:?}");
        }
    }
    for id in [priya, sprocket] {
        let (_, edges, mention_count, last_seen) = mention_aggregates(&db, id);
        assert_eq!((edges, mention_count, last_seen), (1, 1, AT));
    }

    let exact_memory = memory(3);
    let exact_at = LATER + 1;
    seed_memory(&db, exact_memory, Some(SUBJECT));
    let exact = commit(
        &db,
        &extraction_at(
            exact_memory,
            exact_at,
            DerivedGraph::new(
                vec![entity(0x47, "fixture:Person", "Priya Nair")],
                vec![],
                vec![],
            )
            .unwrap(),
        ),
        12,
    )
    .unwrap();
    assert_eq!(exact.entities(), &[priya]);
    let (_, edges, mention_count, last_seen) = mention_aggregates(&db, priya);
    assert_eq!((edges, mention_count, last_seen), (2, 2, exact_at));
}

#[test]
fn proposals_are_written_for_live_candidates_of_the_same_type() {
    let (_dir, db, first) = fixture();
    seed_memory(&db, memory(2), Some(SUBJECT));
    let seeded = commit(
        &db,
        &extraction(
            first,
            DerivedGraph::new(
                vec![
                    entity(0x41, "fixture:Person", "Alice Johnson"),
                    entity(0x42, "fixture:Person", "Alice Jones"),
                    entity(0x47, "fixture:Organization", "Alice Corp"),
                ],
                vec![],
                vec![],
            )
            .unwrap(),
        ),
        10,
    )
    .unwrap();
    let (johnson, jones, corp) = (
        seeded.entities()[0],
        seeded.entities()[1],
        seeded.entities()[2],
    );

    let applied = commit(
        &db,
        &extraction_at(
            memory(2),
            LATER,
            DerivedGraph::new(
                vec![resolved(
                    entity(0x43, "fixture:Person", "Alice"),
                    FuzzyVerdict::Propose(vec![
                        (johnson, 6_000),
                        (eid(0x99), 9_000),
                        (corp, 8_000),
                        (jones, 5_000),
                        (eid(0x43), 10_000),
                    ]),
                )],
                vec![],
                vec![],
            )
            .unwrap(),
        ),
        11,
    )
    .unwrap();
    let alice = applied.entities()[0];
    assert_eq!(alice, eid(0x43));
    assert_eq!(applied.outcome().receipt().counts().proposals, 2);
    let mut stored = merge_proposals_of(&db.read_txn().unwrap(), alice).unwrap();
    stored.sort_by_key(|p| p.score);
    let expected = [(jones, 5_000), (johnson, 6_000)].map(|(candidate, score)| MergeProposal {
        candidate,
        score,
        rule: ProposalRule::Extraction,
        at_unix_nanos: LATER,
    });
    assert_eq!(stored, expected);
}

#[test]
fn retraction_resolves_only_held_entities_and_creates_none() {
    let (_dir, db, first) = fixture();
    seed_memory(&db, memory(2), Some(SUBJECT));
    let stated = commit(
        &db,
        &extraction(
            first,
            DerivedGraph::new(
                vec![entity(0x41, "fixture:Person", "Alice Johnson")],
                vec![text_fact(
                    0x51,
                    DerivedNode::Derived(0),
                    "acme:works_at",
                    "Google",
                )],
                vec![],
            )
            .unwrap(),
        ),
        10,
    )
    .unwrap();
    let alice = stated.entities()[0];

    let withdrawal = extraction_at(
        memory(2),
        LATER,
        DerivedGraph::new(
            vec![
                entity(0x61, "fixture:Concept", "Bob Smith"),
                entity(0x62, "fixture:Person", "Carol Diaz"),
                entity(0x63, "fixture:Person", "Alice Johnson"),
            ],
            vec![],
            vec![],
        )
        .unwrap()
        .with_retractions(vec![
            retraction(DerivedNode::Derived(0), "acme:works_at", "Google"),
            DerivedRetraction::new(
                DerivedNode::Existing(alice),
                qn("acme:works_at"),
                DerivedObject::Node(DerivedNode::Derived(1)),
            )
            .unwrap(),
            retraction(DerivedNode::Derived(2), "acme:works_at", "google"),
        ])
        .unwrap(),
    );
    let applied = commit(&db, &withdrawal, 11).unwrap();

    // Only the held Alice resolves; the unknown subject and object are
    // neither created nor retracted against.
    assert_eq!(applied.entities(), &[alice]);
    assert_eq!(applied.retracted(), &[StatementId::from_bytes([0x51; 16])]);
    let counts = applied.outcome().receipt().counts();
    assert_eq!((counts.entities, counts.retracted), (1, 1));
    assert_eq!(len(&db, ENTITIES_TABLE), 1);
    let rtxn = db.read_txn().unwrap();
    for unknown in [eid(0x61), eid(0x62)] {
        assert!(entity_identity_get(&rtxn, unknown).unwrap().is_none());
    }
}
