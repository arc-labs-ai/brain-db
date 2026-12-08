use super::*;
use brain_core::{Entity, EntityTypeId, SpaceId, StatementValue};
use brain_storage::NamespaceUuid;
use redb::ReadableTableMetadata;

use crate::entity::ops::entity_put_named;
use crate::schema::predicate::predicate_intern_or_get;
use crate::statement::resolve::tier_to_byte;
use crate::statement::{statement_create, statement_history};
use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::entity_mention::{fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT};
use crate::tables::scope::DeclScope;

const T0: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400_000_000_000;

struct Fixture {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    scope: RowScope,
    evidence: MemoryId,
    subject: EntityId,
    predicate: PredicateId,
    keys: InMemoryEntityKeys,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let scope = RowScope::new(namespace, space);
    let evidence = MemoryId::pack(namespace.raw(), 1, 1);
    let subject = EntityId::new();
    let keys = fixture_entity_keys();
    let wtxn = db.write_txn().unwrap();
    crate::test_support::write_memory(&wtxn, scope, evidence).unwrap();
    entity_put_named(
        &wtxn,
        &keys,
        scope,
        &Entity::new_active(subject, EntityTypeId(1), "ada".into(), "ada".into(), T0),
        Some(FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        evidence,
        T0,
    )
    .unwrap();
    let predicate = predicate_intern_or_get(
        &wtxn,
        DeclScope::space("facts", scope.space_id_bytes),
        "lives_in",
        1,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    Fixture {
        _dir: dir,
        db,
        identity,
        namespace,
        scope,
        evidence,
        subject,
        predicate,
        keys,
    }
}

fn writer() -> ClaimWriter {
    ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap()
}

fn text(value: &str) -> StatementObject {
    StatementObject::Value(StatementValue::Text(value.to_owned()))
}

impl Fixture {
    /// Stores one claim in the fixture's cell through the write path.
    fn claim(&self, object: &str, polarity: Polarity, tier: TrustTier) -> StatementId {
        let id = StatementId::new();
        let entry = EvidenceEntry::from_parts(
            self.evidence,
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            T0,
            ExtractorId::default(),
        );
        let mut s = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(self.subject),
            self.predicate,
            text(object),
            polarity,
            tier,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::inline_from_slice(&[entry]),
            ExtractorId::default(),
            T0,
            1,
        );
        s.valid_from_unix_nanos = Some(T0);
        let wtxn = self.db.write_txn().unwrap();
        statement_create(&wtxn, self.scope, SessionId::DEFAULT, &s, T0).unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn edit(&self, request_id: RequestId, digest: u8, at: u64, op: SpaceEditOp) -> SpaceEdit {
        SpaceEdit::new(
            SpaceEditOrigin {
                identity: self.identity,
                namespace: self.namespace,
                request_id,
                request_digest: [digest; 32],
                at_unix_nanos: at,
                writer: writer(),
                subject: Some(FIXTURE_SUBJECT),
            },
            op,
        )
        .unwrap()
    }

    fn replacement(&self, id: StatementId, object: &str, valid_from: u64) -> Replacement {
        Replacement::new(ReplacementFields {
            statement_id: id,
            kind: StatementKind::Fact,
            object: text(object),
            confidence: 0.8,
            evidence: vec![self.evidence],
            valid_from_unix_nanos: Some(valid_from),
            valid_to_unix_nanos: None,
            extractor_id: ExtractorId::default(),
            session_id: SessionId(4),
            schema_version: 0,
        })
        .unwrap()
    }

    fn commit(&self, edit: &SpaceEdit, lsn: u64) -> Result<SpaceEditOutcome, SpaceEditError> {
        commit_space_edit(self.db.write_txn().unwrap(), edit, &self.keys, Lsn(lsn))
    }

    /// Checks in a transaction that is dropped, never committed.
    fn check(&self, edit: &SpaceEdit) -> Result<SpaceEditAnswer, SpaceEditError> {
        let wtxn = self.db.write_txn().unwrap();
        check_space_edit(&wtxn, edit, &self.keys)
    }

    fn row(&self, id: StatementId) -> StatementMetadata {
        let rtxn = self.db.read_txn().unwrap();
        let table = rtxn.open_table(STATEMENTS_TABLE).unwrap();
        let row = table.get(&id.to_bytes()).unwrap().expect("row present");
        row.value()
    }

    fn statement_count(&self) -> u64 {
        let rtxn = self.db.read_txn().unwrap();
        rtxn.open_table(STATEMENTS_TABLE).unwrap().len().unwrap()
    }

    fn receipt(&self, request_id: RequestId) -> Option<SpaceEditReceipt> {
        let rtxn = self.db.read_txn().unwrap();
        read_space_edit_receipt(&rtxn, self.identity, self.namespace, request_id).unwrap()
    }

    fn next_lsn(&self) -> u64 {
        let rtxn = self.db.read_txn().unwrap();
        let table = rtxn
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap();
        let value = table.get(&()).unwrap().unwrap().value();
        value
    }
}

fn currency(row: &StatementMetadata) -> Currency {
    currency_from_byte(row.currency).unwrap()
}

#[test]
fn supersede_chains_and_repeat_is_exact() {
    let f = fixture();
    let c1 = f.claim("berlin", Polarity::Affirmed, TrustTier::Observed);
    let c2 = StatementId::new();
    let request = RequestId::new();
    let edit = f.edit(
        request,
        1,
        T0 + DAY,
        SpaceEditOp::Supersede {
            old: c1,
            new: f.replacement(c2, "lisbon", T0 + DAY),
        },
    );

    let checked = f.check(&edit).unwrap();
    assert_eq!(f.statement_count(), 1, "a check writes nothing");
    assert_eq!(currency(&f.row(c1)), Currency::Current);

    let SpaceEditOutcome::Applied(answer) = f.commit(&edit, 5).unwrap() else {
        panic!("the first commit applies");
    };
    assert_eq!(answer, checked);
    let new_row = f.row(c2);
    assert_eq!(
        answer,
        SpaceEditAnswer::Superseded {
            old: c1,
            new: c2,
            chain_root: c1,
            version: new_row.version,
        }
    );
    assert_eq!(new_row.version, f.row(c1).version + 1);
    assert_eq!(new_row.tier, tier_to_byte(TrustTier::Asserted));
    assert_eq!(new_row.session_id, 4);
    let old_row = f.row(c1);
    assert_eq!(currency(&old_row), Currency::Superseded);
    assert_eq!(old_row.superseded_by_bytes, Some(c2.to_bytes()));
    assert_eq!(old_row.valid_to_unix_nanos, Some(T0 + DAY));
    {
        let rtxn = f.db.read_txn().unwrap();
        let chain: Vec<_> = statement_history(&rtxn, f.scope, c2)
            .unwrap()
            .into_iter()
            .map(|s| s.id)
            .collect();
        assert_eq!(chain, vec![c1, c2]);
    }
    let receipt = f.receipt(request).unwrap();
    assert_eq!(receipt.lsn(), Lsn(5));
    assert_eq!(receipt.kind(), SpaceEditKind::Supersede);
    assert_eq!(receipt.answer(), answer);
    assert_eq!(f.next_lsn(), 6);

    let rows_before = (f.row(c1), f.row(c2));
    assert_eq!(
        f.commit(&edit, 9).unwrap(),
        SpaceEditOutcome::ExactRepeat(answer)
    );
    assert_eq!(f.check(&edit).unwrap(), answer);
    assert_eq!(f.statement_count(), 2);
    assert_eq!((f.row(c1), f.row(c2)), rows_before);
    assert_eq!(f.receipt(request).unwrap().lsn(), Lsn(5));
    assert_eq!(f.next_lsn(), 10);
}

#[test]
fn retract_then_repeat() {
    let f = fixture();
    let c1 = f.claim("berlin", Polarity::Affirmed, TrustTier::Observed);
    let request = RequestId::new();
    let edit = f.edit(request, 1, T0 + DAY, SpaceEditOp::Retract { id: c1 });
    let answer = f.commit(&edit, 2).unwrap();
    assert_eq!(
        answer,
        SpaceEditOutcome::Applied(SpaceEditAnswer::Retracted { id: c1 })
    );
    let row = f.row(c1);
    assert_eq!(currency(&row), Currency::Retracted);
    assert_eq!(row.tombstone_reason, TombstoneReason::Retract.as_u8());
    assert_eq!(row.state_since_unix_nanos, T0 + DAY);
    assert!(!row.is_current());

    assert_eq!(
        f.commit(&edit, 3).unwrap(),
        SpaceEditOutcome::ExactRepeat(*answer.answer())
    );
    let again = f.edit(
        RequestId::new(),
        2,
        T0 + 2 * DAY,
        SpaceEditOp::Retract { id: c1 },
    );
    assert_eq!(
        f.commit(&again, 4).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::AlreadyWithdrawn {
            id: c1,
            reason: TombstoneReason::Retract,
        })
    );
    assert_eq!(f.row(c1), row, "a second retract changes no row");

    let missing = StatementId::new();
    let unknown = RequestId::new();
    let refused = f.edit(unknown, 3, T0, SpaceEditOp::Retract { id: missing });
    assert!(matches!(
        f.commit(&refused, 5),
        Err(SpaceEditError::Statement(StatementOpError::NotFound(id))) if id == missing
    ));
    assert!(f.receipt(unknown).is_none(), "a refusal commits nothing");
    assert_eq!(f.next_lsn(), 5);
}

#[test]
fn void_restores_displaced_once() {
    let f = fixture();
    let c1 = f.claim("berlin", Polarity::Affirmed, TrustTier::Observed);
    let c2 = StatementId::new();
    let supersede = f.edit(
        RequestId::new(),
        1,
        T0 + DAY,
        SpaceEditOp::Supersede {
            old: c1,
            new: f.replacement(c2, "lisbon", T0 + DAY),
        },
    );
    f.commit(&supersede, 2).unwrap();

    let request = RequestId::new();
    let void = SpaceEditOp::Void {
        id: c2,
        caused_end_unix_nanos: Some(T0 + DAY),
        displaced: vec![c1],
    };
    let edit = f.edit(request, 2, T0 + 2 * DAY, void.clone());
    let answer = SpaceEditAnswer::Voided {
        id: c2,
        reverted_valid_to_count: 1,
    };
    assert_eq!(
        f.commit(&edit, 3).unwrap(),
        SpaceEditOutcome::Applied(answer)
    );
    let restored = f.row(c1);
    assert_eq!(currency(&restored), Currency::Current);
    assert_eq!(restored.valid_to_unix_nanos, None);
    assert_eq!(restored.superseded_by_bytes, None);
    assert_eq!(restored.state_since_unix_nanos, T0 + 2 * DAY);
    assert_eq!(currency(&f.row(c2)), Currency::Voided);

    assert_eq!(
        f.commit(&edit, 4).unwrap(),
        SpaceEditOutcome::ExactRepeat(answer)
    );
    let later = f.edit(RequestId::new(), 3, T0 + 3 * DAY, void);
    assert_eq!(
        f.commit(&later, 5).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::AlreadyVoided { id: c2 })
    );
    assert_eq!(f.row(c1), restored, "the reverts ran once");
}

#[test]
fn resolve_conflict_closes_contest() {
    let f = fixture();
    let affirmed = f.claim("acme", Polarity::Affirmed, TrustTier::Observed);
    let denied = f.claim("acme", Polarity::Denied, TrustTier::Observed);
    assert_eq!(currency(&f.row(affirmed)), Currency::Contested);
    assert_eq!(currency(&f.row(denied)), Currency::Contested);

    let supersede = f.edit(
        RequestId::new(),
        1,
        T0 + DAY,
        SpaceEditOp::Supersede {
            old: affirmed,
            new: f.replacement(StatementId::new(), "globex", T0 + DAY),
        },
    );
    assert!(matches!(
        f.commit(&supersede, 2),
        Err(SpaceEditError::Refused(SpaceEditRefusal::Contested(id))) if id == affirmed
    ));

    let resolve = SpaceEditOp::ResolveConflict {
        subject: f.subject,
        predicate: f.predicate,
        survivor: affirmed,
    };
    let edit = f.edit(RequestId::new(), 2, T0 + DAY, resolve.clone());
    assert_eq!(
        f.commit(&edit, 3).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::ConflictResolved {
            survivor: affirmed,
            superseded_count: 1,
        })
    );
    assert_eq!(currency(&f.row(affirmed)), Currency::Current);
    let loser = f.row(denied);
    assert_eq!(currency(&loser), Currency::Superseded);
    assert_eq!(loser.superseded_by_bytes, Some(affirmed.to_bytes()));
    {
        let rtxn = f.db.read_txn().unwrap();
        let table = rtxn
            .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
            .unwrap();
        let row = table
            .get(&contest_index_key(f.scope, f.subject, f.predicate))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.outcome, contradiction_outcome::RESOLVED);
    }

    let unknown = RequestId::new();
    let again = f.edit(unknown, 3, T0 + 2 * DAY, resolve);
    assert!(matches!(
        f.commit(&again, 4),
        Err(SpaceEditError::Refused(SpaceEditRefusal::NoOpenContest))
    ));
    assert!(f.receipt(unknown).is_none());
}

#[test]
fn retier_noop_at_tier() {
    let f = fixture();
    let c1 = f.claim("berlin", Polarity::Affirmed, TrustTier::Observed);
    let before = f.row(c1);
    let same = f.edit(
        RequestId::new(),
        1,
        T0 + DAY,
        SpaceEditOp::Retier {
            id: c1,
            new_tier: TrustTier::Observed,
        },
    );
    assert_eq!(
        f.commit(&same, 2).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::AlreadyAtTier {
            id: c1,
            tier: TrustTier::Observed,
        })
    );
    assert_eq!(f.row(c1), before);

    let up = f.edit(
        RequestId::new(),
        2,
        T0 + DAY,
        SpaceEditOp::Retier {
            id: c1,
            new_tier: TrustTier::Asserted,
        },
    );
    assert_eq!(
        f.commit(&up, 3).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::Retiered {
            id: c1,
            previous_tier: TrustTier::Observed,
            new_tier: TrustTier::Asserted,
        })
    );
    let after = f.row(c1);
    assert_eq!(after.tier, tier_to_byte(TrustTier::Asserted));
    assert_eq!(after.state_since_unix_nanos, before.state_since_unix_nanos);
}

#[test]
fn conflicting_repeat_is_corruption() {
    let f = fixture();
    let c1 = f.claim("berlin", Polarity::Affirmed, TrustTier::Observed);
    let request = RequestId::new();
    let original = f.edit(request, 1, T0 + DAY, SpaceEditOp::Retract { id: c1 });
    f.commit(&original, 2).unwrap();
    let row = f.row(c1);

    let other_digest = f.edit(request, 2, T0 + DAY, SpaceEditOp::Retract { id: c1 });
    let other_op = f.edit(
        request,
        1,
        T0 + DAY,
        SpaceEditOp::Retier {
            id: c1,
            new_tier: TrustTier::Asserted,
        },
    );
    for conflicting in [&other_digest, &other_op] {
        assert!(matches!(
            f.check(conflicting),
            Err(SpaceEditError::Corruption(
                SpaceEditCorruption::ConflictingRepeat
            ))
        ));
        assert!(matches!(
            f.commit(conflicting, 3),
            Err(SpaceEditError::Corruption(
                SpaceEditCorruption::ConflictingRepeat
            ))
        ));
    }
    assert_eq!(f.row(c1), row);
    assert_eq!(f.receipt(request).unwrap().lsn(), Lsn(2));
    assert_eq!(f.next_lsn(), 3);

    let stranger = SpaceIdentity::new(
        NamespaceUuid::allocate(),
        SpaceId::new(),
        uuid::Uuid::now_v7(),
    )
    .unwrap();
    let rtxn = f.db.read_txn().unwrap();
    assert!(matches!(
        read_space_edit_receipt(&rtxn, stranger, f.namespace, request),
        Err(SpaceEditError::Corruption(SpaceEditCorruption::WrongOwner))
    ));
}

#[test]
fn constructors_enforce_bounds() {
    let f = fixture();
    let id = StatementId::new();
    let origin = SpaceEditOrigin {
        identity: f.identity,
        namespace: f.namespace,
        request_id: RequestId::new(),
        request_digest: [1; 32],
        at_unix_nanos: T0,
        writer: writer(),
        subject: None,
    };
    let refused = |origin: SpaceEditOrigin, op| SpaceEdit::new(origin, op).unwrap_err();
    assert_eq!(
        refused(
            SpaceEditOrigin {
                request_digest: [0; 32],
                ..origin
            },
            SpaceEditOp::Retract { id }
        ),
        SpaceEditInvalid::ZeroDigest
    );
    assert_eq!(
        refused(
            SpaceEditOrigin {
                namespace: NamespaceId::SYSTEM,
                ..origin
            },
            SpaceEditOp::Retract { id }
        ),
        SpaceEditInvalid::SystemNamespace
    );
    assert_eq!(
        refused(
            origin,
            SpaceEditOp::Tombstone {
                id,
                reason: TombstoneReason::Retract
            }
        ),
        SpaceEditInvalid::TombstoneReason(TombstoneReason::Retract)
    );
    let void = |displaced: Vec<StatementId>| SpaceEditOp::Void {
        id,
        caused_end_unix_nanos: None,
        displaced,
    };
    let full: Vec<_> = (0..VOID_DISPLACED_MAX)
        .map(|_| StatementId::new())
        .collect();
    assert!(SpaceEdit::new(origin, void(full.clone())).is_ok());
    let mut over = full.clone();
    over.push(StatementId::new());
    let repeated = vec![full[0], full[0]];
    for displaced in [over, repeated, vec![id]] {
        assert_eq!(
            refused(origin, void(displaced)),
            SpaceEditInvalid::Displaced
        );
    }

    let fields = |evidence: Vec<MemoryId>| ReplacementFields {
        statement_id: StatementId::new(),
        kind: StatementKind::Fact,
        object: text("lisbon"),
        confidence: 0.5,
        evidence,
        valid_from_unix_nanos: Some(2),
        valid_to_unix_nanos: None,
        extractor_id: ExtractorId::default(),
        session_id: SessionId::DEFAULT,
        schema_version: 1,
    };
    let memories: Vec<_> = (1..=9)
        .map(|slot| MemoryId::pack(f.namespace.raw(), slot, 1))
        .collect();
    assert!(Replacement::new(fields(memories[..8].to_vec())).is_ok());
    for evidence in [vec![], memories.clone(), vec![memories[0], memories[0]]] {
        assert_eq!(
            Replacement::new(fields(evidence)).unwrap_err(),
            SpaceEditInvalid::EvidenceCount
        );
    }
    let one = || fields(vec![f.evidence]);
    assert_eq!(
        Replacement::new(ReplacementFields {
            kind: StatementKind::Event,
            ..one()
        })
        .unwrap_err(),
        SpaceEditInvalid::EventKind
    );
    assert_eq!(
        Replacement::new(ReplacementFields {
            confidence: f32::NAN,
            ..one()
        })
        .unwrap_err(),
        SpaceEditInvalid::Confidence
    );
    assert_eq!(
        Replacement::new(ReplacementFields {
            valid_to_unix_nanos: Some(2),
            ..one()
        })
        .unwrap_err(),
        SpaceEditInvalid::Validity
    );
    let replacement = Replacement::new(ReplacementFields {
        statement_id: id,
        ..one()
    })
    .unwrap();
    assert_eq!(
        refused(
            origin,
            SpaceEditOp::Supersede {
                old: id,
                new: replacement
            }
        ),
        SpaceEditInvalid::SupersedeSelf
    );
    let foreign = MemoryId::pack(f.namespace.raw() + 1, 1, 1);
    assert_eq!(
        refused(
            origin,
            SpaceEditOp::Supersede {
                old: id,
                new: Replacement::new(fields(vec![foreign])).unwrap()
            }
        ),
        SpaceEditInvalid::ForeignEvidence(foreign)
    );
}

#[test]
fn every_answer_round_trips_its_stored_form() {
    let (a, b) = (StatementId::new(), StatementId::new());
    let answers = [
        SpaceEditAnswer::Superseded {
            old: a,
            new: b,
            chain_root: a,
            version: 3,
        },
        SpaceEditAnswer::Tombstoned {
            id: a,
            reason: TombstoneReason::UserRequest,
        },
        SpaceEditAnswer::Retracted { id: a },
        SpaceEditAnswer::AlreadyWithdrawn {
            id: a,
            reason: TombstoneReason::Retract,
        },
        SpaceEditAnswer::Voided {
            id: a,
            reverted_valid_to_count: 2,
        },
        SpaceEditAnswer::AlreadyVoided { id: a },
        SpaceEditAnswer::ConflictResolved {
            survivor: a,
            superseded_count: 4,
        },
        SpaceEditAnswer::Retiered {
            id: a,
            previous_tier: TrustTier::Observed,
            new_tier: TrustTier::Curated,
        },
        SpaceEditAnswer::AlreadyAtTier {
            id: a,
            tier: TrustTier::Reported,
        },
    ];
    for answer in answers {
        let mut bytes = Vec::new();
        answer::encode(&answer, &mut bytes);
        assert_eq!(answer::decode(&bytes), Some(answer));
        bytes.push(0);
        assert_eq!(answer::decode(&bytes), None, "trailing bytes are refused");
        bytes.truncate(bytes.len() - 2);
        assert_eq!(answer::decode(&bytes), None, "a short answer is refused");
    }
}
