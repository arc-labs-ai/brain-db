use super::*;
use crate::tables::statement::OpenStatementRows;
use brain_core::{Entity, EntityTypeId, SpaceId, StatementValue};
use brain_storage::NamespaceUuid;
use redb::ReadableTableMetadata;

use crate::entity::duplicates::{
    merge_proposal_put, merge_proposals_of, MergeProposal, ProposalRule,
};
use crate::entity::merge::merge_audit_id;
use crate::entity::ops::{
    entity_identity_get, entity_lookup_by_alias, entity_lookup_by_name_tag, entity_put_named,
};
use crate::relation::ops::relation_create;
use crate::relation::types::relation_type_intern;
use crate::schema::predicate::predicate_intern_or_get;
use crate::statement::resolve::tier_to_byte;
use crate::statement::{statement_create, statement_history};
use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::entity_mention::{fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT};
use crate::tables::relation::RelationAttribution;
use crate::tables::scope::DeclScope;
use crate::test_support::FixtureGraphWrite;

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
    let db = crate::test_support::open_fixture_store(dir.path().join("metadata.redb"), 7);
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let scope = RowScope::new(namespace, space);
    let evidence = MemoryId::pack(namespace.raw(), 1, 1);
    let subject = EntityId::new();
    let keys = fixture_entity_keys();
    let wtxn = FixtureGraphWrite::begin(&db, scope, T0);
    crate::test_support::write_memory(&wtxn, scope, evidence).unwrap();
    crate::test_support::write_memory_text(&wtxn, evidence, "Ada lives in Berlin.");
    entity_put_named(
        &wtxn,
        &keys,
        scope,
        &Entity::new_active(subject, EntityTypeId(1), "ada".into(), "ada".into(), T0),
        Some(FIXTURE_SUBJECT),
        SessionId::NONE,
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
    wtxn.track_memory(evidence);
    wtxn.publish();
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
    ClaimWriter::new(2, 7, 9, None, Some(FIXTURE_SUBJECT.to_bytes())).unwrap()
}

fn text(value: &str) -> StatementObject {
    StatementObject::Value(StatementValue::Text(value.to_owned()))
}

impl Fixture {
    /// Stores one claim in the fixture's cell through the write path.
    fn claim(&self, object: &str, polarity: Polarity, tier: TrustTier) -> StatementId {
        self.claim_on(self.subject, object, polarity, tier)
    }

    /// Stores one claim about `subject` through the write path.
    fn claim_on(
        &self,
        subject: EntityId,
        object: &str,
        polarity: Polarity,
        tier: TrustTier,
    ) -> StatementId {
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
            SubjectRef::Entity(subject),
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
        let wtxn = self.db.statement_write_txn().unwrap();
        statement_create(&wtxn, self.scope, SessionId::NONE, &s, T0).unwrap();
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
        commit_space_edit(
            self.db.statement_write_txn().unwrap(),
            edit,
            &self.keys,
            Lsn(lsn),
        )
        .map(|commit| commit.into_parts().0)
    }

    /// Checks in a transaction that is dropped, never committed.
    fn check(&self, edit: &SpaceEdit) -> Result<SpaceEditAnswer, SpaceEditError> {
        let wtxn = self.db.statement_write_txn().unwrap();
        check_space_edit(&wtxn, edit, &self.keys)
    }

    fn row(&self, id: StatementId) -> StatementMetadata {
        let rtxn = self.db.read_txn().unwrap();
        let table = rtxn.open_statement_rows().unwrap();
        let row = table.get(&id.to_bytes()).unwrap().expect("row present");
        row.value()
    }

    fn statement_count(&self) -> u64 {
        let rtxn = self.db.read_txn().unwrap();
        crate::space_stats::statement_snapshot(&rtxn)
            .unwrap()
            .len()
            .unwrap()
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
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: edit.origin().at_unix_nanos
        }
    );
    assert_eq!(f.check(&edit).unwrap(), answer);
    assert_eq!(f.statement_count(), 2);
    assert_eq!((f.row(c1), f.row(c2)), rows_before);
    assert_eq!(f.receipt(request).unwrap().lsn(), Lsn(5));
    assert_eq!(f.next_lsn(), 10);

    let later = f.edit(request, 1, T0 + 3 * DAY, edit.op().clone());
    let repeat = f.commit(&later, 10).unwrap();
    assert_eq!(
        repeat,
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: T0 + DAY
        },
        "a repeat staged later answers the first commit's instant"
    );
    assert_eq!(repeat.at_unix_nanos(&later), T0 + DAY);
    assert_eq!(f.receipt(request).unwrap().at_unix_nanos(), T0 + DAY);
    assert_eq!(
        SpaceEditOutcome::Applied(answer).at_unix_nanos(&later),
        T0 + 3 * DAY
    );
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
        SpaceEditOutcome::ExactRepeat {
            answer: *answer.answer(),
            at_unix_nanos: T0 + DAY
        }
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
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: edit.origin().at_unix_nanos
        }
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

    let stale_generation = SpaceIdentity::new(
        f.identity.namespace(),
        f.identity.space(),
        uuid::Uuid::now_v7(),
    )
    .unwrap();
    let stranger = SpaceIdentity::new(
        NamespaceUuid::allocate(),
        SpaceId::new(),
        uuid::Uuid::now_v7(),
    )
    .unwrap();
    let rtxn = f.db.read_txn().unwrap();
    assert!(matches!(
        read_space_edit_receipt(&rtxn, stale_generation, f.namespace, request),
        Err(SpaceEditError::Corruption(SpaceEditCorruption::WrongOwner))
    ));
    assert!(
        read_space_edit_receipt(&rtxn, stranger, f.namespace, request)
            .unwrap()
            .is_none(),
        "another space holds no receipt under this request id"
    );
}

/// A space no edit has reached reads every request id as unanswered.
#[test]
fn an_unedited_space_reads_no_receipt() {
    let f = fixture();
    assert!(f.receipt(RequestId::new()).is_none());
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
        session_id: SessionId::NONE,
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
    let (e, g) = (EntityId::new(), EntityId::new());
    let (r, q) = (RelationId::new(), RelationId::new());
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
        SpaceEditAnswer::EntityUpdated {
            id: e,
            spellings: 3,
        },
        SpaceEditAnswer::EntityRenamed { id: e },
        SpaceEditAnswer::EntityMerged {
            survivor: e,
            merged: g,
            merge_id: brain_core::MergeId::new(),
            statements_rerouted: 5,
            relations_rerouted: 6,
            proposals_removed: 7,
        },
        SpaceEditAnswer::EntityUnmerged {
            restored: g,
            survivor: e,
        },
        SpaceEditAnswer::EntityTombstoned {
            id: e,
            proposals_removed: 2,
        },
        SpaceEditAnswer::EntityAlreadyTombstoned { id: e },
        SpaceEditAnswer::RelationSuperseded {
            old: r,
            new: q,
            chain_root: r,
            version: 2,
        },
        SpaceEditAnswer::RelationTombstoned { id: r },
        SpaceEditAnswer::RelationAlreadyTombstoned { id: r },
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

// ---------------------------------------------------------------------------
// Entity and relation edits.
// ---------------------------------------------------------------------------

const PERSON: EntityTypeId = EntityTypeId(1);

impl Fixture {
    /// Stores a live entity of the fixture's type named `name`.
    fn entity(&self, name: &str) -> EntityId {
        let id = EntityId::new();
        let wtxn = FixtureGraphWrite::begin(&self.db, self.scope, T0);
        entity_put_named(
            &wtxn,
            &self.keys,
            self.scope,
            &Entity::new_active(id, PERSON, name.into(), name.into(), T0),
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            self.evidence,
            T0,
        )
        .unwrap();
        wtxn.publish();
        id
    }

    fn entity_row(&self, id: EntityId) -> crate::tables::entity::EntityMetadata {
        let rtxn = self.db.read_txn().unwrap();
        entity_identity_get(&rtxn, id).unwrap().expect("entity row")
    }

    fn propose(&self, new_entity: EntityId, candidate: EntityId) {
        let wtxn = self.db.write_txn().unwrap();
        merge_proposal_put(
            &wtxn,
            new_entity,
            MergeProposal {
                candidate,
                score: 8_000,
                rule: ProposalRule::Extraction,
                at_unix_nanos: T0,
            },
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn proposals(&self, new_entity: EntityId) -> Vec<EntityId> {
        let rtxn = self.db.read_txn().unwrap();
        merge_proposals_of(&rtxn, new_entity)
            .unwrap()
            .into_iter()
            .map(|p| p.candidate)
            .collect()
    }

    fn merge_op(&self, survivor: EntityId, merged: EntityId) -> SpaceEditOp {
        SpaceEditOp::EntityMerge {
            survivor,
            merged,
            terms: EntityMergeTerms::new(0.9, "same person", MERGE_GRACE_MAX_SECONDS).unwrap(),
        }
    }

    /// Stores a relation `from -> to` of a fresh many-to-many type.
    fn relation(&self, from: EntityId, to: EntityId) -> RelationId {
        let id = RelationId::new();
        let wtxn = self.db.write_txn().unwrap();
        let relation_type = relation_type_intern(
            &wtxn,
            DeclScope::space("facts", self.scope.space_id_bytes),
            "knows",
            None,
            None,
            brain_core::Cardinality::ManyToMany,
            false,
            1,
            "",
            T0,
        )
        .unwrap();
        relation_create(
            &wtxn,
            self.scope,
            &RelationAttribution::Unattributed,
            SessionId::NONE,
            &brain_core::Relation::new_root(
                id,
                relation_type,
                from,
                to,
                0.9,
                vec![self.evidence],
                ExtractorId::default(),
                T0,
                false,
            ),
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn relation_row(&self, id: RelationId) -> crate::tables::relation::RelationMetadata {
        let rtxn = self.db.read_txn().unwrap();
        let table = rtxn
            .open_table(crate::tables::relation::RELATION_METADATA_TABLE)
            .unwrap();
        let row = table.get(&id.to_bytes()).unwrap().expect("relation row");
        row.value()
    }

    fn relation_replacement(&self, id: RelationId, valid_from: u64) -> RelationReplacement {
        RelationReplacement::new(RelationReplacementFields {
            relation_id: id,
            confidence: 0.7,
            evidence: vec![self.evidence],
            valid_from_unix_nanos: Some(valid_from),
            valid_to_unix_nanos: None,
            extractor_id: ExtractorId::default(),
            session_id: SessionId(4),
        })
        .unwrap()
    }
}

#[test]
fn entity_merge_then_repeat_is_exact() {
    let f = fixture();
    let duplicate = f.entity("augusta ada");
    let claim = f.claim_on(duplicate, "london", Polarity::Affirmed, TrustTier::Observed);
    let third = f.entity("byron");
    f.propose(duplicate, f.subject);
    f.propose(third, duplicate);
    f.propose(third, f.subject);

    let request = RequestId::new();
    let at = T0 + DAY;
    let edit = f.edit(request, 1, at, f.merge_op(f.subject, duplicate));
    let checked = f.check(&edit).unwrap();
    assert_eq!(
        f.entity_row(duplicate).merged_into(),
        None,
        "a check writes nothing"
    );

    let answer = SpaceEditAnswer::EntityMerged {
        survivor: f.subject,
        merged: duplicate,
        merge_id: merge_audit_id(f.subject, duplicate, f.scope, at),
        statements_rerouted: 1,
        relations_rerouted: 0,
        proposals_removed: 2,
    };
    assert_eq!(checked, answer);
    let base = f.next_lsn();
    assert_eq!(
        f.commit(&edit, base).unwrap(),
        SpaceEditOutcome::Applied(answer)
    );
    assert_eq!(f.entity_row(duplicate).merged_into(), Some(f.subject));
    let rerouted = statement_from_metadata(&f.row(claim)).unwrap();
    assert_eq!(rerouted.subject, SubjectRef::Entity(f.subject));
    assert!(f.proposals(duplicate).is_empty());
    assert_eq!(
        f.proposals(third),
        vec![f.subject],
        "only proposals naming the merged entity go"
    );
    let receipt = f.receipt(request).unwrap();
    assert_eq!(receipt.kind(), SpaceEditKind::EntityMerge);
    assert_eq!(receipt.answer(), answer);

    let rows_before = (
        f.entity_row(f.subject),
        f.entity_row(duplicate),
        f.row(claim),
    );
    assert_eq!(
        f.commit(&edit, base + 1).unwrap(),
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: edit.origin().at_unix_nanos
        }
    );
    assert_eq!(f.check(&edit).unwrap(), answer);
    assert_eq!(
        (
            f.entity_row(f.subject),
            f.entity_row(duplicate),
            f.row(claim)
        ),
        rows_before
    );
    assert_eq!(f.receipt(request).unwrap().lsn(), Lsn(base));
    assert_eq!(f.next_lsn(), base + 2);

    let again = f.edit(
        RequestId::new(),
        2,
        at + 1,
        f.merge_op(f.subject, duplicate),
    );
    assert!(matches!(
        f.commit(&again, base + 2),
        Err(SpaceEditError::EntityMerge(EntityMergeOpError::AlreadyMerged(id, into)))
            if id == duplicate && into == f.subject
    ));
}

#[test]
fn entity_unmerge_restores() {
    let f = fixture();
    let duplicate = f.entity("augusta ada");
    let claim = f.claim_on(duplicate, "london", Polarity::Affirmed, TrustTier::Observed);
    let before = (f.entity_row(duplicate), f.row(claim));
    let base = f.next_lsn();
    f.commit(
        &f.edit(
            RequestId::new(),
            1,
            T0 + DAY,
            f.merge_op(f.subject, duplicate),
        ),
        base,
    )
    .unwrap();

    let request = RequestId::new();
    let edit = f.edit(
        request,
        2,
        T0 + 2 * DAY,
        SpaceEditOp::EntityUnmerge { merged: duplicate },
    );
    let answer = SpaceEditAnswer::EntityUnmerged {
        restored: duplicate,
        survivor: f.subject,
    };
    assert_eq!(
        f.commit(&edit, base + 1).unwrap(),
        SpaceEditOutcome::Applied(answer)
    );
    let restored = f.entity_row(duplicate);
    assert_eq!(restored.merged_into(), None);
    assert_eq!(restored, before.0, "the merged row is as it was");
    let claim_row = f.row(claim);
    assert_eq!(
        statement_from_metadata(&claim_row).unwrap().subject,
        SubjectRef::Entity(duplicate)
    );
    {
        let rtxn = f.db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, &f.keys, f.scope, PERSON, "augusta ada").unwrap(),
            Some(duplicate)
        );
    }

    assert_eq!(
        f.commit(&edit, base + 2).unwrap(),
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: edit.origin().at_unix_nanos
        }
    );
    let again = f.edit(
        RequestId::new(),
        3,
        T0 + 3 * DAY,
        SpaceEditOp::EntityUnmerge { merged: duplicate },
    );
    assert!(matches!(
        f.commit(&again, base + 3),
        Err(SpaceEditError::EntityMerge(EntityMergeOpError::NotMerged(id))) if id == duplicate
    ));
}

#[test]
fn entity_tombstone_clears_proposals() {
    let f = fixture();
    let duplicate = f.entity("augusta ada");
    let third = f.entity("byron");
    f.propose(duplicate, f.subject);
    f.propose(third, duplicate);
    f.propose(third, f.subject);

    let request = RequestId::new();
    let edit = f.edit(
        request,
        1,
        T0 + DAY,
        SpaceEditOp::EntityTombstone { id: duplicate },
    );
    let answer = SpaceEditAnswer::EntityTombstoned {
        id: duplicate,
        proposals_removed: 2,
    };
    let base = f.next_lsn();
    assert_eq!(
        f.commit(&edit, base).unwrap(),
        SpaceEditOutcome::Applied(answer)
    );
    assert!(f.entity_row(duplicate).is_tombstoned());
    assert!(f.proposals(duplicate).is_empty());
    assert_eq!(f.proposals(third), vec![f.subject]);
    {
        let rtxn = f.db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, &f.keys, f.scope, PERSON, "augusta ada").unwrap(),
            None,
            "a tombstoned entity leaves resolution"
        );
    }

    assert_eq!(
        f.commit(&edit, base + 1).unwrap(),
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: edit.origin().at_unix_nanos
        }
    );
    let row = f.entity_row(duplicate);
    let again = f.edit(
        RequestId::new(),
        2,
        T0 + 2 * DAY,
        SpaceEditOp::EntityTombstone { id: duplicate },
    );
    assert_eq!(
        f.commit(&again, base + 2).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::EntityAlreadyTombstoned { id: duplicate })
    );
    assert_eq!(f.entity_row(duplicate), row);
}

#[test]
fn entity_rename_keeps_identity() {
    let f = fixture();
    let before = f.entity_row(f.subject);
    let request = RequestId::new();
    let edit = f.edit(
        request,
        1,
        T0 + DAY,
        SpaceEditOp::EntityRename {
            id: f.subject,
            session: SessionId(4),
            spelling: EntitySpelling::new("Countess Ada").unwrap(),
        },
    );
    let answer = SpaceEditAnswer::EntityRenamed { id: f.subject };
    assert_eq!(
        f.commit(&edit, 2).unwrap(),
        SpaceEditOutcome::Applied(answer)
    );
    let after = f.entity_row(f.subject);
    assert_eq!(after.entity_id(), before.entity_id());
    assert_ne!(after.name_tag, before.name_tag, "the identity moved");
    {
        let rtxn = f.db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, &f.keys, f.scope, PERSON, "countess ada").unwrap(),
            Some(f.subject)
        );
        assert_eq!(
            entity_lookup_by_alias(&rtxn, &f.keys, f.scope, PERSON, "ada").unwrap(),
            vec![f.subject],
            "the old spelling resolves as an alias"
        );
    }
    assert_eq!(
        f.commit(&edit, 3).unwrap(),
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: edit.origin().at_unix_nanos
        }
    );
    assert_eq!(f.entity_row(f.subject), after);
}

#[test]
fn entity_update_adds_aliases() {
    let f = fixture();
    let spellings = EntitySpellings::new(
        vec![
            EntitySpelling::new("Augusta").unwrap(),
            EntitySpelling::new("Ada King").unwrap(),
        ],
        Some(b"{}".to_vec()),
    )
    .unwrap();
    let edit = f.edit(
        RequestId::new(),
        1,
        T0 + DAY,
        SpaceEditOp::EntityUpdate {
            id: f.subject,
            session: SessionId(4),
            spellings,
        },
    );
    assert_eq!(
        f.commit(&edit, 2).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::EntityUpdated {
            id: f.subject,
            spellings: 2,
        })
    );
    let rtxn = f.db.read_txn().unwrap();
    for alias in ["augusta", "ada king"] {
        assert_eq!(
            entity_lookup_by_alias(&rtxn, &f.keys, f.scope, PERSON, alias).unwrap(),
            vec![f.subject]
        );
    }
}

#[test]
fn relation_supersede_chains() {
    let f = fixture();
    let other = f.entity("byron");
    let r1 = f.relation(f.subject, other);
    let (r2, r3) = (RelationId::new(), RelationId::new());
    let first_request = RequestId::new();
    let first = f.edit(
        first_request,
        1,
        T0 + DAY,
        SpaceEditOp::RelationSupersede {
            old: r1,
            new: f.relation_replacement(r2, T0 + DAY),
        },
    );
    let first_answer = SpaceEditAnswer::RelationSuperseded {
        old: r1,
        new: r2,
        chain_root: r1,
        version: 2,
    };
    assert_eq!(f.check(&first).unwrap(), first_answer);
    let base = f.next_lsn();
    assert_eq!(
        f.commit(&first, base).unwrap(),
        SpaceEditOutcome::Applied(first_answer)
    );
    let second = f.edit(
        RequestId::new(),
        2,
        T0 + 2 * DAY,
        SpaceEditOp::RelationSupersede {
            old: r2,
            new: f.relation_replacement(r3, T0 + 2 * DAY),
        },
    );
    assert_eq!(
        f.commit(&second, base + 1).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::RelationSuperseded {
            old: r2,
            new: r3,
            chain_root: r1,
            version: 3,
        })
    );

    let old = f.relation_row(r1);
    assert_eq!(old.superseded_by_bytes, Some(r2.to_bytes()));
    assert_eq!(old.valid_to_unix_nanos, Some(T0 + DAY));
    let newest = f.relation_row(r3);
    assert_eq!(newest.entity_endpoints(), Some((f.subject, other)));
    assert_eq!(newest.session_id, 4);
    assert_eq!(newest.asserted_by_bytes, Some(FIXTURE_SUBJECT.to_bytes()));
    {
        let rtxn = f.db.read_txn().unwrap();
        let chain: Vec<_> = crate::relation::ops::relation_history(&rtxn, r3)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(chain, vec![r1, r2, r3]);
    }

    let rows_before = (f.relation_row(r1), f.relation_row(r2));
    assert_eq!(
        f.commit(&first, base + 2).unwrap(),
        SpaceEditOutcome::ExactRepeat {
            answer: first_answer,
            at_unix_nanos: first.origin().at_unix_nanos
        }
    );
    assert_eq!((f.relation_row(r1), f.relation_row(r2)), rows_before);
    let stale = f.edit(
        RequestId::new(),
        3,
        T0 + 3 * DAY,
        SpaceEditOp::RelationSupersede {
            old: r1,
            new: f.relation_replacement(RelationId::new(), T0 + 3 * DAY),
        },
    );
    assert!(matches!(
        f.commit(&stale, base + 3),
        Err(SpaceEditError::Relation(RelationOpError::AlreadySuperseded(id, by)))
            if id == r1 && by == r2
    ));
}

#[test]
fn relation_tombstone_then_repeat() {
    let f = fixture();
    let other = f.entity("byron");
    let r1 = f.relation(f.subject, other);
    let request = RequestId::new();
    let edit = f.edit(
        request,
        1,
        T0 + DAY,
        SpaceEditOp::RelationTombstone { id: r1 },
    );
    let answer = SpaceEditAnswer::RelationTombstoned { id: r1 };
    let base = f.next_lsn();
    assert_eq!(
        f.commit(&edit, base).unwrap(),
        SpaceEditOutcome::Applied(answer)
    );
    let row = f.relation_row(r1);
    assert!(row.is_tombstoned());
    assert_eq!(row.tombstoned_at_unix_nanos, Some(T0 + DAY));

    assert_eq!(
        f.commit(&edit, base + 1).unwrap(),
        SpaceEditOutcome::ExactRepeat {
            answer,
            at_unix_nanos: edit.origin().at_unix_nanos
        }
    );
    let again = f.edit(
        RequestId::new(),
        2,
        T0 + 2 * DAY,
        SpaceEditOp::RelationTombstone { id: r1 },
    );
    assert_eq!(
        f.commit(&again, base + 2).unwrap(),
        SpaceEditOutcome::Applied(SpaceEditAnswer::RelationAlreadyTombstoned { id: r1 })
    );
    assert_eq!(f.relation_row(r1), row, "a second tombstone changes no row");

    let missing = RelationId::new();
    let unknown = RequestId::new();
    let refused = f.edit(
        unknown,
        3,
        T0,
        SpaceEditOp::RelationTombstone { id: missing },
    );
    assert!(matches!(
        f.commit(&refused, base + 3),
        Err(SpaceEditError::Relation(RelationOpError::NotFound(id))) if id == missing
    ));
    assert!(f.receipt(unknown).is_none(), "a refusal commits nothing");
}

#[test]
fn entity_conflicting_repeat_is_corruption() {
    let f = fixture();
    let duplicate = f.entity("augusta ada");
    let request = RequestId::new();
    let original = f.edit(request, 1, T0 + DAY, f.merge_op(f.subject, duplicate));
    let base = f.next_lsn();
    f.commit(&original, base).unwrap();
    let rows = (f.entity_row(f.subject), f.entity_row(duplicate));

    let other_digest = f.edit(request, 2, T0 + DAY, f.merge_op(f.subject, duplicate));
    let other_op = f.edit(
        request,
        1,
        T0 + DAY,
        SpaceEditOp::EntityTombstone { id: duplicate },
    );
    for conflicting in [&other_digest, &other_op] {
        assert!(matches!(
            f.check(conflicting),
            Err(SpaceEditError::Corruption(
                SpaceEditCorruption::ConflictingRepeat
            ))
        ));
        assert!(matches!(
            f.commit(conflicting, base + 1),
            Err(SpaceEditError::Corruption(
                SpaceEditCorruption::ConflictingRepeat
            ))
        ));
    }
    assert_eq!((f.entity_row(f.subject), f.entity_row(duplicate)), rows);
    assert_eq!(f.receipt(request).unwrap().lsn(), Lsn(base));
    assert_eq!(f.next_lsn(), base + 1);
}

#[test]
fn entity_and_relation_constructors_enforce_bounds() {
    let f = fixture();
    let origin = SpaceEditOrigin {
        identity: f.identity,
        namespace: f.namespace,
        request_id: RequestId::new(),
        request_digest: [1; 32],
        at_unix_nanos: T0,
        writer: writer(),
        subject: Some(FIXTURE_SUBJECT),
    };
    let refused = |op| SpaceEdit::new(origin, op).unwrap_err();

    assert_eq!(
        EntitySpelling::new("x".repeat(ENTITY_SPELLING_MAX_BYTES + 1)).unwrap_err(),
        SpaceEditInvalid::Spelling
    );
    assert_eq!(
        EntitySpelling::new("  ").unwrap_err(),
        SpaceEditInvalid::Spelling
    );
    assert!(EntitySpelling::new("x".repeat(ENTITY_SPELLING_MAX_BYTES)).is_ok());
    let spelling = |n: usize| EntitySpelling::new(format!("name {n}")).unwrap();
    let full: Vec<_> = (0..ENTITY_SPELLINGS_MAX).map(spelling).collect();
    assert!(EntitySpellings::new(full.clone(), None).is_ok());
    let mut over = full.clone();
    over.push(spelling(ENTITY_SPELLINGS_MAX));
    let same_normalized = vec![
        EntitySpelling::new("Ada").unwrap(),
        EntitySpelling::new(" ada ").unwrap(),
    ];
    for spellings in [vec![], over, same_normalized] {
        assert_eq!(
            EntitySpellings::new(spellings, None).unwrap_err(),
            SpaceEditInvalid::SpellingCount
        );
    }
    assert_eq!(
        EntitySpellings::new(
            vec![spelling(0)],
            Some(vec![0; ENTITY_ATTRIBUTES_MAX_BYTES + 1])
        )
        .unwrap_err(),
        SpaceEditInvalid::Attributes
    );

    assert_eq!(
        EntityMergeTerms::new(0.5, "", 0).unwrap_err(),
        SpaceEditInvalid::MergeConfidence
    );
    assert_eq!(
        EntityMergeTerms::new(f32::NAN, "", 0).unwrap_err(),
        SpaceEditInvalid::MergeConfidence
    );
    assert_eq!(
        EntityMergeTerms::new(0.9, "r".repeat(MERGE_REASON_MAX_BYTES + 1), 0).unwrap_err(),
        SpaceEditInvalid::MergeReason
    );
    assert_eq!(
        EntityMergeTerms::new(0.9, "", MERGE_GRACE_MAX_SECONDS + 1).unwrap_err(),
        SpaceEditInvalid::MergeGrace
    );
    let a = EntityId::new();
    assert_eq!(refused(f.merge_op(a, a)), SpaceEditInvalid::MergeSelf);
    assert_eq!(
        refused(SpaceEditOp::EntityTombstone {
            id: EntityId::from_bytes([0; 16])
        }),
        SpaceEditInvalid::NilEntity
    );

    let fields = |evidence: Vec<MemoryId>| RelationReplacementFields {
        relation_id: RelationId::new(),
        confidence: 0.5,
        evidence,
        valid_from_unix_nanos: None,
        valid_to_unix_nanos: None,
        extractor_id: ExtractorId::default(),
        session_id: SessionId::NONE,
    };
    let memories: Vec<_> = (1..=9)
        .map(|slot| MemoryId::pack(f.namespace.raw(), slot, 1))
        .collect();
    assert!(RelationReplacement::new(fields(vec![])).is_ok());
    assert!(RelationReplacement::new(fields(memories[..8].to_vec())).is_ok());
    for evidence in [memories.clone(), vec![memories[0], memories[0]]] {
        assert_eq!(
            RelationReplacement::new(fields(evidence)).unwrap_err(),
            SpaceEditInvalid::RelationEvidence
        );
    }
    assert_eq!(
        RelationReplacement::new(RelationReplacementFields {
            confidence: 1.5,
            ..fields(vec![])
        })
        .unwrap_err(),
        SpaceEditInvalid::Confidence
    );
    for (from, to) in [(3, 2), (3, 3)] {
        assert_eq!(
            RelationReplacement::new(RelationReplacementFields {
                valid_from_unix_nanos: Some(from),
                valid_to_unix_nanos: Some(to),
                ..fields(vec![])
            })
            .unwrap_err(),
            SpaceEditInvalid::Validity,
            "a replacement window [{from}, {to}) is in force at no instant"
        );
    }
    let old = RelationId::new();
    let reuse = RelationReplacement::new(RelationReplacementFields {
        relation_id: old,
        ..fields(vec![])
    })
    .unwrap();
    assert_eq!(
        refused(SpaceEditOp::RelationSupersede { old, new: reuse }),
        SpaceEditInvalid::RelationSupersedeSelf
    );
    let foreign = MemoryId::pack(f.namespace.raw() + 1, 1, 1);
    assert_eq!(
        refused(SpaceEditOp::RelationSupersede {
            old,
            new: RelationReplacement::new(fields(vec![foreign])).unwrap()
        }),
        SpaceEditInvalid::ForeignEvidence(foreign)
    );
}

#[test]
fn memories_history_apply_encode_explicit_fact_edit() {
    use crate::space_history::HistorySnapshot;
    use std::num::NonZeroUsize;

    let f = fixture();
    let write = f.db.write_txn().unwrap();
    for slot in 2..=6 {
        crate::test_support::write_memory(
            &write,
            f.scope,
            MemoryId::pack(f.namespace.raw(), slot, 1),
        )
        .unwrap();
    }
    write.commit().unwrap();

    let old = f.claim("Oslo", Polarity::Affirmed, TrustTier::Observed);
    let new = StatementId::new();
    let request = RequestId::from([7; 16]);
    let op = SpaceEditOp::Supersede {
        old,
        new: f.replacement(new, "Bergen", T0 + 1),
    };
    let edit = f.edit(request, 1, T0 + 100, op);
    assert!(matches!(
        f.commit(&edit, 40).unwrap(),
        SpaceEditOutcome::Applied(_)
    ));
    assert!(matches!(
        f.commit(&edit, 40).unwrap(),
        SpaceEditOutcome::ExactRepeat { .. }
    ));
    let refused = f.edit(request, 2, T0 + 200, SpaceEditOp::Retract { id: new });
    assert!(matches!(
        f.commit(&refused, 41),
        Err(SpaceEditError::Corruption(
            SpaceEditCorruption::ConflictingRepeat
        ))
    ));
    let tentative = f.edit(
        RequestId::new(),
        5,
        T0 + 250,
        SpaceEditOp::Retract { id: new },
    );
    assert!(matches!(
        f.check(&tentative).unwrap(),
        SpaceEditAnswer::Retracted { .. }
    ));
    assert!(f.row(new).is_current());

    let other = f.entity("byron");
    let relation = f.relation(f.subject, other);
    let before = f.relation_row(relation);
    let replacement = RelationId::new();
    let edit = f.edit(
        RequestId::new(),
        3,
        T0 + 300,
        SpaceEditOp::RelationSupersede {
            old: relation,
            new: f.relation_replacement(replacement, T0 + 50),
        },
    );
    f.commit(&edit, 42).unwrap();
    let edit = f.edit(
        RequestId::new(),
        4,
        T0 + 400,
        SpaceEditOp::RelationTombstone { id: replacement },
    );
    f.commit(&edit, 43).unwrap();
    assert!(matches!(
        f.commit(&edit, 43).unwrap(),
        SpaceEditOutcome::ExactRepeat { .. }
    ));

    let Fixture {
        _dir, db, evidence, ..
    } = f;
    drop(db);
    let db = crate::MetadataDb::open(_dir.path().join("metadata.redb")).unwrap();
    let txn = db.read_txn().unwrap();
    let history = HistorySnapshot::open(&txn, db.history_retention(), T0 + 400).unwrap();
    let page = history
        .page(evidence, None, NonZeroUsize::new(10).unwrap())
        .unwrap();
    let actual: Vec<_> = page
        .items
        .into_iter()
        .map(|item| (item.position.parts(), item.event.change))
        .collect();
    assert_eq!(actual.len(), 5);
    assert_eq!(
        &actual[..2],
        &[
            (
                (T0 + 100, 40, 0),
                HistoryChange::FactSuperseded(old.to_bytes())
            ),
            ((T0 + 100, 40, 1), HistoryChange::FactAdded(new.to_bytes())),
        ]
    );
    assert!(
        matches!(actual[2], ((_, 42, 0), HistoryChange::RelationSuperseded(image))
        if image.id == relation.to_bytes()
            && image.valid_to == before.valid_to_unix_nanos
            && image.superseded_by == before.superseded_by_bytes)
    );
    assert_eq!(
        actual[3],
        (
            (T0 + 300, 42, 1),
            HistoryChange::RelationAdded(replacement.to_bytes())
        )
    );
    assert!(
        matches!(actual[4], ((_, 43, 0), HistoryChange::RelationSuperseded(image))
        if image.id == replacement.to_bytes() && image.valid_from == Some(T0 + 50))
    );
}
