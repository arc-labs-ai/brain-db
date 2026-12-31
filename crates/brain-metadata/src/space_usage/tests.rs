use super::*;
use brain_core::SpaceId;
use brain_storage::NamespaceUuid;

use crate::tables::memory::flags;
use crate::tables::next_lsn::NEXT_LSN_TABLE;

const T0: u64 = 1_700_000_000_000_000_000;

struct Fixture {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    scope: RowScope,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let wtxn = db.write_txn().unwrap();
    materialize_space_usage_tables(&wtxn).unwrap();
    wtxn.commit().unwrap();
    Fixture {
        _dir: dir,
        db,
        identity,
        namespace,
        scope: RowScope::new(namespace, space),
    }
}

impl Fixture {
    fn memory(&self, slot: u64) -> MemoryId {
        MemoryId::pack(self.namespace.raw(), slot, 1)
    }

    /// Writes active memories at `slots` into the fixture's space.
    fn seed(&self, slots: &[u64]) -> Vec<MemoryId> {
        let wtxn = self.db.write_txn().unwrap();
        let ids = slots
            .iter()
            .map(|slot| crate::test_support::write_memory(&wtxn, self.scope, self.memory(*slot)))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        wtxn.commit().unwrap();
        ids
    }

    fn forget(&self, memory: MemoryId) {
        let wtxn = self.db.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories
                .get(&memory.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            row.set_flag(flags::ACTIVE, false);
            memories.insert(&memory.to_be_bytes(), row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn target(&self, at_unix_nanos: u64) -> UsageTarget {
        UsageTarget {
            identity: self.identity,
            namespace: self.namespace,
            at_unix_nanos,
        }
    }

    fn feedback(&self, id: u8, digest: u8, items: &[(MemoryId, UsageVerdict)]) -> SpaceUsageBatch {
        let items: Vec<UsageFeedback> = items
            .iter()
            .map(|(memory, verdict)| UsageFeedback {
                memory: *memory,
                verdict: *verdict,
            })
            .collect();
        SpaceUsageBatch::feedback(
            self.target(T0),
            RequestId::from([id; 16]),
            [digest; 32],
            &items,
        )
        .unwrap()
    }

    fn hits(&self, batch: u64, at: u64, hits: &[(MemoryId, u32)]) -> SpaceUsageBatch {
        let hits: Vec<RecallHit> = hits
            .iter()
            .map(|(memory, recalls)| RecallHit {
                memory: *memory,
                recalls: *recalls,
            })
            .collect();
        SpaceUsageBatch::recall_hits(self.target(at), batch, &hits).unwrap()
    }

    fn commit(
        &self,
        batch: &SpaceUsageBatch,
        lsn: u64,
    ) -> Result<SpaceUsageOutcome, SpaceUsageError> {
        commit_space_usage(self.db.write_txn().unwrap(), batch, Lsn(lsn))
    }

    fn check(&self, batch: &SpaceUsageBatch) -> Result<SpaceUsageAnswer, SpaceUsageError> {
        let wtxn = self.db.write_txn().unwrap();
        let answer = check_space_usage(&wtxn, batch);
        wtxn.abort().unwrap();
        answer
    }

    fn usage(&self, memory: MemoryId) -> Option<SpaceMemoryUsage> {
        usage_of(&self.db.read_txn().unwrap(), self.scope, memory).unwrap()
    }

    fn next_lsn(&self) -> u64 {
        let rtxn = self.db.read_txn().unwrap();
        let table = rtxn.open_table(NEXT_LSN_TABLE).unwrap();
        let next = table.get(&()).unwrap().map_or(0, |value| value.value());
        next
    }

    fn put_row(&self, memory: MemoryId, usage: SpaceMemoryUsage) {
        let wtxn = self.db.write_txn().unwrap();
        {
            let mut rows = wtxn.open_table(store::ROWS).unwrap();
            store::write(&mut rows, self.scope, memory, &usage).unwrap();
        }
        wtxn.commit().unwrap();
    }
}

#[test]
fn feedback_applies_once_and_an_exact_repeat_answers_from_its_receipt() {
    let fx = fixture();
    let [used, wrong] = fx.seed(&[1, 2])[..] else {
        unreachable!()
    };
    let missing = fx.memory(3);
    let batch = fx.feedback(
        9,
        9,
        &[
            (missing, UsageVerdict::NotUsed),
            (wrong, UsageVerdict::Wrong),
            (used, UsageVerdict::Used),
        ],
    );

    let checked = fx.check(&batch).unwrap();
    assert_eq!(checked.recorded(), 2);
    assert_eq!(checked.unknown(), &[missing]);
    assert_eq!(fx.usage(used), None, "a check writes nothing");

    let SpaceUsageOutcome::Applied(answer) = fx.commit(&batch, 10).unwrap() else {
        panic!("first commit applies");
    };
    assert_eq!(answer, checked);
    assert_eq!(answer.recorded_at_unix_nanos(), T0);
    assert_eq!(
        fx.usage(used).unwrap(),
        SpaceMemoryUsage {
            used: 1,
            last_used_at_unix_nanos: T0,
            applied_lsn: 10,
            ..SpaceMemoryUsage::default()
        }
    );
    assert_eq!(
        fx.usage(wrong).unwrap(),
        SpaceMemoryUsage {
            wrong: 1,
            applied_lsn: 10,
            ..SpaceMemoryUsage::default()
        }
    );
    assert_eq!(fx.usage(missing), None);

    let repeat = fx.commit(&batch, 11).unwrap();
    assert_eq!(repeat, SpaceUsageOutcome::ExactRepeat(answer.clone()));
    assert_eq!(fx.check(&batch).unwrap(), answer);
    assert_eq!(fx.usage(used).unwrap().used, 1, "a repeat counts nothing");
    assert_eq!(fx.usage(used).unwrap().applied_lsn, 10);
    assert_eq!(fx.next_lsn(), 12);

    let receipt = read_space_usage_receipt(
        &fx.db.read_txn().unwrap(),
        fx.identity,
        fx.namespace,
        batch.request_id(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(receipt.lsn(), Lsn(10));
    assert_eq!(receipt.answer(), &answer);
    assert_eq!(receipt.origin(), batch.origin());
}

#[test]
fn a_conflicting_repeat_is_corruption_and_commits_nothing() {
    let fx = fixture();
    let [a, b] = fx.seed(&[1, 2])[..] else {
        unreachable!()
    };
    fx.commit(&fx.feedback(4, 4, &[(a, UsageVerdict::Used)]), 10)
        .unwrap();

    let other_digest = fx.feedback(4, 5, &[(b, UsageVerdict::Used)]);
    for result in [
        fx.check(&other_digest),
        fx.commit(&other_digest, 11).map(|o| o.answer().clone()),
    ] {
        assert!(matches!(
            result,
            Err(SpaceUsageError::Corruption(
                SpaceUsageCorruption::ConflictingRepeat
            ))
        ));
    }
    assert_eq!(fx.usage(b), None);
    assert_eq!(fx.next_lsn(), 11);

    fx.commit(&fx.hits(3, T0, &[(a, 2)]), 12).unwrap();
    let other_hits = fx.hits(3, T0, &[(a, 3)]);
    assert!(matches!(
        fx.commit(&other_hits, 13),
        Err(SpaceUsageError::Corruption(
            SpaceUsageCorruption::ConflictingRepeat
        ))
    ));
    assert_eq!(fx.usage(a).unwrap().recalled, 2);

    let minted: [u8; 16] = implicit_usage_request_id(fx.identity, fx.namespace, 3).into();
    let items = [UsageFeedback {
        memory: a,
        verdict: UsageVerdict::Used,
    }];
    let same_id = SpaceUsageBatch::feedback(
        fx.target(T0),
        RequestId::from(minted),
        fx.hits(3, T0, &[(a, 2)]).digest(),
        &items,
    )
    .unwrap();
    assert!(matches!(
        fx.commit(&same_id, 14),
        Err(SpaceUsageError::Corruption(
            SpaceUsageCorruption::ConflictingRepeat
        ))
    ));
    assert_eq!(fx.usage(a).unwrap().used, 1);
}

#[test]
fn counters_saturate_and_last_use_never_moves_back() {
    let fx = fixture();
    let [memory] = fx.seed(&[1])[..] else {
        unreachable!()
    };
    fx.put_row(
        memory,
        SpaceMemoryUsage {
            used: u32::MAX,
            not_used: u32::MAX,
            wrong: u32::MAX - 1,
            recalled: u32::MAX - 10,
            last_used_at_unix_nanos: T0 + 5,
            last_recalled_at_unix_nanos: T0 + 5,
            applied_lsn: 5,
        },
    );
    fx.commit(&fx.feedback(1, 1, &[(memory, UsageVerdict::Used)]), 10)
        .unwrap();
    fx.commit(&fx.feedback(2, 2, &[(memory, UsageVerdict::Wrong)]), 11)
        .unwrap();
    fx.commit(&fx.feedback(3, 3, &[(memory, UsageVerdict::Wrong)]), 12)
        .unwrap();
    fx.commit(&fx.hits(1, T0, &[(memory, MAX_RECALLS_PER_MEMORY)]), 13)
        .unwrap();
    assert_eq!(
        fx.usage(memory).unwrap(),
        SpaceMemoryUsage {
            used: u32::MAX,
            not_used: u32::MAX,
            wrong: u32::MAX,
            recalled: u32::MAX,
            last_used_at_unix_nanos: T0 + 5,
            last_recalled_at_unix_nanos: T0 + 5,
            applied_lsn: 13,
        }
    );
}

#[test]
fn a_row_whose_applied_lsn_covers_the_record_is_unchanged() {
    let fx = fixture();
    let [memory] = fx.seed(&[1])[..] else {
        unreachable!()
    };
    let covered = SpaceMemoryUsage {
        recalled: 4,
        last_recalled_at_unix_nanos: T0,
        applied_lsn: 50,
        ..SpaceMemoryUsage::default()
    };
    fx.put_row(memory, covered);
    let outcome = fx.commit(&fx.hits(8, T0 + 1, &[(memory, 3)]), 40).unwrap();
    assert_eq!(outcome.answer().recorded(), 1);
    assert_eq!(fx.usage(memory).unwrap(), covered);
    fx.commit(&fx.hits(9, T0 + 1, &[(memory, 3)]), 51).unwrap();
    assert_eq!(fx.usage(memory).unwrap().recalled, 7);
    assert_eq!(
        fx.usage(memory).unwrap().last_recalled_at_unix_nanos,
        T0 + 1
    );
}

#[test]
fn implicit_batches_mint_stable_non_nil_ids() {
    let fx = fixture();
    let [a, b] = fx.seed(&[1, 2])[..] else {
        unreachable!()
    };
    let id = implicit_usage_request_id(fx.identity, fx.namespace, 42);
    assert_eq!(id, implicit_usage_request_id(fx.identity, fx.namespace, 42));
    assert!(!id.0.is_nil());
    assert_eq!(id.0.get_version_num(), 8);
    assert_ne!(id, implicit_usage_request_id(fx.identity, fx.namespace, 43));
    assert_ne!(
        id,
        implicit_usage_request_id(fx.identity, NamespaceId::from(8), 42)
    );
    let other_space = SpaceIdentity::new(
        NamespaceUuid::allocate(),
        SpaceId::new(),
        uuid::Uuid::now_v7(),
    )
    .unwrap();
    assert_ne!(id, implicit_usage_request_id(other_space, fx.namespace, 42));

    let first = fx.hits(42, T0, &[(a, 2), (b, 1)]);
    let restaged = fx.hits(42, T0 + 9, &[(b, 1), (a, 2)]);
    assert_eq!(first.request_id(), id);
    assert_eq!(restaged.request_id(), id);
    assert_eq!(first.digest(), restaged.digest());
    assert_eq!(first.entries(), restaged.entries());
    assert_eq!(first.origin(), UsageOrigin::Implicit { batch: 42 });

    let SpaceUsageOutcome::Applied(answer) = fx.commit(&first, 20).unwrap() else {
        panic!("first commit applies");
    };
    assert_eq!(
        fx.commit(&restaged, 21).unwrap(),
        SpaceUsageOutcome::ExactRepeat(answer)
    );
    assert_eq!(
        fx.usage(a).unwrap(),
        SpaceMemoryUsage {
            recalled: 2,
            last_recalled_at_unix_nanos: T0,
            applied_lsn: 20,
            ..SpaceMemoryUsage::default()
        }
    );
    assert_eq!(fx.usage(b).unwrap().recalled, 1);
}

#[test]
fn batches_and_pages_are_bounded() {
    let fx = fixture();
    let target = fx.target(T0);
    let used = |slot: u64| UsageFeedback {
        memory: fx.memory(slot),
        verdict: UsageVerdict::Used,
    };
    let feedback = |items: &[UsageFeedback]| {
        SpaceUsageBatch::feedback(target, RequestId::from([1; 16]), [1; 32], items)
    };
    let full: Vec<UsageFeedback> = (1..=MAX_FEEDBACK_ITEMS as u64).map(used).collect();
    assert_eq!(feedback(&full).unwrap().entries().len(), MAX_FEEDBACK_ITEMS);
    let over: Vec<UsageFeedback> = (1..=MAX_FEEDBACK_ITEMS as u64 + 1).map(used).collect();
    assert_eq!(
        feedback(&over),
        Err(SpaceUsageInvalid::TooMany {
            limit: MAX_FEEDBACK_ITEMS
        })
    );
    assert_eq!(feedback(&[]), Err(SpaceUsageInvalid::Empty));
    assert_eq!(
        feedback(&[used(1), used(1)]),
        Err(SpaceUsageInvalid::Duplicate(fx.memory(1)))
    );
    let null = UsageFeedback {
        memory: MemoryId::NULL,
        verdict: UsageVerdict::Used,
    };
    assert_eq!(feedback(&[null]), Err(SpaceUsageInvalid::NullMemory));
    let foreign = MemoryId::pack(8, 1, 1);
    let foreign_item = UsageFeedback {
        memory: foreign,
        verdict: UsageVerdict::Used,
    };
    assert_eq!(
        feedback(&[foreign_item]),
        Err(SpaceUsageInvalid::ForeignMemory(foreign))
    );
    assert_eq!(
        SpaceUsageBatch::feedback(target, RequestId::from([0; 16]), [1; 32], &[used(1)]),
        Err(SpaceUsageInvalid::NilRequestId)
    );
    assert_eq!(
        SpaceUsageBatch::feedback(target, RequestId::from([1; 16]), [0; 32], &[used(1)]),
        Err(SpaceUsageInvalid::ZeroDigest)
    );
    assert_eq!(
        SpaceUsageBatch::feedback(fx.target(0), RequestId::from([1; 16]), [1; 32], &[used(1)]),
        Err(SpaceUsageInvalid::ZeroTime)
    );
    let system = UsageTarget {
        namespace: NamespaceId::SYSTEM,
        ..target
    };
    assert_eq!(
        SpaceUsageBatch::feedback(system, RequestId::from([1; 16]), [1; 32], &[used(1)]),
        Err(SpaceUsageInvalid::SystemNamespace)
    );

    let hit = |slot: u64, recalls: u32| RecallHit {
        memory: fx.memory(slot),
        recalls,
    };
    let hits: Vec<RecallHit> = (1..=MAX_RECALL_HIT_MEMORIES as u64)
        .map(|slot| hit(slot, 1))
        .collect();
    assert!(SpaceUsageBatch::recall_hits(target, 1, &hits).is_ok());
    let hits: Vec<RecallHit> = (1..=MAX_RECALL_HIT_MEMORIES as u64 + 1)
        .map(|slot| hit(slot, 1))
        .collect();
    assert_eq!(
        SpaceUsageBatch::recall_hits(target, 1, &hits),
        Err(SpaceUsageInvalid::TooMany {
            limit: MAX_RECALL_HIT_MEMORIES
        })
    );
    for recalls in [0, MAX_RECALLS_PER_MEMORY + 1] {
        assert_eq!(
            SpaceUsageBatch::recall_hits(target, 1, &[hit(1, recalls)]),
            Err(SpaceUsageInvalid::Recalls {
                memory: fx.memory(1),
                recalls,
                limit: MAX_RECALLS_PER_MEMORY
            })
        );
    }

    let rtxn = fx.db.read_txn().unwrap();
    for limit in [0, MAX_USAGE_ROWS_PAGE + 1] {
        assert!(matches!(
            usage_rows(&rtxn, fx.scope, None, limit),
            Err(SpaceUsageError::Invalid(
                SpaceUsageInvalid::PageLimit { .. }
            ))
        ));
    }
    drop(rtxn);

    let row = SpaceMemoryUsage {
        used: 1,
        applied_lsn: 1,
        ..SpaceMemoryUsage::default()
    };
    let neighbour = RowScope::new(fx.namespace, SpaceId::new());
    {
        let wtxn = fx.db.write_txn().unwrap();
        let mut rows = wtxn.open_table(store::ROWS).unwrap();
        store::write(&mut rows, neighbour, fx.memory(1), &row).unwrap();
        drop(rows);
        wtxn.commit().unwrap();
    }
    for held in [10u64, 300] {
        for slot in 1..=held {
            fx.put_row(fx.memory(slot), row);
        }
        let rtxn = fx.db.read_txn().unwrap();
        let first = usage_rows(&rtxn, fx.scope, None, 4).unwrap();
        assert_eq!(
            first.iter().map(|(memory, _)| *memory).collect::<Vec<_>>(),
            (1..=4).map(|slot| fx.memory(slot)).collect::<Vec<_>>()
        );
        let mut seen = 0;
        let mut after = None;
        loop {
            let page = usage_rows(&rtxn, fx.scope, after, 4).unwrap();
            assert!(page.len() <= 4);
            seen += page.len();
            if page.len() < 4 {
                break;
            }
            after = page.last().map(|(memory, _)| *memory);
        }
        assert_eq!(seen as u64, held, "pages cover the space's rows only");
    }
}

#[test]
fn the_purge_helper_removes_a_forgotten_memorys_row() {
    let fx = fixture();
    let [forgotten, kept] = fx.seed(&[1, 2])[..] else {
        unreachable!()
    };
    fx.commit(
        &fx.feedback(
            1,
            1,
            &[(forgotten, UsageVerdict::Used), (kept, UsageVerdict::Used)],
        ),
        10,
    )
    .unwrap();
    fx.forget(forgotten);

    let wtxn = fx.db.write_txn().unwrap();
    assert!(remove_space_memory_usage(&wtxn, fx.scope, forgotten).unwrap());
    assert!(!remove_space_memory_usage(&wtxn, fx.scope, forgotten).unwrap());
    wtxn.commit().unwrap();
    assert_eq!(fx.usage(forgotten), None);
    assert_eq!(fx.usage(kept).unwrap().used, 1);
    let rtxn = fx.db.read_txn().unwrap();
    assert_eq!(
        usage_rows(&rtxn, fx.scope, None, 8).unwrap(),
        vec![(kept, fx.usage(kept).unwrap())]
    );
    drop(rtxn);

    let outcome = fx
        .commit(&fx.feedback(2, 2, &[(forgotten, UsageVerdict::Used)]), 11)
        .unwrap();
    assert_eq!(outcome.answer().recorded(), 0);
    assert_eq!(outcome.answer().unknown(), &[forgotten]);
    assert_eq!(
        fx.usage(forgotten),
        None,
        "a forgotten memory is never counted"
    );
}

/// A store no usage batch has reached reads no row, an empty page and no
/// receipt.
#[test]
fn a_fresh_store_reads_no_usage() {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let scope = RowScope::new(namespace, space);
    let rtxn = db.read_txn().unwrap();
    let memory = MemoryId::pack(namespace.raw(), 1, 1);
    assert_eq!(usage_of(&rtxn, scope, memory).unwrap(), None);
    assert!(usage_rows(&rtxn, scope, None, 8).unwrap().is_empty());
    assert!(
        read_space_usage_receipt(&rtxn, identity, namespace, RequestId::from([1; 16]))
            .unwrap()
            .is_none()
    );
}

/// A sibling space of the fixture's namespace, sharing its store.
struct Sibling {
    identity: SpaceIdentity,
    scope: RowScope,
}

impl Fixture {
    fn sibling(&self) -> Sibling {
        let space = SpaceId::new();
        Sibling {
            identity: SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7())
                .unwrap(),
            scope: RowScope::new(self.namespace, space),
        }
    }

    /// Writes an active memory at `slot` into `sibling`'s space and counts
    /// one use of it under request id `id`.
    fn sibling_use(&self, sibling: &Sibling, slot: u64, id: u8, lsn: u64) -> MemoryId {
        let wtxn = self.db.write_txn().unwrap();
        let memory =
            crate::test_support::write_memory(&wtxn, sibling.scope, self.memory(slot)).unwrap();
        wtxn.commit().unwrap();
        let target = UsageTarget {
            identity: sibling.identity,
            namespace: self.namespace,
            at_unix_nanos: T0,
        };
        let batch = SpaceUsageBatch::feedback(
            target,
            RequestId::from([id; 16]),
            [id.wrapping_add(100); 32],
            &[UsageFeedback {
                memory,
                verdict: UsageVerdict::Used,
            }],
        )
        .unwrap();
        let outcome = self.commit(&batch, lsn).unwrap();
        assert!(matches!(outcome, SpaceUsageOutcome::Applied(_)));
        memory
    }
}

/// Two spaces of one namespace may use the same request id: each batch is
/// counted in its own space and answered from its own receipt.
#[test]
fn a_request_id_is_scoped_to_its_space() {
    let fx = fixture();
    let [mine] = fx.seed(&[1])[..] else {
        unreachable!()
    };
    fx.commit(&fx.feedback(1, 1, &[(mine, UsageVerdict::Used)]), 10)
        .unwrap();
    let sibling = fx.sibling();
    let theirs = fx.sibling_use(&sibling, 2, 1, 11);

    let rtxn = fx.db.read_txn().unwrap();
    let request_id = RequestId::from([1; 16]);
    let own = read_space_usage_receipt(&rtxn, fx.identity, fx.namespace, request_id)
        .unwrap()
        .unwrap();
    assert_eq!(own.lsn(), Lsn(10));
    let other = read_space_usage_receipt(&rtxn, sibling.identity, fx.namespace, request_id)
        .unwrap()
        .unwrap();
    assert_eq!(other.lsn(), Lsn(11));
    assert_eq!(
        usage_of(&rtxn, sibling.scope, theirs)
            .unwrap()
            .unwrap()
            .used,
        1
    );
}

#[test]
fn salience_now_closed_form_and_used_resets_anchor() {
    const DAY: u64 = 86_400 * 1_000_000_000;
    let never_used = SpaceMemoryUsage::default();
    let episodic = |usage: &SpaceMemoryUsage, now: u64| {
        salience_now(0.8, MemoryKind::Episodic, T0, usage, now)
    };
    assert_eq!(episodic(&never_used, T0), 0.8);
    assert_eq!(episodic(&never_used, T0 - DAY), 0.8);
    assert!((episodic(&never_used, T0 + 30 * DAY) - 0.4).abs() < 1e-6);
    assert!((episodic(&never_used, T0 + 60 * DAY) - 0.2).abs() < 1e-6);
    let semantic = salience_now(0.8, MemoryKind::Semantic, T0, &never_used, T0 + 365 * DAY);
    assert!((semantic - 0.4).abs() < 1e-6);
    let consolidated = salience_now(
        0.8,
        MemoryKind::Consolidated,
        T0,
        &never_used,
        T0 + 90 * DAY,
    );
    assert!((consolidated - 0.4).abs() < 1e-6);

    assert_eq!(episodic(&never_used, T0 + 3650 * DAY), SALIENCE_FLOOR);
    let below_floor = salience_now(0.01, MemoryKind::Episodic, T0, &never_used, T0 + 3650 * DAY);
    assert_eq!(below_floor, 0.01);

    let used_last_month = SpaceMemoryUsage {
        used: 1,
        last_used_at_unix_nanos: T0 + 30 * DAY,
        ..SpaceMemoryUsage::default()
    };
    assert_eq!(episodic(&used_last_month, T0 + 30 * DAY), 0.8);
    assert!((episodic(&used_last_month, T0 + 60 * DAY) - 0.4).abs() < 1e-6);
    let recalled_only = SpaceMemoryUsage {
        recalled: 9,
        last_recalled_at_unix_nanos: T0 + 30 * DAY,
        ..SpaceMemoryUsage::default()
    };
    assert!((episodic(&recalled_only, T0 + 30 * DAY) - 0.4).abs() < 1e-6);
}

#[test]
fn usage_prior_rewards_use_and_quarters_a_wrong_report() {
    let usage = |used, not_used, wrong| SpaceMemoryUsage {
        used,
        not_used,
        wrong,
        ..SpaceMemoryUsage::default()
    };
    assert_eq!(usage_prior(&usage(0, 0, 0)), 1.0);
    assert!((usage_prior(&usage(2, 0, 0)) - 1.5).abs() < 1e-6);
    assert!((usage_prior(&usage(1, 1, 0)) - 1.0).abs() < 1e-6);
    assert!((usage_prior(&usage(0, 2, 0)) - 0.5).abs() < 1e-6);
    assert_eq!(usage_prior(&usage(u32::MAX, 0, 0)), 1.5);
    assert_eq!(usage_prior(&usage(0, u32::MAX, 0)), 0.5);
    assert!((usage_prior(&usage(2, 0, 1)) - 0.375).abs() < 1e-6);
}

#[test]
fn the_reader_answers_the_empty_row_for_an_uncounted_memory() {
    let fixture = fixture();
    let [counted, uncounted] = fixture.seed(&[1, 2])[..] else {
        unreachable!("two seeded memories")
    };
    let batch = fixture.feedback(9, 5, &[(counted, UsageVerdict::Used)]);
    fixture.commit(&batch, 3).unwrap();
    let rtxn = fixture.db.read_txn().unwrap();
    let reader = SpaceUsageReader::open(&rtxn, fixture.scope).unwrap();
    assert_eq!(reader.usage(counted).unwrap().used, 1);
    assert_eq!(reader.usage(counted).unwrap().last_used_at_unix_nanos, T0);
    assert_eq!(
        reader.usage(uncounted).unwrap(),
        SpaceMemoryUsage::default()
    );
}

#[test]
fn feedback_moves_the_published_head_time_and_recall_hits_leave_it() {
    let fx = fixture();
    let [memory] = fx.seed(&[1])[..] else {
        unreachable!()
    };
    let head =
        || crate::space_stats::published_head_time(&fx.db.read_txn().unwrap(), fx.scope).unwrap();
    assert_eq!(head(), 0, "nothing committed");

    fx.commit(&fx.hits(1, T0 + 5, &[(memory, 1)]), 3).unwrap();
    assert_eq!(head(), 0, "recall hits change no recall weight");

    let feedback = fx.feedback(9, 9, &[(memory, UsageVerdict::Used)]);
    fx.commit(&feedback, 4).unwrap();
    assert_eq!(head(), T0);
    fx.commit(&feedback, 4).unwrap();
    assert_eq!(head(), T0, "replaying the record leaves the head time");

    let earlier = SpaceUsageBatch::feedback(
        fx.target(T0 - 1),
        RequestId::from([10; 16]),
        [10; 32],
        &[UsageFeedback {
            memory,
            verdict: UsageVerdict::NotUsed,
        }],
    )
    .unwrap();
    fx.commit(&earlier, 5).unwrap();
    assert_eq!(
        head(),
        T0,
        "a later record stamped earlier never moves it back"
    );
}
