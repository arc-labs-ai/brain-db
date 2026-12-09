//! SESSION_DELETE on an exact space: the session's active memories are
//! forgotten in session FORGET records of at most 1000 memories each, every
//! other session and space is untouched, a soft delete stays restorable, and
//! a hard delete is refused while the space is under legal hold.

use brain_metadata::legal_hold::{legal_hold_release, legal_hold_set, HoldScope};
use brain_metadata::RowScope;
use brain_protocol::{
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire, RequestBody,
    SessionDeleteRequest, SessionDeleteResponse,
};
use brain_storage::wal::payload::{
    ForgetMode, SpaceTransactionOperationPayload, SpaceTransactionPayload,
};

use super::*;

const DELETED: SessionId = SessionId(7);
const KEPT: SessionId = SessionId(8);
/// Memories committed per seeding transaction.
const SEED_BATCH: usize = 500;

fn run<F: Future<Output = ()> + 'static>(make: impl FnOnce() -> F + Send + 'static) {
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(Duration::from_secs(120), async move {
                make().await;
                Ok(())
            })
            .await
            .expect("session delete fixture timed out");
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A first-party caller of `identity` holding every permission.
fn full_caller(identity: SpaceIdentity) -> RequestCaller {
    RequestCaller::from_scope(
        identity.space(),
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    )
}

/// The memories of `identity` the test encodes, with the WAL drain that
/// commits each record at the next LSN.
struct Seeder<'f> {
    fixture: &'f Fixture,
    owner: Arc<SpaceOperations>,
    drain: flume::Receiver<WalAppendMessage>,
    lsn: u64,
}

impl Seeder<'_> {
    /// ENCODE memory `slot` into `identity` under `session` and commit it.
    async fn encode(&mut self, identity: SpaceIdentity, slot: u64, session: SessionId) {
        let caller = full_caller(identity);
        let request = RequestId::from((u128::from(slot) | (1 << 100)).to_be_bytes());
        let write = Write::single(
            WriteId::from_request(request, identity.space()),
            identity.space(),
            Phase::UpsertMemory {
                id: self.fixture.memory(slot),
                text: format!("{TEXT} {slot}"),
                vector: Box::new(VECTOR),
                kind: MemoryKind::Episodic,
                salience: Salience::default(),
                session_id: session,
                subject: MemorySubject::for_scope(
                    self.fixture.namespace,
                    identity.space(),
                    caller.mention_subject(),
                )
                .unwrap(),
                tier: caller.trust_tier(),
                created_at_unix_nanos: 100,
                occurred_at_unix_nanos: None,
                arena_slot: slot,
                embedding_model_fp: [1; 16],
                content_hash: None,
                deduplicate: false,
            },
        )
        .with_namespace(self.fixture.namespace)
        .with_request_hash([11; 32]);
        let intent =
            SpaceEncodeIntent::new(identity, self.fixture.stores.catalog(), request, write)
                .unwrap();
        let write = glommio::spawn_local(self.owner.clone().persist_encode(caller, intent));
        let message = self.drain.recv_async().await.unwrap();
        self.deliver(message);
        write.await.unwrap();
    }

    /// ENCODE memories `slots` into `identity` under `session`, committing
    /// each [`SEED_BATCH`] of them as one scoped transaction.
    async fn encode_many(
        &mut self,
        identity: SpaceIdentity,
        slots: std::ops::RangeInclusive<u64>,
        session: SessionId,
    ) {
        use brain_ops::handlers::txn::{BufferedEncode, TxnAuthority};

        let slots: Vec<u64> = slots.collect();
        for (batch, chunk) in slots.chunks(SEED_BATCH).enumerate() {
            let transaction_id = (u128::from(chunk[0]) | (2 << 100)).to_be_bytes();
            let caller = full_caller(identity).with_session_id(transaction_id);
            let store = Arc::new(brain_ops::TxnStore::new());
            self.owner
                .clone()
                .begin_transaction(
                    caller.clone(),
                    brain_protocol::TxnBeginRequest {
                        txn_id: transaction_id,
                        timeout_seconds: 300,
                        act_as: None,
                    },
                    &store,
                )
                .await
                .unwrap();
            let subject = MemorySubject::for_scope(
                self.fixture.namespace,
                identity.space(),
                caller.mention_subject(),
            )
            .unwrap();
            let authority = TxnAuthority::new(
                identity,
                self.fixture.namespace,
                identity.space(),
                caller.space_string.clone(),
                subject.map(MemorySubject::subject),
                caller.trust_tier(),
                caller.connection_id,
            )
            .unwrap();
            for &slot in chunk {
                let memory_id = self.fixture.memory(slot);
                let created_at_unix_nanos = 100 + slot;
                let encode = BufferedEncode {
                    memory_id,
                    metadata: MemoryMetadata::new_active(
                        memory_id,
                        self.fixture.namespace,
                        identity.space(),
                        session,
                        memory_id.slot(),
                        memory_id.version(),
                        subject,
                        caller.trust_tier(),
                        MemoryKind::Episodic,
                        [1; 16],
                        0.5,
                        u32::try_from(TEXT.len()).unwrap(),
                        created_at_unix_nanos,
                    ),
                    text: TEXT.into(),
                    vector: VECTOR,
                    edges: Vec::new(),
                    kind: MemoryKind::Episodic,
                    session_id: session,
                    salience_initial: 0.5,
                    fingerprint: [1; 16],
                    request_id: (u128::from(slot) | (3 << 100)).to_be_bytes(),
                    request_hash: [12; 32],
                    created_at_unix_nanos,
                    occurred_at_unix_nanos: None,
                    space_id: identity.space(),
                    subject,
                    tier: caller.trust_tier(),
                };
                store
                    .admit_scoped_encode(transaction_id, &authority, encode)
                    .unwrap();
            }
            let committing = glommio::spawn_local(self.owner.clone().commit_transaction(
                caller,
                transaction_id,
                store,
            ));
            let message = self.drain.recv_async().await.unwrap();
            self.deliver(message);
            let committed = committing.await.unwrap();
            assert_eq!(
                committed.operations_applied as usize,
                chunk.len(),
                "seed batch {batch}"
            );
        }
    }

    fn deliver(&mut self, message: WalAppendMessage) {
        self.lsn += 1;
        deliver(message, &self.owner, Lsn(self.lsn));
    }

    /// Run `request` as `identity`'s caller, committing each session FORGET
    /// record it appends. Answers the delete and the memories each record
    /// listed, in append order.
    async fn delete(
        &mut self,
        identity: SpaceIdentity,
        request: SessionDeleteRequest,
    ) -> (Result<SessionDeleteResponse, OpError>, Vec<Vec<MemoryId>>) {
        let hard = request.hard;
        let mut delete = glommio::spawn_local(
            self.owner
                .clone()
                .delete_session(full_caller(identity), request),
        );
        let mut records = Vec::new();
        loop {
            let next =
                futures_lite::future::or(async { Next::Answered((&mut delete).await) }, async {
                    Next::Appended(self.drain.recv_async().await.unwrap())
                })
                .await;
            match next {
                Next::Answered(answer) => return (answer, records),
                Next::Appended(message) => {
                    records.push(session_forget_members(&message, identity, hard));
                    self.deliver(message);
                }
            }
        }
    }

    /// The memories of `identity` active now, lowest id first.
    async fn active(&self, identity: SpaceIdentity) -> Vec<(u128, u64)> {
        let caller = full_caller(identity);
        let body = RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 100,
            cursor: Vec::new(),
            kinds: Vec::new(),
            include_tombstoned: false,
            time_axis: MemoryListTimeAxisWire::Created,
            from_unix_nanos: 0,
            to_unix_nanos: 0,
            salience_min: 0.0,
            salience_max: 1.0,
            text_contains: String::new(),
            act_as: None,
        });
        let read = brain_ops::NativeSpaceRead::prepare(&caller, body).unwrap();
        let ResponseBody::MemoryList(page) =
            self.owner.clone().read_space(caller, read).await.unwrap()
        else {
            panic!("MEMORY_LIST answers a memory page");
        };
        let mut items: Vec<_> = page
            .items
            .iter()
            .map(|item| (item.memory_id, item.session_id))
            .collect();
        items.sort_unstable();
        items
    }

    fn assert_no_record(&self) {
        assert!(matches!(
            self.drain.try_recv(),
            Err(flume::TryRecvError::Empty)
        ));
    }
}

enum Next {
    Answered(Result<SessionDeleteResponse, OpError>),
    Appended(WalAppendMessage),
}

/// The memories a session FORGET record of `identity` lists, checking it is
/// one session FORGET member of `DELETED` in the requested mode.
fn session_forget_members(
    message: &WalAppendMessage,
    identity: SpaceIdentity,
    hard: bool,
) -> Vec<MemoryId> {
    let [record] = message.records.as_slice() else {
        panic!("a session FORGET batch issues one WAL record");
    };
    assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
    let payload = SpaceTransactionPayload::decode(&record.payload).unwrap();
    assert_eq!(payload.identity(), identity);
    let [member] = payload.members() else {
        panic!("a session FORGET record has one member");
    };
    let SpaceTransactionOperationPayload::ForgetSession {
        session_id,
        mode,
        memories,
        ..
    } = member.payload()
    else {
        panic!("a session FORGET record carries a session FORGET member");
    };
    assert_eq!(*session_id, DELETED);
    let expected = if hard {
        ForgetMode::Hard
    } else {
        ForgetMode::Soft
    };
    assert_eq!(*mode, expected);
    memories.clone()
}

fn request(session: SessionId, hard: bool) -> SessionDeleteRequest {
    SessionDeleteRequest {
        session_id: session.raw(),
        hard,
        request_id: [0x5D; 16],
        act_as: None,
    }
}

fn hold(fixture: &Fixture, space: SpaceId, covers: HoldScope, place: bool) {
    let control = fixture.stores.get(fixture.namespace).unwrap();
    let txn = control.write_txn().unwrap();
    let scope = RowScope::new(fixture.namespace, space);
    let changed = if place {
        legal_hold_set(
            &txn,
            fixture.paths.uuid(),
            scope,
            covers,
            "test",
            "audit",
            1,
        )
        .unwrap()
    } else {
        legal_hold_release(&txn, scope, covers).unwrap()
    };
    assert!(changed);
    txn.commit().unwrap();
}

/// 2,500 memories of one session are forgotten in three records of 1000,
/// 1000 and 500, lowest id first; the space's other sessions and a sibling
/// space's memories of the same session stay active, and a repeat finds
/// nothing and appends nothing.
#[test]
fn session_delete_forgets_a_large_session_in_three_records_and_nothing_else() {
    let fixture = Fixture::new();
    run(move || async move {
        let (owner, drain) = fixture.owner();
        let mut seed = Seeder {
            fixture: &fixture,
            owner,
            drain,
            lsn: 0,
        };
        let (space, sibling) = (fixture.first, fixture.sibling);
        seed.encode_many(space, 1..=2_500, DELETED).await;
        seed.encode_many(space, 3_001..=3_003, KEPT).await;
        seed.encode(space, 3_004, SessionId::DEFAULT).await;
        seed.encode(sibling, 4_001, DELETED).await;

        let (answer, records) = seed.delete(space, request(DELETED, false)).await;
        let answer = answer.unwrap();
        assert_eq!(answer.space_id, <[u8; 16]>::from(space.space()));
        assert_eq!(answer.session_id, DELETED.raw());
        assert!(answer.existed);
        assert_eq!(answer.memories_forgotten, 2_500);
        assert_eq!(
            records.iter().map(Vec::len).collect::<Vec<_>>(),
            [1_000, 1_000, 500]
        );
        let listed: Vec<_> = records.concat();
        let expected: Vec<_> = (1..=2_500).map(|slot| fixture.memory(slot)).collect();
        let mut sorted = expected.clone();
        sorted.sort_unstable();
        assert_eq!(listed, sorted, "every memory once, lowest id first");
        seed.assert_no_record();

        let kept: Vec<_> = (3_001..=3_004)
            .map(|slot| {
                let session = if slot == 3_004 { 0 } else { KEPT.raw() };
                (fixture.memory(slot).raw(), session)
            })
            .collect();
        assert_eq!(seed.active(space).await, kept);
        assert_eq!(
            seed.active(sibling).await,
            [(fixture.memory(4_001).raw(), DELETED.raw())]
        );

        let (again, records) = seed.delete(space, request(DELETED, false)).await;
        let again = again.unwrap();
        assert!(!again.existed);
        assert_eq!(again.memories_forgotten, 0);
        assert!(records.is_empty());
        seed.assert_no_record();
        seed.owner.close().await;
    });
}

/// A soft delete is restorable, and a restored memory is filed under its
/// session again. A hard delete is refused with a conflict while any hold,
/// even one subject's, names the space, and forgets nothing; once released it
/// is final.
#[test]
fn session_delete_soft_restores_and_hard_is_refused_under_legal_hold() {
    let fixture = Fixture::new();
    run(move || async move {
        let (owner, drain) = fixture.owner();
        let mut seed = Seeder {
            fixture: &fixture,
            owner,
            drain,
            lsn: 0,
        };
        let space = fixture.first;
        seed.encode(space, 1, DELETED).await;
        seed.encode(space, 2, DELETED).await;
        seed.encode(space, 3, KEPT).await;

        let (soft, records) = seed.delete(space, request(DELETED, false)).await;
        assert_eq!(soft.unwrap().memories_forgotten, 2);
        assert_eq!(records, [vec![fixture.memory(1), fixture.memory(2)]]);
        assert_eq!(
            seed.active(space).await,
            [(fixture.memory(3).raw(), KEPT.raw())]
        );

        let restore = glommio::spawn_local(seed.owner.clone().restore_memory(
            NAMESPACE.into(),
            space.space(),
            fixture.memory(2),
        ));
        let message = seed.drain.recv_async().await.unwrap();
        seed.deliver(message);
        assert_eq!(
            restore.await.unwrap(),
            brain_ops::AdminRestoreOutcome::Restored
        );
        assert_eq!(
            seed.active(space).await,
            [
                (fixture.memory(2).raw(), DELETED.raw()),
                (fixture.memory(3).raw(), KEPT.raw())
            ]
        );

        let held = HoldScope::Subject(SubjectId::from_bytes([9; 16]));
        hold(&fixture, space.space(), held, true);
        let (refused, records) = seed.delete(space, request(DELETED, true)).await;
        assert!(
            matches!(refused, Err(OpError::Conflict(_))),
            "a hard delete under hold is a conflict: {refused:?}"
        );
        assert!(records.is_empty());
        seed.assert_no_record();
        assert_eq!(seed.active(space).await.len(), 2);

        hold(&fixture, space.space(), held, false);
        let (hard, records) = seed.delete(space, request(DELETED, true)).await;
        let hard = hard.unwrap();
        assert!(hard.existed);
        assert_eq!(hard.memories_forgotten, 1);
        assert_eq!(records, [vec![fixture.memory(2)]]);
        assert_eq!(
            seed.active(space).await,
            [(fixture.memory(3).raw(), KEPT.raw())]
        );
        assert_eq!(
            seed.owner
                .clone()
                .restore_memory(NAMESPACE.into(), space.space(), fixture.memory(2))
                .await
                .unwrap(),
            brain_ops::AdminRestoreOutcome::HardForgotten
        );
        seed.assert_no_record();
        seed.owner.close().await;
    });
}

/// The default session and a caller without FORGET are refused before any
/// record.
#[test]
fn session_delete_refuses_the_default_session_and_a_caller_without_forget() {
    let fixture = Fixture::new();
    run(move || async move {
        let (owner, drain) = fixture.owner();
        let mut seed = Seeder {
            fixture: &fixture,
            owner,
            drain,
            lsn: 0,
        };
        let space = fixture.first;
        seed.encode(space, 1, SessionId::DEFAULT).await;
        let (default, _) = seed.delete(space, request(SessionId::DEFAULT, false)).await;
        assert!(matches!(default, Err(OpError::InvalidRequest(_))));
        let no_forget = seed
            .owner
            .clone()
            .delete_session(fixture.first_party_caller(space), request(DELETED, false))
            .await;
        assert!(
            matches!(&no_forget, Err(OpError::Unauthorized(message)) if message.ends_with("SESSION_DELETE")),
            "ENCODE and RECALL do not grant SESSION_DELETE: {no_forget:?}"
        );
        seed.assert_no_record();
        assert_eq!(seed.active(space).await.len(), 1);
        seed.owner.close().await;
    });
}
