//! SESSION_DELETE on an exact space: the session's active memories are
//! forgotten in session FORGET records of at most 1000 memories each, every
//! other session and space is untouched, a soft delete stays restorable, and
//! a hard delete is refused while the space is under legal hold.

use brain_metadata::legal_hold::{legal_hold_release, legal_hold_set, HoldScope};
use brain_metadata::RowScope;
use brain_protocol::{
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire, RequestBody, SessionCreateRequest,
    SessionCreateResponse, SessionDeleteRequest, SessionDeleteResponse,
};
use brain_storage::wal::payload::{
    ForgetMode, SpaceTransactionOperationPayload, SpaceTransactionPayload,
    MAX_SPACE_TRANSACTION_OPS,
};

use super::*;

pub const DELETED: SessionId = SessionId(7);
const KEPT: SessionId = SessionId(8);
/// Memories one session FORGET record lists at most.
const FORGET_BATCH: u64 = MAX_SPACE_TRANSACTION_OPS as u64;

fn run<F: Future<Output = ()> + 'static>(make: impl FnOnce() -> F + Send + 'static) {
    run_with_timeout(Duration::from_secs(120), make);
}

fn run_with_timeout<F: Future<Output = ()> + 'static>(
    timeout: Duration,
    make: impl FnOnce() -> F + Send + 'static,
) {
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(timeout, async move {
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
pub struct Seeder<'f> {
    pub fixture: &'f Fixture,
    pub owner: Arc<SpaceOperations>,
    pub drain: flume::Receiver<WalAppendMessage>,
    pub lsn: u64,
}

impl Seeder<'_> {
    /// ENCODE memory `slot` into `identity` under `session` and commit it. A
    /// write the space's lane refuses with backpressure (the lane still
    /// applying earlier work past the wait limit) leaves the space unchanged
    /// and is sent again after its retry estimate, as a client does.
    async fn encode(&mut self, identity: SpaceIdentity, slot: u64, session: SessionId) {
        loop {
            let mut write = glommio::spawn_local(self.owner.clone().persist_encode(
                full_caller(identity),
                self.encode_intent(identity, slot, session),
            ));
            let logged = futures_lite::future::or(
                async { Ok(self.drain.recv_async().await.unwrap()) },
                async { Err((&mut write).await) },
            )
            .await;
            match logged {
                Ok(message) => {
                    self.deliver(message);
                    write.await.unwrap();
                    return;
                }
                Err(Err(OpError::SpaceWriteBackpressure { retry_after_ms, .. })) => {
                    glommio::timer::sleep(Duration::from_millis(u64::from(retry_after_ms.get())))
                        .await;
                }
                Err(answer) => panic!("ENCODE {slot} answered without logging: {answer:?}"),
            }
        }
    }

    fn encode_intent(
        &self,
        identity: SpaceIdentity,
        slot: u64,
        session: SessionId,
    ) -> SpaceEncodeIntent {
        self.intent(identity, slot, session, Some(Box::new(VECTOR)), [11; 32])
    }

    /// An ENCODE of memory `slot` under `session` without an embedding,
    /// whose request digest is its own, so it may share the write pipeline.
    fn unembedded_intent(
        &self,
        identity: SpaceIdentity,
        slot: u64,
        session: SessionId,
    ) -> SpaceEncodeIntent {
        let digest = *blake3::hash(&slot.to_be_bytes()).as_bytes();
        self.intent(identity, slot, session, None, digest)
    }

    fn intent(
        &self,
        identity: SpaceIdentity,
        slot: u64,
        session: SessionId,
        vector: Option<Box<[f32; brain_core::VECTOR_DIM]>>,
        request_hash: [u8; 32],
    ) -> SpaceEncodeIntent {
        let caller = full_caller(identity);
        let request = RequestId::from((u128::from(slot) | (1 << 100)).to_be_bytes());
        let write = Write::single(
            WriteId::from_request(request, identity.space()),
            identity.space(),
            Phase::UpsertMemory {
                source_context: None,
                id: self.fixture.memory(slot),
                text: format!("{TEXT} {slot}"),
                vector,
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
                ingested_at: 100,
                arena_slot: slot,
                embedding_model_fp: [1; 16],
                content_hash: None,
                deduplicate: false,
            },
        )
        .with_namespace(self.fixture.namespace)
        .with_request_hash(request_hash);
        SpaceEncodeIntent::new(identity, self.fixture.stores.catalog(), request, write).unwrap()
    }

    /// ENCODE memories `slots` into `identity` under `session` without
    /// embeddings, as many at once as the space's write budget admits. Writes
    /// queued together are logged as one batch and applied in one metadata
    /// commit. A write refused with backpressure is sent again after its
    /// retry estimate, as a client does.
    pub async fn encode_many(
        &mut self,
        identity: SpaceIdentity,
        slots: std::ops::RangeInclusive<u64>,
        session: SessionId,
    ) {
        let admitted = self.owner.registry.bounds().write_budget_bytes().get()
            / u64::try_from(brain_core::bounds::WAL_RECORD_BUDGET_BYTES).unwrap();
        let window = usize::try_from(admitted).unwrap().max(1);
        let mut pending: Vec<u64> = slots.collect();
        while !pending.is_empty() {
            let chunk: Vec<u64> = pending.drain(..pending.len().min(window)).collect();
            let writes: Vec<_> = chunk
                .iter()
                .map(|&slot| {
                    let write = self.owner.clone().persist_pipelined_encode(
                        full_caller(identity),
                        self.unembedded_intent(identity, slot, session),
                    );
                    (slot, glommio::spawn_local(write))
                })
                .collect();
            let mut answered = glommio::spawn_local(async move {
                let mut refused = Vec::new();
                for (slot, write) in writes {
                    match write.await {
                        Ok(_) => {}
                        Err(OpError::SpaceWriteBackpressure { retry_after_ms, .. }) => {
                            refused.push((slot, retry_after_ms.get()));
                        }
                        Err(error) => panic!("ENCODE {slot} refused: {error:?}"),
                    }
                }
                refused
            });
            let refused = loop {
                let next = futures_lite::future::or(async { Ok((&mut answered).await) }, async {
                    Err(self.drain.recv_async().await.unwrap())
                })
                .await;
                match next {
                    Ok(refused) => break refused,
                    Err(message) => self.deliver(message),
                }
            };
            if let Some(wait) = refused.iter().map(|&(_, wait)| wait).max() {
                glommio::timer::sleep(Duration::from_millis(u64::from(wait))).await;
                pending.splice(0..0, refused.into_iter().map(|(slot, _)| slot));
            }
        }
    }

    /// Commit `message` with one LSN per record, counting up.
    fn deliver(&mut self, message: WalAppendMessage) {
        let lsns: Vec<Lsn> = (self.lsn + 1..)
            .take(message.records.len().max(1))
            .map(Lsn)
            .collect();
        self.lsn += lsns.len() as u64;
        WalReplyDisposition::for_records(&message.records).complete(
            &self.owner.watermark,
            message.reply,
            Ok(lsns
                .into_iter()
                .map(brain_storage::wal::DurableLsn::fixture)
                .collect()),
        );
    }

    /// Run `request` as `identity`'s caller, committing each session FORGET
    /// record it appends. Answers the delete and the memories each record
    /// listed, in append order.
    pub async fn delete(
        &mut self,
        identity: SpaceIdentity,
        request: SessionDeleteRequest,
    ) -> (Result<SessionDeleteResponse, OpError>, Vec<Vec<MemoryId>>) {
        self.delete_with_key(identity, request, *uuid::Uuid::now_v7().as_bytes())
            .await
    }

    async fn delete_with_key(
        &mut self,
        identity: SpaceIdentity,
        request: SessionDeleteRequest,
        key: [u8; 16],
    ) -> (Result<SessionDeleteResponse, OpError>, Vec<Vec<MemoryId>>) {
        let hard = request.hard;
        let mut delete = glommio::spawn_local(
            self.owner
                .clone()
                .delete_session(full_caller(identity).with_operation_key(key), request),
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

    async fn create(
        &mut self,
        space: SpaceIdentity,
        session: SessionId,
        key: [u8; 16],
        title: Option<String>,
    ) -> (Result<SessionCreateResponse, OpError>, usize) {
        let mut create = glommio::spawn_local(self.owner.clone().create_session(
            full_caller(space).with_operation_key(key),
            SessionCreateRequest {
                session_id: session.raw(),
                title,
                act_as: None,
            },
        ));
        let mut records = 0;
        loop {
            let next = futures_lite::future::or(
                async { CreateNext::Answered((&mut create).await) },
                async { CreateNext::Appended(self.drain.recv_async().await.unwrap()) },
            )
            .await;
            match next {
                CreateNext::Answered(answer) => return (answer, records),
                CreateNext::Appended(message) => {
                    records += message.records.len();
                    self.deliver(message);
                }
            }
        }
    }

    async fn sessions(&self, space: SpaceIdentity) -> Vec<brain_protocol::SessionView> {
        let caller = full_caller(space);
        let request = RequestBody::SessionList(brain_protocol::SessionListRequest {
            limit: brain_protocol::SESSION_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        });
        let read = brain_ops::NativeSpaceRead::prepare(&caller, request).unwrap();
        let ResponseBody::SessionList(response) =
            self.owner.clone().read_space(caller, read).await.unwrap()
        else {
            panic!("expected a session list");
        };
        response.sessions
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
            q: None,
            state: Default::default(),
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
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

enum CreateNext {
    Answered(Result<SessionCreateResponse, OpError>),
    Appended(WalAppendMessage),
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
    let [members @ .., lifecycle] = payload.members() else {
        panic!("a session DELETE record has a lifecycle member");
    };
    assert!(matches!(
        lifecycle.payload(),
        SpaceTransactionOperationPayload::DeleteSession { session_id, .. }
            if *session_id == DELETED
    ));
    let [member] = members else {
        assert!(members.is_empty());
        return Vec::new();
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

pub fn request(session: SessionId, hard: bool) -> SessionDeleteRequest {
    SessionDeleteRequest {
        session_id: session.raw(),
        hard,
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

/// A session of two full FORGET records and one memory more is forgotten in
/// three records, lowest id first, the first and the last record each
/// holding a memory with an embedding; the space's other sessions and a sibling
/// space's memories of the same session stay active. An unknown-session
/// request binds its result without listing any memories to forget.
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
        let forgotten = 2 * FORGET_BATCH + 1;
        seed.encode(space, 1, DELETED).await;
        seed.encode_many(space, 2..=forgotten - 1, DELETED).await;
        seed.encode(space, forgotten, DELETED).await;
        seed.encode(space, 3_001, KEPT).await;
        seed.encode_many(space, 3_002..=3_003, KEPT).await;
        seed.encode(space, 3_004, SessionId::NONE).await;
        seed.encode(sibling, 4_001, DELETED).await;

        let (answer, records) = seed.delete(space, request(DELETED, false)).await;
        let answer = answer.unwrap();
        assert_eq!(answer.space_id, <[u8; 16]>::from(space.space()));
        assert_eq!(answer.session_id, DELETED.raw());
        assert!(answer.existed);
        assert_eq!(answer.memories_forgotten, forgotten);
        assert_eq!(
            records.iter().map(Vec::len).collect::<Vec<_>>(),
            [MAX_SPACE_TRANSACTION_OPS, MAX_SPACE_TRANSACTION_OPS, 1]
        );
        let listed: Vec<_> = records.concat();
        let expected: Vec<_> = (1..=forgotten).map(|slot| fixture.memory(slot)).collect();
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
        assert_eq!(records, [Vec::new()]);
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

/// Session `0` and a caller without FORGET are refused before any
/// record.
#[test]
fn session_delete_refuses_no_session_and_a_caller_without_forget() {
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
        seed.encode(space, 1, SessionId::NONE).await;
        let (default, _) = seed.delete(space, request(SessionId::NONE, false)).await;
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

/// Session `0` names no session: creating it is refused before any record.
#[test]
fn session_create_refuses_no_session() {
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
        let (refused, records) = seed.create(space, SessionId::NONE, [1; 16], None).await;
        assert!(
            matches!(&refused, Err(OpError::InvalidField { field, .. }) if field == "session_id"),
            "{refused:?}"
        );
        assert_eq!(records, 0);
        seed.assert_no_record();
        seed.owner.close().await;
    });
}

#[test]
fn session_create_is_idempotent() {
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
        let (created, records) = seed
            .create(space, DELETED, [1; 16], Some("original".into()))
            .await;
        let created = created.unwrap();
        assert!(created.created);
        assert_eq!(records, 1);

        let (retry, records) = seed
            .create(space, DELETED, [1; 16], Some("original".into()))
            .await;
        assert_eq!(
            retry.unwrap(),
            SessionCreateResponse {
                created: false,
                ..created.clone()
            }
        );
        assert_eq!(records, 0);
        let (conflict, records) = seed
            .create(space, DELETED, [1; 16], Some("different".into()))
            .await;
        assert!(matches!(conflict, Err(OpError::Conflict(_))));
        assert_eq!(records, 0);

        let (existing, _) = seed
            .create(space, DELETED, [2; 16], Some("different".into()))
            .await;
        assert!(!existing.unwrap().created);
        assert_eq!(
            seed.sessions(space).await[0].title.as_deref(),
            Some("original")
        );

        seed.encode(space, 1, KEPT).await;
        let (implicit, _) = seed
            .create(space, KEPT, [3; 16], Some("explicit".into()))
            .await;
        let implicit = implicit.unwrap();
        assert!(!implicit.created);
        assert_eq!(implicit.memory_count, 1);
        assert!(seed
            .sessions(space)
            .await
            .iter()
            .find(|row| row.session_id == KEPT.raw())
            .unwrap()
            .title
            .is_none());

        assert!(
            seed.delete(space, request(DELETED, false))
                .await
                .0
                .unwrap()
                .existed
        );
        let (late, records) = seed
            .create(space, DELETED, [1; 16], Some("original".into()))
            .await;
        assert_eq!(
            late.unwrap(),
            SessionCreateResponse {
                created: false,
                ..created
            }
        );
        assert_eq!(records, 0);
        assert!(seed
            .sessions(space)
            .await
            .iter()
            .all(|row| row.session_id != DELETED.raw()));
        seed.owner.close().await;
    });
}

#[test]
fn session_title_cap_refuses_without_write() {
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
        let (over, records) = seed
            .create(space, DELETED, [1; 16], Some("é".repeat(129)))
            .await;
        assert!(matches!(over, Err(OpError::InvalidField { field, .. }) if field == "title"));
        assert_eq!(records, 0);
        assert!(seed.sessions(space).await.is_empty());

        let title = "é".repeat(128);
        let (max, records) = seed
            .create(space, DELETED, [1; 16], Some(title.clone()))
            .await;
        assert!(max.unwrap().created);
        assert_eq!(records, 1);
        assert_eq!(
            seed.sessions(space).await[0].title.as_deref(),
            Some(title.as_str())
        );
        seed.owner.close().await;
    });
}

#[test]
fn session_delete_removes_row_and_reports_existed() {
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
        assert!(
            seed.create(space, DELETED, [1; 16], None)
                .await
                .0
                .unwrap()
                .created
        );
        let (first, _) = seed
            .delete_with_key(space, request(DELETED, false), [2; 16])
            .await;
        let first = first.unwrap();
        assert!(first.existed);
        assert_eq!(first.memories_forgotten, 0);
        assert!(seed.sessions(space).await.is_empty());
        assert!(
            !seed
                .delete(space, request(DELETED, false))
                .await
                .0
                .unwrap()
                .existed
        );

        assert!(
            seed.create(space, DELETED, [3; 16], None)
                .await
                .0
                .unwrap()
                .created
        );
        let (retry, records) = seed
            .delete_with_key(space, request(DELETED, false), [2; 16])
            .await;
        assert_eq!(first, retry.unwrap());
        assert!(records.is_empty());
        assert_eq!(seed.sessions(space).await[0].session_id, DELETED.raw());
        seed.owner.close().await;
    });
}

#[test]
fn session_isolated_per_space() {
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
        assert!(
            seed.create(space, DELETED, [1; 16], Some("first".into()))
                .await
                .0
                .unwrap()
                .created
        );
        assert!(seed.sessions(sibling).await.is_empty());
        assert!(
            !seed
                .delete(sibling, request(DELETED, false))
                .await
                .0
                .unwrap()
                .existed
        );
        assert_eq!(
            seed.sessions(space).await[0].title.as_deref(),
            Some("first")
        );
        assert!(
            seed.create(sibling, DELETED, [1; 16], Some("sibling".into()))
                .await
                .0
                .unwrap()
                .created
        );
        assert_eq!(
            seed.sessions(sibling).await[0].title.as_deref(),
            Some("sibling")
        );
        seed.owner.close().await;
    });
}

#[test]
fn session_delete_resumes_after_interrupted_batch() {
    let fixture = Fixture::new();
    run_with_timeout(Duration::from_secs(240), move || async move {
        let (owner, drain) = fixture.owner();
        let mut seed = Seeder {
            fixture: &fixture,
            owner,
            drain,
            lsn: 0,
        };
        let space = fixture.first;
        seed.encode(space, 1, DELETED).await;
        seed.encode_many(space, 2..=FORGET_BATCH, DELETED).await;
        seed.encode(space, FORGET_BATCH + 1, DELETED).await;
        let key = [91; 16];
        let pending = glommio::spawn_local(seed.owner.clone().delete_session(
            full_caller(space).with_operation_key(key),
            request(DELETED, false),
        ));
        let message = seed.drain.recv_async().await.unwrap();
        let batch = session_forget_members(&message, space, false);
        assert_eq!(batch.len(), MAX_SPACE_TRANSACTION_OPS);
        assert!(pending.cancel().await.is_none());
        seed.deliver(message);

        seed.encode(space, FORGET_BATCH + 2, DELETED).await;
        let restore = glommio::spawn_local(seed.owner.clone().restore_memory(
            NAMESPACE.into(),
            space.space(),
            batch[0],
        ));
        let message = seed.drain.recv_async().await.unwrap();
        seed.deliver(message);
        assert_eq!(
            restore.await.unwrap(),
            brain_ops::AdminRestoreOutcome::Restored
        );
        assert_eq!(seed.sessions(space).await[0].memory_count, 3);

        let (resumed, records) = seed
            .delete_with_key(space, request(DELETED, false), key)
            .await;
        let resumed = resumed.unwrap();
        assert!(resumed.existed);
        assert_eq!(records[0].len(), 3);
        assert!(records[0].contains(&batch[0]));
        assert_eq!(resumed.memories_forgotten, FORGET_BATCH + 3);
        assert!(seed.sessions(space).await.is_empty());

        assert!(
            seed.create(space, DELETED, [92; 16], None)
                .await
                .0
                .unwrap()
                .created
        );
        let (repeat, records) = seed
            .delete_with_key(space, request(DELETED, false), key)
            .await;
        assert_eq!(repeat.unwrap(), resumed);
        assert!(records.is_empty());
        assert_eq!(seed.sessions(space).await[0].session_id, DELETED.raw());
        seed.owner.close().await;
    });
}

#[test]
fn session_write_requires_permission_without_write() {
    let fixture = Fixture::new();
    run(move || async move {
        let (owner, drain) = fixture.owner();
        let space = fixture.first;
        let caller = RequestCaller::from_scope(
            space.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::RECALL,
        )
        .with_operation_key([1; 16]);
        let create = owner
            .clone()
            .create_session(
                caller.clone(),
                SessionCreateRequest {
                    session_id: DELETED.raw(),
                    title: None,
                    act_as: None,
                },
            )
            .await;
        assert!(
            matches!(create, Err(OpError::Unauthorized(message)) if message.ends_with("SESSION_CREATE"))
        );
        let delete = owner
            .clone()
            .delete_session(caller, request(DELETED, false))
            .await;
        assert!(
            matches!(delete, Err(OpError::Unauthorized(message)) if message.ends_with("SESSION_DELETE"))
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}
