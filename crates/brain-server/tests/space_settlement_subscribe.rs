//! Native socket coverage for the exact-space lifecycle journal.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use redb::ReadableTableMetadata;

use brain_metadata::api_keys::bits;
use brain_metadata::{
    apply_transition, read_events, FailureCause, MetadataDb, Obligation, ProgressChange, Stage,
    Transition, WriteKey,
};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    ActAs, CancelStreamRequest, CancellationReason, EncodeRequest, ErrorCodeWire, EventType, Frame,
    LifecycleEvent, LifecycleObligation, LifecycleStage, LifecycleState, Opcode,
    SpaceStatusFailure, SpaceStatusRequest, SpaceStatusResponse, SubscribeRequest,
    SubscriptionCursor, SubscriptionEvent, SubscriptionFilter, SubscriptionJournalEvent,
    UnsubscribeRequest, WaitMode,
};
use brain_server::config;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::time::{timeout, timeout_at, Instant};

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{active_records, read_one_frame, Client, Space, FLAG_EOS};
use support_harness::{
    install_multi_namespace_bounds, is_subscription_opener, operation_frame_body,
    operation_payload, start_with_real_keystore, KeywordDispatcher, Server,
};

const TARGET: Space = Space::new("test", "lifecycle");
const SIBLING: Space = Space::new("test", "sibling");
const FOREIGN: Space = Space::new("other-tenant", "lifecycle");
const DEADLINE: Duration = Duration::from_secs(30);
const QUIET: Duration = Duration::from_millis(200);
const RETENTION: u64 = 1024;

struct Peer {
    socket: TcpStream,
    next_stream: u32,
}

impl Peer {
    async fn connect(server: &Server, token: &[u8]) -> Self {
        let socket = timeout(DEADLINE, TcpStream::connect(server.data_plane_addr))
            .await
            .expect("connect deadline")
            .expect("connect native socket");
        let mut peer = Self {
            socket,
            next_stream: 1,
        };
        peer.send_frame(
            0,
            &RequestBody::Hello(HelloPayload {
                client_id: "settlement-subscribe-test".into(),
                protocol_version: brain_protocol::PROTOCOL_VERSION,
                capabilities: HelloCapabilities { streaming: true },
            }),
        )
        .await;
        assert_eq!(
            peer.read().await.header.opcode_u16(),
            Opcode::Welcome.as_u16()
        );
        peer.send_frame(
            0,
            &RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(token.to_vec()),
            }),
        )
        .await;
        assert_eq!(
            peer.read().await.header.opcode_u16(),
            Opcode::AuthOk.as_u16()
        );
        peer
    }

    async fn direct(server: &Server, space: Space, grant: u32) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos() as u64;
        let key = server
            .auth_store
            .mint(
                [0; 16],
                *uuid::Uuid::now_v7().as_bytes(),
                space.namespace.into(),
                space.id(),
                grant,
                Vec::new(),
                now,
            )
            .expect("mint distinct principal");
        Self::connect(server, &key.secret_bytes).await
    }

    async fn send_frame(&mut self, id: u32, body: &RequestBody) {
        let payload = if brain_protocol::carries_envelope(body.opcode()) {
            operation_payload(body, None)
        } else {
            body.encode()
        };
        let frame = Frame::new(body.opcode().as_u16(), FLAG_EOS, id, payload);
        timeout(DEADLINE, self.socket.write_all(&frame.encode()))
            .await
            .expect("send deadline")
            .expect("send frame");
    }

    async fn send(&mut self, body: RequestBody) -> u32 {
        let id = self.next_stream;
        self.next_stream += 2;
        self.send_frame(id, &body).await;
        id
    }

    async fn read(&mut self) -> Frame {
        timeout(DEADLINE, read_one_frame(&mut self.socket))
            .await
            .expect("native response deadline")
    }

    async fn call(&mut self, body: RequestBody) -> ResponseBody {
        let id = self.send(body).await;
        let frame = self.read().await;
        assert_eq!(frame.header.stream_id_u32(), id);
        decode(&frame)
    }

    async fn status(&mut self, act_as: Option<ActAs>) -> SpaceStatusResponse {
        let response = self.call(status_request(act_as)).await;
        let ResponseBody::SpaceStatus(status) = response else {
            panic!("expected SPACE_STATUS, got {response:?}");
        };
        status
    }

    async fn open(&mut self, request: RequestBody) -> u32 {
        let id = self.send(request).await;
        let frame = self.read().await;
        assert_eq!(frame.header.stream_id_u32(), id);
        assert!(
            is_subscription_opener(&frame),
            "expected metadata-only opener: {:?}",
            frame.header
        );
        id
    }

    /// The next journal event on `stream`. The stream also carries the
    /// space's business events, which have no journal entry and are passed
    /// over.
    async fn journal(&mut self, stream: u32) -> SubscriptionJournalEvent {
        loop {
            let frame = self.read().await;
            assert_eq!(frame.header.stream_id_u32(), stream);
            assert_eq!(frame.header.flags_u8() & FLAG_EOS, 0);
            let ResponseBody::SubscribeEvent(event) = decode(&frame) else {
                panic!("expected bare subscription event");
            };
            let Some(journal) = event.journal else {
                assert_business_event(&event);
                continue;
            };
            if matches!(journal.as_ref(), SubscriptionJournalEvent::Lagged(_)) {
                assert_eq!(event.memory_id, None, "lag events carry no memory id");
            }
            return *journal;
        }
    }

    async fn lifecycle(&mut self, stream: u32) -> LifecycleEvent {
        match self.journal(stream).await {
            SubscriptionJournalEvent::Lifecycle(event) => event,
            other => panic!("expected lifecycle, got {other:?}"),
        }
    }

    /// No journal event arrives within [`QUIET`]; business events of the
    /// subscribed space may still arrive and are passed over.
    async fn quiet(&mut self) {
        let end = Instant::now() + QUIET;
        while let Ok(frame) = timeout_at(end, read_one_frame(&mut self.socket)).await {
            match decode(&frame) {
                ResponseBody::SubscribeEvent(event) if event.journal.is_none() => {
                    assert_business_event(&event);
                }
                other => panic!("expected a quiet journal, got {other:?}"),
            }
        }
    }

    async fn unsubscribe(&mut self, stream: u32, cursor: Option<SubscriptionCursor>) {
        let id = self
            .send(RequestBody::Unsubscribe(UnsubscribeRequest {
                target_stream_id: stream,
            }))
            .await;
        let ack = self.close_reply(id, stream).await;
        let ResponseBody::Unsubscribe(response) = ack else {
            panic!("expected unsubscribe response");
        };
        assert_eq!(response.target_stream_id, stream);
        assert_eq!(response.final_cursor, cursor);
    }

    async fn cancel(&mut self, stream: u32) {
        let id = self
            .send(RequestBody::CancelStream(CancelStreamRequest {
                target_stream_id: stream,
                reason: CancellationReason::ClientUnneeded,
            }))
            .await;
        let ack = self.close_reply(id, stream).await;
        let ResponseBody::CancelStreamAck(response) = ack else {
            panic!("expected cancellation acknowledgement");
        };
        assert_eq!(response.target_stream_id, stream);
    }

    async fn close_reply(&mut self, id: u32, stream: u32) -> ResponseBody {
        let first = self.read().await;
        let second = self.read().await;
        let (ack, eos) = if first.header.stream_id_u32() == id {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(ack.header.stream_id_u32(), id);
        assert_eq!(eos.header.stream_id_u32(), stream);
        assert_eq!(eos.header.opcode_u16(), Opcode::SubscribeEvent.as_u16());
        assert_eq!(eos.header.flags_u8() & FLAG_EOS, FLAG_EOS);
        assert!(eos.payload.is_empty());
        decode(&ack)
    }
}

fn decode(frame: &Frame) -> ResponseBody {
    let opcode = Opcode::from_u16(frame.header.opcode_u16()).expect("known opcode");
    ResponseBody::decode(opcode, operation_frame_body(frame)).expect("decode response")
}

/// A business event is a live memory change: never a lag notice, and never
/// carrying a journal cursor.
fn assert_business_event(event: &SubscriptionEvent) {
    assert!(event.journal.is_none());
    assert_ne!(
        event.event_type,
        EventType::Lagged,
        "lag notices are journal events"
    );
}

fn status_request(act_as: Option<ActAs>) -> RequestBody {
    RequestBody::SpaceStatus(SpaceStatusRequest { act_as })
}

fn subscription(
    space: Space,
    act_as: Option<ActAs>,
    from_cursor: Option<SubscriptionCursor>,
) -> RequestBody {
    RequestBody::Subscribe(SubscribeRequest {
        // An empty kind list imposes no kind filter, so the stream carries
        // the space's journal (lifecycle and lag events) and its business
        // events. A memory-id filter would narrow both to those memories.
        filter: SubscriptionFilter {
            session_filter: None,
            kinds: Some(Vec::new()),
            similar_to: None,
            spaces: Some(vec![space.id()]),
            memory_ids: None,
        },
        include_history: false,
        from_cursor,
        max_inflight: 1,
        act_as,
    })
}

fn recall_as(space: Space) -> ActAs {
    ActAs {
        grant: bits::RECALL,
        ..space.act_as("reader").expect("delegated selector")
    }
}

async fn create(server: &Server, spaces: &[Space]) {
    let namespaces: Vec<_> = spaces.iter().map(|space| space.namespace).collect();
    let mut provisioner = Client::connect(server, &namespaces).await;
    for &space in spaces {
        timeout(DEADLINE, provisioner.create_space(space, "provisioner"))
            .await
            .expect("SPACE_CREATE deadline");
    }
}

/// Declare the extraction fixture schema in `space`, so its writes derive
/// entities and facts.
async fn declare_extraction(server: &Server, space: Space) {
    let token = server.mint_with_may_act(
        "svc",
        space.id(),
        bits::ACT_AS | support_compose::GRANT,
        vec![space.namespace.into()],
    );
    let mut provisioner = Client::connect_with_token(server, &token).await;
    let (_, declared) = provisioner
        .call(support_compose::declare(
            space.namespace,
            space.act_as("provisioner"),
        ))
        .await;
    support_compose::assert_declared(&declared);
}

async fn encode(server: &Server, space: Space, text: &str) -> u64 {
    let token = server.mint_with_may_act(
        "svc",
        SIBLING.id(),
        bits::ACT_AS | bits::ENCODE,
        vec![space.namespace.into()],
    );
    let mut writer = Peer::connect(server, &token).await;
    let response = writer
        .call(RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: text.into(),
            session_id: 0,
            txn_id: None,
            act_as: Some(ActAs {
                grant: bits::ENCODE,
                ..space.act_as("writer").expect("writer selector")
            }),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    let ResponseBody::Encode(encoded) = response else {
        panic!("expected writer ENCODE, got {response:?}");
    };
    assert_ne!(encoded.lsn, 0);
    encoded.lsn
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_delivers_every_stage_for_other_principals_writes() {
    install_multi_namespace_bounds();
    let dir = tempfile::tempdir().expect("fixture directory");
    let provider = support_compose::composer().await;
    let server = support_compose::start_with_statement_vectors(
        dir.path(),
        &[TARGET.namespace, FOREIGN.namespace],
        &provider,
        KeywordDispatcher::new(&[("johnson", 0), ("smith", 1)], [7; 16]),
        |config| {
            config.statement_vectors.batch_size = 4;
            config.workers.extractor.interval_ms = 50;
        },
    )
    .await;
    create(&server, &[TARGET, SIBLING, FOREIGN]).await;
    declare_extraction(&server, TARGET).await;
    let mut reader = Peer::direct(&server, TARGET, bits::RECALL).await;
    let mut sibling = Peer::direct(&server, SIBLING, bits::RECALL).await;
    let mut foreign = Peer::direct(&server, FOREIGN, bits::RECALL).await;
    let stream = reader.open(subscription(TARGET, None, None)).await;
    let sibling_stream = sibling.open(subscription(SIBLING, None, None)).await;
    let foreign_stream = foreign.open(subscription(FOREIGN, None, None)).await;
    let sibling_lsn = encode(&server, SIBLING, "Sibling write: a brass lantern.").await;
    let foreign_lsn = encode(&server, FOREIGN, "Foreign write: a green sailboat.").await;
    assert_eq!(
        sibling.lifecycle(sibling_stream).await.write_lsn,
        sibling_lsn
    );
    assert_eq!(
        foreign.lifecycle(foreign_stream).await.write_lsn,
        foreign_lsn
    );
    reader.quiet().await;

    let lsn = encode(
        &server,
        TARGET,
        "A. Johnson met B. Smith at Acme Corporation on 2024-03-01.",
    )
    .await;
    let accepted = reader.lifecycle(stream).await;
    assert_eq!(accepted.state, LifecycleState::Accepted);
    assert_eq!(accepted.cursor.position, 1);
    assert_eq!(accepted.write_lsn, lsn);
    let mut queued = Vec::<LifecycleObligation>::new();
    let mut running = Vec::new();
    let mut completed = Vec::new();
    let mut terminal = None;
    for position in 2..=128 {
        let event = reader.lifecycle(stream).await;
        assert_eq!(event.cursor.position, position);
        assert_eq!(event.cursor.generation, accepted.cursor.generation);
        // A memory's history change is journaled under the write that made
        // it, not under the write whose stages this loop follows.
        if matches!(event.state, LifecycleState::HistoryChanged { .. }) {
            continue;
        }
        assert_eq!((event.write_lsn, event.member, event.attempt), (lsn, 0, 0));
        match event.state {
            LifecycleState::Queued { obligation } => {
                assert!(!queued.contains(&obligation));
                queued.push(obligation);
            }
            LifecycleState::Started { obligation } => {
                let index = queued
                    .iter()
                    .position(|entry| *entry == obligation)
                    .expect("queued before start");
                queued.swap_remove(index);
                running.push(obligation);
            }
            LifecycleState::Completed { obligation, .. } => {
                let index = running
                    .iter()
                    .position(|entry| *entry == obligation)
                    .expect("started before completion");
                running.swap_remove(index);
                completed.push(obligation.stage);
            }
            LifecycleState::Settled => {
                terminal = Some(event.cursor);
                break;
            }
            other => panic!("unexpected lifecycle transition {other:?}"),
        }
    }
    assert!(queued.is_empty() && running.is_empty());
    for stage in [
        LifecycleStage::Extraction,
        LifecycleStage::EntityResolution,
        LifecycleStage::StatementIndexing,
        LifecycleStage::StatementVectors,
        LifecycleStage::AutoEdges,
        LifecycleStage::TemporalEdges,
    ] {
        assert!(
            completed.contains(&stage),
            "missing stage {stage:?} in {completed:?}"
        );
    }
    let terminal = terminal.expect("write settled within the finite lifecycle");
    reader.quiet().await;
    reader.unsubscribe(stream, Some(terminal)).await;
    let status = reader.status(None).await;
    assert!(status.settled);
    assert_eq!(status.settled_through_lsn, lsn);
    drop((reader, sibling, foreign));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_and_status_refuse_unauthorized_space() {
    install_multi_namespace_bounds();
    let dir = tempfile::tempdir().expect("fixture directory");
    let server = start_with_real_keystore(dir.path()).await;
    create(&server, &[TARGET, SIBLING, FOREIGN]).await;
    let mut no_recall = Peer::direct(&server, TARGET, bits::ENCODE).await;
    for request in [subscription(TARGET, None, None), status_request(None)] {
        assert_refused(
            no_recall.call(request).await,
            ErrorCodeWire::PermissionDenied,
        );
    }
    let mut sibling = Peer::direct(&server, SIBLING, bits::RECALL).await;
    assert_refused(
        sibling.call(subscription(TARGET, None, None)).await,
        ErrorCodeWire::PermissionDenied,
    );
    let token = server.mint_with_may_act(
        "svc",
        SIBLING.id(),
        bits::ACT_AS | bits::RECALL | bits::ENCODE,
        vec![TARGET.namespace.into()],
    );
    let mut delegated = Peer::connect(&server, &token).await;
    let denied = ActAs {
        grant: bits::ENCODE,
        ..recall_as(TARGET)
    };
    for (space, selector, code) in [
        (TARGET, denied, ErrorCodeWire::PermissionDenied),
        (FOREIGN, recall_as(FOREIGN), ErrorCodeWire::ActAsDenied),
    ] {
        for request in [
            subscription(space, Some(selector.clone()), None),
            status_request(Some(selector)),
        ] {
            assert_refused(delegated.call(request).await, code);
        }
    }
    assert!(delegated.status(Some(recall_as(TARGET))).await.settled);
    delegated
        .open(subscription(TARGET, Some(recall_as(TARGET)), None))
        .await;
    let mut direct = Peer::direct(&server, TARGET, bits::RECALL).await;
    assert_refused(
        direct
            .call(subscription(
                TARGET,
                None,
                Some(SubscriptionCursor {
                    generation: [0; 16],
                    position: 0,
                }),
            ))
            .await,
        ErrorCodeWire::InvalidArgument,
    );
    let missing = Space::new("test", "never-created");
    let mut unknown = Peer::direct(&server, missing, bits::RECALL).await;
    for request in [subscription(missing, None, None), status_request(None)] {
        assert_refused(unknown.call(request).await, ErrorCodeWire::InvalidArgument);
    }
    drop((no_recall, sibling, delegated, direct, unknown));
    server.stop().await;
}

fn assert_refused(response: ResponseBody, expected: ErrorCodeWire) {
    let ResponseBody::Error(error) = response else {
        panic!("expected typed refusal {expected:?}, got {response:?}");
    };
    assert_eq!(error.code, expected, "{}", error.message);
}

fn recorded_space(data: &Path) -> ([u8; 16], MetadataDb) {
    let (identity, path) = active_records(data, TARGET, None);
    (
        *identity.generation().as_bytes(),
        MetadataDb::open(path).expect("open stopped space records"),
    )
}

fn transition(
    txn: &redb::WriteTransaction,
    root: WriteKey,
    operation: WriteKey,
    change: ProgressChange,
) {
    apply_transition(
        txn,
        Transition::new(
            brain_metadata::OperationKey::wal_member(operation),
            root,
            change,
        ),
    )
    .expect("persist deterministic lifecycle fixture");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_status_and_subscribe_accept_a_generation_without_a_ledger() {
    use redb::TableHandle;

    let dir = tempfile::tempdir().expect("fixture directory");
    let server = start_with_real_keystore(dir.path()).await;
    create(&server, &[TARGET]).await;
    server.stop().await;

    let (generation, db) = recorded_space(dir.path());
    let txn = db.write_txn().expect("fixture transaction");
    let tables: Vec<_> = txn
        .list_tables()
        .expect("list fixture tables")
        .filter(|table| table.name().starts_with("__settlement_"))
        .collect();
    assert!(!tables.is_empty());
    for table in tables {
        assert!(txn
            .delete_table(table)
            .expect("remove fixture ledger table"));
    }
    txn.commit().expect("commit fixture");
    drop(db);

    let server = start_with_real_keystore(dir.path()).await;
    let mut peer = Peer::direct(&server, TARGET, bits::RECALL).await;
    let status = peer.status(None).await;
    assert!(status.settled);
    assert_eq!(status.accepted_write_lsn, 0);
    assert_eq!(status.settled_through_lsn, 0);
    assert_eq!(status.failed_writes, 0);
    assert!(status.first_failure.is_none());
    assert!(status.latest_failure.is_none());
    let cursor = SubscriptionCursor {
        generation,
        position: 0,
    };
    let stream = peer.open(subscription(TARGET, None, Some(cursor))).await;
    peer.quiet().await;
    peer.unsubscribe(stream, None).await;
    drop(peer);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_slow_consumer_is_bounded_and_signalled() {
    let dir = tempfile::tempdir().expect("fixture directory");
    let server = start_with_real_keystore(dir.path()).await;
    create(&server, &[TARGET]).await;
    server.stop().await;
    let (generation, db) = recorded_space(dir.path());
    let stale = SubscriptionCursor {
        generation,
        position: 7,
    };
    let writes = RETENTION / 2 + 20;
    let tail = 2 * writes;
    for last_write in [writes - 8, writes] {
        let txn = db.write_txn().expect("retention fixture transaction");
        let first_write = if last_write == writes { writes - 7 } else { 1 };
        for lsn in first_write..=last_write {
            let root = WriteKey::new(lsn, 0);
            transition(
                &txn,
                root,
                root,
                ProgressChange::Accept {
                    obligations: vec![],
                },
            );
        }
        txn.commit().expect("commit retention fixture");
        let read = db.read_txn().expect("snapshot journal");
        let journal = read
            .open_table(redb::TableDefinition::<u64, &[u8]>::new(
                "__settlement_journal",
            ))
            .expect("retained event table");
        assert_eq!(journal.len().expect("retained row count"), RETENTION);
        let (gap, page) = read_events(&read, stale.position, usize::MAX)
            .expect("bounded journal page")
            .into_parts();
        assert_eq!(
            gap.expect("evicted positions").last_missed(),
            2 * last_write - RETENTION
        );
        assert_eq!(page.len(), 31, "lag and lifecycle share the page budget");
        let (_, retained) = read_events(&read, 2 * last_write - RETENTION, 1)
            .expect("read journal with admitted page size")
            .into_parts();
        assert_eq!(retained.len(), 1);
    }
    drop(db);

    let server = start_with_real_keystore(dir.path()).await;
    let mut slow = Peer::direct(&server, TARGET, bits::RECALL).await;
    let slow_stream = slow.open(subscription(TARGET, None, Some(stale))).await;
    let fast_cursor = SubscriptionCursor {
        generation,
        position: tail - 1,
    };
    let mut fast = Peer::direct(&server, TARGET, bits::RECALL).await;
    let fast_stream = fast
        .open(subscription(TARGET, None, Some(fast_cursor)))
        .await;
    let fast_event = fast.lifecycle(fast_stream).await;
    assert_eq!(fast_event.cursor.position, tail);
    assert_eq!(fast_event.state, LifecycleState::Settled);
    fast.unsubscribe(fast_stream, Some(fast_event.cursor)).await;
    drop(fast);

    let SubscriptionJournalEvent::Lagged(lag) = slow.journal(slow_stream).await else {
        panic!("stale reader must receive explicit lag");
    };
    assert_eq!(lag.first_missed, stale.position + 1);
    assert_eq!(lag.last_missed, tail - RETENTION);
    assert_eq!(
        lag.cursor,
        SubscriptionCursor {
            generation,
            position: lag.last_missed
        }
    );
    let next = slow.lifecycle(slow_stream).await;
    assert_eq!(next.cursor.position, lag.last_missed + 1);
    drop(slow);

    let mut resumed = Peer::direct(&server, TARGET, bits::RECALL).await;
    let stream = resumed
        .open(subscription(TARGET, None, Some(next.cursor)))
        .await;
    assert_eq!(
        resumed.lifecycle(stream).await.cursor.position,
        next.cursor.position + 1
    );
    drop(resumed);
    for _ in 0..3 {
        let mut reader = Peer::direct(&server, TARGET, bits::RECALL).await;
        for _ in 0..4 {
            let stream = reader.open(subscription(TARGET, None, None)).await;
            reader.unsubscribe(stream, None).await;
            reader.next_stream = stream;
            assert_eq!(reader.open(subscription(TARGET, None, None)).await, stream);
            reader.cancel(stream).await;
            reader.next_stream = stream;
        }
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_settled_matches_space_status() {
    let dir = tempfile::tempdir().expect("fixture directory");
    let server = start_with_real_keystore(dir.path()).await;
    create(&server, &[TARGET]).await;
    server.stop().await;
    let root = WriteKey::new(1, 0);
    let obligation = Obligation::new(Stage::Extraction, [1; 16], 1);
    let (generation, db) = recorded_space(dir.path());
    let txn = db.write_txn().expect("failure fixture transaction");
    transition(
        &txn,
        root,
        root,
        ProgressChange::Accept {
            obligations: vec![obligation],
        },
    );
    transition(
        &txn,
        root,
        WriteKey::new(2, 0),
        ProgressChange::Start(obligation),
    );
    transition(
        &txn,
        root,
        WriteKey::new(3, 0),
        ProgressChange::Fail {
            obligation,
            cause: FailureCause::RetryExhausted,
        },
    );
    txn.commit().expect("commit failed attempt");
    drop(db);

    let server = start_with_real_keystore(dir.path()).await;
    let mut reader = Peer::direct(&server, TARGET, bits::RECALL).await;
    let mut events = Peer::direct(&server, TARGET, bits::RECALL).await;
    let cursor = SubscriptionCursor {
        generation,
        position: 0,
    };
    let stream = events.open(subscription(TARGET, None, Some(cursor))).await;
    let failure = read_attempt(&mut events, stream, cursor, 0, LifecycleState::Accepted).await;
    let LifecycleState::Failed { stage, cause } = failure.state else {
        panic!("expected typed failed terminal, got {failure:?}");
    };
    assert_eq!(stage, LifecycleStage::Extraction);
    assert_eq!(cause, brain_protocol::LifecycleFailureCause::RetryExhausted);
    let status = reader.status(None).await;
    // A terminal failure is settled with its failure; it is reported, not pending.
    assert!(status.settled);
    assert_eq!(status.accepted_write_lsn, failure.write_lsn);
    assert_eq!(status.settled_through_lsn, failure.write_lsn);
    assert_eq!(status.extraction_pending, 0);
    assert_eq!(status.failed_writes, 1);
    let detail = SpaceStatusFailure {
        write_lsn: failure.write_lsn,
        member: failure.member,
        stage,
        cause,
        at_unix_nanos: None,
        memory_id: None,
    };
    assert_failure_details(&status, &detail);
    // A failed extraction records each stage that depends on it queued and
    // skipped, after the failure itself.
    for stage in [
        LifecycleStage::EntityResolution,
        LifecycleStage::StatementIndexing,
        LifecycleStage::LexicalPublication,
        LifecycleStage::StatementVectors,
    ] {
        let queued = events.lifecycle(stream).await;
        let LifecycleState::Queued { obligation } = queued.state else {
            panic!("expected queued {stage:?}, got {queued:?}");
        };
        assert_eq!(obligation.stage, stage);
        let skipped = events.lifecycle(stream).await;
        assert_eq!(skipped.state, LifecycleState::Skipped { obligation });
    }
    // Nothing is left in flight: the attempt halts once, naming its failure.
    let halted = events.lifecycle(stream).await;
    assert_eq!(halted.state, LifecycleState::Halted { stage, cause });
    assert_eq!(
        (halted.write_lsn, halted.member, halted.attempt),
        (failure.write_lsn, failure.member, 0)
    );
    let failed_through = halted.cursor;
    events.quiet().await;
    events.unsubscribe(stream, Some(failed_through)).await;
    drop((reader, events));
    server.stop().await;

    let (_, db) = recorded_space(dir.path());
    let txn = db.write_txn().expect("repair fixture transaction");
    let extraction = Obligation::new(Stage::Extraction, [1; 16], 2);
    let lexical = Obligation::new(Stage::LexicalPublication, [2; 16], 3);
    let vectors = Obligation::new(Stage::StatementVectors, [3; 16], 4);
    transition(
        &txn,
        root,
        WriteKey::new(4, 0),
        ProgressChange::Repair {
            obligations: vec![extraction],
        },
    );
    for (start, obligation, successors) in [
        (5, extraction, vec![lexical]),
        (7, lexical, vec![vectors]),
        (9, vectors, vec![]),
    ] {
        transition(
            &txn,
            root,
            WriteKey::new(start, 0),
            ProgressChange::Start(obligation),
        );
        transition(
            &txn,
            root,
            WriteKey::new(start + 1, 0),
            ProgressChange::Complete {
                obligation,
                count: 3,
                extracted: None,
                successors,
            },
        );
    }
    txn.commit().expect("commit repaired attempt");
    drop(db);

    let server = start_with_real_keystore(dir.path()).await;
    let mut reader = Peer::direct(&server, TARGET, bits::RECALL).await;
    let mut events = Peer::direct(&server, TARGET, bits::RECALL).await;
    let stream = events
        .open(subscription(TARGET, None, Some(failed_through)))
        .await;
    let settled = read_attempt(
        &mut events,
        stream,
        failed_through,
        1,
        LifecycleState::RepairStarted,
    )
    .await;
    assert_eq!(settled.state, LifecycleState::Settled);
    assert_eq!(settled.write_lsn, failure.write_lsn);
    let status = reader.status(None).await;
    assert!(status.settled);
    assert_eq!(status.accepted_write_lsn, settled.write_lsn);
    assert_eq!(status.settled_through_lsn, settled.write_lsn);
    assert_eq!(status.extraction_pending, 0);
    assert_eq!(status.failed_writes, 0);
    assert_eq!(status.first_failure, None);
    assert_eq!(status.latest_failure, None);
    events.quiet().await;
    events.unsubscribe(stream, Some(settled.cursor)).await;
    drop((reader, events));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_status_reports_failure_time_and_memory_id() {
    const FAILED_AT: u64 = 1_766_000_000_000_000_123;
    const MEMORY_ID: u128 = 1 << 64;
    let write_memories =
        redb::TableDefinition::<(u64, u32), [u8; 16]>::new("__space_settlement_write_memories");
    let memory_writes =
        redb::TableDefinition::<[u8; 16], (u64, u32)>::new("__space_settlement_memory_writes");
    let pipelines = redb::TableDefinition::<(u64, u32), &[u8]>::new("__settlement_pipelines");
    let dir = tempfile::tempdir().expect("fixture directory");
    let server = start_with_real_keystore(dir.path()).await;
    create(&server, &[TARGET]).await;
    server.stop().await;
    let root = WriteKey::new(1, 0);
    let root_key = (root.lsn(), root.member());
    let obligation = Obligation::new(Stage::Extraction, [1; 16], 1);
    let (_, db) = recorded_space(dir.path());
    let txn = db.write_txn().expect("failure fixture transaction");
    transition(
        &txn,
        root,
        root,
        ProgressChange::Accept {
            obligations: vec![obligation],
        },
    );
    transition(
        &txn,
        root,
        WriteKey::new(2, 0),
        ProgressChange::Start(obligation),
    );
    apply_transition(
        &txn,
        Transition::new(
            brain_metadata::OperationKey::wal_member(WriteKey::new(3, 0)),
            root,
            ProgressChange::Fail {
                obligation,
                cause: FailureCause::RetryExhausted,
            },
        )
        .with_event_time(FAILED_AT),
    )
    .expect("persist timed failure");
    txn.open_table(write_memories)
        .expect("open write identities")
        .insert(root_key, MEMORY_ID.to_be_bytes())
        .expect("seed write identity");
    txn.open_table(memory_writes)
        .expect("open memory identities")
        .insert(MEMORY_ID.to_be_bytes(), root_key)
        .expect("seed reverse identity");
    txn.commit().expect("commit failed attempt");
    drop(db);

    let server = start_with_real_keystore(dir.path()).await;
    let mut reader = Peer::direct(&server, TARGET, bits::RECALL).await;
    let status = reader.status(None).await;
    assert_eq!(status.failed_writes, 1);
    assert!(
        status.settled,
        "a terminal failure does not hold the watermark"
    );
    let detail = SpaceStatusFailure {
        write_lsn: root.lsn(),
        member: root.member(),
        stage: LifecycleStage::Extraction,
        cause: brain_protocol::LifecycleFailureCause::RetryExhausted,
        at_unix_nanos: Some(FAILED_AT),
        memory_id: Some(MEMORY_ID),
    };
    assert_failure_details(&status, &detail);
    drop(reader);
    server.stop().await;

    let (_, db) = recorded_space(dir.path());
    let txn = db.write_txn().expect("forget fixture transaction");
    brain_metadata::remove_memory_write_identity(&txn, MEMORY_ID.into())
        .expect("remove forgotten memory identity");
    txn.commit().expect("commit forgotten memory identity");
    drop(db);

    let server = start_with_real_keystore(dir.path()).await;
    let mut reader = Peer::direct(&server, TARGET, bits::RECALL).await;
    assert_failure_details(
        &reader.status(None).await,
        &SpaceStatusFailure {
            memory_id: None,
            ..detail.clone()
        },
    );
    drop(reader);
    server.stop().await;

    let (_, db) = recorded_space(dir.path());
    let txn = db
        .write_txn()
        .expect("missing pipeline fixture transaction");
    txn.open_table(write_memories)
        .expect("open write identities")
        .insert(root_key, MEMORY_ID.to_be_bytes())
        .expect("restore write identity");
    txn.open_table(memory_writes)
        .expect("open memory identities")
        .insert(MEMORY_ID.to_be_bytes(), root_key)
        .expect("restore reverse identity");
    txn.open_table(pipelines)
        .expect("open pipelines")
        .remove(root_key)
        .expect("remove pipeline")
        .expect("failed pipeline exists");
    txn.commit().expect("commit missing pipeline");
    drop(db);

    let server = start_with_real_keystore(dir.path()).await;
    let mut reader = Peer::direct(&server, TARGET, bits::RECALL).await;
    assert_failure_details(
        &reader.status(None).await,
        &SpaceStatusFailure {
            at_unix_nanos: None,
            ..detail
        },
    );
    drop(reader);
    server.stop().await;
}

fn assert_failure_details(status: &SpaceStatusResponse, expected: &SpaceStatusFailure) {
    assert_eq!(status.first_failure.as_ref(), Some(expected));
    assert_eq!(status.latest_failure.as_ref(), Some(expected));
}

async fn read_attempt(
    reader: &mut Peer,
    stream: u32,
    after: SubscriptionCursor,
    attempt: u64,
    initial: LifecycleState,
) -> LifecycleEvent {
    let mut position = after.position;
    let mut next = async || {
        let event = reader.lifecycle(stream).await;
        position += 1;
        assert_eq!(event.cursor.generation, after.generation);
        assert_eq!(event.cursor.position, position);
        assert_eq!(
            (event.write_lsn, event.member, event.attempt),
            (1, 0, attempt)
        );
        event
    };
    assert_eq!(next().await.state, initial);
    let stages = if attempt == 0 {
        &[LifecycleStage::Extraction][..]
    } else {
        &[
            LifecycleStage::Extraction,
            LifecycleStage::LexicalPublication,
            LifecycleStage::StatementVectors,
        ]
    };
    for &stage in stages {
        let LifecycleState::Queued { obligation } = next().await.state else {
            panic!("expected queued {stage:?}");
        };
        assert_eq!(obligation.stage, stage);
        assert_eq!(next().await.state, LifecycleState::Started { obligation });
        if attempt == 0 {
            break;
        }
        assert_eq!(
            next().await.state,
            LifecycleState::Completed {
                obligation,
                count: 3,
                extracted: None,
            }
        );
    }
    next().await
}
