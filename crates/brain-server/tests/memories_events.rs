//! Exact-space memory lifecycle notices over native TCP.

#![cfg(target_os = "linux")]

use std::time::Duration;

use brain_core::MemoryId;
use brain_metadata::api_keys::bits;
use brain_metadata::{
    append_history, apply_transition, extraction_queue_remove, read_status, HistoryChange,
    HistoryEvent, HistoryRetention, MetadataDb, Obligation, ProgressChange, Stage, Transition,
    WriteKey,
};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::ops::memory::{
    MemoryHistoryKind, MemoryHistoryRequest, MemorySupersedeRequest,
};
use brain_protocol::{
    Frame, LifecycleState, Opcode, ReextractOutcome, ReextractRequest, RequestBody, ResponseBody,
    RestoreOutcome, RestoreRequest, SubscribeRequest, SubscriptionCursor, SubscriptionFilter,
    SubscriptionJournalEvent,
};
use brain_server::config;

use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::time::timeout;

mod support_derived;
mod support_harness;

use support_derived::{active_records, read_one_frame, Client, Space, Subscription, FLAG_EOS};
use support_harness::{
    is_subscription_opener, operation_frame_body, operation_payload, start_with_real_keystore,
    start_with_real_keystore_drain_disabled, Server,
};

const SPACE: Space = Space::new("test", "memory-events");
const SUBJECT: &str = "owner";
const DEADLINE: Duration = Duration::from_secs(30);
const JOURNAL_RETENTION: u64 = 1024;

struct Subscriber {
    stream: TcpStream,
    memory: Option<u128>,
}

impl Subscriber {
    async fn send(&mut self, stream: u32, body: RequestBody) {
        let opcode = body.opcode();
        let payload = if brain_protocol::carries_envelope(opcode) {
            operation_payload(&body, None)
        } else {
            body.encode()
        };
        self.stream
            .write_all(&Frame::new(opcode.as_u16(), FLAG_EOS, stream, payload).encode())
            .await
            .expect("send subscription frame");
    }

    async fn open(
        server: &Server,
        cursor: Option<SubscriptionCursor>,
        memory: Option<u128>,
    ) -> Self {
        let token = server.mint_with_may_act(
            "svc",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | bits::RECALL,
            vec![SPACE.namespace.into()],
        );
        let mut peer = Self {
            stream: TcpStream::connect(server.data_plane_addr)
                .await
                .expect("connect subscriber"),
            memory,
        };
        peer.send(
            0,
            RequestBody::Hello(HelloPayload {
                client_id: "memory-events-test".into(),
                protocol_version: brain_protocol::PROTOCOL_VERSION,
                capabilities: HelloCapabilities { streaming: true },
            }),
        )
        .await;
        assert_eq!(
            read_one_frame(&mut peer.stream).await.header.opcode_u16(),
            Opcode::Welcome.as_u16()
        );
        peer.send(
            0,
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(token),
            }),
        )
        .await;
        assert_eq!(
            read_one_frame(&mut peer.stream).await.header.opcode_u16(),
            Opcode::AuthOk.as_u16()
        );

        peer.send(
            1,
            RequestBody::Subscribe(SubscribeRequest {
                filter: SubscriptionFilter {
                    session_filter: None,
                    kinds: Some(Vec::new()),
                    similar_to: None,
                    spaces: Some(vec![SPACE.id()]),
                    memory_ids: memory.map(|id| vec![id]),
                },
                include_history: false,
                from_cursor: cursor,
                max_inflight: 32,
                act_as: SPACE.act_as(SUBJECT).map(|mut caller| {
                    caller.grant = bits::RECALL;
                    caller
                }),
            }),
        )
        .await;
        let frame = read_one_frame(&mut peer.stream).await;
        assert_eq!(frame.header.stream_id_u32(), 1);
        assert!(
            is_subscription_opener(&frame),
            "subscription opener: {:?}",
            frame.header
        );
        peer
    }

    /// The next journal event. An empty kind list imposes no kind filter, so
    /// the stream also carries the space's business events, interleaved with
    /// the journal in no fixed order; those have no journal entry and are
    /// passed over, after checking they respect the memory filter.
    async fn event(&mut self) -> SubscriptionJournalEvent {
        let event = loop {
            let frame = read_one_frame(&mut self.stream).await;
            assert_eq!(frame.header.stream_id_u32(), 1);
            assert_eq!(frame.header.flags_u8() & FLAG_EOS, 0);
            assert_eq!(frame.header.opcode_u16(), Opcode::SubscribeEvent.as_u16());
            let body = ResponseBody::decode(Opcode::SubscribeEvent, operation_frame_body(&frame))
                .expect("decode subscription event");
            let ResponseBody::SubscribeEvent(event) = body else {
                panic!("expected subscription event, got {body:?}");
            };
            if event.journal.is_some() {
                break event;
            }
            assert_ne!(
                event.event_type,
                brain_protocol::EventType::Lagged,
                "lag notices are journal events"
            );
            if let Some(memory) = self.memory {
                assert_eq!(
                    event.memory_id,
                    Some(memory),
                    "business event outside the filter"
                );
            }
        };
        let journal = *event.journal.expect("journal event");
        let memory_id = match journal {
            SubscriptionJournalEvent::Lifecycle(event) => event.memory_id,
            SubscriptionJournalEvent::Superseded(event) => Some(event.memory_id),
            SubscriptionJournalEvent::Forgotten(event) => Some(event.memory_id),
            SubscriptionJournalEvent::Restored(event) => Some(event.memory_id),
            SubscriptionJournalEvent::Lagged(_) => None,
            SubscriptionJournalEvent::LiveLagged(_) => None,
        };
        assert_eq!(event.memory_id, memory_id);
        if let Some(memory) = self.memory {
            if !matches!(journal, SubscriptionJournalEvent::Lagged(_)) {
                assert_eq!(event.memory_id, Some(memory));
            }
        }
        journal
    }

    async fn notice(
        &mut self,
        expected: impl Fn(SubscriptionJournalEvent) -> bool,
    ) -> SubscriptionJournalEvent {
        timeout(DEADLINE, async {
            loop {
                let event = self.event().await;
                assert!(
                    !matches!(event, SubscriptionJournalEvent::Lagged(_)),
                    "unexpected journal gap: {event:?}"
                );
                if expected(event) {
                    return event;
                }
            }
        })
        .await
        .expect("expected journal notice before deadline")
    }

    async fn history_notice(&mut self) -> brain_protocol::LifecycleEvent {
        let event = self
            .notice(|event| {
                matches!(
                    event,
                    SubscriptionJournalEvent::Lifecycle(brain_protocol::LifecycleEvent {
                        state: LifecycleState::HistoryChanged { .. },
                        ..
                    })
                )
            })
            .await;
        let SubscriptionJournalEvent::Lifecycle(event) = event else {
            panic!("expected history lifecycle notice, got {event:?}");
        };
        event
    }
}

async fn create_space(server: &Server) -> Client {
    let mut writer = Client::connect(server, &[SPACE.namespace]).await;
    writer.create_space(SPACE, SUBJECT).await;
    writer
}

async fn history(writer: &mut Client, memory_id: u128) -> Vec<MemoryHistoryKind> {
    let (_, body) = writer
        .call(RequestBody::MemoryHistory(MemoryHistoryRequest {
            memory_id,
            limit: 10,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::MemoryHistory(history) = body else {
        panic!("expected memory history, got {body:?}");
    };
    history
        .items
        .into_iter()
        .map(|entry| entry.change)
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_events_filtered_resume_and_lifecycle() {
    timeout(DEADLINE, async {
        let data = tempfile::tempdir().expect("fixture directory");
        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let mut writer = create_space(&server).await;
        let old = writer
            .encode(SPACE, SUBJECT, "The museum opens on Monday.")
            .await
            .memory_id;
        let watched = writer
            .encode(SPACE, SUBJECT, "The cafe opens on Friday.")
            .await
            .memory_id;
        let mut subscriber = Subscriber::open(&server, None, Some(watched)).await;

        writer.forget(SPACE, SUBJECT, watched).await;
        let SubscriptionJournalEvent::Forgotten(forgotten) = subscriber
            .notice(|event| matches!(event, SubscriptionJournalEvent::Forgotten(_)))
            .await
        else {
            panic!("expected the watched memory's forget notice");
        };
        drop(subscriber);

        let (_, body) = writer
            .call(RequestBody::MemorySupersede(MemorySupersedeRequest {
                memory_id: old,
                text: "The museum now opens on Tuesday.".into(),
                source_context: None,
                session_id: 0,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::MemorySupersede(replacement) = body else {
            panic!("expected supersede response, got {body:?}");
        };
        assert_eq!(replacement.superseded_id, old);

        let (_, body) = writer
            .call(RequestBody::Restore(RestoreRequest {
                memory_id: watched,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::Restore(restored) = body else {
            panic!("expected restore response, got {body:?}");
        };
        assert_eq!(
            (restored.memory_id, restored.outcome),
            (watched, RestoreOutcome::Restored)
        );

        let mut resumed = Subscriber::open(&server, Some(forgotten.cursor), Some(watched)).await;
        let event = resumed
            .notice(|event| matches!(event, SubscriptionJournalEvent::Restored(_)))
            .await;
        let SubscriptionJournalEvent::Restored(event) = event else {
            panic!("expected only the watched memory's restore notice, got {event:?}");
        };
        assert_eq!(event.cursor.generation, forgotten.cursor.generation);
        assert!(event.cursor.position > forgotten.cursor.position + 1);

        let mut other = Subscriber::open(&server, Some(forgotten.cursor), Some(old)).await;
        let event = other
            .notice(|event| matches!(event, SubscriptionJournalEvent::Superseded(_)))
            .await;
        let SubscriptionJournalEvent::Superseded(event) = event else {
            panic!("expected the old memory's supersede notice, got {event:?}");
        };
        assert_eq!(event.superseded_by, replacement.memory_id);

        drop((resumed, other, writer));
        server.stop().await;
    })
    .await
    .expect("filtered lifecycle scenario deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_events_reextract_notice() {
    timeout(DEADLINE, async {
        let data = tempfile::tempdir().expect("fixture directory");
        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let mut writer = create_space(&server).await;
        let memory = writer
            .encode(SPACE, SUBJECT, "The station has a blue clock.")
            .await;
        drop(writer);
        server.stop().await;

        let (_, path) = active_records(data.path(), SPACE, None);
        let db = MetadataDb::open(path).expect("open stopped space records");
        let id = MemoryId::from_raw(memory.memory_id);
        let root = WriteKey::for_memory(&db.read_txn().expect("read fixture"), id)
            .expect("resolve write identity")
            .expect("the encoded memory has an admitted write");
        let txn = db.write_txn().expect("fixture transaction");
        apply_transition(
            &txn,
            Transition::new(
                brain_metadata::OperationKey::wal_member(WriteKey::new(root.lsn(), u32::MAX)),
                root,
                ProgressChange::Skip(Obligation::new(
                    Stage::Extraction,
                    id.to_be_bytes(),
                    root.lsn(),
                )),
            )
            .with_event_time(memory.ingested_at),
        )
        .expect("settle extraction as skipped");
        extraction_queue_remove(&txn, id).expect("remove skipped extraction from queue");
        txn.commit().expect("commit skipped extraction fixture");
        drop(db);

        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let mut subscriber = Subscriber::open(&server, None, Some(memory.memory_id)).await;
        let mut writer = Client::connect(&server, &[SPACE.namespace]).await;
        let (_, body) = writer
            .call(RequestBody::Reextract(ReextractRequest {
                memory_id: memory.memory_id,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::Reextract(retry) = body else {
            panic!("expected re-extract response, got {body:?}");
        };
        assert_eq!(
            (retry.memory_id, retry.outcome),
            (memory.memory_id, ReextractOutcome::Queued)
        );
        assert!(retry.write_lsn > memory.lsn);

        let event = subscriber.history_notice().await;
        assert_eq!(event.write_lsn, retry.write_lsn);
        assert_eq!(event.state, LifecycleState::HistoryChanged { ordinal: 0 });
        assert!(history(&mut writer, memory.memory_id)
            .await
            .contains(&MemoryHistoryKind::Reextracted));

        drop((writer, subscriber));
        server.stop().await;
    })
    .await
    .expect("re-extract scenario deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_events_overflow_refetch() {
    timeout(DEADLINE, async {
        let data = tempfile::tempdir().expect("fixture directory");
        let server = start_with_real_keystore(data.path()).await;
        // No provider credential is registered, so an extracting space would
        // fail its write's extraction; this space derives nothing and settles.
        let mut writer = Client::connect(&server, &[SPACE.namespace]).await;
        writer
            .create_space_extracting(SPACE, SUBJECT, brain_protocol::ExtractionMode::Disabled)
            .await;
        let mut settlement = Subscription::open(&server, SPACE).await;
        let memory = writer
            .encode(SPACE, SUBJECT, "The library lends maps.")
            .await;
        settlement.wait_for_settlement(memory.lsn).await;
        drop((writer, settlement));
        server.stop().await;

        let (identity, path) = active_records(data.path(), SPACE, None);
        let db = MetadataDb::open(&path).expect("open stopped space records");
        let status =
            read_status(&db.read_txn().expect("read journal status")).expect("journal status");
        assert_eq!(status.settled_through_lsn(), memory.lsn);
        assert!(status.settled());
        let previous_tail = status.event_tail();
        let txn = db.write_txn().expect("fixture transaction");
        let record = HistoryEvent {
            change: HistoryChange::Reextracted,
            by_memory: None,
            actor: None,
        };
        let id = MemoryId::from_raw(memory.memory_id);
        let at = memory.ingested_at;
        let records = vec![record; (JOURNAL_RETENTION + 1) as usize];
        for _ in 0..2 {
            append_history(
                &txn,
                id,
                at,
                memory.lsn + 1,
                &records,
                HistoryRetention::DEFAULT,
            )
            .expect("apply or replay overflow record");
        }
        txn.commit().expect("commit fixture");
        drop(db);

        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let cursor = SubscriptionCursor {
            generation: *identity.generation().as_bytes(),
            position: 0,
        };
        let mut subscriber = Subscriber::open(&server, Some(cursor), Some(memory.memory_id)).await;
        let event = subscriber.event().await;
        let SubscriptionJournalEvent::Lagged(gap) = event else {
            panic!("expected journal overflow, got {event:?}");
        };
        assert_eq!(gap.first_missed, 1);
        assert_eq!(gap.last_missed, previous_tail + 1);
        assert_eq!(gap.cursor.generation, cursor.generation);
        assert_eq!(gap.cursor.position, gap.last_missed);

        let mut reader = Client::connect(&server, &[SPACE.namespace]).await;
        assert!(history(&mut reader, memory.memory_id)
            .await
            .contains(&MemoryHistoryKind::Reextracted));

        let mut delivered = gap.cursor;
        for ordinal in 1..=JOURNAL_RETENTION {
            let event = subscriber.event().await;
            let SubscriptionJournalEvent::Lifecycle(event) = event else {
                panic!("expected retained history notice, got {event:?}");
            };
            assert_eq!(event.memory_id, Some(memory.memory_id));
            assert_eq!(event.write_lsn, memory.lsn + 1);
            assert_eq!(event.cursor.generation, delivered.generation);
            assert_eq!(event.cursor.position, delivered.position + 1);
            assert_eq!(
                event.state,
                LifecycleState::HistoryChanged {
                    ordinal: ordinal as u16
                },
            );
            delivered = event.cursor;
        }
        assert_eq!(delivered.position, previous_tail + JOURNAL_RETENTION + 1);
        drop((reader, subscriber));
        server.stop().await;

        let db = MetadataDb::open(path).expect("open space records after replay");
        let status = read_status(&db.read_txn().expect("read final journal status"))
            .expect("final journal status");
        assert_eq!(status.event_tail(), delivered.position);
    })
    .await
    .expect("overflow and refetch scenario deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_events_unfiltered_unknown_memory() {
    timeout(DEADLINE, async {
        let data = tempfile::tempdir().expect("fixture directory");
        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        drop(create_space(&server).await);
        server.stop().await;

        let (identity, path) = active_records(data.path(), SPACE, None);
        let db = MetadataDb::open(path).expect("open stopped space records");
        let cursor = SubscriptionCursor {
            generation: *identity.generation().as_bytes(),
            position: read_status(&db.read_txn().expect("read journal status"))
                .expect("journal status")
                .event_tail(),
        };
        let txn = db.write_txn().expect("fixture transaction");
        let write = WriteKey::new(1, 0);
        apply_transition(
            &txn,
            Transition::new(
                brain_metadata::OperationKey::wal_member(write),
                write,
                ProgressChange::Accept {
                    obligations: vec![Obligation::new(Stage::Extraction, [2; 16], write.lsn())],
                },
            ),
        )
        .expect("accept pipeline write without a memory mapping");
        txn.commit().expect("commit pipeline fixture");
        drop(db);

        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let mut subscriber = Subscriber::open(&server, Some(cursor), None).await;
        let event = subscriber.event().await;
        let SubscriptionJournalEvent::Lifecycle(event) = event else {
            panic!("expected pipeline lifecycle notice, got {event:?}");
        };
        assert_eq!(event.state, LifecycleState::Accepted);
        assert_eq!(event.memory_id, None);
        assert_eq!(event.write_lsn, write.lsn());
        assert_eq!(event.cursor.generation, cursor.generation);
        assert_eq!(event.cursor.position, cursor.position + 1);

        drop(subscriber);
        server.stop().await;
    })
    .await
    .expect("unfiltered pipeline scenario deadline");
}
