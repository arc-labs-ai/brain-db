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
use redb::ReadableTable;

use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::time::timeout;

mod support_compose;
mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;
mod support_occurrence;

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
    support_harness::install_multi_namespace_bounds();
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
    support_harness::install_multi_namespace_bounds();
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
    support_harness::install_multi_namespace_bounds();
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
    support_harness::install_multi_namespace_bounds();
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

async fn event_page(
    client: &mut Client,
    request: RequestBody,
) -> (
    Vec<brain_protocol::ops::memory::EventPageValueWire>,
    Option<serde_bytes::ByteBuf>,
) {
    use brain_protocol::ops::memory::EventResultWire;

    let (opcode, body) = client.call(request).await;
    let ResponseBody::Recall(response) = body else {
        panic!("expected native event reply: {body:?}");
    };
    assert_eq!(opcode, Opcode::RecallResp.as_u16());
    assert!(response.is_final);
    assert!(response.memories.is_empty() && response.claims.is_empty());
    assert!(response.cell.is_none() && response.claims_next_cursor.is_empty());
    let Some(EventResultWire::CompletePage {
        values,
        next_cursor,
    }) = response.event_result
    else {
        panic!(
            "expected a complete event page: {:?}",
            response.event_result
        );
    };
    (values, next_cursor)
}

async fn event_refusal(
    client: &mut Client,
    request: RequestBody,
    code: brain_protocol::ErrorCodeWire,
) {
    let (opcode, body) = client.call(request).await;
    let ResponseBody::Error(error) = body else {
        panic!("expected native event refusal {code:?}, got {body:?}");
    };
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert_eq!(error.code, code, "{error:?}");
    assert!(error.details.is_none(), "{error:?}");
}

fn seed_event_fanout(
    data: &std::path::Path,
    space: Space,
    memory: MemoryId,
    text: &str,
    actor: brain_core::EntityId,
) {
    use brain_core::nodes::{
        EventContribution, EventId, EventIdentity, EventParticipant, EventRecord, EventRole,
        EventSourceKey, EventTime, EventTimes, UnresolvedEventTimeReason,
    };
    use brain_core::truth::claim::WriterChannel;
    use brain_metadata::space_stats::OpenStatementRows;
    use brain_metadata::{
        event_postings, publish_event, EventLookup, EventPostingStart, EventProjection,
    };

    let (identity, records) = active_records(data, space, None);
    let db = MetadataDb::open(records).expect("stopped generation");
    let seed = {
        let read = db.read_txn().expect("read seed event");
        let page = event_postings(
            &read,
            &EventLookup::Source(memory),
            EventProjection::Event,
            None,
            EventPostingStart::First,
            2,
        )
        .expect("seed posting");
        assert_eq!(page.postings.len(), 1);
        page.postings.into_iter().next().expect("seed event")
    };
    let span = seed.witness().check(text).expect("source span");
    let txn = db.write_txn().expect("event fixture transaction");
    let scope = txn
        .open_statement_rows()
        .expect("facts")
        .get(seed.fact_id().to_bytes())
        .expect("read fact")
        .expect("seed fact")
        .value()
        .scope();
    // Each posting needs a current fact, posting and source check in addition to its pull work.
    // This fan-out exceeds the native scan grant without requiring thousands of encoded memories.
    for candidate in 0..1_024 {
        let source = EventSourceKey::new(span, 2, candidate);
        let event = EventRecord::new(
            EventIdentity::Canonical(EventId::from_source(identity.generation(), source)),
            None,
            seed.predicate(),
            EventTimes::new(
                EventTime::Unresolved {
                    reason: UnresolvedEventTimeReason::Absent,
                },
                None,
                seed.recorded_at_unix_nanos(),
            ),
            vec![EventParticipant::new(actor, EventRole::Actor)],
            vec![EventContribution::new(
                source,
                WriterChannel::first_party(0).source_group(),
                seed.fact_id(),
            )],
        )
        .expect("fixture event");
        publish_event(&txn, scope, &event).expect("event posting");
    }
    txn.commit().expect("seal event fan-out");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_event_continuations_keep_existing_scope_and_errors() {
    use brain_protocol::ops::memory::{
        EventIncompleteReasonWire, EventOperandWire, EventOperatorWire, EventProjectionWire,
        EventResultWire,
    };
    use brain_protocol::{ErrorCodeWire, SpaceDeleteRequest, TxnAbortRequest, TxnBeginRequest};

    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated event storage");
    let (provider, script) = support_occurrence::provider().await;
    // Leave time for a local publish and transaction round trips before an idle expiry.
    let idle = Duration::from_secs(5);
    let space = support_occurrence::SPACE;
    let sibling = support_occurrence::SIBLING;
    let subject = support_occurrence::SUBJECT;
    let (seed_server, mut seed_writer) = support_occurrence::boot(data.path(), &provider).await;
    support_occurrence::create(&seed_server, &mut seed_writer, sibling).await;
    let mut notices = Subscription::open(&seed_server, sibling).await;
    let seed_actor = "T. Tan";
    let seed_text = "T. Tan recorded a sample.";
    let seed = support_occurrence::write(
        &mut seed_writer,
        &mut notices,
        &script,
        sibling,
        seed_text,
        vec![support_occurrence::fact(seed_text, seed_actor, "a sample")],
    )
    .await;
    let seed_actor = support_occurrence::entity(&mut seed_writer, sibling, seed_actor).await;
    drop(notices);
    drop(seed_writer);
    seed_server.stop().await;
    seed_event_fanout(data.path(), sibling, seed, seed_text, seed_actor);

    let embed =
        support_harness::KeywordDispatcher::new(&[("unmatched-embedding-token", 0)], [0x34; 16]);
    let server = support_compose::start(data.path(), space.namespace, &provider, embed, |spawn| {
        spawn.with_event_cursor_idle(idle)
    })
    .await;
    let mut writer = Client::connect(&server, &[space.namespace]).await;
    support_occurrence::create(&server, &mut writer, space).await;
    let mut subscription = Subscription::open(&server, space).await;
    let actor = "L. Lin";
    let write = |sequence| {
        let value = format!("entry {sequence}");
        let text = format!("{actor} recorded {value}.");
        let fact = support_occurrence::fact(&text, actor, &value);
        (text, vec![fact])
    };
    for sequence in 0..3 {
        let (text, facts) = write(sequence);
        support_occurrence::write(&mut writer, &mut subscription, &script, space, &text, facts)
            .await;
    }
    let actor_id = support_occurrence::entity(&mut writer, space, actor).await;
    let operand = EventOperandWire::new([actor_id], []).expect("participant filter");
    let projection = EventProjectionWire::EventId {};
    let request = |target: Space, operator, txn_id| {
        RequestBody::Recall(brain_protocol::RecallRequest {
            act_as: target.act_as(subject),
            event_operator: Some(operator),
            txn_id,
            ..support_exchange::request("", 1)
        })
    };
    let list = |target, page_size, cursor, txn_id| {
        request(
            target,
            EventOperatorWire::List {
                operand: operand.clone(),
                projection,
                page_size: Some(page_size),
                cursor,
            },
            txn_id,
        )
    };

    let (baseline, cursor) = event_page(&mut writer, list(space, 4, None, None)).await;
    assert_eq!(baseline.len(), 3);
    assert!(cursor.is_none());
    let (empty, cursor) = event_page(&mut writer, list(sibling, 1, None, None)).await;
    assert!(empty.is_empty() && cursor.is_none());

    let budget_operand = EventOperandWire::new([seed_actor], []).expect("fan-out operand");
    let budget_count = request(
        sibling,
        EventOperatorWire::CountDistinct {
            operand: budget_operand,
            projection,
        },
        None,
    );
    let (_, ResponseBody::Recall(stopped)) = writer.call(budget_count).await else {
        panic!("expected native incomplete count frame");
    };
    assert_eq!(
        stopped.event_result,
        Some(EventResultWire::Incomplete {
            reason: EventIncompleteReasonWire::WorkBudgetExhausted,
        })
    );
    let (first, cursor) = event_page(&mut writer, list(space, 1, None, None)).await;
    let cursor = cursor.expect("first position");
    event_refusal(
        &mut writer,
        list(sibling, 4, Some(cursor.clone()), None),
        ErrorCodeWire::InvalidArgument,
    )
    .await;
    let (text, facts) = write(3);
    support_occurrence::write(&mut writer, &mut subscription, &script, space, &text, facts).await;
    let (tail, done) = event_page(&mut writer, list(space, 4, Some(cursor.clone()), None)).await;
    assert!(done.is_none());
    assert_eq!([first, tail].concat(), baseline);
    event_refusal(
        &mut writer,
        list(space, 4, Some(cursor), None),
        ErrorCodeWire::InvalidArgument,
    )
    .await;

    let count = request(
        space,
        EventOperatorWire::CountDistinct {
            operand: operand.clone(),
            projection,
        },
        None,
    );
    let (_, ResponseBody::Recall(answer)) = writer.call(count).await else {
        panic!("expected complete count");
    };
    assert!(matches!(
        answer.event_result,
        Some(EventResultWire::CompleteCount { total: 4, .. })
    ));

    let (_, cursor) = event_page(&mut writer, list(space, 1, None, None)).await;
    let changed = request(
        space,
        EventOperatorWire::List {
            operand: EventOperandWire::new([], []).expect("unfiltered events"),
            projection,
            page_size: Some(4),
            cursor,
        },
        None,
    );
    event_refusal(&mut writer, changed, ErrorCodeWire::InvalidArgument).await;

    let (_, cursor) = event_page(&mut writer, list(space, 1, None, None)).await;
    let expired = cursor.expect("idle cursor");
    let expires_at = tokio::time::Instant::now() + idle;

    let txn = *uuid::Uuid::new_v4().as_bytes();
    let (_, begun) = writer
        .call_admitted(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: txn,
            timeout_seconds: 30,
            act_as: space.act_as(subject),
        }))
        .await;
    assert!(matches!(begun, ResponseBody::TxnBegin(_)), "{begun:?}");
    let (_, cursor) = event_page(&mut writer, list(space, 1, None, Some(txn))).await;
    let cursor = cursor.expect("transaction continuation");
    let (_, aborted) = writer
        .call_admitted(RequestBody::TxnAbort(TxnAbortRequest {
            txn_id: txn,
            act_as: space.act_as(subject),
        }))
        .await;
    assert!(matches!(aborted, ResponseBody::TxnAbort(_)), "{aborted:?}");
    event_refusal(
        &mut writer,
        list(space, 4, Some(cursor), Some(txn)),
        ErrorCodeWire::TransactionTimeout,
    )
    .await;

    let credential = server
        .auth_store
        .mint(
            [0; 16],
            [3; 16],
            "event cursor reader".into(),
            [4; 16],
            bits::ACT_AS | bits::STANDARD_SPACE,
            vec![space.namespace.into()],
            1,
        )
        .expect("mint reader");
    let mut revoked = Client::connect_with_token(&server, &credential.secret_bytes).await;
    let (_, cursor) = event_page(&mut revoked, list(space, 1, None, None)).await;
    let cursor = cursor.expect("revoked credential continuation");
    assert!(server
        .auth_store
        .revoke(&credential.key_hash)
        .expect("revoke credential"));
    event_refusal(
        &mut revoked,
        list(space, 4, Some(cursor), None),
        ErrorCodeWire::PermissionDenied,
    )
    .await;

    tokio::time::sleep_until(expires_at).await;
    event_refusal(
        &mut writer,
        list(space, 4, Some(expired), None),
        ErrorCodeWire::InvalidArgument,
    )
    .await;

    let (_, cursor) = event_page(&mut writer, list(space, 1, None, None)).await;
    drop(subscription);
    let (_, deleted) = writer
        .call_admitted(RequestBody::SpaceDelete(SpaceDeleteRequest {
            act_as: space.act_as(subject),
        }))
        .await;
    assert!(
        matches!(deleted, ResponseBody::SpaceDelete(_)),
        "{deleted:?}"
    );
    writer.create_space(space, subject).await;
    event_refusal(
        &mut writer,
        list(space, 4, cursor, None),
        ErrorCodeWire::InvalidArgument,
    )
    .await;
    server.stop().await;
}
