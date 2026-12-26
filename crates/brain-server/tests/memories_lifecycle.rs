#![cfg(target_os = "linux")]

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_metadata::api_keys::{bits, KeyId};
use brain_protocol::envelope::RequestEnvelope;
use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::*;
use brain_server::config;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::time::timeout;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{read_one_frame, Client, Space, FLAG_EOS};
use support_harness::{start_with_real_keystore, Server};

const HOME: Space = Space::new("test", "lifecycle-home");
const FOREIGN: Space = Space::new("test", "lifecycle-foreign");
const OWNER: &str = "owner";
const DEADLINE: Duration = Duration::from_secs(60);
/// A fact between two detected people: it composes into a statement and a
/// `brain:related_to` relation under the space's declared names schema.
const FACT_TEXT: &str = "A. Johnson thanked B. Smith.";

fn caller(space: Space) -> Option<ActAs> {
    space.act_as(OWNER)
}

fn caller_with_grant(space: Space, grant: u32) -> Option<ActAs> {
    caller(space).map(|mut scope| {
        scope.grant = grant;
        scope
    })
}

struct Peer {
    stream: TcpStream,
    next_stream: u32,
    key_id: [u8; 16],
}

impl Peer {
    async fn connect(server: &Server, grant: u32) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let key = server
            .auth_store
            .mint(
                [0; 16],
                [1; 16],
                "svc".into(),
                *uuid::Uuid::now_v7().as_bytes(),
                bits::ACT_AS | grant,
                vec![HOME.namespace.into()],
                now.as_nanos() as u64,
            )
            .expect("mint service principal");
        let mut peer = Self {
            stream: TcpStream::connect(server.data_plane_addr)
                .await
                .expect("connect"),
            next_stream: 1,
            key_id: *KeyId::derive(&key.key_hash).as_bytes(),
        };
        peer.send(
            0,
            RequestBody::Hello(HelloPayload {
                client_id: "memory-lifecycle-test".into(),
                protocol_version: brain_protocol::PROTOCOL_VERSION,
                capabilities: HelloCapabilities { streaming: true },
            }),
            RequestEnvelope::default(),
        )
        .await;
        assert_eq!(
            peer.frame(0).await.header.opcode_u16(),
            Opcode::Welcome.as_u16()
        );
        peer.send(
            0,
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(key.secret_bytes.to_vec()),
            }),
            RequestEnvelope::default(),
        )
        .await;
        assert_eq!(
            peer.frame(0).await.header.opcode_u16(),
            Opcode::AuthOk.as_u16()
        );
        peer
    }

    async fn send(&mut self, stream: u32, request: RequestBody, envelope: RequestEnvelope) {
        let opcode = request.opcode();
        let mut payload = Vec::new();
        if carries_envelope(opcode) {
            envelope.encode_into(&mut payload).expect("encode envelope");
        }
        payload.extend(request.encode());
        self.stream
            .write_all(&Frame::new(opcode.as_u16(), FLAG_EOS, stream, payload).encode())
            .await
            .expect("send native request");
    }

    async fn frame(&mut self, stream: u32) -> Frame {
        let frame = timeout(DEADLINE, read_one_frame(&mut self.stream))
            .await
            .expect("native frame deadline");
        assert_eq!(frame.header.stream_id_u32(), stream);
        frame
    }

    async fn response(&mut self, stream: u32) -> ResponseBody {
        let frame = self.frame(stream).await;
        ResponseBody::decode(
            Opcode::from_u16(frame.header.opcode_u16()).expect("known response opcode"),
            support_harness::operation_frame_body(&frame),
        )
        .expect("decode native response")
    }

    async fn call(&mut self, request: RequestBody, envelope: RequestEnvelope) -> ResponseBody {
        let stream = self.next_stream;
        self.next_stream += 2;
        self.send(stream, request, envelope).await;
        self.response(stream).await
    }

    async fn open_subscription(
        &mut self,
        memory_id: u128,
        from_cursor: Option<SubscriptionCursor>,
    ) -> Frame {
        self.send(
            1,
            RequestBody::Subscribe(SubscribeRequest {
                filter: SubscriptionFilter {
                    session_filter: None,
                    kinds: Some(Vec::new()),
                    similar_to: None,
                    spaces: Some(vec![HOME.id()]),
                    memory_ids: Some(vec![memory_id]),
                },
                include_history: false,
                from_cursor,
                max_inflight: 64,
                act_as: caller_with_grant(HOME, bits::RECALL),
            }),
            RequestEnvelope::default(),
        )
        .await;
        self.frame(1).await
    }

    async fn subscribe(&mut self, memory_id: u128, from_cursor: Option<SubscriptionCursor>) {
        assert!(support_harness::is_subscription_opener(
            &self.open_subscription(memory_id, from_cursor).await
        ));
    }

    async fn event(
        &mut self,
        memory_id: u128,
        kind: EventType,
        matches: impl Fn(&SubscriptionJournalEvent) -> bool,
    ) -> SubscriptionJournalEvent {
        timeout(DEADLINE, async {
            loop {
                let response = self.response(1).await;
                let ResponseBody::SubscribeEvent(event) = response else {
                    panic!("expected event: {response:?}");
                };
                if event.event_type == kind {
                    assert_eq!(event.memory_id, Some(memory_id));
                    // An empty kind list imposes no kind filter: the space's
                    // business events share the stream, in no fixed order
                    // against the journal, and carry no journal entry.
                    let Some(journal) = event.journal else {
                        continue;
                    };
                    if matches(&journal) {
                        return *journal;
                    }
                }
            }
        })
        .await
        .expect("journal event deadline")
    }
}

async fn create_spaces(server: &Server) -> Client {
    let mut client = Client::connect(server, &[HOME.namespace]).await;
    client.create_space(HOME, OWNER).await;
    client.create_space(FOREIGN, OWNER).await;
    client
}

fn history_request(space: Space, memory_id: u128, cursor: Vec<u8>) -> RequestBody {
    RequestBody::MemoryHistory(MemoryHistoryRequest {
        memory_id,
        limit: 2,
        cursor,
        act_as: caller(space),
    })
}

async fn history_page(
    client: &mut Client,
    memory_id: u128,
    cursor: Vec<u8>,
) -> MemoryHistoryResponse {
    let (_, response) = client.call(history_request(HOME, memory_id, cursor)).await;
    let ResponseBody::MemoryHistory(page) = response else {
        panic!("history: {response:?}")
    };
    assert!(page.items.len() <= 2);
    page
}

async fn history(client: &mut Client, memory_id: u128) -> Vec<MemoryHistoryEntry> {
    let mut entries = Vec::new();
    let mut cursor = Vec::new();
    for _ in 0..16 {
        let page = history_page(client, memory_id, cursor.clone()).await;
        entries.extend(page.items);
        if page.next_cursor.is_empty() {
            assert!(entries.windows(2).all(|pair| pair[0].at <= pair[1].at));
            return entries;
        }
        assert_ne!(page.next_cursor, cursor);
        cursor = page.next_cursor;
    }
    panic!("history did not exhaust");
}

async fn get(client: &mut Client, memory_id: u128) -> MemoryGetResponse {
    let (_, response) = client
        .call(RequestBody::MemoryGet(MemoryGetRequest {
            memory_id,
            act_as: caller(HOME),
        }))
        .await;
    let ResponseBody::MemoryGet(row) = response else {
        panic!("detail: {response:?}")
    };
    assert_eq!(row.memory.memory_id, memory_id);
    row
}

fn refusal(response: ResponseBody, code: ErrorCodeWire) -> ErrorResponse {
    let ResponseBody::Error(error) = response else {
        panic!("expected {code:?}: {response:?}")
    };
    assert_eq!(error.code, code, "{error:?}");
    error
}

fn lifecycle_refusal(response: ResponseBody, reason: MemoryLifecycleReason) {
    let error = refusal(response, ErrorCodeWire::TransactionConflict);
    assert_eq!(
        error.details.expect("lifecycle details").lifecycle_reason,
        Some(reason)
    );
}

fn supersede(memory_id: u128) -> RequestBody {
    RequestBody::MemorySupersede(MemorySupersedeRequest {
        memory_id,
        text: "The museum now opens on Tuesday.".into(),
        source_context: Some(support_harness::creator_context(
            "archivist",
            "The museum now opens on Tuesday.",
        )),
        session_id: 0,
        act_as: caller(HOME),
    })
}

fn restore(space: Space, memory_id: u128) -> RequestBody {
    RequestBody::Restore(RestoreRequest {
        memory_id,
        act_as: caller(space),
    })
}

fn reextract(space: Space, memory_id: u128) -> RequestBody {
    RequestBody::Reextract(ReextractRequest {
        memory_id,
        act_as: caller(space),
    })
}

fn keyed(id: u8) -> RequestEnvelope {
    RequestEnvelope {
        idempotency_key: Some([id; 16]),
        ..Default::default()
    }
}

fn replacement(response: ResponseBody) -> MemorySupersedeResponse {
    let ResponseBody::MemorySupersede(answer) = response else {
        panic!("supersede: {response:?}")
    };
    answer
}

async fn recall_ids(client: &mut Client, cue: &str) -> Vec<u128> {
    let (_, response) = client
        .call(RequestBody::Recall(RecallRequest {
            scope: Default::default(),
            trace: false,
            cue_text: cue.into(),
            subject_name: String::new(),
            max_results: 20,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: false,
            txn_id: None,
            act_as: caller(HOME),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }))
        .await;
    let ResponseBody::Recall(recalled) = response else {
        panic!("recall: {response:?}")
    };
    recalled
        .memories
        .into_iter()
        .map(|hit| hit.memory_id)
        .collect()
}

async fn assert_replacement(client: &mut Client, old: u128, answer: &MemorySupersedeResponse) {
    assert_eq!(answer.superseded_id, old);
    assert_ne!(old, answer.memory_id);
    let prior = get(client, old).await;
    assert_eq!(
        prior.memory.lifecycle,
        MemoryLifecycleWire::Superseded {
            superseded_by: answer.memory_id
        }
    );
    assert_eq!(prior.superseded_by, Some(answer.memory_id));
    let row = get(client, answer.memory_id).await;
    assert_eq!(row.supersedes, Some(old));
    assert_eq!(row.lsn, answer.lsn);
    assert_eq!(row.memory.speaker.as_deref(), Some("archivist"));
    assert_eq!(recall_ids(client, "museum opens").await, [answer.memory_id]);
    let entries = history(client, old).await;
    let changed: Vec<_> = entries
        .iter()
        .filter(|entry| entry.change == MemoryHistoryKind::Superseded)
        .collect();
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].by_memory, Some(answer.memory_id));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_supersede_race_replay_and_native_source() {
    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore(data.path()).await;
    let mut client = create_spaces(&server).await;
    let mut first = Peer::connect(&server, bits::STANDARD_SPACE).await;
    let mut second = Peer::connect(&server, bits::STANDARD_SPACE).await;
    let session_id = (1 << 53) + 1;
    let (_, response) = client
        .call(RequestBody::SessionCreate(SessionCreateRequest {
            session_id,
            title: Some("Museum schedule".into()),
            act_as: caller(HOME),
        }))
        .await;
    assert!(matches!(response, ResponseBody::SessionCreate(session) if session.created));
    let request_id = ClientRequestId::try_from("opaque/initial".to_owned()).unwrap();
    let response = first
        .call(
            RequestBody::Encode(EncodeRequest {
                text: "The museum opens on Monday.".into(),
                source_context: None,
                session_id,
                txn_id: None,
                act_as: caller(HOME),
                wait: WaitMode::Ack,
                allow_duplicates: false,
            }),
            RequestEnvelope {
                client_request_id: Some(request_id.clone()),
                ..Default::default()
            },
        )
        .await;
    let ResponseBody::Encode(encoded) = response else {
        panic!("encode: {response:?}")
    };
    let old = encoded.memory_id;
    assert_eq!(recall_ids(&mut client, "museum opens").await, [old]);
    let original = get(&mut client, old).await.memory;
    assert_eq!(original.session_id, session_id);
    assert!(original.session_ordinal.is_some());
    let original = original.source.expect("encode attribution");
    assert_eq!(original.client_request_id, Some(request_id));
    assert_eq!(original.key_id, Some(first.key_id));

    let mut subscriber = Peer::connect(&server, bits::RECALL).await;
    subscriber.subscribe(old, None).await;
    let envelope = |id| RequestEnvelope {
        client_request_id: Some(ClientRequestId::try_from(format!("replacement/{id}")).unwrap()),
        ..keyed(id)
    };
    let (left, right) = tokio::join!(
        first.call(supersede(old), envelope(1)),
        second.call(supersede(old), envelope(2)),
    );
    let (winner, winner_id, answer) = match (left, right) {
        (ResponseBody::MemorySupersede(answer), error) => {
            lifecycle_refusal(error, MemoryLifecycleReason::AlreadySuperseded);
            (&mut first, 1, answer)
        }
        (error, ResponseBody::MemorySupersede(answer)) => {
            lifecycle_refusal(error, MemoryLifecycleReason::AlreadySuperseded);
            (&mut second, 2, answer)
        }
        results => panic!("expected one winner: {results:?}"),
    };
    let SubscriptionJournalEvent::Superseded(event) =
        subscriber.event(old, EventType::Superseded, |_| true).await
    else {
        panic!("superseded journal payload");
    };
    assert_eq!(event.superseded_by, answer.memory_id);

    let replay = timeout(DEADLINE, async {
        loop {
            match winner.call(supersede(old), envelope(winner_id)).await {
                ResponseBody::Error(error) if error.code == ErrorCodeWire::Overloaded => {
                    let retry_after_ms = error
                        .retry_after_ms
                        .expect("overloaded supersede replay must carry a retry hint");
                    tokio::time::sleep(Duration::from_millis(retry_after_ms.into())).await;
                }
                response => break replacement(response),
            }
        }
    })
    .await
    .expect("supersede replay must complete within the deadline");
    // The replay answers the winner's replacement; its outstanding stages are
    // those the replacement has not yet settled, so they can only have shrunk.
    assert!(
        replay
            .pending_stages
            .iter()
            .all(|stage| answer.pending_stages.contains(stage)),
        "a replay lists only stages still outstanding: {:?} after {:?}",
        replay.pending_stages,
        answer.pending_stages
    );
    assert_eq!(
        (replay.memory_id, replay.superseded_id, replay.lsn),
        (answer.memory_id, answer.superseded_id, answer.lsn)
    );
    assert_replacement(&mut client, old, &answer).await;
    let expected_key = winner.key_id;
    drop((client, subscriber, first, second));
    server.stop().await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[HOME.namespace]).await;
    assert_replacement(&mut client, old, &answer).await;
    let source = get(&mut client, answer.memory_id)
        .await
        .memory
        .source
        .expect("replacement attribution");
    assert_eq!(source.key_id, Some(expected_key));
    assert_eq!(
        source.client_request_id.unwrap().as_str(),
        format!("replacement/{winner_id}")
    );
    drop(client);
    server.stop().await;
}

async fn inspect(
    client: &mut Client,
    memory_id: u128,
    as_of: Option<u64>,
) -> MemoryInspectResponse {
    let (_, response) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id,
            section_limit: Some(2),
            as_of,
            include: Vec::new(),
            act_as: caller(HOME),
            trace: false,
            limit: None,
            cursors: None,
        }))
        .await;
    let ResponseBody::MemoryInspect(answer) = response else {
        panic!("inspect: {response:?}")
    };
    *answer
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_history_retention_related_and_as_of() {
    let data = tempfile::tempdir().unwrap();
    let server = support_harness::start_with_real_keystore_from_config(
        data.path(),
        support_harness::stub_dispatcher(),
        |cfg| {
            cfg.memory = toml::from_str("max_entries_per_memory = 6").unwrap();
            cfg.workers.auto_edge.enabled = false;
            cfg.workers.temporal_edge.enabled = false;
        },
    )
    .await;
    let mut client = create_spaces(&server).await;
    let id = client
        .encode(HOME, OWNER, "Archive master index")
        .await
        .memory_id;
    let kind = EdgeKindWire::Contradicts;
    let mut peers = Vec::new();
    for index in 0..4 {
        let target = client
            .encode(HOME, OWNER, &format!("Archive supplement {index}"))
            .await
            .memory_id;
        peers.push(target);
        let (_, response) = client
            .call(RequestBody::Link(LinkRequest {
                source: id,
                target,
                kind,
                weight: 1.0,
                txn_id: None,
                act_as: caller(HOME),
            }))
            .await;
        assert!(matches!(response, ResponseBody::Link(edge) if edge.target == target));
    }

    let related = |group, cursor| {
        RequestBody::MemoryRelated(MemoryRelatedRequest {
            memory_id: id,
            limit: 2,
            group,
            cursor,
            act_as: caller(HOME),
        })
    };
    let (_, response) = client.call(related(None, Vec::new())).await;
    let ResponseBody::MemoryRelated(answer) = response else {
        panic!("related groups: {response:?}")
    };
    assert_eq!(answer.groups.len(), 6);
    let group = MemoryRelatedGroupKind::Contradicts;
    let first = answer
        .groups
        .iter()
        .find(|candidate| candidate.group == group)
        .unwrap();
    assert_eq!(first.count, 4);
    assert_eq!(first.items.len(), 2);
    assert!(!first.next_cursor.is_empty());
    let (_, response) = client
        .call(related(Some(group), first.next_cursor.clone()))
        .await;
    let ResponseBody::MemoryRelated(second) = response else {
        panic!("related continuation: {response:?}")
    };
    let [second] = second.groups.as_slice() else {
        panic!("expected exactly one group")
    };
    assert_eq!((second.group, second.count), (group, 4));
    assert_eq!(second.items.len(), 2);
    assert!(second.next_cursor.is_empty());
    let mut found: Vec<_> = first
        .items
        .iter()
        .chain(&second.items)
        .map(|item| item.memory.memory_id)
        .collect();
    found.sort_unstable();
    peers.sort_unstable();
    assert_eq!(found, peers);
    let (_, response) = client
        .call(related(
            Some(MemoryRelatedGroupKind::Supersedes),
            first.next_cursor.clone(),
        ))
        .await;
    refusal(response, ErrorCodeWire::InvalidArgument);

    let before = history(&mut client, id).await;
    let [stored, _, _, _, last] = before.as_slice() else {
        panic!("expected stored and four links: {before:?}")
    };
    assert_eq!(stored.change, MemoryHistoryKind::Stored);
    assert!(before[1..]
        .iter()
        .all(|entry| entry.change == MemoryHistoryKind::Linked));
    let at = last.at;
    let (_, response) = client
        .call(RequestBody::Unlink(UnlinkRequest {
            source: id,
            target: peers[0],
            kind,
            txn_id: None,
            act_as: caller(HOME),
        }))
        .await;
    assert!(matches!(response, ResponseBody::Unlink(answer) if answer.removed));
    let past = inspect(&mut client, id, Some(at)).await;
    assert_eq!(past.links.total, Some(4));
    assert_eq!(past.links.rows.len(), 2);
    assert!(past.links.truncated);
    assert_eq!(inspect(&mut client, id, None).await.links.total, Some(3));

    let (_, response) = client
        .call(RequestBody::Link(LinkRequest {
            source: id,
            target: peers[0],
            kind,
            weight: 1.0,
            txn_id: None,
            act_as: caller(HOME),
        }))
        .await;
    assert!(matches!(response, ResponseBody::Link(_)));
    let first = history_page(&mut client, id, Vec::new()).await;
    assert_eq!(first.items.len(), 2);
    assert!(first
        .truncated_before
        .is_some_and(|cutoff| cutoff >= stored.at));
    let (_, response) = client
        .call(history_request(HOME, peers[0], first.next_cursor.clone()))
        .await;
    refusal(response, ErrorCodeWire::InvalidArgument);
    let (_, response) = client.call(history_request(HOME, id, vec![1, 2, 3])).await;
    refusal(response, ErrorCodeWire::InvalidArgument);
    let mut denied = Peer::connect(&server, bits::ENCODE).await;
    refusal(
        denied
            .call(
                RequestBody::MemoryHistory(MemoryHistoryRequest {
                    memory_id: id,
                    limit: 2,
                    cursor: Vec::new(),
                    act_as: caller_with_grant(HOME, bits::ENCODE),
                }),
                RequestEnvelope::default(),
            )
            .await,
        ErrorCodeWire::PermissionDenied,
    );
    assert_eq!(history_page(&mut client, id, Vec::new()).await, first);
    let retained = history(&mut client, id).await;
    assert_eq!(
        retained
            .iter()
            .map(|entry| entry.change)
            .collect::<Vec<_>>(),
        [
            MemoryHistoryKind::Linked,
            MemoryHistoryKind::Linked,
            MemoryHistoryKind::Linked,
            MemoryHistoryKind::Linked,
            MemoryHistoryKind::Unlinked,
            MemoryHistoryKind::Linked,
        ]
    );
    drop((client, denied));
    server.stop().await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[HOME.namespace]).await;
    assert_eq!(history(&mut client, id).await, retained);
    drop(client);
    server.stop().await;
}

/// One related group of `memory`, read `limit` rows at a time from `cursor`.
async fn related_group(
    client: &mut Client,
    memory_id: u128,
    group: MemoryRelatedGroupKind,
    limit: u32,
    cursor: Vec<u8>,
) -> MemoryRelatedGroup {
    let (_, response) = client
        .call(RequestBody::MemoryRelated(MemoryRelatedRequest {
            memory_id,
            limit,
            group: Some(group),
            cursor,
            act_as: caller(HOME),
        }))
        .await;
    let ResponseBody::MemoryRelated(answer) = response else {
        panic!("related {group:?}: {response:?}")
    };
    let [one] = <[MemoryRelatedGroup; 1]>::try_from(answer.groups).expect("one group");
    assert_eq!(one.group, group);
    assert!(one.items.len() <= limit as usize);
    one
}

/// Every related memory of `memory` in `group`, paging one row at a time
/// until a page ends the group.
async fn related_ids(
    client: &mut Client,
    memory_id: u128,
    group: MemoryRelatedGroupKind,
) -> Vec<u128> {
    let mut ids = Vec::new();
    let mut cursor = Vec::new();
    for _ in 0..8 {
        let page = related_group(client, memory_id, group, 1, cursor.clone()).await;
        ids.extend(page.items.iter().map(|item| item.memory.memory_id));
        if page.next_cursor.is_empty() {
            return ids;
        }
        assert_ne!(page.next_cursor, cursor);
        cursor = page.next_cursor;
    }
    panic!("related {group:?} did not exhaust")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_related_skips_forgotten_peers() {
    let data = tempfile::tempdir().unwrap();
    let provider = support_compose::composer().await;
    let server = start_composing(data.path(), &provider).await;
    let mut client = create_composing_spaces(&server).await;
    let mut ids = Vec::new();
    for text in [
        "A. Johnson thanked B. Smith.",
        "A. Johnson called C. Brown.",
        "A. Johnson met D. Green.",
        "A. Johnson paid E. White.",
        "A. Johnson hired F. Black.",
    ] {
        let id = client.encode(HOME, OWNER, text).await.memory_id;
        wait_extraction(
            &mut client,
            id,
            |state| state == MemoryPipelineStageStateWire::Completed,
            true,
        )
        .await;
        ids.push(id);
    }
    let anchor = ids[0];
    let (hard, soft, live) = (ids[1], ids[2], [ids[3], ids[4]]);
    let (_, response) = client
        .call(RequestBody::Link(LinkRequest {
            source: anchor,
            target: live[0],
            kind: EdgeKindWire::Contradicts,
            weight: 1.0,
            txn_id: None,
            act_as: caller(HOME),
        }))
        .await;
    assert!(matches!(response, ResponseBody::Link(_)), "{response:?}");
    let shared = MemoryRelatedGroupKind::SharedEntity;
    let contradicts = MemoryRelatedGroupKind::Contradicts;
    let all = related_group(&mut client, anchor, shared, 100, Vec::new()).await;
    assert_eq!((all.count, all.count_exact), (4, true));
    assert_eq!(related_ids(&mut client, anchor, shared).await, &ids[1..]);

    for (memory_id, mode) in [(hard, ForgetMode::Hard), (soft, ForgetMode::Soft)] {
        let (_, response) = client
            .call(RequestBody::Forget(ForgetRequest {
                memory_id,
                mode,
                txn_id: None,
                act_as: caller(HOME),
            }))
            .await;
        assert!(matches!(response, ResponseBody::Forget(_)), "{response:?}");
    }

    // Every group answers; the forgotten peers are neither listed nor counted.
    let (_, response) = client
        .call(RequestBody::MemoryRelated(MemoryRelatedRequest {
            memory_id: anchor,
            limit: 2,
            group: None,
            cursor: Vec::new(),
            act_as: caller(HOME),
        }))
        .await;
    let ResponseBody::MemoryRelated(answer) = response else {
        panic!("related after forget: {response:?}")
    };
    assert_eq!(answer.groups.len(), 6);
    for group in &answer.groups {
        let listed: Vec<_> = group
            .items
            .iter()
            .map(|item| item.memory.memory_id)
            .collect();
        match group.group {
            MemoryRelatedGroupKind::SharedEntity => {
                assert_eq!((group.count, group.count_exact), (2, true));
                assert_eq!(listed, live);
                assert!(group.next_cursor.is_empty());
            }
            MemoryRelatedGroupKind::Contradicts => {
                assert_eq!((group.count, group.count_exact), (1, true));
                assert_eq!(listed, [live[0]]);
            }
            _ => assert!(
                !listed.contains(&hard) && !listed.contains(&soft),
                "{group:?}"
            ),
        }
    }

    // A one-row page reads past both forgotten rows to the first live one,
    // and its continuation reaches the second.
    let first = related_group(&mut client, anchor, shared, 1, Vec::new()).await;
    assert_eq!(first.items.len(), 1);
    assert_eq!(first.items[0].memory.memory_id, live[0]);
    assert!(!first.next_cursor.is_empty());
    assert_eq!(related_ids(&mut client, anchor, shared).await, live);
    assert_eq!(
        related_ids(&mut client, anchor, contradicts).await,
        [live[0]]
    );

    // A restored peer is listed again.
    let (_, response) = client.call(restore(HOME, soft)).await;
    assert!(matches!(response, ResponseBody::Restore(_)), "{response:?}");
    let restored = related_group(&mut client, anchor, shared, 100, Vec::new()).await;
    assert_eq!((restored.count, restored.count_exact), (3, true));
    assert_eq!(
        restored
            .items
            .iter()
            .map(|item| item.memory.memory_id)
            .collect::<Vec<_>>(),
        [soft, live[0], live[1]]
    );
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_restore_refusals_leave_tombstone_and_history_unchanged() {
    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore(data.path()).await;
    let mut client = create_spaces(&server).await;
    let id = client
        .encode(HOME, OWNER, "The station clock needs repair.")
        .await
        .memory_id;
    assert_eq!(recall_ids(&mut client, "station clock").await, [id]);
    let stored = brain_core::MemoryId::from_raw(id);
    let missing = brain_core::MemoryId::pack(
        stored.namespace().raw(),
        stored.slot(),
        stored
            .version()
            .checked_add(1)
            .expect("unused fixture version"),
    )
    .raw();
    let mut subscriber = Peer::connect(&server, bits::RECALL).await;
    subscriber.subscribe(id, None).await;
    let (_, response) = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id: id,
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: caller(HOME),
        }))
        .await;
    let ResponseBody::Forget(forgotten) = response else {
        panic!("forget: {response:?}")
    };
    let SubscriptionJournalEvent::Forgotten(forgotten_event) = subscriber
        .event(id, EventType::Forgotten, |journal| {
            matches!(journal, SubscriptionJournalEvent::Forgotten(_))
        })
        .await
    else {
        panic!("expected forgotten notice");
    };
    assert_eq!(
        (forgotten_event.memory_id, forgotten_event.mode),
        (id, ForgetMode::Soft)
    );
    drop(subscriber);
    let mut invalid = Peer::connect(&server, bits::RECALL).await;
    let bad = SubscriptionCursor {
        position: u64::MAX,
        ..forgotten_event.cursor
    };
    let frame = invalid.open_subscription(id, Some(bad)).await;
    assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
    refusal(
        ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&frame)).unwrap(),
        ErrorCodeWire::InvalidArgument,
    );
    drop(invalid);
    let before = get(&mut client, id).await.memory.lifecycle;
    let MemoryLifecycleWire::Forgotten {
        forgotten_at,
        restore_until: Some(deadline),
    } = before
    else {
        panic!("expected soft tombstone with deadline: {before:?}");
    };
    assert_eq!(forgotten.restore_until, Some(deadline));
    assert!(deadline > forgotten_at);
    let original = history(&mut client, id).await;
    let mut denied = Peer::connect(&server, bits::RECALL).await;
    let act_as = caller_with_grant(HOME, bits::RECALL);
    let RequestBody::MemorySupersede(mut supersede) = supersede(id) else {
        unreachable!("supersede request fixture");
    };
    supersede.act_as = act_as.clone();
    for request in [
        RequestBody::Restore(RestoreRequest {
            memory_id: id,
            act_as: act_as.clone(),
        }),
        RequestBody::Reextract(ReextractRequest {
            memory_id: id,
            act_as,
        }),
        RequestBody::MemorySupersede(supersede),
    ] {
        refusal(
            denied.call(request, RequestEnvelope::default()).await,
            ErrorCodeWire::PermissionDenied,
        );
    }
    for (foreign, absent) in [
        (restore(FOREIGN, id), restore(FOREIGN, missing)),
        (reextract(FOREIGN, id), reextract(FOREIGN, missing)),
        (
            history_request(FOREIGN, id, Vec::new()),
            history_request(FOREIGN, missing, Vec::new()),
        ),
    ] {
        let foreign = refusal(client.call(foreign).await.1, ErrorCodeWire::MemoryNotFound);
        let absent = refusal(client.call(absent).await.1, ErrorCodeWire::MemoryNotFound);
        assert_eq!(foreign.category, absent.category);
        assert_eq!(foreign.details, absent.details);
    }
    lifecycle_refusal(
        client.call(reextract(HOME, id)).await.1,
        MemoryLifecycleReason::Forgotten,
    );
    assert_eq!(get(&mut client, id).await.memory.lifecycle, before);
    assert!(recall_ids(&mut client, "station clock").await.is_empty());
    assert_eq!(history(&mut client, id).await, original);

    for outcome in [RestoreOutcome::Restored, RestoreOutcome::AlreadyActive] {
        let (_, response) = client.call(restore(HOME, id)).await;
        assert_eq!(
            response,
            ResponseBody::Restore(RestoreResponse {
                memory_id: id,
                outcome
            })
        );
    }
    let mut subscriber = Peer::connect(&server, bits::RECALL).await;
    subscriber.subscribe(id, Some(forgotten_event.cursor)).await;
    let SubscriptionJournalEvent::Restored(restored) =
        subscriber.event(id, EventType::Restored, |_| true).await
    else {
        panic!("expected restored journal payload");
    };
    assert_eq!(restored.memory_id, id);
    assert_eq!(
        restored.cursor.generation,
        forgotten_event.cursor.generation
    );
    assert!(restored.cursor.position > forgotten_event.cursor.position);
    assert_eq!(
        get(&mut client, id).await.memory.lifecycle,
        MemoryLifecycleWire::Current
    );
    timeout(DEADLINE, async {
        while recall_ids(&mut client, "station clock").await != [id] {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("restored memory recall deadline");
    let after = history(&mut client, id).await;
    assert_eq!(&after[..original.len()], original.as_slice());
    assert_eq!(after.len(), original.len() + 1);
    assert_eq!(after.last().unwrap().change, MemoryHistoryKind::Restored);
    drop((client, denied, subscriber));
    server.stop().await;
}

/// Boot on the deployment's real key material with `provider` composing for
/// the home namespace and initials-form names detected.
async fn start_composing(
    data: &std::path::Path,
    provider: &support_extraction_provider::Provider,
) -> Server {
    support_compose::start(
        data,
        HOME.namespace,
        provider,
        support_harness::stub_dispatcher(),
        |spawn| spawn,
    )
    .await
}

/// Create both spaces and declare the names schema the composed facts
/// resolve under in the home space.
async fn create_composing_spaces(server: &Server) -> Client {
    let client = create_spaces(server).await;
    support_derived::declare_schema(
        server,
        HOME,
        OWNER,
        &support_compose::names_schema(HOME.namespace),
    )
    .await;
    client
}

async fn wait_extraction(
    client: &mut Client,
    id: u128,
    matches: impl Fn(MemoryPipelineStageStateWire) -> bool,
    settled: bool,
) {
    timeout(DEADLINE, async {
        loop {
            if let Known::Exact { value } = get(client, id).await.pipeline {
                if (!settled || value.settled)
                    && value.stages.iter().any(|entry| {
                        entry.stage == MemoryPipelineStageWire::Extraction && matches(entry.state)
                    })
                {
                    return;
                }
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("extraction stage deadline");
}

async fn retry_extraction(client: &mut Client, encoded: &EncodeResponse) {
    let id = encoded.memory_id;
    let (_, response) = client.call(reextract(HOME, id)).await;
    let ResponseBody::Reextract(retry) = response else {
        panic!("re-extract: {response:?}")
    };
    assert_eq!(
        (retry.memory_id, retry.outcome),
        (id, ReextractOutcome::Queued)
    );
    assert!(retry.write_lsn > encoded.lsn);
    wait_extraction(
        client,
        id,
        |state| state == MemoryPipelineStageStateWire::Completed,
        true,
    )
    .await;
    assert_eq!(
        history(client, id)
            .await
            .iter()
            .filter(|entry| entry.change == MemoryHistoryKind::Reextracted)
            .count(),
        1
    );
    let (_, response) = client.call(reextract(HOME, id)).await;
    let ResponseBody::Reextract(again) = response else {
        panic!("re-extract completed memory: {response:?}")
    };
    assert_eq!(
        (again.memory_id, again.outcome),
        (id, ReextractOutcome::AlreadyExtracted)
    );
    assert!(again.write_lsn > retry.write_lsn);
    assert_eq!(
        history(client, id)
            .await
            .iter()
            .filter(|entry| entry.change == MemoryHistoryKind::Reextracted)
            .count(),
        1
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_failed_extraction_retries_and_adds_record_time_relation() {
    let data = tempfile::tempdir().unwrap();
    let provider = support_extraction_provider::Provider::scripted(|_| {
        Some(serde_json::json!({"version": 1, "records": false}))
    })
    .await;
    let server = start_composing(data.path(), &provider).await;
    let mut client = create_composing_spaces(&server).await;
    let encoded = client.encode(HOME, OWNER, FACT_TEXT).await;
    let id = encoded.memory_id;
    wait_extraction(
        &mut client,
        id,
        |state| matches!(state, MemoryPipelineStageStateWire::Failed { .. }),
        false,
    )
    .await;
    let original = history(&mut client, id).await;
    let mut denied = Peer::connect(&server, bits::RECALL).await;
    refusal(
        denied
            .call(
                RequestBody::Reextract(ReextractRequest {
                    memory_id: id,
                    act_as: caller_with_grant(HOME, bits::RECALL),
                }),
                RequestEnvelope::default(),
            )
            .await,
        ErrorCodeWire::PermissionDenied,
    );
    assert_eq!(history(&mut client, id).await, original);
    assert!(provider.completions() > 0);
    drop((denied, client));
    server.stop().await;
    drop(provider);

    let provider = support_compose::composer().await;
    let server = start_composing(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[HOME.namespace]).await;
    let mut subscriber = Peer::connect(&server, bits::RECALL).await;
    subscriber.subscribe(id, None).await;
    retry_extraction(&mut client, &encoded).await;
    let SubscriptionJournalEvent::Lifecycle(event) =
        subscriber.event(id, EventType::Lifecycle, |_| true).await
    else {
        panic!("expected extraction lifecycle payload");
    };
    assert_eq!(event.memory_id, Some(id));
    assert!(provider.completions() > 0);
    let current = inspect(&mut client, id, None)
        .await
        .relations
        .expect("relation section");
    assert!(!current.rows.is_empty());
    let past = inspect(&mut client, id, Some(encoded.ingested_at))
        .await
        .relations
        .expect("historical relation section");
    assert_eq!(past.total, Some(0));
    assert!(past.rows.is_empty());
    let derived = history(&mut client, id).await;
    let added = derived
        .iter()
        .filter(|entry| entry.change == MemoryHistoryKind::RelationAdded)
        .collect::<Vec<_>>();
    assert!(!added.is_empty());
    assert!(
        added.iter().all(|entry| entry.actor_kind
            == Some(brain_protocol::ops::memory::MemoryHistoryActorKind::Extraction)
            && entry.actor.is_none()),
        "extraction records itself, never a subject: {added:?}"
    );
    drop((client, subscriber));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_skipped_extraction_requeues() {
    use brain_core::MemoryId;
    use brain_metadata::{
        apply_transition, extraction_queue_remove, MetadataDb, Obligation, ProgressChange, Stage,
        Transition, WriteKey,
    };

    let data = tempfile::tempdir().unwrap();
    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = create_composing_spaces(&server).await;
    let encoded = client.encode(HOME, OWNER, FACT_TEXT).await;
    drop(client);
    server.stop().await;

    let (_, path) = support_derived::active_records(data.path(), HOME, None);
    let db = MetadataDb::open(path).expect("open stopped fixture");
    let id = MemoryId::from_raw(encoded.memory_id);
    let root = WriteKey::for_memory(&db.read_txn().unwrap(), id)
        .unwrap()
        .expect("encode write root");
    let txn = db.write_txn().unwrap();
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
        .with_event_time(encoded.ingested_at),
    )
    .expect("settle fixture as skipped");
    extraction_queue_remove(&txn, id).expect("remove skipped extraction from queue");
    txn.commit().expect("commit skipped fixture");
    drop(db);

    let provider = support_compose::composer().await;
    let server = start_composing(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[HOME.namespace]).await;
    wait_extraction(
        &mut client,
        encoded.memory_id,
        |state| state == MemoryPipelineStageStateWire::Skipped,
        false,
    )
    .await;
    retry_extraction(&mut client, &encoded).await;
    assert!(provider.completions() > 0);
    drop(client);
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_DATA: &str = "BRAIN_LIFECYCLE_CRASH_DATA";
#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_ID: &str = "BRAIN_LIFECYCLE_CRASH_ID";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_MARKER: &str = "lifecycle-wal-synced";

#[cfg(feature = "wal-crash-test-hooks")]
async fn run_crash_child(request: impl FnOnce(u128) -> RequestBody, envelope: RequestEnvelope) {
    let Some(data) = std::env::var_os(CRASH_DATA) else {
        return;
    };
    let data = std::path::PathBuf::from(data);
    let id = std::env::var(CRASH_ID).unwrap().parse().unwrap();
    let server = support_harness::start_with_real_keystore_with_dispatcher_paused_after_sync(
        &data,
        &data.join(CRASH_MARKER),
        support_harness::stub_dispatcher(),
        brain_server::shard::ShardSpawnConfig::with_fixture_extractor_drain_disabled,
    )
    .await;
    let mut peer = Peer::connect(&server, bits::STANDARD_SPACE).await;
    let response = peer.call(request(id), envelope).await;
    panic!("lifecycle operation answered before apply: {response:?}");
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_crash_child() {
    run_crash_child(supersede, keyed(7)).await;
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_restore_crash_child() {
    run_crash_child(|id| restore(HOME, id), RequestEnvelope::default()).await;
}

#[cfg(feature = "wal-crash-test-hooks")]
async fn crash_after_wal_sync(data: &std::path::Path, id: u128, child_test: &str) -> u64 {
    struct Child(std::process::Child);
    impl Drop for Child {
        fn drop(&mut self) {
            match self.0.try_wait() {
                Ok(Some(_)) => {}
                Ok(None) => {
                    if let Err(error) = self.0.kill() {
                        eprintln!("crash fixture child cleanup: {error}");
                    }
                    if let Err(error) = self.0.wait() {
                        eprintln!("crash fixture child reap: {error}");
                    }
                }
                Err(error) => eprintln!("crash fixture child status: {error}"),
            }
        }
    }

    let mut child = Child(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", child_test, "--nocapture"])
            .env(CRASH_DATA, data)
            .env(CRASH_ID, id.to_string())
            .spawn()
            .expect("start crashing server"),
    );
    let marker = data.join(CRASH_MARKER);
    timeout(DEADLINE, async {
        while !marker.exists() {
            assert!(
                child.0.try_wait().expect("poll child").is_none(),
                "child exited before WAL sync"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("WAL sync marker deadline");
    let synced_lsn: u64 = std::fs::read_to_string(&marker)
        .expect("read sync marker")
        .parse()
        .expect("synced WAL position");
    child.0.kill().expect("kill server before apply");
    assert!(!child.0.wait().expect("reap crashed server").success());
    assert_eq!(
        support_derived::held_record_kind(data, &marker),
        brain_storage::wal::WalRecordKind::SpaceTransaction,
        "the record synced and never applied is the child's request"
    );

    synced_lsn
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_wal_crash_recovers_state_receipt_and_history_once() {
    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore(data.path()).await;
    let mut client = create_spaces(&server).await;
    let old = client
        .encode(HOME, OWNER, "The museum opens on Monday.")
        .await
        .memory_id;
    let scratch = tempfile::tempdir().unwrap();
    support_derived::wait_encode_follow_ups_settled(
        data.path(),
        HOME.namespace,
        &[HOME.id()],
        scratch.path(),
    )
    .await;
    assert_eq!(
        get(&mut client, old).await.memory.lifecycle,
        MemoryLifecycleWire::Current
    );
    drop(client);
    server.stop().await;

    let synced_lsn = crash_after_wal_sync(data.path(), old, "memories_lifecycle_crash_child").await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[HOME.namespace]).await;
    let prior = get(&mut client, old).await;
    let new = prior
        .superseded_by
        .expect("WAL recovery restored replacement pointer");
    assert_eq!(get(&mut client, new).await.supersedes, Some(old));
    support_derived::wait_hint_cleared(
        data.path(),
        HOME.namespace,
        HOME.id(),
        brain_metadata::SpaceWork::Links,
        scratch.path(),
    )
    .await;
    let recovered_history = history(&mut client, old).await;
    assert_eq!(
        recovered_history
            .iter()
            .filter(|event| event.change == MemoryHistoryKind::Superseded)
            .count(),
        1
    );
    let mut retry = Peer::connect(&server, bits::STANDARD_SPACE).await;
    let answer = replacement(retry.call(supersede(old), keyed(7)).await);
    assert_eq!(answer.lsn, synced_lsn);
    assert_eq!(answer.memory_id, new);
    support_derived::wait_hint_cleared(
        data.path(),
        HOME.namespace,
        HOME.id(),
        brain_metadata::SpaceWork::Links,
        scratch.path(),
    )
    .await;
    assert_replacement(&mut client, old, &answer).await;
    assert_eq!(history(&mut client, old).await, recovered_history);
    let (_, response) = client
        .call(RequestBody::ReceiptLookup(ReceiptLookupRequest {
            by: ReceiptLookupBy::IdempotencyKey([7; 16]),
            act_as: caller(HOME),
        }))
        .await;
    let ResponseBody::ReceiptLookup(ReceiptLookupResponse::Found { receipt }) = response else {
        panic!("expected original durable receipt: {response:?}");
    };
    assert_eq!(receipt.op, Opcode::MemorySupersedeReq.as_u16());
    assert_eq!(receipt.space, Some(HOME.id()));
    assert_eq!(receipt.outcome, brain_protocol::receipt::ReceiptOutcome::Ok);
    drop((client, retry));
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_lifecycle_wal_crash_recovers_restored_recall_once() {
    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore(data.path()).await;
    let mut client = create_spaces(&server).await;
    let id = client
        .encode(HOME, OWNER, "The station clock needs repair.")
        .await
        .memory_id;
    assert_eq!(recall_ids(&mut client, "station clock").await, [id]);
    let (_, response) = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id: id,
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: caller(HOME),
        }))
        .await;
    assert!(
        matches!(response, ResponseBody::Forget(_)),
        "soft forget: {response:?}"
    );
    assert!(recall_ids(&mut client, "station clock").await.is_empty());
    drop(client);
    let scratch = tempfile::tempdir().unwrap();
    support_derived::wait_encode_follow_ups_settled(
        data.path(),
        HOME.namespace,
        &[HOME.id()],
        scratch.path(),
    )
    .await;
    server.stop().await;

    crash_after_wal_sync(data.path(), id, "memories_lifecycle_restore_crash_child").await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[HOME.namespace]).await;
    assert_eq!(recall_ids(&mut client, "station clock").await, [id]);
    drop(client);
    server.stop().await;
}
