//! Grouped forget and restore notices over native TCP.

#![cfg(target_os = "linux")]

use std::collections::HashSet;
use std::time::Duration;

use brain_metadata::api_keys::bits;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::{
    EncodeRequest, EventType, ForgetMode, ForgetRequest, Frame, Opcode, RequestBody, ResponseBody,
    RestoreOutcome, RestoreRequest, SubscribeRequest, SubscriptionCursor, SubscriptionFilter,
    WaitMode,
};
use brain_server::config;
use serde::Deserialize;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::time::timeout;

mod support_derived;
mod support_harness;

use support_derived::{read_one_frame, Client, Space, FLAG_EOS};
use support_harness::{
    is_subscription_opener, operation_frame_body, operation_payload,
    start_with_real_keystore_drain_disabled, Server,
};

const SPACE: Space = Space::new("test", "memory-forgotten");
const SUBJECT: &str = "owner";

#[derive(Deserialize)]
struct Notice {
    event_type: EventType,
    memory_id: Option<u128>,
    journal: Option<Journal>,
}

#[derive(Deserialize)]
struct Journal {
    #[serde(rename = "type")]
    kind: String,
    data: JournalData,
}

#[derive(Deserialize)]
struct JournalData {
    cursor: SubscriptionCursor,
    memory_id: Option<u128>,
    mode: Option<ForgetMode>,
}

struct Subscriber {
    stream: TcpStream,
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

    async fn open(server: &Server) -> Self {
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
        };
        peer.send(
            0,
            RequestBody::Hello(HelloPayload {
                client_id: "memory-forgotten-test".into(),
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
                    memory_ids: None,
                },
                include_history: false,
                from_cursor: None,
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

    async fn notice(&mut self) -> Notice {
        let frame = read_one_frame(&mut self.stream).await;
        assert_eq!(frame.header.stream_id_u32(), 1);
        assert_eq!(frame.header.flags_u8() & FLAG_EOS, 0);
        assert_eq!(frame.header.opcode_u16(), Opcode::SubscribeEvent.as_u16());
        ciborium::from_reader(operation_frame_body(&frame)).expect("decode subscription event")
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_subscribe_grouped_forgotten_and_restored() {
    timeout(Duration::from_secs(30), async {
        let data = tempfile::tempdir().expect("fixture directory");
        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let mut writer = Client::connect(&server, &[SPACE.namespace]).await;
        writer.create_space(SPACE, SUBJECT).await;
        let mut fixture = Vec::with_capacity(12);
        for index in 0..12 {
            let text = format!("Synthetic lifecycle fixture number {index}.");
            let (_, body) = writer
                .call(RequestBody::Encode(EncodeRequest {
                    source_context: None,
                    text,
                    session_id: 0,
                    txn_id: None,
                    act_as: SPACE.act_as(SUBJECT),
                    wait: WaitMode::Ack,
                    allow_duplicates: true,
                }))
                .await;
            let ResponseBody::Encode(encoded) = body else {
                panic!("expected ENCODE response, got {body:?}");
            };
            fixture.push(encoded.memory_id);
        }
        assert_eq!(fixture.iter().collect::<HashSet<_>>().len(), 12);
        let soft = fixture[0];
        let hard = fixture[1];
        let mut subscriber = Subscriber::open(&server).await;

        for (memory_id, mode) in [(soft, ForgetMode::Soft), (hard, ForgetMode::Hard)] {
            let (_, body) = writer
                .call(RequestBody::Forget(ForgetRequest {
                    memory_id,
                    mode,
                    txn_id: None,
                    act_as: SPACE.act_as(SUBJECT),
                }))
                .await;
            assert!(matches!(body, ResponseBody::Forget(_)), "FORGET: {body:?}");
        }
        let (_, body) = writer
            .call(RequestBody::Restore(RestoreRequest {
                memory_id: soft,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::Restore(restored) = body else {
            panic!("expected RESTORE response, got {body:?}");
        };
        assert_eq!(
            (restored.memory_id, restored.outcome),
            (soft, RestoreOutcome::Restored)
        );

        let mut transitions = Vec::new();
        let mut previous: Option<SubscriptionCursor> = None;
        let mut saw_restore = false;
        while let Ok(notice) = timeout(
            if saw_restore {
                Duration::from_millis(300)
            } else {
                Duration::from_secs(5)
            },
            subscriber.notice(),
        )
        .await
        {
            assert_ne!(
                notice.event_type,
                EventType::Lagged,
                "unexpected journal gap"
            );
            // An empty kind list imposes no kind filter: the space's business
            // events, a forget or restore among them, share the stream in no
            // fixed order against the journal and carry no journal entry.
            let Some(journal) = notice.journal else {
                continue;
            };
            if !matches!(
                notice.event_type,
                EventType::Forgotten | EventType::Restored
            ) {
                continue;
            }
            assert_eq!(journal.data.memory_id, notice.memory_id);
            if let Some(cursor) = previous {
                assert_eq!(journal.data.cursor.generation, cursor.generation);
                assert!(journal.data.cursor.position > cursor.position);
            }
            previous = Some(journal.data.cursor);
            let memory_id = notice.memory_id.expect("lifecycle notice names a memory");
            transitions.push((
                notice.event_type,
                journal.kind,
                memory_id,
                journal.data.mode,
            ));
            saw_restore |= notice.event_type == EventType::Restored;
        }
        assert_eq!(
            transitions,
            [
                (
                    EventType::Forgotten,
                    "forgotten".into(),
                    soft,
                    Some(ForgetMode::Soft)
                ),
                (
                    EventType::Forgotten,
                    "forgotten".into(),
                    hard,
                    Some(ForgetMode::Hard)
                ),
                (EventType::Restored, "restored".into(), soft, None),
            ]
        );

        drop((subscriber, writer));
        server.stop().await;
    })
    .await
    .expect("grouped forget subscription scenario deadline");
}
