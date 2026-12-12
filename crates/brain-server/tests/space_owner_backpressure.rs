//! The space owner answers a client that waits for each reply.
//!
//! One connection writes ENCODE after ENCODE, sending each only once the
//! previous ack arrived. Every write finds the owner free: nothing a finished
//! request started holds the owner once its reply is sent.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_protocol::RequestBody;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, start_with_real_keystore_drain_disabled};
use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;
/// As many awaited writes as a client seeding a history, each about 1.7 KB.
const SEQUENTIAL_WRITES: u32 = 128;

async fn read_one_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
    let payload_len = u32::from_be_bytes([0, header[16], header[17], header[18]]) as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload");
    }
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn connect(server: &support_harness::Server) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    let hello = HelloPayload {
        client_id: "space-owner-backpressure".into(),
        supported_versions: vec![brain_protocol::VERSION],
        capabilities: HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        },
        client_connection_token: None,
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(hello).encode(),
        ),
    )
    .await;
    assert_eq!(
        read_one_frame(&mut client).await.header.opcode_u16(),
        Opcode::Welcome.as_u16()
    );
    let auth = AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(server.token.clone()),
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::Auth.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Auth(auth).encode(),
        ),
    )
    .await;
    assert_eq!(
        read_one_frame(&mut client).await.header.opcode_u16(),
        Opcode::AuthOk.as_u16()
    );
    client
}

async fn call(client: &mut TcpStream, stream_id: u32, req: RequestBody) -> (u16, ResponseBody) {
    send_frame(
        client,
        Frame::new(
            req.opcode().as_u16(),
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&req, None),
        ),
    )
    .await;
    let resp = read_one_frame(client).await;
    let opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode response");
    (opcode, body)
}

fn encode(text: String) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text,
        session_id: 0,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

/// SPACE_CREATE, then `SEQUENTIAL_WRITES` ENCODEs each awaited before the
/// next is sent. Returns every write's answer that was not an ENCODE ack.
async fn sequential_writes(server: &support_harness::Server) -> Vec<(u32, u16, ResponseBody)> {
    let mut client = connect(server).await;
    let created = call(
        &mut client,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
        }),
    )
    .await;
    assert!(
        matches!(&created, (opcode, ResponseBody::SpaceCreate(created))
            if *opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: {created:?}"
    );
    let mut refused = Vec::new();
    for i in 0..SEQUENTIAL_WRITES {
        let (opcode, body) = call(
            &mut client,
            3 + 2 * i,
            encode(format!(
                "sequential write {i} on one connection {}",
                "history data ".repeat(128)
            )),
        )
        .await;
        if opcode != Opcode::EncodeResp.as_u16() {
            refused.push((i, opcode, body));
        }
    }
    refused
}

/// With the extractor's drain off, nothing but this connection uses the
/// owner, so no awaited write is ever refused as busy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sequential_writes_on_one_connection_never_see_owner_busy() {
    let data_dir = TempDir::new().expect("data dir");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let refused = sequential_writes(&server).await;
    assert!(
        refused.is_empty(),
        "awaited sequential writes were refused: {refused:?}"
    );
    server.stop().await;
}

/// With the drain on, the extractor commits each queued memory's
/// derivation through the same owner. Every refusal it causes is
/// backpressure (Overloaded with a retry hint), never another error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sequential_writes_beside_the_drain_are_refused_only_as_backpressure() {
    let data_dir = TempDir::new().expect("data dir");
    let server = start_with_real_keystore(data_dir.path()).await;
    let refused = sequential_writes(&server).await;
    println!(
        "drain enabled: {} of {SEQUENTIAL_WRITES} awaited writes refused",
        refused.len()
    );
    for (i, opcode, body) in &refused {
        let backpressure = *opcode == Opcode::Error.as_u16()
            && matches!(body, ResponseBody::Error(error)
                if error.code == brain_protocol::shared::enums::ErrorCodeWire::Overloaded as u16
                    && error.retry_after_ms.is_some());
        assert!(backpressure, "write {i} refused with {opcode}: {body:?}");
    }
    server.stop().await;
}
