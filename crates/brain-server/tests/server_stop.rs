//! When a server's stop returns, the listener accepts nothing, every task its
//! connections started has ended, and every store file it opened is closed —
//! whatever the connections were doing when it stopped.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::time::Duration;

use brain_protocol::envelope::request::{
    EncodeRequest, RequestBody, SubscribeRequest, SubscriptionFilter,
};
use brain_protocol::envelope::RequestEnvelope;
use brain_protocol::Frame;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

#[allow(dead_code)]
mod receipt_support;
mod support_harness;

const ROUNDS: usize = 30;
const FLAG_EOS: u8 = 1 << 7;

fn encode(text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: true,
    })
}

async fn send(stream: &mut TcpStream, frame: Frame) {
    let frame = support_harness::with_request_envelope(frame);
    stream.write_all(&frame.encode()).await.expect("send");
    stream.flush().await.expect("flush");
}

async fn read_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("frame header")
        .payload_len_u32() as usize;
    let mut buf = header.to_vec();
    buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
    stream
        .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
        .await
        .expect("payload read");
    Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32)
        .expect("decode")
        .0
}

/// A connection whose space exists and holds one memory, so the stores
/// behind it are open when the server stops.
async fn writing_connection(server: &support_harness::Server, round: usize) -> TcpStream {
    let mut client = receipt_support::connect(server).await;
    receipt_support::create_space(&mut client).await;
    let (_, answer) = receipt_support::call(
        &mut client,
        3,
        encode(&format!("Ada met Grace in London on visit {round}.")),
        RequestEnvelope::default(),
    )
    .await;
    assert!(
        matches!(
            answer,
            brain_protocol::envelope::response::ResponseBody::Encode(_)
        ),
        "round {round}: ENCODE answered {answer:?}"
    );
    client
}

/// Fails when any store file under `data_dir` is still open in this process.
fn assert_every_store_closed(data_dir: &Path, round: usize) {
    let mut pending = vec![data_dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).expect("read data dir") {
            let path = entry.expect("data dir entry").path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "redb") {
                if let Err(redb::DatabaseError::DatabaseAlreadyOpen) =
                    redb::Database::builder().open(&path)
                {
                    panic!("round {round}: the stopped server still holds {path:?}");
                }
            }
        }
    }
}

async fn stop_within_budget(server: support_harness::Server, round: usize) {
    tokio::time::timeout(Duration::from_secs(30), server.stop())
        .await
        .unwrap_or_else(|_| panic!("round {round}: stop did not return within its budget"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_with_a_client_connection_open_closes_every_store_it_opened() {
    let dir = tempfile::tempdir().unwrap();
    for round in 0..ROUNDS {
        let server = support_harness::start_with_real_keystore(dir.path()).await;
        let data_plane = server.data_plane_addr;
        let mut client = writing_connection(&server, round).await;
        stop_within_budget(server, round).await;
        assert_every_store_closed(dir.path(), round);
        assert!(
            TcpStream::connect(data_plane).await.is_err(),
            "round {round}: the stopped listener still accepts"
        );
        let mut rest = Vec::new();
        tokio::time::timeout(Duration::from_secs(1), client.read_to_end(&mut rest))
            .await
            .unwrap_or_else(|_| panic!("round {round}: the open connection outlived stop"))
            .expect("the server closed the connection");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_during_a_subscription_and_an_in_flight_request_closes_every_store_it_opened() {
    let dir = tempfile::tempdir().unwrap();
    for round in 0..ROUNDS {
        let server = support_harness::start_with_real_keystore(dir.path()).await;
        let mut subscriber = writing_connection(&server, round).await;
        let subscribe = RequestBody::Subscribe(SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: Some(vec![server.default_space]),
                memory_ids: None,
            },
            include_history: true,
            from_cursor: None,
            max_inflight: 100,
            act_as: None,
        });
        send(
            &mut subscriber,
            Frame::new(subscribe.opcode().as_u16(), FLAG_EOS, 5, subscribe.encode()),
        )
        .await;
        let opener = tokio::time::timeout(Duration::from_secs(10), read_frame(&mut subscriber))
            .await
            .unwrap_or_else(|_| panic!("round {round}: the subscription never opened"));
        assert!(
            support_harness::is_subscription_opener(&opener),
            "round {round}: SUBSCRIBE answered {opener:?}"
        );

        let mut writer = receipt_support::connect(&server).await;
        let in_flight = encode(&format!("Grace wrote back from Paris on visit {round}."));
        send(
            &mut writer,
            Frame::new(in_flight.opcode().as_u16(), FLAG_EOS, 3, in_flight.encode()),
        )
        .await;

        stop_within_budget(server, round).await;
        assert_every_store_closed(dir.path(), round);
        drop((subscriber, writer));
    }
}
