use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::envelope::{RequestEnvelope, ResponseEnvelope};
use brain_protocol::{Frame, Opcode};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const FLAG_EOS: u8 = 1 << 7;

async fn read_one_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = u32::from_be_bytes([0, header[16], header[17], header[18]]) as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload read");
    }
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "receipt-wire-tester".into(),
        supported_versions: vec![brain_protocol::VERSION],
        capabilities: HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        },
        client_connection_token: None,
    };
    send_frame(
        client,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(hello).encode(),
        ),
    )
    .await;
    let welcome = read_one_frame(client).await;
    assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
    let auth = AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    };
    send_frame(
        client,
        Frame::new(
            Opcode::Auth.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Auth(auth).encode(),
        ),
    )
    .await;
    let auth_ok = read_one_frame(client).await;
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

pub async fn connect(server: &crate::support_harness::Server) -> TcpStream {
    let mut stream = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut stream, &server.token).await;
    stream
}

pub async fn raw_call(
    client: &mut TcpStream,
    id: u32,
    opcode: Opcode,
    payload: Vec<u8>,
) -> (ResponseEnvelope, ResponseBody) {
    send_frame(client, Frame::new(opcode.as_u16(), FLAG_EOS, id, payload)).await;
    let frame = read_one_frame(client).await;
    let (envelope, payload) =
        ResponseEnvelope::decode_prefix(&frame.payload).expect("response envelope");
    let body = ResponseBody::decode(
        Opcode::from_u16(frame.header.opcode_u16()).expect("response opcode"),
        payload,
    )
    .expect("response body");
    (envelope, body)
}

pub async fn call(
    client: &mut TcpStream,
    id: u32,
    request: RequestBody,
    metadata: RequestEnvelope,
) -> (ResponseEnvelope, ResponseBody) {
    let mut payload = Vec::new();
    metadata
        .encode_into(&mut payload)
        .expect("request envelope");
    payload.extend(request.encode());
    raw_call(client, id, request.opcode(), payload).await
}

pub async fn create_space(client: &mut TcpStream) {
    let (_, response) = call(
        client,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
        }),
        RequestEnvelope::default(),
    )
    .await;
    assert!(matches!(response, ResponseBody::SpaceCreate(created) if created.created));
}
