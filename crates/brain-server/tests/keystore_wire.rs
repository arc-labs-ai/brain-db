//! The deployment keystore, over the wire.
//!
//! Every other harness test runs on the in-process fixture key sources, which
//! hold their material in a map and therefore prove nothing about key
//! handling. This file runs one shard on the key material `[keystore]`
//! provisions — namespace-local keystore files, a filesystem write-once replica
//! for the destruction log, and a signing seed created on first boot — and
//! asserts that a write lands through it and reads back.
//!
//! What it pins, which a unit test cannot: that the whole chain is connected.
//! Config, `shard::keys::open`, the `NamespaceKeySources` factory, the key
//! sources `NamespaceStores::get` attaches, the key minted for an exact space
//! generation, the subject data key minted at its first seal, and the
//! mention that seals the spelling under it.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_protocol::SchemaScope;
use brain_protocol::{
    EncodeRequest, EntityCreateRequest, EntityGetRequest, EntityResolveRequest,
    ResolutionOutcomeWire, SpaceCreateRequest,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

/// `Person`'s entity-type id: the first type of the fixture vocabulary each
/// test declares on a fresh store.
const PERSON_TYPE_ID: u32 = 1;

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Frame helpers
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("decode header")
        .payload_len_u32() as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload");
    }
    let (frame, rest) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    debug_assert!(rest.is_empty());
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "wire-tester".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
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

/// Send one request frame, read one response. Returns the decoded
/// response body alongside the wire opcode for sanity checks.
async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    let payload = support_harness::operation_payload(&req, None);
    send_frame(client, Frame::new(opcode, FLAG_EOS, stream_id, payload)).await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

/// Register the default caller's namespace on the shard before it boots.
fn prepare_namespace(data_dir: &std::path::Path) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("shard directories");
    let db =
        brain_metadata::MetadataDb::open(shard_root.join("metadata.redb")).expect("shard registry");
    let txn = db.write_txn().expect("write namespace");
    brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 1)
        .expect("register test namespace");
    txn.commit().expect("commit namespace");
}

/// A write lands on real key material, and the name comes back.
///
/// A deployment with no keystore cannot mint the key for an exact space
/// generation, so no space is provisioned and no entity can be written into
/// one. Reading the spelling back is what proves the key material was used
/// rather than merely present.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deployment_on_real_key_material_seals_and_reads_an_entity_name() {
    let data_dir = tempfile::tempdir().expect("tmp");
    prepare_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;

    // The destruction-log replica is where the config named it, and the
    // signing seed was created in the configured keystore directory. Each
    // namespace's custody files live inside its directory on the owning shard.
    assert!(data_dir.path().join("keystore").is_dir());
    assert!(data_dir.path().join("destruction-log").is_dir());
    assert!(data_dir
        .path()
        .join("keystore")
        .join("destruction_log_seed")
        .is_file());

    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    // SPACE_CREATE publishes the exact generation and mints its key; every
    // entity and memory write lands in it.
    let (op, resp) = round_trip(
        &mut client,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        }),
    )
    .await;
    match resp {
        ResponseBody::SpaceCreate(created) if op == Opcode::SpaceCreateResp.as_u16() => {
            assert!(created.created);
        }
        other => panic!("space creation on real key material failed: {other:?}"),
    }
    let (_, body) = round_trip(
        &mut client,
        5,
        support_harness::fixture_vocabulary_upload("test", SchemaScope::Space, None),
    )
    .await;
    support_harness::assert_vocabulary_declared(&body);

    let (op, resp) = round_trip(
        &mut client,
        3,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: "Priya Raman".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        }),
    )
    .await;
    let entity_id = match resp {
        ResponseBody::EntityCreate(r) if op == Opcode::EntityCreateResp.as_u16() => r.entity_id,
        other => panic!("entity create on real key material failed: 0x{op:04x} {other:?}"),
    };

    let (op, resp) = round_trip(
        &mut client,
        5,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        }),
    )
    .await;
    match resp {
        ResponseBody::EntityGet(r) if op == Opcode::EntityGetResp.as_u16() => assert_eq!(
            r.entity.canonical_name.as_deref(),
            Some("Priya Raman"),
            "the spelling comes back from a mention sealed under a subject data key \
             wrapped under this namespace's own scope key"
        ),
        other => panic!("entity get failed: 0x{op:04x} {other:?}"),
    }

    // The name finds the entity: its tag is keyed by the space's own key.
    let (op, resp) = round_trip(
        &mut client,
        9,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Priya Raman".into(),
            resolution_context: String::new(),
            entity_type_hint: PERSON_TYPE_ID,
            allow_create: false,
            act_as: None,
        }),
    )
    .await;
    match resp {
        ResponseBody::EntityResolve(r) if op == Opcode::EntityResolveResp.as_u16() => {
            assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved, "{r:?}");
            assert_eq!(r.resolved_entity, entity_id);
        }
        other => panic!("entity resolve failed: 0x{op:04x} {other:?}"),
    }

    let (op, resp) = round_trip(
        &mut client,
        7,
        RequestBody::Encode(EncodeRequest {
            text: "Priya works with the platform team".into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    assert_eq!(
        op,
        Opcode::EncodeResp.as_u16(),
        "a memory write on real key material must land: {resp:?}"
    );

    // The shard catalog identifies the namespace directories containing
    // exact-generation custody.
    let shard_root = data_dir.path().join("0");
    let namespaces: Vec<_> = brain_storage::load_catalog(&shard_root)
        .expect("the shard catalog names every namespace directory")
        .into_iter()
        .map(|entry| brain_storage::NamespacePaths::at(&shard_root, entry.uuid))
        .filter(|paths| paths.root().is_dir())
        .collect();
    assert!(
        !namespaces.is_empty(),
        "a namespace that was written to has a directory of its own"
    );
    for ns in &namespaces {
        assert!(
            !ns.registry_spaces_keystore().exists(),
            "resolving a namespace mints no key: every key belongs to one space, and this \
             space's keys are its generation's custody: {}",
            ns.root().display()
        );
        assert!(
            ns.spaces_keystore().starts_with(ns.root()),
            "and it is reachable from that one directory and nowhere else"
        );
    }
    // spaces.keystore holds exact-generation custody for the published space.
    assert!(
        namespaces.iter().any(|ns| ns.spaces_keystore().is_file()),
        "space publication persisted exact-generation custody"
    );

    server.stop().await;
}
