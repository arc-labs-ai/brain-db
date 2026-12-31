#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

#[cfg(feature = "wal-crash-test-hooks")]
use tracing::Instrument;

use brain_core::{SpaceId, SubjectId};
use brain_crypto::{FileReplica, KeyId, SignedRecord, WriteOnceReplica};
use brain_metadata::api_keys::bits;
use brain_metadata::erasure_receipt::{ReceiptLog, ERASURE_RECEIPTS_FILE};
use brain_planner::executor::context::{NamespaceKeyError, NamespaceKeySources, NamespaceKeys};
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{RequestBody, SpaceCreateRequest, SpaceDeleteRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EncodeRequest, ErrorCategoryWire, ErrorCodeWire, Frame, Opcode, RecallRequest,
    SpaceStatusRequest, WaitMode,
};
use brain_server::config::{self, KeystoreConfig};
use brain_server::shard::keys::{self, CustodyReplica, KeystoreKeySources};
use brain_server::shard::quarantine::HeldRecords;
use brain_server::shard::{ShardHandle, WorkerAction};
use brain_storage::wal::{Wal, WalReader};
use brain_storage::{load_catalog, NamespacePaths, NamespaceUuid, ShardPaths};
use brain_workers::WorkerKind;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Notify;

mod support_derived;
mod support_harness;

use support_derived::{read_one_frame, Client, Space, FLAG_EOS, POLL_DEADLINE};
use support_harness::{start_with_real_keystore, Server};

const NAMESPACE: &str = "custody-recovery";
const TEXT: &str = "The cobalt observatory tracks winter constellations";

struct Native {
    socket: TcpStream,
    next_stream: u32,
}

impl Native {
    async fn connect(server: &Server, namespace: &str, space: [u8; 16]) -> Self {
        let token = server.mint(namespace, space, bits::FULL);
        let mut client = Self {
            socket: TcpStream::connect(server.data_plane_addr).await.unwrap(),
            next_stream: 1,
        };
        let hello = RequestBody::Hello(HelloPayload {
            client_id: "custody-recovery".into(),
            protocol_version: brain_protocol::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        });
        let welcome = client.exchange(&hello, 0, hello.encode()).await;
        assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
        let auth = RequestBody::Auth(AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(token),
        });
        let accepted = client.exchange(&auth, 0, auth.encode()).await;
        assert_eq!(accepted.header.opcode_u16(), Opcode::AuthOk.as_u16());
        client
    }

    async fn exchange(&mut self, req: &RequestBody, stream: u32, payload: Vec<u8>) -> Frame {
        let frame = Frame::new(req.opcode().as_u16(), FLAG_EOS, stream, payload);
        self.socket.write_all(&frame.encode()).await.unwrap();
        read_one_frame(&mut self.socket).await
    }

    async fn call(&mut self, req: RequestBody) -> ResponseBody {
        let stream = self.next_stream;
        self.next_stream += 2;
        let frame = self
            .exchange(&req, stream, support_harness::operation_payload(&req, None))
            .await;
        ResponseBody::decode(
            Opcode::from_u16(frame.header.opcode_u16()).unwrap(),
            support_harness::operation_response(&frame.payload),
        )
        .unwrap()
    }

    async fn create_space(&mut self) {
        let reply = self.call(space_create()).await;
        assert!(
            matches!(&reply, ResponseBody::SpaceCreate(r) if r.created),
            "{reply:?}"
        );
    }

    /// Wait until the connection's space has no write or derivation work
    /// outstanding.
    async fn wait_quiescent(&mut self) {
        tokio::time::timeout(POLL_DEADLINE, async {
            loop {
                let status = self
                    .call(RequestBody::SpaceStatus(SpaceStatusRequest {
                        act_as: None,
                    }))
                    .await;
                match status {
                    ResponseBody::SpaceStatus(status) if status.quiescent => return,
                    ResponseBody::SpaceStatus(_) => {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                    other => panic!("SPACE_STATUS failed: {other:?}"),
                }
            }
        })
        .await
        .expect("the space becomes quiescent");
    }

    async fn call_under_pressure(&mut self, request: impl Fn() -> RequestBody) -> ResponseBody {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let reply = self.call(request()).await;
                if !matches!(&reply, ResponseBody::Error(error) if error.code == ErrorCodeWire::Overloaded) {
                    return reply;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("namespace-store admission stayed saturated under pressure")
    }
}

fn space_create() -> RequestBody {
    RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    })
}

fn encode() -> RequestBody {
    encode_text(TEXT)
}

fn encode_text(text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn recall() -> RequestBody {
    recall_text(TEXT, false)
}

fn recall_text(text: &str, trace: bool) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        cue_text: text.into(),
        subject_name: String::new(),
        max_results: 10,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: brain_protocol::ops::memory::MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        trace,
        act_as: None,
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

async fn assert_write_and_recall(client: &mut Native) {
    assert_write_and_recall_text(client, TEXT, false).await;
}

async fn assert_write_and_recall_text(client: &mut Native, text: &str, under_pressure: bool) {
    let reply = if under_pressure {
        client.call_under_pressure(|| encode_text(text)).await
    } else {
        client.call(encode_text(text)).await
    };
    let ResponseBody::Encode(encoded) = reply else {
        panic!(
            "ENCODE failed after re-anchor: {reply:?}; {:?}",
            operation_failures(&reply)
        );
    };
    let reply = if under_pressure {
        client
            .call_under_pressure(|| recall_text(text, false))
            .await
    } else {
        client.call(recall_text(text, false)).await
    };
    let ResponseBody::Recall(recalled) = reply else {
        panic!(
            "RECALL failed after re-anchor: {reply:?}; {:?}",
            operation_failures(&reply)
        );
    };
    assert!(
        recalled
            .memories
            .iter()
            .any(|m| m.memory_id == encoded.memory_id && m.text == text),
        "{recalled:?}"
    );
}

struct Fixture {
    data: tempfile::TempDir,
    space: [u8; 16],
    paths: NamespacePaths,
}

impl Fixture {
    async fn new() -> Self {
        support_harness::install_multi_namespace_bounds();
        let data = tempfile::tempdir().unwrap();
        let server = start_with_real_keystore(data.path()).await;
        let space = *uuid::Uuid::now_v7().as_bytes();
        let mut client = Native::connect(&server, NAMESPACE, space).await;
        client.create_space().await;
        drop(client);
        server.stop().await;
        let paths = namespace_paths(data.path(), NAMESPACE);
        Self { data, space, paths }
    }

    async fn start(&self) -> Server {
        start_with_real_keystore(self.data.path()).await
    }

    async fn connect(&self, server: &Server) -> Native {
        Native::connect(server, NAMESPACE, self.space).await
    }

    fn replica(&self, replica: CustodyReplica) -> PathBuf {
        replica_path(self.data.path(), &self.paths, replica)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColdLossState {
    Waiting,
    Armed,
    Fired,
}

struct ColdReplicaLoss {
    address: NamespaceUuid,
    path: PathBuf,
    state: Mutex<ColdLossState>,
}

impl ColdReplicaLoss {
    async fn start(fixture: &Fixture, replica: CustodyReplica) -> (Server, Arc<Self>) {
        let loss = Arc::new(Self {
            address: fixture.paths.uuid(),
            path: fixture.replica(replica),
            state: Mutex::new(ColdLossState::Waiting),
        });
        let server =
            support_harness::start_with_wrapped_real_key_sources(fixture.data.path(), |real| {
                Arc::new(ColdOpenKeys {
                    real,
                    loss: loss.clone(),
                })
            })
            .await;
        (server, loss)
    }

    async fn warm_and_arm(&self, client: &mut Native) {
        assert_empty_recall(client).await;
        assert!(self.path.is_dir(), "{:?}", self.path);
        let mut state = self.state.lock().unwrap();
        assert_eq!(*state, ColdLossState::Waiting);
        *state = ColdLossState::Armed;
    }

    fn assert_fired(&self) {
        assert_eq!(*self.state.lock().unwrap(), ColdLossState::Fired);
        assert!(!self.path.try_exists().unwrap(), "{:?}", self.path);
    }
}

struct ColdOpenKeys {
    real: Arc<KeystoreKeySources>,
    loss: Arc<ColdReplicaLoss>,
}

impl NamespaceKeySources for ColdOpenKeys {
    fn key_sources(&self, paths: &NamespacePaths) -> Result<NamespaceKeys, NamespaceKeyError> {
        if paths.uuid() == self.loss.address {
            let mut state = self.loss.state.lock().unwrap();
            if *state == ColdLossState::Armed {
                fs::remove_dir_all(&self.loss.path).unwrap();
                *state = ColdLossState::Fired;
            }
        }
        self.real.key_sources(paths)
    }

    fn release(&self, address: NamespaceUuid) {
        self.real.release(address);
    }
}

fn namespace_paths(data: &Path, namespace: &str) -> NamespacePaths {
    let shard = data.join("0");
    let entry = load_catalog(&shard)
        .unwrap()
        .into_iter()
        .find(|entry| entry.name == namespace)
        .expect("namespace has a durable address");
    NamespacePaths::at(shard, entry.uuid)
}

fn replica_path(data: &Path, paths: &NamespacePaths, replica: CustodyReplica) -> PathBuf {
    data.join("destruction-log")
        .join(paths.uuid().to_string())
        .join(replica.as_str())
}

/// The spaces keystore that opening `state` against the re-anchored `replica`
/// produces: the open rule applies the attestation and keeps every key.
fn keystore_after_attestation(fixture: &Fixture, replica: &Path, state: &[u8]) -> Vec<u8> {
    let copy = tempfile::tempdir().unwrap();
    for entry in fs::read_dir(fixture.data.path()).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            fs::copy(entry.path(), copy.path().join(entry.file_name())).unwrap();
        }
    }
    copy_tree(
        &fixture.data.path().join("keystore"),
        &copy.path().join("keystore"),
    );
    copy_tree(
        replica,
        &replica_path(copy.path(), &fixture.paths, CustodyReplica::Spaces),
    );
    let paths = NamespacePaths::at(copy.path().join("0"), fixture.paths.uuid());
    let keystore = paths.spaces_keystore();
    fs::create_dir_all(keystore.parent().unwrap()).unwrap();
    fs::write(&keystore, state).unwrap();
    let config = KeystoreConfig {
        dir: Some(copy.path().join("keystore")),
        replica_dir: Some(copy.path().join("destruction-log")),
        signing_seed: None,
    };
    drop(
        keys::open(&config, copy.path(), None)
            .unwrap()
            .open_generation_custody_existing(&paths)
            .unwrap(),
    );
    fs::read(&keystore).unwrap()
}

fn file_stamp(path: &Path) -> Option<(u64, SystemTime)> {
    match fs::metadata(path) {
        Ok(metadata) => Some((metadata.len(), metadata.modified().unwrap())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => panic!("stat {}: {error}", path.display()),
    }
}

fn replica_bytes(path: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fs::read_dir(path)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (
                PathBuf::from(entry.file_name()),
                fs::read(entry.path()).unwrap(),
            )
        })
        .collect()
}

#[track_caller]
fn assert_lost(reply: ResponseBody, namespace: NamespaceUuid) {
    let ResponseBody::Error(ref error) = reply else {
        panic!("expected custody refusal for {namespace}: {reply:?}");
    };
    assert_eq!(
        error.code,
        ErrorCodeWire::UnrecoverableInternal,
        "{namespace}: {error:?}; {:?}",
        operation_failures(&reply)
    );
    assert_eq!(error.code as u16, 0x00A1);
    assert_eq!(error.category, ErrorCategoryWire::OperatorIntervention);
    assert!(error.message.contains(&namespace.to_string()), "{error:?}");
    assert!(error.message.contains("/custody/re-anchor"), "{error:?}");
    assert_eq!(error.retry_after_ms, None);
}

async fn admin(server: &Server, path: &str, body: Value, authenticated: bool) -> (u16, Value) {
    admin_at(server.admin_addr, path, body, authenticated).await
}

async fn admin_at(addr: SocketAddr, path: &str, body: Value, authenticated: bool) -> (u16, Value) {
    let mut socket = TcpStream::connect(addr).await.unwrap();
    let body = body.to_string();
    let auth = if authenticated {
        "authorization: Bearer test-admin-token\r\n"
    } else {
        ""
    };
    let request = format!(
        "POST {path} HTTP/1.1\r\nhost: localhost\r\n{auth}content-type: application/json\r\n\
         content-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    socket.write_all(request.as_bytes()).await.unwrap();
    let mut bytes = Vec::new();
    socket.read_to_end(&mut bytes).await.unwrap();
    let response = String::from_utf8(bytes).unwrap();
    let (headers, body) = response.split_once("\r\n\r\n").unwrap();
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    let value =
        serde_json::from_str(body).unwrap_or_else(|error| panic!("{headers}\n{body}\n{error}"));
    (status, value)
}

async fn reanchor(
    server: &Server,
    namespace: NamespaceUuid,
    replica: &str,
    head: u64,
    authenticated: bool,
) -> (u16, Value) {
    reanchor_at(server.admin_addr, namespace, replica, head, authenticated).await
}

async fn reanchor_at(
    addr: SocketAddr,
    namespace: NamespaceUuid,
    replica: &str,
    head: u64,
    authenticated: bool,
) -> (u16, Value) {
    admin_at(
        addr,
        &format!("/v1/admin/namespaces/{namespace}/custody/re-anchor"),
        json!({"replica": replica, "attest_head": head}),
        authenticated,
    )
    .await
}

fn assert_problem(reply: (u16, Value), status: u16, code: &str) -> Value {
    assert_eq!(reply.0, status, "{}", reply.1);
    assert_eq!(reply.1["code"], code, "{}", reply.1);
    reply.1
}

fn assert_reanchored(
    reply: (u16, Value),
    namespace: NamespaceUuid,
    head: u64,
    held_replayed: usize,
) {
    assert_eq!(reply.0, 200, "{}", reply.1);
    assert_eq!(
        reply.1,
        json!({
            "namespace": namespace.to_string(),
            "replica": "spaces",
            "attested_head": head,
            "first_seq": head + 1,
            "records_lost": head,
            "pending_carried": 0,
            "assurance": "attested, not proven",
            "quarantine": "lifted",
            "held_replayed": held_replayed,
        }),
        "{:?}",
        LOG.get().map(|_| log_events("WARN"))
    );
}

fn records(path: &Path) -> Vec<SignedRecord> {
    FileReplica::open_existing(path)
        .unwrap()
        .read_from(1)
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn missing_custody_replicas_fail_closed() {
    install_log_capture();
    assert_runtime_delete_enters_quarantine().await;
    let mut boot_cases = Vec::new();
    let mut runtime_cases = Vec::new();
    for replica in CustodyReplica::ALL {
        let fixture = Fixture::new().await;
        let paths = &fixture.paths;
        assert!(paths.spaces_keystore().is_file());
        assert!(!paths.registry_spaces_keystore().try_exists().unwrap());
        if replica == CustodyReplica::RegistrySpaces {
            continue;
        }
        let path = fixture.replica(replica);
        fs::remove_dir_all(&path).unwrap();
        let server = fixture.start().await;
        assert_ready(&server).await;
        let stores = [paths.metadata_db(), paths.aids_cache()];
        let before = stores.each_ref().map(|path| file_stamp(path));
        let mut first = fixture.connect(&server).await;
        let mut second = fixture.connect(&server).await;
        assert_lost(first.call(encode()).await, paths.uuid());
        assert_lost(first.call(recall()).await, paths.uuid());
        let (a, b) = tokio::join!(first.call(encode()), second.call(encode()));
        assert_lost(a, paths.uuid());
        assert_lost(b, paths.uuid());
        boot_cases.push(replica);
        let refusals = custody_refusals(paths.uuid());
        assert_eq!(refusals.len(), 4, "{refusals:?}");
        assert!(
            refusals
                .iter()
                .all(|detail| detail.starts_with("keystore.quarantined:")),
            "{refusals:?}"
        );
        assert!(!path.try_exists().unwrap(), "refusal recreated {path:?}");
        assert_eq!(stores.each_ref().map(|path| file_stamp(path)), before);
        assert_eq!(
            quarantine_events(paths.uuid(), "WARN", "namespace quarantined:").len(),
            1
        );
        drop((first, second));
        server.stop().await;

        let runtime = Fixture::new().await;
        let path = runtime.replica(replica);
        let server = runtime.start().await;
        fs::remove_dir_all(&path).unwrap();
        let mut client = runtime.connect(&server).await;
        let address = runtime.paths.uuid();
        assert_lost(client.call(encode()).await, address);
        assert_runtime_quarantined(address);
        let stores = [runtime.paths.metadata_db(), runtime.paths.aids_cache()];
        let after_first = stores.each_ref().map(|path| file_stamp(path));
        assert_lost(client.call(encode()).await, address);
        assert_runtime_quarantined(address);
        runtime_cases.push((replica, custody_refusals(address)));
        assert_eq!(stores.each_ref().map(|path| file_stamp(path)), after_first);

        let registry = server.handles[0].space_registry_sample().await.unwrap();
        assert_lost(
            client
                .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
                    act_as: None,
                }))
                .await,
            address,
        );
        assert_runtime_quarantined(address);
        assert_eq!(stores.each_ref().map(|path| file_stamp(path)), after_first);
        assert_eq!(
            server.handles[0]
                .space_registry_sample()
                .await
                .unwrap()
                .cold_opens(),
            registry.cold_opens()
        );
        assert!(!path.try_exists().unwrap());
        assert_runtime_reanchor(&server, address, replica.as_str()).await;
        assert_write_and_recall_text(&mut client, TEXT, true).await;
        drop(client);
        server.stop().await;
    }
    let expected = [CustodyReplica::Spaces];
    assert_eq!(boot_cases, expected);
    assert_eq!(
        runtime_cases
            .iter()
            .map(|(replica, _)| *replica)
            .collect::<Vec<_>>(),
        expected
    );
    for (replica, refusals) in runtime_cases {
        assert_eq!(refusals.len(), 2, "{replica:?}: {refusals:?}");
        // The first refusal names the lost replica when a write finds it, or
        // the quarantine when opening the generation already confirmed it.
        assert!(
            refusals[0].starts_with("keystore.replica_lost:")
                || refusals[0].starts_with("keystore.quarantined:"),
            "{replica:?}: {refusals:?}"
        );
        assert!(
            refusals[1].starts_with("keystore.quarantined:"),
            "{replica:?}: second ENCODE rechecked custody: {refusals:?}"
        );
    }
    assert_runtime_loss_after_eviction().await;
    assert_hot_destruction_quarantines_and_recovers().await;
}

async fn assert_runtime_delete_enters_quarantine() {
    let fixture = Fixture::new().await;
    let server = fixture.start().await;
    let mut client = fixture.connect(&server).await;
    let address = fixture.paths.uuid();
    let path = fixture.replica(CustodyReplica::Spaces);
    let stores = [fixture.paths.metadata_db(), fixture.paths.aids_cache()];
    let shard = &server.handles[0];
    pause_completed_audit_sweeper(shard).await;
    // The space is resident, so the delete reaches its lane with custody
    // already open; a delete whose custody replica is gone still opens and
    // stages nothing.
    let ResponseBody::Recall(_) = client.call(recall()).await else {
        panic!("the space opens before its custody replica is removed");
    };
    let opens = shard.space_registry_sample().await.unwrap().cold_opens();
    let before = stores.each_ref().map(|path| file_stamp(path));
    fs::remove_dir_all(&path).unwrap();

    assert_lost(
        client
            .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
                act_as: None,
            }))
            .await,
        address,
    );
    assert_runtime_quarantined(address);
    assert_eq!(stores.each_ref().map(|path| file_stamp(path)), before);
    assert_eq!(
        shard.space_registry_sample().await.unwrap().cold_opens(),
        opens
    );
    assert!(!path.try_exists().unwrap());

    drop(client);
    server.stop().await;
}

async fn pause_completed_audit_sweeper(shard: &ShardHandle) {
    let mut last = None;
    let completed = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let snapshot = shard.scheduler_snapshot().await.unwrap();
            let ready = snapshot.iter().any(|(_, kind, metrics)| {
                *kind == WorkerKind::AuditLogSweeper
                    && metrics.cycles_total >= 1
                    && metrics.errors_total == 0
                    && metrics.panics_total == 0
            });
            last = Some(snapshot);
            if ready {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(completed.is_ok(), "audit sweeper boot cycle: {last:?}");
    assert!(shard
        .worker_control("audit_log_sweeper".into(), WorkerAction::Pause)
        .await
        .unwrap());
}

async fn wait_for_runtime_quarantine_warning(address: NamespaceUuid) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let changed = LOG_CHANGED.notified();
            if !quarantine_events(address, "WARN", "namespace quarantined:").is_empty() {
                break;
            }
            changed.await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("namespace {address} did not emit a quarantine WARN"));
}

fn assert_runtime_quarantined(address: NamespaceUuid) {
    let warnings = quarantine_events(address, "WARN", "namespace quarantined:");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(warnings[0]["fields"]["cause"], "custody_lost");
    assert!(quarantine_events(address, "WARN", "namespace store refused").is_empty());
    assert!(quarantine_events(
        address,
        "ERROR",
        "this namespace's keystore could not be opened"
    )
    .is_empty());
}

async fn assert_runtime_reanchor(server: &Server, address: NamespaceUuid, replica: &str) {
    let mismatch = assert_problem(
        reanchor(server, address, replica, u64::MAX, true).await,
        409,
        "custody.attestation_mismatch",
    );
    let head = mismatch["applied_through"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let (status, body) = reanchor(server, address, replica, head, true).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["quarantine"], "lifted", "{body}");
    assert_eq!(body["held_replayed"], 0, "{body}");
}

async fn assert_runtime_loss_after_eviction() {
    let fixture = Fixture::new().await;
    let (server, loss) = ColdReplicaLoss::start(&fixture, CustodyReplica::Spaces).await;
    let mut client = fixture.connect(&server).await;
    loss.warm_and_arm(&mut client).await;
    evict_generation(&server, "custody-spaces-pressure").await;
    let address = fixture.paths.uuid();
    assert_lost(client.call_under_pressure(encode).await, address);
    loss.assert_fired();
    wait_for_runtime_quarantine_warning(address).await;
    assert_runtime_quarantined(address);
    assert_runtime_reanchor(&server, address, "spaces").await;
    drop(client);
    server.stop().await;
}

async fn assert_empty_recall(client: &mut Native) {
    let reply = client.call_under_pressure(recall).await;
    assert!(
        matches!(&reply, ResponseBody::Recall(result) if result.memories.is_empty()),
        "{reply:?}; {:?}",
        operation_failures(&reply)
    );
}

async fn evict_generation(server: &Server, first_pressure_namespace: &str) {
    use brain_core::bounds::{active, space_registry_bounds};

    let shard = &server.handles[0];
    let before = shard.space_registry_sample().await.unwrap().evictions();
    let bounds = active();
    let capacity = space_registry_bounds(bounds, bounds.requests_per_shard).max_resident();
    for i in 0..capacity {
        let namespace = if i == 0 {
            first_pressure_namespace
        } else {
            "custody-eviction-pressure"
        };
        let space = *uuid::Uuid::now_v7().as_bytes();
        let mut other = Native::connect(server, namespace, space).await;
        let reply = other.call_under_pressure(space_create).await;
        assert!(
            matches!(&reply, ResponseBody::SpaceCreate(r) if r.created),
            "{reply:?}; {:?}",
            operation_failures(&reply)
        );
        assert_empty_recall(&mut other).await;
    }
    assert_eq!(
        shard.space_registry_sample().await.unwrap().evictions(),
        before + 1
    );
}

async fn assert_hot_destruction_quarantines_and_recovers() {
    let fixture = Fixture::new().await;
    let server = fixture.start().await;
    let space = Space::new(NAMESPACE, "hot-erased-subject");
    let subject_name = "hot-custody-subject";
    let text = "Private material in a hot generation";
    let mut subject_client = Client::connect(&server, &[NAMESPACE]).await;
    subject_client.create_space(space, subject_name).await;
    let original = subject_client.encode(space, subject_name, text).await;
    let subject =
        SubjectId::derive_from_string(NAMESPACE, SpaceId::from(space.id()), subject_name).unwrap();
    let subject_hex: String = subject
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let path = fixture.replica(CustodyReplica::Spaces);
    fs::remove_dir_all(&path).unwrap();

    let (status, problem) = admin(
        &server,
        "/v1/erasure",
        json!({"namespace": NAMESPACE, "subject": {"hex": subject_hex}, "phase2_deadline_hours": 24}),
        true,
    )
    .await;
    assert_eq!(status, 500, "{problem}");
    assert_eq!(problem["type"], "about:blank", "{problem}");
    let detail = problem["detail"].as_str().unwrap();
    let address = fixture.paths.uuid();
    assert!(detail.contains(&address.to_string()), "{problem}");
    assert!(detail.contains("/custody/re-anchor"), "{problem}");
    assert_runtime_quarantined(address);

    let mut client = fixture.connect(&server).await;
    assert_lost(client.call(encode()).await, address);
    let refusals = custody_refusals(address);
    assert_eq!(refusals.len(), 1, "{refusals:?}");
    assert!(
        refusals[0].starts_with("keystore.quarantined:"),
        "{refusals:?}"
    );
    assert!(!path.try_exists().unwrap());

    let mismatch = assert_problem(
        reanchor(&server, address, "spaces", u64::MAX, true).await,
        409,
        "custody.attestation_mismatch",
    );
    let head = mismatch["applied_through"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let (status, body) = reanchor(&server, address, "spaces", head, true).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["quarantine"], "lifted", "{body}");
    // The space whose synced erasure faulted serves again: the lift applied
    // the erasure it logged.
    assert_write_and_recall(&mut client).await;
    // The failed erasure reached no space and issued no receipt; the operator
    // runs it again once custody is restored, on a quiescent namespace.
    client.wait_quiescent().await;
    let (status, erased) = admin(
        &server,
        "/v1/erasure",
        json!({"namespace": NAMESPACE, "subject": {"hex": subject_hex}, "phase2_deadline_hours": 24}),
        true,
    )
    .await;
    assert_eq!(status, 200, "{erased}");
    drop((client, subject_client));
    server.stop().await;

    let server = fixture.start().await;
    let mut subject_client = Client::connect(&server, &[NAMESPACE]).await;
    let RequestBody::Recall(mut request) = recall_text(text, false) else {
        unreachable!()
    };
    request.act_as = space.act_as(subject_name);
    let (_, reply) = subject_client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(recalled) = reply else {
        panic!("RECALL after erasure replay failed: {reply:?}");
    };
    assert!(recalled
        .memories
        .iter()
        .all(|memory| memory.memory_id != original.memory_id));

    let published = records(&path);
    assert!(published.len() >= 2, "{published:?}");
    let attestation = &published[0].record;
    assert_eq!(
        attestation.key_id,
        KeyId::reanchor_attestation(head, &attestation.prev)
    );
    let config = KeystoreConfig {
        dir: Some(fixture.data.path().join("keystore")),
        replica_dir: Some(fixture.data.path().join("destruction-log")),
        signing_seed: None,
    };
    let verifier = keys::open(&config, fixture.data.path(), None)
        .unwrap()
        .verifier();
    for (offset, record) in published.iter().enumerate() {
        assert_eq!(record.record.seq, head + 1 + offset as u64);
        verifier.verify(record).unwrap();
    }
    let mut client = Native::connect(&server, NAMESPACE, *uuid::Uuid::now_v7().as_bytes()).await;
    client.create_space().await;
    assert_write_and_recall(&mut client).await;
    drop((client, subject_client));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn genesis_reanchor_restores_writes_and_new_namespaces_create_replicas() {
    let fixture = Fixture::new().await;
    fs::remove_dir_all(fixture.replica(CustodyReplica::Spaces)).unwrap();
    let server = fixture.start().await;
    let namespace = fixture.paths.uuid();
    let problem = assert_problem(
        reanchor(&server, namespace, "spaces", 1, true).await,
        409,
        "custody.attestation_mismatch",
    );
    assert_eq!(problem["applied_through"], "0");
    assert!(!fixture
        .replica(CustodyReplica::Spaces)
        .try_exists()
        .unwrap());
    assert_reanchored(
        reanchor(&server, namespace, "spaces", 0, true).await,
        namespace,
        0,
        0,
    );
    let mut client = fixture.connect(&server).await;
    assert_write_and_recall(&mut client).await;

    let fresh = "custody-fresh";
    let mut second = Native::connect(&server, fresh, *uuid::Uuid::now_v7().as_bytes()).await;
    second.create_space().await;
    assert_write_and_recall(&mut second).await;
    drop((client, second));
    server.stop().await;
    let paths = namespace_paths(fixture.data.path(), fresh);
    assert!(replica_path(fixture.data.path(), &paths, CustodyReplica::Spaces).is_dir());
    if paths.registry_spaces_keystore().try_exists().unwrap() {
        assert!(replica_path(fixture.data.path(), &paths, CustodyReplica::RegistrySpaces).is_dir());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reanchor_records_signed_loss_and_preserves_earlier_receipts() {
    install_log_capture();
    let fixture = Fixture::new().await;
    let server = fixture.start().await;
    let erased_space = Space::new(NAMESPACE, "erased-subject");
    let subject_name = "custody-subject";
    let mut eraser = Client::connect(&server, &[NAMESPACE]).await;
    eraser.create_space(erased_space, subject_name).await;
    eraser
        .encode(erased_space, subject_name, "Private material to erase")
        .await;
    // The erasure runs on a quiescent namespace: no derivation work holds the
    // shard's write budget it reserves against.
    tokio::time::timeout(POLL_DEADLINE, async {
        while !eraser
            .space_status(erased_space, subject_name)
            .await
            .quiescent
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the erased subject's space becomes quiescent");
    let subject =
        SubjectId::derive_from_string(NAMESPACE, SpaceId::from(erased_space.id()), subject_name)
            .unwrap();
    let subject_hex: String = subject
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let (status, receipt) = admin(
        &server,
        "/v1/erasure",
        json!({"namespace": NAMESPACE, "subject": {"hex": subject_hex}, "phase2_deadline_hours": 24}),
        true,
    )
    .await;
    assert_eq!(status, 200, "{receipt}");
    assert!(receipt["receipt"]
        .as_str()
        .is_some_and(|text| !text.is_empty()));
    let receipt_seq = receipt["receipt_seq"].as_u64().unwrap();
    drop(eraser);
    server.stop().await;

    let path = fixture.replica(CustodyReplica::Spaces);
    let originals = records(&path);
    let last = originals.last().expect("erasure advanced the spaces log");
    let head = last.record.seq;
    assert!(head >= 1);
    let prev = last.hash();
    let receipt_path = fixture.paths.root().join(ERASURE_RECEIPTS_FILE);
    let original_receipt = ReceiptLog::open(&receipt_path)
        .unwrap()
        .get(receipt_seq)
        .unwrap()
        .unwrap();
    assert_eq!(receipt["receipt"], original_receipt.receipt.render());
    fs::remove_dir_all(&path).unwrap();

    let server = fixture.start().await;
    let namespace = fixture.paths.uuid();
    let problem = assert_problem(
        reanchor(&server, namespace, "spaces", 0, true).await,
        409,
        "custody.attestation_mismatch",
    );
    let attested = problem["applied_through"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(head, attested);
    let held = HeldRecords::load(&fixture.paths).unwrap().len();
    assert_reanchored(
        reanchor(&server, namespace, "spaces", attested, true).await,
        namespace,
        head,
        held,
    );

    let published = records(&path);
    let [record] = published.as_slice() else {
        panic!("expected one attestation record: {published:?}");
    };
    assert_eq!(record.record.seq, head + 1);
    assert_eq!(record.record.prev, prev);
    assert_eq!(
        record.record.key_id,
        KeyId::reanchor_attestation(head, &prev)
    );
    let mut client = fixture.connect(&server).await;
    assert_write_and_recall(&mut client).await;
    drop(client);
    server.stop().await;

    let config = KeystoreConfig {
        dir: Some(fixture.data.path().join("keystore")),
        replica_dir: Some(fixture.data.path().join("destruction-log")),
        signing_seed: None,
    };
    let verifier = keys::open(&config, fixture.data.path(), None)
        .unwrap()
        .verifier();
    verifier.verify(record).unwrap();
    for original in &originals {
        verifier.verify(original).unwrap();
    }
    let receipts = ReceiptLog::open(&receipt_path).unwrap();
    assert!(receipts.verify_chain(verifier.as_bytes()).unwrap().0 >= receipt_seq);
    let persisted = receipts.get(receipt_seq).unwrap().unwrap();
    assert_eq!(persisted.receipt.hash(), original_receipt.receipt.hash());
    assert_eq!(persisted.signature, original_receipt.signature);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reanchor_preserves_existing_replica_and_survives_interruption() {
    let fixture = Fixture::new().await;
    let namespace = fixture.paths.uuid();
    let path = fixture.replica(CustodyReplica::Spaces);
    let keystore = fixture.paths.spaces_keystore();
    let bytes = replica_bytes(&path);
    let server = fixture.start().await;
    assert_problem(
        reanchor(&server, namespace, "spaces", 0, true).await,
        409,
        "custody.replica_present",
    );
    assert_eq!(replica_bytes(&path), bytes);
    assert_eq!(
        reanchor(&server, namespace, "spaces", 0, false).await.0,
        401
    );
    assert_problem(
        reanchor(&server, NamespaceUuid::allocate(), "spaces", 0, true).await,
        404,
        "custody.namespace_unknown",
    );
    assert_problem(
        reanchor(&server, namespace, "unknown", 0, true).await,
        400,
        "custody.invalid_body",
    );
    let entity = assert_problem(
        reanchor(&server, namespace, "entity", 0, true).await,
        400,
        "custody.invalid_body",
    );
    assert_eq!(
        entity["detail"], "replica must be spaces or registry-spaces",
        "{entity}"
    );
    server.stop().await;

    let state = fs::read(&keystore).unwrap();
    fs::remove_dir_all(&path).unwrap();
    let staging = path.with_file_name("spaces.reanchor-staging");
    fs::create_dir(&staging).unwrap();
    fs::write(staging.join("interrupted-record"), b"incomplete").unwrap();
    let server = fixture.start().await;
    let mut client = fixture.connect(&server).await;
    assert_lost(client.call(encode()).await, namespace);
    assert!(!path.try_exists().unwrap());
    assert_eq!(fs::read(&keystore).unwrap(), state);
    assert_reanchored(
        reanchor(&server, namespace, "spaces", 0, true).await,
        namespace,
        0,
        0,
    );
    assert!(!staging.try_exists().unwrap());
    assert_eq!(
        fs::read(&keystore).unwrap(),
        keystore_after_attestation(&fixture, &path, &state),
        "the lift's custody open applies the attestation and changes nothing else"
    );
    drop(client);
    server.stop().await;

    let server = fixture.start().await;
    let published = replica_bytes(&path);
    assert_problem(
        reanchor(&server, namespace, "spaces", 0, true).await,
        409,
        "custody.replica_present",
    );
    assert_eq!(replica_bytes(&path), published);
    let mut client = fixture.connect(&server).await;
    assert_write_and_recall(&mut client).await;
    drop(client);
    server.stop().await;

    let unquarantined = Fixture::new().await;
    let server = unquarantined.start().await;
    fs::remove_dir_all(unquarantined.replica(CustodyReplica::Spaces)).unwrap();
    let (status, body) = reanchor(&server, unquarantined.paths.uuid(), "spaces", 0, true).await;
    assert_eq!(status, 200, "{body}");
    // A background worker that opens the namespace first finds the loss and
    // quarantines it; the re-anchor then lifts it with nothing held.
    assert!(
        body["quarantine"] == "none" || body["quarantine"] == "lifted",
        "{body}"
    );
    assert_eq!(body["held_replayed"], 0, "{body}");
    server.stop().await;
}

#[derive(Clone, Copy)]
struct LogCapture;

static LOG: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
static LOG_CHANGED: Notify = Notify::const_new();

#[derive(Default)]
struct LiftProbe {
    paths: BTreeMap<String, PathBuf>,
    observations: BTreeMap<String, Vec<bool>>,
}

static LIFT_PROBE: OnceLock<Mutex<LiftProbe>> = OnceLock::new();

impl std::io::Write for LogCapture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        LOG.get().unwrap().lock().unwrap().extend_from_slice(bytes);
        LOG_CHANGED.notify_waiters();
        let signature = b"namespace quarantine lifted:";
        if bytes.windows(signature.len()).any(|part| part == signature) {
            let event: Value = serde_json::from_slice(bytes).unwrap();
            let address = event["fields"]["namespace"].as_str().unwrap();
            let mut probe = LIFT_PROBE.get_or_init(Mutex::default).lock().unwrap();
            if let Some(path) = probe.paths.get(address) {
                let hold_exists = path.try_exists().unwrap();
                probe
                    .observations
                    .entry(address.to_owned())
                    .or_default()
                    .push(hold_exists);
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn install_log_capture() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        LOG.get_or_init(Mutex::default);
        tracing::subscriber::set_global_default(
            tracing_subscriber::fmt()
                .json()
                .with_max_level(tracing::Level::INFO)
                .with_writer(|| LogCapture)
                .finish(),
        )
        .unwrap();
    });
}

fn quarantine_events(namespace: NamespaceUuid, level: &str, message_prefix: &str) -> Vec<Value> {
    log_events(level)
        .into_iter()
        .filter(|event| {
            event["fields"]["namespace"] == namespace.to_string()
                && event["fields"]["message"]
                    .as_str()
                    .is_some_and(|message| message.starts_with(message_prefix))
        })
        .collect()
}

fn log_events(level: &str) -> Vec<Value> {
    let log = LOG.get().unwrap().lock().unwrap();
    serde_json::Deserializer::from_slice(&log)
        .into_iter::<Value>()
        .map(Result::unwrap)
        .filter(|event| event["level"] == level)
        .collect()
}

fn operation_failures(reply: &ResponseBody) -> Vec<Value> {
    let ResponseBody::Error(error) = reply else {
        return Vec::new();
    };
    if LOG.get().is_none() {
        return Vec::new();
    }
    log_events("WARN")
        .into_iter()
        .filter(|event| {
            let fields = &event["fields"];
            fields["message"] == "operation failed"
                && fields["code"] == u64::from(error.code as u16)
                && fields["error"] == error.message
        })
        .collect()
}

fn custody_refusals(namespace: NamespaceUuid) -> Vec<String> {
    let address = namespace.to_string();
    log_events("WARN")
        .into_iter()
        .filter(|event| {
            event["fields"]["code"] == u64::from(ErrorCodeWire::UnrecoverableInternal as u16)
        })
        .filter_map(|event| {
            let detail = event["fields"]["detail"].as_str()?;
            detail.contains(&address).then(|| detail.to_owned())
        })
        .collect()
}

async fn assert_ready(server: &Server) {
    let mut socket = TcpStream::connect(server.admin_addr).await.unwrap();
    socket
        .write_all(b"GET /readyz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut response = String::new();
    socket.read_to_string(&mut response).await.unwrap();
    assert_eq!(
        response.split_whitespace().nth(1),
        Some("200"),
        "{response}"
    );
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let destination = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &destination);
        } else {
            fs::copy(entry.path(), destination).unwrap();
        }
    }
}

const HELD_TEXTS: [&str; 3] = [
    "The cobalt observatory catalogued an Andromeda transit",
    "The cobalt observatory calibrated a spectrograph",
    "The cobalt observatory photographed a supernova",
];

fn custody_embedder() -> std::sync::Arc<dyn brain_embed::Dispatcher> {
    support_harness::KeywordDispatcher::new(&[("cobalt observatory", 0)], [0; 16])
}

fn restore_data_image(saved: &Path, live: &Path, keep: &[&Path]) {
    for entry in fs::read_dir(live).unwrap() {
        let entry = entry.unwrap();
        if keep.contains(&entry.path().as_path()) {
            continue;
        }
        let original = saved.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            if original.is_dir() {
                restore_data_image(&original, &entry.path(), keep);
            } else {
                fs::remove_dir_all(entry.path()).unwrap();
            }
        } else if original.is_file() {
            let bytes = fs::read(original).unwrap();
            if bytes != fs::read(entry.path()).unwrap() {
                fs::write(entry.path(), bytes).unwrap();
            }
        } else {
            fs::remove_file(entry.path()).unwrap();
        }
    }
}

async fn write_held_batch(fixture: &Fixture) -> Vec<u64> {
    let before = tempfile::tempdir().unwrap();
    copy_tree(fixture.data.path(), before.path());
    let server = support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
        fixture.data.path(),
        custody_embedder(),
    )
    .await;
    let mut client = fixture.connect(&server).await;
    let mut lsns = Vec::new();
    for text in HELD_TEXTS {
        let reply = client.call_under_pressure(|| encode_text(text)).await;
        let ResponseBody::Encode(encoded) = reply else {
            panic!(
                "could not write crash fixture: {reply:?}; warnings: {:?}",
                log_events("WARN")
            );
        };
        lsns.push(encoded.lsn);
    }
    let shard = ShardPaths::at(fixture.data.path().join("0"));
    let uuid = server.handles[0].shard_uuid();
    let records = WalReader::open(shard.wal_dir(), uuid)
        .unwrap()
        .map(Result::unwrap)
        .filter(|record| lsns.contains(&record.lsn.raw()))
        .collect::<Vec<_>>();
    assert_eq!(
        records.iter().map(|r| r.lsn.raw()).collect::<Vec<_>>(),
        lsns
    );
    drop(client);
    server.stop().await;

    // Preserve the durable keys and pinned generation files in the pre-write
    // image. The fixture's WAL tail contains only the acknowledged ENCODEs.
    let wal_dir = shard.wal_dir();
    restore_data_image(
        before.path(),
        fixture.data.path(),
        &[&wal_dir, &fixture.paths.keystore_dir()],
    );
    fs::remove_dir_all(&wal_dir).unwrap();
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            let wal = Wal::create(wal_dir, uuid).await.unwrap();
            let mut replay_lsns = Vec::new();
            for record in records {
                replay_lsns.push(wal.append(record).await.unwrap().raw());
            }
            wal.shutdown().await.unwrap();
            replay_lsns
        })
        .unwrap()
        .join()
        .unwrap()
}

async fn assert_held_memories(client: &mut Native, lsns: &[u64], trace: bool) {
    use brain_protocol::shared::enums::RetrieverNameWire;
    let reply = client.call(recall_text("cobalt observatory", trace)).await;
    let ResponseBody::Recall(recalled) = reply else {
        panic!("could not recall replayed records: {reply:?}");
    };
    let mut order = recalled
        .memories
        .iter()
        .filter(|memory| HELD_TEXTS.contains(&memory.text.as_str()))
        .map(|memory| (memory.lsn, memory.text.as_str()))
        .collect::<Vec<_>>();
    order.sort_unstable();
    assert_eq!(
        order,
        lsns.iter().copied().zip(HELD_TEXTS).collect::<Vec<_>>()
    );
    if trace {
        assert!(
            recalled.memories.iter().any(|memory| {
                HELD_TEXTS.contains(&memory.text.as_str())
                    && memory
                        .contributing_retrievers
                        .contains(&RetrieverNameWire::Lexical)
            }),
            "lexical recall did not find a replayed memory: {recalled:?}"
        );
        assert_semantic_recall(client, HELD_TEXTS[0]).await;
    }
}

/// Meaning reads see a replayed memory once its embedding lands: semantic
/// recall of `text` finds it within 10 s.
async fn assert_semantic_recall(client: &mut Native, text: &str) {
    use brain_protocol::shared::enums::RetrieverNameWire;

    let started = std::time::Instant::now();
    loop {
        let reply = client.call(recall_text(text, true)).await;
        let ResponseBody::Recall(vector) = reply else {
            panic!("semantic recall failed: {reply:?}");
        };
        if vector.memories.iter().any(|memory| {
            memory.text == text
                && memory
                    .contributing_retrievers
                    .contains(&RetrieverNameWire::Semantic)
        }) {
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "semantic recall missed {text:?}: {vector:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn quarantine_isolates_namespace_and_replays_held_records() {
    install_log_capture();
    assert_partial_lift().await;
    assert_unreadable_hold().await;

    let fixture = Fixture::new().await;
    let healthy = "custody-healthy";
    let healthy_space = *uuid::Uuid::now_v7().as_bytes();
    let server = fixture.start().await;
    let mut other = Native::connect(&server, healthy, healthy_space).await;
    other.create_space().await;
    drop(other);
    server.stop().await;

    let lsns = write_held_batch(&fixture).await;
    let address = fixture.paths.uuid();
    let replica = fixture.replica(CustodyReplica::Spaces);
    fs::remove_dir_all(&replica).unwrap();
    let hold_path = HeldRecords::path(&fixture.paths);
    LIFT_PROBE
        .get_or_init(Mutex::default)
        .lock()
        .unwrap()
        .paths
        .insert(address.to_string(), hold_path.clone());
    for boot in 1..=2 {
        let server = support_harness::start_with_real_keystore_with_dispatcher(
            fixture.data.path(),
            custody_embedder(),
        )
        .await;
        assert_ready(&server).await;
        let held = HeldRecords::load(&fixture.paths).unwrap();
        assert_eq!(held.keys().copied().collect::<Vec<_>>(), lsns);
        let warnings = quarantine_events(address, "WARN", "namespace quarantined:");
        assert_eq!(warnings.len(), boot);
        assert_eq!(warnings[boot - 1]["fields"]["held_records"], lsns.len());
        let mut client = fixture.connect(&server).await;
        assert_lost(client.call(encode()).await, address);
        let mut other = Native::connect(&server, healthy, healthy_space).await;
        if boot == 1 {
            assert_write_and_recall(&mut other).await;
            drop((client, other));
            server.stop().await;
            continue;
        }

        let mismatch = assert_problem(
            reanchor(&server, address, "spaces", 1, true).await,
            409,
            "custody.attestation_mismatch",
        );
        let head = mismatch["applied_through"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert_reanchored(
            reanchor(&server, address, "spaces", head, true).await,
            address,
            head,
            lsns.len(),
        );
        assert_eq!(
            quarantine_events(address, "INFO", "namespace quarantine lifted:").len(),
            1
        );
        let observations = {
            let mut probe = LIFT_PROBE.get().unwrap().lock().unwrap();
            let address = address.to_string();
            probe.paths.remove(&address);
            probe.observations.remove(&address)
        };
        assert_eq!(
            observations.as_deref(),
            Some([false].as_slice()),
            "lift event preceded durable hold removal"
        );
        assert!(!hold_path.try_exists().unwrap());
        assert_held_memories(&mut client, &lsns, true).await;
        assert_write_and_recall(&mut client).await;
        drop((client, other));
        server.stop().await;
    }

    let server = support_harness::start_with_real_keystore_with_dispatcher(
        fixture.data.path(),
        custody_embedder(),
    )
    .await;
    let mut client = fixture.connect(&server).await;
    assert_held_memories(&mut client, &lsns, false).await;
    let reply = client.call(recall()).await;
    assert!(
        matches!(&reply, ResponseBody::Recall(result)
        if result.memories.iter().any(|memory| memory.text == TEXT)),
        "{reply:?}"
    );
    drop(client);
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn quarantine_lift_retries_an_index_sweep_refused_for_store_capacity() {
    use brain_server::shard::lift_pause::{SATURATED, SATURATE_REQUEST};

    install_log_capture();
    let fixture = Fixture::new().await;
    let server = fixture.start().await;
    for namespace in ["custody-saturate-a", "custody-saturate-b"] {
        let space = *uuid::Uuid::now_v7().as_bytes();
        let mut other = Native::connect(&server, namespace, space).await;
        let reply = other.call_under_pressure(space_create).await;
        assert!(
            matches!(&reply, ResponseBody::SpaceCreate(result) if result.created),
            "{reply:?}"
        );
        let reply = other.call_under_pressure(encode).await;
        assert!(matches!(reply, ResponseBody::Encode(_)), "{reply:?}");
    }

    fs::remove_dir_all(fixture.replica(CustodyReplica::Spaces)).unwrap();
    let mut client = fixture.connect(&server).await;
    let address = fixture.paths.uuid();
    assert_lost(client.call_under_pressure(encode).await, address);
    assert_runtime_quarantined(address);

    let root = fixture.paths.root();
    fs::write(root.join(SATURATE_REQUEST), b"").unwrap();
    assert_runtime_reanchor(&server, address, "spaces").await;
    assert!(!root.join(SATURATE_REQUEST).try_exists().unwrap());
    let refusal = fs::read_to_string(root.join(SATURATED)).unwrap();
    assert!(
        refusal.contains("namespace store capacity of 2 is saturated"),
        "{refusal}"
    );
    assert!(quarantine_events(address, "WARN", "namespace quarantine lift failed").is_empty());
    assert_eq!(
        quarantine_events(address, "INFO", "namespace quarantine lifted:").len(),
        1
    );
    assert_write_and_recall(&mut client).await;
    drop(client);
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reanchor_relifts_after_index_retries_are_exhausted() {
    use std::time::Duration;

    use brain_server::shard::lift_pause::{SATURATED, SATURATE_REQUEST};

    install_log_capture();
    let fixture = Fixture::new().await;
    let server = fixture.start().await;
    for namespace in ["custody-relift-a", "custody-relift-b"] {
        let space = *uuid::Uuid::now_v7().as_bytes();
        let mut other = Native::connect(&server, namespace, space).await;
        let reply = other.call_under_pressure(space_create).await;
        assert!(
            matches!(&reply, ResponseBody::SpaceCreate(result) if result.created),
            "{reply:?}"
        );
        let reply = other.call_under_pressure(encode).await;
        assert!(matches!(reply, ResponseBody::Encode(_)), "{reply:?}");
    }
    server.stop().await;

    let replica = fixture.replica(CustodyReplica::Spaces);
    fs::remove_dir_all(&replica).unwrap();
    let server = fixture.start().await;
    let address = fixture.paths.uuid();
    let mut client = fixture.connect(&server).await;
    assert_lost(client.call(encode()).await, address);

    let root = fixture.paths.root();
    fs::write(root.join(SATURATE_REQUEST), b"all-attempts").unwrap();
    let (status, body) = tokio::time::timeout(
        Duration::from_secs(30),
        reanchor(&server, address, "spaces", 0, true),
    )
    .await
    .expect("first re-anchor did not complete");
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        json!({
            "namespace": address.to_string(),
            "replica": "spaces",
            "attested_head": 0,
            "first_seq": 1,
            "records_lost": 0,
            "pending_carried": 0,
            "assurance": "attested, not proven",
            "quarantine": "held",
            "held_replayed": 0,
        })
    );
    assert!(!root.join(SATURATE_REQUEST).try_exists().unwrap());
    let refusal = fs::read_to_string(root.join(SATURATED)).unwrap();
    assert!(
        refusal.contains("namespace store capacity of 2 is saturated"),
        "{refusal}"
    );
    let warnings = quarantine_events(address, "WARN", "namespace quarantine lift failed");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let reason = warnings[0]["fields"]["reason"].as_str().unwrap();
    assert!(reason.contains("after 60 attempts"), "{reason}");
    assert_lost(client.call(encode()).await, address);
    let bytes = replica_bytes(&replica);
    let published = records(&replica);
    let [record] = published.as_slice() else {
        panic!("expected one genesis attestation: {published:?}");
    };
    assert_eq!(record.record.seq, 1);
    assert_eq!(record.record.prev, [0; 32]);
    assert_eq!(
        record.record.key_id,
        KeyId::reanchor_attestation(0, &[0; 32])
    );

    let (status, body) = reanchor(&server, address, "spaces", u64::MAX, true).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        json!({
            "namespace": address.to_string(),
            "replica": "spaces",
            "quarantine": "lifted",
            "held_replayed": 0,
        })
    );
    assert_eq!(replica_bytes(&replica), bytes);
    assert_write_and_recall(&mut client).await;

    assert_problem(
        reanchor(&server, address, "spaces", u64::MAX, true).await,
        409,
        "custody.replica_present",
    );
    assert_eq!(replica_bytes(&replica), bytes);
    assert_eq!(
        quarantine_events(
            address,
            "INFO",
            "custody replica re-anchored by operator attestation"
        )
        .len(),
        1
    );
    assert_eq!(
        quarantine_events(address, "INFO", "namespace quarantine lifted:").len(),
        1
    );
    drop(client);
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn quarantine_lift_reseeds_after_a_rebuild_published_mid_lift() {
    use std::time::Duration;

    use brain_server::shard::lift_pause::{PAUSED, REQUEST, RESUME};

    install_log_capture();
    let fixture = Fixture::new().await;
    let lsns = write_held_batch(&fixture).await;
    fs::remove_dir_all(fixture.replica(CustodyReplica::Spaces)).unwrap();
    let server = support_harness::start_with_real_keystore_with_dispatcher(
        fixture.data.path(),
        custody_embedder(),
    )
    .await;
    assert_ready(&server).await;
    assert_eq!(
        HeldRecords::load(&fixture.paths)
            .unwrap()
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        lsns
    );
    let address = fixture.paths.uuid();
    let mut client = fixture.connect(&server).await;
    assert_lost(client.call(encode()).await, address);
    let mismatch = assert_problem(
        reanchor(&server, address, "spaces", u64::MAX, true).await,
        409,
        "custody.attestation_mismatch",
    );
    let head = mismatch["applied_through"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let root = fixture.paths.root();
    fs::write(root.join(REQUEST), b"").unwrap();
    let lift = tokio::spawn(
        reanchor_at(server.admin_addr, address, "spaces", head, true).in_current_span(),
    );
    tokio::time::timeout(Duration::from_secs(30), async {
        while !root.join(PAUSED).try_exists().unwrap() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("lift-paused never appeared");
    let (status, body) = admin(
        &server,
        "/v1/rebuild?index=memory_hnsw&shard=0",
        json!({}),
        true,
    )
    .await;
    fs::write(root.join(RESUME), b"").unwrap();
    assert_reanchored(lift.await.unwrap(), address, head, lsns.len());
    assert_eq!(status, 201, "{body}");
    assert_eq!(body["entries"], 0, "{body}");
    for text in HELD_TEXTS {
        assert_semantic_recall(&mut client, text).await;
    }
    assert!(!root.join(REQUEST).try_exists().unwrap());
    assert!(root.join(PAUSED).is_file());
    assert!(!root.join(RESUME).try_exists().unwrap());
    drop(client);
    server.stop().await;
}

async fn assert_partial_lift() {
    let fixture = Fixture::new().await;
    let address = fixture.paths.uuid();
    // A space key in the namespace's per-space custody, as a space created
    // through the namespace registry holds one: both of the namespace's
    // keystores then exist, and both replicas can be lost.
    {
        let config = KeystoreConfig {
            dir: Some(fixture.data.path().join("keystore")),
            replica_dir: Some(fixture.data.path().join("destruction-log")),
            signing_seed: None,
        };
        let (namespace, space) = brain_metadata::registry::keys::keystore_names(
            brain_metadata::RowScope::from_bytes(1, fixture.space),
        );
        let sources = keys::open(&config, fixture.data.path(), None).unwrap();
        assert!(sources
            .key_sources(&fixture.paths)
            .unwrap()
            .space
            .mint_space_key(&namespace, &space)
            .unwrap());
    }
    for replica in [CustodyReplica::Spaces, CustodyReplica::RegistrySpaces] {
        fs::remove_dir_all(fixture.replica(replica)).unwrap();
    }
    let server = fixture.start().await;
    let mut client = fixture.connect(&server).await;
    let (status, body) = reanchor(&server, address, "spaces", 0, true).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["quarantine"], "held", "{body}");
    assert_lost(client.call(encode()).await, address);

    let spaces = fixture.replica(CustodyReplica::Spaces);
    let bytes = replica_bytes(&spaces);
    let (status, body) = reanchor(&server, address, "spaces", 0, true).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        json!({
            "namespace": address.to_string(),
            "replica": "spaces",
            "quarantine": "held",
            "held_replayed": 0,
        })
    );
    assert_eq!(replica_bytes(&spaces), bytes);
    assert_lost(client.call(encode()).await, address);

    let (status, body) = reanchor(&server, address, "registry-spaces", 0, true).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["quarantine"], "lifted", "{body}");
    assert_write_and_recall(&mut client).await;
    drop(client);
    server.stop().await;
}

async fn assert_unreadable_hold() {
    let fixture = Fixture::new().await;
    let lsns = write_held_batch(&fixture).await;
    let address = fixture.paths.uuid();
    fs::remove_dir_all(fixture.replica(CustodyReplica::Spaces)).unwrap();
    let hold_path = HeldRecords::path(&fixture.paths);
    let shard = ShardPaths::at(fixture.data.path().join("0"));
    let uuid = fs::read(shard.shard_uuid()).unwrap().try_into().unwrap();
    let expected = WalReader::open(shard.wal_dir(), uuid)
        .unwrap()
        .map(Result::unwrap)
        .filter(|record| lsns.contains(&record.lsn.raw()))
        .flat_map(|record| record.encode())
        .collect::<Vec<_>>();
    let mut corrupt = expected.clone();
    corrupt[0] ^= 1;
    fs::write(&hold_path, &corrupt).unwrap();

    let server = fixture.start().await;
    assert_ready(&server).await;
    let warnings = quarantine_events(address, "WARN", "namespace quarantined:");
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0]["fields"]["cause"], "hold_unreadable");
    let preserved = [corrupt, expected].concat();
    assert_eq!(fs::read(&hold_path).unwrap(), preserved);
    let (status, body) = reanchor(&server, address, "spaces", 0, true).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["quarantine"], "held", "{body}");
    let mut client = fixture.connect(&server).await;
    assert_lost(client.call(encode()).await, address);
    let refusals = custody_refusals(address);
    assert!(
        refusals
            .iter()
            .any(|detail| detail.contains("hold_unreadable")),
        "{refusals:?}"
    );
    assert_eq!(fs::read(&hold_path).unwrap(), preserved);
    let mut healthy = Native::connect(
        &server,
        "custody-unreadable-neighbor",
        *uuid::Uuid::now_v7().as_bytes(),
    )
    .await;
    healthy.create_space().await;
    assert_write_and_recall(&mut healthy).await;
    drop((client, healthy));
    server.stop().await;
}
