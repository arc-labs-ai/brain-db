#![cfg(target_os = "linux")]

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use brain_core::bounds::{active, install, space_registry_bounds, MachineBounds};
use brain_core::nodes::{AssertionKind, Polarity, PredicateResolution, StructuralSlot};
use brain_extractors::{ClassifiedSpan, ClassifierModel, ExtractorError};
use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload, ServerCapabilities,
};
use brain_protocol::envelope::request::SpaceCreateRequest;
use brain_protocol::ops::assertion_read::{AssertionFallbackView, AssertionInspectView};
use brain_protocol::ops::space_state::{SchemaRederivationState, SchemaRederivationStatus};
use brain_protocol::schema::ops::SchemaValidationErrorWire;
use brain_protocol::schema::{parse_schema, render_schema};
use brain_protocol::{
    ActAs, EncodeRequest, ErrorCodeWire, ForgetMode, ForgetRequest, Frame, LlmCredentialPutRequest,
    MemoryInspectRequest, RequestBody, ResponseBody, SchemaGetRequest, SchemaScope,
    SchemaUploadRequest, SchemaUploadResponse, SchemaValidateRequest, SpaceStatusRequest, WaitMode,
};
use brain_server::config;
use brain_server::machine::{reserve_boot_memory, SchemaExtractorLimits};
use brain_server::network::auth::AuthStore;
use brain_server::network::connection::{
    ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, ShutdownTrigger,
    Topology,
};
use brain_server::network::routing::RoutingTable;
use brain_server::shard::{
    credential_resolver::ShardCredentials, keys, spawn_shard_with_schema_budget, BootNonce,
    ShardClassifier, ShardDeps, ShardJoiner, ShardSpawnConfig,
};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{compose_prompt, compose_response, declared_proposal};
use support_derived::{read_one_frame, Space, FLAG_EOS, POLL_DEADLINE, POLL_INTERVAL};
use support_extraction_provider::Provider;

const NAMESPACE: &str = "tenant_rebuild";
const TARGET: Space = Space::new(NAMESPACE, "target");
const SIBLING: Space = Space::new(NAMESPACE, "sibling");
const SUBJECT: &str = "operator";
const GRANT: u32 = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD | bits::SCHEMA_ADMIN;
const PAGE_ROWS: usize = 1;

const INITIAL: &str = r#"
namespace tenant_rebuild
define entity_type FixturePart {}
define label_group fixture_parts {
    kind: Entity
    labels: [fixture_part: "identifiant de pièce" -> FixturePart]
}
define relation_type fixture_link {
    from: FixturePart
    to: FixturePart
    cardinality: many-to-many
}
define predicate joins {
    kind: Relation
    subject: Entity<FixturePart>
    object: Entity<FixturePart>
    relation: { relation_type: fixture_link from_role: subject to_role: object }
    fact_types: [Relationship]
}
"#;
const EARLIER: &str = r#"
namespace tenant_rebuild
define predicate brackets {
    kind: Relation
    subject: Entity<FixturePart>
    object: Entity<FixturePart>
    relation: { relation_type: fixture_link from_role: subject to_role: object }
    fact_types: [Relationship]
}
"#;
const LATER: &str = r#"
namespace tenant_rebuild
define predicate fastens {
    kind: Relation
    subject: Entity<FixturePart>
    object: Entity<FixturePart>
    relation: { relation_type: fixture_link from_role: subject to_role: object }
    fact_types: [Relationship]
}
"#;
const CONCURRENT: &str = "namespace tenant_rebuild\ndefine entity_type FixtureGauge {}";

fn fixture_bounds() -> &'static MachineBounds {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let defaults = MachineBounds::default();
        let slot = space_registry_bounds(&defaults, defaults.requests_per_shard);
        let bounds = MachineBounds {
            open_namespace_stores_per_shard: 2,
            space_records_cache_share_bytes: 3 * slot.slot_charge_bytes(),
            derivation_budget_bytes: 128 << 20,
            inflight_memories: PAGE_ROWS,
            llm_fanout: PAGE_ROWS,
            classifier_batch: PAGE_ROWS,
            ..defaults
        };
        assert!(install(bounds));
    });
    active()
}

struct PartClassifier;

impl ClassifierModel for PartClassifier {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        let Some(&label) = labels
            .iter()
            .find(|&&label| label == "identifiant de pièce")
        else {
            return Ok(Vec::new());
        };
        let Some((left, rest)) = text.split_once(' ') else {
            return Ok(Vec::new());
        };
        let Some((_, right)) = rest.rsplit_once(' ') else {
            return Ok(Vec::new());
        };
        Ok([(left, 0), (right, text.len() - right.len())]
            .into_iter()
            .map(|(surface, start)| ClassifiedSpan {
                label: label.to_owned(),
                text: surface.to_owned(),
                char_start: start,
                char_end: start + surface.len(),
                confidence: 0.99,
            })
            .collect())
    }

    fn version(&self) -> &str {
        "fixture-classifier"
    }
}

struct Native {
    addr: std::net::SocketAddr,
    auth: Arc<AuthStore>,
    stop: ShutdownTrigger,
    listener: tokio::task::JoinHandle<std::io::Result<std::net::SocketAddr>>,
    owner: ShardJoiner,
}

impl Native {
    async fn start(path: &Path) -> Self {
        let _ = tracing_subscriber::fmt()
            .with_test_writer()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .try_init();
        let bounds = fixture_bounds();
        let boot = reserve_boot_memory(None, bounds).unwrap();
        let groups = brain_metadata::system_schema::system_declarations()
            .unwrap()
            .schema()
            .as_schema()
            .items
            .iter()
            .filter(|item| {
                matches!(
                    item,
                    brain_protocol::schema::SchemaItem::DetectionLabelGroup(_)
                )
            })
            .count();
        let (_worker, mut budgets) = boot
            .schema_budget(SchemaExtractorLimits {
                label_groups: NonZeroUsize::new(groups + 2).unwrap(),
                labels: NonZeroUsize::new(256).unwrap(),
                labels_per_group: NonZeroUsize::new(128).unwrap(),
                prompt_tokens: NonZeroUsize::new(32768).unwrap(),
            })
            .unwrap()
            .into_parts();
        let budget = budgets.remove(0);
        assert_eq!(
            budget
                .limits()
                .page_rows(usize::MAX, usize::MAX, usize::MAX)
                .unwrap()
                .get(),
            PAGE_ROWS
        );
        let mut cfg = config::Config::for_tests();
        cfg.storage.data_dir = path.to_owned();
        cfg.workers.extractor.interval_ms = 20;
        cfg.workers.extractor.batch_size = Some(PAGE_ROWS);
        cfg.workers.extractor.max_apply_attempts_per_memory = 2;
        let keys = Arc::new(
            keys::open(
                &config::KeystoreConfig {
                    dir: Some(path.join("keystore")),
                    replica_dir: Some(path.join("destruction-log")),
                    signing_seed: None,
                },
                path,
                None,
            )
            .unwrap(),
        );
        let credentials = Arc::new(ShardCredentials::new(Arc::new(
            brain_crypto::load_or_create(path).unwrap(),
        )));
        let deps = ShardDeps::new(
            support_harness::stub_dispatcher(),
            Arc::new(brain_embed::CueCache::disabled()),
            None,
            Some(credentials),
            Some(keys.clone()),
            ShardClassifier::new(Default::default(), Arc::new(PartClassifier)),
        );
        let spawn = ShardSpawnConfig::from_config(&cfg, deps)
            .unwrap()
            .with_runtime_memory(&boot, 0)
            .with_generation_custody(Some(keys));
        let (shard, owner) = spawn_shard_with_schema_budget(0, spawn, budget).unwrap();
        let auth = Arc::new(AuthStore::open(path.join("api_keys.redb")).unwrap());
        let topology = Topology {
            boot_nonce: BootNonce::from_clock(),
            connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            shards: Arc::new(vec![shard]),
            routing: Arc::new(arc_swap::ArcSwap::from_pointee(
                RoutingTable::new(1, Default::default()).unwrap(),
            )),
            server_caps: Arc::new(ServerCapabilities::streaming_only(
                "schema-regression",
                vec![AuthMethod::Token],
            )),
            request_metrics: Arc::new(brain_server::metrics::request::RequestMetrics::new()),
            auth_store: auth.clone(),
        };
        let (stop, signal) = ShutdownSignal::channel();
        let listener = ConnectionListener::new(
            "127.0.0.1:0".parse().unwrap(),
            None,
            topology,
            Arc::new(ConnectionMetrics::default()),
            ConnectionLimits::default(),
            signal,
        )
        .with_loopback_confidential(true)
        .bind()
        .unwrap();
        let addr = listener.local_addr();
        let listener = tokio::spawn(async move { listener.serve().await });
        Self {
            addr,
            auth,
            stop,
            listener,
            owner,
        }
    }

    async fn client(&self) -> Client {
        self.connect(
            "service",
            [1; 16],
            bits::ACT_AS | GRANT,
            vec![NAMESPACE.to_owned()],
        )
        .await
    }

    async fn connect(
        &self,
        namespace: &str,
        space: [u8; 16],
        permissions: u32,
        may_act: Vec<String>,
    ) -> Client {
        let token = self
            .auth
            .mint(
                [0; 16],
                [2; 16],
                namespace.to_owned(),
                space,
                permissions,
                may_act,
                now(),
            )
            .unwrap()
            .secret_bytes;
        Client::connect(self.addr, &token).await
    }

    async fn register_provider(&self, provider: &Provider) {
        let mut client = self
            .connect(NAMESPACE, TARGET.id(), bits::LLM_CREDENTIAL, Vec::new())
            .await;
        let response = client
            .call(
                RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
                    kind: "openai".into(),
                    provider: "schema-script".into(),
                    base_url: provider.base_url.clone(),
                    model: "fixture-chat".into(),
                    api_key: Some("sk-schema-fixture".into()),
                    act_as: None,
                }),
                None,
            )
            .await;
        assert!(
            matches!(response, ResponseBody::LlmCredentialPut(_)),
            "{response:?}"
        );
    }

    async fn stop(self) {
        self.stop.signal();
        self.listener.await.unwrap().unwrap();
        tokio::task::spawn_blocking(move || self.owner.join())
            .await
            .unwrap()
            .unwrap();
    }
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

struct Client {
    stream: TcpStream,
    next_stream: u32,
}

impl Client {
    async fn connect(addr: std::net::SocketAddr, token: &[u8]) -> Self {
        let mut this = Self {
            stream: TcpStream::connect(addr).await.unwrap(),
            next_stream: 1,
        };
        let hello = RequestBody::Hello(HelloPayload {
            client_id: "schema-regression".into(),
            protocol_version: brain_protocol::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        });
        assert_eq!(
            this.exchange(0, &hello, hello.encode())
                .await
                .header
                .opcode_u16(),
            Opcode::Welcome.as_u16()
        );
        let auth = RequestBody::Auth(AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(token.to_vec()),
        });
        assert_eq!(
            this.exchange(0, &auth, auth.encode())
                .await
                .header
                .opcode_u16(),
            Opcode::AuthOk.as_u16()
        );
        this
    }

    async fn exchange(&mut self, stream_id: u32, request: &RequestBody, payload: Vec<u8>) -> Frame {
        let frame = Frame::new(request.opcode().as_u16(), FLAG_EOS, stream_id, payload);
        self.stream.write_all(&frame.encode()).await.unwrap();
        tokio::time::timeout(POLL_DEADLINE, read_one_frame(&mut self.stream))
            .await
            .unwrap_or_else(|error| panic!("{:?} on stream {stream_id}: {error}", request.opcode()))
    }

    async fn call(&mut self, request: RequestBody, key: Option<[u8; 16]>) -> ResponseBody {
        let stream_id = self.next_stream;
        self.next_stream += 2;
        let frame = self
            .exchange(
                stream_id,
                &request,
                support_harness::operation_payload(&request, key),
            )
            .await;
        ResponseBody::decode(
            Opcode::from_u16(frame.header.opcode_u16()).unwrap(),
            support_harness::operation_response(&frame.payload),
        )
        .unwrap()
    }

    async fn create(&mut self, space: Space) {
        let body = self
            .call(
                RequestBody::SpaceCreate(SpaceCreateRequest {
                    metadata: None,
                    act_as: act_as(space),
                    extraction: brain_protocol::ExtractionMode::Enabled,
                }),
                None,
            )
            .await;
        assert!(matches!(body, ResponseBody::SpaceCreate(response) if response.created));
    }

    async fn upload(
        &mut self,
        space: Space,
        key: [u8; 16],
        source: &str,
        dry_run: bool,
    ) -> SchemaUploadResponse {
        let deadline = tokio::time::Instant::now() + POLL_DEADLINE;
        loop {
            let body = self
                .call(
                    RequestBody::SchemaUpload(SchemaUploadRequest {
                        schema_document: source.to_owned(),
                        dry_run,
                        act_as: act_as(space),
                        scope: SchemaScope::Space,
                    }),
                    Some(key),
                )
                .await;
            match body {
                ResponseBody::SchemaUpload(response) => return response,
                ResponseBody::Error(error) if error.code == ErrorCodeWire::Overloaded => {
                    assert!(tokio::time::Instant::now() < deadline, "{error:?}");
                    tokio::time::sleep(POLL_INTERVAL).await;
                }
                other => panic!("SCHEMA_UPLOAD: {other:?}"),
            }
        }
    }

    async fn get(&mut self, identity: Option<ActAs>) -> ResponseBody {
        self.call(
            RequestBody::SchemaGet(SchemaGetRequest {
                namespace: NAMESPACE.to_owned(),
                version: 0,
                act_as: identity,
            }),
            None,
        )
        .await
    }

    async fn status(&mut self, space: Space) -> SchemaRederivationStatus {
        self.space_status(space).await.schema_rederivation
    }

    async fn space_status(&mut self, space: Space) -> brain_protocol::SpaceStatusResponse {
        let body = self
            .call(
                RequestBody::SpaceStatus(SpaceStatusRequest {
                    act_as: act_as(space),
                }),
                None,
            )
            .await;
        let ResponseBody::SpaceStatus(response) = body else {
            panic!("SPACE_STATUS: {body:?}")
        };
        response
    }

    async fn encode(&mut self, space: Space, text: &str) -> u128 {
        let body = self
            .call(
                RequestBody::Encode(EncodeRequest {
                    text: text.to_owned(),
                    session_id: 0,
                    txn_id: None,
                    source_context: None,
                    act_as: act_as(space),
                    wait: WaitMode::Ack,
                    allow_duplicates: false,
                }),
                None,
            )
            .await;
        let ResponseBody::Encode(response) = body else {
            panic!("ENCODE: {body:?}")
        };
        assert!(!response.was_deduplicated);
        response.memory_id
    }

    async fn inspect(&mut self, memory_id: u128) -> ResponseBody {
        self.call(
            RequestBody::MemoryInspect(MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                memory_id,
                act_as: act_as(TARGET),
                trace: true,
                section_limit: None,
                as_of: None,
                include: Vec::new(),
            }),
            None,
        )
        .await
    }

    async fn view(&mut self, memory_id: u128) -> Option<AssertionInspectView> {
        let body = self.inspect(memory_id).await;
        let ResponseBody::MemoryInspect(response) = body else {
            panic!("MEMORY_INSPECT: {body:?}")
        };
        response.assertion_inspect
    }

    async fn forget(&mut self, memory_id: u128) {
        let body = self
            .call(
                RequestBody::Forget(ForgetRequest {
                    memory_id,
                    mode: ForgetMode::Soft,
                    txn_id: None,
                    act_as: act_as(TARGET),
                }),
                None,
            )
            .await;
        assert!(matches!(body, ResponseBody::Forget(_)), "{body:?}");
    }
}

fn act_as(space: Space) -> Option<ActAs> {
    let mut identity = space.act_as(SUBJECT)?;
    identity.grant = GRANT;
    Some(identity)
}

fn request_key() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

fn assert_code(body: ResponseBody, code: ErrorCodeWire) {
    assert!(
        matches!(&body, ResponseBody::Error(error) if error.code == code),
        "{body:?}"
    );
}

fn assert_issue(issues: &[SchemaValidationErrorWire], code: &str) {
    assert!(
        issues
            .iter()
            .any(|issue| issue.code == code && issue.severity == 2),
        "{issues:?}"
    );
}

fn schema_records(path: &Path) -> usize {
    use brain_storage::wal::{WalReader, WalRecordKind};

    let root = path.join("0");
    let id = std::fs::read(root.join("shard.uuid"))
        .unwrap()
        .try_into()
        .unwrap();
    WalReader::open(root.join("wal"), id)
        .unwrap()
        .map(Result::unwrap)
        .filter(|record| record.kind == WalRecordKind::SpaceSchema)
        .count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upload_validates_the_effective_schema_and_preserves_scope() {
    let root = tempfile::tempdir().unwrap();
    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    client.create(TARGET).await;
    client.create(SIBLING).await;
    let baseline = client.status(TARGET).await;
    let sibling = client.status(SIBLING).await;
    assert_eq!(baseline.state(), SchemaRederivationState::Idle);
    assert_ne!(
        baseline.schema_generation_id(),
        sibling.schema_generation_id()
    );
    let key = request_key();

    let dry_run = client.upload(TARGET, key, INITIAL, true).await;
    assert!(dry_run.validation_errors.is_empty(), "{dry_run:?}");
    assert_eq!(dry_run.schema_version, 1);
    assert_eq!(client.status(TARGET).await, baseline);
    assert_eq!(schema_records(root.path()), 0);

    let accepted = client.upload(TARGET, key, INITIAL, false).await;
    assert_eq!(accepted, dry_run);
    let active = client.status(TARGET).await;
    assert_eq!(active.state(), SchemaRederivationState::Complete);
    assert!(active.scan_complete());
    assert_eq!(active.examined(), 0);
    assert_ne!(
        active.schema_generation_id(),
        baseline.schema_generation_id()
    );
    let ResponseBody::SchemaGet(read) = client.get(act_as(TARGET)).await else {
        panic!("an authorized space must read its uploaded schema");
    };
    assert_eq!(read.schema_version, accepted.schema_version);
    let canonical = render_schema(&parse_schema(INITIAL).unwrap());

    let mut unauthorized = native
        .connect(NAMESPACE, TARGET.id(), bits::ENCODE, Vec::new())
        .await;
    assert_code(
        unauthorized.get(None).await,
        ErrorCodeWire::PermissionDenied,
    );

    assert_eq!(client.upload(TARGET, key, INITIAL, false).await, accepted);
    assert_eq!(schema_records(root.path()), 1);
    let semantic_repeat = client
        .upload(TARGET, request_key(), &canonical, false)
        .await;
    assert!(
        semantic_repeat.validation_errors.is_empty(),
        "{semantic_repeat:?}"
    );
    assert_eq!(semantic_repeat.schema_version, accepted.schema_version + 1);
    assert_eq!(client.status(TARGET).await, active);
    assert_eq!(client.status(SIBLING).await, sibling);
    assert_code(
        client.get(act_as(SIBLING)).await,
        ErrorCodeWire::MemoryNotFound,
    );

    let before_invalid = schema_records(root.path());
    for (document, code) in [
        (
            r#"define predicate missing { kind: Attribute object: Value<number> roles: [object: optional text] }"#,
            "InvalidRoleShape",
        ),
        (
            r#"define label_group unknown { kind: Entity labels: [unknown_sample: "inconnu" -> MissingFixture] }"#,
            "UnknownSchemaReference",
        ),
        (
            r#"define entity_type Sample {}
define label_group broken { kind: Quantity labels: [broken_sample: "exemple" -> Sample] }"#,
            "InvalidLabelGroup",
        ),
        ("define entity_type Bad {", "Syntax"),
    ] {
        assert_rejected_upload(&mut client, document, code).await;
    }
    assert_eq!(schema_records(root.path()), before_invalid);
    assert_eq!(client.status(TARGET).await, active);

    let fill_budget = format!("namespace {NAMESPACE}\ndefine label_group sample_pressure {{ kind: Quantity labels: [pressure_sample: \"valeur P\"] }}");
    let fill = client
        .upload(TARGET, request_key(), &fill_budget, false)
        .await;
    assert!(fill.validation_errors.is_empty(), "{fill:?}");
    let full = client.status(TARGET).await;
    let records = schema_records(root.path());
    assert_rejected_upload(
        &mut client,
        r#"define label_group sample_flow { kind: Quantity labels: [flow_sample: "valeur Q"] }"#,
        "SchemaBudgetExceeded",
    )
    .await;
    assert_eq!(client.status(TARGET).await, full);
    assert_eq!(client.status(SIBLING).await, sibling);
    assert_eq!(schema_records(root.path()), records);
    native.stop().await;
    assert_eq!(read.schema_document, canonical);
}

async fn assert_rejected_upload(client: &mut Client, item: &str, code: &str) {
    let document = format!("namespace {NAMESPACE}\n{item}");
    let validate = client
        .call(
            RequestBody::SchemaValidate(SchemaValidateRequest {
                schema_document: document.clone(),
                act_as: act_as(TARGET),
                scope: Some(SchemaScope::Space),
            }),
            None,
        )
        .await;
    let ResponseBody::SchemaValidate(validation) = validate else {
        panic!("SCHEMA_VALIDATE: {validate:?}");
    };
    assert_eq!(validation.would_be_version, 0);
    assert_issue(&validation.validation_errors, code);
    for dry_run in [true, false] {
        let rejected = client
            .upload(TARGET, request_key(), &document, dry_run)
            .await;
        assert_eq!(rejected.schema_version, 0);
        assert_eq!(rejected.validation_errors, validation.validation_errors);
    }
}

fn fixture_schema(extension: &str) -> brain_protocol::schema::Schema {
    let mut source = parse_schema(INITIAL).unwrap();
    source.items.extend(parse_schema(extension).unwrap().items);
    source.source = None;
    source
}

fn open_candidate(prompt: &Value) -> Option<Value> {
    let utterance = prompt["utterance"].as_str()?;
    let (subject, _) = utterance.split_once(' ')?;
    let (_, object) = utterance.rsplit_once(' ')?;
    let mut row = support_assertions::candidate(utterance, "joins", AssertionKind::State);
    row["roles"] = json!([
        {"slot": "subject", "value": support_assertions::literal(utterance, subject)},
        {"slot": "object", "value": support_assertions::literal(utterance, object)}
    ]);
    Some(row)
}

/// The composer's `predicate` proposal over "<subject> <predicate> <object>",
/// made only for a memory's first compose request; a safety-net follow-up
/// proposes nothing. Its parts are quoted from the utterance, never cited by
/// the detector's hints: a compose request is sent before detection settles,
/// so a request may carry no hints at all.
fn candidate(prompt: &Value, predicate: &str, polarity: Polarity) -> Option<Value> {
    if prompt["followup"] == true {
        return None;
    }
    let utterance = prompt["utterance"].as_str()?;
    utterance.find(predicate)?;
    let key = format!("{NAMESPACE}:{predicate}");
    let (subject, _) = utterance.split_once(' ')?;
    let (_, object) = utterance.rsplit_once(' ')?;
    let mut row = declared_proposal(
        prompt,
        &key,
        predicate,
        AssertionKind::State,
        &[
            ("subject", json!({"entity": {"quote": subject}})),
            ("object", json!({"entity": {"quote": object}})),
        ],
    )?;
    row["polarity"] = json!(match polarity {
        Polarity::Positive => "positive",
        Polarity::Negative => "negative",
    });
    Some(row)
}

async fn wait_view(client: &mut Client, memory: u128) -> AssertionInspectView {
    wait_inspect(client, memory, |view| view.assertions.total() > 0).await
}

async fn wait_inspect(
    client: &mut Client,
    memory: u128,
    ready: impl Fn(&AssertionInspectView) -> bool,
) -> AssertionInspectView {
    let deadline = tokio::time::Instant::now() + POLL_DEADLINE;
    loop {
        let view = client.view(memory).await;
        if let Some(view) = view.filter(&ready) {
            return view;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "memory {memory:032x} has no matching assertion snapshot: {:?}; schema progress: {:?}",
            client.view(memory).await,
            client.space_status(TARGET).await,
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

async fn wait_status(
    client: &mut Client,
    until: impl Fn(&SchemaRederivationStatus) -> bool,
) -> SchemaRederivationStatus {
    let deadline = tokio::time::Instant::now() + POLL_DEADLINE;
    loop {
        let status = client.status(TARGET).await;
        if until(&status) {
            return status;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "schema rebuild stalled: {status:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

async fn wait_for_attempt(client: &mut Client, started: &flume::Receiver<()>) {
    match tokio::time::timeout(POLL_DEADLINE, started.recv_async()).await {
        Ok(Ok(())) => {}
        other => panic!(
            "composer did not start: {other:?}; progress: {:?}",
            client.status(TARGET).await
        ),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn schema_rederivation_replaces_assertions_atomically() {
    const SOURCE: &str = "A17 joins and brackets and fastens B18";
    let (started_tx, started) = flume::bounded(1);
    let (release, released) = flume::bounded(1);
    let (current_tx, current) = flume::bounded(1);
    let (publish, publishing) = flume::bounded(1);
    let first = std::sync::atomic::AtomicBool::new(true);
    let provider = Provider::scripted(move |request| {
        let prompt = compose_prompt(request)?;
        if let Some(latest) = candidate(&prompt, "fastens", Polarity::Positive) {
            let joined = candidate(&prompt, "joins", Polarity::Positive).unwrap();
            if prompt["utterance"] == SOURCE
                && first.swap(false, std::sync::atomic::Ordering::Relaxed)
            {
                let predicate_ids = [&latest, &joined].map(|row| {
                    serde_json::from_value::<brain_core::PredicateId>(
                        row["predicate"]["resolution"]["declared"].clone(),
                    )
                    .unwrap()
                });
                current_tx.send(predicate_ids).unwrap();
                tokio::task::block_in_place(|| publishing.recv_timeout(POLL_DEADLINE)).unwrap();
            }
            return Some(compose_response(&prompt, vec![latest, joined]));
        }
        if let Some(stale) = candidate(&prompt, "brackets", Polarity::Negative) {
            started_tx.send(()).unwrap();
            tokio::task::block_in_place(|| released.recv_timeout(POLL_DEADLINE)).unwrap();
            return Some(compose_response(&prompt, vec![stale]));
        }
        Some(compose_response(&prompt, vec![open_candidate(&prompt)?]))
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    client.create(TARGET).await;
    native.register_provider(&provider).await;
    client.create(SIBLING).await;
    let memory = client.encode(TARGET, SOURCE).await;
    let old = wait_view(&mut client, memory).await;
    let forgotten = client
        .encode(TARGET, "C27 joins and brackets and fastens D28")
        .await;
    wait_view(&mut client, forgotten).await;
    let [open] = old.assertions() else {
        panic!("{old:?}");
    };
    assert_eq!(open.fallback, AssertionFallbackView::Open);
    let predicate = open.predicate.as_ref().unwrap();
    assert_eq!(predicate.resolution, PredicateResolution::Open);
    assert_eq!(predicate.text.as_deref(), Some("joins"));
    assert_eq!(open.roles()[0].slot, StructuralSlot::Subject);
    assert_eq!(open.roles()[1].slot, StructuralSlot::Object);
    let initial_generation = client.status(TARGET).await.schema_generation_id();
    assert_eq!(old.assertions()[0].schema_generation_id, initial_generation);
    assert_eq!(
        old.receipt.as_ref().unwrap().schema_generation_id,
        initial_generation
    );

    let earlier = client
        .upload(
            TARGET,
            request_key(),
            &render_schema(&fixture_schema(EARLIER)),
            false,
        )
        .await;
    assert!(earlier.validation_errors.is_empty(), "{earlier:?}");
    let earlier_generation = client.status(TARGET).await.schema_generation_id();
    assert_ne!(earlier_generation, initial_generation);
    wait_for_attempt(&mut client, &started).await;
    let running = client.status(TARGET).await;
    assert_eq!(running.state(), SchemaRederivationState::Running);
    assert_eq!(running.examined(), PAGE_ROWS as u64);
    assert_eq!(running.pending(), PAGE_ROWS as u64);
    assert!(!running.scan_complete());
    assert_eq!(client.view(memory).await.as_ref(), Some(&old));

    let mut racer = native.client().await;
    let (later, concurrent) = tokio::join!(
        client.upload(TARGET, request_key(), LATER, false),
        racer.upload(TARGET, request_key(), CONCURRENT, false),
    );
    assert!(later.validation_errors.is_empty(), "{later:?}");
    assert!(concurrent.validation_errors.is_empty(), "{concurrent:?}");
    let mut revisions = [later.schema_version, concurrent.schema_version];
    revisions.sort_unstable();
    assert_eq!(
        revisions,
        [earlier.schema_version + 1, earlier.schema_version + 2]
    );
    let latest_generation = client.status(TARGET).await.schema_generation_id();
    assert_ne!(latest_generation, earlier_generation);
    assert_eq!(client.view(memory).await.as_ref(), Some(&old));

    let fresh = client.encode(TARGET, "C27 joins and fastens F38").await;
    client.forget(forgotten).await;
    assert_code(
        client.inspect(forgotten).await,
        ErrorCodeWire::MemoryNotFound,
    );
    assert_eq!(client.view(memory).await.as_ref(), Some(&old));
    release.send(()).unwrap();
    let predicate_ids = tokio::time::timeout(POLL_DEADLINE, current.recv_async())
        .await
        .expect("an obsolete composition must retry against the current schema")
        .unwrap();
    assert_eq!(client.view(memory).await.as_ref(), Some(&old));
    publish.send(()).unwrap();

    let replaced = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let view = client
                .view(memory)
                .await
                .expect("last complete assertion set");
            if view != old {
                let rows = view.assertions();
                assert_eq!(rows.len(), 2, "{view:?}");
                assert_eq!(view.assertions.total(), 2);
                assert!(view.assertions.next().is_none());
                for ((row, id), surface) in rows.iter().zip(predicate_ids).zip(["fastens", "joins"])
                {
                    assert_eq!(row.schema_generation_id, latest_generation);
                    assert_eq!(row.polarity, Polarity::Positive);
                    assert_eq!(row.fallback, AssertionFallbackView::Declared);
                    let predicate = row.predicate.as_ref().unwrap();
                    assert_eq!(predicate.resolution, PredicateResolution::Declared(id));
                    assert_eq!(predicate.text.as_deref(), Some(surface));
                    assert_eq!(row.roles()[0].slot, StructuralSlot::Subject);
                    assert_eq!(row.roles()[1].slot, StructuralSlot::Object);
                }
                assert_eq!(
                    view.receipt.as_ref().unwrap().schema_generation_id,
                    latest_generation
                );
                break view;
            }
            let status = client.status(TARGET).await;
            assert_ne!(
                status.state(),
                SchemaRederivationState::Failed,
                "{status:?}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("new schema replaces the assertion set");
    let complete = wait_status(&mut client, |status| {
        status.state() == SchemaRederivationState::Complete
    })
    .await;
    assert_eq!(complete.schema_generation_id(), latest_generation);
    assert!(complete.scan_complete());
    assert_eq!(complete.replaced(), 1);
    assert_eq!(
        complete.examined(),
        complete.replaced() + complete.skipped()
    );
    assert_eq!(complete.pending(), 0);
    assert_eq!(complete.failed(), 0);
    assert_eq!(
        wait_view(&mut client, fresh).await.assertions()[0].schema_generation_id,
        latest_generation
    );
    assert_eq!(
        client.status(SIBLING).await.state(),
        SchemaRederivationState::Idle
    );
    native.stop().await;

    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    assert_eq!(client.status(TARGET).await, complete);
    assert_eq!(client.view(memory).await, Some(replaced));
    assert_code(
        client.inspect(forgotten).await,
        ErrorCodeWire::MemoryNotFound,
    );
    native.stop().await;
}

fn premark(path: &Path) {
    let control =
        brain_metadata::MetadataDb::open(support_derived::control_store(path, NAMESPACE, None))
            .unwrap();
    let txn = control.write_txn().unwrap();
    brain_metadata::work_pending_mark(
        &txn,
        brain_core::SpaceId::from(TARGET.id()),
        brain_metadata::SpaceWork::Derivation,
        now(),
    )
    .unwrap();
    txn.commit().unwrap();
}

fn append_synced_activation(path: &Path, memory: u128) {
    use brain_metadata::space_schema::{
        prepare_schema_activation, SchemaSnapshotLimits, SpaceSchemaDecls, SpaceSchemaMode,
        SpaceSchemaOrigin, SpaceSchemaPreparation, SpaceSchemaRequest,
    };
    use brain_protocol::schema::validator::validate_composed;
    use brain_storage::recovery::WalTail;
    use brain_storage::wal::{Lsn, Wal, WalConfig, WalReader};

    let root = path.join("0");
    let shard_id = std::fs::read(root.join("shard.uuid"))
        .unwrap()
        .try_into()
        .unwrap();
    let wal_dir = root.join("wal");
    let mut reader = WalReader::open(&wal_dir, shard_id).unwrap();
    for record in &mut reader {
        record.unwrap();
    }
    let next = reader.next_expected_lsn();
    let tail = WalTail {
        segment_seq: reader.last_record_segment_seq().unwrap(),
        offset: reader.last_record_end_offset().unwrap() as u64,
    };
    drop(reader);

    let source = fixture_schema(LATER);
    let system = brain_metadata::system_schema::system_declarations().unwrap();
    let overlay = SpaceSchemaDecls::from_schema(
        validate_composed(&source, system.schema().as_schema()).unwrap(),
    )
    .unwrap();
    let (identity, records) = support_derived::active_records(path, TARGET, None);
    let db = brain_metadata::MetadataDb::open(records).unwrap();
    let request = SpaceSchemaRequest::new(
        SpaceSchemaOrigin {
            identity,
            namespace: brain_core::MemoryId::from_raw(memory).namespace(),
            request_id: brain_core::RequestId::new(),
            request_digest: [0x47; 32],
            at_unix_nanos: now(),
        },
        SpaceSchemaMode::Merge(overlay),
        1,
    )
    .unwrap();
    let txn = db.statement_write_txn().unwrap();
    let SpaceSchemaPreparation::Ready(prepared) = prepare_schema_activation(
        &txn,
        &request,
        SchemaSnapshotLimits::EMBEDDED,
        Lsn(next - 1),
    )
    .unwrap() else {
        panic!("the new vocabulary must yield a sealed activation");
    };
    assert!(prepared.activation().rebuild().is_some());
    let record = prepared.into_record().wal_record();
    drop(txn);
    drop(db);
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            let wal = Wal::open_existing(wal_dir, shard_id, next, tail, WalConfig::default())
                .await
                .unwrap();
            assert_eq!(wal.append(record).await.unwrap(), Lsn(next));
            wal.shutdown().await.unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restart_distinguishes_a_hint_from_a_synced_activation() {
    let provider = Provider::scripted(|request| {
        let prompt = compose_prompt(request)?;
        let candidates: Vec<_> = candidate(&prompt, "fastens", Polarity::Positive)
            .into_iter()
            .collect();
        Some(compose_response(&prompt, candidates))
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    client.create(TARGET).await;
    native.register_provider(&provider).await;
    let memory = client.encode(TARGET, "K67 fastens L68").await;
    let old = wait_inspect(&mut client, memory, |view| view.receipt.is_some()).await;
    let second = client.encode(TARGET, "M77 fastens N78").await;
    let second_old = wait_inspect(&mut client, second, |view| view.receipt.is_some()).await;
    assert_eq!(old.assertions.total(), 0);
    assert_eq!(second_old.assertions.total(), 0);
    let original = client.status(TARGET).await;
    assert_eq!(original.state(), SchemaRederivationState::Idle);
    let records = schema_records(root.path());
    native.stop().await;

    premark(root.path());
    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    support_derived::wait_hint_cleared(
        root.path(),
        NAMESPACE,
        TARGET.id(),
        brain_metadata::SpaceWork::Derivation,
        root.path(),
    )
    .await;
    assert_eq!(client.status(TARGET).await, original);
    assert_eq!(client.view(memory).await.as_ref(), Some(&old));
    assert_eq!(schema_records(root.path()), records);
    native.stop().await;

    premark(root.path());
    let path = root.path().to_owned();
    tokio::task::spawn_blocking(move || append_synced_activation(&path, memory))
        .await
        .unwrap();
    assert_eq!(schema_records(root.path()), records + 1);
    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    let ResponseBody::SchemaGet(schema_after_replay) = client.get(act_as(TARGET)).await else {
        panic!("the synced schema must be visible after replay");
    };
    assert_eq!(schema_after_replay.schema_version, 1);
    assert_ne!(
        client.status(TARGET).await.schema_generation_id(),
        original.schema_generation_id()
    );
    let complete = wait_status(&mut client, |status| {
        status.state() == SchemaRederivationState::Complete
            && status.schema_generation_id() != original.schema_generation_id()
    })
    .await;
    assert!(complete.scan_complete());
    assert_eq!(complete.examined(), 2);
    assert_eq!(complete.replaced(), 2);
    assert_eq!(complete.skipped(), 0);
    assert_eq!(complete.pending(), 0);
    assert_eq!(complete.failed(), 0);
    let replaced = client.view(memory).await.unwrap();
    assert_eq!(replaced.assertions.total(), 1);
    assert_eq!(client.view(second).await.unwrap().assertions.total(), 1);
    assert_eq!(
        replaced.receipt.as_ref().unwrap().schema_generation_id,
        complete.schema_generation_id()
    );
    native.stop().await;

    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    assert_eq!(client.status(TARGET).await, complete);
    assert_eq!(client.view(memory).await, Some(replaced));
    assert_eq!(schema_records(root.path()), records + 1);
    native.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn exhausted_provider_work_is_visible_before_and_after_drainage() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = calls.clone();
    let (started_tx, started) = flume::bounded(1);
    let (release, released) = flume::bounded(1);
    let provider = Provider::scripted(move |request| {
        let prompt = compose_prompt(request)?;
        if let Some(latest) = candidate(&prompt, "fastens", Polarity::Positive) {
            if prompt["utterance"] == "P87 fastens Q88" {
                counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(json!("invalid composer response"));
            }
            started_tx.send(()).unwrap();
            tokio::task::block_in_place(|| released.recv_timeout(POLL_DEADLINE)).unwrap();
            return Some(compose_response(&prompt, vec![latest]));
        }
        Some(compose_response(&prompt, vec![]))
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let native = Native::start(root.path()).await;
    let mut client = native.client().await;
    client.create(TARGET).await;
    native.register_provider(&provider).await;
    let failure = client.encode(TARGET, "P87 fastens Q88").await;
    let old_failure = wait_inspect(&mut client, failure, |view| view.receipt.is_some()).await;
    let success = client.encode(TARGET, "R97 fastens S98").await;
    let old_success = wait_inspect(&mut client, success, |view| view.receipt.is_some()).await;
    assert_eq!(old_failure.assertions.total(), 0);
    assert_eq!(old_success.assertions.total(), 0);
    assert!(failure < success);

    let schema = client
        .upload(
            TARGET,
            request_key(),
            &render_schema(&fixture_schema(LATER)),
            false,
        )
        .await;
    assert!(schema.validation_errors.is_empty(), "{schema:?}");
    wait_for_attempt(&mut client, &started).await;
    // The exhausted memory's failure is recorded on its own; the held memory
    // stays pending until the composer is released.
    let running = wait_status(&mut client, |status| status.failed() == 1).await;
    assert_eq!(running.state(), SchemaRederivationState::Running);
    assert_eq!(running.examined(), 2);
    assert_eq!(running.pending(), 1);
    assert_eq!(running.failed(), 1);
    assert_eq!(running.replaced(), 0);
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 2);
    assert_eq!(client.view(failure).await.as_ref(), Some(&old_failure));
    assert_eq!(client.view(success).await.as_ref(), Some(&old_success));
    release.send(()).unwrap();

    let failed = wait_status(&mut client, |status| {
        status.state() == SchemaRederivationState::Failed
    })
    .await;
    assert!(failed.scan_complete());
    assert_eq!(failed.examined(), 2);
    assert_eq!(failed.replaced(), 1);
    assert_eq!(failed.skipped(), 0);
    assert_eq!(failed.pending(), 0);
    assert_eq!(failed.failed(), 1);
    assert_eq!(client.view(failure).await, Some(old_failure));
    let replaced = client.view(success).await.unwrap();
    assert_eq!(
        replaced.receipt.as_ref().unwrap().schema_generation_id,
        failed.schema_generation_id()
    );
    native.stop().await;
}

#[test]
fn each_effective_schema_charge_has_a_boundary() {
    use brain_metadata::space_schema::{
        ActiveSchemaError, ActiveSchemaSnapshot, SchemaSnapshotLimits, SystemSchemaBaseline,
    };

    type Limit = fn(&mut SchemaSnapshotLimits, usize);
    let bounds: &[(&str, Limit)] = &[
        ("entries", |l, n| l.view.max_entries = n),
        ("declaration bytes", |l, n| l.view.max_text_bytes = n),
        ("label groups", |l, n| l.max_label_groups = n),
        ("labels", |l, n| l.max_labels = n),
        ("labels per group", |l, n| l.max_labels_per_group = n),
        ("schema prompt tokens", |l, n| l.max_prompt_tokens = n),
        ("canonical DSL bytes", |l, n| l.max_canonical_bytes = n),
        ("snapshot bytes", |l, n| l.max_snapshot_bytes = n),
        ("preparation bytes", |l, n| l.max_preparation_bytes = n),
    ];
    let identity = brain_storage::SpaceIdentity::new(
        brain_storage::NamespaceUuid::allocate(),
        brain_core::SpaceId::new(),
        uuid::Uuid::now_v7(),
    )
    .unwrap();
    let system = parse_schema(
        r#"
namespace brain
define entity_type BaseFixture {}
define label_group base_measurements {
    kind: Quantity
    labels: [base_measurement: "standard"]
}
"#,
    )
    .unwrap();
    let overlay = parse_schema(INITIAL).unwrap();
    let limits = SchemaSnapshotLimits::EMBEDDED;
    let baseline = Arc::new(SystemSchemaBaseline::new(&system, limits).unwrap());

    for &(resource, limit) in bounds {
        let compose = |ceiling| {
            let mut limits = limits;
            limit(&mut limits, ceiling);
            ActiveSchemaSnapshot::compose(identity, 1, baseline.clone(), Some(&overlay), limits)
        };
        let mut accepted = brain_protocol::MAX_PAYLOAD_BYTES;
        let mut refused = 0;
        assert!(compose(accepted).is_ok(), "{resource}");
        assert!(
            compose(refused).is_err(),
            "{resource} must consume a budget"
        );
        while accepted - refused > 1 {
            let probe = refused + (accepted - refused) / 2;
            if compose(probe).is_ok() {
                accepted = probe;
            } else {
                refused = probe;
            }
        }
        compose(accepted).unwrap();
        let error = compose(refused).unwrap_err();
        assert!(
            matches!(
                error,
                ActiveSchemaError::BudgetExceeded { resource: actual, limit }
                    if actual == resource && limit == refused
            ),
            "{resource}: {error:?}"
        );
    }
}
