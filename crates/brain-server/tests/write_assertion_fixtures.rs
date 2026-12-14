#![cfg(target_os = "linux")]

#[allow(dead_code, unused_imports)]
mod support_304;
mod support_derived;
mod support_harness;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex};

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, ComposeDisposition, ComposeReason, DowngradeReason,
};
use brain_core::nodes::source_context::Locale;
use brain_core::nodes::{
    AssertionKind, AssertionTimeBound, Attachment, AttributionAgent, AudienceMember, Citation,
    CreatedAt, Modality as AssertionModality, Polarity as AssertionPolarity, PredicateResolution,
    QuantityValue, Recurrence, Source, SourceContext, SourceContextParts, Zone,
};
use brain_core::time::{
    AnchorFailure, Bound, CivilDateTime, EventTime, Span, TimeAnchor, TimeInterval, TimePoint,
    TimePrecision, UnknownTimeReason, ZoneOffset,
};
use brain_core::{EntityId, MemoryId, PredicateId};
use brain_extractors::classifier::model::ClassifiedSpan;
use brain_extractors::{ClassifierConfig, ClassifierModel, ExtractorError};
use brain_metadata::api_keys::bits;
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionFallbackView, AssertionFillerView, AssertionInspectView,
    AssertionValueView, ComposeReceiptView, DetectReceiptView, ReceiptRows,
};
use brain_protocol::{
    AuthMethod, EncodeRequest, EntityCreateRequest, EntityGetRequest, EntityResolveRequest,
    ErrorCodeWire, EvidenceRefWire, LlmCredentialPutRequest, MemoryInspectRequest,
    MemoryInspectResponse, RelationListFromRequest, RequestBody, ResolutionOutcomeWire,
    ResponseBody, SchemaScope, SchemaUploadRequest, ServerCapabilities, SpaceStatusRequest,
    SpaceStatusResponse, StatementKindWire, StatementListRequest, StatementObjectWire,
    StatementValueWire, WaitMode,
};
use brain_server::config;
use brain_server::machine::{reserve_boot_memory, SchemaExtractorLimits};
use brain_server::network::auth::AuthStore;
use brain_server::network::connection::{
    ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, Topology,
};
use brain_server::network::routing::RoutingTable;
use brain_server::shard::{
    credential_resolver::ShardCredentials, keys, spawn_shard_with_schema_budget, BootNonce,
    ShardClassifier, ShardDeps, ShardSpawnConfig,
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use support_304::Provider;
use support_derived::{Client, Space, POLL_DEADLINE, POLL_INTERVAL};
use support_harness::Server;

const ORACLES: &str = include_str!("fixtures/write_assertions.json");
const PRIMARY: Space = Space::new("clinic", "assertions");
const SIBLING: Space = Space::new(PRIMARY.namespace, "system-only");
const OWNER: &str = "fixture-owner";
const SCORE: f32 = 0.95;

#[derive(Deserialize)]
struct Bundle {
    oracles: BTreeMap<String, String>,
    sha256: BTreeMap<String, String>,
    native: BTreeMap<String, Script>,
}

#[derive(Deserialize)]
struct Script {
    text: Option<String>,
    findings: Vec<(String, String)>,
    rows: Vec<Row>,
    used: Vec<String>,
    relations: Vec<(String, String, String)>,
    alias: Option<(String, String, String)>,
}

#[derive(Deserialize)]
struct Row {
    surface: String,
    evidence: String,
    predicate: Option<String>,
    compose_predicate: Option<String>,
    slots: Vec<Role>,
    reporter: Option<Slot>,
    #[serde(default)]
    quantities: Vec<Quantity>,
    #[serde(default)]
    times: Vec<Value>,
    event: Value,
    validity: Option<Value>,
    outcome: Option<String>,
    downgrade: Option<(u16, String)>,
    kind: Option<Box<str>>,
    polarity: Option<Polarity>,
    modality: Option<Modality>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ValueKind {
    Entity,
    Finding,
    Literal,
    Unresolved,
    SourceRole,
}

#[derive(Deserialize)]
struct Slot(ValueKind, String);

#[derive(Deserialize)]
#[serde(untagged)]
enum Role {
    Slot(Slot),
    Explicit(u16, Slot),
}

#[derive(Deserialize)]
struct Quantity(f64, String, Option<String>, Option<String>, bool);

struct Case {
    oracle: Value,
    script: Script,
}

impl Case {
    fn text(&self) -> &str {
        self.script
            .text
            .as_deref()
            .unwrap_or_else(|| string(&self.oracle["text"]))
    }

    fn qualifiers(&self, ordinal: usize, row: &Row) -> (AssertionKind, Polarity, Modality) {
        let fact = &self.oracle["assertions"][ordinal];
        let kind = match row.kind.as_deref().unwrap_or_else(|| string(&fact["type"])) {
            "event" | "plan" => AssertionKind::Event,
            _ => AssertionKind::State,
        };
        let polarity = row
            .polarity
            .unwrap_or_else(|| optional(&fact["polarity"]).unwrap_or(Polarity::Affirmed));
        let modality = row
            .modality
            .unwrap_or_else(|| optional(&fact["modality"]).unwrap_or(Modality::Actual));
        (kind, polarity, modality)
    }

    fn source(&self, id: &str, locale: Option<&str>) -> SourceContext {
        let created_at = self.oracle["said_at"].as_str().map(|value| {
            let point = point(value);
            let zone = match point {
                TimePoint::Instant(_) => Zone::Offset(ZoneOffset::UTC),
                TimePoint::Civil(_) => Zone::Floating,
            };
            CreatedAt::new(point, TimePrecision::Minute, Some(zone)).unwrap()
        });
        let source = match &self.oracle["document"] {
            Value::String(title) => Some(Source {
                id: None,
                title: Some(title.as_str().into()),
                part_of: None,
            }),
            document @ Value::Object(_) => Some(Source {
                id: optional(&document["id"]),
                title: optional(&document["title"]),
                part_of: optional(&document["part_of"]),
            }),
            _ => None,
        };
        let attachments = if id == "D29:6" {
            vec![Attachment {
                text: "a photo of a turtle in a sink with a reflection of its head".into(),
                media_type: "image/png".into(),
            }]
        } else {
            Vec::new()
        };
        let language = locale.map(|tag| Locale::new(tag.to_owned()).unwrap());
        SourceContext::new(
            SourceContextParts {
                created_at,
                creator: optional(&self.oracle["speaker"]),
                submitter: None,
                audience: optional(&self.oracle["listener"])
                    .into_iter()
                    .map(|agent| AudienceMember {
                        agent,
                        primary: true,
                    })
                    .collect(),
                source,
                attachments,
                lang: language.as_ref().map(|tag| tag.as_str().into()),
                region: language.as_ref().and_then(Locale::region).map(Into::into),
                segments: Vec::new(),
            },
            self.text(),
        )
        .unwrap()
    }
}

fn decode<T: DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap_or_else(|error| panic!("{error}: {value}"))
}

fn optional<T: DeserializeOwned>(value: &Value) -> Option<T> {
    decode(value)
}

fn string(value: &Value) -> &str {
    value
        .as_str()
        .unwrap_or_else(|| panic!("expected fixture string: {value}"))
}

fn span(text: &str, selector: &str) -> Span {
    let (quote, occurrence) = selector
        .rsplit_once('@')
        .map_or((selector, 1), |(quote, order)| {
            (quote, order.parse().unwrap())
        });
    let (start, _) = text
        .match_indices(quote)
        .nth(occurrence - 1)
        .unwrap_or_else(|| panic!("missing citation {selector:?} in {text:?}"));
    Span::new(
        start.try_into().unwrap(),
        (start + quote.len()).try_into().unwrap(),
    )
    .unwrap()
}

fn point(value: &str) -> TimePoint {
    let utc = value.ends_with('Z');
    let value = value.trim_end_matches('Z');
    let (date, clock) = value.split_once('T').unwrap_or((value, "00:00"));
    let mut date = date.split('-');
    let year = date.next().unwrap().parse().unwrap();
    let month: u8 = date.next().unwrap().parse().unwrap();
    let day = date.next().unwrap().parse().unwrap();
    let mut clock = clock.split(':');
    let hour = clock.next().unwrap().parse().unwrap();
    let minute = clock.next().unwrap().parse().unwrap();
    let second = clock.next().unwrap_or("00").parse().unwrap();
    if utc {
        let date = time::Date::from_calendar_date(year, month.try_into().unwrap(), day).unwrap();
        TimePoint::Instant(
            date.with_hms(hour, minute, second)
                .unwrap()
                .assume_utc()
                .unix_timestamp_nanos(),
        )
    } else {
        TimePoint::Civil(CivilDateTime::new(year, month, day, hour, minute, second, 0).unwrap())
    }
}

fn bundle() -> (BTreeMap<String, Case>, Value, String) {
    let mut bundle: Bundle = serde_json::from_str(ORACLES).unwrap();
    assert_eq!(
        bundle.sha256["frozen"],
        "a2ddc5c1883eb258808b0baf531d7aa5f4c9cbe612a850b4cde964f3eebe4677"
    );
    assert_eq!(
        bundle.sha256["single"],
        "bc42f97ee541ce8b7c09576cd14eee71fd5795832190acb09f3ad4ef58b8b248"
    );
    assert_eq!(
        bundle.sha256["f11_f12"],
        "59267780a7045814e23a9bf26524175022b2fdf9e15a578e53629395a3d79773"
    );
    let frozen: Value = serde_json::from_str(&bundle.oracles["frozen"]).unwrap();
    let sidecar: Value = serde_json::from_str(&bundle.oracles["sidecar"]).unwrap();
    let single: Value = serde_json::from_str(&bundle.oracles["single"]).unwrap();
    let historical: Value = serde_json::from_str(&bundle.oracles["historical"]).unwrap();
    let clinic = sidecar["fixtures"].as_array().unwrap().last().unwrap();
    let dsl = string(&clinic["schema"]["dsl"]).to_owned();
    let d29 = json!({
        "id": "D29:6", "text": single["source"]["text"], "said_at": single["memory"]["said_at"],
        "speaker": single["source"]["speaker"], "listener": single["source"]["listener"],
        "must_not_be_entities": single["must_not_be_entities"],
    });
    let controls = [
        d29,
        json!({"id": "stage-controls", "speaker": "Inés Torres", "said_at": "2025-03-04T09:15",
            "must_not_be_entities": ["Isla Gris", "ayer"]}),
        json!({"id": "F13-control", "text": clinic["text"], "said_at": clinic["said_at"], "document": clinic["document"],
            "must_not_be_entities": clinic["entities"].as_array().unwrap().iter().map(|entity| entity["name"].clone()).collect::<Vec<_>>()}),
    ];
    let cases = frozen["fixtures"]
        .as_array()
        .unwrap()
        .iter()
        .chain(sidecar["fixtures"].as_array().unwrap())
        .chain(controls.iter())
        .map(|oracle| {
            let id = string(&oracle["id"]);
            let mut authored = oracle.clone();
            if let Some(metadata) = sidecar["source_metadata"].get(id) {
                authored["source_metadata"] = metadata.clone();
            }
            let script = bundle
                .native
                .remove(id)
                .unwrap_or_else(|| panic!("missing script for {id}"));
            (
                id.to_owned(),
                Case {
                    oracle: authored,
                    script,
                },
            )
        })
        .collect();
    assert!(bundle.native.is_empty());
    (cases, historical, dsl)
}

struct ScriptedDetections(Arc<BTreeMap<String, Case>>);

impl ClassifierModel for ScriptedDetections {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        let case = self
            .0
            .values()
            .find(|case| case.text() == text && case.oracle["id"] != "F13-control")
            .unwrap_or_else(|| panic!("unexpected detection input {text:?}"));
        Ok(case
            .script
            .findings
            .iter()
            .filter(|(label, _)| labels.contains(&label.as_str()))
            .map(|(label, selector)| {
                let span = span(text, selector);
                ClassifiedSpan {
                    label: label.clone(),
                    text: span.slice(text).unwrap().to_owned(),
                    char_start: span.start() as usize,
                    char_end: span.end() as usize,
                    confidence: SCORE,
                }
            })
            .collect())
    }

    fn version(&self) -> &str {
        "scripted-findings"
    }
}

fn declaration<'a>(prompt: &'a Value, key: &str) -> &'a Value {
    prompt["predicates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["key"] == key)
        .unwrap_or_else(|| panic!("no active declaration {key}"))
}

fn finding(prompt: &Value, reference: Span, group: Option<&str>) -> Option<u32> {
    prompt["findings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| {
            entry["start"] == reference.start()
                && entry["end"] == reference.end()
                && group.is_none_or(|kind| {
                    prompt["labels"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|label| label["id"] == entry["label"] && label["group"] == kind)
                })
        })
        .map(|entry| decode(&entry["span_id"]))
}

fn raw_citation(text: &str, quote: &str) -> Value {
    json!({"span": span(text, quote)})
}

fn compose_slot(prompt: &Value, text: &str, Slot(kind, quote): &Slot) -> Value {
    match kind {
        ValueKind::Entity | ValueKind::Finding => {
            let entity = matches!(kind, ValueKind::Entity).then_some("Entity");
            let id = finding(prompt, span(text, quote), entity)
                .unwrap_or_else(|| panic!("missing scripted finding for {quote}"));
            json!({"span_id": id})
        }
        ValueKind::Literal => {
            json!({"literal": {"citation": raw_citation(text, quote), "value": "text"}})
        }
        ValueKind::Unresolved => json!({"unresolved": {"citation": raw_citation(text, quote)}}),
        ValueKind::SourceRole => json!({"source_role": quote}),
    }
}

impl Role {
    fn bind(&self, index: usize) -> (u16, &Slot) {
        match self {
            Self::Slot(slot) => (index.try_into().unwrap(), slot),
            Self::Explicit(ordinal, slot) => (*ordinal, slot),
        }
    }
}

fn composed_time(prompt: &Value, text: &str, time: &Value) -> Value {
    let Some(map) = time.as_object() else {
        return time.clone();
    };
    let (kind, spec) = map.iter().next().unwrap();
    let mut spec = spec.clone();
    let quote = string(&spec["quote"]);
    spec["quote"] = finding(prompt, span(text, quote), Some("TimeExpression"))
        .map_or_else(|| raw_citation(text, quote), |id| json!({"span_id": id}));
    if kind == "absolute" {
        spec["value"] = match point(string(&spec["value"])) {
            TimePoint::Civil(dt) => json!({"civil": dt}),
            TimePoint::Instant(nanos) => json!({"instant": nanos.to_string()}),
        };
    }
    json!({kind: spec})
}

fn compose(case: &Case, prompt: &Value) -> Value {
    let text = case.text();
    let candidates: Vec<_> = case
        .script
        .rows
        .iter()
        .enumerate()
        .map(|(ordinal, row)| {
            let (kind, polarity, modality) = case.qualifiers(ordinal, row);
            let predicate = row.compose_predicate.as_ref().or(row.predicate.as_ref());
            let predicate_id = predicate.map(|key| &declaration(prompt, key)["id"]);
            let mut roles: Vec<_> = row
                .slots
                .iter()
                .enumerate()
                .map(|(index, role)| {
                    let (ordinal, slot) = role.bind(index);
                    let model_ordinal = row.compose_predicate.as_ref().map_or(ordinal, |inverse| {
                        let canonical = declaration(prompt, row.predicate.as_ref().unwrap());
                        let name = &canonical["roles"][usize::from(ordinal)]["name"];
                        let target = declaration(prompt, inverse)["roles"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|role| role["name"] == *name)
                            .unwrap();
                        decode(&target["ordinal"])
                    });
                    (model_ordinal, compose_slot(prompt, text, slot))
                })
                .collect();
            roles.sort_unstable_by_key(|(ordinal, _)| *ordinal);
            let roles: Vec<_> = roles
                .into_iter()
                .map(|(role, value)| json!({"role": role, "value": value}))
                .collect();
            let quantities: Vec<_> = row
                .quantities
                .iter()
                .map(|Quantity(value, amount, unit, of, approximate)| {
                    json!({"value": value, "amount": raw_citation(text, amount),
                "unit": unit.as_ref().map(|quote| raw_citation(text, quote)),
                "of": of.as_ref().map(|quote| raw_citation(text, quote)),
                "approximate": approximate})
                })
                .collect();
            let times: Vec<_> = row
                .times
                .iter()
                .map(|time| composed_time(prompt, text, time))
                .collect();
            let kind = match kind {
                AssertionKind::Event => "event",
                AssertionKind::State => "state",
            };
            json!({
                "predicate_id": predicate_id, "predicate_surface": raw_citation(text, &row.surface),
                "evidence": [raw_citation(text, &row.evidence)], "fact_type": kind,
                "reporter": row.reporter.as_ref().map(|slot| compose_slot(prompt, text, slot)),
                "roles": roles, "quantities": quantities, "times": times,
                "polarity": polarity, "modality": modality,
            })
        })
        .collect();
    json!({"candidates": candidates})
}

type Prompts = Arc<Mutex<BTreeMap<(String, Option<String>), Value>>>;

async fn provider(cases: Arc<BTreeMap<String, Case>>, prompts: Prompts) -> Provider {
    Provider::scripted(move |request| {
        let prompt: Value = request["messages"]
            .as_array()?
            .iter()
            .rev()
            .filter_map(|message| serde_json::from_str(string(&message["content"])).ok())
            .find(|prompt: &Value| prompt["utterance"].is_string())?;
        let text = string(&prompt["utterance"]);
        let case = if text == cases["F13"].text() {
            let active = prompt["predicates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|predicate| predicate["key"] == "clinic:prescribes");
            &cases[if active { "F13" } else { "F13-control" }]
        } else {
            cases
                .values()
                .find(|case| case.text() == text)
                .unwrap_or_else(|| panic!("unexpected compose input {text:?}"))
        };
        let result = compose(case, &prompt);
        let key = (
            string(&case.oracle["id"]).to_owned(),
            prompt["source"]["lang"].as_str().map(str::to_owned),
        );
        prompts.lock().unwrap().insert(key, prompt);
        Some(result)
    })
    .await
}

fn boot(path: &Path, cases: Arc<BTreeMap<String, Case>>) -> Server {
    use brain_core::bounds::{active, install, space_registry_bounds, MachineBounds};

    static BOUNDS: std::sync::Once = std::sync::Once::new();
    BOUNDS.call_once(|| {
        let defaults = MachineBounds::default();
        let resident = space_registry_bounds(&defaults, defaults.requests_per_shard);
        assert!(install(MachineBounds {
            open_namespace_stores_per_shard: 2,
            space_records_cache_share_bytes: 3 * resident.slot_charge_bytes(),
            derivation_budget_bytes: 128 << 20,
            inflight_memories: 1,
            llm_fanout: 1,
            classifier_batch: 1,
            ..defaults
        }));
    });
    let _ = tracing_subscriber::fmt()
        .with_test_writer()
        .with_max_level(tracing::Level::WARN)
        .try_init();
    let memory = reserve_boot_memory(None, active()).unwrap();
    let system = brain_metadata::system_schema::system_declarations().unwrap();
    let groups = system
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
    let nonzero = |value| NonZeroUsize::new(value).unwrap();
    let (_worker, mut budgets) = memory
        .schema_budget(SchemaExtractorLimits {
            label_groups: nonzero(groups + 1),
            labels: nonzero(256),
            labels_per_group: nonzero(128),
            prompt_tokens: nonzero(32768),
        })
        .unwrap()
        .into_parts();
    let sources = Arc::new(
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
    let ring = Arc::new(brain_crypto::load_or_create(path).unwrap());
    let classifier = ShardClassifier::new(
        ClassifierConfig::default(),
        Arc::new(ScriptedDetections(cases)),
    );
    let deps = ShardDeps::new(
        support_harness::KeywordDispatcher::new(&[], [0x57; 16]),
        Arc::new(brain_embed::CueCache::disabled()),
        None,
        Some(Arc::new(ShardCredentials::new(ring))),
        Some(sources.clone()),
        classifier,
    );
    let mut cfg = config::Config::for_tests();
    cfg.storage.data_dir = path.to_owned();
    cfg.rerank.enabled = false;
    cfg.workers.extractor.interval_ms = 20;
    let spawn = ShardSpawnConfig::from_config(&cfg, deps)
        .unwrap()
        .with_runtime_memory(&memory, 0)
        .with_generation_custody(Some(sources));
    let (handle, joiner) = spawn_shard_with_schema_budget(0, spawn, budgets.remove(0)).unwrap();
    let auth_store = Arc::new(AuthStore::open(path.join("api_keys.redb")).unwrap());
    let topology = Topology {
        boot_nonce: BootNonce::from_clock(),
        connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
        shards: Arc::new(vec![handle.clone()]),
        routing: Arc::new(arc_swap::ArcSwap::from_pointee(
            RoutingTable::new(1, Default::default()).unwrap(),
        )),
        server_caps: Arc::new(ServerCapabilities::streaming_only(
            "assertion fixtures",
            vec![AuthMethod::Token],
        )),
        request_metrics: Arc::new(brain_server::metrics::request::RequestMetrics::new()),
        auth_store: auth_store.clone(),
    };
    let (trigger, signal) = ShutdownSignal::channel();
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
    Server {
        data_plane_addr: addr,
        admin_addr: addr,
        trigger,
        listener_handle: tokio::spawn(async move { listener.serve().await }),
        admin_handle: tokio::spawn(async move { Ok(addr) }),
        handles: vec![handle],
        joiners: vec![Some(joiner)],
        auth_store,
        token: Vec::new(),
        default_space: PRIMARY.id(),
        _data_dir: None,
    }
}

fn authorized(scope: Space, grant: u32) -> Option<brain_protocol::ActAs> {
    let mut selector = scope.act_as(OWNER).unwrap();
    selector.grant |= grant;
    Some(selector)
}

async fn fixture_client(server: &Server, provider: &Provider) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![PRIMARY.namespace.into()],
    );
    let mut client = Client::connect_with_token(server, &token).await;
    client.create_space(PRIMARY, OWNER).await;
    let key = server.mint(PRIMARY.namespace, PRIMARY.id(), bits::LLM_CREDENTIAL);
    let mut credentials = Client::connect_with_token(server, &key).await;
    let (_, reply) = credentials
        .call(RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
            kind: "openai".into(),
            provider: "case-script".into(),
            base_url: provider.base_url.clone(),
            model: "fixture-chat".into(),
            api_key: "fixture-placeholder".into(),
            act_as: None,
        }))
        .await;
    assert!(
        matches!(reply, ResponseBody::LlmCredentialPut(_)),
        "{reply:?}"
    );
    client
}

async fn status(client: &mut Client, scope: Space) -> SpaceStatusResponse {
    let (_, reply) = client
        .call(RequestBody::SpaceStatus(SpaceStatusRequest {
            act_as: scope.act_as(OWNER),
        }))
        .await;
    let ResponseBody::SpaceStatus(status) = reply else {
        panic!("SPACE_STATUS {scope:?}: {reply:?}");
    };
    status
}

async fn inspect(client: &mut Client, scope: Space, memory: u128) -> MemoryInspectResponse {
    let (_, reply) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: memory,
            act_as: scope.act_as(OWNER),
            trace: true,
        }))
        .await;
    let ResponseBody::MemoryInspect(view) = reply else {
        panic!("MEMORY_INSPECT {scope:?}: {reply:?}");
    };
    assert_eq!(view.memory_id, memory);
    *view
}

async fn settled(
    client: &mut Client,
    scope: Space,
    case: &Case,
    source: SourceContext,
) -> MemoryInspectResponse {
    let (_, reply) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: case.text().into(),
            session_id: 0,
            txn_id: None,
            source_context: Some((&source).into()),
            act_as: scope.act_as(OWNER),
            wait: WaitMode::Ack,
            allow_duplicates: true,
        }))
        .await;
    let ResponseBody::Encode(encoded) = reply else {
        panic!("ENCODE {}: {reply:?}", case.oracle["id"]);
    };
    let accepted = status(client, scope).await.accepted_write_lsn;
    assert!(accepted > 0);
    let result = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let status = status(client, scope).await;
            assert_eq!(status.failed_writes, 0, "{status:?}");
            if status.settled_through_lsn >= accepted {
                let view = inspect(client, scope, encoded.memory_id).await;
                assert_eq!(view.source_context.as_ref(), Some(&(&source).into()));
                let record = view.artifact.record.as_ref().unwrap();
                assert_eq!(record.text_len as usize, case.text().len());
                assert_eq!(record.created_at, source.created_at().map(Into::into));
                assert!(record.ingested_at > 0);
                assert!(
                    view.assertion_inspect
                        .as_ref()
                        .is_some_and(|view| view.receipt.is_some()),
                    "{view:?}"
                );
                return view;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await;
    match result {
        Ok(view) => view,
        Err(_) => {
            let state = status(client, scope).await;
            let view = inspect(client, scope, encoded.memory_id).await;
            panic!(
                "unsettled {} at {accepted}: {state:?}; assertions: {:?}",
                case.oracle["id"], view.assertion_inspect
            );
        }
    }
}

fn event_time(text: &str, expected: &Value) -> EventTime {
    if let Some(rows) = expected.as_array() {
        let [start, end, precision, quote, anchor, approximate] = rows.as_slice() else {
            panic!("expected time interval and provenance: {expected}");
        };
        let bound = |value: &Value| {
            value
                .as_str()
                .map_or(Bound::Open, |value| Bound::Closed(point(value)))
        };
        return EventTime::Resolved {
            interval: TimeInterval::new(bound(start), bound(end)).unwrap(),
            precision: decode(precision),
            approximate: approximate.as_bool().unwrap(),
            quote: span(text, string(quote)),
            anchor: if anchor == "SaidAt" {
                TimeAnchor::CreatedAt
            } else {
                decode(anchor)
            },
        };
    }
    match string(expected) {
        "ObservedAt" => EventTime::ObservedAt,
        "NoExpression" => EventTime::Unknown(UnknownTimeReason::NoExpression),
        "MissingAnchor" => {
            EventTime::Unknown(UnknownTimeReason::MissingAnchor(AnchorFailure::Absent))
        }
        "Ambiguous" => EventTime::Unknown(UnknownTimeReason::Ambiguous),
        other => panic!("unknown event expectation {other}"),
    }
}

fn expect_count<T>(rows: &ReceiptRows<T>, count: usize) {
    assert_eq!(rows.total() as usize, count);
    assert_eq!(rows.returned() as usize, count);
    assert_eq!(rows.rows().len(), count);
}

fn asserted(view: &MemoryInspectResponse) -> &AssertionInspectView {
    view.assertion_inspect
        .as_ref()
        .expect("traced canonical assertions")
}

fn verify_findings(case: &Case, prompt: &Value, view: &AssertionInspectView) {
    let receipt = view.receipt.as_ref().unwrap();
    let DetectReceiptView::Completed { findings } = &receipt.detect else {
        panic!("detect receipt: {:?}", receipt.detect);
    };
    let ComposeReceiptView::Completed { used, unused, .. } = &receipt.compose else {
        panic!("compose receipt: {:?}", receipt.compose);
    };
    expect_count(findings, case.script.findings.len());
    expect_count(used, case.script.used.len());
    expect_count(unused, case.script.findings.len() - case.script.used.len());

    let mut expected = Vec::new();
    for (description, selector) in &case.script.findings {
        let label = prompt["labels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["description"] == *description)
            .unwrap_or_else(|| panic!("active schema omitted {description}"));
        expected.push((
            span(case.text(), selector),
            decode::<u16>(&label["id"]),
            case.script.used.contains(selector),
        ));
    }
    expected.sort_unstable_by_key(|(span, label, _)| (span.start(), span.end(), *label));
    let mut expected_used = Vec::new();
    let mut expected_unused = Vec::new();
    for (index, ((span, label, cited), actual)) in
        expected.into_iter().zip(findings.rows()).enumerate()
    {
        assert_eq!(actual.id, index as u32);
        assert_eq!((actual.span, actual.label), (span, label));
        assert!((actual.score - SCORE).abs() < f32::EPSILON);
        if cited {
            expected_used.push(actual.id);
        } else {
            expected_unused.push(actual.id);
        }
    }
    assert_eq!(used.rows(), expected_used);
    assert_eq!(unused.rows(), expected_unused);
}

async fn entity(client: &mut Client, scope: Space, id: EntityId) -> brain_protocol::EntityView {
    let (_, reply) = client
        .call(RequestBody::EntityGet(EntityGetRequest {
            entity_id: id.to_bytes(),
            act_as: scope.act_as(OWNER),
        }))
        .await;
    let ResponseBody::EntityGet(view) = reply else {
        panic!("entity {id:?}: {reply:?}");
    };
    assert_eq!(view.entity.entity_id, id.to_bytes());
    view.entity
}

async fn verify_slot(
    client: &mut Client,
    scope: Space,
    view: &MemoryInspectResponse,
    case: &Case,
    prompt: &Value,
    actual: &AssertionFillerView,
    Slot(kind, citation): &Slot,
) {
    let text = case.text();
    match (kind, &actual.value, actual.citation) {
        (ValueKind::Entity, AssertionValueView::Entity { id, .. }, Citation::Span(actual)) => {
            let expected = span(text, citation);
            assert_eq!(actual, expected);
            let quote = expected.slice(text).unwrap();
            let row = entity(client, scope, *id).await;
            if let Some((name, alias, _)) = &case.script.alias {
                if quote == alias {
                    assert_eq!(row.canonical_name.as_deref(), Some(name.as_str()));
                    assert!(row.aliases.contains(alias));
                } else {
                    assert_eq!(row.canonical_name.as_deref(), Some(quote));
                }
            } else {
                assert_eq!(row.canonical_name.as_deref(), Some(quote));
            }
            let finding_id = finding(prompt, expected, Some("Entity")).unwrap();
            let label_id = &prompt["findings"][finding_id as usize]["label"];
            let label = prompt["labels"]
                .as_array()
                .unwrap()
                .iter()
                .find(|label| label["id"] == *label_id)
                .unwrap();
            assert_eq!(
                u64::from(row.entity_type_id),
                label["entity_type"].as_u64().unwrap_or(0)
            );
        }
        (ValueKind::SourceRole, AssertionValueView::Entity { id, .. }, actual) => {
            let source = view
                .source_context
                .as_ref()
                .unwrap()
                .validate(text)
                .unwrap();
            let expected = match citation.as_str() {
                "speaker" => {
                    assert_eq!(actual, Citation::Creator);
                    source.creator().unwrap().name()
                }
                "listener" => {
                    assert_eq!(actual, Citation::PrimaryAudience);
                    source.primary_audience().unwrap().name()
                }
                "document" => panic!("source records cannot supply an entity citation"),
                role => panic!("unknown fixture source role {role}"),
            };
            assert_eq!(
                entity(client, scope, *id).await.canonical_name.as_deref(),
                Some(expected)
            );
        }
        (
            ValueKind::Literal | ValueKind::Finding | ValueKind::Unresolved,
            AssertionValueView::Literal(literal),
            Citation::Span(actual),
        ) => {
            let expected = span(text, citation);
            assert_eq!(actual, expected);
            assert_eq!(literal.as_ref(), expected.slice(text).unwrap());
        }
        _ => panic!(
            "{} unexpected slot for {citation:?}: {actual:?}",
            case.oracle["id"]
        ),
    }
}

async fn check_view(
    client: &mut Client,
    scope: Space,
    case: &Case,
    view: &MemoryInspectResponse,
    prompt: &Value,
    absent_locale: bool,
) {
    let text = case.text();
    assert_eq!(view.text, text);
    let set = asserted(view);
    assert!(!set.truncated());
    verify_findings(case, prompt, set);
    let receipt = set.receipt.as_ref().unwrap();
    let ComposeReceiptView::Completed {
        outcomes: composed, ..
    } = &receipt.compose
    else {
        unreachable!()
    };
    let AdmitReceiptView::Completed {
        outcomes: admitted,
        downgrades,
        ..
    } = &receipt.admit
    else {
        panic!("admission receipt: {:?}", receipt.admit);
    };
    let count = case.script.rows.len();
    expect_count(composed, count);
    expect_count(admitted, count);
    expect_count(
        downgrades,
        case.script
            .rows
            .iter()
            .filter(|row| row.downgrade.is_some())
            .count(),
    );
    let count = case
        .script
        .rows
        .iter()
        .filter(|row| row.outcome.as_deref().unwrap_or("admitted") == "admitted")
        .count();
    assert_eq!(set.total_assertions() as usize, count);
    assert_eq!(set.assertions().len(), count);
    for (ordinal, script) in case.script.rows.iter().enumerate() {
        let compose = &composed.rows()[ordinal];
        let admit = &admitted.rows()[ordinal];
        let local = ordinal as u32;
        assert_eq!((compose.ordinal, admit.ordinal), (local, local));
        match script.outcome.as_deref().unwrap_or("admitted") {
            "malformed_time" => {
                assert_eq!(
                    compose.outcome,
                    ComposeDisposition::Rejected(ComposeReason::MalformedTime)
                );
                assert_eq!(
                    admit.disposition,
                    AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                        ComposeReason::MalformedTime
                    ))
                );
            }
            "missing_required_role" => {
                assert_eq!(compose.outcome, ComposeDisposition::Decoded);
                assert_eq!(
                    admit.disposition,
                    AdmissionDisposition::Dropped(AdmissionReason::InvalidRoleShape)
                );
            }
            "admitted" => {
                assert_eq!(compose.outcome, ComposeDisposition::Decoded);
                let AdmissionDisposition::Admitted(id) = admit.disposition else {
                    panic!(
                        "{} candidate {ordinal}: {:?}",
                        case.oracle["id"], admit.disposition
                    );
                };
                assert_eq!(id.ordinal(), local);
                assert_eq!(id.memory_id(), MemoryId::from_raw(view.memory_id));
                let row = set
                    .assertions()
                    .iter()
                    .find(|row| row.assertion_id == id)
                    .unwrap();
                assert_eq!(row.schema_generation_id, receipt.schema_generation_id);
                let (kind, polarity, modality) = case.qualifiers(ordinal, script);
                assert_eq!(row.kind, kind);
                assert_eq!(
                    row.polarity,
                    if polarity == Polarity::Affirmed {
                        AssertionPolarity::Positive
                    } else {
                        AssertionPolarity::Negative
                    }
                );
                assert_eq!(
                    row.modality,
                    match modality {
                        Modality::Actual | Modality::Habitual => AssertionModality::Actual,
                        Modality::Planned => AssertionModality::Intended,
                        Modality::Scheduled => AssertionModality::Scheduled,
                        Modality::Hypothetical | Modality::Possible => AssertionModality::Possible,
                        Modality::Permitted => AssertionModality::Permitted,
                        Modality::Desired => AssertionModality::Desired,
                        Modality::Expected => AssertionModality::Expected,
                        Modality::Required => AssertionModality::Required,
                        Modality::Counterfactual => AssertionModality::Counterfactual,
                    }
                );
                assert_eq!(
                    row.recurrence,
                    if modality == Modality::Habitual {
                        Recurrence::Recurring
                    } else {
                        Recurrence::Single
                    }
                );
                assert_eq!(row.span, span(text, &script.evidence));
                assert_eq!(row.text.as_ref(), row.span.slice(text).unwrap());
                assert!(!row.nested);
                assert!(row.links().is_empty());
                let predicate = row.predicate.as_ref().unwrap();
                match (&script.predicate, &script.downgrade) {
                    (Some(key), None) => {
                        assert_eq!(row.fallback, AssertionFallbackView::Declared);
                        assert_eq!(
                            predicate.resolution,
                            PredicateResolution::Declared(decode::<PredicateId>(
                                &declaration(prompt, key)["id"]
                            ))
                        );
                    }
                    _ => {
                        assert_eq!(row.fallback, AssertionFallbackView::Open);
                        assert_eq!(predicate.resolution, PredicateResolution::Open);
                        assert_eq!(predicate.text.as_deref(), Some(script.surface.as_str()));
                        assert_eq!(predicate.span, Some(span(text, &script.surface)));
                    }
                }
                let time = if absent_locale && ordinal < 2 {
                    let quote: Span =
                        decode(&case.oracle["source_metadata"]["locale_control"]["citation"]);
                    let cited = prompt["findings"].as_array().unwrap().iter().any(|entry| {
                        entry["start"] == quote.start() && entry["end"] == quote.end()
                    });
                    assert!(cited);
                    if ordinal == 0 {
                        assert!(row
                            .span
                            .slice(text)
                            .unwrap()
                            .contains(quote.slice(text).unwrap()));
                    }
                    EventTime::Unknown(decode(
                        &case.oracle["source_metadata"]["locale_control"]["event_time"]["unknown"],
                    ))
                } else {
                    event_time(text, &script.event)
                };
                let expected_time = script
                    .validity
                    .as_ref()
                    .map_or(time, |validity| event_time(text, validity));
                let actual_time = row.time();
                match expected_time {
                    EventTime::Resolved {
                        interval,
                        precision,
                        approximate,
                        quote,
                        ..
                    } => {
                        let time = actual_time.unwrap();
                        assert_eq!(time.precision, precision);
                        assert_eq!(time.span, Some(quote));
                        assert_eq!(time.approximate, approximate);
                        let actual = time.validate().unwrap().resolve(|_| None);
                        let bound = |bound| match bound {
                            Bound::Closed(point) if approximate => {
                                AssertionTimeBound::Uncertain(point)
                            }
                            Bound::Closed(point) => AssertionTimeBound::Known(point),
                            Bound::Open => AssertionTimeBound::Open,
                        };
                        assert_eq!(
                            (actual.start(), actual.end()),
                            (bound(interval.start()), bound(interval.end()))
                        );
                    }
                    EventTime::ObservedAt | EventTime::Unknown(UnknownTimeReason::NoExpression) => {
                        assert!(actual_time.is_none())
                    }
                    _ => assert!(actual_time.is_some_and(|time| time.value.is_none())),
                }
                let slots = row
                    .roles()
                    .iter()
                    .chain(row.circumstances())
                    .filter(|slot| {
                        !matches!(
                            slot.value,
                            AssertionValueView::Quantity(_) | AssertionValueView::Time(_)
                        )
                    })
                    .collect::<Vec<_>>();
                assert_eq!(slots.len(), script.slots.len());
                for (index, (actual, expected)) in slots.iter().zip(&script.slots).enumerate() {
                    let (_, slot) = expected.bind(index);
                    verify_slot(client, scope, view, case, prompt, actual, slot).await;
                }
                if let Some((filler, quote)) = &script.downgrade {
                    let downgrade = downgrades
                        .rows()
                        .iter()
                        .find(|row| row.ordinal == local)
                        .unwrap();
                    assert_eq!(downgrade.filler, *filler);
                    assert_eq!(downgrade.reason, DowngradeReason::MissingEntityEvidence);
                    let actual = slots.last().unwrap();
                    let expected = span(text, quote);
                    assert_eq!(
                        actual.value,
                        AssertionValueView::Literal(expected.slice(text).unwrap().into())
                    );
                    assert_eq!(actual.citation, Citation::Span(expected));
                }
                match (script.reporter.as_ref(), row.attribution()) {
                    (None, []) => {}
                    (Some(Slot(ValueKind::Entity, selector)), [attribution]) => {
                        let AttributionAgent::Entity(id) = attribution.agent else {
                            panic!("expected grounded attribution");
                        };
                        let span = span(text, selector);
                        assert_eq!(attribution.span, Some(span));
                        assert_eq!(
                            entity(client, scope, id).await.canonical_name.as_deref(),
                            Some(span.slice(text).unwrap())
                        );
                    }
                    (Some(Slot(ValueKind::SourceRole, role)), [attribution]) => {
                        let expected = match role.as_str() {
                            "speaker" => AttributionAgent::Creator,
                            "listener" => AttributionAgent::Audience,
                            "document" => AttributionAgent::Source,
                            role => panic!("unknown fixture attribution role {role}"),
                        };
                        assert_eq!(attribution.agent, expected);
                        assert_eq!(attribution.span, None);
                    }
                    (_, actual) => panic!("unexpected attribution chain: {actual:?}"),
                }
                let quantities = row
                    .roles()
                    .iter()
                    .chain(row.circumstances())
                    .filter_map(|slot| match &slot.value {
                        AssertionValueView::Quantity(quantity) => Some(quantity),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                assert_eq!(quantities.len(), script.quantities.len());
                for (actual, Quantity(value, amount, unit, of, approximate)) in
                    quantities.into_iter().zip(&script.quantities)
                {
                    let QuantityValue::Value(decimal) = &actual.value else {
                        panic!("expected exact quantity");
                    };
                    assert_eq!(decimal.parse::<f64>().unwrap(), *value);
                    assert_eq!(actual.spans.value, Some(span(text, amount)));
                    assert_eq!(
                        actual.spans.unit,
                        unit.as_ref().map(|quote| span(text, quote))
                    );
                    assert_eq!(actual.spans.of, of.as_ref().map(|quote| span(text, quote)));
                    assert_eq!(actual.approximate, *approximate);
                }
            }
            outcome => panic!("unrecognized fixture disposition {outcome}"),
        }
    }
    verify_relations(client, scope, view, case).await;
    let blocked = case.oracle["must_not_be_entities"]
        .as_array()
        .into_iter()
        .flatten()
        .map(string);
    for surface in blocked {
        let (_, reply) = client
            .call(RequestBody::EntityResolve(EntityResolveRequest {
                candidate_name: surface.to_owned(),
                resolution_context: String::new(),
                entity_type_hint: 0,
                allow_create: false,
                act_as: scope.act_as(OWNER),
            }))
            .await;
        match reply {
            ResponseBody::EntityResolve(row) => {
                assert_eq!(
                    row.outcome,
                    ResolutionOutcomeWire::NotFound,
                    "placeholder for {surface}: {row:?}"
                )
            }
            ResponseBody::Error(error) => assert_eq!(error.code, ErrorCodeWire::EntityNotFound),
            other => panic!("entity lookup for {surface}: {other:?}"),
        }
    }
}

async fn verify_relations(
    client: &mut Client,
    scope: Space,
    view: &MemoryInspectResponse,
    case: &Case,
) {
    let subjects: BTreeSet<_> = asserted(view)
        .assertions()
        .iter()
        .flat_map(|row| row.roles().iter().chain(row.circumstances()))
        .filter_map(|slot| match &slot.value {
            AssertionValueView::Entity { id, .. } => Some(id.to_bytes()),
            _ => None,
        })
        .collect();
    let memory = view.memory_id.to_be_bytes();
    let mut actual = BTreeSet::new();
    for subject in subjects {
        let (_, reply) = client
            .call(RequestBody::RelationListFrom(RelationListFromRequest {
                from_entity: subject,
                relation_type_filter: String::new(),
                time_range_start_unix_nanos: 0,
                time_range_end_unix_nanos: 0,
                include_superseded: false,
                include_tombstoned: false,
                limit: 32,
                cursor: Vec::new(),
                act_as: scope.act_as(OWNER),
            }))
            .await;
        let ResponseBody::RelationListFrom(page) = reply else {
            panic!("RELATION_LIST_FROM: {reply:?}");
        };
        assert!(page.is_final && page.next_cursor.is_empty());
        for edge in page.items {
            let brain_protocol::RelationView::Typed(edge) = edge else {
                continue;
            };
            let EvidenceRefWire::Inline(evidence) = &edge.evidence;
            if !evidence.contains(&memory) {
                continue;
            }
            assert_eq!(edge.polarity, AssertionPolarity::Positive);
            assert_eq!(edge.modality, AssertionModality::Actual);
            let from = entity(client, scope, EntityId::from_bytes(edge.from_entity))
                .await
                .canonical_name
                .unwrap();
            let to = entity(client, scope, EntityId::from_bytes(edge.to_entity))
                .await
                .canonical_name
                .unwrap();
            assert!(actual.insert((edge.identity.relation_type, from, to)));
        }
    }
    assert_eq!(
        actual,
        case.script.relations.iter().cloned().collect(),
        "{} relations",
        case.oracle["id"]
    );
}

async fn verify_d29_event(
    client: &mut Client,
    view: &MemoryInspectResponse,
    case: &Case,
    historical: &Value,
) {
    let canonical = &asserted(view).assertions()[0];
    let AssertionValueView::Entity { id, .. } = &canonical.roles()[0].value else {
        panic!("D29:6 event has no mover");
    };
    let (_, reply) = client
        .call(RequestBody::StatementList(StatementListRequest {
            subject: id.to_bytes(),
            predicate: case.script.rows[0].predicate.clone().unwrap(),
            kind: StatementKindWire::Event.as_storage_byte() + 1,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: false,
            include_tombstoned: false,
            limit: 8,
            cursor: Vec::new(),
            act_as: PRIMARY.act_as(OWNER),
        }))
        .await;
    let ResponseBody::StatementList(page) = reply else {
        panic!("D29:6 event statement: {reply:?}");
    };
    assert!(page.is_final && page.next_cursor.is_empty());
    assert_eq!(page.items.len(), 1);
    assert!(historical["events"].as_array().unwrap().is_empty());
    let event = &page.items[0];
    assert_eq!(event.kind, StatementKindWire::Event);
    assert_eq!(
        event.evidence,
        EvidenceRefWire::Inline(vec![view.memory_id.to_be_bytes()])
    );
    assert_eq!(
        event.object,
        StatementObjectWire::Value(StatementValueWire::Text("took".into()))
    );
    assert_ne!(historical["memory"]["text"], view.text);
    assert!(historical["entities_mentioned"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["name"] == "peace"));
    assert!(view
        .artifact
        .keyword_fields
        .iter()
        .flat_map(|field| &field.terms)
        .all(|term| term != "reflection"));
}

fn prompt_for(prompts: &Prompts, id: &str, locale: Option<&str>) -> Value {
    prompts
        .lock()
        .unwrap()
        .get(&(id.to_owned(), locale.map(str::to_owned)))
        .unwrap_or_else(|| panic!("no composed request for {id}"))
        .clone()
}

async fn create_alias(client: &mut Client, scope: Space, case: &Case) -> [u8; 16] {
    let (name, alias, type_name) = case.script.alias.as_ref().unwrap();
    let (_, upload) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: format!(
                "namespace {}\ndefine entity_type Place {{ gliner_label: \"named place\" }}",
                scope.namespace
            ),
            dry_run: false,
            act_as: authorized(scope, bits::SCHEMA_UPLOAD),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(&upload, ResponseBody::SchemaUpload(response) if response.validation_errors.is_empty()),
        "{upload:?}"
    );
    let (_, types) = client
        .call(RequestBody::EntityTypeList(
            brain_protocol::ops::entity::EntityTypeListRequest {
                act_as: scope.act_as(OWNER),
            },
        ))
        .await;
    let ResponseBody::EntityTypeList(types) = types else {
        panic!("list fixture types: {types:?}");
    };
    let type_id = types
        .items
        .iter()
        .find(|item| item.type_qname == *type_name)
        .expect("uploaded Place type")
        .entity_type_id;
    let (_, response) = client
        .call(RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: type_id,
            canonical_name: name.clone(),
            aliases: vec![alias.clone()],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: scope.act_as(OWNER),
        }))
        .await;
    let ResponseBody::EntityCreate(created) = response else {
        panic!("seed scoped alias: {response:?}");
    };
    created.entity_id
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_write_assertion_fixtures() {
    let (cases, historical, _) = bundle();
    assert!(historical["events"].as_array().unwrap().is_empty());
    assert!(historical["occurrences"].as_array().unwrap().is_empty());
    assert!(historical["statements_from_this_memory"]
        .as_array()
        .unwrap()
        .is_empty());
    let cases = Arc::new(cases);
    let prompts = Prompts::default();
    let provider = provider(cases.clone(), prompts.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let server = boot(dir.path(), cases.clone());
    let mut client = fixture_client(&server, &provider).await;
    client.create_space(SIBLING, OWNER).await;
    for (id, case) in cases.iter().filter(|(id, _)| !id.starts_with("F13")) {
        let alias = if id == "F11" {
            Some(create_alias(&mut client, PRIMARY, case).await)
        } else {
            None
        };
        let locale = case.oracle["source_metadata"]["locale"].as_str();
        let view = settled(&mut client, PRIMARY, case, case.source(id, locale)).await;
        let prompt = prompt_for(&prompts, id, locale);
        check_view(&mut client, PRIMARY, case, &view, &prompt, false).await;
        if id == "D29:6" {
            verify_d29_event(&mut client, &view, case, &historical).await;
        }
        if id == "F09" {
            let control = settled(&mut client, SIBLING, case, case.source(id, None)).await;
            let no_locale_prompt = prompt_for(&prompts, id, None);
            check_view(
                &mut client,
                SIBLING,
                case,
                &control,
                &no_locale_prompt,
                true,
            )
            .await;
        }
        if let Some(alias) = alias {
            for row in asserted(&view).assertions() {
                let AssertionValueView::Entity { id, .. } = &row.roles()[0].value else {
                    panic!("alias did not resolve");
                };
                assert_eq!(id.to_bytes(), alias);
            }
            let (_, foreign) = client
                .call(RequestBody::EntityGet(EntityGetRequest {
                    entity_id: alias,
                    act_as: SIBLING.act_as(OWNER),
                }))
                .await;
            assert!(
                matches!(foreign, ResponseBody::Error(error) if error.code == ErrorCodeWire::EntityNotFound)
            );
        }
    }
    assert_eq!(provider.completions(), cases.len() - 1);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn f13_user_schema_vs_system_only() {
    let (cases, _, dsl) = bundle();
    let cases = Arc::new(cases);
    let prompts = Prompts::default();
    let provider = provider(cases.clone(), prompts.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let server = boot(dir.path(), cases.clone());
    let mut client = fixture_client(&server, &provider).await;
    client.create_space(SIBLING, OWNER).await;

    let system = &cases["F13-control"];
    let source = system.source("F13-control", None);
    let before = settled(&mut client, PRIMARY, system, source.clone()).await;
    let sibling_before = settled(&mut client, SIBLING, system, source.clone()).await;
    let system_prompt = prompt_for(&prompts, "F13-control", None);
    check_view(&mut client, PRIMARY, system, &before, &system_prompt, false).await;
    check_view(
        &mut client,
        SIBLING,
        system,
        &sibling_before,
        &system_prompt,
        false,
    )
    .await;
    let original = asserted(&before)
        .receipt
        .as_ref()
        .unwrap()
        .schema_generation_id;
    let sibling_status = status(&mut client, SIBLING).await;

    let (_, uploaded) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: dsl,
            dry_run: false,
            act_as: authorized(PRIMARY, bits::SCHEMA_UPLOAD),
            scope: SchemaScope::Space,
        }))
        .await;
    let ResponseBody::SchemaUpload(uploaded) = uploaded else {
        panic!("SCHEMA_UPLOAD: {uploaded:?}");
    };
    assert_eq!(uploaded.namespace, PRIMARY.namespace);
    assert!(uploaded.schema_version > 0, "{uploaded:?}");
    assert!(uploaded.validation_errors.is_empty(), "{uploaded:?}");
    let generation = status(&mut client, PRIMARY)
        .await
        .schema_rederivation
        .schema_generation_id();
    assert_ne!(generation, original);
    let active = &cases["F13"];
    let after = settled(&mut client, PRIMARY, active, source).await;
    assert_ne!(after.memory_id, before.memory_id);
    let active_prompt = prompt_for(&prompts, "F13", None);
    let active_vocabulary = declaration(&active_prompt, "clinic:prescribes");
    let names: Vec<_> = active_vocabulary["roles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|role| &role["name"])
        .collect();
    let expected: Vec<_> = active.oracle["assertions"][0]["roles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|role| &role["role"])
        .collect();
    assert_eq!(names, expected);
    check_view(&mut client, PRIMARY, active, &after, &active_prompt, false).await;
    let applied = asserted(&after);
    assert_eq!(
        applied.receipt.as_ref().unwrap().schema_generation_id,
        generation
    );
    assert_eq!(after.source_context, before.source_context);
    for (index, role) in active.oracle["assertions"][0]["roles"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, role)| role["kind"] == "entity")
    {
        let AssertionValueView::Entity { id, .. } = &applied.assertions()[0].roles()[index].value
        else {
            panic!("missing custom entity in {}", role["role"]);
        };
        let row = entity(&mut client, PRIMARY, *id).await;
        assert_eq!(row.canonical_name.as_deref(), role["quote"].as_str());
        assert_eq!(
            active_vocabulary["roles"][index]["value_kinds"][0]["entity_type"],
            row.entity_type_id
        );
    }
    let sibling_after = inspect(&mut client, SIBLING, sibling_before.memory_id).await;
    assert_eq!(asserted(&sibling_after), asserted(&sibling_before));
    assert_eq!(sibling_after.artifact.graph, sibling_before.artifact.graph);
    assert_eq!(status(&mut client, SIBLING).await, sibling_status);
    assert!(provider.completions() >= 3);
    server.stop().await;
}
