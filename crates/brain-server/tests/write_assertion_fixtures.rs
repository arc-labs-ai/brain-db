#![cfg(target_os = "linux")]

mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

#[path = "support_assertions/compose_wire.rs"]
mod compose_wire;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex};

use brain_core::nodes::assertion_derivation::AssertionId;
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason, ComposeDisposition,
    ComposeReason,
};
use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::nodes::source_context::Locale;
use brain_core::nodes::{
    Attachment, AttributionAgent, AttributionBasis, AudienceMember, Citation, CreatedAt,
    PredicateResolution, QuantityValue, Source, SourceContext, SourceContextParts, StructuralSlot,
    Zone,
};
use brain_core::time::{CivilDateTime, Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::{EntityId, MemoryId, PredicateId, Relation};
use brain_extractors::classifier::model::ClassifiedSpan;
use brain_extractors::{ClassifierConfig, ClassifierModel, ExtractorError};
use brain_metadata::api_keys::bits;
use brain_metadata::relation::ops::{relation_list_from, RelationListFilter};
use brain_metadata::{AssertionProjection, MetadataDb, RowScope};
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionFallbackView, AssertionFillerView, AssertionInspectView,
    AssertionValueView, ComposeReceiptView, DetectReceiptView, InspectPage, QuantityBoundView,
};
use brain_protocol::ops::relation::typed_relation_qualification;
use brain_protocol::{
    AuthMethod, EncodeRequest, EntityCreateRequest, EntityGetRequest, EntityResolveRequest,
    ErrorCodeWire, LlmCredentialPutRequest, MemoryInspectRequest, MemoryInspectResponse,
    RelationListFromRequest, RelationView, RequestBody, ResolutionOutcomeWire, ResponseBody,
    SchemaScope, SchemaUploadRequest, ServerCapabilities, SpaceStatusRequest, SpaceStatusResponse,
    WaitMode,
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
use support_derived::{active_records, Client, Space, POLL_DEADLINE, POLL_INTERVAL};
use support_extraction_provider::Provider;
use support_harness::Server;

const ORACLES: &str = include_str!("fixtures/write_assertions.json");
const PRIMARY: Space = Space::new("clinic", "assertions");
const SIBLING: Space = Space::new(PRIMARY.namespace, "system-only");
const ALIASES: Space = Space::new(PRIMARY.namespace, "aliases");
const OWNER: &str = "fixture-owner";
/// The relation type the fixture script names an open fact's relations by;
/// the script lists only the declared relations by their own type.
const OPEN_RELATION: &str = "brain:related_to";
/// Stands for the relation type of a relation an assertion's sense projects,
/// `brain:predicate_<id>` of the canonical predicate the fact is filed under.
const SENSE_RELATION: &str = "sense";
const SCORE: f32 = 0.95;

#[derive(Deserialize)]
struct Bundle {
    oracles: BTreeMap<String, String>,
    sha256: BTreeMap<String, String>,
    native: BTreeMap<String, Script>,
    user_schema: String,
}

#[derive(Deserialize)]
struct Script {
    text: Option<String>,
    source_context: Value,
    findings: Vec<(String, String)>,
    rows: Vec<Row>,
    relations: Vec<(String, String, String)>,
    alias: Option<(String, String, String)>,
}

#[derive(Deserialize)]
struct Row {
    surface: String,
    evidence: String,
    base_form: String,
    definition: String,
    predicate: Option<String>,
    roles: Vec<Filler>,
    circumstances: Vec<Filler>,
    attribution: Option<Slot>,
    #[serde(default)]
    quantities: Vec<Quantity>,
    time: Option<Value>,
    outcome: Option<String>,
    kind: String,
    polarity: String,
    modality: String,
    recurrence: String,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ValueKind {
    Entity,
    Literal,
    SourceRole,
}

#[derive(Deserialize)]
struct Slot(ValueKind, String, #[serde(default)] Option<Value>);

#[derive(Deserialize)]
struct Filler {
    slot: String,
    value: Slot,
    label: Option<String>,
}

#[derive(Deserialize)]
struct Quantity {
    #[serde(flatten)]
    surface: QuantitySurface,
    decimal: String,
    unit: String,
    property: String,
    #[serde(default)]
    approximate: bool,
    /// The role the model files the amount under, with its qualifier label;
    /// absent for a quantity circumstance.
    #[serde(default)]
    role: Option<(String, Option<String>)>,
}

impl Quantity {
    /// The composer's typed label for this amount.
    fn typed(&self) -> Value {
        json!({
            "value": self.decimal, "high": null, "unit": self.unit,
            "bound": if self.approximate { "approx" } else { "exact" },
            "property": (self.property != "quantity").then_some(&self.property),
            "duration": null,
        })
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum QuantitySurface {
    Quote { quote: String, amount: String },
    Value { normalized: String },
}

struct Case {
    oracle: Value,
    script: Script,
    /// The referent label key of each detected selector: the kind the
    /// scripted composer names that referent with.
    kinds: BTreeMap<String, String>,
}

impl Case {
    fn text(&self) -> &str {
        self.script
            .text
            .as_deref()
            .unwrap_or_else(|| string(&self.oracle["text"]))
    }

    /// The text detection and composition read: the utterance followed by
    /// its attachment descriptions.
    fn derived(&self) -> String {
        self.source(None).derivation_text(self.text()).into_owned()
    }

    fn source(&self, locale: Option<&str>) -> SourceContext {
        let fields = &self.script.source_context;
        let created_at = fields["created_at"].as_str().map(|value| {
            let point = point(value);
            let zone = match point {
                TimePoint::Instant(_) => Zone::Offset(ZoneOffset::UTC),
                TimePoint::Civil(_) => Zone::Floating,
            };
            CreatedAt::new(point, TimePrecision::Minute, Some(zone)).unwrap()
        });
        let source = match &fields["source"] {
            Value::String(title) => Some(Source {
                id: None,
                title: Some(title.as_str().into()),
                part_of: None,
            }),
            record @ Value::Object(_) => Some(Source {
                id: optional(&record["id"]),
                title: optional(&record["title"]),
                part_of: optional(&record["part_of"]),
            }),
            _ => None,
        };
        let audience = fields["audience"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|member| AudienceMember {
                agent: decode(&member["agent"]),
                primary: decode(&member["primary"]),
            })
            .collect();
        let attachments = fields["attachments"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|attachment| Attachment {
                text: string(&attachment["text"]).into(),
                media_type: string(&attachment["media_type"]).into(),
            })
            .collect();
        let language = locale.map(|tag| Locale::new(tag.to_owned()).unwrap());
        SourceContext::new(
            SourceContextParts {
                created_at,
                creator: optional(&fields["creator"]),
                submitter: None,
                audience,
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
        "73b2cdd13acbf3d5776ed58595089dd778ba5e6e3af2d7c3fb0288a991120005"
    );
    assert_eq!(
        bundle.sha256["single"],
        "48c62fea9ed423f009972ca5b271bed0c6727599189ad60b51a38440cedb2894"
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
    let dune_trip = json!({
        "id": "T38:4", "text": single["source"]["text"],
        "must_not_be_entities": single["must_not_be_entities"],
    });
    let controls = [
        dune_trip,
        json!({"id": "stage-controls",
            "must_not_be_entities": ["Isla Gris", "ayer"]}),
        json!({"id": "F13-control", "text": clinic["text"], "must_not_be_entities": ["hives"]}),
    ];
    let cases = frozen["fixtures"]
        .as_array()
        .unwrap()
        .iter()
        .chain(sidecar["fixtures"].as_array().unwrap())
        .chain(controls.iter())
        .map(|oracle| {
            let id = string(&oracle["id"]);
            let referents = referent_keys(&bundle.user_schema);
            let mut authored = oracle.clone();
            if let Some(metadata) = sidecar["source_metadata"].get(id) {
                authored["source_metadata"] = metadata.clone();
            }
            let script = bundle
                .native
                .remove(id)
                .unwrap_or_else(|| panic!("missing script for {id}"));
            let kinds = script
                .findings
                .iter()
                .filter_map(|(prompt, selector)| {
                    Some((selector.clone(), referents.get(prompt)?.clone()))
                })
                .collect();
            (
                id.to_owned(),
                Case {
                    oracle: authored,
                    script,
                    kinds,
                },
            )
        })
        .collect();
    assert!(bundle.native.is_empty());
    (cases, historical, bundle.user_schema)
}

struct ScriptedDetections(Arc<BTreeMap<String, Case>>);

impl ClassifierModel for ScriptedDetections {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        let cases: Vec<_> = self
            .0
            .values()
            .filter(|case| case.derived() == text)
            .collect();
        assert!(!cases.is_empty(), "unexpected detection input {text:?}");
        let findings: BTreeSet<_> = cases
            .into_iter()
            .flat_map(|case| &case.script.findings)
            .collect();
        Ok(findings
            .into_iter()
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

/// Each referent label prompt of the system schema and `user_schema` with
/// its key, without the schema namespace.
fn referent_keys(user_schema: &str) -> BTreeMap<String, String> {
    use brain_protocol::schema::{LabelGroupKind, SchemaItem};
    let system = brain_metadata::system_schema::system_declarations().unwrap();
    let user = brain_protocol::schema::parse_schema(user_schema).unwrap();
    system
        .schema()
        .as_schema()
        .items
        .iter()
        .chain(&user.items)
        .filter_map(|item| match item {
            SchemaItem::DetectionLabelGroup(group) if group.kind == LabelGroupKind::Entity => {
                Some(&group.labels)
            }
            _ => None,
        })
        .flatten()
        .map(|label| {
            let key = label.key.rsplit(':').next().unwrap_or(&label.key);
            (label.prompt.clone(), key.to_owned())
        })
        .collect()
}

/// A filler value as the composer writes it: a detected referent is named
/// with the kind of its detection label, since a detection label alone is
/// never a kind.
fn compose_slot(
    kinds: &BTreeMap<String, String>,
    text: &str,
    Slot(kind, selector, proposed_type): &Slot,
) -> Value {
    match kind {
        ValueKind::Entity => {
            let quote = span(text, selector).slice(text).unwrap();
            match kinds.get(selector) {
                Some(kind) => json!({"entity": {"quote": quote, "kind": kind}}),
                None => json!({"entity": {"quote": quote}}),
            }
        }
        ValueKind::Literal => {
            let citation = span(text, selector);
            json!({"literal": {"citation": citation, "text": citation.slice(text).unwrap()}})
        }
        ValueKind::SourceRole => json!({
            "entity": {"source_role": selector, "proposed_type": proposed_type.as_ref().unwrap()}
        }),
    }
}

fn compose_filler(kinds: &BTreeMap<String, String>, text: &str, filler: &Filler) -> Value {
    let mut value = json!({"slot": filler.slot, "value": compose_slot(kinds, text, &filler.value)});
    if let Some(label) = &filler.label {
        value["label"] = json!(label);
    }
    value
}

fn compose(case: &Case, prompt: &Value) -> Value {
    let text = case.text();
    let candidates: Vec<_> = case.script.rows.iter().enumerate().map(|(ordinal, row)| {
        let evidence = span(text, &row.evidence);
        let written = span(text, &row.surface);
        let resolution = row.predicate.as_ref().map_or_else(
            || json!("open"),
            |key| json!({"declared": declaration(prompt, key)["id"]}),
        );
        let mut circumstances: Vec<_> = row.circumstances.iter()
            .map(|filler| compose_filler(&case.kinds, text, filler)).collect();
        let mut roles: Vec<_> = row.roles.iter()
            .map(|filler| compose_filler(&case.kinds, text, filler)).collect();
        for quantity in &row.quantities {
            let typed = quantity.typed();
            if let (Some((slot, label)), QuantitySurface::Quote { quote, .. }) =
                (&quantity.role, &quantity.surface)
            {
                let mut filler = compose_filler(&case.kinds, text, &Filler {
                    slot: slot.clone(),
                    value: Slot(ValueKind::Literal, quote.clone(), None),
                    label: label.clone(),
                });
                filler["value"]["typed"] = typed;
                roles.push(filler);
                continue;
            }
            let literal = match &quantity.surface {
                QuantitySurface::Quote { quote, .. } => json!({"citation": {"quote": quote}}),
                QuantitySurface::Value { normalized } => json!({"text": normalized}),
            };
            circumstances.push(json!({"slot": "quantity", "value": {"literal": literal, "typed": typed}}));
        }
        if let Some(time) = &row.time {
            let mut time = time.clone();
            let reference = span(text, string(&time["text"]));
            time["span"] = finding(prompt, reference, Some("TimeExpression"))
                .map_or_else(|| json!(reference), |id| json!({"span_id": id}));
            if time.as_object_mut().unwrap().remove("requires_region").is_some()
                && prompt["source"]["region"].is_null()
            {
                time["value"] = Value::Null;
            }
            circumstances.push(json!({"slot": "time", "value": {"time": time}}));
        }
        let attribution: Vec<_> = row.attribution.iter().map(|slot| {
            let value = compose_slot(&case.kinds, text, slot);
            let entity = &value["entity"];
            let (agent, citation) = if let Some(role) = entity.get("source_role") {
                (role.clone(), Value::Null)
            } else {
                let citation = json!({"quote": entity["quote"]});
                (json!({"entity": citation}), citation)
            };
            json!({"agent": agent, "basis": "reported", "span": citation})
        }).collect();
        json!({
            "id": ordinal + 1,
            "text": if row.outcome.as_deref() == Some("quote_not_found") { "" } else { evidence.slice(text).unwrap() },
            "span": evidence, "kind": row.kind,
            "predicate": {"base_form": row.base_form, "definition": row.definition,
                "text": written.slice(text).unwrap(), "span": written, "lang": "en",
                "resolution": resolution},
            "roles": roles,
            "circumstances": circumstances,
            "polarity": row.polarity, "modality": row.modality, "recurrence": row.recurrence, "property": null,
            "attribution": attribution, "links": [], "nested": false,
        })
    }).collect();
    compose_wire::quote_reply(prompt, candidates)
}

type PromptKey = (String, Option<String>);

#[derive(Default)]
struct FixturePrompts {
    primary: BTreeMap<PromptKey, Value>,
    followups: BTreeMap<PromptKey, usize>,
}

type Prompts = Arc<Mutex<FixturePrompts>>;

async fn provider(cases: Arc<BTreeMap<String, Case>>, prompts: Prompts) -> Provider {
    Provider::scripted_with_delay(std::time::Duration::from_millis(100), move |request| {
        let prompt = compose_wire::fixture_prompt(request)?;
        let text = string(&prompt["utterance"]);
        let case = if text == cases["F13"].text() {
            let predicate = cases["F13"].script.rows[0].predicate.as_deref().unwrap();
            let active = prompt["predicates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|declaration| declaration["key"] == predicate);
            &cases[if active { "F13" } else { "F13-control" }]
        } else {
            cases
                .values()
                .find(|case| case.derived() == text)
                .unwrap_or_else(|| panic!("unexpected compose input {text:?}"))
        };
        let key = (
            string(&case.oracle["id"]).to_owned(),
            prompt["source"]["lang"].as_str().map(str::to_owned),
        );
        if prompt["followup"] == true {
            *prompts.lock().unwrap().followups.entry(key).or_default() += 1;
            return Some(json!({"assertions": []}));
        }
        let result = compose(case, &prompt);
        prompts.lock().unwrap().primary.insert(key, prompt);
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

async fn fixture_client(server: &Server) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![PRIMARY.namespace.into()],
    );
    Client::connect_with_token(server, &token).await
}

async fn start_fixtures(
    path: &Path,
    cases: Arc<BTreeMap<String, Case>>,
    provider: &Provider,
) -> (Server, Client) {
    let server = boot(path, cases.clone());
    let mut client = fixture_client(&server).await;
    client.create_space(PRIMARY, OWNER).await;
    client.create_space(SIBLING, OWNER).await;
    let key = server.mint(PRIMARY.namespace, PRIMARY.id(), bits::LLM_CREDENTIAL);
    let mut credentials = Client::connect_with_token(&server, &key).await;
    let (_, reply) = credentials
        .call(RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
            kind: "openai".into(),
            provider: "case-script".into(),
            base_url: provider.base_url.clone(),
            model: "fixture-chat".into(),
            api_key: Some("fixture-placeholder".into()),
            act_as: None,
        }))
        .await;
    assert!(
        matches!(reply, ResponseBody::LlmCredentialPut(_)),
        "{reply:?}"
    );
    drop(credentials);
    drop(client);
    server.stop().await;

    let server = boot(path, cases);
    let client = fixture_client(&server).await;
    (server, client)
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
            limit: None,
            cursors: Default::default(),
            memory_id: memory,
            act_as: scope.act_as(OWNER),
            trace: true,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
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

fn assert_wire_text(value: &ciborium::value::Value, field: &str, expected: &str) {
    let actual = value.as_map().unwrap().iter().find_map(|(key, value)| {
        (key.as_text() == Some(field))
            .then(|| value.as_text())
            .flatten()
    });
    assert_eq!(actual, Some(expected), "wire field {field}");
}

fn expect_count<T>(rows: &InspectPage<T>, count: usize) {
    assert_eq!(rows.total() as usize, count);
    assert_eq!(rows.rows().len(), count);
    assert_eq!(rows.rows().len(), count);
}

fn asserted(view: &MemoryInspectResponse) -> &AssertionInspectView {
    view.assertion_inspect
        .as_ref()
        .expect("traced canonical assertions")
}

fn verify_findings(case: &Case, _prompt: &Value, view: &AssertionInspectView) {
    let receipt = view.receipt.as_ref().unwrap();
    let DetectReceiptView::Completed { findings } = &receipt.detect else {
        panic!("detect receipt: {:?}", receipt.detect);
    };
    let ComposeReceiptView::Completed { used, unused, .. } = &receipt.compose else {
        panic!("compose receipt: {:?}", receipt.compose);
    };
    let expected = case
        .script
        .findings
        .iter()
        .map(|(_, selector)| span(case.text(), selector))
        .collect::<Vec<_>>();
    expect_count(findings, expected.len());
    for (index, actual) in findings.rows().iter().enumerate() {
        assert_eq!(actual.id, index as u32);
        assert!(expected.contains(&actual.span));
        assert!((actual.score - SCORE).abs() < f32::EPSILON);
        assert_ne!(
            used.rows().contains(&actual.id),
            unused.rows().contains(&actual.id)
        );
    }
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
    actual: &AssertionFillerView,
    Slot(kind, citation, _): &Slot,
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
        }
        (ValueKind::SourceRole, AssertionValueView::Entity { id, .. }, actual) => {
            let source = view
                .source_context
                .as_ref()
                .unwrap()
                .validate(text)
                .unwrap();
            let expected = match citation.as_str() {
                "creator" => {
                    assert_eq!(actual, Citation::Creator);
                    source.creator().unwrap().name()
                }
                "audience" => {
                    assert_eq!(actual, Citation::PrimaryAudience);
                    source.primary_audience().unwrap().name()
                }
                "source" => panic!("source records cannot supply an entity citation"),
                role => panic!("unknown fixture source role {role}"),
            };
            assert_eq!(
                entity(client, scope, *id).await.canonical_name.as_deref(),
                Some(expected)
            );
        }
        // A code the composer quotes as a literal is an identifier: the
        // identifier floor grounds it as the entity it names.
        (ValueKind::Literal, AssertionValueView::Entity { id, .. }, Citation::Span(actual))
            if floor_identifier(citation) =>
        {
            let expected = span(text, citation);
            assert_eq!(actual, expected);
            let quote = expected.slice(text).unwrap();
            assert_eq!(
                entity(client, scope, *id).await.canonical_name.as_deref(),
                Some(quote)
            );
        }
        (ValueKind::Literal, AssertionValueView::Literal(literal), Citation::Span(actual)) => {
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
    assert!(set.assertions.next().is_none());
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
        diagnostics,
    } = &receipt.admit
    else {
        panic!("admission receipt: {:?}", receipt.admit);
    };
    let count = case.script.rows.len();
    expect_count(composed, count);
    expect_count(admitted, count);
    expect_count(downgrades, 0);
    let count = case
        .script
        .rows
        .iter()
        .filter(|row| {
            matches!(
                row.outcome.as_deref().unwrap_or("admitted"),
                "admitted" | "time_degraded"
            )
        })
        .count();
    assert_eq!(
        set.assertions.total() as usize,
        count,
        "{}: compose {:?}, admit {:?}",
        case.oracle["id"],
        composed.rows(),
        admitted.rows()
    );
    assert_eq!(set.assertions().len(), count);
    for (ordinal, script) in case.script.rows.iter().enumerate() {
        let compose = &composed.rows()[ordinal];
        let admit = &admitted.rows()[ordinal];
        let local = ordinal as u32 + 1;
        assert_eq!((compose.ordinal, admit.ordinal), (local, local));
        match script.outcome.as_deref().unwrap_or("admitted") {
            "time_degraded" => {
                assert_eq!(compose.outcome, ComposeDisposition::Decoded);
                let AdmissionDisposition::Admitted(id) = admit.disposition else {
                    panic!(
                        "{} candidate {ordinal}: {:?}",
                        case.oracle["id"], admit.disposition
                    );
                };
                let row = set
                    .assertions()
                    .iter()
                    .find(|row| row.assertion_id == id)
                    .unwrap();
                let time = row.time().unwrap();
                assert_eq!(time.value, None);
                assert_eq!(time.precision, TimePrecision::Unknown);
                assert_eq!(
                    time.span.map(|span| span.slice(text).unwrap()),
                    script.time.as_ref().map(|time| string(&time["text"]))
                );
                let path = format!("facts[{ordinal}].time.value").parse().unwrap();
                assert!(diagnostics.rows().iter().any(|row| row.0.ordinal == local
                    && row.0.kind == AdmissionDiagnosticKind::TimeInvalidEdtf
                    && row.0.path == Some(path)));
            }
            "noun_phrase_decomposition" => {
                let refusal = compose.outcome.refusal().unwrap();
                assert_eq!(refusal.reason(), ComposeReason::NounPhraseDecomposition);
                assert_eq!(
                    refusal.path().to_string(),
                    format!("facts[{ordinal}].quote")
                );
                assert_eq!(
                    admit.disposition,
                    AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                        ComposeReason::NounPhraseDecomposition
                    ))
                );
            }
            "quote_not_found" => {
                let refusal = compose.outcome.refusal().unwrap();
                assert_eq!(refusal.reason(), ComposeReason::QuoteNotFound);
                assert_eq!(
                    refusal.path().to_string(),
                    format!("facts[{ordinal}].quote")
                );
                assert_eq!(
                    admit.disposition,
                    AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                        ComposeReason::QuoteNotFound
                    ))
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
                let fields = ciborium::value::Value::serialized(row).unwrap();
                if row.fallback == AssertionFallbackView::Declared {
                    assert_wire_text(&fields, "kind", &script.kind);
                }
                assert_wire_text(&fields, "polarity", &script.polarity);
                assert_wire_text(&fields, "modality", &script.modality);
                assert_wire_text(&fields, "recurrence", &script.recurrence);
                assert_eq!(row.span, span(text, &script.evidence));
                assert_eq!(row.text.as_ref(), row.span.slice(text).unwrap());
                assert!(!row.nested);
                assert!(row.links().is_empty());
                let predicate = row.predicate.as_ref().unwrap();
                match &script.predicate {
                    Some(key) => {
                        assert_eq!(row.fallback, AssertionFallbackView::Declared);
                        assert_eq!(
                            predicate.resolution,
                            PredicateResolution::Declared(decode::<PredicateId>(
                                &declaration(prompt, key)["id"]
                            ))
                        );
                    }
                    None => {
                        assert_eq!(row.fallback, AssertionFallbackView::Open);
                        assert_eq!(predicate.resolution, PredicateResolution::Open);
                        assert_eq!(predicate.base_form.as_ref(), script.base_form);
                        assert_eq!(predicate.definition.as_ref(), script.definition);
                        if let Some(citation) = predicate.span {
                            assert_eq!(
                                predicate.text.as_deref(),
                                Some(citation.slice(text).unwrap())
                            );
                            assert_eq!(predicate.text.as_deref(), Some(script.base_form.as_str()));
                        }
                    }
                }
                match (&script.time, row.time()) {
                    (None, Some(actual)) => {
                        assert!(actual.value.is_none());
                        assert_eq!(actual.precision, brain_core::time::TimePrecision::Unknown);
                    }
                    (Some(expected), Some(actual)) => {
                        let citation = span(text, string(&expected["text"]));
                        assert_eq!(actual.span, Some(citation));
                        assert_eq!(actual.text.as_deref(), Some(citation.slice(text).unwrap()));
                        assert_eq!(
                            serde_json::to_value(actual.precision)
                                .unwrap()
                                .as_str()
                                .unwrap()
                                .to_ascii_lowercase()
                                .replace("partofday", "part_of_day")
                                .replace("unknownwithinrange", "unknown_within_range"),
                            if actual.value.is_none() {
                                "unknown"
                            } else {
                                string(&expected["precision"])
                            },
                            "{} {}",
                            case.oracle["id"],
                            script.base_form
                        );
                        let value = if absent_locale && expected["requires_region"] == true {
                            None
                        } else {
                            expected["value"].as_str()
                        };
                        assert_eq!(actual.value.as_deref(), value);
                        assert_eq!(
                            actual.approximate,
                            expected["approximate"].as_bool().unwrap()
                        );
                    }
                    (_, actual) => panic!("unexpected assertion time {actual:?}"),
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
                for extra in slots
                    .iter()
                    .filter(|slot| slot.label.as_deref() == Some("referent"))
                {
                    // A referent no role cites is kept as a mention of its
                    // quoted words rather than an entity.
                    let (
                        AssertionValueView::Entity {
                            text: Some(surface),
                            ..
                        }
                        | AssertionValueView::Literal(surface),
                        Citation::Span(citation),
                    ) = (&extra.value, extra.citation)
                    else {
                        panic!("expected a cited referent or mention: {extra:?}");
                    };
                    assert_eq!(extra.slot, StructuralSlot::Qualifiers);
                    assert_eq!(surface.as_ref(), citation.slice(text).unwrap());
                    assert!(
                        floor_identifier(surface)
                            || case
                                .script
                                .findings
                                .iter()
                                .any(|(_, selector)| span(text, selector) == citation),
                        "{}: referent {surface:?} cites {citation:?} outside the findings {:?}",
                        case.oracle["id"],
                        case.script
                            .findings
                            .iter()
                            .map(|(_, selector)| span(text, selector).slice(text).unwrap())
                            .collect::<Vec<_>>()
                    );
                }
                let slots: Vec<_> = slots
                    .into_iter()
                    .filter(|slot| slot.label.as_deref() != Some("referent"))
                    .collect();
                let expected_slots = script.roles.iter().chain(&script.circumstances);
                assert_eq!(
                    slots.len(),
                    expected_slots.clone().count(),
                    "{} {}: {slots:?}",
                    case.oracle["id"],
                    script.base_form
                );
                for (actual, expected) in slots.iter().zip(expected_slots) {
                    let fields = ciborium::value::Value::serialized(actual).unwrap();
                    assert_wire_text(&fields, "slot", &expected.slot);
                    assert_eq!(actual.label.as_deref(), expected.label.as_deref());
                    verify_slot(client, scope, view, case, actual, &expected.value).await;
                }
                match (script.attribution.as_ref(), row.attribution()) {
                    (None, [attribution]) => {
                        // The creator states the fact, named in the source
                        // context or not.
                        assert_eq!(attribution.agent, AttributionAgent::Creator);
                        assert_eq!(attribution.basis, AttributionBasis::Stated);
                        assert_eq!(attribution.span, None);
                    }
                    (Some(Slot(ValueKind::Entity, selector, _)), [attribution, relay]) => {
                        let AttributionAgent::Entity(id) = attribution.agent else {
                            panic!("expected grounded attribution");
                        };
                        assert_eq!(attribution.basis, AttributionBasis::Stated);
                        assert_eq!(relay.agent, AttributionAgent::Creator);
                        assert_eq!(relay.basis, AttributionBasis::Reported);
                        assert_eq!(relay.span, None);
                        let span = span(text, selector);
                        assert_eq!(attribution.span, Some(span));
                        assert_eq!(
                            entity(client, scope, id).await.canonical_name.as_deref(),
                            Some(span.slice(text).unwrap())
                        );
                    }
                    (Some(Slot(ValueKind::SourceRole, role, _)), [attribution]) => {
                        let expected = match role.as_str() {
                            "creator" => AttributionAgent::Creator,
                            "audience" => AttributionAgent::Audience,
                            "source" => AttributionAgent::Source,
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
                        AssertionValueView::Quantity(quantity) => Some((slot, quantity)),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                assert_eq!(quantities.len(), script.quantities.len());
                for ((slot, actual), expected) in quantities.into_iter().zip(&script.quantities) {
                    let QuantityValue::Value(decimal) = &actual.value else {
                        panic!("expected exact quantity");
                    };
                    assert_eq!(decimal.as_ref(), expected.decimal);
                    assert_eq!(actual.unit.text.as_ref(), expected.unit);
                    assert_eq!(actual.property.as_ref(), expected.property);
                    assert_eq!(
                        actual.bound == QuantityBoundView::Approximate,
                        expected.approximate
                    );
                    match &expected.surface {
                        QuantitySurface::Quote { quote, amount } => {
                            let citation = span(text, quote);
                            let component = |part: &str| {
                                let quote = citation.slice(text).unwrap();
                                let inside = span(quote, part);
                                Span::new(
                                    citation.start() + inside.start(),
                                    citation.start() + inside.end(),
                                )
                                .unwrap()
                            };
                            assert_eq!(slot.citation, Citation::Span(citation));
                            assert_eq!(actual.spans.value, Some(component(amount)));
                            assert_eq!(actual.spans.unit, Some(component(&expected.unit)));
                            assert!(!actual.inferred);
                        }
                        QuantitySurface::Value { .. } => {
                            assert_eq!(slot.citation, Citation::Inferred);
                            assert_eq!(actual.spans.value, None);
                            assert_eq!(actual.spans.unit, None);
                            assert!(actual.inferred);
                        }
                    }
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
        .map(string)
        .filter(|surface| !floor_identifier(surface));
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

/// Whether `surface` is one word mixing letters and digits that is not a
/// number with a unit written onto it: the identifier floor makes every such
/// word a memory mentions a referent, even where the composer quotes it as a
/// literal (spec/05_operations/02_write_pipeline.md, identifier floor). Such a
/// referent cites the memory's text rather than a detection, and it resolves
/// as an entity, so the oracles' older "must not be an entity" entries for
/// codes ("v4.2") do not apply to it.
fn floor_identifier(surface: &str) -> bool {
    let mut words = surface.split_whitespace();
    let (Some(word), None) = (words.next(), words.next()) else {
        return false;
    };
    let word = word.trim_matches(|ch: char| !ch.is_alphanumeric());
    let rest = word.trim_start_matches(|ch: char| ch.is_numeric() || matches!(ch, '.' | ','));
    let unit_shaped =
        rest.len() < word.len() && !rest.is_empty() && rest.chars().all(char::is_alphabetic);
    word.chars().any(char::is_alphabetic) && word.chars().any(char::is_numeric) && !unit_shaped
}

/// A projected relation: its type ([`SENSE_RELATION`] for a sense's
/// relation), endpoint names and, for a sense's relation, the role tag and
/// name of its target.
type ProjectedRelation = (String, String, String, Option<(u8, Option<String>)>);

/// Whether `edge` is a relation an assertion's sense projects: typed
/// `brain:predicate_<id>` by the canonical predicate its label carries.
fn is_sense_relation(edge: &RelationView) -> bool {
    edge.identity
        .open_label
        .as_ref()
        .and_then(|label| label.predicate)
        .is_some_and(|predicate| {
            edge.identity.relation_type == format!("brain:predicate_{}", predicate.raw())
        })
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
    let memory = view.memory_id;
    // A declared relation the script names keeps its type and pair. Every
    // other pair of a fact's entity fillers (an entity of any role or
    // circumstance; a known name merely mentioned inside the quote is a
    // mention, never a link) projects one relation of the fact's sense,
    // directed from the filler first by structural slot and then by source
    // position, and labelled with the target's slot and role name.
    let mut expected: BTreeSet<ProjectedRelation> = case
        .script
        .relations
        .iter()
        .filter(|(kind, _, _)| kind != OPEN_RELATION)
        .map(|(kind, from, to)| (kind.clone(), from.clone(), to.clone(), None))
        .collect();
    for row in asserted(view).assertions() {
        if row.nested {
            continue;
        }
        let mut bindings = Vec::new();
        for (position, filler) in row.roles().iter().chain(row.circumstances()).enumerate() {
            let AssertionValueView::Entity { id, .. } = &filler.value else {
                continue;
            };
            if filler.label.as_deref() == Some("referent") {
                continue;
            }
            let name = filler
                .label
                .as_deref()
                .or(filler.schema_role.as_deref())
                .map(str::to_owned);
            let slot = GenericRelationSlot::of_binding(filler.slot);
            bindings.push((filler.slot as u8, position, *id, (slot.tag(), name)));
        }
        bindings.sort_by_key(|(slot, position, ..)| (*slot, *position));
        for (index, (_, _, from, _)) in bindings.iter().enumerate() {
            for (_, _, to, role) in &bindings[index + 1..] {
                if to == from {
                    continue;
                }
                let from_name = entity(client, scope, *from).await.canonical_name.unwrap();
                let to_name = entity(client, scope, *to).await.canonical_name.unwrap();
                let governed = case.script.relations.iter().any(|(kind, a, b)| {
                    kind != OPEN_RELATION
                        && ((a, b) == (&from_name, &to_name) || (a, b) == (&to_name, &from_name))
                });
                if governed {
                    continue;
                }
                expected.insert((
                    SENSE_RELATION.to_owned(),
                    from_name,
                    to_name,
                    Some(role.clone()),
                ));
            }
        }
    }
    let mut actual = BTreeSet::new();
    for subject in subjects {
        let (_, reply) = client
            .call(RequestBody::RelationListFrom(RelationListFromRequest {
                from_entity: subject,
                relation_type_filter: String::new(),
                label_filter: String::new(),
                validity: brain_protocol::ValidityFilterWire::Any,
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
        for mut edge in page.items {
            if !edge
                .identity
                .evidence
                .sources
                .iter()
                .any(|source| source.memory_id == memory)
            {
                continue;
            }
            let role = if is_sense_relation(&edge) {
                edge.identity.relation_type = SENSE_RELATION.to_owned();
                let role = edge
                    .identity
                    .open_label
                    .as_ref()
                    .and_then(|label| label.role.as_ref())
                    .expect("a projected edge names its role");
                Some((role.slot().tag(), role.name().map(str::to_owned)))
            } else {
                assert_eq!(edge.polarity, brain_core::nodes::Polarity::Positive);
                assert_eq!(edge.modality, brain_core::nodes::Modality::Actual);
                None
            };
            let from = entity(client, scope, EntityId::from_bytes(edge.from_entity))
                .await
                .canonical_name
                .unwrap();
            let to = entity(client, scope, EntityId::from_bytes(edge.to_entity))
                .await
                .canonical_name
                .unwrap();
            actual.insert((edge.identity.relation_type, from, to, role));
        }
    }
    assert_eq!(actual, expected, "{} relations", case.oracle["id"]);
}

fn verify_grounded_dune_trip_event(view: &MemoryInspectResponse, case: &Case, historical: &Value) {
    let canonical = &asserted(view).assertions()[0];
    assert!(matches!(
        canonical.roles()[0].value,
        AssertionValueView::Entity { .. }
    ));
    assert_eq!(canonical.kind, brain_core::nodes::AssertionKind::Event);
    assert_eq!(
        canonical.time().unwrap().value.as_deref(),
        case.script.rows[0].time.as_ref().unwrap()["value"].as_str()
    );
    assert!(historical["events"].as_array().unwrap().is_empty());
    assert_ne!(historical["memory"]["text"], view.text);
    assert!(historical["entities_mentioned"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["name"] == "ease"));
    assert!(view
        .artifact
        .keyword_fields
        .iter()
        .flat_map(|field| &field.terms)
        .all(|term| term != "copper"));
}

fn prompt_for(prompts: &Prompts, id: &str, locale: Option<&str>) -> Value {
    prompts
        .lock()
        .unwrap()
        .primary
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
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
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
    let (server, mut client) = start_fixtures(dir.path(), cases.clone(), &provider).await;
    client.create_space(ALIASES, OWNER).await;
    for (id, case) in cases.iter().filter(|(id, _)| !id.starts_with("F13")) {
        let (scope, alias) = if case.script.alias.is_some() {
            (
                ALIASES,
                Some(create_alias(&mut client, ALIASES, case).await),
            )
        } else {
            (PRIMARY, None)
        };
        let locale = case.oracle["source_metadata"]["locale"].as_str();
        let view = settled(&mut client, scope, case, case.source(locale)).await;
        let prompt = prompt_for(&prompts, id, locale);
        check_view(&mut client, scope, case, &view, &prompt, false).await;
        if id == "T38:4" {
            verify_grounded_dune_trip_event(&view, case, &historical);
        }
        if id == "F09" {
            let control = settled(&mut client, SIBLING, case, case.source(None)).await;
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
                    act_as: PRIMARY.act_as(OWNER),
                }))
                .await;
            assert!(
                matches!(foreign, ResponseBody::Error(error) if error.code == ErrorCodeWire::EntityNotFound)
            );
        }
    }
    {
        let prompts = prompts.lock().unwrap();
        assert_eq!(prompts.primary.len(), cases.len() - 1);
        for (key, count) in &prompts.followups {
            assert!(
                prompts.primary.contains_key(key),
                "no primary request for {key:?}"
            );
            assert_eq!(*count, 1, "one coverage follow-up for {key:?}");
        }
        assert_eq!(
            provider.completions(),
            prompts.primary.len() + prompts.followups.values().sum::<usize>()
        );
    }
    server.stop().await;
}

async fn relations_from(client: &mut Client, scope: Space, id: EntityId) -> Vec<RelationView> {
    let (_, reply) = client
        .call(RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: id.to_bytes(),
            relation_type_filter: String::new(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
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
    page.items
}

fn entity_role(
    row: &brain_protocol::ops::assertion_read::AssertionInspectRow,
    slot: StructuralSlot,
) -> EntityId {
    let value = &row
        .roles()
        .iter()
        .find(|filler| filler.slot == slot)
        .expect("cited role")
        .value;
    let AssertionValueView::Entity { id, .. } = value else {
        panic!("grounded role: {value:?}");
    };
    *id
}

/// The labelled `related_to` relations `memory` projected from `from`, with
/// the assertions of `memory` behind each.
fn open_projections(
    path: &Path,
    scope: Space,
    memory: u128,
    from: EntityId,
) -> Vec<(Relation, Vec<AssertionId>)> {
    let (identity, records) = active_records(path, scope, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let memory = MemoryId::from_raw(memory);
    let scope = RowScope::new(memory.namespace(), identity.space());
    let filter = RelationListFilter {
        relation_type: None,
        current_only: true,
        limit: 0,
    };
    relation_list_from(&txn, scope, from, &filter)
        .unwrap()
        .into_iter()
        .filter(|edge| edge.open_label.is_some())
        .filter_map(|edge| {
            let assertions: Vec<_> = AssertionProjection::Relation(edge.id)
                .sources(&txn, &[memory], 32)
                .unwrap()
                .into_iter()
                .map(|(_, assertion)| assertion)
                .collect();
            (!assertions.is_empty()).then_some((edge, assertions))
        })
        .collect()
}

fn assert_open_projections(path: &Path, scope: Space, view: &MemoryInspectResponse) -> EntityId {
    let [row] = asserted(view).assertions() else {
        panic!("one open assertion");
    };
    let from = entity_role(row, StructuralSlot::Subject);
    let predicate = row.predicate.as_ref().unwrap();
    assert_eq!(predicate.resolution, PredicateResolution::Open);
    let edges = open_projections(path, scope, view.memory_id, from);
    assert_eq!(edges.len(), 2);
    for (slot, label) in [
        (StructuralSlot::Object, GenericRelationSlot::Object),
        (StructuralSlot::Recipient, GenericRelationSlot::Recipient),
    ] {
        let target = entity_role(row, slot);
        let (edge, assertions) = edges
            .iter()
            .find(|(edge, _)| {
                edge.open_label
                    .as_ref()
                    .and_then(|open| open.role.as_ref())
                    .is_some_and(|role| role.slot() == label)
            })
            .expect("labelled projection by structural slot");
        assert_eq!(assertions, &vec![row.assertion_id]);
        let open = edge.open_label.as_ref().unwrap();
        assert_eq!(
            open.text,
            predicate
                .text
                .as_deref()
                .unwrap_or(predicate.base_form.as_ref())
        );
        assert_eq!(open.definition, predicate.definition.as_ref());
        assert!(open.predicate.is_some(), "the canonical predicate");
        assert_eq!((edge.from_entity, edge.to_entity), (from, target));
        let qualification = typed_relation_qualification(edge.polarity, edge.modality);
        assert_eq!(
            (
                qualification.polarity,
                qualification.modality,
                qualification.recurrence
            ),
            (row.polarity, row.modality, row.recurrence)
        );
    }
    from
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn user_schema_preserves_declared_clinical_assertions() {
    use brain_protocol::ops::space_state::SchemaRederivationState;

    let (cases, _, dsl) = bundle();
    let cases = Arc::new(cases);
    let prompts = Prompts::default();
    let provider = provider(cases.clone(), prompts.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client) = start_fixtures(dir.path(), cases.clone(), &provider).await;

    let system = &cases["F13-control"];
    let source = system.source(None);
    let before = settled(&mut client, PRIMARY, system, source.clone()).await;
    let main_prompt = prompt_for(&prompts, "F13-control", None);
    check_view(&mut client, PRIMARY, system, &before, &main_prompt, false).await;
    let sibling_before = settled(&mut client, SIBLING, system, source).await;
    let sibling_prompt = prompt_for(&prompts, "F13-control", None);
    check_view(
        &mut client,
        SIBLING,
        system,
        &sibling_before,
        &sibling_prompt,
        false,
    )
    .await;
    let original = &asserted(&before).assertions()[0];
    let sibling_status = status(&mut client, SIBLING).await;
    drop(client);
    server.stop().await;
    let original_from = assert_open_projections(dir.path(), PRIMARY, &before);
    let sibling_from = assert_open_projections(dir.path(), SIBLING, &sibling_before);
    let server = boot(dir.path(), cases.clone());
    let mut client = fixture_client(&server).await;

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
    assert!(uploaded.validation_errors.is_empty(), "{uploaded:?}");
    let generation = status(&mut client, PRIMARY)
        .await
        .schema_rederivation
        .schema_generation_id();
    assert_ne!(generation, original.schema_generation_id);

    let after = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let progress = status(&mut client, PRIMARY).await.schema_rederivation;
            assert_eq!(progress.schema_generation_id(), generation);
            assert_eq!(progress.failed(), 0, "{progress:?}");
            if progress.state() == SchemaRederivationState::Complete {
                assert_eq!(progress.replaced(), 1);
                return inspect(&mut client, PRIMARY, before.memory_id).await;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("schema replacement of the original memory");
    assert_eq!(after.memory_id, before.memory_id);
    assert_eq!(after.source_context, before.source_context);
    assert_eq!(
        after.artifact.record.as_ref().unwrap().ingested_at,
        before.artifact.record.as_ref().unwrap().ingested_at
    );
    let active = &cases["F13"];
    let active_prompt = prompt_for(&prompts, "F13", None);
    check_view(&mut client, PRIMARY, active, &after, &active_prompt, false).await;
    let row = &asserted(&after).assertions()[0];
    assert_eq!(row.schema_generation_id, generation);
    assert_ne!(row.assertion_id, original.assertion_id);
    assert_eq!((row.span, &row.text), (original.span, &original.text));
    let key = active.script.rows[0].predicate.as_deref().unwrap();
    let (_, types) = client
        .call(RequestBody::EntityTypeList(
            brain_protocol::EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: PRIMARY.act_as(OWNER),
            },
        ))
        .await;
    let ResponseBody::EntityTypeList(types) = types else {
        panic!("list the activated clinical types: {types:?}");
    };
    let vocabulary = declaration(&active_prompt, key);
    for (filler, (declaration, entity_type)) in
        row.roles()
            .iter()
            .zip(vocabulary["roles"].as_array().unwrap().iter().zip([
                Some("clinic:Clinician"),
                Some("clinic:Patient"),
                Some("clinic:Medication"),
                None,
            ]))
    {
        assert_eq!(filler.schema_role.as_deref(), declaration["name"].as_str());
        let fields = ciborium::value::Value::serialized(filler).unwrap();
        assert_wire_text(&fields, "slot", string(&declaration["slot"]));
        if let Some(entity_type) = entity_type {
            let AssertionValueView::Entity { id, .. } = filler.value else {
                panic!("expected a declared entity: {filler:?}");
            };
            let expected = types
                .items
                .iter()
                .find(|row| row.type_qname == entity_type)
                .unwrap();
            assert_eq!(
                entity(&mut client, PRIMARY, id).await.entity_type_id,
                expected.entity_type_id
            );
        }
    }
    let from = entity_role(row, StructuralSlot::Subject);
    let to = entity_role(row, StructuralSlot::Recipient);
    // The declared relation; the subject's other links are relations of the
    // fact's sense, which carry the sense's predicate on their label.
    let edges = relations_from(&mut client, PRIMARY, from).await;
    let declared: Vec<_> = edges
        .iter()
        .filter(|edge| !is_sense_relation(edge))
        .collect();
    let [edge] = declared.as_slice() else {
        panic!("declared projection: {edges:?}");
    };
    assert_eq!(edge.identity.evidence.count, 1);
    assert_eq!(
        edge.identity
            .evidence
            .sources
            .iter()
            .map(|source| source.memory_id)
            .collect::<Vec<_>>(),
        vec![before.memory_id]
    );
    assert_eq!(edge.identity.relation_type, key);
    assert_eq!(
        (edge.from_entity, edge.to_entity),
        (from.to_bytes(), to.to_bytes())
    );
    let sibling_after = inspect(&mut client, SIBLING, sibling_before.memory_id).await;
    assert_eq!(asserted(&sibling_after), asserted(&sibling_before));
    assert_eq!(sibling_after.artifact.graph, sibling_before.artifact.graph);
    // The processing-lag budget follows the data volume's free space, not the
    // space's writes.
    assert_eq!(
        SpaceStatusResponse {
            processing_lag_budget: sibling_status.processing_lag_budget,
            ..status(&mut client, SIBLING).await
        },
        sibling_status
    );
    drop(client);
    server.stop().await;
    assert!(open_projections(dir.path(), PRIMARY, before.memory_id, original_from).is_empty());
    assert_eq!(
        assert_open_projections(dir.path(), SIBLING, &sibling_after),
        sibling_from
    );
}
