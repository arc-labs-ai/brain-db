use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_core::nodes::assertion::Modality;
use brain_core::nodes::{AssertionKind, SourceContext};
use brain_core::time::Span;
use brain_core::MemoryId;
use brain_extractors::classifier::model::ClassifiedSpan;
use brain_extractors::{ClassifierConfig, ClassifierModel, ExtractorError};
use brain_metadata::api_keys::bits;
use brain_protocol::ops::assertion_read::AssertionInspectView;
use brain_protocol::ops::memory::{
    EncodeRequest, EncodeResponse, ForgetRequest, MemoryInspectRequest, MemoryInspectResponse,
};
use brain_protocol::ops::relation::{RelationListFromRequest, RelationView};
use brain_protocol::schema::{LabelGroupKind, SchemaItem};
use brain_protocol::{ErrorCodeWire, ForgetMode, RequestBody, ResponseBody, WaitMode};
use brain_protocol::{SchemaScope, SchemaUploadRequest};
use brain_server::shard::{
    credential_resolver::ShardCredentials, ShardClassifier, ShardDeps, ShardSpawnConfig,
};
use redb::ReadableTable;
use serde_json::{json, Value};

use crate::config::{Config, KeystoreConfig};
use crate::support_derived::{Client, Space, Subscription, POLL_DEADLINE, POLL_INTERVAL};
use crate::support_extraction_provider::Provider;
use crate::support_harness::{self, KeywordDispatcher, ProviderKey, Server};

pub const SPACE: Space = Space::new("assertions", "invariants");
pub const SUBJECT: &str = "test-reader";
const FIXTURE_SCHEMA: &str = include_str!("../fixtures/assertion-invariants.brain");

type Completion = Box<dyn Fn(&Value) -> Vec<Value> + Send>;
type Detections = Arc<Mutex<HashMap<String, Vec<ClassifiedSpan>>>>;
/// Per memory text, the referent label key each detected name is scripted
/// under: the kind the scripted composer gives that name.
type NameKinds = Arc<Mutex<HashMap<String, HashMap<String, String>>>>;

pub struct Script {
    detections: Detections,
    kinds: NameKinds,
    completions: Arc<Mutex<HashMap<String, Completion>>>,
    provider: Provider,
    embed: Arc<KeywordDispatcher>,
}

impl Script {
    pub async fn new() -> Self {
        Self::with_compose_delay(Duration::ZERO).await
    }

    pub async fn with_compose_delay(delay: Duration) -> Self {
        let completions = Arc::new(Mutex::new(HashMap::<String, Completion>::new()));
        let kinds = NameKinds::default();
        let replies = Arc::clone(&completions);
        let named = Arc::clone(&kinds);
        let provider = Provider::scripted_with_delay(delay, move |request| {
            let mut prompt = compose_prompt(request)?;
            let text = prompt["utterance"].as_str()?.to_owned();
            if let Some(kinds) = scripted(&named.lock().unwrap(), &text) {
                prompt["kinds"] = json!(kinds);
            }
            let replies = replies.lock().unwrap();
            Some(compose_response(
                &prompt,
                scripted(&replies, &text).expect(&text)(&prompt),
            ))
        })
        .await;
        Self {
            detections: Arc::default(),
            kinds,
            completions,
            provider,
            embed: KeywordDispatcher::new(&[("assertion-test", 0)], [0x34; 16]),
        }
    }

    pub fn set(
        &self,
        text: &str,
        detections: &[(&str, &str)],
        compose: impl Fn(&Value) -> Vec<Value> + Send + 'static,
    ) {
        let system = brain_metadata::system_schema::system_declarations().unwrap();
        let fixture = brain_protocol::schema::parse_schema(FIXTURE_SCHEMA).unwrap();
        let mut kinds = HashMap::new();
        let spans = detections
            .iter()
            .map(|(surface, label_key)| {
                let span = quote(text, surface);
                let (group, label) = fixture
                    .items
                    .iter()
                    .chain(&system.schema().as_schema().items)
                    .filter_map(|item| match item {
                        SchemaItem::DetectionLabelGroup(group) => Some(group),
                        _ => None,
                    })
                    .flat_map(|group| group.labels.iter().map(move |label| (group, label)))
                    .find(|(_, label)| label.key.rsplit(':').next() == Some(*label_key))
                    .unwrap_or_else(|| panic!("active label {label_key}"));
                // The composer names a detected referent with the kind its
                // label states; a detection label alone types nothing.
                if group.kind == LabelGroupKind::Entity {
                    kinds.insert((*surface).to_owned(), (*label_key).to_owned());
                }
                ClassifiedSpan {
                    label: label.prompt.to_string(),
                    text: (*surface).to_owned(),
                    char_start: span.start() as usize,
                    char_end: span.end() as usize,
                    confidence: 0.99,
                }
            })
            .collect();
        self.detections.lock().unwrap().insert(text.into(), spans);
        self.kinds.lock().unwrap().insert(text.into(), kinds);
        self.completions
            .lock()
            .unwrap()
            .insert(text.into(), Box::new(compose));
    }

    pub fn calls(&self) -> usize {
        self.provider.completions()
    }

    pub fn embedding_inputs(&self) -> Vec<String> {
        self.embed.embedded()
    }

    pub async fn boot(&self, path: &Path) -> (Server, Client) {
        support_harness::install_multi_namespace_bounds();
        let sources = Arc::new(keystore(path));
        let credentials = Arc::new(ShardCredentials::new(Arc::new(
            brain_crypto::load_or_create(path).unwrap(),
        )));
        let classifier = ShardClassifier::new(
            ClassifierConfig::default(),
            Arc::new(Detector(Arc::clone(&self.detections))),
        );
        let mut cfg = Config::for_tests();
        cfg.storage.data_dir = path.to_path_buf();
        cfg.rerank.enabled = false;
        let server = support_harness::start_with_configured_provider(
            path,
            self.embed.clone(),
            ProviderKey {
                namespace: SPACE.namespace,
                provider: "openai",
                base_url: &self.provider.base_url,
                model: "fixture-chat",
                api_key: "sk-assertion-test",
            },
            |_| {
                let deps = ShardDeps::new(
                    self.embed.clone(),
                    Arc::new(brain_embed::CueCache::disabled()),
                    None,
                    Some(credentials.clone()),
                    Some(sources.clone()),
                    classifier.clone(),
                );
                ShardSpawnConfig::from_config(&cfg, deps)
                    .unwrap()
                    .with_generation_custody(Some(sources.clone()))
            },
        )
        .await;
        let client = Client::connect(&server, &[SPACE.namespace]).await;
        (server, client)
    }

    pub async fn start(&self, path: &Path) -> (Server, Client, Subscription) {
        let (server, mut client) = self.boot(path).await;
        client.create_space(SPACE, SUBJECT).await;
        let token = server.mint_with_may_act(
            "schema-fixture",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | bits::SCHEMA_UPLOAD,
            vec![SPACE.namespace.into()],
        );
        let mut schema_client = Client::connect_with_token(&server, &token).await;
        let mut act_as = SPACE.act_as(SUBJECT).unwrap();
        act_as.grant = bits::SCHEMA_UPLOAD;
        let (_, uploaded) = schema_client
            .call(RequestBody::SchemaUpload(SchemaUploadRequest {
                schema_document: FIXTURE_SCHEMA.into(),
                dry_run: false,
                act_as: Some(act_as),
                scope: SchemaScope::Space,
            }))
            .await;
        let ResponseBody::SchemaUpload(uploaded) = uploaded else {
            panic!("{uploaded:?}");
        };
        assert!(uploaded.validation_errors.is_empty(), "{uploaded:?}");
        let events = Subscription::open(&server, SPACE).await;
        (server, client, events)
    }
}

pub fn keystore(path: &Path) -> brain_server::shard::keys::KeystoreKeySources {
    let config = KeystoreConfig {
        dir: Some(path.join("keystore")),
        replica_dir: Some(path.join("destruction-log")),
        signing_seed: None,
    };
    brain_server::shard::keys::open(&config, path, None).unwrap()
}

struct Detector(Detections);

impl ClassifierModel for Detector {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        Ok(scripted(&self.0.lock().unwrap(), text)
            .into_iter()
            .flatten()
            .filter(|finding| labels.contains(&finding.label.as_str()))
            .cloned()
            .collect())
    }

    fn version(&self) -> &str {
        "assertion-script"
    }
}

/// The script for a derivation text: the entry keyed by the memory text it
/// begins with. A memory's derivation text is its stored text, then each
/// attachment description after a blank line.
fn scripted<'a, V>(scripts: &'a HashMap<String, V>, derived: &str) -> Option<&'a V> {
    scripts.get(derived).or_else(|| {
        scripts.iter().find_map(|(text, script)| {
            derived
                .strip_prefix(text.as_str())
                .is_some_and(|rest| rest.starts_with("\n\n"))
                .then_some(script)
        })
    })
}

pub fn quote(text: &str, surface: &str) -> Span {
    let start = text
        .find(surface)
        .unwrap_or_else(|| panic!("{surface:?} in {text:?}"));
    Span::new(
        start.try_into().unwrap(),
        (start + surface.len()).try_into().unwrap(),
    )
    .unwrap()
}

pub fn compose_prompt(request: &Value) -> Option<Value> {
    compose_wire::fixture_prompt(request)
}

mod compose_wire;

pub fn compose_response(prompt: &Value, candidates: Vec<Value>) -> Value {
    compose_wire::quote_reply(prompt, candidates)
}

pub fn finding(_prompt: &Value, surface: &str) -> Value {
    json!({"quote": surface})
}

pub fn candidate(text: &str, surface: &str, kind: AssertionKind) -> Value {
    let mut row = cited_candidate(text, text, kind);
    row["predicate"] = json!({
        "base_form": surface, "definition": surface, "text": surface,
        "span": quote(text, surface), "lang": "en", "resolution": "open"
    });
    row
}

pub fn cited_candidate(text: &str, evidence: &str, kind: AssertionKind) -> Value {
    let kind = match kind {
        AssertionKind::Event => "event",
        AssertionKind::State => "state",
    };
    json!({
        "text": evidence,
        "span": quote(text, evidence),
        "predicate": null,
        "kind": kind,
        "roles": [],
        "circumstances": [],
        "polarity": "positive",
        "modality": Modality::Actual,
        "recurrence": "single", "property": null,
        "attribution": [],
        "links": [],
        "nested": false
    })
}

pub fn declared_candidate(
    prompt: &Value,
    key: &str,
    surface: &str,
    kind: AssertionKind,
    bindings: &[(&str, Value)],
) -> Value {
    declared_proposal(prompt, key, surface, kind, bindings)
        .unwrap_or_else(|| panic!("active predicate {key}"))
}

pub fn declared_proposal(
    prompt: &Value,
    key: &str,
    surface: &str,
    kind: AssertionKind,
    bindings: &[(&str, Value)],
) -> Option<Value> {
    let declaration = prompt["predicates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["key"] == key)?;
    let text = prompt["utterance"].as_str().unwrap();
    let body = match prompt["source"]["attachments"]
        .as_array()
        .and_then(|attachments| attachments.first())
    {
        Some(first) => {
            let start = first["span"][0].as_u64().unwrap().try_into().unwrap();
            let (offset, _) = text.char_indices().nth(start).unwrap();
            text[..offset].strip_suffix("\n\n").unwrap()
        }
        None => text,
    };
    let mut candidate = candidate(body, surface, kind);
    candidate["predicate"]["base_form"] = json!(key.split_once(':').unwrap().1);
    candidate["predicate"]["resolution"] = json!({"declared": declaration["id"]});
    let roles = declaration["roles"].as_array().unwrap();
    for role in roles {
        let name = role["name"].as_str().unwrap();
        let Some((_, value)) = bindings.iter().find(|(candidate, _)| *candidate == name) else {
            continue;
        };
        let slot = role["slot"].as_str().unwrap();
        let mut filler = json!({"slot": slot, "value": value});
        if slot == "qualifiers" {
            filler["label"] = json!(name);
        }
        let field = if slot == "condition" {
            "circumstances"
        } else {
            "roles"
        };
        candidate[field].as_array_mut().unwrap().push(filler);
    }
    Some(candidate)
}

pub fn literal(text: &str, surface: &str) -> Value {
    json!({"literal": {"citation": quote(text, surface), "text": surface}})
}

pub fn entity_finding(prompt: &Value, surface: &str) -> Value {
    json!({"entity": finding(prompt, surface)})
}

pub fn source_person(role: &str) -> Value {
    json!({"entity": {
        "source_role": role,
        "proposed_type": {"base_form": "Person", "definition": "individual"}
    }})
}

pub async fn encode(client: &mut Client, text: &str, context: Option<SourceContext>) -> MemoryId {
    MemoryId::from_raw(encode_ack(client, text, context).await.memory_id)
}

pub async fn encode_ack(
    client: &mut Client,
    text: &str,
    context: Option<SourceContext>,
) -> EncodeResponse {
    let (_, result) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id: None,
            source_context: context.as_ref().map(Into::into),
            act_as: SPACE.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates: true,
        }))
        .await;
    let ResponseBody::Encode(response) = result else {
        panic!("ENCODE {text:?}: {result:?}");
    };
    assert!(!response.was_deduplicated);
    response
}

pub async fn inspect_in(client: &mut Client, space: Space, memory: MemoryId) -> ResponseBody {
    client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: u128::from_be_bytes(memory.to_be_bytes()),
            act_as: space.act_as(SUBJECT),
            trace: true,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
        }))
        .await
        .1
}

pub async fn inspect(client: &mut Client, memory: MemoryId) -> MemoryInspectResponse {
    let result = inspect_in(client, SPACE, memory).await;
    let ResponseBody::MemoryInspect(response) = result else {
        panic!("MEMORY_INSPECT {memory:?}: {result:?}");
    };
    *response
}

pub async fn relations_from(
    client: &mut Client,
    from: [u8; 16],
    predicate: &str,
) -> Vec<RelationView> {
    let (_, response) = client
        .call(RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: from,
            relation_type_filter: predicate.into(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 16,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::RelationListFrom(page) = response else {
        panic!("RELATION_LIST_FROM: {response:?}");
    };
    assert!(page.is_final);
    assert!(page.next_cursor.is_empty());
    page.items
}

pub async fn forget_hard(client: &mut Client, memory: MemoryId) {
    let (_, response) = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id: memory.raw(),
            mode: ForgetMode::Hard,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(response, ResponseBody::Forget(_)), "{response:?}");
}

pub async fn assert_hidden(client: &mut Client, space: Space, memory: MemoryId) {
    let result = inspect_in(client, space, memory).await;
    let ResponseBody::Error(error) = result else {
        panic!("scope disclosed {memory:?}: {result:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::MemoryNotFound);
}

pub fn assertions(response: &MemoryInspectResponse) -> &AssertionInspectView {
    response
        .assertion_inspect
        .as_ref()
        .expect("settled assertion set")
}

pub async fn settled(
    client: &mut Client,
    events: &mut Subscription,
    memory: MemoryId,
) -> MemoryInspectResponse {
    events
        .wait_for_extraction(&[u128::from_be_bytes(memory.to_be_bytes())])
        .await;
    let response = inspect(client, memory).await;
    assert!(assertions(&response).receipt.is_some());
    response
}

pub fn seed_retry(path: &Path, memory: MemoryId, recorded_at: u64) {
    use brain_metadata::{extraction_queue_enqueue, work_pending_mark, MetadataDb, SpaceWork};

    let control = crate::support_derived::control_store(path, SPACE.namespace, None);
    let control = MetadataDb::open(control).unwrap();
    let txn = control.write_txn().unwrap();
    work_pending_mark(
        &txn,
        brain_core::SpaceId::from(SPACE.id()),
        SpaceWork::Derivation,
        recorded_at,
    )
    .unwrap();
    txn.commit().unwrap();
    drop(control);

    let (_, records) = crate::support_derived::active_records(path, SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.write_txn().unwrap();
    extraction_queue_enqueue(&txn, memory, recorded_at).unwrap();
    txn.commit().unwrap();
}

pub async fn wait_for_inspect(
    client: &mut Client,
    memory: MemoryId,
    ready: impl Fn(&MemoryInspectResponse) -> bool,
) -> Option<MemoryInspectResponse> {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let response = inspect(client, memory).await;
            if ready(&response) {
                return response;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .ok()
}

pub fn source_events(
    txn: &redb::ReadTransaction,
    memory: MemoryId,
) -> Vec<brain_metadata::EventPosting> {
    let page = brain_metadata::event_postings(
        txn,
        &brain_metadata::EventLookup::Source(memory),
        brain_metadata::EventProjection::Event,
        None,
        brain_metadata::EventPostingStart::First,
        16,
    )
    .unwrap();
    assert!(page.complete);
    page.postings
}

fn with_owner_keys<T>(
    path: &Path,
    identity: brain_storage::SpaceIdentity,
    run: impl FnOnce(&dyn brain_metadata::tables::entity_mention::EntityKeys) -> T,
) -> T {
    use brain_metadata::{GenerationKeyState, GenerationRootKeys};

    let ns = crate::support_derived::namespace_paths(path, SPACE.namespace, None);
    let (_, mut custody, ring) = keystore(path)
        .open_generation_custody_existing(&ns)
        .unwrap()
        .into_parts();
    let roots = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let GenerationKeyState::Live(root) = roots.lookup_existing().unwrap() else {
        panic!("fixture custody is not live");
    };
    run(&roots.entity_keys(root.binding()).unwrap())
}

pub fn check_stalled_retry(path: &Path, prior_records: &Path, memory: MemoryId, text: &str) {
    use brain_core::nodes::assertion_derivation::{
        ComposeLimits, ComposedAssertions, DerivationAttemptContext, DerivationKey, DetectedSpans,
    };
    use brain_metadata::schema::declared::ActiveVocabulary;
    use brain_metadata::space_schema::SchemaSnapshotLimits;
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::{
        apply_space_derivation_in_txn, extraction_queue_enqueue, AdmissionInput, DerivationOrigin,
        DerivationSettlement, MetadataDb, RowScope, SpaceAssertionTable, SpaceDerivation,
    };
    use brain_storage::wal::Lsn;

    let (identity, _) = crate::support_derived::active_records(path, SPACE, None);
    with_owner_keys(path, identity, |keys| {
        let db = MetadataDb::open(prior_records).unwrap();
        let scope = RowScope::new(memory.namespace(), identity.space());
        let read = db.read_txn().unwrap();
        let source = read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(memory.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let (lsn, previous) =
            SpaceAssertionTable::for_generation(identity, scope.namespace(), keys)
                .read(&read, memory, source.subject(), text)
                .unwrap()
                .unwrap();
        assert!(!previous.assertions().is_empty());
        let vocabulary =
            ActiveVocabulary::read_exact(&read, scope, identity, SchemaSnapshotLimits::EMBEDDED)
                .unwrap();
        let key = DerivationKey::new(memory, previous.key().generation().next().unwrap()).unwrap();
        let attempt = DerivationAttemptContext::new(
            key,
            source.encoded_at_lsn,
            source.open_source_context(Some(keys), text).unwrap(),
            brain_core::nodes::IngestedAt::from_commit_clock(source.ingested_at),
            Arc::clone(vocabulary.schema()),
        )
        .unwrap();
        let derived = brain_core::nodes::derivation_text(text, attempt.source_context());
        let findings =
            DetectedSpans::new(vec![], vocabulary.detection_labels(), &derived, 8).unwrap();
        let composed = ComposedAssertions::new(
            vec![],
            ComposeLimits {
                max_candidates: 4,
                max_roles: 4,
            },
        )
        .unwrap();
        let input =
            AdmissionInput::new(identity, scope, &attempt, &derived, &findings, &composed).unwrap();
        let txn = db.statement_write_txn().unwrap();
        extraction_queue_enqueue(&txn, memory, source.ingested_at).unwrap();
        let prepared =
            SpaceDerivation::prepare_assertions(&txn, keys, &vocabulary, input, &|_| None).unwrap();
        let replacement = {
            let settlement = DerivationSettlement::Assertions(prepared);
            SpaceDerivation::new(
                identity,
                scope.namespace(),
                DerivationOrigin::Extraction { memory_id: memory },
                source.subject(),
                source.session(),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    source.ingested_at,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        apply_space_derivation_in_txn(&txn, &replacement, keys, Lsn(lsn.raw() + 1)).unwrap_or_else(
            |error| panic!("owner refused replacement of the populated generation: {error:?}"),
        );
    });
}

pub fn replay_replacement(
    path: &Path,
    prior_records: &Path,
    memory: MemoryId,
    forgotten: MemoryId,
    text: &str,
) {
    use brain_core::nodes::assertion_derivation::{
        AssertionCandidate, AssertionCandidateParts, CandidateOutcome, CandidatePredicate,
        CitationRef, ComposeLimits, ComposedAssertions, ComposedCandidate,
        DerivationAttemptContext, DerivationGeneration, DerivationKey, DetectedSpans,
    };
    use brain_core::SubjectId;
    use brain_metadata::relation::ops::relations_with_evidence;
    use brain_metadata::schema::declared::ActiveVocabulary;
    use brain_metadata::space_schema::SchemaSnapshotLimits;
    use brain_metadata::statement::list::statements_citing_memory;
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::{
        apply_space_derivation_in_txn, commit_space_derivation, extraction_queue_enqueue,
        read_space_search_documents, AdmissionInput, DerivationOrigin, DerivationSeal,
        DerivationSettlement, GenerationKeyState, GenerationRootKeys, MetadataDb, OwnerRefusal,
        RowScope, SpaceAssertionTable, SpaceDerivation, SpaceDerivationError,
        SpaceDerivationOutcome,
    };
    use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
    use brain_storage::wal::{WalReader, WalRecordKind};

    let ns = crate::support_derived::namespace_paths(path, SPACE.namespace, None);
    let (identity, live_records) = crate::support_derived::active_records(path, SPACE, None);
    let keys = keystore(path);
    let (_, mut custody, ring) = keys
        .open_generation_custody_existing(&ns)
        .unwrap()
        .into_parts();
    let roots = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let GenerationKeyState::Live(root) = roots.lookup_existing().unwrap() else {
        panic!("fixture custody is not live");
    };
    let keys = roots.entity_keys(root.binding()).unwrap();
    let shard = path.join("0");
    let shard_id = std::fs::read(shard.join("shard.uuid"))
        .unwrap()
        .try_into()
        .unwrap();
    let records: Vec<_> = WalReader::open(shard.join("wal"), shard_id)
        .unwrap()
        .map(Result::unwrap)
        .filter(|record| record.kind == WalRecordKind::SpaceDerivation)
        .filter_map(|record| {
            let payload = SpaceDerivationPayload::decode(&record.payload).unwrap();
            let entry = payload.entries().iter().find(|entry| {
                entry.origin() == SpaceDerivationOrigin::Extraction { memory_id: memory }
            })?;
            assert_eq!(payload.identity(), identity);
            let row = SpaceDerivation::open(
                identity,
                payload.local_namespace(),
                DerivationOrigin::Extraction { memory_id: memory },
                entry.subject().map(SubjectId::from_bytes),
                entry.stamp(),
                DerivationSeal {
                    bytes: entry.body().as_bytes(),
                    source_text: Some(text),
                },
                &keys,
            )
            .unwrap();
            Some((record.lsn, row))
        })
        .collect();
    let [(_, first), (replacement_lsn, replacement)] = &records[..] else {
        panic!(
            "expected one initial and one replacement extraction, got {}",
            records.len()
        );
    };
    let db = MetadataDb::open(prior_records).unwrap();
    let scope = RowScope::new(replacement.namespace(), identity.space());
    let source = db
        .read_txn()
        .unwrap()
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(memory.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let table = SpaceAssertionTable::for_generation(identity, replacement.namespace(), &keys);
    let read = || {
        let txn = db.read_txn().unwrap();
        (
            table
                .read(&txn, memory, source.subject(), text)
                .unwrap()
                .unwrap(),
            relations_with_evidence(&txn, scope, memory).unwrap(),
            statements_citing_memory(&txn, memory).unwrap(),
            read_space_search_documents(&txn, scope, memory).unwrap(),
            source_events(&txn, memory)
                .iter()
                .map(|row| row.event_id())
                .collect::<Vec<_>>(),
        )
    };
    let before = read();
    assert_eq!(before.0 .1.key().generation().get(), 1);
    // The declared ownership, and one movement relation per pair of the
    // movement's entity roles: mover to kestrels, mover to aviary and
    // kestrels to aviary. Veldrix, only named inside the movement's quote, is
    // a mention.
    assert_eq!(before.1.len(), 4);
    assert!(!before.2.is_empty(), "initial statement evidence");
    assert!(!before.3.is_empty(), "initial search documents");
    assert_eq!(before.4.len(), 1);

    let queue = db.write_txn().unwrap();
    extraction_queue_enqueue(&queue, memory, source.ingested_at).unwrap();
    queue.commit().unwrap();
    let speculative = db.statement_write_txn().unwrap();
    apply_space_derivation_in_txn(&speculative, replacement, &keys, *replacement_lsn).unwrap();
    assert_eq!(read(), before);
    drop(speculative);
    assert_eq!(read(), before);

    let vocabulary = ActiveVocabulary::read_exact(
        &db.read_txn().unwrap(),
        scope,
        identity,
        SchemaSnapshotLimits::EMBEDDED,
    )
    .unwrap();
    let attempt = DerivationAttemptContext::new(
        DerivationKey::new(memory, DerivationGeneration::new(2).unwrap()).unwrap(),
        source.encoded_at_lsn,
        source.open_source_context(Some(&keys), text).unwrap(),
        brain_core::nodes::IngestedAt::from_commit_clock(source.ingested_at),
        Arc::clone(vocabulary.schema()),
    )
    .unwrap();
    let derived = brain_core::nodes::derivation_text(text, attempt.source_context());
    let findings = DetectedSpans::new(vec![], vocabulary.detection_labels(), &derived, 8).unwrap();
    let span = quote(text, "bring");
    use brain_core::nodes::{
        AssertionKind, AssertionPredicate, Modality, Polarity, PredicateResolution, Recurrence,
    };
    let distinct = AssertionCandidate::new(AssertionCandidateParts {
        id: 1,
        text: "bring".into(),
        span: CitationRef::Text(span),
        kind: AssertionKind::State,
        predicate: Some(CandidatePredicate {
            sense: AssertionPredicate::new(
                "bring".into(),
                "carry toward a destination".into(),
                Some("bring".into()),
                Some(span),
                "en".into(),
                PredicateResolution::Open,
                &derived,
            )
            .unwrap(),
            citation: Some(CitationRef::Text(span)),
        }),
        roles: Vec::new(),
        circumstances: Vec::new(),
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        recurrence: Recurrence::Single,
        property: None,
        attribution: Vec::new(),
        links: Vec::new(),
        nested: false,
        schema_generation: vocabulary.schema().schema_generation_id(),
    })
    .unwrap();
    let composed = ComposedAssertions::new(
        vec![ComposedCandidate {
            ordinal: 1,
            outcome: CandidateOutcome::Decoded(distinct),
        }],
        ComposeLimits {
            max_candidates: 4,
            max_roles: 4,
        },
    )
    .unwrap();
    let input =
        AdmissionInput::new(identity, scope, &attempt, &derived, &findings, &composed).unwrap();
    let different_set = SpaceDerivation::prepare_assertions(
        &db.statement_write_txn().unwrap(),
        &keys,
        &vocabulary,
        input,
        &|_| None,
    )
    .unwrap();
    assert_eq!(different_set.rows().assertions().len(), 1);
    let different = {
        let settlement = DerivationSettlement::Assertions(different_set);
        SpaceDerivation::new(
            identity,
            replacement.namespace(),
            replacement.origin(),
            source.subject(),
            source.session(),
            brain_core::derivation_order::DerivationStamp::new(
                brain_core::derivation_order::OriginKey::new(
                    settlement.source_revision().unwrap_or(1),
                )
                .unwrap(),
                source.ingested_at,
            )
            .unwrap(),
            settlement,
        )
    }
    .unwrap();

    let committed = commit_space_derivation(
        db.statement_write_txn().unwrap(),
        replacement,
        &keys,
        *replacement_lsn,
    )
    .unwrap();
    let published = read();
    assert_eq!(published.0 .1.key().generation().get(), 2);
    assert!(published.0 .1.assertions().is_empty());
    assert!(published.1.is_empty());
    assert!(published.2.is_empty());
    assert!(published.3.is_empty());
    assert!(published.4.is_empty());
    for delivery in [replacement, &different] {
        let replayed = commit_space_derivation(
            db.statement_write_txn().unwrap(),
            delivery,
            &keys,
            *replacement_lsn,
        )
        .unwrap();
        assert_eq!(
            replayed.outcome(),
            &SpaceDerivationOutcome::ExactRepeat(*committed.outcome().receipt())
        );
        assert_eq!(
            replayed.extraction_receipt(),
            committed.extraction_receipt()
        );
        assert_eq!(read(), published);
    }
    assert!(matches!(
        commit_space_derivation(
            db.statement_write_txn().unwrap(),
            first,
            &keys,
            *replacement_lsn
        ),
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::StaleDerivationGeneration
        ))
    ));
    assert_eq!(read(), published);

    let revised_source = db.statement_write_txn().unwrap();
    revised_source
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(
            memory.to_be_bytes(),
            source
                .clone()
                .with_encoded_at_lsn(source.encoded_at_lsn + 1),
        )
        .unwrap();
    assert!(matches!(
        apply_space_derivation_in_txn(&revised_source, replacement, &keys, *replacement_lsn),
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::StaleSourceRevision
        ))
    ));
    drop(revised_source);
    assert_eq!(read(), published);

    let withdrawn = MetadataDb::open(live_records).unwrap();
    assert!(matches!(
        commit_space_derivation(
            withdrawn.statement_write_txn().unwrap(),
            replacement,
            &keys,
            *replacement_lsn
        ),
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::SourceNotActive
        ))
    ));
    let txn = withdrawn.read_txn().unwrap();
    for id in [memory, forgotten] {
        assert!(table
            .read(&txn, id, source.subject(), text)
            .unwrap()
            .is_none());
        assert!(relations_with_evidence(&txn, scope, id).unwrap().is_empty());
        assert!(statements_citing_memory(&txn, id).unwrap().is_empty());
        assert!(source_events(&txn, id).is_empty());
        assert!(read_space_search_documents(&txn, scope, id)
            .unwrap()
            .is_empty());
    }
}
