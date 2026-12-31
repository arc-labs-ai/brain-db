#![cfg(target_os = "linux")]

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, SchemaGenerationId,
};
use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::nodes::{
    AssertionKind, Citation, PredicateResolution, QuantityValue, StructuralSlot,
};
use brain_core::{EntityId, MemoryId, PredicateId};
use brain_extractors::{ClassifiedSpan, ClassifierModel, ExtractorError};
use brain_metadata::api_keys::bits;
use brain_metadata::relation::ops::{relation_list_from, RelationListFilter};
use brain_metadata::{AssertionProjection, RowScope};
use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};
use brain_protocol::ops::assertion_read::{
    AdmissionDiagnosticView, AdmitReceiptView, AssertionFallbackView, AssertionInspectRow,
    AssertionInspectView, AssertionValueView, QuantityOfView,
};
use brain_protocol::ops::space_state::{SchemaRederivationState, SchemaRederivationStatus};
use brain_protocol::schema::{parse_schema, SchemaItem};
use brain_protocol::{
    LlmCredentialPutRequest, RequestBody, ResponseBody, SchemaScope, SchemaUploadRequest,
    SpaceStatusRequest,
};
use brain_server::admin::{AdminServer, AdminState};
use brain_server::config;
use brain_server::machine::{reserve_boot_memory, SchemaExtractorLimits};
use brain_server::network::auth::AuthStore;
use brain_server::network::connection::{
    ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, Topology,
};
use brain_server::network::routing::RoutingTable;
use brain_server::shard::{
    credential_resolver::ShardCredentials, spawn_shard_with_schema_budget, BootNonce,
    ShardClassifier, ShardDeps, ShardSpawnConfig,
};
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{
    assertions, candidate, compose_prompt, compose_response, entity_finding, inspect, inspect_in,
    keystore, literal, quote, relations_from, settled, SPACE,
};
use support_derived::{
    active_records, open_store, Client, Space, Subscription, POLL_DEADLINE, POLL_INTERVAL,
};
use support_extraction_provider::Provider;
use support_harness::Server;

const SUBJECT: &str = "test-reader";
const SIBLING: Space = Space::new(SPACE.namespace, "sibling");
const BASE_SCHEMA: &str = include_str!("fixtures/assertion-invariants.brain");
const ALIAS: &str = "sent out";
const BASE_FORM: &str = "dispatch";
const DEFINITION: &str = "send a calibrated dose to a receiving station";
const ALIAS_PREDICATE: &str = "aliased_dispatch";
const DEFINITION_PREDICATE: &str = "defined_dispatch";
const RELATION: &str = "assertions:issued_to";
const ORIGINAL: &str = "Bench A sent out 2 mL of Resin R to Dock D, sealed.";
const ORIGINAL_ENTITIES: [&str; 3] = ["Bench A", "Resin R", "Dock D"];
const FRESH: &str = "Bench B passed along 2 mL of Resin S to Dock E and Dock F, sealed.";
const FRESH_ENTITIES: [&str; 3] = ["Bench B", "Resin S", "Dock E"];
/// A second receiving station the fresh memory names.
const SECOND_RECIPIENT: &str = "Dock F";

struct FixtureDetector(String);

impl ClassifierModel for FixtureDetector {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        let entities: &[&str] = match text {
            ORIGINAL => &ORIGINAL_ENTITIES,
            FRESH => &[
                FRESH_ENTITIES[0],
                FRESH_ENTITIES[1],
                FRESH_ENTITIES[2],
                SECOND_RECIPIENT,
            ],
            _ => return Ok(Vec::new()),
        };
        if !labels.contains(&self.0.as_str()) {
            return Ok(Vec::new());
        }
        Ok(entities
            .iter()
            .map(|entity| {
                let span = quote(text, entity);
                ClassifiedSpan {
                    label: self.0.clone(),
                    text: (*entity).into(),
                    char_start: span.start() as usize,
                    char_end: span.end() as usize,
                    confidence: 0.99,
                }
            })
            .collect())
    }

    fn version(&self) -> &str {
        "user-role-fixture"
    }
}

async fn boot(path: &Path) -> Server {
    support_harness::install_multi_namespace_bounds();
    let mut cfg = config::Config::for_tests();
    cfg.storage.data_dir = path.to_owned();
    cfg.workers.extractor.interval_ms = 20;
    cfg.rerank.enabled = false;
    let boot = reserve_boot_memory(None, brain_core::bounds::active()).unwrap();
    let groups = brain_metadata::system_schema::system_declarations()
        .unwrap()
        .schema()
        .as_schema()
        .items
        .iter()
        .filter(|item| matches!(item, SchemaItem::DetectionLabelGroup(_)))
        .count();
    let fixture = parse_schema(BASE_SCHEMA).unwrap();
    let fixture_groups: Vec<_> = fixture
        .items
        .iter()
        .filter_map(|item| match item {
            SchemaItem::DetectionLabelGroup(group) => Some(group),
            _ => None,
        })
        .collect();
    let label = fixture_groups
        .iter()
        .flat_map(|group| &group.labels)
        .find(|label| label.key == "item")
        .unwrap();
    let (_worker, mut budgets) = boot
        .schema_budget(SchemaExtractorLimits {
            label_groups: NonZeroUsize::new(groups + fixture_groups.len()).unwrap(),
            labels: NonZeroUsize::new(256).unwrap(),
            labels_per_group: NonZeroUsize::new(128).unwrap(),
            prompt_tokens: NonZeroUsize::new(32768).unwrap(),
        })
        .unwrap()
        .into_parts();
    let keys = Arc::new(keystore(path));
    let credentials = Arc::new(ShardCredentials::new(Arc::new(
        brain_crypto::load_or_create(path).unwrap(),
    )));
    let deps = ShardDeps::new(
        support_harness::stub_dispatcher(),
        Arc::new(brain_embed::CueCache::disabled()),
        None,
        Some(credentials),
        Some(keys.clone()),
        ShardClassifier::new(
            Default::default(),
            Arc::new(FixtureDetector(label.prompt.clone())),
        ),
    );
    let spawn = ShardSpawnConfig::from_config(&cfg, deps)
        .unwrap()
        .with_runtime_memory(&boot, 0)
        .with_generation_custody(Some(keys.clone()));
    let (shard, owner) = spawn_shard_with_schema_budget(0, spawn, budgets.remove(0)).unwrap();
    let shards = Arc::new(vec![shard.clone()]);
    let auth_store = Arc::new(AuthStore::open(path.join("api_keys.redb")).unwrap());
    let connections = Arc::new(ConnectionMetrics::default());
    let request_metrics = Arc::new(brain_server::metrics::request::RequestMetrics::new());
    let topology = Topology {
        boot_nonce: BootNonce::from_clock(),
        connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
        shards: shards.clone(),
        routing: Arc::new(arc_swap::ArcSwap::from_pointee(
            RoutingTable::new(1, Default::default()).unwrap(),
        )),
        server_caps: Arc::new(ServerCapabilities::streaming_only(
            "user-role-fixture",
            vec![AuthMethod::Token],
        )),
        request_metrics: request_metrics.clone(),
        auth_store: auth_store.clone(),
    };
    let loopback = "127.0.0.1:0".parse().unwrap();
    let (trigger, signal) = ShutdownSignal::channel();
    let listener = ConnectionListener::new(
        loopback,
        None,
        topology,
        connections.clone(),
        ConnectionLimits::default(),
        signal.clone(),
    )
    .with_loopback_confidential(true)
    .bind()
    .unwrap();
    let data_plane_addr = listener.local_addr();
    let listener_handle = tokio::spawn(async move { listener.serve().await });
    let admin = AdminServer::new(
        loopback,
        Arc::new(AdminState::new(
            shards,
            connections,
            Arc::new(cfg),
            request_metrics,
            auth_store.clone(),
            Some(keys),
        )),
        signal,
    )
    .bind()
    .await
    .unwrap();
    let admin_addr = admin.local_addr();
    let admin_handle = tokio::spawn(async move { admin.serve().await });
    Server {
        data_plane_addr,
        admin_addr,
        trigger,
        listener_handle,
        admin_handle,
        handles: vec![shard],
        joiners: vec![Some(owner)],
        auth_store,
        token: Vec::new(),
        default_space: SPACE.id(),
        _data_dir: None,
    }
}

async fn register_provider(server: &Server, provider: &Provider) {
    let token = server.mint(SPACE.namespace, SPACE.id(), bits::LLM_CREDENTIAL);
    let mut client = Client::connect_with_token(server, &token).await;
    let (_, response) = client
        .call(RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
            kind: "openai".into(),
            provider: "user-role-fixture".into(),
            base_url: provider.base_url.clone(),
            model: "fixture-chat".into(),
            api_key: Some("sk-user-role-fixture".into()),
            act_as: None,
        }))
        .await;
    assert!(
        matches!(response, ResponseBody::LlmCredentialPut(_)),
        "{response:?}"
    );
}

fn predicate(key: &str, matching_field: &str) -> String {
    format!(
        r#"
define predicate {key} {{
    kind: Relation
    subject: Entity<Item>
    object: Entity<Item>
    roles: [
        dispenser: required Entity<Item> slot subject,
        material: required Entity<Item> slot object,
        receiver: required Entity<Item> slot recipient,
        dose: required quantity slot quantity of material,
        seal: optional text
    ]
    relation: {{ relation_type: issued_to from_role: dispenser to_role: receiver }}
    fact_types: [Relationship]
    {matching_field}
}}
"#
    )
}

fn specialised_schema() -> String {
    let alias = predicate(ALIAS_PREDICATE, &format!(r#"aliases: ["{ALIAS}"]"#));
    let definition = predicate(
        DEFINITION_PREDICATE,
        &format!(r#"description: "{DEFINITION}""#),
    );
    format!(
        r#"{BASE_SCHEMA}
define relation_type issued_to {{
    from: Item
    to: Item
    cardinality: many-to-many
}}
{alias}
{definition}
"#
    )
}

async fn upload(client: &mut Client, space: Space, document: &str) {
    let mut actor = space.act_as(SUBJECT).unwrap();
    actor.grant = bits::SCHEMA_UPLOAD;
    let (_, response) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: document.into(),
            dry_run: false,
            act_as: Some(actor),
            scope: SchemaScope::Space,
        }))
        .await;
    let ResponseBody::SchemaUpload(receipt) = response else {
        panic!("SCHEMA_UPLOAD for {space:?}: {response:?}");
    };
    assert!(receipt.validation_errors.is_empty(), "{receipt:?}");
}

async fn status(client: &mut Client, space: Space) -> SchemaRederivationStatus {
    let (_, response) = client
        .call(RequestBody::SpaceStatus(SpaceStatusRequest {
            act_as: space.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::SpaceStatus(status) = response else {
        panic!("SPACE_STATUS for {space:?}: {response:?}");
    };
    status.schema_rederivation
}

fn open_proposal(prompt: &Value, surface: &str, entities: [&str; 3]) -> Value {
    let text = prompt["utterance"].as_str().unwrap();
    let mut row = candidate(text, surface, AssertionKind::State);
    row["predicate"]["base_form"] = json!(if surface == ALIAS { ALIAS } else { BASE_FORM });
    row["predicate"]["definition"] = json!(DEFINITION);
    row["roles"] = json!([
        {"slot": "subject", "value": entity_finding(prompt, entities[0])},
        {"slot": "object", "value": entity_finding(prompt, entities[1])},
        {"slot": "recipient", "value": entity_finding(prompt, entities[2])},
        {"slot": "qualifiers", "label": "seal", "value": literal(text, "sealed")}
    ]);
    row["circumstances"] = json!([{
        "slot": "quantity",
        "value": {"quantity": {
            "value": "2",
            "unit": {"text": "mL", "code": "mL"},
            "property": "dose",
            "of": {"role": "material"},
            "bound": "exact",
            "subset_of": null,
            "inferred": false,
            "derived": false,
            "spans": {
                "value": quote(text, "2"),
                "unit": quote(text, "mL"),
                "of": quote(text, entities[1])
            },
            "citation": quote(text, "2 mL")
        }}
    }]);
    row
}

fn assert_pinned(view: &AssertionInspectView, generation: SchemaGenerationId) {
    assert!(view.assertions.next().is_none());
    assert_eq!(
        view.receipt.as_ref().unwrap().schema_generation_id,
        generation
    );
    assert!(view
        .assertions()
        .iter()
        .all(|row| row.schema_generation_id == generation));
}

fn entity_at(row: &AssertionInspectRow, slot: StructuralSlot) -> EntityId {
    let filler = row
        .roles()
        .iter()
        .find(|filler| filler.slot == slot)
        .unwrap();
    let AssertionValueView::Entity { id, .. } = filler.value else {
        panic!("expected entity at {slot:?}: {filler:?}");
    };
    id
}

/// The labelled `related_to` relations `row` projected from its entity
/// subject are exactly `expected`, each naming its role and the predicate
/// sense.
async fn assert_generic_edges(
    data_dir: &Path,
    live: Option<(&Server, &Path)>,
    space: Space,
    row: &AssertionInspectRow,
    expected: &[(GenericRelationSlot, EntityId)],
) {
    let copy_dir = live.map(|(_, scratch)| scratch);
    let (identity, records) = active_records(data_dir, space, copy_dir);
    if let Some((server, _)) = live {
        server.checkpoint().await;
    }
    let db = open_store(&records, copy_dir);
    let txn = db.read_txn().unwrap();
    let memory = row.assertion_id.key().memory_id();
    let scope = RowScope::new(memory.namespace(), identity.space());
    let from = entity_at(row, StructuralSlot::Subject);
    let filter = RelationListFilter {
        relation_type: None,
        current_only: true,
        limit: 0,
    };
    let mut endpoints = Vec::new();
    for edge in relation_list_from(&txn, scope, from, &filter).unwrap() {
        let projected_here = AssertionProjection::Relation(edge.id)
            .sources(&txn, &edge.evidence, 32)
            .unwrap()
            .contains(&(memory, row.assertion_id));
        if !projected_here {
            continue;
        }
        let label = edge.open_label.as_ref().expect("a labelled edge");
        assert_eq!(edge.from_entity, from);
        assert_eq!(label.definition, DEFINITION);
        endpoints.push((label.role.as_ref().unwrap().slot(), edge.to_entity));
    }
    assert_eq!(endpoints.len(), expected.len(), "{endpoints:?}");
    assert!(
        expected.iter().all(|endpoint| endpoints.contains(endpoint)),
        "{endpoints:?}"
    );
}

fn generic_endpoints(row: &AssertionInspectRow) -> [(GenericRelationSlot, EntityId); 2] {
    [
        (
            GenericRelationSlot::Object,
            entity_at(row, StructuralSlot::Object),
        ),
        (
            GenericRelationSlot::Recipient,
            entity_at(row, StructuralSlot::Recipient),
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn user_roles_specialise_structural_slots() {
    let (started_tx, started) = flume::bounded(1);
    let (release, released) = flume::bounded(1);
    let provider = Provider::scripted(move |request| {
        let prompt = compose_prompt(request)?;
        let candidates = if prompt["utterance"] == ORIGINAL {
            let predicates = prompt["predicates"].as_array().unwrap();
            let id = |local_key| {
                let key = format!("{}:{local_key}", SPACE.namespace);
                predicates
                    .iter()
                    .find(|row| row["key"] == key)
                    .map(|row| serde_json::from_value::<PredicateId>(row["id"].clone()).unwrap())
            };
            if let Some(alias_id) = id(ALIAS_PREDICATE) {
                let definition_id = id(DEFINITION_PREDICATE).unwrap();
                started_tx.try_send((alias_id, definition_id)).unwrap();
                tokio::task::block_in_place(|| released.recv_timeout(POLL_DEADLINE)).unwrap();
            }
            vec![open_proposal(&prompt, ALIAS, ORIGINAL_ENTITIES)]
        } else {
            assert_eq!(prompt["utterance"], FRESH);
            let matching = open_proposal(&prompt, "passed along", FRESH_ENTITIES);
            let mut duplicate = matching.clone();
            // A second recipient the declared relation has no slot for.
            duplicate["roles"].as_array_mut().unwrap().push(json!({
                "slot": "recipient", "value": entity_finding(&prompt, SECOND_RECIPIENT)
            }));
            let mut wrong_value = matching.clone();
            // A recipient the memory spells as plain words, not an entity.
            wrong_value["roles"][2]["value"] = literal(FRESH, "along");
            let mut wrong_quantity_target = matching.clone();
            wrong_quantity_target["circumstances"][0]["value"]["quantity"]["of"] =
                json!({"role": "receiver"});
            vec![matching, duplicate, wrong_value, wrong_quantity_target]
        };
        Some(compose_response(&prompt, candidates))
    })
    .await;

    let dir = tempfile::tempdir().unwrap();
    let copies = tempfile::tempdir().unwrap();
    let server = boot(dir.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    client.create_space(SIBLING, SUBJECT).await;
    register_provider(&server, &provider).await;
    let token = server.mint_with_may_act(
        "user-role-schema",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::SCHEMA_UPLOAD,
        vec![SPACE.namespace.into()],
    );
    let mut admin = Client::connect_with_token(&server, &token).await;
    upload(&mut admin, SPACE, BASE_SCHEMA).await;
    upload(&mut admin, SIBLING, BASE_SCHEMA).await;
    let mut events = Subscription::open(&server, SPACE).await;

    let memory = MemoryId::from_raw(client.encode(SPACE, SUBJECT, ORIGINAL).await.memory_id);
    let old_response = settled(&mut client, &mut events, memory).await;
    let old = assertions(&old_response);
    let [open] = old.assertions() else {
        panic!("expected one open assertion: {old:?}");
    };
    assert_eq!(open.fallback, AssertionFallbackView::Open);
    assert!(open.roles().iter().all(|role| role.schema_role.is_none()));
    let initial = status(&mut client, SPACE).await.schema_generation_id();
    assert_pinned(old, initial);
    assert_generic_edges(
        dir.path(),
        Some((&server, copies.path())),
        SPACE,
        open,
        &generic_endpoints(open),
    )
    .await;

    let mut sibling_events = Subscription::open(&server, SIBLING).await;
    let sibling_memory = client.encode(SIBLING, SUBJECT, ORIGINAL).await.memory_id;
    sibling_events.wait_for_extraction(&[sibling_memory]).await;
    let sibling_memory = MemoryId::from_raw(sibling_memory);
    let ResponseBody::MemoryInspect(sibling_before) =
        inspect_in(&mut client, SIBLING, sibling_memory).await
    else {
        panic!("sibling's assertion set must be readable");
    };
    let sibling_status = status(&mut client, SIBLING).await;
    assert_ne!(sibling_status.schema_generation_id(), initial);
    assert_pinned(
        assertions(&sibling_before),
        sibling_status.schema_generation_id(),
    );

    upload(&mut admin, SPACE, &specialised_schema()).await;
    let (alias_id, definition_id) = tokio::time::timeout(POLL_DEADLINE, started.recv_async())
        .await
        .expect("composer starts re-derivation")
        .unwrap();
    assert_ne!(alias_id, definition_id);
    let running = status(&mut client, SPACE).await;
    assert_eq!(running.state(), SchemaRederivationState::Running);
    let generation = running.schema_generation_id();
    assert_ne!(generation, initial);
    assert_eq!(assertions(&inspect(&mut client, memory).await), old);
    assert!(relations_from(
        &mut client,
        entity_at(open, StructuralSlot::Subject).to_bytes(),
        RELATION
    )
    .await
    .is_empty());
    release.send(()).unwrap();

    let complete = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let state = status(&mut client, SPACE).await;
            assert_eq!(state.schema_generation_id(), generation);
            assert_ne!(state.state(), SchemaRederivationState::Failed, "{state:?}");
            if state.state() == SchemaRederivationState::Complete {
                break state;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("schema rebuild completes");
    assert_eq!(
        (
            complete.examined(),
            complete.replaced(),
            complete.pending(),
            complete.failed()
        ),
        (1, 1, 0, 0)
    );

    let after = inspect(&mut client, memory).await;
    let replaced = assertions(&after);
    assert_pinned(replaced, generation);
    let [declared] = replaced.assertions() else {
        panic!("expected one specialised assertion: {replaced:?}");
    };
    assert_eq!(declared.fallback, AssertionFallbackView::Declared);
    assert_eq!(
        declared.predicate.as_ref().unwrap().resolution,
        PredicateResolution::Declared(alias_id)
    );
    assert_eq!((&declared.text, declared.span), (&open.text, open.span));
    assert_eq!(declared.assertion_id.key().memory_id(), memory);
    assert!(declared.assertion_id.generation() > open.assertion_id.generation());
    assert_eq!(declared.roles().len(), 4);
    for (role, (slot, name, surface)) in declared.roles().iter().zip([
        (StructuralSlot::Subject, "dispenser", ORIGINAL_ENTITIES[0]),
        (StructuralSlot::Object, "material", ORIGINAL_ENTITIES[1]),
        (StructuralSlot::Recipient, "receiver", ORIGINAL_ENTITIES[2]),
        (StructuralSlot::Qualifiers, "seal", "sealed"),
    ]) {
        let previous = open.roles().iter().find(|role| role.slot == slot).unwrap();
        assert_eq!((role.slot, role.schema_role.as_deref()), (slot, Some(name)));
        assert_eq!(role.citation, Citation::Span(quote(ORIGINAL, surface)));
        assert_eq!(role.value, previous.value);
    }
    let qualifier = &declared.roles()[3];
    assert_eq!(qualifier.label.as_deref(), Some("seal"));
    assert_eq!(
        qualifier.value,
        AssertionValueView::Literal("sealed".into())
    );
    let dose = &declared.circumstances()[0];
    assert_eq!(
        (dose.slot, dose.schema_role.as_deref()),
        (StructuralSlot::Quantity, Some("dose"))
    );
    assert_eq!(dose.citation, Citation::Span(quote(ORIGINAL, "2 mL")));
    assert_eq!(dose.value, open.circumstances()[0].value);
    let AssertionValueView::Quantity(quantity) = &dose.value else {
        panic!("expected a quantity: {dose:?}");
    };
    assert_eq!(quantity.value, QuantityValue::Value("2".into()));
    assert_eq!(quantity.of, Some(QuantityOfView::Role("material".into())));
    assert_eq!(
        quantity.spans.of,
        Some(quote(ORIGINAL, ORIGINAL_ENTITIES[1]))
    );

    let from = entity_at(declared, StructuralSlot::Subject).to_bytes();
    let to = entity_at(declared, StructuralSlot::Recipient).to_bytes();
    let edges = relations_from(&mut client, from, RELATION).await;
    let [edge] = edges.as_slice() else {
        panic!("expected one typed edge: {edges:?}");
    };
    assert_eq!(edge.identity.relation_type, RELATION);
    assert_eq!((edge.from_entity, edge.to_entity), (from, to));

    let fresh = client.encode(SPACE, SUBJECT, FRESH).await.memory_id;
    let fresh = settled(&mut client, &mut events, MemoryId::from_raw(fresh)).await;
    let view = assertions(&fresh);
    assert_pinned(view, generation);
    let [defined, duplicate, wrong_value, wrong_quantity_target] = view.assertions() else {
        panic!("expected one specialised and three retained assertions: {view:?}");
    };
    assert_eq!(defined.fallback, AssertionFallbackView::Declared);
    assert_eq!(
        defined.predicate.as_ref().unwrap().resolution,
        PredicateResolution::Declared(definition_id)
    );
    for row in [duplicate, wrong_value, wrong_quantity_target] {
        assert_eq!(row.fallback, AssertionFallbackView::Open);
        assert_eq!(
            row.predicate.as_ref().unwrap().resolution,
            PredicateResolution::Open
        );
        assert!(row
            .roles()
            .iter()
            .chain(row.circumstances())
            .all(|filler| filler.schema_role.is_none()));
    }
    assert_eq!(
        duplicate
            .roles()
            .iter()
            .filter(|filler| filler.slot == StructuralSlot::Recipient)
            .count(),
        2
    );
    assert_eq!(
        wrong_value.roles()[2].value,
        AssertionValueView::Literal("along".into())
    );
    let AssertionValueView::Quantity(quantity) = &wrong_quantity_target.circumstances()[0].value
    else {
        panic!("expected retained quantity: {wrong_quantity_target:?}");
    };
    assert_eq!(quantity.of, Some(QuantityOfView::Role("receiver".into())));
    let AdmitReceiptView::Completed { diagnostics, .. } = &view.receipt.as_ref().unwrap().admit
    else {
        panic!("expected admission dispositions: {view:?}");
    };
    use AdmissionDiagnosticKind::{DeclaredRoleMismatch, DeclaredValueMismatch};
    assert_eq!(
        diagnostics.rows(),
        [
            DeclaredRoleMismatch,
            DeclaredValueMismatch,
            DeclaredValueMismatch
        ]
        .into_iter()
        .enumerate()
        .map(
            |(index, kind)| AdmissionDiagnosticView(AdmissionDiagnostic {
                ordinal: index as u32 + 2,
                kind,
                path: None,
            })
        )
        .collect::<Vec<_>>()
    );

    assert_eq!(status(&mut client, SIBLING).await, sibling_status);
    let ResponseBody::MemoryInspect(sibling_after) =
        inspect_in(&mut client, SIBLING, sibling_memory).await
    else {
        panic!("sibling's assertion set must remain readable");
    };
    assert_eq!(assertions(&sibling_after), assertions(&sibling_before));
    let [sibling] = assertions(&sibling_after).assertions() else {
        panic!("expected one sibling assertion: {sibling_after:?}");
    };
    assert_eq!(sibling.fallback, AssertionFallbackView::Open);
    server.stop().await;
    assert_generic_edges(dir.path(), None, SPACE, open, &[]).await;
    assert_generic_edges(
        dir.path(),
        None,
        SIBLING,
        sibling,
        &generic_endpoints(sibling),
    )
    .await;
}
