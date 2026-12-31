//! Schema mutation over committed data, judged by reading every affected row
//! back.
//!
//! Each test commits an exact space's schema, files memories, claims,
//! entities and relations under it, applies one mutation through
//! `brain_metadata::space_schema::commit_space_schema` — the commit the
//! exact-space schema lane runs — and then re-reads the statement rows and
//! the predicate registry rows they name, the relation rows and their type
//! registry rows, the entity rows, the memory rows, the stored overlay, the
//! effective-generation pointer, the rebuild target and the request receipt.
//!
//! Guarantees this file proves:
//! - an additive upload leaves every existing binding and every row as it
//!   was, and a merge that redefines a declared name is refused;
//! - a drop or replace that retires vocabulary an authored row still names
//!   is refused whole and writes nothing, whatever else it would change;
//! - vocabulary that only assertion-owned rows name is retired with its
//!   registry row kept, so those rows keep their name and their identifier,
//!   are classified outside the active schema, and are never re-read as a
//!   later declaration of the same name;
//! - a changed constraint mints a fresh identifier and never re-labels rows
//!   written under the old one;
//! - removing an entity type leaves the entities of that type, and the type
//!   they name, unchanged;
//! - the schema version, the generation pointer, the rebuild target and the
//!   receipt agree after every applied mutation, are untouched by every
//!   refusal, and read back identically after the records store reopens;
//! - a drop target is a namespace-qualified name: a bare name is not one,
//!   and a name qualified with another namespace declares nothing here.

#![cfg(target_os = "linux")]

use std::cell::Cell;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::Arc;

use redb::{Database, ReadableDatabase, ReadableTable};

use brain_core::{
    Entity, EntityId, EntityType, EntityTypeId, ExtractorId, MemoryId, MemoryKind, PredicateId,
    Relation, RelationId, RelationTypeId, RequestId, SessionId, SpaceId, StatementId,
    StatementKind, StatementObject, StatementValue,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::entity::types::entity_type_lookup_rtxn;
use brain_metadata::relation::types::{relation_type_get, relation_type_lookup_by_qname};
use brain_metadata::schema::predicate::{predicate_get, predicate_lookup_by_qname};
use brain_metadata::space_schema::{
    commit_space_schema, read_active_schema_snapshot, read_space_schema, read_space_schema_receipt,
    record_schema_projection, ActiveSchemaError, QualifiedName, SchemaProjection,
    SchemaRebuildState, SchemaSnapshotLimits, SpaceSchemaDecls, SpaceSchemaError,
    SpaceSchemaInvalid, SpaceSchemaMode, SpaceSchemaModeKind, SpaceSchemaOrigin,
    SpaceSchemaOutcome, SpaceSchemaRefusal, SpaceSchemaRequest,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use brain_metadata::tables::scope::DeclScope;
use brain_metadata::tables::statement::{OpenStatementRows, StatementMetadata};
use brain_metadata::{
    commit_space_claim, MetadataDb, RowScope, SpaceClaim, SpaceClaimError, SpacePlacements,
    StatementWriteTransaction, TypeScope,
};
use brain_ops::{NativeSpaceRead, OpError};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::schema::{parse_schema, validate};
use brain_protocol::{
    EntityGetRequest, EntityView, RelationListFromRequest, RelationListFromResponseFrame,
    RelationView, SchemaGetRequest, SchemaGetResponse, StatementListRequest,
    StatementListResponseFrame, StatementView,
};
use brain_storage::{SpaceGenerationPaths, SpaceIdentity};

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::{PublishedSpace, NAMESPACE_NAME, SUBJECT};

const SPACE: &str = "schema-mutation";
/// Memories filed before any schema exists; claims cite the first.
const MEMORIES: usize = 3;
const T0: u64 = 1_700_000_000_000_000_000;

/// The vocabulary most tests start from. `spare` and `spare_link` are never
/// named by a row unless a test says so.
const BASE: &str = "namespace fixture
define entity_type Ticket {}
define predicate role { kind: Any object: Any }
define predicate skill { kind: Any object: Any }
define predicate spare { kind: Any object: Any }
define relation_type blocks {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
define relation_type spare_link {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
";

/// [`BASE`] plus one predicate.
const WITH_TITLE: &str = "namespace fixture
define predicate title { kind: Any object: Any }
";

/// `role` exactly as [`BASE`] declares it.
const ROLE_AGAIN: &str = "namespace fixture
define predicate role { kind: Any object: Any }
";

/// `role` under a different kind constraint.
const ROLE_AS_FACT: &str = "namespace fixture
define predicate role { kind: Fact object: Any }
";

/// Nothing [`BASE`] declares.
const DISJOINT: &str = "namespace fixture
define entity_type Project {}
define predicate owner { kind: Any object: Any }
define relation_type depends_on {
    from: Project
    to: Project
    cardinality: many-to-many
}
";

/// [`BASE`] without `spare` and `spare_link`.
const KEEP_USED: &str = "namespace fixture
define entity_type Ticket {}
define predicate role { kind: Any object: Any }
define predicate skill { kind: Any object: Any }
define relation_type blocks {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
";

/// [`BASE`] without `skill`.
const WITHOUT_SKILL: &str = "namespace fixture
define entity_type Ticket {}
define predicate role { kind: Any object: Any }
define predicate spare { kind: Any object: Any }
define relation_type blocks {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
define relation_type spare_link {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
";

/// [`BASE`] with `role` constrained to text objects.
const ROLE_CONSTRAINED: &str = "namespace fixture
define entity_type Ticket {}
define predicate role { kind: Any object: Value<text> }
define predicate skill { kind: Any object: Any }
define predicate spare { kind: Any object: Any }
define relation_type blocks {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
define relation_type spare_link {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
";

/// [`BASE`] with `spare` constrained to text objects.
const SPARE_CONSTRAINED: &str = "namespace fixture
define entity_type Ticket {}
define predicate role { kind: Any object: Any }
define predicate skill { kind: Any object: Any }
define predicate spare { kind: Any object: Value<text> }
define relation_type blocks {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
define relation_type spare_link {
    from: Ticket
    to: Ticket
    cardinality: many-to-many
}
";

/// An entity type and one predicate, and no relation type naming the type.
const TICKET_AND_ROLE: &str = "namespace fixture
define entity_type Ticket {}
define predicate role { kind: Any object: Any }
";

/// Every predicate name a test may bind, local to [`NAMESPACE_NAME`].
const PREDICATES: [&str; 6] = ["role", "skill", "spare", "title", "owner", "likes"];
/// Every relation type name a test may bind.
const RELATION_TYPES: [&str; 3] = ["blocks", "spare_link", "depends_on"];

struct NopDispatcher;

impl Dispatcher for NopDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

fn decls(document: &str) -> SpaceSchemaDecls {
    let schema = parse_schema(document).expect("fixture document parses");
    SpaceSchemaDecls::from_schema(validate(&schema).expect("fixture document validates"))
        .expect("fixture document is a space overlay")
}

fn merge(document: &str) -> SpaceSchemaMode {
    SpaceSchemaMode::Merge(decls(document))
}

fn replace(document: &str) -> SpaceSchemaMode {
    SpaceSchemaMode::Replace(decls(document))
}

fn drop_names(names: &[&str]) -> SpaceSchemaMode {
    SpaceSchemaMode::Drop {
        qualified_names: names
            .iter()
            .map(|name| QualifiedName::new(name).expect("qualified fixture name"))
            .collect(),
    }
}

fn request_id(sequence: u64) -> RequestId {
    RequestId::from(u128::from(sequence).to_be_bytes())
}

fn digest(sequence: u64) -> [u8; 32] {
    let mut digest = [0x5C; 32];
    digest[24..].copy_from_slice(&sequence.to_be_bytes());
    digest
}

/// The schema state a mutation either moves or must leave alone.
#[derive(Debug, PartialEq)]
struct Pointer {
    version: u32,
    names: Vec<String>,
    generation: (u64, [u8; 32]),
    rebuild_target: Option<[u8; 32]>,
    predicates: Vec<(&'static str, Option<u32>)>,
    relation_types: Vec<(&'static str, Option<u32>)>,
}

/// Every row a schema mutation could disturb, as reads return them.
#[derive(Debug, PartialEq)]
struct Rows {
    statements: Vec<StatementView>,
    statement_rows: Vec<StatementMetadata>,
    relations: Vec<RelationView>,
    entities: Vec<EntityView>,
    memories: Vec<([u8; 16], MemoryMetadata)>,
}

struct Fixture {
    published: PublishedSpace,
    space: SpaceId,
    identity: SpaceIdentity,
    path: PathBuf,
    records: Option<Database>,
    evidence: Vec<MemoryId>,
    sequence: Cell<u64>,
}

impl Fixture {
    /// A published space holding [`MEMORIES`] memories and, when given,
    /// `document` as its first schema version.
    fn new(document: Option<&str>) -> Self {
        let published = PublishedSpace::for_reasoning(Arc::new(NopDispatcher), &[SPACE]);
        let space = published.space(SPACE);
        let evidence = (0..MEMORIES)
            .map(|index| {
                published.seed_memory(
                    space,
                    &format!("schema mutation evidence {index}"),
                    MemoryKind::Episodic,
                    SessionId::NONE,
                    &[0.0; VECTOR_DIM],
                )
            })
            .collect();
        let stores = &published.context().executor.stores;
        let catalog = stores.catalog();
        let locator = catalog.lookup(published.namespace()).unwrap();
        let tenant = stores.get(published.namespace()).unwrap();
        let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
            .unwrap()
            .lookup(space)
            .unwrap()
            .unwrap();
        let identity = placement.intent().identity();
        let paths = SpaceGenerationPaths::new(catalog.shard_root(), &locator, identity).unwrap();
        let path = paths.records().to_path_buf();
        let records = Database::open(&path).unwrap();
        brain_metadata::test_support::declare_fixture_entity_types(
            &records,
            published.namespace().raw(),
        );
        let fixture = Self {
            published,
            space,
            identity,
            path,
            records: Some(records),
            evidence,
            sequence: Cell::new(10),
        };
        if let Some(document) = document {
            fixture
                .apply(merge(document))
                .expect("the first schema version commits");
        }
        fixture
    }

    fn db(&self) -> &Database {
        self.records.as_ref().expect("records store is open")
    }

    /// Close the records store and open it again from its file.
    fn reopen(&mut self) {
        self.records = None;
        self.records = Some(Database::open(&self.path).unwrap());
    }

    fn scope(&self) -> RowScope {
        RowScope::new(self.published.namespace(), self.space)
    }

    fn decl_scope(&self) -> DeclScope<'static> {
        DeclScope::space(NAMESPACE_NAME, self.scope().space_id_bytes)
    }

    /// One strictly increasing sequence serves every request id.
    fn next(&self) -> u64 {
        let value = self.sequence.get();
        self.sequence.set(value + 1);
        value
    }

    // -- schema writes -----------------------------------------------------

    fn request(&self, mode: SpaceSchemaMode) -> SpaceSchemaRequest {
        self.request_at(mode, self.version() + 1)
    }

    fn request_at(&self, mode: SpaceSchemaMode, version: u32) -> SpaceSchemaRequest {
        let sequence = self.next();
        let origin = SpaceSchemaOrigin {
            identity: self.identity,
            namespace: self.published.namespace(),
            request_id: request_id(sequence),
            request_digest: digest(sequence),
            at_unix_nanos: T0,
        };
        SpaceSchemaRequest::new(origin, mode, version).expect("well-formed schema request")
    }

    fn commit(&self, request: &SpaceSchemaRequest) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
        let txn = StatementWriteTransaction::begin(self.db(), None).unwrap();
        let position = txn.next_fixture_position(self.scope()).unwrap();
        commit_space_schema(txn, request, position)
    }

    fn apply(&self, mode: SpaceSchemaMode) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
        self.commit(&self.request(mode))
    }

    // -- row writes --------------------------------------------------------

    /// The generation's keys, under which every fixture row is sealed and
    /// every read opens it.
    fn keys(&self) -> &brain_metadata::GenerationReadKeys {
        self.published.read_keys(self.space).as_ref()
    }

    /// Publish `write`'s graph edits as one WAL member at the next WAL
    /// position, as the shard's writer publishes a graph member; reads see
    /// only published versions.
    fn publish_graph<T>(&self, write: impl FnOnce(&StatementWriteTransaction) -> T) -> T {
        let txn = StatementWriteTransaction::begin(self.db(), None).unwrap();
        txn.begin_fixture_graph(self.scope());
        let written = write(&txn);
        txn.commit_fixture_graph(self.scope(), T0, self.keys());
        written
    }

    fn seed_entity(&self, name: &str, entity_type: EntityTypeId) -> EntityId {
        let id = EntityId::new();
        let entity = Entity::new_active(id, entity_type, name.into(), normalize_name(name), 1);
        self.publish_graph(|txn| {
            entity_put_named(
                txn,
                self.keys(),
                self.scope(),
                &entity,
                Some(brain_core::SubjectId::from_bytes(SUBJECT)),
                SessionId::NONE,
                self.evidence[0],
                1,
            )
            .unwrap();
        });
        id
    }

    fn seed_person(&self, name: &str) -> EntityId {
        self.seed_entity(name, EntityType::PERSON_ID)
    }

    fn seed_ticket(&self, name: &str) -> EntityId {
        self.seed_entity(name, self.ticket_type().expect("the space declares Ticket"))
    }

    /// Admit one claim through the exact-space claim commit.
    fn claim(
        &self,
        subject: EntityId,
        predicate: &str,
        kind: StatementKind,
        value: &str,
    ) -> Result<StatementId, SpaceClaimError> {
        let sequence = self.next();
        let claim = SpaceClaim::new(
            self.identity,
            self.published.namespace(),
            request_id(sequence),
            digest(sequence),
            StatementId::new(),
            subject,
            NAMESPACE_NAME.into(),
            predicate.into(),
            kind,
            StatementObject::Value(StatementValue::Text(value.into())),
            0.9,
            vec![self.evidence[0]],
            0,
            None,
            ExtractorId::from(0),
            SessionId::NONE,
            brain_ops::clock::now_unix_nanos(),
            1,
            self.published
                .caller(self.space, bits::FULL)
                .claim_writer()
                .unwrap(),
        )?;
        let txn = StatementWriteTransaction::begin(self.db(), None).unwrap();
        let position = txn.next_fixture_position(self.scope()).unwrap();
        let outcome = commit_space_claim(txn, &claim, position, self.keys())?;
        Ok(outcome.receipt().stored_statement_id())
    }

    fn fact(&self, subject: EntityId, predicate: &str, value: &str) -> StatementId {
        self.claim(subject, predicate, StatementKind::Fact, value)
            .expect("a declared predicate admits the claim")
    }

    fn relate(&self, relation_type: &str, from: EntityId, to: EntityId) -> RelationId {
        let ty = self
            .relation_type_binding(relation_type)
            .expect("the space declares the relation type");
        self.publish_graph(|txn| {
            brain_metadata::relation::ops::relation_create(
                txn,
                self.scope(),
                &RelationAttribution::Unattributed,
                SessionId::NONE,
                &Relation::new_root(
                    RelationId::new(),
                    RelationTypeId::from(ty),
                    from,
                    to,
                    0.9,
                    vec![],
                    ExtractorId::from(0),
                    1,
                    false,
                ),
                1,
            )
            .unwrap()
        })
    }

    /// Mark rows as owned by an assertion set, the only rows a retirement
    /// may leave behind.
    fn own(&self, projections: &[SchemaProjection]) {
        let txn = self.db().begin_write().unwrap();
        for &projection in projections {
            record_schema_projection(&txn, projection).unwrap();
        }
        txn.commit().unwrap();
    }

    // -- reads -------------------------------------------------------------

    fn version(&self) -> u32 {
        read_space_schema(&self.db().begin_read().unwrap(), self.scope())
            .unwrap()
            .map_or(0, |schema| schema.version())
    }

    fn names(&self) -> Vec<String> {
        let Some(schema) =
            read_space_schema(&self.db().begin_read().unwrap(), self.scope()).unwrap()
        else {
            return Vec::new();
        };
        let decls = schema.decls();
        let mut names: Vec<String> = decls
            .entity_types()
            .map(ToString::to_string)
            .chain(decls.label_groups().map(|(name, _)| name.to_string()))
            .chain(decls.predicates().map(|decl| decl.name().to_string()))
            .chain(decls.relation_types().map(|decl| decl.name().to_string()))
            .collect();
        names.sort();
        names
    }

    fn generation(&self) -> (u64, [u8; 32]) {
        self.db()
            .begin_read()
            .unwrap()
            .open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
            .unwrap()
            .get(())
            .unwrap()
            .expect("a published space has a generation row")
            .value()
    }

    /// The generation the stored overlay composes to, checked against the
    /// pointer by the read itself.
    fn composed_generation(&self) -> (u64, [u8; 32]) {
        let snapshot = read_active_schema_snapshot(
            &self.db().begin_read().unwrap(),
            self.identity,
            self.scope(),
            SchemaSnapshotLimits::EMBEDDED,
        )
        .expect("the stored overlay composes to the published generation");
        (
            snapshot.effective_epoch(),
            *snapshot.generation_id().as_bytes(),
        )
    }

    fn rebuild_target(&self) -> Option<[u8; 32]> {
        SchemaRebuildState::load_for_owner(
            &self.db().begin_read().unwrap(),
            self.identity,
            self.scope(),
        )
        .unwrap()
        .map(|state| *state.target().as_bytes())
    }

    fn receipt_mode(&self, request: &SpaceSchemaRequest) -> Option<(u32, SpaceSchemaModeKind)> {
        read_space_schema_receipt(
            &self.db().begin_read().unwrap(),
            self.identity,
            self.published.namespace(),
            request.origin().request_id,
        )
        .unwrap()
        .map(|receipt| (receipt.version(), receipt.mode()))
    }

    /// The id `local` resolves to for this space, or `None`.
    fn predicate_binding(&self, local: &str) -> Option<u32> {
        predicate_lookup_by_qname(&self.db().begin_read().unwrap(), self.decl_scope(), local)
            .unwrap()
            .map(|predicate| predicate.id.raw())
    }

    fn relation_type_binding(&self, local: &str) -> Option<u32> {
        relation_type_lookup_by_qname(&self.db().begin_read().unwrap(), self.decl_scope(), local)
            .unwrap()
            .map(|relation_type| relation_type.id.raw())
    }

    /// The qname the predicate registry row `id` names, or `None` when no
    /// row answers to it.
    fn predicate_qname(&self, id: u32) -> Option<String> {
        predicate_get(&self.db().begin_read().unwrap(), PredicateId::from(id))
            .unwrap()
            .map(|predicate| format!("{}:{}", predicate.namespace, predicate.name))
    }

    fn relation_type_qname(&self, id: u32) -> Option<String> {
        relation_type_get(&self.db().begin_read().unwrap(), RelationTypeId::from(id))
            .unwrap()
            .map(|relation_type| relation_type.canonical())
    }

    fn ticket_type(&self) -> Option<EntityTypeId> {
        entity_type_lookup_rtxn(
            &self.db().begin_read().unwrap(),
            TypeScope::space(
                self.published.namespace().raw(),
                self.scope().space_id_bytes,
            ),
            "Ticket",
        )
        .unwrap()
        .map(|definition| EntityTypeId::from(definition.entity_type_id))
    }

    fn statement_row(&self, id: StatementId) -> StatementMetadata {
        self.db()
            .begin_read()
            .unwrap()
            .open_statement_rows()
            .unwrap()
            .get(&id.to_bytes())
            .unwrap()
            .expect("statement row present")
            .value()
    }

    fn statement_count(&self) -> usize {
        self.db()
            .begin_read()
            .unwrap()
            .open_statement_rows()
            .unwrap()
            .iter()
            .unwrap()
            .count()
    }

    /// Is the row classified outside the space's active vocabulary?
    fn outside(&self, id: StatementId) -> bool {
        let rtxn = self.db().begin_read().unwrap();
        let row = rtxn
            .open_statement_rows()
            .unwrap()
            .get(&id.to_bytes())
            .unwrap()
            .expect("statement row present")
            .value();
        brain_metadata::space_schema::statement_outside_active_schema(&rtxn, &row).unwrap()
    }

    fn relation_type_id_of(&self, id: RelationId) -> u32 {
        self.db()
            .begin_read()
            .unwrap()
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(id.to_bytes())
            .unwrap()
            .expect("relation row present")
            .value()
            .relation_type_id
    }

    fn read(&self, body: RequestBody) -> Result<ResponseBody, OpError> {
        NativeSpaceRead::prepare(&self.published.caller(self.space, bits::FULL), body)?.read(
            &self.db().begin_read().unwrap(),
            self.scope(),
            self.identity,
            self.keys(),
        )
    }

    fn statements_about(&self, subject: EntityId) -> Vec<StatementView> {
        let request = StatementListRequest {
            subject: subject.to_bytes(),
            predicate: String::new(),
            kind: 0,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: true,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        };
        match self.read(RequestBody::StatementList(request)).unwrap() {
            ResponseBody::StatementList(StatementListResponseFrame { items, .. }) => items,
            other => panic!("expected StatementList, got {other:?}"),
        }
    }

    fn relations_from(&self, from: EntityId) -> Vec<RelationView> {
        let request = RelationListFromRequest {
            from_entity: from.to_bytes(),
            relation_type_filter: String::new(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        };
        match self.read(RequestBody::RelationListFrom(request)).unwrap() {
            ResponseBody::RelationListFrom(RelationListFromResponseFrame { items, .. }) => items,
            other => panic!("expected RelationListFrom, got {other:?}"),
        }
    }

    fn entity(&self, id: EntityId) -> EntityView {
        let request = EntityGetRequest {
            entity_id: id.to_bytes(),
            act_as: None,
        };
        match self.read(RequestBody::EntityGet(request)).unwrap() {
            ResponseBody::EntityGet(response) => response.entity,
            other => panic!("expected EntityGet, got {other:?}"),
        }
    }

    fn schema_get(&self) -> SchemaGetResponse {
        let request = SchemaGetRequest {
            namespace: NAMESPACE_NAME.into(),
            version: 0,
            act_as: None,
        };
        match self.read(RequestBody::SchemaGet(request)).unwrap() {
            ResponseBody::SchemaGet(response) => response,
            other => panic!("expected SchemaGet, got {other:?}"),
        }
    }

    fn memory_rows(&self) -> Vec<([u8; 16], MemoryMetadata)> {
        self.db()
            .begin_read()
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| {
                let (key, value) = row.unwrap();
                (key.value(), value.value())
            })
            .collect()
    }

    fn pointer(&self) -> Pointer {
        Pointer {
            version: self.version(),
            names: self.names(),
            generation: self.generation(),
            rebuild_target: self.rebuild_target(),
            predicates: PREDICATES
                .iter()
                .map(|&name| (name, self.predicate_binding(name)))
                .collect(),
            relation_types: RELATION_TYPES
                .iter()
                .map(|&name| (name, self.relation_type_binding(name)))
                .collect(),
        }
    }
}

/// A space under [`BASE`] whose rows name `role`, `skill` and `blocks`, and
/// nothing names `spare` or `spare_link`.
struct Seeded {
    fx: Fixture,
    alice: EntityId,
    bob: EntityId,
    tickets: [EntityId; 2],
    /// `role` about Alice.
    lead: StatementId,
    /// `role` about Bob.
    ops: StatementId,
    /// `skill` about Alice.
    rust: StatementId,
    /// `blocks` from the first ticket to the second.
    blocks: RelationId,
}

impl Seeded {
    fn new() -> Self {
        let fx = Fixture::new(Some(BASE));
        let alice = fx.seed_person("Alice Example");
        let bob = fx.seed_person("Bob Example");
        let tickets = [fx.seed_ticket("Ticket One"), fx.seed_ticket("Ticket Two")];
        let lead = fx.fact(alice, "role", "lead");
        let ops = fx.fact(bob, "role", "ops");
        let rust = fx.fact(alice, "skill", "rust");
        let blocks = fx.relate("blocks", tickets[0], tickets[1]);
        Self {
            fx,
            alice,
            bob,
            tickets,
            lead,
            ops,
            rust,
            blocks,
        }
    }

    fn rows(&self) -> Rows {
        let fx = &self.fx;
        let mut statements = fx.statements_about(self.alice);
        statements.extend(fx.statements_about(self.bob));
        Rows {
            statements,
            statement_rows: [self.lead, self.ops, self.rust]
                .iter()
                .map(|&id| fx.statement_row(id))
                .collect(),
            relations: self
                .tickets
                .iter()
                .flat_map(|&ticket| fx.relations_from(ticket))
                .collect(),
            entities: [self.alice, self.bob, self.tickets[0], self.tickets[1]]
                .iter()
                .map(|&id| fx.entity(id))
                .collect(),
            memories: fx.memory_rows(),
        }
    }

    /// The seeded rows are what the reads return before any mutation.
    fn assert_seed_reads_back(&self) {
        let rows = self.rows();
        assert_eq!(rows.statements.len(), 3, "three claims are listed");
        assert_eq!(rows.relations.len(), 1, "one relation is listed");
        assert_eq!(rows.memories.len(), MEMORIES);
        for view in &rows.statements {
            assert!(
                view.predicate == "fixture:role" || view.predicate == "fixture:skill",
                "a seeded claim names its declared predicate, got {:?}",
                view.predicate
            );
        }
        assert_eq!(rows.relations[0].identity.relation_type, "fixture:blocks");
    }
}

fn in_use(result: Result<SpaceSchemaOutcome, SpaceSchemaError>, kind: &str, name: &str) {
    match result {
        Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::VocabularyInUse {
            kind: refused_kind,
            name: refused_name,
        })) => {
            assert_eq!(refused_kind, kind);
            assert_eq!(refused_name, name);
        }
        other => panic!("expected {kind} {name:?} in use, got {other:?}"),
    }
}

fn applied(result: Result<SpaceSchemaOutcome, SpaceSchemaError>) -> u32 {
    match result {
        Ok(SpaceSchemaOutcome::Applied { version }) => version,
        other => panic!("expected the mutation to apply, got {other:?}"),
    }
}

/// UPLOAD (merge): the active vocabulary only grows.
mod upload {
    use super::*;

    #[test]
    fn an_additive_upload_keeps_every_binding_and_row_and_moves_the_generation() {
        let seeded = Seeded::new();
        seeded.assert_seed_reads_back();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();

        assert_eq!(applied(fx.apply(merge(WITH_TITLE))), 2);

        let after = fx.pointer();
        assert_eq!(after.version, 2);
        assert!(
            after.generation.0 > before.generation.0,
            "the epoch advances"
        );
        assert_ne!(after.generation.1, before.generation.1);
        assert_eq!(after.rebuild_target, Some(after.generation.1));
        assert_eq!(fx.composed_generation(), after.generation);
        for (name, id) in &before.predicates {
            if *name == "title" {
                assert!(id.is_none());
            } else {
                assert!(
                    after.predicates.contains(&(name, *id)),
                    "{name} keeps its id"
                );
            }
        }
        assert!(fx.predicate_binding("title").is_some());
        assert_eq!(after.relation_types, before.relation_types);
        assert!(after.names.contains(&"fixture:title".to_owned()));
        assert_eq!(
            seeded.rows(),
            rows,
            "no row changes under an additive upload"
        );
    }

    #[test]
    fn restating_a_declaration_unchanged_bumps_the_version_but_not_the_generation() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();

        assert_eq!(applied(fx.apply(merge(ROLE_AGAIN))), 2);

        let after = fx.pointer();
        assert_eq!(after.version, 2);
        assert_eq!(after.generation, before.generation);
        assert_eq!(after.rebuild_target, before.rebuild_target);
        assert_eq!(after.names, before.names);
        assert_eq!(after.predicates, before.predicates);
        assert_eq!(fx.composed_generation(), after.generation);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn a_merge_that_redefines_a_declared_predicate_is_refused_and_writes_nothing() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();
        let request = fx.request(merge(ROLE_AS_FACT));

        match fx.commit(&request) {
            Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::DeclarationConflict {
                kind,
                name,
            })) => {
                assert_eq!(kind, "predicate");
                assert_eq!(name, "fixture:role");
            }
            other => panic!("expected a declaration conflict, got {other:?}"),
        }
        assert_eq!(fx.pointer(), before);
        assert_eq!(
            fx.receipt_mode(&request),
            None,
            "a refusal leaves no receipt"
        );
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn a_predicate_is_claimable_only_once_an_upload_declares_it() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let count = fx.statement_count();

        assert!(
            fx.claim(seeded.alice, "title", StatementKind::Fact, "director")
                .is_err(),
            "an undeclared predicate refuses a fact claim"
        );
        assert_eq!(
            fx.statement_count(),
            count,
            "the refused claim wrote no row"
        );

        applied(fx.apply(merge(WITH_TITLE)));
        let title = fx.fact(seeded.alice, "title", "director");
        let row = fx.statement_row(title);
        assert_eq!(Some(row.predicate_id), fx.predicate_binding("title"));
        assert!(!fx.outside(title));
        assert!(fx
            .statements_about(seeded.alice)
            .iter()
            .any(|view| view.predicate == "fixture:title"));
    }

    /// A claim may coin a predicate the space does not declare; a later
    /// upload declaring that name under constraints the existing row breaks
    /// must not silently relabel the row as conforming.
    #[test]
    fn an_upload_never_adopts_rows_that_violate_the_declaration_it_adopts_them_into() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let likes = fx
            .claim(seeded.alice, "likes", StatementKind::Preference, "tea")
            .expect("a preference claim may coin an undeclared predicate");
        let binding = fx.predicate_binding("likes");
        assert!(
            fx.outside(likes),
            "a coined predicate is outside the schema"
        );

        let result = fx.apply(merge(
            "namespace fixture
define predicate likes { kind: Fact object: Memory }
",
        ));

        assert!(result.is_err(), "the upload must refuse the violating row");
        assert_eq!(fx.predicate_binding("likes"), binding);
        assert!(fx.outside(likes));
    }
}

/// DROP of vocabulary no row names.
mod drop_unused {
    use super::*;

    #[test]
    fn dropping_an_unused_predicate_retires_only_its_binding() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();
        let spare = fx.predicate_binding("spare").expect("BASE declares spare");

        assert_eq!(applied(fx.apply(drop_names(&["fixture:spare"]))), 2);

        let after = fx.pointer();
        assert_eq!(fx.predicate_binding("spare"), None);
        assert_eq!(
            fx.predicate_qname(spare).as_deref(),
            Some("fixture:spare"),
            "the registry row stays readable by id"
        );
        for name in ["role", "skill"] {
            assert_eq!(
                fx.predicate_binding(name),
                before
                    .predicates
                    .iter()
                    .find(|(n, _)| *n == name)
                    .unwrap()
                    .1
            );
        }
        assert_eq!(after.relation_types, before.relation_types);
        assert!(!after.names.contains(&"fixture:spare".to_owned()));
        assert_eq!(after.names.len(), before.names.len() - 1);
        assert_eq!(after.rebuild_target, Some(after.generation.1));
        assert_eq!(seeded.rows(), rows);
        assert!(!fx.outside(seeded.lead));
        assert!(!fx.outside(seeded.rust));
    }

    #[test]
    fn a_dropped_predicate_refuses_new_fact_claims() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        applied(fx.apply(drop_names(&["fixture:spare"])));
        let count = fx.statement_count();

        assert!(fx
            .claim(seeded.alice, "spare", StatementKind::Fact, "anything")
            .is_err());
        assert_eq!(fx.statement_count(), count);
        assert_eq!(
            fx.predicate_binding("spare"),
            None,
            "a refusal binds nothing"
        );
    }

    #[test]
    fn dropping_an_unused_relation_type_leaves_live_relations_of_another_type_intact() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let rows = seeded.rows();
        let blocks = fx.relation_type_binding("blocks");
        let spare_link = fx.relation_type_binding("spare_link").unwrap();

        applied(fx.apply(drop_names(&["fixture:spare_link"])));

        assert_eq!(fx.relation_type_binding("spare_link"), None);
        assert_eq!(
            fx.relation_type_qname(spare_link).as_deref(),
            Some("fixture:spare_link")
        );
        assert_eq!(fx.relation_type_binding("blocks"), blocks);
        assert_eq!(Some(fx.relation_type_id_of(seeded.blocks)), blocks);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn dropping_an_undeclared_name_is_refused_and_writes_nothing() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let request = fx.request(drop_names(&["fixture:ghost"]));

        assert!(matches!(
            fx.commit(&request),
            Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::NotDeclared(name)))
                if name == "fixture:ghost"
        ));
        assert_eq!(fx.pointer(), before);
        assert_eq!(fx.receipt_mode(&request), None);
    }

    #[test]
    fn a_drop_on_a_space_without_a_schema_is_refused_and_creates_none() {
        let fx = Fixture::new(None);
        let before = fx.generation();

        assert!(matches!(
            fx.apply(drop_names(&["fixture:role"])),
            Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::NotDeclared(name)))
                if name == "fixture:role"
        ));
        assert_eq!(fx.version(), 0);
        assert!(fx.names().is_empty());
        assert_eq!(fx.generation(), before);
    }
}

/// DROP of vocabulary rows still name.
mod drop_live {
    use super::*;

    #[test]
    fn dropping_a_predicate_authored_rows_name_is_refused_and_every_row_reads_back_unchanged() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();
        let request = fx.request(drop_names(&["fixture:role"]));

        in_use(fx.commit(&request), "predicate", "fixture:role");

        assert_eq!(fx.pointer(), before);
        assert_eq!(fx.receipt_mode(&request), None);
        assert_eq!(seeded.rows(), rows);
        assert!(!fx.outside(seeded.lead));
        assert!(!fx.outside(seeded.ops));
        assert_eq!(
            Some(fx.statement_row(seeded.lead).predicate_id),
            fx.predicate_binding("role")
        );
    }

    #[test]
    fn a_drop_naming_one_used_and_one_unused_predicate_is_refused_whole() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();

        in_use(
            fx.apply(drop_names(&["fixture:spare", "fixture:role"])),
            "predicate",
            "fixture:role",
        );

        assert_eq!(fx.pointer(), before, "spare is not dropped on its own");
        assert!(fx.predicate_binding("spare").is_some());
    }

    #[test]
    fn dropping_a_relation_type_a_live_relation_names_is_refused() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();

        in_use(
            fx.apply(drop_names(&["fixture:blocks"])),
            "relation type",
            "fixture:blocks",
        );

        assert_eq!(fx.pointer(), before);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn one_authored_relation_pins_its_type_even_when_the_others_are_assertion_owned() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let authored = fx.relate("blocks", seeded.tickets[1], seeded.tickets[0]);
        fx.own(&[SchemaProjection::Relation(seeded.blocks)]);
        let before = fx.pointer();

        in_use(
            fx.apply(drop_names(&["fixture:blocks"])),
            "relation type",
            "fixture:blocks",
        );

        assert_eq!(fx.pointer(), before);
        assert_eq!(
            Some(fx.relation_type_id_of(authored)),
            fx.relation_type_binding("blocks")
        );
    }

    #[test]
    fn retiring_a_predicate_only_assertion_owned_rows_name_keeps_their_name_and_id() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let role = fx.predicate_binding("role").unwrap();
        fx.own(&[
            SchemaProjection::Statement(seeded.lead),
            SchemaProjection::Statement(seeded.ops),
        ]);
        let rows = seeded.rows();

        assert_eq!(applied(fx.apply(drop_names(&["fixture:role"]))), 2);

        assert_eq!(fx.predicate_binding("role"), None);
        assert_eq!(fx.predicate_qname(role).as_deref(), Some("fixture:role"));
        assert_eq!(fx.statement_row(seeded.lead).predicate_id, role);
        assert_eq!(fx.statement_row(seeded.ops).predicate_id, role);
        assert_eq!(
            seeded.rows(),
            rows,
            "every read still names the retired predicate by its own registry row"
        );
        assert!(fx.outside(seeded.lead), "the orphan is reported outside");
        assert!(fx.outside(seeded.ops));
        assert!(
            !fx.outside(seeded.rust),
            "the rest of the schema is untouched"
        );
    }

    #[test]
    fn a_name_declared_again_after_its_drop_never_adopts_the_rows_of_the_old_declaration() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let old = fx.predicate_binding("role").unwrap();
        fx.own(&[
            SchemaProjection::Statement(seeded.lead),
            SchemaProjection::Statement(seeded.ops),
        ]);
        applied(fx.apply(drop_names(&["fixture:role"])));

        assert_eq!(applied(fx.apply(merge(ROLE_AGAIN))), 3);

        let new = fx
            .predicate_binding("role")
            .expect("role is declared again");
        assert_ne!(new, old, "a dropped id is never reissued");
        assert_eq!(fx.statement_row(seeded.lead).predicate_id, old);
        assert!(fx.outside(seeded.lead), "the old row stays outside");
        assert_eq!(fx.predicate_qname(old).as_deref(), Some("fixture:role"));

        let fresh = fx.fact(seeded.alice, "role", "architect");
        assert_eq!(fx.statement_row(fresh).predicate_id, new);
        assert!(!fx.outside(fresh));
    }

    #[test]
    fn dropping_an_entity_type_a_relation_type_still_names_is_refused() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();
        let ticket = fx.ticket_type();

        assert!(matches!(
            fx.apply(drop_names(&["fixture:Ticket"])),
            Err(SpaceSchemaError::Effective(ActiveSchemaError::Validation(
                _
            )))
        ));

        assert_eq!(fx.pointer(), before);
        assert_eq!(fx.ticket_type(), ticket);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn retiring_a_relation_type_only_assertion_owned_relations_name_keeps_their_type() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let blocks = fx.relation_type_binding("blocks").unwrap();
        fx.own(&[SchemaProjection::Relation(seeded.blocks)]);
        let rows = seeded.rows();

        applied(fx.apply(drop_names(&["fixture:blocks"])));

        assert_eq!(fx.relation_type_binding("blocks"), None);
        assert_eq!(fx.relation_type_id_of(seeded.blocks), blocks);
        assert_eq!(
            fx.relation_type_qname(blocks).as_deref(),
            Some("fixture:blocks")
        );
        assert_eq!(seeded.rows(), rows, "the relation still reads as blocks");
    }
}

/// REPLACE: the document becomes the whole space schema.
mod replace {
    use super::*;

    #[test]
    fn a_disjoint_replace_over_authored_rows_is_refused_whole() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();
        let request = fx.request(replace(DISJOINT));

        assert!(matches!(
            fx.commit(&request),
            Err(SpaceSchemaError::Refused(
                SpaceSchemaRefusal::VocabularyInUse { .. }
            ))
        ));

        assert_eq!(
            fx.pointer(),
            before,
            "no new name is bound, no old name retired"
        );
        assert_eq!(fx.predicate_binding("owner"), None);
        assert_eq!(fx.receipt_mode(&request), None);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn a_disjoint_replace_with_no_referencing_rows_swaps_the_whole_vocabulary() {
        let fx = Fixture::new(Some(BASE));
        let memories = fx.memory_rows();
        let role = fx.predicate_binding("role").unwrap();
        let blocks = fx.relation_type_binding("blocks").unwrap();
        let before = fx.generation();

        assert_eq!(applied(fx.apply(replace(DISJOINT))), 2);

        assert_eq!(
            fx.names(),
            ["fixture:Project", "fixture:depends_on", "fixture:owner"]
        );
        for name in ["role", "skill", "spare"] {
            assert_eq!(fx.predicate_binding(name), None, "{name} is retired");
        }
        for name in ["blocks", "spare_link"] {
            assert_eq!(fx.relation_type_binding(name), None, "{name} is retired");
        }
        assert!(fx.predicate_binding("owner").is_some());
        assert!(fx.relation_type_binding("depends_on").is_some());
        assert_eq!(fx.predicate_qname(role).as_deref(), Some("fixture:role"));
        assert_eq!(
            fx.relation_type_qname(blocks).as_deref(),
            Some("fixture:blocks")
        );
        let after = fx.generation();
        assert!(after.0 > before.0);
        assert_eq!(fx.rebuild_target(), Some(after.1));
        assert_eq!(fx.composed_generation(), after);
        assert_eq!(fx.memory_rows(), memories);
    }

    #[test]
    fn a_replace_keeping_every_used_name_preserves_their_ids_and_rows() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let rows = seeded.rows();
        let role = fx.predicate_binding("role");
        let skill = fx.predicate_binding("skill");
        let blocks = fx.relation_type_binding("blocks");

        assert_eq!(applied(fx.apply(replace(KEEP_USED))), 2);

        assert_eq!(fx.predicate_binding("role"), role);
        assert_eq!(fx.predicate_binding("skill"), skill);
        assert_eq!(fx.relation_type_binding("blocks"), blocks);
        assert_eq!(fx.predicate_binding("spare"), None);
        assert_eq!(fx.relation_type_binding("spare_link"), None);
        assert_eq!(
            fx.names(),
            [
                "fixture:Ticket",
                "fixture:blocks",
                "fixture:role",
                "fixture:skill"
            ]
        );
        assert_eq!(seeded.rows(), rows);
        for id in [seeded.lead, seeded.ops, seeded.rust] {
            assert!(!fx.outside(id));
        }
    }

    #[test]
    fn a_replace_omitting_one_used_name_is_refused_even_when_the_rest_is_kept() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();

        in_use(
            fx.apply(replace(WITHOUT_SKILL)),
            "predicate",
            "fixture:skill",
        );

        assert_eq!(fx.pointer(), before);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn a_replace_changing_a_used_predicates_constraint_is_refused() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();

        in_use(
            fx.apply(replace(ROLE_CONSTRAINED)),
            "predicate",
            "fixture:role",
        );

        assert_eq!(fx.pointer(), before);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn a_replace_changing_an_unused_predicates_constraint_mints_a_fresh_id() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let rows = seeded.rows();
        let spare = fx.predicate_binding("spare").unwrap();
        let role = fx.predicate_binding("role");

        applied(fx.apply(replace(SPARE_CONSTRAINED)));

        let fresh = fx
            .predicate_binding("spare")
            .expect("spare is still declared");
        assert_ne!(fresh, spare, "a changed constraint never adopts the old id");
        assert!(fresh > spare, "ids come from a high-water mark");
        assert_eq!(fx.predicate_qname(spare).as_deref(), Some("fixture:spare"));
        assert_eq!(fx.predicate_binding("role"), role);
        assert_eq!(seeded.rows(), rows);
    }

    #[test]
    fn a_constraint_change_over_assertion_owned_rows_leaves_them_on_the_old_id() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let old = fx.predicate_binding("role").unwrap();
        fx.own(&[
            SchemaProjection::Statement(seeded.lead),
            SchemaProjection::Statement(seeded.ops),
        ]);
        let rows = seeded.rows();

        applied(fx.apply(replace(ROLE_CONSTRAINED)));

        let new = fx
            .predicate_binding("role")
            .expect("role is still declared");
        assert_ne!(new, old);
        assert_eq!(fx.statement_row(seeded.lead).predicate_id, old);
        assert_eq!(fx.statement_row(seeded.ops).predicate_id, old);
        assert!(fx.outside(seeded.lead));
        assert!(fx.outside(seeded.ops));
        assert!(!fx.outside(seeded.rust));
        assert_eq!(seeded.rows(), rows, "the old rows still read as role");

        let fresh = fx.fact(seeded.bob, "role", "oncall");
        assert_eq!(fx.statement_row(fresh).predicate_id, new);
        assert!(!fx.outside(fresh));
    }

    #[test]
    fn a_replace_removing_an_entity_type_leaves_its_entities_and_their_type_unchanged() {
        let fx = Fixture::new(Some(TICKET_AND_ROLE));
        let ticket_type = fx.ticket_type().expect("Ticket is declared");
        let ticket = fx.seed_ticket("Ticket Three");
        let claim = fx.fact(ticket, "role", "triage");
        let entity = fx.entity(ticket);
        let statements = fx.statements_about(ticket);

        assert_eq!(applied(fx.apply(replace(ROLE_AGAIN))), 2);

        assert_eq!(fx.names(), ["fixture:role"]);
        assert_eq!(fx.entity(ticket), entity);
        assert_eq!(fx.entity(ticket).entity_type_id, ticket_type.raw());
        assert_eq!(
            fx.ticket_type(),
            Some(ticket_type),
            "the type registry still names Ticket by the same id"
        );
        assert_eq!(fx.statements_about(ticket), statements);
        assert!(!fx.outside(claim));
    }
}

/// Versions, the generation pointer and receipts.
mod versions {
    use super::*;

    #[test]
    fn a_request_expecting_a_stale_version_is_refused() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        applied(fx.apply(merge(WITH_TITLE)));
        let before = fx.pointer();

        let stale = fx.request_at(drop_names(&["fixture:spare"]), 2);
        assert!(matches!(
            fx.commit(&stale),
            Err(SpaceSchemaError::Refused(
                SpaceSchemaRefusal::VersionMismatch {
                    expected: 2,
                    next: 3
                }
            ))
        ));
        assert_eq!(fx.pointer(), before);
        assert!(fx.predicate_binding("spare").is_some());
    }

    #[test]
    fn an_applied_request_repeated_is_an_exact_repeat_that_moves_nothing() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let request = fx.request(drop_names(&["fixture:spare"]));

        assert_eq!(applied(fx.commit(&request)), 2);
        let after = fx.pointer();
        let rows = seeded.rows();

        assert!(matches!(
            fx.commit(&request),
            Ok(SpaceSchemaOutcome::ExactRepeat { version: 2 })
        ));
        assert_eq!(fx.pointer(), after);
        assert_eq!(seeded.rows(), rows);
        assert_eq!(
            fx.receipt_mode(&request),
            Some((2, SpaceSchemaModeKind::Drop))
        );
    }

    #[test]
    fn the_pointer_rebuild_target_and_schema_read_agree_after_every_applied_mutation() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let mut epoch = fx.generation().0;
        let modes = [
            merge(WITH_TITLE),
            drop_names(&["fixture:spare"]),
            replace(KEEP_USED),
            merge(ROLE_AGAIN),
        ];
        for (index, mode) in modes.into_iter().enumerate() {
            let changes_vocabulary = index < 3;
            let version = applied(fx.apply(mode));
            let generation = fx.generation();
            assert_eq!(fx.version(), version);
            assert_eq!(fx.composed_generation(), generation);
            assert_eq!(fx.rebuild_target(), Some(generation.1));
            let read = fx.schema_get();
            assert_eq!(
                read.schema_version, version,
                "SCHEMA_GET reads the active version"
            );
            if changes_vocabulary {
                assert!(generation.0 > epoch, "mutation {index} advances the epoch");
            } else {
                assert_eq!(
                    generation.0, epoch,
                    "an unchanged restatement keeps the epoch"
                );
            }
            epoch = generation.0;
        }
        assert_eq!(fx.version(), 5);
    }

    #[test]
    fn a_run_of_refusals_leaves_version_generation_bindings_and_rows_untouched() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();
        let rows = seeded.rows();

        let refusals = [
            fx.apply(drop_names(&["fixture:role"])),
            fx.apply(drop_names(&["fixture:ghost"])),
            fx.apply(merge(ROLE_AS_FACT)),
            fx.apply(replace(DISJOINT)),
            fx.apply(replace(ROLE_CONSTRAINED)),
            fx.commit(&fx.request_at(merge(WITH_TITLE), 7)),
        ];
        for (index, refusal) in refusals.iter().enumerate() {
            assert!(
                matches!(refusal, Err(SpaceSchemaError::Refused(_))),
                "refusal {index}: {refusal:?}"
            );
        }
        assert_eq!(fx.pointer(), before);
        assert_eq!(seeded.rows(), rows);
        assert_eq!(fx.composed_generation(), before.generation);
    }
}

/// The records store closed and opened again.
mod reopen {
    use super::*;

    #[test]
    fn a_reopened_store_reads_back_the_mutated_schema_bindings_and_rows() {
        let mut seeded = Seeded::new();
        seeded.fx.own(&[
            SchemaProjection::Statement(seeded.lead),
            SchemaProjection::Statement(seeded.ops),
        ]);
        let old_role = seeded.fx.predicate_binding("role").unwrap();
        applied(seeded.fx.apply(merge(WITH_TITLE)));
        applied(seeded.fx.apply(drop_names(&["fixture:spare"])));
        applied(seeded.fx.apply(replace(ROLE_CONSTRAINED)));
        let pointer = seeded.fx.pointer();
        let rows = seeded.rows();
        let outside = [seeded.lead, seeded.ops, seeded.rust].map(|id| seeded.fx.outside(id));
        assert_eq!(outside, [true, true, false]);

        seeded.fx.reopen();

        assert_eq!(seeded.fx.pointer(), pointer);
        assert_eq!(seeded.rows(), rows);
        assert_eq!(
            [seeded.lead, seeded.ops, seeded.rust].map(|id| seeded.fx.outside(id)),
            outside
        );
        assert_eq!(seeded.fx.composed_generation(), pointer.generation);
        assert_eq!(seeded.fx.statement_row(seeded.lead).predicate_id, old_role);
        assert_eq!(
            seeded.fx.predicate_qname(old_role).as_deref(),
            Some("fixture:role")
        );
        assert_eq!(seeded.fx.version(), 4);
    }

    #[test]
    fn a_refused_mutation_is_still_absent_after_reopen() {
        let mut seeded = Seeded::new();
        let before = seeded.fx.pointer();
        let request = seeded.fx.request(replace(DISJOINT));
        assert!(seeded.fx.commit(&request).is_err());

        seeded.fx.reopen();

        assert_eq!(seeded.fx.pointer(), before);
        assert_eq!(seeded.fx.receipt_mode(&request), None);
        assert_eq!(seeded.fx.predicate_binding("owner"), None);
    }

    #[test]
    fn mutations_after_a_reopen_continue_from_the_persisted_version() {
        let mut seeded = Seeded::new();
        applied(seeded.fx.apply(merge(WITH_TITLE)));
        seeded.fx.reopen();

        assert_eq!(applied(seeded.fx.apply(drop_names(&["fixture:title"]))), 3);
        in_use(
            seeded.fx.apply(drop_names(&["fixture:role"])),
            "predicate",
            "fixture:role",
        );
        assert_eq!(seeded.fx.version(), 3);
        assert_eq!(seeded.fx.predicate_binding("title"), None);
    }
}

/// The names a drop can target.
mod names {
    use super::*;

    #[test]
    fn a_bare_name_is_not_a_drop_target() {
        assert!(matches!(
            QualifiedName::new("role"),
            Err(SpaceSchemaInvalid::Name { .. })
        ));
        let qualified = QualifiedName::new("fixture:role").unwrap();
        assert_eq!(qualified.namespace(), "fixture");
        assert_eq!(qualified.local_name(), "role");
    }

    #[test]
    fn a_name_in_the_system_namespace_is_refused() {
        assert!(matches!(
            QualifiedName::new("brain:role"),
            Err(SpaceSchemaInvalid::ReservedNamespace(_))
        ));
    }

    #[test]
    fn a_name_qualified_with_another_namespace_declares_nothing_here() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let before = fx.pointer();

        assert!(matches!(
            fx.apply(drop_names(&["other:spare"])),
            Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::NotDeclared(name)))
                if name == "other:spare"
        ));
        assert_eq!(fx.pointer(), before);
    }

    #[test]
    fn a_qualified_drop_removes_exactly_the_declaration_it_names() {
        let seeded = Seeded::new();
        let fx = &seeded.fx;
        let mut expected = fx.names();
        expected.retain(|name| name != "fixture:spare_link");

        applied(fx.apply(drop_names(&["fixture:spare_link"])));

        assert_eq!(fx.names(), expected);
        assert!(
            fx.predicate_binding("spare").is_some(),
            "a same-prefix name survives"
        );
    }
}
