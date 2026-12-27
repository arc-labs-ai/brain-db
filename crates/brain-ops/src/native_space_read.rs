//! Where a native read of the caller's memories, claims, typed graph and
//! sessions is answered.
//!
//! A memory, claim, entity, relation or session of a created space lives in
//! that space's exact generation, so the caller's generation answers
//! MEMORY_LIST, MEMORY_SPEAKERS, every STATEMENT_GET, _HISTORY and _LIST, ENTITY_GET, _LIST and
//! ENTITY_TYPE_LIST, an ENTITY_RESOLVE that does not create, GRAPH_FETCH,
//! every RELATION_GET, _LIST_FROM, _LIST_TO and _TRAVERSE, SESSION_LIST and
//! MATERIALIZE_PROCEDURAL, in that generation's own `(namespace, space)`.
//!
//! SCHEMA_GET and SCHEMA_LIST answer from the same generation: the caller's
//! own namespace with the space's active schema, the `brain` namespace with
//! the system schema seeded into it.
//!
//! A space's ENTITY_RESOLVE answers from the exact, alias and trigram tiers.
//! When none of them match a candidate under a type hint, the read's
//! [`EntityVectorResolve`] decides from the space's own entity vectors;
//! without one the answer is NotFound.

use brain_core::{MemoryId, SessionId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::{PublishedSpaceRecords, RowScope, SubjectDataKeys, TextReader};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::{memory::MemoryGetRequest, session::SessionGetRequest};
use brain_protocol::{
    EntityGetRequest, EntityListRequest, EntityResolveRequest, EntityTypeListRequest,
    GraphFetchRequest, MaterializeProceduralRequest, MemoryListRequest, MemorySpeakersRequest,
    RelationGetRequest, RelationListFromRequest, RelationListToRequest, RelationTraverseRequest,
    SchemaGetRequest, SchemaListRequest, SessionListRequest, StatementGetRequest,
    StatementHistoryRequest, StatementListRequest,
};

use brain_storage::SpaceIdentity;

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;
use crate::handlers::entity::{
    entity_get_in, entity_list_in, entity_resolve_in, entity_type_list_in, EntityVectorResolve,
};
use crate::handlers::graph_fetch::graph_fetch_in;
use crate::handlers::memory_list::{memory_list_in, memory_list_with_settings, MemoryListSettings};
use crate::handlers::procedural::materialize_procedural_in;
use crate::handlers::relation::{
    relation_get_in, relation_list_from_in, relation_list_to_in, relation_traverse_in,
};
use crate::handlers::schema::{namespace_schema_get, schema_get_in, schema_list_in};
use crate::handlers::session::{session_get_in, session_list_in};
use crate::handlers::statement::{statement_get_in, statement_history_in, statement_list_in};

use crate::handlers::{memory_detail_in, memory_speakers_in, MemoryDetailError, MemorySimilar};

/// An authorized similarity query for a resident generation.
pub struct AuthorizedMemorySimilar(MemorySimilar);

impl AuthorizedMemorySimilar {
    /// Hand the query to the resident vector reader.
    #[must_use]
    pub fn into_query(self) -> MemorySimilar {
        self.0
    }
}

/// The instant and restore grace used to evaluate memory visibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadClock {
    now_unix_nanos: u64,
    grace: ForgetGrace,
}

impl ReadClock {
    pub const fn new(now_unix_nanos: u64, grace: ForgetGrace) -> Self {
        Self {
            now_unix_nanos,
            grace,
        }
    }

    pub const fn now_unix_nanos(self) -> u64 {
        self.now_unix_nanos
    }

    pub const fn grace(self) -> ForgetGrace {
        self.grace
    }
}

impl From<(u64, ForgetGrace)> for ReadClock {
    fn from((now_unix_nanos, grace): (u64, ForgetGrace)) -> Self {
        Self::new(now_unix_nanos, grace)
    }
}

/// An authorized memory point read from a scoped snapshot.
pub struct AuthorizedMemoryGet(MemoryId);

impl AuthorizedMemoryGet {
    pub fn read(
        self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        generation: SpaceIdentity,
        keys: &dyn EntityKeys,
        clock: ReadClock,
    ) -> Result<ResponseBody, OpError> {
        let memory = self.0;
        let detail = memory_detail_in(
            txn,
            scope,
            generation,
            memory,
            clock.now_unix_nanos(),
            clock.grace(),
            keys,
        )
        .map_err(|error| match error {
            MemoryDetailError::NotFound => OpError::NotFound {
                what: "memory",
                detail: format!("memory {} does not exist", memory.raw()),
            },
            MemoryDetailError::ScopeMismatch | MemoryDetailError::Records(_) => {
                OpError::NamespaceStorageUnavailable {
                    detail: error.to_string(),
                }
            }
            MemoryDetailError::Source(_) => OpError::NamespaceStorageUnavailable {
                detail: format!("memory {}: {error}", memory.raw()),
            },
            error => OpError::Internal(format!("memory detail: {error}")),
        })?;
        Ok(ResponseBody::MemoryGet(detail.into_response()))
    }
}

/// An authorized read of the caller's memories, claims, typed graph,
/// sessions or schema.
#[derive(Clone, Debug)]
pub struct NativeSpaceRead {
    operation: SpaceRead,
    list_settings: Option<MemoryListSettings>,
}

#[derive(Clone, Debug)]
enum SpaceRead {
    MemoryList(MemoryListRequest),
    MemorySpeakers(MemorySpeakersRequest),
    StatementGet(StatementGetRequest),
    StatementHistory(StatementHistoryRequest),
    StatementList(StatementListRequest),
    EntityGet(EntityGetRequest),
    EntityList(EntityListRequest),
    /// The caller's namespace name decides which entity types are declared.
    EntityTypeList(EntityTypeListRequest, String),
    /// Never `allow_create`: a space read does not mint an entity.
    EntityResolve(EntityResolveRequest),
    GraphFetch(GraphFetchRequest),
    RelationGet(RelationGetRequest),
    RelationListFrom(RelationListFromRequest),
    RelationListTo(RelationListToRequest),
    RelationTraverse(RelationTraverseRequest),
    SessionGet(SessionId),
    SessionList(SessionListRequest),
    MaterializeProcedural(MaterializeProceduralRequest),
    /// The caller's namespace name decides which namespaces are readable.
    SchemaGet(SchemaGetRequest, String),
    SchemaList(SchemaListRequest, String),
}

impl NativeSpaceRead {
    fn new(operation: SpaceRead) -> Self {
        Self {
            operation,
            list_settings: None,
        }
    }

    /// Prepare a memory point read for the effective caller.
    pub fn memory_get(
        caller: &RequestCaller,
        request: MemoryGetRequest,
    ) -> Result<AuthorizedMemoryGet, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_GET")?;
        Ok(AuthorizedMemoryGet(MemoryId::from_raw(request.memory_id)))
    }

    /// Prepare a session point read for the effective caller.
    pub fn session_get(
        caller: &RequestCaller,
        request: SessionGetRequest,
    ) -> Result<Self, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "SESSION_GET")?;
        Ok(Self::new(SpaceRead::SessionGet(SessionId(
            request.session_id,
        ))))
    }

    /// Authorize `body` for the effective caller: the RECALL permission and
    /// the caller's own namespace.
    ///
    /// # Errors
    /// The authorization refusal, or `InvalidRequest` for a request this
    /// type does not serve.
    pub fn prepare(caller: &RequestCaller, body: RequestBody) -> Result<Self, OpError> {
        authorize_native_request(caller, &body)?;
        let read = match body {
            RequestBody::MemoryList(request) => SpaceRead::MemoryList(request),
            RequestBody::MemorySpeakers(request) => SpaceRead::MemorySpeakers(request),
            RequestBody::StatementGet(request) => SpaceRead::StatementGet(request),
            RequestBody::StatementHistory(request) => SpaceRead::StatementHistory(request),
            RequestBody::StatementList(request) => SpaceRead::StatementList(request),
            RequestBody::EntityGet(request) => SpaceRead::EntityGet(request),
            RequestBody::EntityList(request) => SpaceRead::EntityList(request),
            RequestBody::EntityTypeList(request) => {
                SpaceRead::EntityTypeList(request, caller.namespace.clone())
            }
            RequestBody::EntityResolve(request) if !request.allow_create => {
                SpaceRead::EntityResolve(request)
            }
            RequestBody::GraphFetch(request) => SpaceRead::GraphFetch(request),
            RequestBody::RelationGet(request) => SpaceRead::RelationGet(request),
            RequestBody::RelationListFrom(request) => SpaceRead::RelationListFrom(request),
            RequestBody::RelationListTo(request) => SpaceRead::RelationListTo(request),
            RequestBody::RelationTraverse(request) => SpaceRead::RelationTraverse(request),
            RequestBody::SessionList(request) => SpaceRead::SessionList(request),
            RequestBody::MaterializeProcedural(request) => {
                SpaceRead::MaterializeProcedural(request)
            }
            RequestBody::SchemaGet(request) => {
                SpaceRead::SchemaGet(request, caller.namespace.clone())
            }
            RequestBody::SchemaList(request) => {
                SpaceRead::SchemaList(request, caller.namespace.clone())
            }
            _ => {
                return Err(OpError::InvalidRequest(
                    "a space read is a MEMORY_LIST or MEMORY_SPEAKERS, a STATEMENT_GET, \
                     _HISTORY or _LIST, an \
                     ENTITY_GET, _LIST or ENTITY_TYPE_LIST, an ENTITY_RESOLVE without \
                     allow_create, a GRAPH_FETCH, a RELATION_GET, _LIST_FROM, _LIST_TO or \
                     _TRAVERSE, a SESSION_LIST, a MATERIALIZE_PROCEDURAL, or a SCHEMA_GET or \
                     _LIST"
                        .into(),
                ))
            }
        };
        Ok(Self::new(read))
    }

    /// Authorize the typed similarity read before its resident generation is opened.
    pub fn memory_similar(
        caller: &RequestCaller,
        request: MemorySimilar,
    ) -> Result<AuthorizedMemorySimilar, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_SIMILAR")?;
        Ok(AuthorizedMemorySimilar(request))
    }

    /// Bind the list limits resolved at shard startup.
    #[must_use]
    pub fn with_memory_list_settings(mut self, settings: MemoryListSettings) -> Self {
        self.list_settings = Some(settings);
        self
    }

    /// The embedding tier this read continues with when its answer is a
    /// NotFound: present only for an ENTITY_RESOLVE under a type hint. Taken
    /// before [`Self::read`], which consumes the read.
    #[must_use]
    pub fn vector_resolve(&self) -> Option<EntityVectorResolve> {
        match &self.operation {
            SpaceRead::EntityResolve(request) => EntityVectorResolve::of(request.clone()),
            _ => None,
        }
    }

    /// Answer from one read transaction of the generation that owns `scope`.
    /// MEMORY_LIST and MEMORY_SPEAKERS verify the records owner against the
    /// pinned `generation`.
    /// `keys` holds the generation's name tags and opens every sealed text
    /// and name under its own subject's payload key.
    ///
    /// # Errors
    /// The read's refusal: NotFound for an absent or foreign statement,
    /// entity, relation or schema, InvalidRequest for a bad limit, cursor,
    /// filter, predicate, candidate name or procedural request, and Internal
    /// for a listed memory whose text does not open or an unreadable session
    /// registry. MEMORY_LIST returns NamespaceStorageUnavailable when the
    /// snapshot cannot establish ownership by the pinned generation.
    pub fn read(
        self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        generation: SpaceIdentity,
        keys: &dyn EntityKeys,
    ) -> Result<ResponseBody, OpError> {
        self.read_snapshot(txn, scope, generation, keys, |namespace, version| {
            namespace_schema_get(txn, namespace, version)
        })
    }

    /// Serves an exact-space read, resolving the namespace schema only when
    /// SCHEMA_GET finds no declaration in the generation.
    pub fn read_with_namespace_schema(
        self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        generation: SpaceIdentity,
        keys: &dyn EntityKeys,
        namespace_schema: impl FnOnce(&str, u32) -> Result<brain_protocol::SchemaGetResponse, OpError>,
    ) -> Result<ResponseBody, OpError> {
        self.read_snapshot(txn, scope, generation, keys, namespace_schema)
    }

    fn read_snapshot(
        self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        generation: SpaceIdentity,
        keys: &dyn EntityKeys,
        namespace_schema: impl FnOnce(&str, u32) -> Result<brain_protocol::SchemaGetResponse, OpError>,
    ) -> Result<ResponseBody, OpError> {
        Ok(match self.operation {
            SpaceRead::MemoryList(request) => ResponseBody::MemoryList(read_memory_list(
                txn,
                scope,
                generation,
                keys,
                request,
                self.list_settings,
            )?),
            SpaceRead::MemorySpeakers(request) => {
                require_snapshot_owner(txn, generation)?;
                ResponseBody::MemorySpeakers(memory_speakers_in(txn, scope, keys, request)?)
            }
            SpaceRead::StatementGet(request) => {
                ResponseBody::StatementGet(statement_get_in(txn, scope, keys, request)?)
            }
            SpaceRead::StatementHistory(request) => {
                ResponseBody::StatementHistory(statement_history_in(txn, scope, keys, request)?)
            }
            SpaceRead::StatementList(request) => {
                ResponseBody::StatementList(statement_list_in(txn, scope, keys, request)?)
            }
            SpaceRead::EntityGet(request) => {
                ResponseBody::EntityGet(entity_get_in(txn, scope, keys, request)?)
            }
            SpaceRead::EntityList(request) => {
                ResponseBody::EntityList(entity_list_in(txn, scope, keys, request)?)
            }
            SpaceRead::EntityTypeList(request, namespace) => {
                ResponseBody::EntityTypeList(entity_type_list_in(txn, scope, &namespace, request)?)
            }
            SpaceRead::EntityResolve(request) => {
                ResponseBody::EntityResolve(entity_resolve_in(txn, scope, keys, request)?)
            }
            SpaceRead::GraphFetch(request) => {
                ResponseBody::GraphFetch(graph_fetch_in(txn, scope, keys, request)?)
            }
            SpaceRead::RelationGet(request) => {
                ResponseBody::RelationGet(relation_get_in(txn, scope, keys, request)?)
            }
            SpaceRead::RelationListFrom(request) => {
                ResponseBody::RelationListFrom(relation_list_from_in(txn, scope, keys, request)?)
            }
            SpaceRead::RelationListTo(request) => {
                ResponseBody::RelationListTo(relation_list_to_in(txn, scope, keys, request)?)
            }
            SpaceRead::RelationTraverse(request) => ResponseBody::RelationTraverse(
                relation_traverse_in(txn, scope, keys, request, crate::clock::now_unix_nanos())?,
            ),
            SpaceRead::SessionGet(session) => {
                if generation.space() != scope.space() {
                    return Err(OpError::NamespaceStorageUnavailable {
                        detail: "session generation is outside the requested space".into(),
                    });
                }
                require_snapshot_owner(txn, generation)?;
                ResponseBody::SessionGet(session_get_in(txn, scope, session)?)
            }
            SpaceRead::SessionList(request) => {
                ResponseBody::SessionList(session_list_in(txn, scope, request)?)
            }
            SpaceRead::MaterializeProcedural(request) => {
                ResponseBody::MaterializeProcedural(materialize_procedural_in(txn, scope, request)?)
            }
            SpaceRead::SchemaGet(request, namespace) => ResponseBody::SchemaGet(schema_get_in(
                txn,
                scope,
                &namespace,
                request,
                namespace_schema,
            )?),
            SpaceRead::SchemaList(request, namespace) => {
                ResponseBody::SchemaList(schema_list_in(txn, scope, &namespace, request)?)
            }
        })
    }
}

fn read_memory_list(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    generation: SpaceIdentity,
    keys: &dyn SubjectDataKeys,
    request: MemoryListRequest,
    settings: Option<MemoryListSettings>,
) -> Result<brain_protocol::ops::memory::MemoryListResponseFrame, OpError> {
    require_snapshot_owner(txn, generation)?;
    let texts = TextReader::open(txn, Some(keys), scope)
        .map_err(|error| OpError::Internal(format!("text read: {error}")))?;
    let text_of = |row: &brain_metadata::tables::memory::MemoryMetadata| {
        texts
            .get_string_of_row(row)
            .map_err(|error| OpError::Internal(format!("text read: {error}")))
    };
    match settings {
        Some(settings) => {
            memory_list_with_settings(txn, scope, generation, keys, request, settings, text_of)
        }
        None => memory_list_in(txn, scope, generation, keys, request, text_of),
    }
}

fn require_snapshot_owner(
    txn: &redb::ReadTransaction,
    generation: SpaceIdentity,
) -> Result<(), OpError> {
    PublishedSpaceRecords::require_snapshot_owner(txn, generation).map_err(|error| {
        OpError::NamespaceStorageUnavailable {
            detail: error.to_string(),
        }
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[test]
fn memories_source_native_fill() {
    use brain_core::{MemoryKind, NamespaceId, SpaceId, TrustTier};
    use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
    use brain_metadata::recovery::memory::decode_sealed_payload;
    use brain_metadata::space_stats::initialize_empty_derived_stats;
    use brain_metadata::tables::entity_mention::fixture_entity_keys;
    use brain_metadata::tables::memory::{MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
    use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
    use brain_metadata::tables::memory_source::{seal_encode_source, MEMORY_SOURCE_TABLE};
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::MetadataDb;
    use brain_metadata::{RecordStamp, VersionWriter};
    use brain_protocol::ops::memory::MemorySourceWire;
    use brain_storage::NamespaceUuid;

    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let scope = RowScope::new(NamespaceId::from(7u32), SpaceId::from([7; 16]));
    let generation = SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        scope.space(),
        uuid::Uuid::from_bytes([2; 16]),
    )
    .unwrap();
    let keys = fixture_entity_keys();
    let attributed = MemoryId::pack(scope.namespace_id, 1, 1);
    let engine_originated = MemoryId::pack(scope.namespace_id, 2, 1);
    let source = MemorySourceWire {
        client_request_id: Some("request-42".to_owned().try_into().unwrap()),
        key_id: Some([3; 16]),
    };
    let sealed = seal_encode_source(Some(&keys), scope, attributed, None, &source).unwrap();
    let payload = decode_sealed_payload(&sealed).unwrap();

    let txn = db.write_txn().unwrap();
    let mut owner = [0; 64];
    owner[..16].copy_from_slice(generation.namespace().as_bytes());
    owner[16..32].copy_from_slice(generation.space().0.as_bytes());
    owner[32..48].copy_from_slice(generation.generation().as_bytes());
    txn.open_table(SPACE_RECORDS_OWNER_TABLE)
        .unwrap()
        .insert("generation", owner.as_slice())
        .unwrap();
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            &space_key(scope.namespace_id, scope.space_id_bytes),
            &SpaceMetadata::new(0, "source".into(), None),
        )
        .unwrap();
    initialize_empty_derived_stats(&txn, scope, generation).unwrap();
    brain_metadata::initialize_settlement(&txn).unwrap();
    {
        let stamp = RecordStamp::new(11, 1, 0);
        let mut writer = VersionWriter::open(&txn, scope).unwrap();
        let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
        for slot in 1..=10 {
            let id = MemoryId::pack(scope.namespace_id, slot, 1);
            let text = b"fixture memory";
            let row = MemoryMetadata::new_active(
                id,
                scope.namespace(),
                scope.space(),
                SessionId(1),
                slot,
                1,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                text.len() as u32,
                11,
            );
            let keying = MemoryKeying::of_row(scope, &row).unwrap();
            put_text_keyed(&txn, Some(&keys), &keying, id, text).unwrap();
            rows.insert(id.to_be_bytes(), &row).unwrap();
            MemoryVersion::publish(&mut writer, stamp, &row).unwrap();
        }
    }
    txn.open_table(MEMORY_SOURCE_TABLE)
        .unwrap()
        .insert(attributed.to_be_bytes(), &payload)
        .unwrap();
    txn.commit().unwrap();

    let caller = RequestCaller::from_scope(
        scope.space(),
        [0; 16],
        [0; 16],
        String::new(),
        brain_metadata::api_keys::bits::RECALL,
    );
    let get = |id: MemoryId| {
        let snapshot = db.read_txn().unwrap();
        NativeSpaceRead::memory_get(
            &caller,
            MemoryGetRequest {
                memory_id: id.raw(),
                act_as: None,
            },
        )
        .unwrap()
        .read(
            &snapshot,
            scope,
            generation,
            &keys,
            ReadClock::new(20, ForgetGrace::DEFAULT),
        )
    };
    let ResponseBody::MemoryGet(detail) = get(attributed).unwrap() else {
        panic!("expected MEMORY_GET response");
    };
    assert!(
        detail.memory.source == Some(source),
        "stored source must round-trip"
    );
    let ResponseBody::MemoryGet(detail) = get(engine_originated).unwrap() else {
        panic!("expected MEMORY_GET response");
    };
    assert!(
        detail.memory.source.is_none(),
        "engine memory has no attribution"
    );

    let txn = db.write_txn().unwrap();
    // An otherwise valid source seal cannot open for another memory.
    txn.open_table(MEMORY_SOURCE_TABLE)
        .unwrap()
        .insert(engine_originated.to_be_bytes(), &payload)
        .unwrap();
    txn.commit().unwrap();

    let Err(OpError::NamespaceStorageUnavailable { detail }) = get(engine_originated) else {
        panic!("expected a typed storage error for unreadable attribution");
    };
    assert_eq!(
        detail,
        format!(
            "memory {}: memory source: payload did not open",
            engine_originated.raw()
        )
    );
}
