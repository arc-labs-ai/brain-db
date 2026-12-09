//! Where a native read of the caller's memories, claims, typed graph and
//! sessions is answered.
//!
//! A memory, claim, entity, relation or session of a created space lives in
//! that space's exact generation, so the caller's generation answers
//! MEMORY_LIST, every STATEMENT_GET, _HISTORY and _LIST, ENTITY_GET, _LIST and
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

use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::{RowScope, TextReader};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EntityGetRequest, EntityListRequest, EntityResolveRequest, EntityTypeListRequest,
    GraphFetchRequest, MaterializeProceduralRequest, MemoryListRequest, RelationGetRequest,
    RelationListFromRequest, RelationListToRequest, RelationTraverseRequest, SchemaGetRequest,
    SchemaListRequest, SessionListRequest, StatementGetRequest, StatementHistoryRequest,
    StatementListRequest,
};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;
use crate::handlers::entity::{
    entity_get_in, entity_list_in, entity_resolve_in, entity_type_list_in, EntityVectorResolve,
};
use crate::handlers::graph_fetch::graph_fetch_in;
use crate::handlers::memory_list::memory_list_in;
use crate::handlers::procedural::materialize_procedural_in;
use crate::handlers::relation::{
    relation_get_in, relation_list_from_in, relation_list_to_in, relation_traverse_in,
};
use crate::handlers::schema::{schema_get_in, schema_list_in};
use crate::handlers::session::session_list_in;
use crate::handlers::statement::{statement_get_in, statement_history_in, statement_list_in};

/// An authorized read of the caller's memories, claims, typed graph,
/// sessions or schema.
#[derive(Clone, Debug)]
pub struct NativeSpaceRead(SpaceRead);

#[derive(Clone, Debug)]
enum SpaceRead {
    MemoryList(MemoryListRequest),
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
    SessionList(SessionListRequest),
    MaterializeProcedural(MaterializeProceduralRequest),
    /// The caller's namespace name decides which namespaces are readable.
    SchemaGet(SchemaGetRequest, String),
    SchemaList(SchemaListRequest, String),
}

impl NativeSpaceRead {
    /// Whether the caller's exact generation answers `body`. Every request
    /// kind has one answer; a new kind must choose.
    #[must_use]
    pub fn serves(body: &RequestBody) -> bool {
        match body {
            RequestBody::MemoryList(_)
            | RequestBody::StatementGet(_)
            | RequestBody::StatementHistory(_)
            | RequestBody::StatementList(_)
            | RequestBody::EntityGet(_)
            | RequestBody::EntityList(_)
            | RequestBody::EntityTypeList(_)
            | RequestBody::GraphFetch(_)
            | RequestBody::RelationGet(_)
            | RequestBody::RelationListFrom(_)
            | RequestBody::RelationListTo(_)
            | RequestBody::RelationTraverse(_)
            | RequestBody::SessionList(_)
            | RequestBody::MaterializeProcedural(_)
            | RequestBody::SchemaGet(_)
            | RequestBody::SchemaList(_) => true,
            RequestBody::EntityResolve(request) => !request.allow_create,
            RequestBody::Hello(_)
            | RequestBody::Auth(_)
            | RequestBody::Encode(_)
            | RequestBody::EncodeVectorDirect(_)
            | RequestBody::Recall(_)
            | RequestBody::Plan(_)
            | RequestBody::Reason(_)
            | RequestBody::Forget(_)
            | RequestBody::Link(_)
            | RequestBody::Unlink(_)
            | RequestBody::MemoryInspect(_)
            | RequestBody::MemoryFeedback(_)
            | RequestBody::Subscribe(_)
            | RequestBody::Unsubscribe(_)
            | RequestBody::GetCapabilities(_)
            | RequestBody::TxnBegin(_)
            | RequestBody::TxnCommit(_)
            | RequestBody::TxnAbort(_)
            | RequestBody::CancelStream(_)
            | RequestBody::Ping(_)
            | RequestBody::ClientPong(_)
            | RequestBody::Bye(_)
            | RequestBody::AdminListMergeProposals(_)
            | RequestBody::AdminApproveMerge(_)
            | RequestBody::AdminRejectMerge(_)
            | RequestBody::AdminListPendingContradictions(_)
            | RequestBody::EntityCreate(_)
            | RequestBody::EntityUpdate(_)
            | RequestBody::EntityRename(_)
            | RequestBody::EntityMerge(_)
            | RequestBody::EntityUnmerge(_)
            | RequestBody::EntityTombstone(_)
            | RequestBody::StatementCreate(_)
            | RequestBody::StatementSupersede(_)
            | RequestBody::StatementTombstone(_)
            | RequestBody::StatementRetract(_)
            | RequestBody::StatementResolveConflict(_)
            | RequestBody::StatementVoid(_)
            | RequestBody::StatementRetier(_)
            | RequestBody::RelationCreate(_)
            | RequestBody::RelationSupersede(_)
            | RequestBody::RelationTombstone(_)
            | RequestBody::SchemaUpload(_)
            | RequestBody::SchemaValidate(_)
            | RequestBody::SchemaReplace(_)
            | RequestBody::SchemaDrop(_)
            | RequestBody::ExtractorList(_)
            | RequestBody::QueryExplain(_)
            | RequestBody::QueryTrace(_)
            | RequestBody::SpaceCreate(_)
            | RequestBody::SpaceList(_)
            | RequestBody::SpaceDelete(_)
            | RequestBody::SessionCreate(_)
            | RequestBody::SessionDelete(_)
            | RequestBody::LlmCredentialPut(_)
            | RequestBody::LlmCredentialGet(_)
            | RequestBody::LlmCredentialDelete(_)
            | RequestBody::LlmCredentialVerify(_)
            | RequestBody::EmbedCredentialPut(_)
            | RequestBody::EmbedCredentialGet(_)
            | RequestBody::EmbedCredentialDelete(_) => false,
        }
    }

    /// Authorize `body` for the effective caller: the RECALL permission and
    /// the caller's own namespace.
    ///
    /// # Errors
    /// The authorization refusal, or `InvalidRequest` for a request this
    /// type does not serve.
    pub fn prepare(caller: &RequestCaller, body: RequestBody) -> Result<Self, OpError> {
        authorize_native_request(caller, &body)?;
        Ok(Self(match body {
            RequestBody::MemoryList(request) => SpaceRead::MemoryList(request),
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
                    "a space read is a MEMORY_LIST, a STATEMENT_GET, _HISTORY or _LIST, an \
                     ENTITY_GET, _LIST or ENTITY_TYPE_LIST, an ENTITY_RESOLVE without \
                     allow_create, a GRAPH_FETCH, a RELATION_GET, _LIST_FROM, _LIST_TO or \
                     _TRAVERSE, a SESSION_LIST, a MATERIALIZE_PROCEDURAL, or a SCHEMA_GET or \
                     _LIST"
                        .into(),
                ))
            }
        }))
    }

    /// The embedding tier this read continues with when its answer is a
    /// NotFound: present only for an ENTITY_RESOLVE under a type hint. Taken
    /// before [`Self::read`], which consumes the read.
    #[must_use]
    pub fn vector_resolve(&self) -> Option<EntityVectorResolve> {
        match &self.0 {
            SpaceRead::EntityResolve(request) => EntityVectorResolve::of(request.clone()),
            _ => None,
        }
    }

    /// Answer from one read transaction of the generation that owns `scope`.
    /// `keys` holds the generation's name tags and opens every sealed text
    /// and name under its own subject's payload key.
    ///
    /// # Errors
    /// The read's refusal: NotFound for an absent or foreign statement,
    /// entity, relation or schema, InvalidRequest for a bad limit, cursor,
    /// filter, predicate, candidate name or procedural request, and Internal
    /// for a listed memory whose text does not open or an unreadable session
    /// registry.
    pub fn read(
        self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        keys: &dyn EntityKeys,
    ) -> Result<ResponseBody, OpError> {
        Ok(match self.0 {
            SpaceRead::MemoryList(request) => {
                // A text that exists and does not open refuses: an erased
                // subject's memory is never listed as present and empty.
                let texts = TextReader::open(txn, Some(keys), scope)
                    .map_err(|e| OpError::Internal(format!("text read: {e}")))?;
                ResponseBody::MemoryList(memory_list_in(txn, scope, request, |row| {
                    texts
                        .get_string_of_row(row)
                        .map_err(|e| OpError::Internal(format!("text read: {e}")))
                })?)
            }
            SpaceRead::StatementGet(request) => {
                ResponseBody::StatementGet(statement_get_in(txn, scope, request)?)
            }
            SpaceRead::StatementHistory(request) => {
                ResponseBody::StatementHistory(statement_history_in(txn, scope, request)?)
            }
            SpaceRead::StatementList(request) => {
                ResponseBody::StatementList(statement_list_in(txn, scope, request)?)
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
            SpaceRead::RelationTraverse(request) => {
                ResponseBody::RelationTraverse(relation_traverse_in(txn, scope, keys, request)?)
            }
            SpaceRead::SessionList(request) => {
                ResponseBody::SessionList(session_list_in(txn, scope, request)?)
            }
            SpaceRead::MaterializeProcedural(request) => {
                ResponseBody::MaterializeProcedural(materialize_procedural_in(txn, scope, request)?)
            }
            SpaceRead::SchemaGet(request, namespace) => {
                ResponseBody::SchemaGet(schema_get_in(txn, scope, &namespace, request)?)
            }
            SpaceRead::SchemaList(request, namespace) => {
                ResponseBody::SchemaList(schema_list_in(txn, scope, &namespace, request)?)
            }
        })
    }
}

#[cfg(test)]
mod tests;
