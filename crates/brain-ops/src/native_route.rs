//! Classifies native requests by the state they can access.
//!
//! Memory requests require an effective space. Catalog requests address
//! namespace-wide state, and connection frames are answered at ingress.

use std::fmt;

use brain_core::SpaceId;
use brain_protocol::ops::memory::{
    MemoryHistoryRequest, MemoryRelatedRequest, MemorySupersedeRequest, ReextractRequest,
};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;
use brain_protocol::envelope::request::{
    EncodeRequest, GetCapabilitiesRequest, MemoryFeedbackRequest, MemoryInspectRequest,
    PlanRequest, QueryExplainRequest, ReasonRequest, RecallRequest, RequestBody, RestoreRequest,
    SessionCreateRequest, SessionDeleteRequest, SpaceCreateRequest, SpaceDeleteRequest,
    TxnAbortRequest, TxnBeginRequest, TxnCommitRequest,
};

/// The one routing decision for a native request, carrying the request to
/// the place that answers it.
#[derive(Clone, Debug, PartialEq)]
pub enum NativeRoute {
    /// The space owner answers the request, including creation of a new space.
    Owner(OwnerRequest),
    /// A FORGET, LINK or UNLINK buffered in the caller's exact transaction.
    Transaction(RequestBody),
    /// A request for namespace-wide catalog state.
    Catalog(RequestBody),
    /// A frame answered by the connection layer.
    Ingress,
    /// The request requires an effective space.
    SpaceRequired,
    /// The selected exact space does not support the operation.
    Refused(ExactSpaceRefusal),
}

/// A request the exact space owner answers, with the payload that owner
/// operation takes. Every owner request has exactly one owner operation.
#[derive(Clone, Debug, PartialEq)]
pub enum OwnerRequest {
    /// ENCODE: staged and committed in the caller's generation, or buffered
    /// in the transaction it names.
    Encode(EncodeRequest),
    /// RECALL: read from the caller's generation, or from its transaction's.
    Recall(RecallRequest),
    Plan(PlanRequest),
    Reason(ReasonRequest),
    /// MEMORY_INSPECT: one memory of the caller's generation.
    MemoryInspect(MemoryInspectRequest),
    MemoryGet(brain_protocol::MemoryGetRequest),
    MemorySimilar(brain_protocol::MemorySimilarRequest),
    SessionGet(brain_protocol::SessionGetRequest),
    /// MEMORY_FEEDBACK: counted in the caller's generation.
    MemoryFeedback(MemoryFeedbackRequest),
    /// QUERY_EXPLAIN: the caller's generation's retrieval plan.
    QueryExplain(QueryExplainRequest),
    /// SPACE_CREATE: publishes a new space's first generation.
    SpaceCreate(SpaceCreateRequest),
    /// SPACE_DELETE: retires the caller's generation.
    SpaceDelete(SpaceDeleteRequest),
    SpaceState(brain_protocol::ops::space_state::SpaceStateRequest),
    SpaceStatus(brain_protocol::ops::space_state::SpaceStatusRequest),
    ReceiptLookup(brain_protocol::ops::receipt_lookup::ReceiptLookupRequest),
    /// SESSION_DELETE of an exact space: forgets the session's memories in
    /// its generation.
    SessionCreate(SessionCreateRequest),
    SessionDelete(SessionDeleteRequest),
    /// GET_CAPABILITIES of an exact space: its schema namespaces are its own
    /// schema's.
    Capabilities(GetCapabilitiesRequest),
    /// TXN_BEGIN: opens a transaction on the caller's generation.
    TxnBegin(TxnBeginRequest),
    /// TXN_COMMIT: commits a transaction's buffered operations to its
    /// generation.
    TxnCommit(TxnCommitRequest),
    /// TXN_ABORT: discards a transaction's buffered operations.
    TxnAbort(TxnAbortRequest),
    /// FORGET, LINK or UNLINK outside a transaction, committed as a
    /// one-operation transaction of the caller's generation.
    SingleOperation(RequestBody),
    /// RESTORE: reactivates a soft-forgotten memory in the caller's generation.
    Restore(RestoreRequest),
    MemoryHistory(MemoryHistoryRequest),
    MemoryRelated(MemoryRelatedRequest),
    MemorySupersede(MemorySupersedeRequest),
    Reextract(ReextractRequest),
    /// STATEMENT_CREATE, committed as a claim of the caller's generation.
    Claim(RequestBody),
    /// ENTITY_CREATE or RELATION_CREATE, committed as a request-origin
    /// derivation of the caller's generation.
    Graph(RequestBody),
    /// A claim, entity or relation correction, committed as one edit of the
    /// caller's generation.
    Edit(RequestBody),
    /// SCHEMA_UPLOAD, VALIDATE, REPLACE or DROP of an exact space, which
    /// creates or checks the space's next schema version in its generation.
    Schema(RequestBody),
    /// A read of the caller's memories, claims, graph, sessions, procedural
    /// claims or schema, answered by one snapshot of its generation.
    Read(RequestBody),
}

impl NativeRoute {
    /// Authorize the original request before applying its scope and support rules.
    pub fn for_caller(body: RequestBody, caller: &RequestCaller) -> Result<Self, OpError> {
        authorize_native_request(caller, &body)?;
        Ok(Self::of(body, caller.space_id))
    }

    /// Classify every request, then require a space for memory and subscription operations.
    #[must_use]
    pub fn of(body: RequestBody, space: SpaceId) -> Self {
        use ExactSpaceRefusalReason as Reason;
        let refused = |operation, reason| Self::Refused(ExactSpaceRefusal { operation, reason });
        let owner = Self::Owner;
        let subscription = matches!(
            &body,
            RequestBody::Subscribe(_) | RequestBody::Unsubscribe(_)
        );
        let route = match body {
            RequestBody::Encode(request) => owner(OwnerRequest::Encode(request)),
            RequestBody::Recall(request) => owner(OwnerRequest::Recall(request)),
            RequestBody::MemoryInspect(request) => owner(OwnerRequest::MemoryInspect(request)),
            RequestBody::MemoryGet(request) => owner(OwnerRequest::MemoryGet(request)),
            RequestBody::MemorySimilar(request) => owner(OwnerRequest::MemorySimilar(request)),
            RequestBody::SessionGet(request) => owner(OwnerRequest::SessionGet(request)),
            RequestBody::MemoryFeedback(request) => owner(OwnerRequest::MemoryFeedback(request)),
            RequestBody::MemoryHistory(request) => owner(OwnerRequest::MemoryHistory(request)),
            RequestBody::MemoryRelated(request) => owner(OwnerRequest::MemoryRelated(request)),
            RequestBody::MemorySupersede(request) => owner(OwnerRequest::MemorySupersede(request)),
            RequestBody::Restore(request) => owner(OwnerRequest::Restore(request)),
            RequestBody::Reextract(request) => owner(OwnerRequest::Reextract(request)),
            RequestBody::QueryExplain(request) => owner(OwnerRequest::QueryExplain(request)),
            RequestBody::SpaceCreate(request) => owner(OwnerRequest::SpaceCreate(request)),
            RequestBody::SpaceDelete(request) => owner(OwnerRequest::SpaceDelete(request)),
            RequestBody::SpaceState(request) => owner(OwnerRequest::SpaceState(request)),
            RequestBody::SpaceStatus(request) => owner(OwnerRequest::SpaceStatus(request)),
            RequestBody::ReceiptLookup(request) => owner(OwnerRequest::ReceiptLookup(request)),
            RequestBody::TxnBegin(request) => owner(OwnerRequest::TxnBegin(request)),
            RequestBody::TxnCommit(request) => owner(OwnerRequest::TxnCommit(request)),
            RequestBody::TxnAbort(request) => owner(OwnerRequest::TxnAbort(request)),
            RequestBody::Forget(ref request) if request.txn_id.is_some() => Self::Transaction(body),
            RequestBody::Link(ref request) if request.txn_id.is_some() => Self::Transaction(body),
            RequestBody::Unlink(ref request) if request.txn_id.is_some() => Self::Transaction(body),
            RequestBody::Forget(_) | RequestBody::Link(_) | RequestBody::Unlink(_) => {
                owner(OwnerRequest::SingleOperation(body))
            }
            RequestBody::StatementCreate(_) => owner(OwnerRequest::Claim(body)),
            RequestBody::EntityCreate(_) | RequestBody::RelationCreate(_) => {
                owner(OwnerRequest::Graph(body))
            }
            RequestBody::StatementSupersede(_)
            | RequestBody::StatementTombstone(_)
            | RequestBody::StatementRetract(_)
            | RequestBody::StatementVoid(_)
            | RequestBody::StatementResolveConflict(_)
            | RequestBody::StatementRetier(_)
            | RequestBody::EntityUpdate(_)
            | RequestBody::EntityRename(_)
            | RequestBody::EntityMerge(_)
            | RequestBody::EntityUnmerge(_)
            | RequestBody::EntityTombstone(_)
            | RequestBody::RelationSupersede(_)
            | RequestBody::RelationTombstone(_) => owner(OwnerRequest::Edit(body)),
            RequestBody::EntityResolve(ref request) if request.allow_create => {
                Self::Refused(ExactSpaceRefusal {
                    operation: "ENTITY_RESOLVE",
                    reason: Reason::GraphEdit,
                })
            }
            RequestBody::EntityResolve(_)
            | RequestBody::MemoryList(_)
            | RequestBody::MemorySpeakers(_)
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
            | RequestBody::SchemaGet(_)
            | RequestBody::SchemaList(_)
            | RequestBody::SessionList(_)
            | RequestBody::MaterializeProcedural(_) => owner(OwnerRequest::Read(body)),
            RequestBody::SessionCreate(request) => owner(OwnerRequest::SessionCreate(request)),
            RequestBody::SessionDelete(request) => owner(OwnerRequest::SessionDelete(request)),
            RequestBody::GetCapabilities(request) => owner(OwnerRequest::Capabilities(request)),
            RequestBody::SchemaUpload(_)
            | RequestBody::SchemaValidate(_)
            | RequestBody::SchemaReplace(_)
            | RequestBody::SchemaDrop(_) => owner(OwnerRequest::Schema(body)),
            RequestBody::EncodeVectorDirect(_) => {
                refused("ENCODE_VECTOR_DIRECT", Reason::NamespaceStore)
            }
            RequestBody::Plan(request) => owner(OwnerRequest::Plan(request)),
            RequestBody::Reason(request) => owner(OwnerRequest::Reason(request)),
            RequestBody::QueryTrace(_) => refused("QUERY_TRACE", Reason::NoGenerationReader),
            RequestBody::AdminListMergeProposals(_) => {
                refused("ADMIN_LIST_MERGE_PROPOSALS", Reason::NoGenerationRecord)
            }
            RequestBody::AdminApproveMerge(_) => {
                refused("ADMIN_APPROVE_MERGE", Reason::NoGenerationRecord)
            }
            RequestBody::AdminRejectMerge(_) => {
                refused("ADMIN_REJECT_MERGE", Reason::NoGenerationRecord)
            }
            RequestBody::AdminListPendingContradictions(_) => refused(
                "ADMIN_LIST_PENDING_CONTRADICTIONS",
                Reason::NoGenerationRecord,
            ),
            RequestBody::Hello(_)
            | RequestBody::Auth(_)
            | RequestBody::Ping(_)
            | RequestBody::ClientPong(_)
            | RequestBody::Bye(_)
            | RequestBody::Subscribe(_)
            | RequestBody::Unsubscribe(_)
            | RequestBody::CancelStream(_) => Self::Ingress,
            RequestBody::ExtractorList(_)
            | RequestBody::SpaceList(_)
            | RequestBody::LlmCredentialPut(_)
            | RequestBody::LlmCredentialGet(_)
            | RequestBody::LlmCredentialDelete(_)
            | RequestBody::LlmCredentialVerify(_)
            | RequestBody::EmbedCredentialPut(_)
            | RequestBody::EmbedCredentialGet(_)
            | RequestBody::EmbedCredentialDelete(_) => Self::Catalog(body),
        };
        let requires_space = match &route {
            Self::Owner(OwnerRequest::SpaceCreate(_)) | Self::Catalog(_) => false,
            Self::Ingress => subscription,
            Self::Owner(_) | Self::Transaction(_) | Self::Refused(_) | Self::SpaceRequired => true,
        };
        if requires_space && space == SpaceId::NIL {
            Self::SpaceRequired
        } else {
            route
        }
    }
}

/// A request no exact generation answers, refused before any store is read
/// or written. On the wire it is `EXACT_SPACE_UNSUPPORTED`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactSpaceRefusal {
    operation: &'static str,
    reason: ExactSpaceRefusalReason,
}

impl ExactSpaceRefusal {
    /// Nonempty properties on RELATION_CREATE or RELATION_SUPERSEDE.
    #[must_use]
    pub fn relation_properties(operation: &'static str) -> Self {
        Self {
            operation,
            reason: ExactSpaceRefusalReason::RelationProperties,
        }
    }

    /// The refused operation's wire name.
    #[must_use]
    pub fn operation(&self) -> &'static str {
        self.operation
    }

    /// Why no exact generation answers it.
    #[must_use]
    pub fn reason(&self) -> ExactSpaceRefusalReason {
        self.reason
    }
}

/// Why an exact space refuses an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactSpaceRefusalReason {
    /// An ENTITY_RESOLVE that would mint an entity. A space's graph is
    /// written by extraction, ENTITY_CREATE and RELATION_CREATE.
    GraphEdit,
    /// Exact-space relation writes accept only empty properties.
    RelationProperties,
    /// Its effect lands in the namespace store and leaves the generation
    /// untouched while reporting success.
    NamespaceStore,
    /// It reads memories through an engine that only reads the namespace
    /// store; RECALL and QUERY_EXPLAIN read the generation.
    NoGenerationReader,
    /// The generation records no merge proposal or contradiction audit.
    NoGenerationRecord,
}

impl fmt::Display for ExactSpaceRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let detail = match self.reason {
            ExactSpaceRefusalReason::RelationProperties => {
                return write!(
                    f,
                    "{} properties are not supported on an exact space",
                    self.operation
                );
            }
            ExactSpaceRefusalReason::GraphEdit => {
                ": its graph is written by extraction, ENTITY_CREATE and RELATION_CREATE"
            }
            ExactSpaceRefusalReason::NamespaceStore => "",
            ExactSpaceRefusalReason::NoGenerationReader => {
                ": its memories are read through RECALL and QUERY_EXPLAIN"
            }
            ExactSpaceRefusalReason::NoGenerationRecord => {
                ": its generation records no merge proposals or contradiction audits"
            }
        };
        write!(
            f,
            "{} is not supported on an exact space{detail}",
            self.operation
        )
    }
}

#[cfg(test)]
mod tests;
