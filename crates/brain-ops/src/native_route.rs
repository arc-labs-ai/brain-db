//! Where the shard answers a native request.
//!
//! A created space keeps its memories, claims, graph, sessions and schema in
//! its own exact generation; the namespace store holds none of them. A
//! request whose caller acts in an exact space is therefore answered by that
//! space's owner, buffered in a transaction that commits to that generation,
//! served from namespace-wide state that belongs to no space, or refused. It
//! never reads or writes the namespace store's rows for that space.
//!
//! A caller with no space (`SpaceId::NIL`) has no exact generation. Memory,
//! claim and graph writes and corrections, feedback, generation reads, schema
//! reads, ENCODE, RECALL and the transaction verbs still go to the owner, which
//! refuses that caller. Sessions, procedural claims, capabilities, schema
//! changes and every request an exact space refuses go to the namespace
//! store for that caller.

use std::fmt;

use brain_core::SpaceId;
use brain_protocol::envelope::request::{
    EncodeRequest, GetCapabilitiesRequest, MemoryFeedbackRequest, MemoryInspectRequest,
    QueryExplainRequest, RecallRequest, RequestBody, SessionDeleteRequest, SpaceCreateRequest,
    SpaceDeleteRequest, TxnAbortRequest, TxnBeginRequest, TxnCommitRequest,
};

/// The one routing decision for a native request, carrying the request to
/// the place that answers it.
#[derive(Clone, Debug, PartialEq)]
pub enum NativeRoute {
    /// The exact space owner answers it in the caller's generation, and
    /// refuses a caller with no space.
    Owner(OwnerRequest),
    /// A FORGET, LINK or UNLINK buffered in the caller's open transaction;
    /// TXN_COMMIT commits it to that transaction's generation.
    Transaction(RequestBody),
    /// Namespace-wide state that belongs to no space (extractors, the space
    /// registry, credentials) or a connection-level frame, for every caller.
    /// For a caller with no space also SESSION_LIST, SESSION_DELETE,
    /// MATERIALIZE_PROCEDURAL, GET_CAPABILITIES, the schema changes and every
    /// request an exact space refuses; the namespace store answers them.
    Namespace(RequestBody),
    /// No exact generation records or answers it; refused before any store
    /// is read or written.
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
    /// MEMORY_INSPECT: one memory of the caller's generation.
    MemoryInspect(MemoryInspectRequest),
    /// MEMORY_FEEDBACK: counted in the caller's generation.
    MemoryFeedback(MemoryFeedbackRequest),
    /// QUERY_EXPLAIN: the caller's generation's retrieval plan.
    QueryExplain(QueryExplainRequest),
    /// SPACE_CREATE: publishes a new space's first generation.
    SpaceCreate(SpaceCreateRequest),
    /// SPACE_DELETE: retires the caller's generation.
    SpaceDelete(SpaceDeleteRequest),
    /// SESSION_DELETE of an exact space: forgets the session's memories in
    /// its generation.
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
    /// Every request kind has one answer for an exact-space caller and one
    /// for a caller with no space; a new kind must choose both.
    #[must_use]
    pub fn of(body: RequestBody, space: SpaceId) -> Self {
        use ExactSpaceRefusalReason as Reason;
        let exact = space != SpaceId::NIL;
        let in_exact_space = |body: RequestBody, operation: &'static str, reason: Reason| {
            if exact {
                Self::Refused(ExactSpaceRefusal { operation, reason })
            } else {
                Self::Namespace(body)
            }
        };
        let owner = Self::Owner;
        match body {
            RequestBody::Encode(request) => owner(OwnerRequest::Encode(request)),
            RequestBody::Recall(request) => owner(OwnerRequest::Recall(request)),
            RequestBody::MemoryInspect(request) => owner(OwnerRequest::MemoryInspect(request)),
            RequestBody::MemoryFeedback(request) => owner(OwnerRequest::MemoryFeedback(request)),
            RequestBody::QueryExplain(request) => owner(OwnerRequest::QueryExplain(request)),
            RequestBody::SpaceCreate(request) => owner(OwnerRequest::SpaceCreate(request)),
            RequestBody::SpaceDelete(request) => owner(OwnerRequest::SpaceDelete(request)),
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
            RequestBody::EntityResolve(ref request) if request.allow_create && exact => {
                Self::Refused(ExactSpaceRefusal {
                    operation: "ENTITY_RESOLVE",
                    reason: Reason::GraphEdit,
                })
            }
            RequestBody::EntityResolve(_)
            | RequestBody::MemoryList(_)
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
            | RequestBody::SchemaList(_) => owner(OwnerRequest::Read(body)),
            RequestBody::SessionList(_) | RequestBody::MaterializeProcedural(_) if exact => {
                owner(OwnerRequest::Read(body))
            }
            RequestBody::SessionDelete(request) if exact => {
                owner(OwnerRequest::SessionDelete(request))
            }
            RequestBody::GetCapabilities(request) if exact => {
                owner(OwnerRequest::Capabilities(request))
            }
            RequestBody::SchemaUpload(_)
            | RequestBody::SchemaValidate(_)
            | RequestBody::SchemaReplace(_)
            | RequestBody::SchemaDrop(_)
                if exact =>
            {
                owner(OwnerRequest::Schema(body))
            }
            RequestBody::SessionList(_)
            | RequestBody::MaterializeProcedural(_)
            | RequestBody::SessionDelete(_)
            | RequestBody::GetCapabilities(_)
            | RequestBody::SchemaUpload(_)
            | RequestBody::SchemaValidate(_)
            | RequestBody::SchemaReplace(_)
            | RequestBody::SchemaDrop(_) => Self::Namespace(body),
            RequestBody::EncodeVectorDirect(_) => {
                in_exact_space(body, "ENCODE_VECTOR_DIRECT", Reason::NamespaceStore)
            }
            RequestBody::SessionCreate(_) => {
                in_exact_space(body, "SESSION_CREATE", Reason::ImplicitSession)
            }
            RequestBody::Plan(_) => in_exact_space(body, "PLAN", Reason::NoGenerationReader),
            RequestBody::Reason(_) => in_exact_space(body, "REASON", Reason::NoGenerationReader),
            RequestBody::QueryTrace(_) => {
                in_exact_space(body, "QUERY_TRACE", Reason::NoGenerationReader)
            }
            RequestBody::AdminListMergeProposals(_) => in_exact_space(
                body,
                "ADMIN_LIST_MERGE_PROPOSALS",
                Reason::NoGenerationRecord,
            ),
            RequestBody::AdminApproveMerge(_) => {
                in_exact_space(body, "ADMIN_APPROVE_MERGE", Reason::NoGenerationRecord)
            }
            RequestBody::AdminRejectMerge(_) => {
                in_exact_space(body, "ADMIN_REJECT_MERGE", Reason::NoGenerationRecord)
            }
            RequestBody::AdminListPendingContradictions(_) => in_exact_space(
                body,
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
            | RequestBody::CancelStream(_)
            | RequestBody::ExtractorList(_)
            | RequestBody::SpaceList(_)
            | RequestBody::LlmCredentialPut(_)
            | RequestBody::LlmCredentialGet(_)
            | RequestBody::LlmCredentialDelete(_)
            | RequestBody::LlmCredentialVerify(_)
            | RequestBody::EmbedCredentialPut(_)
            | RequestBody::EmbedCredentialGet(_)
            | RequestBody::EmbedCredentialDelete(_) => Self::Namespace(body),
        }
    }
}

/// A request no exact generation answers, refused before any store is read
/// or written. On the wire it is `INVALID_REQUEST` with the message
/// `<OPERATION> is not supported on an exact space[: <reason>]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactSpaceRefusal {
    operation: &'static str,
    reason: ExactSpaceRefusalReason,
}

impl ExactSpaceRefusal {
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
    /// Its effect lands in the namespace store and leaves the generation
    /// untouched while reporting success.
    NamespaceStore,
    /// It reads memories through an engine that only reads the namespace
    /// store; RECALL and QUERY_EXPLAIN read the generation.
    NoGenerationReader,
    /// A space's sessions are created by the first ENCODE that names them.
    ImplicitSession,
    /// The generation records no merge proposal or contradiction audit.
    NoGenerationRecord,
}

impl fmt::Display for ExactSpaceRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is not supported on an exact space", self.operation)?;
        match self.reason {
            ExactSpaceRefusalReason::GraphEdit => f.write_str(
                ": its graph is written by extraction, ENTITY_CREATE and RELATION_CREATE",
            ),
            ExactSpaceRefusalReason::NamespaceStore => Ok(()),
            ExactSpaceRefusalReason::NoGenerationReader => {
                f.write_str(": its memories are read through RECALL and QUERY_EXPLAIN")
            }
            ExactSpaceRefusalReason::ImplicitSession => {
                f.write_str(": its sessions are created by the first ENCODE that names them")
            }
            ExactSpaceRefusalReason::NoGenerationRecord => {
                f.write_str(": its generation records no merge proposals or contradiction audits")
            }
        }
    }
}

#[cfg(test)]
mod tests;
