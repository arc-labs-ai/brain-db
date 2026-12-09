//! Where the shard answers a native request.
//!
//! A created space keeps its memories, claims, graph and sessions in its own
//! exact generation; the namespace store holds none of them. A request whose
//! caller acts in an exact space is therefore answered by that space's owner,
//! buffered in a transaction that commits to that generation, served from
//! namespace-wide state that belongs to no space, or refused. It never reads
//! or writes the namespace store's rows for that space.
//!
//! A caller with no space (`SpaceId::NIL`) has no exact generation: every
//! request the owner does not answer goes to the namespace store.

use std::fmt;

use brain_core::SpaceId;
use brain_protocol::envelope::request::RequestBody;

/// The one routing decision for a native request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeRoute {
    /// The exact space owner answers it from the caller's generation, and
    /// refuses a caller with no space.
    Owner,
    /// A FORGET, LINK or UNLINK buffered in the caller's open transaction;
    /// TXN_COMMIT commits it to that transaction's generation.
    Transaction,
    /// Namespace-wide state that belongs to no space (extractors, the space
    /// registry, credentials), a connection-level frame, or a request of a
    /// caller with no space that only an exact space's owner would answer
    /// otherwise (sessions, procedural claims, capabilities, schema changes).
    Namespace,
    /// No exact generation records or answers it.
    Refused(ExactSpaceRefusal),
}

impl NativeRoute {
    /// Every request kind has one answer for an exact-space caller and one
    /// for a caller with no space; a new kind must choose both.
    #[must_use]
    pub fn of(body: &RequestBody, space: SpaceId) -> Self {
        use ExactSpaceRefusalReason as Reason;
        let exact = space != SpaceId::NIL;
        let in_exact_space = |operation: &'static str, reason: Reason| {
            if exact {
                Self::Refused(ExactSpaceRefusal { operation, reason })
            } else {
                Self::Namespace
            }
        };
        let refused = |operation: &'static str, reason: Reason| {
            Self::Refused(ExactSpaceRefusal { operation, reason })
        };
        let single = |txn_id: Option<[u8; 16]>| {
            if txn_id.is_some() {
                Self::Transaction
            } else {
                Self::Owner
            }
        };
        let exact_only = || {
            if exact {
                Self::Owner
            } else {
                Self::Namespace
            }
        };
        match body {
            RequestBody::Encode(_)
            | RequestBody::Recall(_)
            | RequestBody::MemoryInspect(_)
            | RequestBody::MemoryFeedback(_)
            | RequestBody::QueryExplain(_)
            | RequestBody::SpaceCreate(_)
            | RequestBody::SpaceDelete(_)
            | RequestBody::TxnBegin(_)
            | RequestBody::TxnCommit(_)
            | RequestBody::TxnAbort(_)
            | RequestBody::StatementCreate(_)
            | RequestBody::StatementSupersede(_)
            | RequestBody::StatementTombstone(_)
            | RequestBody::StatementRetract(_)
            | RequestBody::StatementVoid(_)
            | RequestBody::StatementResolveConflict(_)
            | RequestBody::StatementRetier(_)
            | RequestBody::EntityCreate(_)
            | RequestBody::EntityUpdate(_)
            | RequestBody::EntityRename(_)
            | RequestBody::EntityMerge(_)
            | RequestBody::EntityUnmerge(_)
            | RequestBody::EntityTombstone(_)
            | RequestBody::RelationCreate(_)
            | RequestBody::RelationSupersede(_)
            | RequestBody::RelationTombstone(_)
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
            | RequestBody::SchemaList(_) => Self::Owner,
            RequestBody::Forget(request) => single(request.txn_id),
            RequestBody::Link(request) => single(request.txn_id),
            RequestBody::Unlink(request) => single(request.txn_id),
            RequestBody::EntityResolve(request) => {
                if request.allow_create {
                    refused("ENTITY_RESOLVE", Reason::GraphEdit)
                } else {
                    Self::Owner
                }
            }
            RequestBody::SessionList(_)
            | RequestBody::MaterializeProcedural(_)
            | RequestBody::SessionDelete(_)
            | RequestBody::GetCapabilities(_)
            | RequestBody::SchemaUpload(_)
            | RequestBody::SchemaValidate(_)
            | RequestBody::SchemaReplace(_)
            | RequestBody::SchemaDrop(_) => exact_only(),
            RequestBody::EncodeVectorDirect(_) => {
                in_exact_space("ENCODE_VECTOR_DIRECT", Reason::NamespaceStore)
            }
            RequestBody::SessionCreate(_) => {
                in_exact_space("SESSION_CREATE", Reason::ImplicitSession)
            }
            RequestBody::Plan(_) => in_exact_space("PLAN", Reason::NoGenerationReader),
            RequestBody::Reason(_) => in_exact_space("REASON", Reason::NoGenerationReader),
            RequestBody::QueryTrace(_) => in_exact_space("QUERY_TRACE", Reason::NoGenerationReader),
            RequestBody::AdminListMergeProposals(_) => {
                in_exact_space("ADMIN_LIST_MERGE_PROPOSALS", Reason::NoGenerationRecord)
            }
            RequestBody::AdminApproveMerge(_) => {
                in_exact_space("ADMIN_APPROVE_MERGE", Reason::NoGenerationRecord)
            }
            RequestBody::AdminRejectMerge(_) => {
                in_exact_space("ADMIN_REJECT_MERGE", Reason::NoGenerationRecord)
            }
            RequestBody::AdminListPendingContradictions(_) => in_exact_space(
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
            | RequestBody::EmbedCredentialDelete(_) => Self::Namespace,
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
