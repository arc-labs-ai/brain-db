//! Where a native request's memory and claim writes are committed, and the
//! one-operation form FORGET, LINK and UNLINK take outside a transaction.
//!
//! A memory of a created space lives in that space's exact generation. A
//! write that names one of its memories is committed there, or it is not
//! committed at all.

use brain_core::{EdgeKind, MemoryId, RequestId, SpaceId};
use brain_planner::{ForgetOp, ForgetOutcome, LinkOp, UnlinkOp};
use brain_protocol::envelope::request::{
    EdgeKindWire, ForgetMode, ForgetRequest, LinkRequest, RequestBody, UnlinkRequest,
};
use brain_protocol::envelope::response::{
    ForgetResponse, LinkResponse, ResponseBody, UnlinkResponse,
};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;
use crate::handlers::forget::{exact_forget_outcome, GenerationRows};
use crate::handlers::link::{
    exact_link_replaces_edge, exact_unlink_removes_edge, validate_unlink, validated_link_weight,
};
use crate::handlers::txn::{BufferedForget, BufferedLink, BufferedUnlink, TxnBufferOperation};
use crate::state::idempotency::{hash_forget_request, hash_link_request, hash_unlink_request};

/// The store that commits a native request's memory, claim or graph writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeMemoryWrite {
    /// ENCODE outside a transaction: the exact space owner stages and commits it.
    Encode,
    /// FORGET, LINK or UNLINK outside a transaction: the exact space owner
    /// commits it as a one-operation transaction.
    SingleOperation,
    /// STATEMENT_CREATE: the exact space owner commits it as a claim of the
    /// caller's generation, citing memories active in that generation.
    Claim,
    /// ENTITY_CREATE or RELATION_CREATE: the exact space owner commits it as a
    /// request-origin derivation of the caller's generation.
    Graph,
    /// STATEMENT_SUPERSEDE, TOMBSTONE, RETRACT, VOID, RESOLVE_CONFLICT or
    /// RETIER, ENTITY_UPDATE, RENAME, MERGE, UNMERGE or TOMBSTONE, or
    /// RELATION_SUPERSEDE or TOMBSTONE: the exact space owner commits it as
    /// one edit of the caller's generation.
    Edit,
    /// A graph edit no exact generation records: it is refused, never
    /// committed to the namespace store.
    Unsupported,
    /// An operation buffered in an open transaction; TXN_COMMIT commits it
    /// to the transaction's exact generation.
    Buffered,
    /// Served by the namespace store. Exact-generation reads do not see
    /// what it writes.
    NamespaceStore,
    /// Writes no memory.
    None,
}

impl NativeMemoryWrite {
    /// Every request kind has one answer; a new kind must choose its store.
    #[must_use]
    pub fn of(body: &RequestBody) -> Self {
        let single = |txn_id: Option<[u8; 16]>| {
            if txn_id.is_some() {
                Self::Buffered
            } else {
                Self::SingleOperation
            }
        };
        match body {
            RequestBody::Encode(request) => {
                if request.txn_id.is_some() {
                    Self::Buffered
                } else {
                    Self::Encode
                }
            }
            RequestBody::Forget(request) => single(request.txn_id),
            RequestBody::Link(request) => single(request.txn_id),
            RequestBody::Unlink(request) => single(request.txn_id),
            RequestBody::StatementCreate(_) => Self::Claim,
            RequestBody::StatementSupersede(_)
            | RequestBody::StatementTombstone(_)
            | RequestBody::StatementRetract(_)
            | RequestBody::StatementResolveConflict(_)
            | RequestBody::StatementVoid(_)
            | RequestBody::StatementRetier(_)
            | RequestBody::EntityUpdate(_)
            | RequestBody::EntityRename(_)
            | RequestBody::EntityMerge(_)
            | RequestBody::EntityUnmerge(_)
            | RequestBody::EntityTombstone(_)
            | RequestBody::RelationSupersede(_)
            | RequestBody::RelationTombstone(_) => Self::Edit,
            RequestBody::EntityCreate(_) | RequestBody::RelationCreate(_) => Self::Graph,
            RequestBody::MemoryFeedback(_) => Self::Unsupported,
            RequestBody::EntityResolve(request) => {
                if request.allow_create {
                    Self::Unsupported
                } else {
                    Self::None
                }
            }
            RequestBody::EncodeVectorDirect(_)
            | RequestBody::SessionDelete(_)
            | RequestBody::SpaceDelete(_) => Self::NamespaceStore,
            RequestBody::Hello(_)
            | RequestBody::Auth(_)
            | RequestBody::Recall(_)
            | RequestBody::Plan(_)
            | RequestBody::Reason(_)
            | RequestBody::MemoryList(_)
            | RequestBody::MemoryInspect(_)
            | RequestBody::GraphFetch(_)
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
            | RequestBody::EntityGet(_)
            | RequestBody::EntityList(_)
            | RequestBody::EntityTypeList(_)
            | RequestBody::StatementGet(_)
            | RequestBody::StatementHistory(_)
            | RequestBody::StatementList(_)
            | RequestBody::RelationGet(_)
            | RequestBody::RelationListFrom(_)
            | RequestBody::RelationListTo(_)
            | RequestBody::RelationTraverse(_)
            | RequestBody::SchemaUpload(_)
            | RequestBody::SchemaGet(_)
            | RequestBody::SchemaList(_)
            | RequestBody::SchemaValidate(_)
            | RequestBody::SchemaReplace(_)
            | RequestBody::SchemaDrop(_)
            | RequestBody::ExtractorList(_)
            | RequestBody::QueryExplain(_)
            | RequestBody::QueryTrace(_)
            | RequestBody::MaterializeProcedural(_)
            | RequestBody::SpaceCreate(_)
            | RequestBody::SpaceList(_)
            | RequestBody::SessionCreate(_)
            | RequestBody::SessionList(_)
            | RequestBody::LlmCredentialPut(_)
            | RequestBody::LlmCredentialGet(_)
            | RequestBody::LlmCredentialDelete(_)
            | RequestBody::LlmCredentialVerify(_)
            | RequestBody::EmbedCredentialPut(_)
            | RequestBody::EmbedCredentialGet(_)
            | RequestBody::EmbedCredentialDelete(_) => Self::None,
        }
    }
}

/// An authorized FORGET, LINK or UNLINK outside a transaction, bound to the
/// caller's space. Its request ID names the one transaction that commits it.
#[derive(Clone, Debug)]
pub struct NativeSingleOperation {
    request: SingleRequest,
    space: SpaceId,
    request_id: [u8; 16],
    request_hash: [u8; 32],
}

#[derive(Clone, Debug)]
enum SingleRequest {
    Forget {
        memory_id: MemoryId,
        mode: ForgetMode,
    },
    Link {
        source: MemoryId,
        target: MemoryId,
        kind: EdgeKind,
        weight: f32,
    },
    Unlink {
        source: MemoryId,
        target: MemoryId,
        kind: EdgeKind,
    },
}

/// The member one single operation adds to its transaction.
#[derive(Clone, Copy, Debug)]
pub struct SingleOperationMember(Member);

#[derive(Clone, Copy, Debug)]
enum Member {
    Forget(BufferedForget),
    Link(BufferedLink),
    Unlink(BufferedUnlink),
}

impl SingleOperationMember {
    #[must_use]
    pub fn operation(&self) -> TxnBufferOperation<'_> {
        match &self.0 {
            Member::Forget(forget) => TxnBufferOperation::Forget(forget),
            Member::Link(link) => TxnBufferOperation::Link(link),
            Member::Unlink(unlink) => TxnBufferOperation::Unlink(unlink),
        }
    }
}

/// What a single operation answers against the generation's current state,
/// and the member it commits. An operation that changes nothing commits
/// nothing.
#[derive(Debug)]
pub struct SingleOperationPreview {
    response: ResponseBody,
    member: Option<SingleOperationMember>,
}

impl SingleOperationPreview {
    #[must_use]
    pub fn into_parts(self) -> (ResponseBody, Option<SingleOperationMember>) {
        (self.response, self.member)
    }
}

const TRANSACTION_ID_CONTEXT: &str = "brain native single operation transaction id v1";
const NOOP_UNLINK_CONTEXT: &str = "brain native single operation no-op unlink v1";

impl NativeSingleOperation {
    /// Authorize `body` for the effective caller and validate its arguments.
    /// Refuses a request that carries a transaction ID or no request ID.
    pub fn prepare(caller: &RequestCaller, body: RequestBody) -> Result<Self, OpError> {
        authorize_native_request(caller, &body)?;
        let space = caller.space_id;
        let (request, request_id, request_hash) = match body {
            RequestBody::Forget(ForgetRequest {
                memory_id,
                mode,
                request_id,
                txn_id: None,
                ..
            }) => {
                let memory_id = MemoryId::from(memory_id);
                let hash = hash_forget_request(&ForgetOp {
                    request_id: RequestId::from(request_id),
                    memory_id,
                    mode,
                    space_id: space,
                });
                (SingleRequest::Forget { memory_id, mode }, request_id, hash)
            }
            RequestBody::Link(request) if request.txn_id.is_none() => {
                let weight = validated_link_weight(&request)?;
                let LinkRequest {
                    source,
                    target,
                    kind,
                    request_id,
                    ..
                } = request;
                let (source, target, kind) = (
                    MemoryId::from(source),
                    MemoryId::from(target),
                    EdgeKind::from(kind),
                );
                let hash = hash_link_request(&LinkOp {
                    request_id: RequestId::from(request_id),
                    source,
                    target,
                    kind,
                    weight,
                    space_id: space,
                });
                let request = SingleRequest::Link {
                    source,
                    target,
                    kind,
                    weight,
                };
                (request, request_id, hash)
            }
            RequestBody::Unlink(request) if request.txn_id.is_none() => {
                validate_unlink(&request)?;
                let UnlinkRequest {
                    source,
                    target,
                    kind,
                    request_id,
                    ..
                } = request;
                let (source, target, kind) = (
                    MemoryId::from(source),
                    MemoryId::from(target),
                    EdgeKind::from(kind),
                );
                let hash = hash_unlink_request(&UnlinkOp {
                    request_id: RequestId::from(request_id),
                    source,
                    target,
                    kind,
                    space_id: space,
                });
                let request = SingleRequest::Unlink {
                    source,
                    target,
                    kind,
                };
                (request, request_id, hash)
            }
            _ => {
                return Err(OpError::InvalidRequest(
                    "a single operation is a FORGET, LINK or UNLINK outside a transaction".into(),
                ))
            }
        };
        if request_id == [0; 16] {
            return Err(OpError::InvalidRequest("request_id must be set".into()));
        }
        Ok(Self {
            request,
            space,
            request_id,
            request_hash,
        })
    }

    /// The transaction that commits this request. One request ID names one
    /// transaction whatever the operation, so reusing a request ID for
    /// different inputs is a conflict. The ID is never nil.
    #[must_use]
    pub fn transaction_id(&self) -> brain_core::TxnId {
        let digest = blake3::derive_key(TRANSACTION_ID_CONTEXT, &self.request_id);
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&digest[..16]);
        bytes[6] = (bytes[6] & 0x0f) | 0x80;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        brain_core::TxnId(uuid::Uuid::from_bytes(bytes))
    }

    /// The member this request commits, stamped `at_unix_nanos`.
    #[must_use]
    pub fn member_at(&self, at_unix_nanos: u64) -> SingleOperationMember {
        self.build_member(at_unix_nanos, false)
    }

    /// The member an UNLINK that found no edge commits so its answer is
    /// durable: the same removal, marked in its request hash as having
    /// removed nothing. Only an UNLINK has one.
    #[must_use]
    pub fn noop_member_at(&self, at_unix_nanos: u64) -> Option<SingleOperationMember> {
        matches!(self.request, SingleRequest::Unlink { .. })
            .then(|| self.build_member(at_unix_nanos, true))
    }

    fn build_member(&self, at_unix_nanos: u64, noop: bool) -> SingleOperationMember {
        let (request_id, request_hash, space_id) = (self.request_id, self.request_hash, self.space);
        let unlink_hash = if noop {
            blake3::derive_key(NOOP_UNLINK_CONTEXT, &request_hash)
        } else {
            request_hash
        };
        SingleOperationMember(match self.request {
            SingleRequest::Forget { memory_id, mode } => Member::Forget(BufferedForget {
                memory_id,
                mode,
                request_id,
                request_hash,
                created_at_unix_nanos: at_unix_nanos,
                space_id,
            }),
            SingleRequest::Link {
                source,
                target,
                kind,
                weight,
            } => Member::Link(BufferedLink {
                source,
                target,
                kind,
                weight,
                request_id,
                request_hash,
                created_at_unix_nanos: at_unix_nanos,
                space_id,
            }),
            SingleRequest::Unlink {
                source,
                target,
                kind,
            } => Member::Unlink(BufferedUnlink {
                source,
                target,
                kind,
                request_id,
                request_hash: unlink_hash,
                created_at_unix_nanos: at_unix_nanos,
                space_id,
            }),
        })
    }

    /// Decide this request against one exact generation, stamping its member
    /// `at_unix_nanos`.
    ///
    /// FORGET of a live memory tombstones it; of a forgotten one answers
    /// `was_already_forgotten` and commits nothing; of a memory the
    /// generation does not hold (unknown, another space or namespace) is
    /// NotFound. LINK requires two live memories of the generation. UNLINK of
    /// an edge the generation does not hold answers `removed: false` and
    /// commits its no-op member, so a retry replays that answer.
    pub fn preview(
        &self,
        reader: &impl GenerationRows,
        at_unix_nanos: u64,
    ) -> Result<SingleOperationPreview, OpError> {
        let member = Some(self.member_at(at_unix_nanos));
        Ok(match self.request {
            SingleRequest::Forget { memory_id, mode } => {
                let (outcome, edges_removed) = exact_forget_outcome(reader, memory_id, mode)?;
                let was_already_forgotten = match outcome {
                    ForgetOutcome::Tombstoned => false,
                    ForgetOutcome::AlreadyTombstoned => true,
                    ForgetOutcome::MemoryNotFound => {
                        return Err(OpError::NotFound {
                            what: "memory",
                            detail: format!("FORGET memory {} not found", memory_id.raw()),
                        })
                    }
                };
                SingleOperationPreview {
                    response: ResponseBody::Forget(ForgetResponse {
                        memory_id: memory_id.raw(),
                        was_already_forgotten,
                        edges_removed,
                    }),
                    member: member.filter(|_| !was_already_forgotten),
                }
            }
            SingleRequest::Link {
                source,
                target,
                kind,
                weight,
            } => {
                let already_existed = exact_link_replaces_edge(reader, source, kind, target)?;
                SingleOperationPreview {
                    response: ResponseBody::Link(LinkResponse {
                        source: source.into(),
                        target: target.into(),
                        kind: EdgeKindWire::from(kind),
                        weight,
                        created_at_unix_nanos: at_unix_nanos,
                        already_existed,
                    }),
                    member,
                }
            }
            SingleRequest::Unlink {
                source,
                target,
                kind,
            } => {
                let removed = exact_unlink_removes_edge(reader, source, kind, target)?;
                SingleOperationPreview {
                    response: ResponseBody::Unlink(UnlinkResponse {
                        source: source.into(),
                        target: target.into(),
                        kind: EdgeKindWire::from(kind),
                        removed,
                    }),
                    member: if removed {
                        member
                    } else {
                        self.noop_member_at(at_unix_nanos)
                    },
                }
            }
        })
    }

    /// The answer to a retry of a request whose transaction already
    /// committed: the change it made, without counting its effects again.
    /// `noop` is true when the committed member is the no-op UNLINK.
    #[must_use]
    pub fn replay_response(&self, committed_at_unix_nanos: u64, noop: bool) -> ResponseBody {
        match self.request {
            SingleRequest::Forget { memory_id, .. } => ResponseBody::Forget(ForgetResponse {
                memory_id: memory_id.raw(),
                was_already_forgotten: false,
                edges_removed: 0,
            }),
            SingleRequest::Link {
                source,
                target,
                kind,
                weight,
            } => ResponseBody::Link(LinkResponse {
                source: source.into(),
                target: target.into(),
                kind: EdgeKindWire::from(kind),
                weight,
                created_at_unix_nanos: committed_at_unix_nanos,
                already_existed: false,
            }),
            SingleRequest::Unlink {
                source,
                target,
                kind,
            } => ResponseBody::Unlink(UnlinkResponse {
                source: source.into(),
                target: target.into(),
                kind: EdgeKindWire::from(kind),
                removed: !noop,
            }),
        }
    }
}

#[cfg(test)]
mod tests;
