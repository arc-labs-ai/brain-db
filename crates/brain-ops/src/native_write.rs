//! The one-operation form FORGET, LINK and UNLINK take outside a transaction.
//!
//! A memory of a created space lives in that space's exact generation. A
//! write that names one of its memories is committed there, or it is not
//! committed at all.

use brain_core::{EdgeKind, MemoryId, RequestId, SpaceId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::memory::restore_deadline;
use brain_planner::executor::ResidentSpaceRead;
use brain_planner::{ForgetOp, ForgetOutcome, LinkOp, UnlinkOp};
use brain_protocol::envelope::request::{
    EdgeKindWire, ForgetMode, ForgetRequest, LinkRequest, RequestBody, UnlinkRequest,
};
use brain_protocol::envelope::response::{
    ForgetResponse, LinkResponse, ResponseBody, UnlinkResponse,
};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;
use crate::handlers::forget::{exact_forget_outcome, stored_restore_until};
use crate::handlers::link::{
    exact_link_replaces_edge, exact_unlink_removes_edge, validate_unlink, validated_link_weight,
};
use crate::handlers::txn::{BufferedForget, BufferedLink, BufferedUnlink, TxnBufferOperation};
use crate::state::idempotency::{hash_forget_request, hash_link_request, hash_unlink_request};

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

const TRANSACTION_ID_CONTEXT: &str = "brain native single operation transaction id";
const NOOP_UNLINK_CONTEXT: &str = "brain native single operation no-op unlink";

impl NativeSingleOperation {
    /// Authorize `body` for the effective caller and validate its arguments.
    /// Refuses a request that carries a transaction ID or no request ID.
    pub fn prepare(caller: &RequestCaller, body: RequestBody) -> Result<Self, OpError> {
        authorize_native_request(caller, &body)?;
        let space = caller.space_id;
        let request_id = caller.operation_key()?;
        let (request, request_id, request_hash) = match body {
            RequestBody::Forget(ForgetRequest {
                memory_id,
                mode,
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
        reader: &ResidentSpaceRead,
        at_unix_nanos: u64,
        forget_grace: ForgetGrace,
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
                let restore_until = match (mode, was_already_forgotten) {
                    (ForgetMode::Hard, _) => None,
                    (ForgetMode::Soft, false) => {
                        Some(restore_deadline(at_unix_nanos, forget_grace.as_nanos()))
                    }
                    (ForgetMode::Soft, true) => {
                        stored_restore_until(reader, memory_id, forget_grace, at_unix_nanos)?
                    }
                };
                SingleOperationPreview {
                    response: ResponseBody::Forget(ForgetResponse {
                        memory_id: memory_id.raw(),
                        was_already_forgotten,
                        edges_removed,
                        restore_until,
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
    pub fn replay_response(
        &self,
        committed_at_unix_nanos: u64,
        noop: bool,
        forget_grace: ForgetGrace,
    ) -> ResponseBody {
        match self.request {
            SingleRequest::Forget { memory_id, mode } => ResponseBody::Forget(ForgetResponse {
                memory_id: memory_id.raw(),
                was_already_forgotten: false,
                edges_removed: 0,
                restore_until: (mode == ForgetMode::Soft)
                    .then(|| restore_deadline(committed_at_unix_nanos, forget_grace.as_nanos())),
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
