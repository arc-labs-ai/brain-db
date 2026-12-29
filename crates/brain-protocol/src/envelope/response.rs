//! Response-frame payload codecs.
//!
//! One variant of [`ResponseBody`] per client-bound opcode. Mirrors
//! `crate::request` exactly: CBOR-encoded structs for the structured
//! fields, raw vector blobs (where applicable) appended at the
//! [`crate::Frame`] layer.
//!
//! ## Streaming
//!
//! Several opcodes stream multiple response frames over a single stream
//! (`RECALL_RESP`, `PLAN_RESP`, `REASON_RESP`, `SUBSCRIBE_EVENT`). Each
//! emitted frame is one variant payload; the *last* frame of a stream
//! sets the header's `EOS` flag and the body's `is_final = true`.
//! [`ResponseBody::is_final`] surfaces the body-side signal so a
//! Frame-layer dispatcher can cross-check against the header.
//!
//! ## ERROR-frame mirror enums
//!
//! The ERROR body ties to `ErrorCode` / `ErrorCategory`. Those enums
//! live in [`crate::error`] and are intentionally `#[non_exhaustive]`
//! with typed wire classifications.

use crate::cbor::{from_cbor_bytes, write_cbor};
use crate::codec::frame::Frame;
use crate::codec::opcode::Opcode;
use crate::connection::handshake::{AuthOkPayload, WelcomePayload};
use crate::envelope::ResponseEnvelope;
use crate::error::ProtocolError;

// ---------------------------------------------------------------------------
// Helper enums shared by multiple response bodies.
// ---------------------------------------------------------------------------

// Per-op-family response payload structs live under `crate::ops`,
// `crate::connection`, `crate::schema`, `crate::shared`, and
// `crate::envelope::error`. Re-exported here so external callers continue
// to address them as `brain_protocol::envelope::response::EncodeResponse`
// etc.
pub use crate::connection::stream::{CancelStreamAck, PongResponse, ServerPingResponse};
pub use crate::envelope::error::{ErrorDetails, ErrorResponse};
pub use crate::ops::admin::*;
pub use crate::ops::capabilities::*;
pub use crate::ops::embed_credential::*;
pub use crate::ops::entity::*;
pub use crate::ops::extractor::*;
pub use crate::ops::graph::*;
pub use crate::ops::llm_credential::*;
pub use crate::ops::memory::*;
pub use crate::ops::procedural::*;
pub use crate::ops::query::*;
pub use crate::ops::receipt_lookup::ReceiptLookupResponse;
pub use crate::ops::relation::*;
pub use crate::ops::session::*;
pub use crate::ops::space::*;
pub use crate::ops::space_state::{SpaceStateResponse, SpaceStatusResponse};
pub use crate::ops::statement::*;
pub use crate::ops::subscribe::*;
pub use crate::ops::txn::*;
pub use crate::schema::ops::*;
pub use crate::shared::enums::*;
pub use crate::shared::primitives::*;

/// One variant per client-bound opcode. Mirrors
/// [`crate::envelope::request::RequestBody`]; raw vector blobs (where applicable)
/// live in the trailing section of [`crate::Frame::payload`] and are
/// not part of the CBOR-encoded bytes this module produces.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseBody {
    /// Server reply to HELLO (connection-level, stream 0).
    Welcome(WelcomePayload),
    /// Server confirmation of authentication.
    AuthOk(AuthOkPayload),
    Encode(EncodeResponse),
    /// Reply to `ENCODE_VECTOR_DIRECT_REQ`. Carries the same payload
    /// shape as a regular `EncodeResponse`; the separate wire opcode
    /// (`0x00AA`) lets clients tell the two paths apart and lets the
    /// clients route by opcode without inspecting the body.
    EncodeVectorDirect(EncodeResponse),
    Recall(RecallResponseFrame),
    Plan(PlanResponseFrame),
    Reason(ReasonResponseFrame),
    Forget(ForgetResponse),
    Link(LinkResponse),
    Unlink(UnlinkResponse),
    /// Single-frame enumeration page.
    MemoryList(MemoryListResponseFrame),
    MemoryInspect(Box<MemoryInspectResponse>),
    MemoryGet(MemoryGetResponse),
    MemorySimilar(MemorySimilarResponse),
    MemorySpeakers(MemorySpeakersResponse),
    MemoryHistory(MemoryHistoryResponse),
    MemoryRelated(MemoryRelatedResponse),
    MemorySupersede(MemorySupersedeResponse),
    Restore(RestoreResponse),
    Reextract(ReextractResponse),
    MemoryFeedback(MemoryFeedbackResponse),
    /// Single-frame typed-graph export page. Nodes and edges may repeat across pages.
    GraphFetch(GraphFetchResponseFrame),
    SubscribeEvent(SubscriptionEvent),
    Unsubscribe(UnsubscribeResponse),
    GetCapabilities(GetCapabilitiesResponse),
    TxnBegin(TxnBeginResponse),
    TxnCommit(TxnCommitResponse),
    TxnAbort(TxnAbortResponse),
    CancelStreamAck(CancelStreamAck),
    Pong(PongResponse),
    ServerPing(ServerPingResponse),
    AdminListMergeProposals(AdminListMergeProposalsResponse),
    AdminApproveMerge(AdminApproveMergeResponse),
    AdminRejectMerge(AdminRejectMergeResponse),
    AdminListPendingContradictions(AdminListPendingContradictionsResponse),

    // Typed-graph namespace.
    EntityCreate(EntityCreateResponse),
    EntityGet(EntityGetResponse),
    EntityUpdate(EntityUpdateResponse),
    EntityRename(EntityRenameResponse),
    EntityMerge(EntityMergeResponse),
    EntityUnmerge(EntityUnmergeResponse),
    EntityResolve(EntityResolveResponse),
    /// Streaming response — per-item or tail. Wire opcode is the same
    /// (`0x01B7`); the body's `is_final()` discriminates.
    EntityList(EntityListResponseFrame),
    EntityTypeList(EntityTypeListResponseFrame),
    EntityTombstone(EntityTombstoneResponse),

    // Statement ops.
    StatementCreate(StatementCreateResponse),
    StatementGet(StatementGetResponse),
    StatementSupersede(StatementSupersedeResponse),
    StatementTombstone(StatementTombstoneResponse),
    StatementRetract(StatementRetractResponse),
    /// Single-frame snapshot.
    StatementHistory(StatementHistoryResponseFrame),
    /// Single-frame snapshot.
    StatementList(StatementListResponseFrame),
    StatementResolveConflict(StatementResolveConflictResponse),
    StatementVoid(StatementVoidResponse),
    StatementRetier(StatementRetierResponse),

    // Relation ops.
    RelationCreate(RelationCreateResponse),
    RelationGet(RelationGetResponse),
    RelationSupersede(RelationSupersedeResponse),
    RelationTombstone(RelationTombstoneResponse),
    /// Single-frame snapshot.
    RelationListFrom(RelationListFromResponseFrame),
    /// Single-frame snapshot.
    RelationListTo(RelationListToResponseFrame),
    /// Single-frame snapshot.
    RelationTraverse(RelationTraverseResponseFrame),

    // Schema ops.
    SchemaUpload(SchemaUploadResponse),
    SchemaGet(SchemaGetResponse),
    /// Single-frame snapshot.
    SchemaList(SchemaListResponseFrame),
    SchemaValidate(SchemaValidateResponse),
    SchemaReplace(SchemaReplaceResponse),
    SchemaDrop(SchemaDropResponse),

    // Extractor introspection (read-only).
    /// Single-frame snapshot.
    ExtractorList(ExtractorListResponseFrame),

    // Retrieval query ops.
    QueryExplain(QueryExplainResponse),
    QueryTrace(QueryTraceResponse),

    // Procedural-memory materialization. Carries the rendered system
    // block plus the statement ids that contributed.
    MaterializeProcedural(MaterializeProceduralResponse),

    // Space & session registry.
    SpaceCreate(SpaceCreateResponse),
    SpaceList(SpaceListResponse),
    ReceiptLookup(ReceiptLookupResponse),
    SpaceState(SpaceStateResponse),
    SpaceStatus(SpaceStatusResponse),
    SpaceDelete(SpaceDeleteResponse),
    SessionCreate(SessionCreateResponse),
    SessionList(SessionListResponse),
    SessionGet(SessionView),
    SessionDelete(SessionDeleteResponse),

    // A tenant's own LLM provider key.
    LlmCredentialPut(LlmCredentialPutResponse),
    LlmCredentialGet(LlmCredentialGetResponse),
    LlmCredentialDelete(LlmCredentialDeleteResponse),
    LlmCredentialVerify(LlmCredentialVerifyResponse),

    // A tenant's own embedding key.
    EmbedCredentialPut(EmbedCredentialPutResponse),
    EmbedCredentialGet(EmbedCredentialGetResponse),
    EmbedCredentialDelete(EmbedCredentialDeleteResponse),

    Error(ErrorResponse),
}

impl ResponseBody {
    /// Decode a unary memory lifecycle reply for the given request opcode.
    /// A successful reply must use the paired opcode. An error reply uses ERROR.
    pub fn decode_memory_lifecycle_response(
        frame: &Frame,
        request: Opcode,
    ) -> Result<(ResponseEnvelope, Self), ProtocolError> {
        let expected = request
            .memory_lifecycle_reply()
            .ok_or_else(|| ProtocolError::UnknownOpcode(request.as_u16()))?;
        let actual = Opcode::from_u16(frame.header.opcode_u16())?;
        if actual != expected && actual != Opcode::Error {
            return Err(ProtocolError::BadFrame(format!(
                "expected reply opcode {:#06x}, got {:#06x}",
                expected.as_u16(),
                actual.as_u16(),
            )));
        }
        let (envelope, body) = ResponseEnvelope::decode_prefix(&frame.payload)?;
        if envelope.receipt.op != request.as_u16() {
            return Err(ProtocolError::BadFrame(format!(
                "expected receipt opcode {:#06x}, got {:#06x}",
                request.as_u16(),
                envelope.receipt.op,
            )));
        }
        Ok((envelope, Self::decode(actual, body)?))
    }

    /// The opcode this body corresponds to.
    #[must_use]
    pub fn opcode(&self) -> Opcode {
        match self {
            Self::Welcome(_) => Opcode::Welcome,
            Self::AuthOk(_) => Opcode::AuthOk,
            Self::Encode(_) => Opcode::EncodeResp,
            Self::EncodeVectorDirect(_) => Opcode::EncodeVectorDirectResp,
            Self::Recall(_) => Opcode::RecallResp,
            Self::Plan(_) => Opcode::PlanResp,
            Self::Reason(_) => Opcode::ReasonResp,
            Self::Forget(_) => Opcode::ForgetResp,
            Self::Link(_) => Opcode::LinkResp,
            Self::Unlink(_) => Opcode::UnlinkResp,
            Self::MemoryList(_) => Opcode::MemoryListResp,
            Self::MemoryInspect(_) => Opcode::MemoryInspectResp,
            Self::MemoryGet(_) => Opcode::MemoryGetResp,
            Self::MemorySimilar(_) => Opcode::MemorySimilarResp,
            Self::MemorySpeakers(_) => Opcode::MemorySpeakersResp,
            Self::MemoryHistory(_) => Opcode::MemoryHistoryResp,
            Self::MemoryRelated(_) => Opcode::MemoryRelatedResp,
            Self::MemorySupersede(_) => Opcode::MemorySupersedeResp,
            Self::Restore(_) => Opcode::RestoreResp,
            Self::Reextract(_) => Opcode::ReextractResp,
            Self::MemoryFeedback(_) => Opcode::MemoryFeedbackResp,
            Self::GraphFetch(_) => Opcode::GraphFetchResp,
            Self::SubscribeEvent(_) => Opcode::SubscribeEvent,
            Self::Unsubscribe(_) => Opcode::UnsubscribeResp,
            Self::GetCapabilities(_) => Opcode::GetCapabilitiesResp,
            Self::TxnBegin(_) => Opcode::TxnBeginResp,
            Self::TxnCommit(_) => Opcode::TxnCommitResp,
            Self::TxnAbort(_) => Opcode::TxnAbortResp,
            Self::CancelStreamAck(_) => Opcode::CancelStreamAck,
            Self::Pong(_) => Opcode::Pong,
            Self::ServerPing(_) => Opcode::ServerPing,
            Self::AdminListMergeProposals(_) => Opcode::AdminListMergeProposalsResp,
            Self::AdminApproveMerge(_) => Opcode::AdminApproveMergeResp,
            Self::AdminRejectMerge(_) => Opcode::AdminRejectMergeResp,
            Self::AdminListPendingContradictions(_) => Opcode::AdminListPendingContradictionsResp,
            Self::EntityCreate(_) => Opcode::EntityCreateResp,
            Self::EntityGet(_) => Opcode::EntityGetResp,
            Self::EntityUpdate(_) => Opcode::EntityUpdateResp,
            Self::EntityRename(_) => Opcode::EntityRenameResp,
            Self::EntityMerge(_) => Opcode::EntityMergeResp,
            Self::EntityUnmerge(_) => Opcode::EntityUnmergeResp,
            Self::EntityResolve(_) => Opcode::EntityResolveResp,
            Self::EntityList(_) => Opcode::EntityListResp,
            Self::EntityTypeList(_) => Opcode::EntityTypeListResp,
            Self::EntityTombstone(_) => Opcode::EntityTombstoneResp,
            Self::StatementCreate(_) => Opcode::StatementCreateResp,
            Self::StatementGet(_) => Opcode::StatementGetResp,
            Self::StatementSupersede(_) => Opcode::StatementSupersedeResp,
            Self::StatementTombstone(_) => Opcode::StatementTombstoneResp,
            Self::StatementRetract(_) => Opcode::StatementRetractResp,
            Self::StatementHistory(_) => Opcode::StatementHistoryResp,
            Self::StatementList(_) => Opcode::StatementListResp,
            Self::StatementResolveConflict(_) => Opcode::StatementResolveConflictResp,
            Self::StatementVoid(_) => Opcode::StatementVoidResp,
            Self::StatementRetier(_) => Opcode::StatementRetierResp,
            Self::RelationCreate(_) => Opcode::RelationCreateResp,
            Self::RelationGet(_) => Opcode::RelationGetResp,
            Self::RelationSupersede(_) => Opcode::RelationSupersedeResp,
            Self::RelationTombstone(_) => Opcode::RelationTombstoneResp,
            Self::RelationListFrom(_) => Opcode::RelationListFromResp,
            Self::RelationListTo(_) => Opcode::RelationListToResp,
            Self::RelationTraverse(_) => Opcode::RelationTraverseResp,
            Self::SchemaUpload(_) => Opcode::SchemaUploadResp,
            Self::SchemaGet(_) => Opcode::SchemaGetResp,
            Self::SchemaList(_) => Opcode::SchemaListResp,
            Self::SchemaValidate(_) => Opcode::SchemaValidateResp,
            Self::SchemaReplace(_) => Opcode::SchemaReplaceResp,
            Self::SchemaDrop(_) => Opcode::SchemaDropResp,
            Self::ExtractorList(_) => Opcode::ExtractorListResp,
            Self::QueryExplain(_) => Opcode::QueryExplainResp,
            Self::QueryTrace(_) => Opcode::QueryTraceResp,
            Self::MaterializeProcedural(_) => Opcode::MaterializeProceduralResp,
            Self::SpaceCreate(_) => Opcode::SpaceCreateResp,
            Self::SpaceList(_) => Opcode::SpaceListResp,
            Self::ReceiptLookup(_) => Opcode::ReceiptLookupResp,
            Self::SpaceState(_) => Opcode::SpaceStateResp,
            Self::SpaceStatus(_) => Opcode::SpaceStatusResp,
            Self::SpaceDelete(_) => Opcode::SpaceDeleteResp,
            Self::SessionCreate(_) => Opcode::SessionCreateResp,
            Self::SessionList(_) => Opcode::SessionListResp,
            Self::SessionGet(_) => Opcode::SessionGetResp,
            Self::SessionDelete(_) => Opcode::SessionDeleteResp,
            Self::LlmCredentialPut(_) => Opcode::LlmCredentialPutResp,
            Self::LlmCredentialGet(_) => Opcode::LlmCredentialGetResp,
            Self::LlmCredentialDelete(_) => Opcode::LlmCredentialDeleteResp,
            Self::LlmCredentialVerify(_) => Opcode::LlmCredentialVerifyResp,
            Self::EmbedCredentialPut(_) => Opcode::EmbedCredentialPutResp,
            Self::EmbedCredentialGet(_) => Opcode::EmbedCredentialGetResp,
            Self::EmbedCredentialDelete(_) => Opcode::EmbedCredentialDeleteResp,
            Self::Error(_) => Opcode::Error,
        }
    }

    /// `Some(is_final)` for streaming variants. `None` for unary or
    /// open-ended variants — subscription events have no body-side
    /// `is_final` (the EOS flag in the frame header carries it).
    #[must_use]
    pub fn is_final(&self) -> Option<bool> {
        match self {
            Self::Recall(r) => Some(r.is_final),
            Self::Plan(r) => Some(r.is_final),
            Self::Reason(r) => Some(r.is_final),
            Self::StatementHistory(r) => Some(r.is_final),
            Self::StatementList(r) => Some(r.is_final),
            Self::RelationListFrom(r) => Some(r.is_final),
            Self::RelationListTo(r) => Some(r.is_final),
            Self::RelationTraverse(r) => Some(r.is_final),
            Self::SchemaList(r) => Some(r.is_final),
            Self::GraphFetch(r) => Some(r.is_final),
            _ => None,
        }
    }

    /// Encode the body, including a raw vector tail when the opcode uses one.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut buffer = Vec::new();
        self.encode_into(&mut buffer);
        buffer
    }

    /// Append the body after any metadata prefix.
    pub fn encode_into(&self, buffer: &mut Vec<u8>) {
        match self {
            Self::Welcome(r) => write_cbor(r, buffer),
            Self::AuthOk(r) => write_cbor(r, buffer),
            Self::Encode(r) | Self::EncodeVectorDirect(r) => write_cbor(r, buffer),
            Self::Recall(r) => write_cbor(r, buffer),
            Self::Plan(r) => write_cbor(r, buffer),
            Self::Reason(r) => write_cbor(r, buffer),
            Self::Forget(r) => write_cbor(r, buffer),
            Self::Link(r) => write_cbor(r, buffer),
            Self::Unlink(r) => write_cbor(r, buffer),
            Self::MemoryList(r) => write_cbor(r, buffer),
            Self::MemoryInspect(r) => write_cbor(r, buffer),
            Self::MemoryGet(r) => write_cbor(r, buffer),
            Self::MemorySimilar(r) => write_cbor(r, buffer),
            Self::MemorySpeakers(r) => write_cbor(r, buffer),
            Self::MemoryHistory(r) => write_cbor(r, buffer),
            Self::MemoryRelated(r) => write_cbor(r, buffer),
            Self::MemorySupersede(r) => write_cbor(r, buffer),
            Self::Restore(r) => write_cbor(r, buffer),
            Self::Reextract(r) => write_cbor(r, buffer),
            Self::MemoryFeedback(r) => write_cbor(r, buffer),
            Self::GraphFetch(r) => write_cbor(r, buffer),
            Self::SubscribeEvent(r) => write_cbor(r, buffer),
            Self::Unsubscribe(r) => write_cbor(r, buffer),
            Self::GetCapabilities(r) => write_cbor(r, buffer),
            Self::TxnBegin(r) => write_cbor(r, buffer),
            Self::TxnCommit(r) => write_cbor(r, buffer),
            Self::TxnAbort(r) => write_cbor(r, buffer),
            Self::CancelStreamAck(r) => write_cbor(r, buffer),
            Self::Pong(r) => write_cbor(r, buffer),
            Self::ServerPing(r) => write_cbor(r, buffer),
            Self::AdminListMergeProposals(r) => write_cbor(r, buffer),
            Self::AdminApproveMerge(r) => write_cbor(r, buffer),
            Self::AdminRejectMerge(r) => write_cbor(r, buffer),
            Self::AdminListPendingContradictions(r) => write_cbor(r, buffer),
            Self::EntityCreate(r) => write_cbor(r, buffer),
            Self::EntityGet(r) => write_cbor(r, buffer),
            Self::EntityUpdate(r) => write_cbor(r, buffer),
            Self::EntityRename(r) => write_cbor(r, buffer),
            Self::EntityMerge(r) => write_cbor(r, buffer),
            Self::EntityUnmerge(r) => write_cbor(r, buffer),
            Self::EntityResolve(r) => write_cbor(r, buffer),
            Self::EntityList(r) => write_cbor(r, buffer),
            Self::EntityTypeList(r) => write_cbor(r, buffer),
            Self::EntityTombstone(r) => write_cbor(r, buffer),
            Self::StatementCreate(r) => write_cbor(r, buffer),
            Self::StatementGet(r) => write_cbor(r, buffer),
            Self::StatementSupersede(r) => write_cbor(r, buffer),
            Self::StatementTombstone(r) => write_cbor(r, buffer),
            Self::StatementRetract(r) => write_cbor(r, buffer),
            Self::StatementHistory(r) => write_cbor(r, buffer),
            Self::StatementList(r) => write_cbor(r, buffer),
            Self::StatementResolveConflict(r) => write_cbor(r, buffer),
            Self::StatementVoid(r) => write_cbor(r, buffer),
            Self::StatementRetier(r) => write_cbor(r, buffer),
            Self::RelationCreate(r) => write_cbor(r, buffer),
            Self::RelationGet(r) => write_cbor(r, buffer),
            Self::RelationSupersede(r) => write_cbor(r, buffer),
            Self::RelationTombstone(r) => write_cbor(r, buffer),
            Self::RelationListFrom(r) => write_cbor(r, buffer),
            Self::RelationListTo(r) => write_cbor(r, buffer),
            Self::RelationTraverse(r) => write_cbor(r, buffer),
            Self::SchemaUpload(r) => write_cbor(r, buffer),
            Self::SchemaGet(r) => write_cbor(r, buffer),
            Self::SchemaList(r) => write_cbor(r, buffer),
            Self::SchemaValidate(r) => write_cbor(r, buffer),
            Self::SchemaReplace(r) => write_cbor(r, buffer),
            Self::SchemaDrop(r) => write_cbor(r, buffer),
            Self::ExtractorList(r) => write_cbor(r, buffer),
            Self::QueryExplain(r) => write_cbor(r, buffer),
            Self::QueryTrace(r) => write_cbor(r, buffer),
            Self::MaterializeProcedural(r) => write_cbor(r, buffer),
            Self::SpaceCreate(r) => write_cbor(r, buffer),
            Self::SpaceList(r) => write_cbor(r, buffer),
            Self::ReceiptLookup(r) => write_cbor(r, buffer),
            Self::SpaceState(r) => write_cbor(r, buffer),
            Self::SpaceStatus(r) => write_cbor(r, buffer),
            Self::SpaceDelete(r) => write_cbor(r, buffer),
            Self::SessionCreate(r) => write_cbor(r, buffer),
            Self::SessionList(r) => write_cbor(r, buffer),
            Self::SessionGet(r) => write_cbor(r, buffer),
            Self::SessionDelete(r) => write_cbor(r, buffer),
            Self::LlmCredentialPut(r) => write_cbor(r, buffer),
            Self::LlmCredentialGet(r) => write_cbor(r, buffer),
            Self::LlmCredentialDelete(r) => write_cbor(r, buffer),
            Self::LlmCredentialVerify(r) => write_cbor(r, buffer),
            Self::EmbedCredentialPut(r) => write_cbor(r, buffer),
            Self::EmbedCredentialGet(r) => write_cbor(r, buffer),
            Self::EmbedCredentialDelete(r) => write_cbor(r, buffer),
            Self::Error(r) => write_cbor(r, buffer),
        }
    }

    /// Decode `bytes` as the response body for `opcode`. Returns
    /// [`ProtocolError::UnknownOpcode`] if `opcode` doesn't carry a
    /// response body (request opcodes).
    pub fn decode(opcode: Opcode, bytes: &[u8]) -> Result<Self, ProtocolError> {
        Ok(match opcode {
            Opcode::Welcome => Self::Welcome(from_cbor_bytes(bytes)?),
            Opcode::AuthOk => Self::AuthOk(from_cbor_bytes(bytes)?),
            Opcode::EncodeResp => Self::Encode(from_cbor_bytes(bytes)?),
            Opcode::EncodeVectorDirectResp => Self::EncodeVectorDirect(from_cbor_bytes(bytes)?),
            Opcode::RecallResp => {
                let frame: RecallResponseFrame = from_cbor_bytes(bytes)?;
                if frame.checked_answer.is_some()
                    && (!frame.is_final || frame.event_result.is_some())
                {
                    return Err(ProtocolError::MalformedPayload(
                        "a checked answer belongs on a final non-event recall frame".into(),
                    ));
                }
                Self::Recall(frame)
            }
            Opcode::PlanResp => Self::Plan(from_cbor_bytes(bytes)?),
            Opcode::ReasonResp => Self::Reason(from_cbor_bytes(bytes)?),
            Opcode::ForgetResp => Self::Forget(from_cbor_bytes(bytes)?),
            Opcode::LinkResp => Self::Link(from_cbor_bytes(bytes)?),
            Opcode::UnlinkResp => Self::Unlink(from_cbor_bytes(bytes)?),
            Opcode::MemoryListResp => Self::MemoryList(from_cbor_bytes(bytes)?),
            Opcode::MemoryInspectResp => Self::MemoryInspect(from_cbor_bytes(bytes)?),
            Opcode::MemoryGetResp => Self::MemoryGet(from_cbor_bytes(bytes)?),
            Opcode::MemorySimilarResp => Self::MemorySimilar(from_cbor_bytes(bytes)?),
            Opcode::MemorySpeakersResp => Self::MemorySpeakers(from_cbor_bytes(bytes)?),
            Opcode::MemoryHistoryResp => Self::MemoryHistory(from_cbor_bytes(bytes)?),
            Opcode::MemoryRelatedResp => Self::MemoryRelated(from_cbor_bytes(bytes)?),
            Opcode::MemorySupersedeResp => Self::MemorySupersede(from_cbor_bytes(bytes)?),
            Opcode::RestoreResp => Self::Restore(from_cbor_bytes(bytes)?),
            Opcode::ReextractResp => Self::Reextract(from_cbor_bytes(bytes)?),
            Opcode::MemoryFeedbackResp => Self::MemoryFeedback(from_cbor_bytes(bytes)?),
            Opcode::GraphFetchResp => Self::GraphFetch(from_cbor_bytes(bytes)?),
            Opcode::SubscribeEvent => Self::SubscribeEvent(from_cbor_bytes(bytes)?),
            Opcode::UnsubscribeResp => Self::Unsubscribe(from_cbor_bytes(bytes)?),
            Opcode::GetCapabilitiesResp => Self::GetCapabilities(from_cbor_bytes(bytes)?),
            Opcode::TxnBeginResp => Self::TxnBegin(from_cbor_bytes(bytes)?),
            Opcode::TxnCommitResp => Self::TxnCommit(from_cbor_bytes(bytes)?),
            Opcode::TxnAbortResp => Self::TxnAbort(from_cbor_bytes(bytes)?),
            Opcode::CancelStreamAck => Self::CancelStreamAck(from_cbor_bytes(bytes)?),
            Opcode::Pong => Self::Pong(from_cbor_bytes(bytes)?),
            Opcode::ServerPing => Self::ServerPing(from_cbor_bytes(bytes)?),
            Opcode::AdminListMergeProposalsResp => {
                Self::AdminListMergeProposals(from_cbor_bytes(bytes)?)
            }
            Opcode::AdminApproveMergeResp => Self::AdminApproveMerge(from_cbor_bytes(bytes)?),
            Opcode::AdminRejectMergeResp => Self::AdminRejectMerge(from_cbor_bytes(bytes)?),
            Opcode::AdminListPendingContradictionsResp => {
                Self::AdminListPendingContradictions(from_cbor_bytes(bytes)?)
            }
            Opcode::EntityCreateResp => Self::EntityCreate(from_cbor_bytes(bytes)?),
            Opcode::EntityGetResp => Self::EntityGet(from_cbor_bytes(bytes)?),
            Opcode::EntityUpdateResp => Self::EntityUpdate(from_cbor_bytes(bytes)?),
            Opcode::EntityRenameResp => Self::EntityRename(from_cbor_bytes(bytes)?),
            Opcode::EntityMergeResp => Self::EntityMerge(from_cbor_bytes(bytes)?),
            Opcode::EntityUnmergeResp => Self::EntityUnmerge(from_cbor_bytes(bytes)?),
            Opcode::EntityResolveResp => Self::EntityResolve(from_cbor_bytes(bytes)?),
            Opcode::EntityListResp => Self::EntityList(from_cbor_bytes(bytes)?),
            Opcode::EntityTypeListResp => Self::EntityTypeList(from_cbor_bytes(bytes)?),
            Opcode::EntityTombstoneResp => Self::EntityTombstone(from_cbor_bytes(bytes)?),
            Opcode::StatementCreateResp => Self::StatementCreate(from_cbor_bytes(bytes)?),
            Opcode::StatementGetResp => Self::StatementGet(from_cbor_bytes(bytes)?),
            Opcode::StatementSupersedeResp => Self::StatementSupersede(from_cbor_bytes(bytes)?),
            Opcode::StatementTombstoneResp => Self::StatementTombstone(from_cbor_bytes(bytes)?),
            Opcode::StatementRetractResp => Self::StatementRetract(from_cbor_bytes(bytes)?),
            Opcode::StatementHistoryResp => Self::StatementHistory(from_cbor_bytes(bytes)?),
            Opcode::StatementListResp => Self::StatementList(from_cbor_bytes(bytes)?),
            Opcode::StatementResolveConflictResp => {
                Self::StatementResolveConflict(from_cbor_bytes(bytes)?)
            }
            Opcode::StatementVoidResp => Self::StatementVoid(from_cbor_bytes(bytes)?),
            Opcode::StatementRetierResp => Self::StatementRetier(from_cbor_bytes(bytes)?),
            Opcode::RelationCreateResp => Self::RelationCreate(from_cbor_bytes(bytes)?),
            Opcode::RelationGetResp => Self::RelationGet(from_cbor_bytes(bytes)?),
            Opcode::RelationSupersedeResp => Self::RelationSupersede(from_cbor_bytes(bytes)?),
            Opcode::RelationTombstoneResp => Self::RelationTombstone(from_cbor_bytes(bytes)?),
            Opcode::RelationListFromResp => Self::RelationListFrom(from_cbor_bytes(bytes)?),
            Opcode::RelationListToResp => Self::RelationListTo(from_cbor_bytes(bytes)?),
            Opcode::RelationTraverseResp => Self::RelationTraverse(from_cbor_bytes(bytes)?),
            Opcode::SchemaUploadResp => Self::SchemaUpload(from_cbor_bytes(bytes)?),
            Opcode::SchemaGetResp => Self::SchemaGet(from_cbor_bytes(bytes)?),
            Opcode::SchemaListResp => Self::SchemaList(from_cbor_bytes(bytes)?),
            Opcode::SchemaValidateResp => Self::SchemaValidate(from_cbor_bytes(bytes)?),
            Opcode::SchemaReplaceResp => Self::SchemaReplace(from_cbor_bytes(bytes)?),
            Opcode::SchemaDropResp => Self::SchemaDrop(from_cbor_bytes(bytes)?),
            Opcode::ExtractorListResp => Self::ExtractorList(from_cbor_bytes(bytes)?),
            Opcode::QueryExplainResp => Self::QueryExplain(from_cbor_bytes(bytes)?),
            Opcode::QueryTraceResp => Self::QueryTrace(from_cbor_bytes(bytes)?),
            Opcode::MaterializeProceduralResp => {
                Self::MaterializeProcedural(from_cbor_bytes(bytes)?)
            }
            Opcode::SpaceCreateResp => Self::SpaceCreate(from_cbor_bytes(bytes)?),
            Opcode::SpaceListResp => Self::SpaceList(from_cbor_bytes(bytes)?),
            Opcode::ReceiptLookupResp => Self::ReceiptLookup(from_cbor_bytes(bytes)?),
            Opcode::SpaceStateResp => Self::SpaceState(from_cbor_bytes(bytes)?),
            Opcode::SpaceStatusResp => Self::SpaceStatus(from_cbor_bytes(bytes)?),
            Opcode::SpaceDeleteResp => Self::SpaceDelete(from_cbor_bytes(bytes)?),
            Opcode::SessionCreateResp => Self::SessionCreate(from_cbor_bytes(bytes)?),
            Opcode::SessionListResp => Self::SessionList(from_cbor_bytes(bytes)?),
            Opcode::SessionGetResp => Self::SessionGet(from_cbor_bytes(bytes)?),
            Opcode::SessionDeleteResp => Self::SessionDelete(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialPutResp => Self::LlmCredentialPut(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialGetResp => Self::LlmCredentialGet(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialDeleteResp => Self::LlmCredentialDelete(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialVerifyResp => Self::LlmCredentialVerify(from_cbor_bytes(bytes)?),
            Opcode::EmbedCredentialPutResp => Self::EmbedCredentialPut(from_cbor_bytes(bytes)?),
            Opcode::EmbedCredentialGetResp => Self::EmbedCredentialGet(from_cbor_bytes(bytes)?),
            Opcode::EmbedCredentialDeleteResp => {
                Self::EmbedCredentialDelete(from_cbor_bytes(bytes)?)
            }
            Opcode::Error => Self::Error(from_cbor_bytes(bytes)?),
            other => return Err(ProtocolError::UnknownOpcode(other.as_u16())),
        })
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use brain_core::nodes::{CreatedAt, Zone};
    use brain_core::time::{CivilDateTime, TimePoint, TimePrecision, ZoneOffset};

    use super::*;
    use crate::envelope::request::{EdgeKindWire, MemoryKindWire, WireMemoryId, WireUuid};
    use crate::ops::space_state::{Known, UnknownReason};

    fn round_trip(body: ResponseBody) {
        let bytes = body.encode();
        let decoded = ResponseBody::decode(body.opcode(), &bytes)
            .unwrap_or_else(|e| panic!("decode failed for {:?}: {e}", body.opcode()));
        assert_eq!(decoded, body);
    }

    fn sample_uuid(seed: u8) -> WireUuid {
        let mut u = [0u8; 16];
        for (i, b) in u.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
        u
    }

    fn sample_memory_id() -> WireMemoryId {
        ((7u128) << 72) | ((42u128) << 56) | 0x12_3456_u128
    }

    #[test]
    fn memories_single_read_response_wire_round_trip() {
        const MEMORY_ID: WireMemoryId = (1 << 64) + 1;
        const SESSION_ID: u64 = (1 << 53) + 1;
        const ROW: &[u8] = b"\xad\
            \x69memory_id\xc2\x49\x01\x00\x00\x00\x00\x00\x00\x00\x01\
            \x68space_id\x50\
            \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\
            \x6asession_id\x1b\x00\x20\x00\x00\x00\x00\x00\x01\
            \x6fsession_ordinal\xf6\x67speaker\xf6\x64text\x64note\x64kind\x01\
            \x69lifecycle\xa1\x65state\x67current\
            \x6bingested_at\x01\
            \x6csalience_now\xf9\x38\x00\x70salience_initial\xf9\x3c\x00\
            \x66counts\xa2\x65state\x67unknown\x66reason\x6arebuilding\
            \x68pipeline\xa3\x65state\x66failed\x65stage\x6aextraction\x65cause\x6fretry_exhausted";

        let memory = MemoryListItem {
            source: None,
            memory_id: MEMORY_ID,
            space_id: [0; 16],
            session_id: SESSION_ID,
            session_ordinal: None,
            speaker: None,
            text: "note".into(),
            kind: 1,
            lifecycle: MemoryLifecycleWire::Current,
            ingested_at: 1,
            created_at: None,
            salience_now: 0.5,
            salience_initial: 1.0,
            counts: Known::Unknown {
                reason: UnknownReason::Rebuilding,
            },
            pipeline: MemoryPipelineWire::Failed {
                stage: MemoryPipelineStageWire::Extraction,
                cause: MemoryPipelineCauseWire::RetryExhausted,
            },
        };

        let detail = ResponseBody::MemoryGet(MemoryGetResponse {
            memory: memory.clone(),
            text_len: 4,
            lsn: 42,
            stored_at: 1,
            supersedes: None,
            superseded_by: None,
            pipeline: Known::Exact {
                value: MemoryPipelineDetailWire {
                    settled: false,
                    halted: true,
                    stages: vec![
                        MemoryPipelineStageRecordWire {
                            stage: MemoryPipelineStageWire::Extraction,
                            state: MemoryPipelineStageStateWire::Failed {
                                cause: MemoryPipelineCauseWire::RetryExhausted,
                            },
                            attempt: 2,
                            at: Some(300),
                            queued_at: None,
                        },
                        MemoryPipelineStageRecordWire {
                            stage: MemoryPipelineStageWire::EntityResolution,
                            state: MemoryPipelineStageStateWire::Skipped,
                            attempt: 1,
                            at: Some(301),
                            queued_at: None,
                        },
                    ],
                },
            },
        });
        let detail_bytes = [
            b"\xa5\x66memory".as_slice(),
            ROW,
            b"\x68text_len\x04\x63lsn\x18\x2a\x69stored_at\x01\
              \x68pipeline\xa2\x65state\x65exact\x65value\
              \xa3\x67settled\xf4\x66halted\xf5\x66stages\x82\
              \xbf\x65stage\x6aextraction\x65state\x66failed\x65cause\x6fretry_exhausted\
              \x67attempt\x02\x62at\x19\x01\x2c\xff\
              \xbf\x65stage\x71entity_resolution\x65state\x67skipped\
              \x67attempt\x01\x62at\x19\x01\x2d\xff",
        ]
        .concat();

        let session = ResponseBody::SessionGet(SessionView {
            session_id: SESSION_ID,
            created_at_unix_nanos: 1,
            last_active_unix_nanos: 2,
            title: None,
            memory_count: 3,
        });
        let session_bytes = b"\xa4\x6asession_id\x1b\x00\x20\x00\x00\x00\x00\x00\x01\
            \x75created_at_unix_nanos\x01\x76last_active_unix_nanos\x02\x6cmemory_count\x03";

        let similar = ResponseBody::MemorySimilar(MemorySimilarResponse {
            items: vec![MemorySimilarItem {
                memory,
                score: 0.75,
            }],
            incomplete: true,
        });
        let similar_bytes = [
            b"\xa2\x65items\x81\xa2\x66memory".as_slice(),
            ROW,
            b"\x65score\xf9\x3a\x00\x6aincomplete\xf5",
        ]
        .concat();

        for (request, response, low_byte, body, bytes) in [
            (
                Opcode::MemoryGetReq,
                Opcode::MemoryGetResp,
                0x2b,
                detail,
                detail_bytes.as_slice(),
            ),
            (
                Opcode::SessionGetReq,
                Opcode::SessionGetResp,
                0x2c,
                session,
                session_bytes.as_slice(),
            ),
            (
                Opcode::MemorySimilarReq,
                Opcode::MemorySimilarResp,
                0x2d,
                similar,
                similar_bytes.as_slice(),
            ),
        ] {
            assert_eq!(request.as_u16().to_be_bytes(), [0, low_byte]);
            assert_eq!(response.as_u16().to_be_bytes(), [0, low_byte | 0x80]);
            assert_eq!(Opcode::from_u16(u16::from(low_byte)).unwrap(), request);
            let reply = Opcode::from_u16(u16::from(low_byte | 0x80)).unwrap();
            assert_eq!(reply, response);
            assert!(request.is_request());
            assert!(reply.is_response());
            assert_eq!(body.opcode(), reply);
            assert_eq!(body.is_final(), None);
            assert_eq!(body.encode(), bytes);
            assert_eq!(ResponseBody::decode(reply, bytes).unwrap(), body);
            assert!(matches!(
                ResponseBody::decode(request, bytes),
                Err(ProtocolError::UnknownOpcode(_))
            ));
            assert!(matches!(
                ResponseBody::decode(reply, b"\xa0"),
                Err(ProtocolError::MalformedPayload(_))
            ));
        }
        assert!(matches!(
            Opcode::from_u16(0x007f),
            Err(ProtocolError::UnknownOpcode(0x007f))
        ));
    }

    #[test]
    fn memories_source_wire_field() {
        let mut detail = MemoryGetResponse {
            memory: MemoryListItem {
                source: None,
                memory_id: sample_memory_id(),
                space_id: [0; 16],
                session_id: 7,
                session_ordinal: None,
                speaker: None,
                text: "note".into(),
                kind: 1,
                lifecycle: MemoryLifecycleWire::Current,
                ingested_at: 1,
                created_at: None,
                salience_now: 0.5,
                salience_initial: 1.0,
                counts: Known::Unknown {
                    reason: UnknownReason::Rebuilding,
                },
                pipeline: MemoryPipelineWire::Failed {
                    stage: MemoryPipelineStageWire::Extraction,
                    cause: MemoryPipelineCauseWire::RetryExhausted,
                },
            },
            text_len: 4,
            lsn: 42,
            stored_at: 1,
            supersedes: None,
            superseded_by: None,
            pipeline: Known::Unknown {
                reason: UnknownReason::Rebuilding,
            },
        };
        let empty = ResponseBody::MemoryGet(detail.clone());
        let bytes = empty.encode();
        let source_fields = |bytes: &[u8]| {
            let value: ciborium::value::Value = from_cbor_bytes(bytes).unwrap();
            let fields = value.as_map().unwrap();
            assert!(fields
                .iter()
                .all(|(key, _)| key.as_text() != Some("source")));
            let memory = fields
                .iter()
                .find(|(key, _)| key.as_text() == Some("memory"))
                .unwrap()
                .1
                .as_map()
                .unwrap();
            memory
                .iter()
                .find(|(key, _)| key.as_text() == Some("source"))
                .map(|(_, source)| source.clone())
        };
        assert_eq!(source_fields(&bytes), None);
        assert_eq!(
            ResponseBody::decode(Opcode::MemoryGetResp, &bytes).unwrap(),
            empty
        );

        let key_id = sample_uuid(0xa0);
        detail.memory.source = Some(MemorySourceWire {
            client_request_id: Some(
                ClientRequestId::try_from("source-request".to_owned()).unwrap(),
            ),
            key_id: Some(key_id),
        });
        let body = ResponseBody::MemoryGet(detail);
        let source = source_fields(&body.encode()).unwrap();
        let fields = source.as_map().unwrap();
        assert!(fields.iter().any(|(key, value)| {
            key.as_text() == Some("client_request_id") && value.as_text() == Some("source-request")
        }));
        assert!(fields.iter().any(|(key, value)| {
            key.as_text() == Some("key_id")
                && value
                    .as_bytes()
                    .is_some_and(|bytes| bytes.as_slice() == key_id)
        }));
        let debug = format!("{body:?}");
        assert!(!debug.contains("key_id"));
        assert!(!debug.contains(&format!("{key_id:?}")));
        round_trip(body);
    }

    #[test]
    fn encode_response_round_trips() {
        round_trip(ResponseBody::Encode(EncodeResponse {
            memory_id: sample_memory_id(),
            was_deduplicated: false,
            salience: 0.5,
            auto_edges_added: 3,
            lsn: 42,
            space_id: [0xAA; 16],
            session_id: 7,
            kind: MemoryKindWire::Episodic,
            ingested_at: 1_700_000_000_000_000_000,
            edges_out_count: 3,
            embedding_model_fp: [0xBB; 16],
            pending_stages: vec![
                StageKind::AutoEdge,
                StageKind::TemporalEdge,
                StageKind::Extractor,
            ],
            has_active_schema: true,
            trace: None,
            processing_lag: 0,
        }));
    }

    #[test]
    fn encode_vector_direct_response_round_trips() {
        // Same payload shape as `EncodeResponse` — the separate
        // variant only exists so the wire opcode (`0x00AA`) is
        // recoverable from the body.
        round_trip(ResponseBody::EncodeVectorDirect(EncodeResponse {
            memory_id: sample_memory_id(),
            was_deduplicated: false,
            salience: 0.5,
            auto_edges_added: 0,
            lsn: 99,
            space_id: [0xAA; 16],
            session_id: 7,
            kind: MemoryKindWire::Episodic,
            ingested_at: 1_700_000_000_000_000_000,
            edges_out_count: 0,
            embedding_model_fp: [0xBB; 16],
            pending_stages: Vec::new(),
            has_active_schema: false,
            trace: None,
            processing_lag: 0,
        }));
    }

    #[test]
    fn recall_response_round_trips() {
        let created_at = CreatedAt::new(
            TimePoint::Civil(CivilDateTime::new(2023, 11, 13, 9, 30, 0, 0).unwrap()),
            TimePrecision::Minute,
            Some(Zone::Offset(ZoneOffset::from_seconds(19_800).unwrap())),
        )
        .unwrap();
        round_trip(ResponseBody::Recall(RecallResponseFrame {
            event_result: None,
            checked_answer: None,
            trace: None,
            shape: AnswerShapeWire::Singular,
            shape_disposition: ShapeDispositionWire::Honoured,
            empty_reason: None,
            emptied_by_state: None,
            cell: Some(ResolvedCell {
                subject: sample_uuid(7),
                predicate: "acme:deploy_command".into(),
            }),
            claims: vec![ClaimView {
                statement_id: sample_uuid(11),
                object_label: "just deploy".into(),
                object_entity_id: None,
                object_value: None,
                state: ClaimStateWire::Current,
                polarity: brain_core::nodes::Polarity::Positive,
                tier: 2,
                confidence: 0.91,
                valid_from_unix_nanos: 1_700_000_000_000_000_000,
                valid_to_unix_nanos: 0,
                evidence: vec![sample_memory_id()],
            }],
            claims_next_cursor: Vec::new(),
            evidence_complete: true,
            relevance: crate::ops::memory::RecallRelevanceWire::Unjudged,
            premise: None,
            memories: vec![MemoryResult {
                attachments: Vec::new(),
                speaker: None,
                exchange: Vec::new(),
                matched_question: None,
                claims: crate::HitClaims::new(vec![crate::HitClaim {
                    holder: None,
                    subject_text: "Alice".into(),
                    relation: crate::ClaimRelationWire {
                        label: "visited".into(),
                        class: crate::RelationClassWire::Sense,
                    },
                    value: crate::ClaimValueWire::Literal {
                        text: "the museum".into(),
                    },
                    polarity: brain_core::nodes::Polarity::Positive,
                    modality: brain_core::nodes::Modality::Actual,
                    kind: crate::ClaimKindWire::Event,
                    event_at_unix_nanos: Some(1_700_000_000_000_000_000),
                    assertion_times: None,
                    currency: crate::ClaimCurrencyWire::Current,
                    sources: crate::ClaimSources::new(
                        1,
                        crate::Capped::first_of([crate::ClaimSourceWire {
                            memory_id: sample_memory_id(),
                            session_ordinal: None,
                        }]),
                    )
                    .unwrap(),
                }])
                .unwrap(),
                memory_id: sample_memory_id(),
                text: "first result".into(),
                similarity_score: 0.92,
                confidence: 0.85,
                salience_now: 0.5,
                kind: MemoryKindWire::Episodic,
                space_id: sample_uuid(42),
                session_id: 1_u64,
                session_ordinal: None,
                lifecycle: MemoryLifecycleWire::Current,
                counts: Known::Unknown {
                    reason: UnknownReason::Unavailable,
                },
                pipeline: MemoryPipelineWire::Unknown {
                    reason: UnknownReason::Unavailable,
                },
                ingested_at: 1_700_000_000_000_000_000,
                contributing_retrievers: vec![
                    crate::shared::enums::RetrieverNameWire::Semantic,
                    crate::shared::enums::RetrieverNameWire::Lexical,
                    crate::shared::enums::RetrieverNameWire::Statement,
                ],
                fused_score: 0.0164,
                rerank_score: Some(2.31),
                edges: Some(vec![EdgeView {
                    target: sample_memory_id(),
                    kind: EdgeKindWire::Caused,
                    weight: 0.9,
                }]),
                salience_initial: 0.7,
                lsn: 100,
                flags: 0x1,
                consolidated_at_unix_nanos: None,
                created_at: Some((&created_at).into()),
                promoted_assertion: None,
                edges_out_count: 2,
                edges_in_count: 3,
                graph: None,
            }],
            sets: Default::default(),
            paths: Default::default(),
            is_final: false,
            cumulative_count: 1,
            estimated_remaining: Some(9),
            settled_through_lsn: 0,
            accepted_write_lsn: 0,
            degraded: None,
        }));
    }

    #[test]
    fn recall_response_round_trips_with_trace() {
        use crate::ops::memory::{
            RankedItemKindWire, RecallTrace, RecallTraceAssembly, RecallTraceDropReason,
            RecallTraceDroppedId, RecallTraceEmbed, RecallTraceFilterChain, RecallTraceGap,
            RecallTraceProjectorDrop, RecallTraceProjectorDropCause, RecallTraceRerank,
            RecallTraceResolution, RecallTraceResolutionOutcome, RecallTraceRetriever,
            RecallTraceRetrieverStatus, RecallTraceStatementSource,
        };
        round_trip(ResponseBody::Recall(RecallResponseFrame {
            event_result: None,
            checked_answer: None,
            shape: AnswerShapeWire::Empty,
            shape_disposition: ShapeDispositionWire::Honoured,
            empty_reason: Some(EmptyReasonWire::NoCell),
            emptied_by_state: None,
            cell: None,
            claims: Vec::new(),
            claims_next_cursor: Vec::new(),
            evidence_complete: true,
            relevance: crate::ops::memory::RecallRelevanceWire::Unjudged,
            premise: None,
            memories: Vec::new(),
            sets: Default::default(),
            paths: Default::default(),
            is_final: true,
            cumulative_count: 0,
            estimated_remaining: Some(0),
            trace: Some(Box::new(RecallTrace {
                walk: None,
                occurrence: Default::default(),
                diagnostics: Default::default(),
                retrievers: vec![
                    RecallTraceRetriever {
                        name: crate::shared::enums::RetrieverNameWire::Semantic,
                        lane: crate::ops::memory::RecallTraceLane::Semantic,
                        status: RecallTraceRetrieverStatus::Success,
                        status_detail: String::new(),
                        latency_ms: 1.5,
                        candidate_count: 12,
                        candidates: Vec::new(),
                    },
                    RecallTraceRetriever {
                        name: crate::shared::enums::RetrieverNameWire::Graph,
                        lane: crate::ops::memory::RecallTraceLane::TypedGraph,
                        status: RecallTraceRetrieverStatus::Skipped,
                        status_detail: "no anchor".into(),
                        latency_ms: 0.0,
                        candidate_count: 0,
                        candidates: Vec::new(),
                    },
                ],
                filter_chain: RecallTraceFilterChain {
                    before: 13,
                    after_salience: 12,
                    after_type: 12,
                    after_temporal: 10,
                    after_confidence: 8,
                    after_tombstone: 8,
                    after_supersession: 7,
                    after_as_of: 7,
                    after_summary: 6,
                    after_limit: 5,
                    dropped_by_salience: vec![RecallTraceDroppedId {
                        kind: RankedItemKindWire::Memory,
                        id: sample_memory_id(),
                    }],
                    dropped_by_type: Vec::new(),
                    dropped_by_temporal: Vec::new(),
                    dropped_by_confidence: Vec::new(),
                    dropped_by_tombstone: Vec::new(),
                    dropped_by_supersession: vec![RecallTraceDroppedId {
                        kind: RankedItemKindWire::Statement,
                        id: sample_memory_id(),
                    }],
                    dropped_by_as_of: vec![RecallTraceDroppedId {
                        kind: RankedItemKindWire::Relation,
                        id: sample_memory_id(),
                    }],
                    dropped_by_summary: vec![RecallTraceDroppedId {
                        kind: RankedItemKindWire::Memory,
                        id: sample_memory_id(),
                    }],
                    dropped_by_limit: vec![RecallTraceDroppedId {
                        kind: RankedItemKindWire::Memory,
                        id: sample_memory_id(),
                    }],
                },
                rerank: Some(RecallTraceRerank {
                    applied: true,
                    candidates: 5,
                    latency_ms: 2.25,
                    before_order: Vec::new(),
                    after_order: Vec::new(),
                }),
                total_latency_ms: 4.75,
                plan_micros: Some(31),
                plan_stats_micros: Some(12),
                bind_micros: Some(9),
                fusion: None,
                space_reads: Vec::new(),
                assembly: RecallTraceAssembly {
                    graph_only: vec![sample_memory_id()],
                    statement_sourced: vec![RecallTraceStatementSource {
                        memory_id: sample_memory_id(),
                        statement_id: [0x5A; 16],
                        fused_rank: 3,
                        fused_score: 0.5,
                    }],
                    projector_dropped: vec![RecallTraceProjectorDrop {
                        item: RecallTraceDroppedId {
                            kind: RankedItemKindWire::Entity,
                            id: sample_memory_id(),
                        },
                        cause: RecallTraceProjectorDropCause::NotMemoryBacked,
                    }],
                    order_into_resolution: vec![sample_memory_id()],
                },
                resolution: RecallTraceResolution {
                    outcome: RecallTraceResolutionOutcome::NotDeclared,
                    gaps: vec![
                        RecallTraceGap {
                            item: RecallTraceDroppedId {
                                kind: RankedItemKindWire::Memory,
                                id: sample_memory_id(),
                            },
                            reason: Some(RecallTraceDropReason::Filter),
                        },
                        // A row no stage recorded removing: the lanes never
                        // surfaced it, and the absent reason must survive the
                        // round trip as absent.
                        RecallTraceGap {
                            item: RecallTraceDroppedId {
                                kind: RankedItemKindWire::Memory,
                                id: sample_memory_id(),
                            },
                            reason: None,
                        },
                    ],
                },
                embed: RecallTraceEmbed {
                    cue_latency_ms: 0.75,
                    query_latency_ms: 0.5,
                    query_reused_cue: false,
                    query_hedge_fired: true,
                    query_hedge_won: false,
                    semantic_unavailable: false,
                },
            })),
            settled_through_lsn: 0,
            accepted_write_lsn: 0,
            degraded: None,
        }));
    }

    #[test]
    fn plan_response_round_trips_each_transition() {
        for transition in [
            TransitionKind::Initial,
            TransitionKind::Causal,
            TransitionKind::Temporal,
            TransitionKind::Similarity,
            TransitionKind::Other("custom".into()),
        ] {
            round_trip(ResponseBody::Plan(PlanResponseFrame {
                steps: vec![PlanStep {
                    step_index: 0,
                    memory_id: sample_memory_id(),
                    text: "first step".into(),
                    transition_kind: transition.clone(),
                    confidence: 0.7,
                    estimated_distance_to_goal: 1.0,
                }],
                is_final: false,
                plan_status: None,
                trace: None,
            }));
        }
        round_trip(ResponseBody::Plan(PlanResponseFrame {
            steps: vec![],
            is_final: true,
            plan_status: Some(PlanStatus::GoalReached),
            trace: None,
        }));
    }

    #[test]
    fn reason_response_round_trips() {
        round_trip(ResponseBody::Reason(ReasonResponseFrame {
            inferences: vec![InferenceStep {
                step_index: 0,
                claim: "A causes B".into(),
                supporting_memories: vec![sample_memory_id()],
                contradicting_memories: vec![],
                confidence: 0.8,
                inference_kind: InferenceKind::CausalExplanation,
            }],
            is_final: false,
            reason_status: None,
            trace: None,
        }));
        round_trip(ResponseBody::Reason(ReasonResponseFrame {
            inferences: vec![],
            is_final: true,
            reason_status: Some(ReasonStatus::Complete),
            trace: None,
        }));
    }

    #[test]
    fn forget_response_round_trips() {
        for restore_until in [Some(1_800_000_000_000_000_000), None] {
            round_trip(ResponseBody::Forget(ForgetResponse {
                memory_id: sample_memory_id(),
                was_already_forgotten: false,
                edges_removed: 4,
                restore_until,
            }));
        }
    }

    #[test]
    fn subscribe_event_round_trips() {
        round_trip(ResponseBody::SubscribeEvent(SubscriptionEvent {
            event_type: EventType::Encoded,
            memory_id: Some(sample_memory_id()),
            session_id: 2_u64,
            text: "new memory".into(),
            kind: MemoryKindWire::Episodic,
            salience: 0.5,
            timestamp_unix_nanos: 1_700_000_000_000_000_000,
            lsn: 1234,
            graph_payload: None,
            edge_payload: None,
            journal: None,
        }));
    }

    #[test]
    fn unsubscribe_response_round_trips() {
        round_trip(ResponseBody::Unsubscribe(UnsubscribeResponse {
            target_stream_id: 7,
            final_cursor: Some(SubscriptionCursor {
                generation: [1; 16],
                position: 9999,
            }),
        }));
    }

    #[test]
    fn get_capabilities_response_round_trips() {
        round_trip(ResponseBody::GetCapabilities(GetCapabilitiesResponse {
            capabilities: Capabilities {
                rerank: true,
                llm_extractor: false,
                classifier_extractor: true,
                pattern_extractor: true,
                schema_namespaces: vec!["acme".into(), "personal".into()],
                vector_dim: 384,
            },
        }));
        // Empty namespace list (no user schema declared) — exercise
        // the Vec encoding's empty-collection path.
        round_trip(ResponseBody::GetCapabilities(GetCapabilitiesResponse {
            capabilities: Capabilities {
                rerank: false,
                llm_extractor: false,
                classifier_extractor: false,
                pattern_extractor: true,
                schema_namespaces: Vec::new(),
                vector_dim: 384,
            },
        }));
    }

    #[test]
    fn txn_responses_round_trip() {
        let id = sample_uuid(3);
        round_trip(ResponseBody::TxnBegin(TxnBeginResponse {
            txn_id: id,
            timeout_seconds: 60,
            started_at_unix_nanos: 1,
        }));
        round_trip(ResponseBody::TxnCommit(TxnCommitResponse {
            txn_id: id,
            committed_at_unix_nanos: 2,
            operations_applied: 5,
        }));
        round_trip(ResponseBody::TxnAbort(TxnAbortResponse {
            txn_id: id,
            operations_discarded: 5,
        }));
    }

    #[test]
    fn cancel_stream_ack_round_trips() {
        round_trip(ResponseBody::CancelStreamAck(CancelStreamAck {
            target_stream_id: 1,
            cancelled_at_unix_nanos: 99,
        }));
    }

    #[test]
    fn keepalive_responses_round_trip() {
        round_trip(ResponseBody::Pong(PongResponse {
            client_timestamp_unix_nanos: 1,
            server_timestamp_unix_nanos: 2,
        }));
        round_trip(ResponseBody::ServerPing(ServerPingResponse {
            server_timestamp_unix_nanos: 3,
        }));
    }

    #[test]
    fn admin_responses_round_trip() {
        round_trip(ResponseBody::AdminListMergeProposals(
            AdminListMergeProposalsResponse {
                proposals: vec![MergeProposalView {
                    proposal_id: [7u8; 16],
                    source_entity: [8u8; 16],
                    candidate_entity: [9u8; 16],
                    confidence: 0.75,
                    tier_that_proposed: 2,
                    status: 0,
                    proposed_at_unix_nanos: 1_000,
                    last_recheck_confidence: 0.625,
                    last_recheck_unix_nanos: 2_000,
                    resolved_at_unix_nanos: 0,
                }],
            },
        ));
        round_trip(ResponseBody::AdminApproveMerge(AdminApproveMergeResponse {
            proposal_id: [7u8; 16],
            audit_id: [8u8; 16],
        }));
        round_trip(ResponseBody::AdminRejectMerge(AdminRejectMergeResponse {
            proposal_id: [7u8; 16],
        }));
        round_trip(ResponseBody::AdminListPendingContradictions(
            AdminListPendingContradictionsResponse {
                contradictions: vec![ContradictionAuditView {
                    audit_id: [7u8; 16],
                    subject_id: [9u8; 16],
                    predicate_id: 42,
                    contradicting_statement_ids: vec![[1u8; 16], [2u8; 16]],
                    detected_at_unix_nanos: 1234,
                    outcome: 0,
                }],
            },
        ));
    }

    #[test]
    fn schema_replace_response_round_trips() {
        round_trip(ResponseBody::SchemaReplace(SchemaReplaceResponse {
            namespace: "acme".into(),
            schema_version: 7,
            dropped_count: 12,
            validation_errors: Vec::new(),
        }));
    }

    #[test]
    fn error_response_round_trips() {
        round_trip(ResponseBody::Error(ErrorResponse {
            code: ErrorCodeWire::InvalidArgument,
            category: ErrorCategoryWire::Validation,
            message: "field 'top_k' out of range".into(),
            details: Some(ErrorDetails {
                field: Some("top_k".into()),
                expected: Some("[1, 1000]".into()),
                actual: Some("5000".into()),
                lifecycle_reason: None,
            }),
            retry_after_ms: None,
        }));
    }

    #[test]
    fn streaming_sequence_round_trips() {
        // a streaming response is a sequence of
        // frames, only the last of which has is_final=true. Round-trip a
        // 3-frame sequence and verify ordering survives.
        let seq: Vec<ResponseBody> = vec![
            ResponseBody::Recall(RecallResponseFrame {
                event_result: None,
                checked_answer: None,
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                relevance: crate::ops::memory::RecallRelevanceWire::Unjudged,
                premise: None,
                memories: vec![],
                sets: Default::default(),
                paths: Default::default(),
                is_final: false,
                cumulative_count: 0,
                estimated_remaining: Some(10),
                settled_through_lsn: 0,
                accepted_write_lsn: 0,
                degraded: None,
            }),
            ResponseBody::Recall(RecallResponseFrame {
                event_result: None,
                checked_answer: None,
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                relevance: crate::ops::memory::RecallRelevanceWire::Unjudged,
                premise: None,
                memories: vec![],
                sets: Default::default(),
                paths: Default::default(),
                is_final: false,
                cumulative_count: 5,
                estimated_remaining: Some(5),
                settled_through_lsn: 0,
                accepted_write_lsn: 0,
                degraded: None,
            }),
            ResponseBody::Recall(RecallResponseFrame {
                event_result: None,
                checked_answer: None,
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                relevance: crate::ops::memory::RecallRelevanceWire::Unjudged,
                premise: None,
                memories: vec![],
                sets: Default::default(),
                paths: Default::default(),
                is_final: true,
                cumulative_count: 10,
                estimated_remaining: Some(0),
                settled_through_lsn: 0,
                accepted_write_lsn: 0,
                degraded: None,
            }),
        ];
        let encoded: Vec<Vec<u8>> = seq.iter().map(ResponseBody::encode).collect();
        let decoded: Vec<ResponseBody> = encoded
            .iter()
            .map(|b| ResponseBody::decode(Opcode::RecallResp, b).expect("decode streaming frame"))
            .collect();
        assert_eq!(decoded, seq);
        // Ordering: only the third frame is final.
        assert_eq!(
            decoded
                .iter()
                .map(ResponseBody::is_final)
                .collect::<Vec<_>>(),
            vec![Some(false), Some(false), Some(true)],
        );
    }

    #[test]
    fn is_final_signals_streaming_variants() {
        // Streaming variants report Some(...).
        assert_eq!(
            ResponseBody::Recall(RecallResponseFrame {
                event_result: None,
                checked_answer: None,
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                relevance: crate::ops::memory::RecallRelevanceWire::Unjudged,
                premise: None,
                memories: vec![],
                sets: Default::default(),
                paths: Default::default(),
                is_final: true,
                cumulative_count: 0,
                estimated_remaining: None,
                settled_through_lsn: 0,
                accepted_write_lsn: 0,
                degraded: None,
            })
            .is_final(),
            Some(true)
        );
        // Unary variants report None.
        assert_eq!(
            ResponseBody::Pong(PongResponse {
                client_timestamp_unix_nanos: 0,
                server_timestamp_unix_nanos: 0,
            })
            .is_final(),
            None
        );
        // Subscription events are open-ended; body has no is_final field.
        assert_eq!(
            ResponseBody::SubscribeEvent(SubscriptionEvent {
                event_type: EventType::Encoded,
                memory_id: Some(sample_memory_id()),
                session_id: 0,
                text: String::new(),
                kind: MemoryKindWire::Episodic,
                salience: 0.0,
                timestamp_unix_nanos: 0,
                lsn: 0,
                graph_payload: None,
                edge_payload: None,
                journal: None,
            })
            .is_final(),
            None
        );
    }

    #[test]
    fn decode_with_request_opcode_returns_unknown() {
        let any_bytes = vec![0u8; 8];
        let err = ResponseBody::decode(Opcode::EncodeReq, &any_bytes).unwrap_err();
        assert!(matches!(err, ProtocolError::UnknownOpcode(_)));
    }

    #[test]
    fn decode_garbage_returns_malformed() {
        let garbage = vec![0xAAu8; 64];
        let err = ResponseBody::decode(Opcode::EncodeResp, &garbage).unwrap_err();
        assert!(matches!(err, ProtocolError::MalformedPayload(_)));
    }

    #[test]
    fn handshake_response_bodies_round_trip() {
        use crate::connection::handshake::{
            AuthMethod, AuthOkPayload, HelloCapabilities, ServerFeatures, SpacePermissions,
            WelcomePayload,
        };

        let welcome = ResponseBody::Welcome(WelcomePayload {
            server_id: "brain-server/0.5.0".into(),
            connection_id: sample_uuid(20),
            capabilities: HelloCapabilities { streaming: true },
            server_features: ServerFeatures {
                max_payload_size: 16 * 1024 * 1024 - 1,
                max_concurrent_streams: 1024,
                idle_timeout_seconds: 300,
                auth_methods: vec![AuthMethod::Token, AuthMethod::Mtls],
            },
        });
        let auth_ok = ResponseBody::AuthOk(AuthOkPayload {
            space_id: sample_uuid(21),
            space_name: Some("support".to_string()),
            bound_shard_id: 5,
            permissions: SpacePermissions {
                can_encode: true,
                can_recall: true,
                can_plan: true,
                can_reason: true,
                can_forget: true,
                can_admin: false,
                can_act_as: false,
                can_resolve: false,
            },
            namespace: "acme".to_string(),
            server_time_unix_nanos: 1_700_000_000_000_000_000,
        });

        for body in [welcome, auth_ok] {
            let bytes = body.encode();
            let decoded = ResponseBody::decode(body.opcode(), &bytes).unwrap();
            assert_eq!(decoded, body);
        }
    }
}
