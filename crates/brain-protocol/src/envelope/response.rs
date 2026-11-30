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
//! (`RECALL_RESP`, `PLAN_RESP`, `REASON_RESP`, `SUBSCRIBE_EVENT`,
//! `ADMIN_MIGRATE_EMBEDDINGS_RESP`, `ADMIN_LIST_TOMBSTONED_RESP`). Each
//! emitted frame is one variant payload; the *last* frame of a stream
//! sets the header's `EOS` flag and the body's `is_final = true`.
//! [`ResponseBody::is_final`] surfaces the body-side signal so a
//! Frame-layer dispatcher can cross-check against the header.
//!
//! ## ERROR-frame mirror enums
//!
//! The ERROR body ties to `ErrorCode` / `ErrorCategory`. Those enums
//! live in [`crate::error`] and are intentionally `#[non_exhaustive]`
//! for forward-compat. ERROR classification fields are open integers so an
//! unfamiliar value does not destroy the rest of the frame; the `*Wire`
//! enums provide the known construction vocabulary and boundary conversions.

use crate::codec::cbor::{from_cbor_bytes, to_cbor_bytes};
use crate::codec::opcode::Opcode;
use crate::connection::handshake::{AuthOkPayload, WelcomePayload};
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
pub use crate::ops::relation::*;
pub use crate::ops::session::*;
pub use crate::ops::space::*;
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
    /// Paginated enumeration page. Single-frame in v1; a later cut may
    /// split into per-batch streaming.
    MemoryList(MemoryListResponseFrame),
    MemoryInspect(MemoryInspectResponse),
    /// Paginated typed-graph export page (nodes + edges). Single-frame in
    /// v1; nodes/edges may repeat across pages (dedup by id).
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
    AdminStats(AdminStatsResponse),
    AdminSnapshot(AdminSnapshotResponse),
    AdminRestore(AdminRestoreResponse),
    AdminIntegrityCheck(AdminIntegrityCheckResponse),
    AdminMigrateEmbeddings(AdminMigrateEmbeddingsResponseFrame),
    AdminCreateSession(AdminCreateSessionResponse),
    AdminRenameSession(AdminRenameSessionResponse),
    AdminMoveMemory(AdminMoveMemoryResponse),
    AdminReclassify(AdminReclassifyResponse),
    AdminListTombstoned(AdminListTombstonedResponseFrame),
    AdminListMergeProposals(AdminListMergeProposalsResponse),
    AdminApproveMerge(AdminApproveMergeResponse),
    AdminRejectMerge(AdminRejectMergeResponse),
    AdminListPendingContradictions(AdminListPendingContradictionsResponse),
    AdminBackfill(AdminBackfillResponse),
    AdminBackfillCancel(AdminBackfillCancelResponse),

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
    /// Single-frame snapshot in v1; a later cut splits into streaming.
    StatementHistory(StatementHistoryResponseFrame),
    /// Single-frame snapshot in v1; a later cut splits into streaming.
    StatementList(StatementListResponseFrame),
    StatementResolveConflict(StatementResolveConflictResponse),
    StatementVoid(StatementVoidResponse),
    StatementRetier(StatementRetierResponse),

    // Relation ops.
    RelationCreate(RelationCreateResponse),
    RelationGet(RelationGetResponse),
    RelationSupersede(RelationSupersedeResponse),
    RelationTombstone(RelationTombstoneResponse),
    /// Single-frame snapshot in v1; a later cut splits into streaming.
    RelationListFrom(RelationListFromResponseFrame),
    /// Single-frame snapshot in v1; a later cut splits into streaming.
    RelationListTo(RelationListToResponseFrame),
    /// Single-frame snapshot in v1; a later cut splits into streaming.
    RelationTraverse(RelationTraverseResponseFrame),

    // Schema ops.
    SchemaUpload(SchemaUploadResponse),
    SchemaGet(SchemaGetResponse),
    /// Single-frame snapshot in v1; a later cut may split into streaming.
    SchemaList(SchemaListResponseFrame),
    SchemaValidate(SchemaValidateResponse),
    SchemaReplace(SchemaReplaceResponse),
    SchemaDrop(SchemaDropResponse),

    // Extractor introspection (read-only).
    /// Single-frame snapshot in v1.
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
    SpaceDelete(SpaceDeleteResponse),
    SessionCreate(SessionCreateResponse),
    SessionList(SessionListResponse),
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
            Self::AdminStats(_) => Opcode::AdminStatsResp,
            Self::AdminSnapshot(_) => Opcode::AdminSnapshotResp,
            Self::AdminRestore(_) => Opcode::AdminRestoreResp,
            Self::AdminIntegrityCheck(_) => Opcode::AdminIntegrityCheckResp,
            Self::AdminMigrateEmbeddings(_) => Opcode::AdminMigrateEmbeddingsResp,
            Self::AdminCreateSession(_) => Opcode::AdminCreateSessionResp,
            Self::AdminRenameSession(_) => Opcode::AdminRenameSessionResp,
            Self::AdminMoveMemory(_) => Opcode::AdminMoveMemoryResp,
            Self::AdminReclassify(_) => Opcode::AdminReclassifyResp,
            Self::AdminListTombstoned(_) => Opcode::AdminListTombstonedResp,
            Self::AdminListMergeProposals(_) => Opcode::AdminListMergeProposalsResp,
            Self::AdminApproveMerge(_) => Opcode::AdminApproveMergeResp,
            Self::AdminRejectMerge(_) => Opcode::AdminRejectMergeResp,
            Self::AdminListPendingContradictions(_) => Opcode::AdminListPendingContradictionsResp,
            Self::AdminBackfill(_) => Opcode::AdminBackfillResp,
            Self::AdminBackfillCancel(_) => Opcode::AdminBackfillCancelResp,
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
            Self::SpaceDelete(_) => Opcode::SpaceDeleteResp,
            Self::SessionCreate(_) => Opcode::SessionCreateResp,
            Self::SessionList(_) => Opcode::SessionListResp,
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

    /// `Some(is_final)` for streaming variants (recall / plan / reason /
    /// admin-migrate / admin-list-tombstoned). `None` for unary or
    /// open-ended variants — subscription events have no body-side
    /// `is_final` (the EOS flag in the frame header carries it).
    #[must_use]
    pub fn is_final(&self) -> Option<bool> {
        match self {
            Self::Recall(r) => Some(r.is_final),
            Self::Plan(r) => Some(r.is_final),
            Self::Reason(r) => Some(r.is_final),
            Self::AdminMigrateEmbeddings(r) => Some(r.is_final),
            Self::AdminListTombstoned(r) => Some(r.is_final),
            Self::StatementHistory(r) => Some(r.is_final),
            Self::StatementList(r) => Some(r.is_final),
            Self::RelationListFrom(r) => Some(r.is_final),
            Self::RelationListTo(r) => Some(r.is_final),
            Self::RelationTraverse(r) => Some(r.is_final),
            Self::SchemaList(r) => Some(r.is_final),
            Self::ExtractorList(r) => Some(r.is_final),
            Self::MemoryList(r) => Some(r.is_final),
            Self::GraphFetch(r) => Some(r.is_final),
            _ => None,
        }
    }

    /// Encode the structured body to bytes via CBOR. Vector blobs (where
    /// supported) are appended by callers at the [`crate::Frame`] layer.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::Welcome(r) => to_cbor_bytes(r),
            Self::AuthOk(r) => to_cbor_bytes(r),
            Self::Encode(r) => to_cbor_bytes(r),
            Self::EncodeVectorDirect(r) => to_cbor_bytes(r),
            Self::Recall(r) => to_cbor_bytes(r),
            Self::Plan(r) => to_cbor_bytes(r),
            Self::Reason(r) => to_cbor_bytes(r),
            Self::Forget(r) => to_cbor_bytes(r),
            Self::Link(r) => to_cbor_bytes(r),
            Self::Unlink(r) => to_cbor_bytes(r),
            Self::MemoryList(r) => to_cbor_bytes(r),
            Self::MemoryInspect(r) => to_cbor_bytes(r),
            Self::GraphFetch(r) => to_cbor_bytes(r),
            Self::SubscribeEvent(r) => to_cbor_bytes(r),
            Self::Unsubscribe(r) => to_cbor_bytes(r),
            Self::GetCapabilities(r) => to_cbor_bytes(r),
            Self::TxnBegin(r) => to_cbor_bytes(r),
            Self::TxnCommit(r) => to_cbor_bytes(r),
            Self::TxnAbort(r) => to_cbor_bytes(r),
            Self::CancelStreamAck(r) => to_cbor_bytes(r),
            Self::Pong(r) => to_cbor_bytes(r),
            Self::ServerPing(r) => to_cbor_bytes(r),
            Self::AdminStats(r) => to_cbor_bytes(r),
            Self::AdminSnapshot(r) => to_cbor_bytes(r),
            Self::AdminRestore(r) => to_cbor_bytes(r),
            Self::AdminIntegrityCheck(r) => to_cbor_bytes(r),
            Self::AdminMigrateEmbeddings(r) => to_cbor_bytes(r),
            Self::AdminCreateSession(r) => to_cbor_bytes(r),
            Self::AdminRenameSession(r) => to_cbor_bytes(r),
            Self::AdminMoveMemory(r) => to_cbor_bytes(r),
            Self::AdminReclassify(r) => to_cbor_bytes(r),
            Self::AdminListTombstoned(r) => to_cbor_bytes(r),
            Self::AdminListMergeProposals(r) => to_cbor_bytes(r),
            Self::AdminApproveMerge(r) => to_cbor_bytes(r),
            Self::AdminRejectMerge(r) => to_cbor_bytes(r),
            Self::AdminListPendingContradictions(r) => to_cbor_bytes(r),
            Self::AdminBackfill(r) => to_cbor_bytes(r),
            Self::AdminBackfillCancel(r) => to_cbor_bytes(r),
            Self::EntityCreate(r) => to_cbor_bytes(r),
            Self::EntityGet(r) => to_cbor_bytes(r),
            Self::EntityUpdate(r) => to_cbor_bytes(r),
            Self::EntityRename(r) => to_cbor_bytes(r),
            Self::EntityMerge(r) => to_cbor_bytes(r),
            Self::EntityUnmerge(r) => to_cbor_bytes(r),
            Self::EntityResolve(r) => to_cbor_bytes(r),
            Self::EntityList(r) => to_cbor_bytes(r),
            Self::EntityTypeList(r) => to_cbor_bytes(r),
            Self::EntityTombstone(r) => to_cbor_bytes(r),
            Self::StatementCreate(r) => to_cbor_bytes(r),
            Self::StatementGet(r) => to_cbor_bytes(r),
            Self::StatementSupersede(r) => to_cbor_bytes(r),
            Self::StatementTombstone(r) => to_cbor_bytes(r),
            Self::StatementRetract(r) => to_cbor_bytes(r),
            Self::StatementHistory(r) => to_cbor_bytes(r),
            Self::StatementList(r) => to_cbor_bytes(r),
            Self::StatementResolveConflict(r) => to_cbor_bytes(r),
            Self::StatementVoid(r) => to_cbor_bytes(r),
            Self::StatementRetier(r) => to_cbor_bytes(r),
            Self::RelationCreate(r) => to_cbor_bytes(r),
            Self::RelationGet(r) => to_cbor_bytes(r),
            Self::RelationSupersede(r) => to_cbor_bytes(r),
            Self::RelationTombstone(r) => to_cbor_bytes(r),
            Self::RelationListFrom(r) => to_cbor_bytes(r),
            Self::RelationListTo(r) => to_cbor_bytes(r),
            Self::RelationTraverse(r) => to_cbor_bytes(r),
            Self::SchemaUpload(r) => to_cbor_bytes(r),
            Self::SchemaGet(r) => to_cbor_bytes(r),
            Self::SchemaList(r) => to_cbor_bytes(r),
            Self::SchemaValidate(r) => to_cbor_bytes(r),
            Self::SchemaReplace(r) => to_cbor_bytes(r),
            Self::SchemaDrop(r) => to_cbor_bytes(r),
            Self::ExtractorList(r) => to_cbor_bytes(r),
            Self::QueryExplain(r) => to_cbor_bytes(r),
            Self::QueryTrace(r) => to_cbor_bytes(r),
            Self::MaterializeProcedural(r) => to_cbor_bytes(r),
            Self::SpaceCreate(r) => to_cbor_bytes(r),
            Self::SpaceList(r) => to_cbor_bytes(r),
            Self::SpaceDelete(r) => to_cbor_bytes(r),
            Self::SessionCreate(r) => to_cbor_bytes(r),
            Self::SessionList(r) => to_cbor_bytes(r),
            Self::SessionDelete(r) => to_cbor_bytes(r),
            Self::LlmCredentialPut(r) => to_cbor_bytes(r),
            Self::LlmCredentialGet(r) => to_cbor_bytes(r),
            Self::LlmCredentialDelete(r) => to_cbor_bytes(r),
            Self::LlmCredentialVerify(r) => to_cbor_bytes(r),
            Self::EmbedCredentialPut(r) => to_cbor_bytes(r),
            Self::EmbedCredentialGet(r) => to_cbor_bytes(r),
            Self::EmbedCredentialDelete(r) => to_cbor_bytes(r),
            Self::Error(r) => to_cbor_bytes(r),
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
            Opcode::RecallResp => Self::Recall(from_cbor_bytes(bytes)?),
            Opcode::PlanResp => Self::Plan(from_cbor_bytes(bytes)?),
            Opcode::ReasonResp => Self::Reason(from_cbor_bytes(bytes)?),
            Opcode::ForgetResp => Self::Forget(from_cbor_bytes(bytes)?),
            Opcode::LinkResp => Self::Link(from_cbor_bytes(bytes)?),
            Opcode::UnlinkResp => Self::Unlink(from_cbor_bytes(bytes)?),
            Opcode::MemoryListResp => Self::MemoryList(from_cbor_bytes(bytes)?),
            Opcode::MemoryInspectResp => Self::MemoryInspect(from_cbor_bytes(bytes)?),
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
            Opcode::AdminStatsResp => Self::AdminStats(from_cbor_bytes(bytes)?),
            Opcode::AdminSnapshotResp => Self::AdminSnapshot(from_cbor_bytes(bytes)?),
            Opcode::AdminRestoreResp => Self::AdminRestore(from_cbor_bytes(bytes)?),
            Opcode::AdminIntegrityCheckResp => Self::AdminIntegrityCheck(from_cbor_bytes(bytes)?),
            Opcode::AdminMigrateEmbeddingsResp => {
                Self::AdminMigrateEmbeddings(from_cbor_bytes(bytes)?)
            }
            Opcode::AdminCreateSessionResp => Self::AdminCreateSession(from_cbor_bytes(bytes)?),
            Opcode::AdminRenameSessionResp => Self::AdminRenameSession(from_cbor_bytes(bytes)?),
            Opcode::AdminMoveMemoryResp => Self::AdminMoveMemory(from_cbor_bytes(bytes)?),
            Opcode::AdminReclassifyResp => Self::AdminReclassify(from_cbor_bytes(bytes)?),
            Opcode::AdminListTombstonedResp => Self::AdminListTombstoned(from_cbor_bytes(bytes)?),
            Opcode::AdminListMergeProposalsResp => {
                Self::AdminListMergeProposals(from_cbor_bytes(bytes)?)
            }
            Opcode::AdminApproveMergeResp => Self::AdminApproveMerge(from_cbor_bytes(bytes)?),
            Opcode::AdminRejectMergeResp => Self::AdminRejectMerge(from_cbor_bytes(bytes)?),
            Opcode::AdminListPendingContradictionsResp => {
                Self::AdminListPendingContradictions(from_cbor_bytes(bytes)?)
            }
            Opcode::AdminBackfillResp => Self::AdminBackfill(from_cbor_bytes(bytes)?),
            Opcode::AdminBackfillCancelResp => Self::AdminBackfillCancel(from_cbor_bytes(bytes)?),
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
            Opcode::SpaceDeleteResp => Self::SpaceDelete(from_cbor_bytes(bytes)?),
            Opcode::SessionCreateResp => Self::SessionCreate(from_cbor_bytes(bytes)?),
            Opcode::SessionListResp => Self::SessionList(from_cbor_bytes(bytes)?),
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
    use super::*;
    use crate::envelope::request::{
        EdgeKindWire, ForgetMode, MemoryKindWire, WireMemoryId, WireUuid,
    };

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
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            edges_out_count: 3,
            embedding_model_fp: [0xBB; 16],
            pending_stages: vec![
                StageKind::AutoEdge,
                StageKind::TemporalEdge,
                StageKind::Extractor,
            ],
            has_active_schema: true,
            trace: None,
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
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            edges_out_count: 0,
            embedding_model_fp: [0xBB; 16],
            pending_stages: Vec::new(),
            has_active_schema: false,
            trace: None,
        }));
    }

    #[test]
    fn recall_response_round_trips() {
        round_trip(ResponseBody::Recall(RecallResponseFrame {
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
                state: ClaimStateWire::Current,
                tier: 2,
                confidence: 0.91,
                valid_from_unix_nanos: 1_700_000_000_000_000_000,
                valid_to_unix_nanos: 0,
                evidence: vec![sample_memory_id()],
            }],
            claims_next_cursor: Vec::new(),
            evidence_complete: true,
            memories: vec![MemoryResult {
                memory_id: sample_memory_id(),
                text: "first result".into(),
                similarity_score: 0.92,
                confidence: 0.85,
                salience: 0.5,
                kind: MemoryKindWire::Episodic,
                space_id: sample_uuid(42),
                session_id: 1_u64,
                created_at_unix_nanos: 1_700_000_000_000_000_000,
                last_accessed_at_unix_nanos: 1_700_000_001_000_000_000,
                contributing_retrievers: vec![
                    crate::shared::enums::RetrieverNameWire::Semantic,
                    crate::shared::enums::RetrieverNameWire::Lexical,
                ],
                fused_score: 0.0164,
                rerank_score: Some(2.31),
                edges: Some(vec![EdgeView {
                    target: sample_memory_id(),
                    kind: EdgeKindWire::Caused,
                    weight: 0.9,
                }]),
                salience_initial: 0.7,
                access_count: 5,
                lsn: 100,
                flags: 0x1,
                consolidated_at_unix_nanos: None,
                occurred_at_unix_nanos: Some(1_699_990_000_000_000_000),
                edges_out_count: 2,
                edges_in_count: 3,
                graph: None,
            }],
            is_final: false,
            cumulative_count: 1,
            estimated_remaining: Some(9),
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
            shape: AnswerShapeWire::Empty,
            shape_disposition: ShapeDispositionWire::Honoured,
            empty_reason: Some(EmptyReasonWire::NoCell),
            emptied_by_state: None,
            cell: None,
            claims: Vec::new(),
            claims_next_cursor: Vec::new(),
            evidence_complete: true,
            memories: Vec::new(),
            is_final: true,
            cumulative_count: 0,
            estimated_remaining: Some(0),
            trace: Some(Box::new(RecallTrace {
                retrievers: vec![
                    RecallTraceRetriever {
                        name: crate::shared::enums::RetrieverNameWire::Semantic,
                        status: RecallTraceRetrieverStatus::Success,
                        status_detail: String::new(),
                        latency_ms: 1.5,
                        candidate_count: 12,
                        candidates: Vec::new(),
                    },
                    RecallTraceRetriever {
                        name: crate::shared::enums::RetrieverNameWire::Graph,
                        status: RecallTraceRetrieverStatus::Skipped,
                        status_detail: "no anchor".into(),
                        latency_ms: 0.0,
                        candidate_count: 0,
                        candidates: Vec::new(),
                    },
                ],
                filter_chain: RecallTraceFilterChain {
                    before: 12,
                    after_type: 12,
                    after_temporal: 10,
                    after_confidence: 8,
                    after_tombstone: 8,
                    after_supersession: 7,
                    after_as_of: 7,
                    after_limit: 5,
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
                fusion: None,
                assembly: RecallTraceAssembly {
                    graph_only_demoted: vec![sample_memory_id()],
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
                },
            })),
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
        round_trip(ResponseBody::Forget(ForgetResponse {
            memory_id: sample_memory_id(),
            was_already_forgotten: false,
            edges_removed: 4,
        }));
    }

    #[test]
    fn subscribe_event_round_trips() {
        round_trip(ResponseBody::SubscribeEvent(SubscriptionEvent {
            event_type: EventType::Encoded,
            memory_id: sample_memory_id(),
            session_id: 2_u64,
            text: "new memory".into(),
            kind: MemoryKindWire::Episodic,
            salience: 0.5,
            timestamp_unix_nanos: 1_700_000_000_000_000_000,
            lsn: 1234,
            graph_payload: None,
            edge_payload: None,
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
        }));
    }

    #[test]
    fn unsubscribe_response_round_trips() {
        round_trip(ResponseBody::Unsubscribe(UnsubscribeResponse {
            target_stream_id: 7,
            final_lsn: 9999,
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
        round_trip(ResponseBody::AdminStats(AdminStatsResponse {
            summary: StatsSummary {
                total_memories: 1_000_000,
                total_active_memories: 999_000,
                total_tombstoned_memories: 1_000,
                total_sessions: 10,
                encode_qps: 100.5,
                recall_qps: 50.25,
                p99_encode_latency_ms: 2.0,
                p99_recall_latency_ms: 5.0,
                resident_memory_bytes: 1024 * 1024 * 1024,
                disk_used_bytes: 10_u64.pow(10),
            },
            per_shard: Some(vec![ShardStats {
                shard_id: 0,
                memory_count: 100_000,
                salience_distribution: SalienceHistogram { buckets: [10; 10] },
                wal_segment_count: 5,
                last_checkpoint_lsn: 1_000_000,
                arena_used_bytes: 1024 * 1024,
            }]),
            per_session: Some(vec![SessionStats {
                session_id: 4_u64,
                name: "default".into(),
                memory_count: 100,
                last_encoded_at_unix_nanos: 1,
                last_recalled_at_unix_nanos: 2,
            }]),
            server_uptime_seconds: 3600,
            server_version: "0.1.0".into(),
        }));
        round_trip(ResponseBody::AdminSnapshot(AdminSnapshotResponse {
            snapshot_id: sample_uuid(5),
            snapshot_name: "nightly".into(),
            snapshot_path: "/var/brain/snapshots/2026-05-10".into(),
            started_at_unix_nanos: 1,
            completed_at_unix_nanos: 2,
            bytes_written: 1_000_000,
            used_reflink: true,
        }));
        round_trip(ResponseBody::AdminRestore(AdminRestoreResponse {
            snapshot_name: "nightly".into(),
            shards_restored: vec![0, 1, 2],
            completed_at_unix_nanos: 3,
            memories_restored: 1_000_000,
        }));
        round_trip(ResponseBody::AdminIntegrityCheck(
            AdminIntegrityCheckResponse {
                scope: crate::envelope::request::CheckScope::Full,
                issues_found: vec![IntegrityIssue {
                    issue_type: IntegrityIssueType::VectorCorruption,
                    affected_memory_id: Some(sample_memory_id()),
                    affected_shard_id: Some(0),
                    description: "vector failed norm check".into(),
                    repaired: false,
                }],
                issues_repaired: 0,
                completed_at_unix_nanos: 4,
            },
        ));
        round_trip(ResponseBody::AdminMigrateEmbeddings(
            AdminMigrateEmbeddingsResponseFrame {
                is_final: false,
                progress: MigrationProgress {
                    total_memories: 100_000,
                    migrated_so_far: 25_000,
                    failed_so_far: 0,
                    current_qps: 1000.0,
                    estimated_remaining_seconds: 75,
                },
                status: None,
            },
        ));
        round_trip(ResponseBody::AdminMigrateEmbeddings(
            AdminMigrateEmbeddingsResponseFrame {
                is_final: true,
                progress: MigrationProgress {
                    total_memories: 100_000,
                    migrated_so_far: 100_000,
                    failed_so_far: 0,
                    current_qps: 0.0,
                    estimated_remaining_seconds: 0,
                },
                status: Some(MigrationStatus::Completed),
            },
        ));
        round_trip(ResponseBody::AdminCreateSession(
            AdminCreateSessionResponse {
                session_id: 6_u64,
                name: "personal".into(),
            },
        ));
        round_trip(ResponseBody::AdminRenameSession(
            AdminRenameSessionResponse {
                session_id: 7_u64,
                new_name: "renamed".into(),
                old_name: "original".into(),
            },
        ));
        round_trip(ResponseBody::AdminMoveMemory(AdminMoveMemoryResponse {
            memory_id: sample_memory_id(),
            new_session_id: 8_u64,
            old_session_id: 9_u64,
        }));
        round_trip(ResponseBody::AdminReclassify(AdminReclassifyResponse {
            memory_id: sample_memory_id(),
            new_kind: MemoryKindWire::Consolidated,
            old_kind: MemoryKindWire::Episodic,
        }));
        round_trip(ResponseBody::AdminListTombstoned(
            AdminListTombstonedResponseFrame {
                memory: TombstonedMemoryInfo {
                    memory_id: sample_memory_id(),
                    text: "forgotten".into(),
                    forgot_at_unix_nanos: 5,
                    forget_mode: ForgetMode::Soft,
                    age_seconds: 3600,
                    eligible_for_reclaim: false,
                },
                is_final: false,
            },
        ));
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
        round_trip(ResponseBody::AdminBackfill(AdminBackfillResponse {
            backfill_id: sample_uuid(31),
            progress: BackfillProgress {
                running: true,
                completed: 12,
                failed: 1,
                skipped_already_completed: 4,
                last_processed_memory_id_present: true,
                last_processed_memory_id: sample_memory_id(),
            },
        }));
        round_trip(ResponseBody::AdminBackfillCancel(
            AdminBackfillCancelResponse {
                backfill_id: sample_uuid(32),
                cancelled: true,
                progress: BackfillProgress::idle(),
            },
        ));
        round_trip(ResponseBody::AdminBackfillCancel(
            AdminBackfillCancelResponse {
                backfill_id: sample_uuid(33),
                cancelled: false,
                progress: BackfillProgress::idle(),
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
            code: ErrorCodeWire::InvalidArgument as u16,
            category: ErrorCategoryWire::Validation as u8,
            message: "field 'top_k' out of range".into(),
            details: Some(ErrorDetails {
                field: Some("top_k".into()),
                expected: Some("[1, 1000]".into()),
                actual: Some("5000".into()),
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
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                memories: vec![],
                is_final: false,
                cumulative_count: 0,
                estimated_remaining: Some(10),
            }),
            ResponseBody::Recall(RecallResponseFrame {
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                memories: vec![],
                is_final: false,
                cumulative_count: 5,
                estimated_remaining: Some(5),
            }),
            ResponseBody::Recall(RecallResponseFrame {
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                memories: vec![],
                is_final: true,
                cumulative_count: 10,
                estimated_remaining: Some(0),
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
                trace: None,
                shape: AnswerShapeWire::Passages,
                shape_disposition: ShapeDispositionWire::NotDeclared,
                empty_reason: None,
                emptied_by_state: None,
                cell: None,
                claims: Vec::new(),
                claims_next_cursor: Vec::new(),
                evidence_complete: true,
                memories: vec![],
                is_final: true,
                cumulative_count: 0,
                estimated_remaining: None,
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
                memory_id: 0,
                session_id: 0,
                text: String::new(),
                kind: MemoryKindWire::Episodic,
                salience: 0.0,
                timestamp_unix_nanos: 0,
                lsn: 0,
                graph_payload: None,
                edge_payload: None,
                stage_kind: None,
                stage_outcome: None,
                stage_payload: None,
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
            chosen_version: 1,
            connection_id: sample_uuid(20),
            capabilities: HelloCapabilities {
                streaming: true,
                compression_zstd: false,
                server_push: false,
            },
            server_features: ServerFeatures {
                max_payload_size: 16 * 1024 * 1024 - 1,
                max_concurrent_streams: 1024,
                idle_timeout_seconds: 300,
                auth_methods: vec![AuthMethod::Token, AuthMethod::Mtls],
            },
        });
        let auth_ok = ResponseBody::AuthOk(AuthOkPayload {
            space_id: sample_uuid(21),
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
