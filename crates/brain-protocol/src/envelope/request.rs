//! Request-frame payload codecs.
//!
//! One variant of [`RequestBody`] per server-bound opcode. Structured
//! fields are CBOR-encoded. The ENCODE_VECTOR_DIRECT_REQ codec adds the
//! raw vector tail after the body's CBOR.
//!
//! ## Wire-domain types
//!
//! Each request struct uses raw representations (`u128` for `MemoryId`,
//! `[u8; 16]` for UUID-shaped IDs, `u8`-mapped enums) so the wire types
//! stay decoupled from `brain-core` value types. Conversion between
//! these wire types and `brain_core` domain types is the operation
//! handler's responsibility.

// `PlanState` and `ObservationInput` use `By*` variant naming that
// mirrors the spec's discriminator phrasing; clippy flags the family as
// same-prefixed. The module-level allow covers it without spreading
// attribute noise.
#![allow(clippy::enum_variant_names)]

use crate::cbor::{from_cbor_bytes, write_cbor};
use crate::codec::opcode::Opcode;
use crate::connection::handshake::{AuthPayload, HelloPayload};
use crate::error::ProtocolError;

// ---------------------------------------------------------------------------
// Helper aliases for spec-domain primitive types as carried on the wire.
// ---------------------------------------------------------------------------

/// 16-byte UUID-shaped identifier (`SpaceId`, `TxnId`).
pub type WireUuid = [u8; 16];

/// Wire-side `SessionId` — 8 bytes / `u64`.
pub type WireSessionId = u64;

/// Packed `MemoryId` (shard 16 + slot 48 + version 32 + reserved 32,
/// all rolled into a `u128`).
pub type WireMemoryId = u128;

// Per-op-family request payload structs live in `crate::ops` and
// `crate::connection`. Bring them in here so the `RequestBody` variants
// can address them by short name, and re-export them so external
// callers can still address them as `brain_protocol::envelope::request::X`.
pub use crate::connection::stream::{
    ByeRequest, CancelStreamRequest, ClientPongRequest, PingRequest,
};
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
pub use crate::ops::receipt_lookup::ReceiptLookupRequest;
pub use crate::ops::relation::*;
pub use crate::ops::session::*;
pub use crate::ops::space::*;
pub use crate::ops::space_state::{SpaceStateRequest, SpaceStatusRequest};
pub use crate::ops::statement::*;
pub use crate::ops::subscribe::*;
pub use crate::ops::txn::*;
pub use crate::schema::ops::*;
pub use crate::shared::enums::*;
pub use crate::shared::primitives::*;

/// One variant per server-bound opcode. The variant carries the
/// structured payload. ENCODE_VECTOR_DIRECT_REQ also carries the raw
/// vector tail after its body map.
#[derive(Clone, Debug, PartialEq)]
pub enum RequestBody {
    /// Opening handshake frame (connection-level, stream 0).
    Hello(HelloPayload),
    /// Authentication frame following WELCOME.
    Auth(AuthPayload),
    Encode(EncodeRequest),
    EncodeVectorDirect(EncodeVectorDirectRequest),
    Recall(RecallRequest),
    Plan(PlanRequest),
    Reason(ReasonRequest),
    Forget(ForgetRequest),
    Link(LinkRequest),
    Unlink(UnlinkRequest),
    MemoryList(MemoryListRequest),
    MemoryInspect(MemoryInspectRequest),
    MemoryGet(MemoryGetRequest),
    MemorySimilar(MemorySimilarRequest),
    MemorySpeakers(MemorySpeakersRequest),
    MemoryHistory(MemoryHistoryRequest),
    MemoryRelated(MemoryRelatedRequest),
    MemorySupersede(MemorySupersedeRequest),
    Restore(RestoreRequest),
    Reextract(ReextractRequest),
    MemoryFeedback(MemoryFeedbackRequest),
    GraphFetch(GraphFetchRequest),
    Subscribe(SubscribeRequest),
    Unsubscribe(UnsubscribeRequest),
    GetCapabilities(GetCapabilitiesRequest),
    TxnBegin(TxnBeginRequest),
    TxnCommit(TxnCommitRequest),
    TxnAbort(TxnAbortRequest),
    CancelStream(CancelStreamRequest),
    Ping(PingRequest),
    ClientPong(ClientPongRequest),
    Bye(ByeRequest),
    AdminListMergeProposals(AdminListMergeProposalsRequest),
    AdminApproveMerge(AdminApproveMergeRequest),
    AdminRejectMerge(AdminRejectMergeRequest),
    AdminListPendingContradictions(AdminListPendingContradictionsRequest),

    // Typed-graph namespace.
    EntityCreate(EntityCreateRequest),
    EntityGet(EntityGetRequest),
    EntityUpdate(EntityUpdateRequest),
    EntityRename(EntityRenameRequest),
    EntityMerge(EntityMergeRequest),
    EntityUnmerge(EntityUnmergeRequest),
    EntityResolve(EntityResolveRequest),
    EntityList(EntityListRequest),
    EntityTypeList(EntityTypeListRequest),
    EntityTombstone(EntityTombstoneRequest),

    // Statement ops.
    StatementCreate(StatementCreateRequest),
    StatementGet(StatementGetRequest),
    StatementSupersede(StatementSupersedeRequest),
    StatementTombstone(StatementTombstoneRequest),
    StatementRetract(StatementRetractRequest),
    StatementHistory(StatementHistoryRequest),
    StatementList(StatementListRequest),
    StatementResolveConflict(StatementResolveConflictRequest),
    StatementVoid(StatementVoidRequest),
    StatementRetier(StatementRetierRequest),

    // Relation ops.
    RelationCreate(RelationCreateRequest),
    RelationGet(RelationGetRequest),
    RelationSupersede(RelationSupersedeRequest),
    RelationTombstone(RelationTombstoneRequest),
    RelationListFrom(RelationListFromRequest),
    RelationListTo(RelationListToRequest),
    RelationTraverse(RelationTraverseRequest),

    // Schema ops.
    SchemaUpload(SchemaUploadRequest),
    SchemaGet(SchemaGetRequest),
    SchemaList(SchemaListRequest),
    SchemaValidate(SchemaValidateRequest),
    SchemaReplace(SchemaReplaceRequest),
    SchemaDrop(SchemaDropRequest),

    // Extractor introspection (read-only).
    ExtractorList(ExtractorListRequest),

    // Retrieval query ops.
    QueryExplain(QueryExplainRequest),
    QueryTrace(QueryTraceRequest),

    // Procedural-memory materialization. Reads an space's stored
    // textual Preference claims and renders a system block for
    // LLM prompt injection.
    MaterializeProcedural(MaterializeProceduralRequest),

    // Space & session registry.
    SpaceCreate(SpaceCreateRequest),
    SpaceList(SpaceListRequest),
    ReceiptLookup(ReceiptLookupRequest),
    SpaceState(SpaceStateRequest),
    SpaceStatus(SpaceStatusRequest),
    SpaceDelete(SpaceDeleteRequest),
    SessionCreate(SessionCreateRequest),
    SessionList(SessionListRequest),
    SessionGet(SessionGetRequest),
    SessionDelete(SessionDeleteRequest),

    // A tenant's own LLM provider key, which the model derivation stages
    // bill to.
    LlmCredentialPut(LlmCredentialPutRequest),
    LlmCredentialGet(LlmCredentialGetRequest),
    LlmCredentialDelete(LlmCredentialDeleteRequest),
    LlmCredentialVerify(LlmCredentialVerifyRequest),

    // A tenant's own embedding key, which every write and every semantic
    // read bills to.
    EmbedCredentialPut(EmbedCredentialPutRequest),
    EmbedCredentialGet(EmbedCredentialGetRequest),
    EmbedCredentialDelete(EmbedCredentialDeleteRequest),
}

impl RequestBody {
    /// The opcode this body corresponds to.
    #[must_use]
    pub fn opcode(&self) -> Opcode {
        match self {
            Self::Hello(_) => Opcode::Hello,
            Self::Auth(_) => Opcode::Auth,
            Self::Encode(_) => Opcode::EncodeReq,
            Self::EncodeVectorDirect(_) => Opcode::EncodeVectorDirectReq,
            Self::Recall(_) => Opcode::RecallReq,
            Self::Plan(_) => Opcode::PlanReq,
            Self::Reason(_) => Opcode::ReasonReq,
            Self::Forget(_) => Opcode::ForgetReq,
            Self::Link(_) => Opcode::LinkReq,
            Self::Unlink(_) => Opcode::UnlinkReq,
            Self::MemoryList(_) => Opcode::MemoryListReq,
            Self::MemoryInspect(_) => Opcode::MemoryInspectReq,
            Self::MemoryGet(_) => Opcode::MemoryGetReq,
            Self::MemorySimilar(_) => Opcode::MemorySimilarReq,
            Self::MemorySpeakers(_) => Opcode::MemorySpeakersReq,
            Self::MemoryHistory(_) => Opcode::MemoryHistoryReq,
            Self::MemoryRelated(_) => Opcode::MemoryRelatedReq,
            Self::MemorySupersede(_) => Opcode::MemorySupersedeReq,
            Self::Restore(_) => Opcode::RestoreReq,
            Self::Reextract(_) => Opcode::ReextractReq,
            Self::MemoryFeedback(_) => Opcode::MemoryFeedbackReq,
            Self::GraphFetch(_) => Opcode::GraphFetchReq,
            Self::Subscribe(_) => Opcode::SubscribeReq,
            Self::Unsubscribe(_) => Opcode::UnsubscribeReq,
            Self::GetCapabilities(_) => Opcode::GetCapabilitiesReq,
            Self::TxnBegin(_) => Opcode::TxnBegin,
            Self::TxnCommit(_) => Opcode::TxnCommit,
            Self::TxnAbort(_) => Opcode::TxnAbort,
            Self::CancelStream(_) => Opcode::CancelStream,
            Self::Ping(_) => Opcode::Ping,
            Self::ClientPong(_) => Opcode::ClientPong,
            Self::Bye(_) => Opcode::Bye,
            Self::AdminListMergeProposals(_) => Opcode::AdminListMergeProposalsReq,
            Self::AdminApproveMerge(_) => Opcode::AdminApproveMergeReq,
            Self::AdminRejectMerge(_) => Opcode::AdminRejectMergeReq,
            Self::AdminListPendingContradictions(_) => Opcode::AdminListPendingContradictionsReq,
            Self::EntityCreate(_) => Opcode::EntityCreateReq,
            Self::EntityGet(_) => Opcode::EntityGetReq,
            Self::EntityUpdate(_) => Opcode::EntityUpdateReq,
            Self::EntityRename(_) => Opcode::EntityRenameReq,
            Self::EntityMerge(_) => Opcode::EntityMergeReq,
            Self::EntityUnmerge(_) => Opcode::EntityUnmergeReq,
            Self::EntityResolve(_) => Opcode::EntityResolveReq,
            Self::EntityList(_) => Opcode::EntityListReq,
            Self::EntityTypeList(_) => Opcode::EntityTypeListReq,
            Self::EntityTombstone(_) => Opcode::EntityTombstoneReq,
            Self::StatementCreate(_) => Opcode::StatementCreateReq,
            Self::StatementGet(_) => Opcode::StatementGetReq,
            Self::StatementSupersede(_) => Opcode::StatementSupersedeReq,
            Self::StatementTombstone(_) => Opcode::StatementTombstoneReq,
            Self::StatementRetract(_) => Opcode::StatementRetractReq,
            Self::StatementHistory(_) => Opcode::StatementHistoryReq,
            Self::StatementList(_) => Opcode::StatementListReq,
            Self::StatementResolveConflict(_) => Opcode::StatementResolveConflictReq,
            Self::StatementVoid(_) => Opcode::StatementVoidReq,
            Self::StatementRetier(_) => Opcode::StatementRetierReq,
            Self::RelationCreate(_) => Opcode::RelationCreateReq,
            Self::RelationGet(_) => Opcode::RelationGetReq,
            Self::RelationSupersede(_) => Opcode::RelationSupersedeReq,
            Self::RelationTombstone(_) => Opcode::RelationTombstoneReq,
            Self::RelationListFrom(_) => Opcode::RelationListFromReq,
            Self::RelationListTo(_) => Opcode::RelationListToReq,
            Self::RelationTraverse(_) => Opcode::RelationTraverseReq,
            Self::SchemaUpload(_) => Opcode::SchemaUploadReq,
            Self::SchemaGet(_) => Opcode::SchemaGetReq,
            Self::SchemaList(_) => Opcode::SchemaListReq,
            Self::SchemaValidate(_) => Opcode::SchemaValidateReq,
            Self::SchemaReplace(_) => Opcode::SchemaReplaceReq,
            Self::SchemaDrop(_) => Opcode::SchemaDropReq,
            Self::ExtractorList(_) => Opcode::ExtractorListReq,
            Self::QueryExplain(_) => Opcode::QueryExplainReq,
            Self::QueryTrace(_) => Opcode::QueryTraceReq,
            Self::MaterializeProcedural(_) => Opcode::MaterializeProceduralReq,
            Self::SpaceCreate(_) => Opcode::SpaceCreateReq,
            Self::SpaceList(_) => Opcode::SpaceListReq,
            Self::ReceiptLookup(_) => Opcode::ReceiptLookupReq,
            Self::SpaceState(_) => Opcode::SpaceStateReq,
            Self::SpaceStatus(_) => Opcode::SpaceStatusReq,
            Self::SpaceDelete(_) => Opcode::SpaceDeleteReq,
            Self::SessionCreate(_) => Opcode::SessionCreateReq,
            Self::SessionList(_) => Opcode::SessionListReq,
            Self::SessionGet(_) => Opcode::SessionGetReq,
            Self::SessionDelete(_) => Opcode::SessionDeleteReq,
            Self::LlmCredentialPut(_) => Opcode::LlmCredentialPutReq,
            Self::LlmCredentialGet(_) => Opcode::LlmCredentialGetReq,
            Self::LlmCredentialDelete(_) => Opcode::LlmCredentialDeleteReq,
            Self::LlmCredentialVerify(_) => Opcode::LlmCredentialVerifyReq,
            Self::EmbedCredentialPut(_) => Opcode::EmbedCredentialPutReq,
            Self::EmbedCredentialGet(_) => Opcode::EmbedCredentialGetReq,
            Self::EmbedCredentialDelete(_) => Opcode::EmbedCredentialDeleteReq,
        }
    }

    /// Whether a retry can run the operation again without applying a write.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        match self {
            Self::EntityResolve(request) => !request.allow_create,
            Self::SchemaUpload(request) => request.dry_run,
            Self::Recall(_)
            | Self::Plan(_)
            | Self::Reason(_)
            | Self::MemoryList(_)
            | Self::MemoryInspect(_)
            | Self::MemoryGet(_)
            | Self::MemorySimilar(_)
            | Self::MemorySpeakers(_)
            | Self::MemoryHistory(_)
            | Self::MemoryRelated(_)
            | Self::GraphFetch(_)
            | Self::GetCapabilities(_)
            | Self::AdminListMergeProposals(_)
            | Self::AdminListPendingContradictions(_)
            | Self::EntityGet(_)
            | Self::EntityList(_)
            | Self::EntityTypeList(_)
            | Self::StatementGet(_)
            | Self::StatementHistory(_)
            | Self::StatementList(_)
            | Self::RelationGet(_)
            | Self::RelationListFrom(_)
            | Self::RelationListTo(_)
            | Self::RelationTraverse(_)
            | Self::SchemaGet(_)
            | Self::SchemaList(_)
            | Self::SchemaValidate(_)
            | Self::ExtractorList(_)
            | Self::QueryExplain(_)
            | Self::QueryTrace(_)
            | Self::MaterializeProcedural(_)
            | Self::SpaceList(_)
            | Self::SpaceState(_)
            | Self::SpaceStatus(_)
            | Self::ReceiptLookup(_)
            | Self::SessionList(_)
            | Self::SessionGet(_)
            | Self::LlmCredentialGet(_)
            | Self::LlmCredentialVerify(_)
            | Self::EmbedCredentialGet(_) => true,
            _ => false,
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
            Self::Hello(r) => write_cbor(r, buffer),
            Self::Auth(r) => write_cbor(r, buffer),
            Self::Encode(r) => write_cbor(r, buffer),
            Self::EncodeVectorDirect(r) => {
                write_cbor(r, buffer);
                crate::cbor::append_f32_le(&r.vector, buffer);
            }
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
            Self::Subscribe(r) => write_cbor(r, buffer),
            Self::Unsubscribe(r) => write_cbor(r, buffer),
            Self::GetCapabilities(r) => write_cbor(r, buffer),
            Self::TxnBegin(r) => write_cbor(r, buffer),
            Self::TxnCommit(r) => write_cbor(r, buffer),
            Self::TxnAbort(r) => write_cbor(r, buffer),
            Self::CancelStream(r) => write_cbor(r, buffer),
            Self::Ping(r) => write_cbor(r, buffer),
            Self::ClientPong(r) => write_cbor(r, buffer),
            Self::Bye(r) => write_cbor(r, buffer),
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
        }
    }

    /// Decode `bytes` as the request body for the given server-bound
    /// `opcode`. Returns [`ProtocolError::UnknownOpcode`] for opcodes that
    /// don't carry a request body (responses, error frames).
    /// Both ENCODE bodies accept only the declared client fields. Source
    /// context that depends on the utterance is validated during admission.
    pub fn decode(opcode: Opcode, bytes: &[u8]) -> Result<Self, ProtocolError> {
        Ok(match opcode {
            Opcode::Hello => Self::Hello(from_cbor_bytes(bytes)?),
            Opcode::Auth => Self::Auth(from_cbor_bytes(bytes)?),
            Opcode::EncodeReq => Self::Encode(from_cbor_bytes(bytes)?),
            Opcode::EncodeVectorDirectReq => {
                let (mut req, consumed) = crate::cbor::from_cbor_prefix::<
                    crate::ops::memory::EncodeVectorDirectRequest,
                >(bytes)?;
                req.vector = crate::cbor::le_bytes_to_f32_vec(&bytes[consumed..])?;
                Self::EncodeVectorDirect(req)
            }
            Opcode::RecallReq => Self::Recall(from_cbor_bytes(bytes)?),
            Opcode::PlanReq => Self::Plan(from_cbor_bytes(bytes)?),
            Opcode::ReasonReq => Self::Reason(from_cbor_bytes(bytes)?),
            Opcode::ForgetReq => Self::Forget(from_cbor_bytes(bytes)?),
            Opcode::LinkReq => Self::Link(from_cbor_bytes(bytes)?),
            Opcode::UnlinkReq => Self::Unlink(from_cbor_bytes(bytes)?),
            Opcode::MemoryListReq => Self::MemoryList(from_cbor_bytes(bytes)?),
            Opcode::MemoryInspectReq => Self::MemoryInspect(from_cbor_bytes(bytes)?),
            Opcode::MemoryGetReq => Self::MemoryGet(from_cbor_bytes(bytes)?),
            Opcode::MemorySimilarReq => Self::MemorySimilar(from_cbor_bytes(bytes)?),
            Opcode::MemorySpeakersReq => Self::MemorySpeakers(from_cbor_bytes(bytes)?),
            Opcode::MemoryHistoryReq => Self::MemoryHistory(from_cbor_bytes(bytes)?),
            Opcode::MemoryRelatedReq => Self::MemoryRelated(from_cbor_bytes(bytes)?),
            Opcode::MemorySupersedeReq => Self::MemorySupersede(from_cbor_bytes(bytes)?),
            Opcode::RestoreReq => Self::Restore(from_cbor_bytes(bytes)?),
            Opcode::ReextractReq => Self::Reextract(from_cbor_bytes(bytes)?),
            Opcode::MemoryFeedbackReq => Self::MemoryFeedback(from_cbor_bytes(bytes)?),
            Opcode::GraphFetchReq => Self::GraphFetch(from_cbor_bytes(bytes)?),
            Opcode::SubscribeReq => Self::Subscribe(from_cbor_bytes(bytes)?),
            Opcode::UnsubscribeReq => Self::Unsubscribe(from_cbor_bytes(bytes)?),
            Opcode::GetCapabilitiesReq => Self::GetCapabilities(from_cbor_bytes(bytes)?),
            Opcode::TxnBegin => Self::TxnBegin(from_cbor_bytes(bytes)?),
            Opcode::TxnCommit => Self::TxnCommit(from_cbor_bytes(bytes)?),
            Opcode::TxnAbort => Self::TxnAbort(from_cbor_bytes(bytes)?),
            Opcode::CancelStream => Self::CancelStream(from_cbor_bytes(bytes)?),
            Opcode::Ping => Self::Ping(from_cbor_bytes(bytes)?),
            Opcode::ClientPong => Self::ClientPong(from_cbor_bytes(bytes)?),
            Opcode::Bye => Self::Bye(from_cbor_bytes(bytes)?),
            Opcode::AdminListMergeProposalsReq => {
                Self::AdminListMergeProposals(from_cbor_bytes(bytes)?)
            }
            Opcode::AdminApproveMergeReq => Self::AdminApproveMerge(from_cbor_bytes(bytes)?),
            Opcode::AdminRejectMergeReq => Self::AdminRejectMerge(from_cbor_bytes(bytes)?),
            Opcode::AdminListPendingContradictionsReq => {
                Self::AdminListPendingContradictions(from_cbor_bytes(bytes)?)
            }
            Opcode::EntityCreateReq => Self::EntityCreate(from_cbor_bytes(bytes)?),
            Opcode::EntityGetReq => Self::EntityGet(from_cbor_bytes(bytes)?),
            Opcode::EntityUpdateReq => Self::EntityUpdate(from_cbor_bytes(bytes)?),
            Opcode::EntityRenameReq => Self::EntityRename(from_cbor_bytes(bytes)?),
            Opcode::EntityMergeReq => Self::EntityMerge(from_cbor_bytes(bytes)?),
            Opcode::EntityUnmergeReq => Self::EntityUnmerge(from_cbor_bytes(bytes)?),
            Opcode::EntityResolveReq => Self::EntityResolve(from_cbor_bytes(bytes)?),
            Opcode::EntityListReq => Self::EntityList(from_cbor_bytes(bytes)?),
            Opcode::EntityTypeListReq => Self::EntityTypeList(from_cbor_bytes(bytes)?),
            Opcode::EntityTombstoneReq => Self::EntityTombstone(from_cbor_bytes(bytes)?),
            Opcode::StatementCreateReq => Self::StatementCreate(from_cbor_bytes(bytes)?),
            Opcode::StatementGetReq => Self::StatementGet(from_cbor_bytes(bytes)?),
            Opcode::StatementSupersedeReq => Self::StatementSupersede(from_cbor_bytes(bytes)?),
            Opcode::StatementTombstoneReq => Self::StatementTombstone(from_cbor_bytes(bytes)?),
            Opcode::StatementRetractReq => Self::StatementRetract(from_cbor_bytes(bytes)?),
            Opcode::StatementHistoryReq => Self::StatementHistory(from_cbor_bytes(bytes)?),
            Opcode::StatementListReq => Self::StatementList(from_cbor_bytes(bytes)?),
            Opcode::StatementResolveConflictReq => {
                Self::StatementResolveConflict(from_cbor_bytes(bytes)?)
            }
            Opcode::StatementVoidReq => Self::StatementVoid(from_cbor_bytes(bytes)?),
            Opcode::StatementRetierReq => Self::StatementRetier(from_cbor_bytes(bytes)?),
            Opcode::RelationCreateReq => Self::RelationCreate(from_cbor_bytes(bytes)?),
            Opcode::RelationGetReq => Self::RelationGet(from_cbor_bytes(bytes)?),
            Opcode::RelationSupersedeReq => Self::RelationSupersede(from_cbor_bytes(bytes)?),
            Opcode::RelationTombstoneReq => Self::RelationTombstone(from_cbor_bytes(bytes)?),
            Opcode::RelationListFromReq => Self::RelationListFrom(from_cbor_bytes(bytes)?),
            Opcode::RelationListToReq => Self::RelationListTo(from_cbor_bytes(bytes)?),
            Opcode::RelationTraverseReq => Self::RelationTraverse(from_cbor_bytes(bytes)?),
            Opcode::SchemaUploadReq => Self::SchemaUpload(from_cbor_bytes(bytes)?),
            Opcode::SchemaGetReq => Self::SchemaGet(from_cbor_bytes(bytes)?),
            Opcode::SchemaListReq => Self::SchemaList(from_cbor_bytes(bytes)?),
            Opcode::SchemaValidateReq => Self::SchemaValidate(from_cbor_bytes(bytes)?),
            Opcode::SchemaReplaceReq => Self::SchemaReplace(from_cbor_bytes(bytes)?),
            Opcode::SchemaDropReq => Self::SchemaDrop(from_cbor_bytes(bytes)?),
            Opcode::ExtractorListReq => Self::ExtractorList(from_cbor_bytes(bytes)?),
            Opcode::QueryExplainReq => Self::QueryExplain(from_cbor_bytes(bytes)?),
            Opcode::QueryTraceReq => Self::QueryTrace(from_cbor_bytes(bytes)?),
            Opcode::MaterializeProceduralReq => {
                Self::MaterializeProcedural(from_cbor_bytes(bytes)?)
            }
            Opcode::SpaceCreateReq => Self::SpaceCreate(from_cbor_bytes(bytes)?),
            Opcode::SpaceListReq => Self::SpaceList(from_cbor_bytes(bytes)?),
            Opcode::ReceiptLookupReq => Self::ReceiptLookup(from_cbor_bytes(bytes)?),
            Opcode::SpaceStateReq => Self::SpaceState(from_cbor_bytes(bytes)?),
            Opcode::SpaceStatusReq => Self::SpaceStatus(from_cbor_bytes(bytes)?),
            Opcode::SpaceDeleteReq => Self::SpaceDelete(from_cbor_bytes(bytes)?),
            Opcode::SessionCreateReq => Self::SessionCreate(from_cbor_bytes(bytes)?),
            Opcode::SessionListReq => Self::SessionList(from_cbor_bytes(bytes)?),
            Opcode::SessionGetReq => Self::SessionGet(from_cbor_bytes(bytes)?),
            Opcode::SessionDeleteReq => Self::SessionDelete(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialPutReq => Self::LlmCredentialPut(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialGetReq => Self::LlmCredentialGet(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialDeleteReq => Self::LlmCredentialDelete(from_cbor_bytes(bytes)?),
            Opcode::LlmCredentialVerifyReq => Self::LlmCredentialVerify(from_cbor_bytes(bytes)?),
            Opcode::EmbedCredentialPutReq => Self::EmbedCredentialPut(from_cbor_bytes(bytes)?),
            Opcode::EmbedCredentialGetReq => Self::EmbedCredentialGet(from_cbor_bytes(bytes)?),
            Opcode::EmbedCredentialDeleteReq => {
                Self::EmbedCredentialDelete(from_cbor_bytes(bytes)?)
            }
            other => return Err(ProtocolError::UnknownOpcode(other.as_u16())),
        })
    }
}

/// Borrow the effective-identity selector (`act_as`) carried by a
/// request body, if the op is one of the verbs that support acting on
/// behalf of another `(namespace, space_id)`. Every other variant
/// returns `None` — those ops always run as the connection's own
/// key-bound identity and carry no `act_as` field on the wire.
///
/// This is the single point the server consults to decide whether a
/// request wants to override its effective identity; keeping it here
/// (next to `RequestBody`) means new act-as-capable ops are added in
/// exactly one place.
///
/// # Examples
///
/// ```
/// use brain_protocol::{act_as_of, RequestBody, EncodeRequest, ActAs, WaitMode};
///
/// let no_override = RequestBody::Encode(EncodeRequest {
///     text: "hi".into(),
///     session_id: 0,
///     txn_id: None,
///     source_context: None,
///     act_as: None,
///     wait: WaitMode::Ack,
///     allow_duplicates: false,
/// });
/// assert!(act_as_of(&no_override).is_none());
///
/// let with_override = RequestBody::Encode(EncodeRequest {
///     text: "hi".into(),
///     session_id: 0,
///     txn_id: None,
///     source_context: None,
///     act_as: Some(ActAs {
///         namespace: "acme".into(),
///         space: "acme:u1".into(),
///         subject: String::new(),
///         grant: 0,
///     }),
///     wait: WaitMode::Ack,
///     allow_duplicates: false,
/// });
/// assert_eq!(act_as_of(&with_override).map(|a| a.namespace.as_str()), Some("acme"));
/// ```
#[must_use]
pub fn act_as_of(body: &RequestBody) -> Option<&ActAs> {
    match body {
        RequestBody::Encode(r) => r.act_as.as_ref(),
        RequestBody::Recall(r) => r.act_as.as_ref(),
        RequestBody::Forget(r) => r.act_as.as_ref(),
        RequestBody::Plan(r) => r.act_as.as_ref(),
        RequestBody::Reason(r) => r.act_as.as_ref(),
        RequestBody::Link(r) => r.act_as.as_ref(),
        RequestBody::Unlink(r) => r.act_as.as_ref(),
        RequestBody::MemoryList(r) => r.act_as.as_ref(),
        RequestBody::MemoryInspect(r) => r.act_as.as_ref(),
        RequestBody::MemoryGet(r) => r.act_as.as_ref(),
        RequestBody::MemorySimilar(r) => r.act_as.as_ref(),
        RequestBody::MemorySpeakers(r) => r.act_as.as_ref(),
        RequestBody::MemoryHistory(r) => r.act_as.as_ref(),
        RequestBody::MemoryRelated(r) => r.act_as.as_ref(),
        RequestBody::MemorySupersede(r) => r.act_as.as_ref(),
        RequestBody::Restore(r) => r.act_as.as_ref(),
        RequestBody::Reextract(r) => r.act_as.as_ref(),
        RequestBody::MemoryFeedback(r) => r.act_as(),
        RequestBody::GraphFetch(r) => r.act_as.as_ref(),
        RequestBody::EntityCreate(r) => r.act_as.as_ref(),
        RequestBody::EntityGet(r) => r.act_as.as_ref(),
        RequestBody::EntityList(r) => r.act_as.as_ref(),
        RequestBody::EntityTypeList(r) => r.act_as.as_ref(),
        RequestBody::EntityResolve(r) => r.act_as.as_ref(),
        RequestBody::StatementCreate(r) => r.act_as.as_ref(),
        RequestBody::StatementGet(r) => r.act_as.as_ref(),
        RequestBody::StatementList(r) => r.act_as.as_ref(),
        RequestBody::RelationCreate(r) => r.act_as.as_ref(),
        RequestBody::RelationGet(r) => r.act_as.as_ref(),
        RequestBody::RelationListFrom(r) => r.act_as.as_ref(),
        RequestBody::RelationListTo(r) => r.act_as.as_ref(),
        RequestBody::RelationTraverse(r) => r.act_as.as_ref(),
        RequestBody::Subscribe(r) => r.act_as.as_ref(),
        RequestBody::SpaceCreate(r) => r.act_as.as_ref(),
        RequestBody::SpaceList(r) => r.act_as.as_ref(),
        RequestBody::ReceiptLookup(r) => r.act_as.as_ref(),
        RequestBody::SpaceState(r) => r.act_as.as_ref(),
        RequestBody::SpaceStatus(r) => r.act_as.as_ref(),
        RequestBody::SpaceDelete(r) => r.act_as.as_ref(),
        RequestBody::SessionCreate(r) => r.act_as.as_ref(),
        RequestBody::SessionList(r) => r.act_as.as_ref(),
        RequestBody::SessionGet(r) => r.act_as.as_ref(),
        RequestBody::SessionDelete(r) => r.act_as.as_ref(),
        RequestBody::LlmCredentialPut(r) => r.act_as.as_ref(),
        RequestBody::LlmCredentialGet(r) => r.act_as.as_ref(),
        RequestBody::LlmCredentialDelete(r) => r.act_as.as_ref(),
        RequestBody::LlmCredentialVerify(r) => r.act_as.as_ref(),
        RequestBody::EmbedCredentialPut(r) => r.act_as.as_ref(),
        RequestBody::EmbedCredentialGet(r) => r.act_as.as_ref(),
        RequestBody::EmbedCredentialDelete(r) => r.act_as.as_ref(),
        // Commit and abort may restate the identity fixed at begin.
        RequestBody::TxnBegin(r) => r.act_as.as_ref(),
        RequestBody::TxnCommit(r) => r.act_as.as_ref(),
        RequestBody::TxnAbort(r) => r.act_as.as_ref(),
        // Capability introspection and the schema family. A shared-pool
        // gateway needs these to run as the tenant: capabilities filters
        // `schema_namespaces` to the effective namespace, and every schema
        // op binds its namespace check to the effective caller. The
        // mutating ones (UPLOAD / REPLACE / DROP) still need SCHEMA_UPLOAD /
        // SCHEMA_ADMIN on the effective caller, which a delegated op only
        // gets via an explicit `act_as.grant` (see `ActAs::grant`).
        RequestBody::GetCapabilities(r) => r.act_as.as_ref(),
        RequestBody::SchemaUpload(r) => r.act_as.as_ref(),
        RequestBody::SchemaGet(r) => r.act_as.as_ref(),
        RequestBody::SchemaList(r) => r.act_as.as_ref(),
        RequestBody::SchemaValidate(r) => r.act_as.as_ref(),
        RequestBody::SchemaReplace(r) => r.act_as.as_ref(),
        RequestBody::SchemaDrop(r) => r.act_as.as_ref(),
        // The typed-graph mutation verbs, the query-introspection pair and
        // the remaining single-space ops. These were the last requests with no
        // `act_as` field, which meant a shared-pool gateway could not offer
        // them to a tenant at all: with nowhere to put the identity they would
        // have run as the gateway's own principal, in the gateway's own space.
        // Each is scoped to the effective `(namespace, space)` like every
        // other delegated op, and the mutating ones still need their bit on
        // the effective caller.
        RequestBody::EntityUpdate(r) => r.act_as.as_ref(),
        RequestBody::EntityRename(r) => r.act_as.as_ref(),
        RequestBody::EntityMerge(r) => r.act_as.as_ref(),
        RequestBody::EntityUnmerge(r) => r.act_as.as_ref(),
        RequestBody::EntityTombstone(r) => r.act_as.as_ref(),
        RequestBody::StatementSupersede(r) => r.act_as.as_ref(),
        RequestBody::StatementTombstone(r) => r.act_as.as_ref(),
        RequestBody::StatementRetract(r) => r.act_as.as_ref(),
        RequestBody::StatementResolveConflict(r) => r.act_as.as_ref(),
        RequestBody::StatementVoid(r) => r.act_as.as_ref(),
        RequestBody::StatementRetier(r) => r.act_as.as_ref(),
        RequestBody::StatementHistory(r) => r.act_as.as_ref(),
        RequestBody::RelationSupersede(r) => r.act_as.as_ref(),
        RequestBody::RelationTombstone(r) => r.act_as.as_ref(),
        RequestBody::ExtractorList(r) => r.act_as.as_ref(),
        RequestBody::QueryExplain(r) => r.act_as.as_ref(),
        RequestBody::QueryTrace(r) => r.act_as.as_ref(),
        RequestBody::MaterializeProcedural(r) => r.act_as.as_ref(),
        RequestBody::EncodeVectorDirect(r) => r.act_as.as_ref(),
        // Exhaustive on purpose: no `_ => None`.
        //
        // Silently dropping an `act_as` is a tenancy violation that returns
        // success — the op runs as the connection's own identity while the
        // caller believes it ran as another. A catch-all made forgetting the
        // arm for a new act-as-capable op invisible; listing every variant
        // makes the compiler refuse to build until someone decides which of
        // the two an op is.
        //
        // These carry no `act_as` field on the wire and always run as the
        // connection's key-bound identity. Three kinds, and the reason differs
        // for each:
        //
        //   - Handshake and stream control (HELLO, AUTH, PING, CLIENT_PONG,
        //     BYE, UNSUBSCRIBE, CANCEL_STREAM). These are properties of the
        //     connection itself; there is no data to scope.
        //   - The ADMIN_* family. Operator ops against the deployment, not
        //     tenant data — they are gated on ADMIN on the connection
        //     principal and deliberately have no delegated form.
        RequestBody::Hello(_) => None,
        RequestBody::Auth(_) => None,
        RequestBody::Unsubscribe(_) => None,
        RequestBody::CancelStream(_) => None,
        RequestBody::Ping(_) => None,
        RequestBody::ClientPong(_) => None,
        RequestBody::Bye(_) => None,
        RequestBody::AdminListMergeProposals(_) => None,
        RequestBody::AdminApproveMerge(_) => None,
        RequestBody::AdminRejectMerge(_) => None,
        RequestBody::AdminListPendingContradictions(_) => None,
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
    use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};
    use ciborium::value::Value;

    use super::*;

    /// Round-trip a `RequestBody` through encode → decode and assert
    /// equality. Used by every per-variant test.
    fn round_trip(body: RequestBody) {
        let bytes = body.encode();
        let decoded = RequestBody::decode(body.opcode(), &bytes)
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
        // Equivalent of `MemoryId::pack(7, 0x12_3456, 42)`.
        ((7u128) << 72) | ((42u128) << 56) | 0x12_3456_u128
    }

    fn sample_source_context() -> crate::ops::assertion_read::SourceContextView {
        let dt = CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).unwrap();
        let context = SourceContext::new(
            SourceContextParts {
                created_at: Some(
                    CreatedAt::new(TimePoint::Civil(dt), TimePrecision::Minute, None).unwrap(),
                ),
                creator: None,
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: Some("en".into()),
                region: Some("AU".into()),
                segments: Vec::new(),
            },
            "hello",
        )
        .unwrap();
        (&context).into()
    }

    #[test]
    fn encode_bodies_refuse_client_ingestion_time_and_retired_source_fields() {
        let encode = RequestBody::Encode(EncodeRequest {
            text: "hello brain".into(),
            session_id: 1,
            txn_id: None,
            source_context: Some(sample_source_context()),
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        });
        let direct = RequestBody::EncodeVectorDirect(EncodeVectorDirectRequest {
            text: "hello brain".into(),
            vector: vec![1.0],
            model_fingerprint: [0xAB; 16],
            session_id: 1,
            kind: MemoryKindWire::Episodic,
            salience_hint: 0.25,
            edges: Vec::new(),
            txn_id: None,
            deduplicate: true,
            source_context: Some(sample_source_context()),
            act_as: None,
        });
        for body in [encode, direct] {
            let bytes = body.encode();
            let (original, consumed) = crate::cbor::from_cbor_prefix::<Value>(&bytes).unwrap();
            let decode_body = |value: &Value| {
                let mut payload = crate::cbor::to_cbor_bytes(value);
                payload.extend_from_slice(&bytes[consumed..]);
                RequestBody::decode(body.opcode(), &payload)
            };
            assert_eq!(decode_body(&original).unwrap(), body);

            for (key, nested) in [
                ("ingested_at", false),
                ("created_at_unix_nanos", false),
                ("occurred_at_unix_nanos", false),
                ("ingested_at", true),
                ("said_at", true),
                ("speaker", true),
            ] {
                let mut value = original.clone();
                let fields = value.as_map_mut().unwrap();
                let fields = if nested {
                    fields
                        .iter_mut()
                        .find(|(name, _)| name.as_text() == Some("source_context"))
                        .unwrap()
                        .1
                        .as_map_mut()
                        .unwrap()
                } else {
                    fields
                };
                fields.push((Value::Text(key.into()), Value::Integer(1.into())));
                assert!(
                    matches!(decode_body(&value), Err(ProtocolError::MalformedPayload(_))),
                    "{key}"
                );
            }
        }
    }

    #[test]
    fn encode_carries_the_declared_creator_kind_and_refuses_one_outside_the_closed_set() {
        use brain_core::nodes::{AgentKind, UtteranceParts};

        let encode = |source_context| {
            RequestBody::Encode(EncodeRequest {
                text: "hello".into(),
                session_id: 1,
                txn_id: None,
                source_context: Some(source_context),
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: false,
            })
        };
        let declared_kind = |body: &RequestBody| match body {
            RequestBody::Encode(request) => request
                .source_context
                .as_ref()
                .unwrap()
                .validate("hello")
                .unwrap()
                .creator_kind(),
            _ => panic!("an encode body"),
        };
        for (kind, wire) in [
            (AgentKind::Person, "person"),
            (AgentKind::Device, "device"),
            (AgentKind::Service, "service"),
        ] {
            let body = encode(
                sample_source_context()
                    .with_utterance(UtteranceParts {
                        creator_kind: Some(kind),
                        ..UtteranceParts::default()
                    })
                    .unwrap(),
            );
            let decoded = RequestBody::decode(body.opcode(), &body.encode()).unwrap();
            assert_eq!(decoded, body);
            assert_eq!(declared_kind(&decoded), Some(kind), "{wire}");
        }
        let undeclared = encode(sample_source_context());
        let decoded = RequestBody::decode(undeclared.opcode(), &undeclared.encode()).unwrap();
        assert_eq!(declared_kind(&decoded), None);

        let bytes = undeclared.encode();
        let (original, consumed) = crate::cbor::from_cbor_prefix::<Value>(&bytes).unwrap();
        for malformed in [
            Value::Text("robot".into()),
            Value::Text("Person".into()),
            Value::Text(String::new()),
            Value::Integer(1.into()),
        ] {
            let mut value = original.clone();
            value
                .as_map_mut()
                .unwrap()
                .iter_mut()
                .find(|(name, _)| name.as_text() == Some("source_context"))
                .unwrap()
                .1
                .as_map_mut()
                .unwrap()
                .push((Value::Text("creator_kind".into()), malformed.clone()));
            let mut payload = crate::cbor::to_cbor_bytes(&value);
            payload.extend_from_slice(&bytes[consumed..]);
            assert!(
                matches!(
                    RequestBody::decode(undeclared.opcode(), &payload),
                    Err(ProtocolError::MalformedPayload(_))
                ),
                "{malformed:?}"
            );
        }
    }

    #[test]
    fn encode_round_trips() {
        round_trip(RequestBody::Encode(EncodeRequest {
            text: "hello brain".into(),
            session_id: 1_u64,
            txn_id: Some(sample_uuid(3)),
            source_context: Some(sample_source_context()),
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }));
    }

    #[test]
    fn encode_round_trips_with_act_as() {
        round_trip(RequestBody::Encode(EncodeRequest {
            text: "hello brain".into(),
            session_id: 1_u64,
            txn_id: None,
            source_context: None,
            act_as: Some(ActAs {
                namespace: "acme".into(),
                space: "acme:space".into(),
                subject: String::new(),
                grant: 0,
            }),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }));
    }

    #[test]
    fn encode_vector_direct_round_trips() {
        // A unit-norm 4-element vector is enough for the wire round
        // trip; the server-side normalisation check lives in the
        // handler and is exercised elsewhere.
        round_trip(RequestBody::EncodeVectorDirect(EncodeVectorDirectRequest {
            text: "hello brain".into(),
            source_context: Some(sample_source_context()),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            model_fingerprint: [0xAB; 16],
            session_id: 1_u64,
            kind: MemoryKindWire::Episodic,
            salience_hint: 0.25,
            edges: vec![EdgeRequest {
                target: sample_memory_id(),
                kind: EdgeKindWire::Caused,
                weight: 0.9,
            }],
            txn_id: Some(sample_uuid(3)),
            deduplicate: true,
            act_as: None,
        }));
    }

    #[test]
    fn recall_round_trips() {
        round_trip(RequestBody::Recall(RecallRequest {
            scope: Default::default(),
            cue_text: "what about budgets".into(),
            subject_name: "Alice".into(),
            max_results: 10,
            confidence_threshold: 0.3,
            session_filter: Some(vec![1_u64, 2_u64]),
            age_bound_unix_nanos: Some(1_700_000_000_000_000_000),
            as_of_record_time_unix_nanos: Some(1_710_000_000_000_000_000),
            kinds: vec![MemoryKindWire::Episodic, MemoryKindWire::Semantic],
            speaker: Some("Alice".into()),
            entity: Some(sample_uuid(9)),
            state: MemoryListStateWire::Forgotten,
            salience_floor: 0.1,
            include_edges: true,
            include_graph: false,
            include_text: true,
            txn_id: None,
            trace: true,
            act_as: None,
            want: Some(WantWire::Singular),
            resolved_cell: Some(ResolvedCell {
                subject: sample_uuid(9),
                predicate: "acme:budget_owner".into(),
            }),
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }));
    }

    #[test]
    fn plan_round_trips_with_each_state_variant() {
        for start in [
            PlanState::ByMemoryId(sample_memory_id()),
            PlanState::ByText("origin".into()),
            PlanState::ByVector {
                offset: 16,
                dim: 384,
            },
        ] {
            round_trip(RequestBody::Plan(PlanRequest {
                start: start.clone(),
                goal: PlanState::ByText("destination".into()),
                budget: PlanBudget {
                    max_steps: 10,
                    max_wall_time_ms: 1_000,
                    max_branches_explored: 100,
                },
                strategy_hint: Some(PlanStrategy::AStar),
                session_filter: None,
                txn_id: None,
                trace: false,
                act_as: None,
            }));
        }
    }

    #[test]
    fn reason_round_trips_with_each_observation_variant() {
        for obs in [
            ObservationInput::ByMemoryId(sample_memory_id()),
            ObservationInput::ByText("an event".into()),
        ] {
            round_trip(RequestBody::Reason(ReasonRequest {
                observation: obs,
                depth: 5,
                confidence_threshold: 0.4,
                session_filter: None,
                max_inferences: 50,
                budget_wall_time_ms: 5_000,
                txn_id: None,
                trace: false,
                act_as: None,
            }));
        }
    }

    #[test]
    fn forget_round_trips() {
        for mode in [ForgetMode::Soft, ForgetMode::Hard] {
            round_trip(RequestBody::Forget(ForgetRequest {
                memory_id: sample_memory_id(),
                mode,
                txn_id: None,
                act_as: None,
            }));
        }
    }

    #[test]
    fn forget_round_trips_with_act_as() {
        round_trip(RequestBody::Forget(ForgetRequest {
            memory_id: sample_memory_id(),
            mode: ForgetMode::Hard,
            txn_id: None,
            act_as: Some(ActAs {
                namespace: "acme".into(),
                space: "acme:space".into(),
                subject: String::new(),
                grant: 0,
            }),
        }));
    }

    #[test]
    fn subscribe_round_trips() {
        round_trip(RequestBody::Subscribe(SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: Some(vec![9_u64]),
                kinds: None,
                similar_to: Some(SimilarityFilter {
                    reference_memory_id: sample_memory_id(),
                    threshold: 0.85,
                }),
                spaces: None,
                memory_ids: None,
            },
            include_history: true,
            from_cursor: Some(SubscriptionCursor {
                generation: [1; 16],
                position: 42,
            }),
            max_inflight: 16,
            act_as: None,
        }));
    }

    #[test]
    fn subscribe_round_trips_with_act_as() {
        round_trip(RequestBody::Subscribe(SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: None,
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 16,
            act_as: Some(ActAs {
                namespace: "acme".into(),
                space: "acme:space".into(),
                subject: String::new(),
                grant: 0,
            }),
        }));
    }

    #[test]
    fn unsubscribe_round_trips() {
        round_trip(RequestBody::Unsubscribe(UnsubscribeRequest {
            target_stream_id: 7,
        }));
    }

    #[test]
    fn txn_lifecycle_round_trips() {
        let id = sample_uuid(10);
        round_trip(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: id,
            timeout_seconds: 60,
            act_as: None,
        }));
        // A delegated begin must round-trip its `act_as` selector too.
        round_trip(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: id,
            timeout_seconds: 60,
            act_as: Some(crate::ops::memory::ActAs {
                namespace: "acme".to_string(),
                space: "support-bot:user123".to_string(),
                subject: String::new(),
                grant: 0,
            }),
        }));
        round_trip(RequestBody::TxnCommit(TxnCommitRequest {
            txn_id: id,
            act_as: None,
        }));
        round_trip(RequestBody::TxnAbort(TxnAbortRequest {
            txn_id: id,
            act_as: None,
        }));
    }

    #[test]
    fn cancel_stream_round_trips() {
        for reason in [
            CancellationReason::ClientUnneeded,
            CancellationReason::Timeout,
            CancellationReason::Other("downstream cancelled".into()),
        ] {
            round_trip(RequestBody::CancelStream(CancelStreamRequest {
                target_stream_id: 9,
                reason,
            }));
        }
    }

    #[test]
    fn get_capabilities_request_round_trips() {
        round_trip(RequestBody::GetCapabilities(GetCapabilitiesRequest {
            act_as: None,
        }));
    }

    #[test]
    fn keepalive_and_bye_round_trip() {
        round_trip(RequestBody::Ping(PingRequest {
            client_timestamp_unix_nanos: 123_456_789,
        }));
        round_trip(RequestBody::ClientPong(ClientPongRequest {
            server_timestamp_unix_nanos: 1,
            client_timestamp_unix_nanos: 2,
        }));
        round_trip(RequestBody::Bye(ByeRequest {
            reason: Some("done".into()),
        }));
        round_trip(RequestBody::Bye(ByeRequest { reason: None }));
    }

    #[test]
    fn admin_round_trips() {
        round_trip(RequestBody::AdminListMergeProposals(
            AdminListMergeProposalsRequest { limit: 50 },
        ));
        round_trip(RequestBody::AdminApproveMerge(AdminApproveMergeRequest {
            proposal_id: [7u8; 16],
        }));
        round_trip(RequestBody::AdminRejectMerge(AdminRejectMergeRequest {
            proposal_id: [7u8; 16],
        }));
        round_trip(RequestBody::AdminListPendingContradictions(
            AdminListPendingContradictionsRequest { limit: 50 },
        ));
    }

    #[test]
    fn handshake_request_bodies_round_trip() {
        use crate::connection::handshake::{
            AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload, MtlsClaim,
        };

        for body in [
            RequestBody::Hello(HelloPayload {
                client_id: "example-client/1.0".into(),
                protocol_version: crate::connection::handshake::PROTOCOL_VERSION,
                capabilities: HelloCapabilities { streaming: true },
            }),
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(b"opaque".to_vec()),
            }),
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Mtls,
                credentials: AuthCredentials::Mtls(MtlsClaim {
                    cert_fingerprint: [9u8; 32],
                    asserted_subject: "CN=client".into(),
                }),
            }),
        ] {
            let bytes = body.encode();
            let decoded = RequestBody::decode(body.opcode(), &bytes).unwrap();
            assert_eq!(decoded, body);
        }
    }

    /// The selector round-trips and is exposed by `act_as_of`.
    #[test]
    fn capabilities_and_schema_ops_carry_act_as() {
        let sel = ActAs {
            namespace: "acme".into(),
            space: "acme:u1".into(),
            subject: String::new(),
            grant: 1 << 4,
        };
        let bodies = [
            RequestBody::GetCapabilities(GetCapabilitiesRequest {
                act_as: Some(sel.clone()),
            }),
            RequestBody::SchemaUpload(SchemaUploadRequest {
                schema_document: "namespace acme\n".into(),
                dry_run: false,
                act_as: Some(sel.clone()),
                scope: crate::SchemaScope::Namespace,
            }),
            RequestBody::SchemaGet(SchemaGetRequest {
                namespace: "acme".into(),
                version: 0,
                act_as: Some(sel.clone()),
            }),
            RequestBody::SchemaList(SchemaListRequest {
                namespace: "acme".into(),
                limit: 0,
                cursor: Vec::new(),
                act_as: Some(sel.clone()),
            }),
            RequestBody::SchemaValidate(SchemaValidateRequest {
                schema_document: "namespace acme\n".into(),
                act_as: Some(sel.clone()),
                scope: Some(SchemaScope::Namespace),
            }),
            RequestBody::SchemaReplace(SchemaReplaceRequest {
                schema_document: "namespace acme\n".into(),
                force_drop_existing: true,
                act_as: Some(sel.clone()),
                scope: SchemaScope::Namespace,
            }),
            RequestBody::SchemaDrop(SchemaDropRequest {
                namespace: "acme".into(),
                target_kind: 0,
                target_name: "p".into(),
                force: false,
                act_as: Some(sel.clone()),
                scope: SchemaScope::Namespace,
            }),
        ];
        for body in bodies {
            assert_eq!(act_as_of(&body), Some(&sel), "{:?}", body.opcode());
            round_trip(body);
        }

        // An absent `act_as` encodes as the empty CBOR map.
        let empty = RequestBody::GetCapabilities(GetCapabilitiesRequest::default());
        assert_eq!(empty.encode(), vec![0xA0]);
        assert_eq!(
            RequestBody::decode(Opcode::GetCapabilitiesReq, &[0xA0]).unwrap(),
            empty
        );
        assert!(act_as_of(&empty).is_none());
    }

    /// `subject` and `grant` are both optional on the `act_as` map: absent →
    /// empty / 0 on decode, empty / 0 → omitted on encode.
    ///
    /// Neither key is in the map when nobody is delegating for an end user or
    /// granting anything, the same way `act_as` itself is absent when nobody
    /// is acting as anyone. What this pins is that the round trip is
    /// byte-identical, so the common two-key selector costs nothing extra on
    /// the wire — a peer that omits them is not required to send them.
    #[test]
    fn act_as_subject_and_grant_are_optional_and_omitted_when_unset() {
        #[derive(serde::Serialize)]
        struct BareActAs<'a> {
            namespace: &'a str,
            space: &'a str,
        }
        let bare = crate::cbor::to_cbor_bytes(&BareActAs {
            namespace: "acme",
            space: "acme:u1",
        });
        let decoded: ActAs = crate::cbor::from_cbor_bytes(&bare).unwrap();
        assert_eq!(decoded.grant, 0);
        assert_eq!(decoded.subject, "");
        assert_eq!(crate::cbor::to_cbor_bytes(&decoded), bare);

        let granted = ActAs {
            grant: 1 << 5,
            ..decoded.clone()
        };
        let bytes = crate::cbor::to_cbor_bytes(&granted);
        assert_ne!(bytes, bare, "a non-zero grant must reach the wire");
        let back: ActAs = crate::cbor::from_cbor_bytes(&bytes).unwrap();
        assert_eq!(back.grant, 1 << 5);

        let for_user = ActAs {
            subject: "user-42".into(),
            ..decoded
        };
        let bytes = crate::cbor::to_cbor_bytes(&for_user);
        assert_ne!(bytes, bare, "a named subject must reach the wire");
        let back: ActAs = crate::cbor::from_cbor_bytes(&bytes).unwrap();
        assert_eq!(back.subject, "user-42");
    }

    #[test]
    fn act_as_of_returns_selector_for_supported_ops() {
        let selector = ActAs {
            namespace: "acme".into(),
            space: "acme:space".into(),
            subject: String::new(),
            grant: 0,
        };

        let encode = RequestBody::Encode(EncodeRequest {
            text: "x".into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: Some(selector.clone()),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        });
        assert_eq!(act_as_of(&encode), Some(&selector));

        let recall = RequestBody::Recall(RecallRequest {
            scope: Default::default(),
            cue_text: "x".into(),
            subject_name: String::new(),
            max_results: 1,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: Default::default(),
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: false,
            txn_id: None,
            trace: false,
            act_as: Some(selector.clone()),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        });
        assert_eq!(act_as_of(&recall), Some(&selector));

        let forget = RequestBody::Forget(ForgetRequest {
            memory_id: sample_memory_id(),
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&forget), Some(&selector));

        let plan = RequestBody::Plan(PlanRequest {
            start: PlanState::ByText("a".into()),
            goal: PlanState::ByText("b".into()),
            budget: PlanBudget {
                max_steps: 1,
                max_wall_time_ms: 1,
                max_branches_explored: 1,
            },
            strategy_hint: None,
            session_filter: None,
            txn_id: None,
            trace: false,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&plan), Some(&selector));

        let reason = RequestBody::Reason(ReasonRequest {
            observation: ObservationInput::ByText("x".into()),
            depth: 1,
            confidence_threshold: 0.0,
            session_filter: None,
            max_inferences: 1,
            budget_wall_time_ms: 1,
            txn_id: None,
            trace: false,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&reason), Some(&selector));

        let link = RequestBody::Link(LinkRequest {
            source: sample_memory_id(),
            target: sample_memory_id(),
            kind: EdgeKindWire::Caused,
            weight: 1.0,
            txn_id: None,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&link), Some(&selector));

        let unlink = RequestBody::Unlink(UnlinkRequest {
            source: sample_memory_id(),
            target: sample_memory_id(),
            kind: EdgeKindWire::Caused,
            txn_id: None,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&unlink), Some(&selector));

        let entity_create = RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: 1,
            canonical_name: "Ada".into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&entity_create), Some(&selector));

        let entity_resolve = RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Ada".into(),
            resolution_context: String::new(),
            entity_type_hint: 0,
            allow_create: false,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&entity_resolve), Some(&selector));

        let entity_get = RequestBody::EntityGet(EntityGetRequest {
            entity_id: sample_uuid(1),
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&entity_get), Some(&selector));

        let entity_list = RequestBody::EntityList(EntityListRequest {
            entity_type_id: 0,
            name_prefix: String::new(),
            kind: String::new(),
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&entity_list), Some(&selector));

        let statement_create = RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject: sample_uuid(1),
            predicate: "p".into(),
            object: StatementObjectWire::Value(StatementValueWire::Text("v".into())),
            confidence: 1.0,
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&statement_create), Some(&selector));

        let relation_create = RequestBody::RelationCreate(RelationCreateRequest {
            relation_type: "r".into(),
            definition: None,
            from_entity: sample_uuid(1),
            to_entity: sample_uuid(2),
            properties_blob: Vec::new(),
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            confidence: 1.0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            session_id: 0,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&relation_create), Some(&selector));

        let relation_traverse = RequestBody::RelationTraverse(RelationTraverseRequest {
            start_entity: sample_uuid(1),
            relation_types: Vec::new(),
            direction: 0,
            max_depth: 3,
            max_nodes: 100,
            labels: Vec::new(),
            validity: crate::ValidityFilterWire::Any,
            include_superseded: false,
            include_qualified: false,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&relation_traverse), Some(&selector));

        let statement_get = RequestBody::StatementGet(StatementGetRequest {
            statement_id: sample_uuid(1),
            follow_supersession: false,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&statement_get), Some(&selector));

        let statement_list = RequestBody::StatementList(StatementListRequest {
            subject: sample_uuid(1),
            predicate: String::new(),
            kind: 0,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: false,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&statement_list), Some(&selector));

        let relation_get = RequestBody::RelationGet(RelationGetRequest {
            relation_id: sample_uuid(1),
            follow_supersession: false,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&relation_get), Some(&selector));

        let relation_list_from = RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: sample_uuid(1),
            relation_type_filter: String::new(),
            label_filter: String::new(),
            validity: crate::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&relation_list_from), Some(&selector));

        let relation_list_to = RequestBody::RelationListTo(RelationListToRequest {
            to_entity: sample_uuid(1),
            relation_type_filter: String::new(),
            label_filter: String::new(),
            validity: crate::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&relation_list_to), Some(&selector));

        // TXN_BEGIN carries the delegation for the whole transaction; the
        // commit inherits it and carries none of its own.
        let txn_begin = RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: sample_uuid(1),
            timeout_seconds: 30,
            act_as: Some(selector.clone()),
        });
        assert_eq!(act_as_of(&txn_begin), Some(&selector));
    }

    /// Sixteen ops that carry an `act_as` selector: the typed-graph
    /// mutation verbs, the query-introspection pair, direct vector encode,
    /// procedural materialization and the extractor list.
    ///
    /// Each is round-tripped through encode → decode *before* the assertion,
    /// so this fails two different ways: if the field never reaches the wire,
    /// and if `act_as_of` has no arm for the variant. Either one means a
    /// shared-pool gateway silently runs the op as its own principal, in its
    /// own space, while the caller believes it ran as the tenant.
    #[test]
    fn newly_delegable_ops_carry_their_selector_across_the_wire() {
        let selector = ActAs {
            namespace: "acme".into(),
            space: "acme:space".into(),
            subject: String::new(),
            grant: 0,
        };
        let sel = || Some(selector.clone());

        let relation_create = RelationCreateRequest {
            relation_type: "r".into(),
            definition: None,
            from_entity: sample_uuid(1),
            to_entity: sample_uuid(2),
            properties_blob: Vec::new(),
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            confidence: 1.0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            session_id: 0,
            act_as: None,
        };
        let statement_create = StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject: sample_uuid(1),
            predicate: "p".into(),
            object: StatementObjectWire::Value(StatementValueWire::Text("v".into())),
            confidence: 1.0,
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: None,
        };
        let query = QueryRequest {
            text: "q".into(),
            entity_anchor: None,
            kind_filter: Vec::new(),
            predicate_filter: Vec::new(),
            session_filter: None,
            time_filter: None,
            as_of_record_time_unix_nanos: None,
            confidence_min: None,
            include_tombstoned: false,
            include_superseded: false,
            limit: 10,
            retrievers: RetrieverSelectionWire::Auto,
            fusion_config: None,
        };

        let bodies = vec![
            RequestBody::EntityUpdate(EntityUpdateRequest {
                entity_id: sample_uuid(1),
                canonical_name: "n".into(),
                aliases: Vec::new(),
                attributes_blob: Vec::new(),
                act_as: sel(),
            }),
            RequestBody::EntityRename(EntityRenameRequest {
                entity_id: sample_uuid(1),
                new_canonical_name: "n2".into(),
                act_as: sel(),
            }),
            RequestBody::EntityMerge(EntityMergeRequest {
                survivor: sample_uuid(1),
                merged: sample_uuid(2),
                confidence: 1.0,
                reason: "dup".into(),
                act_as: sel(),
            }),
            RequestBody::EntityUnmerge(EntityUnmergeRequest {
                merged_entity: sample_uuid(1),
                act_as: sel(),
            }),
            RequestBody::EntityTombstone(EntityTombstoneRequest {
                entity_id: sample_uuid(1),
                reason: "gone".into(),
                act_as: sel(),
            }),
            RequestBody::StatementSupersede(StatementSupersedeRequest {
                old_statement_id: sample_uuid(1),
                new_statement: statement_create.clone(),
                act_as: sel(),
            }),
            RequestBody::StatementTombstone(StatementTombstoneRequest {
                statement_id: sample_uuid(1),
                reason: 0,
                reason_message: "m".into(),
                act_as: sel(),
            }),
            RequestBody::StatementRetract(StatementRetractRequest {
                statement_id: sample_uuid(1),
                reason: 0,
                reason_message: "m".into(),
                act_as: sel(),
            }),
            RequestBody::StatementHistory(StatementHistoryRequest {
                anchor_id: sample_uuid(1),
                include_tombstoned: true,
                limit: 10,
                cursor: Vec::new(),
                act_as: sel(),
            }),
            RequestBody::RelationSupersede(RelationSupersedeRequest {
                old_relation_id: sample_uuid(1),
                new_relation: relation_create.clone(),
                act_as: sel(),
            }),
            RequestBody::RelationTombstone(RelationTombstoneRequest {
                relation_id: sample_uuid(1),
                reason: 2,
                reason_message: "gone".into(),
                act_as: sel(),
            }),
            RequestBody::ExtractorList(ExtractorListRequest {
                limit: 10,
                cursor: Vec::new(),
                act_as: sel(),
            }),
            RequestBody::QueryExplain(QueryExplainRequest {
                query: query.clone(),
                act_as: sel(),
            }),
            RequestBody::QueryTrace(QueryTraceRequest {
                query: query.clone(),
                act_as: sel(),
            }),
            RequestBody::MaterializeProcedural(MaterializeProceduralRequest {
                space_id: sample_uuid(1),
                session_filter: None,
                top_k: 5,
                min_confidence: 0.5,
                categories: Vec::new(),
                act_as: sel(),
            }),
            RequestBody::EncodeVectorDirect(EncodeVectorDirectRequest {
                text: "t".into(),
                source_context: None,
                vector: vec![0.0; 4],
                model_fingerprint: [0u8; 16],
                session_id: 0,
                kind: MemoryKindWire::Episodic,
                salience_hint: 0.5,
                edges: Vec::new(),
                txn_id: None,
                deduplicate: false,
                act_as: sel(),
            }),
        ];
        assert_eq!(bodies.len(), 16, "one case per newly-delegable op");

        for body in bodies {
            let opcode = body.opcode();
            let bytes = body.encode();
            let decoded = RequestBody::decode(opcode, &bytes)
                .unwrap_or_else(|e| panic!("decode failed for {opcode:?}: {e}"));
            assert_eq!(decoded, body, "{opcode:?} did not round-trip");
            assert_eq!(
                act_as_of(&decoded),
                Some(&selector),
                "{opcode:?} lost its act_as selector between the wire and \
                 `act_as_of` — the op would run as the connection principal"
            );
        }
    }

    #[test]
    fn act_as_of_returns_none_when_absent_or_unsupported() {
        // Supported op, but no override set.
        let encode = RequestBody::Encode(EncodeRequest {
            text: "x".into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        });
        assert!(act_as_of(&encode).is_none());

        // A non-delegated begin carries no selector.
        let txn_begin = RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: sample_uuid(1),
            timeout_seconds: 30,
            act_as: None,
        });
        assert!(act_as_of(&txn_begin).is_none());

        let selector = ActAs {
            namespace: "acme".into(),
            space: "acme:space".into(),
            subject: String::new(),
            grant: 0,
        };
        for expected in [None, Some(&selector)] {
            let txn_commit = RequestBody::TxnCommit(TxnCommitRequest {
                txn_id: sample_uuid(1),
                act_as: expected.cloned(),
            });
            let txn_abort = RequestBody::TxnAbort(TxnAbortRequest {
                txn_id: sample_uuid(1),
                act_as: expected.cloned(),
            });
            assert_eq!(act_as_of(&txn_commit), expected);
            assert_eq!(act_as_of(&txn_abort), expected);
        }

        // Op that does not carry an `act_as` field at all.
        let ping = RequestBody::Ping(PingRequest {
            client_timestamp_unix_nanos: 0,
        });
        assert!(act_as_of(&ping).is_none());
    }

    #[test]
    fn opcode_matches_variant() {
        // Cross-check that every variant reports its expected opcode.
        let cases: &[(RequestBody, Opcode)] = &[
            (
                RequestBody::Ping(PingRequest {
                    client_timestamp_unix_nanos: 0,
                }),
                Opcode::Ping,
            ),
            (RequestBody::Bye(ByeRequest { reason: None }), Opcode::Bye),
            (
                RequestBody::Unsubscribe(UnsubscribeRequest {
                    target_stream_id: 0,
                }),
                Opcode::UnsubscribeReq,
            ),
        ];
        for (body, opcode) in cases {
            assert_eq!(body.opcode(), *opcode);
        }
    }

    #[test]
    fn decode_with_response_opcode_returns_unknown() {
        // Response opcodes don't carry request bodies. Feeding one to
        // `RequestBody::decode` must error rather than panic.
        let any_bytes = vec![0u8; 8];
        let err = RequestBody::decode(Opcode::EncodeResp, &any_bytes).unwrap_err();
        assert!(matches!(err, ProtocolError::UnknownOpcode(_)));
    }

    #[test]
    fn decode_garbage_returns_malformed() {
        let garbage = vec![0xAAu8; 64];
        let err = RequestBody::decode(Opcode::EncodeReq, &garbage).unwrap_err();
        assert!(matches!(err, ProtocolError::MalformedPayload(_)));
    }

    #[test]
    fn schema_replace_request_round_trips() {
        round_trip(RequestBody::SchemaReplace(SchemaReplaceRequest {
            schema_document: "namespace acme\ndefine entity_type Widget { attributes {} }\n".into(),
            force_drop_existing: true,
            act_as: None,
            scope: SchemaScope::Namespace,
        }));
    }

    // Wire fuzz: arbitrary bytes fed to RecallReq / EncodeReq decode
    // must never panic. The wire path is the trust boundary; a panic
    // here is a remote-DOS vector.

    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    proptest! {
        // 256 cases — exhausts the byte-discriminant space many
        // times over while staying well under 1 second wall-time.
        #![proptest_config(ProptestConfig {
            cases: 256,
            ..ProptestConfig::default()
        })]

        #[test]
        fn arbitrary_bytes_decode_never_panics_recall(bytes in pvec(any::<u8>(), 0..=512)) {
            // Catch UB-free: the function must return Result, never
            // unwind. We don't care which Result variant — just
            // that no panic escapes.
            let _ = RequestBody::decode(Opcode::RecallReq, &bytes);
        }

        #[test]
        fn arbitrary_bytes_decode_never_panics_encode(bytes in pvec(any::<u8>(), 0..=512)) {
            let _ = RequestBody::decode(Opcode::EncodeReq, &bytes);
        }
    }
}
