//! Wire-protocol opcodes (u16).
//!
//! ## Namespaces (high byte)
//!
//! - `0x00xx` — cognitive primitives + connection mgmt + admin
//!   (available in both schemaless and schema-declared modes).
//! - `0x01xx` — typed-graph ops (schema / entities / statements / relations /
//!   queries / extractors), active once a schema is declared.
//! - `0x02xx`–`0xFFxx` — reserved for future namespaces.
//!
//! ## Direction (low byte's high bit)
//!
//! Within a namespace, low byte `< 0x80` is server-bound (C→S, request);
//! low byte `>= 0x80` is client-bound (S→C, response). The
//! `0x2N → 0xAN` (encode→encode_resp) convention is preserved as
//! `0x002N → 0x00AN`; typed-graph follows the same convention: e.g.
//! `0x0130 ENTITY_CREATE` (req) ↔ `0x01B0 ENTITY_CREATE_RESP`.
//!
//! ## Unallocated ranges
//!
//! Inside the `0x00xx` namespace the low bytes still unallocated are
//! `0x7A–0x7F` (server-bound) and `0xFA–0xFE` (client-bound). `0x00FF`
//! is `Error` and is not part of that run.
//!
//! ## Opcodes with no operation behind them
//!
//! An opcode in this table decodes; it does not follow that the server
//! implements it. Four embedding-layer admin pairs —
//! [`Opcode::AdminTokenizeReq`], [`Opcode::AdminRegisterModelReq`],
//! [`Opcode::AdminAbortMigrationReq`] and
//! [`Opcode::AdminRetireFingerprintReq`], with their `*Resp`
//! counterparts at `0x00EA–0x00ED` — exist only here. None has a
//! `RequestBody` variant, a dispatch arm or a handler, so a client
//! cannot construct a request for one and the server cannot serve one.
//! A client must not treat their presence as a capability.

use crate::error::ProtocolError;

/// Wire-protocol opcode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u16)]
pub enum Opcode {
    // ============================================================
    // Cognitive + connection + admin namespace (high byte = 0x00).
    // ============================================================

    // Connection management
    Hello = 0x0001,
    Welcome = 0x0081,
    Auth = 0x0002,
    AuthOk = 0x0082,
    Ping = 0x0010,
    Pong = 0x0090,
    ServerPing = 0x0091,
    ClientPong = 0x0011,
    Bye = 0x001F,

    // Cognitive operations
    EncodeReq = 0x0020,
    EncodeResp = 0x00A0,
    RecallReq = 0x0021,
    RecallResp = 0x00A1,
    PlanReq = 0x0022,
    PlanResp = 0x00A2,
    ReasonReq = 0x0023,
    ReasonResp = 0x00A3,
    ForgetReq = 0x0024,
    ForgetResp = 0x00A4,
    LinkReq = 0x0025,
    LinkResp = 0x00A5,
    UnlinkReq = 0x0026,
    UnlinkResp = 0x00A6,
    MemoryListReq = 0x0027,
    MemoryListResp = 0x00A7,
    MemoryInspectReq = 0x0028,
    MemoryInspectResp = 0x00A8,
    EncodeVectorDirectReq = 0x002A,
    EncodeVectorDirectResp = 0x00AA,

    // Subscription
    SubscribeReq = 0x0030,
    SubscribeEvent = 0x00B0,
    UnsubscribeReq = 0x0031,
    UnsubscribeResp = 0x00B1,
    /// Capability introspection. Returns the per-shard feature flags
    /// (rerank, extractor tiers, schema namespaces, vector dim) so
    /// clients can avoid issuing requests the shard can't serve.
    /// Available to every authenticated client; not admin-only.
    GetCapabilitiesReq = 0x0032,
    GetCapabilitiesResp = 0x00B2,

    // Transactions
    TxnBegin = 0x0040,
    TxnBeginResp = 0x00C0,
    TxnCommit = 0x0041,
    TxnCommitResp = 0x00C1,
    TxnAbort = 0x0042,
    TxnAbortResp = 0x00C2,

    // Stream control
    CancelStream = 0x0050,
    CancelStreamAck = 0x00D0,

    // Admin operations
    AdminStatsReq = 0x0060,
    AdminStatsResp = 0x00E0,
    AdminSnapshotReq = 0x0061,
    AdminSnapshotResp = 0x00E1,
    AdminRestoreReq = 0x0062,
    AdminRestoreResp = 0x00E2,
    AdminIntegrityCheckReq = 0x0063,
    AdminIntegrityCheckResp = 0x00E3,
    AdminMigrateEmbeddingsReq = 0x0064,
    AdminMigrateEmbeddingsResp = 0x00E4,
    AdminCreateSessionReq = 0x0065,
    AdminCreateSessionResp = 0x00E5,
    AdminRenameSessionReq = 0x0066,
    AdminRenameSessionResp = 0x00E6,
    AdminMoveMemoryReq = 0x0067,
    AdminMoveMemoryResp = 0x00E7,
    AdminReclassifyReq = 0x0068,
    AdminReclassifyResp = 0x00E8,
    AdminListTombstonedReq = 0x0069,
    AdminListTombstonedResp = 0x00E9,
    // Embedding-layer admin ops. These four pairs have no `RequestBody`
    // variant and no handler anywhere: the discriminants are reserved
    // and nothing serves them. See the module header.
    AdminTokenizeReq = 0x006A,
    AdminTokenizeResp = 0x00EA,
    AdminRegisterModelReq = 0x006B,
    AdminRegisterModelResp = 0x00EB,
    AdminAbortMigrationReq = 0x006C,
    AdminAbortMigrationResp = 0x00EC,
    AdminRetireFingerprintReq = 0x006D,
    AdminRetireFingerprintResp = 0x00ED,
    // Operator control surface for the per-shard backfill worker:
    // re-run extractors over a `(memory_range × extractor_ids)` grid
    // and cancel an in-flight run by request id.
    AdminBackfillReq = 0x006E,
    AdminBackfillResp = 0x00EE,
    AdminBackfillCancelReq = 0x006F,
    AdminBackfillCancelResp = 0x00EF,

    // Space & session registry (cognitive namespace, non-admin, scoped to
    // the caller's (namespace, space)). Allocated from the reserved
    // 0x70–0x75 / 0xF0–0xF5 low-byte range.
    SpaceCreateReq = 0x0070,
    SpaceCreateResp = 0x00F0,
    SpaceListReq = 0x0071,
    SpaceListResp = 0x00F1,
    SpaceDeleteReq = 0x0072,
    SpaceDeleteResp = 0x00F2,
    SessionCreateReq = 0x0073,
    SessionCreateResp = 0x00F3,
    SessionListReq = 0x0074,
    SessionListResp = 0x00F4,
    SessionDeleteReq = 0x0075,
    SessionDeleteResp = 0x00F5,

    // Tenant LLM provider credentials (0x0076-0x0079). A tenant brings
    // their own provider key and Brain's extraction and HyPE stages bill
    // to it. These sit with spaces and sessions rather than in the
    // typed-graph namespace: a key is registered on a fresh deployment,
    // before any schema has been declared.
    LlmCredentialPutReq = 0x0076,
    LlmCredentialPutResp = 0x00F6,
    LlmCredentialGetReq = 0x0077,
    LlmCredentialGetResp = 0x00F7,
    LlmCredentialDeleteReq = 0x0078,
    LlmCredentialDeleteResp = 0x00F8,
    LlmCredentialVerifyReq = 0x0079,
    LlmCredentialVerifyResp = 0x00F9,

    // Tenant embedding credentials (0x007A-0x007C). A tenant brings their
    // own embedding key and every write and every semantic read bills to
    // it. Separate from the LLM-credential ops above because the shapes
    // differ in the one way that matters: these carry no model, since a
    // shard's index holds vectors from exactly one embedding model.
    EmbedCredentialPutReq = 0x007A,
    EmbedCredentialPutResp = 0x00FA,
    EmbedCredentialGetReq = 0x007B,
    EmbedCredentialGetResp = 0x00FB,
    EmbedCredentialDeleteReq = 0x007C,
    EmbedCredentialDeleteResp = 0x00FC,

    // Errors
    Error = 0x00FF,

    // ============================================================
    // Typed-graph namespace (high byte = 0x01). Activates when a
    // schema is declared via SCHEMA_UPLOAD.
    // ============================================================

    // Schema operations (0x0120-0x0123 low-byte range, plus
    // `SchemaReplace` at 0x0127 / 0x01A7 — destructive namespace
    // reset, paired with the associative-merge `SchemaUpload`).
    SchemaUploadReq = 0x0120,
    SchemaUploadResp = 0x01A0,
    SchemaGetReq = 0x0121,
    SchemaGetResp = 0x01A1,
    SchemaListReq = 0x0122,
    SchemaListResp = 0x01A2,
    SchemaValidateReq = 0x0123,
    SchemaValidateResp = 0x01A3,

    // Extractor introspection (read-only).
    ExtractorListReq = 0x0124,
    ExtractorListResp = 0x01A4,

    // Single-declaration schema drop (admin-only). Narrows the active
    // schema set by removing one declared predicate / relation_type,
    // paired with the associative-merge `SchemaUpload` and the
    // namespace-wide `SchemaReplace`.
    SchemaDropReq = 0x0125,
    SchemaDropResp = 0x01A5,

    // Destructive schema replace (admin-only). Tombstones every
    // schema-declared predicate / relation_type / extractor row in
    // the namespace before running the new schema's apply path.
    SchemaReplaceReq = 0x0127,
    SchemaReplaceResp = 0x01A7,

    // Entity operations (0x0130-0x013F low-byte range).
    EntityCreateReq = 0x0130,
    EntityCreateResp = 0x01B0,
    EntityGetReq = 0x0131,
    EntityGetResp = 0x01B1,
    EntityUpdateReq = 0x0132,
    EntityUpdateResp = 0x01B2,
    EntityRenameReq = 0x0133,
    EntityRenameResp = 0x01B3,
    EntityMergeReq = 0x0134,
    EntityMergeResp = 0x01B4,
    EntityUnmergeReq = 0x0135,
    EntityUnmergeResp = 0x01B5,
    EntityResolveReq = 0x0136,
    EntityResolveResp = 0x01B6,
    EntityListReq = 0x0137,
    EntityListResp = 0x01B7,
    EntityTombstoneReq = 0x0138,
    EntityTombstoneResp = 0x01B8,
    EntityTypeListReq = 0x0139,
    EntityTypeListResp = 0x01B9,

    // Statement operations (0x0140-0x014F low-byte range).
    StatementCreateReq = 0x0140,
    StatementCreateResp = 0x01C0,
    StatementGetReq = 0x0141,
    StatementGetResp = 0x01C1,
    StatementSupersedeReq = 0x0142,
    StatementSupersedeResp = 0x01C2,
    StatementTombstoneReq = 0x0143,
    StatementTombstoneResp = 0x01C3,
    StatementRetractReq = 0x0144,
    StatementRetractResp = 0x01C4,
    StatementHistoryReq = 0x0145,
    StatementHistoryResp = 0x01C5,
    StatementListReq = 0x0146,
    StatementListResp = 0x01C6,
    StatementResolveConflictReq = 0x0147,
    StatementResolveConflictResp = 0x01C7,
    StatementVoidReq = 0x0148,
    StatementVoidResp = 0x01C8,
    StatementRetierReq = 0x0149,
    StatementRetierResp = 0x01C9,

    // Relation operations (0x0150-0x015F low-byte range).
    RelationCreateReq = 0x0150,
    RelationCreateResp = 0x01D0,
    RelationGetReq = 0x0151,
    RelationGetResp = 0x01D1,
    RelationSupersedeReq = 0x0152,
    RelationSupersedeResp = 0x01D2,
    RelationTombstoneReq = 0x0153,
    RelationTombstoneResp = 0x01D3,
    RelationListFromReq = 0x0154,
    RelationListFromResp = 0x01D4,
    RelationListToReq = 0x0155,
    RelationListToResp = 0x01D5,
    RelationTraverseReq = 0x0156,
    RelationTraverseResp = 0x01D6,

    // Retrieval query operations (0x0161-0x0163).
    QueryExplainReq = 0x0161,
    QueryExplainResp = 0x01E1,
    QueryTraceReq = 0x0162,
    QueryTraceResp = 0x01E2,
    /// Paginated export of the caller's whole typed graph (nodes + edges).
    GraphFetchReq = 0x0163,
    GraphFetchResp = 0x01E3,

    // Procedural-memory materialization. Renders an space's stored
    // `brain:behavior_*` Preferences into a system block for LLM prompt
    // injection.
    MaterializeProceduralReq = 0x0164,
    MaterializeProceduralResp = 0x01E4,

    // Typed-graph admin operations (0x0170-0x017F req / 0x01F0-0x01FF
    // resp). Operator-facing reconciliation surface: the merge-review
    // queue and the contradiction audit. 0x0173-0x0177 are unallocated.
    //
    // The merge-review trio is the operator half of entity-ambiguity
    // resolution: the resolver parks a proposal it is neither confident
    // enough to apply nor willing to discard, and these decide it.
    AdminListMergeProposalsReq = 0x0170,
    AdminListMergeProposalsResp = 0x01F0,
    AdminApproveMergeReq = 0x0171,
    AdminApproveMergeResp = 0x01F1,
    AdminRejectMergeReq = 0x0172,
    AdminRejectMergeResp = 0x01F2,
    AdminListPendingContradictionsReq = 0x0178,
    AdminListPendingContradictionsResp = 0x01F8,
}

impl Opcode {
    /// Decode a u16 opcode value. Returns [`ProtocolError::UnknownOpcode`]
    /// for values not assigned in the spec table.
    pub fn from_u16(v: u16) -> Result<Self, ProtocolError> {
        Ok(match v {
            // Cognitive + connection + admin namespace.
            0x0001 => Self::Hello,
            0x0081 => Self::Welcome,
            0x0002 => Self::Auth,
            0x0082 => Self::AuthOk,
            0x0010 => Self::Ping,
            0x0090 => Self::Pong,
            0x0091 => Self::ServerPing,
            0x0011 => Self::ClientPong,
            0x001F => Self::Bye,

            0x0020 => Self::EncodeReq,
            0x00A0 => Self::EncodeResp,
            0x0021 => Self::RecallReq,
            0x00A1 => Self::RecallResp,
            0x0022 => Self::PlanReq,
            0x00A2 => Self::PlanResp,
            0x0023 => Self::ReasonReq,
            0x00A3 => Self::ReasonResp,
            0x0024 => Self::ForgetReq,
            0x00A4 => Self::ForgetResp,
            0x0025 => Self::LinkReq,
            0x00A5 => Self::LinkResp,
            0x0026 => Self::UnlinkReq,
            0x00A6 => Self::UnlinkResp,
            0x0027 => Self::MemoryListReq,
            0x00A7 => Self::MemoryListResp,
            0x0028 => Self::MemoryInspectReq,
            0x00A8 => Self::MemoryInspectResp,
            0x002A => Self::EncodeVectorDirectReq,
            0x00AA => Self::EncodeVectorDirectResp,

            0x0030 => Self::SubscribeReq,
            0x00B0 => Self::SubscribeEvent,
            0x0031 => Self::UnsubscribeReq,
            0x00B1 => Self::UnsubscribeResp,
            0x0032 => Self::GetCapabilitiesReq,
            0x00B2 => Self::GetCapabilitiesResp,

            0x0040 => Self::TxnBegin,
            0x00C0 => Self::TxnBeginResp,
            0x0041 => Self::TxnCommit,
            0x00C1 => Self::TxnCommitResp,
            0x0042 => Self::TxnAbort,
            0x00C2 => Self::TxnAbortResp,

            0x0050 => Self::CancelStream,
            0x00D0 => Self::CancelStreamAck,

            0x0060 => Self::AdminStatsReq,
            0x00E0 => Self::AdminStatsResp,
            0x0061 => Self::AdminSnapshotReq,
            0x00E1 => Self::AdminSnapshotResp,
            0x0062 => Self::AdminRestoreReq,
            0x00E2 => Self::AdminRestoreResp,
            0x0063 => Self::AdminIntegrityCheckReq,
            0x00E3 => Self::AdminIntegrityCheckResp,
            0x0064 => Self::AdminMigrateEmbeddingsReq,
            0x00E4 => Self::AdminMigrateEmbeddingsResp,
            0x0065 => Self::AdminCreateSessionReq,
            0x00E5 => Self::AdminCreateSessionResp,
            0x0066 => Self::AdminRenameSessionReq,
            0x00E6 => Self::AdminRenameSessionResp,
            0x0067 => Self::AdminMoveMemoryReq,
            0x00E7 => Self::AdminMoveMemoryResp,
            0x0068 => Self::AdminReclassifyReq,
            0x00E8 => Self::AdminReclassifyResp,
            0x0069 => Self::AdminListTombstonedReq,
            0x00E9 => Self::AdminListTombstonedResp,
            0x006A => Self::AdminTokenizeReq,
            0x00EA => Self::AdminTokenizeResp,
            0x006B => Self::AdminRegisterModelReq,
            0x00EB => Self::AdminRegisterModelResp,
            0x006C => Self::AdminAbortMigrationReq,
            0x00EC => Self::AdminAbortMigrationResp,
            0x006D => Self::AdminRetireFingerprintReq,
            0x00ED => Self::AdminRetireFingerprintResp,
            0x006E => Self::AdminBackfillReq,
            0x00EE => Self::AdminBackfillResp,
            0x006F => Self::AdminBackfillCancelReq,
            0x00EF => Self::AdminBackfillCancelResp,

            0x0070 => Self::SpaceCreateReq,
            0x00F0 => Self::SpaceCreateResp,
            0x0071 => Self::SpaceListReq,
            0x00F1 => Self::SpaceListResp,
            0x0072 => Self::SpaceDeleteReq,
            0x00F2 => Self::SpaceDeleteResp,
            0x0073 => Self::SessionCreateReq,
            0x00F3 => Self::SessionCreateResp,
            0x0074 => Self::SessionListReq,
            0x00F4 => Self::SessionListResp,
            0x0075 => Self::SessionDeleteReq,
            0x00F5 => Self::SessionDeleteResp,

            0x0076 => Self::LlmCredentialPutReq,
            0x00F6 => Self::LlmCredentialPutResp,
            0x0077 => Self::LlmCredentialGetReq,
            0x00F7 => Self::LlmCredentialGetResp,
            0x0078 => Self::LlmCredentialDeleteReq,
            0x00F8 => Self::LlmCredentialDeleteResp,
            0x0079 => Self::LlmCredentialVerifyReq,
            0x00F9 => Self::LlmCredentialVerifyResp,
            0x007A => Self::EmbedCredentialPutReq,
            0x00FA => Self::EmbedCredentialPutResp,
            0x007B => Self::EmbedCredentialGetReq,
            0x00FB => Self::EmbedCredentialGetResp,
            0x007C => Self::EmbedCredentialDeleteReq,
            0x00FC => Self::EmbedCredentialDeleteResp,

            0x00FF => Self::Error,

            // Typed-graph namespace
            0x0130 => Self::EntityCreateReq,
            0x01B0 => Self::EntityCreateResp,
            0x0131 => Self::EntityGetReq,
            0x01B1 => Self::EntityGetResp,
            0x0132 => Self::EntityUpdateReq,
            0x01B2 => Self::EntityUpdateResp,
            0x0133 => Self::EntityRenameReq,
            0x01B3 => Self::EntityRenameResp,
            0x0134 => Self::EntityMergeReq,
            0x01B4 => Self::EntityMergeResp,
            0x0135 => Self::EntityUnmergeReq,
            0x01B5 => Self::EntityUnmergeResp,
            0x0136 => Self::EntityResolveReq,
            0x01B6 => Self::EntityResolveResp,
            0x0137 => Self::EntityListReq,
            0x01B7 => Self::EntityListResp,
            0x0138 => Self::EntityTombstoneReq,
            0x0139 => Self::EntityTypeListReq,
            0x01B8 => Self::EntityTombstoneResp,
            0x01B9 => Self::EntityTypeListResp,

            // Statement operations.
            0x0140 => Self::StatementCreateReq,
            0x01C0 => Self::StatementCreateResp,
            0x0141 => Self::StatementGetReq,
            0x01C1 => Self::StatementGetResp,
            0x0142 => Self::StatementSupersedeReq,
            0x01C2 => Self::StatementSupersedeResp,
            0x0143 => Self::StatementTombstoneReq,
            0x01C3 => Self::StatementTombstoneResp,
            0x0144 => Self::StatementRetractReq,
            0x01C4 => Self::StatementRetractResp,
            0x0145 => Self::StatementHistoryReq,
            0x01C5 => Self::StatementHistoryResp,
            0x0146 => Self::StatementListReq,
            0x01C6 => Self::StatementListResp,
            0x0147 => Self::StatementResolveConflictReq,
            0x01C7 => Self::StatementResolveConflictResp,
            0x0148 => Self::StatementVoidReq,
            0x01C8 => Self::StatementVoidResp,
            0x0149 => Self::StatementRetierReq,
            0x01C9 => Self::StatementRetierResp,

            // Relation operations.
            0x0150 => Self::RelationCreateReq,
            0x01D0 => Self::RelationCreateResp,
            0x0151 => Self::RelationGetReq,
            0x01D1 => Self::RelationGetResp,
            0x0152 => Self::RelationSupersedeReq,
            0x01D2 => Self::RelationSupersedeResp,
            0x0153 => Self::RelationTombstoneReq,
            0x01D3 => Self::RelationTombstoneResp,
            0x0154 => Self::RelationListFromReq,
            0x01D4 => Self::RelationListFromResp,
            0x0155 => Self::RelationListToReq,
            0x01D5 => Self::RelationListToResp,
            0x0156 => Self::RelationTraverseReq,
            0x01D6 => Self::RelationTraverseResp,

            0x0161 => Self::QueryExplainReq,
            0x01E1 => Self::QueryExplainResp,
            0x0162 => Self::QueryTraceReq,
            0x01E2 => Self::QueryTraceResp,
            0x0163 => Self::GraphFetchReq,
            0x01E3 => Self::GraphFetchResp,

            0x0164 => Self::MaterializeProceduralReq,
            0x01E4 => Self::MaterializeProceduralResp,

            0x0170 => Self::AdminListMergeProposalsReq,
            0x01F0 => Self::AdminListMergeProposalsResp,
            0x0171 => Self::AdminApproveMergeReq,
            0x01F1 => Self::AdminApproveMergeResp,
            0x0172 => Self::AdminRejectMergeReq,
            0x01F2 => Self::AdminRejectMergeResp,
            0x0178 => Self::AdminListPendingContradictionsReq,
            0x01F8 => Self::AdminListPendingContradictionsResp,

            0x0120 => Self::SchemaUploadReq,
            0x01A0 => Self::SchemaUploadResp,
            0x0121 => Self::SchemaGetReq,
            0x01A1 => Self::SchemaGetResp,
            0x0122 => Self::SchemaListReq,
            0x01A2 => Self::SchemaListResp,
            0x0123 => Self::SchemaValidateReq,
            0x01A3 => Self::SchemaValidateResp,

            0x0124 => Self::ExtractorListReq,
            0x01A4 => Self::ExtractorListResp,

            0x0125 => Self::SchemaDropReq,
            0x01A5 => Self::SchemaDropResp,

            0x0127 => Self::SchemaReplaceReq,
            0x01A7 => Self::SchemaReplaceResp,

            other => return Err(ProtocolError::UnknownOpcode(other)),
        })
    }

    /// Numeric value as it appears in the frame header (big-endian u16).
    #[inline]
    #[must_use]
    pub fn as_u16(self) -> u16 {
        self as u16
    }

    /// Namespace byte (high byte): 0x00 cognitive + connection + admin,
    /// 0x01 typed-graph.
    #[inline]
    #[must_use]
    pub fn namespace(self) -> u8 {
        ((self as u16) >> 8) as u8
    }

    /// Low byte (operation index within the namespace).
    #[inline]
    #[must_use]
    pub fn low_byte(self) -> u8 {
        (self as u16) as u8
    }

    /// True if this opcode is server-bound (C→S, request) — low byte's
    /// high bit is clear. Applied per-namespace.
    #[inline]
    #[must_use]
    pub fn is_request(self) -> bool {
        self.low_byte() < 0x80
    }

    /// True if this opcode is client-bound (S→C, response).
    #[inline]
    #[must_use]
    pub fn is_response(self) -> bool {
        !self.is_request()
    }

    /// True if this opcode is in the admin range:
    /// low byte `0x60..=0x6F` (req) or `0xE0..=0xEF` (resp),
    /// namespace `0x00`. Widened past `0x6D / 0xED` when the
    /// backfill-control opcodes (`ADMIN_BACKFILL`,
    /// `ADMIN_BACKFILL_CANCEL`) landed.
    ///
    /// `SchemaReplace` (`0x0127` / `0x01A7`) and `SchemaDrop` (`0x0125` /
    /// `0x01A5`) are admin-only by design — the destructive namespace
    /// reset and the single-declaration narrow — but their low bytes fall
    /// outside the typed-graph admin range, so they are called out
    /// explicitly. The additive
    /// `SchemaUpload`/`SchemaGet`/`SchemaList`/`SchemaValidate` and the
    /// `Extractor*` introspection ops are intentionally *not* admin.
    #[inline]
    #[must_use]
    pub fn is_admin(self) -> bool {
        matches!(
            self,
            Opcode::SchemaReplaceReq
                | Opcode::SchemaReplaceResp
                | Opcode::SchemaDropReq
                | Opcode::SchemaDropResp
        ) || (self.namespace() == 0x00 && matches!(self.low_byte(), 0x60..=0x6F | 0xE0..=0xEF))
            || (self.namespace() == 0x01 && matches!(self.low_byte(), 0x70..=0x7F | 0xF0..=0xFF))
    }

    /// True if this opcode is in the typed-graph namespace (`0x01xx`).
    #[inline]
    #[must_use]
    pub fn is_typed_graph(self) -> bool {
        self.namespace() == 0x01
    }

    /// True if this opcode rides on the connection-level stream
    /// (stream_id MUST be 0): HELLO, WELCOME,
    /// AUTH, AUTH_OK, PING, PONG, ServerPing, ClientPong, BYE.
    ///
    /// ERROR (0x00FF) is deliberately excluded — the server can emit
    /// an error frame on either stream 0 (handshake error) or on
    /// the offending op's stream (per-op error).
    #[inline]
    #[must_use]
    pub fn is_connection_level(self) -> bool {
        matches!(
            self,
            Opcode::Hello
                | Opcode::Welcome
                | Opcode::Auth
                | Opcode::AuthOk
                | Opcode::Ping
                | Opcode::Pong
                | Opcode::ServerPing
                | Opcode::ClientPong
                | Opcode::Bye
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Every assigned opcode. If a row is added or changed, this list
    /// is the single update site. The `from_u16_covers_all` test
    /// prevents enum/decoder drift; this `ALL` table prevents drift
    /// from the canonical opcode table.
    const ALL: &[(u16, Opcode)] = &[
        // Connection management
        (0x0001, Opcode::Hello),
        (0x0081, Opcode::Welcome),
        (0x0002, Opcode::Auth),
        (0x0082, Opcode::AuthOk),
        (0x0010, Opcode::Ping),
        (0x0090, Opcode::Pong),
        (0x0091, Opcode::ServerPing),
        (0x0011, Opcode::ClientPong),
        (0x001F, Opcode::Bye),
        // Cognitive operations
        (0x0020, Opcode::EncodeReq),
        (0x00A0, Opcode::EncodeResp),
        (0x0021, Opcode::RecallReq),
        (0x00A1, Opcode::RecallResp),
        (0x0022, Opcode::PlanReq),
        (0x00A2, Opcode::PlanResp),
        (0x0023, Opcode::ReasonReq),
        (0x00A3, Opcode::ReasonResp),
        (0x0024, Opcode::ForgetReq),
        (0x00A4, Opcode::ForgetResp),
        (0x0025, Opcode::LinkReq),
        (0x00A5, Opcode::LinkResp),
        (0x0026, Opcode::UnlinkReq),
        (0x00A6, Opcode::UnlinkResp),
        (0x0027, Opcode::MemoryListReq),
        (0x00A7, Opcode::MemoryListResp),
        (0x0028, Opcode::MemoryInspectReq),
        (0x00A8, Opcode::MemoryInspectResp),
        (0x002A, Opcode::EncodeVectorDirectReq),
        (0x00AA, Opcode::EncodeVectorDirectResp),
        // Subscription
        (0x0030, Opcode::SubscribeReq),
        (0x00B0, Opcode::SubscribeEvent),
        (0x0031, Opcode::UnsubscribeReq),
        (0x00B1, Opcode::UnsubscribeResp),
        // Capability introspection
        (0x0032, Opcode::GetCapabilitiesReq),
        (0x00B2, Opcode::GetCapabilitiesResp),
        // Transactions
        (0x0040, Opcode::TxnBegin),
        (0x00C0, Opcode::TxnBeginResp),
        (0x0041, Opcode::TxnCommit),
        (0x00C1, Opcode::TxnCommitResp),
        (0x0042, Opcode::TxnAbort),
        (0x00C2, Opcode::TxnAbortResp),
        // Stream control
        (0x0050, Opcode::CancelStream),
        (0x00D0, Opcode::CancelStreamAck),
        // Admin
        (0x0060, Opcode::AdminStatsReq),
        (0x00E0, Opcode::AdminStatsResp),
        (0x0061, Opcode::AdminSnapshotReq),
        (0x00E1, Opcode::AdminSnapshotResp),
        (0x0062, Opcode::AdminRestoreReq),
        (0x00E2, Opcode::AdminRestoreResp),
        (0x0063, Opcode::AdminIntegrityCheckReq),
        (0x00E3, Opcode::AdminIntegrityCheckResp),
        (0x0064, Opcode::AdminMigrateEmbeddingsReq),
        (0x00E4, Opcode::AdminMigrateEmbeddingsResp),
        (0x0065, Opcode::AdminCreateSessionReq),
        (0x00E5, Opcode::AdminCreateSessionResp),
        (0x0066, Opcode::AdminRenameSessionReq),
        (0x00E6, Opcode::AdminRenameSessionResp),
        (0x0067, Opcode::AdminMoveMemoryReq),
        (0x00E7, Opcode::AdminMoveMemoryResp),
        (0x0068, Opcode::AdminReclassifyReq),
        (0x00E8, Opcode::AdminReclassifyResp),
        (0x0069, Opcode::AdminListTombstonedReq),
        (0x00E9, Opcode::AdminListTombstonedResp),
        (0x006A, Opcode::AdminTokenizeReq),
        (0x00EA, Opcode::AdminTokenizeResp),
        (0x006B, Opcode::AdminRegisterModelReq),
        (0x00EB, Opcode::AdminRegisterModelResp),
        (0x006C, Opcode::AdminAbortMigrationReq),
        (0x00EC, Opcode::AdminAbortMigrationResp),
        (0x006D, Opcode::AdminRetireFingerprintReq),
        (0x00ED, Opcode::AdminRetireFingerprintResp),
        (0x006E, Opcode::AdminBackfillReq),
        (0x00EE, Opcode::AdminBackfillResp),
        (0x006F, Opcode::AdminBackfillCancelReq),
        (0x00EF, Opcode::AdminBackfillCancelResp),
        // Space & session registry
        (0x0070, Opcode::SpaceCreateReq),
        (0x00F0, Opcode::SpaceCreateResp),
        (0x0071, Opcode::SpaceListReq),
        (0x00F1, Opcode::SpaceListResp),
        (0x0072, Opcode::SpaceDeleteReq),
        (0x00F2, Opcode::SpaceDeleteResp),
        (0x0073, Opcode::SessionCreateReq),
        (0x00F3, Opcode::SessionCreateResp),
        (0x0074, Opcode::SessionListReq),
        (0x00F4, Opcode::SessionListResp),
        (0x0075, Opcode::SessionDeleteReq),
        (0x00F5, Opcode::SessionDeleteResp),
        (0x0076, Opcode::LlmCredentialPutReq),
        (0x00F6, Opcode::LlmCredentialPutResp),
        (0x0077, Opcode::LlmCredentialGetReq),
        (0x00F7, Opcode::LlmCredentialGetResp),
        (0x0078, Opcode::LlmCredentialDeleteReq),
        (0x00F8, Opcode::LlmCredentialDeleteResp),
        (0x0079, Opcode::LlmCredentialVerifyReq),
        (0x00F9, Opcode::LlmCredentialVerifyResp),
        (0x007A, Opcode::EmbedCredentialPutReq),
        (0x00FA, Opcode::EmbedCredentialPutResp),
        (0x007B, Opcode::EmbedCredentialGetReq),
        (0x00FB, Opcode::EmbedCredentialGetResp),
        (0x007C, Opcode::EmbedCredentialDeleteReq),
        (0x00FC, Opcode::EmbedCredentialDeleteResp),
        // Errors
        (0x00FF, Opcode::Error),
        // Typed-graph — schema
        (0x0120, Opcode::SchemaUploadReq),
        (0x01A0, Opcode::SchemaUploadResp),
        (0x0121, Opcode::SchemaGetReq),
        (0x01A1, Opcode::SchemaGetResp),
        (0x0122, Opcode::SchemaListReq),
        (0x01A2, Opcode::SchemaListResp),
        (0x0123, Opcode::SchemaValidateReq),
        (0x01A3, Opcode::SchemaValidateResp),
        // Typed-graph — extractor governance
        (0x0124, Opcode::ExtractorListReq),
        (0x01A4, Opcode::ExtractorListResp),
        // Typed-graph — single-declaration schema drop
        (0x0125, Opcode::SchemaDropReq),
        (0x01A5, Opcode::SchemaDropResp),
        // Typed-graph — destructive schema replace
        (0x0127, Opcode::SchemaReplaceReq),
        (0x01A7, Opcode::SchemaReplaceResp),
        // Typed-graph — entity
        (0x0130, Opcode::EntityCreateReq),
        (0x01B0, Opcode::EntityCreateResp),
        (0x0131, Opcode::EntityGetReq),
        (0x01B1, Opcode::EntityGetResp),
        (0x0132, Opcode::EntityUpdateReq),
        (0x01B2, Opcode::EntityUpdateResp),
        (0x0133, Opcode::EntityRenameReq),
        (0x01B3, Opcode::EntityRenameResp),
        (0x0134, Opcode::EntityMergeReq),
        (0x01B4, Opcode::EntityMergeResp),
        (0x0135, Opcode::EntityUnmergeReq),
        (0x01B5, Opcode::EntityUnmergeResp),
        (0x0136, Opcode::EntityResolveReq),
        (0x01B6, Opcode::EntityResolveResp),
        (0x0137, Opcode::EntityListReq),
        (0x01B7, Opcode::EntityListResp),
        (0x0138, Opcode::EntityTombstoneReq),
        (0x01B8, Opcode::EntityTombstoneResp),
        (0x0139, Opcode::EntityTypeListReq),
        (0x01B9, Opcode::EntityTypeListResp),
        // Typed-graph — statement
        (0x0140, Opcode::StatementCreateReq),
        (0x01C0, Opcode::StatementCreateResp),
        (0x0141, Opcode::StatementGetReq),
        (0x01C1, Opcode::StatementGetResp),
        (0x0142, Opcode::StatementSupersedeReq),
        (0x01C2, Opcode::StatementSupersedeResp),
        (0x0143, Opcode::StatementTombstoneReq),
        (0x01C3, Opcode::StatementTombstoneResp),
        (0x0144, Opcode::StatementRetractReq),
        (0x01C4, Opcode::StatementRetractResp),
        (0x0145, Opcode::StatementHistoryReq),
        (0x01C5, Opcode::StatementHistoryResp),
        (0x0146, Opcode::StatementListReq),
        (0x01C6, Opcode::StatementListResp),
        (0x0147, Opcode::StatementResolveConflictReq),
        (0x01C7, Opcode::StatementResolveConflictResp),
        (0x0148, Opcode::StatementVoidReq),
        (0x01C8, Opcode::StatementVoidResp),
        (0x0149, Opcode::StatementRetierReq),
        (0x01C9, Opcode::StatementRetierResp),
        // Typed-graph — relation
        (0x0150, Opcode::RelationCreateReq),
        (0x01D0, Opcode::RelationCreateResp),
        (0x0151, Opcode::RelationGetReq),
        (0x01D1, Opcode::RelationGetResp),
        (0x0152, Opcode::RelationSupersedeReq),
        (0x01D2, Opcode::RelationSupersedeResp),
        (0x0153, Opcode::RelationTombstoneReq),
        (0x01D3, Opcode::RelationTombstoneResp),
        (0x0154, Opcode::RelationListFromReq),
        (0x01D4, Opcode::RelationListFromResp),
        (0x0155, Opcode::RelationListToReq),
        (0x01D5, Opcode::RelationListToResp),
        (0x0156, Opcode::RelationTraverseReq),
        (0x01D6, Opcode::RelationTraverseResp),
        // Typed-graph — retrieval query
        (0x0161, Opcode::QueryExplainReq),
        (0x01E1, Opcode::QueryExplainResp),
        (0x0162, Opcode::QueryTraceReq),
        (0x01E2, Opcode::QueryTraceResp),
        (0x0163, Opcode::GraphFetchReq),
        (0x01E3, Opcode::GraphFetchResp),
        // Typed-graph — procedural memory materialization
        (0x0164, Opcode::MaterializeProceduralReq),
        (0x01E4, Opcode::MaterializeProceduralResp),
        // Typed-graph — admin (merge review)
        (0x0170, Opcode::AdminListMergeProposalsReq),
        (0x01F0, Opcode::AdminListMergeProposalsResp),
        (0x0171, Opcode::AdminApproveMergeReq),
        (0x01F1, Opcode::AdminApproveMergeResp),
        (0x0172, Opcode::AdminRejectMergeReq),
        (0x01F2, Opcode::AdminRejectMergeResp),
        // Typed-graph — admin (contradiction reconciliation)
        (0x0178, Opcode::AdminListPendingContradictionsReq),
        (0x01F8, Opcode::AdminListPendingContradictionsResp),
    ];

    #[test]
    fn every_opcode_round_trips_through_u16() {
        for &(value, op) in ALL {
            assert_eq!(op.as_u16(), value, "as_u16 for {op:?}");
            assert_eq!(
                Opcode::from_u16(value).unwrap(),
                op,
                "from_u16(0x{value:04X})"
            );
        }
    }

    #[test]
    fn unknown_opcode_returns_error() {
        // 0x0000 is unassigned (HELLO is 0x0001).
        assert!(matches!(
            Opcode::from_u16(0x0000),
            Err(ProtocolError::UnknownOpcode(0x0000))
        ));
        // 0x007D is still-unassigned in the server-bound range of the 0x00xx
        // namespace (the registry ops occupy 0x70–0x75, the LLM-credential
        // ops 0x76–0x79, the embedding-credential ops 0x7A–0x7C).
        assert!(matches!(
            Opcode::from_u16(0x007D),
            Err(ProtocolError::UnknownOpcode(0x007D))
        ));
        // 0x013A is a not-yet-assigned typed-graph entity opcode.
        assert!(matches!(
            Opcode::from_u16(0x013A),
            Err(ProtocolError::UnknownOpcode(0x013A))
        ));
        // 0x0200 is in the reserved future namespace.
        assert!(matches!(
            Opcode::from_u16(0x0200),
            Err(ProtocolError::UnknownOpcode(0x0200))
        ));
    }

    #[test]
    fn predicates_match_split() {
        assert!(Opcode::Hello.is_request());
        assert!(!Opcode::Hello.is_response());
        assert!(Opcode::Welcome.is_response());
        assert!(!Opcode::Welcome.is_request());
        assert!(Opcode::Bye.is_request());
        assert!(Opcode::Error.is_response());
        // Typed-graph ops follow the same low-byte rule.
        assert!(Opcode::EntityCreateReq.is_request());
        assert!(Opcode::EntityCreateResp.is_response());
    }

    #[test]
    fn admin_range_predicate() {
        assert!(Opcode::AdminStatsReq.is_admin());
        assert!(Opcode::AdminListTombstonedResp.is_admin());
        assert!(!Opcode::EncodeReq.is_admin());
        assert!(!Opcode::Ping.is_admin());
        assert!(!Opcode::Error.is_admin());
        // Typed-graph *data* ops are never admin...
        assert!(!Opcode::EntityCreateReq.is_admin());
        // ...but typed-graph admin ops (0x017x / 0x01Fx) are.
        assert!(Opcode::AdminListMergeProposalsReq.is_admin());
        assert!(Opcode::AdminListMergeProposalsResp.is_admin());
        assert!(Opcode::AdminApproveMergeReq.is_admin());
        assert!(Opcode::AdminApproveMergeResp.is_admin());
        assert!(Opcode::AdminRejectMergeReq.is_admin());
        assert!(Opcode::AdminRejectMergeResp.is_admin());
        assert!(Opcode::AdminListPendingContradictionsReq.is_admin());
        assert!(Opcode::AdminListPendingContradictionsResp.is_admin());
    }

    #[test]
    fn schema_replace_is_admin_but_upload_is_not() {
        // SCHEMA_REPLACE is the destructive namespace reset — admin-only by
        // design — even though its low byte falls outside the typed-graph
        // admin range. The additive SCHEMA_UPLOAD must stay non-admin.
        assert!(Opcode::SchemaReplaceReq.is_admin());
        assert!(Opcode::SchemaReplaceResp.is_admin());
        assert!(!Opcode::SchemaUploadReq.is_admin());
        assert!(!Opcode::SchemaUploadResp.is_admin());
        // SCHEMA_DROP narrows one declaration — admin-only for the same
        // reason, low byte likewise outside the typed-graph admin range.
        assert!(Opcode::SchemaDropReq.is_admin());
        assert!(Opcode::SchemaDropResp.is_admin());
    }

    #[test]
    fn typed_graph_predicate_split() {
        assert!(!Opcode::EncodeReq.is_typed_graph());
        assert!(!Opcode::AdminStatsReq.is_typed_graph());
        assert!(Opcode::EntityCreateReq.is_typed_graph());
        assert!(Opcode::EntityRenameResp.is_typed_graph());
        assert!(Opcode::StatementCreateReq.is_typed_graph());
        assert!(Opcode::QueryExplainReq.is_typed_graph());
    }

    #[test]
    fn admin_range_includes_embedding_admin_ops() {
        // The four embedding-layer admin opcodes added alongside the
        // canonical admin range. They MUST classify as admin so dispatch
        // and authorization wrappers find them.
        assert!(Opcode::AdminTokenizeReq.is_admin());
        assert!(Opcode::AdminTokenizeResp.is_admin());
        assert!(Opcode::AdminRegisterModelReq.is_admin());
        assert!(Opcode::AdminRegisterModelResp.is_admin());
        assert!(Opcode::AdminAbortMigrationReq.is_admin());
        assert!(Opcode::AdminAbortMigrationResp.is_admin());
        assert!(Opcode::AdminRetireFingerprintReq.is_admin());
        assert!(Opcode::AdminRetireFingerprintResp.is_admin());
        // The backfill-control opcodes widened the range to 0x6F / 0xEF;
        // confirm they classify as admin too.
        assert!(Opcode::AdminBackfillReq.is_admin());
        assert!(Opcode::AdminBackfillResp.is_admin());
        assert!(Opcode::AdminBackfillCancelReq.is_admin());
        assert!(Opcode::AdminBackfillCancelResp.is_admin());
    }

    /// Drift guard: every enum variant MUST appear in `ALL`. If a new
    /// opcode is added to the enum without a row in `ALL`, this test fails
    /// and the new opcode escapes the `from_u16` / `as_u16` round-trip test.
    ///
    /// The check works by exhaustively decoding every u16 and counting the
    /// successes; this number must equal `ALL.len()`. If they diverge, the
    /// enum has a variant the `ALL` table forgot or the decoder forgot.
    #[test]
    fn from_u16_covers_all_enum_variants() {
        let decoded = (0u16..=u16::MAX)
            .filter(|&v| Opcode::from_u16(v).is_ok())
            .count();
        assert_eq!(
            decoded,
            ALL.len(),
            "enum / ALL / from_u16 drift detected: decoder accepts {decoded} values \
             but ALL has {}. Update the test table or the decoder.",
            ALL.len()
        );
    }

    #[test]
    fn namespace_byte_split() {
        assert_eq!(Opcode::Hello.namespace(), 0x00);
        assert_eq!(Opcode::EncodeReq.namespace(), 0x00);
        assert_eq!(Opcode::EntityCreateReq.namespace(), 0x01);
        assert_eq!(Opcode::EntityRenameResp.namespace(), 0x01);
    }

    proptest! {
        /// `from_u16` is total across the u16 space: every value either
        /// decodes to an opcode whose `as_u16()` equals the input, or
        /// returns `UnknownOpcode(v)` carrying the same input.
        #[test]
        fn from_u16_is_total(v in 0u16..=u16::MAX) {
            match Opcode::from_u16(v) {
                Ok(op) => prop_assert_eq!(op.as_u16(), v),
                Err(ProtocolError::UnknownOpcode(x)) => prop_assert_eq!(x, v),
                Err(other) => prop_assert!(
                    false, "unexpected error variant: {other:?}"
                ),
            }
        }
    }
}
