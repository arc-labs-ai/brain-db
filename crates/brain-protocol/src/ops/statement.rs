//! Statement-op request payloads.
//!
//! Mirrors the value-side `brain_core` types but uses wire-domain
//! primitives so the wire types stay decoupled from `brain-core`
//! value types. Conversion lives alongside [`StatementView`] in this
//! module.

use brain_core::nodes::assertion_derivation::AssertionId;

use crate::envelope::request::WireUuid;
use crate::ops::memory::ActAs;
use crate::shared::enums::ClaimStateWire;

// ---------------------------------------------------------------------------
// Shared types (used by requests + StatementView in statement_resp.rs).
// ---------------------------------------------------------------------------

/// Wire counterpart to `brain_core::StatementKind`. Mirrors the six
/// built-in kinds plus `Custom` for user-declared kinds. In the raw-byte
/// filter field [`StatementListRequest::kind`], `0` means "no filter" and
/// any non-zero byte is `core_byte + 1` (so `1=Fact … 6=Directive`,
/// `7+ = Custom(core_byte)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StatementKindWire {
    Fact,
    Preference,
    Event,
    Attribute,
    Relation,
    Directive,
    /// User-declared kind; holds the `brain_core::StatementKind::Custom`
    /// byte (`>= 6`).
    Custom(u8),
}

impl StatementKindWire {
    /// The `brain_core::StatementKind` storage byte (0-based: `0=Fact …
    /// 5=Directive`, `>=6 = Custom`). Replaces the old `as u8` cast that
    /// relied on a `#[repr(u8)]` discriminant.
    #[must_use]
    pub fn as_storage_byte(self) -> u8 {
        statement_kind_from_wire(self).as_u8()
    }
}

/// Wire counterpart to `brain_core::StatementValue`.
///
/// `Text` and `Blob` are capped at 64 KiB by the handler because both values
/// occupy the same single-row response and WAL exposure.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum StatementValueWire {
    Text(String),
    Integer(i64),
    Float(f64),
    Bool(bool),
    UnixNanos(u64),
    Blob(Vec<u8>),
    /// A stated time in its single ISO 8601 / EDTF form (`"T09:30"`,
    /// `"2026-12-21"`, `"T10:05/T10:19"`); any other string is refused on
    /// decode.
    Time(brain_core::StatedTime),
}

// `From` impls for ergonomic `.object_value(...)` setters on the client
// builders. Local-type rule means these must live alongside the enum
// definition.
impl From<String> for StatementValueWire {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}
impl From<&str> for StatementValueWire {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}
impl From<i64> for StatementValueWire {
    fn from(i: i64) -> Self {
        Self::Integer(i)
    }
}
impl From<f64> for StatementValueWire {
    fn from(f: f64) -> Self {
        Self::Float(f)
    }
}
impl From<bool> for StatementValueWire {
    fn from(b: bool) -> Self {
        Self::Bool(b)
    }
}
impl From<Vec<u8>> for StatementValueWire {
    fn from(b: Vec<u8>) -> Self {
        Self::Blob(b)
    }
}

/// Wire counterpart to `brain_core::StatementObject`.
///
/// `MemoryRef` carries the raw 16-byte `MemoryId` packed form. All
/// other variants use `WireUuid` ([u8; 16]).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum StatementObjectWire {
    EntityRef(#[serde(with = "crate::cbor::byte_array16")] WireUuid),
    Value(StatementValueWire),
    MemoryRef(#[serde(with = "crate::cbor::byte_array16")] [u8; 16]),
    StatementRef(#[serde(with = "crate::cbor::byte_array16")] WireUuid),
}

impl StatementObjectWire {
    /// Stable discriminant byte (0..=3) for fast contradiction probes
    /// without full deserialisation. Aligns with
    /// `brain_core::StatementObject::discriminant()`.
    #[must_use]
    pub const fn discriminant(&self) -> u8 {
        match self {
            Self::EntityRef(_) => 0,
            Self::Value(_) => 1,
            Self::MemoryRef(_) => 2,
            Self::StatementRef(_) => 3,
        }
    }
}

/// Wire counterpart to `brain_core::EvidenceRef`.
///
/// `Inline` MUST contain ≤ 8 MemoryIds. Each entry is the raw 16-byte
/// `MemoryId` packed form. Confidence + timestamp + extractor metadata
/// that brain-core's `EvidenceEntry` carries is NOT re-sent over the
/// wire — the handler supplies them server-side from the request
/// context. Add-evidence ops carry the metadata explicitly via a
/// follow-up structured payload.
///
/// **A list is the only form.** `brain_core::EvidenceRef` also has an
/// `Overflow` pointer into the `evidence_overflow` id space, and that id has
/// no wire form: **I1** forbids a tenant surface emitting an engine id, and
/// nothing opaque-encodes this one. Both directions are already closed by it —
/// a write naming an overflow id is refused, and a read dereferences the
/// pointer before projecting — so the variant had no reachable use and is
/// gone rather than kept as a shape a client could construct.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum EvidenceRefWire {
    Inline(#[serde(with = "crate::cbor::vec_byte_array16")] Vec<[u8; 16]>),
}

// ---------------------------------------------------------------------------
// Request structs.
// ---------------------------------------------------------------------------

/// `STATEMENT_CREATE` (`0x0140`).
///
/// Server allocates the `StatementId`; the request does NOT carry one.
///
/// Predicate is the canonical `"namespace:name"` form; the handler
/// resolves it via `brain_metadata::predicate_lookup_by_qname`.
///
/// `valid_from_unix_nanos`, `valid_to_unix_nanos`, `event_at_unix_nanos`:
/// `0` = absent. `event_at_unix_nanos` MUST be non-zero iff
/// `kind == Event`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementCreateRequest {
    pub kind: StatementKindWire,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    pub predicate: String,
    pub object: StatementObjectWire,
    pub confidence: f32,
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,
    pub valid_from_unix_nanos: u64,
    pub valid_to_unix_nanos: u64,
    pub event_at_unix_nanos: u64,
    pub schema_version: u32,
    /// Optional conversation/run this statement belongs to. `0`
    /// (`SessionId::NONE`, the default when omitted) is the default
    /// session. A grouping key, not an isolation boundary — the server
    /// stamps it onto the statement row so a session-scoped RECALL shows
    /// this statement alongside its session's memories.
    #[serde(default)]
    pub session_id: u64,
    /// Effective identity this statement-create runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_GET` (`0x0141`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementGetRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    /// If `true` and the row is superseded, the server returns the
    /// current statement in the chain (with
    /// `returned_via_supersession = true` in the response).
    pub follow_supersession: bool,
    /// Effective identity this get runs as, on behalf of the authenticated
    /// connection principal. `None` (the common case, and omitted on the wire)
    /// means the op runs as the connection's own key-bound identity. The get is
    /// scoped to the effective `(namespace, space)` — a foreign tenant's
    /// statement id reads as `NotFound`, never across the boundary.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_SUPERSEDE` (`0x0142`).
///
/// Server runs CREATE for `new_statement` then links the old + new
/// atomically inside one redb txn.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementSupersedeRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub old_statement_id: WireUuid,
    pub new_statement: StatementCreateRequest,
    /// Effective identity this supersede runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    ///
    /// This is the one that counts: `new_statement` carries its own `act_as`
    /// field because it is a standalone request type, but the server reads
    /// the selector off the outer request, so setting it on the inner one
    /// has no effect.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_TOMBSTONE` (`0x0143`).
///
/// `reason` byte values: `1=SourceMemoryForgotten / 2=UserRequest /
/// 3=SchemaInvalidation / 4=ExtractorRetraction`. `reason_message`
/// is capped at 4 KiB by the validator.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementTombstoneRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    pub reason: u8,
    pub reason_message: String,
    /// Effective identity this tombstone runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_RETRACT` (`0x0144`).
///
/// Hard delete: tombstones immediately + schedules zero-out after
/// the grace period. Distinct from `STATEMENT_TOMBSTONE` in that
/// retracted statements are excluded from `STATEMENT_HISTORY`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementRetractRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    pub reason: u8,
    pub reason_message: String,
    /// Effective identity this retraction runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_RESOLVE_CONFLICT` (`0x0147`).
///
/// Names the surviving claim in a contested cell. Every other contesting
/// claim is superseded by the survivor, the survivor returns to `Current`,
/// and the conflict row records who closed it and when. Leaving `CONTESTED`
/// is an operation and never an inference.
///
/// The survivor's id identifies the contest: the cell is the survivor's own
/// `(subject, predicate)`, so a caller cannot resolve one cell while naming a
/// claim from another.
///
/// Requires `RESOLVE` and a trust tier at least the highest present in the
/// contest. Defeating a `CURATED` claim therefore needs `CURATED`, whichever
/// side of the contest that claim is on.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementResolveConflictRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub survivor_statement_id: WireUuid,
    /// Audit note recorded with the resolution. Capped at 4 KiB.
    pub reason_message: String,
    /// Effective identity this resolution runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_VOID` (`0x0148`) — retroactive invalidation.
///
/// "Was never true", which is a different end from "stopped being true".
/// The named claim's interval is **excluded** from world-time reads rather
/// than superseded, and the row carries its own reason code saying the
/// interval was never valid.
///
/// A void also reverts every `valid_to` the voided claim caused: §7 sets a
/// beaten row's `valid_to` from the winner's `valid_from`, so voiding the
/// winner without that revert leaves the loser truncated by an interval that
/// never existed and both ends of the cell read as not current.
///
/// Excluding a claim is strictly more destructive than superseding one — a
/// voided interval is gone from every world-time read — so this carries the
/// same gate as the other three currency-moving operations: `RESOLVE` plus
/// the highest trust tier present in the affected cell.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementVoidRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    /// Why the interval was never valid. Audit-only; capped at 4 KiB.
    pub reason_message: String,
    /// Effective identity this void runs as, on behalf of the authenticated
    /// connection principal. `None` (the common case, and omitted on the
    /// wire) means the op runs as the connection's own key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_RETIER` (`0x0149`).
///
/// A tier is immutable after write, so changing one is an explicit, audited
/// operation rather than a later write — otherwise a later write becomes an
/// upgrade path. `new_tier` is a `brain_core::TrustTier` discriminant
/// (`0 = Reported, 1 = Observed, 2 = Asserted, 3 = Curated`).
///
/// Gated on `RESOLVE` and the highest tier present in the contest, not on
/// `ADMIN`: a key that mints keys is not the same authority as one that may
/// defeat a curated claim, and the tier a re-tier moves is exactly what the
/// other three operations are gated against.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementRetierRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    /// Target tier as a `TrustTier` discriminant.
    pub new_tier: u8,
    /// Audit note recorded with the change. Capped at 4 KiB.
    pub reason_message: String,
    /// Effective identity this re-tier runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_HISTORY` (`0x0145`).
///
/// `anchor_id` may be a `StatementId` (any member of the chain) or
/// a chain-root id — server resolves.
/// `limit` must be in `1..=1000`. `cursor` is opaque — empty on the first
/// page, then the `next_cursor` echoed from the previous response. Pagination
/// is keyset on the immutable chain `version`; echoing a cursor back with a
/// different `include_tombstoned` is rejected `stale_cursor`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementHistoryRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub anchor_id: WireUuid,
    pub include_tombstoned: bool,
    pub limit: u32,
    pub cursor: Vec<u8>,
    /// Effective identity this history read runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    /// Scoped to the effective `(namespace, space)`, so the returned revisions
    /// are the target identity's, never the connection principal's.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `STATEMENT_LIST` (`0x0146`). Lists canonical entity-subject facts with a
/// live cited source in the effective namespace and space.
///
/// Empty fields:
/// - `subject == [0;16]` → no subject filter.
/// - `predicate == ""` → no predicate filter.
/// - `kind == 0` → no kind filter; otherwise matches `StatementKindWire`.
/// - `time_range_*_unix_nanos == 0` → no time bound.
///
/// `limit` must be in `1..=1000`. Use an empty `cursor` for the first page
/// and echo `next_cursor` with the same filters to continue.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementListRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    pub predicate: String,
    pub kind: u8,
    pub min_confidence: f32,
    pub time_range_start_unix_nanos: u64,
    pub time_range_end_unix_nanos: u64,
    pub only_current: bool,
    pub include_tombstoned: bool,
    pub limit: u32,
    pub cursor: Vec<u8>,
    /// Effective identity this list runs as, on behalf of the authenticated
    /// connection principal. `None` (the common case, and omitted on the wire)
    /// means the op runs as the connection's own key-bound identity. The list
    /// is scoped to the effective `(namespace, space)`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests_req {
    use super::*;
    use crate::envelope::request::RequestBody;

    fn sample_uuid(seed: u8) -> WireUuid {
        let mut u = [0u8; 16];
        for (i, b) in u.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
        u
    }

    fn sample_create_request(object: StatementObjectWire) -> StatementCreateRequest {
        StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject: sample_uuid(1),
            predicate: "test:role".into(),
            object,
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(vec![[1u8; 16], [2u8; 16]]),
            extractor_id: 0,
            valid_from_unix_nanos: 1_700_000_000_000_000_000,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 1,
            session_id: 0,
            act_as: None,
        }
    }

    fn req_round_trip(body: RequestBody) {
        let bytes = body.encode();
        let decoded = RequestBody::decode(body.opcode(), &bytes)
            .unwrap_or_else(|e| panic!("decode failed for {:?}: {e}", body.opcode()));
        assert_eq!(decoded, body);
    }

    // ----- Requests -----

    #[test]
    fn statement_create_request_roundtrip_all_object_variants() {
        let cases = [
            StatementObjectWire::EntityRef(sample_uuid(10)),
            StatementObjectWire::Value(StatementValueWire::Text("hello".into())),
            StatementObjectWire::Value(StatementValueWire::Integer(-7)),
            StatementObjectWire::Value(StatementValueWire::Float(3.5)),
            StatementObjectWire::Value(StatementValueWire::Bool(true)),
            StatementObjectWire::Value(StatementValueWire::UnixNanos(42)),
            StatementObjectWire::Value(StatementValueWire::Blob(vec![0xDE, 0xAD])),
            StatementObjectWire::Value(StatementValueWire::Time(
                brain_core::StatedTime::parse("T09:30").unwrap(),
            )),
            StatementObjectWire::Value(StatementValueWire::Time(
                brain_core::StatedTime::parse("T10:05/T10:19").unwrap(),
            )),
            StatementObjectWire::MemoryRef([3u8; 16]),
            StatementObjectWire::StatementRef(sample_uuid(11)),
        ];
        for o in cases {
            req_round_trip(RequestBody::StatementCreate(sample_create_request(o)));
        }
    }

    #[test]
    fn statement_list_request_roundtrip() {
        // All filter fields populated.
        req_round_trip(RequestBody::StatementList(StatementListRequest {
            subject: sample_uuid(70),
            predicate: "test:role".into(),
            kind: 1,
            min_confidence: 0.5,
            time_range_start_unix_nanos: 1_000,
            time_range_end_unix_nanos: 2_000,
            only_current: true,
            include_tombstoned: false,
            limit: 100,
            cursor: vec![1, 2, 3],
            act_as: None,
        }));
        // Empty-filter case.
        req_round_trip(RequestBody::StatementList(StatementListRequest {
            subject: [0u8; 16],
            predicate: String::new(),
            kind: 0,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: false,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        }));
    }
}

// ============================================================
// Response payloads
// ============================================================

use brain_core::{
    EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, PredicateId, Statement,
    StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TombstoneReason,
    INLINE_EVIDENCE_CAP,
};
use smallvec::SmallVec;

// ---------------------------------------------------------------------------
// StatementView — read-side projection.
// ---------------------------------------------------------------------------

/// The interval and citation of a particular assertion witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CitedAssertionTime {
    #[serde(with = "crate::ops::assertion_read::assertion_id")]
    pub assertion_id: AssertionId,
    pub citation: brain_core::time::Span,
    pub time: brain_core::nodes::ProjectedAssertionTime,
    pub recorded_at_unix_nanos: u64,
}

/// Wire-domain projection of `brain_core::Statement`.
/// Absent identifiers use `[0; 16]`. Absent timestamps use `None`.
///
/// `predicate` is the canonical `"namespace:name"` form — the server
/// resolves the `PredicateId` registry row to its string at projection
/// time.
///
/// `subject` is the resolved `EntityId` for resolved subjects; for
/// pending subjects, `subject == [0;16]` and `subject_pending_audit_id`
/// carries the audit row id. `flags & 1 != 0` ⇔ subject is pending.
///
/// `flags` is the subject discriminator and nothing else — bit 0 pending,
/// bit 1 memory-subject, neither set entity. A claim's currency is
/// [`StatementView::state`], never a flag bit: the two are set from
/// different columns and a reader that conflates them reports a pending
/// subject as a contested claim.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementView {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    pub kind: StatementKindWire,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject_pending_audit_id: WireUuid,
    pub predicate: String,
    pub object: StatementObjectWire,
    /// The entity subject's name and kind, read in the snapshot that read
    /// the claim; empty for a pending or memory subject.
    pub subject_caption: crate::ops::relation::EntityCaptionWire,
    /// The entity object's name and kind, read in the snapshot that read the
    /// claim; empty for an object that is not an entity.
    pub object_caption: crate::ops::relation::EntityCaptionWire,
    /// Whether the claim affirms its object (`positive`) or denies it
    /// (`negative`): a denied value is one the subject does not hold.
    #[serde(with = "crate::ops::assertion_read::PolarityCodec")]
    pub polarity: brain_core::nodes::Polarity,
    pub confidence: f32,
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,
    pub extracted_at_unix_nanos: u64,
    pub schema_version: u32,
    pub valid_from_unix_nanos: Option<u64>,
    pub valid_to_unix_nanos: Option<u64>,
    pub event_at_unix_nanos: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertion_times: Vec<CitedAssertionTime>,
    /// When an event happened as its source states it (`"T10:05"`,
    /// `"T10:05/T10:19"`, `"2026-12-21"`), whether or not it names an
    /// instant; absent for a claim that is no event or states no time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_time: Option<brain_core::StatedTime>,
    pub version: u32,
    #[serde(with = "crate::cbor::byte_array16")]
    pub superseded_by: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub supersedes: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub chain_root: WireUuid,
    pub tombstoned: bool,
    pub tombstoned_at_unix_nanos: u64,
    pub tombstone_reason: u8,
    pub flags: u32,
    /// `true` iff this statement is stateful (per-statement signal).
    pub is_stateful: bool,
    /// The claim's stored state.
    ///
    /// `Contested` is the marker that makes a disagreement addressable: no
    /// claim in the cell is current, every contesting claim carries it, and
    /// `STATEMENT_RESOLVE_CONFLICT` names the survivor by the
    /// `statement_id` of one of them. A caller must not read `Unspecified`
    /// — what a peer that carries no state decodes to — as `Current`.
    ///
    /// Distinct from [`Self::flags`], which discriminates the subject's kind
    /// and carries no currency.
    #[serde(default)]
    pub state: ClaimStateWire,
}

// ---------------------------------------------------------------------------
// Errors raised by wire → brain-core conversion.
// ---------------------------------------------------------------------------

/// Failures from [`StatementView::to_statement`] /
/// [`evidence_ref_from_wire`] / [`statement_object_from_wire`].
#[derive(thiserror::Error, Debug)]
pub enum WireToStatementError {
    #[error("inline evidence list exceeds cap of {cap}; got {len}")]
    EvidenceInlineTooLarge { len: usize, cap: usize },

    #[error("unknown StatementKindWire byte {0}")]
    UnknownKind(u8),

    #[error("unknown TombstoneReason byte {0}")]
    UnknownTombstoneReason(u8),
}

// ---------------------------------------------------------------------------
// Conversion helpers — StatementObject ↔ wire.
// ---------------------------------------------------------------------------

#[must_use]
pub fn statement_value_to_wire(v: &StatementValue) -> StatementValueWire {
    match v {
        StatementValue::Text(s) => StatementValueWire::Text(s.clone()),
        StatementValue::Integer(i) => StatementValueWire::Integer(*i),
        StatementValue::Float(f) => StatementValueWire::Float(*f),
        StatementValue::Bool(b) => StatementValueWire::Bool(*b),
        StatementValue::UnixNanos(n) => StatementValueWire::UnixNanos(*n),
        StatementValue::Blob(b) => StatementValueWire::Blob(b.clone()),
        StatementValue::Time(t) => StatementValueWire::Time(t.clone()),
    }
}

#[must_use]
pub fn statement_value_from_wire(w: &StatementValueWire) -> StatementValue {
    match w {
        StatementValueWire::Text(s) => StatementValue::Text(s.clone()),
        StatementValueWire::Integer(i) => StatementValue::Integer(*i),
        StatementValueWire::Float(f) => StatementValue::Float(*f),
        StatementValueWire::Bool(b) => StatementValue::Bool(*b),
        StatementValueWire::UnixNanos(n) => StatementValue::UnixNanos(*n),
        StatementValueWire::Blob(b) => StatementValue::Blob(b.clone()),
        StatementValueWire::Time(t) => StatementValue::Time(t.clone()),
    }
}

#[must_use]
pub fn statement_object_to_wire(o: &StatementObject) -> StatementObjectWire {
    match o {
        StatementObject::Entity(id) => StatementObjectWire::EntityRef(id.to_bytes()),
        StatementObject::Value(v) => StatementObjectWire::Value(statement_value_to_wire(v)),
        StatementObject::Memory(m) => StatementObjectWire::MemoryRef(m.to_be_bytes()),
        StatementObject::Statement(s) => StatementObjectWire::StatementRef(s.to_bytes()),
    }
}

#[must_use]
pub fn statement_object_from_wire(w: &StatementObjectWire) -> StatementObject {
    match w {
        StatementObjectWire::EntityRef(id) => StatementObject::Entity(EntityId::from_bytes(*id)),
        StatementObjectWire::Value(v) => StatementObject::Value(statement_value_from_wire(v)),
        StatementObjectWire::MemoryRef(m) => StatementObject::Memory(MemoryId::from_be_bytes(*m)),
        StatementObjectWire::StatementRef(s) => {
            StatementObject::Statement(StatementId::from_bytes(*s))
        }
    }
}

// ---------------------------------------------------------------------------
// Conversion helpers — EvidenceRef ↔ wire.
// ---------------------------------------------------------------------------

/// Convert brain-core's evidence list to the wire shape. Note that the
/// per-entry confidence/timestamp/extractor metadata that brain-core
/// carries is **dropped** in the wire encoding — the wire form
/// carries only `MemoryId`s. Server-side projections that need the
/// metadata should call `evidence_overflow_load` for overflow lists
/// and read inline metadata from the storage layer directly.
///
/// An overflow pointer has no wire form (**I1**), so a projector dereferences
/// it with `evidence_overflow_load` before calling this. One that did not
/// projects the claim with no citations — the same degrade an overflow row
/// that is gone already produces, which the read path logs and counts. The
/// claim, its subject, its predicate and its history are still true and worth
/// returning, so this does not fail the row.
#[must_use]
pub fn evidence_ref_to_wire(e: &EvidenceRef) -> EvidenceRefWire {
    let memory_ids = match e {
        EvidenceRef::Inline(entries) => entries
            .iter()
            .map(|e| e.memory_id.to_be_bytes())
            .collect::<Vec<[u8; 16]>>(),
        EvidenceRef::Overflow(_) => Vec::new(),
    };
    EvidenceRefWire::Inline(memory_ids)
}

/// The memory ids a wire evidence list cites, with no entry built.
///
/// For a caller whose evidence is a bare id list — a relation's is — so it
/// never has to name a writer for entries it would discard.
///
/// # Errors
///
/// [`WireToStatementError::EvidenceInlineTooLarge`] when the list exceeds
/// [`INLINE_EVIDENCE_CAP`], the same bound the entry-building decode applies.
pub fn evidence_memory_ids_from_wire(
    w: &EvidenceRefWire,
) -> Result<Vec<MemoryId>, WireToStatementError> {
    match w {
        EvidenceRefWire::Inline(memory_ids) => {
            if memory_ids.len() > INLINE_EVIDENCE_CAP {
                return Err(WireToStatementError::EvidenceInlineTooLarge {
                    len: memory_ids.len(),
                    cap: INLINE_EVIDENCE_CAP,
                });
            }
            Ok(memory_ids
                .iter()
                .map(|m| MemoryId::from_be_bytes(*m))
                .collect())
        }
    }
}

/// Convert the wire shape back to brain-core's `EvidenceRef`. Inline
/// entries get zero confidence / zero timestamp / extractor_id = 0;
/// callers that need the per-entry metadata read it from the storage
/// layer's overflow row (or from a future add-evidence payload that
/// carries the metadata explicitly).
///
/// `source_group` comes from the authenticated credential, never the wire.
/// A credential contributes once per memory regardless of its delegated subject.
pub fn evidence_ref_from_wire(
    w: &EvidenceRefWire,
    source_group: brain_core::SourceGroup,
) -> Result<EvidenceRef, WireToStatementError> {
    match w {
        EvidenceRefWire::Inline(memory_ids) => {
            if memory_ids.len() > INLINE_EVIDENCE_CAP {
                return Err(WireToStatementError::EvidenceInlineTooLarge {
                    len: memory_ids.len(),
                    cap: INLINE_EVIDENCE_CAP,
                });
            }
            let mut entries =
                SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::with_capacity(memory_ids.len());
            for mid in memory_ids {
                entries.push(EvidenceEntry {
                    memory_id: MemoryId::from_be_bytes(*mid),
                    source_group,
                    confidence_milli: 0,
                    timestamp_unix_nanos: 0,
                    extractor_id: ExtractorId::from(0),
                });
            }
            Ok(EvidenceRef::inline(entries))
        }
    }
}

// ---------------------------------------------------------------------------
// StatementKind ↔ wire.
// ---------------------------------------------------------------------------

#[must_use]
pub fn statement_kind_to_wire(k: StatementKind) -> StatementKindWire {
    match k {
        StatementKind::Fact => StatementKindWire::Fact,
        StatementKind::Preference => StatementKindWire::Preference,
        StatementKind::Event => StatementKindWire::Event,
        StatementKind::Attribute => StatementKindWire::Attribute,
        StatementKind::Relation => StatementKindWire::Relation,
        StatementKind::Directive => StatementKindWire::Directive,
        StatementKind::Custom(b) => StatementKindWire::Custom(b),
    }
}

#[must_use]
pub fn statement_kind_from_wire(w: StatementKindWire) -> StatementKind {
    match w {
        StatementKindWire::Fact => StatementKind::Fact,
        StatementKindWire::Preference => StatementKind::Preference,
        StatementKindWire::Event => StatementKind::Event,
        StatementKindWire::Attribute => StatementKind::Attribute,
        StatementKindWire::Relation => StatementKind::Relation,
        StatementKindWire::Directive => StatementKind::Directive,
        StatementKindWire::Custom(b) => StatementKind::Custom(b),
    }
}

// ---------------------------------------------------------------------------
// StatementView ↔ Statement.
// ---------------------------------------------------------------------------

/// The wire polarity of a stored claim: an affirmed claim is `positive`, a
/// denied one `negative`.
#[must_use]
pub const fn polarity_to_wire(polarity: brain_core::Polarity) -> brain_core::nodes::Polarity {
    match polarity {
        brain_core::Polarity::Affirmed => brain_core::nodes::Polarity::Positive,
        brain_core::Polarity::Denied => brain_core::nodes::Polarity::Negative,
    }
}

/// The stored claim polarity a wire polarity names.
#[must_use]
pub const fn polarity_from_wire(polarity: brain_core::nodes::Polarity) -> brain_core::Polarity {
    match polarity {
        brain_core::nodes::Polarity::Positive => brain_core::Polarity::Affirmed,
        brain_core::nodes::Polarity::Negative => brain_core::Polarity::Denied,
    }
}

impl StatementView {
    /// Build a wire view from a brain-core `Statement` with uncaptioned
    /// endpoints. The handler resolves `predicate_qname` via the registry
    /// (string form `"namespace:name"`).
    #[must_use]
    pub fn from_statement(s: &Statement, predicate_qname: String) -> Self {
        // `flags` bit 0 = pending subject, bit 1 = memory subject, bit 2 =
        // literal subject; none set = entity. `subject` carries the 16 id
        // bytes for entity / memory / literal subjects,
        // `subject_pending_audit_id` the audit id for pending ones. A literal
        // subject's words travel as its subject caption's name.
        let (subject, subject_pending_audit_id, flags) = match s.subject {
            SubjectRef::Entity(id) => (id.to_bytes(), [0u8; 16], 0u32),
            SubjectRef::Pending(audit) => ([0u8; 16], audit.to_bytes(), 1u32),
            SubjectRef::Memory(id) => (id.to_be_bytes(), [0u8; 16], 2u32),
            SubjectRef::Literal(id) => (id.to_bytes(), [0u8; 16], 4u32),
        };

        Self {
            statement_id: s.id.to_bytes(),
            kind: statement_kind_to_wire(s.kind),
            subject,
            subject_pending_audit_id,
            predicate: predicate_qname,
            object: statement_object_to_wire(&s.object),
            subject_caption: crate::ops::relation::EntityCaptionWire::default(),
            object_caption: crate::ops::relation::EntityCaptionWire::default(),
            polarity: polarity_to_wire(s.polarity),
            confidence: s.confidence,
            evidence: evidence_ref_to_wire(&s.evidence),
            extractor_id: s.extractor_id.raw(),
            extracted_at_unix_nanos: s.extracted_at_unix_nanos,
            schema_version: s.schema_version,
            valid_from_unix_nanos: s.valid_from_unix_nanos,
            valid_to_unix_nanos: s.valid_to_unix_nanos,
            event_at_unix_nanos: s.event_at_unix_nanos,
            event_time: s.event_time.clone(),
            assertion_times: Vec::new(),
            version: s.version,
            superseded_by: s
                .superseded_by
                .map(StatementId::to_bytes)
                .unwrap_or([0u8; 16]),
            supersedes: s.supersedes.map(StatementId::to_bytes).unwrap_or([0u8; 16]),
            chain_root: s.chain_root.to_bytes(),
            tombstoned: s.tombstoned,
            tombstoned_at_unix_nanos: s.tombstoned_at_unix_nanos.unwrap_or(0),
            tombstone_reason: s.tombstone_reason.map(TombstoneReason::as_u8).unwrap_or(0),
            flags,
            is_stateful: s.is_stateful,
            state: ClaimStateWire::from(s.currency),
        }
    }

    /// This view with its entity subject and entity object captioned.
    #[must_use]
    pub fn with_captions(
        self,
        subject_caption: crate::ops::relation::EntityCaptionWire,
        object_caption: crate::ops::relation::EntityCaptionWire,
    ) -> Self {
        Self {
            subject_caption,
            object_caption,
            ..self
        }
    }

    /// Whether this claim is one of a contested cell's disputing claims, and
    /// therefore a candidate survivor for `STATEMENT_RESOLVE_CONFLICT`.
    #[must_use]
    pub const fn is_contested(&self) -> bool {
        self.state.is_contested()
    }

    /// Whether the subject of this claim is still pending resolution, in
    /// which case `subject_pending_audit_id` names the audit row and
    /// `subject` is zero.
    #[must_use]
    pub const fn is_subject_pending(&self) -> bool {
        self.flags & 1 != 0
    }

    /// Project a wire view back to a brain-core `Statement`. The
    /// caller supplies the resolved `predicate` since the wire-side
    /// carries the canonical string and not the interned u32 id.
    pub fn to_statement(&self, predicate: PredicateId) -> Result<Statement, WireToStatementError> {
        let kind = statement_kind_from_wire(self.kind);
        // A wire view carries no provenance. Its projected writer and evidence
        // group share the view's placeholder channel.
        let writer = brain_core::WriterChannel::first_party(0);
        let subject = if self.flags & 1 != 0 {
            SubjectRef::Pending(brain_core::AuditId::from_bytes(
                self.subject_pending_audit_id,
            ))
        } else if self.flags & 4 != 0 {
            SubjectRef::Literal(brain_core::LiteralId::from_bytes(self.subject))
        } else if self.flags & 2 != 0 {
            SubjectRef::Memory(brain_core::MemoryId::from_raw(u128::from_be_bytes(
                self.subject,
            )))
        } else {
            SubjectRef::Entity(EntityId::from_bytes(self.subject))
        };

        let tombstone_reason = if self.tombstone_reason == 0 {
            None
        } else {
            Some(TombstoneReason::from_u8(self.tombstone_reason).ok_or(
                WireToStatementError::UnknownTombstoneReason(self.tombstone_reason),
            )?)
        };

        let opt_nz = |v: u64| if v == 0 { None } else { Some(v) };
        let opt_id = |b: [u8; 16]| {
            if b == [0u8; 16] {
                None
            } else {
                Some(StatementId::from_bytes(b))
            }
        };

        Ok(Statement {
            id: StatementId::from_bytes(self.statement_id),
            kind,
            subject,
            predicate,
            object: statement_object_from_wire(&self.object),
            confidence: self.confidence,
            evidence: evidence_ref_from_wire(&self.evidence, writer.source_group())?,
            extractor_id: ExtractorId::from(self.extractor_id),
            extracted_at_unix_nanos: self.extracted_at_unix_nanos,
            schema_version: self.schema_version,
            valid_from_unix_nanos: self.valid_from_unix_nanos,
            valid_to_unix_nanos: self.valid_to_unix_nanos,
            event_at_unix_nanos: self.event_at_unix_nanos,
            event_time: self.event_time.clone(),
            // The view carries no occurred time.
            occurred: None,
            literal_subject: match subject {
                SubjectRef::Literal(_) => brain_core::LiteralSubject::new(
                    self.subject_caption.name.as_deref().unwrap_or_default(),
                    None,
                ),
                _ => None,
            },
            version: self.version,
            superseded_by: opt_id(self.superseded_by),
            supersedes: opt_id(self.supersedes),
            chain_root: StatementId::from_bytes(self.chain_root),
            tombstoned: self.tombstoned,
            tombstoned_at_unix_nanos: opt_nz(self.tombstoned_at_unix_nanos),
            tombstone_reason,
            is_stateful: self.is_stateful,
            // Bi-temporal field — wire layer doesn't carry it yet;
            // a follow-up will extend `StatementView` and route
            // the value through here. Until then the wire-decoded
            // statement is treated as "still active in record-time".
            record_invalidated_at_unix_nanos: None,
            polarity: polarity_from_wire(self.polarity),
            // Truth-state fields the wire struct does not carry yet. A
            // decoded statement states what holds, is observed rather than
            // asserted, carries no delegated channel, and is current as of
            // the instant it was extracted.
            modality: brain_core::ClaimModality::Actual,
            tier: brain_core::TrustTier::Observed,
            writer,
            // The view names no end user, so none is recoverable here, and
            // nothing writes this projection back.
            asserted_by: None,
            // The view names no stating entity.
            stated_by: None,
            // A peer that carries no state is read as current, which is the
            // only reading available: the wire says nothing and a decoded
            // claim must be in some state. A peer that does carry one is
            // believed.
            currency: self
                .state
                .to_currency()
                .unwrap_or(brain_core::Currency::Current),
            state_since_unix_nanos: self.extracted_at_unix_nanos,
        })
    }
}

// ---------------------------------------------------------------------------
// Response structs.
// ---------------------------------------------------------------------------

/// Reply to `STATEMENT_CREATE` (`0x01C0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementCreateResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    /// `[0; 16]` unless auto-supersession fired (Preference kind with a
    /// prior current row at same `(subject, predicate)`).
    #[serde(with = "crate::cbor::byte_array16")]
    pub auto_superseded: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub chain_root: WireUuid,
}

/// Reply to `STATEMENT_GET` (`0x01C1`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementGetResponse {
    pub statement: StatementView,
    /// `true` iff `follow_supersession = true` redirected to a later
    /// chain entry.
    pub returned_via_supersession: bool,
}

/// Reply to `STATEMENT_SUPERSEDE` (`0x01C2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementSupersedeResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub new_statement_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub chain_root: WireUuid,
    pub version: u32,
}

/// Reply to `STATEMENT_TOMBSTONE` (`0x01C3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementTombstoneResponse {
    pub tombstoned_at_unix_nanos: u64,
}

/// Reply to `STATEMENT_RETRACT` (`0x01C4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementRetractResponse {
    pub retracted_at_unix_nanos: u64,
    /// When the GC sweep will physically reclaim the row.
    pub will_zero_at_unix_nanos: u64,
}

/// Reply to `STATEMENT_RESOLVE_CONFLICT` (`0x01C7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementResolveConflictResponse {
    pub resolved_at_unix_nanos: u64,
    /// How many contesting claims the survivor displaced.
    pub superseded_count: u32,
}

/// Reply to `STATEMENT_VOID` (`0x01C8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementVoidResponse {
    pub voided_at_unix_nanos: u64,
    /// How many rows had a `valid_to` the voided claim had set, and got it
    /// back. Zero is the normal case for a claim that beat nobody.
    pub reverted_valid_to_count: u32,
}

/// Reply to `STATEMENT_RETIER` (`0x01C9`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementRetierResponse {
    pub retiered_at_unix_nanos: u64,
    /// The tier the row carried before the change, as a `TrustTier`
    /// discriminant.
    pub previous_tier: u8,
}

/// Single-frame snapshot reply for `STATEMENT_HISTORY` (`0x01C5`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementHistoryResponseFrame {
    /// Chain entries in `version` ascending order (one page).
    pub items: Vec<StatementView>,
    #[serde(with = "crate::cbor::byte_array16")]
    pub chain_root: WireUuid,
    /// The full chain length (not the page size), so a client can render
    /// "page of N".
    pub total_versions: u32,
    /// Empty when the chain is exhausted; otherwise the opaque keyset token
    /// to resume from on the next request.
    pub next_cursor: Vec<u8>,
    pub is_final: bool,
}

impl StatementHistoryResponseFrame {
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

/// Single-frame page of canonical facts for `STATEMENT_LIST` (`0x01C6`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementListResponseFrame {
    pub items: Vec<StatementView>,
    /// Opaque continuation. Empty when no further fact matches the filters.
    pub next_cursor: Vec<u8>,
    /// Number of facts carried in this frame.
    pub cumulative_count: u32,
    pub is_final: bool,
}

impl StatementListResponseFrame {
    #[must_use]
    pub fn from_page(items: Vec<StatementView>, next_cursor: Vec<u8>) -> Self {
        Self {
            cumulative_count: items.len() as u32,
            items,
            next_cursor,
            is_final: true,
        }
    }

    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests_resp {
    use super::*;
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceOverflowId, EvidenceRef, ExtractorId, MemoryId,
        PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject, SubjectRef,
    };
    use brain_core::{StatementValue, INLINE_EVIDENCE_CAP};
    use smallvec::SmallVec;

    fn mem(byte: u16) -> MemoryId {
        MemoryId::pack(byte.into(), SessionId::NONE.into(), 0)
    }

    fn sample_statement(object: StatementObject) -> Statement {
        let id = StatementId::new();
        let subject = EntityId::new();
        let mut s = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            PredicateId::from(7),
            object,
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(0),
            0.9,
            EvidenceRef::inline({
                let mut sv = SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::new();
                sv.push(EvidenceEntry::from_parts(
                    mem(1),
                    brain_core::SourceGroup::from_group_id(1),
                    0.8,
                    1_700_000_000_000_000_000,
                    ExtractorId::from(0),
                ));
                sv
            }),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        s.valid_from_unix_nanos = Some(1_700_000_000_000_000_000);
        s
    }

    #[test]
    fn view_round_trip_entity_object() {
        let s = sample_statement(StatementObject::Entity(EntityId::new()));
        let view = StatementView::from_statement(&s, "test:role".into());
        let back = view.to_statement(s.predicate).unwrap();
        // Evidence metadata is dropped on the wire, so re-project the
        // original through the wire and compare.
        let expected_wire = StatementView::from_statement(&s, "test:role".into())
            .to_statement(s.predicate)
            .unwrap();
        assert_eq!(back, expected_wire);
        // View carries the not-stateful default.
        assert!(!view.is_stateful);
    }

    #[test]
    fn view_carries_stateful_flag() {
        let mut s = sample_statement(StatementObject::Entity(EntityId::new()));
        s.is_stateful = true;
        let view = StatementView::from_statement(&s, "test:role".into());
        assert!(view.is_stateful);
        let back = view.to_statement(s.predicate).unwrap();
        assert!(back.is_stateful);
    }

    #[test]
    fn a_time_value_reads_in_its_single_form_and_refuses_any_other_string() {
        let decode = |text: &str| {
            let mut bytes = Vec::new();
            ciborium::into_writer(
                &std::collections::BTreeMap::from([("Time", text)]),
                &mut bytes,
            )
            .unwrap();
            ciborium::from_reader::<StatementValueWire, _>(bytes.as_slice())
        };
        // Ops schedule, legal deadline, outage window.
        for (written, stated) in [
            ("T09:30:00", "T09:30"),
            ("XXXX-03-03", "XXXX-03-03"),
            ("T10:05/T10:19", "T10:05/T10:19"),
        ] {
            assert_eq!(
                decode(written).unwrap(),
                StatementValueWire::Time(brain_core::StatedTime::parse(stated).unwrap()),
                "{written}"
            );
        }
        for words in ["half past nine", "next Monday", ""] {
            assert!(decode(words).is_err(), "{words}");
        }
    }

    #[test]
    fn view_round_trip_value_variants() {
        let cases = [
            StatementObject::Value(StatementValue::Text("hi".into())),
            StatementObject::Value(StatementValue::Integer(-5)),
            StatementObject::Value(StatementValue::Float(2.5)),
            StatementObject::Value(StatementValue::Bool(true)),
            StatementObject::Value(StatementValue::UnixNanos(42)),
            StatementObject::Value(StatementValue::Blob(vec![1, 2, 3])),
            StatementObject::Value(StatementValue::Time(
                brain_core::StatedTime::parse("XXXX-03-03").unwrap(),
            )),
            StatementObject::Memory(mem(9)),
            StatementObject::Statement(StatementId::new()),
        ];
        for o in cases {
            let s = sample_statement(o.clone());
            let view = StatementView::from_statement(&s, "test:p".into());
            let back = view.to_statement(s.predicate).unwrap();
            assert_eq!(back.object, o);
        }
    }

    #[test]
    fn view_pending_subject_round_trip() {
        let mut s = sample_statement(StatementObject::Value(StatementValue::Bool(false)));
        let audit = brain_core::AuditId::new();
        s.subject = SubjectRef::Pending(audit);

        let view = StatementView::from_statement(&s, "test:p".into());
        assert_eq!(view.subject, [0u8; 16]);
        assert_eq!(view.subject_pending_audit_id, audit.to_bytes());
        assert_eq!(view.flags & 1, 1);

        let back = view.to_statement(s.predicate).unwrap();
        match back.subject {
            SubjectRef::Pending(a) => assert_eq!(a, audit),
            other => panic!("expected Pending, got {other:?}"),
        }
    }

    #[test]
    fn view_chain_fields_preserved() {
        let mut s = sample_statement(StatementObject::Entity(EntityId::new()));
        let prior = StatementId::new();
        s.supersedes = Some(prior);
        s.chain_root = prior;
        s.version = 2;

        let view = StatementView::from_statement(&s, "test:p".into());
        let back = view.to_statement(s.predicate).unwrap();
        assert_eq!(back.supersedes, Some(prior));
        assert_eq!(back.chain_root, prior);
        assert_eq!(back.version, 2);
    }

    #[test]
    fn wire_evidence_uses_the_authenticated_source_group() {
        let memory = MemoryId::pack(1, SessionId::NONE.into(), 7);
        let wire = EvidenceRefWire::Inline(vec![memory.to_be_bytes()]);
        let alice =
            brain_core::WriterChannel::delegated(7, 70, SubjectRef::Entity(EntityId::new()));
        let bob = brain_core::WriterChannel::delegated(7, 71, SubjectRef::Entity(EntityId::new()));
        let alice_evidence = evidence_ref_from_wire(&wire, alice.source_group()).unwrap();
        let bob_evidence = evidence_ref_from_wire(&wire, bob.source_group()).unwrap();

        assert_ne!(alice.identity(), bob.identity());
        assert_eq!(alice_evidence, bob_evidence);
        match alice_evidence {
            EvidenceRef::Inline(entries) => {
                assert_eq!(entries[0].key(), (alice.source_group(), memory));
            }
            other => panic!("expected inline evidence, got {other:?}"),
        }
    }

    #[test]
    fn evidence_inline_too_large_rejected() {
        let big = vec![[0u8; 16]; INLINE_EVIDENCE_CAP + 1];
        let err = evidence_ref_from_wire(
            &EvidenceRefWire::Inline(big),
            brain_core::SourceGroup::from_group_id(1),
        )
        .unwrap_err();
        matches!(
            err,
            WireToStatementError::EvidenceInlineTooLarge { cap: 8, .. }
        )
        .then_some(())
        .expect("expected EvidenceInlineTooLarge");
    }

    /// An overflow pointer is an engine id space, so it has no wire form
    /// (**I1**). A projector that reaches the wire still holding one has not
    /// dereferenced it, and the claim projects with no citations rather than
    /// carrying the id out to a caller that could pass it back.
    #[test]
    fn an_overflow_pointer_has_no_wire_form_and_projects_no_citations() {
        let wire = evidence_ref_to_wire(&EvidenceRef::Overflow(EvidenceOverflowId::new()));
        assert_eq!(wire, EvidenceRefWire::Inline(Vec::new()));
        // And the one wire form decodes to an inline list, never to a pointer:
        // there is no shape a client can send that names an engine id.
        let back = evidence_ref_from_wire(&wire, brain_core::SourceGroup::from_group_id(1))
            .expect("the inline form decodes");
        match back {
            EvidenceRef::Inline(entries) => assert!(entries.is_empty()),
            other => panic!("expected an inline list, got {other:?}"),
        }
    }

    #[test]
    fn object_discriminants_stable() {
        assert_eq!(StatementObjectWire::EntityRef([0u8; 16]).discriminant(), 0);
        assert_eq!(
            StatementObjectWire::Value(StatementValueWire::Bool(false)).discriminant(),
            1
        );
        assert_eq!(StatementObjectWire::MemoryRef([0u8; 16]).discriminant(), 2);
        assert_eq!(
            StatementObjectWire::StatementRef([0u8; 16]).discriminant(),
            3
        );
    }
}
