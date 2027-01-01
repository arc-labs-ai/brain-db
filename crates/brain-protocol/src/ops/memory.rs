//! Cognitive-op requests: ENCODE / ENCODE_VECTOR_DIRECT / RECALL / PLAN /
//! REASON / FORGET.

use brain_core::nodes::assertion::{Modality, Polarity};

use crate::envelope::request::{WireMemoryId, WireSessionId, WireUuid};
use crate::ops::assertion_read::{
    AssertionInspectView, AttachmentView, CreatedAtView, DeclaredAgentView, DerivationReceiptView,
    PromotedAssertionView, ReferenceLabelView, SourceContextView,
};
use crate::ops::space_state::{Known, UnknownReason};
use crate::shared::enums::ClaimStateWire;
use crate::shared::primitives::{
    EdgeKindWire, ForgetMode, MemoryKindWire, ObservationInput, PlanState, PlanStrategy,
};

mod checked_answer;
mod event_operator;
mod hit_evidence;
mod multihop_trace;
mod recall_paths;
mod time_window;

pub use checked_answer::*;
pub use event_operator::*;
pub use hit_evidence::*;
pub use multihop_trace::*;
pub use recall_paths::*;
pub use time_window::*;

/// Per-request effective-identity selector carried on data-plane op
/// requests. When present, the op runs as this `(namespace, space)` on
/// behalf of the authenticated connection principal, for the end user named
/// by `subject`; when the field is absent the op runs as the connection's
/// own key-bound identity.
///
/// Honored only when the connection principal holds `can_act_as` and
/// `namespace` lies within its granted `may_act` allowlist — otherwise
/// the op is rejected with `ActAsDenied`. This is the wire form only;
/// the trust model (connection-principal-vs-effective-identity, the six
/// invariants) is enforced server-side, not by this codec.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActAs {
    /// Effective namespace. Must be within the principal's `may_act`
    /// allowlist; anything outside it is rejected.
    pub namespace: String,
    /// Structured, opaque effective-space selector (e.g.
    /// `"support-bot:user123"`). The server derives the 16-byte storage
    /// `SpaceId = UUIDv5(namespace, space)` at request ingress; it is
    /// never parsed for sub-scopes. An empty string selects the
    /// connection's key-bound space (single-space keys, zero ceremony).
    ///
    /// Named `space`, not `space_id`: `space_id` is the derived 16-byte id
    /// everywhere else in this protocol, and calling the input string by the
    /// same name meant the one sentence above had to say both. Two values,
    /// two names.
    pub space: String,
    /// The end user whose rows this op writes, within the effective space.
    ///
    /// Opaque to Brain and interpreted only inside `(namespace, space)`, so
    /// one tenant's subject string can never name another tenant's subject.
    /// The server derives a stable 16-byte subject id from it and seals this
    /// op's rows beneath that subject's own data key; erasing the subject
    /// destroys that key and with it every row sealed under it. A subject is
    /// a data-partitioning claim, not an authority claim: it widens no
    /// capability, and the grant below still bounds what the op may do.
    ///
    /// Printable ASCII (`0x21..=0x7E`), at most 256 bytes, matched byte for
    /// byte. A value outside that is refused with `ActAsDenied` rather than
    /// reshaped to fit, because a reshaped subject names a different end user.
    ///
    /// An empty string (omitted on the wire) names no subject: the op is
    /// filed under the connection's own credential identity, and a delegated
    /// op carrying none has nothing per-subject to erase.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub subject: String,
    /// The capability bits this op runs with. The effective identity receives
    /// `grant & principal & DELEGABLE` and nothing more, so a selector must
    /// name every bit its op needs — a grant of `0` conveys no capability at
    /// all. There is no floor: nothing is ORed in, so a delegated identity is
    /// never a superset of its delegator. A bit outside the delegable set, or
    /// one the connection principal does not itself hold, is rejected with
    /// `ActAsDenied` rather than masked off. `ADMIN` (`1 << 5`) is never
    /// delegable — it mints and revokes keys, so a delegate holding it could
    /// issue itself a credential its delegator never authorized — and nor are
    /// `ACT_AS` (the right to re-delegate) and `LLM_CREDENTIAL` (the
    /// credential the namespace pays with).
    ///
    /// Wire: omitted from the CBOR map when `0` and defaulted to `0` when
    /// absent.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub grant: u32,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip_serializing_if passes `&T`.
fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Nonempty caller-supplied correlation identifier, at most 128 UTF-8 bytes.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "String")]
pub struct ClientRequestId(String);

impl ClientRequestId {
    pub const MAX_BYTES: usize = 128;

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ClientRequestIdError {
    #[error("client_request_id must not be empty")]
    Empty,
    #[error(
        "client_request_id is {len} bytes, exceeding the {} byte limit",
        ClientRequestId::MAX_BYTES
    )]
    TooLong { len: usize },
}

impl TryFrom<String> for ClientRequestId {
    type Error = ClientRequestIdError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value.is_empty() {
            return Err(ClientRequestIdError::Empty);
        }
        if value.len() > Self::MAX_BYTES {
            return Err(ClientRequestIdError::TooLong { len: value.len() });
        }
        Ok(Self(value))
    }
}

/// Attribution stored with a memory. Session attribution is carried by the row.
#[derive(Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemorySourceWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_request_id: Option<ClientRequestId>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_byte_array16"
    )]
    pub key_id: Option<WireUuid>,
}

impl std::fmt::Debug for MemorySourceWire {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemorySourceWire")
            .field("client_request_id", &self.client_request_id)
            .finish_non_exhaustive()
    }
}

/// `ENCODE_REQ` body. Expresses client *intent* only: the text to
/// remember, where it belongs, and its source context. Brain's
/// write router decides everything mechanical — the memory kind,
/// salience, whether the write deduplicates against an existing row, and
/// which edges get wired — server-side. Clients do not (and cannot)
/// dictate that machinery; they say what to remember, not how to file it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncodeRequest {
    pub text: String,
    pub session_id: WireSessionId,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Source metadata supplied separately from the utterance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_context: Option<SourceContextView>,
    /// Effective identity this encode runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    /// How long the write blocks before replying. This is the single
    /// completion knob for writes (reads use `trace` instead — see the API
    /// convention on [`WaitMode`]).
    ///
    /// - [`WaitMode::Ack`] (the default, omitted on the wire): return as soon
    ///   as the WAL record is durable — the synchronous ack. The async
    ///   derivation stages (auto-edge / succession / extractor) run
    ///   in the background and flow through SUBSCRIBE; the response carries
    ///   `lsn` + `pending_stages` to follow them, and `trace` is `None`.
    /// - [`WaitMode::Derived`]: block until the async derivation completes,
    ///   then return a populated `trace: EncodeTrace` — the full per-stage
    ///   timeline plus every artifact the write produced (vector, record,
    ///   keyword terms, entities / statements / relations /
    ///   graph). Bounded by the shard's trace drain window so a stalled worker
    ///   can't hang the call; stragglers are marked `Timeout` and still land
    ///   in `MEMORY_INSPECT` later.
    #[serde(default, skip_serializing_if = "WaitMode::is_ack")]
    pub wait: WaitMode,
    /// Opt out of content dedup and force a distinct memory. Default `false`:
    /// Brain dedupes text ENCODE within the session using the text and the
    /// normalized creator. A repeat returns the existing MemoryId
    /// (was_deduplicated = true) and writes nothing new. Set `true` when the
    /// same text is a genuinely distinct observation that must coexist (e.g. the
    /// same fact recorded at a different source creation time). Omitted on
    /// the wire in the default (dedup-on) case.
    #[serde(default, skip_serializing_if = "is_false")]
    pub allow_duplicates: bool,
}

/// False opt-in flags are absent from the CBOR map.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(b: &bool) -> bool {
    !*b
}

/// Write-completion mode — how long a write op blocks before it returns.
///
/// **API convention:** writes take `wait` (this enum); reads take `trace:
/// bool`. They are never both on one op. On a write, waiting and the trace
/// payload are one decision — the only reason to wait for async derivation is
/// to observe it, and the only way to observe it is to wait — so a single
/// `wait` knob controls both (its payload follows its timing). On a read there
/// is no async to wait for, so `trace` is a pure observability toggle with no
/// timing effect.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum WaitMode {
    /// Return after the durable sync ack; async derivation runs in the
    /// background. The fast default.
    #[default]
    Ack = 0,
    /// Block until async derivation completes, then return the full trace.
    Derived = 1,
}

impl WaitMode {
    /// `true` for the default [`WaitMode::Ack`] — used to omit the field from
    /// the wire map in the common case.
    #[must_use]
    pub fn is_ack(&self) -> bool {
        matches!(self, WaitMode::Ack)
    }
}

/// Admin / bulk-import encode path — NOT a primary client verb. Brain
/// owns the embedding model; ordinary clients send text via `ENCODE` and
/// let the server embed it. This op exists for bulk or administrative
/// import from deployments running their own (often domain-specific or
/// multi-modal) embedder outside Brain: the caller supplies the embedding
/// vector itself plus the fingerprint of the model that produced it. The
/// server skips its own embed step entirely, but still runs every
/// downstream validation, dedup, slot reservation, edge wiring, and write
/// submission.
///
/// The vector must be L2-normalised within `+/- 1e-3` (cosine
/// similarity assumes unit norm) and the fingerprint must match the
/// shard's currently-loaded model. Both checks fail with
/// `InvalidArgument` carrying a precise human-readable reason — power
/// users get to debug their embed pipeline.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncodeVectorDirectRequest {
    /// Text that produced the vector. Stored verbatim (for tantivy +
    /// future re-embedding). May be empty when the upstream embedder
    /// is multi-modal — but the server still requires a stable
    /// identifier; pass an empty string and the content-hash dedup
    /// path becomes a vector-bytes hash instead.
    pub text: String,
    /// Source metadata supplied separately from the utterance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_context: Option<SourceContextView>,
    /// The L2-normalised embedding (`VECTOR_DIM` floats for the stored
    /// fingerprint Brain ships with). Server validates length matches
    /// `brain_embed::VECTOR_DIM` and the norm is within tolerance.
    ///
    /// Excluded from the CBOR map: the floats ride the trailing raw
    /// little-endian `f32` section of the payload at full precision (CBOR
    /// would tag each float and round to half-precision). The encode arm
    /// appends them; the decode arm repopulates this field from the
    /// trailing bytes. `serde(default)` lets the CBOR-only decode
    /// reconstruct the struct with an empty vector before it is filled.
    #[serde(skip, default)]
    pub vector: Vec<f32>,
    /// Fingerprint of the model that produced `vector`. Must match
    /// the shard's loaded model fingerprint — a mismatch fails the
    /// write because the resulting memory would be unsearchable
    /// against future text-cued recalls.
    #[serde(with = "crate::cbor::byte_array16")]
    pub model_fingerprint: [u8; 16],
    pub session_id: WireSessionId,
    pub kind: MemoryKindWire,
    pub salience_hint: f32,
    pub edges: Vec<EdgeRequest>,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    pub deduplicate: bool,
    /// Effective identity this direct-vector encode runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// Edge attached to an `ENCODE_REQ`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeRequest {
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    pub weight: f32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallRequest {
    pub cue_text: String,
    /// An optional name that seeds subject statement ranking.
    ///
    /// **Rank only.** It is resolved server-side through a name index, which
    /// can resolve to the wrong entity when two entities share a name, so it
    /// may raise a candidate and must never address a cell. Declaring the
    /// cell is [`Self::resolved_cell`], which carries the subject's id.
    /// With an empty hint, the server may detect known subject names in the cue.
    /// Subject ranking needs a cue. A hint without a cue is accepted and does not change the answer.
    pub subject_name: String,
    /// Safety cap on returned items (set members / episodic hits). NOT a
    /// ranking knob — the answer's shape comes from the data + kind, never
    /// from a caller count. `0` ⇒ server default.
    pub max_results: u32,
    pub confidence_threshold: f32,
    pub session_filter: Option<Vec<WireSessionId>>,
    pub age_bound_unix_nanos: Option<u64>,
    /// Bi-temporal time-travel anchor. When `Some(t)`, the read is
    /// resolved against the state the substrate believed at record-time
    /// `t` (statement results are filtered to that as-of view) and `t`
    /// also becomes the reference point for recency ranking. `None` is
    /// the current-state default. Distinct from `age_bound_unix_nanos`,
    /// which is a lower-bound *event-time* cutoff.
    pub as_of_record_time_unix_nanos: Option<u64>,
    /// Empty selects all kinds.
    #[serde(default)]
    pub kinds: Vec<MemoryKindWire>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub speaker: Option<String>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default,
        with = "crate::cbor::opt_byte_array16"
    )]
    pub entity: Option<WireUuid>,
    /// Selects current memories when omitted.
    #[serde(default)]
    pub state: MemoryListStateWire,
    pub salience_floor: f32,
    pub include_edges: bool,
    /// Enable bounded one-hop expansion from the highest fused hits.
    #[serde(default = "recall_graph_default")]
    pub include_graph: bool,
    /// Whether to return stored UTF-8 text for hits and exchange members.
    /// When unset, both text fields are empty strings.
    pub include_text: bool,
    /// When set, RECALL reads against a snapshot that includes the
    /// txn's pending writes (read-your-writes).
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Opt-in per-stage observability. When `true`, the FINAL response
    /// frame carries a populated `trace: RecallTrace` describing each
    /// retriever lane's outcome/latency/count, the filter-chain survivor
    /// counts, the rerank outcome, and the total wall-time — the same data
    /// the read pipeline already computes internally. When `false` (the
    /// default) the pipeline discards that data as before, so the flag is
    /// zero-cost on the hot path. Distinct from the debug-only
    /// `QUERY_TRACE` op, which returns rendered text rather than structured
    /// data on the read itself.
    #[serde(default)]
    pub trace: bool,
    /// Effective identity this recall runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    /// RECALL serves one exact `(namespace, space)` scope. `Namespace` scope
    /// is refused because it would cross the exact-space generation boundary.
    #[serde(default)]
    pub scope: RecallScopeWire,
    /// The shape the caller asks the answer to take (§5a's `want`).
    ///
    /// Honoured, refused, or displaced by the truth state with the state
    /// named — never approximated, and never silently. `None` (the common
    /// case, and omitted on the wire) declares no shape and resolves to
    /// `PASSAGES`, which the response reports as not-declared. The checked
    /// options ask the planner to ground the cue and publish a typed proof
    /// disposition separately from the passage shape.
    ///
    /// `Singular` or `Set` asked for with no `resolved_cell` is refused
    /// `invalid_argument` with `PASSAGES` named as the alternative in the
    /// error's details: answering `PASSAGES` instead would be an
    /// approximation of the shape the caller asked for. `Scalar` resolves
    /// over the filter set rather than over a cell, so it needs no
    /// declaration and is refused only on a cue that cannot be filtered,
    /// with the paged `SET` form named instead.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub want: Option<WantWire>,
    /// The `(subject, predicate)` cell the question is about, declared by
    /// the caller.
    ///
    /// This is the truth-side address: resolution reads the cell index by
    /// lookup, so the pair names the claim whose value is the answer.
    /// `None` (omitted on the wire) declares no cell, and then no claim
    /// shape is reachable — the answer is `PASSAGES`, which is the honest
    /// shape for a question the engine could not locate.
    ///
    /// Distinct from [`Self::subject_name`], which is a rank-lane seed and
    /// never addresses a cell.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub resolved_cell: Option<ResolvedCell>,
    /// Keyset cursor into a `SET` answer's claims: empty on the first page,
    /// then the `claims_next_cursor` the previous response carried. A `SET`
    /// is complete and paged, never cut by a candidate bound, and
    /// [`Self::max_results`] bounds the page.
    pub claims_cursor: Vec<u8>,
    /// Explicit event query over the exact space. Cannot be combined with
    /// `want` or `resolved_cell`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_operator: Option<EventOperatorWire>,
    /// When the asked-about memories were said: memories whose said-at
    /// instant falls inside rank higher, and no memory is removed. See
    /// [`RecallTimeWindowWire`] for its two forms. `None` (omitted on the
    /// wire) still reads numeric dates the cue writes with a year.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_window: Option<RecallTimeWindowWire>,
}

/// RECALL scope selector. Exact-space resident RECALL accepts `Space` and
/// refuses `Namespace`; it never widens reads across spaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RecallScopeWire {
    #[default]
    Space,
    Namespace,
}

/// The `(subject, predicate)` cell a caller declares a question to be about.
///
/// Both halves or neither: the cell index is keyed on the pair and is
/// addressable by the pair alone, so half a declaration addresses nothing.
/// The engine decides the *value* of the cell and the caller decides *which*
/// cell — a candidate ranked first does not win on that account.
///
/// `kind` is deliberately absent. A kind is a row filter and never a key
/// column, and a cell may hold rows of several kinds; putting one in the
/// address would make a declared cell unaddressable.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedCell {
    /// The subject's resolved entity id. `[0; 16]` declares no subject,
    /// which leaves the cell unaddressed.
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    /// The canonical `"namespace:name"` predicate qname. Empty declares no
    /// predicate, which leaves the cell unaddressed.
    pub predicate: String,
}

impl ResolvedCell {
    /// Whether this declaration addresses a cell. A pair missing either half
    /// addresses nothing, and a claim shape asked for against it is refused.
    #[must_use]
    pub fn addresses_a_cell(&self) -> bool {
        self.subject != [0u8; 16] && !self.predicate.is_empty()
    }
}

/// The shape a caller may ask for: `want` in a cue (§5a).
///
/// Narrower than [`AnswerShapeWire`] by design. `EMPTY` and `CONTESTED` are
/// truth states the engine reports and never shapes a caller can request —
/// asking for them would be asking the engine to find a disagreement rather
/// than to answer a question — so they are absent here and reachable only as
/// the state that displaces what was asked for.
#[derive(
    Clone,
    Copy,
    Debug,
    Eq,
    PartialEq,
    Hash,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum WantWire {
    /// One claim, with its evidence. Requires a declared cell.
    Singular = 0,
    /// Every current claim in the cell, complete and paged by a cursor.
    /// Requires a declared cell. Honoured as a one-element `SET` when the
    /// cell turns out to be single-valued, which is not an error.
    Set = 1,
    /// A number over the filter set, with the filter stated. Resolves over
    /// the filter set rather than over a declared cell, and is refused on a
    /// cue that cannot be filtered, with the paged `SET` form offered.
    Scalar = 2,
    /// Bounded memories: the honest shape for a cue that is not
    /// claim-shaped. The engine bounds them to what the cue's answer admits
    /// (one answer, several, or none) and `top_k` then caps them; `top_k`
    /// never adds a memory. Available on request, and what an omitted
    /// `want` resolves to.
    Passages = 3,
    /// A checked relationship value or existence result.
    Checked = 4,
    /// The distinct values of a checked relationship projection.
    CheckedList = 5,
    /// The count of distinct values of a checked relationship projection.
    CheckedCount = 6,
}

impl WantWire {
    /// Whether this want names a claim in a cell, and therefore requires a
    /// declared cell to be addressable at all.
    #[must_use]
    pub const fn needs_a_declared_cell(self) -> bool {
        matches!(self, Self::Singular | Self::Set)
    }

    /// Whether the caller requested checked relationship projection.
    #[must_use]
    pub const fn is_checked(self) -> bool {
        matches!(self, Self::Checked | Self::CheckedList | Self::CheckedCount)
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    pub start: PlanState,
    pub goal: PlanState,
    pub budget: PlanBudget,
    pub strategy_hint: Option<PlanStrategy>,
    pub session_filter: Option<Vec<WireSessionId>>,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Opt-in per-stage observability. When `true`, the FINAL response
    /// frame carries a populated `trace: PlanTrace` describing every node
    /// the bidirectional BFS visited (in both directions) and every meeting
    /// point found, including the ones dropped by the `max_paths` cap. When
    /// `false` (the default) the pipeline discards that data as before, so
    /// the flag is zero-cost on the hot path. Mirrors `RecallRequest.trace`.
    #[serde(default)]
    pub trace: bool,
    /// Effective identity this plan runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// — plan budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanBudget {
    pub max_steps: u32,
    pub max_wall_time_ms: u32,
    pub max_branches_explored: u32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReasonRequest {
    pub observation: ObservationInput,
    pub depth: u32,
    pub confidence_threshold: f32,
    pub session_filter: Option<Vec<WireSessionId>>,
    pub max_inferences: u32,
    pub budget_wall_time_ms: u32,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Opt-in per-stage observability. When `true`, the FINAL response
    /// frame carries a populated `trace: ReasonTrace` describing the full
    /// base-candidate set, every edge the outward walk considered (and why
    /// each was pruned), the un-collapsed per-item score components, and
    /// whether topic-alignment centroid computation ran. When `false` (the
    /// default) the pipeline discards that data as before, so the flag is
    /// zero-cost on the hot path. Mirrors `RecallRequest.trace`.
    #[serde(default)]
    pub trace: bool,
    /// Effective identity this reason runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForgetRequest {
    pub memory_id: WireMemoryId,
    pub mode: ForgetMode,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Effective identity this forget runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

fn lifecycle_memory_id<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<WireMemoryId, D::Error> {
    let raw = <WireMemoryId as serde::Deserialize>::deserialize(deserializer)?;
    let id = brain_core::MemoryId::from_raw(raw);
    if id.version() == 0 || id.reserved() != 0 {
        return Err(serde::de::Error::custom("invalid memory_id"));
    }
    Ok(raw)
}

fn lifecycle_page_limit<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<u32, D::Error> {
    let limit = <u32 as serde::Deserialize>::deserialize(deserializer)?;
    if !(1..=100).contains(&limit) {
        return Err(serde::de::Error::custom("limit must be between 1 and 100"));
    }
    Ok(limit)
}

const fn history_default_limit() -> u32 {
    50
}

const fn related_default_limit() -> u32 {
    5
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryHistoryRequest {
    #[serde(deserialize_with = "lifecycle_memory_id")]
    pub memory_id: WireMemoryId,
    #[serde(
        default = "history_default_limit",
        deserialize_with = "lifecycle_page_limit"
    )]
    pub limit: u32,
    /// Empty on the first page.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cursor: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryHistoryKind {
    Stored,
    FactAdded,
    FactSuperseded,
    FactRetracted,
    RelationAdded,
    RelationSuperseded,
    Linked,
    Unlinked,
    Superseded,
    Forgotten,
    Restored,
    Reextracted,
}

/// Who made a history change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryHistoryActorKind {
    /// Brain's extraction derived the change from the memory's text.
    Extraction,
    /// A caller's write; `actor` names the subject it acted as.
    Subject,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryHistoryEntry {
    /// Change record time in Unix nanoseconds.
    pub at: u64,
    pub change: MemoryHistoryKind,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_byte_array16"
    )]
    pub object_id: Option<WireUuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by_memory: Option<WireMemoryId>,
    /// The subject a `Subject` change acted as; absent for any other actor.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_byte_array16"
    )]
    pub actor: Option<WireUuid>,
    /// Absent when the change recorded no actor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_kind: Option<MemoryHistoryActorKind>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryHistoryResponse {
    /// Entries in chronological order.
    pub items: Vec<MemoryHistoryEntry>,
    /// Empty when the page exhausts the results.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next_cursor: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated_before: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryRelatedGroupKind {
    SharedEntity,
    SharedRelation,
    Contradicts,
    Supersedes,
    SupersededBy,
    SameExchange,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MemoryRelatedRequest {
    pub memory_id: WireMemoryId,
    pub limit: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<MemoryRelatedGroupKind>,
    /// A continuation cursor belongs to exactly one group.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cursor: Vec<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

impl<'de> serde::Deserialize<'de> for MemoryRelatedRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            #[serde(deserialize_with = "lifecycle_memory_id")]
            memory_id: WireMemoryId,
            #[serde(
                default = "related_default_limit",
                deserialize_with = "lifecycle_page_limit"
            )]
            limit: u32,
            group: Option<MemoryRelatedGroupKind>,
            #[serde(default)]
            cursor: Vec<u8>,
            act_as: Option<ActAs>,
        }

        let Fields {
            memory_id,
            limit,
            group,
            cursor,
            act_as,
        } = <Fields as serde::Deserialize>::deserialize(deserializer)?;
        if group.is_none() && !cursor.is_empty() {
            return Err(serde::de::Error::custom("cursor requires a related group"));
        }
        Ok(Self {
            memory_id,
            limit,
            group,
            cursor,
            act_as,
        })
    }
}

/// One related memory, listed once per group.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryRelatedItem {
    pub memory: MemoryListItem,
    /// Every entity or relation-pair id the memory shares with the anchor
    /// memory in a shared group; empty in the other groups.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "crate::cbor::vec_byte_array16"
    )]
    pub via: Vec<WireUuid>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryRelatedGroup {
    pub group: MemoryRelatedGroupKind,
    /// Distinct listed related memories when `count_exact`; otherwise the
    /// group's index count, an upper bound on them.
    pub count: u64,
    pub count_exact: bool,
    /// Items in descending strength order.
    pub items: Vec<MemoryRelatedItem>,
    /// Empty when the page exhausts the results.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next_cursor: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryRelatedResponse {
    pub groups: Vec<MemoryRelatedGroup>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemorySupersedeRequest {
    #[serde(deserialize_with = "lifecycle_memory_id")]
    pub memory_id: WireMemoryId,
    pub text: String,
    pub session_id: WireSessionId,
    /// Source metadata for the replacement, supplied separately from its text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_context: Option<SourceContextView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemorySupersedeResponse {
    pub memory_id: WireMemoryId,
    pub superseded_id: WireMemoryId,
    pub lsn: u64,
    pub pending_stages: Vec<StageKind>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestoreRequest {
    #[serde(deserialize_with = "lifecycle_memory_id")]
    pub memory_id: WireMemoryId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestoreOutcome {
    Restored,
    AlreadyActive,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RestoreResponse {
    pub memory_id: WireMemoryId,
    pub outcome: RestoreOutcome,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReextractRequest {
    #[serde(deserialize_with = "lifecycle_memory_id")]
    pub memory_id: WireMemoryId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReextractOutcome {
    Queued,
    AlreadyExtracted,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReextractResponse {
    pub memory_id: WireMemoryId,
    pub outcome: ReextractOutcome,
    pub write_lsn: u64,
}

// ============================================================
// MEMORY_LIST — paginated enumeration read
// ============================================================

/// Sort key for `MEMORY_LIST`.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum MemoryListSortWire {
    Created = 0,
}

/// Sort direction for `MEMORY_LIST`.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum MemoryListDirWire {
    Asc = 0,
    Desc = 1,
}

/// Lifecycle predicate for `MEMORY_LIST` and `RECALL`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryListStateWire {
    #[default]
    Current,
    Superseded,
    Forgotten,
}

/// Settlement predicate for `MEMORY_LIST`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryListPipelineWire {
    Settled,
    Processing,
    Failed,
}

/// `MEMORY_LIST` (0x0027) — a scoped keyset page in creation order.
/// A resume cursor is valid only for the scope, order and filters that minted it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryListRequest {
    pub sort: MemoryListSortWire,
    pub dir: MemoryListDirWire,
    /// Page size, validated server-side to `1..=100`.
    pub limit: u32,
    /// Empty on the first page; otherwise the opaque `next_cursor`.
    pub cursor: Vec<u8>,
    /// Empty selects all kinds.
    pub kinds: Vec<MemoryKindWire>,
    /// Literal lexical query over memory text and speaker.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub q: Option<String>,
    #[serde(default)]
    pub state: MemoryListStateWire,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pipeline: Option<MemoryListPipelineWire>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub speaker: Option<String>,
    #[serde(
        with = "crate::cbor::opt_byte_array16",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub entity: Option<WireUuid>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub session: Option<WireSessionId>,
    /// Empty selects all IDs. A nonempty set may contain at most 100 IDs.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub ids: Vec<WireMemoryId>,
    /// Inclusive lower ingestion bound in unix nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub ingested_from: Option<u64>,
    /// Inclusive upper ingestion bound in unix nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub ingested_to: Option<u64>,
    /// Effective identity this list runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity. The list is scoped to the effective
    /// `(namespace, space)`, so it enumerates only that tenant's memories.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// Lifecycle fields present on a memory read row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
#[serde(try_from = "MemoryLifecycleFields")]
pub enum MemoryLifecycleWire {
    Current,
    Superseded {
        superseded_by: WireMemoryId,
    },
    Forgotten {
        forgotten_at: u64,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        restore_until: Option<u64>,
    },
}

#[derive(serde::Deserialize)]
struct MemoryLifecycleFields {
    state: MemoryLifecycleState,
    superseded_by: Option<WireMemoryId>,
    forgotten_at: Option<u64>,
    restore_until: Option<u64>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum MemoryLifecycleState {
    Current,
    Superseded,
    Forgotten,
}

impl TryFrom<MemoryLifecycleFields> for MemoryLifecycleWire {
    type Error = &'static str;

    fn try_from(fields: MemoryLifecycleFields) -> Result<Self, Self::Error> {
        match (
            fields.state,
            fields.superseded_by,
            fields.forgotten_at,
            fields.restore_until,
        ) {
            (MemoryLifecycleState::Current, None, None, None) => Ok(Self::Current),
            (MemoryLifecycleState::Superseded, Some(superseded_by), None, None) => {
                Ok(Self::Superseded { superseded_by })
            }
            (MemoryLifecycleState::Forgotten, None, Some(forgotten_at), restore_until) => {
                Ok(Self::Forgotten {
                    forgotten_at,
                    restore_until,
                })
            }
            _ => Err("memory lifecycle fields do not match state"),
        }
    }
}

/// Provenance and memory link counts for a memory read row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryRowCounts {
    pub statements: u64,
    pub entities: u64,
    /// Entities of the built-in Person type or of the `person` kind;
    /// included in `entities`.
    pub people: u64,
    pub relations: u64,
    pub links_in: u64,
    pub links_out: u64,
}

/// Stage of the per-memory pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPipelineStageWire {
    Embedding,
    Extraction,
    EntityResolution,
    StatementIndexing,
    LexicalPublication,
    StatementVectors,
    AutoEdges,
    TemporalEdges,
}

/// Failure cause of a memory pipeline stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPipelineCauseWire {
    PermanentProviderFailure,
    RetryExhausted,
    PublicationFailed,
    InvalidData,
}

/// Settlement summary for a memory read row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum MemoryPipelineWire {
    Settled,
    Processing {
        #[serde(skip_serializing_if = "Option::is_none", default)]
        stage: Option<MemoryPipelineStageWire>,
    },
    Failed {
        stage: MemoryPipelineStageWire,
        cause: MemoryPipelineCauseWire,
    },
    Unknown {
        reason: UnknownReason,
    },
}

/// One memory in a `MEMORY_LIST` page.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryListItem {
    pub memory_id: WireMemoryId,
    /// Owner space (16-byte storage key) the row belongs to.
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: [u8; 16],
    /// Session (conversation) the memory was encoded under; `0` = no session.
    pub session_id: WireSessionId,
    pub session_ordinal: Option<u64>,
    pub speaker: Option<String>,
    pub text: String,
    /// Raw memory-kind byte (0 = Episodic, 1 = Semantic, 2 = Consolidated).
    pub kind: u8,
    pub lifecycle: MemoryLifecycleWire,
    /// Brain ingestion time in Unix nanoseconds.
    pub ingested_at: u64,
    /// Source creation time at its stated precision.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::envelope::convert::deserialize_created_at"
    )]
    pub created_at: Option<CreatedAtView>,
    /// Point-in-time salience snapshot.
    pub salience_now: f32,
    pub salience_initial: f32,
    pub counts: Known<MemoryRowCounts>,
    pub pipeline: MemoryPipelineWire,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<MemorySourceWire>,
}

/// Cardinality of the selected result set.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "exactness", rename_all = "snake_case")]
pub enum MemoryListTotalWire {
    Exact { value: u64 },
    Estimate { value: u64 },
    Unknown,
}

/// Response body for `MEMORY_LIST` (`0x00A7`). Each request returns one page.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryListResponseFrame {
    pub items: Vec<MemoryListItem>,
    /// Empty when exhausted; otherwise the keyset token to resume with.
    pub next_cursor: Vec<u8>,
    pub total: MemoryListTotalWire,
    /// Ingestion time reached when the visit budget stopped the page.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scanned_through: Option<u64>,
}

// ============================================================
// MEMORY_SPEAKERS — the speaker names of the caller's memories
// ============================================================

/// Most names one `MEMORY_SPEAKERS` page returns.
pub const MEMORY_SPEAKERS_MAX_LIMIT: u32 = 100;

/// Most speaker registry rows one `MEMORY_SPEAKERS` page visits. A page
/// can end short of `limit`, even empty, with a `next_cursor` when it
/// visits this many rows whose speakers speak only in forgotten memories.
pub const MEMORY_SPEAKERS_MAX_SCAN: usize = 1024;

/// `MEMORY_SPEAKERS` (0x002E) — one page of the distinct speakers of the
/// caller's current memories, in the space's own stable order.
///
/// A speaker is listed while at least one current (not forgotten) memory
/// names it as its creator; each name is listed once, in the spelling it
/// was first written with, and is exactly what MEMORY_LIST's `speaker`
/// filter accepts.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemorySpeakersRequest {
    /// Page size, validated server-side to `1..=MEMORY_SPEAKERS_MAX_LIMIT`.
    pub limit: u32,
    /// Empty on the first page; otherwise the `next_cursor` of the page
    /// before.
    pub cursor: Vec<u8>,
    /// Effective identity this read runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) reads the connection's own `(namespace,
    /// space)`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// Response body for `MEMORY_SPEAKERS` (`0x00AE`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemorySpeakersResponse {
    /// Distinct speaker names, each listed once across the pages.
    pub speakers: Vec<String>,
    /// Empty when the listing is exhausted; otherwise the token to resume
    /// with.
    pub next_cursor: Vec<u8>,
}

/// `MEMORY_GET_REQ`. Reads canonical detail for one memory.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryGetRequest {
    pub memory_id: WireMemoryId,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// Outcome of a stage in the durable pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum MemoryPipelineStageStateWire {
    Queued,
    Started,
    Retrying,
    Completed,
    Failed { cause: MemoryPipelineCauseWire },
    Skipped,
}

/// One stage of a memory's current pipeline attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryPipelineStageRecordWire {
    pub stage: MemoryPipelineStageWire,
    #[serde(flatten)]
    pub state: MemoryPipelineStageStateWire,
    pub attempt: u64,
    /// Unix nanoseconds the stage reached `state`.
    pub at: Option<u64>,
    /// Unix nanoseconds the stage became runnable in this attempt: the
    /// write's acknowledgement for embedding, extraction and the link stages,
    /// the predecessor's completion for the stages extraction queues.
    /// `at − queued_at` is the stage's span, waiting included. Omitted when
    /// the attempt recorded no queue time for the stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued_at: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryPipelineDetailWire {
    /// The attempt ended with all required work complete.
    pub settled: bool,
    /// The attempt ended with nothing outstanding and a failed stage; only an
    /// operator repair continues the write.
    pub halted: bool,
    pub stages: Vec<MemoryPipelineStageRecordWire>,
}

/// Full memory row and durable pipeline from one snapshot.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryGetResponse {
    pub memory: MemoryListItem,
    pub text_len: u32,
    pub lsn: u64,
    /// Brain ingestion time in Unix nanoseconds.
    pub stored_at: u64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub supersedes: Option<WireMemoryId>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub superseded_by: Option<WireMemoryId>,
    pub pipeline: Known<MemoryPipelineDetailWire>,
}

/// `MEMORY_SIMILAR_REQ`. Searches using a memory's stored embedding.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemorySimilarRequest {
    pub memory_id: WireMemoryId,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub limit: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub min_score: Option<f32>,
    #[serde(default)]
    pub same_speaker: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemorySimilarItem {
    pub memory: MemoryListItem,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemorySimilarResponse {
    pub items: Vec<MemorySimilarItem>,
    /// The search budget stopped the query before it could complete.
    pub incomplete: bool,
}

/// `MEMORY_INSPECT_REQ` — fetch the anatomy of one memory: bounded sections,
/// and on traced reads one page per assertion and receipt collection.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryInspectRequest {
    pub memory_id: WireMemoryId,
    /// Maximum rows per section and per link direction, from 1 to 200. Defaults to 50.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub section_limit: Option<u32>,
    /// Record time in Unix nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub as_of: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub include: Vec<MemoryInspectInclude>,
    /// Effective identity for the read, on behalf of the connection principal.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    /// Include scoped diagnostic projections for this memory.
    #[serde(default, skip_serializing_if = "is_false")]
    pub trace: bool,
    /// Maximum rows per collection in a traced response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
    /// Resume the named collections at their returned positions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursors: Option<Box<crate::ops::assertion_read::InspectCursors>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryInspectInclude {
    Vector,
}

/// `MEMORY_INSPECT_RESP` — the available anatomy of one memory.
/// Missing and foreign memories return `MemoryNotFound`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryInspectResponse {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub artifact: EncodeStageArtifact,
    pub links: MemoryInspectSection<MemoryEdgeWire>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub statements: Option<MemoryInspectSection<InspectStatementWire>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub entities: Option<MemoryInspectSection<InspectEntityWire>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub relations: Option<MemoryInspectSection<InspectRelationWire>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub questions: Option<MemoryInspectSection<InspectQuestionWire>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub keywords: Option<MemoryInspectSection<InspectKeywordWire>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub indexing: Option<MemoryInspectSection<InspectIndexWire>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub exchange: Option<MemoryInspectSection<ExchangeMember>>,
    pub pending: Vec<MemoryInspectSectionName>,
    /// Source metadata from the authorized snapshot, projected on traced reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_context: Option<SourceContextView>,
    /// Bounded canonical assertion rows and their receipt, projected on traced reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assertion_inspect: Option<AssertionInspectView>,
    /// Diagnostic sections requested by `MemoryInspectRequest::trace`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<MemoryInspectDiagnostics>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryInspectSection<T> {
    pub rows: Vec<T>,
    /// Exact row count before truncation, when available.
    pub total: Option<u64>,
    pub truncated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryInspectSectionName {
    Statements,
    Entities,
    Relations,
    Links,
    Questions,
    Keywords,
    Indexing,
    Exchange,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectStatementWire {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    pub predicate: String,
    pub object: crate::ops::statement::StatementObjectWire,
    /// `negative` for a value the memory denies or replaces: the subject does
    /// not hold it.
    #[serde(with = "crate::ops::assertion_read::PolarityCodec")]
    pub polarity: brain_core::nodes::Polarity,
    pub kind: crate::ops::statement::StatementKindWire,
    pub confidence: f32,
    pub state: ClaimStateWire,
    pub valid_from: Option<u64>,
    pub valid_to: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertion_times: Vec<crate::ops::statement::CitedAssertionTime>,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub superseded_by: Option<WireUuid>,
    pub templated_questions: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectEntityWire {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: WireUuid,
    pub name: Option<String>,
    pub type_qname: String,
    /// The entity's open kind (`person`, `organization`, `place`, `thing`
    /// or a user detection label); `None` when no labelled evidence named it.
    pub kind: Option<String>,
    pub aliases: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectRelationWire {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    pub predicate: String,
    #[serde(with = "crate::cbor::byte_array16")]
    pub object: WireUuid,
    pub valid_from: Option<u64>,
    pub valid_to: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertion_times: Vec<crate::ops::statement::CitedAssertionTime>,
    pub state: InspectRelationStateWire,
    /// Whether the source affirms the relation or denies it.
    #[serde(with = "crate::ops::assertion_read::PolarityCodec")]
    pub polarity: brain_core::nodes::Polarity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectRelationStateWire {
    Active,
    Superseded,
    Tombstoned,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectQuestionWire {
    pub ordinal: u32,
    pub text: String,
    pub source: MatchedQuestionSourceWire,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub answer_range: Option<InspectTextRangeWire>,
}

/// Half-open byte range in the source text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectTextRangeWire {
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectKeywordWire {
    pub field: String,
    pub term: String,
    pub ranges: Vec<InspectTextRangeWire>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectIndexWire {
    pub index: InspectIndexNameWire,
    pub state: MemoryPipelineWire,
    pub at: Option<u64>,
    /// What the index holds for this memory. Present only once the index is
    /// settled and the inspection read the sections that count it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holds: Option<InspectIndexHoldsWire>,
}

/// What one index holds for a memory, keyed by the index it describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum InspectIndexHoldsWire {
    /// Distinct analyzed terms across the indexed text fields.
    Text { terms: u64, fields: u32 },
    /// Dimensions of the memory's embedding.
    Meaning { dims: u32 },
    /// Questions the memory answers.
    Question { questions: u64 },
    /// Entities the memory mentions and relations it evidences.
    Graph { entities: u64, relations: u64 },
    /// Memory links in either direction.
    RelationshipSearch { links: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectIndexNameWire {
    Text,
    Meaning,
    Question,
    Graph,
    RelationshipSearch,
}

/// One memory↔memory edge as returned by `MEMORY_INSPECT`.
///
/// `direction` is relative to the inspected memory: `Outgoing` means the
/// inspected memory is the edge's source. Without it a caller cannot tell
/// "this caused that" from "that caused this", since `peer` alone is
/// ambiguous.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryEdgeWire {
    pub kind: crate::shared::primitives::EdgeKindWire,
    pub direction: EdgeDirectionWire,
    /// The memory at the other end.
    pub peer: WireMemoryId,
    pub weight: f32,
    pub created_at_unix_nanos: u64,
    #[serde(default)]
    pub annotation: Option<String>,
}

/// Which way an edge points relative to the memory being inspected.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum EdgeDirectionWire {
    /// The inspected memory is the edge's source.
    Outgoing = 0,
    /// The inspected memory is the edge's target.
    Incoming = 1,
}

// ============================================================
// MEMORY_FEEDBACK — recall feedback
// ============================================================

/// Most items one `MEMORY_FEEDBACK_REQ` may carry.
pub const MEMORY_FEEDBACK_MAX_ITEMS: usize = 64;

/// Most current claims one `MEMORY_FEEDBACK_RESP` names in `wrong_claims`.
pub const MEMORY_FEEDBACK_MAX_WRONG_CLAIMS: usize = 32;

/// What the caller did with one recalled memory.
///
/// `Wrong` is a ranking signal, not a correction: the reply names the claims
/// the memory evidences, and a claim changes only by an explicit
/// `STATEMENT_SUPERSEDE` or `STATEMENT_RETRACT`. A verdict byte this build
/// does not name refuses the whole frame, because a misread verdict would
/// move ranking the wrong way.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum FeedbackVerdictWire {
    /// The memory contributed to the caller's answer.
    Used = 0,
    /// The memory was recalled and not used.
    NotUsed = 1,
    /// The memory states something the caller found to be false.
    Wrong = 2,
}

/// One memory's verdict inside a [`MemoryFeedbackRequest`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryFeedbackItem {
    pub memory_id: WireMemoryId,
    pub verdict: FeedbackVerdictWire,
    /// The claim the verdict is about, when the caller can name one.
    #[serde(
        with = "crate::cbor::opt_byte_array16",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub statement_id: Option<WireUuid>,
}

/// A feedback frame outside the bounds `MEMORY_FEEDBACK` accepts. A frame
/// that breaks one is refused whole, at construction and at decode.
#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum MemoryFeedbackBoundError {
    #[error("items must name at least one memory")]
    NoItems,
    #[error("items carries {count} entries; at most {MEMORY_FEEDBACK_MAX_ITEMS} are accepted")]
    TooManyItems { count: usize },
    #[error("memory {memory_id:#x} appears in items more than once")]
    DuplicateMemory { memory_id: WireMemoryId },
    #[error(
        "recorded plus unknown is {count}; at most {MEMORY_FEEDBACK_MAX_ITEMS} items are answered"
    )]
    TooManyOutcomes { count: usize },
    #[error(
        "wrong_claims carries {count} claims; at most {MEMORY_FEEDBACK_MAX_WRONG_CLAIMS} are named"
    )]
    TooManyWrongClaims { count: usize },
}

/// `MEMORY_FEEDBACK_REQ` — the caller's verdicts on memories a recall
/// returned. When the envelope carries an idempotency key, a repeat is
/// answered from the first application’s receipt and counts once.
///
/// Holds 1..=[`MEMORY_FEEDBACK_MAX_ITEMS`] items, each naming a distinct
/// memory. [`MemoryFeedbackRequest::new`] and
/// the decoder refuse anything else.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(
    try_from = "MemoryFeedbackRequestFields",
    into = "MemoryFeedbackRequestFields"
)]
pub struct MemoryFeedbackRequest {
    recall_request_id: Option<WireUuid>,
    items: Vec<MemoryFeedbackItem>,
    act_as: Option<ActAs>,
}

impl MemoryFeedbackRequest {
    /// Build a feedback request, refusing empty or
    /// oversized `items`, and a memory named twice.
    pub fn new(
        recall_request_id: Option<WireUuid>,
        items: Vec<MemoryFeedbackItem>,
        act_as: Option<ActAs>,
    ) -> Result<Self, MemoryFeedbackBoundError> {
        if items.is_empty() {
            return Err(MemoryFeedbackBoundError::NoItems);
        }
        if items.len() > MEMORY_FEEDBACK_MAX_ITEMS {
            return Err(MemoryFeedbackBoundError::TooManyItems { count: items.len() });
        }
        let mut ids = [0 as WireMemoryId; MEMORY_FEEDBACK_MAX_ITEMS];
        let ids = &mut ids[..items.len()];
        for (slot, item) in ids.iter_mut().zip(&items) {
            *slot = item.memory_id;
        }
        ids.sort_unstable();
        if let Some(pair) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(MemoryFeedbackBoundError::DuplicateMemory { memory_id: pair[0] });
        }
        Ok(Self {
            recall_request_id,
            items,
            act_as,
        })
    }

    /// The recall whose results this feedback judges, when the caller kept it.
    #[must_use]
    pub fn recall_request_id(&self) -> Option<WireUuid> {
        self.recall_request_id
    }

    /// The verdicts, one per distinct memory.
    #[must_use]
    pub fn items(&self) -> &[MemoryFeedbackItem] {
        &self.items
    }

    /// Effective identity this feedback runs as; `None` runs it as the
    /// connection's own key-bound identity.
    #[must_use]
    pub fn act_as(&self) -> Option<&ActAs> {
        self.act_as.as_ref()
    }
}

/// Wire mirror of [`MemoryFeedbackRequest`]; decoding goes through
/// [`MemoryFeedbackRequest::new`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryFeedbackRequestFields {
    #[serde(
        with = "crate::cbor::opt_byte_array16",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    recall_request_id: Option<WireUuid>,
    items: Vec<MemoryFeedbackItem>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    act_as: Option<ActAs>,
}

impl TryFrom<MemoryFeedbackRequestFields> for MemoryFeedbackRequest {
    type Error = MemoryFeedbackBoundError;

    fn try_from(fields: MemoryFeedbackRequestFields) -> Result<Self, Self::Error> {
        Self::new(fields.recall_request_id, fields.items, fields.act_as)
    }
}

impl From<MemoryFeedbackRequest> for MemoryFeedbackRequestFields {
    fn from(request: MemoryFeedbackRequest) -> Self {
        Self {
            recall_request_id: request.recall_request_id,
            items: request.items,
            act_as: request.act_as,
        }
    }
}

/// `MEMORY_FEEDBACK_RESP` — what one feedback request recorded.
///
/// `recorded` counts the items applied; `unknown` names the memories that
/// are absent from the caller's `(namespace, space)`, which are not
/// recorded. Together they answer at most [`MEMORY_FEEDBACK_MAX_ITEMS`]
/// items. `wrong_claims` names at most
/// [`MEMORY_FEEDBACK_MAX_WRONG_CLAIMS`] current claims that the `Wrong`
/// memories evidence, for the caller to supersede or retract.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(
    try_from = "MemoryFeedbackResponseFields",
    into = "MemoryFeedbackResponseFields"
)]
pub struct MemoryFeedbackResponse {
    recorded: u32,
    unknown: Vec<WireMemoryId>,
    wrong_claims: Vec<WireUuid>,
    recorded_at_unix_nanos: u64,
}

impl MemoryFeedbackResponse {
    /// Build a feedback reply, refusing more answered items than a request
    /// may carry and more than [`MEMORY_FEEDBACK_MAX_WRONG_CLAIMS`] claims.
    pub fn new(
        recorded: u32,
        unknown: Vec<WireMemoryId>,
        wrong_claims: Vec<WireUuid>,
        recorded_at_unix_nanos: u64,
    ) -> Result<Self, MemoryFeedbackBoundError> {
        let count = (recorded as usize).saturating_add(unknown.len());
        if count > MEMORY_FEEDBACK_MAX_ITEMS {
            return Err(MemoryFeedbackBoundError::TooManyOutcomes { count });
        }
        if wrong_claims.len() > MEMORY_FEEDBACK_MAX_WRONG_CLAIMS {
            return Err(MemoryFeedbackBoundError::TooManyWrongClaims {
                count: wrong_claims.len(),
            });
        }
        Ok(Self {
            recorded,
            unknown,
            wrong_claims,
            recorded_at_unix_nanos,
        })
    }

    /// Items applied.
    #[must_use]
    pub fn recorded(&self) -> u32 {
        self.recorded
    }

    /// Memories absent from the caller's space; not recorded.
    #[must_use]
    pub fn unknown(&self) -> &[WireMemoryId] {
        &self.unknown
    }

    /// Current claims the `Wrong` memories evidence.
    #[must_use]
    pub fn wrong_claims(&self) -> &[WireUuid] {
        &self.wrong_claims
    }

    /// When the feedback was first applied; a repeat answers the same time.
    #[must_use]
    pub fn recorded_at_unix_nanos(&self) -> u64 {
        self.recorded_at_unix_nanos
    }
}

/// Wire mirror of [`MemoryFeedbackResponse`]; decoding goes through
/// [`MemoryFeedbackResponse::new`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct MemoryFeedbackResponseFields {
    recorded: u32,
    unknown: Vec<WireMemoryId>,
    #[serde(with = "crate::cbor::vec_byte_array16")]
    wrong_claims: Vec<WireUuid>,
    recorded_at_unix_nanos: u64,
}

impl TryFrom<MemoryFeedbackResponseFields> for MemoryFeedbackResponse {
    type Error = MemoryFeedbackBoundError;

    fn try_from(fields: MemoryFeedbackResponseFields) -> Result<Self, Self::Error> {
        Self::new(
            fields.recorded,
            fields.unknown,
            fields.wrong_claims,
            fields.recorded_at_unix_nanos,
        )
    }
}

impl From<MemoryFeedbackResponse> for MemoryFeedbackResponseFields {
    fn from(response: MemoryFeedbackResponse) -> Self {
        Self {
            recorded: response.recorded,
            unknown: response.unknown,
            wrong_claims: response.wrong_claims,
            recorded_at_unix_nanos: response.recorded_at_unix_nanos,
        }
    }
}

// ============================================================
// Response payloads (cognitive)
// ============================================================

use crate::shared::enums::{
    InferenceKind, PlanStatus, ReasonStatus, RetrieverNameWire, StageKind, TransitionKind,
};

/// `ENCODE_RESP`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncodeResponse {
    pub memory_id: WireMemoryId,
    pub was_deduplicated: bool,
    pub salience: f32,
    pub auto_edges_added: u32,
    // ── Provenance + chaining ──
    /// WAL LSN the encode was recorded at. `0` for the in-memory
    /// test path / no-schema deployments without a WAL sink.
    /// Production clients chain `encode → subscribe --start-lsn lsn+1`
    /// to follow downstream events from this point.
    pub lsn: u64,
    /// Space the row was attributed to. Echoes the connection's
    /// AUTH-time space so the client can verify routing.
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: WireUuid,
    /// Context the row was filed under. Echoes the request's
    /// `session_id`.
    pub session_id: WireSessionId,
    /// Memory kind that was stored.
    pub kind: MemoryKindWire,
    /// The accepted memory's recorded Brain ingestion time in Unix nanoseconds.
    pub ingested_at: u64,
    /// Outgoing edges that actually landed (the request may carry
    /// edges whose targets are missing — those are dropped silently;
    /// this count reflects the survivors).
    pub edges_out_count: u32,
    /// Embedding-model fingerprint stamped on the row. Lets the
    /// client detect which model produced the vector.
    #[serde(with = "crate::cbor::byte_array16")]
    pub embedding_model_fp: [u8; 16],
    /// Background stages of the acknowledged memory still outstanding when
    /// the request was answered. A new write lists every stage it queued. A
    /// repeated request, or a dedup hit (`was_deduplicated`) bound to an
    /// existing memory, lists only that memory's stages not yet settled,
    /// and none once the memory has settled. A stage ended by a terminal
    /// failure is not listed: the failure is reported on the memory's
    /// pipeline. Each entry's progress reaches a subscriber as the write's
    /// settlement lifecycle events, ending in `Settled` or `Halted`. Empty
    /// when the memory has no background work outstanding.
    pub pending_stages: Vec<StageKind>,
    /// Whether a user schema is currently declared for the scope the write
    /// landed in — the caller's own space when that space declares a
    /// document, otherwise its tenant namespace. Lets the client
    /// distinguish two structurally identical "0 statements, 0 relations"
    /// extractor outcomes: (a) no schema declares matching predicates — the
    /// renderer can say so up front, and (b) schema IS declared but the
    /// extractor couldn't find a sentence with a matching predicate. The
    /// distinction matters because (a) is a deployment-time configuration
    /// story and (b) is a per-memory content story.
    ///
    /// `true` is the positive claim: a vocabulary is declared, and this
    /// write is extracted against it. A deployment that declared nothing
    /// reports `false`, as does one whose declarations the engine could not
    /// read — neither establishes a vocabulary. The reserved `brain`
    /// namespace declares built-ins rather than a user schema and reports
    /// `false`.
    pub has_active_schema: bool,
    /// Full synchronous write-analysis trace. Populated only when the
    /// request set `trace = true`; `None` otherwise (and omitted from the
    /// wire map so `trace = false` encodes pay nothing). The async
    /// derivation stages are ALSO available on SUBSCRIBE keyed by `lsn` +
    /// `pending_stages` — this field is the synchronous alternative for a
    /// caller (e.g. a playground) that wants the whole timeline back in
    /// one response without opening a subscribe stream.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub trace: Option<EncodeTrace>,
    /// Memories of the space still queued for processing (embedding and
    /// extraction) when this write was acknowledged. Lag is not an error: a
    /// write is refused for lag only once the space stays above its budget
    /// past the write's deadline.
    #[serde(default)]
    pub processing_lag: u64,
}

/// Full synchronous write-analysis trace for one ENCODE, surfaced on the
/// response when the request opted in with `trace = true`. Two halves:
/// `stages` is the per-phase timeline (the synchronous validate / embed /
/// reserve / persist phases plus the async auto-edge / succession /
/// extractor phases the handler synchronously waited to drain), and
/// `artifacts` is what the write actually produced (entities, statements,
/// relations, the indexes it landed in, and the dedup verdict). This is
/// the ENCODE analog of `RecallTrace`: it lets a caller render "here is
/// exactly what your write produced" without a second round-trip.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTrace {
    /// The write timeline, in execution order: the synchronous phases
    /// first, then each async derivation stage as it completed (or a
    /// `Timeout` entry for a stage that didn't finish within the wait
    /// window).
    pub stages: Vec<EncodeTraceStage>,
    /// What the write produced — resolved from the typed-graph rows and
    /// index state after the async stages drained.
    pub artifacts: EncodeTraceArtifacts,
    /// End-to-end wall-time of the whole synchronous path (validation
    /// through the async-stage drain), in microseconds.
    pub total_latency_us: u64,
}

/// One phase in an `EncodeTrace` timeline.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTraceStage {
    /// Phase name — one of the synchronous phases (`validate`, `embed`,
    /// `reserve`, `persist`) or an async stage (`auto_edge`,
    /// `temporal_edge` for succession, `extractor`).
    pub name: String,
    /// Terminal status of the phase.
    pub status: EncodeTraceStageStatus,
    /// Phase wall-time in microseconds. For an async stage this is the
    /// time from write-durable to the stage's completion; `0` for a stage
    /// that timed out.
    pub latency_us: u64,
    /// Human-readable detail: for the sync phases a short summary (e.g.
    /// the embedding dimension), for an async stage the produced counts /
    /// audit status, and for a `Timeout`/`Failed` stage the reason.
    pub detail: String,
    /// The concrete data this stage produced — the embedding vector (`embed`),
    /// the redb metadata row (`persist`), the
    /// analyzed keyword terms (text-index stages), or the extracted knowledge
    /// graph (`extractor`). Present only when the caller set `wait = Derived`
    /// and the stage produced inspectable output; `None` otherwise (and absent
    /// from the wire map). Lets a caller show *what was built* at each step, not
    /// just its latency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<EncodeStageArtifact>,
}

/// The concrete output one ENCODE stage produced behind the scenes, for
/// `wait = Derived` callers that want to inspect *what each step built* — not
/// just its latency. This is a per-stage output bag: every field is optional and
/// each stage populates only the subset it generated (`embed` → `vector`,
/// `persist` → `record`, a text-index stage →
/// `keyword_fields`, the extractor → `graph`, an edge stage → `graph.edges`).
/// Empty/absent fields are omitted from the wire map. Reused by
/// [`MemoryInspectResponse`] so the live ENCODE trace and the stored inspection
/// view are one type.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeStageArtifact {
    /// The embedding vector the `embed` stage produced (full width, e.g. `VECTOR_DIM`
    /// `f32`s).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vector: Vec<f32>,
    /// The metadata row the `persist` stage committed to redb.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<EncodeStageRecord>,
    /// The analyzed keyword terms a text-index stage derived, per index field —
    /// the actual tokens tantivy will match on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyword_fields: Vec<EncodeStageKeywordField>,
    /// The knowledge-graph fragment this stage produced — the extractor stage
    /// carries the full entity/statement/relation nodes + edges it derived;
    /// the `auto_edge` stage carries the linked memory endpoints as
    /// `"memory"`-kind nodes plus the `"similar_to"` edges between them, with
    /// the real similarity in `confidence`. All producers share this one field — merged
    /// additively so no producer's contribution clobbers another's (see
    /// `brain_ops::memory_artifact::merge_edge_links` and
    /// `merge_graph_from_committed`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<EncodeStageGraph>,
    /// Extraction attempt and candidate outcomes for an opted-in projection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<DerivationReceiptView>,
}

/// The redb metadata row a `persist` stage wrote — the durable record fields.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncodeStageRecord {
    pub memory_id: WireMemoryId,
    /// Memory kind discriminant (as stored).
    pub kind: u8,
    /// Salience the write assigned.
    pub salience: f32,
    /// Brain acceptance time in Unix nanoseconds.
    pub ingested_at: u64,
    /// Source creation time at its stated precision.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::envelope::convert::deserialize_created_at"
    )]
    pub created_at: Option<CreatedAtView>,
    /// Stored embedding dimension.
    pub vector_dim: u32,
    /// Byte length of the stored memory text.
    pub text_len: u32,
    /// WAL log-sequence number the write landed at.
    pub lsn: u64,
}

/// One text-index field and the analyzed terms the write produced for it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeStageKeywordField {
    /// Index field name — e.g. `memory_text`, `statement_text`.
    pub field: String,
    /// The analyzed tokens (post-tokenizer) the field will match on.
    pub terms: Vec<String>,
}

/// A node in the knowledge graph an ENCODE produced — an entity, the memory
/// itself, or a literal object value.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeGraphNode {
    /// Stable node id: the entity id, the memory id, or a synthetic id for a
    /// literal value node.
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: [u8; 16],
    /// Display name / value. `None` for an entity node that is unnamed: a
    /// renderer chooses its own placeholder rather than reading one here.
    pub name: Option<String>,
    /// `"entity"`, `"memory"`, or `"literal"`.
    pub kind: String,
    /// For entity nodes, the `"namespace:typename"` (empty otherwise).
    pub type_qname: String,
}

/// A directed edge in the knowledge graph an ENCODE produced.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeGraphEdge {
    /// Source node id (subject, or the `SimilarTo`/`FollowedBy` edge's
    /// `from` memory).
    pub source: [u8; 16],
    /// Target node id (object / relation target, or the `SimilarTo`/
    /// `FollowedBy` edge's `to` memory).
    pub target: [u8; 16],
    /// Predicate qname for `"statement"`/`"relation"` edges. For the
    /// `"similar_to"`/`"followed_by"` edge kinds (no schema predicate
    /// applies) this mirrors `kind` as a human-readable label.
    pub predicate: String,
    /// `"statement"` / `"relation"` (extractor-derived), or
    /// `"similar_to"` (auto_edge derived).
    pub kind: String,
    /// Extraction confidence for `"statement"`/`"relation"` edges, or the
    /// real cosine similarity (`"similar_to"`) / decay weight
    /// (`"followed_by"`) for the derived-edge kinds — same `[0, 1]`
    /// strength semantics, so a renderer can treat this field uniformly
    /// regardless of edge kind.
    pub confidence: f32,
    /// When the EVENT this edge records happened, in unix nanos —
    /// denormalised from the backing statement's `event_at_unix_nanos` so
    /// a graph renderer can date an edge without re-joining against the
    /// `artifacts.statements` list. `None` for an undated statement and
    /// for every non-statement edge kind, and then omitted from the wire
    /// map.
    pub event_at_unix_nanos: Option<u64>,
    /// Relation edges carry both qualifiers. Other edge kinds omit them.
    pub polarity: Option<Polarity>,
    pub modality: Option<Modality>,
}

/// The knowledge graph an ENCODE produced — nodes (entities, the memory,
/// literal values) and the directed edges (statements, relations) between them.
/// A renderable view of what the write added to the typed graph.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeStageGraph {
    pub nodes: Vec<EncodeGraphNode>,
    pub edges: Vec<EncodeGraphEdge>,
}

/// Terminal status of an `EncodeTrace` phase.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum EncodeTraceStageStatus {
    /// The phase ran and completed (produced output or ran cleanly).
    Ok = 0,
    /// The phase was not applicable / not provisioned (e.g. an index the
    /// write didn't touch, or a stage that was never queued).
    Skipped = 1,
    /// The phase errored. `detail` carries the reason.
    Failed = 2,
    /// An async stage that was queued but did not complete within the
    /// handler's bounded wait window. Its lifecycle events still arrive on
    /// SUBSCRIBE later.
    Timeout = 3,
}

/// What an ENCODE produced, resolved after the async stages drained. Empty
/// vectors are valid (the write went through extraction but produced no
/// typed-graph rows).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTraceArtifacts {
    /// Entities the extraction pipeline identified / resolved for this
    /// memory.
    pub entities: Vec<EncodeTraceEntity>,
    /// Statements the write generated.
    pub statements: Vec<EncodeTraceStatement>,
    /// Typed relations incident to the entities this memory mentions.
    pub relations: Vec<EncodeTraceRelation>,
    /// Which indexes the memory (and its derived rows) landed in.
    pub indexes: Vec<EncodeTraceIndex>,
    /// The dedup verdict for this write.
    pub dedup: EncodeTraceDedup,
}

/// One entity artifact in an `EncodeTrace`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTraceEntity {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: [u8; 16],
    /// The entity's rendered name; `None` when it is unnamed (no readable
    /// mention). A renderer that must print something chooses its own
    /// placeholder.
    pub name: Option<String>,
    /// Human-readable `"namespace:typename"` — `"acme:Person"` for a
    /// built-in, `"acme:Cart"` for a type the tenant declared.
    ///
    /// Always qualified. The registry lets a tenant declare a name the system
    /// schema owns, so the prefix is the only thing separating the two and a
    /// bare name here would be unattributable. Produced via
    /// `brain_metadata::EntityTypeQnames`.
    ///
    /// Empty only when no type is known (a literal or minted node).
    pub type_qname: String,
}

/// One statement artifact in an `EncodeTrace`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTraceStatement {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: [u8; 16],
    /// As [`EnrichedStatement::subject_name`]: `None` when the subject is not
    /// an entity, or is one that is unnamed or gone.
    pub subject_name: Option<String>,
    pub predicate: String,
    /// Stringified object — entity canonical name for entity objects,
    /// formatted scalar for literal objects. `None` only for an entity object
    /// that is unnamed or gone.
    pub object_name: Option<String>,
    pub confidence: f32,
    /// When the statement's EVENT happened, in unix nanos — the reified
    /// Time slot of an Event-kind statement. `None` for a statement with
    /// no event time (any non-Event kind, or an Event whose date the
    /// write couldn't resolve), and then omitted from the wire map so a
    /// dateless statement costs nothing.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub event_at_unix_nanos: Option<u64>,
}

/// One relation artifact in an `EncodeTrace`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTraceRelation {
    /// Each endpoint's rendered name; `None` when that entity is unnamed or
    /// gone.
    pub source_name: Option<String>,
    pub predicate: String,
    pub target_name: Option<String>,
    pub polarity: Polarity,
    pub modality: Modality,
}

/// One index the write landed in.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTraceIndex {
    /// Index name — e.g. `memory_hnsw`, `memory_text`, `statement_text`.
    pub name: String,
    /// Whether the memory was inserted (`Ok`) or the index was not
    /// applicable to this write (`Skipped`).
    pub status: EncodeTraceStageStatus,
}

/// The dedup verdict carried on an `EncodeTrace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EncodeTraceDedup {
    /// `true` when the write collapsed onto an existing memory instead of
    /// creating a new row.
    pub was_deduplicated: bool,
    /// The memory the write deduplicated against, when
    /// `was_deduplicated`; `None` for a fresh write.
    pub matched_memory_id: Option<WireMemoryId>,
}

/// The shape of a RECALL answer (§5b).
///
/// An answer's shape comes from the caller's declaration plus the engine's
/// truth state, and from nothing else: `K` bounds candidate generation and
/// never appears in a response, and the engine does not infer which cell a
/// cue is about. Rank decides which candidates are *considered*; the
/// resolution ladder decides which value is *returned*, read from the cell
/// index by lookup rather than from the candidate set. A thinned candidate
/// set therefore changes an answer's evidence, never its shape.
#[derive(
    Clone,
    Copy,
    Debug,
    Eq,
    PartialEq,
    Hash,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum AnswerShapeWire {
    /// One claim with its evidence: the cell holds exactly one claim that is
    /// current and in force. `claims` carries that one claim.
    Singular = 0,
    /// Every current claim in the cell — complete, not sampled, and paged by
    /// `claims_next_cursor` rather than cut by a candidate bound.
    Set = 1,
    /// The cell's value is disputed and no claim in it is current. Every
    /// contesting claim is in `claims`, each carrying `Contested`, and a
    /// caller resolves the contest by naming one of them as the survivor.
    /// Never a choice the engine makes: picking one would be rank deciding
    /// truth.
    Contested = 2,
    /// A number over the filter set, with its filter stated. Resolves over
    /// the filter set rather than over a declared cell.
    Scalar = 3,
    /// Nothing, explicitly: read from the cell index, so it is never a
    /// retrieval shortfall. `empty_reason` says which of the three reasons
    /// applies, and a retrieval shortfall cannot produce this shape — a
    /// declared cell with no candidates answers whatever the index says with
    /// `evidence_complete` false, and never "there is no such fact".
    Empty = 4,
    /// Bounded memories: the cue is not claim-shaped, or the caller asked
    /// for the corpus. The engine first decides whether one memory group,
    /// several or none answer the cue and holds only those; `top_k` then
    /// caps the page and never adds a memory. What an omitted `want`
    /// resolves to. An empty `PASSAGES` is a question the engine could not
    /// locate, which is a different answer from `EMPTY`.
    Passages = 5,
}

impl Default for AnswerShapeWire {
    /// `PASSAGES`, which is what an omitted `want` resolves to and what a
    /// frame carrying no shape at all can only have been.
    fn default() -> Self {
        Self::Passages
    }
}

/// Why an `EMPTY` answer is empty. Three reasons, because the engine knows
/// three different things and a caller branches differently on each.
#[derive(
    Clone,
    Copy,
    Debug,
    Eq,
    PartialEq,
    Hash,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum EmptyReasonWire {
    /// No such cell: the index holds nothing at this `(subject, predicate)`.
    /// Names no state, because no claim was ever there to have one.
    NoCell = 0,
    /// The cell exists and no claim in it is current. `emptied_by_state`
    /// names the state that emptied it.
    NoCurrentClaim = 1,
    /// The cell holds a current claim that is not in force at the read's
    /// world time — a lapsed lease or a future plan. Time eligibility is
    /// never a stored state, so this reason names time rather than a state
    /// and `emptied_by_state` is absent.
    NotInForce = 2,
}

/// How the answer's shape came to be the shape it is (§5b, I10).
///
/// A requested shape is honoured, refused, or displaced by the truth state
/// with the state named — never approximated, and never silently. A refusal
/// is an error response and so never appears here; the two outcomes a frame
/// can carry are the two below, plus the case where the caller asked for
/// nothing.
#[derive(
    Clone,
    Copy,
    Debug,
    Eq,
    PartialEq,
    Hash,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum ShapeDispositionWire {
    /// The caller declared no `want`, so the shape is `PASSAGES` by the
    /// omission rule and not by anything the engine worked out about the
    /// cue. A declared cell does not change this: choosing a shape from the
    /// cell when the caller declared none would be the engine deriving a
    /// shape.
    NotDeclared = 0,
    /// The caller's `want` was delivered as asked.
    Honoured = 1,
    /// The caller's `want` was displaced by the truth state, and `shape`
    /// names the state that displaced it — asked `SINGULAR`, state
    /// `CONTESTED`, answered `CONTESTED`.
    Displaced = 2,
}

impl Default for ShapeDispositionWire {
    /// A frame that says nothing about how its shape was reached declared
    /// nothing, which is the only reading that does not credit the engine
    /// with an inference it is forbidden to make.
    fn default() -> Self {
        Self::NotDeclared
    }
}

/// Whether a passage recall found anything that answers its cue.
///
/// Rank fusion orders candidates but cannot say that none of them answers;
/// each hit's `confidence` is judged against the space's own statistics, and
/// this is the answer-level verdict over them.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    Eq,
    PartialEq,
    Hash,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallRelevanceWire {
    /// Relevance was not judged: a cell, event or scalar answer, or a space
    /// whose answered questions measured no cosine populations while no hit
    /// held term or structured evidence. The memories are returned as ranked.
    #[default]
    Unjudged = 0,
    /// At least one returned memory's `confidence` reaches one half.
    Matched = 1,
    /// No candidate's `confidence` reached one half against populations the
    /// space measured: nothing in the space answers the cue, and `memories`
    /// is empty.
    NoMatch = 2,
}

/// A part of the read pipeline a recall answered without. Absent when the
/// recall ran whole.
#[derive(
    Clone,
    Copy,
    Debug,
    Eq,
    PartialEq,
    Hash,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallDegradedWire {
    /// The cue has no eligible cached query vector. Recall uses local term,
    /// entity and structured matches without the semantic lane.
    SemanticUnavailable = 0,
    /// The graph walk of a chain of relations stopped at the deadline before
    /// its last relation: the frame's paths include partial ones marked
    /// `deadline`. A recall that also lost semantic information reports that
    /// marker instead.
    GraphWalk = 1,
    /// The semantic lane stopped at the end of its share of the deadline after
    /// scoring part of the space: a memory it did not reach can be missing from
    /// the answer. Every returned memory's rank and score are exact. Reported
    /// over `SemanticApproximate` and `GraphWalk`.
    SemanticPartial = 2,
    /// The semantic lane's candidates came from the space's approximate index:
    /// a memory the index did not offer can be missing from the answer. Every
    /// returned memory was re-read and re-scored exactly. Reported over
    /// `GraphWalk`.
    SemanticApproximate = 3,
    /// Binding the cue's subject slots against the space's inventory stopped at
    /// its share of the deadline or its work allowance before every slot was
    /// bound: a memory reached only through an unbound slot can be missing from
    /// the answer. Every returned memory's rank and score are exact. Reported
    /// over `SemanticApproximate` and `GraphWalk`.
    SlotsPartial = 4,
}

impl RecallDegradedWire {
    /// Orders markers by how much of the answer they leave unread: a frame
    /// reports the greatest one that applies (`SemanticUnavailable` >
    /// `SemanticPartial` > `SlotsPartial` > `SemanticApproximate` > `GraphWalk`).
    #[must_use]
    pub const fn severity(self) -> u8 {
        match self {
            Self::GraphWalk => 0,
            Self::SemanticApproximate => 1,
            Self::SlotsPartial => 2,
            Self::SemanticPartial => 3,
            Self::SemanticUnavailable => 4,
        }
    }
}

/// Whether a passage recall's evidence holds the cue's premise, judged by
/// entity ids: the entities the cue names against the subjects of the facts
/// that matched it, with the claims and memories the judgement rests on.
///
/// - "Did Bob adopt the dog?" over memories of Alice adopting it, none of
///   Bob's → `state=unknown, unknown=other_holder, found=[Alice]`, each of
///   Alice's claims with its subject basis.
/// - "Is Dr. Lee the primary physician of Bob?" over Dr. Kim's claim of a
///   relation the schema declares one-to-many (one physician per patient) →
///   `state=contradicted, contradiction=other_subject, found=[Dr. Kim]`.
/// - "Did Neria start metformin?" over "She started metformin", nothing
///   naming her → `state=unknown, unknown=unresolved`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PremiseWire {
    pub state: PremiseStateWire,
    /// The entities the cue names, as the recall resolved them.
    #[serde(with = "crate::cbor::vec_byte_array16")]
    pub asked: Vec<WireUuid>,
    /// For `Supported`, the named entities that hold a matching fact; for
    /// `Contradicted` by another subject, the other subjects whose claim
    /// excludes the named one; for `Contested`, the entities whose facts
    /// disagree; for `Unknown` with `other_holder`, the other subjects that
    /// hold the fact the cue asks about; empty otherwise.
    #[serde(with = "crate::cbor::vec_byte_array16")]
    pub found: Vec<WireUuid>,
    /// What contradicts the premise; present exactly when `state` is
    /// `Contradicted`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contradiction: Option<PremiseContradictionWire>,
    /// Why the premise could not be judged; present exactly when `state` is
    /// `Unknown`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown: Option<PremiseUnknownWire>,
    /// The claims the judgement rests on, each with how its subject was
    /// decided. Empty for `NoEvidence` and `Unknown`, except the other
    /// subjects' claims for `Unknown` with `other_holder`.
    pub claims: Vec<PremiseClaimWire>,
    /// Each memory the judgement read, strongest first.
    pub memories: Vec<PremiseMemoryWire>,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum PremiseStateWire {
    /// A matching fact has a named entity as its subject, bound by a declared
    /// or model-derived resolution.
    Supported = 1,
    /// A stored claim excludes the premise; `contradiction` says how. The
    /// absence of the named subject's claims never contradicts it.
    Contradicted = 2,
    /// The memories read are settled and no fact matched the cue. A
    /// commitment (an intent, an arrangement, a duty or a permission) never
    /// supports a premise: a cue's premise held only as an intent has no
    /// evidence.
    NoEvidence = 3,
    /// The answering memories hold facts that affirm the premise and facts
    /// that deny it, and nothing orders them in time: no later fact ends the
    /// other. Every hit holding one of them carries
    /// [`recall_hit_flags::CONTESTED`]. An intent and an actual fact never
    /// contest.
    Contested = 4,
    /// Nothing bound supports or contradicts the premise, and the memories
    /// read cannot show that nothing matches; `unknown` says why.
    Unknown = 5,
}

/// What contradicts a premise.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum PremiseContradictionWire {
    /// Another subject, and no named one, holds the thing the cue asks about
    /// under a relation the schema declares to hold for one subject per
    /// object, a relation type of cardinality one-to-one or one-to-many ("Is
    /// Dr. Lee Bob's primary physician?" when Dr. Kim is, one per patient);
    /// `found` names it.
    OtherSubject = 1,
    /// The named subject holds the asked relation with another value, and
    /// the relation holds one value at a time ("Is Neria's dose 20 mg?" when
    /// it is 10 mg).
    Value = 2,
    /// The named subjects' own claims deny the premise in more memories than
    /// affirm it.
    Denied = 3,
}

/// Why a premise could not be judged.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum PremiseUnknownWire {
    /// A memory read states a matching fact whose subject no reference
    /// resolved ("she adopted the dog", nothing naming her).
    Unresolved = 1,
    /// A memory read ranking above every settled one has not finished
    /// extraction.
    ExtractionPending = 2,
    /// A memory read ranking above every settled one failed extraction.
    ExtractionFailed = 3,
    /// A memory read ranking above every settled one could not be read.
    ReadFault = 4,
    /// No named subject holds a matching fact and other subjects do, under
    /// no relation that excludes the named one ("Did Bob adopt the dog?"
    /// when Alice did); `found` names them.
    OtherHolder = 5,
}

/// One claim a premise judgement rests on.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PremiseClaimWire {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement: WireUuid,
    /// The memory evidencing the claim.
    pub memory: WireMemoryId,
    /// The entity the claim binds as its subject.
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    pub basis: PremiseBasisWire,
}

/// How a claim's subject was decided, as the memory's assertion records it.
///
/// - Chat "I adopted a dog" by Alice → `{"basis":"declared","agent":"creator"}`.
/// - Code review "it leaks connections", it → payments-api →
///   `{"basis":"composer","label":"pro_form"}`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "basis", rename_all = "snake_case", deny_unknown_fields)]
pub enum PremiseBasisWire {
    /// The source context declares the agent the subject's words denote.
    Declared { agent: DeclaredAgentView },
    /// The composer named or resolved the referent: model-derived. `label`
    /// is null when the role carries no reference label.
    Composer { label: Option<ReferenceLabelView> },
    /// No assertion of the memory records how the subject was decided: the
    /// claim was written directly or projected from another memory.
    Unrecorded,
}

/// One memory a premise judgement read.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PremiseMemoryWire {
    pub memory: WireMemoryId,
    pub extraction: PremiseExtractionWire,
    /// The memory's facts bearing on the premise whose subject no reference
    /// resolved; never evidence.
    pub unresolved: u32,
}

/// Whether a memory's claims could be read as complete.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum PremiseExtractionWire {
    /// Extraction ended: every claim of the memory is stored.
    Settled = 1,
    /// Extraction has not ended, or no pipeline is recorded.
    Pending = 2,
    /// Extraction failed: claims may be missing.
    Failed = 3,
    /// The memory's claims or assertions could not be read.
    ReadFault = 4,
}

/// The read-time bits of [`MemoryResult::flags`] a recall decides; the
/// stored bits (`ACTIVE = 0x1`, `HARD_FORGOTTEN = 0x2`, `PINNED = 0x4`) come
/// from the memory row.
pub mod recall_hit_flags {
    /// Every claim the memory evidences was withdrawn by an operation.
    pub const STALE: u32 = 1 << 3;
    /// The memory evidences a claim in a contested state, or a fact in an
    /// unordered conflict over the cue's premise
    /// ([`super::PremiseStateWire::Contested`]).
    pub const CONTESTED: u32 = 1 << 4;
}

/// One claim in a shaped answer — the value the resolution ladder read out
/// of the cell, not a memory that mentions it.
///
/// The subject and predicate are not repeated here: every claim in one
/// answer comes from the one cell the frame echoes in `cell`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimView {
    /// The claim's statement id. This is the handle `STATEMENT_SUPERSEDE`,
    /// `STATEMENT_RETRACT`, `STATEMENT_VOID` and
    /// `STATEMENT_RESOLVE_CONFLICT` name, so a contested answer is
    /// addressable by the operation that closes it.
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    /// Rendered object — the entity's canonical name for an entity object,
    /// the formatted scalar for a literal.
    pub object_label: String,
    /// The object's entity id when the object IS an entity; `None` for a
    /// literal. `object_label` alone cannot answer "is this an entity?",
    /// and guessing from the label invents links for a literal whose text
    /// equals an entity's name.
    #[serde(default, with = "crate::cbor::opt_byte_array16")]
    pub object_entity_id: Option<WireUuid>,
    /// The typed literal the claim states — a `Time` (`"T09:30"`), text, an
    /// amount — so a caller compares values by type, never by the label;
    /// `None` for an entity object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_value: Option<crate::ops::statement::StatementValueWire>,
    /// The claim's stored state. `Contested` on every claim of a contested
    /// cell; `Current` on a `SINGULAR` or `SET` member.
    pub state: ClaimStateWire,
    /// Whether the source affirms the value or denies it. A denied claim
    /// says what the subject does not hold: it is never a value of its cell.
    #[serde(with = "crate::ops::assertion_read::PolarityCodec")]
    pub polarity: brain_core::nodes::Polarity,
    /// The claim's trust tier, as a `brain_core::TrustTier` discriminant.
    /// Every operation that moves a claim's currency requires the highest
    /// tier present in the cell, so a caller reads these to know whether it
    /// may close a contest at all.
    pub tier: u8,
    /// Reported, and it decides nothing. Confidence is not a rung of the
    /// resolution ladder: letting it arbitrate would mean the party that
    /// writes most often wins.
    pub confidence: f32,
    /// Start of the claim's world-time validity window. `0` when unbounded.
    pub valid_from_unix_nanos: u64,
    /// End of the claim's world-time validity window, exclusive. `0` when
    /// the claim has no end — a claim with an end in the past is `Current`
    /// and not in force, which is `EMPTY` with reason `NotInForce` rather
    /// than a state.
    pub valid_to_unix_nanos: u64,
    /// The memories this claim cites as evidence. A caller checks these
    /// against `memories` to see which of them the answer could not show;
    /// `evidence_complete` is the engine's own verdict on the same question.
    pub evidence: Vec<WireMemoryId>,
}

/// — one streaming RECALL frame.
///
/// The frame carries two channels, and the difference between them is the
/// whole of §5b: `claims` is the **answer** — the value the resolution
/// ladder read out of the cell — and `memories` is the **evidence** for it.
/// A `PASSAGES` answer has no claim and the memories are the answer; a
/// `SINGULAR` answer is one claim plus the memories that evidence it, which
/// may be several.
///
/// `shape`, `shape_disposition`, `empty_reason`, `emptied_by_state` and
/// `cell` are decided by a cell-index lookup before retrieval runs, so every
/// frame of one RECALL carries them identically. RECALL answers in one frame
/// today, so that is a statement about the future rather than a case a
/// caller meets.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallResponseFrame {
    /// Passage or cell answer shape. An explicit event answer uses
    /// `event_result` as its shape.
    pub shape: AnswerShapeWire,
    /// Whether the shape was asked for, and whether the truth state
    /// displaced what was asked for.
    pub shape_disposition: ShapeDispositionWire,
    /// Which of `EMPTY`'s three reasons applies. `Some` iff `shape` is
    /// `Empty`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub empty_reason: Option<EmptyReasonWire>,
    /// The state that emptied the cell. `Some` iff `empty_reason` is
    /// `NoCurrentClaim`: the other two reasons name no state, because no
    /// claim was ever there and because time eligibility is not a state.
    ///
    /// Never `Contested`. A contested cell presents to the cell index as
    /// exactly "the cell exists and nothing is current", which is `EMPTY`'s
    /// own condition, and the contest index is what separates them — when
    /// the two disagree the contest index wins, so a contested cell answers
    /// `CONTESTED` and never `EMPTY`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub emptied_by_state: Option<ClaimStateWire>,
    /// The cell this answer was resolved over, echoed as the engine
    /// resolved it. `None` when the caller declared no cell, which is
    /// also the only case in which no claim shape was reachable.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub cell: Option<ResolvedCell>,
    /// The claims the resolution ladder returned: exactly one for
    /// `SINGULAR`, one page of the complete current set for `SET`, every
    /// contesting claim for `CONTESTED`, and empty for every other shape.
    ///
    /// Read from the cell index, so this list is **not** subject to the
    /// per-memory graph-enrichment caps and **not** filtered to current
    /// rows: a `CONTESTED` cell has no current row and every claim in it
    /// must still be reported.
    pub claims: Vec<ClaimView>,
    /// Keyset cursor for the next page of a `SET`'s claims. Empty when the
    /// page is the last one — and `SET` is complete, so an empty cursor
    /// means the caller has the whole cell.
    pub claims_next_cursor: Vec<u8>,
    /// Whether the answer's evidence is complete: true exactly when all
    /// three hold.
    ///
    /// - The read an answer requirement needs ran to its end. This part has
    ///   no field of its own.
    /// - The checked answer was not stopped: `checked_answer` is not
    ///   `Incomplete` with `SourceUnavailable` or `PageBudget`, the frame
    ///   could not carry it with its proof sources.
    /// - No gap names missing evidence: every memory the answer cites is in
    ///   `memories` (a filter, `exclude`, the token budget, the diversity
    ///   penalty or a declining lane removed none), and every set in `sets`
    ///   is whole — not listed short of the members and occurrences it
    ///   counts, and holding no member whose identity is not yet known. A
    ///   traced recall lists each gap in `trace.resolution.gaps`, so a gap
    ///   there always means false.
    ///
    /// *"This is true and I could not show you why"*: the shape never moves
    /// because of it. For `PASSAGES` the candidate set is itself the
    /// evidence, so any drop is a gap; for `SCALAR` the count runs over the
    /// complete filter set and for `EMPTY` there is no claim, so neither has
    /// a row gap. An event query frame's answer is `event_result`: its
    /// evidence is complete exactly when that is a complete page or a count
    /// with no more witnesses.
    pub evidence_complete: bool,
    /// Whether a `PASSAGES` answer found anything that answers the cue.
    /// `Unjudged` for every other shape.
    #[serde(default)]
    pub relevance: RecallRelevanceWire,
    /// Whether the entities the cue names hold the facts that answer it.
    /// Absent when the recall did not check: a cell, event or scalar answer,
    /// or a cue that names no known entity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub premise: Option<PremiseWire>,
    /// The memories that evidence the answer. For `PASSAGES` these are the
    /// answer; for every claim shape they are its provenance.
    pub memories: Vec<MemoryResult>,
    /// What each holder the cue binds has under the spans the cue binds,
    /// past the hit limit. Omitted from the wire when empty.
    #[serde(default, skip_serializing_if = "Sets::is_empty")]
    pub sets: Sets,
    /// Discovery paths in complete-first order, or one complete checked path.
    /// Omitted from the wire when empty.
    #[serde(default, skip_serializing_if = "Paths::is_empty")]
    pub paths: Paths,
    pub is_final: bool,
    pub cumulative_count: u32,
    pub estimated_remaining: Option<u32>,
    /// Per-stage read-pipeline trace. Populated only on the FINAL frame and
    /// only when the request set `trace = true`; `None` otherwise (and
    /// omitted from the wire map so `trace = false` recalls pay nothing).
    ///
    /// Boxed: an untraced frame is the common frame and must not carry the
    /// footprint of a diagnostic it does not hold. The box is invisible on the
    /// wire — the encoding is the trace's own.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub trace: Option<Box<RecallTrace>>,
    /// The answer to an explicit event query. Present only on its sole final
    /// frame, with no passage memories, resolved cell or claims.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_result: Option<EventResultWire>,
    /// The result of an opt-in checked relationship query, carried on the
    /// final frame. Its sources are part of the frame's passage evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_answer: Option<Box<CheckedAnswerWire>>,
    /// The space's settled watermark when the read started: every write at
    /// or below this LSN was fully processed (meaning, facts, links) and is
    /// visible to this read. Text matches can come from newer writes.
    #[serde(default)]
    pub settled_through_lsn: u64,
    /// The space's newest accepted write when the read started.
    #[serde(default)]
    pub accepted_write_lsn: u64,
    /// The part of the read pipeline this answer was read without. Absent
    /// from the wire when the recall ran whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded: Option<RecallDegradedWire>,
}

impl RecallResponseFrame {
    /// Construct the sole final frame for an explicit event query.
    #[must_use]
    pub fn for_event(event_result: EventResultWire, trace: Option<Box<RecallTrace>>) -> Self {
        let evidence_complete = match &event_result {
            EventResultWire::CompletePage { .. } => true,
            EventResultWire::CompleteCount { more_witnesses, .. } => !*more_witnesses,
            EventResultWire::Incomplete { .. } => false,
        };
        Self {
            shape: AnswerShapeWire::default(),
            shape_disposition: ShapeDispositionWire::default(),
            empty_reason: None,
            emptied_by_state: None,
            cell: None,
            claims: Vec::new(),
            claims_next_cursor: Vec::new(),
            evidence_complete,
            relevance: RecallRelevanceWire::Unjudged,
            premise: None,
            memories: Vec::new(),
            sets: Sets::default(),
            paths: Paths::default(),
            is_final: true,
            cumulative_count: 0,
            estimated_remaining: None,
            trace,
            event_result: Some(event_result),
            checked_answer: None,
            settled_through_lsn: 0,
            accepted_write_lsn: 0,
            degraded: None,
        }
    }

    /// Whether this answer is the explicit "nothing" a cell-index read
    /// produces, as opposed to a `PASSAGES` answer that happens to carry no
    /// memories. The two are different answers: only the first says the
    /// engine looked at a cell and found no current claim, which is the
    /// distinction a top-K response structurally cannot carry.
    #[must_use]
    pub fn is_explicitly_empty(&self) -> bool {
        self.shape == AnswerShapeWire::Empty
    }

    /// The claims disputing a contested cell. Empty for every other shape,
    /// including a `SET` that happens to carry several claims.
    #[must_use]
    pub fn contesting_claims(&self) -> &[ClaimView] {
        if self.shape == AnswerShapeWire::Contested {
            &self.claims
        } else {
            &[]
        }
    }
}

/// Per-stage observability for one RECALL, surfaced on the final frame when
/// the request opted in with `trace = true`. Mirrors the read pipeline's
/// internal `QueryMetadata` as structured data: one entry per retriever lane,
/// the filter-chain survivor counts, the rerank outcome, and the total
/// wall-time. Callers use it to see which lane was slow, which filter step
/// narrowed the pool most, and whether the cross-encoder re-sorted the list.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTrace {
    pub occurrence: RecallTraceOccurrence,
    /// One entry per Semantic, Lexical, Statement, or Graph lane the plan invoked.
    /// Graph is omitted when `include_graph` is false.
    pub retrievers: Vec<RecallTraceRetriever>,
    /// Semantic read work, one entry per space in first-read order.
    pub space_reads: Vec<RecallTraceSpaceRead>,
    /// Survivor counts after each filter-chain step.
    pub filter_chain: RecallTraceFilterChain,
    /// The post-fusion reorder report. Always `Some` on a traced recall,
    /// including on a shard that loads no cross-encoder: that shard still
    /// reorders in this region, and this block is what accounts for it.
    pub rerank: Option<RecallTraceRerank>,
    /// End-to-end wall-time of the retrieval execution, in milliseconds.
    pub total_latency_ms: f64,
    /// Planning wall-time in microseconds, from reading the space's statistics to the
    /// finished plan (statistics, the recall read's admission and lowering), before any
    /// lane ran. Absent when the recall executed a plan made elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_micros: Option<u64>,
    /// The part of `plan_micros` spent reading the space's statistics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_stats_micros: Option<u64>,
    /// Wall-time in microseconds of the bind stage, the recall's first execution stage:
    /// binding the cue's subject slots against the space's inventory. Not part of
    /// `plan_micros`. Absent when the recall planned no binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bind_micros: Option<u64>,
    /// Full-detail mode only: per-fused-item score breakdown by
    /// contributing lane. `None` when trace detail wasn't requested or
    /// fusion produced nothing.
    pub fusion: Option<RecallTraceFusion>,
    /// What happened between the post-fusion order and the rows handed to
    /// resolution. Always present on a traced recall: every stage it reports
    /// runs on every recall, so an empty vector here means that stage removed
    /// or moved nothing — not that it was skipped.
    pub assembly: RecallTraceAssembly,
    /// What resolution did with the assembled rows: the shape outcome, and
    /// the per-stage ledger of what the answer cites and the caller did not
    /// receive. Always present on a traced recall; a gap always means the
    /// frame reports `evidence_complete = false`.
    pub resolution: RecallTraceResolution,
    /// What the cue cost to turn into vectors before any lane ran. Always
    /// present on a traced recall.
    pub embed: RecallTraceEmbed,
    pub diagnostics: RecallTraceDiagnostics,
    /// Trace of the discovery graph walk, present only when that walk ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub walk: Option<RecallTraceWalk>,
}

/// Work performed by the occurrence walk and the second hop.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceOccurrence {
    pub seeds: usize,
    /// Reached memories no direct lane found, admitted below every lane candidate.
    pub admissions: usize,
    /// Distinct memories the walk and the hop reached, lane-found ones included.
    pub reached: usize,
    pub visited: usize,
    pub cap: Option<RecallTraceOccurrenceCap>,
    pub hop: RecallTraceHop,
}

/// The second hop: seed memory, bridge entity, target memory.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceHop {
    /// Index reads spent; never more than the hop's fixed bound.
    pub reads: usize,
    /// Bridges skipped because more memories mention them than one bridge may reach.
    pub hubs_skipped: usize,
    /// Steps refused because the target's text does not witness a spelling
    /// consistent with the seed's.
    pub steps_rejected_by_witness: usize,
    /// One path per reached memory, strongest first.
    pub paths: Vec<RecallTraceHopPath>,
}

/// How one memory was reached: `seed -[r1]-> entity -[r2]-> target`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceHopPath {
    pub seed: WireMemoryId,
    /// The seed's statement binding the entity; absent when the seed binds it by mention only.
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub r1: Option<WireUuid>,
    #[serde(with = "crate::cbor::byte_array16")]
    pub entity: WireUuid,
    /// The target's statement binding the entity; absent when the target is
    /// reached through a mention or a witnessed spelling.
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub r2: Option<WireUuid>,
    pub target: WireMemoryId,
    /// The seed's fused score times the cue's similarity to the target's evidence.
    pub path_score: f64,
    /// Edges from the seed: always 2.
    pub depth: u8,
    /// Whether the target entered the ranking through this path; `false`
    /// when a direct lane had already found it.
    pub admitted: bool,
}

impl RecallTraceOccurrence {
    pub fn admissions(&self) -> usize {
        self.admissions
    }

    pub fn reached(&self) -> usize {
        self.reached
    }

    pub fn hop(&self) -> &RecallTraceHop {
        &self.hop
    }

    pub fn visited(&self) -> usize {
        self.visited
    }

    pub fn cap(&self) -> Option<RecallTraceOccurrenceCap> {
        self.cap
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceOccurrenceCap {
    RecordSeeds,
    Peers,
    Visited,
    Candidates,
    Hydration,
    Deadline,
}

/// Bounded diagnostics from resident recall.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceDiagnostics {
    pub lexical_terms: Vec<String>,
    pub scorer_promotions: Vec<RecallTraceScorerPromotion>,
    pub scores: Vec<RecallTraceScore>,
    pub graph_seed_ids: Vec<WireMemoryId>,
    pub graph_peer_ids: Vec<WireMemoryId>,
    /// Seed walks with unread entries plus peers excluded by the fusion ceiling.
    pub graph_truncations: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multihop: Option<MultihopRecallTrace>,
    /// How a passage recall judged whether it found anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevance: Option<RecallTraceRelevance>,
    /// Parts of the frame's evidence a read fault left out; empty when the
    /// frame carries every claim and set the recall read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_evidence: Vec<RecallTraceEvidencePart>,
}

/// A part of a recall frame's evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceEvidencePart {
    /// The structured claims on the hits.
    Claims,
    /// The frame's sets.
    Sets,
}

/// The populations a passage recall measured from the space's answered
/// questions, and the evidence each judged hit held. Cosines are at the
/// statement-vector width. A population pair is absent when the space did
/// not measure both of its sides.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceRelevance {
    pub verdict: RecallRelevanceWire,
    /// Question-to-memory cosines: to the memory the question was generated
    /// from, and to other memories.
    pub memory_scale: Option<RecallTraceCosineScale>,
    /// Question-to-question cosines: two questions of one memory, and
    /// questions of different memories or a question and its memory's
    /// contrast questions.
    pub question_scale: Option<RecallTraceCosineScale>,
    /// Question-to-statement cosines: a question to the statements of the
    /// memory it was generated from, and a question to other memories'
    /// statements or a memory's contrast question to its statements.
    pub statement_scale: Option<RecallTraceCosineScale>,
    /// Every judged candidate, in rank order, including those a `NoMatch`
    /// answer did not return.
    pub hits: Vec<RecallTraceHitEvidence>,
}

/// Two measured cosine populations and the least cosine whose confidence
/// reaches one half.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceCosineScale {
    pub answering: u32,
    pub other: u32,
    pub floor: Option<f32>,
}

/// The evidence one judged hit held; each confidence is in `[0, 1]` with
/// one half its decision point.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceHitEvidence {
    pub memory_id: WireMemoryId,
    /// The cue's cosine to the memory.
    pub cosine: Option<f32>,
    pub memory: Option<f32>,
    /// The cue's cosine to the memory's closest matched answered question.
    pub question_cosine: Option<f32>,
    pub question: Option<f32>,
    /// The cue's cosine to the memory's closest stored statement.
    pub statement_cosine: Option<f32>,
    pub statement: Option<f32>,
    /// Share of the cue's relevance weight the memory's text and matched
    /// question hold.
    pub terms: Option<f32>,
    /// The reverse index admitted the memory on the cue's resolved subject
    /// and relation.
    pub structured: bool,
    pub confidence: f32,
}

/// Memory candidates emitted by one scorer before fusion.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceScorerPromotion {
    pub scorer: String,
    pub memory_ids: Vec<WireMemoryId>,
}

/// Diversity changes position without changing the weighted score.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceScore {
    pub memory_id: WireMemoryId,
    pub before_weight: f64,
    /// Absent when the weighting pass did not score the candidate.
    pub after_weight: Option<f64>,
    pub rank_before_diversity: Option<u32>,
    pub rank_after_diversity: Option<u32>,
}

fn recall_graph_default() -> bool {
    true
}

/// What one space's semantic read did during RECALL.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceSpaceRead {
    #[serde(with = "crate::cbor::byte_array16")]
    pub space: [u8; 16],
    /// Published frame counts when the space read began; absent if unavailable.
    pub tip: Option<RecallTraceSpaceTip>,
    pub coverage: RecallTraceCoverage,
    pub strategy: RecallTraceReadStrategy,
    /// Frame-scan counters are absent for graph walks without a scan report.
    pub frames_opened: Option<u64>,
    /// Rows the read took from the space: every row an exact scan visited, or
    /// every candidate an index probe re-read. Absent without a scan report.
    pub rows_visited: Option<u64>,
    pub rows_scored: Option<u64>,
    pub rows_dropped_dead: Option<u64>,
    /// Hits across this space's reads, including repeated retrieval passes.
    pub hits: u64,
    /// Shared graph walks charge their elapsed time to every participating
    /// space; these latencies must not be summed across those spaces.
    pub latency_micros: u64,
    /// The access path the plan chose for this read before it ran, beside what
    /// `strategy`, `coverage` and the counters report it carried out. Absent
    /// when the read was not planned from the space's statistics.
    pub planned: Option<RecallTraceVectorPlan>,
    /// Measured probe work, present for a disk IVF read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_ivf: Option<RecallTraceDiskIvf>,
}

/// Work performed by the disk IVF probe before returning its candidates.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceDiskIvf {
    pub planned_lists: u64,
    /// Lists processed by the probe, including lists served from the cache.
    pub lists_read: u64,
    /// Sealed chunks opened successfully during this probe.
    pub chunks_opened: u64,
    /// Chunks skipped because their key domain was erased, including cached chunks.
    pub chunks_erased: u64,
    /// Codes scored from the published chunks and resident tails.
    pub codes_scored: u64,
    /// Full vector rows opened and scored exactly by the probe.
    pub rows_opened: u64,
    /// Full vector rows read for reranking, before admission and pruning.
    pub rows_reranked: u64,
    /// Requested chunk and vector extents returned by the two I/O rounds.
    pub bytes_read: u64,
    /// Decoded chunk cache hits at probe preparation.
    pub cache_hits: u64,
    pub cache_temperature: RecallTraceIvfCacheTemperature,
    pub io_wait_us: u64,
    /// Worker handoff and wake time for the probe's list and rerank steps.
    pub hop_us: u64,
    /// The probe finished its planned rounds and covered the pending backlog.
    pub complete: bool,
}

/// The mix of decoded chunk cache lookups for one IVF probe.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceIvfCacheTemperature {
    Unobserved = 0,
    Cold = 1,
    Mixed = 2,
    Warm = 3,
}

/// The memory-vector access path a recall planned for one space.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceVectorPlan {
    pub path: RecallTraceVectorPath,
    /// Which rows feed the path and how the read's filter is applied.
    pub regime: RecallTraceVectorRegime,
    /// The probe beam of an `Ann` path; absent on an exact or `Ivf` path.
    pub ef: Option<u32>,
    /// Committed memory rows the plan counted: the counted matches for an
    /// `OverMatches` or `MatchAware` regime, else the space's rows. A
    /// transaction's own pending writes are scored beside them and not counted.
    /// Absent when the plan had no row count.
    pub rows: Option<u64>,
    /// The planned cost of the path in microseconds: the whole exact scan for
    /// `Exact` and `ExactBounded`, one probe with its re-scores for `Ann`.
    /// Absent while the shard has not measured that cost.
    pub estimate_micros: Option<u64>,
    /// The part of the request's remaining time the read may spend, in
    /// microseconds; absent when the read runs to the request deadline.
    pub share_micros: Option<u64>,
    /// The plan asked for the space's approximate index to be built for later
    /// reads.
    pub index_wanted: bool,
}

/// Which rows feed a planned memory-vector read and how its filter is applied.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceVectorRegime {
    /// The read admits every row of the path.
    Unfiltered = 0,
    /// An exact scan whose filter drops excluded rows.
    ScanFiltered = 1,
    /// Only the counted matches are read and scored exactly.
    OverMatches = 2,
    /// The index probes only lists holding admitted rows and scores admitted keys.
    MatchAware = 3,
    /// The index probe is deepened by the filter's inverse selectivity and its
    /// re-read is post-filtered.
    Deepened = 4,
}

/// How a planned memory-vector read takes rows from the space.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceVectorPath {
    /// Every row scored exactly; the estimate fits the share, or no cost is
    /// measured yet.
    Exact = 0,
    /// The approximate index probed, every candidate re-scored exactly.
    Ann = 1,
    /// The estimate does not fit its share and no index is ready: rows are
    /// scored exactly until the share ends.
    ExactBounded = 2,
    /// The disk index probed at its calibrated depth, its reranked rows
    /// scored exactly.
    Ivf = 3,
}

/// Published counts in the space's active vector segment.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceSpaceTip {
    pub frames: u64,
    pub rows: u64,
}

/// Resident coverage proved for a space read.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceCoverage {
    Empty = 0,
    Covered = 1,
    Behind = 2,
    Diverged = 3,
    /// No resident coverage measurement was available for this read.
    Unavailable = 255,
}

/// The search used to read a space.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceReadStrategy {
    Rescore = 0,
    CodesThenRescore = 1,
    ResidentHnsw = 2,
    SharedHnsw = 3,
    /// Repeated reads of this space used different strategies.
    Mixed = 4,
    DiskIvf = 5,
}

/// The cache-only query vector lookup in a traced RECALL.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceEmbed {
    /// Zero for RECALL.
    pub cue_latency_ms: f64,
    /// Wall-time of the local query vector cache lookup, in milliseconds.
    pub query_latency_ms: f64,
    /// False for RECALL.
    pub query_reused_cue: bool,
    /// False for RECALL and omitted from its trace.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub query_hedge_fired: bool,
    /// False for RECALL and omitted from its trace.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub query_hedge_won: bool,
    /// Whether no eligible cached query vector was available for a cue.
    /// Absent from the wire when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub semantic_unavailable: bool,
}

/// Candidate admissions, projections, and the order handed to resolution.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceAssembly {
    /// Graph-reached candidates absent from the direct lanes.
    pub graph_only: Vec<WireMemoryId>,
    /// One entry per returned row that was reached through a statement hit
    /// rather than through a memory lane. The memory inherits the STATEMENT's
    /// fused position, so such a row carries a rank no memory-lane score
    /// explains and is absent from the post-fusion order entirely.
    pub statement_sourced: Vec<RecallTraceStatementSource>,
    /// The candidates the projector removed, each with the cause.
    ///
    /// These are the removals the answer's gap ledger cannot carry: a
    /// candidate that is not a memory, or whose memory row is gone, duplicated
    /// or outside the caller's scope, is not the caller's missing evidence.
    /// A candidate a post-fusion FILTER removed is missing evidence and
    /// reaches the caller as a [`RecallTraceResolution::gaps`] entry instead.
    pub projector_dropped: Vec<RecallTraceProjectorDrop>,
    /// The order resolution was actually handed, which is the order the
    /// returned rows are drawn from.
    pub order_into_resolution: Vec<WireMemoryId>,
}

/// One returned memory that a statement hit, not a memory lane, surfaced.
///
/// RECALL is memory-centric: a statement is provenance and the memory it
/// evidences is the answer, so a statement hit is replaced by its first
/// evidence memory. The memory keeps the statement's fused position.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceStatementSource {
    /// The memory the statement hit was replaced by — the row the caller
    /// receives.
    pub memory_id: WireMemoryId,
    /// The statement that surfaced it. This is the handle `STATEMENT_GET`
    /// names, so a caller can read the provenance the row came through.
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    /// The statement's zero-based position in the fused order the projector
    /// walked. This is the position the memory inherited.
    pub fused_rank: u32,
    /// The statement's fused score, which the returned memory carries as its
    /// own.
    pub fused_score: f32,
}

/// Why the projector removed a candidate. Each variant is a removal the
/// answer's gap ledger does not report, because none of them is evidence the
/// caller is missing.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceProjectorDropCause {
    /// An entity or relation hit. RECALL answers with memories, and these
    /// carry none.
    NotMemoryBacked = 0,
    /// A statement hit whose statement is gone, tombstoned, or carries no
    /// inline evidence memory, so it names no memory to answer with.
    StatementHasNoEvidenceMemory = 1,
    /// The memory was already surfaced by an earlier-ranked hit. Only the
    /// first appearance is kept, so the answer set holds no duplicate.
    DuplicateMemory = 2,
    /// The memory row no longer exists.
    MemoryRowMissing = 3,
    /// The memory row is tombstoned. A deleted row is no longer evidence.
    MemoryTombstoned = 4,
    /// The row's own `(namespace, space)` owner is outside the caller's read
    /// scope. The lexical and graph lanes do not push the scope down, so this
    /// is where a foreign row is refused.
    OutOfCallerScope = 5,
}

/// One candidate the projector removed, with the cause.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceProjectorDrop {
    /// The removed candidate, kind-tagged: the projector drops `Statement`,
    /// `Entity` and `Relation` items as well as `Memory` ones.
    pub item: RecallTraceDroppedId,
    pub cause: RecallTraceProjectorDropCause,
}

/// How the requested shape fared against the truth state, mirroring the
/// pipeline-internal `ShapeOutcome` with the displacing state named.
///
/// Distinct from the frame's `shape_disposition`, which collapses every
/// displacement to one value: here the state that displaced the request is on
/// the wire.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceResolutionOutcome {
    /// No `want` was declared, so the shape is `PASSAGES` by the omission
    /// rule. Every RECALL reports this: the RECALL wire carries no predicate,
    /// so no RECALL can declare a cell.
    NotDeclared = 0,
    /// The requested shape is the delivered shape.
    Honoured = 1,
    /// The cell index says the value is contested, so no single value exists.
    DisplacedContested = 2,
    /// The cell holds no row. Nothing was ever claimed there.
    DisplacedEmptyNoCell = 3,
    /// The cell exists and holds no current claim.
    DisplacedEmptyNoCurrentClaim = 4,
    /// Every claim in the cell is stored current and none is in force at the
    /// read instant.
    DisplacedEmptyNotInForce = 5,
    /// The cell holds exactly one current claim, so there is nothing to
    /// enumerate or to dispute.
    DisplacedOneCurrentClaim = 6,
    /// The predicate holds several current claims, so one value cannot be
    /// returned without choosing.
    DisplacedMultiValued = 7,
}

/// Which stage removed a row the answer cites, mirroring the
/// pipeline-internal `DropReason`.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceDropReason {
    /// A post-fusion filter step — the kind, session, salience, age-bound or
    /// attribution gate.
    Filter = 0,
    /// The caller's `exclude` set subtraction.
    Exclude = 1,
    /// The token or cost ceiling.
    Budget = 2,
    /// The diversity penalty in assembly.
    Diversity = 3,
    /// A lane that declined, timed out or failed, so the row never entered
    /// the candidate set at all.
    LaneDeclined = 4,
    /// A set the answer lists is not whole: its listing is short of the
    /// members and occurrences it counts (the read's budget or deadline, or
    /// the response payload, stopped it), or a member's identity is not yet
    /// known. The gap's item is the set's holder entity.
    SetIncomplete = 5,
}

/// One row the answer cites that the caller did not receive, or one set it
/// lists that is not whole ([`RecallTraceDropReason::SetIncomplete`]).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceGap {
    /// The missing row, kind-tagged.
    pub item: RecallTraceDroppedId,
    /// Which stage took it. `None` means no stage recorded the removal: the
    /// lanes never surfaced the row at all, which the per-stage counts say and
    /// this ledger cannot attribute. An absent reason is therefore an answer,
    /// not a missing value.
    pub reason: Option<RecallTraceDropReason>,
}

/// What resolution did with the assembled rows: the shape outcome and the
/// per-stage ledger behind `evidence_complete`.
///
/// A gap makes `evidence_complete` on the frame false; `gaps` says which
/// rows or sets are missing and which stage took each one.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceResolution {
    /// How the requested shape fared against the truth state.
    pub outcome: RecallTraceResolutionOutcome,
    /// What the answer cites and the caller did not receive. Empty when the
    /// frame reports `evidence_complete = true`; the frame may report false
    /// with no gap when the required read did not finish or the checked
    /// answer was stopped.
    pub gaps: Vec<RecallTraceGap>,
}

/// What one retriever lane did during a traced RECALL.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceRetriever {
    /// Semantic, Lexical, Statement, or Graph.
    pub name: RetrieverNameWire,
    /// The lane this entry reports. Several statement lanes share the
    /// `Statement` name; the lane tells them apart (`hype` for answered
    /// questions).
    pub lane: RecallTraceLane,
    /// Terminal status of the lane.
    pub status: RecallTraceRetrieverStatus,
    /// Human-readable detail for the non-terminal statuses: the skip reason
    /// for `Skipped`, the error message for `Failure`. Empty for `Success`
    /// and `Timeout`.
    pub status_detail: String,
    /// Lane wall-time in milliseconds. `0.0` when the lane was skipped.
    pub latency_ms: f64,
    /// Raw candidate count this lane contributed before fusion.
    pub candidate_count: u32,
    /// Only populated in full-detail mode: the raw candidates this lane
    /// contributed before fusion, in the lane's own rank order.
    pub candidates: Vec<RecallTraceCandidate>,
}

/// The kind of typed-graph item a retriever lane surfaced. The graph lane
/// emits entities and relations (not memories), so a candidate is not always a
/// `Memory` — `kind` tells the client how to interpret `item_id` and render it.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallCandidateKind {
    Memory = 0,
    Statement = 1,
    Entity = 2,
    Relation = 3,
}

/// One retriever-lane candidate surfaced in full-detail trace mode. The
/// semantic and lexical lanes surface memories; the graph lane surfaces typed
/// items (entities / relations), so `item_id` is interpreted against `kind`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceCandidate {
    /// Raw id of the surfaced item — a `MemoryId`, `StatementId`, `EntityId`,
    /// or `RelationId` depending on `kind`. All are `u128` on the wire.
    pub item_id: WireMemoryId,
    /// How to interpret `item_id`.
    pub kind: RecallCandidateKind,
    /// A memory's text, cut to at most 256 bytes on a character boundary.
    /// Empty when the memory is no longer active, and for any other kind.
    pub text: String,
    /// This lane's raw score for this item.
    pub score: f32,
}

/// Terminal status of a retriever lane in a RECALL trace.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RecallTraceRetrieverStatus {
    /// The lane ran and contributed its candidates.
    Success = 0,
    /// The lane was skipped because the request lacked its required signal
    /// (e.g. graph with no resolved anchor). `status_detail` carries why.
    Skipped = 1,
    /// The lane exceeded its per-lane timeout. Its items were still fused.
    Timeout = 2,
    /// The lane returned an error and was dropped from fusion.
    /// `status_detail` carries the message.
    Failure = 3,
}

/// Kind of a [`RecallTraceDroppedId`], disambiguating which id-space the
/// paired `id` belongs to. Mirrors the pipeline-internal `RankedItemId`
/// (`brain-index`), which the type/supersession/as-of filter steps and the
/// final limit truncation can drop items from — unlike the type/temporal/
/// confidence/tombstone steps, supersession, as-of, and limit can drop
/// `Statement` and `Relation` items, not just `Memory` ones, so a plain
/// (untagged) `WireMemoryId` can't represent what those three steps removed.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum RankedItemKindWire {
    Memory = 0,
    Statement = 1,
    Entity = 2,
    Relation = 3,
}

/// One id a filter-chain step dropped, tagged with which id-space it came
/// from. Used where a step can drop non-`Memory` items (supersession,
/// as-of, and the final limit truncation all operate on the fused
/// `RankedItemId` set, which includes `Statement`/`Relation`/`Entity`
/// alongside `Memory`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceDroppedId {
    pub kind: RankedItemKindWire,
    pub id: u128,
}

/// Filter-chain survivor counts after each step. Each field is the number of
/// candidates that survived that step; `before` is the pre-filter fused count. Every fused
/// candidate is either returned or named in exactly one `dropped_by_*` list
/// (each list is capped at 64 ids; the counts are exact).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceFilterChain {
    pub before: u32,
    /// Candidates whose salience at the read time reaches the recall's
    /// `salience_floor`.
    pub after_salience: u32,
    pub after_type: u32,
    pub after_temporal: u32,
    pub after_confidence: u32,
    pub after_tombstone: u32,
    pub after_supersession: u32,
    pub after_as_of: u32,
    /// Candidates left once every `Consolidated` memory whose `DerivedFrom`
    /// sources all rank ahead of it is withheld. A summary that ranks ahead
    /// of any of its sources is returned alongside them.
    pub after_summary: u32,
    pub after_limit: u32,
    /// Only populated in full-detail mode: the memories under the recall's
    /// salience floor (empty = nothing dropped here).
    pub dropped_by_salience: Vec<RecallTraceDroppedId>,
    /// Only populated in full-detail mode: which memory ids were removed
    /// by this specific filter step (empty = nothing dropped here). This
    /// step only ever drops `Memory` items in practice, so it stays a
    /// plain id list.
    pub dropped_by_type: Vec<WireMemoryId>,
    /// Only populated in full-detail mode: which memory ids were removed
    /// by this specific filter step (empty = nothing dropped here). This
    /// step only ever drops `Memory` items in practice, so it stays a
    /// plain id list.
    pub dropped_by_temporal: Vec<WireMemoryId>,
    /// Only populated in full-detail mode: which memory ids were removed
    /// by this specific filter step (empty = nothing dropped here). This
    /// step only ever drops `Memory` items in practice, so it stays a
    /// plain id list.
    pub dropped_by_confidence: Vec<WireMemoryId>,
    /// Only populated in full-detail mode: which memory ids were removed
    /// by this specific filter step (empty = nothing dropped here). This
    /// step only ever drops `Memory` items in practice, so it stays a
    /// plain id list.
    pub dropped_by_tombstone: Vec<WireMemoryId>,
    /// Only populated in full-detail mode: which ids were removed by
    /// supersession, kind-tagged since this step drops `Statement` and
    /// `Relation` items, not just `Memory` ones (empty = nothing dropped
    /// here).
    pub dropped_by_supersession: Vec<RecallTraceDroppedId>,
    /// Only populated in full-detail mode: which ids the bi-temporal
    /// as-of filter removed, kind-tagged since this step drops `Statement`
    /// items (empty = nothing dropped here).
    pub dropped_by_as_of: Vec<RecallTraceDroppedId>,
    /// Only populated in full-detail mode: the `Consolidated` memories
    /// withheld because every source they derive from ranks ahead of them
    /// (empty = nothing dropped here). Each one's sources are returned or
    /// named in `dropped_by_limit`.
    pub dropped_by_summary: Vec<RecallTraceDroppedId>,
    /// Only populated in full-detail mode: which ids the final `limit`
    /// truncation removed, kind-tagged since the truncated tail can
    /// contain any item kind (empty = nothing dropped here).
    pub dropped_by_limit: Vec<RecallTraceDroppedId>,
}

/// The post-fusion reorder report in a RECALL trace.
///
/// `before_order` and `after_order` bracket the whole region that reorders
/// the fused list — recency boost, then cross-encoder rerank, then
/// diversity — so the pair accounts for every reorder the read pipeline
/// performs after fusion, on every shard. `applied`, `candidates` and
/// `latency_ms` report on the cross-encoder stage alone.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceRerank {
    /// The cross-encoder's own verdict and nothing wider: `true` only when
    /// it ran and re-sorted the fused list.
    ///
    /// `false` does not distinguish a shard that loads no cross-encoder from
    /// one that loaded it and found no candidate with fetchable text —
    /// neither moved anything. `GET /v1/capabilities` reports `rerank` for
    /// whether the shard loads one.
    pub applied: bool,
    /// Number of candidates the cross-encoder scored. `0` when not applied.
    pub candidates: u32,
    /// Rerank wall-time in milliseconds. `0.0` when not applied.
    pub latency_ms: f64,
    /// Full-detail mode only: the id order entering the post-fusion reorder
    /// region, captured before the recency boost.
    pub before_order: Vec<WireMemoryId>,
    /// Full-detail mode only: the id order leaving the post-fusion reorder
    /// region, captured after diversity and before the final `limit`
    /// truncation.
    ///
    /// Any difference from `before_order` is a reorder the fused ranks alone
    /// do not explain. It is not necessarily the cross-encoder's: `applied`
    /// is what says whether that stage moved anything.
    pub after_order: Vec<WireMemoryId>,
}

/// Full-detail mode only: per-fused-item score breakdown by contributing
/// lane, surfaced on a `RecallTrace` when the request opted into tracing.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceFusion {
    pub items: Vec<RecallTraceFusionItem>,
}

/// One fused item's RRF score plus the per-lane component scores that
/// contributed to it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceFusionItem {
    pub memory_id: WireMemoryId,
    pub rrf_score: f32,
    pub lane_scores: Vec<(RetrieverNameWire, f32)>,
}

/// The stored answered question that matched a recalled memory.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchedQuestion {
    /// Position among the memory's stored questions, as MEMORY_INSPECT lists them.
    pub ordinal: u32,
    pub source: MatchedQuestionSourceWire,
    pub text: String,
    /// The bytes of the memory's text that answer the question.
    pub answer_range: InspectTextRangeWire,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchedQuestionSourceWire {
    Hyde,
    Turn,
}

/// One source turn in a recalled exchange, in session apply order.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExchangeMember {
    pub memory_id: WireMemoryId,
    pub text: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::envelope::convert::deserialize_created_at"
    )]
    pub created_at: Option<CreatedAtView>,
    /// Identity and time of the assertion that promoted this member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_assertion: Option<PromotedAssertionView>,
    pub ingested_at: u64,
    pub speaker: Option<String>,
    /// What the turn's attachments are described as, in the order they were
    /// supplied. Omitted when it has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<AttachmentView>,
    pub matched: bool,
}

/// Maximum combined UTF-8 text bytes in one recalled exchange.
pub const MAX_EXCHANGE_TEXT_BYTES: usize = 2048;

/// A single recalled memory.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryResult {
    pub speaker: Option<String>,
    pub memory_id: WireMemoryId,
    pub text: String,
    /// What the memory's attachments are described as, in the order they
    /// were supplied; recall searches them with the text. Omitted when it has
    /// none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<AttachmentView>,
    /// The claims this memory evidences that helped retrieve it, each
    /// attributed to its holder; at most [`MAX_HIT_CLAIMS`].
    pub claims: HitClaims,
    /// Null when no indexed question matched this hit.
    pub matched_question: Option<MatchedQuestion>,
    pub exchange: Vec<ExchangeMember>,
    /// The cue's raw cosine to the memory; `0.0` when the semantic lane did
    /// not score it.
    pub similarity_score: f32,
    /// How strongly the memory answers the cue, in `[0, 1]`, judged against
    /// the space's own statistics: the largest of its cosine and matched
    /// question's confidence against the space's answered-question
    /// populations and the share of the cue's relevance weight it holds, or
    /// `1.0` when the reverse index admitted it. One half is the decision
    /// point the frame's `relevance` applies. `0.0` when nothing was judged.
    pub confidence: f32,
    pub salience_now: f32,
    pub kind: MemoryKindWire,
    /// Space that owns this memory row — always the calling key's own
    /// space, since recall is isolated to the caller. Echoed for
    /// provenance / routing verification.
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: WireUuid,
    pub session_id: WireSessionId,
    pub session_ordinal: Option<u64>,
    pub lifecycle: MemoryLifecycleWire,
    pub counts: Known<MemoryRowCounts>,
    pub pipeline: MemoryPipelineWire,
    /// Brain ingestion time in Unix nanoseconds.
    pub ingested_at: u64,
    pub edges: Option<Vec<EdgeView>>,
    /// Retrievers that surfaced this memory. Empty when no schema is
    /// declared and inside transactions; populated when the server
    /// routes RECALL through the retrieval engine.
    pub contributing_retrievers: Vec<RetrieverNameWire>,
    /// Post-RRF fused rank score. `0.0` on no-schema deployments
    /// and inside transactions; positive when retrieval ran
    pub fused_score: f32,
    /// Cross-encoder relevance score, present iff the rerank stage
    /// actually scored this hit (cross-encoder loaded on the shard
    /// AND the hit fell inside the rerank window with fetchable
    /// text). `None` means the result is RRF-only ordered. When
    /// `Some`, the result list was re-sorted by this score, not by
    /// `fused_score`.
    pub rerank_score: Option<f32>,
    // ── Memory provenance + decay signals ──
    /// Salience the row was first written with. Together with
    /// `salience_now` this shows how much decay has happened.
    pub salience_initial: f32,
    /// WAL LSN this row was written at. `0` for no-schema deployments that
    /// never wired a WAL sink. Lets the client say "subscribe from
    /// the moment this memory was written."
    pub lsn: u64,
    /// Status flags: `ACTIVE = 0x1`, `HARD_FORGOTTEN = 0x2`,
    /// `PINNED = 0x4`, `STALE = 0x8`, `CONTESTED = 0x10`. Bits `5..=31` are
    /// reserved and always clear.
    ///
    /// `ACTIVE`, `HARD_FORGOTTEN` and `PINNED` are the memory row's stored
    /// flags; no writer sets `PINNED`. On a recall from a created space,
    /// `STALE` is decided when the recall runs: it is set when the memory
    /// evidences at least one claim and every claim it evidences was
    /// superseded, retracted or voided, and such a memory ranks at half its
    /// score. A contested claim does not make its evidence stale.
    /// `CONTESTED` is decided when the recall runs too: it is set when the
    /// memory evidences a claim whose cell is contested, or holds a fact in an
    /// unordered conflict over the cue's premise (the premise is then
    /// `Contested`). Whether a
    /// row is a consolidation summary is carried by
    /// `consolidated_at_unix_nanos`, not by a flag bit.
    pub flags: u32,
    /// `Some(t)` when this row was produced by a consolidation
    /// worker (and is therefore a summary, not a raw memory).
    /// `None` for ordinary ENCODE-produced rows.
    pub consolidated_at_unix_nanos: Option<u64>,
    /// Source creation time at its stated precision.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::envelope::convert::deserialize_created_at"
    )]
    pub created_at: Option<CreatedAtView>,
    /// Identity and time of the assertion that promoted this hit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_assertion: Option<PromotedAssertionView>,
    /// Denormalised outgoing-edge count (matches the source row's
    /// `edges_out_count`). Cheap connectivity signal even when the
    /// caller didn't ask for `--include-edges`.
    pub edges_out_count: u32,
    /// Denormalised incoming-edge count. "How linked-into is this?"
    pub edges_in_count: u32,
    /// Per-hit graph enrichment populated when the request carries
    /// `include_graph = true` AND the memory was processed by the
    /// typed-graph extractors (mentions edges exist). `None` on
    /// schemaless deployments and when `include_graph` is unset.
    pub graph: Option<GraphEnrichment>,
}

/// Per-hit typed-graph side-channel surfaced when the client
/// passes `include_graph = true`. Empty vectors are valid (the memory
/// went through extractors but produced no entities/statements/
/// relations) — the renderer omits empty sections.
///
/// All three lists are capped server-side so the response stays
/// bounded for memories that mention dozens of entities. Caps:
///   * entities — 16 (all mentioned entities, scored by mention
///     recency; oldest dropped first if over cap)
///   * statements — 5 (top by `confidence` desc, restricted to
///     `is_current = 1`)
///   * relations — 5 (top by `created_at_unix_nanos` desc, both
///     incoming and outgoing typed edges incident to mentioned
///     entities)
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GraphEnrichment {
    pub entities: Vec<EnrichedEntity>,
    pub statements: Vec<EnrichedStatement>,
    pub relations: Vec<EnrichedRelation>,
}

/// Wire form of one entity mentioned by the recalled memory. Carries
/// the canonical name + type label so the renderer doesn't need to
/// follow back-references to the entity table.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EnrichedEntity {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: [u8; 16],
    /// The entity's rendered name; `None` when it is unnamed (no readable
    /// mention). A renderer that must print something chooses its own
    /// placeholder.
    pub name: Option<String>,
    /// Human-readable `"namespace:typename"` — `"acme:Person"` for a
    /// built-in, `"acme:Cart"` for a type the tenant declared. The renderer
    /// prints this inline beside the entity name.
    ///
    /// Always qualified, and the prefix is load-bearing: the registry lets a
    /// tenant declare a name the system schema owns, so without it two
    /// different types render identically and no consumer can attribute the
    /// extraction. Produced via `brain_metadata::EntityTypeQnames`.
    ///
    /// Empty only when no type is known (a literal or minted node).
    pub type_qname: String,
}

/// Wire form of one statement sourced by the recalled memory.
/// `predicate` and `object_label` are pre-rendered server-side so the
/// renderer doesn't have to chase predicate-id / object-blob lookups.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EnrichedStatement {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: [u8; 16],
    /// The subject entity's rendered name. `None` when the subject is not an
    /// entity, or is an entity that is unnamed or gone.
    pub subject_name: Option<String>,
    pub predicate: String,
    /// Stringified object — entity canonical name for entity objects,
    /// formatted scalar for literal objects. `None` only for an entity object
    /// that is unnamed or gone.
    pub object_label: Option<String>,
    /// The object's entity id when the object IS an entity; `None` for a
    /// literal value.
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub object_entity_id: Option<[u8; 16]>,
    pub confidence: f32,
    /// Whether the source affirms the statement or denies it. A denied
    /// statement says what its subject does not hold.
    #[serde(with = "crate::ops::assertion_read::PolarityCodec")]
    pub polarity: brain_core::nodes::Polarity,
    /// When the statement's EVENT happened, in unix nanos — the reified
    /// Time slot of an Event-kind statement. `None` for a statement with
    /// no event time, and then omitted from the wire map. Distinct from
    /// the recalled memory's source creation time.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub event_at_unix_nanos: Option<u64>,
}

/// Wire form of one typed relation incident to an entity mentioned by
/// the recalled memory. `predicate` is the human-readable name of the
/// relation type (e.g. `"works_at"`, `"lives_in"`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EnrichedRelation {
    /// Each endpoint's rendered name; `None` when that entity is unnamed or
    /// gone.
    pub from_name: Option<String>,
    pub predicate: String,
    pub to_name: Option<String>,
    pub polarity: Polarity,
    pub modality: Modality,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EdgeView {
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    pub weight: f32,
}

/// — one streaming PLAN frame.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlanResponseFrame {
    pub steps: Vec<PlanStep>,
    pub is_final: bool,
    pub plan_status: Option<PlanStatus>,
    /// Per-stage bidirectional-search trace. Populated only on the FINAL
    /// frame and only when the request set `trace = true`; `None` otherwise
    /// (and omitted from the wire map so `trace = false` plans pay
    /// nothing). Mirrors `RecallResponseFrame.trace`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub trace: Option<PlanTrace>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlanStep {
    pub step_index: u32,
    pub memory_id: WireMemoryId,
    pub text: String,
    pub transition_kind: TransitionKind,
    pub confidence: f32,
    pub estimated_distance_to_goal: f32,
}

/// — one streaming REASON frame.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonResponseFrame {
    pub inferences: Vec<InferenceStep>,
    pub is_final: bool,
    pub reason_status: Option<ReasonStatus>,
    /// Per-stage read-pipeline trace. Populated only on the FINAL frame and
    /// only when the request set `trace = true`; `None` otherwise (and
    /// omitted from the wire map so `trace = false` reasons pay nothing).
    /// Mirrors `RecallResponseFrame.trace`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub trace: Option<ReasonTrace>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InferenceStep {
    pub step_index: u32,
    pub claim: String,
    pub supporting_memories: Vec<WireMemoryId>,
    pub contradicting_memories: Vec<WireMemoryId>,
    pub confidence: f32,
    pub inference_kind: InferenceKind,
}

/// Per-stage observability for one REASON, surfaced on the final frame when
/// the request opted in with `trace = true`. `trace = true` means full
/// detail — there is no separate knob — so every field below is populated
/// whenever this struct is present at all. Mirrors `RecallTrace`'s
/// per-stage-detail precedent, applied to the outward evidence walk instead
/// of the retriever fan-out.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTrace {
    /// The full HNSW hit set `resolve_base` produced, not just the subset
    /// that seeded the walk.
    pub base: ReasonTraceBase,
    /// Everything the outward evidence walk touched: considered edges and
    /// every prune reason, one bucket per prune point.
    pub walk: ReasonTraceWalk,
    /// Un-collapsed score components for every surviving evidence item.
    pub scoring: Vec<ReasonTraceScoreBreakdown>,
    /// Whether topic-alignment centroid computation ran, and why not when
    /// it didn't.
    pub centroid: ReasonTraceCentroid,
}

/// The base observation's resolved candidate set, before any evidence walk,
/// together with the hits the stance pass found could not count towards
/// either side of the aggregate.
///
/// `undetermined` and `unrelated` are what distinguish the two ways a
/// REASON reaches confidence `0.0` with no evidence listed: the topic is
/// covered but no agreement could be read, or the space holds nothing on
/// the topic at all.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceBase {
    pub candidates: Vec<ReasonTraceCandidate>,
    /// Base hits on the observation's topic whose agreement with it could
    /// not be established, because one of the two texts asserts no state
    /// the other can agree or disagree with. A caller may conclude that
    /// the topic is covered here and nothing more — never agreement, and
    /// never that the topic is unknown.
    ///
    /// Ids only: every one appears in `candidates`, which carries its text
    /// and score. Empty for a `ByMemoryId` observation, whose resolved
    /// seed IS the observation and so is never classified against it.
    pub undetermined: Vec<WireMemoryId>,
    /// Base hits that are not about the observation's topic. They bear on
    /// nothing the observation claims, so a base set that is entirely
    /// unrelated means the space holds no evidence on the topic either
    /// way.
    ///
    /// Shares `undetermined`'s id and `ByMemoryId` rules.
    pub unrelated: Vec<WireMemoryId>,
}

/// One base-candidate hit surfaced in a REASON trace.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceCandidate {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub score: f32,
}

/// Everything the outward evidence walk considered and every reason an
/// edge or item was pruned before becoming a surviving `InferenceStep`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceWalk {
    /// Every edge the walk visited at each node, before any pruning —
    /// the direct analogue of `RecallTraceRetriever.candidates`.
    pub considered: Vec<ReasonTraceEdgeCandidate>,
    /// Edges pruned by the edge-kind filter.
    pub dropped_by_edge_kind: Vec<ReasonTraceEdgeCandidate>,
    /// Edges pruned because the target memory was tombstoned.
    pub dropped_by_tombstone: Vec<ReasonTraceIdWithText>,
    /// Edges pruned because the target memory was already visited.
    pub dropped_by_visited: Vec<ReasonTraceIdWithText>,
    /// Evidence items pruned by `confidence_threshold` in `filter_and_trim`.
    pub dropped_by_confidence: Vec<ReasonTraceScoredId>,
    /// Supporting-evidence items dropped by the per-inference trim cap.
    pub dropped_by_max_supporting: Vec<ReasonTraceIdWithText>,
    /// Contradicting-evidence items dropped by the per-inference trim cap.
    pub dropped_by_max_contradicting: Vec<ReasonTraceIdWithText>,
}

/// One edge the outward walk visited, considered or dropped.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceEdgeCandidate {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub edge_kind: EdgeKindWire,
    pub depth: u32,
    pub from_memory_id: WireMemoryId,
    pub raw_score: f32,
}

/// A memory id plus its stored text, with no other payload — the shared
/// shape for the walk's plain id-dropped buckets (tombstone / visited /
/// trim-cap) so an opaque id is never surfaced without the content that
/// explains the drop.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceIdWithText {
    pub memory_id: WireMemoryId,
    pub text: String,
}

/// A memory id paired with the score it was dropped at.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceScoredId {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub score: f32,
}

/// The un-collapsed multiplicative score components `topic_alignment_factor`
/// combines into one `InferenceStep.confidence` value.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceScoreBreakdown {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub base_similarity: f32,
    pub decay: f32,
    pub weight_product: f32,
    pub alignment: f32,
    /// Structural-fit nudge from VSA analogical inference (bind/bundle/
    /// `analogy_query` over the item's statement-graph triple against the
    /// observation's own triple). Neutral `1.0` when no triple is
    /// resolvable for the item — a re-rank nudge only, never a gate.
    pub analogical_fit: f32,
    pub final_score: f32,
}

/// Whether topic-alignment centroid computation ran for this REASON.
/// `build_base_centroid` silently returns `None` on several paths
/// (singleton base, `ByText` observation, missing text, embed error); this
/// makes that outcome visible on the wire instead of a debug-log-only
/// signal.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonTraceCentroid {
    pub computed: bool,
    /// Populated when `computed = false`; empty otherwise.
    pub skipped_reason: Option<String>,
}

/// Per-stage observability for one PLAN, surfaced on the final frame when
/// the request opted in with `trace = true`. `trace = true` means full
/// detail — there is no separate knob — so every field below is populated
/// whenever this struct is present at all. Surfaces the full bidirectional
/// BFS visited-map contents from both directions (not just the scalar
/// `nodes_explored` count) and every meeting point found, flagging which
/// survived the `max_paths` cap.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlanTrace {
    /// Every node the bidirectional BFS visited, in both directions.
    pub explored: Vec<PlanTraceNode>,
    /// Every meeting point the BFS found, flagging which ones survived the
    /// `max_paths` cap and made it into the returned path(s).
    pub meeting_points: Vec<PlanTraceMeetingPoint>,
}

/// Which direction of the bidirectional BFS a `PlanTraceNode` was visited
/// from.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum PlanTraceDirection {
    /// Visited by the forward search, rooted at `start`.
    Forward = 0,
    /// Visited by the backward search, rooted at `goal`.
    Backward = 1,
}

/// One node the bidirectional BFS visited, from either direction.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlanTraceNode {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub direction: PlanTraceDirection,
    pub depth: u32,
    /// The edge this node was reached through. `None` for the root
    /// (`start` in the forward direction, `goal` in the backward
    /// direction).
    pub parent_edge: Option<WireMemoryId>,
    /// The goal-proximity alignment score `order_by_goal_proximity`
    /// computed for this node, when one was computed.
    pub alignment_score: Option<f32>,
}

/// One meeting point the bidirectional BFS found where the forward and
/// backward frontiers connected.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlanTraceMeetingPoint {
    pub memory_id: WireMemoryId,
    pub text: String,
    /// `true` when this meeting point survived the `max_paths` cap and
    /// contributed a path to the response; `false` when it was found but
    /// dropped by the cap.
    pub included_in_result: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ForgetResponse {
    pub memory_id: WireMemoryId,
    pub was_already_forgotten: bool,
    pub edges_removed: u32,
    /// Restore deadline in Unix nanoseconds for a soft tombstone.
    pub restore_until: Option<u64>,
}

// ============================================================
// Request payloads (link)
// ============================================================

/// — `LINK_REQ` body. Creates an edge between two memories.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkRequest {
    pub source: WireMemoryId,
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    /// `[0, 1]` for most kinds; `[-1, 1]` for `Contradicts`.
    pub weight: f32,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Effective identity this link runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// — `UNLINK_REQ` body. Removes an edge identified by the
/// `(source, kind, target)` triple.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnlinkRequest {
    pub source: WireMemoryId,
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Effective identity this unlink runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

// ============================================================
// Response payloads (link)
// ============================================================

/// — `LINK_RESP` body.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LinkResponse {
    pub source: WireMemoryId,
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    pub weight: f32,
    pub created_at_unix_nanos: u64,
    /// `true` if this edge already existed (LINK is overwriting weight),
    /// `false` if newly created.
    pub already_existed: bool,
}

/// — `UNLINK_RESP` body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UnlinkResponse {
    pub source: WireMemoryId,
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    /// `true` if the edge existed and was removed; `false` if it
    /// didn't exist (UNLINK is idempotent — non-existent = no-op).
    pub removed: bool,
}

#[cfg(test)]
mod memory_list_tests {
    use super::*;
    use crate::codec::opcode::Opcode;
    use crate::envelope::request::RequestBody;
    use crate::envelope::response::ResponseBody;

    #[test]
    fn memories_lifecycle_payload() {
        use ciborium::{cbor, Value};

        fn decode<T: serde::de::DeserializeOwned>(
            value: Result<Value, ciborium::value::Error>,
        ) -> Result<T, ciborium::de::Error<std::io::Error>> {
            let mut bytes = Vec::new();
            ciborium::into_writer(&value.expect("build fixture"), &mut bytes)
                .expect("encode fixture");
            ciborium::from_reader(bytes.as_slice())
        }

        let id = 1u64 << 16;
        let history: MemoryHistoryRequest = decode(cbor!({"memory_id" => id})).unwrap();
        assert_eq!((history.memory_id, history.limit), (u128::from(id), 50));
        let related: MemoryRelatedRequest = decode(cbor!({"memory_id" => id})).unwrap();
        assert_eq!(related.limit, 5);
        assert!(decode::<MemoryRelatedRequest>(cbor!({
            "memory_id" => id, "cursor" => [1]
        }))
        .is_err());
        let related: MemoryRelatedRequest = decode(cbor!({
            "memory_id" => id, "limit" => 100, "cursor" => [1], "group" => "same_exchange"
        }))
        .unwrap();
        assert_eq!(related.group, Some(MemoryRelatedGroupKind::SameExchange));
        assert_eq!(related.cursor, vec![1]);

        for invalid in [0, 101] {
            let value = || cbor!({"memory_id" => id, "limit" => invalid});
            assert!(decode::<MemoryHistoryRequest>(value()).is_err());
            assert!(decode::<MemoryRelatedRequest>(value()).is_err());
        }
        for invalid in [
            Value::from(0_u64),
            Value::from(id + 1),
            Value::from("not an id"),
        ] {
            let value = || cbor!({"memory_id" => invalid.clone()});
            assert!(decode::<MemoryHistoryRequest>(value()).is_err());
            assert!(decode::<MemoryRelatedRequest>(value()).is_err());
            assert!(decode::<MemorySupersedeRequest>(cbor!({
                "memory_id" => invalid.clone(), "text" => "replacement", "session_id" => 0
            }))
            .is_err());
            assert!(decode::<RestoreRequest>(value()).is_err());
            assert!(decode::<ReextractRequest>(value()).is_err());
        }
        assert!(decode::<MemoryRelatedRequest>(cbor!({
            "memory_id" => id, "group" => "unknown"
        }))
        .is_err());
        assert!(decode::<MemoryHistoryEntry>(cbor!({"at" => 1, "change" => "unknown"})).is_err());
        assert!(
            decode::<RestoreResponse>(cbor!({"memory_id" => id, "outcome" => "queued"})).is_err()
        );
        assert!(decode::<ReextractResponse>(cbor!({
            "memory_id" => id, "outcome" => "restored", "write_lsn" => 2
        }))
        .is_err());

        let raw_id = (1u128 << 96) | u128::from(id);
        let restore = RestoreRequest {
            memory_id: raw_id,
            act_as: None,
        };
        let mut bytes = Vec::new();
        ciborium::into_writer(&restore, &mut bytes).unwrap();
        assert_eq!(
            ciborium::from_reader::<RestoreRequest, _>(bytes.as_slice()).unwrap(),
            restore
        );
    }

    #[test]
    fn memory_lifecycle_rejects_mismatched_fields() {
        use ciborium::Value;

        let state = |name: &str| (Value::Text("state".into()), Value::Text(name.into()));
        for fields in [
            vec![
                state("current"),
                (Value::Text("superseded_by".into()), Value::from(1_u64)),
            ],
            vec![state("superseded")],
            vec![state("forgotten")],
        ] {
            let mut bytes = Vec::new();
            ciborium::into_writer(&Value::Map(fields.clone()), &mut bytes).expect("encode fields");
            let err = ciborium::from_reader::<MemoryLifecycleWire, _>(bytes.as_slice())
                .expect_err("mismatched lifecycle fields must be rejected");
            assert!(
                err.to_string()
                    .contains("memory lifecycle fields do not match state"),
                "{fields:?}: {err}"
            );
        }
    }

    fn sample_request() -> MemoryListRequest {
        MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Desc,
            limit: 50,
            cursor: vec![1, 2, 3, 4],
            kinds: vec![MemoryKindWire::Episodic, MemoryKindWire::Semantic],
            q: Some("sky".into()),
            state: MemoryListStateWire::Forgotten,
            pipeline: Some(MemoryListPipelineWire::Failed),
            speaker: Some("Ada".into()),
            entity: Some([0x42; 16]),
            session: Some(7),
            ids: vec![u128::MAX],
            ingested_from: Some(1_700_000_000_000_000_000),
            ingested_to: Some(1_710_000_000_000_000_000),
            act_as: None,
        }
    }

    #[test]
    fn memory_list_request_round_trips() {
        let body = RequestBody::MemoryList(sample_request());
        let bytes = body.encode();
        let decoded = RequestBody::decode(Opcode::MemoryListReq, &bytes).expect("decode");
        assert_eq!(decoded, body);
    }

    #[test]
    fn memory_list_request_round_trips_with_act_as() {
        let mut req = sample_request();
        req.act_as = Some(ActAs {
            namespace: "acme".into(),
            space: "acme:space".into(),
            subject: String::new(),
            grant: 0,
        });
        req.cursor = Vec::new();
        let body = RequestBody::MemoryList(req);
        let bytes = body.encode();
        let decoded = RequestBody::decode(Opcode::MemoryListReq, &bytes).expect("decode");
        assert_eq!(decoded, body);
    }

    #[test]
    fn memory_list_response_round_trips() {
        let frame = MemoryListResponseFrame {
            items: vec![MemoryListItem {
                source: None,
                memory_id: u128::from_be_bytes([0x11; 16]),
                space_id: [0x33; 16],
                session_id: 0,
                session_ordinal: None,
                speaker: None,
                text: "the sky is blue".into(),
                kind: 0,
                lifecycle: MemoryLifecycleWire::Superseded {
                    superseded_by: u128::MAX,
                },
                ingested_at: 1_700_000_000_000_000_000,
                created_at: None,
                salience_now: 0.5,
                salience_initial: 0.5,
                counts: Known::Exact {
                    value: MemoryRowCounts {
                        statements: 0,
                        entities: 0,
                        people: 0,
                        relations: 0,
                        links_in: 0,
                        links_out: 0,
                    },
                },
                pipeline: MemoryPipelineWire::Unknown {
                    reason: UnknownReason::Unavailable,
                },
            }],
            next_cursor: vec![9, 8, 7],
            total: MemoryListTotalWire::Exact { value: 2 },
            scanned_through: Some(1_700_000_000_000_000_000),
        };
        let body = ResponseBody::MemoryList(frame);
        let bytes = body.encode();
        let decoded = ResponseBody::decode(Opcode::MemoryListResp, &bytes).expect("decode");
        assert_eq!(decoded, body);
        assert_eq!(body.is_final(), None);
    }

    #[test]
    fn empty_page_round_trips() {
        let frame = MemoryListResponseFrame {
            items: Vec::new(),
            next_cursor: Vec::new(),
            total: MemoryListTotalWire::Unknown,
            scanned_through: None,
        };
        let body = ResponseBody::MemoryList(frame);
        let bytes = body.encode();
        let decoded = ResponseBody::decode(Opcode::MemoryListResp, &bytes).expect("decode");
        assert_eq!(decoded, body);
    }
}

#[cfg(test)]
mod serde_smoke {
    use super::*;

    #[test]
    fn pipeline_stage_carries_its_queue_time_only_when_known() {
        use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
        let stage = |queued_at| MemoryPipelineStageRecordWire {
            stage: MemoryPipelineStageWire::Extraction,
            state: MemoryPipelineStageStateWire::Completed,
            attempt: 0,
            at: Some(9_000),
            queued_at,
        };
        let known = stage(Some(4_000));
        let json = serde_json::to_value(known).unwrap();
        assert_eq!(json["queued_at"], 4_000);
        assert_eq!(json["at"], 9_000);
        let bytes = to_cbor_bytes(&known);
        assert_eq!(
            from_cbor_bytes::<MemoryPipelineStageRecordWire>(&bytes).unwrap(),
            known
        );

        let unknown = stage(None);
        assert!(serde_json::to_value(unknown)
            .unwrap()
            .get("queued_at")
            .is_none());
        let bytes = to_cbor_bytes(&unknown);
        assert_eq!(
            from_cbor_bytes::<MemoryPipelineStageRecordWire>(&bytes).unwrap(),
            unknown
        );
    }

    #[test]
    fn index_holds_and_history_actor_kind_round_trip() {
        use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
        let index = InspectIndexWire {
            index: InspectIndexNameWire::Graph,
            state: MemoryPipelineWire::Settled,
            at: Some(5),
            holds: Some(InspectIndexHoldsWire::Graph {
                entities: 3,
                relations: 2,
            }),
        };
        assert_eq!(
            serde_json::to_value(&index).unwrap()["holds"],
            serde_json::json!({"graph": {"entities": 3, "relations": 2}})
        );
        assert_eq!(
            from_cbor_bytes::<InspectIndexWire>(&to_cbor_bytes(&index)).unwrap(),
            index
        );
        let pending = InspectIndexWire {
            holds: None,
            state: MemoryPipelineWire::Processing { stage: None },
            ..index
        };
        assert!(serde_json::to_value(&pending)
            .unwrap()
            .get("holds")
            .is_none());
        assert_eq!(
            from_cbor_bytes::<InspectIndexWire>(&to_cbor_bytes(&pending)).unwrap(),
            pending
        );

        let entry = |actor, actor_kind| MemoryHistoryEntry {
            at: 1,
            change: MemoryHistoryKind::FactAdded,
            object_id: Some([2; 16]),
            by_memory: None,
            actor,
            actor_kind,
        };
        let extracted = entry(None, Some(MemoryHistoryActorKind::Extraction));
        assert_eq!(
            serde_json::to_value(&extracted).unwrap()["actor_kind"],
            "extraction"
        );
        let edited = entry(Some([9; 16]), Some(MemoryHistoryActorKind::Subject));
        assert_eq!(
            serde_json::to_value(&edited).unwrap()["actor_kind"],
            "subject"
        );
        let unrecorded = entry(None, None);
        assert!(serde_json::to_value(&unrecorded)
            .unwrap()
            .get("actor_kind")
            .is_none());
        for item in [extracted, edited, unrecorded] {
            assert_eq!(
                from_cbor_bytes::<MemoryHistoryEntry>(&to_cbor_bytes(&item)).unwrap(),
                item
            );
        }
    }

    #[test]
    fn memory_speakers_request_and_page_round_trip() {
        use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
        use crate::codec::opcode::Opcode;
        use crate::envelope::request::RequestBody;
        use crate::envelope::response::ResponseBody;
        let first = MemorySpeakersRequest {
            limit: 50,
            cursor: Vec::new(),
            act_as: None,
        };
        assert_eq!(
            serde_json::to_value(&first).unwrap(),
            serde_json::json!({"limit": 50, "cursor": []})
        );
        let resumed = MemorySpeakersRequest {
            limit: MEMORY_SPEAKERS_MAX_LIMIT,
            cursor: vec![7; 32],
            act_as: Some(ActAs {
                namespace: "acme".into(),
                space: "acme:space".into(),
                subject: String::new(),
                grant: 0,
            }),
        };
        for request in [first, resumed] {
            assert_eq!(
                from_cbor_bytes::<MemorySpeakersRequest>(&to_cbor_bytes(&request)).unwrap(),
                request
            );
            let body = RequestBody::MemorySpeakers(request);
            assert_eq!(body.opcode(), Opcode::MemorySpeakersReq);
            assert!(body.is_read_only());
            assert_eq!(
                RequestBody::decode(Opcode::MemorySpeakersReq, &body.encode()).unwrap(),
                body
            );
        }
        assert!(serde_json::from_value::<MemorySpeakersRequest>(
            serde_json::json!({"limit": 1, "cursor": [], "speaker": "Ada"})
        )
        .is_err());

        let page = MemorySpeakersResponse {
            speakers: vec!["Ada Lovelace".into(), "Grace".into()],
            next_cursor: vec![9; 32],
        };
        let json = serde_json::to_value(&page).unwrap();
        assert_eq!(
            json["speakers"],
            serde_json::json!(["Ada Lovelace", "Grace"])
        );
        assert_eq!(json["next_cursor"].as_array().unwrap().len(), 32);
        let end = MemorySpeakersResponse {
            speakers: Vec::new(),
            next_cursor: Vec::new(),
        };
        for page in [page, end] {
            assert_eq!(
                from_cbor_bytes::<MemorySpeakersResponse>(&to_cbor_bytes(&page)).unwrap(),
                page
            );
            let body = ResponseBody::MemorySpeakers(page);
            assert_eq!(body.opcode(), Opcode::MemorySpeakersResp);
            assert_eq!(
                ResponseBody::decode(Opcode::MemorySpeakersResp, &body.encode()).unwrap(),
                body
            );
        }
        assert_eq!(Opcode::from_u16(0x002E).unwrap(), Opcode::MemorySpeakersReq);
        assert_eq!(
            Opcode::from_u16(0x00AE).unwrap(),
            Opcode::MemorySpeakersResp
        );
    }

    #[test]
    fn recall_degraded_markers_keep_their_codes_and_rank_by_information_lost() {
        use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
        let ranked = [
            RecallDegradedWire::GraphWalk,
            RecallDegradedWire::SemanticApproximate,
            RecallDegradedWire::SlotsPartial,
            RecallDegradedWire::SemanticPartial,
            RecallDegradedWire::SemanticUnavailable,
        ];
        for pair in ranked.windows(2) {
            assert!(pair[0].severity() < pair[1].severity(), "{pair:?}");
        }
        for (marker, code) in [
            (RecallDegradedWire::SemanticUnavailable, 0),
            (RecallDegradedWire::GraphWalk, 1),
            (RecallDegradedWire::SemanticPartial, 2),
            (RecallDegradedWire::SemanticApproximate, 3),
            (RecallDegradedWire::SlotsPartial, 4),
        ] {
            assert_eq!(to_cbor_bytes(&marker), vec![code]);
            assert_eq!(
                from_cbor_bytes::<RecallDegradedWire>(&[code]).unwrap(),
                marker
            );
        }
        assert!(from_cbor_bytes::<RecallDegradedWire>(&[5]).is_err());
    }

    #[test]
    fn recall_space_read_round_trips_through_the_wire_codec() {
        use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
        let read = RecallTraceSpaceRead {
            space: [7; 16],
            tip: Some(RecallTraceSpaceTip {
                frames: 2,
                rows: 300,
            }),
            coverage: RecallTraceCoverage::Behind,
            strategy: RecallTraceReadStrategy::Rescore,
            frames_opened: Some(2),
            rows_visited: Some(300),
            rows_scored: Some(298),
            rows_dropped_dead: Some(2),
            hits: 3,
            latency_micros: 80,
            planned: Some(RecallTraceVectorPlan {
                path: RecallTraceVectorPath::ExactBounded,
                regime: RecallTraceVectorRegime::OverMatches,
                ef: None,
                rows: Some(300),
                estimate_micros: Some(9_000),
                share_micros: Some(4_000),
                index_wanted: true,
            }),
            disk_ivf: None,
        };
        assert_eq!(
            from_cbor_bytes::<RecallTraceSpaceRead>(&to_cbor_bytes(&read)).unwrap(),
            read
        );
        assert_eq!(to_cbor_bytes(&RecallTraceCoverage::Behind), vec![2]);
        assert_eq!(to_cbor_bytes(&RecallTraceReadStrategy::Rescore), vec![0]);
        assert_eq!(to_cbor_bytes(&RecallTraceVectorPath::ExactBounded), vec![2]);
        assert_eq!(to_cbor_bytes(&RecallTraceVectorPath::Ivf), vec![3]);
        assert!(from_cbor_bytes::<RecallTraceVectorPath>(&[4]).is_err());
        for (regime, code) in [
            (RecallTraceVectorRegime::Unfiltered, 0),
            (RecallTraceVectorRegime::ScanFiltered, 1),
            (RecallTraceVectorRegime::OverMatches, 2),
            (RecallTraceVectorRegime::MatchAware, 3),
            (RecallTraceVectorRegime::Deepened, 4),
        ] {
            assert_eq!(to_cbor_bytes(&regime), vec![code]);
            assert_eq!(
                from_cbor_bytes::<RecallTraceVectorRegime>(&[code]).unwrap(),
                regime
            );
        }
        assert!(from_cbor_bytes::<RecallTraceVectorRegime>(&[5]).is_err());
        assert!(from_cbor_bytes::<RecallTraceCoverage>(&[24, 42]).is_err());
        assert!(from_cbor_bytes::<RecallTraceReadStrategy>(&[24, 42]).is_err());
    }

    #[test]
    fn recall_disk_ivf_work_round_trips_with_integer_wire_values() {
        use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
        let read = RecallTraceSpaceRead {
            space: [7; 16],
            tip: None,
            coverage: RecallTraceCoverage::Behind,
            strategy: RecallTraceReadStrategy::DiskIvf,
            frames_opened: None,
            rows_visited: Some(7),
            rows_scored: Some(5),
            rows_dropped_dead: Some(2),
            hits: 4,
            latency_micros: 81,
            planned: Some(RecallTraceVectorPlan {
                path: RecallTraceVectorPath::Ivf,
                regime: RecallTraceVectorRegime::MatchAware,
                ef: None,
                rows: Some(57),
                estimate_micros: Some(75),
                share_micros: Some(80),
                index_wanted: false,
            }),
            disk_ivf: Some(RecallTraceDiskIvf {
                planned_lists: 9,
                lists_read: 8,
                chunks_opened: 6,
                chunks_erased: 1,
                codes_scored: 57,
                rows_opened: 5,
                rows_reranked: 7,
                bytes_read: u64::MAX,
                cache_hits: 2,
                cache_temperature: RecallTraceIvfCacheTemperature::Mixed,
                io_wait_us: 31,
                hop_us: 3,
                complete: false,
            }),
        };
        assert_eq!(
            from_cbor_bytes::<RecallTraceSpaceRead>(&to_cbor_bytes(&read)).unwrap(),
            read
        );
        let json = serde_json::to_value(&read).unwrap();
        assert_eq!(json["strategy"], 5);
        assert_eq!(json["planned"]["path"], 3);
        assert_eq!(
            json["disk_ivf"],
            serde_json::json!({
                "planned_lists": 9, "lists_read": 8, "chunks_opened": 6, "chunks_erased": 1,
                "codes_scored": 57, "rows_opened": 5, "rows_reranked": 7, "bytes_read": u64::MAX,
                "cache_hits": 2, "cache_temperature": 2, "io_wait_us": 31, "hop_us": 3,
                "complete": false,
            })
        );
        assert!(from_cbor_bytes::<RecallTraceReadStrategy>(&[6]).is_err());
        for (temperature, code) in [
            (RecallTraceIvfCacheTemperature::Unobserved, 0),
            (RecallTraceIvfCacheTemperature::Cold, 1),
            (RecallTraceIvfCacheTemperature::Mixed, 2),
            (RecallTraceIvfCacheTemperature::Warm, 3),
        ] {
            assert_eq!(to_cbor_bytes(&temperature), vec![code]);
            assert_eq!(
                from_cbor_bytes::<RecallTraceIvfCacheTemperature>(&[code]).unwrap(),
                temperature
            );
        }
        assert!(from_cbor_bytes::<RecallTraceIvfCacheTemperature>(&[4]).is_err());
    }

    #[test]
    fn memory_inspect_requires_link_section() {
        #[derive(serde::Serialize)]
        struct InspectionWithoutLinks {
            memory_id: WireMemoryId,
            text: String,
            artifact: EncodeStageArtifact,
            pending: Vec<MemoryInspectSectionName>,
        }

        let bytes = crate::cbor::to_cbor_bytes(&InspectionWithoutLinks {
            memory_id: 9,
            text: "memory".into(),
            artifact: EncodeStageArtifact::default(),
            pending: Vec::new(),
        });
        assert!(crate::envelope::response::ResponseBody::decode(
            crate::codec::opcode::Opcode::MemoryInspectResp,
            &bytes,
        )
        .is_err());
    }

    // The raw embedding for ENCODE_VECTOR_DIRECT rides the trailing raw
    // section of the frame payload, not the CBOR map. This proves three
    // things at once:
    //   1. the floats survive an encode/decode round-trip bit-for-bit,
    //   2. the CBOR section is *independent* of the vector contents
    //      (changing the vector does not change the CBOR prefix length —
    //      the floats are not encoded inside the map), and
    //   3. the raw f32 bytes appear exactly once on the wire (the CBOR
    //      prefix never contains them), so the total payload length is
    //      cbor_prefix_len + 4*dim with the prefix invariant to dim.
    #[test]
    fn encode_vector_direct_carries_vector_in_trailing_section() {
        use crate::codec::opcode::Opcode;
        use crate::envelope::request::RequestBody;

        let vector: Vec<f32> = vec![1.0, -2.5, 3.25, 0.0, 42.0, -0.125];
        let req = EncodeVectorDirectRequest {
            text: "precomputed".into(),
            source_context: None,
            vector: vector.clone(),
            model_fingerprint: [0xAB; 16],
            session_id: 9,
            kind: MemoryKindWire::Semantic,
            salience_hint: 0.5,
            edges: vec![],
            txn_id: None,
            deduplicate: false,
            act_as: None,
        };

        // Same struct, different vector. Because `vector` is skipped from
        // CBOR, the two CBOR prefixes must be byte-identical — this is
        // what proves the floats are not double-encoded into the map.
        let mut req_other = req.clone();
        req_other.vector = vec![9.0; 32];
        let cbor_a = crate::cbor::to_cbor_bytes(&req);
        let cbor_b = crate::cbor::to_cbor_bytes(&req_other);
        assert_eq!(
            cbor_a, cbor_b,
            "CBOR prefix must be invariant to vector contents (single-encode)"
        );

        // The raw little-endian f32 trailer bytes must NOT appear inside
        // the CBOR section.
        let mut raw = Vec::new();
        crate::cbor::append_f32_le(&vector, &mut raw);
        assert!(
            !cbor_a.windows(raw.len()).any(|w| w == raw.as_slice()),
            "CBOR section must not contain the raw f32 vector bytes"
        );

        let body = RequestBody::EncodeVectorDirect(req);
        let bytes = body.encode();

        assert_eq!(
            bytes.len(),
            cbor_a.len() + 4 * vector.len(),
            "payload == CBOR prefix + 4 bytes per float (single trailer)"
        );

        let decoded = RequestBody::decode(Opcode::EncodeVectorDirectReq, &bytes)
            .expect("decode EncodeVectorDirect");
        match decoded {
            RequestBody::EncodeVectorDirect(r) => assert_eq!(r.vector, vector),
            other => panic!("wrong variant: {other:?}"),
        }
    }

    // The opt-in `trace` flag round-trips on the request, and the populated
    // `EncodeTrace` (sync + async stages, artifacts) round-trips on the
    // response. A `trace = false` request / `trace: None` response omit the
    // field from the wire map (proven by the existing `resp_encode`
    // conformance fixture being byte-identical), so this only pins the
    // opted-in shape.
    #[test]
    fn encode_trace_round_trips_request_and_response() {
        use crate::codec::opcode::Opcode;
        use crate::envelope::request::RequestBody;
        use crate::envelope::response::ResponseBody;

        let req = EncodeRequest {
            text: "trace me".into(),
            session_id: 3,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: WaitMode::Derived,
            allow_duplicates: false,
        };
        let body = RequestBody::Encode(req.clone());
        let bytes = body.encode();
        let decoded = RequestBody::decode(Opcode::EncodeReq, &bytes).expect("decode");
        assert_eq!(decoded, body);
        match decoded {
            RequestBody::Encode(r) => assert_eq!(r.wait, WaitMode::Derived),
            other => panic!("wrong variant: {other:?}"),
        }

        let trace = EncodeTrace {
            stages: vec![
                EncodeTraceStage {
                    name: "embed".into(),
                    status: EncodeTraceStageStatus::Ok,
                    latency_us: 1200,
                    detail: "dim=384".into(),
                    artifact: None,
                },
                EncodeTraceStage {
                    name: "persist".into(),
                    status: EncodeTraceStageStatus::Ok,
                    latency_us: 800,
                    detail: "lsn=9".into(),
                    artifact: None,
                },
                EncodeTraceStage {
                    name: "extractor".into(),
                    status: EncodeTraceStageStatus::Timeout,
                    latency_us: 0,
                    detail: "stage did not complete within the trace wait window".into(),
                    artifact: None,
                },
            ],
            artifacts: EncodeTraceArtifacts {
                entities: vec![EncodeTraceEntity {
                    id: [1u8; 16],
                    name: Some("brain".into()),
                    type_qname: "org:project".into(),
                }],
                statements: vec![EncodeTraceStatement {
                    id: [2u8; 16],
                    subject_name: Some("niraj".into()),
                    predicate: "org:works_on".into(),
                    object_name: Some("brain".into()),
                    confidence: 0.9,
                    event_at_unix_nanos: Some(1_767_225_600_000_000_000),
                }],
                relations: vec![EncodeTraceRelation {
                    source_name: Some("niraj".into()),
                    predicate: "org:member_of".into(),
                    target_name: Some("arc-labs".into()),
                    polarity: Polarity::Affirmed,
                    modality: Modality::Actual,
                }],
                indexes: vec![EncodeTraceIndex {
                    name: "memory_hnsw".into(),
                    status: EncodeTraceStageStatus::Ok,
                }],
                dedup: EncodeTraceDedup {
                    was_deduplicated: false,
                    matched_memory_id: None,
                },
            },
            total_latency_us: 44_000,
        };
        let resp = EncodeResponse {
            memory_id: 9,
            was_deduplicated: false,
            salience: 0.5,
            auto_edges_added: 0,
            lsn: 9,
            space_id: [0u8; 16],
            session_id: 3,
            kind: MemoryKindWire::Episodic,
            ingested_at: 1,
            edges_out_count: 0,
            embedding_model_fp: [0u8; 16],
            pending_stages: vec![StageKind::Extractor],
            has_active_schema: true,
            trace: Some(trace),
            processing_lag: 0,
        };
        let body = ResponseBody::Encode(resp);
        let bytes = body.encode();
        let decoded = ResponseBody::decode(Opcode::EncodeResp, &bytes).expect("decode");
        assert_eq!(decoded, body);
    }
}

#[cfg(test)]
mod feedback_tests {
    use super::*;
    use crate::cbor::to_cbor_bytes;
    use crate::codec::opcode::Opcode;
    use crate::envelope::request::RequestBody;
    use crate::envelope::response::ResponseBody;
    use crate::error::ProtocolError;

    fn item(memory_id: WireMemoryId, verdict: FeedbackVerdictWire) -> MemoryFeedbackItem {
        MemoryFeedbackItem {
            memory_id,
            verdict,
            statement_id: None,
        }
    }

    fn items(count: usize) -> Vec<MemoryFeedbackItem> {
        (0..count)
            .map(|i| item(1000 + i as WireMemoryId, FeedbackVerdictWire::Used))
            .collect()
    }

    fn assert_request_refused(fields: &MemoryFeedbackRequestFields, needle: &str) {
        let bytes = to_cbor_bytes(fields);
        match RequestBody::decode(Opcode::MemoryFeedbackReq, &bytes) {
            Err(ProtocolError::MalformedPayload(message)) => {
                assert!(message.contains(needle), "{message}");
            }
            other => panic!("expected a refused frame, got {other:?}"),
        }
    }

    fn assert_response_refused(fields: &MemoryFeedbackResponseFields, needle: &str) {
        let bytes = to_cbor_bytes(fields);
        match ResponseBody::decode(Opcode::MemoryFeedbackResp, &bytes) {
            Err(ProtocolError::MalformedPayload(message)) => {
                assert!(message.contains(needle), "{message}");
            }
            other => panic!("expected a refused frame, got {other:?}"),
        }
    }

    fn request_fields(items: Vec<MemoryFeedbackItem>) -> MemoryFeedbackRequestFields {
        MemoryFeedbackRequestFields {
            recall_request_id: None,
            items,
            act_as: None,
        }
    }

    #[test]
    fn feedback_request_round_trips_every_verdict() {
        let request = MemoryFeedbackRequest::new(
            Some([9; 16]),
            vec![
                item(11, FeedbackVerdictWire::Used),
                item(12, FeedbackVerdictWire::NotUsed),
                MemoryFeedbackItem {
                    memory_id: 13,
                    verdict: FeedbackVerdictWire::Wrong,
                    statement_id: Some([3; 16]),
                },
            ],
            Some(ActAs {
                namespace: "acme".into(),
                space: "acme:u1".into(),
                subject: String::new(),
                grant: 0,
            }),
        )
        .expect("within bounds");
        let body = RequestBody::MemoryFeedback(request);
        assert_eq!(body.opcode(), Opcode::MemoryFeedbackReq);
        let decoded = RequestBody::decode(body.opcode(), &body.encode()).expect("decode");
        assert_eq!(decoded, body);
        assert_eq!(
            crate::envelope::request::act_as_of(&decoded).map(|a| a.namespace.as_str()),
            Some("acme")
        );
    }

    #[test]
    fn feedback_request_accepts_the_item_ceiling() {
        let request = MemoryFeedbackRequest::new(None, items(64), None).expect("64");
        let body = RequestBody::MemoryFeedback(request);
        let decoded = RequestBody::decode(body.opcode(), &body.encode()).expect("decode");
        assert_eq!(decoded, body);
    }

    #[test]
    fn feedback_request_refuses_no_items() {
        assert_eq!(
            MemoryFeedbackRequest::new(None, Vec::new(), None),
            Err(MemoryFeedbackBoundError::NoItems)
        );
        assert_request_refused(&request_fields(Vec::new()), "at least one memory");
    }

    #[test]
    fn feedback_request_refuses_items_over_the_ceiling() {
        assert_eq!(
            MemoryFeedbackRequest::new(None, items(65), None),
            Err(MemoryFeedbackBoundError::TooManyItems { count: 65 })
        );
        assert_request_refused(&request_fields(items(65)), "carries 65 entries");
    }

    #[test]
    fn feedback_request_refuses_a_memory_named_twice() {
        let mut twice = items(3);
        twice.push(item(1001, FeedbackVerdictWire::Wrong));
        assert_eq!(
            MemoryFeedbackRequest::new(None, twice.clone(), None),
            Err(MemoryFeedbackBoundError::DuplicateMemory { memory_id: 1001 })
        );
        assert_request_refused(&request_fields(twice), "more than once");
    }

    #[test]
    fn feedback_request_refuses_an_unknown_verdict() {
        #[derive(serde::Serialize)]
        struct RawItem {
            memory_id: WireMemoryId,
            verdict: u8,
        }
        #[derive(serde::Serialize)]
        struct RawRequest {
            items: Vec<RawItem>,
        }
        let frame = |verdict| {
            to_cbor_bytes(&RawRequest {
                items: vec![RawItem {
                    memory_id: 11,
                    verdict,
                }],
            })
        };
        let known = RequestBody::decode(Opcode::MemoryFeedbackReq, &frame(2)).expect("Wrong");
        let RequestBody::MemoryFeedback(known) = known else {
            panic!("expected a feedback body");
        };
        assert_eq!(known.items()[0].verdict, FeedbackVerdictWire::Wrong);
        assert!(matches!(
            RequestBody::decode(Opcode::MemoryFeedbackReq, &frame(3)),
            Err(ProtocolError::MalformedPayload(_))
        ));
    }

    #[test]
    fn feedback_response_round_trips() {
        let response =
            MemoryFeedbackResponse::new(2, vec![99], vec![[4; 16], [5; 16]], 1_700_000_000)
                .expect("within bounds");
        let body = ResponseBody::MemoryFeedback(response);
        assert_eq!(body.opcode(), Opcode::MemoryFeedbackResp);
        assert_eq!(body.is_final(), None);
        let decoded = ResponseBody::decode(body.opcode(), &body.encode()).expect("decode");
        assert_eq!(decoded, body);
    }

    #[test]
    fn feedback_response_refuses_more_outcomes_than_items() {
        assert_eq!(
            MemoryFeedbackResponse::new(64, vec![1], Vec::new(), 0),
            Err(MemoryFeedbackBoundError::TooManyOutcomes { count: 65 })
        );
        assert_response_refused(
            &MemoryFeedbackResponseFields {
                recorded: 64,
                unknown: vec![1],
                wrong_claims: Vec::new(),
                recorded_at_unix_nanos: 0,
            },
            "recorded plus unknown is 65",
        );
    }

    #[test]
    fn feedback_response_refuses_wrong_claims_over_the_ceiling() {
        let claims = vec![[4; 16]; 33];
        assert_eq!(
            MemoryFeedbackResponse::new(1, Vec::new(), claims.clone(), 0),
            Err(MemoryFeedbackBoundError::TooManyWrongClaims { count: 33 })
        );
        assert_response_refused(
            &MemoryFeedbackResponseFields {
                recorded: 1,
                unknown: Vec::new(),
                wrong_claims: claims,
                recorded_at_unix_nanos: 0,
            },
            "wrong_claims carries 33 claims",
        );
        assert!(MemoryFeedbackResponse::new(1, Vec::new(), vec![[4; 16]; 32], 0).is_ok());
    }
}
