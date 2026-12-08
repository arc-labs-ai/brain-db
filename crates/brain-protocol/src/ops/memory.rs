//! Cognitive-op requests: ENCODE / ENCODE_VECTOR_DIRECT / RECALL / PLAN /
//! REASON / FORGET.

use crate::envelope::request::{WireMemoryId, WireSessionId, WireUuid};
use crate::shared::enums::ClaimStateWire;
use crate::shared::primitives::{
    EdgeKindWire, ForgetMode, MemoryKindWire, ObservationInput, PlanState, PlanStrategy,
};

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

/// `ENCODE_REQ` body. Expresses client *intent* only: the text to
/// remember, where it belongs, and when its content happened. Brain's
/// write router decides everything mechanical — the memory kind,
/// salience, whether the write deduplicates against an existing row, and
/// which edges get wired — server-side. Clients do not (and cannot)
/// dictate that machinery; they say what to remember, not how to file it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeRequest {
    pub text: String,
    pub session_id: WireSessionId,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Client-supplied event time — when the memory's content actually
    /// happened, distinct from the server's write time (`created_at`).
    /// `None` when the client doesn't know it. Lets time-aware clients
    /// store the real timeline instead of cramming dates into the text.
    pub occurred_at_unix_nanos: Option<u64>,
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
    ///   derivation stages (auto-edge / temporal-edge / extractor / HyPE) run
    ///   in the background and flow through SUBSCRIBE; the response carries
    ///   `lsn` + `pending_stages` to follow them, and `trace` is `None`.
    /// - [`WaitMode::Derived`]: block until the async derivation completes,
    ///   then return a populated `trace: EncodeTrace` — the full per-stage
    ///   timeline plus every artifact the write produced (vector, record,
    ///   keyword terms, HyPE questions, entities / statements / relations /
    ///   graph). Bounded by the shard's trace drain window so a stalled worker
    ///   can't hang the call; stragglers are marked `Timeout` and still land
    ///   in `MEMORY_INSPECT` later.
    #[serde(default, skip_serializing_if = "WaitMode::is_ack")]
    pub wait: WaitMode,
    /// Opt out of content dedup and force a distinct memory. Default `false`:
    /// Brain dedupes text ENCODE on (space_id, session_id, BLAKE3(text)) — a
    /// repeat of byte-identical text returns the existing MemoryId
    /// (was_deduplicated = true) and writes nothing new. Set `true` when the
    /// same text is a genuinely distinct observation that must coexist (e.g. the
    /// same fact re-stated at a different occurred_at). Omitted on the wire in
    /// the default (dedup-on) case.
    #[serde(default, skip_serializing_if = "is_false")]
    pub allow_duplicates: bool,
}

/// `skip_serializing_if` predicate — omit `false` from the CBOR map so the
/// default (dedup-on) encode stays byte-minimal and wire-compatible.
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
pub struct EncodeVectorDirectRequest {
    /// Text that produced the vector. Stored verbatim (for tantivy +
    /// future re-embedding). May be empty when the upstream embedder
    /// is multi-modal — but the server still requires a stable
    /// identifier; pass an empty string and the content-hash dedup
    /// path becomes a vector-bytes hash instead.
    pub text: String,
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
    #[serde(with = "serde_bytes")]
    pub model_fingerprint: [u8; 16],
    pub session_id: WireSessionId,
    pub kind: MemoryKindWire,
    pub salience_hint: f32,
    pub edges: Vec<EdgeRequest>,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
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
pub struct EdgeRequest {
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    pub weight: f32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallRequest {
    pub cue_text: String,
    /// A subject named by the caller, as a name, to seed the graph lane.
    ///
    /// **Rank only.** It is resolved server-side through a name index, which
    /// can resolve to the wrong entity when two entities share a name, so it
    /// may raise a candidate and must never address a cell. Declaring the
    /// cell is [`Self::resolved_cell`], which carries the subject's id.
    /// Empty when the caller names no subject. The server never mines subjects
    /// from the cue.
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
    pub kind_filter: Option<Vec<MemoryKindWire>>,
    pub salience_floor: f32,
    pub include_edges: bool,
    /// When set, RECALL enables bounded memory-to-memory edge expansion
    /// seeded from direct ranked hits. When unset, the graph lane does not
    /// run. This does not request entity, statement, or relation enrichment.
    pub include_graph: bool,
    /// When set, each `MemoryResult` carries the memory's stored UTF-8
    /// text. Costs one batched read against the per-shard `texts`
    /// table. When unset, `MemoryResult.text` is the empty string.
    pub include_text: bool,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
    pub request_id: Option<WireUuid>,
    /// When set, RECALL reads against a snapshot that includes the
    /// txn's pending writes (read-your-writes).
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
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
    /// `PASSAGES`, which the response reports as not-declared rather than as
    /// an inference: the engine never derives a shape from the cue.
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
    #[serde(default)]
    pub claims_cursor: Vec<u8>,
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
pub struct ResolvedCell {
    /// The subject's resolved entity id. `[0; 16]` declares no subject,
    /// which leaves the cell unaddressed.
    #[serde(with = "serde_bytes")]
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
    /// claim-shaped, and the only shape with a bound. Available on request,
    /// and what an omitted `want` resolves to.
    Passages = 3,
    /// A shape this build cannot name reads as unknown; the request still
    /// decodes, so the engine refuses a want it does not know rather than
    /// failing the frame.
    #[serde(other)]
    Unknown = 255,
}

impl WantWire {
    /// Whether this want names a claim in a cell, and therefore requires a
    /// declared cell to be addressable at all.
    #[must_use]
    pub const fn needs_a_declared_cell(self) -> bool {
        matches!(self, Self::Singular | Self::Set)
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlanRequest {
    pub start: PlanState,
    pub goal: PlanState,
    pub budget: PlanBudget,
    pub strategy_hint: Option<PlanStrategy>,
    pub session_filter: Option<Vec<WireSessionId>>,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
    pub request_id: Option<WireUuid>,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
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
pub struct PlanBudget {
    pub max_steps: u32,
    pub max_wall_time_ms: u32,
    pub max_branches_explored: u32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReasonRequest {
    pub observation: ObservationInput,
    pub depth: u32,
    pub confidence_threshold: f32,
    pub session_filter: Option<Vec<WireSessionId>>,
    pub max_inferences: u32,
    pub budget_wall_time_ms: u32,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
    pub request_id: Option<WireUuid>,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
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
pub struct ForgetRequest {
    pub memory_id: WireMemoryId,
    pub mode: ForgetMode,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
    pub txn_id: Option<WireUuid>,
    /// Effective identity this forget runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

// ============================================================
// MEMORY_LIST — paginated enumeration read
// ============================================================

/// Sort axis for `MEMORY_LIST`. `Created` is the only axis backed by a
/// tenant-scoped index today; the others are declared here so the wire
/// shape is stable while their server-side index support lands.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum MemoryListSortWire {
    Created = 0,
    Salience = 1,
    Occurred = 2,
    LastAccessed = 3,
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

/// Which time field a `from`/`to` range filters on. `Created` is the
/// write time (indexed); `Occurred` is the client-supplied event time
/// (not indexed for memories yet).
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum MemoryListTimeAxisWire {
    Created = 0,
    /// Refused in v1.0: with no index on a memory's occurred_at, a range
    /// over it would be a full tenant scan.
    Occurred = 1,
}

/// `MEMORY_LIST` (0x0027) — a pure paginated enumeration of the caller's
/// `(namespace, space)` memories. This is not RECALL: there is no query,
/// no ranking, no relevance suppression. It walks the tenant timeline in
/// a stable order and returns a page plus an opaque keyset cursor.
///
/// The cursor is opaque and signed: it encodes the sort, direction, the
/// last key seen, and a signature over the active filters. Echoing a
/// cursor back after changing any filter or the sort is rejected
/// (`stale_cursor`), because the resumed page would otherwise belong to a
/// different result set.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryListRequest {
    /// Only `Created` is served in v1.0; every other order is refused,
    /// because the cursor is a keyset over the creation index.
    pub sort: MemoryListSortWire,
    pub dir: MemoryListDirWire,
    /// Page size, validated server-side to `1..=100`.
    pub limit: u32,
    /// Empty on the first page; otherwise the opaque `next_cursor` from a
    /// previous response.
    pub cursor: Vec<u8>,
    /// Empty = all kinds; otherwise only these memory kinds are returned.
    pub kinds: Vec<MemoryKindWire>,
    /// When false (the default), tombstoned memories are excluded; when
    /// true, both active and tombstoned rows are enumerated.
    pub include_tombstoned: bool,
    /// Which time field the `from`/`to` bounds apply to.
    pub time_axis: MemoryListTimeAxisWire,
    /// Inclusive lower time bound in unix-nanos; `0` = no lower bound.
    pub from_unix_nanos: u64,
    /// Inclusive upper time bound in unix-nanos; `0` = no upper bound.
    pub to_unix_nanos: u64,
    /// Inclusive salience floor in `[0, 1]`.
    pub salience_min: f32,
    /// Inclusive salience ceiling in `[0, 1]`.
    pub salience_max: f32,
    /// Substring/token filter over memory text; empty = no filter.
    /// Only the empty value is served in v1.0: a non-empty filter is
    /// refused rather than answered by scanning every text body. RECALL
    /// is the supported way to find memories by their content.
    pub text_contains: String,
    /// Effective identity this list runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity. The list is scoped to the effective
    /// `(namespace, space)`, so it enumerates only that tenant's memories.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// One memory in a `MEMORY_LIST` response batch. Carries the
/// enumeration-relevant fields plus relationship-handle counts so a UI
/// row can show link counts without a second call.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryListItem {
    pub memory_id: WireMemoryId,
    /// Owner space (16-byte storage key) the row belongs to.
    #[serde(with = "serde_bytes")]
    pub space_id: [u8; 16],
    /// Session (conversation) the memory was encoded under; `0` = default.
    pub session_id: WireSessionId,
    pub text: String,
    /// Raw memory-kind byte (0 = Episodic, 1 = Semantic, 2 = Consolidated).
    pub kind: u8,
    /// Lifecycle state byte (0 = active, 1 = tombstoned).
    pub state: u8,
    pub created_at_unix_nanos: u64,
    /// Client-supplied event time; `0` when the memory has none.
    pub occurred_at_unix_nanos: u64,
    pub last_accessed_at_unix_nanos: u64,
    /// Point-in-time salience — it decays, so callers must treat it as a
    /// snapshot, not a stored constant.
    pub salience: f32,
    pub access_count: u32,
    #[serde(with = "serde_bytes")]
    pub source_request_id: [u8; 16],
    pub statement_count: u32,
    pub entity_count: u32,
    pub relation_count: u32,
}

/// Response body for `MEMORY_LIST` (`0x00A7`). One frame carries a page
/// of items; a single frame with `is_final = true` is the whole page.
/// Empty `next_cursor` means the enumeration is exhausted; a non-empty
/// `next_cursor` is the opaque token to resume from.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryListResponseFrame {
    pub items: Vec<MemoryListItem>,
    /// Empty when exhausted; otherwise the keyset token to resume with.
    pub next_cursor: Vec<u8>,
    /// Cumulative count of items emitted across this stream so far.
    pub cumulative_count: u32,
    pub is_final: bool,
}

impl MemoryListResponseFrame {
    /// True for the final tail frame. Mirrors the body-side `is_final`
    /// signal used by the other streaming list responses.
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

/// `MEMORY_INSPECT_REQ` — fetch the durable write-artifact bundle for one
/// memory. Single-shot (not paginated): the reply carries the whole bundle.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryInspectRequest {
    pub memory_id: WireMemoryId,
    /// Effective identity for the read, on behalf of the connection principal.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `MEMORY_INSPECT_RESP` — the durable per-memory artifact bundle: what each
/// write stage produced (embedding vector, redb record, analyzed keyword terms,
/// write-time HyPE questions, the extracted knowledge graph), plus the memory
/// text. Reuses [`EncodeStageArtifact`] as the bundle shape so the live ENCODE
/// trace and the stored inspection view are one type.
///
/// There is no `found` flag. An id with no memory behind it — or one owned by
/// another `(namespace, space)`, which is deliberately indistinguishable — is
/// answered with `MemoryNotFound` in the `NotFound` category, as every sibling
/// read already does. It was the only `found`-style flag in the protocol, and
/// a client needing a second mechanism for one verb is what was wrong with it.
///
/// A memory that exists but whose bundle has not been written yet is still a
/// success, with an empty `artifact`. That is a different condition from the
/// memory being absent, and keeping the two apart is the point.
///
/// The edge view is bounded per direction, so a memory with an arbitrarily
/// large edge set is still inspectable; `edge_total_count`, when reported,
/// and `edges_truncated` tell the caller when the view is partial, and
/// `GRAPH_FETCH` enumerates the rest.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryInspectResponse {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub artifact: EncodeStageArtifact,
    /// Memory↔memory edges anchored at this memory, both directions.
    ///
    /// `artifact.graph` is NOT this: it is the knowledge graph the extractor
    /// produced at ENCODE time, so an edge asserted later with `LINK` never
    /// appears there. Without this field `LINK`/`UNLINK` were write-only over
    /// the wire — a client could assert an edge and had no operation that
    /// could read it back, in `MEMORY_INSPECT` or anywhere else.
    ///
    /// `#[serde(default)]` so a newer client decoding an older server's
    /// response gets an empty list rather than a decode error.
    #[serde(default)]
    pub edges: Vec<MemoryEdgeWire>,
    /// How many memory↔memory edges are anchored at this memory, both
    /// directions, counted before the per-direction cap is applied.
    /// `edges.len()` is smaller than this when the view was cut.
    ///
    /// This is an `Option` because an absent total and a total of zero are
    /// different claims — defaulting an absent total to `0` would tell a
    /// caller that the memory has no edges when the server simply did not
    /// say.
    #[serde(default)]
    pub edge_total_count: Option<u32>,
    /// True when `edges` carries only part of the set, because at least one
    /// direction holds more edges than this verb returns. A caller that needs
    /// the complete enumeration reads it from `GRAPH_FETCH`, which paginates;
    /// this verb is a single-shot diagnostic and answers with a bounded view
    /// plus the count it did not show.
    ///
    /// `false` is a safe default here in a way `0` is not for the count:
    /// silence about truncation means the view is whole, while silence about
    /// the number of edges does not mean there are zero edges.
    #[serde(default)]
    pub edges_truncated: bool,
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
    /// An edge direction this build cannot name reads as unknown; the
    /// surrounding inspection frame still decodes, so a peer one version
    /// ahead can describe a direction this build does not know.
    #[serde(other)]
    Unknown = 255,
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
        with = "crate::codec::cbor::opt_byte_array16",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub statement_id: Option<WireUuid>,
}

/// A feedback frame outside the bounds `MEMORY_FEEDBACK` accepts. A frame
/// that breaks one is refused whole, at construction and at decode.
#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum MemoryFeedbackBoundError {
    #[error("request_id must be nonzero")]
    NilRequestId,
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
/// returned. Idempotent on `request_id`: a repeat is answered from the first
/// application's receipt and counts once.
///
/// Holds 1..=[`MEMORY_FEEDBACK_MAX_ITEMS`] items, each naming a distinct
/// memory, under a nonzero `request_id`. [`MemoryFeedbackRequest::new`] and
/// the decoder refuse anything else.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(
    try_from = "MemoryFeedbackRequestFields",
    into = "MemoryFeedbackRequestFields"
)]
pub struct MemoryFeedbackRequest {
    request_id: WireUuid,
    recall_request_id: Option<WireUuid>,
    items: Vec<MemoryFeedbackItem>,
    act_as: Option<ActAs>,
}

impl MemoryFeedbackRequest {
    /// Build a feedback request, refusing a nil `request_id`, an empty or
    /// oversized `items`, and a memory named twice.
    pub fn new(
        request_id: WireUuid,
        recall_request_id: Option<WireUuid>,
        items: Vec<MemoryFeedbackItem>,
        act_as: Option<ActAs>,
    ) -> Result<Self, MemoryFeedbackBoundError> {
        if request_id == [0u8; 16] {
            return Err(MemoryFeedbackBoundError::NilRequestId);
        }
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
            request_id,
            recall_request_id,
            items,
            act_as,
        })
    }

    /// Idempotency key of this feedback.
    #[must_use]
    pub fn request_id(&self) -> WireUuid {
        self.request_id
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
struct MemoryFeedbackRequestFields {
    #[serde(with = "serde_bytes")]
    request_id: WireUuid,
    #[serde(
        with = "crate::codec::cbor::opt_byte_array16",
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
        Self::new(
            fields.request_id,
            fields.recall_request_id,
            fields.items,
            fields.act_as,
        )
    }
}

impl From<MemoryFeedbackRequest> for MemoryFeedbackRequestFields {
    fn from(request: MemoryFeedbackRequest) -> Self {
        Self {
            request_id: request.request_id,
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
    #[serde(with = "crate::codec::cbor::vec_byte_array16")]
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
pub struct EncodeResponse {
    pub memory_id: WireMemoryId,
    pub was_deduplicated: bool,
    pub salience: f32,
    pub auto_edges_added: u32,
    // ── Provenance + chaining (added by the v1 subscribe-replay PR) ──
    /// WAL LSN the encode was recorded at. `0` for the in-memory
    /// test path / no-schema deployments without a WAL sink.
    /// Production clients chain `encode → subscribe --start-lsn lsn+1`
    /// to follow downstream events from this point.
    pub lsn: u64,
    /// Space the row was attributed to. Echoes the connection's
    /// AUTH-time space so the client can verify routing.
    #[serde(with = "serde_bytes")]
    pub space_id: WireUuid,
    /// Context the row was filed under. Echoes the request's
    /// `session_id`.
    pub session_id: WireSessionId,
    /// Memory kind that was stored.
    pub kind: MemoryKindWire,
    /// Server unix-nanos at write time. Useful when client clock
    /// drifts vs the server.
    pub created_at_unix_nanos: u64,
    /// Outgoing edges that actually landed (the request may carry
    /// edges whose targets are missing — those are dropped silently;
    /// this count reflects the survivors).
    pub edges_out_count: u32,
    /// Embedding-model fingerprint stamped on the row. Lets the
    /// client detect when a model migration would change the vector.
    #[serde(with = "serde_bytes")]
    pub embedding_model_fp: [u8; 16],
    /// Background stages this write queued. Each entry will emit a
    /// `SubscriptionEvent` with `event_type == StageCompleted` once
    /// the corresponding worker commits its derived phases. Empty
    /// when the write triggered no background work (e.g. schemaless
    /// deployment with workers disabled, or a dedup hit).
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
}

/// Full synchronous write-analysis trace for one ENCODE, surfaced on the
/// response when the request opted in with `trace = true`. Two halves:
/// `stages` is the per-phase timeline (the synchronous validate / embed /
/// reserve / persist phases plus the async auto-edge / temporal-edge /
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
    /// `temporal_edge`, `extractor`).
    pub name: String,
    /// Terminal status of the phase.
    pub status: EncodeTraceStageStatus,
    /// Phase wall-time in microseconds. For an async stage this is the
    /// time from write-durable to the stage's `StageCompleted` event; `0`
    /// for a stage that timed out.
    pub latency_us: u64,
    /// Human-readable detail: for the sync phases a short summary (e.g.
    /// the embedding dimension), for an async stage the produced counts /
    /// audit status, and for a `Timeout`/`Failed` stage the reason.
    pub detail: String,
    /// The concrete data this stage produced — the embedding vector (`embed`),
    /// the redb metadata row (`persist`), the write-time HyPE questions, the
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
/// `persist` → `record`, the HyPE step → `hype_questions`, a text-index stage →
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
    /// Hypothetical questions the write-time HyPE step generated for this memory
    /// (the alternate phrasings it also embeds so recall can match a question).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hype_questions: Vec<String>,
    /// The analyzed keyword terms a text-index stage derived, per index field —
    /// the actual tokens tantivy will match on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyword_fields: Vec<EncodeStageKeywordField>,
    /// The knowledge-graph fragment this stage produced — the extractor stage
    /// carries the full entity/statement/relation nodes + edges it derived;
    /// an edge stage (`auto_edge` / `temporal_edge`) carries the linked
    /// memory endpoints as `"memory"`-kind nodes plus the `"similar_to"` /
    /// `"followed_by"` edges between them, with the real similarity / decay
    /// weight in `confidence`. All producers share this one field — merged
    /// additively so no producer's contribution clobbers another's (see
    /// `brain_ops::memory_artifact::merge_edge_links` and
    /// `merge_graph_from_committed`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<EncodeStageGraph>,
}

/// The redb metadata row a `persist` stage wrote — the durable record fields.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeStageRecord {
    pub memory_id: WireMemoryId,
    /// Memory kind discriminant (as stored).
    pub kind: u8,
    /// Salience the write assigned.
    pub salience: f32,
    /// Record (ingest) time, unix nanoseconds.
    pub created_at_unix_nanos: u64,
    /// Event time, when the caller supplied `occurred_at`; `0` otherwise.
    pub occurred_at_unix_nanos: u64,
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
    #[serde(with = "serde_bytes")]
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
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EncodeGraphEdge {
    /// Source node id (subject, or the `SimilarTo`/`FollowedBy` edge's
    /// `from` memory).
    #[serde(with = "serde_bytes")]
    pub source: [u8; 16],
    /// Target node id (object / relation target, or the `SimilarTo`/
    /// `FollowedBy` edge's `to` memory).
    #[serde(with = "serde_bytes")]
    pub target: [u8; 16],
    /// Predicate qname for `"statement"`/`"relation"` edges. For the
    /// `"similar_to"`/`"followed_by"` edge kinds (no schema predicate
    /// applies) this mirrors `kind` as a human-readable label.
    pub predicate: String,
    /// `"statement"` / `"relation"` (extractor-derived), or
    /// `"similar_to"` / `"followed_by"` (auto_edge / temporal_edge
    /// derived).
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
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub event_at_unix_nanos: Option<u64>,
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
    /// handler's bounded wait window. Its `StageCompleted` event will
    /// still arrive on SUBSCRIBE later.
    Timeout = 3,
    /// A trace phase status this build cannot name reads as unknown; the
    /// surrounding trace frame still decodes, so a peer one version ahead can
    /// report a status this build does not know.
    #[serde(other)]
    Unknown = 255,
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
    #[serde(with = "serde_bytes")]
    pub id: [u8; 16],
    /// The entity's rendered name; `None` when it is unnamed (no readable
    /// mention). A renderer that must print something chooses its own
    /// placeholder.
    pub name: Option<String>,
    /// Human-readable `"namespace:typename"` — `"brain:Person"` for a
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
    #[serde(with = "serde_bytes")]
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
    /// dateless statement costs nothing. Distinct from the memory's
    /// `occurred_at` (the message time) and from `created_at` (the
    /// record time).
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
    /// for the corpus. The only shape with a bound, and what an omitted
    /// `want` resolves to. An empty `PASSAGES` is a question the engine
    /// could not locate, which is a different answer from `EMPTY`.
    Passages = 5,
    /// A shape this build cannot name reads as unknown; the surrounding
    /// frame still decodes, so a peer one version ahead can report a shape
    /// this build does not know.
    #[serde(other)]
    Unknown = 255,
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
    /// A reason this build cannot name reads as unknown; the surrounding
    /// frame still decodes.
    #[serde(other)]
    Unknown = 255,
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
    /// A disposition this build cannot name reads as unknown; the
    /// surrounding frame still decodes.
    #[serde(other)]
    Unknown = 255,
}

impl Default for ShapeDispositionWire {
    /// A frame that says nothing about how its shape was reached declared
    /// nothing, which is the only reading that does not credit the engine
    /// with an inference it is forbidden to make.
    fn default() -> Self {
        Self::NotDeclared
    }
}

/// One claim in a shaped answer — the value the resolution ladder read out
/// of the cell, not a memory that mentions it.
///
/// The subject and predicate are not repeated here: every claim in one
/// answer comes from the one cell the frame echoes in `cell`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClaimView {
    /// The claim's statement id. This is the handle `STATEMENT_SUPERSEDE`,
    /// `STATEMENT_RETRACT`, `STATEMENT_VOID` and
    /// `STATEMENT_RESOLVE_CONFLICT` name, so a contested answer is
    /// addressable by the operation that closes it.
    #[serde(with = "serde_bytes")]
    pub statement_id: WireUuid,
    /// Rendered object — the entity's canonical name for an entity object,
    /// the formatted scalar for a literal.
    pub object_label: String,
    /// The object's entity id when the object IS an entity; `None` for a
    /// literal. `object_label` alone cannot answer "is this an entity?",
    /// and guessing from the label invents links for a literal whose text
    /// equals an entity's name.
    #[serde(default, with = "crate::codec::cbor::opt_byte_array16")]
    pub object_entity_id: Option<WireUuid>,
    /// The claim's stored state. `Contested` on every claim of a contested
    /// cell; `Current` on a `SINGULAR` or `SET` member.
    #[serde(default)]
    pub state: ClaimStateWire,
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
pub struct RecallResponseFrame {
    /// The shape of this answer. `PASSAGES` when absent from the wire.
    #[serde(default)]
    pub shape: AnswerShapeWire,
    /// Whether the shape was asked for, and whether the truth state
    /// displaced what was asked for.
    #[serde(default)]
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
    #[serde(default)]
    pub claims: Vec<ClaimView>,
    /// Keyset cursor for the next page of a `SET`'s claims. Empty when the
    /// page is the last one — and `SET` is complete, so an empty cursor
    /// means the caller has the whole cell.
    #[serde(default)]
    pub claims_next_cursor: Vec<u8>,
    /// Whether every memory the answer's claims cite is present in
    /// `memories`.
    ///
    /// False when a filter, `exclude`, the token budget, the diversity
    /// penalty or a declining lane removed a row the cell cites — *"this is
    /// true and I could not show you why"*. The shape never moves because of
    /// it. For `PASSAGES` the candidate set is itself the evidence, so any
    /// drop makes it false; for `SCALAR` the count runs over the complete
    /// filter set, so it is true; for `EMPTY` there is no claim and so
    /// nothing that could be missing, and it is true. A frame that does not
    /// carry it asserts nothing, which reads as false.
    #[serde(default)]
    pub evidence_complete: bool,
    /// The memories that evidence the answer. For `PASSAGES` these are the
    /// answer; for every claim shape they are its provenance.
    pub memories: Vec<MemoryResult>,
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
}

impl RecallResponseFrame {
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
pub struct RecallTrace {
    /// One entry per Semantic, Lexical, or Graph lane the plan invoked, in plan order.
    /// Graph appears only when `include_graph` is set.
    pub retrievers: Vec<RecallTraceRetriever>,
    /// Semantic read work, one entry per space in first-read order.
    #[serde(default)]
    pub space_reads: Vec<RecallTraceSpaceRead>,
    /// Survivor counts after each filter-chain step.
    pub filter_chain: RecallTraceFilterChain,
    /// The post-fusion reorder report. Always `Some` on a traced recall,
    /// including on a shard that loads no cross-encoder: that shard still
    /// reorders in this region, and this block is what accounts for it.
    pub rerank: Option<RecallTraceRerank>,
    /// End-to-end wall-time of the retrieval execution, in milliseconds.
    pub total_latency_ms: f64,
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
    /// receive. Always present on a traced recall; `gaps` empty is the same
    /// claim `evidence_complete = true` makes on the frame.
    pub resolution: RecallTraceResolution,
    /// What the cue cost to turn into vectors before any lane ran. Always
    /// present on a traced recall.
    pub embed: RecallTraceEmbed,
}

/// What one space's semantic read did during RECALL.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceSpaceRead {
    pub space: [u8; 16],
    /// Published frame counts when the space read began; absent if unavailable.
    pub tip: Option<RecallTraceSpaceTip>,
    pub coverage: RecallTraceCoverage,
    pub strategy: RecallTraceReadStrategy,
    /// Frame-scan counters are absent for graph walks without a scan report.
    pub frames_opened: Option<u64>,
    pub rows_scored: Option<u64>,
    pub rows_dropped_dead: Option<u64>,
    /// Hits across this space's reads, including repeated retrieval passes.
    pub hits: u64,
    /// Shared graph walks charge their elapsed time to every participating
    /// space; these latencies must not be summed across those spaces.
    pub latency_micros: u64,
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
    /// No coverage proof was available, or the peer reports an unfamiliar value.
    #[serde(other)]
    Unknown = 255,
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
    #[serde(other)]
    Unknown = 255,
}

/// The cue's embed stage in a traced RECALL.
///
/// The cue is embedded twice on a provider that treats the query and passage
/// sides differently, and once on a provider that does not. Both numbers are
/// wall-time around the embed call, so a provider-served embed includes its
/// network time.
///
/// Neither number says whether the embed was served from the shard's
/// embedding cache: the cache's hit counters sit on the caching dispatcher and
/// not on the `Dispatcher` surface the read path holds.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceEmbed {
    /// Wall-time of the cue-side embed, in milliseconds. This is the vector
    /// the graph lane's cue-relevance guard scores against.
    pub cue_latency_ms: f64,
    /// Wall-time of the query-side embed, in milliseconds — the vector the
    /// semantic lane probes with. `0.0` when `query_reused_cue` is set and no
    /// second embed was issued.
    pub query_latency_ms: f64,
    /// Whether the query side reused the cue's vector. True for a provider
    /// that embeds both sides alike, in which case one embed answers for both.
    pub query_reused_cue: bool,
}

/// What happened to the candidate order between the post-fusion capture
/// ([`RecallTraceRerank::after_order`]) and the rows resolution was handed.
///
/// Three stages reorder or remove rows in this region: the cue-relevance guard
/// demotes graph-only candidates to the tail, the projector maps each fused
/// item to the memory it answers with, and the caller's own space takes
/// precedence over the namespace's knowledge space. A row in
/// `order_into_resolution` that is absent from `after_order` was reached
/// through a statement hit; a row in `after_order` that is absent here was
/// removed, and `projector_dropped` or [`RecallTraceResolution::gaps`] names
/// by what.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceAssembly {
    /// Graph-reached memories that no direct lane found, ranked after direct
    /// hits. A demoted candidate may still be returned.
    pub graph_only_demoted: Vec<WireMemoryId>,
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
    #[serde(with = "serde_bytes")]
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
    /// A drop cause this build cannot name reads as unknown; the surrounding
    /// trace still decodes, so a peer one version ahead can report a cause
    /// this build does not know.
    #[serde(other)]
    Unknown = 255,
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
    /// An outcome this build cannot name reads as unknown; the surrounding
    /// trace still decodes, so a peer one version ahead can report an outcome
    /// this build does not know.
    #[serde(other)]
    Unknown = 255,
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
    /// A drop reason this build cannot name reads as unknown; the surrounding
    /// trace still decodes, so a peer one version ahead can report a reason
    /// this build does not know.
    #[serde(other)]
    Unknown = 255,
}

/// One row the answer cites that the caller did not receive.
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
/// `evidence_complete` on the frame says THAT the answer is short of what it
/// cites; `gaps` says which rows and which stage took each one.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceResolution {
    /// How the requested shape fared against the truth state.
    pub outcome: RecallTraceResolutionOutcome,
    /// What the answer cites and the caller did not receive. Empty exactly
    /// when the frame reports `evidence_complete = true`.
    pub gaps: Vec<RecallTraceGap>,
}

/// What one retriever lane did during a traced RECALL.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceRetriever {
    /// Semantic, Lexical, or Graph. Graph appears only when `include_graph` is set.
    pub name: RetrieverNameWire,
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
    /// A candidate kind this build cannot name reads as unknown; the
    /// surrounding trace frame still decodes, so a peer one version ahead can
    /// report a kind this build does not know.
    #[serde(other)]
    Unknown = 255,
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
    /// A human-readable label for the item — the memory text, entity name, or a
    /// rendered statement/relation. Full-detail mode only; truncated server-side.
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
    /// A retriever status this build cannot name reads as unknown; the
    /// surrounding recall trace still decodes, so a peer one version ahead can
    /// report a status this build does not know.
    #[serde(other)]
    Unknown = 255,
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
    /// A ranked item kind this build cannot name reads as unknown; the
    /// surrounding trace still decodes, so a peer one version ahead can report
    /// a kind this build does not know.
    #[serde(other)]
    Unknown = 255,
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

/// Filter-chain survivor counts after each step, mirroring the pipeline's
/// internal `FilterChainStats`. Each field is the number of candidates that
/// survived that step; `before` is the pre-filter fused count.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecallTraceFilterChain {
    pub before: u32,
    pub after_type: u32,
    pub after_temporal: u32,
    pub after_confidence: u32,
    pub after_tombstone: u32,
    pub after_supersession: u32,
    pub after_as_of: u32,
    pub after_limit: u32,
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

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryResult {
    pub memory_id: WireMemoryId,
    pub text: String,
    pub similarity_score: f32,
    pub confidence: f32,
    pub salience: f32,
    pub kind: MemoryKindWire,
    /// Space that owns this memory row — always the calling key's own
    /// space, since recall is isolated to the caller. Echoed for
    /// provenance / routing verification.
    #[serde(with = "serde_bytes")]
    pub space_id: WireUuid,
    pub session_id: WireSessionId,
    pub created_at_unix_nanos: u64,
    pub last_accessed_at_unix_nanos: u64,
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
    // ── Memory provenance + decay signals (v1 expansion) ──
    /// Salience the row was first written with. Together with
    /// `salience` this shows how much decay has happened.
    pub salience_initial: f32,
    /// How many times this memory has been accessed (RECALL hits +
    /// explicit gets). Hotness signal — clients can sort by it for
    /// a recency-vs-popularity tradeoff.
    pub access_count: u32,
    /// WAL LSN this row was written at — derived from
    /// `MemoryMetadata.created_at_unix_nanos` + the shard's
    /// next_lsn watermark. `0` for no-schema deployments that
    /// never wired a WAL sink. Lets the client say "subscribe from
    /// the moment this memory was written."
    pub lsn: u64,
    /// Status flags, copied verbatim from the memory row's stored flags
    /// (`brain_metadata::tables::memory::flags`): `ACTIVE = 0x1`,
    /// `HARD_FORGOTTEN = 0x2`, `PINNED = 0x4`, `STALE = 0x8`. Bits
    /// `4..=31` are reserved and always clear.
    ///
    /// Only `ACTIVE` and `HARD_FORGOTTEN` are set by any writer, so a
    /// client sees `PINNED` and `STALE` clear on every row. Whether a
    /// row is a consolidation summary is carried by
    /// `consolidated_at_unix_nanos`, not by a flag bit.
    pub flags: u32,
    /// `Some(t)` when this row was produced by a consolidation
    /// worker (and is therefore a summary, not a raw memory).
    /// `None` for ordinary ENCODE-produced rows.
    pub consolidated_at_unix_nanos: Option<u64>,
    /// Client-supplied event time (when the memory's content happened),
    /// echoed from `EncodeRequest.occurred_at_unix_nanos`. `None` when the
    /// client didn't supply one. Distinct from `created_at` (write time).
    pub occurred_at_unix_nanos: Option<u64>,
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
    #[serde(with = "serde_bytes")]
    pub id: [u8; 16],
    /// The entity's rendered name; `None` when it is unnamed (no readable
    /// mention). A renderer that must print something chooses its own
    /// placeholder.
    pub name: Option<String>,
    /// Human-readable `"namespace:typename"` — `"brain:Person"` for a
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
    #[serde(with = "serde_bytes")]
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
    ///
    /// [`Self::object_label`] alone cannot answer "is this an entity?" — it
    /// stringifies both cases — so a consumer had to guess by matching the
    /// label against known entity names. That guess is wrong exactly when a
    /// literal's text happens to equal an entity's name: a stored
    /// `clone_status = "trello-clone-v7"` text value was drawn as an edge
    /// pointing at the `trello-clone-v7` entity, inventing a
    /// self-referential link the store never held. It also picked
    /// arbitrarily between two entities sharing a canonical name.
    ///
    /// Optional on the wire so an older peer that omits it still decodes;
    /// absent means "no entity object", which is the safe reading.
    #[serde(default, with = "crate::codec::cbor::opt_byte_array16")]
    pub object_entity_id: Option<[u8; 16]>,
    pub confidence: f32,
    /// When the statement's EVENT happened, in unix nanos — the reified
    /// Time slot of an Event-kind statement. `None` for a statement with
    /// no event time, and then omitted from the wire map. Distinct from
    /// the recalled memory's `occurred_at_unix_nanos` (the message time).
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
    /// A plan traversal direction this build cannot name reads as unknown; the
    /// surrounding plan trace still decodes, so a peer one version ahead can
    /// report a direction this build does not know.
    #[serde(other)]
    Unknown = 255,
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
}

// ============================================================
// Request payloads (link)
// ============================================================

/// — `LINK_REQ` body. Creates an edge between two memories.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LinkRequest {
    pub source: WireMemoryId,
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    /// `[0, 1]` for most kinds; `[-1, 1]` for `Contradicts`.
    pub weight: f32,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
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
pub struct UnlinkRequest {
    pub source: WireMemoryId,
    pub target: WireMemoryId,
    pub kind: EdgeKindWire,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    #[serde(with = "crate::codec::cbor::opt_byte_array16")]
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

    fn sample_request() -> MemoryListRequest {
        MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Desc,
            limit: 50,
            cursor: vec![1, 2, 3, 4],
            kinds: vec![MemoryKindWire::Episodic, MemoryKindWire::Semantic],
            include_tombstoned: true,
            time_axis: MemoryListTimeAxisWire::Created,
            from_unix_nanos: 1_700_000_000_000_000_000,
            to_unix_nanos: 1_710_000_000_000_000_000,
            salience_min: 0.1,
            salience_max: 0.9,
            text_contains: String::new(),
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
                memory_id: u128::from_be_bytes([0x11; 16]),
                space_id: [0x33; 16],
                session_id: 0,
                text: "the sky is blue".into(),
                kind: 0,
                state: 0,
                created_at_unix_nanos: 1_700_000_000_000_000_000,
                occurred_at_unix_nanos: 0,
                last_accessed_at_unix_nanos: 1_700_000_001_000_000_000,
                salience: 0.5,
                access_count: 3,
                source_request_id: [0x22; 16],
                statement_count: 0,
                entity_count: 0,
                relation_count: 0,
            }],
            next_cursor: vec![9, 8, 7],
            cumulative_count: 1,
            is_final: true,
        };
        let body = ResponseBody::MemoryList(frame);
        let bytes = body.encode();
        let decoded = ResponseBody::decode(Opcode::MemoryListResp, &bytes).expect("decode");
        assert_eq!(decoded, body);
        assert_eq!(body.is_final(), Some(true));
    }

    #[test]
    fn empty_page_round_trips() {
        let frame = MemoryListResponseFrame {
            items: Vec::new(),
            next_cursor: Vec::new(),
            cumulative_count: 0,
            is_final: true,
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
    fn recall_space_read_round_trips_through_the_wire_codec() {
        use crate::codec::cbor::{from_cbor_bytes, to_cbor_bytes};
        let read = RecallTraceSpaceRead {
            space: [7; 16],
            tip: Some(RecallTraceSpaceTip {
                frames: 2,
                rows: 300,
            }),
            coverage: RecallTraceCoverage::Behind,
            strategy: RecallTraceReadStrategy::Rescore,
            frames_opened: Some(2),
            rows_scored: Some(298),
            rows_dropped_dead: Some(2),
            hits: 3,
            latency_micros: 80,
        };
        assert_eq!(
            from_cbor_bytes::<RecallTraceSpaceRead>(&to_cbor_bytes(&read)).unwrap(),
            read
        );
        assert_eq!(to_cbor_bytes(&RecallTraceCoverage::Behind), vec![2]);
        assert_eq!(to_cbor_bytes(&RecallTraceReadStrategy::Rescore), vec![0]);
        assert_eq!(
            from_cbor_bytes::<RecallTraceCoverage>(&[24, 42]).unwrap(),
            RecallTraceCoverage::Unknown
        );
        assert_eq!(
            from_cbor_bytes::<RecallTraceReadStrategy>(&[24, 42]).unwrap(),
            RecallTraceReadStrategy::Unknown
        );
    }

    /// An older server can omit the edge view entirely, and a newer client
    /// must still receive the memory and artifact rather than lose the whole
    /// response to a missing optional view.
    #[test]
    fn memory_inspect_response_accepts_older_server_shape() {
        use crate::codec::opcode::Opcode;
        use crate::envelope::response::ResponseBody;

        #[derive(serde::Serialize)]
        struct OlderMemoryInspectResponse {
            memory_id: WireMemoryId,
            text: String,
            artifact: EncodeStageArtifact,
        }

        let older = OlderMemoryInspectResponse {
            memory_id: 9,
            text: "older response".into(),
            artifact: EncodeStageArtifact::default(),
        };
        let bytes = crate::codec::cbor::to_cbor_bytes(&older);
        let decoded = ResponseBody::decode(Opcode::MemoryInspectResp, &bytes)
            .expect("a missing edge key must not cost the caller the whole response");

        match decoded {
            ResponseBody::MemoryInspect(response) => {
                assert!(response.edges.is_empty());
                assert_eq!(
                    response.edge_total_count, None,
                    "an unreported total must not read as zero edges"
                );
                assert!(!response.edges_truncated);
            }
            other => panic!("wrong response variant: {other:?}"),
        }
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
            vector: vector.clone(),
            model_fingerprint: [0xAB; 16],
            session_id: 9,
            kind: MemoryKindWire::Semantic,
            salience_hint: 0.5,
            edges: vec![],
            request_id: [3u8; 16],
            txn_id: None,
            deduplicate: false,
            act_as: None,
        };

        // Same struct, different vector. Because `vector` is skipped from
        // CBOR, the two CBOR prefixes must be byte-identical — this is
        // what proves the floats are not double-encoded into the map.
        let mut req_other = req.clone();
        req_other.vector = vec![9.0; 32];
        let cbor_a = crate::codec::cbor::to_cbor_bytes(&req);
        let cbor_b = crate::codec::cbor::to_cbor_bytes(&req_other);
        assert_eq!(
            cbor_a, cbor_b,
            "CBOR prefix must be invariant to vector contents (single-encode)"
        );

        // The raw little-endian f32 trailer bytes must NOT appear inside
        // the CBOR section.
        let raw = crate::codec::cbor::f32_slice_to_le_bytes(&vector);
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
            request_id: [7u8; 16],
            txn_id: None,
            occurred_at_unix_nanos: None,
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
            created_at_unix_nanos: 1,
            edges_out_count: 0,
            embedding_model_fp: [0u8; 16],
            pending_stages: vec![StageKind::Extractor],
            has_active_schema: true,
            trace: Some(trace),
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
    use crate::codec::cbor::to_cbor_bytes;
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
            request_id: [7; 16],
            recall_request_id: None,
            items,
            act_as: None,
        }
    }

    #[test]
    fn feedback_request_round_trips_every_verdict() {
        let request = MemoryFeedbackRequest::new(
            [7; 16],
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
        let request = MemoryFeedbackRequest::new([7; 16], None, items(64), None).expect("64");
        let body = RequestBody::MemoryFeedback(request);
        let decoded = RequestBody::decode(body.opcode(), &body.encode()).expect("decode");
        assert_eq!(decoded, body);
    }

    #[test]
    fn feedback_request_refuses_nil_request_id() {
        assert_eq!(
            MemoryFeedbackRequest::new([0; 16], None, items(1), None),
            Err(MemoryFeedbackBoundError::NilRequestId)
        );
        let mut fields = request_fields(items(1));
        fields.request_id = [0; 16];
        assert_request_refused(&fields, "request_id must be nonzero");
    }

    #[test]
    fn feedback_request_refuses_no_items() {
        assert_eq!(
            MemoryFeedbackRequest::new([7; 16], None, Vec::new(), None),
            Err(MemoryFeedbackBoundError::NoItems)
        );
        assert_request_refused(&request_fields(Vec::new()), "at least one memory");
    }

    #[test]
    fn feedback_request_refuses_items_over_the_ceiling() {
        assert_eq!(
            MemoryFeedbackRequest::new([7; 16], None, items(65), None),
            Err(MemoryFeedbackBoundError::TooManyItems { count: 65 })
        );
        assert_request_refused(&request_fields(items(65)), "carries 65 entries");
    }

    #[test]
    fn feedback_request_refuses_a_memory_named_twice() {
        let mut twice = items(3);
        twice.push(item(1001, FeedbackVerdictWire::Wrong));
        assert_eq!(
            MemoryFeedbackRequest::new([7; 16], None, twice.clone(), None),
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
            #[serde(with = "serde_bytes")]
            request_id: WireUuid,
            items: Vec<RawItem>,
        }
        let frame = |verdict| {
            to_cbor_bytes(&RawRequest {
                request_id: [7; 16],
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
