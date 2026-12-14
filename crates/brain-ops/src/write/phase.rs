//! `Phase` — the irreducible mutation Brain's database supports.
//!
//! A [`Phase`] is the verb. Combine several into a [`super::Write`] and
//! the writer applies them all against one `WriteTransaction`. Each
//! phase maps to a WAL payload (`writer::wal_map::phase_to_wal_payload`)
//! so live writes and crash recovery share one apply path. The entity,
//! statement, schema and registry phases ride `WalPayload::PhaseBody`,
//! whose body is rkyv-encoded.
//!
//! Design rules:
//! - **Pre-allocated ids**: every id field travels inside the phase.
//!   Apply functions never call `Uuid::now_v7()` or the slot allocator.
//! - **Timestamps inside**: `created_at` / `at` / `valid_from` come
//!   from the handler that built the phase. Apply functions don't
//!   read the clock.
//! - **No external IO inside apply**: no embedder calls, no HNSW knn,
//!   no LLM, no network. Strategies (the things that compute derived
//!   phases) do that ahead of submit; apply functions only mutate redb.

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::SourceContext;
use brain_core::{EdgeKindRef, MemoryId, MemoryKind, NodeRef, Salience, SessionId, TrustTier};
use brain_core::{
    Entity, EntityAttributes, EntityId, EntityTypeId, EvidenceEntry, EvidenceOverflowId,
    ExtractorId, MergeId, PredicateId, Relation, RelationId, RelationTypeId, Statement,
    StatementId, StatementKind, StatementObject, SubjectRef,
};
use brain_embed::VECTOR_DIM;
use brain_metadata::tables::entity_mention::SubjectId;
use brain_metadata::tables::memory::MemorySubject;

// ---------------------------------------------------------------------------
// Phase
// ---------------------------------------------------------------------------

/// One irreducible mutation — the database's grammar.
///
/// The variants are NOT classified by layer. `Link` writes the same edge
/// table whether `from` and `to` are memories, entities, or statements;
/// `Tombstone` is polymorphic over its target via [`TombstoneTarget`];
/// `Supersede` is polymorphic via [`SupersedeTarget`]. The redb-row
/// dispatch lives inside the apply function, not in the phase enum.
///
/// Ownership: every field is owned (no borrows). A `Phase` crosses the
/// writer's queue, possibly the WAL, possibly recovery — borrowing would
/// pin the value to one task lifetime.
#[derive(Clone, Debug, PartialEq)]
pub enum Phase {
    /// Insert or fully-replace a memory row. Carries the pre-allocated
    /// `MemoryId` (with namespace, slot, and version already packed),
    /// the encoded text, the embedding vector, and all per-memory
    /// metadata. Wire-level `Encode` produces one of these per request.
    UpsertMemory {
        /// Provenance of the utterance, including its optional created_at.
        source_context: Option<SourceContext>,
        id: MemoryId,
        text: String,
        vector: Box<[f32; VECTOR_DIM]>,
        kind: MemoryKind,
        salience: Salience,
        session_id: SessionId,
        /// The subject whose content this memory is (§3c) — the identity
        /// whose data key every mention derived from it is sealed under,
        /// and whose erasure reaches them.
        ///
        /// `None` names no contributing end user, which is what a write whose
        /// `act_as` selector named none leaves — a delegation that names an
        /// end user files the memory under it. Such a memory is stored,
        /// because a channel that
        /// recorded what was said has observed something; its typed-graph
        /// half is refused, because there is no identity to seal a mention
        /// under and a stand-in would put every end user's names on one.
        subject: Option<MemorySubject>,
        /// Provenance tier of this memory's content (§12a), from the
        /// credential and the path and never from a request field. Every
        /// claim extracted from the memory takes the `MIN` over it.
        tier: TrustTier,
        /// Unix nanoseconds assigned by the write owner at memory acceptance.
        ingested_at: u64,
        /// Slot in the per-shard memory arena.
        arena_slot: u64,
        /// Embedding-model fingerprint stamped on the stored row. The
        /// handler pulls this from the dispatcher that produced the
        /// vector.
        embedding_model_fp: [u8; 16],
        /// BLAKE3 of the canonical UTF-8 text. `Some` only when
        /// `deduplicate=true` — controls whether a row gets stamped
        /// into FINGERPRINTS_TABLE for content-hash dedup.
        content_hash: Option<[u8; 32]>,
        /// `true` ⇒ consult FINGERPRINTS_TABLE before write and
        /// re-use any matching MemoryId. `false`
        /// skips the dedup index entirely.
        deduplicate: bool,
    },

    /// Insert or update an entity row.
    /// Create an entity and record the mention that names it.
    ///
    /// The identity row carries the name tag; the spelling itself is sealed
    /// onto a mention under the key `subject` names. There is no
    /// `normalized` field: the row holds no name to normalise, and the
    /// tag's preimage is normalised inside `entity_put`. There is no
    /// `aliases` field either — every spelling is a mention of its own,
    /// and the WAL body a replay re-decides from carries exactly one.
    UpsertEntity {
        id: EntityId,
        ty: EntityTypeId,
        /// The subject whose assertion names this entity, and the one key
        /// that opens the spelling.
        ///
        /// `None` for an entity in the namespace's reserved knowledge
        /// space: the name is the tenant's, so it seals under the
        /// space-level payload key and no subject erasure reaches it.
        /// Filing it under the writing credential's own subject would let
        /// that one end user's erasure take the name every space in the
        /// namespace reads.
        subject: Option<SubjectId>,
        /// First-mention session provenance for a fresh entity (session
        /// is a grouping column, never part of the isolation prefix;
        /// entity identity is session-agnostic and a later mention never
        /// overwrites it).
        session: SessionId,
        canonical: String,
        attributes: EntityAttributes,
        created_at_unix_nanos: u64,
    },

    /// Create a fresh statement row. Supersession of an existing
    /// statement uses [`Phase::Supersede`] + this phase together (the
    /// `Write` lists both, in order: supersede first, then upsert new).
    ///
    /// `predicate` is authoritative when `predicate_intern_hint` is
    /// `None`. When the hint is `Some`, the handler is in the schemaless
    /// path and didn't pre-intern the predicate; apply runs
    /// `predicate_intern_or_get` inside the same wtxn (folding what used
    /// to be a separate fsync-amplifying micro-commit). The hint also
    /// triggers stamping `IMPLICIT_PREDICATE` on the resulting row.
    UpsertStatement {
        id: StatementId,
        kind: StatementKind,
        /// The per-utterance session this statement belongs to (grouping
        /// column, never part of the isolation prefix).
        session: SessionId,
        subject: SubjectRef,
        predicate: PredicateId,
        object: StatementObject,
        /// Whether the claim affirms its object or denies it. Stored,
        /// never inferred from the text, and carried on the phase because
        /// replay must re-decide rung 0 from the record.
        polarity: brain_core::Polarity,
        /// The tier the claim is written at — the computed tier, after a
        /// writer's declaration has been capped by what its credential
        /// allows (§12a). Rung 1 of the ladder reads it.
        tier: brain_core::TrustTier,
        /// The channel the claim was written through. Rung 3 asks only
        /// whether two claims in one cell share it.
        writer: brain_core::WriterChannel,
        /// The end user whose memory asserted the claim. `None` when the
        /// write names no contributing end user.
        asserted_by: Option<brain_core::SubjectId>,
        confidence: f32,
        evidence: EvidenceRefPhase,
        /// Validity window start (inclusive). `None` = no lower bound, which
        /// a read takes as `extracted_at`.
        valid_from_unix_nanos: Option<u64>,
        /// Validity window end (exclusive). `None` = open-ended.
        ///
        /// On the phase because **I3** requires it: §6c rung 3 and the
        /// overlap test both read it, so replay re-decides from the record and
        /// never from live state. Without it every claim stores open-ended, a
        /// lapsed lease is unrepresentable, and no read can decline a claim
        /// for time.
        valid_to_unix_nanos: Option<u64>,
        extractor: ExtractorId,
        extracted_at_unix_nanos: u64,
        schema_version: u32,
        /// Schemaless-path intern hint. `Some((namespace, name))` means
        /// "apply: resolve the predicate inside this wtxn and stamp the
        /// row IMPLICIT_PREDICATE." `None` is the strict / already-
        /// interned path — apply uses `predicate` as-is.
        predicate_intern_hint: Option<(String, String)>,
    },

    /// Create or supersede a typed relation row.
    ///
    /// `ty` is authoritative when `relation_type_intern_hint` is `None`.
    /// When the hint is `Some`, the handler is in the schemaless path
    /// and didn't pre-intern the relation type; apply runs
    /// `relation_type_intern_or_get` inside the same wtxn (folding what
    /// used to be a separate fsync-amplifying micro-commit).
    UpsertRelation {
        id: RelationId,
        ty: RelationTypeId,
        /// The subject whose memory asserted this edge, when the write
        /// names one. A relation row belongs to that subject and its
        /// properties are sealed under that subject's data key, so `None`
        /// stores the edge and **refuses** the properties: a property blob
        /// with no subject has no key an erasure could destroy.
        subject: Option<SubjectId>,
        /// The per-utterance session this relation belongs to (grouping
        /// column, never part of the isolation prefix).
        session: SessionId,
        from: EntityId,
        to: EntityId,
        polarity: Polarity,
        modality: Modality,
        confidence: f32,
        evidence_memories: Vec<MemoryId>,
        is_symmetric: bool,
        extractor: ExtractorId,
        extracted_at_unix_nanos: u64,
        /// Opaque rkyv-encoded relation properties; `Vec::new()` for
        /// extractor-derived relations and any caller that didn't
        /// supply properties.
        properties_blob: Vec<u8>,
        /// Validity window start (inclusive). `None` = no lower bound.
        valid_from_unix_nanos: Option<u64>,
        /// Validity window end (exclusive). `None` = open-ended.
        valid_to_unix_nanos: Option<u64>,
        /// Schemaless-path intern hint. `Some((namespace, name))` means
        /// "apply: resolve the relation_type inside this wtxn." `None`
        /// is the strict / already-interned path — apply uses `ty`
        /// as-is.
        relation_type_intern_hint: Option<(String, String)>,
    },

    /// Apply a schema upload — interns predicates / relation-types /
    /// entity-types, writes the schema row, flips the schema gate in
    /// the same txn.
    UpsertSchema {
        namespace: String,
        version: u32,
        /// The scope the declarations land at:
        /// `brain_metadata::tables::scope::SPACE_BASE` (all-zero) for
        /// the tenant's namespace-wide schema, a real space for an overlay
        /// only that space resolves.
        ///
        /// Carried on the phase rather than taken from `Write.space_id`
        /// because the two answer different questions. `Write.space_id` is
        /// *who is writing* — set on nearly every request, since that is
        /// how a tenant addresses its own data. This is *where the
        /// declaration belongs*, which the caller has to ask for: deriving
        /// it from the writer's space would turn every ordinary namespace
        /// upload into a per-space overlay invisible to the tenant's other
        /// spaces.
        ///
        /// It also has to be on the phase for replay to be correct. The WAL
        /// body is built from this field, and recovery re-applies at the
        /// space it finds there — so the scope must be recorded by the
        /// write that chose it, never re-derived at replay time.
        space: [u8; 16],
        /// Opaque rkyv-encoded schema blob (parsed validation already
        /// happened in the handler).
        blob: Vec<u8>,
        declared_predicates: Vec<String>,
        declared_relation_types: Vec<String>,
        declared_entity_types: Vec<String>,
        created_at_unix_nanos: u64,
        /// REPLACE mode: drop *all* declared predicates / relation types /
        /// extractors in the namespace before the (additive) upload. `false`
        /// for plain UPLOAD and targeted DROP.
        replace_all: bool,
        /// DROP mode: specific declared targets to remove before the upload,
        /// as `(kind, local_name)` where `kind` matches
        /// `brain_protocol::schema_drop_target` (0 = predicate,
        /// 1 = relation_type). Empty for UPLOAD and REPLACE.
        drops: Vec<(u8, String)>,
    },

    /// Write one edge row (forward + auto-mirror for symmetric kinds).
    /// Used by both explicit `LINK` and every derivation strategy.
    Link {
        from: NodeRef,
        to: NodeRef,
        kind: EdgeKindRef,
        weight: f32,
        /// `EdgeOrigin` byte (0=EXPLICIT, 1=AUTO_DERIVED).
        origin: u8,
        /// `derived_by` byte (CLIENT/CONSOLIDATION/SIMILARITY/TEMPORAL/CAUSAL/...).
        derived_by: u8,
        /// Edge disambiguator (zero for builtin substrate kinds; non-zero
        /// when the same (from, kind, to) tuple can appear multiple
        /// times — e.g. typed relations).
        disambiguator: [u8; 16],
        created_at_unix_nanos: u64,
    },

    /// Remove one edge row (forward + auto-mirror).
    Unlink {
        from: NodeRef,
        to: NodeRef,
        kind: EdgeKindRef,
        disambiguator: [u8; 16],
    },

    /// Tombstone any row that supports tombstoning. Polymorphic over
    /// the target type — the apply function dispatches inside.
    Tombstone {
        target: TombstoneTarget,
        reason: u8,
        at_unix_nanos: u64,
    },

    /// Supersede a versioned row by another. Statements and relations
    /// support this; memories don't (memories use Tombstone + a new
    /// UpsertMemory to "replace").
    Supersede {
        target: SupersedeTarget,
        replacement: SupersedeReplacement,
        /// The subject whose memory asserted this edge, when the write
        /// names one. A relation row belongs to that subject and its
        /// properties are sealed under that subject's data key, so `None`
        /// stores the edge and **refuses** the properties: a property blob
        /// with no subject has no key an erasure could destroy.
        subject: Option<SubjectId>,
        at_unix_nanos: u64,
    },

    /// Mutate a memory's kind classification. No production submitter:
    /// reclassification is an admin concern and no operation
    /// reclassifies a memory.
    UpdateKind { id: MemoryId, new_kind: MemoryKind },

    /// Move a memory to another session, re-keying its timeline index
    /// entry. No production submitter: no operation moves a memory
    /// between sessions.
    UpdateSession {
        id: MemoryId,
        new_session_id: SessionId,
    },

    /// Full-row replace of an existing entity. Carries the post-edit
    /// state; apply re-reads the current row to preserve immutable
    /// fields (id, entity_type, created_at) and applies the replacement
    /// under the wtxn.
    /// Record one more mention of an existing entity.
    ///
    /// An update to an entity's name or attributes is a subject saying
    /// something about it, so it is a mention and nothing else — there is
    /// no row state to overwrite, because the row holds no name. A spelling
    /// that normalises away from the entity's identity tag becomes an alias
    /// tag, so the entity answers to both from then on.
    UpdateEntity {
        id: EntityId,
        /// The subject whose assertion this is, or `None` for an entity in
        /// the namespace's reserved knowledge space, whose spellings are
        /// the tenant's and seal under the space-level payload key.
        subject: Option<SubjectId>,
        session: SessionId,
        /// The name exactly as this subject spells it.
        spelling: String,
        attributes_blob: Vec<u8>,
        at_unix_nanos: u64,
    },

    /// Promote one subject's spelling to the entity's identity tag. The old
    /// tag becomes an alias tag, so the old spelling still resolves.
    RenameEntity {
        id: EntityId,
        /// The subject whose spelling becomes the identity, or `None` for
        /// an entity in the namespace's reserved knowledge space, whose
        /// spellings are the tenant's.
        subject: Option<SubjectId>,
        session: SessionId,
        new_spelling: String,
        at_unix_nanos: u64,
    },

    /// Reverse a prior merge — restores `merged` as an independent
    /// entity. Apply returns the survivor the merged entity was
    /// originally merged into.
    UnmergeEntities {
        merged: EntityId,
        actor: brain_metadata::entity::merge::MergeActor,
        at_unix_nanos: u64,
    },

    /// Merge `source` into `target`. Aliases / attributes / inbound and
    /// outbound edges all rewrite. `source` ends up tombstoned in the
    /// same txn.
    ///
    /// `retain_aliases` / `retain_attributes` are reserved for future
    /// merge-policy tuning; the metadata helper always merges both.
    MergeEntities {
        source: EntityId,
        target: EntityId,
        retain_aliases: bool,
        retain_attributes: bool,
        at_unix_nanos: u64,
        /// Operator-supplied confidence (≥ 0.6).
        confidence: f32,
        /// Free-form reason for the audit row.
        reason: String,
        /// Who initiated the merge — typically the caller space's
        /// id bytes, or a system identifier.
        actor: brain_metadata::entity::merge::MergeActor,
        /// Grace window before `source` is reclaimed.
        grace_seconds: u64,
    },

    /// Approve a Pending merge proposal sitting on the
    /// `merge_review_queue`. Apply executes the underlying
    /// `merge_entity(source → candidate)` and stamps the proposal row
    /// `Approved`. The operator's `actor` flows into the `MergeRecord`
    /// audit so a downstream unmerge can trace it back.
    ApproveMerge {
        proposal_id: MergeId,
        actor: brain_metadata::entity::merge::MergeActor,
        grace_seconds: u64,
        at_unix_nanos: u64,
    },

    /// Reject a Pending merge proposal. Apply stamps the proposal row
    /// `Rejected` without invoking `merge_entity` — the source and
    /// candidate entities stay independent.
    RejectMerge {
        proposal_id: MergeId,
        at_unix_nanos: u64,
    },

    /// Explicitly provision a space registry row under the write's
    /// `(namespace, space)` scope. Idempotent — a create for an existing
    /// space returns the existing row.
    SpaceCreate {
        created_at_unix_nanos: u64,
        /// Human-readable structured space string the create resolved
        /// from (empty for a raw key-bound space).
        space_string: String,
        /// Opaque caller metadata blob; `None` for a bare provision.
        metadata: Option<Vec<u8>>,
    },

    /// Delete the space registry row (and its session rows) under the
    /// write's `(namespace, space)` scope. The GDPR erasure button; the
    /// underlying memory/graph data cascade is driven by the handler.
    SpaceDelete { at_unix_nanos: u64 },

    /// Close the contest over one `(subject, predicate)` cell in favour of
    /// `survivor`. Every other contesting claim is superseded by the
    /// survivor, the survivor returns to `Current`, and the conflict row
    /// records when it closed.
    ///
    /// The handler resolves the cell from the survivor's own row, so a
    /// resolution cannot name a claim from one cell and close another.
    ResolveConflict {
        subject: EntityId,
        predicate: PredicateId,
        survivor: StatementId,
        at_unix_nanos: u64,
    },

    /// Retroactive invalidation: the claim's interval was never valid.
    ///
    /// Two mutations, both required. The claim's world-time interval is
    /// collapsed so no world-time read reports it, and the row is marked as
    /// never-valid rather than merely ended. Then every `valid_to` this claim
    /// caused is reverted and the rows it displaced return to `Current` —
    /// §7 wrote those ends from this claim's `valid_from`, so without the
    /// revert the cell is left truncated by an interval that never existed
    /// and reads as having no current member at all.
    VoidStatement { id: StatementId, at_unix_nanos: u64 },

    /// Change a claim's provenance tier. A tier is immutable after write, so
    /// this is the one audited path that moves it; a later write never
    /// becomes an upgrade path.
    RetierStatement {
        id: StatementId,
        new_tier: brain_core::TrustTier,
        at_unix_nanos: u64,
    },
}

// ---------------------------------------------------------------------------
// Polymorphic targets — the "what does this verb act on" axis.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TombstoneTarget {
    Memory { id: MemoryId, mode: TombstoneMode },
    Entity(EntityId),
    Statement(StatementId),
    Relation(RelationId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TombstoneMode {
    /// Soft tombstone — the row stays for the grace period and the
    /// slot-reclamation worker deletes it once grace expires. Revertible
    /// until then.
    Soft,
    /// Hard tombstone — the privacy escape hatch, irreversible and
    /// without grace. Apply purges the plaintext, the artifact bundle
    /// and vector pointer in the tombstone's own transaction. Sealed frame
    /// bytes remain until compaction; removing the pointer does not overwrite them.
    /// The arena slot is zeroed at the shard/storage boundary.
    Hard,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SupersedeTarget {
    Statement(StatementId),
    Relation(RelationId),
}

/// The replacement value carried inside [`Phase::Supersede`].
///
/// Carries the FULL value (boxed to keep the Phase enum size in check)
/// because the brain-metadata `statement_supersede` / `relation_supersede`
/// helpers take a `&Statement` / `&Relation` — they insert the new row
/// and flip the chain in one txn. Carrying just the id would force the
/// apply function to re-load the new row out of the wtxn, which is
/// awkward when supersession happens in the same write that inserts it.
#[derive(Clone, Debug, PartialEq)]
pub enum SupersedeReplacement {
    Statement(Box<Statement>),
    Relation(Box<Relation>),
}

impl SupersedeReplacement {
    /// Lightweight id reference — what the [`PhaseAck::Superseded`]
    /// carries back to the caller.
    #[must_use]
    pub fn id(&self) -> SupersedeReplacementId {
        match self {
            Self::Statement(s) => SupersedeReplacementId::Statement(s.id),
            Self::Relation(r) => SupersedeReplacementId::Relation(r.id),
        }
    }
}

/// Lightweight id form of [`SupersedeReplacement`] — used in
/// [`PhaseAck::Superseded`] so the ack stays cheap to clone.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SupersedeReplacementId {
    Statement(StatementId),
    Relation(RelationId),
}

/// Evidence carried inside a [`Phase::UpsertStatement`].
///
/// Inline form is used for the common case (≤8 backing memories). The
/// overflow form names an existing row; the writer doesn't allocate
/// overflow rows on its own — the extractor (which knows when its
/// statement has many evidence entries) preallocates and references
/// the resulting id here.
///
/// **The overflow form carries its entries, not only its id.** The row is
/// allocated before `statement_create`, in a step that journals nothing of
/// its own, so a WAL record holding the id alone obliges replay to read a row
/// no record ever wrote — and `insert_new_statement` reads it to build
/// `statements_by_evidence` while the confidence recompute aggregates over
/// it. `wal_map` has no transaction to read the row from, so the entries ride
/// the phase or they are not in the record at all (**I3**: a post-append rule
/// reading a field the record omits is a rule replay cannot reproduce).
#[derive(Clone, Debug, PartialEq)]
pub enum EvidenceRefPhase {
    Inline(Vec<EvidenceEntry>),
    Overflow {
        id: EvidenceOverflowId,
        /// Every entry the row holds. Never empty: an overflow id with no
        /// entries replays as a claim citing nothing.
        entries: Vec<EvidenceEntry>,
    },
}

// ---------------------------------------------------------------------------
// PhaseAck
// ---------------------------------------------------------------------------

/// Per-phase ack returned alongside the redb commit. Phases that
/// allocate ids inside the wtxn (`Resolve`) put the resolved id here;
/// phases that already carry their ids return a minimal marker.
#[derive(Clone, Debug, PartialEq)]
pub enum PhaseAck {
    UpsertedMemory(MemoryId),
    UpsertedEntity(EntityId),
    UpsertedStatement(StatementId, u32 /* version */),
    UpsertedRelation(RelationId, u32 /* version */),
    UpsertedSchema {
        namespace: String,
        version: u32,
        /// Count of declared rows the destructive delta removed before the
        /// upload (REPLACE / DROP); `0` for a plain additive UPLOAD. Lets the
        /// REPLACE handler report an accurate `dropped_count` without a
        /// pre-submit re-scan.
        dropped: u32,
    },
    Linked,
    Unlinked,
    /// A row was tombstoned. Carries the post-commit timestamp the apply
    /// stamped onto the row so handlers can echo it in the wire response
    /// without a post-commit re-read (and so idempotency replays surface
    /// the original timestamp rather than today's clock — the cached ack
    /// is what gets returned on replay).
    Tombstoned {
        target: TombstoneTarget,
        tombstoned_at_unix_nanos: u64,
    },
    Superseded(SupersedeTarget, SupersedeReplacementId),
    KindUpdated,
    ContextUpdated,
    EntityUpdated {
        id: EntityId,
        /// Snapshotted post-commit entity row so the handler can return
        /// the persisted view without a re-read RPC.
        snapshot: Box<Entity>,
    },
    EntityRenamed {
        id: EntityId,
        /// What a read rendered before the rename; `None` when the entity
        /// was unnamed.
        old_canonical_name: Option<String>,
        snapshot: Box<Entity>,
    },
    EntitiesUnmerged {
        restored: EntityId,
        /// The survivor the merged entity was originally merged into.
        survivor: EntityId,
    },
    EntityMerged {
        source: EntityId,
        target: EntityId,
        /// Audit row id minted inside `merge_entity` — surfaced so the
        /// wire response can include it without a post-commit lookup
        /// (the audit log is keyed by `(timestamp, merge_id)`, not by
        /// survivor/merged, so reverse lookup is awkward).
        audit_id: MergeId,
        /// Statements re-routed from the merged entity onto the survivor.
        statements_rerouted: u32,
        /// Relations re-routed from the merged entity onto the survivor.
        relations_rerouted: u32,
    },
    /// A merge proposal was promoted: the underlying merge was applied
    /// and the proposal row stamped Approved (or AutoApplied for the
    /// worker path — the apply function takes the status as input).
    MergeProposalApproved {
        proposal_id: MergeId,
        /// Audit row id minted by the inner `merge_entity` call.
        audit_id: MergeId,
    },
    /// A merge proposal was rejected without merging.
    MergeProposalRejected {
        proposal_id: MergeId,
    },
    /// A contest was closed in favour of one claim.
    ConflictResolved {
        survivor: StatementId,
        /// Contesting claims the survivor displaced.
        superseded_count: u32,
        resolved_at_unix_nanos: u64,
    },
    /// A claim's interval was retroactively voided.
    StatementVoided {
        id: StatementId,
        voided_at_unix_nanos: u64,
        /// Rows that got back a `valid_to` this claim had set, and returned
        /// to `Current` with it.
        reverted_valid_to_count: u32,
    },
    /// A claim's provenance tier was changed.
    StatementRetiered {
        id: StatementId,
        previous_tier: brain_core::TrustTier,
        retiered_at_unix_nanos: u64,
    },
    /// A space registry row was provisioned. `created` is false on an
    /// idempotent replay of an existing space.
    SpaceCreated {
        created: bool,
    },
    /// A space registry row (and its sessions) was removed. `existed` is
    /// false when the space was already gone.
    SpaceDeleted {
        existed: bool,
        /// Memories the erase removed.
        memories_purged: u64,
    },
}

/// Metric phase labels for the unified writer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WritePhase {
    UpsertMemory,
    UpsertEntity,
    UpsertStatement,
    UpsertRelation,
    UpsertSchema,
    Link,
    Unlink,
    Tombstone,
    Supersede,
    ResolveConflict,
    VoidStatement,
    RetierStatement,
    UpdateKind,
    UpdateSession,
    UpdateEntity,
    RenameEntity,
    UnmergeEntities,
    MergeEntities,
    ApproveMerge,
    RejectMerge,
    SpaceCreate,
    SpaceDelete,
}

impl WritePhase {
    pub const ALL: [Self; 22] = [
        Self::UpsertMemory,
        Self::UpsertEntity,
        Self::UpsertStatement,
        Self::UpsertRelation,
        Self::UpsertSchema,
        Self::Link,
        Self::Unlink,
        Self::Tombstone,
        Self::Supersede,
        Self::ResolveConflict,
        Self::VoidStatement,
        Self::RetierStatement,
        Self::UpdateKind,
        Self::UpdateSession,
        Self::UpdateEntity,
        Self::RenameEntity,
        Self::UnmergeEntities,
        Self::MergeEntities,
        Self::ApproveMerge,
        Self::RejectMerge,
        Self::SpaceCreate,
        Self::SpaceDelete,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::UpsertMemory => "upsert_memory",
            Self::UpsertEntity => "upsert_entity",
            Self::UpsertStatement => "upsert_statement",
            Self::UpsertRelation => "upsert_relation",
            Self::UpsertSchema => "upsert_schema",
            Self::Link => "link",
            Self::Unlink => "unlink",
            Self::Tombstone => "tombstone",
            Self::Supersede => "supersede",
            Self::ResolveConflict => "resolve_conflict",
            Self::VoidStatement => "void_statement",
            Self::RetierStatement => "retier_statement",
            Self::UpdateKind => "update_kind",
            Self::UpdateSession => "update_session",
            Self::UpdateEntity => "update_entity",
            Self::RenameEntity => "rename_entity",
            Self::UnmergeEntities => "unmerge_entities",
            Self::MergeEntities => "merge_entities",
            Self::ApproveMerge => "approve_merge",
            Self::RejectMerge => "reject_merge",
            Self::SpaceCreate => "space_create",
            Self::SpaceDelete => "space_delete",
        }
    }
}

impl Phase {
    /// Lightweight tag, used for metric labels and tracing.
    /// Whether applying this phase needs the space's entity key source.
    ///
    /// An entity's name is a keyed digest on the row plus a spelling sealed
    /// under a subject's data key, so any phase that writes or re-reads a
    /// name needs both halves. A merge and an unmerge re-point rows by id
    /// and touch no spelling, so they need neither. The writer resolves the
    /// key source only when one of a write's phases answers `true`, which is
    /// what keeps a memory-only write working in a space that has never
    /// minted an entity key.
    ///
    /// `knowledge_space` says the write runs in the namespace's knowledge
    /// space. A relation there seals its properties under the space-level key
    /// whoever wrote it, so it needs the key source whether or not it names a
    /// subject.
    #[must_use]
    pub fn needs_entity_keys(&self, knowledge_space: bool) -> bool {
        match self {
            Self::UpsertEntity { .. } | Self::UpdateEntity { .. } | Self::RenameEntity { .. } => {
                true
            }
            // ENCODE seals the utterance, vector and source context before WAL append.
            Self::UpsertMemory { .. } => true,
            // Only an attributed relation needs them outside the knowledge
            // space: the properties seal under the named subject's data key.
            Self::UpsertRelation { subject, .. }
            | Self::Supersede {
                replacement: SupersedeReplacement::Relation(_),
                subject,
                ..
            } => subject.is_some() || knowledge_space,
            Self::Tombstone { target, .. } => {
                matches!(target, crate::write::TombstoneTarget::Entity(_))
            }
            _ => false,
        }
    }

    #[must_use]
    pub fn tag(&self) -> &'static str {
        self.write_phase().label()
    }

    #[must_use]
    pub fn write_phase(&self) -> WritePhase {
        match self {
            Self::UpsertMemory { .. } => WritePhase::UpsertMemory,
            Self::UpsertEntity { .. } => WritePhase::UpsertEntity,
            Self::UpsertStatement { .. } => WritePhase::UpsertStatement,
            Self::UpsertRelation { .. } => WritePhase::UpsertRelation,
            Self::UpsertSchema { .. } => WritePhase::UpsertSchema,
            Self::Link { .. } => WritePhase::Link,
            Self::Unlink { .. } => WritePhase::Unlink,
            Self::Tombstone { .. } => WritePhase::Tombstone,
            Self::Supersede { .. } => WritePhase::Supersede,
            Self::ResolveConflict { .. } => WritePhase::ResolveConflict,
            Self::VoidStatement { .. } => WritePhase::VoidStatement,
            Self::RetierStatement { .. } => WritePhase::RetierStatement,
            Self::UpdateKind { .. } => WritePhase::UpdateKind,
            Self::UpdateSession { .. } => WritePhase::UpdateSession,
            Self::UpdateEntity { .. } => WritePhase::UpdateEntity,
            Self::RenameEntity { .. } => WritePhase::RenameEntity,
            Self::UnmergeEntities { .. } => WritePhase::UnmergeEntities,
            Self::MergeEntities { .. } => WritePhase::MergeEntities,
            Self::ApproveMerge { .. } => WritePhase::ApproveMerge,
            Self::RejectMerge { .. } => WritePhase::RejectMerge,
            Self::SpaceCreate { .. } => WritePhase::SpaceCreate,
            Self::SpaceDelete { .. } => WritePhase::SpaceDelete,
        }
    }

    /// Total bytes-of-heap-data estimate for backpressure decisions.
    /// Not exact; used to keep the writer's queue depth honest when
    /// a single Write carries a large payload (e.g. a big schema blob
    /// or a hot-text memory).
    #[must_use]
    pub fn approximate_byte_size(&self) -> usize {
        // Stack-resident enum tag + the dominant heap allocations.
        // Conservative — overestimates rather than under.
        use std::mem::size_of;
        let base = size_of::<Self>();
        let heap = match self {
            Self::UpsertMemory {
                text,
                source_context,
                vector,
                ..
            } => {
                text.len()
                    + source_context.as_ref().map_or(0, source_context_bytes)
                    + vector.len() * size_of::<f32>()
            }
            Self::UpsertEntity {
                canonical,
                attributes,
                ..
            } => canonical.len() + attributes.as_bytes().len(),
            Self::UpsertStatement { evidence, .. } => match evidence {
                EvidenceRefPhase::Inline(v) => v.len() * size_of::<EvidenceEntry>(),
                // The entries ride the phase, so they are backpressure's to
                // account for: counting them as zero let a large-evidence
                // write past the queue bound entirely.
                EvidenceRefPhase::Overflow { entries, .. } => {
                    entries.len() * size_of::<EvidenceEntry>()
                }
            },
            Self::UpsertRelation {
                evidence_memories, ..
            } => evidence_memories.len() * size_of::<MemoryId>(),
            Self::UpsertSchema {
                namespace,
                blob,
                declared_predicates,
                declared_relation_types,
                declared_entity_types,
                ..
            } => {
                namespace.len()
                    + blob.len()
                    + declared_predicates.iter().map(String::len).sum::<usize>()
                    + declared_relation_types
                        .iter()
                        .map(String::len)
                        .sum::<usize>()
                    + declared_entity_types.iter().map(String::len).sum::<usize>()
            }
            Self::UpdateEntity {
                spelling,
                attributes_blob,
                ..
            } => spelling.len() + attributes_blob.len(),
            Self::RenameEntity { new_spelling, .. } => new_spelling.len(),
            _ => 0,
        };
        base + heap
    }
}

fn source_context_bytes(source: &SourceContext) -> usize {
    let identity_bytes =
        |identity: &brain_core::nodes::source_context::SourceIdentity| identity.name().len();
    let time_bytes = |time: &brain_core::nodes::CreatedAt| match time.zone() {
        Some(brain_core::nodes::Zone::Iana(name)) => name.len(),
        _ => 0,
    };
    let participants = source
        .creator()
        .into_iter()
        .chain(source.submitter())
        .chain(source.audience().iter().map(|member| &member.agent))
        .map(identity_bytes)
        .sum::<usize>();
    let record = source.source().map_or(0, |record| {
        [&record.id, &record.title, &record.part_of]
            .into_iter()
            .flatten()
            .map(|text| text.len())
            .sum()
    });
    let attachments = source
        .attachments()
        .iter()
        .map(|attachment| attachment.media_type.len() + attachment.text.len())
        .sum::<usize>();
    let segments = source
        .segments()
        .iter()
        .map(|segment| {
            segment.creator().map_or(0, identity_bytes) + segment.created_at().map_or(0, time_bytes)
        })
        .sum::<usize>();
    source.lang().map_or(0, str::len)
        + source.region().map_or(0, str::len)
        + source.created_at().map_or(0, time_bytes)
        + participants
        + record
        + attachments
        + segments
        + std::mem::size_of_val(source.audience())
        + std::mem::size_of_val(source.attachments())
        + std::mem::size_of_val(source.segments())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_upsert_memory() -> Phase {
        Phase::UpsertMemory {
            source_context: None,
            id: MemoryId::pack(0, 1, 0),
            text: "hello".into(),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId(7),
            ingested_at: 1_700_000_000_000,
            arena_slot: 42,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        }
    }

    #[test]
    fn phase_tag_distinct_per_variant() {
        // Every variant constructed below maps to a unique tag string.
        // Adding a new Phase variant without updating Phase::tag is a
        // compile-time error (the match is exhaustive).
        let cases: Vec<(&'static str, Phase)> = vec![
            ("upsert_memory", sample_upsert_memory()),
            (
                "tombstone",
                Phase::Tombstone {
                    target: TombstoneTarget::Memory {
                        id: MemoryId::pack(0, 1, 0),
                        mode: TombstoneMode::Soft,
                    },
                    reason: 0,
                    at_unix_nanos: 0,
                },
            ),
        ];
        for (expected_tag, phase) in cases {
            assert_eq!(phase.tag(), expected_tag);
        }
    }

    #[test]
    fn approximate_size_grows_with_text_len() {
        let make = |text: &str| Phase::UpsertMemory {
            source_context: None,
            id: MemoryId::pack(0, 1, 0),
            text: text.into(),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId(0),
            ingested_at: 0,
            arena_slot: 0,
            embedding_model_fp: [0; 16],
            content_hash: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let small = make("x");
        let big = make(&"x".repeat(1024));
        assert!(big.approximate_byte_size() > small.approximate_byte_size());
        // The delta is at least the extra text bytes.
        assert!(big.approximate_byte_size() - small.approximate_byte_size() >= 1023);
    }

    #[test]
    fn tombstone_target_polymorphic() {
        // Every target variant compiles in.
        let _m = TombstoneTarget::Memory {
            id: MemoryId::pack(0, 1, 0),
            mode: TombstoneMode::Soft,
        };
        let _e = TombstoneTarget::Entity(EntityId::new());
        let _s = TombstoneTarget::Statement(StatementId::new());
        let _r = TombstoneTarget::Relation(RelationId::new());
    }
}
