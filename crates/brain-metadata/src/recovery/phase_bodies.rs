//! opaque-body WAL body schemas.
//!
//! `WalPayload::PhaseBody` carries an opaque `body: Vec<u8>` selected by
//! a [`WalRecordKind`](brain_storage::wal::kinds::WalRecordKind). This
//! module defines what those bytes are, per kind, plus the rkyv
//! encode/decode pair for each.
//!
//! The bodies live here (brain-metadata) rather than in brain-ops
//! because they reuse brain-metadata row types as their payload, and
//! recovery — which replays these bodies into redb — already depends on
//! brain-metadata. brain-core ids are serde-only (not rkyv), so every
//! body stores ids in their byte / int forms (`[u8; 16]`, `u32`), the
//! same shape the redb rows use.
//!
//! ## Body selection by kind
//!
//! | `WalRecordKind`      | body type                  |
//! |----------------------|----------------------------|
//! | `EntityCreate`       | [`EntityCreateBody`]       |
//! | `EntityUpdate`       | [`EntityUpdateBody`]       |
//! | `EntityRename`       | [`EntityRenameBody`]       |
//! | `EntityMerge`        | [`EntityMergeBody`]        |
//! | `EntityUnmerge`      | [`EntityUnmergeBody`]      |
//! | `EntityTombstone`    | [`EntityTombstoneBody`]    |
//! | `EntityKbRef`        | [`EntityKbRefBody`]        |
//! | `StatementCreate`    | [`StatementCreateBody`]    |
//! | `StatementSupersede` | [`StatementSupersedeBody`] |
//! | `StatementTombstone` | [`StatementTombstoneBody`] |
//! | `StatementResolveConflict` | [`StatementResolveConflictBody`] |
//! | `StatementVoid`      | [`StatementVoidBody`]      |
//! | `StatementRetier`    | [`StatementRetierBody`]    |
//! | `SchemaUpdate`       | [`SchemaUpdateBody`]       |
//! | `SpaceCreate`        | [`SpaceCreateBody`]        |
//! | `SpaceDelete`        | [`SpaceDeleteBody`]        |
//! | `SessionCreate`      | [`SessionCreateBody`]      |
//! | `SessionDelete`      | [`SessionDeleteBody`]      |
//!
//! `EntityCreate` carries the identity row plus the mention that created
//! it, because the row holds no name: a replay that carried only the row
//! could rebuild the id and the tag but could never re-seal the spelling.
//! Mutation ops carry the arguments their corresponding helper call
//! needs.
//!
//! The mention columns here — subject, session, memory, instant and the
//! **spelling itself** — are plaintext in the log, which is the record
//! the whole write path is re-decided from. That is a registered
//! residue, not an oversight: a rule that reads a field replay cannot
//! reproduce is a rule replay cannot re-decide.
//!
//! Relations (`RelationCreate` / `RelationSupersede` /
//! `RelationTombstone`, `0x30..=0x32`) are NOT defined here — they ride
//! first-class typed `WalPayload` variants (`RelationLink` /
//! `RelationSupersede` / `RelationTombstone`). `Audit` (`0x50`) and
//! `StageCompleted` (`0x51`) have no body here; recovery only advances
//! `next_lsn` past them.

use brain_core::{EvidenceEntry, EvidenceOverflowId};

use crate::tables::entity::EntityMetadata;
use crate::tables::statement::{EvidenceEntryRow, StatementMetadata};

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// Failure decoding a opaque-body WAL body. A decode failure during
/// recovery is corruption: the bytes were CRC-verified at the framing
/// layer, so a validation miss here means the body schema and the
/// on-disk encoding disagree.
#[derive(thiserror::Error, Debug)]
pub enum PhaseBodyError {
    /// rkyv `check_bytes` validation rejected the archived root, or the
    /// subsequent deserialize failed.
    #[error("typed-graph body failed rkyv validation: {0}")]
    Decode(String),
    /// A statement body's pinned overflow id and its carried evidence
    /// entries disagree about whether the statement's evidence spilled.
    /// Both halves are written by one producer in one step, so neither
    /// half can be present alone.
    #[error("statement body evidence: {0}")]
    Evidence(&'static str),
}

// ---------------------------------------------------------------------------
// Create bodies — alias the existing row types.
// ---------------------------------------------------------------------------

/// `EntityCreate` (0x10) body: the identity row plus the mention that
/// created it. Recovery replays it via `entity_put`, which re-seals the
/// spelling under the writing subject's data key.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityCreateBody {
    /// The identity row: id, scope, type, name tag, `kb_ref`.
    pub row: EntityMetadata,
    /// The mention the create recorded.
    pub mention: MentionBody,
}

impl EntityCreateBody {
    /// The tenant the create ran under.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        self.row.scope()
    }
}

/// The four plaintext columns a mention is keyed on, plus the spelling
/// and attributes a replay re-seals.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Default)]
pub struct MentionBody {
    /// The subject whose memory supplied the spelling.
    pub subject: [u8; 16],
    pub session_id: u64,
    /// The memory that cited the entity.
    pub memory_id: [u8; 16],
    /// Record-axis instant. A read renders the entity by the earliest
    /// surviving mention by this value, so a replay that lost it would
    /// render a different name.
    pub recorded_at_unix_nanos: u64,
    /// The name exactly as the subject spelled it.
    pub spelling: String,
    /// rkyv-encoded attribute blob, carried opaquely.
    pub attributes_blob: Vec<u8>,
}

impl MentionBody {
    /// The mention this body describes, ready to be re-sealed.
    #[must_use]
    pub fn to_mention(&self) -> crate::entity::ops::MentionWrite {
        crate::entity::ops::MentionWrite {
            subject: crate::tables::entity_mention::SubjectId::from_bytes(self.subject),
            session: brain_core::SessionId::from(self.session_id),
            memory_id: brain_core::MemoryId::from_be_bytes(self.memory_id),
            recorded_at_unix_nanos: self.recorded_at_unix_nanos,
            payload: crate::tables::entity_mention::MentionPayload {
                spelling: self.spelling.clone(),
                attributes: self.attributes_blob.clone(),
            },
        }
    }
}

/// `StatementCreate` (0x20) body: the statement row plus the schemaless
/// intern hint.
///
/// The row reuses [`StatementMetadata`]'s rkyv encoding (which already
/// carries subject / object / evidence / the four timestamps). The
/// predicate is special: on the schemaless write path the predicate id is
/// not resolved until the apply wtxn (which opens *after* the WAL append),
/// so `meta.predicate_id` holds the pre-intern placeholder and
/// `predicate_intern_hint` is `Some((namespace, name))`. Recovery
/// re-interns — deterministic because replay is LSN-ordered and
/// `predicate_intern_or_get` is idempotent — overrides the predicate, and
/// stamps `IMPLICIT_PREDICATE`, mirroring the live apply path. `None`
/// means the predicate in `meta` is authoritative (strict path).
///
/// **This is also the record that opens a contest, and it carries no
/// separate conflict id.** A contest is opened by `resolve_cell` inside
/// `statement_create`, which replay re-executes, so the contest's id has to
/// come back identical or an operator's conflict id stops naming anything.
/// It does, without a field: `statement::contest_audit_id` derives the id
/// from the cell, the opening claim's id and the detection instant, and
/// `meta` already pins all three — the cell and the id as the row's own
/// columns, the instant as `extracted_at`, which is what replay passes as
/// `now`. A pinned conflict id would be a second source of truth for a value
/// `meta` already determines, and the two could disagree.
///
/// **The overflow evidence rides the record, and the id does not.** Past
/// `INLINE_EVIDENCE_CAP` the entries do not fit on the row and live in
/// `evidence_overflow`, which `meta` cites by id. That row is written by the
/// caller BEFORE `statement_create`, in a step that journals nothing of its
/// own, so replay re-executes a `statement_create` that READS the row and
/// never one that WRITES it — and `insert_new_statement` reads it to build
/// `statements_by_evidence`, while `recompute_confidence_from_evidence`
/// aggregates over it. **I3** then settles it: a post-append rule reading a
/// field the record omits is a rule replay cannot reproduce, so the entries
/// are in the record. Their **id** is not a second field, because `meta`
/// already pins it — and replay writing the row under that pinned id is
/// what keeps the statement's own citation from dangling, makes a second
/// replay an overwrite rather than an orphan, and leaves the replayed
/// statement row's citation column equal to the live one's.
///
/// The overflow row's own `created_at_unix_nanos` is NOT carried and is
/// re-stamped from the statement's `extracted_at`: no rule reads it —
/// `EvidenceOverflow::to_entries` projects the four entry vectors and
/// nothing else — so carrying it would widen the record past what **I3**
/// obliges it to hold.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementCreateBody {
    pub meta: StatementMetadata,
    pub predicate_intern_hint: Option<(String, String)>,
    /// Every evidence entry the statement cites, when `meta` pins an
    /// overflow id; empty when the evidence is inline on `meta`. The two
    /// are exclusive in the store and exclusive here.
    pub evidence_overflow: Vec<EvidenceEntryRow>,
}

impl StatementCreateBody {
    /// The overflow row this record obliges replay to write, if any.
    ///
    /// # Errors
    ///
    /// [`PhaseBodyError::Evidence`] when only one half is present.
    pub fn pinned_overflow(
        &self,
    ) -> Result<Option<(EvidenceOverflowId, Vec<EvidenceEntry>)>, PhaseBodyError> {
        pinned_overflow(&self.meta, &self.evidence_overflow)
    }
}

/// The overflow row a statement body obliges replay to write, if any.
///
/// Shared by [`StatementCreateBody`] and [`StatementSupersedeBody`],
/// because both carry a statement row that may cite one.
///
/// # Errors
///
/// [`PhaseBodyError::Evidence`] when the row pins an overflow id and the
/// body carries no entries, or carries entries the row does not cite.
/// Neither can be produced by this build, so either is a truncated or
/// hand-edited record — and admitting one would re-open the gap the field
/// closes: a pinned id with no entries replays as a claim citing nothing.
fn pinned_overflow(
    meta: &StatementMetadata,
    entries: &[EvidenceEntryRow],
) -> Result<Option<(EvidenceOverflowId, Vec<EvidenceEntry>)>, PhaseBodyError> {
    match (meta.evidence_overflow_id_bytes, entries.is_empty()) {
        (None, true) => Ok(None),
        (Some(id), false) => Ok(Some((
            EvidenceOverflowId::from(id),
            entries.iter().map(EvidenceEntryRow::to_entry).collect(),
        ))),
        (Some(_), true) => Err(PhaseBodyError::Evidence(
            "the statement row pins an overflow id and the body carries no entries",
        )),
        (None, false) => Err(PhaseBodyError::Evidence(
            "the body carries overflow entries and the statement row pins no overflow id",
        )),
    }
}

// ---------------------------------------------------------------------------
// Mutation bodies.
// ---------------------------------------------------------------------------

/// `EntityUpdate` (0x11) body: one more mention of an existing entity.
///
/// An update to an entity's name or attributes is a subject saying
/// something about it, so it is a mention and nothing else — there is no
/// row state to overwrite, because the row holds no name.
///
/// `(namespace_id, space_id)` is the scope the write ran under. Replay
/// records the mention only when the row it names belongs to that scope,
/// so an update naming another tenant's entity is refused on replay
/// exactly as the write path refused it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityUpdateBody {
    pub id: [u8; 16],
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub mention: MentionBody,
}

impl EntityUpdateBody {
    /// The tenant the update was issued by.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `EntityTombstone` (0x13) body. Mirrors the `entity_tombstone`
/// helper's inputs, plus the tenant the tombstone was issued by.
///
/// `(namespace_id, space_id)` is the scope the write ran under. Replay
/// retires the row only when the row it names belongs to that scope, so a
/// tombstone naming another tenant's entity is refused on replay exactly as
/// the write path refused it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityTombstoneBody {
    pub id: [u8; 16],
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub at_unix_nanos: u64,
}

impl EntityTombstoneBody {
    /// The tenant the tombstone was issued by.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `EntityKbRef` (0x16) body: an entity's link to a namespace
/// knowledge-base entity (§3c) set, or cleared when `kb_ref` is `None`.
///
/// `(namespace_id, space_id)` is the scope the write ran under; replay
/// links the row only when the row it names belongs to that scope.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityKbRefBody {
    pub id: [u8; 16],
    pub kb_ref: Option<[u8; 16]>,
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub at_unix_nanos: u64,
}

impl EntityKbRefBody {
    /// The tenant the link was asserted by.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `EntityRename` (0x14) body. Mirrors `entity_rename`'s inputs: the
/// mention whose spelling is promoted to the entity's identity key. The
/// old tag becomes an alias tag, so the old spelling still resolves.
///
/// `(namespace_id, space_id)` is the scope the write ran under. Replay
/// renames the row only when the row it names belongs to that scope, so a
/// rename naming another tenant's entity is refused on replay exactly as the
/// write path refused it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityRenameBody {
    pub id: [u8; 16],
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub mention: MentionBody,
}

impl EntityRenameBody {
    /// The tenant the rename was issued by.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `EntityUnmerge` (0x15) body. Mirrors `unmerge_entity`'s inputs, plus the
/// tenant the unmerge was issued by. `actor_kind`: `0` = System
/// (`actor_space` is `[0; 16]`), `1` = Space.
///
/// `(namespace_id, space_id)` is the scope the write ran under; `actor_*` is
/// audit provenance and carries no namespace, so it is not a tenant
/// identity. Replay reverses the merge only when the merged row belongs to
/// the issuing scope, so an unmerge naming another tenant's entity is
/// refused on replay exactly as the write path refused it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityUnmergeBody {
    pub merged: [u8; 16],
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub actor_kind: u8,
    pub actor_space: [u8; 16],
    pub at_unix_nanos: u64,
}

impl EntityUnmergeBody {
    /// The tenant the unmerge was issued by.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `EntityMerge` (0x12) body. Mirrors the `merge_entity` helper's
/// inputs, plus the tenant the merge was issued by. `actor_kind` encodes
/// `MergeActor`: `0` = `System` (and `actor_space` is `[0; 16]`), `1` =
/// `Space(actor_space)`.
///
/// `(namespace_id, space_id)` is the scope the write ran under; `actor_*` is
/// audit provenance and carries no namespace, so it is not a tenant
/// identity. Replay merges only when both endpoints belong to the issuing
/// scope, so a merge naming another tenant's entities is refused on replay
/// exactly as the write path refused it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityMergeBody {
    pub source: [u8; 16],
    pub target: [u8; 16],
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub retain_aliases: bool,
    pub retain_attributes: bool,
    pub at_unix_nanos: u64,
    pub confidence: f32,
    pub reason: String,
    /// `0` = System, `1` = Space. See [`MergeActor`](crate::entity::merge::MergeActor).
    pub actor_kind: u8,
    /// `[0; 16]` when `actor_kind == 0` (System).
    pub actor_space: [u8; 16],
    pub grace_seconds: u64,
}

impl EntityMergeBody {
    /// The tenant the merge was issued by.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `StatementSupersede` (0x21) body. The new statement row plus the id
/// of the statement it replaces and the supersession timestamp.
///
/// The replacement is inserted by the same `insert_new_statement` a create
/// goes through, so it carries its overflow evidence on the same terms —
/// see [`StatementCreateBody`]. Only the NEW row can cite one; the old row
/// is already stored with whatever it cites.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementSupersedeBody {
    pub old_id: [u8; 16],
    pub new: StatementMetadata,
    pub at_unix_nanos: u64,
    /// Every evidence entry the replacement cites, when `new` pins an
    /// overflow id; empty when its evidence is inline.
    pub evidence_overflow: Vec<EvidenceEntryRow>,
}

impl StatementSupersedeBody {
    /// The overflow row this record obliges replay to write, if any.
    ///
    /// # Errors
    ///
    /// [`PhaseBodyError::Evidence`] when only one half is present.
    pub fn pinned_overflow(
        &self,
    ) -> Result<Option<(EvidenceOverflowId, Vec<EvidenceEntry>)>, PhaseBodyError> {
        pinned_overflow(&self.new, &self.evidence_overflow)
    }
}

/// `StatementTombstone` (0x22) body. The statement id, the tenant the
/// tombstone was issued by, the tombstone reason byte (see
/// `tables::statement::tombstone_reason`), and the tombstone timestamp.
///
/// `(namespace_id, space_id)` is the scope the write ran under. Replay
/// retires the row only when the row it names belongs to that scope, so a
/// tombstone naming another tenant's statement is refused on replay exactly
/// as the write path refused it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementTombstoneBody {
    pub id: [u8; 16],
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub reason: u8,
    pub at_unix_nanos: u64,
}

impl StatementTombstoneBody {
    /// The tenant the tombstone was issued by.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

// ---------------------------------------------------------------------------
// The three currency-moving operations (§6c).
// ---------------------------------------------------------------------------
//
// §6c names four operations that move a claim's currency; three of them are
// here (the fourth, `retract`, is a tombstone and rides
// `StatementTombstoneBody`). Each body carries exactly what its replay
// re-reads, and **I3** is what decides that list: a post-append rule reads
// only the record, so a field the rule reads and the record omits is a field
// replay cannot reproduce.
//
// None of the three carries a TRUST TIER, and that is deliberate. §6c's gate
// — the highest tier present in the contest — is an AUTHORISATION decision,
// taken in the handler before `submit`, in §4's pre-append stage where **I5**
// puts every authorisation failure. It is not one of the post-append rules
// **I3** binds the record to, so replay never re-takes it: the record's
// existence IS the decision. Pinning the tier would be strictly worse than
// omitting it, because a `re-tier` between the gate's evaluation and a later
// boot would make replay re-decide an authorisation question against a tier
// the operator has since moved — admitting what the live path refused, or
// refusing what it admitted.

/// `StatementResolveConflict` (0x23) body. The cell the contest was keyed
/// on, the surviving claim, and when the contest closed.
///
/// **The contest membership is re-derived, not pinned**, and §4 names the
/// reason: "what a pinned version cannot do is carry an input that was never
/// a version … what makes the re-decision deterministic is that replay
/// applies records in `(ns_epoch, LSN)` order, so the current claim at that
/// point is reconstructed rather than read." The contest row is written by
/// `resolve_cell` inside `statement_create`, which replay re-executes, so by
/// the time this record is reached the contest has been rebuilt from the same
/// records that built it live. Pinning the claim list instead would make
/// replay a state patch over a set the log no longer agrees with, which §4b
/// refuses outright.
///
/// The contest's **identity** is reconstructed by the same route and is
/// likewise not pinned here: the opening `StatementCreate` determines it
/// (`statement::contest_audit_id`), so the row this record closes carries
/// the id the operator holds.
///
/// `(subject, predicate_id)` is pinned rather than re-read from the
/// survivor's row, because the cell is what identifies the contest and the
/// operation closed THAT cell. `(namespace_id, space_id)` is the scope the
/// write ran under; replay closes a contest only inside it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementResolveConflictBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    /// Subject half of the contested cell.
    pub subject: [u8; 16],
    /// Predicate half of the contested cell.
    pub predicate_id: u32,
    /// The claim the contest closed in favour of.
    pub survivor: [u8; 16],
    pub at_unix_nanos: u64,
}

impl StatementResolveConflictBody {
    /// The tenant the resolution ran under.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `StatementVoid` (0x24) body: retroactive invalidation.
///
/// Two mutations, and the record carries both. The target's interval is
/// collapsed and marked never-valid, and **every `valid_to` the target
/// caused is reverted** — §7a: "§7 sets a superseded row's `valid_to` from
/// the winner's `valid_from`, so voiding the winner leaves the loser
/// truncated by an interval that never existed … The void therefore reverts
/// every `valid_to` it caused."
///
/// The reverts are **pinned**, unlike the resolution's contest, because they
/// are not reconstructed state: they are the set of rows the target
/// displaced, read from live rows at apply time, and the first thing the
/// void itself does is erase the evidence of membership (it clears each
/// member's `superseded_by`). A replay that re-derived the set would find it
/// empty on any boot after the void committed, and the displaced rows would
/// come back truncated by an interval that never existed — the exact state
/// §7a exists to forbid. **I3**'s rule applies literally here: the reverts
/// are what the rule reads, so the record carries them.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementVoidBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    /// The claim whose interval was never valid.
    pub id: [u8; 16],
    /// The end the target wrote onto every row it displaced — the target's
    /// own `valid_from`, which is also the end its own interval collapses
    /// to. A displaced row's `valid_to` is reverted only when it still
    /// carries exactly this value, so a row whose end came from elsewhere
    /// keeps it.
    pub caused_end_unix_nanos: Option<u64>,
    /// The rows the target displaced, in cell order. Each gets back the
    /// `valid_to` the target wrote and returns to `Current`.
    pub displaced: Vec<[u8; 16]>,
    pub at_unix_nanos: u64,
}

impl StatementVoidBody {
    /// The tenant the void ran under.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// `StatementRetier` (0x25) body: the target and the tier it was moved to.
///
/// §12a makes a tier immutable after write, so this is the one operation
/// that mutates one and the only record that can restore an operator's
/// decision. A replay that skipped it would leave the claim at the tier the
/// operator deliberately changed, and because a tier gates directive
/// creation and the prompt fence (§12a), that is a security state and not a
/// cosmetic one.
///
/// The PREVIOUS tier is not carried: it is the row's own value, which replay
/// reaches in LSN order, and a record that pinned it would let a replay
/// assert a history the log does not hold.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementRetierBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub id: [u8; 16],
    /// `crate::statement::resolve::tier_to_byte` of the new tier.
    pub new_tier: u8,
    pub at_unix_nanos: u64,
}

impl StatementRetierBody {
    /// The tenant the re-tier ran under.
    #[must_use]
    pub fn scope(&self) -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(self.namespace_id, self.space_id)
    }
}

/// One destructive drop target carried on a [`SchemaUpdateBody`] (SCHEMA_DROP).
/// `kind` matches `brain_protocol::schema_drop_target` (0 = predicate,
/// 1 = relation_type); `name` is the local (unqualified) target name.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SchemaDropTargetBody {
    pub kind: u8,
    pub name: String,
}

/// `SchemaUpdate` (0x40) body — the single WAL record behind every schema
/// mutation (UPLOAD / REPLACE / DROP). The schema DSL source text and its
/// upload timestamp, plus the destructive delta that REPLACE / DROP apply
/// *before* the (additive) upload. Recovery re-parses, validates, applies the
/// delta, then re-uploads the same way the live apply path does — storing the
/// source rather than a pre-parsed form keeps replay authoritative against the
/// parser that the running binary ships.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SchemaUpdateBody {
    /// Namespace + version this upload assigned. Carried so recovery can
    /// skip re-applying an already-present (namespace, version) — without
    /// it, `schema_upload`'s auto-increment would mint a duplicate on
    /// re-replay.
    pub namespace: String,
    pub version: u32,
    /// The SCOPE the upload applied at: all-zero
    /// ([`crate::tables::scope::SPACE_BASE`]) for the tenant's
    /// namespace-wide schema, a real space for an overlay.
    ///
    /// Carried because replay must land the definitions where the live
    /// apply landed them. Without it every replayed upload would be
    /// re-applied at the base, and a space's overlay would silently
    /// become its tenant's schema on the next restart — visible to every
    /// other space, which is the one thing an overlay exists to prevent.
    pub space: [u8; 16],
    /// Schema DSL source text, as UTF-8 bytes. Recovery re-parses +
    /// re-validates + re-uploads (the version it recomputes matches
    /// `version` because replay reconstructs schema state in LSN order).
    pub blob: Vec<u8>,
    pub created_at_unix_nanos: u64,
    /// REPLACE mode: drop *all* declared predicates / relation types /
    /// extractors in the namespace before the upload (the destructive
    /// escape hatch). `false` for plain UPLOAD and for targeted DROP.
    pub replace_all: bool,
    /// DROP mode: specific declared targets to remove before the upload.
    /// Empty for UPLOAD and REPLACE.
    pub drops: Vec<SchemaDropTargetBody>,
}

// ---------------------------------------------------------------------------
// Registry bodies (space / session).
// ---------------------------------------------------------------------------

/// `SpaceCreate` (0x60) body. Recovery replays via `registry::space_create`
/// (idempotent).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SpaceCreateBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    /// Human-readable structured space string the create resolved from.
    /// Carried in the WAL so recovery restores the registry's display
    /// string verbatim (the 16-byte id is a non-invertible UUIDv5 of it).
    pub space_string: String,
    pub created_at_unix_nanos: u64,
    pub metadata: Option<Vec<u8>>,
}

/// `SpaceDelete` (0x61) body. Recovery replays via
/// `registry::space_delete_registry` (idempotent — a re-replay of a deleted
/// space is a no-op).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SpaceDeleteBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
}

/// `SessionCreate` (0x62) body. Recovery replays via
/// `registry::session_create` (idempotent).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SessionCreateBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub session_id: u64,
    pub created_at_unix_nanos: u64,
    pub title: Option<String>,
}

/// `SessionDelete` (0x63) body. Recovery replays via
/// `registry::session_delete_registry`. `hard` records the soft/hard mode the
/// handler chose for the memory cascade; the registry row removal is identical
/// either way.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SessionDeleteBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub session_id: u64,
    pub hard: bool,
}

// ---------------------------------------------------------------------------
// Encode / decode.
// ---------------------------------------------------------------------------

/// Encode any typed-graph body. rkyv serialization of an owned, fully
/// constructed value is infallible.
macro_rules! body_codec {
    ($encode:ident, $decode:ident, $ty:ty) => {
        #[doc = concat!("Encode a [`", stringify!($ty), "`] to its WAL body bytes.")]
        #[must_use]
        pub fn $encode(body: &$ty) -> Vec<u8> {
            rkyv::to_bytes::<rkyv::rancor::Error>(body)
                .expect("invariant: typed-graph body rkyv encode is infallible")
                .into_vec()
        }

        #[doc = concat!("Decode a [`", stringify!($ty), "`] from WAL body bytes.")]
        ///
        /// # Errors
        ///
        /// Returns [`PhaseBodyError::Decode`] if the bytes fail
        /// rkyv `check_bytes` validation or the deserialize fails.
        pub fn $decode(bytes: &[u8]) -> Result<$ty, PhaseBodyError> {
            // `rkyv::access` resolves the archived root from the *end* of the
            // buffer and follows relative pointers that assume the buffer is
            // aligned to the archive's alignment. The encode side returns an
            // `AlignedVec`, but a WAL record body is a `&[u8]` slice at an
            // arbitrary offset inside the larger record buffer — almost never
            // aligned. Validating that slice directly trips "pointer out of
            // bounds". Copy into an `AlignedVec` so the relative-pointer
            // arithmetic is sound.
            let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
            aligned.extend_from_slice(bytes);
            let archived = rkyv::access::<rkyv::Archived<$ty>, rkyv::rancor::Error>(&aligned)
                .map_err(|e| PhaseBodyError::Decode(e.to_string()))?;
            rkyv::deserialize::<$ty, rkyv::rancor::Error>(archived)
                .map_err(|e| PhaseBodyError::Decode(format!("{e:?}")))
        }
    };
}

body_codec!(encode_entity_create, decode_entity_create, EntityCreateBody);
body_codec!(encode_entity_update, decode_entity_update, EntityUpdateBody);
body_codec!(encode_entity_merge, decode_entity_merge, EntityMergeBody);
body_codec!(
    encode_entity_tombstone,
    decode_entity_tombstone,
    EntityTombstoneBody
);
body_codec!(encode_entity_rename, decode_entity_rename, EntityRenameBody);
body_codec!(encode_entity_kb_ref, decode_entity_kb_ref, EntityKbRefBody);
body_codec!(
    encode_entity_unmerge,
    decode_entity_unmerge,
    EntityUnmergeBody
);
body_codec!(
    encode_statement_create,
    decode_statement_create,
    StatementCreateBody
);
body_codec!(
    encode_statement_supersede,
    decode_statement_supersede,
    StatementSupersedeBody
);
body_codec!(
    encode_statement_tombstone,
    decode_statement_tombstone,
    StatementTombstoneBody
);
body_codec!(
    encode_statement_resolve_conflict,
    decode_statement_resolve_conflict,
    StatementResolveConflictBody
);
body_codec!(
    encode_statement_void,
    decode_statement_void,
    StatementVoidBody
);
body_codec!(
    encode_statement_retier,
    decode_statement_retier,
    StatementRetierBody
);
body_codec!(encode_schema_update, decode_schema_update, SchemaUpdateBody);
body_codec!(encode_space_create, decode_space_create, SpaceCreateBody);
body_codec!(encode_space_delete, decode_space_delete, SpaceDeleteBody);
body_codec!(
    encode_session_create,
    decode_session_create,
    SessionCreateBody
);
body_codec!(
    encode_session_delete,
    decode_session_delete,
    SessionDeleteBody
);

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::entity::EntityMetadata;
    use crate::tables::statement::{metadata_from_statement, tombstone_reason};
    use brain_core::{
        EntityId, EntityTypeId, EvidenceRef, ExtractorId, PredicateId, Statement, StatementKind,
        StatementObject, SubjectRef,
    };
    use smallvec::SmallVec;

    fn test_scope() -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(
            brain_core::NamespaceId::SYSTEM.raw(),
            [0xAB; 16],
        )
    }

    fn sample_entity_metadata() -> EntityMetadata {
        EntityMetadata::new_identity(
            EntityId::new(),
            test_scope(),
            EntityTypeId::from(1),
            [0x5Au8; 32],
        )
    }

    fn sample_mention_body() -> MentionBody {
        MentionBody {
            subject: [3u8; 16],
            session_id: 11,
            memory_id: brain_core::MemoryId::from_raw(42).to_be_bytes(),
            recorded_at_unix_nanos: 1_700_000_000_000_000_000,
            spelling: "Priya Patel".into(),
            attributes_blob: vec![0xDE, 0xAD, 0xBE, 0xEF],
        }
    }

    fn sample_statement_metadata() -> StatementMetadata {
        let s = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            PredicateId::from(7),
            StatementObject::Value(brain_core::StatementValue::Text("blue".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.88,
            EvidenceRef::Inline(Box::new(SmallVec::new())),
            ExtractorId::from(3),
            1_700_000_000_000_000_000,
            1,
        );
        metadata_from_statement(&s, test_scope())
    }

    #[test]
    fn entity_create_body_carries_the_mention_the_row_cannot() {
        // A create replay has to re-seal the spelling, and the identity
        // row has no name to take it from — so the body carries the
        // mention or the replay renders an unnamed entity.
        let body = EntityCreateBody {
            row: sample_entity_metadata(),
            mention: sample_mention_body(),
        };
        let bytes = encode_entity_create(&body);
        let got = decode_entity_create(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(got.mention.spelling, "Priya Patel");
        assert_eq!(
            got.mention.recorded_at_unix_nanos,
            1_700_000_000_000_000_000
        );
        assert_eq!(got.row.name_tag, [0x5Au8; 32]);
    }

    #[test]
    fn entity_update_body_round_trips() {
        let body = EntityUpdateBody {
            id: EntityId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            mention: sample_mention_body(),
        };
        let bytes = encode_entity_update(&body);
        let got = decode_entity_update(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(got.mention.spelling, "Priya Patel");
    }

    #[test]
    fn entity_kb_ref_body_round_trips() {
        for kb_ref in [Some([0x0B; 16]), None] {
            let body = EntityKbRefBody {
                id: [0x0A; 16],
                kb_ref,
                namespace_id: 3,
                space_id: [0x0C; 16],
                at_unix_nanos: 9,
            };
            let got = decode_entity_kb_ref(&encode_entity_kb_ref(&body)).unwrap();
            assert_eq!(got, body);
        }
    }

    #[test]
    fn entity_tombstone_body_round_trips() {
        let body = EntityTombstoneBody {
            id: EntityId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            at_unix_nanos: 1_700_000_000_000_000_222,
        };
        let bytes = encode_entity_tombstone(&body);
        let got = decode_entity_tombstone(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn entity_rename_body_round_trips() {
        let body = EntityRenameBody {
            id: EntityId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            mention: MentionBody {
                spelling: "Priya P. Patel".into(),
                ..sample_mention_body()
            },
        };
        let bytes = encode_entity_rename(&body);
        let got = decode_entity_rename(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn entity_unmerge_body_round_trips() {
        let body = EntityUnmergeBody {
            merged: EntityId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            actor_kind: 1,
            actor_space: [3u8; 16],
            at_unix_nanos: 1_700_000_000_000_000_456,
        };
        let bytes = encode_entity_unmerge(&body);
        let got = decode_entity_unmerge(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn entity_merge_body_round_trips_space_actor() {
        let body = EntityMergeBody {
            source: EntityId::new().to_bytes(),
            target: EntityId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            retain_aliases: true,
            retain_attributes: false,
            at_unix_nanos: 1_700_000_000_000_000_333,
            confidence: 0.95,
            reason: "duplicate detected by resolver".into(),
            actor_kind: 1,
            actor_space: [7u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        };
        let bytes = encode_entity_merge(&body);
        let got = decode_entity_merge(&bytes).unwrap();
        assert_eq!(got, body);
        assert!(got.retain_aliases);
        assert!(!got.retain_attributes);
    }

    #[test]
    fn entity_merge_body_round_trips_system_actor() {
        let body = EntityMergeBody {
            source: EntityId::new().to_bytes(),
            target: EntityId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            retain_aliases: false,
            retain_attributes: true,
            at_unix_nanos: 1_700_000_000_000_000_444,
            confidence: 0.7,
            reason: String::new(),
            actor_kind: 0,
            actor_space: [0u8; 16],
            grace_seconds: 0,
        };
        let bytes = encode_entity_merge(&body);
        let got = decode_entity_merge(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn statement_create_body_round_trips() {
        let body = StatementCreateBody {
            meta: sample_statement_metadata(),
            predicate_intern_hint: Some(("brain".into(), "likes".into())),
            evidence_overflow: Vec::new(),
        };
        let bytes = encode_statement_create(&body);
        let got = decode_statement_create(&bytes).unwrap();
        assert_eq!(got, body);
        assert!(got.predicate_intern_hint.is_some());
        assert_eq!(
            got.pinned_overflow().unwrap(),
            None,
            "an inline statement obliges replay to write no overflow row"
        );
    }

    /// A spilled statement's entries ride the body, and the id they are
    /// written under comes from `meta` — the only place it is pinned.
    #[test]
    fn statement_create_body_carries_the_overflow_entries_meta_cannot() {
        let oid = brain_core::EvidenceOverflowId::new();
        let entries: Vec<brain_core::EvidenceEntry> = (0..9u32)
            .map(|i| {
                brain_core::EvidenceEntry::from_parts(
                    brain_core::MemoryId::from_raw(u128::from(i) + 1),
                    brain_core::WriterIdentity::from_key_id(u64::from(i) + 100),
                    0.5 + (i as f32) * 0.01,
                    1_700_000_000_000_000_000 + u64::from(i),
                    ExtractorId::from(i + 1),
                )
            })
            .collect();
        let mut meta = sample_statement_metadata();
        meta.evidence_inline.clear();
        meta.evidence_overflow_id_bytes = Some(oid.to_bytes());

        let body = StatementCreateBody {
            meta,
            predicate_intern_hint: None,
            evidence_overflow: entries.iter().map(EvidenceEntryRow::from_entry).collect(),
        };
        let bytes = encode_statement_create(&body);
        let got = decode_statement_create(&bytes).unwrap();
        assert_eq!(got, body);

        let (pinned_id, pinned_entries) = got
            .pinned_overflow()
            .unwrap()
            .expect("a spilled statement obliges replay to write one row");
        assert_eq!(pinned_id, oid, "under the id meta pins, not a fresh one");
        assert_eq!(
            pinned_entries, entries,
            "with every entry's own confidence, timestamp and extractor"
        );
        assert_eq!(
            decode_from_misaligned(&bytes, decode_statement_create),
            body
        );
    }

    /// An evidence entry round-trips through the WAL record WITH its writer,
    /// inline and in overflow.
    ///
    /// **I3**: the evidence set is pinned context, and the post-append rules
    /// read its `(writer, source)` key — the by-evidence index is built from
    /// it and the confidence fold aggregates over it. A record that carried
    /// entries without their writers would replay a claim whose fifty
    /// independent corroborations had collapsed into one, so each writer is in
    /// the record. The writers here are distinct per entry: a record that
    /// dropped the column, or transposed it, cannot pass by agreeing with
    /// itself on a shared default.
    #[test]
    fn an_evidence_entry_round_trips_through_the_record_with_its_writer() {
        // Inline: the writers live on `meta.evidence_inline`.
        let inline_writers: Vec<u64> = (0..3u64).map(|i| i + 500).collect();
        let mut meta = sample_statement_metadata();
        meta.evidence_overflow_id_bytes = None;
        meta.evidence_inline = inline_writers
            .iter()
            .enumerate()
            .map(|(i, w)| EvidenceEntryRow {
                memory_id_bytes: brain_core::MemoryId::from_raw(i as u128 + 1).to_be_bytes(),
                writer_key_id: *w,
                confidence_milli: 700,
                timestamp_unix_nanos: 1_700_000_000_000_000_000,
                extractor_id: 0,
            })
            .collect();
        let body = StatementCreateBody {
            meta,
            predicate_intern_hint: None,
            evidence_overflow: Vec::new(),
        };
        let got = decode_statement_create(&encode_statement_create(&body)).unwrap();
        assert_eq!(
            got.meta
                .evidence_inline
                .iter()
                .map(|e| e.writer_key_id)
                .collect::<Vec<_>>(),
            inline_writers,
            "the inline entries' writers survive the record, in order"
        );

        // Overflow: the writers ride the body's own entry list, and the
        // entries a replay would write back carry them.
        let oid = brain_core::EvidenceOverflowId::new();
        let overflow_writers: Vec<u64> = (0..9u64).map(|i| i + 900).collect();
        let mut meta = sample_statement_metadata();
        meta.evidence_inline.clear();
        meta.evidence_overflow_id_bytes = Some(oid.to_bytes());
        let body = StatementCreateBody {
            meta,
            predicate_intern_hint: None,
            evidence_overflow: overflow_writers
                .iter()
                .enumerate()
                .map(|(i, w)| EvidenceEntryRow {
                    memory_id_bytes: brain_core::MemoryId::from_raw(i as u128 + 1).to_be_bytes(),
                    writer_key_id: *w,
                    confidence_milli: 700,
                    timestamp_unix_nanos: 1_700_000_000_000_000_000,
                    extractor_id: 0,
                })
                .collect(),
        };
        let got = decode_statement_create(&encode_statement_create(&body)).unwrap();
        let (_, entries) = got.pinned_overflow().unwrap().expect("a pinned row");
        assert_eq!(
            entries
                .iter()
                .map(|e| e.writer.key_id())
                .collect::<Vec<_>>(),
            overflow_writers,
            "the overflow entries' writers survive the record, in order"
        );

        // The writer is IN the encoding, not derived beside it: two records
        // differing only in an entry's writer are different records. This is
        // what makes a record that omits the column a record this build cannot
        // read, rather than one it reads with the column defaulted — the
        // segment format version refuses such a record outright, and this is
        // the half of that refusal the body layer owns.
        let mut other = body.clone();
        other.evidence_overflow[0].writer_key_id += 1;
        assert_ne!(
            encode_statement_create(&body),
            encode_statement_create(&other),
            "the citing writer must be part of the record's bytes"
        );

        // And a record truncated anywhere inside those bytes is refused,
        // never partially read: a short record would otherwise replay a claim
        // citing fewer sources than it had.
        let bytes = encode_statement_create(&body);
        assert!(
            decode_statement_create(&bytes[..bytes.len() - 1]).is_err(),
            "a truncated record is refused"
        );
    }

    /// Neither half of the overflow pair is legal alone: the id with no
    /// entries is the gap the field closes, and entries with no id would
    /// write a row nothing cites.
    #[test]
    fn a_half_present_overflow_pair_is_refused() {
        let mut meta = sample_statement_metadata();
        meta.evidence_inline.clear();
        meta.evidence_overflow_id_bytes = Some(brain_core::EvidenceOverflowId::new().to_bytes());
        let id_without_entries = StatementCreateBody {
            meta,
            predicate_intern_hint: None,
            evidence_overflow: Vec::new(),
        };
        assert!(matches!(
            id_without_entries.pinned_overflow(),
            Err(PhaseBodyError::Evidence(_))
        ));

        let entries_without_id = StatementCreateBody {
            meta: sample_statement_metadata(),
            predicate_intern_hint: None,
            evidence_overflow: vec![EvidenceEntryRow {
                memory_id_bytes: [1u8; 16],
                writer_key_id: 100,
                confidence_milli: 900,
                timestamp_unix_nanos: 1,
                extractor_id: 1,
            }],
        };
        assert!(matches!(
            entries_without_id.pinned_overflow(),
            Err(PhaseBodyError::Evidence(_))
        ));
    }

    #[test]
    fn statement_supersede_body_round_trips() {
        let body = StatementSupersedeBody {
            old_id: brain_core::StatementId::new().to_bytes(),
            new: sample_statement_metadata(),
            at_unix_nanos: 1_700_000_000_000_000_555,
            evidence_overflow: Vec::new(),
        };
        let bytes = encode_statement_supersede(&body);
        let got = decode_statement_supersede(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(
            body.pinned_overflow().unwrap(),
            None,
            "an inline replacement obliges replay to write no overflow row"
        );
    }

    /// The replacement's overflow entries survive the misaligned slice a
    /// WAL body always is, same as the create's.
    #[test]
    fn statement_supersede_body_carries_the_replacements_overflow_entries() {
        let oid = brain_core::EvidenceOverflowId::new();
        let mut meta = sample_statement_metadata();
        meta.evidence_inline.clear();
        meta.evidence_overflow_id_bytes = Some(oid.to_bytes());
        let body = StatementSupersedeBody {
            old_id: brain_core::StatementId::new().to_bytes(),
            new: meta,
            at_unix_nanos: 1_700_000_000_000_000_557,
            evidence_overflow: (0..11u32)
                .map(|i| EvidenceEntryRow {
                    memory_id_bytes: brain_core::MemoryId::from_raw(u128::from(i) + 1)
                        .to_be_bytes(),
                    writer_key_id: u64::from(i) + 100,
                    confidence_milli: 500 + i as u16,
                    timestamp_unix_nanos: 1_700_000_000_000_000_000 + u64::from(i),
                    extractor_id: i + 1,
                })
                .collect(),
        };
        let bytes = encode_statement_supersede(&body);
        assert_eq!(decode_statement_supersede(&bytes).unwrap(), body);
        let got = decode_from_misaligned(&bytes, decode_statement_supersede);
        assert_eq!(got, body);
        let (pinned_id, entries) = got.pinned_overflow().unwrap().expect("one row to write");
        assert_eq!(pinned_id, oid);
        assert_eq!(entries.len(), 11);
    }

    #[test]
    fn statement_tombstone_body_round_trips() {
        let body = StatementTombstoneBody {
            id: brain_core::StatementId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            reason: tombstone_reason::USER_REQUEST,
            at_unix_nanos: 1_700_000_000_000_000_666,
        };
        let bytes = encode_statement_tombstone(&body);
        let got = decode_statement_tombstone(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn schema_update_body_round_trips() {
        let body = SchemaUpdateBody {
            namespace: "acme".into(),
            version: 3,
            space: crate::tables::scope::SPACE_BASE,
            blob: b"entity Person { name: text }".to_vec(),
            created_at_unix_nanos: 1_700_000_000_000_000_777,
            replace_all: false,
            drops: Vec::new(),
        };
        let bytes = encode_schema_update(&body);
        let got = decode_schema_update(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(got.blob, b"entity Person { name: text }".to_vec());
        assert_eq!(got.version, 3);
    }

    #[test]
    fn decode_rejects_garbage_bytes() {
        let err = decode_entity_tombstone(&[0xFF, 0x00, 0x13, 0x37]);
        assert!(matches!(err, Err(PhaseBodyError::Decode(_))));
    }

    /// Regression: during recovery the body is a `&[u8]` slice carved out
    /// of a larger WAL record buffer, so it lands on an arbitrary
    /// (almost-never-aligned) address. Decoding such a slice directly used
    /// to trip rkyv's "pointer out of bounds" because `check_archived_root`
    /// assumes the buffer is aligned to the archive's alignment. The decode
    /// now copies into an `AlignedVec` first. This test reproduces the
    /// recovery layout by placing each encoded body at a deliberately odd
    /// offset inside a backing buffer and decoding from the misaligned
    /// sub-slice.
    fn decode_from_misaligned<T, F>(bytes: &[u8], decode: F) -> T
    where
        F: Fn(&[u8]) -> Result<T, PhaseBodyError>,
    {
        // Prefix with 1 byte to force an odd start offset, then decode the
        // tail sub-slice — the same shape a WAL body slice has.
        let mut backing = Vec::with_capacity(bytes.len() + 1);
        backing.push(0xAB);
        backing.extend_from_slice(bytes);
        decode(&backing[1..]).expect("misaligned decode must succeed")
    }

    #[test]
    fn entity_create_body_decodes_from_misaligned_slice() {
        let body = EntityCreateBody {
            row: sample_entity_metadata(),
            mention: sample_mention_body(),
        };
        let bytes = encode_entity_create(&body);
        let got = decode_from_misaligned(&bytes, decode_entity_create);
        assert_eq!(got, body);
    }

    #[test]
    fn statement_create_body_decodes_from_misaligned_slice() {
        let body = StatementCreateBody {
            meta: sample_statement_metadata(),
            predicate_intern_hint: Some(("brain".into(), "likes".into())),
            evidence_overflow: Vec::new(),
        };
        let bytes = encode_statement_create(&body);
        let got = decode_from_misaligned(&bytes, decode_statement_create);
        assert_eq!(got, body);
    }

    #[test]
    fn entity_merge_body_decodes_from_misaligned_slice() {
        let body = EntityMergeBody {
            source: EntityId::new().to_bytes(),
            target: EntityId::new().to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            retain_aliases: true,
            retain_attributes: false,
            at_unix_nanos: 1_700_000_000_000_000_333,
            confidence: 0.95,
            reason: "duplicate detected by resolver".into(),
            actor_kind: 1,
            actor_space: [7u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        };
        let bytes = encode_entity_merge(&body);
        let got = decode_from_misaligned(&bytes, decode_entity_merge);
        assert_eq!(got, body);
    }

    #[test]
    fn schema_update_body_decodes_from_misaligned_slice() {
        let body = SchemaUpdateBody {
            namespace: "acme".into(),
            version: 3,
            space: crate::tables::scope::SPACE_BASE,
            blob: b"entity Person { name: text }".to_vec(),
            created_at_unix_nanos: 1_700_000_000_000_000_777,
            replace_all: false,
            drops: Vec::new(),
        };
        let bytes = encode_schema_update(&body);
        let got = decode_from_misaligned(&bytes, decode_schema_update);
        assert_eq!(got, body);
    }

    // ----- The three currency-moving bodies (§6c) --------------------

    #[test]
    fn statement_resolve_conflict_body_round_trips() {
        let body = StatementResolveConflictBody {
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            subject: EntityId::new().to_bytes(),
            predicate_id: 44,
            survivor: brain_core::StatementId::new().to_bytes(),
            at_unix_nanos: 1_700_000_000_000_001_111,
        };
        let bytes = encode_statement_resolve_conflict(&body);
        let got = decode_statement_resolve_conflict(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(got.scope(), test_scope());
        assert_eq!(
            decode_from_misaligned(&bytes, decode_statement_resolve_conflict),
            body
        );
    }

    /// The revert list is the half of the void that replay cannot re-derive,
    /// so a body that lost it would be a body that lost the operation.
    #[test]
    fn statement_void_body_round_trips_with_its_revert_list() {
        let body = StatementVoidBody {
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            id: brain_core::StatementId::new().to_bytes(),
            caused_end_unix_nanos: Some(1_700_000_000_000_002_222),
            displaced: vec![
                brain_core::StatementId::new().to_bytes(),
                brain_core::StatementId::new().to_bytes(),
            ],
            at_unix_nanos: 1_700_000_000_000_003_333,
        };
        let bytes = encode_statement_void(&body);
        let got = decode_statement_void(&bytes).unwrap();
        assert_eq!(got.displaced, body.displaced, "the revert list survives");
        assert_eq!(got.caused_end_unix_nanos, body.caused_end_unix_nanos);
        assert_eq!(got, body);
        assert_eq!(decode_from_misaligned(&bytes, decode_statement_void), body);
    }

    /// A void of a claim with no `valid_from` has nothing to revert, and the
    /// `None` must survive as `None` — `Some(0)` would read as an interval
    /// ending at the unix epoch.
    #[test]
    fn statement_void_body_round_trips_an_absent_caused_end() {
        let body = StatementVoidBody {
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            id: brain_core::StatementId::new().to_bytes(),
            caused_end_unix_nanos: None,
            displaced: Vec::new(),
            at_unix_nanos: 1_700_000_000_000_004_444,
        };
        let bytes = encode_statement_void(&body);
        let got = decode_statement_void(&bytes).unwrap();
        assert_eq!(got.caused_end_unix_nanos, None);
        assert_eq!(got, body);
    }

    #[test]
    fn statement_retier_body_round_trips_every_tier() {
        for tier in [
            brain_core::TrustTier::Reported,
            brain_core::TrustTier::Observed,
            brain_core::TrustTier::Asserted,
            brain_core::TrustTier::Curated,
        ] {
            let body = StatementRetierBody {
                namespace_id: test_scope().namespace_id,
                space_id: test_scope().space_id_bytes,
                id: brain_core::StatementId::new().to_bytes(),
                new_tier: crate::statement::resolve::tier_to_byte(tier),
                at_unix_nanos: 1_700_000_000_000_005_555,
            };
            let bytes = encode_statement_retier(&body);
            let got = decode_statement_retier(&bytes).unwrap();
            assert_eq!(got, body);
            assert_eq!(
                crate::statement::resolve::tier_from_byte(got.new_tier),
                Some(tier)
            );
            assert_eq!(
                decode_from_misaligned(&bytes, decode_statement_retier),
                body
            );
        }
    }
}
