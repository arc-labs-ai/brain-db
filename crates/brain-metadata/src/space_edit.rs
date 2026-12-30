//! Corrections to a space's claims and entity graph.
//!
//! Every correction is one `SpaceEdit` WAL record for one
//! `(namespace, space)`. The space owner's write lane checks the edit in a
//! transaction it rolls back, appends the record, then commits the edit to
//! the generation at that record's LSN and answers. Replay commits the same
//! record again and meets its receipt, so a correction lands once.
//!
//! Each operation runs the primitive the namespace path already runs:
//! supersede, tombstone, retract, void, resolve-conflict and retier for
//! claims; merge, unmerge, rename, spelling additions and tombstone for
//! entities; supersede and tombstone for relations. A request id names one edit: the same id with the same digest is
//! an exact repeat, and with a different digest it is refused.
//!
//! An edit carries every input its operation reads that the generation does
//! not hold — the instant, the writer, the minted statement id, the rows a
//! void restores — so a replay re-executes it to the same rows.

mod answer;
mod entity;
mod receipt;
mod relation;

#[cfg(test)]
mod tests;

use crate::StatementWriteTransaction;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::truth::{Currency, Polarity, TrustTier, WriterChannel};
use brain_core::{
    EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId, PredicateId,
    RelationId, RequestId, SessionId, Statement, StatementId, StatementKind, StatementObject,
    SubjectId, SubjectRef, TombstoneReason, INLINE_EVIDENCE_CAP,
};
use brain_storage::wal::payload::ClaimWriter;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadableTable, WriteTransaction};

use crate::entity::duplicates::MergeProposalError;
use crate::entity::merge::EntityMergeOpError;
use crate::entity::ops::EntityOpError;
use crate::recovery::currency::{
    retier_statement, void_statement, RetierOutcome, VoidOutcome, RETROACTIVELY_VOIDED,
};
use crate::relation::ops::RelationOpError;
use crate::space_derivation::{
    track_lexical_change, LexicalSubject, PendingLexicalChange, SpaceDerivationError,
};
use crate::space_forget_cascade::{withdraw_fact_projections, RelationWithdrawal};
use crate::space_history::{
    append_history, HistoryActor, HistoryChange, HistoryEvent, HistoryEvidence, HistoryStatement,
    HistoryStoreError,
};
use crate::statement::{
    contest_claims, contest_resolve, currency_from_byte, statement_retract,
    statement_schema_version, statement_supersede, statement_tombstone, StatementOpError,
};
use crate::tables::entity_mention::EntityKeys;
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    evidence_overflow_key, statement_from_metadata, OpenStatementRows, StatementMetadata,
    EVIDENCE_OVERFLOW_TABLE,
};

pub use answer::SpaceEditAnswer;
pub use entity::{
    EntityMergeTerms, EntitySpelling, EntitySpellings, ENTITY_ATTRIBUTES_MAX_BYTES,
    ENTITY_SPELLINGS_MAX, ENTITY_SPELLING_MAX_BYTES, MERGE_GRACE_MAX_SECONDS,
    MERGE_REASON_MAX_BYTES,
};
pub use receipt::{materialize_space_edit_receipts, read_space_edit_receipt, SpaceEditReceipt};
pub use relation::{RelationReplacement, RelationReplacementFields};

/// The most claims one void may restore.
pub const VOID_DISPLACED_MAX: usize = 64;

/// An edit that is malformed on its own, before any row is read.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SpaceEditInvalid {
    #[error("edit requires a user namespace")]
    SystemNamespace,
    #[error("edit request digest must be nonzero")]
    ZeroDigest,
    #[error("edit names a nil statement id")]
    NilStatement,
    #[error("edit names a nil subject entity")]
    NilSubject,
    #[error("a supersede must mint a statement id other than the one it replaces")]
    SupersedeSelf,
    #[error("claim kind Custom({byte}) aliases a built-in kind byte")]
    NonCanonicalKind { byte: u8 },
    #[error("an Event claim cannot supersede or be superseded")]
    EventKind,
    #[error("claim confidence must be finite and in [0, 1]")]
    Confidence,
    #[error("claim evidence must contain 1..={INLINE_EVIDENCE_CAP} distinct memories")]
    EvidenceCount,
    #[error("claim evidence memory {:032x} belongs to another namespace", .0.raw())]
    ForeignEvidence(MemoryId),
    #[error("validity interval is empty: valid_to must be greater than valid_from")]
    Validity,
    #[error("tombstone reason {0:?} is not one a caller may name")]
    TombstoneReason(TombstoneReason),
    #[error("a void restores 0..={VOID_DISPLACED_MAX} distinct claims other than its target")]
    Displaced,
    #[error("edit names a nil entity id")]
    NilEntity,
    #[error("edit names a nil relation id")]
    NilRelation,
    #[error("an entity spelling must be non-blank and at most {ENTITY_SPELLING_MAX_BYTES} bytes")]
    Spelling,
    #[error("an entity update adds 1..={ENTITY_SPELLINGS_MAX} distinct spellings")]
    SpellingCount,
    #[error("entity attributes exceed {ENTITY_ATTRIBUTES_MAX_BYTES} bytes")]
    Attributes,
    #[error("an entity cannot be merged into itself")]
    MergeSelf,
    #[error("merge confidence must be finite and at least the merge threshold")]
    MergeConfidence,
    #[error("merge reason exceeds {MERGE_REASON_MAX_BYTES} bytes")]
    MergeReason,
    #[error("merge grace period exceeds {MERGE_GRACE_MAX_SECONDS} seconds")]
    MergeGrace,
    #[error("a relation supersede must mint a relation id other than the one it replaces")]
    RelationSupersedeSelf,
    #[error("relation evidence must contain 0..={INLINE_EVIDENCE_CAP} distinct memories")]
    RelationEvidence,
}

/// An edit the generation's current rows refuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpaceEditRefusal {
    #[error("statement {0:?} is contested; use STATEMENT_RESOLVE_CONFLICT")]
    Contested(StatementId),
    #[error("no open contest over the cell")]
    NoOpenContest,
}

/// Stored edit data is corrupt when a receipt is inconsistent with its key,
/// its owner or the request repeating it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpaceEditCorruption {
    #[error("edit request id was repeated with different content")]
    ConflictingRepeat,
    #[error("edit receipt encoding is invalid")]
    ReceiptEncoding,
    #[error("edit receipt belongs to another owner")]
    WrongOwner,
    #[error("edit receipt request key does not match its row")]
    RequestKeyMismatch,
}

/// An edit was refused or met a storage fault.
#[derive(Debug, thiserror::Error)]
pub enum SpaceEditError {
    #[error("invalid edit: {0}")]
    Invalid(#[from] SpaceEditInvalid),
    #[error("edit refused: {0}")]
    Refused(#[from] SpaceEditRefusal),
    #[error("space edit requires the actual WAL sequence number")]
    MissingLsn,
    #[error("space edit corruption: {0}")]
    Corruption(#[from] SpaceEditCorruption),
    #[error("statement operation: {0}")]
    Statement(#[from] StatementOpError),
    #[error("entity operation: {0}")]
    Entity(#[from] EntityOpError),
    #[error("entity merge: {0}")]
    EntityMerge(#[from] EntityMergeOpError),
    #[error("merge proposals: {0}")]
    MergeProposal(#[from] MergeProposalError),
    #[error("relation operation: {0}")]
    Relation(#[from] RelationOpError),
    #[error("fact projection withdrawal: {0}")]
    Projection(#[source] Box<SpaceDerivationError>),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("edit lexical change: {0}")]
    LexicalChange(#[from] crate::space_settlement::SettlementError),
}

/// The operation an edit names; its byte is stored in the edit's receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceEditKind {
    Supersede,
    Tombstone,
    Retract,
    Void,
    ResolveConflict,
    Retier,
    EntityUpdate,
    EntityRename,
    EntityMerge,
    EntityUnmerge,
    EntityTombstone,
    RelationSupersede,
    RelationTombstone,
}

impl SpaceEditKind {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Supersede => 1,
            Self::Tombstone => 2,
            Self::Retract => 3,
            Self::Void => 4,
            Self::ResolveConflict => 5,
            Self::Retier => 6,
            Self::EntityUpdate => 7,
            Self::EntityRename => 8,
            Self::EntityMerge => 9,
            Self::EntityUnmerge => 10,
            Self::EntityTombstone => 11,
            Self::RelationSupersede => 12,
            Self::RelationTombstone => 13,
        }
    }

    #[must_use]
    pub const fn from_u8(byte: u8) -> Option<Self> {
        Some(match byte {
            1 => Self::Supersede,
            2 => Self::Tombstone,
            3 => Self::Retract,
            4 => Self::Void,
            5 => Self::ResolveConflict,
            6 => Self::Retier,
            7 => Self::EntityUpdate,
            8 => Self::EntityRename,
            9 => Self::EntityMerge,
            10 => Self::EntityUnmerge,
            11 => Self::EntityTombstone,
            12 => Self::RelationSupersede,
            13 => Self::RelationTombstone,
            _ => return None,
        })
    }
}

/// The fields of the claim a supersede writes in place of the old one. Its
/// subject and predicate are the old claim's.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplacementFields {
    /// Minted before the WAL record, so a replay writes the same row.
    pub statement_id: StatementId,
    pub kind: StatementKind,
    pub object: StatementObject,
    pub confidence: f32,
    pub evidence: Vec<MemoryId>,
    /// An absent start ends the old claim at the edit's instant.
    pub valid_from_unix_nanos: Option<u64>,
    pub valid_to_unix_nanos: Option<u64>,
    pub extractor_id: ExtractorId,
    pub session_id: SessionId,
    /// 0 is stored as 1.
    pub schema_version: u32,
}

/// A validated replacement claim: a canonical non-Event kind, a confidence in
/// `[0, 1]`, 1..=8 distinct evidence memories and a non-empty interval.
#[derive(Debug, Clone, PartialEq)]
pub struct Replacement {
    fields: ReplacementFields,
}

impl Replacement {
    pub fn new(mut fields: ReplacementFields) -> Result<Self, SpaceEditInvalid> {
        if fields.statement_id.to_bytes() == [0; 16] {
            return Err(SpaceEditInvalid::NilStatement);
        }
        if !fields.kind.is_canonical() {
            return Err(SpaceEditInvalid::NonCanonicalKind {
                byte: fields.kind.as_u8(),
            });
        }
        if fields.kind == StatementKind::Event {
            return Err(SpaceEditInvalid::EventKind);
        }
        if !fields.confidence.is_finite() || !(0.0..=1.0).contains(&fields.confidence) {
            return Err(SpaceEditInvalid::Confidence);
        }
        // -0.0 is stored as 0.0, so equal confidences store the same bits.
        fields.confidence += 0.0;
        let unique: HashSet<_> = fields.evidence.iter().copied().collect();
        if fields.evidence.is_empty()
            || fields.evidence.len() > INLINE_EVIDENCE_CAP
            || unique.len() != fields.evidence.len()
        {
            return Err(SpaceEditInvalid::EvidenceCount);
        }
        if let (Some(from), Some(to)) = (fields.valid_from_unix_nanos, fields.valid_to_unix_nanos) {
            if from >= to {
                return Err(SpaceEditInvalid::Validity);
            }
        }
        fields.schema_version = statement_schema_version(fields.schema_version);
        Ok(Self { fields })
    }

    #[must_use]
    pub fn fields(&self) -> &ReplacementFields {
        &self.fields
    }
}

/// The claim, entity and relation operations a space edit performs.
#[derive(Debug, Clone, PartialEq)]
pub enum SpaceEditOp {
    /// Replace `old` with a new claim in the same cell, extending its chain.
    Supersede { old: StatementId, new: Replacement },
    /// Retire a claim for a caller-supplied reason, keeping it on record.
    Tombstone {
        id: StatementId,
        reason: TombstoneReason,
    },
    /// Withdraw a claim for physical reclamation after the grace period.
    Retract { id: StatementId },
    /// Record that a claim was never true and restore the claims it displaced
    /// whose end it caused. `displaced` is read from the snapshot the edit
    /// was staged on.
    Void {
        id: StatementId,
        caused_end_unix_nanos: Option<u64>,
        displaced: Vec<StatementId>,
    },
    /// Close the open contest over a cell in favour of one contesting claim.
    ResolveConflict {
        subject: EntityId,
        predicate: PredicateId,
        survivor: StatementId,
    },
    /// Move a claim's provenance tier.
    Retier {
        id: StatementId,
        new_tier: TrustTier,
    },
    /// Record spellings of an entity as the edit subject's mentions; a
    /// spelling other than the identity resolves as an alias.
    EntityUpdate {
        id: EntityId,
        session: SessionId,
        spellings: EntitySpellings,
    },
    /// Move an entity's identity to a new spelling; the old one stays an
    /// alias of the same entity.
    EntityRename {
        id: EntityId,
        session: SessionId,
        spelling: EntitySpelling,
    },
    /// Redirect `merged` to `survivor`, rerouting its claims and relations.
    EntityMerge {
        survivor: EntityId,
        merged: EntityId,
        terms: EntityMergeTerms,
    },
    /// Reverse the merge of `merged` within its grace period.
    EntityUnmerge { merged: EntityId },
    /// Retire an entity from resolution, keeping its row on record.
    EntityTombstone { id: EntityId },
    /// Replace `old` with a relation of the same type and endpoints,
    /// extending its chain.
    RelationSupersede {
        old: RelationId,
        new: RelationReplacement,
    },
    /// Retire a relation, keeping it on record.
    RelationTombstone { id: RelationId },
}

impl SpaceEditOp {
    #[must_use]
    pub fn kind(&self) -> SpaceEditKind {
        match self {
            Self::Supersede { .. } => SpaceEditKind::Supersede,
            Self::Tombstone { .. } => SpaceEditKind::Tombstone,
            Self::Retract { .. } => SpaceEditKind::Retract,
            Self::Void { .. } => SpaceEditKind::Void,
            Self::ResolveConflict { .. } => SpaceEditKind::ResolveConflict,
            Self::Retier { .. } => SpaceEditKind::Retier,
            Self::EntityUpdate { .. } => SpaceEditKind::EntityUpdate,
            Self::EntityRename { .. } => SpaceEditKind::EntityRename,
            Self::EntityMerge { .. } => SpaceEditKind::EntityMerge,
            Self::EntityUnmerge { .. } => SpaceEditKind::EntityUnmerge,
            Self::EntityTombstone { .. } => SpaceEditKind::EntityTombstone,
            Self::RelationSupersede { .. } => SpaceEditKind::RelationSupersede,
            Self::RelationTombstone { .. } => SpaceEditKind::RelationTombstone,
        }
    }

    fn validate(&self, namespace: NamespaceId) -> Result<(), SpaceEditInvalid> {
        let nil = |id: &StatementId| id.to_bytes() == [0; 16];
        match self {
            Self::Supersede { old, new } => {
                if nil(old) {
                    return Err(SpaceEditInvalid::NilStatement);
                }
                if *old == new.fields.statement_id {
                    return Err(SpaceEditInvalid::SupersedeSelf);
                }
                if let Some(foreign) = new
                    .fields
                    .evidence
                    .iter()
                    .find(|memory| memory.namespace() != namespace)
                {
                    return Err(SpaceEditInvalid::ForeignEvidence(*foreign));
                }
            }
            Self::Tombstone { id, reason } => {
                if nil(id) {
                    return Err(SpaceEditInvalid::NilStatement);
                }
                if !reason.is_caller_supplied() {
                    return Err(SpaceEditInvalid::TombstoneReason(*reason));
                }
            }
            Self::Retract { id } | Self::Retier { id, .. } => {
                if nil(id) {
                    return Err(SpaceEditInvalid::NilStatement);
                }
            }
            Self::Void { id, displaced, .. } => {
                if nil(id) {
                    return Err(SpaceEditInvalid::NilStatement);
                }
                let unique: HashSet<_> = displaced.iter().copied().collect();
                if displaced.len() > VOID_DISPLACED_MAX
                    || unique.len() != displaced.len()
                    || unique.contains(id)
                    || displaced.iter().any(nil)
                {
                    return Err(SpaceEditInvalid::Displaced);
                }
            }
            Self::ResolveConflict {
                subject, survivor, ..
            } => {
                if subject.to_bytes() == [0; 16] {
                    return Err(SpaceEditInvalid::NilSubject);
                }
                if nil(survivor) {
                    return Err(SpaceEditInvalid::NilStatement);
                }
            }
            Self::EntityUpdate { id, .. }
            | Self::EntityRename { id, .. }
            | Self::EntityUnmerge { merged: id }
            | Self::EntityTombstone { id } => {
                if id.to_bytes() == [0; 16] {
                    return Err(SpaceEditInvalid::NilEntity);
                }
            }
            Self::EntityMerge {
                survivor, merged, ..
            } => {
                if survivor.to_bytes() == [0; 16] || merged.to_bytes() == [0; 16] {
                    return Err(SpaceEditInvalid::NilEntity);
                }
                if survivor == merged {
                    return Err(SpaceEditInvalid::MergeSelf);
                }
            }
            Self::RelationSupersede { old, new } => {
                if old.to_bytes() == [0; 16] {
                    return Err(SpaceEditInvalid::NilRelation);
                }
                if *old == new.fields().relation_id {
                    return Err(SpaceEditInvalid::RelationSupersedeSelf);
                }
                if let Some(foreign) = new
                    .fields()
                    .evidence
                    .iter()
                    .find(|memory| memory.namespace() != namespace)
                {
                    return Err(SpaceEditInvalid::ForeignEvidence(*foreign));
                }
            }
            Self::RelationTombstone { id } => {
                if id.to_bytes() == [0; 16] {
                    return Err(SpaceEditInvalid::NilRelation);
                }
            }
        }
        Ok(())
    }
}

/// Who asked for an edit, when, and under which request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceEditOrigin {
    pub identity: SpaceIdentity,
    pub namespace: NamespaceId,
    pub request_id: RequestId,
    /// Nonzero; it binds the request id to the request's content.
    pub request_digest: [u8; 32],
    /// The instant every row the edit writes is stamped with.
    pub at_unix_nanos: u64,
    /// The authenticated writer; a replacement claim is stored under its tier.
    pub writer: ClaimWriter,
    /// The subject the edit is made for.
    pub subject: Option<SubjectId>,
}

/// One validated correction to a space, ready to check and commit.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceEdit {
    origin: SpaceEditOrigin,
    op: SpaceEditOp,
}

impl SpaceEdit {
    /// Refuses a system namespace, a zero digest, nil ids, a tombstone reason
    /// only the server stamps, a supersede citing another namespace's memory,
    /// a void restoring more than [`VOID_DISPLACED_MAX`] claims, a self-merge
    /// and a relation supersede that reuses the old relation's id.
    pub fn new(origin: SpaceEditOrigin, op: SpaceEditOp) -> Result<Self, SpaceEditInvalid> {
        if origin.namespace.is_system() {
            return Err(SpaceEditInvalid::SystemNamespace);
        }
        if origin.request_digest == [0; 32] {
            return Err(SpaceEditInvalid::ZeroDigest);
        }
        op.validate(origin.namespace)?;
        Ok(Self { origin, op })
    }

    #[must_use]
    pub fn origin(&self) -> &SpaceEditOrigin {
        &self.origin
    }

    #[must_use]
    pub fn op(&self) -> &SpaceEditOp {
        &self.op
    }

    fn scope(&self) -> RowScope {
        RowScope::from_bytes(
            self.origin.namespace.raw(),
            self.origin.identity.space().into(),
        )
    }
}

/// How committing an edit ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceEditOutcome {
    /// The edit changed the space at this commit.
    Applied(SpaceEditAnswer),
    /// The receipt already held this request with the same digest; nothing
    /// changed, and the stored answer is returned with the instant the first
    /// commit was stamped with.
    ExactRepeat {
        answer: SpaceEditAnswer,
        at_unix_nanos: u64,
    },
}

impl SpaceEditOutcome {
    /// The answer, whether the edit applied now or earlier.
    #[must_use]
    pub fn answer(&self) -> &SpaceEditAnswer {
        match self {
            Self::Applied(answer) | Self::ExactRepeat { answer, .. } => answer,
        }
    }

    /// The instant the answer is stamped with: `edit`'s own when it applied
    /// now, the first commit's when it is an exact repeat, so a repeat answers
    /// exactly what the first commit answered.
    #[must_use]
    pub fn at_unix_nanos(&self, edit: &SpaceEdit) -> u64 {
        match self {
            Self::Applied(_) => edit.origin.at_unix_nanos,
            Self::ExactRepeat { at_unix_nanos, .. } => *at_unix_nanos,
        }
    }
}

/// A committed edit: how it ended, and the memories whose evidenced facts
/// it added, superseded or withdrew. A memory's lexical document carries the
/// derived texts of the facts it evidences, so each of these memories'
/// documents changes with the edit. An exact repeat changed no memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceEditCommit {
    outcome: SpaceEditOutcome,
    fact_sources: Vec<MemoryId>,
}

impl SpaceEditCommit {
    #[must_use]
    pub fn outcome(&self) -> &SpaceEditOutcome {
        &self.outcome
    }

    /// The memories whose evidenced facts the edit changed, in id order.
    #[must_use]
    pub fn fact_sources(&self) -> &[MemoryId] {
        &self.fact_sources
    }

    #[must_use]
    pub fn into_parts(self) -> (SpaceEditOutcome, Vec<MemoryId>) {
        (self.outcome, self.fact_sources)
    }
}

/// Runs `edit` in `txn` and answers what committing it would answer. The
/// caller rolls `txn` back. A request id already on record answers its stored
/// answer; under a different digest or operation it is corruption.
pub fn check_space_edit(
    txn: &StatementWriteTransaction,
    edit: &SpaceEdit,
    keys: &dyn EntityKeys,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    if let Some(receipt) = receipt::repeat_of(txn, edit)? {
        return Ok(receipt.answer());
    }
    apply_op(txn, edit, keys, &mut EditHistory::new(edit))
}

/// Applies `edit` and its receipt, advances the generation's next LSN past
/// `lsn`, and commits `txn` as one atomic step. A refusal commits nothing. A
/// request id already on record changes nothing but the next LSN.
pub fn commit_space_edit(
    txn: StatementWriteTransaction,
    edit: &SpaceEdit,
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<SpaceEditCommit, SpaceEditError> {
    if lsn.raw() == 0 {
        return Err(SpaceEditError::MissingLsn);
    }
    let mut fact_sources = Vec::new();
    let outcome = match receipt::repeat_of(&txn, edit)? {
        Some(receipt) => SpaceEditOutcome::ExactRepeat {
            answer: receipt.answer(),
            at_unix_nanos: receipt.at_unix_nanos(),
        },
        None => {
            let mut history = EditHistory::new(edit);
            let answer = txn.with_graph_versions(edit.scope(), SpaceEditError::from, |txn| {
                apply_op(txn, edit, keys, &mut history)
            })?;
            let recorded_at = txn.stage_statement_publication(
                edit.scope(),
                lsn,
                0,
                edit.origin.at_unix_nanos,
                Some(keys),
            )?;
            fact_sources = history.memories();
            history.append(&txn, lsn, recorded_at)?;
            receipt::write(&txn, edit, lsn, &answer)?;
            if let SpaceEditAnswer::Superseded { new, .. } = answer {
                track_lexical_change(
                    &txn,
                    PendingLexicalChange::new(lsn, LexicalSubject::Fact(new)),
                )?;
            }
            SpaceEditOutcome::Applied(answer)
        }
    };
    {
        let mut table = txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?;
        let current = table.get(&())?.map_or(0, |value| value.value());
        table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    }
    txn.commit()?;
    Ok(SpaceEditCommit {
        outcome,
        fact_sources,
    })
}

struct EditHistory {
    scope: RowScope,
    actor: Option<HistoryActor>,
    events: HashMap<MemoryId, Vec<HistoryEvent>>,
}

impl EditHistory {
    fn new(edit: &SpaceEdit) -> Self {
        Self {
            scope: edit.scope(),
            actor: edit
                .origin
                .subject
                .map(|subject| HistoryActor::Subject(subject.to_bytes())),
            events: HashMap::new(),
        }
    }

    fn record(
        &mut self,
        txn: &WriteTransaction,
        memories: impl IntoIterator<Item = [u8; 16]>,
        change: HistoryChange,
    ) -> Result<(), SpaceEditError> {
        let rows = txn.open_table(MEMORIES_TABLE)?;
        let event = HistoryEvent {
            change,
            by_memory: None,
            actor: self.actor,
        };
        let mut seen = HashSet::new();
        for key in memories {
            if !seen.insert(key) {
                continue;
            }
            if rows.get(key)?.is_some_and(|row| {
                let row = row.value();
                RowScope::from_bytes(row.namespace_id, row.space_id_bytes) == self.scope
            }) {
                self.events
                    .entry(MemoryId::from_be_bytes(key))
                    .or_default()
                    .push(event.clone());
            }
        }
        Ok(())
    }

    fn fact(
        &mut self,
        txn: &WriteTransaction,
        row: &StatementMetadata,
        change: HistoryChange,
    ) -> Result<(), SpaceEditError> {
        let overflow = match row.evidence_overflow_id_bytes {
            Some(id) => {
                txn.open_table(EVIDENCE_OVERFLOW_TABLE)?
                    .get(evidence_overflow_key(self.scope, id))?
                    .ok_or(StatementOpError::DecodeFailed)?
                    .value()
                    .memory_ids
            }
            None => Vec::new(),
        };
        self.record(
            txn,
            row.evidence_inline
                .iter()
                .map(|entry| entry.memory_id_bytes)
                .chain(overflow),
            change,
        )
    }

    fn fact_retracted(
        &mut self,
        txn: &WriteTransaction,
        row: &StatementMetadata,
    ) -> Result<(), SpaceEditError> {
        let statement = statement_from_metadata(row).ok_or(StatementOpError::DecodeFailed)?;
        let image = Arc::new(HistoryStatement::capture(txn, self.scope, &statement)?);
        self.record(
            txn,
            image
                .evidence
                .iter()
                .map(|entry| entry.memory_id.to_be_bytes()),
            HistoryChange::FactRetracted(Arc::clone(&image)),
        )
    }

    /// Every memory of the edit's space that the edit recorded a fact or
    /// evidence change for, in id order.
    fn memories(&self) -> Vec<MemoryId> {
        let mut memories: Vec<MemoryId> = self.events.keys().copied().collect();
        memories.sort_unstable();
        memories
    }

    fn append(
        self,
        txn: &StatementWriteTransaction,
        lsn: Lsn,
        recorded_at: u64,
    ) -> Result<(), SpaceEditError> {
        for (memory, events) in self.events {
            append_history(
                txn,
                memory,
                recorded_at,
                lsn.raw(),
                &events,
                txn.history_retention(),
            )
            .map_err(|error| match error {
                HistoryStoreError::Table(error) => SpaceEditError::Table(error),
                HistoryStoreError::Storage(error) => SpaceEditError::Storage(error),
                other => SpaceEditError::Storage(redb::StorageError::Corrupted(other.to_string())),
            })?;
        }
        Ok(())
    }
}

/// Entity keys seal and open entity spellings; no claim or relation
/// operation reads them.
fn apply_op(
    txn: &StatementWriteTransaction,
    edit: &SpaceEdit,
    keys: &dyn EntityKeys,
    history: &mut EditHistory,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    let scope = edit.scope();
    let at = edit.origin.at_unix_nanos;
    let entities = entity::EntityEditContext {
        keys,
        scope,
        subject: edit.origin.subject,
        at_unix_nanos: at,
    };
    match &edit.op {
        SpaceEditOp::Supersede { old, new } => {
            supersede(txn, edit, scope, *old, new, keys, history)
        }
        SpaceEditOp::Tombstone { id, reason } => {
            let row = row_in_scope(txn, scope, *id)?;
            if let Some(answer) = already_withdrawn(&row, *id)? {
                return Ok(answer);
            }
            let withdrawal = Withdrawal::Tombstone(*reason);
            withdraw_claim(txn, scope, &row, withdrawal, at, history)?;
            withdraw_projections(txn, scope, *id, withdrawal, at, history)?;
            Ok(SpaceEditAnswer::Tombstoned {
                id: *id,
                reason: *reason,
            })
        }
        SpaceEditOp::Retract { id } => {
            let row = row_in_scope(txn, scope, *id)?;
            if let Some(answer) = already_withdrawn(&row, *id)? {
                return Ok(answer);
            }
            withdraw_claim(txn, scope, &row, Withdrawal::Retract, at, history)?;
            withdraw_projections(txn, scope, *id, Withdrawal::Retract, at, history)?;
            Ok(SpaceEditAnswer::Retracted { id: *id })
        }
        SpaceEditOp::Void {
            id,
            caused_end_unix_nanos,
            displaced,
        } => {
            let displaced: Vec<[u8; 16]> = displaced.iter().map(|id| id.to_bytes()).collect();
            let before = row_in_scope(txn, scope, *id)?;
            if before.flags & RETROACTIVELY_VOIDED == 0 {
                history.fact_retracted(txn, &before)?;
            }
            Ok(
                match void_statement(txn, scope, *id, *caused_end_unix_nanos, &displaced, at)? {
                    VoidOutcome::Voided {
                        reverted_valid_to_count,
                    } => {
                        let withdrawal = Withdrawal::Void(*caused_end_unix_nanos);
                        withdraw_projections(txn, scope, *id, withdrawal, at, history)?;
                        SpaceEditAnswer::Voided {
                            id: *id,
                            reverted_valid_to_count,
                        }
                    }
                    VoidOutcome::AlreadyVoided => SpaceEditAnswer::AlreadyVoided { id: *id },
                },
            )
        }
        SpaceEditOp::ResolveConflict {
            subject,
            predicate,
            survivor,
        } => {
            let claims = contest_claims(txn, scope, *subject, *predicate)?;
            if claims.is_empty() {
                return Err(SpaceEditRefusal::NoOpenContest.into());
            }
            contest_resolve(txn, scope, *subject, *predicate, *survivor, at)?;
            let superseded_count = u32::try_from(claims.len() - 1).unwrap_or(u32::MAX);
            for claim in &claims {
                if claim.id != *survivor {
                    let row = row_in_scope(txn, scope, claim.id)?;
                    history.fact(
                        txn,
                        &row,
                        HistoryChange::FactSuperseded(claim.id.to_bytes()),
                    )?;
                }
            }
            Ok(SpaceEditAnswer::ConflictResolved {
                survivor: *survivor,
                superseded_count,
            })
        }
        SpaceEditOp::Retier { id, new_tier } => {
            Ok(match retier_statement(txn, scope, *id, *new_tier, at)? {
                RetierOutcome::Retiered { previous_tier } => SpaceEditAnswer::Retiered {
                    id: *id,
                    previous_tier,
                    new_tier: *new_tier,
                },
                RetierOutcome::AlreadyAtTier(tier) => {
                    SpaceEditAnswer::AlreadyAtTier { id: *id, tier }
                }
            })
        }
        SpaceEditOp::EntityUpdate {
            id,
            session,
            spellings,
        } => entity::update(txn, &entities, *id, *session, spellings),
        SpaceEditOp::EntityRename {
            id,
            session,
            spelling,
        } => entity::rename(txn, &entities, *id, *session, spelling),
        SpaceEditOp::EntityMerge {
            survivor,
            merged,
            terms,
        } => entity::merge(txn, &entities, *survivor, *merged, terms),
        SpaceEditOp::EntityUnmerge { merged } => entity::unmerge(txn, &entities, *merged),
        SpaceEditOp::EntityTombstone { id } => entity::tombstone(txn, &entities, *id),
        SpaceEditOp::RelationSupersede { old, new } => {
            relation::supersede(txn, scope, edit.origin.subject, at, *old, new, history)
        }
        SpaceEditOp::RelationTombstone { id } => relation::tombstone(txn, scope, at, *id, history),
    }
}

/// How a claim is withdrawn: tombstoned for a reason, retracted, or voided
/// as never having held.
#[derive(Clone, Copy)]
enum Withdrawal {
    Tombstone(TombstoneReason),
    Retract,
    Void(Option<u64>),
}

/// Withdraws one claim `withdrawal`'s way and records it in its memories'
/// history; a claim already withdrawn that way changes nothing.
fn withdraw_claim(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    row: &StatementMetadata,
    withdrawal: Withdrawal,
    at: u64,
    history: &mut EditHistory,
) -> Result<(), SpaceEditError> {
    let id = row.statement_id();
    match withdrawal {
        Withdrawal::Tombstone(reason) => {
            history.fact_retracted(txn, row)?;
            statement_tombstone(txn, id, reason, at)?;
        }
        Withdrawal::Retract => {
            history.fact_retracted(txn, row)?;
            statement_retract(txn, id, TombstoneReason::Retract, at)?;
        }
        Withdrawal::Void(caused_end) => {
            if row.flags & RETROACTIVELY_VOIDED == 0 {
                history.fact_retracted(txn, row)?;
            }
            void_statement(txn, scope, id, caused_end, &[], at)?;
        }
    }
    Ok(())
}

/// A withdrawn fact takes with it what its assertions projected: their
/// search documents, generic edges, and their evidence on relations and
/// other claims. Claims left without support are withdrawn the same way as
/// the fact. Each memory that stops evidencing a surviving claim or relation
/// records the evidence it lost.
fn withdraw_projections(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    fact: StatementId,
    withdrawal: Withdrawal,
    at: u64,
    history: &mut EditHistory,
) -> Result<(), SpaceEditError> {
    let withdrawn =
        withdraw_fact_projections(txn, scope, fact, at).map_err(|error| match error {
            SpaceDerivationError::Table(error) => SpaceEditError::Table(error),
            SpaceDerivationError::Storage(error) => SpaceEditError::Storage(error),
            SpaceDerivationError::Statement(error) => SpaceEditError::Statement(error),
            SpaceDerivationError::Relation(error) => SpaceEditError::Relation(error),
            other => SpaceEditError::Projection(Box::new(other)),
        })?;
    for (memory, relation) in withdrawn.relations {
        let change = match relation {
            RelationWithdrawal::Tombstoned(before) => HistoryChange::RelationTombstoned(before),
            RelationWithdrawal::EvidenceDropped(before) => {
                HistoryChange::EvidenceDropped(HistoryEvidence::Relation {
                    before,
                    evidence: memory,
                })
            }
        };
        history.record(txn, [memory.to_be_bytes()], change)?;
    }
    for (memory, before) in withdrawn.evidence_dropped {
        for &evidence in before
            .evidence
            .iter()
            .filter(|entry| entry.memory_id == memory)
        {
            history.record(
                txn,
                [memory.to_be_bytes()],
                HistoryChange::EvidenceDropped(HistoryEvidence::Statement {
                    before: before.clone(),
                    evidence,
                }),
            )?;
        }
    }
    for claim in withdrawn.claims {
        let row = row_in_scope(txn, scope, claim)?;
        withdraw_claim(txn, scope, &row, withdrawal, at, history)?;
    }
    Ok(())
}

/// Writes the replacement under the edit's writer and moves the old claim to
/// Superseded. A contested claim leaves its contest only by resolution.
fn supersede(
    txn: &StatementWriteTransaction,
    edit: &SpaceEdit,
    scope: RowScope,
    old_id: StatementId,
    new: &Replacement,
    keys: &dyn EntityKeys,
    history: &mut EditHistory,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    let old = row_in_scope(txn, scope, old_id)?;
    if currency_from_byte(old.currency) == Some(Currency::Contested) {
        return Err(SpaceEditRefusal::Contested(old_id).into());
    }
    let old_statement = statement_from_metadata(&old).ok_or(StatementOpError::DecodeFailed)?;
    let fields = &new.fields;
    let at = edit.origin.at_unix_nanos;
    let claim_writer = edit.origin.writer;
    let writer = WriterChannel {
        key_id: claim_writer.key_id(),
        source_group_id: claim_writer.source_group_id(),
        acts_as: claim_writer
            .acts_as()
            .map(|subject| SubjectRef::Entity(EntityId::from_bytes(subject))),
    };
    let entries = fields
        .evidence
        .iter()
        .map(|memory| {
            EvidenceEntry::from_parts(
                *memory,
                writer.source_group(),
                fields.confidence,
                at,
                fields.extractor_id,
            )
        })
        .collect();
    let mut statement = Statement::new_root(
        fields.statement_id,
        fields.kind,
        old_statement.subject,
        PredicateId(old.predicate_id),
        fields.object.clone(),
        Polarity::Affirmed,
        claim_writer.tier(),
        writer,
        fields.confidence,
        EvidenceRef::inline(entries),
        fields.extractor_id,
        at,
        fields.schema_version,
    );
    statement.asserted_by = claim_writer.asserted_by().map(SubjectId::from_bytes);
    statement.valid_from_unix_nanos = fields.valid_from_unix_nanos;
    statement.valid_to_unix_nanos = fields.valid_to_unix_nanos;
    let citations = txn.authored_citations(scope, &statement, Some(keys))?;
    history.fact(txn, &old, HistoryChange::FactSuperseded(old_id.to_bytes()))?;
    let new_id = statement_supersede(txn, scope, fields.session_id, old_id, &statement, at)?;
    txn.attach_authored_citations(scope, new_id, &citations)?;
    let stored = row_in_scope(txn, scope, new_id)?;
    history.fact(txn, &stored, HistoryChange::FactAdded(new_id.to_bytes()))?;
    Ok(SpaceEditAnswer::Superseded {
        old: old_id,
        new: new_id,
        chain_root: StatementId::from_bytes(stored.chain_root_bytes),
        version: stored.version,
    })
}

/// The row `id` names in `scope`; a row of another scope reads as absent.
fn row_in_scope(
    txn: &WriteTransaction,
    scope: RowScope,
    id: StatementId,
) -> Result<StatementMetadata, SpaceEditError> {
    let table = txn.open_statement_rows()?;
    let row: Option<StatementMetadata> = table.get(&id.to_bytes())?.map(|guard| guard.value());
    row.filter(|row| row.scope() == scope)
        .ok_or_else(|| StatementOpError::NotFound(id).into())
}

/// A claim already tombstoned keeps the reason it was withdrawn for.
fn already_withdrawn(
    row: &StatementMetadata,
    id: StatementId,
) -> Result<Option<SpaceEditAnswer>, SpaceEditError> {
    if !row.is_tombstoned() {
        return Ok(None);
    }
    let reason =
        TombstoneReason::from_u8(row.tombstone_reason).ok_or(StatementOpError::DecodeFailed)?;
    Ok(Some(SpaceEditAnswer::AlreadyWithdrawn { id, reason }))
}

#[cfg(test)]
#[test]
fn retraction_respects_the_record_cutoff() {
    use crate::schema::predicate::predicate_intern_or_get;
    use crate::space_history::HistorySnapshot;
    use crate::statement::{evidence::pack_evidence_entries, statement_create};
    use crate::tables::entity_mention::{fixture_entity_keys, MentionKeyError, FIXTURE_SUBJECT};
    use crate::tables::scope::DeclScope;
    use crate::tables::statement::{StatementVersion, StatementVersionError};
    use crate::{RecordStamp, VersionDisposition, VersionRead, VersionRow};
    use brain_core::{SourceGroup, SpaceId, StatementValue};
    use brain_storage::NamespaceUuid;
    use std::num::NonZeroUsize;

    const AT: u64 = 1_700_000_000_000_000_000;

    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let scope = RowScope::new(namespace, space);
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let txn = db.statement_write_txn().unwrap();
    let mut keys = fixture_entity_keys();
    let predicate = predicate_intern_or_get(
        &txn,
        DeclScope::space("facts", scope.space_id_bytes),
        "lives_in",
        1,
        AT,
    )
    .unwrap();
    let evidence: Vec<_> = (1..=10)
        .map(|slot| {
            let memory = MemoryId::pack(namespace.raw(), slot, 1);
            crate::test_support::write_memory(&txn, scope, memory).unwrap();
            EvidenceEntry::from_parts(
                memory,
                SourceGroup::from_group_id(slot),
                0.9,
                AT,
                ExtractorId::default(),
            )
        })
        .collect();
    let reference = pack_evidence_entries(&txn, scope, evidence.clone(), AT).unwrap();
    let id = StatementId::new();
    let object = StatementObject::Value(StatementValue::Text("retracted-fact-object-probe".into()));
    let mut claim = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Memory(evidence[0].memory_id),
        predicate,
        object,
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        reference,
        ExtractorId::default(),
        AT,
        1,
    );
    claim.asserted_by = Some(FIXTURE_SUBJECT);
    txn.with_statement_versions(|txn| {
        statement_create(txn, scope, SessionId::NONE, &claim, AT).unwrap();
    });
    txn.stage_statement_publication(scope, Lsn(1), 0, AT, Some(&keys))
        .unwrap();
    txn.commit().unwrap();
    // Creation stores the noisy-OR of the evidence confidences, not the claim's own.
    let stored = db
        .read_txn()
        .unwrap()
        .open_statement_rows()
        .unwrap()
        .get(&id.to_bytes())
        .unwrap()
        .unwrap()
        .value()
        .confidence;
    assert!(stored > claim.confidence);

    let retract = |id, lsn| {
        let edit = SpaceEdit::new(
            SpaceEditOrigin {
                identity,
                namespace,
                request_id: RequestId::new(),
                request_digest: [1; 32],
                at_unix_nanos: AT + lsn,
                writer: ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap(),
                subject: None,
            },
            SpaceEditOp::Retract { id },
        )
        .unwrap();
        commit_space_edit(
            db.statement_write_txn().unwrap(),
            &edit,
            &fixture_entity_keys(),
            Lsn(lsn),
        )
        .map(|commit| commit.into_parts().0)
    };
    assert!(matches!(
        retract(id, 2).unwrap(),
        SpaceEditOutcome::Applied(_)
    ));
    let missing = StatementId::new();
    assert!(matches!(
        retract(missing, 3),
        Err(SpaceEditError::Statement(StatementOpError::NotFound(id))) if id == missing
    ));

    drop(db);
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let read = db.read_txn().unwrap();
    let row_key = VersionRow::Statement(id);
    let before = VersionRead::open(&read, scope, Some(AT + 1)).unwrap();
    let former = before.visible(row_key, None).unwrap().unwrap();
    assert_eq!(
        former.header().recorded_until(),
        Some(RecordStamp::new(AT + 2, 2, 0))
    );
    let image = StatementVersion::open(&former, &keys).unwrap();
    assert_eq!(image.row().confidence, stored);
    assert_eq!(image.overflow().unwrap().to_entries(), evidence);
    assert!(keys.destroy_subject(FIXTURE_SUBJECT));
    assert!(matches!(
        StatementVersion::open(&former, &keys),
        Err(StatementVersionError::Key(MentionKeyError::NoSubjectKey))
    ));
    let after = VersionRead::open(&read, scope, Some(AT + 3)).unwrap();
    assert_eq!(after.record(), Some(RecordStamp::new(AT + 2, 2, 0)));
    assert!(after.visible(row_key, None).unwrap().is_none());
    assert_eq!(
        after
            .image(row_key)
            .unwrap()
            .unwrap()
            .header()
            .disposition(),
        VersionDisposition::Tombstone {
            reason: TombstoneReason::Retract.as_u8()
        },
    );
    let snapshot = HistorySnapshot::open(&read, db.history_retention(), AT + 2).unwrap();
    let table = read.open_statement_rows().unwrap();
    assert!(table
        .get(&id.to_bytes())
        .unwrap()
        .unwrap()
        .value()
        .is_tombstoned());
    for entry in &evidence {
        let page = snapshot
            .page(entry.memory_id, None, NonZeroUsize::new(2).unwrap())
            .unwrap();
        assert_eq!(page.items.len(), 1);
        let HistoryChange::FactRetracted(image) = &page.items[0].event.change else {
            panic!("expected a fact retraction");
        };
        assert_eq!(image.id, id.to_bytes());
        assert_eq!(image.confidence, stored);
        assert_eq!(image.valid_from, claim.valid_from_unix_nanos);
        assert_eq!(image.evidence, evidence);
        assert_eq!(image.tombstoned_at, None);
    }
}

#[cfg(test)]
#[test]
fn withdrawing_one_fact_drops_its_memory_from_a_claim_another_memory_still_evidences() {
    use std::num::NonZeroUsize;

    use brain_core::nodes::{AssertionKind, Polarity as AssertionPolarity};
    use brain_core::{Entity, EntityTypeId, SourceGroup, SpaceId, StatementValue};
    use brain_storage::NamespaceUuid;

    use crate::entity::ops::entity_put_named;
    use crate::schema::predicate::predicate_intern_or_get;
    use crate::space_history::HistorySnapshot;
    use crate::statement::statement_create;
    use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use crate::tables::scope::DeclScope;
    use crate::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;
    use crate::test_support::{
        file_fixture_assertion, open_fixture_store, write_memory, write_memory_text,
        FixtureAssertion,
    };
    use crate::{AssertionProjection, SpaceAssertionTable};

    let dir = tempfile::tempdir().unwrap();
    let namespace = NamespaceId::from(7);
    let db = open_fixture_store(dir.path().join("metadata.redb"), namespace.raw());
    let space = SpaceId::new();
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let scope = RowScope::new(namespace, space);
    let keys = fixture_entity_keys();
    let source = MemoryId::pack(namespace.raw(), 1, 1);
    let other = MemoryId::pack(namespace.raw(), 2, 1);
    let source_text = "Ada lives in Berlin and works remotely.";
    let other_text = "Ada works remotely.";
    let at = 1_700_000_000_000_000_000;
    let subject = EntityId::new();
    let txn = db.statement_write_txn().unwrap();
    for (memory, text) in [(source, source_text), (other, other_text)] {
        write_memory(&txn, scope, memory).unwrap();
        write_memory_text(&txn, memory, text);
    }
    entity_put_named(
        &txn,
        &keys,
        scope,
        &Entity::new_active(subject, EntityTypeId(1), "ada".into(), "ada".into(), at),
        Some(FIXTURE_SUBJECT),
        SessionId::NONE,
        source,
        at,
    )
    .unwrap();
    let writer = WriterChannel::first_party(1);
    let entry = |memory| {
        EvidenceEntry::from_parts(
            memory,
            SourceGroup::from_group_id(1),
            0.9,
            at,
            ExtractorId::default(),
        )
    };
    let source_entry = entry(source);
    let other_entry = entry(other);
    let create = |predicate, object: &str, entries: &[EvidenceEntry]| {
        let predicate = predicate_intern_or_get(
            &txn,
            DeclScope::space("facts", scope.space_id_bytes),
            predicate,
            1,
            at,
        )
        .unwrap();
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            writer,
            0.9,
            EvidenceRef::inline_from_slice(entries),
            ExtractorId::default(),
            at,
            1,
        );
        let citations = txn
            .authored_citations(scope, &statement, Some(&keys))
            .unwrap();
        let id = statement_create(&txn, scope, SessionId::NONE, &statement, at).unwrap();
        txn.attach_authored_citations(scope, id, &citations)
            .unwrap();
        id
    };
    let fact = create("lives_in", "Berlin", &[source_entry]);
    let claim = create("works", "remotely", &[source_entry, other_entry]);
    txn.commit().unwrap();
    file_fixture_assertion(
        &db,
        &keys,
        identity,
        source,
        source_text,
        &FixtureAssertion {
            predicate: "lives_in",
            kind: AssertionKind::State,
            polarity: AssertionPolarity::Positive,
            projects: Some(fact),
        },
    );
    let txn = db.statement_write_txn().unwrap();
    let assertion = SpaceAssertionTable::for_generation(identity, namespace, &keys)
        .read_in_txn(&txn, source, None, source_text)
        .unwrap()
        .unwrap()
        .1;
    let time =
        crate::space_occurrence::EventPostingTime::new(assertion.rows().next().unwrap(), None)
            .unwrap();
    AssertionProjection::Statement(claim)
        .record(&txn, source, time, at)
        .unwrap();
    let row = row_in_scope(&txn, scope, claim).unwrap();
    assert!(row.is_current != 0);
    assert_eq!(row.canonical_citations().count(), 2);
    let before = HistoryStatement::from_row(&row, &row.evidence_inline);
    txn.commit().unwrap();

    let edit = SpaceEdit::new(
        SpaceEditOrigin {
            identity,
            namespace,
            request_id: RequestId::new(),
            request_digest: [1; 32],
            at_unix_nanos: at + 1,
            writer: ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap(),
            subject: Some(FIXTURE_SUBJECT),
        },
        SpaceEditOp::Retract { id: fact },
    )
    .unwrap();
    commit_space_edit(db.statement_write_txn().unwrap(), &edit, &keys, Lsn(2)).unwrap();

    let txn = db.read_txn().unwrap();
    let statements = txn.open_statement_rows().unwrap();
    let row = statements.get(claim.to_bytes()).unwrap().unwrap().value();
    assert!(row.is_current != 0 && !row.is_tombstoned());
    assert!(row.evidence_overflow_id_bytes.is_none());
    assert_eq!(
        row.evidence_inline
            .iter()
            .map(|entry| entry.to_entry())
            .collect::<Vec<_>>(),
        [other_entry]
    );
    assert_eq!(
        row.canonical_citations()
            .map(|citation| citation.memory_id())
            .collect::<Vec<_>>(),
        [other]
    );
    let postings = txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
    let posting = |memory: MemoryId| {
        postings
            .get((
                scope.namespace_id,
                scope.space_id_bytes,
                memory.to_be_bytes(),
                claim.to_bytes(),
            ))
            .unwrap()
            .is_some()
    };
    assert!(!posting(source));
    assert!(posting(other));

    let history = HistorySnapshot::open(&txn, db.history_retention(), at + 1).unwrap();
    let page = history
        .page(source, None, NonZeroUsize::new(10).unwrap())
        .unwrap();
    let dropped: Vec<_> = page
        .items
        .into_iter()
        .filter_map(|item| match item.event.change {
            HistoryChange::EvidenceDropped(evidence) => Some(evidence),
            _ => None,
        })
        .collect();
    assert_eq!(
        dropped,
        [HistoryEvidence::Statement {
            before,
            evidence: source_entry,
        }]
    );
}
