//! The FORGET cascade inside one space generation.
//!
//! A FORGET of a memory and its cascade commit in the same write transaction,
//! so the one WAL record that carries the FORGET reproduces both on replay.
//! Every clock the cascade reads is the FORGET's own record time.
//!
//! A memory leaving the active set takes with it what it alone evidenced:
//!
//! - each live statement citing it loses that evidence entry and is re-scored;
//!   a statement left with no evidence is tombstoned `SourceMemoryForgotten`.
//!   A statement with other evidence survives.
//! - its entity citations, and the relation rows it evidenced, are archived.
//!   An entity's mention count counts active citing memories only, so it drops
//!   with the FORGET.
//! - each typed relation citing it loses that evidence; a relation left with
//!   none is tombstoned.
//!
//! Memory-to-memory edges stay: reads hide an edge whose endpoint is not
//! active, and a restore brings it back with the memory.
//!
//! A soft FORGET journals an undo record per changed statement and relation,
//! each expiring at the FORGET's record time plus the forget grace passed by the
//! caller. [`revert_space_forget`] replays them when the memory is restored before
//! that expiry. A hard FORGET journals nothing, and a hard FORGET of a
//! soft-forgotten memory discards the undo records the soft one left: the
//! cascade can no longer be reverted.

use crate::StatementWriteTransaction;
use brain_core::{MemoryId, StatementId};
use redb::{ReadableTable, WriteTransaction};

use crate::cascade::{
    cascade_forget_to_cited_statements, cascade_forget_to_relations, cascade_revert_forget,
    CascadeHistory, CascadeRevertError, EdgeCascadeError, ForgetGrace, UndoWriteCtx,
    DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
};
use crate::entity::lifecycle::{entity_archive_memory, entity_forget_revert};
use crate::entity::ops::EntityOpError;
use crate::statement::StatementOpError;
use crate::tables::forget_undo::{forget_undo_memory_bounds, FORGET_UNDO_LOG_TABLE};
use crate::tables::memory::restore_deadline;
use crate::tables::scope::RowScope;

/// How a committed FORGET changed its memory, which decides its cascade.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceForgetTransition {
    /// An active memory was soft-forgotten: the cascade runs and is reversible.
    SoftFromActive,
    /// An active memory was hard-forgotten: the cascade runs and is final.
    HardFromActive,
    /// A soft-forgotten memory was hard-forgotten: its cascade already ran and
    /// becomes final.
    HardFromSoft,
}

impl SpaceForgetTransition {
    /// The transition a FORGET in `hard` mode makes from the memory's prior
    /// state, or `None` when it changes nothing the cascade owns.
    #[must_use]
    pub fn of(prior: SpaceMemoryState, hard: bool) -> Option<Self> {
        match (prior, hard) {
            (SpaceMemoryState::Active, false) => Some(Self::SoftFromActive),
            (SpaceMemoryState::Active, true) => Some(Self::HardFromActive),
            (SpaceMemoryState::SoftForgotten, true) => Some(Self::HardFromSoft),
            (SpaceMemoryState::SoftForgotten, false)
            | (SpaceMemoryState::HardForgotten | SpaceMemoryState::Absent, _) => None,
        }
    }
}

/// A memory's lifecycle in its space generation before a FORGET or restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceMemoryState {
    Active,
    SoftForgotten,
    HardForgotten,
    /// No row of this space holds the memory.
    Absent,
}

/// What one space FORGET cascade changed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpaceForgetCascade {
    pub history_events: CascadeHistory,
    /// Statements tombstoned because their last evidence was forgotten.
    pub statements_tombstoned: Vec<StatementId>,
    /// Statements that lost the forgotten evidence and kept other evidence.
    pub statements_evidence_dropped: u64,
    /// Entity citations moved to the archive.
    pub mentions_archived: usize,
    /// Relation rows moved to the archive with the citations.
    pub relations_archived: usize,
    /// Relations tombstoned because their last evidence was forgotten.
    pub relations_tombstoned: u64,
    /// Relations that lost the forgotten evidence and kept other evidence.
    pub relations_evidence_dropped: u64,
    /// Undo records discarded by a hard FORGET of a soft-forgotten memory.
    pub undo_discarded: u64,
}

/// What one space restore reverted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpaceForgetRevert {
    pub history_events: CascadeHistory,
    pub statements_reverted: u64,
    pub statements_untombstoned: u64,
    pub relations_reverted: u64,
    pub relations_untombstoned: u64,
    pub mentions_restored: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceForgetCascadeError {
    #[error("statement cascade: {0}")]
    Statement(#[from] StatementOpError),
    #[error("relation cascade: {0}")]
    Relation(#[from] EdgeCascadeError),
    #[error("entity citations: {0}")]
    Entity(#[from] EntityOpError),
    #[error("cascade revert: {0}")]
    Revert(#[from] CascadeRevertError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// Apply the cascade of a FORGET of `memory_id` in `scope`, committed at
/// `forgot_at_unix_nanos`, inside the FORGET's own write transaction.
/// A soft FORGET's undo records expire at `forgot_at_unix_nanos` plus `grace`.
///
/// # Errors
/// Storage errors, and dependent rows that do not decode.
pub fn apply_space_forget_cascade(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    transition: SpaceForgetTransition,
    forgot_at_unix_nanos: u64,
    grace: ForgetGrace,
) -> Result<SpaceForgetCascade, SpaceForgetCascadeError> {
    let undo = match transition {
        SpaceForgetTransition::SoftFromActive => Some(UndoWriteCtx {
            grace_expiry_unix_nanos: restore_deadline(forgot_at_unix_nanos, grace.as_nanos()),
        }),
        SpaceForgetTransition::HardFromActive => None,
        SpaceForgetTransition::HardFromSoft => {
            return Ok(SpaceForgetCascade {
                undo_discarded: discard_forget_undo(wtxn, scope, memory_id)?,
                ..SpaceForgetCascade::default()
            });
        }
    };
    let mut statements = cascade_forget_to_cited_statements(
        wtxn,
        scope,
        memory_id,
        DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        forgot_at_unix_nanos,
        undo,
    )?;
    let archived = entity_archive_memory(wtxn, scope, memory_id)?;
    let relations =
        cascade_forget_to_relations(wtxn, scope, memory_id, forgot_at_unix_nanos, undo)?;
    merge_history(&mut statements.history_events, archived.history_events);
    merge_history(&mut statements.history_events, relations.history_events);
    Ok(SpaceForgetCascade {
        history_events: statements.history_events,
        statements_tombstoned: statements.tombstoned_statement_ids,
        statements_evidence_dropped: statements.evidence_dropped,
        mentions_archived: archived.archived_mentions,
        relations_archived: archived.archived_relations,
        relations_tombstoned: relations.relations_tombstoned,
        relations_evidence_dropped: relations.relations_evidence_dropped,
        undo_discarded: 0,
    })
}

/// Reverse the cascade of a soft FORGET of `memory_id` when the memory is
/// restored at `restored_at_unix_nanos`, inside the restore's write
/// transaction. Each consumed undo record is deleted, so a second revert
/// changes nothing.
///
/// # Errors
/// Storage errors, and dependent rows that do not decode.
pub fn revert_space_forget(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    restored_at_unix_nanos: u64,
) -> Result<SpaceForgetRevert, SpaceForgetCascadeError> {
    let mut reverted =
        cascade_revert_forget(wtxn, scope, memory_id, restored_at_unix_nanos, usize::MAX)?;
    let mentions = entity_forget_revert(wtxn, scope, memory_id)?;
    merge_history(&mut reverted.history_events, mentions.history_events);
    Ok(SpaceForgetRevert {
        history_events: reverted.history_events,
        statements_reverted: reverted.statements_reverted,
        statements_untombstoned: reverted.statements_untombstoned,
        relations_reverted: reverted.relations_reverted,
        relations_untombstoned: reverted.relations_untombstoned,
        mentions_restored: mentions.archived_mentions,
    })
}

fn merge_history(target: &mut CascadeHistory, source: CascadeHistory) {
    for (memory, events) in source {
        target.entry(memory).or_default().extend(events);
    }
}

fn discard_forget_undo(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<u64, SpaceForgetCascadeError> {
    let mut table = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
    let (lo, hi) = forget_undo_memory_bounds(scope, memory_id.to_be_bytes());
    let keys = table
        .range(lo..=hi)?
        .map(|entry| entry.map(|(key, _)| key.value()))
        .collect::<Result<Vec<_>, _>>()?;
    for key in &keys {
        table.remove(key)?;
    }
    Ok(keys.len() as u64)
}

#[cfg(all(test, not(miri)))]
mod tests;
