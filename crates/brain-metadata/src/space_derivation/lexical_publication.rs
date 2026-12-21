//! A derivation's lexical publication, from the derivation's commit until its
//! obligation closes.
//!
//! Every LexicalPublication obligation a derivation leaves open has one row,
//! keyed by the derivation's LSN and its memory, so a generation's open
//! publications are read in commit order without reading any other work. The
//! row closes with its obligation: completed once the statements are
//! searchable, or failed after [`MAX_LEXICAL_PUBLICATION_ATTEMPTS`] failed
//! attempts. A row whose obligation the write closed another way is removed
//! when it is next touched.

use brain_core::{MemoryId, StatementId};
use brain_storage::wal::Lsn;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::space_settlement::{
    apply_transition, obligation_is_open, FailureCause, Obligation, ProgressChange,
    SettlementError, Stage, Transition, WriteKey,
};
use crate::tables::scope::RowScope;
use crate::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;

type PublicationKey = (u64, [u8; 16]);
/// `(root lsn, root member, derivation progress member, failed attempts)`.
type PublicationRow = (u64, u32, u32, u32);

const OPEN_PUBLICATIONS: TableDefinition<PublicationKey, PublicationRow> =
    TableDefinition::new("__space_lexical_publications");

/// Failed attempts a lexical publication gets before its write halts: the
/// number of apply attempts extraction gives a memory.
pub const MAX_LEXICAL_PUBLICATION_ATTEMPTS: u32 = super::MAX_BACKFILL_ATTEMPTS;

/// Lexical publication transitions own the member ids from `1 << 31` at the
/// derivation's LSN: eight per derivation progress member, two per attempt.
const OPERATIONS: u32 = 1 << 31;
const OPERATIONS_PER_MEMBER: u32 = 8;

/// One open lexical publication: the statements the derivation at `lsn`
/// derived from `memory`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpenLexicalPublication {
    lsn: Lsn,
    memory: MemoryId,
}

impl OpenLexicalPublication {
    pub fn lsn(self) -> Lsn {
        self.lsn
    }

    pub fn memory(self) -> MemoryId {
        self.memory
    }

    fn key(self) -> PublicationKey {
        (self.lsn.raw(), self.memory.to_be_bytes())
    }
}

/// What a failed lexical publication attempt left behind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalPublicationFailure {
    /// The obligation is queued again; `attempt` attempts have failed.
    Retrying { attempt: u32 },
    /// The attempts are exhausted: the publication failed and its write halts
    /// once its other stages drain.
    Failed,
    /// The obligation was already closed; nothing changed.
    Closed,
}

#[derive(Clone, Copy)]
struct Publication {
    open: OpenLexicalPublication,
    root: WriteKey,
    progress_member: u32,
    attempts: u32,
}

impl Publication {
    fn obligation(self) -> Obligation {
        Obligation::new(
            Stage::LexicalPublication,
            self.open.memory.to_be_bytes(),
            self.open.lsn.raw(),
        )
    }

    fn row(self) -> PublicationRow {
        (
            self.root.lsn(),
            self.root.member(),
            self.progress_member,
            self.attempts,
        )
    }

    /// Start this attempt's obligation and end it with `outcome`.
    fn attempt(
        self,
        txn: &WriteTransaction,
        outcome: ProgressChange,
        at_unix_nanos: u64,
    ) -> Result<(), SettlementError> {
        let first = self
            .progress_member
            .checked_mul(OPERATIONS_PER_MEMBER)
            .and_then(|offset| offset.checked_add(OPERATIONS))
            .and_then(|base| base.checked_add(self.attempts * 2))
            .ok_or(SettlementError::Overflow)?;
        for (member, change) in [
            (first, ProgressChange::Start(self.obligation())),
            (first + 1, outcome),
        ] {
            apply_transition(
                txn,
                Transition::new(
                    WriteKey::new(self.open.lsn.raw(), member),
                    self.root,
                    change,
                )
                .with_event_time(at_unix_nanos),
            )?;
        }
        Ok(())
    }
}

/// Records the lexical publication the derivation progress member `operation`
/// left open for `memory`'s write `root`. Called in the derivation's commit;
/// replaying that commit keeps the attempts already recorded.
pub fn track(
    txn: &WriteTransaction,
    root: WriteKey,
    memory: MemoryId,
    operation: WriteKey,
) -> Result<(), SettlementError> {
    let publication = Publication {
        open: OpenLexicalPublication {
            lsn: Lsn(operation.lsn()),
            memory,
        },
        root,
        progress_member: operation.member(),
        attempts: 0,
    };
    if obligation_is_open(txn, root, publication.obligation())? {
        let mut table = txn.open_table(OPEN_PUBLICATIONS)?;
        if table.get(publication.open.key())?.is_none() {
            table.insert(publication.open.key(), publication.row())?;
        }
    }
    Ok(())
}

/// The open publication of `memory` by the derivation at `lsn`, if its
/// obligation is still open. A row whose obligation closed is removed.
fn open_publication(
    txn: &WriteTransaction,
    memory: MemoryId,
    lsn: Lsn,
) -> Result<Option<Publication>, SettlementError> {
    let open = OpenLexicalPublication { lsn, memory };
    let mut table = txn.open_table(OPEN_PUBLICATIONS)?;
    let Some((root_lsn, root_member, progress_member, attempts)) =
        table.get(open.key())?.map(|row| row.value())
    else {
        return Ok(None);
    };
    let publication = Publication {
        open,
        root: WriteKey::new(root_lsn, root_member),
        progress_member,
        attempts,
    };
    if obligation_is_open(txn, publication.root, publication.obligation())? {
        return Ok(Some(publication));
    }
    table.remove(open.key())?;
    Ok(None)
}

/// Completes the lexical publication of `memory`'s statements by the
/// derivation at `lsn`, `count` documents now searchable. A publication with
/// no open obligation — already completed, failed, or never tracked, as when
/// a settled memory is re-derived — is no change.
pub fn complete_derivation_lexical_publication(
    txn: &WriteTransaction,
    memory: MemoryId,
    lsn: Lsn,
    count: u64,
    at_unix_nanos: u64,
) -> Result<(), SettlementError> {
    let Some(publication) = open_publication(txn, memory, lsn)? else {
        return Ok(());
    };
    txn.open_table(OPEN_PUBLICATIONS)?
        .remove(publication.open.key())?;
    publication.attempt(
        txn,
        ProgressChange::Complete {
            obligation: publication.obligation(),
            count,
            extracted: None,
            successors: Vec::new(),
        },
        at_unix_nanos,
    )
}

/// Records one failed attempt to publish `memory`'s statements by the
/// derivation at `lsn`. The obligation is queued again (`Retrying`) until
/// [`MAX_LEXICAL_PUBLICATION_ATTEMPTS`] attempts have failed; the last one
/// fails the stage with [`FailureCause::PublicationFailed`].
pub fn fail_derivation_lexical_publication(
    txn: &WriteTransaction,
    memory: MemoryId,
    lsn: Lsn,
    at_unix_nanos: u64,
) -> Result<LexicalPublicationFailure, SettlementError> {
    let Some(publication) = open_publication(txn, memory, lsn)? else {
        return Ok(LexicalPublicationFailure::Closed);
    };
    let obligation = publication.obligation();
    let attempt = publication
        .attempts
        .checked_add(1)
        .ok_or(SettlementError::Overflow)?;
    let mut table = txn.open_table(OPEN_PUBLICATIONS)?;
    if attempt >= MAX_LEXICAL_PUBLICATION_ATTEMPTS {
        table.remove(publication.open.key())?;
        drop(table);
        publication.attempt(
            txn,
            ProgressChange::Fail {
                obligation,
                cause: FailureCause::PublicationFailed,
            },
            at_unix_nanos,
        )?;
        return Ok(LexicalPublicationFailure::Failed);
    }
    table.insert(
        publication.open.key(),
        Publication {
            attempts: attempt,
            ..publication
        }
        .row(),
    )?;
    drop(table);
    publication.attempt(txn, ProgressChange::Retry(obligation), at_unix_nanos)?;
    Ok(LexicalPublicationFailure::Retrying { attempt })
}

/// Up to `limit` open lexical publications of derivations before `before`, in
/// commit order, starting after `after`.
pub fn open_lexical_publications(
    txn: &ReadTransaction,
    after: Option<OpenLexicalPublication>,
    before: Lsn,
    limit: usize,
) -> Result<Vec<OpenLexicalPublication>, SettlementError> {
    let table = match txn.open_table(OPEN_PUBLICATIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let end = (before.raw(), [0; 16]);
    let rows = match after {
        Some(after) => table.range((
            std::ops::Bound::Excluded(after.key()),
            std::ops::Bound::Excluded(end),
        ))?,
        None => table.range(..end)?,
    };
    let mut open = Vec::new();
    for row in rows.take(limit) {
        let (lsn, memory) = row?.0.value();
        open.push(OpenLexicalPublication {
            lsn: Lsn(lsn),
            memory: MemoryId::from_be_bytes(memory),
        });
    }
    Ok(open)
}

/// The statements `memory` evidences in `scope`: the facts a lexical
/// publication of `memory` makes searchable.
pub fn memory_evidenced_statements(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<Vec<StatementId>, SettlementError> {
    let table = match txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let key = |id| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            memory.to_be_bytes(),
            id,
        )
    };
    let mut statements = Vec::new();
    for row in table.range(key([0; 16])..=key([u8::MAX; 16]))? {
        statements.push(StatementId::from_bytes(row?.0.value().3));
    }
    Ok(statements)
}

#[cfg(test)]
mod tests {
    use redb::ReadableDatabase;

    use super::*;
    use crate::space_settlement::{
        initialize_settlement, read_pipeline, read_status, MemoryPipeline, PipelineStageState,
        PipelineSummary,
    };

    fn root() -> WriteKey {
        WriteKey::new(1, 0)
    }

    struct Ledger {
        _dir: tempfile::TempDir,
        db: redb::Database,
    }

    impl Ledger {
        /// A write at `root()` whose only obligation is the lexical publication
        /// of `memory` by the derivation at `lsn`, tracked as the derivation
        /// commit tracks it.
        fn with_open_publications(publications: &[(MemoryId, u64)]) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = redb::Database::create(dir.path().join("records.redb")).unwrap();
            let txn = db.begin_write().unwrap();
            initialize_settlement(&txn).unwrap();
            let obligations = publications
                .iter()
                .map(|(memory, lsn)| {
                    Obligation::new(Stage::LexicalPublication, memory.to_be_bytes(), *lsn)
                })
                .collect();
            apply_transition(
                &txn,
                Transition::new(root(), root(), ProgressChange::Accept { obligations })
                    .with_event_time(1),
            )
            .unwrap();
            for (memory, lsn) in publications {
                track(&txn, root(), *memory, WriteKey::new(*lsn, 32)).unwrap();
            }
            txn.commit().unwrap();
            Self { _dir: dir, db }
        }

        fn write<T>(&self, change: impl FnOnce(&WriteTransaction) -> T) -> T {
            let txn = self.db.begin_write().unwrap();
            let result = change(&txn);
            txn.commit().unwrap();
            result
        }

        fn pipeline(&self) -> MemoryPipeline {
            read_pipeline(&self.db.begin_read().unwrap(), root())
                .unwrap()
                .unwrap()
        }

        fn event_tail(&self) -> u64 {
            read_status(&self.db.begin_read().unwrap())
                .unwrap()
                .event_tail()
        }

        fn open(&self, after: Option<OpenLexicalPublication>, before: u64) -> Vec<(u64, u128)> {
            open_lexical_publications(&self.db.begin_read().unwrap(), after, Lsn(before), 16)
                .unwrap()
                .into_iter()
                .map(|open| (open.lsn().raw(), open.memory().raw()))
                .collect()
        }
    }

    fn memory(id: u128) -> MemoryId {
        MemoryId::from(id)
    }

    #[test]
    fn completed_publication_settles_its_write_at_the_operation_time() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        ledger.write(|txn| {
            complete_derivation_lexical_publication(txn, memory(1), Lsn(2), 1, 123).unwrap()
        });

        let pipeline = ledger.pipeline();
        let stage = pipeline.stage(Stage::LexicalPublication).unwrap();
        assert_eq!(stage.state(), PipelineStageState::Completed);
        assert_eq!(stage.at_unix_nanos(), Some(123));
        assert!(pipeline.settled());
        assert!(ledger.open(None, u64::MAX).is_empty());
    }

    #[test]
    fn completing_an_already_completed_publication_changes_nothing() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        ledger.write(|txn| {
            complete_derivation_lexical_publication(txn, memory(1), Lsn(2), 1, 123).unwrap()
        });
        let tail = ledger.event_tail();

        ledger.write(|txn| {
            complete_derivation_lexical_publication(txn, memory(1), Lsn(2), 1, 456).unwrap();
            assert_eq!(
                fail_derivation_lexical_publication(txn, memory(1), Lsn(2), 789).unwrap(),
                LexicalPublicationFailure::Closed
            );
        });

        assert_eq!(ledger.event_tail(), tail);
        let stage = ledger.pipeline().stage(Stage::LexicalPublication).unwrap();
        assert_eq!(stage.at_unix_nanos(), Some(123));
    }

    #[test]
    fn failed_publication_is_retried_and_settles_once_it_completes() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        let failure = ledger
            .write(|txn| fail_derivation_lexical_publication(txn, memory(1), Lsn(2), 10).unwrap());
        assert_eq!(failure, LexicalPublicationFailure::Retrying { attempt: 1 });
        let pipeline = ledger.pipeline();
        assert_eq!(
            pipeline.stage(Stage::LexicalPublication).unwrap().state(),
            PipelineStageState::Retrying
        );
        assert_eq!(pipeline.summary(), PipelineSummary::Processing);
        assert_eq!(ledger.open(None, u64::MAX), vec![(2, 1)]);

        ledger.write(|txn| {
            complete_derivation_lexical_publication(txn, memory(1), Lsn(2), 1, 20).unwrap()
        });
        assert!(ledger.pipeline().settled());
        assert!(ledger.open(None, u64::MAX).is_empty());
    }

    #[test]
    fn publication_that_keeps_failing_halts_its_write_with_a_publication_failure() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        let mut failures = Vec::new();
        for at in 1..=u64::from(MAX_LEXICAL_PUBLICATION_ATTEMPTS) {
            failures.push(ledger.write(|txn| {
                fail_derivation_lexical_publication(txn, memory(1), Lsn(2), at).unwrap()
            }));
        }

        let mut expected: Vec<_> = (1..MAX_LEXICAL_PUBLICATION_ATTEMPTS)
            .map(|attempt| LexicalPublicationFailure::Retrying { attempt })
            .collect();
        expected.push(LexicalPublicationFailure::Failed);
        assert_eq!(failures, expected);
        let pipeline = ledger.pipeline();
        let PipelineSummary::Halted(failure) = pipeline.summary() else {
            panic!("the write halts: {:?}", pipeline.summary());
        };
        assert_eq!(failure.stage(), Stage::LexicalPublication.reported());
        assert_eq!(failure.cause(), FailureCause::PublicationFailed);
        assert_eq!(failure.write(), root());
        assert!(ledger.open(None, u64::MAX).is_empty());
    }

    #[test]
    fn open_publications_are_read_in_commit_order_before_a_bound() {
        let ledger =
            Ledger::with_open_publications(&[(memory(7), 5), (memory(9), 3), (memory(8), 5)]);

        assert_eq!(ledger.open(None, u64::MAX), vec![(3, 9), (5, 7), (5, 8)]);
        assert_eq!(ledger.open(None, 5), vec![(3, 9)]);
        let first = OpenLexicalPublication {
            lsn: Lsn(5),
            memory: memory(7),
        };
        assert_eq!(ledger.open(Some(first), u64::MAX), vec![(5, 8)]);
    }
}
