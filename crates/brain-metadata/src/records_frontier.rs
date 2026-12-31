//! The records frontier: the store's next WAL position, moved by every
//! records commit.

use brain_storage::wal::Lsn;
use redb::{ReadableTable, TableError, WriteTransaction};

use crate::tables::lexical_postings::carry_generation_term_frontier;
use crate::tables::next_lsn::NEXT_LSN_TABLE;

/// Moves the store's next LSN past the record at `lsn`; it never moves back.
/// Term rows that covered every earlier record keep covering when the record
/// changed no term source.
pub fn advance_next_lsn(txn: &WriteTransaction, lsn: Lsn) -> Result<(), TableError> {
    carry_generation_term_frontier(txn, lsn)?;
    let mut table = txn.open_table(NEXT_LSN_TABLE)?;
    let current = table.get(())?.map_or(0, |row| row.value());
    table.insert((), lsn.raw().saturating_add(1).max(current))?;
    Ok(())
}
