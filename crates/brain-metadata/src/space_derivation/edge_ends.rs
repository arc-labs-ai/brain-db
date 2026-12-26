//! An edge a stated fact projects to its value states that value: it runs from
//! the statement's subject to the value's entity, carries the statement's
//! predicate in its label with the value in the object role, and has the
//! statement's polarity. Such an edge holds exactly as long as the cell holds
//! the value with that polarity:
//!
//! - while a current or contested claim of the cell states the value with no
//!   end, the edge is open;
//! - otherwise the edge ends where the latest claim stating the value ends
//!   ("Priya lives in Berlin", then "Priya moved to Amsterdam" → the Berlin
//!   edge ends at the move, whichever memories evidence it).
//!
//! The cell decides, never the edge: an edge folded from several memories
//! follows every claim that states its value, and a value affirmed again
//! reopens its edge.

use std::collections::HashSet;

use brain_core::nodes::assertion::Polarity as EdgePolarity;
use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::truth::{Currency, Polarity};
use brain_core::{EntityId, PredicateId, RelationTypeId, StatementId, StatementObject, SubjectRef};
use redb::{ReadableTable, WriteTransaction};

use crate::space_stats::OpenStatementRows;
use crate::statement::CellEnding;
use crate::tables::relation::RelationMetadata;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    cell_index_bounds, statement_from_metadata, STATEMENTS_BY_CELL_TABLE,
};

use super::SpaceDerivationError;

/// The claims one memory's projection filed or ended, whose values' edges
/// follow the cell once the memory's facts are all projected.
#[derive(Debug, Default)]
pub struct EdgeEnds(Vec<StatementId>);

/// One value of one cell with one polarity: what one projected edge states.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StatedValue {
    subject: EntityId,
    predicate: PredicateId,
    object: EntityId,
    polarity: Polarity,
}

impl EdgeEnds {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Records the claim stored as `stored` and every claim its arrival ended.
    pub fn record(&mut self, stored: StatementId, ending: &CellEnding) {
        self.0.push(stored);
        match ending {
            CellEnding::Won { superseded, .. } => self.0.extend(superseded),
            CellEnding::Scheduled { succeeds } => self.0.extend(succeeds),
            CellEnding::Lost { winner } => self.0.push(*winner),
            CellEnding::Admitted | CellEnding::Folded { .. } | CellEnding::Contested { .. } => {}
        }
    }

    /// Sets the window of every edge stating a recorded claim's value to the
    /// window the cell gives that value.
    pub fn apply(
        self,
        txn: &WriteTransaction,
        scope: RowScope,
        related_to: RelationTypeId,
    ) -> Result<(), SpaceDerivationError> {
        let mut seen = HashSet::new();
        for id in self.0 {
            let Some(value) = StatedValue::of(txn, scope, id)? else {
                continue;
            };
            if !seen.insert(value) {
                continue;
            }
            let Some(end) = value.window_end(txn, scope)? else {
                continue;
            };
            crate::relation::ops::relation_set_window_end(
                txn,
                scope,
                related_to,
                (value.subject, value.object),
                end,
                |row| value.stated_by(row),
            )?;
        }
        Ok(())
    }
}

impl StatedValue {
    /// The entity value statement `id` states, when it is a live claim of an
    /// entity's cell.
    fn of(
        txn: &WriteTransaction,
        scope: RowScope,
        id: StatementId,
    ) -> Result<Option<Self>, SpaceDerivationError> {
        let rows = txn.open_statement_rows()?;
        let Some(row) = rows.get(&id.to_bytes())? else {
            return Ok(None);
        };
        let row = row.value();
        if row.scope() != scope {
            return Ok(None);
        }
        let statement = statement_from_metadata(&row)
            .ok_or(crate::statement::StatementOpError::DecodeFailed)?;
        Ok(match (statement.subject, statement.object) {
            (SubjectRef::Entity(subject), StatementObject::Entity(object))
                if !statement.tombstoned =>
            {
                Some(Self {
                    subject,
                    predicate: statement.predicate,
                    object,
                    polarity: statement.polarity,
                })
            }
            _ => None,
        })
    }

    /// Where the cell's claims of this value end: `Some(None)` while one in
    /// force states no end, `Some(Some(end))` at the latest end of them all,
    /// `None` when no claim of the value states an end.
    fn window_end(
        &self,
        txn: &WriteTransaction,
        scope: RowScope,
    ) -> Result<Option<Option<u64>>, SpaceDerivationError> {
        let (lo, hi) = cell_index_bounds(scope, self.subject.to_bytes(), self.predicate.raw());
        let ids: Vec<[u8; 16]> = {
            let by_cell = txn.open_table(STATEMENTS_BY_CELL_TABLE)?;
            let mut ids = Vec::new();
            for entry in by_cell.range(lo..=hi)? {
                ids.push(entry?.1.value());
            }
            ids
        };
        let rows = txn.open_statement_rows()?;
        let mut latest: Option<u64> = None;
        for id in ids {
            let Some(row) = rows.get(&id)? else {
                continue;
            };
            let Some(claim) = statement_from_metadata(&row.value()) else {
                continue;
            };
            if claim.tombstoned
                || claim.polarity != self.polarity
                || claim.object != StatementObject::Entity(self.object)
            {
                continue;
            }
            let in_force = matches!(claim.currency, Currency::Current | Currency::Contested);
            match claim.valid_to_unix_nanos {
                None if in_force => return Ok(Some(None)),
                None => {}
                Some(end) => latest = Some(latest.map_or(end, |known| known.max(end))),
            }
        }
        Ok(latest.map(Some))
    }

    /// Whether an edge row states this value: this predicate in its label,
    /// the value in the object role, this polarity.
    fn stated_by(&self, row: &RelationMetadata) -> bool {
        let polarity = match self.polarity {
            Polarity::Affirmed => EdgePolarity::Affirmed,
            Polarity::Denied => EdgePolarity::Denied,
        };
        row.polarity() == polarity
            && row.open_label().is_some_and(|label| {
                label.predicate == Some(self.predicate)
                    && label
                        .role
                        .as_ref()
                        .is_some_and(|role| role.slot() == GenericRelationSlot::Object)
            })
    }
}
