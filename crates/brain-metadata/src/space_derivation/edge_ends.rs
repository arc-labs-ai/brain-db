//! A claim's edge holds exactly as long as its cell holds the claim's value.
//!
//! The edges of a claim are the relations the assertion that filed it
//! projected from the claim's subject to its value's entity, with its
//! polarity. Each edge states the value under its own sense; the cell decides
//! how long the value holds:
//!
//! - while a current or contested claim of the cell states the value with no
//!   end, every edge of every claim of that value is open;
//! - otherwise each ends where the latest claim of the value ends ("Priya
//!   lives in Berlin", then "Priya moved to Amsterdam": the Berlin edge ends
//!   at the move, whichever memory projected it).
//!
//! A value affirmed again reopens its edges; a memory that states nothing of
//! the value leaves them as they are. Edges are set in the transaction that
//! files the claims.

use std::collections::HashSet;

use brain_core::nodes::assertion::Polarity as EdgePolarity;
use brain_core::truth::{Currency, Polarity};
use brain_core::{EntityId, PredicateId, StatementId, StatementObject, SubjectRef};
use redb::{ReadableTable, WriteTransaction};

use crate::space_assertion::AssertionProjection;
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

/// One value of one cell with one polarity: what a claim's edge states.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StatedValue {
    subject: EntityId,
    predicate: PredicateId,
    object: EntityId,
    polarity: Polarity,
}

/// Where the cell's claims of one value end, and those claims.
struct ValueWindow {
    /// `None` while a claim in force states no end, else the latest end.
    end: Option<u64>,
    claims: Vec<StatementId>,
}

impl EdgeEnds {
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

    /// Sets the window of every edge of a claim of each recorded claim's
    /// value to the window the cell gives that value.
    pub fn apply(
        self,
        txn: &WriteTransaction,
        scope: RowScope,
    ) -> Result<(), SpaceDerivationError> {
        let mut seen = HashSet::new();
        for id in self.0 {
            let Some(value) = StatedValue::of(txn, scope, id)? else {
                continue;
            };
            if !seen.insert(value) {
                continue;
            }
            let Some(window) = value.window(txn, scope)? else {
                continue;
            };
            for claim in window.claims {
                for relation in AssertionProjection::Statement(claim).relations_beside(txn)? {
                    crate::relation::ops::relation_set_window_end(
                        txn,
                        scope,
                        relation,
                        window.end,
                        |row| value.stated_by(row),
                    )?;
                }
            }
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

    /// The window the cell gives this value, with the claims stating it;
    /// `None` when no claim of the value is in force and none states an end.
    fn window(
        &self,
        txn: &WriteTransaction,
        scope: RowScope,
    ) -> Result<Option<ValueWindow>, SpaceDerivationError> {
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
        let mut claims = Vec::new();
        let mut open = false;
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
            claims.push(claim.id);
            let in_force = matches!(claim.currency, Currency::Current | Currency::Contested);
            match claim.valid_to_unix_nanos {
                None if in_force => open = true,
                None => {}
                Some(end) => latest = Some(latest.map_or(end, |known| known.max(end))),
            }
        }
        Ok(match (open, latest) {
            (true, _) => Some(ValueWindow { end: None, claims }),
            (false, Some(end)) => Some(ValueWindow {
                end: Some(end),
                claims,
            }),
            (false, None) => None,
        })
    }

    /// Whether an edge row states this value: from the subject to the value's
    /// entity, with this polarity.
    fn stated_by(&self, row: &RelationMetadata) -> bool {
        let polarity = match self.polarity {
            Polarity::Affirmed => EdgePolarity::Affirmed,
            Polarity::Denied => EdgePolarity::Denied,
        };
        row.polarity() == polarity && row.entity_endpoints() == Some((self.subject, self.object))
    }
}
