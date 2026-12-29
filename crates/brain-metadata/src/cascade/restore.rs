use brain_core::nodes::relation::ValidityInterval;
use brain_core::{Currency, EntityId, PredicateId, StatementId, StatementKind};
use redb::ReadableTable;

use crate::schema::kind::kind_supersedes_w;
use crate::space_schema::space_declared_predicate;
use crate::statement::StatementOpError;
use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::statement::{
    cell_index_key, subject_kind_byte, OpenStatementRows, StatementMetadata,
    STATEMENTS_BY_CELL_TABLE,
};
use crate::StatementWriteTransaction;

pub enum Restoration {
    Current,
    Contested,
    PreviouslySuperseded,
    /// Superseded by a current claim starting at `successor_start`; an open
    /// end closes as a supersede closes it, never before the claim's own start.
    Superseded {
        successor: StatementId,
        successor_start: u64,
    },
}

impl Restoration {
    fn superseded_by(id: [u8; 16], successor: &StatementMetadata) -> Self {
        Self::Superseded {
            successor: StatementId::from(id),
            successor_start: successor
                .valid_from_unix_nanos
                .unwrap_or(successor.extracted_at_unix_nanos),
        }
    }

    pub fn apply(self, row: &mut StatementMetadata) -> Currency {
        match self {
            Self::Current => Currency::Current,
            Self::Contested => Currency::Contested,
            Self::PreviouslySuperseded => Currency::Superseded,
            Self::Superseded {
                successor,
                successor_start,
            } => {
                row.superseded_by_bytes = Some(successor.to_bytes());
                if row.valid_to_unix_nanos.is_none() && row.kind != StatementKind::Event.as_u8() {
                    row.valid_to_unix_nanos =
                        ValidityInterval::open_from(row.valid_from_unix_nanos)
                            .closed_by(successor_start)
                            .to();
                }
                Currency::Superseded
            }
        }
    }
}

/// Restore a claim to its live contest or its prior currency. A closed
/// contest member defers to a current member. Without a current member,
/// the same cell rule applies as for a previously current claim.
pub fn restored_currency(
    wtxn: &StatementWriteTransaction,
    row: &StatementMetadata,
    prior_is_current: bool,
) -> Result<Restoration, StatementOpError> {
    if row.superseded_by_bytes.is_some() {
        return Ok(Restoration::PreviouslySuperseded);
    }
    let prior = if prior_is_current {
        Restoration::Current
    } else {
        Restoration::PreviouslySuperseded
    };
    if row.subject_kind != subject_kind_byte::ENTITY
        || StatementKind::from_u8(row.kind) == StatementKind::Event
    {
        return Ok(prior);
    }

    let scope = row.scope();
    let subject = EntityId::from_bytes(row.subject_entity_bytes);
    let predicate = PredicateId(row.predicate_id);
    let contest = wtxn
        .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?
        .get(&contest_index_key(scope, subject, predicate))?
        .map(|entry| entry.value())
        .filter(|contest| {
            contest
                .contradicting_statement_ids
                .contains(&row.statement_id_bytes)
        });
    if let Some(contest) = &contest {
        if contest.outcome == contradiction_outcome::PENDING {
            return Ok(Restoration::Contested);
        }
    } else if !prior_is_current {
        return Ok(prior);
    }

    let current_key = |id| cell_index_key(scope, row.subject_entity_bytes, row.predicate_id, 1, id);
    let cell = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let rows = wtxn.open_statement_rows()?;
    if let Some(contest) = &contest {
        for id in &contest.contradicting_statement_ids {
            if cell.get(current_key(*id))?.is_some() {
                let successor = rows
                    .get(id)?
                    .ok_or(StatementOpError::NotFound(StatementId::from(*id)))?;
                return Ok(Restoration::superseded_by(*id, &successor.value()));
            }
        }
    }
    for entry in cell.range(current_key([0; 16])..=current_key([0xff; 16]))? {
        let (_, winner) = entry?;
        let id = winner.value();
        let candidate = rows
            .get(&id)?
            .ok_or(StatementOpError::NotFound(StatementId::from(id)))?;
        if candidate.value().kind != row.kind {
            continue;
        }
        if single_valued(wtxn, row)? {
            return Ok(Restoration::superseded_by(id, &candidate.value()));
        }
        break;
    }
    Ok(Restoration::Current)
}

fn single_valued(
    wtxn: &StatementWriteTransaction,
    row: &StatementMetadata,
) -> Result<bool, StatementOpError> {
    if kind_supersedes_w(wtxn, StatementKind::from_u8(row.kind))? {
        return Ok(true);
    }
    let predicate = wtxn
        .open_table(PREDICATES_TABLE)?
        .get(row.predicate_id)?
        .map(|entry| entry.value().to_predicate())
        .ok_or(StatementOpError::UnknownPredicate(row.predicate_id))?;
    Ok(space_declared_predicate(wtxn, row.scope(), predicate)?.is_stateful)
}
