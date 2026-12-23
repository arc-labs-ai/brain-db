//! Re-folding an edge group in origin order.
//!
//! A relation that sorts before a relation already logged in its group
//! settles as if every logged relation had arrived in origin order: the
//! group's fold — fold into the same qualified relation, requalify one stated
//! with another modality — is run again over the log, each relation at its own
//! derivation time, and the group's rows are rewritten to the result. A
//! relation the fold makes a contribution to another but that already has a
//! row keeps it, superseded by the relation it folds into, as it was entered.

use brain_core::derivation_order::ClaimOrigin;
use brain_core::{canonical_pair, EntityId, RelationId};
use redb::{ReadableTable, WriteTransaction};

use crate::space_stats::GraphRowTable;
use crate::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use crate::tables::scope::RowScope;

use super::super::edge_log::{self, EdgeGroup, EdgeLogEntry};
use super::{current_relations_keyed, insert_relation_row, RelationOpError};

#[cfg(all(test, not(miri)))]
mod tests;

/// The incoming relation of a re-fold, as it would enter its group.
pub struct Arriving {
    pub claim: ClaimOrigin,
    pub id: RelationId,
    pub at_unix_nanos: u64,
    pub entered: RelationMetadata,
}

/// One relation of the fold.
struct Step {
    claim: ClaimOrigin,
    id: RelationId,
    at: u64,
    entered: RelationMetadata,
    /// The row's standing after the fold.
    state: RelationMetadata,
    /// The row in the store before the re-fold.
    stored: Option<RelationMetadata>,
    /// The step it folded into, by its position in the fold.
    folded_into: Option<usize>,
    /// Where the log placed it before the re-fold; `None` for the arriving
    /// relation.
    logged_into: Option<Option<RelationId>>,
}

/// Re-fold `group` with `arriving` in origin order and return the relation
/// the arriving relation lands in: its own row, or the row it folds into.
/// `None` when the group is no longer a fold of its log, and the relation
/// settles in arrival order.
pub fn refold(
    wtxn: &WriteTransaction,
    scope: RowScope,
    group: EdgeGroup,
    arriving: Arriving,
) -> Result<Option<RelationId>, RelationOpError> {
    let logged = edge_log::group_relations(wtxn, scope, group)?;
    let mut steps = Vec::with_capacity(logged.len() + 1);
    {
        let rows = wtxn.open_table(RELATION_METADATA_TABLE)?;
        for relation in logged {
            let stored = rows.get(&relation.id.to_bytes())?.map(|g| g.value());
            let logged_into = Some(relation.folded_into());
            steps.push(Step {
                claim: relation.claim,
                id: relation.id,
                at: relation.entry.at_unix_nanos,
                state: relation.entry.entered.clone(),
                entered: relation.entry.entered,
                stored,
                folded_into: None,
                logged_into,
            });
        }
    }
    if !is_fold_of_log(wtxn, scope, group, &steps)? {
        return Ok(None);
    }
    let incoming = steps.partition_point(|s| s.claim < arriving.claim);
    steps.insert(
        incoming,
        Step {
            claim: arriving.claim,
            id: arriving.id,
            at: arriving.at_unix_nanos,
            state: arriving.entered.clone(),
            entered: arriving.entered,
            stored: None,
            folded_into: None,
            logged_into: None,
        },
    );

    run(&mut steps);
    for step in &steps {
        write_step(wtxn, scope, &steps, step)?;
    }
    for step in &steps {
        let Some(was) = step.logged_into else {
            continue;
        };
        let now = step.folded_into.map(|into| steps[into].id);
        if was != now {
            let entry = EdgeLogEntry {
                entered: step.entered.clone(),
                at_unix_nanos: step.at,
                folded_into_bytes: now.map(RelationId::to_bytes),
            };
            edge_log::put(wtxn, scope, group, step.claim, step.id, &entry)?;
        }
    }
    tracing::debug!(
        target: "brain_metadata::relation",
        relations = steps.len(),
        position = incoming,
        "edge group re-folded in origin order",
    );
    let landed = &steps[incoming];
    Ok(Some(
        landed.folded_into.map_or(landed.id, |into| steps[into].id),
    ))
}

/// Whether the group's rows are exactly what its logged relations folded to:
/// every logged relation that is a row of its own present and live, and
/// every current relation of the type between the pair, either way round,
/// logged.
fn is_fold_of_log(
    wtxn: &WriteTransaction,
    scope: RowScope,
    group: EdgeGroup,
    steps: &[Step],
) -> Result<bool, RelationOpError> {
    for step in steps {
        match &step.stored {
            Some(row) if row.is_tombstoned() || row.scope() != scope => return Ok(false),
            Some(_) => {}
            None if step.logged_into == Some(None) => return Ok(false),
            None => {}
        }
    }
    let (from, to) = group.pair();
    for (a, b) in [(from, to), (to, from)] {
        for (id, _) in current_relations_keyed(wtxn, scope, group.relation_type(), a, b)? {
            if !steps.iter().any(|step| step.id == id) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn endpoints(row: &RelationMetadata) -> (EntityId, EntityId) {
    (
        EntityId::from_bytes(row.from_bytes),
        EntityId::from_bytes(row.to_bytes),
    )
}

/// The fold, in memory, with the write path's own rules: a relation folds
/// into the current relation of its pair with the same qualification, and
/// otherwise replaces the current one stated with another modality. Among
/// several, the lowest relation id is found first, as the write path's edge
/// scan finds it.
fn run(steps: &mut [Step]) {
    for k in 0..steps.len() {
        steps[k].state = steps[k].entered.clone();
        steps[k].folded_into = None;
        let (from, to) = endpoints(&steps[k].entered);
        let symmetric = steps[k].entered.is_symmetric();
        let label = steps[k].entered.open_label();
        let (polarity, modality) = (steps[k].entered.polarity(), steps[k].entered.modality());
        let mut candidates: Vec<usize> = (0..k)
            .filter(|&j| {
                let row = &steps[j].state;
                let at = endpoints(row);
                steps[j].folded_into.is_none()
                    && row.is_current()
                    && (at == (from, to) || (symmetric && row.is_symmetric() && at == (to, from)))
                    && row.matches_open_label(label.as_ref())
                    && row.polarity() == polarity
            })
            .collect();
        candidates.sort_by_key(|&j| steps[j].id.to_bytes());
        if let Some(&j) = candidates
            .iter()
            .find(|&&j| steps[j].state.modality() == modality)
        {
            steps[k].folded_into = Some(j);
            continue;
        }
        if let Some(&j) = candidates.first() {
            supersede(steps, j, k);
        }
    }
}

/// Step `k` replaces step `j`, as a requalification does.
fn supersede(steps: &mut [Step], j: usize, k: usize) {
    let old_id = steps[j].id;
    let old = steps[j].state.clone();
    let chain_root = if old.supersedes_bytes.is_none() {
        old_id.to_bytes()
    } else {
        old.chain_root_bytes
    };
    let mut new = steps[k].entered.clone().with_open_label_of(&old);
    new.version = old.version.saturating_add(1);
    new.supersedes_bytes = Some(old_id.to_bytes());
    new.superseded_by_bytes = None;
    new.chain_root_bytes = chain_root;
    new.is_symmetric = old.is_symmetric;
    if old.is_symmetric() {
        let (a, b) = canonical_pair(
            EntityId::from_bytes(new.from_bytes),
            EntityId::from_bytes(new.to_bytes),
        );
        (new.from_bytes, new.to_bytes) = (a.to_bytes(), b.to_bytes());
    }
    let extracted_at = new.extracted_at_unix_nanos;
    steps[k].state = new;
    let replaced = &mut steps[j].state;
    replaced.superseded_by_bytes = Some(steps[k].id.to_bytes());
    if replaced.valid_to_unix_nanos.is_none() {
        replaced.valid_to_unix_nanos = Some(extracted_at);
    }
    replaced.is_current = 0;
}

/// Where a row stands in its chain: currency, successor, predecessor,
/// version and chain root.
type Standing = (u8, Option<[u8; 16]>, Option<[u8; 16]>, u32, [u8; 16]);

fn standing(row: &RelationMetadata) -> Standing {
    (
        row.is_current,
        row.superseded_by_bytes,
        row.supersedes_bytes,
        row.version,
        row.chain_root_bytes,
    )
}

/// Write one step's row as the fold left it. A row whose standing did not
/// change keeps its window.
fn write_step(
    wtxn: &WriteTransaction,
    scope: RowScope,
    steps: &[Step],
    step: &Step,
) -> Result<(), RelationOpError> {
    let desired = match step.folded_into {
        Some(into) => {
            let survivor = steps[into].id;
            if let Some(subject) = step.entered.asserted_by() {
                crate::entity::lifecycle::relation_attribute_to_subject(
                    wtxn, scope, survivor, subject,
                )?;
            }
            let mut kept = step.entered.clone();
            kept.superseded_by_bytes = Some(survivor.to_bytes());
            kept.is_current = 0;
            kept
        }
        None => step.state.clone(),
    };
    let Some(stored) = &step.stored else {
        if step.folded_into.is_none() {
            insert_relation_row(wtxn, scope, step.id, &desired, step.at)?;
        }
        return Ok(());
    };
    let mut desired = desired;
    desired.flags = stored.flags;
    desired.evidence_inline.clone_from(&stored.evidence_inline);
    if standing(&desired) == standing(stored) {
        desired.valid_to_unix_nanos = stored.valid_to_unix_nanos;
    }
    if &desired != stored {
        wtxn.open_table(RELATION_METADATA_TABLE)?.put_graph_row(
            wtxn,
            &step.id.to_bytes(),
            &desired,
        )?;
    }
    Ok(())
}
