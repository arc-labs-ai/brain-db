//! Re-folding an edge group in origin order.
//!
//! A relation that sorts before a relation already logged in its group
//! settles as if every logged relation had arrived in origin order: the
//! group's fold — fold into the same qualified relation, requalify one stated
//! with another modality — is run again over the log, each relation at its own
//! derivation time, and the group's rows are rewritten to the result. A
//! relation the fold makes a contribution to another but that already has a
//! row keeps it, superseded by the relation it folds into, as it was entered.
//!
//! A withdrawn write leaves its groups as if it had never been written: its
//! relations leave the log, the remaining relations are folded again in
//! origin order, each row's evidence becomes its own and that of the
//! relations folded into it, and every row the write's relations held is
//! unlinked and tombstoned.

use brain_core::derivation_order::{ClaimOrigin, OriginKey};
use brain_core::nodes::relation::ValidityInterval;
use brain_core::{
    canonical_pair, EdgeKindRef, EntityId, MemoryId, NodeRef, RelationId, RelationTypeId,
};
use redb::{ReadableTable, WriteTransaction};

use crate::space_history::HistoryRelation;
use crate::space_stats::GraphRowTable;
use crate::tables::edge::{unlink, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::relation::{
    RelationMetadata, RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE,
};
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
    if !is_fold_of_log(wtxn, scope, group, &steps, &[])? {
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
    // The arriving relation's own evidence joins the row it lands in when
    // its derivation records it.
    let arriving_id = steps[incoming].id;
    for step in &steps {
        write_step_with_evidence(wtxn, scope, &steps, step, Some(arriving_id), &[])?;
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

/// Withdraw the relations the write at `origin` logged in `group`, after the
/// write's evidence was withdrawn from the group's rows. When the remaining
/// relations' rows are a fold of the remaining log, they are folded again in
/// origin order with each row's evidence its own and that of the relations
/// folded into it, and every live row of a withdrawn relation is unlinked and
/// tombstoned at `at_unix_nanos` with only its own evidence; each is returned
/// as it stood before. Otherwise the relations only leave the log.
pub fn withdraw(
    wtxn: &WriteTransaction,
    scope: RowScope,
    group: EdgeGroup,
    origin: OriginKey,
    memory: MemoryId,
    at_unix_nanos: u64,
) -> Result<Vec<HistoryRelation>, RelationOpError> {
    let logged = edge_log::group_relations(wtxn, scope, group)?;
    let is_write =
        |l: &edge_log::LoggedRelation| l.claim.origin() == origin && l.derived_from(memory);
    if !logged.iter().any(is_write) {
        return Ok(Vec::new());
    }
    let written: Vec<ClaimOrigin> = logged
        .iter()
        .filter(|l| is_write(l))
        .map(|l| l.claim)
        .collect();
    let mut steps = Vec::with_capacity(logged.len());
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
    edge_log::take_origin(wtxn, scope, group, origin, memory)?;
    let (withdrawn, mut steps): (Vec<Step>, Vec<Step>) =
        steps.into_iter().partition(|s| written.contains(&s.claim));
    let heirs = inherit_rows(&mut steps, &withdrawn);
    for &(heir, own) in &heirs {
        edge_log::remove(wtxn, scope, group, steps[heir].claim, own)?;
    }
    let renewed: Vec<RelationId> = heirs.iter().map(|&(heir, _)| steps[heir].id).collect();
    if !is_fold_of_log(wtxn, scope, group, &steps, &withdrawn)? {
        return Ok(Vec::new());
    }
    run(&mut steps);
    for step in &steps {
        write_step_with_evidence(wtxn, scope, &steps, step, None, &renewed)?;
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
    let mut tombstoned = Vec::new();
    for step in &withdrawn {
        // A remaining relation that entered the same id holds the row.
        if steps.iter().any(|s| s.id == step.id) {
            continue;
        }
        let Some(stored) = &step.stored else {
            continue;
        };
        if stored.is_tombstoned() {
            continue;
        }
        tombstoned.push(super::relation_before_image(step.id, stored)?);
        retire_withdrawn(wtxn, scope, step, stored, at_unix_nanos)?;
    }
    tracing::debug!(
        target: "brain_metadata::relation",
        relations = steps.len(),
        withdrawn = withdrawn.len(),
        "edge group re-folded without a withdrawn write",
    );
    Ok(tombstoned)
}

/// Hand each live row a withdrawn relation held to its heir: the earliest
/// remaining relation folded into it that has no row of its own. The heir
/// enters under the row's id, so the row, its edges and every reference to it
/// carry on as the heir's. Returns each heir's position and its own id.
fn inherit_rows(steps: &mut [Step], withdrawn: &[Step]) -> Vec<(usize, RelationId)> {
    let mut heirs = Vec::new();
    for gone in withdrawn {
        let Some(stored) = gone.stored.as_ref().filter(|row| !row.is_tombstoned()) else {
            continue;
        };
        if steps.iter().any(|s| s.id == gone.id) {
            continue;
        }
        let Some(at) = steps
            .iter()
            .position(|s| s.logged_into == Some(Some(gone.id)) && s.stored.is_none())
        else {
            continue;
        };
        let heir = &mut steps[at];
        let own = heir.id;
        heir.id = gone.id;
        heir.stored = Some(stored.clone());
        if heir.entered.chain_root_bytes == own.to_bytes() {
            heir.entered.chain_root_bytes = gone.id.to_bytes();
        }
        heirs.push((at, own));
    }
    heirs
}

/// Unlink and tombstone the live row of a withdrawn relation, leaving it only
/// its own evidence.
fn retire_withdrawn(
    wtxn: &WriteTransaction,
    scope: RowScope,
    step: &Step,
    stored: &RelationMetadata,
    at_unix_nanos: u64,
) -> Result<(), RelationOpError> {
    let mut row = stored.clone();
    set_evidence(
        wtxn,
        scope,
        step.id,
        &mut row,
        &step.entered.evidence_inline,
    )?;
    wtxn.open_table(RELATION_METADATA_TABLE)?
        .put_graph_row(wtxn, &step.id.to_bytes(), &row)?;
    let (from, to) = endpoints(&row);
    let kind = EdgeKindRef::Typed(RelationTypeId::from(row.relation_type_id));
    let mut edges = wtxn.open_table(EDGES_TABLE)?;
    let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
    unlink(
        &mut edges,
        &mut reverse,
        NodeRef::Entity(from),
        kind,
        NodeRef::Entity(to),
        step.id.to_bytes(),
    )?;
    if row.is_symmetric() && from != to {
        unlink(
            &mut edges,
            &mut reverse,
            NodeRef::Entity(to),
            kind,
            NodeRef::Entity(from),
            step.id.to_bytes(),
        )?;
    }
    drop((edges, reverse));
    super::relation_tombstone(wtxn, step.id, at_unix_nanos)
}

/// Make `row`'s evidence exactly `evidence`, keeping the evidence index in
/// step.
fn set_evidence(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: RelationId,
    row: &mut RelationMetadata,
    evidence: &[[u8; 16]],
) -> Result<(), RelationOpError> {
    let mut index = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
    let (ns, sp) = (scope.namespace_id, scope.space_id_bytes);
    for memory in &row.evidence_inline {
        if !evidence.contains(memory) {
            index.remove(&(ns, sp, *memory, id.to_bytes()))?;
        }
    }
    for memory in evidence {
        if !row.evidence_inline.contains(memory) {
            index.insert(&(ns, sp, *memory, id.to_bytes()), &())?;
        }
    }
    row.evidence_inline = evidence.to_vec();
    Ok(())
}

/// [`write_step`], with a row's evidence its own and that of the relations
/// the fold folded into it, `pending` aside.
fn write_step_with_evidence(
    wtxn: &WriteTransaction,
    scope: RowScope,
    steps: &[Step],
    step: &Step,
    pending: Option<RelationId>,
    renewed: &[RelationId],
) -> Result<(), RelationOpError> {
    write_step(wtxn, scope, steps, step, renewed)?;
    let Some(at) = steps.iter().position(|s| s.id == step.id) else {
        return Ok(());
    };
    let mut evidence: Vec<[u8; 16]> = step.entered.evidence_inline.clone();
    if step.folded_into.is_none() {
        let memories = wtxn.open_table(crate::tables::memory::MEMORIES_TABLE)?;
        for folded in steps
            .iter()
            .filter(|s| s.folded_into == Some(at) && Some(s.id) != pending)
        {
            for memory in &folded.entered.evidence_inline {
                // A forgotten memory witnesses nothing until it is restored.
                let active = memories.get(memory)?.is_some_and(|row| {
                    row.value().flags & crate::tables::memory::flags::ACTIVE != 0
                });
                if active && !evidence.contains(memory) {
                    evidence.push(*memory);
                }
            }
        }
    }
    let row = wtxn
        .open_table(RELATION_METADATA_TABLE)?
        .get(&step.id.to_bytes())?
        .map(|g| g.value());
    let Some(mut row) = row else {
        return Ok(());
    };
    if row.evidence_inline == evidence {
        return Ok(());
    }
    set_evidence(wtxn, scope, step.id, &mut row, &evidence)?;
    wtxn.open_table(RELATION_METADATA_TABLE)?
        .put_graph_row(wtxn, &step.id.to_bytes(), &row)?;
    Ok(())
}

/// Whether the group's rows are exactly what its logged relations folded to:
/// every logged relation that is a row of its own present and live, and
/// every current relation of the type between the pair, either way round,
/// logged or one of the `withdrawn` relations about to be retired.
fn is_fold_of_log(
    wtxn: &WriteTransaction,
    scope: RowScope,
    group: EdgeGroup,
    steps: &[Step],
    withdrawn: &[Step],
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
            if !steps.iter().chain(withdrawn).any(|step| step.id == id) {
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
    let successor_start = new
        .valid_from_unix_nanos
        .unwrap_or(new.extracted_at_unix_nanos);
    steps[k].state = new;
    let replaced = &mut steps[j].state;
    replaced.superseded_by_bytes = Some(steps[k].id.to_bytes());
    if replaced.valid_to_unix_nanos.is_none() {
        replaced.valid_to_unix_nanos = ValidityInterval::open_from(replaced.valid_from_unix_nanos)
            .closed_by(successor_start)
            .to();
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
/// change keeps its window, unless its successor is one of the `renewed`
/// rows a withdrawn relation handed to an heir.
fn write_step(
    wtxn: &WriteTransaction,
    scope: RowScope,
    steps: &[Step],
    step: &Step,
    renewed: &[RelationId],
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
    let successor_renewed = desired
        .superseded_by_bytes
        .is_some_and(|next| renewed.iter().any(|id| id.to_bytes() == next));
    if standing(&desired) == standing(stored) && !successor_renewed {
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
