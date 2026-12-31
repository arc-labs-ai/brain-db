//! Memory-to-memory links an assertion set implies, published with the set.
//!
//! - **Supersedes.** A memory whose fact displaced an earlier memory's value
//!   of the same `(subject, predicate)` cell, or whose relation superseded an
//!   earlier memory's relation, `Supersedes` that memory, and so does a
//!   memory whose fact takes over the cell at a later start it schedules
//!   ("from Monday the standup is at 10:00" after "the standup is at 9:30"):
//!   the earlier value ends where the scheduled one starts. The edge runs from
//!   the newer memory to the older one.
//! - **Thread continuation.** Two memories continue one thread when each
//!   states an event of the same subject entity (whatever each event's
//!   action), when a fact of each states the same predicate of the same
//!   subject entity (one statement cell), or when a fact of each relates the
//!   same two entities under the same relation type. Within a thread a memory
//!   is `ContinuedBy` its nearest later memory and continues its nearest
//!   earlier one, ordered by the time each memory's fact holds (event time,
//!   then validity start, then the memory's ingestion time), ties broken by
//!   memory id. A thread spans sessions and time gaps; timeline adjacency
//!   (`FollowedBy`) is the succession stage's alone, so the two never share
//!   an edge.
//! - **Summaries stay outside threads.** A `Consolidated` memory only restates
//!   its sources, so it is never a member of a thread: it derives no thread
//!   link and no other memory's thread places it.
//!
//! Every edge is derived (`AUTO_DERIVED`, [`derived_by::ASSERTION_LINKS`]), so
//! forgetting either endpoint removes it, and each publication of a memory's
//! assertion set first removes the links its previous set implied.
//!
//! Bounds: at most [`MAX_THREAD_KEYS`] thread keys per memory, subject events
//! first, and at most [`MAX_THREAD_PEERS`] statements or relations read per
//! key.

use std::collections::{BTreeSet, HashSet};

use brain_core::{
    EdgeKind, EdgeKindRef, EntityId, MemoryId, MemoryKind, NodeRef, PredicateId, RelationTypeId,
    StatementKind,
};
use brain_storage::SpaceIdentity;
use redb::ReadableTable;

use crate::space_derivation::{GraphRows, SpaceDerivationError};
use crate::statement::StatementOpError;
use crate::tables::edge::{
    derived_by, origin, range_bounds, zero_disambiguator, EdgeData, EdgeKey, EdgeOpError,
    ScopedEdgeWriter, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::relation::RELATION_METADATA_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    cell_index_bounds, subject_kind_byte, CellIndexKey, OpenStatementRows, STATEMENTS_BY_CELL_TABLE,
};
use crate::StatementWriteTransaction;

/// The most thread keys one memory's assertion set contributes.
pub const MAX_THREAD_KEYS: usize = 8;
/// The most statements or relations read to place one thread key.
pub const MAX_THREAD_PEERS: usize = 64;

/// What one memory's thread is keyed on, in the order a memory's keys are
/// taken under [`MAX_THREAD_KEYS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ThreadKey {
    /// The events of one subject entity: its timeline.
    Events { subject: EntityId },
    /// A `(subject, predicate)` statement cell.
    Cell {
        subject: EntityId,
        predicate: PredicateId,
    },
    /// The endpoints and type of a relation.
    Pair {
        from: EntityId,
        relation_type: RelationTypeId,
        to: EntityId,
    },
}

impl ThreadKey {
    /// The statement-cell index range holding this key's statements, and
    /// whether only events count: a subject's events span every predicate of
    /// the subject, a cell is one predicate. `None` for a relation pair.
    fn statement_cells(self, scope: RowScope) -> Option<(CellIndexKey, CellIndexKey, bool)> {
        match self {
            Self::Events { subject } => Some((
                cell_index_bounds(scope, subject.to_bytes(), 0).0,
                cell_index_bounds(scope, subject.to_bytes(), u32::MAX).1,
                true,
            )),
            Self::Cell { subject, predicate } => {
                let (low, high) = cell_index_bounds(scope, subject.to_bytes(), predicate.raw());
                Some((low, high, false))
            }
            Self::Pair { .. } => None,
        }
    }
}

/// A memory's place in one thread: when its fact holds, then its id.
type ThreadPosition = (u64, MemoryId);

/// The supersessions one publication found, as `(newer, older)` memories.
#[derive(Default)]
pub struct Supersessions {
    pairs: BTreeSet<(MemoryId, MemoryId)>,
}

impl Supersessions {
    /// Records that `newer` states a value that displaced `older`'s.
    pub fn record(&mut self, newer: MemoryId, older: MemoryId) {
        if newer != older {
            self.pairs.insert((newer, older));
        }
    }
}

/// Replaces the derived memory links of `memory` with the ones its published
/// statements, relations and supersessions imply.
pub fn publish_memory_links(
    txn: &StatementWriteTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    memory: MemoryId,
    published: &GraphRows,
    at: u64,
) -> Result<(), SpaceDerivationError> {
    let supersessions = &published.supersessions;
    let writer = ScopedEdgeWriter::new(txn, scope, identity)?;
    withdraw_memory_links(txn, &writer, memory)?;
    let data = EdgeData::new(1.0, origin::AUTO_DERIVED, derived_by::ASSERTION_LINKS, at);
    // An edge a client or another derivation already holds stays theirs: the
    // assertions imply it too, but withdrawing them must not remove it.
    let link = |from: MemoryId, kind: EdgeKind, to: MemoryId| {
        let key = EdgeKey {
            from: NodeRef::Memory(from),
            kind: EdgeKindRef::Builtin(kind),
            to: NodeRef::Memory(to),
            disambiguator: zero_disambiguator(),
        };
        if txn
            .open_table(EDGES_TABLE)?
            .get(key.encode().as_slice())?
            .is_some()
        {
            return Ok(());
        }
        writer
            .link(
                NodeRef::Memory(from),
                EdgeKindRef::Builtin(kind),
                NodeRef::Memory(to),
                zero_disambiguator(),
                &data,
            )
            .map_err(SpaceDerivationError::from)
    };
    for &(newer, older) in &supersessions.pairs {
        if live_in_scope(txn, scope, newer)? && live_in_scope(txn, scope, older)? {
            link(newer, EdgeKind::Supersedes, older)?;
        }
    }
    let mut keys = BTreeSet::new();
    if !threaded(txn, scope, memory)? {
        return Ok(());
    }
    let rows = txn.open_statement_rows()?;
    for id in &published.statements {
        let Some(row) = rows.get(&id.to_bytes())? else {
            continue;
        };
        let row = row.value();
        if row.scope() != scope
            || row.subject_entity_bytes == [0; 16]
            || row.subject_kind == subject_kind_byte::LITERAL
        {
            continue;
        }
        let subject = EntityId::from_bytes(row.subject_entity_bytes);
        if row.kind() == Some(StatementKind::Event) {
            keys.insert(ThreadKey::Events { subject });
        }
        keys.insert(ThreadKey::Cell {
            subject,
            predicate: PredicateId::from(row.predicate_id),
        });
    }
    drop(rows);
    {
        let sidecar = txn.open_table(RELATION_METADATA_TABLE)?;
        for id in &published.relations {
            let Some(row) = sidecar.get(&id.to_bytes())? else {
                continue;
            };
            let row = row.value();
            let Some((from, to)) = row.entity_endpoints() else {
                continue;
            };
            keys.insert(ThreadKey::Pair {
                from,
                relation_type: RelationTypeId::from(row.relation_type_id),
                to,
            });
        }
    }
    let mut linked = HashSet::new();
    for key in keys.into_iter().take(MAX_THREAD_KEYS) {
        let positions = thread_positions(txn, scope, key)?;
        let Some(own) = positions
            .iter()
            .filter(|(_, peer)| *peer == memory)
            .min()
            .copied()
        else {
            continue;
        };
        let earlier = positions
            .iter()
            .filter(|position| position.1 != memory && **position < own)
            .max();
        let later = positions
            .iter()
            .filter(|position| position.1 != memory && **position > own)
            .min();
        if let Some(&(_, predecessor)) = earlier {
            if linked.insert((predecessor, memory)) {
                link(predecessor, EdgeKind::ContinuedBy, memory)?;
            }
        }
        if let Some(&(_, successor)) = later {
            if linked.insert((memory, successor)) {
                link(memory, EdgeKind::ContinuedBy, successor)?;
            }
        }
    }
    Ok(())
}

/// Removes every link a publication of `memory`'s assertion set derived,
/// whichever direction it runs.
fn withdraw_memory_links(
    txn: &StatementWriteTransaction,
    writer: &ScopedEdgeWriter<'_>,
    memory: MemoryId,
) -> Result<(), SpaceDerivationError> {
    let anchor = NodeRef::Memory(memory);
    let (low, high) = range_bounds(anchor, None);
    let mut doomed = Vec::new();
    for (incoming, table) in [(false, EDGES_TABLE), (true, EDGES_REVERSE_TABLE)] {
        let edges = txn.open_table(table)?;
        for entry in edges.range(low.as_slice()..=high.as_slice())? {
            let (key, data) = entry?;
            let key = EdgeKey::decode(key.value()).map_err(EdgeOpError::from)?;
            let data = data.value();
            if key.from != anchor
                || data.origin != origin::AUTO_DERIVED
                || data.derived_by != derived_by::ASSERTION_LINKS
            {
                continue;
            }
            let NodeRef::Memory(peer) = key.to else {
                continue;
            };
            let EdgeKindRef::Builtin(kind) = key.kind else {
                continue;
            };
            let (from, to) = if incoming {
                (peer, memory)
            } else {
                (memory, peer)
            };
            doomed.push((from, kind, to, key.disambiguator));
        }
    }
    for (from, kind, to, disambiguator) in doomed {
        writer.unlink(
            NodeRef::Memory(from),
            EdgeKindRef::Builtin(kind),
            NodeRef::Memory(to),
            disambiguator,
        )?;
    }
    Ok(())
}

/// Every live memory of `scope` that holds `key`, with its thread position.
fn thread_positions(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    key: ThreadKey,
) -> Result<Vec<ThreadPosition>, SpaceDerivationError> {
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let ingested = |memory: MemoryId| -> Result<Option<u64>, SpaceDerivationError> {
        Ok(memories
            .get(memory.to_be_bytes())?
            .map(|row| row.value())
            .filter(|row| live_row(row, scope) && threads(row))
            .map(|row| row.ingested_at))
    };
    let mut positions = Vec::new();
    match key.statement_cells(scope) {
        Some((low, high, events_only)) => {
            let cell = txn.open_table(STATEMENTS_BY_CELL_TABLE)?;
            let rows = txn.open_statement_rows()?;
            for entry in cell.range(low..=high)?.take(MAX_THREAD_PEERS) {
                let (_, id) = entry?;
                let Some(row) = rows.get(&id.value())? else {
                    continue;
                };
                let row = row.value();
                if row.scope() != scope || (events_only && row.kind() != Some(StatementKind::Event))
                {
                    continue;
                }
                let held = row
                    .event_at_unix_nanos
                    .or(row.valid_from_unix_nanos)
                    .filter(|at| *at > 0);
                let statement = crate::tables::statement::statement_from_metadata(&row)
                    .ok_or(StatementOpError::DecodeFailed)?;
                for memory in
                    crate::statement::read_evidence_ids_w(txn, scope, &statement.evidence)?
                {
                    if let Some(at) = ingested(memory)? {
                        positions.push((held.unwrap_or(at), memory));
                    }
                }
            }
        }
        None => {
            let ThreadKey::Pair {
                from,
                relation_type,
                to,
            } = key
            else {
                return Ok(positions);
            };
            let anchor = NodeRef::Entity(from);
            let target = NodeRef::Entity(to);
            let (low, high) = range_bounds(anchor, Some(EdgeKindRef::Typed(relation_type)));
            let edges = txn.open_table(EDGES_TABLE)?;
            let sidecar = txn.open_table(RELATION_METADATA_TABLE)?;
            let mut read = 0;
            for entry in edges.range(low.as_slice()..=high.as_slice())? {
                let (edge, _) = entry?;
                let edge = EdgeKey::decode(edge.value()).map_err(EdgeOpError::from)?;
                if edge.from != anchor || edge.to != target {
                    continue;
                }
                read += 1;
                if read > MAX_THREAD_PEERS {
                    break;
                }
                let Some(row) = sidecar.get(&edge.disambiguator)? else {
                    continue;
                };
                let row = row.value();
                if !scope.owns(row.namespace_id, row.space_id_bytes) || !row.is_current() {
                    continue;
                }
                let held = row.valid_from_unix_nanos.filter(|at| *at > 0);
                for memory in row
                    .evidence_inline
                    .iter()
                    .map(|id| MemoryId::from_be_bytes(*id))
                {
                    if let Some(at) = ingested(memory)? {
                        positions.push((held.unwrap_or(at), memory));
                    }
                }
            }
        }
    }
    Ok(positions)
}

fn live_row(row: &MemoryMetadata, scope: RowScope) -> bool {
    scope.owns(row.namespace_id, row.space_id_bytes) && row.is_active()
}

/// Whether a memory takes part in threads: every kind but a `Consolidated`
/// summary, which only restates its sources.
fn threads(row: &MemoryMetadata) -> bool {
    !matches!(row.kind(), Ok(MemoryKind::Consolidated))
}

/// Whether `memory` takes part in threads, read from its row.
fn threaded(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, SpaceDerivationError> {
    Ok(txn
        .open_table(MEMORIES_TABLE)?
        .get(memory.to_be_bytes())?
        .is_some_and(|row| {
            let row = row.value();
            live_row(&row, scope) && threads(&row)
        }))
}

fn live_in_scope(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, SpaceDerivationError> {
    Ok(txn
        .open_table(MEMORIES_TABLE)?
        .get(memory.to_be_bytes())?
        .is_some_and(|row| live_row(&row.value(), scope)))
}
