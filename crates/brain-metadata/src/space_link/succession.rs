//! Event-time succession: the `FollowedBy` links between neighbours of one
//! subject's timeline, and the index that orders it.
//!
//! The succession index holds one row per placed memory in each of two lanes
//! of its `(namespace, space, subject)` timeline: the space-wide lane and its
//! session's lane. A row is keyed by the memory's event time
//! ([`MemoryEventTime`]: the stated source time when the source states one,
//! else the arrival instant), then its encode LSN and its id, so order and
//! adjacency never depend on the order memories were written in, and equal
//! times order the same way on every replay. The temporal policy names the
//! lane links follow: the session lane, or the space-wide lane when it links
//! across sessions.
//!
//! The link pipeline places a memory with [`splice`] in the transaction that
//! applies its link record: the memory gains a link from its predecessor and
//! to its successor, and the link the two held to each other, no longer an
//! adjacency, is retired. A FORGET takes the memory out with
//! [`withdraw_from_succession`] in the transaction that tombstones it: its own
//! succession links go and its predecessor links to its successor. Each step
//! reads the two neighbours with one ordered lookup apiece, so its cost does
//! not grow with the timeline. A crash leaves the adjacency before the step
//! or after it, never both and never neither.
//!
//! A link joins two neighbours whose instants lie at most the policy's window
//! apart; its weight decays with that gap. Neighbours whose times are equal at
//! the coarser of their precisions are linked as
//! [`FollowedOrdering::WithinPrecision`]: adjacent, but neither happened
//! before the other.

use std::ops::Bound;

use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
use redb::{ReadableTable, Table, TableDefinition, WriteTransaction};

use super::{active_memory, memory_edge, LinkHistory, SpaceLinkError, SuccessionPolicy};
use crate::space_history::HistoryChange;
use crate::tables::edge::{
    derived_by, origin as edge_origin, range_bounds, reverse_index_key, zero_disambiguator,
    EdgeData, EdgeKey, EdgeOpError, ScopedEdgeWriter, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use crate::tables::memory::{MemoryEventTime, MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;

/// The succession index: `(namespace BE, space, subject, lane, session BE,
/// event instant (order-preserving), encode LSN BE, memory id)` → the event's
/// precision span `[from, until)` as two big-endian signed instants.
pub const MEMORY_SUCCESSION_TABLE: TableDefinition<'static, &[u8], [u8; 16]> =
    TableDefinition::new("__memory_succession");

/// The temporal policy the space's succession links were last placed under;
/// a FORGET re-links its neighbours under it.
const SUCCESSION_POLICY: TableDefinition<'static, (), [u8; 13]> =
    TableDefinition::new("__memory_succession_policy");

const SCOPE_LEN: usize = 4 + 16;
const LANE_LEN: usize = SCOPE_LEN + 16 + 1 + 8;
const KEY_LEN: usize = LANE_LEN + 8 + 8 + 16;

/// A subject with no contributing end user files under the all-zero subject,
/// which no real subject can be.
const NO_SUBJECT: [u8; 16] = [0; 16];

/// Which of a subject's two timelines a row sits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// Every session of the space.
    Space,
    /// One session.
    Session,
}

impl Lane {
    const BOTH: [Self; 2] = [Self::Space, Self::Session];

    fn tag(self) -> u8 {
        match self {
            Self::Space => 0,
            Self::Session => 1,
        }
    }

    /// The lane `policy`'s links follow.
    fn linked(policy: &SuccessionPolicy) -> Self {
        if policy.cross_session() {
            Self::Space
        } else {
            Self::Session
        }
    }
}

/// Whether a `FollowedBy` succession link orders its endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowedOrdering {
    /// The predecessor's event happened before the successor's.
    Known,
    /// The two events are equal at the coarser of their precisions: the link
    /// records that they are neighbours on the timeline, ordered by write
    /// position only, never that one happened before the other.
    WithinPrecision,
}

impl FollowedOrdering {
    fn between(earlier: &MemoryEventTime, later: &MemoryEventTime) -> Self {
        if earlier.overlaps(later) {
            Self::WithinPrecision
        } else {
            Self::Known
        }
    }

    fn derived_by(self) -> u8 {
        match self {
            Self::Known => derived_by::TEMPORAL_LINKS,
            Self::WithinPrecision => derived_by::TEMPORAL_LINKS_WITHIN_PRECISION,
        }
    }

    fn of_edge(data: &EdgeData) -> Option<Self> {
        if data.origin != edge_origin::AUTO_DERIVED {
            return None;
        }
        match data.derived_by {
            derived_by::TEMPORAL_LINKS => Some(Self::Known),
            derived_by::TEMPORAL_LINKS_WITHIN_PRECISION => Some(Self::WithinPrecision),
            _ => None,
        }
    }
}

/// A succession link the link pipeline holds between two neighbours of one
/// subject's event-time timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowedLink {
    predecessor: MemoryId,
    successor: MemoryId,
    weight: f32,
    ordering: FollowedOrdering,
}

impl FollowedLink {
    /// The succession link the stored `FollowedBy` edge `data` from
    /// `predecessor` to `successor` is; `None` for an edge the succession
    /// stage did not write (a client's).
    #[must_use]
    pub fn from_edge(predecessor: MemoryId, successor: MemoryId, data: &EdgeData) -> Option<Self> {
        Some(Self {
            predecessor,
            successor,
            weight: data.weight,
            ordering: FollowedOrdering::of_edge(data)?,
        })
    }

    #[must_use]
    pub fn predecessor(&self) -> MemoryId {
        self.predecessor
    }

    #[must_use]
    pub fn successor(&self) -> MemoryId {
        self.successor
    }

    /// In `[weight_min, 1]`, decaying with the gap between the two instants.
    #[must_use]
    pub fn weight(&self) -> f32 {
        self.weight
    }

    #[must_use]
    pub fn ordering(&self) -> FollowedOrdering {
        self.ordering
    }
}

/// One memory's place on its subject's timelines, read from its row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuccessionMember {
    namespace_id: u32,
    space: [u8; 16],
    subject: [u8; 16],
    session: u64,
    time: MemoryEventTime,
    lsn: u64,
    memory: MemoryId,
}

impl SuccessionMember {
    /// The place `row` occupies. Read it before a FORGET changes the row: a
    /// hard FORGET clears the stated time the place is keyed by.
    #[must_use]
    pub fn of(row: &MemoryMetadata) -> Self {
        Self {
            namespace_id: row.namespace_id,
            space: row.space_id_bytes,
            subject: row.subject_bytes.unwrap_or(NO_SUBJECT),
            session: row.session_id,
            time: row.event_time(),
            lsn: row.encoded_at_lsn,
            memory: MemoryId::from_be_bytes(row.memory_id_bytes),
        }
    }

    #[must_use]
    pub fn memory(&self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub fn time(&self) -> MemoryEventTime {
        self.time
    }

    fn lane_prefix(&self, lane: Lane) -> [u8; LANE_LEN] {
        let mut prefix = [0u8; LANE_LEN];
        prefix[..4].copy_from_slice(&self.namespace_id.to_be_bytes());
        prefix[4..SCOPE_LEN].copy_from_slice(&self.space);
        prefix[SCOPE_LEN..SCOPE_LEN + 16].copy_from_slice(&self.subject);
        prefix[SCOPE_LEN + 16] = lane.tag();
        if lane == Lane::Session {
            prefix[SCOPE_LEN + 17..].copy_from_slice(&self.session.to_be_bytes());
        }
        prefix
    }

    fn key(&self, lane: Lane) -> [u8; KEY_LEN] {
        let mut key = [0u8; KEY_LEN];
        key[..LANE_LEN].copy_from_slice(&self.lane_prefix(lane));
        key[LANE_LEN..LANE_LEN + 8].copy_from_slice(&ordered_instant(self.time.at()));
        key[LANE_LEN + 8..LANE_LEN + 16].copy_from_slice(&self.lsn.to_be_bytes());
        key[LANE_LEN + 16..].copy_from_slice(&self.memory.to_be_bytes());
        key
    }

    fn span(&self) -> [u8; 16] {
        let mut span = [0u8; 16];
        span[..8].copy_from_slice(&self.time.from().to_be_bytes());
        span[8..].copy_from_slice(&self.time.until().to_be_bytes());
        span
    }
}

/// A neighbour read from the index.
#[derive(Clone, Copy, Debug)]
struct Neighbour {
    memory: MemoryId,
    time: MemoryEventTime,
}

impl Neighbour {
    fn of_member(member: &SuccessionMember) -> Self {
        Self {
            memory: member.memory,
            time: member.time,
        }
    }

    fn decode(key: &[u8], span: [u8; 16]) -> Result<Self, SpaceLinkError> {
        let corrupt =
            || redb::StorageError::Corrupted("succession index row is malformed".to_owned());
        let key = <&[u8; KEY_LEN]>::try_from(key).map_err(|_| corrupt())?;
        let at = instant_of_ordered(key[LANE_LEN..LANE_LEN + 8].try_into().expect("8 bytes"));
        let from = i64::from_be_bytes(span[..8].try_into().expect("8 bytes"));
        let until = i64::from_be_bytes(span[8..].try_into().expect("8 bytes"));
        Ok(Self {
            memory: MemoryId::from_be_bytes(key[LANE_LEN + 16..].try_into().expect("16 bytes")),
            time: MemoryEventTime::new(at, from, until).ok_or_else(corrupt)?,
        })
    }
}

fn ordered_instant(instant: i64) -> [u8; 8] {
    ((instant as u64) ^ (1 << 63)).to_be_bytes()
}

fn instant_of_ordered(bytes: [u8; 8]) -> i64 {
    (u64::from_be_bytes(bytes) ^ (1 << 63)) as i64
}

#[cfg(test)]
thread_local! {
    /// Index rows the neighbour lookups on this thread have read.
    pub static INDEX_ROWS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn count_row_read() {
    #[cfg(test)]
    INDEX_ROWS_READ.with(|rows| rows.set(rows.get() + 1));
}

/// The nearest earlier and nearest later rows of `key`'s lane, `key` itself
/// excluded. Two ordered lookups, whatever the lane holds.
fn neighbours(
    index: &Table<'_, &'static [u8], [u8; 16]>,
    member: &SuccessionMember,
    lane: Lane,
) -> Result<(Option<Neighbour>, Option<Neighbour>), SpaceLinkError> {
    let prefix = member.lane_prefix(lane);
    let key = member.key(lane);
    let mut upper = [0xff; KEY_LEN];
    upper[..LANE_LEN].copy_from_slice(&prefix);
    let earlier = match index.range(prefix.as_slice()..key.as_slice())?.next_back() {
        Some(entry) => {
            count_row_read();
            let (key, span) = entry?;
            Some(Neighbour::decode(key.value(), span.value())?)
        }
        None => None,
    };
    let later = match index
        .range((
            Bound::Excluded(key.as_slice()),
            Bound::Included(upper.as_slice()),
        ))?
        .next()
    {
        Some(entry) => {
            count_row_read();
            let (key, span) = entry?;
            Some(Neighbour::decode(key.value(), span.value())?)
        }
        None => None,
    };
    Ok((earlier, later))
}

/// Creates the succession tables for a fresh generation.
pub fn materialize_succession_tables(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(MEMORY_SUCCESSION_TABLE)?;
    txn.open_table(SUCCESSION_POLICY)?;
    Ok(())
}

/// Records `policy` as the one the space's succession links follow.
pub fn record_succession_policy(
    txn: &WriteTransaction,
    policy: &SuccessionPolicy,
) -> Result<(), SpaceLinkError> {
    txn.open_table(SUCCESSION_POLICY)?
        .insert((), policy.encode())?;
    Ok(())
}

fn succession_policy(txn: &WriteTransaction) -> Result<Option<SuccessionPolicy>, SpaceLinkError> {
    let table = txn.open_table(SUCCESSION_POLICY)?;
    let stored = table.get(())?.map(|value| value.value());
    stored
        .map(|bytes| {
            SuccessionPolicy::decode(&bytes).ok_or_else(|| {
                redb::StorageError::Corrupted("stored succession policy is invalid".to_owned())
                    .into()
            })
        })
        .transpose()
}

/// The edge writes one succession step makes, with the history they leave.
struct Links<'a> {
    txn: &'a WriteTransaction,
    writer: &'a ScopedEdgeWriter<'a>,
    policy: &'a SuccessionPolicy,
    at_unix_nanos: u64,
    history: Option<&'a mut LinkHistory>,
}

impl Links<'_> {
    /// Links `earlier` to `later` when both are active memories of `scope`
    /// and their instants lie within the window. An existing edge between
    /// them that the succession stage wrote becomes this link; a client's is
    /// left as it is. Edges of other writers never block the link. Returns
    /// whether it linked.
    fn link(
        &mut self,
        memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
        scope: RowScope,
        earlier: Neighbour,
        later: Neighbour,
    ) -> Result<bool, SpaceLinkError> {
        if active_memory(memories, scope, earlier.memory)?.is_none()
            || active_memory(memories, scope, later.memory)?.is_none()
        {
            return Ok(false);
        }
        let Some(weight) = self.policy.weight_at(later.time.gap_since(&earlier.time)) else {
            return Ok(false);
        };
        let eligible = {
            let edges = self.txn.open_table(EDGES_TABLE)?;
            memory_edge(&edges, earlier.memory, EdgeKind::FollowedBy, later.memory)?
                .is_none_or(|existing| FollowedOrdering::of_edge(&existing).is_some())
        };
        if !eligible {
            return Ok(false);
        }
        let ordering = FollowedOrdering::between(&earlier.time, &later.time);
        let data = EdgeData::new(
            weight,
            edge_origin::AUTO_DERIVED,
            ordering.derived_by(),
            self.at_unix_nanos,
        );
        let kind = EdgeKindRef::Builtin(EdgeKind::FollowedBy);
        let (from, to) = (
            NodeRef::Memory(earlier.memory),
            NodeRef::Memory(later.memory),
        );
        let before = self
            .writer
            .link_with_before(from, kind, to, zero_disambiguator(), &data)?;
        if let Some(history) = self.history.as_deref_mut() {
            history.record(from, kind, to, |link| HistoryChange::Linked {
                link,
                before,
            });
        }
        Ok(true)
    }

    /// Removes the succession link from `from` to `to`, if the succession
    /// stage wrote one. Returns whether it removed one.
    fn retire(&mut self, from: MemoryId, to: MemoryId) -> Result<bool, SpaceLinkError> {
        let existing = {
            let edges = self.txn.open_table(EDGES_TABLE)?;
            memory_edge(&edges, from, EdgeKind::FollowedBy, to)?
        };
        if !existing.is_some_and(|data| FollowedOrdering::of_edge(&data).is_some()) {
            return Ok(false);
        }
        let kind = EdgeKindRef::Builtin(EdgeKind::FollowedBy);
        let (from, to) = (NodeRef::Memory(from), NodeRef::Memory(to));
        let before = self
            .writer
            .unlink_with_before(from, kind, to, zero_disambiguator())?;
        if let (Some(history), Some(before)) = (self.history.as_deref_mut(), before) {
            history.record(from, kind, to, |link| HistoryChange::Unlinked {
                link,
                before,
            });
        }
        Ok(true)
    }
}

/// Places the active memory `row` on its subject's timelines under `policy`
/// in `txn`: files its succession rows, retires the link between its
/// predecessor and successor in the policy's lane, and links the predecessor
/// to it and it to the successor. Returns how many links it wrote (0..=2).
/// Placing a memory already placed rewrites the same links. The caller must
/// abandon the transaction if this returns an error.
#[allow(clippy::too_many_arguments)]
pub fn splice(
    txn: &WriteTransaction,
    writer: &ScopedEdgeWriter<'_>,
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    scope: RowScope,
    policy: &SuccessionPolicy,
    row: &MemoryMetadata,
    at_unix_nanos: u64,
    history: Option<&mut LinkHistory>,
) -> Result<u32, SpaceLinkError> {
    let member = SuccessionMember::of(row);
    let (earlier, later) = {
        let mut index = txn.open_table(MEMORY_SUCCESSION_TABLE)?;
        for lane in Lane::BOTH {
            index.insert(member.key(lane).as_slice(), member.span())?;
        }
        neighbours(&index, &member, Lane::linked(policy))?
    };
    let mut links = Links {
        txn,
        writer,
        policy,
        at_unix_nanos,
        history,
    };
    if let (Some(earlier), Some(later)) = (earlier, later) {
        links.retire(earlier.memory, later.memory)?;
    }
    let placed = Neighbour::of_member(&member);
    let mut written = 0u32;
    if let Some(earlier) = earlier {
        written += u32::from(links.link(memories, scope, earlier, placed)?);
    }
    if let Some(later) = later {
        written += u32::from(links.link(memories, scope, placed, later)?);
    }
    Ok(written)
}

/// What taking a memory off its timelines changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SuccessionWithdrawal {
    rows: u32,
    unlinked: u32,
    relinked: bool,
}

impl SuccessionWithdrawal {
    /// Succession rows removed: two for a placed memory, none otherwise.
    #[must_use]
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// The memory's own succession links removed.
    #[must_use]
    pub fn unlinked(&self) -> u32 {
        self.unlinked
    }

    /// Whether its predecessor was linked to its successor.
    #[must_use]
    pub fn relinked(&self) -> bool {
        self.relinked
    }
}

/// Takes `member` off its subject's timelines in `txn`, the transaction that
/// tombstones it: removes its succession rows and, with `writer`, every
/// succession link into or out of it, then links its predecessor to its
/// successor in the lane of the policy the space's links follow. Without a
/// writer (a store no link pipeline serves) only the rows go. A memory never
/// placed changes nothing. `at_unix_nanos` is the FORGET's record time. The
/// caller must abandon the transaction if this returns an error.
pub fn withdraw_from_succession(
    txn: &WriteTransaction,
    writer: Option<&ScopedEdgeWriter<'_>>,
    member: &SuccessionMember,
    at_unix_nanos: u64,
) -> Result<SuccessionWithdrawal, SpaceLinkError> {
    let mut withdrawal = SuccessionWithdrawal::default();
    let mut placed = [false; 2];
    {
        let mut index = txn.open_table(MEMORY_SUCCESSION_TABLE)?;
        for (lane, placed) in Lane::BOTH.into_iter().zip(&mut placed) {
            *placed = index.remove(member.key(lane).as_slice())?.is_some();
            withdrawal.rows += u32::from(*placed);
        }
    }
    let Some(writer) = writer.filter(|_| withdrawal.rows > 0) else {
        return Ok(withdrawal);
    };
    withdrawal.unlinked = unlink_succession_edges(txn, writer, member.memory)?;
    let Some(policy) = succession_policy(txn)? else {
        return Ok(withdrawal);
    };
    let lane = Lane::linked(&policy);
    if !placed[usize::from(lane.tag())] {
        return Ok(withdrawal);
    }
    let (earlier, later) = {
        let index = txn.open_table(MEMORY_SUCCESSION_TABLE)?;
        neighbours(&index, member, lane)?
    };
    if let (Some(earlier), Some(later)) = (earlier, later) {
        let memories = txn.open_table(MEMORIES_TABLE)?;
        let scope = RowScope::from_bytes(member.namespace_id, member.space);
        let mut links = Links {
            txn,
            writer,
            policy: &policy,
            at_unix_nanos,
            history: None,
        };
        withdrawal.relinked = links.link(&memories, scope, earlier, later)?;
    }
    Ok(withdrawal)
}

/// Removes every succession link into or out of `memory`. Reads only the
/// memory's own `FollowedBy` edges.
fn unlink_succession_edges(
    txn: &WriteTransaction,
    writer: &ScopedEdgeWriter<'_>,
    memory: MemoryId,
) -> Result<u32, SpaceLinkError> {
    let anchor = NodeRef::Memory(memory);
    let kind = EdgeKindRef::Builtin(EdgeKind::FollowedBy);
    let (low, high) = range_bounds(anchor, Some(kind));
    let mut doomed: Vec<EdgeKey> = Vec::new();
    for (incoming, definition) in [(false, EDGES_TABLE), (true, EDGES_REVERSE_TABLE)] {
        let edges = txn.open_table(definition)?;
        for entry in edges.range(low.as_slice()..=high.as_slice())? {
            let (key, data) = entry?;
            let key = EdgeKey::decode(key.value()).map_err(EdgeOpError::from)?;
            if FollowedOrdering::of_edge(&data.value()).is_none() {
                continue;
            }
            let forward = if incoming {
                reverse_index_key(key)
            } else {
                key
            };
            if !doomed.contains(&forward) {
                doomed.push(forward);
            }
        }
    }
    let mut removed = 0u32;
    for edge in doomed {
        if writer.unlink(edge.from, edge.kind, edge.to, edge.disambiguator)? {
            removed += 1;
        }
    }
    Ok(removed)
}

/// Removes every succession row of `scope`: the space is being purged.
pub fn purge_succession(txn: &WriteTransaction, scope: RowScope) -> Result<u64, SpaceLinkError> {
    let mut prefix = [0u8; SCOPE_LEN];
    prefix[..4].copy_from_slice(&scope.namespace_id.to_be_bytes());
    prefix[4..].copy_from_slice(&scope.space_id_bytes);
    let mut upper = [0xff; KEY_LEN];
    upper[..SCOPE_LEN].copy_from_slice(&prefix);
    let mut index = txn.open_table(MEMORY_SUCCESSION_TABLE)?;
    let mut removed = 0u64;
    for entry in index.extract_if(prefix.as_slice()..=upper.as_slice(), |_, _| true)? {
        entry?;
        removed += 1;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests;
