//! Transactional reverse postings and snapshot paging for related memories.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Bound::{Excluded, Included};

use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::tables::edge::{origin, EdgeData, EdgeOpError};
use crate::tables::scope::RowScope;

type Prefix = (u32, [u8; 16], u8, u128);
type Rank = (u32, u128);
type Contribution = (u32, u128);
type MembershipKey = (Prefix, u128);
type ContributionKey = (MembershipKey, Contribution);
type LinkKey = (MembershipKey, u128);

const MEMBERSHIPS: TableDefinition<MembershipKey, u32> =
    TableDefinition::new("__related_memberships");
const POSTINGS: TableDefinition<(Prefix, Rank), ()> = TableDefinition::new("__related_postings");
const POSTING_COUNTS: TableDefinition<Prefix, u64> =
    TableDefinition::new("__related_posting_counts");
const CONTRIBUTIONS: TableDefinition<ContributionKey, ()> =
    TableDefinition::new("__related_contributions");
const PEERS: TableDefinition<(Prefix, Rank), u128> = TableDefinition::new("__related_peers");
const PEER_COUNTS: TableDefinition<Prefix, u64> = TableDefinition::new("__related_peer_counts");

pub fn initialize_related(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(MEMBERSHIPS)?;
    txn.open_table(POSTINGS)?;
    txn.open_table(POSTING_COUNTS)?;
    txn.open_table(CONTRIBUTIONS)?;
    txn.open_table(PEERS)?;
    txn.open_table(PEER_COUNTS)?;
    txn.open_table(LINKS)?;
    Ok(())
}

macro_rules! related_tables {
    ($visit:ident) => {
        $visit!(MEMBERSHIPS, |prefix, id, _rank| (prefix, id));
        $visit!(POSTINGS, |prefix, _id, rank| (prefix, rank));
        $visit!(POSTING_COUNTS, |prefix, _id, _rank| prefix);
        $visit!(CONTRIBUTIONS, |prefix, id, rank| ((prefix, id), rank));
        $visit!(PEERS, |prefix, _id, rank| (prefix, rank));
        $visit!(PEER_COUNTS, |prefix, _id, _rank| prefix);
        $visit!(LINKS, |prefix, id, _rank| ((prefix, id), id));
    };
}

fn related_scope_range<K>(
    scope: RowScope,
    key: impl Fn(Prefix, u128, Rank) -> K,
) -> std::ops::RangeInclusive<K> {
    key((scope.namespace_id, scope.space_id_bytes, 0, 0), 0, (0, 0))
        ..=key(
            (scope.namespace_id, scope.space_id_bytes, u8::MAX, u128::MAX),
            u128::MAX,
            (u32::MAX, u128::MAX),
        )
}

pub fn purge_related(txn: &WriteTransaction, scope: RowScope) -> Result<(), redb::TableError> {
    macro_rules! purge {
        ($table:expr, $key:expr) => {
            let mut table = txn.open_table($table)?;
            for entry in table.extract_if(related_scope_range(scope, $key), |_, _| true)? {
                entry?;
            }
        };
    }
    related_tables!(purge);
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum RelatedGroup {
    SharedEntity,
    SharedRelation,
    Contradicts,
    Supersedes,
    SupersededBy,
    SameExchange,
}

impl RelatedGroup {
    pub const ALL: [Self; 6] = [
        Self::SharedEntity,
        Self::SharedRelation,
        Self::Contradicts,
        Self::Supersedes,
        Self::SupersededBy,
        Self::SameExchange,
    ];

    fn shared(self) -> bool {
        matches!(
            self,
            Self::SharedEntity | Self::SharedRelation | Self::SameExchange
        )
    }

    fn via(self, value: u128) -> Option<u128> {
        matches!(self, Self::SharedEntity | Self::SharedRelation).then_some(value)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RelatedAnchor {
    Entity(u128),
    Relation(u128),
    Exchange(u128),
}

impl RelatedAnchor {
    fn parts(self) -> (RelatedGroup, u128) {
        match self {
            Self::Entity(id) => (RelatedGroup::SharedEntity, id),
            Self::Relation(id) => (RelatedGroup::SharedRelation, id),
            Self::Exchange(id) => (RelatedGroup::SameExchange, id),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RelatedLink {
    Contradicts,
    Supersedes,
}

#[derive(Debug, thiserror::Error)]
pub enum RelatedIndexError {
    #[error("redb related table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb related storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("invalid related index count")]
    Count,
    #[error("related page limit must be between 1 and 100")]
    Limit,
}

fn prefix(scope: RowScope, group: RelatedGroup, id: u128) -> Prefix {
    (scope.namespace_id, scope.space_id_bytes, group as u8, id)
}

fn at(prefix: Prefix, id: u128) -> Prefix {
    (prefix.0, prefix.1, prefix.2, id)
}

fn rank(strength: u32, memory: u128) -> Rank {
    (u32::MAX - strength, memory)
}

fn adjust_count(
    txn: &WriteTransaction,
    table: TableDefinition<Prefix, u64>,
    key: Prefix,
    added: bool,
) -> Result<(), RelatedIndexError> {
    let mut counts = txn.open_table(table)?;
    // A missing count row means an empty group.
    let current = counts.get(key)?.map_or(0, |row| row.value());
    let next = if added {
        current.checked_add(1)
    } else {
        current.checked_sub(1)
    }
    .ok_or(RelatedIndexError::Count)?;
    if next == 0 {
        counts.remove(key)?;
    } else {
        counts.insert(key, next)?;
    }
    Ok(())
}

/// Sets one source's contribution and keeps one ranked entry per owner and
/// peer at the strongest link's strength.
fn set_contribution(
    txn: &WriteTransaction,
    owner: Prefix,
    peer: u128,
    via: u128,
    before: Option<u32>,
    after: Option<u32>,
) -> Result<(), RelatedIndexError> {
    let mut contributions = txn.open_table(CONTRIBUTIONS)?;
    let pair = (owner, peer);
    let first = |table: &redb::Table<'_, ContributionKey, ()>|
     -> Result<Option<Contribution>, RelatedIndexError> {
        let bounds = (pair, (0, 0))..=(pair, (u32::MAX, u128::MAX));
        let mut rows = table.range(bounds)?;
        Ok(rows.next().transpose()?.map(|(key, _)| key.value().1))
    };
    let previous = first(&contributions)?;
    if let Some(strength) = before {
        contributions.remove((pair, rank(strength, via)))?;
    }
    if let Some(strength) = after {
        contributions.insert((pair, rank(strength, via)), ())?;
    }
    let current = first(&contributions)?;
    if previous != current {
        let mut peers = txn.open_table(PEERS)?;
        if let Some((score, _)) = previous {
            peers.remove((owner, (score, peer)))?;
        }
        if let Some((score, via)) = current {
            peers.insert((owner, (score, peer)), via)?;
        }
        if previous.is_some() != current.is_some() {
            adjust_count(txn, PEER_COUNTS, owner, current.is_some())?;
        }
    }
    Ok(())
}

/// Sets a distinct membership to its effective strength, or removes it.
/// Shared groups rank each (memory, via) pair by its membership strength.
/// The caller supplies the maximum strength across the surviving evidence for
/// this memory and anchor, and abandons the enclosing edit on error.
pub fn set_related_membership(
    txn: &WriteTransaction,
    scope: RowScope,
    anchor: RelatedAnchor,
    memory: MemoryId,
    strength: Option<u32>,
) -> Result<(), RelatedIndexError> {
    let (group, via) = anchor.parts();
    let id = memory.raw();
    let owner = prefix(scope, group, id);
    let posting = at(owner, via);
    let mut memberships = txn.open_table(MEMBERSHIPS)?;
    let previous = memberships.get((owner, via))?.map(|row| row.value());
    if previous == strength {
        return Ok(());
    }
    if let Some(score) = strength {
        memberships.insert((owner, via), score)?;
    } else {
        memberships.remove((owner, via))?;
    }

    let mut postings = txn.open_table(POSTINGS)?;
    if let Some(score) = previous {
        postings.remove((posting, rank(score, id)))?;
    }
    if let Some(score) = strength {
        postings.insert((posting, rank(score, id)), ())?;
    }
    if previous.is_some() != strength.is_some() {
        adjust_count(txn, POSTING_COUNTS, posting, strength.is_some())?;
    }

    Ok(())
}

/// Sets or removes one link witness. A replay with the same final value is
/// idempotent. Contradiction has two symmetric views; supersession has two
/// directional views.
pub fn set_related_link(
    txn: &WriteTransaction,
    scope: RowScope,
    link: RelatedLink,
    source: MemoryId,
    target: MemoryId,
    witness: u128,
    strength: Option<u32>,
) -> Result<(), RelatedIndexError> {
    // A memory is never related to itself.
    if source == target {
        return Ok(());
    }
    let (forward, reverse) = match link {
        RelatedLink::Contradicts => (RelatedGroup::Contradicts, RelatedGroup::Contradicts),
        RelatedLink::Supersedes => (RelatedGroup::Supersedes, RelatedGroup::SupersededBy),
    };
    for (group, from, to) in [(forward, source, target), (reverse, target, source)] {
        let owner = prefix(scope, group, from.raw());
        // An explicit witness is scoped to the pair as well as its group.
        let mut links = txn.open_table(LINKS)?;
        let key = ((owner, to.raw()), witness);
        let before = links.get(key)?.map(|row| row.value());
        if before != strength {
            set_contribution(txn, owner, to.raw(), witness, before, strength)?;
            if let Some(score) = strength {
                links.insert(key, score)?;
            } else {
                links.remove(key)?;
            }
        }
    }
    Ok(())
}

const LINKS: TableDefinition<LinkKey, u32> = TableDefinition::new("__related_links");

/// Projects an explicit contradiction edge into the two related views.
pub fn set_edge_contradiction(
    txn: &WriteTransaction,
    scope: RowScope,
    from: NodeRef,
    kind: EdgeKindRef,
    to: NodeRef,
    disambiguator: [u8; 16],
    data: Option<&EdgeData>,
) -> Result<(), EdgeOpError> {
    let (
        NodeRef::Memory(source),
        EdgeKindRef::Builtin(EdgeKind::Contradicts),
        NodeRef::Memory(target),
    ) = (from, kind, to)
    else {
        return Ok(());
    };
    let strength = data
        .filter(|edge| edge.origin == origin::EXPLICIT)
        .map(|edge| edge.weight.abs().to_bits());
    set_related_link(
        txn,
        scope,
        RelatedLink::Contradicts,
        source,
        target,
        u128::from_be_bytes(disambiguator),
        strength,
    )
    .map_err(|error| match error {
        RelatedIndexError::Table(cause) => cause.into(),
        RelatedIndexError::Storage(cause) => cause.into(),
        other => redb::StorageError::Corrupted(other.to_string()).into(),
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RelatedCursor {
    rank: Rank,
    via: u128,
}

impl RelatedCursor {
    pub const fn new(strength: u32, memory: MemoryId, via: u128) -> Self {
        Self {
            rank: (u32::MAX - strength, memory.raw()),
            via,
        }
    }

    pub const fn parts(self) -> (u32, MemoryId, u128) {
        let (score, memory) = self.rank;
        (u32::MAX - score, MemoryId::from_raw(memory), self.via)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RelatedCandidate {
    pub memory: MemoryId,
    pub via: Option<u128>,
}

#[derive(Debug, Eq, PartialEq)]
pub struct RelatedPage {
    pub count: u64,
    pub items: Vec<RelatedCandidate>,
    pub next: Option<RelatedCursor>,
    positions: Vec<RelatedCursor>,
}

impl RelatedPage {
    /// Resume after the item at this zero-based index.
    pub fn position(&self, index: usize) -> Option<RelatedCursor> {
        self.positions.get(index).copied()
    }
}

/// Reads one group from the caller-held space snapshot. Cursor scope and
/// visibility are checked by the caller. Counts and pages share that snapshot.
/// Shared groups count (memory, via) pairs and order them by descending
/// strength, ascending memory id, then ascending anchor id. The cursor retains
/// the anchor id even when the group does not display it.
pub fn related_page(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    group: RelatedGroup,
    limit: usize,
    after: Option<RelatedCursor>,
) -> Result<RelatedPage, RelatedIndexError> {
    query_page(txn, scope, memory, group, limit, after, || {})
}

fn query_page(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    group: RelatedGroup,
    limit: usize,
    after: Option<RelatedCursor>,
    mut visit: impl FnMut(),
) -> Result<RelatedPage, RelatedIndexError> {
    if !(1..=100).contains(&limit) {
        return Err(RelatedIndexError::Limit);
    }
    let owner = prefix(scope, group, memory.raw());
    let end = (u32::MAX, u128::MAX);
    let mut page = RelatedPage {
        count: 0,
        items: Vec::new(),
        next: None,
        positions: Vec::new(),
    };
    let mut last = None;
    let mut push = |rank: Rank, anchor, witness| {
        if page.items.len() == limit {
            page.next = last;
            return false;
        }
        let position = RelatedCursor { rank, via: anchor };
        last = Some(position);
        page.positions.push(position);
        page.items.push(RelatedCandidate {
            memory: MemoryId::from_raw(rank.1),
            via: group.via(witness),
        });
        true
    };
    if group.shared() {
        let memberships = txn.open_table(MEMBERSHIPS)?;
        let counts = txn.open_table(POSTING_COUNTS)?;
        let postings = txn.open_table(POSTINGS)?;
        let mut streams = Vec::new();
        let mut heads = BinaryHeap::new();
        for entry in memberships.range((owner, 0)..=(owner, u128::MAX))? {
            let (key, score) = entry?;
            let via = key.value().1;
            let posting = at(owner, via);
            let own_key = (posting, rank(score.value(), memory.raw()));
            let peers = counts
                .get(posting)?
                .ok_or(RelatedIndexError::Count)?
                .value()
                .checked_sub(1)
                .ok_or(RelatedIndexError::Count)?;
            page.count = page
                .count
                .checked_add(peers)
                .ok_or(RelatedIndexError::Count)?;

            let lower = match after {
                Some(cursor) if via <= cursor.via => Excluded((posting, cursor.rank)),
                Some(cursor) => Included((posting, cursor.rank)),
                None => Included((posting, (0, 0))),
            };
            // The anchor memory's own posting is outside both ranges.
            let before_self = if after.is_none_or(|cursor| cursor.rank < own_key.1) {
                Some(postings.range((lower, Excluded(own_key)))?)
            } else {
                None
            };
            let after_self = match after {
                Some(cursor) if cursor.rank > own_key.1 => lower,
                _ => Excluded(own_key),
            };
            let mut rows = before_self
                .into_iter()
                .flatten()
                .chain(postings.range((after_self, Included((posting, end))))?);
            if let Some((key, _)) = rows.next().transpose()? {
                visit();
                heads.push(Reverse((key.value().1, via, streams.len())));
                streams.push(rows);
            }
        }

        while let Some(Reverse((rank, via, stream))) = heads.pop() {
            if !push(rank, via, via) {
                break;
            }
            if let Some((key, _)) = streams[stream].next().transpose()? {
                visit();
                heads.push(Reverse((key.value().1, via, stream)));
            }
        }
        return Ok(page);
    }

    // A missing count row means an empty group.
    page.count = txn
        .open_table(PEER_COUNTS)?
        .get(owner)?
        .map_or(0, |row| row.value());
    let peers = txn.open_table(PEERS)?;
    let lower = match after {
        Some(cursor) => Excluded((owner, cursor.rank)),
        None => Included((owner, (0, 0))),
    };
    for entry in peers.range((lower, Included((owner, end))))? {
        let (key, via) = entry?;
        visit();
        if !push(key.value().1, 0, via.value()) {
            break;
        }
    }
    Ok(page)
}

#[cfg(all(test, not(miri)))]
pub mod purge_fixture {
    use super::*;
    use redb::{ReadableTableMetadata, TableHandle};

    pub fn row_counts(txn: &ReadTransaction) -> Vec<(&'static str, u64)> {
        let mut counts = Vec::new();
        macro_rules! count {
            ($table:expr, $key:expr) => {
                counts.push((
                    $table.name(),
                    txn.open_table($table).unwrap().len().unwrap(),
                ));
            };
        }
        related_tables!(count);
        counts
    }

    pub fn assert_purged(
        before: &ReadTransaction,
        after: &ReadTransaction,
        doomed: RowScope,
        sibling: RowScope,
    ) {
        macro_rules! check {
            ($table:expr, $key:expr) => {{
                let rows = |txn: &ReadTransaction, scope| {
                    txn.open_table($table)
                        .unwrap()
                        .range(related_scope_range(scope, $key))
                        .unwrap()
                        .map(|row| {
                            let (key, value) = row.unwrap();
                            (key.value(), value.value())
                        })
                        .collect::<Vec<_>>()
                };
                assert!(
                    !rows(before, doomed).is_empty(),
                    "unseeded {}",
                    $table.name()
                );
                assert!(
                    rows(after, doomed).is_empty(),
                    "residue in {}",
                    $table.name()
                );
                let expected = rows(before, sibling);
                assert!(!expected.is_empty(), "unseeded sibling {}", $table.name());
                assert_eq!(rows(after, sibling), expected, "sibling {}", $table.name());
            }};
        }
        related_tables!(check);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{EvidenceEntry, ExtractorId, SourceGroup};
    use redb::{Database, ReadableDatabase, ReadableTableMetadata, TableHandle};

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_related_index_counts_contradiction_links() {
        use crate::db::{MetadataDb, SPACE_RECORDS_OWNER_TABLE};
        use crate::tables::edge::{derived_by, zero_disambiguator, ScopedEdgeWriter};
        use brain_core::edges::EdgeOrigin;
        use brain_storage::recovery::MetadataSink;
        use brain_storage::wal::payload::{LinkPayload, UnlinkPayload, WalPayload};
        use brain_storage::{NamespaceUuid, SpaceIdentity};

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let scope = RowScope::from_bytes(7, [2; 16]);
        let memory = |slot| MemoryId::pack(7, slot, 1);
        let owner = memory(1);
        let source = NodeRef::Memory(owner);
        let edge_kind = EdgeKindRef::Builtin(EdgeKind::Contradicts);
        let disambiguator = zero_disambiguator();
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let write = db.write_txn().unwrap();
        initialize_related(&write).unwrap();
        write
            .open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert(
                "generation",
                [[1; 16], [2; 16], [3; 16], [4; 16]].as_flattened(),
            )
            .unwrap();
        for slot in 1..=10 {
            crate::test_support::write_memory(&write, scope, memory(slot)).unwrap();
        }
        let writer = ScopedEdgeWriter::new(&write, scope, identity).unwrap();
        for (slot, weight) in [(2, 0.25), (3, -1.0), (4, 0.5), (5, 0.75)] {
            writer
                .link(
                    source,
                    edge_kind,
                    NodeRef::Memory(memory(slot)),
                    disambiguator,
                    &EdgeData::new(weight, origin::EXPLICIT, derived_by::CLIENT, 1),
                )
                .unwrap();
        }
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        let page = |scope, owner, after| {
            related_page(&read, scope, owner, RelatedGroup::Contradicts, 2, after).unwrap()
        };
        let first = page(scope, owner, None);
        assert_eq!(first.count, 4);
        let peers = |page: &RelatedPage| {
            page.items
                .iter()
                .map(|item| item.memory)
                .collect::<Vec<_>>()
        };
        assert_eq!(peers(&first), [memory(3), memory(5)]);
        let second = page(scope, owner, Some(first.next.unwrap()));
        assert_eq!(second.count, 4);
        assert_eq!(peers(&second), [memory(4), memory(2)]);
        assert_eq!(second.next, None);
        assert_eq!(peers(&page(scope, memory(3), None)), [owner]);
        assert_eq!(page(RowScope::from_bytes(7, [9; 16]), owner, None).count, 0);
        drop(read);

        let target = NodeRef::Memory(memory(3));
        let write = db.write_txn().unwrap();
        let writer = ScopedEdgeWriter::new(&write, scope, identity).unwrap();
        assert!(writer
            .unlink(target, edge_kind, source, disambiguator)
            .unwrap());
        write.commit().unwrap();

        let assert_counts = |forward, reverse| {
            let read = db.read_txn().unwrap();
            for (id, expected) in [(owner, forward), (memory(3), reverse)] {
                assert_eq!(
                    related_page(&read, scope, id, RelatedGroup::Contradicts, 2, None)
                        .unwrap()
                        .count,
                    expected,
                );
            }
        };
        assert_counts(3, 0);
        let link = WalPayload::Link(LinkPayload {
            source,
            target,
            edge_kind,
            weight: -1.0,
            origin: EdgeOrigin::Explicit,
            space_id: scope.space(),
            namespace_id: scope.namespace(),
        });
        for lsn in [2, 2, 3] {
            db.apply(lsn, lsn, &link).unwrap();
            assert_counts(4, 1);
        }
        let unlink = WalPayload::Unlink(UnlinkPayload {
            source,
            target,
            edge_kind,
            edge_seq: 0,
            space_id: scope.space(),
            namespace_id: scope.namespace(),
        });
        for lsn in [4, 4, 5] {
            db.apply(lsn, lsn, &unlink).unwrap();
            assert_counts(3, 0);
        }
    }

    #[test]
    fn memories_related_index() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(7, [8; 16]);
        let other_scope = RowScope::from_bytes(7, [9; 16]);
        let memory = |slot| MemoryId::pack(7, slot, 1);
        let owner = memory(1);
        let entity = RelatedAnchor::Entity(10);
        let second = RelatedAnchor::Entity(1001);
        let w = db.begin_write().unwrap();
        crate::space_link::materialize_space_link_tables(&w).unwrap();
        w.commit().unwrap();

        let row_count = |snapshot: &ReadTransaction| -> u64 {
            snapshot
                .list_tables()
                .unwrap()
                .filter(|table| table.name().starts_with("__related_"))
                .map(|table| snapshot.open_untyped_table(table).unwrap().len().unwrap())
                .sum()
        };
        let mut rows = row_count(&db.begin_read().unwrap());
        let mut second_encode = 0;
        let mut small = db.begin_read().unwrap();
        for slot in 1..=24 {
            let w = db.begin_write().unwrap();
            set_related_membership(&w, scope, entity, memory(slot), Some(600)).unwrap();
            set_related_membership(
                &w,
                scope,
                RelatedAnchor::Entity(1000 + u128::from(slot)),
                memory(slot),
                Some(600),
            )
            .unwrap();
            w.commit().unwrap();
            let snapshot = db.begin_read().unwrap();
            let current = row_count(&snapshot);
            if slot == 2 {
                second_encode = current - rows;
            }
            if slot == 24 {
                assert_eq!(
                    current - rows,
                    second_encode,
                    "rows added at 24 vs 2 members"
                );
                assert_eq!(second_encode, 5);
            }
            rows = current;
            if slot == 10 {
                small = snapshot;
            }
        }
        let w = db.begin_write().unwrap();
        set_related_membership(&w, other_scope, entity, memory(25), Some(900)).unwrap();
        w.commit().unwrap();

        let measure = |snapshot: &ReadTransaction| {
            let mut visited = 0;
            let page = query_page(
                snapshot,
                scope,
                owner,
                RelatedGroup::SharedEntity,
                2,
                None,
                || visited += 1,
            )
            .unwrap();
            assert!((3..=2 * (2 + 1)).contains(&visited));
            page
        };
        let first = measure(&small);
        assert_eq!(first.count, 9);
        let large = db.begin_read().unwrap();
        assert_eq!(measure(&large).count, 23);
        assert_eq!(measure(&small), first);

        let w = db.begin_write().unwrap();
        let group = SourceGroup::from_group_id(1);
        let entries = [0.7, 0.9, 0.8].map(|score| {
            EvidenceEntry::from_parts(memory(3), group, score, 1, ExtractorId::from(0))
        });
        let evidence =
            crate::statement::pack_evidence_entries(&w, scope, entries.into(), 1).unwrap();
        let strengths =
            crate::statement::evidence::related_evidence_strengths(&w, scope, &evidence).unwrap();
        assert_eq!(strengths.len(), 1);
        assert_eq!(strengths[&memory(3)], 900);
        for (slot, strength) in [(2, 600), (4, 600), (5, 950)] {
            set_related_membership(&w, scope, second, memory(slot), Some(strength)).unwrap();
        }
        for _ in 0..2 {
            set_related_membership(&w, scope, second, memory(3), Some(strengths[&memory(3)]))
                .unwrap();
            set_related_link(
                &w,
                scope,
                RelatedLink::Contradicts,
                owner,
                memory(3),
                1,
                Some(4),
            )
            .unwrap();
            set_related_link(
                &w,
                scope,
                RelatedLink::Supersedes,
                owner,
                memory(4),
                1,
                Some(5),
            )
            .unwrap();
        }
        for anchor in [RelatedAnchor::Relation(30), RelatedAnchor::Exchange(40)] {
            for id in [owner, memory(2)] {
                set_related_membership(&w, scope, anchor, id, Some(0)).unwrap();
            }
        }
        w.commit().unwrap();
        let pairs = db.begin_read().unwrap();
        let first = measure(&pairs);
        assert_eq!(first.count, 27);
        let shared = RelatedGroup::SharedEntity;
        let read = |snapshot: &ReadTransaction, id, group, after| {
            related_page(snapshot, scope, id, group, 2, after).unwrap()
        };
        let candidate = |slot, via| RelatedCandidate {
            memory: memory(slot),
            via: Some(via),
        };
        let expected: Vec<_> = [candidate(5, 1001), candidate(3, 1001)]
            .into_iter()
            .chain((2..=24).flat_map(|slot| {
                [
                    Some(candidate(slot, 10)),
                    matches!(slot, 2 | 4).then(|| candidate(slot, 1001)),
                ]
                .into_iter()
                .flatten()
            }))
            .collect();

        for limit in [0, 101] {
            assert!(matches!(
                related_page(&pairs, scope, owner, shared, limit, None),
                Err(RelatedIndexError::Limit)
            ));
        }
        for limit in [1, 100] {
            let page = related_page(&pairs, scope, owner, shared, limit, None).unwrap();
            assert_eq!(page.count, 27);
            assert_eq!(page.items, expected[..limit.min(expected.len())]);
        }

        assert_eq!(first.next.unwrap().parts(), (900, memory(3), 1001));
        let mut cursor = None;
        let mut paged = Vec::new();
        for chunk in expected.chunks(2) {
            let mut visits = 0;
            let page = query_page(&pairs, scope, owner, shared, 2, cursor, || visits += 1).unwrap();
            assert!(visits <= 2 * (2 + 1));
            assert_eq!(page.count, 27);
            assert_eq!(page.items, chunk);
            cursor = page.next.map(|cursor| {
                let (strength, memory, via) = cursor.parts();
                RelatedCursor::new(strength, memory, via)
            });
            paged.extend(page.items);
        }
        assert_eq!(paged, expected);
        assert_eq!(cursor, None);
        for (id, group, peer, via) in [
            (owner, RelatedGroup::SharedRelation, memory(2), Some(30)),
            (owner, RelatedGroup::SameExchange, memory(2), None),
            (owner, RelatedGroup::Contradicts, memory(3), None),
            (memory(3), RelatedGroup::Contradicts, owner, None),
            (owner, RelatedGroup::Supersedes, memory(4), None),
            (memory(4), RelatedGroup::SupersededBy, owner, None),
        ] {
            let page = read(&pairs, id, group, None);
            assert_eq!(page.count, 1);
            assert_eq!(page.items, [RelatedCandidate { memory: peer, via }]);
            assert_eq!(page.next, None);
        }

        let remove = |w: &WriteTransaction| {
            set_related_membership(w, scope, second, memory(3), None).unwrap();
            set_related_membership(w, scope, entity, memory(2), None).unwrap();
            set_related_link(
                w,
                scope,
                RelatedLink::Contradicts,
                owner,
                memory(3),
                1,
                None,
            )
            .unwrap();
            set_related_link(w, scope, RelatedLink::Supersedes, owner, memory(4), 1, None).unwrap();
        };
        let w = db.begin_write().unwrap();
        remove(&w);
        w.abort().unwrap();
        assert_eq!(measure(&db.begin_read().unwrap()), first);
        let w = db.begin_write().unwrap();
        remove(&w);
        remove(&w);
        w.commit().unwrap();
        let w = db.begin_write().unwrap();
        remove(&w);
        w.commit().unwrap();
        let removed = db.begin_read().unwrap();
        let page = measure(&removed);
        assert_eq!(page.count, 25);
        assert_eq!(page.items, [candidate(5, 1001), candidate(2, 1001)]);
        for (id, group) in [
            (owner, RelatedGroup::Contradicts),
            (memory(3), RelatedGroup::Contradicts),
            (owner, RelatedGroup::Supersedes),
            (memory(4), RelatedGroup::SupersededBy),
        ] {
            let empty = read(&removed, id, group, None);
            assert_eq!(empty.count, 0);
            assert!(empty.items.is_empty());
            assert_eq!(empty.next, None);
        }
        assert_eq!(measure(&pairs), first);

        let w = db.begin_write().unwrap();
        set_related_membership(&w, scope, second, owner, None).unwrap();
        w.commit().unwrap();
        let page = measure(&db.begin_read().unwrap());
        assert_eq!(page.count, 22);
        assert_eq!(page.items, [candidate(3, 10), candidate(4, 10)]);

        let w = db.begin_write().unwrap();
        set_related_membership(&w, scope, entity, memory(6), Some(990)).unwrap();
        set_related_membership(&w, scope, entity, memory(3), Some(300)).unwrap();
        w.commit().unwrap();
        let reranked = db.begin_read().unwrap();
        let expected: Vec<_> = [6, 4, 5]
            .into_iter()
            .chain(7..=24)
            .chain([3])
            .map(|slot| candidate(slot, 10))
            .collect();
        let full = related_page(&reranked, scope, owner, shared, 100, None).unwrap();
        assert_eq!(full.count, page.count);
        assert_eq!(
            full.items, expected,
            "strength changes must replace old postings"
        );
        assert_eq!(full.next, None);

        let mut cursor = None;
        for chunk in expected.chunks(2) {
            let ranked = read(&reranked, owner, shared, cursor);
            assert_eq!(ranked.count, full.count);
            assert_eq!(ranked.items, chunk);
            cursor = ranked.next;
        }
        assert_eq!(cursor, None);
    }
}
