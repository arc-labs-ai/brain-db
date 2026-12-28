//! Transactional reverse postings and snapshot paging for related memories.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Bound::{Excluded, Included};

use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::tables::edge::{origin, range_bounds, EdgeData, EdgeKey, EdgeOpError, EDGES_TABLE};
use crate::tables::relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE};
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

    /// Whether an item names the anchors it shares with the owner.
    fn shows_via(self) -> bool {
        matches!(self, Self::SharedEntity | Self::SharedRelation)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RelatedAnchor {
    Entity(u128),
    /// Two entities joined by one relation type, whatever wording each
    /// memory's relation carries; see [`RelatedAnchor::relation_pair`].
    RelationPair(u128),
    Exchange(u128),
}

impl RelatedAnchor {
    /// The anchor of every relation of `relation_type` from `from` to `to`:
    /// memories whose facts back a relation between the same two entities
    /// under the same type share it.
    #[must_use]
    pub fn relation_pair(from: [u8; 16], relation_type: u32, to: [u8; 16]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"brain:related-relation-pair");
        hasher.update(&from);
        hasher.update(&relation_type.to_be_bytes());
        hasher.update(&to);
        let digest = hasher.finalize();
        let mut id = [0; 16];
        id.copy_from_slice(&digest.as_bytes()[..16]);
        Self::RelationPair(u128::from_be_bytes(id))
    }

    /// The anchor of every relation an assertion projected from `from` to
    /// `to`: memories relating the same two entities share it, whatever
    /// sense each memory's relation carries.
    #[must_use]
    pub fn entity_pair(from: [u8; 16], to: [u8; 16]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"brain:related-entity-pair");
        hasher.update(&from);
        hasher.update(&to);
        let digest = hasher.finalize();
        let mut id = [0; 16];
        id.copy_from_slice(&digest.as_bytes()[..16]);
        Self::RelationPair(u128::from_be_bytes(id))
    }

    fn parts(self) -> (RelatedGroup, u128) {
        match self {
            Self::Entity(id) => (RelatedGroup::SharedEntity, id),
            Self::RelationPair(id) => (RelatedGroup::SharedRelation, id),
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

/// A related read fails on its index or on the caller's peer check, each
/// carrying its cause.
#[derive(Debug, thiserror::Error)]
pub enum RelatedReadError<E> {
    #[error(transparent)]
    Index(#[from] RelatedIndexError),
    #[error("related peer check: {0}")]
    Peer(E),
}

impl<E> From<redb::TableError> for RelatedReadError<E> {
    fn from(cause: redb::TableError) -> Self {
        Self::Index(cause.into())
    }
}

impl<E> From<redb::StorageError> for RelatedReadError<E> {
    fn from(cause: redb::StorageError) -> Self {
        Self::Index(cause.into())
    }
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

/// Removes every shared-group membership `memory` holds in `scope`: after it
/// no shared group lists the memory and the memory lists no peer. The work is
/// proportional to the memory's own memberships, and a memory holding none
/// changes nothing. Link groups follow their memory edges and are untouched.
/// The caller abandons the enclosing edit on error.
pub fn remove_related_memberships(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<(), RelatedIndexError> {
    const SHARED: [fn(u128) -> RelatedAnchor; 3] = [
        RelatedAnchor::Entity,
        RelatedAnchor::RelationPair,
        RelatedAnchor::Exchange,
    ];
    let mut held = Vec::new();
    {
        let memberships = txn.open_table(MEMBERSHIPS)?;
        for anchor in SHARED {
            let (group, _) = anchor(0).parts();
            let owner = prefix(scope, group, memory.raw());
            for entry in memberships.range((owner, 0)..=(owner, u128::MAX))? {
                held.push(anchor(entry?.0.value().1));
            }
        }
    }
    for anchor in held {
        set_related_membership(txn, scope, anchor, memory, None)?;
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

/// Sets `memory`'s membership in the relation-pair group that `relation`
/// belongs to: the strongest confidence, in thousandths, among the current
/// relations of that pair the memory evidences, or no membership when it
/// evidences none. A relation row that is gone, or joins a non-entity
/// endpoint, changes nothing.
pub fn refresh_relation_pair_membership(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    relation: [u8; 16],
) -> Result<(), RelatedPairError> {
    let sidecar = txn.open_table(RELATION_METADATA_TABLE)?;
    let Some(row) = sidecar.get(&relation)?.map(|row| row.value()) else {
        return Ok(());
    };
    let Some((from, to)) = row.entity_endpoints() else {
        return Ok(());
    };
    // A relation an assertion projected names its pair under the words of
    // its own sense: memories relating the same two entities in different
    // words share one group, whatever sense each relation carries.
    if row
        .open_label()
        .is_some_and(|label| label.source_role.is_some())
    {
        drop(sidecar);
        let strength = projected_pair_strength(txn, scope, memory, (from, to))?;
        set_related_membership(
            txn,
            scope,
            RelatedAnchor::entity_pair(from.to_bytes(), to.to_bytes()),
            memory,
            strength,
        )?;
        return Ok(());
    }
    let relation_type = brain_core::RelationTypeId::from(row.relation_type_id);
    let (anchor, target) = (NodeRef::Entity(from), NodeRef::Entity(to));
    let (low, high) = range_bounds(anchor, Some(EdgeKindRef::Typed(relation_type)));
    let witness = memory.to_be_bytes();
    let mut strength = None;
    let edges = txn.open_table(EDGES_TABLE)?;
    for entry in edges.range(low.as_slice()..=high.as_slice())? {
        let (key, _) = entry?;
        let key = EdgeKey::decode(key.value())?;
        if key.from != anchor || key.to != target {
            continue;
        }
        let Some(candidate) = sidecar.get(&key.disambiguator)?.map(|row| row.value()) else {
            continue;
        };
        if scope.owns(candidate.namespace_id, candidate.space_id_bytes)
            && candidate.is_current()
            && candidate.evidence_inline.contains(&witness)
        {
            let confidence = (candidate.confidence * 1_000.0).round() as u32;
            strength = strength.max(Some(confidence));
        }
    }
    drop((edges, sidecar));
    set_related_membership(
        txn,
        scope,
        RelatedAnchor::relation_pair(from.to_bytes(), row.relation_type_id, to.to_bytes()),
        memory,
        strength,
    )?;
    Ok(())
}

/// The strongest confidence, in thousandths, among the current relations
/// `memory` evidences that an assertion projected from `from` to `to`; `None`
/// when it evidences none. Reads only the memory's own relations.
fn projected_pair_strength(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    (from, to): (brain_core::EntityId, brain_core::EntityId),
) -> Result<Option<u32>, RelatedPairError> {
    let (ns, space, witness) = (
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    );
    let evidence = txn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
    let sidecar = txn.open_table(RELATION_METADATA_TABLE)?;
    let mut strength = None;
    for entry in evidence.range((ns, space, witness, [0; 16])..=(ns, space, witness, [0xFF; 16]))? {
        let (key, _) = entry?;
        let Some(candidate) = sidecar.get(&key.value().3)?.map(|row| row.value()) else {
            continue;
        };
        if scope.owns(candidate.namespace_id, candidate.space_id_bytes)
            && candidate.is_current()
            && candidate.entity_endpoints() == Some((from, to))
            && candidate
                .open_label()
                .is_some_and(|label| label.source_role.is_some())
        {
            let confidence = (candidate.confidence * 1_000.0).round() as u32;
            strength = strength.max(Some(confidence));
        }
    }
    Ok(strength)
}

#[derive(Debug, thiserror::Error)]
pub enum RelatedPairError {
    #[error(transparent)]
    Index(#[from] RelatedIndexError),
    #[error(transparent)]
    Edge(#[from] EdgeOpError),
}

impl From<redb::TableError> for RelatedPairError {
    fn from(error: redb::TableError) -> Self {
        Self::Index(error.into())
    }
}

impl From<redb::StorageError> for RelatedPairError {
    fn from(error: redb::StorageError) -> Self {
        Self::Index(error.into())
    }
}

impl From<crate::tables::edge::EdgeKeyError> for RelatedPairError {
    fn from(error: crate::tables::edge::EdgeKeyError) -> Self {
        Self::Edge(error.into())
    }
}

/// Projects a memory edge that relates two memories into their related
/// views: an explicit contradiction, and a supersession of any origin.
pub fn set_edge_related_link(
    txn: &WriteTransaction,
    scope: RowScope,
    from: NodeRef,
    kind: EdgeKindRef,
    to: NodeRef,
    disambiguator: [u8; 16],
    data: Option<&EdgeData>,
) -> Result<(), EdgeOpError> {
    let (NodeRef::Memory(source), EdgeKindRef::Builtin(kind), NodeRef::Memory(target)) =
        (from, kind, to)
    else {
        return Ok(());
    };
    let (link, data) = match kind {
        EdgeKind::Contradicts => (
            RelatedLink::Contradicts,
            data.filter(|edge| edge.origin == origin::EXPLICIT),
        ),
        EdgeKind::Supersedes => (RelatedLink::Supersedes, data),
        _ => return Ok(()),
    };
    let strength = data.map(|edge| edge.weight.abs().to_bits());
    set_related_link(
        txn,
        scope,
        link,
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

/// One related memory, listed once per group, with every evidence id the
/// owner shares with it in that group (empty for link groups).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RelatedCandidate {
    pub memory: MemoryId,
    pub via: Vec<u128>,
}

/// The most evidence pairs a shared group's distinct-memory count reads, and
/// the most peers a link group's count reads. A larger group reports its index
/// count as an upper bound.
pub const RELATED_COUNT_SCAN: u64 = 1_024;

/// The most unlisted rows one page reads past. A page that reaches it ends
/// with a continuation after the last row it read, so every page advances.
pub const RELATED_SKIP_SCAN: usize = 1_024;

#[derive(Debug, Eq, PartialEq)]
pub struct RelatedPage {
    /// Distinct listed related memories when `count_exact`; otherwise the
    /// group's index count, an upper bound on them.
    pub count: u64,
    pub count_exact: bool,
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

/// Reads one group from the caller-held space snapshot. Cursor scope is
/// checked by the caller, and `listed` decides whether a related memory is
/// shown: an unlisted memory is neither an item nor counted, and the page
/// reads past it. Counts and pages share that snapshot.
/// Every group lists each related memory once. A shared group places a memory
/// at its strongest anchor (descending strength, ascending memory id, then
/// ascending anchor id) and names every anchor it shares in `via`; it counts
/// distinct listed memories exactly up to [`RELATED_COUNT_SCAN`] evidence
/// pairs, and a link group up to [`RELATED_COUNT_SCAN`] peers. The cursor
/// retains the anchor id even when the group does not display it.
pub fn related_page<E>(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    group: RelatedGroup,
    limit: usize,
    after: Option<RelatedCursor>,
    listed: impl FnMut(MemoryId) -> Result<bool, E>,
) -> Result<RelatedPage, RelatedReadError<E>> {
    query_page(txn, scope, memory, group, limit, after, listed, || {})
}

/// The page under construction: rows arrive in page order and listed ones
/// become items. A full page ends at the next listed row, so a continuation
/// always leads to one; any page ends after reading past
/// [`RELATED_SKIP_SCAN`] unlisted rows, continuing after the last one.
struct PageFill {
    page: RelatedPage,
    limit: usize,
    last: Option<RelatedCursor>,
    skipped: usize,
}

impl PageFill {
    /// Offers the next row; `false` once the page is complete.
    fn offer<E>(
        &mut self,
        listed: &mut impl FnMut(MemoryId) -> Result<bool, E>,
        rank: Rank,
        anchor: u128,
        via: Vec<u128>,
    ) -> Result<bool, RelatedReadError<E>> {
        let position = RelatedCursor { rank, via: anchor };
        let memory = MemoryId::from_raw(rank.1);
        if listed(memory).map_err(RelatedReadError::Peer)? {
            if self.page.items.len() == self.limit {
                self.page.next = self.last;
                return Ok(false);
            }
            self.last = Some(position);
            self.page.positions.push(position);
            self.page.items.push(RelatedCandidate { memory, via });
            return Ok(true);
        }
        self.last = Some(position);
        self.skipped += 1;
        if self.skipped == RELATED_SKIP_SCAN {
            self.page.next = self.last;
            return Ok(false);
        }
        Ok(true)
    }
}

#[allow(clippy::too_many_arguments)]
fn query_page<E>(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    group: RelatedGroup,
    limit: usize,
    after: Option<RelatedCursor>,
    mut listed: impl FnMut(MemoryId) -> Result<bool, E>,
    mut visit: impl FnMut(),
) -> Result<RelatedPage, RelatedReadError<E>> {
    if !(1..=100).contains(&limit) {
        return Err(RelatedIndexError::Limit.into());
    }
    let owner = prefix(scope, group, memory.raw());
    let end = (u32::MAX, u128::MAX);
    let mut fill = PageFill {
        page: RelatedPage {
            count: 0,
            count_exact: true,
            items: Vec::new(),
            next: None,
            positions: Vec::new(),
        },
        limit,
        last: None,
        skipped: 0,
    };
    if group.shared() {
        let memberships = txn.open_table(MEMBERSHIPS)?;
        let counts = txn.open_table(POSTING_COUNTS)?;
        let postings = txn.open_table(POSTINGS)?;
        let mut streams = Vec::new();
        let mut heads = BinaryHeap::new();
        let mut anchors = Vec::new();
        let mut pairs: u64 = 0;
        for entry in memberships.range((owner, 0)..=(owner, u128::MAX))? {
            let (key, score) = entry?;
            let via = key.value().1;
            let posting = at(owner, via);
            let own_key = (posting, rank(score.value(), memory.raw()));
            anchors.push((via, own_key));
            let peers = counts
                .get(posting)?
                .ok_or(RelatedIndexError::Count)?
                .value()
                .checked_sub(1)
                .ok_or(RelatedIndexError::Count)?;
            pairs = pairs.checked_add(peers).ok_or(RelatedIndexError::Count)?;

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

        // A memory sharing several anchors appears in each of their streams;
        // only its strongest position is listed, carrying every shared anchor.
        let shared_anchors = |peer: u128, position: (Rank, u128)| {
            let mut canonical = true;
            let mut via = Vec::new();
            for &(anchor, _) in &anchors {
                let Some(score) = memberships.get((at(owner, peer), anchor))? else {
                    continue;
                };
                via.push(anchor);
                if (rank(score.value(), peer), anchor) < position {
                    canonical = false;
                }
            }
            Ok::<_, RelatedIndexError>(canonical.then_some(via))
        };
        while let Some(Reverse((rank, via, stream))) = heads.pop() {
            if let Some(shared) = shared_anchors(rank.1, (rank, via))? {
                let shown = if group.shows_via() {
                    shared
                } else {
                    Vec::new()
                };
                if !fill.offer(&mut listed, rank, via, shown)? {
                    break;
                }
            }
            if let Some((key, _)) = streams[stream].next().transpose()? {
                visit();
                heads.push(Reverse((key.value().1, via, stream)));
            }
        }
        let mut page = fill.page;
        if pairs <= RELATED_COUNT_SCAN {
            let mut distinct = std::collections::HashSet::new();
            for &(via, own_key) in &anchors {
                let posting = at(owner, via);
                for entry in postings.range((posting, (0, 0))..=(posting, end))? {
                    let (key, _) = entry?;
                    let key = key.value();
                    if key != own_key {
                        distinct.insert(key.1 .1);
                    }
                }
            }
            page.count = count_listed(distinct, &mut listed)?;
        } else {
            page.count = pairs;
            page.count_exact = false;
        }
        return Ok(page);
    }

    // A missing count row means an empty group.
    let indexed = txn
        .open_table(PEER_COUNTS)?
        .get(owner)?
        .map_or(0, |row| row.value());
    let peers = txn.open_table(PEERS)?;
    let lower = match after {
        Some(cursor) => Excluded((owner, cursor.rank)),
        None => Included((owner, (0, 0))),
    };
    for entry in peers.range((lower, Included((owner, end))))? {
        let (key, _) = entry?;
        visit();
        if !fill.offer(&mut listed, key.value().1, 0, Vec::new())? {
            break;
        }
    }
    let mut page = fill.page;
    if indexed <= RELATED_COUNT_SCAN {
        let mut all = Vec::new();
        for entry in peers.range((owner, (0, 0))..=(owner, end))? {
            all.push(entry?.0.value().1 .1);
        }
        page.count = count_listed(all, &mut listed)?;
    } else {
        page.count = indexed;
        page.count_exact = false;
    }
    Ok(page)
}

/// How many of these distinct related memories are listed.
fn count_listed<E>(
    peers: impl IntoIterator<Item = u128>,
    listed: &mut impl FnMut(MemoryId) -> Result<bool, E>,
) -> Result<u64, RelatedReadError<E>> {
    let mut count = 0;
    for peer in peers {
        count += u64::from(listed(MemoryId::from_raw(peer)).map_err(RelatedReadError::Peer)?);
    }
    Ok(count)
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
    use std::convert::Infallible;

    /// Lists every related memory.
    fn all(_: MemoryId) -> Result<bool, Infallible> {
        Ok(true)
    }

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
            related_page(
                &read,
                scope,
                owner,
                RelatedGroup::Contradicts,
                2,
                after,
                all,
            )
            .unwrap()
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
                    related_page(&read, scope, id, RelatedGroup::Contradicts, 2, None, all)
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
                all,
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
        // One memory cites the claim from three source groups; a repeated
        // citation of one group is one entry, the first. The memory relates
        // at its strongest distinct citation.
        let entries = [(1, 0.7), (2, 0.9), (3, 0.8), (1, 0.95)].map(|(group, score)| {
            EvidenceEntry::from_parts(
                memory(3),
                SourceGroup::from_group_id(group),
                score,
                1,
                ExtractorId::from(0),
            )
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
        for anchor in [RelatedAnchor::RelationPair(30), RelatedAnchor::Exchange(40)] {
            for id in [owner, memory(2)] {
                set_related_membership(&w, scope, anchor, id, Some(0)).unwrap();
            }
        }
        w.commit().unwrap();
        let pairs = db.begin_read().unwrap();
        let first = measure(&pairs);
        assert_eq!(first.count, 23);
        let shared = RelatedGroup::SharedEntity;
        let read = |snapshot: &ReadTransaction, id, group, after| {
            related_page(snapshot, scope, id, group, 2, after, all).unwrap()
        };
        let candidate = |slot, via: &[u128]| RelatedCandidate {
            memory: memory(slot),
            via: via.to_vec(),
        };
        // Each memory once, at its strongest anchor, naming every anchor it
        // shares with the owner.
        let expected: Vec<_> = [candidate(5, &[10, 1001]), candidate(3, &[10, 1001])]
            .into_iter()
            .chain((2..=24).filter(|slot| !matches!(slot, 3 | 5)).map(|slot| {
                if matches!(slot, 2 | 4) {
                    candidate(slot, &[10, 1001])
                } else {
                    candidate(slot, &[10])
                }
            }))
            .collect();

        for limit in [0, 101] {
            assert!(matches!(
                related_page(&pairs, scope, owner, shared, limit, None, all),
                Err(RelatedReadError::Index(RelatedIndexError::Limit))
            ));
        }
        for limit in [1, 100] {
            let page = related_page(&pairs, scope, owner, shared, limit, None, all).unwrap();
            assert_eq!(page.count, 23);
            assert!(page.count_exact);
            assert_eq!(page.items, expected[..limit.min(expected.len())]);
        }

        assert_eq!(first.next.unwrap().parts(), (900, memory(3), 1001));
        let mut cursor = None;
        let mut paged = Vec::new();
        for chunk in expected.chunks(2) {
            let mut visits = 0;
            let page =
                query_page(&pairs, scope, owner, shared, 2, cursor, all, || visits += 1).unwrap();
            // Two anchors, two rows, and at most two duplicate positions skipped.
            assert!(visits <= 2 * (2 + 1) + 2);
            assert_eq!(page.count, 23);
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
            (owner, RelatedGroup::SharedRelation, memory(2), vec![30]),
            (owner, RelatedGroup::SameExchange, memory(2), vec![]),
            (owner, RelatedGroup::Contradicts, memory(3), vec![]),
            (memory(3), RelatedGroup::Contradicts, owner, vec![]),
            (owner, RelatedGroup::Supersedes, memory(4), vec![]),
            (memory(4), RelatedGroup::SupersededBy, owner, vec![]),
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
        assert_eq!(page.count, 23);
        assert_eq!(
            page.items,
            [candidate(5, &[10, 1001]), candidate(2, &[1001])]
        );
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
        assert_eq!(page.items, [candidate(3, &[10]), candidate(4, &[10])]);

        let w = db.begin_write().unwrap();
        set_related_membership(&w, scope, entity, memory(6), Some(990)).unwrap();
        set_related_membership(&w, scope, entity, memory(3), Some(300)).unwrap();
        w.commit().unwrap();
        let reranked = db.begin_read().unwrap();
        let expected: Vec<_> = [6, 4, 5]
            .into_iter()
            .chain(7..=24)
            .chain([3])
            .map(|slot| candidate(slot, &[10]))
            .collect();
        let full = related_page(&reranked, scope, owner, shared, 100, None, all).unwrap();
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

    #[test]
    fn memories_related_skips_unlisted_peers() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(7, [8; 16]);
        let memory = |slot| MemoryId::pack(7, slot, 1);
        let owner = memory(1);
        let hub = memory(2000);
        let w = db.begin_write().unwrap();
        crate::space_link::materialize_space_link_tables(&w).unwrap();
        for slot in 1..=6 {
            set_related_membership(
                &w,
                scope,
                RelatedAnchor::Entity(10),
                memory(slot),
                Some(600),
            )
            .unwrap();
        }
        for slot in 2000..=3029 {
            set_related_membership(
                &w,
                scope,
                RelatedAnchor::Entity(20),
                memory(slot),
                Some(600),
            )
            .unwrap();
        }
        for slot in [2, 3] {
            set_related_link(
                &w,
                scope,
                RelatedLink::Contradicts,
                owner,
                memory(slot),
                1,
                Some(5),
            )
            .unwrap();
        }
        w.commit().unwrap();
        let read = db.begin_read().unwrap();
        let gone = [memory(3), memory(4)];
        let listed = |peer: MemoryId| Ok::<_, Infallible>(!gone.contains(&peer));
        let peers = |page: &RelatedPage| {
            page.items
                .iter()
                .map(|item| item.memory)
                .collect::<Vec<_>>()
        };

        // Unlisted rows neither fill a page nor count; paging resumes after
        // the last row read and loses no listed row.
        let shared = |after| {
            related_page(
                &read,
                scope,
                owner,
                RelatedGroup::SharedEntity,
                2,
                after,
                listed,
            )
            .unwrap()
        };
        let first = shared(None);
        assert_eq!((first.count, first.count_exact), (3, true));
        assert_eq!(peers(&first), [memory(2), memory(5)]);
        let second = shared(first.next);
        assert_eq!(second.count, 3);
        assert_eq!(peers(&second), [memory(6)]);
        assert_eq!(second.next, None);

        let link = |after| {
            related_page(
                &read,
                scope,
                owner,
                RelatedGroup::Contradicts,
                1,
                after,
                listed,
            )
            .unwrap()
        };
        let page = link(None);
        assert_eq!((page.count, page.count_exact), (1, true));
        assert_eq!(peers(&page), [memory(2)]);
        assert_eq!(page.next, None);

        // A page reads past at most RELATED_SKIP_SCAN unlisted rows, then
        // ends with a continuation after the last row it read.
        let last = memory(3029);
        let only_last = |peer: MemoryId| Ok::<_, Infallible>(peer == last);
        let hub_page = |after| {
            related_page(
                &read,
                scope,
                hub,
                RelatedGroup::SharedEntity,
                1,
                after,
                only_last,
            )
            .unwrap()
        };
        let first = hub_page(None);
        assert_eq!((first.count, first.count_exact), (1029, false));
        assert!(first.items.is_empty());
        let skipped_to = memory(2000 + RELATED_SKIP_SCAN as u64);
        assert_eq!(first.next.unwrap().parts().1, skipped_to);
        let second = hub_page(first.next);
        assert_eq!(peers(&second), [last]);
        assert_eq!(second.next, None);
    }

    #[test]
    fn memories_related_memberships_leave_with_their_memory() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(7, [8; 16]);
        let other_scope = RowScope::from_bytes(7, [9; 16]);
        let memory = |slot| MemoryId::pack(7, slot, 1);
        let (gone, kept, third) = (memory(1), memory(2), memory(3));
        let pair = RelatedAnchor::relation_pair([1; 16], 4, [2; 16]);
        let shared = [RelatedAnchor::Entity(10), pair, RelatedAnchor::Exchange(30)];
        let w = db.begin_write().unwrap();
        initialize_related(&w).unwrap();
        for anchor in shared {
            set_related_membership(&w, scope, anchor, gone, Some(700)).unwrap();
            set_related_membership(&w, scope, anchor, kept, Some(600)).unwrap();
        }
        set_related_membership(&w, scope, RelatedAnchor::Entity(11), gone, Some(500)).unwrap();
        set_related_membership(&w, scope, RelatedAnchor::Entity(11), third, Some(500)).unwrap();
        set_related_membership(&w, scope, RelatedAnchor::Entity(12), gone, Some(500)).unwrap();
        set_related_membership(&w, other_scope, RelatedAnchor::Entity(10), gone, Some(900))
            .unwrap();
        set_related_membership(&w, other_scope, RelatedAnchor::Entity(10), kept, Some(900))
            .unwrap();
        w.commit().unwrap();

        let groups = [
            RelatedGroup::SharedEntity,
            RelatedGroup::SharedRelation,
            RelatedGroup::SameExchange,
        ];
        let listed = |read: &ReadTransaction, scope, id, group| {
            related_page(read, scope, id, group, 100, None, all)
                .unwrap()
                .items
                .into_iter()
                .map(|item| item.memory)
                .collect::<Vec<_>>()
        };
        let read = db.begin_read().unwrap();
        for group in groups {
            assert_eq!(listed(&read, scope, kept, group), [gone], "{group:?}");
        }
        assert_eq!(listed(&read, scope, third, groups[0]), [gone]);
        drop(read);

        for _ in 0..2 {
            let w = db.begin_write().unwrap();
            remove_related_memberships(&w, scope, gone).unwrap();
            w.commit().unwrap();

            let read = db.begin_read().unwrap();
            let held = read
                .open_table(MEMBERSHIPS)
                .unwrap()
                .iter()
                .unwrap()
                .map(|row| row.unwrap().0.value())
                .filter(|((_, space, _, owner), _)| {
                    *space == scope.space_id_bytes && *owner == gone.raw()
                })
                .count();
            assert_eq!(held, 0, "the removed memory holds no membership");
            for group in groups {
                assert!(listed(&read, scope, gone, group).is_empty(), "{group:?}");
                assert!(listed(&read, scope, kept, group).is_empty(), "{group:?}");
                let peers = related_page(&read, scope, kept, group, 100, None, all).unwrap();
                assert_eq!((peers.count, peers.count_exact), (0, true), "{group:?}");
            }
            assert!(listed(&read, scope, third, groups[0]).is_empty());
            let sole = prefix(scope, RelatedGroup::SharedEntity, 12);
            assert!(read
                .open_table(POSTING_COUNTS)
                .unwrap()
                .get(sole)
                .unwrap()
                .is_none());
            assert_eq!(
                read.open_table(MEMBERSHIPS)
                    .unwrap()
                    .iter()
                    .unwrap()
                    .filter(|row| {
                        let ((_, space, _, owner), _) = row.as_ref().unwrap().0.value();
                        space == scope.space_id_bytes && owner == kept.raw()
                    })
                    .count(),
                3,
                "a peer keeps its own memberships"
            );
            assert_eq!(listed(&read, other_scope, kept, groups[0]), [gone]);
        }
    }
}
