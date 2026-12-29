//! Recovery apply paths for substrate-edge WAL payloads.
//!
//! Covers:
//! - [`LinkPayload`] — insert a single substrate edge (and reverse).
//! - [`UnlinkPayload`] — delete a single substrate edge (and reverse).
//!
//! Typed-relation edges (sidecar-bearing) live in
//! [`super::relation`]; this file is only for plain substrate edges
//! written by `LINK` / `UNLINK` ops.
//!
//! ## The tenant wall on a replayed edge
//!
//! An edge names its endpoints by global ids, so the record carries the
//! `(namespace, space)` scope the write ran under. Replay joins or separates
//! a pair of memories only when that scope owns every existing memory endpoint.
//! A link also requires every memory endpoint to exist and be live.
//!
//! A link naming another tenant's memory is a tenant-wall fault and is
//! skipped with a warning. A link whose memory endpoint is missing or
//! forgotten is the live outcome too (acknowledged without an edge), so its
//! skip logs at debug.
//!
//! Entity and statement endpoints carry no by-id wall here. They are minted
//! only by scoped extractor and typed-graph writes, which is the same
//! reason the live apply path walls memory endpoints alone.

use std::fmt;

use brain_core::edges::edge::{EdgeWeight, InvalidEdgeWeight};
use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{LinkPayload, UnlinkPayload};
use redb::{ReadableTable, WriteTransaction};

use crate::db::MetadataDb;
use crate::space_history::HistoryChange;
use crate::space_link::LinkHistory;
use crate::tables::edge::{
    self, zero_disambiguator, EdgeData, ScopedEdgeWriter, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::next_lsn::NEXT_LSN_TABLE;
use crate::tables::scope::RowScope;

use super::{names_another_tenants_row, transient};

#[derive(Debug, thiserror::Error)]
enum LinkRefusal {
    #[error("edge weight is outside the built-in kind's range")]
    Weight(#[from] InvalidEdgeWeight),
    #[error(transparent)]
    Endpoint(#[from] edge::EndpointRefusal),
}

struct LoggedEdgeKind(EdgeKindRef);

impl fmt::Display for LoggedEdgeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.0 {
            EdgeKindRef::Builtin(kind) => match kind {
                EdgeKind::Caused => "caused",
                EdgeKind::FollowedBy => "followed_by",
                EdgeKind::DerivedFrom => "derived_from",
                EdgeKind::SimilarTo => "similar_to",
                EdgeKind::Contradicts => "contradicts",
                EdgeKind::Supports => "supports",
                EdgeKind::References => "references",
                EdgeKind::PartOf => "part_of",
                EdgeKind::Supersedes => "supersedes",
                EdgeKind::ContinuedBy => "continued_by",
            },
            EdgeKindRef::Mentions => "mentions",
            EdgeKindRef::Typed(id) => return write!(f, "typed:{}", id.raw()),
        };
        f.write_str(name)
    }
}

fn validate_link(
    wtxn: &WriteTransaction,
    p: &LinkPayload,
) -> Result<Result<f32, LinkRefusal>, MetadataSinkError> {
    let weight = match p.edge_kind {
        EdgeKindRef::Builtin(kind) => match EdgeWeight::new(p.weight, kind) {
            Ok(weight) => weight.get(),
            Err(refusal) => return Ok(Err(refusal.into())),
        },
        EdgeKindRef::Mentions | EdgeKindRef::Typed(_) => p.weight,
    };
    let record = RowScope::new(p.namespace_id, p.space_id);
    let memories = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
    for endpoint in [p.source, p.target] {
        if let NodeRef::Memory(id) = endpoint {
            if let Err(refusal) =
                edge::require_live_owned_endpoint(&memories, record, id).map_err(transient)?
            {
                return Ok(Err(refusal.into()));
            }
        }
    }
    Ok(Ok(weight))
}

pub fn scoped_edge_replay_error(error: edge::ScopedEdgeError) -> MetadataSinkError {
    match error {
        edge::ScopedEdgeError::WrongSpace => MetadataSinkError::ScopeMismatch(error.to_string()),
        edge::ScopedEdgeError::Counts(cause) => MetadataSinkError::Corruption(cause.to_string()),
        edge::ScopedEdgeError::Edge(cause) => transient(cause),
    }
}

/// Open the counted edge writer for a generation-local records store.
pub fn records_edge_writer(
    txn: &WriteTransaction,
    scope: RowScope,
) -> Result<Option<ScopedEdgeWriter<'_>>, MetadataSinkError> {
    let Some(identity) = records_identity(txn)? else {
        return Ok(None);
    };
    ScopedEdgeWriter::new(txn, scope, identity)
        .map(Some)
        .map_err(scoped_edge_replay_error)
}

#[cfg(target_os = "linux")]
fn records_identity(
    txn: &WriteTransaction,
) -> Result<Option<brain_storage::SpaceIdentity>, MetadataSinkError> {
    use crate::{PublishedSpaceRecords, SpaceRecordsError};

    PublishedSpaceRecords::read_records_owner(txn).map_err(|error| match error {
        SpaceRecordsError::Metadata(error) => transient(error),
        SpaceRecordsError::MissingOwnerRecord => {
            MetadataSinkError::Corruption("space records owner row is missing".into())
        }
        other => MetadataSinkError::Corruption(other.to_string()),
    })
}

#[cfg(not(target_os = "linux"))]
fn records_identity(
    _txn: &WriteTransaction,
) -> Result<Option<brain_storage::SpaceIdentity>, MetadataSinkError> {
    // This platform has only shared metadata stores, with no generation-local counts.
    Ok(None)
}

fn already_applied(txn: &WriteTransaction, lsn: u64) -> Result<bool, MetadataSinkError> {
    let table = txn.open_table(NEXT_LSN_TABLE).map_err(transient)?;
    let next = table.get(()).map_err(transient)?.map(|row| row.value());
    Ok(next.is_some_and(|next| lsn < next))
}

impl super::EdgeReplay for MetadataDb {
    fn apply_link(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &LinkPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            match validate_link(&wtxn, p)? {
                Err(
                    refusal @ LinkRefusal::Endpoint(
                        edge::EndpointRefusal::NotFound | edge::EndpointRefusal::Forgotten,
                    ),
                ) => tracing::debug!(
                    target: "brain_metadata::recovery",
                    lsn,
                    source = %p.source,
                    target = %p.target,
                    edge_kind = %LoggedEdgeKind(p.edge_kind),
                    space_id = %p.space_id.0.simple(),
                    namespace_id = p.namespace_id.raw(),
                    refusal = %refusal,
                    "replayed link skipped; endpoint not live",
                ),
                Err(
                    refusal @ (LinkRefusal::Weight(_)
                    | LinkRefusal::Endpoint(edge::EndpointRefusal::Foreign)),
                ) => tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    source = %p.source,
                    target = %p.target,
                    edge_kind = %LoggedEdgeKind(p.edge_kind),
                    space_id = %p.space_id.0.simple(),
                    namespace_id = p.namespace_id.raw(),
                    refusal = %refusal,
                    "replayed link refused; skipping",
                ),
                Ok(weight) => {
                    let data = EdgeData::new(
                        weight,
                        p.origin as u8,
                        edge::derived_by::CLIENT,
                        timestamp_ns,
                    );
                    let scope = RowScope::new(p.namespace_id, p.space_id);
                    if let Some(writer) = records_edge_writer(&wtxn, scope)? {
                        if already_applied(&wtxn, lsn)? {
                            return Ok(());
                        }
                        let before = writer
                            .link_with_before(
                                p.source,
                                p.edge_kind,
                                p.target,
                                zero_disambiguator(),
                                &data,
                            )
                            .map_err(scoped_edge_replay_error)?;
                        let mut history = LinkHistory::default();
                        history.record(p.source, p.edge_kind, p.target, |link| {
                            HistoryChange::Linked { link, before }
                        });
                        history
                            .append(&wtxn, timestamp_ns, lsn, self.history_retention())
                            .map_err(transient)?;
                    } else {
                        let mut out = wtxn.open_table(EDGES_TABLE).map_err(transient)?;
                        let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).map_err(transient)?;
                        edge::link(
                            &mut out,
                            &mut rev,
                            p.source,
                            p.edge_kind,
                            p.target,
                            zero_disambiguator(),
                            &data,
                        )
                        .map_err(transient)?;
                    }
                }
            }

            // No RequestId in LinkPayload, so no idempotency entry.
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    fn apply_unlink(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UnlinkPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            let record = RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id));
            if names_another_tenants_memory(&wtxn, p.source, p.target, record)? {
                // An unlink reaching into another tenant's memory leaves
                // that tenant's edge in place.
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    source = %p.source,
                    target = %p.target,
                    edge_kind = %LoggedEdgeKind(p.edge_kind),
                    space_id = %p.space_id.0.simple(),
                    namespace_id = p.namespace_id.raw(),
                    refusal = "edge endpoint belongs to another tenant",
                    "replayed unlink refused; skipping",
                );
            } else if let Some(writer) = records_edge_writer(&wtxn, record)? {
                if already_applied(&wtxn, lsn)? {
                    return Ok(());
                }
                if let Some(before) = writer
                    .unlink_with_before(p.source, p.edge_kind, p.target, zero_disambiguator())
                    .map_err(scoped_edge_replay_error)?
                {
                    let mut history = LinkHistory::default();
                    history.record(p.source, p.edge_kind, p.target, |link| {
                        HistoryChange::Unlinked { link, before }
                    });
                    history
                        .append(&wtxn, timestamp_ns, lsn, self.history_retention())
                        .map_err(transient)?;
                }
            } else {
                let mut out = wtxn.open_table(EDGES_TABLE).map_err(transient)?;
                let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).map_err(transient)?;
                edge::unlink(
                    &mut out,
                    &mut rev,
                    p.source,
                    p.edge_kind,
                    p.target,
                    zero_disambiguator(),
                )
                .map_err(transient)?;
            }
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }
}

/// Does either endpoint name a memory row owned by a tenant other than the
/// one `record` names?
///
/// Only memory endpoints are read. An endpoint with no row answers `false`:
/// an absent memory does not prevent an unlink.
fn names_another_tenants_memory(
    wtxn: &WriteTransaction,
    source: NodeRef,
    target: NodeRef,
    record: RowScope,
) -> Result<bool, MetadataSinkError> {
    for endpoint in [source, target] {
        if let NodeRef::Memory(id) = endpoint {
            if names_another_tenants_row(memory_owner(wtxn, id)?, record) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The tenant a memory belongs to, or `None` when the store holds no row at
/// that id.
fn memory_owner(
    wtxn: &WriteTransaction,
    id: MemoryId,
) -> Result<Option<RowScope>, MetadataSinkError> {
    let t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
    let row = t.get(&id.to_be_bytes()).map_err(transient)?;
    Ok(row.map(|g| {
        let m = g.value();
        RowScope::from_bytes(m.namespace_id, m.space_id_bytes)
    }))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::read_memory_counts;
    use brain_core::{edges::EdgeOrigin, NamespaceId, SpaceId};
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{ReclaimPayload, WalPayload};

    #[test]
    fn memories_history_apply_links() {
        use crate::space_history::{
            initialize_history, HistoryLinkKey, HistoryLinkState, HistorySnapshot,
        };
        use crate::{apply_memory_count_delta, MemoryCountDelta};
        use std::num::NonZeroUsize;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let namespace_id = NamespaceId::from(1u32);
        let space_id = SpaceId::from([2; 16]);
        let scope = RowScope::new(namespace_id, space_id);
        let memory = |slot| MemoryId::pack(namespace_id.raw(), slot, 1);
        let (source, target) = (memory(1), memory(2));
        let write = db.write_txn().unwrap();
        initialize_history(&write).unwrap();
        write
            .open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert(
                "generation",
                [[1; 16], [2; 16], [3; 16], [4; 16]].as_flattened(),
            )
            .unwrap();
        let identity = records_identity(&write).unwrap().unwrap();
        for slot in 1..=10 {
            crate::test_support::write_memory(&write, scope, memory(slot)).unwrap();
        }
        // An overflowing target count refuses the write after the source delta.
        for delta in [i64::MAX, i64::MAX, 1] {
            apply_memory_count_delta(
                &write,
                scope,
                identity,
                memory(3),
                MemoryCountDelta::new(0, 0, 0, delta, 0),
            )
            .unwrap();
        }
        write.commit().unwrap();

        let edge_kind = EdgeKindRef::Builtin(EdgeKind::FollowedBy);
        let link = LinkPayload {
            source: NodeRef::Memory(source),
            target: NodeRef::Memory(target),
            edge_kind,
            weight: 0.5,
            origin: EdgeOrigin::Explicit,
            space_id,
            namespace_id,
        };
        let relink = LinkPayload {
            weight: 0.75,
            ..link
        };
        let unlink = UnlinkPayload {
            source: link.source,
            target: link.target,
            edge_kind,
            edge_seq: 0,
            space_id,
            namespace_id,
        };
        db.apply(1, 10, &WalPayload::Link(link)).unwrap();
        db.apply(2, 20, &WalPayload::Link(relink)).unwrap();
        db.apply(1, 10, &WalPayload::Link(link)).unwrap();
        db.apply(3, 30, &WalPayload::Unlink(unlink)).unwrap();
        db.apply(4, 40, &WalPayload::Unlink(unlink)).unwrap();

        let wrong_space = WalPayload::Unlink(UnlinkPayload {
            source: NodeRef::Memory(memory(11)),
            target: NodeRef::Memory(memory(12)),
            space_id: SpaceId::from([5; 16]),
            ..unlink
        });
        assert!(matches!(
            db.apply(5, 50, &wrong_space),
            Err(MetadataSinkError::ScopeMismatch(_))
        ));
        let overflow = WalPayload::Link(LinkPayload {
            target: NodeRef::Memory(memory(3)),
            ..link
        });
        assert!(matches!(
            db.apply(5, 50, &overflow),
            Err(MetadataSinkError::Corruption(_))
        ));
        drop(db);

        let db = MetadataDb::open(&path).unwrap();
        db.apply(1, 10, &WalPayload::Link(link)).unwrap();
        db.apply(3, 30, &WalPayload::Unlink(unlink)).unwrap();
        let read = db.read_txn().unwrap();
        let snapshot = HistorySnapshot::open(&read, db.history_retention(), 50).unwrap();
        let page = |id| {
            snapshot
                .page(id, None, NonZeroUsize::new(10).unwrap())
                .unwrap()
        };
        let key = HistoryLinkKey {
            source,
            target,
            kind: edge_kind,
        };
        let state = |weight, created_at| HistoryLinkState {
            weight,
            origin: EdgeOrigin::Explicit,
            created_at,
            valid_from: None,
            valid_to: None,
        };
        let expected = [
            (
                (10, 1, 0),
                HistoryChange::Linked {
                    link: key,
                    before: None,
                },
            ),
            (
                (20, 2, 0),
                HistoryChange::Linked {
                    link: key,
                    before: Some(state(0.5, 10)),
                },
            ),
            (
                (30, 3, 0),
                HistoryChange::Unlinked {
                    link: key,
                    before: state(0.75, 20),
                },
            ),
        ];
        for (endpoint, other) in [(source, target), (target, source)] {
            let entries = page(endpoint).items;
            assert_eq!(entries.len(), expected.len());
            for (entry, (position, change)) in entries.iter().zip(&expected) {
                assert_eq!(entry.position.parts(), *position);
                assert_eq!(&entry.event.change, change);
                assert_eq!(entry.event.by_memory, Some(other));
            }
        }
        for slot in [3, 11, 12] {
            assert!(page(memory(slot)).items.is_empty());
        }
        let edges = read.open_table(EDGES_TABLE).unwrap();
        for peer in [target, memory(3)] {
            let pair = edge::link_key_pairs(
                link.source,
                edge_kind,
                NodeRef::Memory(peer),
                zero_disambiguator(),
            )
            .next()
            .unwrap();
            assert!(edges
                .get(pair.forward().encode().as_slice())
                .unwrap()
                .is_none());
        }
        assert_eq!(
            read_memory_counts(&read, scope, identity, identity, source)
                .unwrap()
                .links_out(),
            0
        );
    }

    #[test]
    fn memories_count_links_replay_owner_refuses() {
        use crate::db::SPACE_RECORDS_OWNER_TABLE;

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("unrelated", [0u8; 0].as_slice())
            .unwrap();
        assert!(matches!(
            records_identity(&wtxn),
            Err(MetadataSinkError::Corruption(message))
                if message == "space records owner row is missing"
        ));

        wtxn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", [0; 63].as_slice())
            .unwrap();
        assert!(matches!(
            records_identity(&wtxn),
            Err(MetadataSinkError::Corruption(_))
        ));
    }

    #[test]
    fn memories_count_links_replay() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let namespace_id = NamespaceId::from(1u32);
        let space_id = SpaceId::from([2; 16]);
        let scope = RowScope::new(namespace_id, space_id);
        let source = MemoryId::pack(namespace_id.raw(), 1, 1);
        let target = MemoryId::pack(namespace_id.raw(), 2, 1);
        let write = db.db().begin_write().unwrap();
        write
            .open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert(
                "generation",
                [[1; 16], [2; 16], [3; 16], [4; 16]].as_flattened(),
            )
            .unwrap();
        let identity = records_identity(&write).unwrap().unwrap();
        for slot in 1..=10 {
            let id = MemoryId::pack(namespace_id.raw(), slot, 1);
            crate::test_support::write_memory(&write, scope, id).unwrap();
        }
        write.commit().unwrap();

        let link = LinkPayload {
            source: NodeRef::Memory(source),
            target: NodeRef::Memory(target),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.5,
            origin: EdgeOrigin::Explicit,
            space_id,
            namespace_id,
        };
        let unlink = UnlinkPayload {
            source: link.source,
            target: link.target,
            edge_kind: link.edge_kind,
            edge_seq: 0,
            space_id,
            namespace_id,
        };
        let assert_counts = |expected| {
            let read = db.read_txn().unwrap();
            for id in [source, target] {
                let counts = read_memory_counts(&read, scope, identity, identity, id).unwrap();
                assert_eq!(
                    (counts.links_in(), counts.links_out()),
                    (expected, expected),
                    "{id:?}"
                );
            }
        };

        let link = WalPayload::Link(link);
        let unlink_record = WalPayload::Unlink(unlink);
        for _ in 0..2 {
            db.apply(1, 1, &link).unwrap();
            assert_counts(1);
        }
        for _ in 0..2 {
            db.apply(2, 2, &unlink_record).unwrap();
            assert_counts(0);
        }

        db.apply(3, 3, &link).unwrap();
        assert_counts(1);
        let wrong_space = WalPayload::Unlink(UnlinkPayload {
            source: NodeRef::Memory(MemoryId::pack(namespace_id.raw(), 11, 1)),
            target: NodeRef::Memory(MemoryId::pack(namespace_id.raw(), 12, 1)),
            space_id: SpaceId::from([5; 16]),
            ..unlink
        });
        assert!(matches!(
            db.apply(4, 4, &wrong_space),
            Err(MetadataSinkError::ScopeMismatch(_))
        ));
        assert_counts(1);

        let write = db.db().begin_write().unwrap();
        let source_node = NodeRef::Memory(source);
        let kind = EdgeKindRef::Builtin(EdgeKind::SimilarTo);
        let data = edge::client_edge_data(0.5, EdgeOrigin::Explicit as u8, 4);
        ScopedEdgeWriter::new(&write, scope, identity)
            .unwrap()
            .link(source_node, kind, source_node, zero_disambiguator(), &data)
            .unwrap();
        let orphan = edge::link_key_pairs(
            NodeRef::Memory(MemoryId::pack(namespace_id.raw(), 3, 1)),
            kind,
            source_node,
            zero_disambiguator(),
        )
        .next()
        .unwrap();
        assert!(write
            .open_table(EDGES_TABLE)
            .unwrap()
            .get(orphan.forward().encode().as_slice())
            .unwrap()
            .is_none());
        write
            .open_table(EDGES_REVERSE_TABLE)
            .unwrap()
            .insert(orphan.reverse().encode().as_slice(), &data)
            .unwrap();
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        let counts = read_memory_counts(&read, scope, identity, identity, source).unwrap();
        assert_eq!((counts.links_in(), counts.links_out()), (2, 2));
        drop(read);
        let reclaim = WalPayload::Reclaim(ReclaimPayload {
            slot_id: source.slot(),
            old_version: source.version(),
            new_version: source.version() + 1,
            memory_id: source,
            at_unix_nanos: 4,
        });
        for _ in 0..2 {
            db.apply(4, 4, &reclaim).unwrap();
            assert_counts(0);
        }
    }
}
