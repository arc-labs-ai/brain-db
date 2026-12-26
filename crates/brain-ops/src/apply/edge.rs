//! Apply Link / Unlink phases.
//!
//! Same code path regardless of whether `from` / `to` are memories,
//! entities, or statements — `brain_metadata::tables::edge::link` is
//! polymorphic over `NodeRef` and handles the auto-mirror for builtin
//! symmetric kinds. Typed-relation disambiguation rides on the
//! `disambiguator` field of the phase.

use brain_core::edges::edge::EdgeWeight;
use brain_core::{EdgeKindRef, MemoryId, NodeRef};
use brain_metadata::tables::edge::{self, EdgeData, EdgeOpError, EDGES_REVERSE_TABLE, EDGES_TABLE};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::RowScope;
use redb::{ReadableTable, StorageError, WriteTransaction};

use super::{ApplyError, RedbFault};
use crate::error::OpError;
use crate::write::{Phase, PhaseAck, Write};

/// Apply [`Phase::Link`].
pub fn apply_link(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::Link {
        from,
        to,
        kind,
        weight,
        origin,
        derived_by,
        disambiguator,
        created_at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected Link"));
    };
    let weight = match kind {
        EdgeKindRef::Builtin(kind) => EdgeWeight::new(*weight, *kind)
            .map_err(|err| ApplyError::InvalidRequest(format!("LINK {err}")))?
            .get(),
        EdgeKindRef::Mentions | EdgeKindRef::Typed(_) => *weight,
    };

    // A memory endpoint that is absent, foreign or forgotten leaves the graph unchanged.
    let caller = RowScope::new(write.namespace, write.space_id);
    for endpoint in [from, to] {
        if let NodeRef::Memory(mem_id) = endpoint {
            if !live_owned_memory(wtxn, *mem_id, caller)? {
                return Ok(PhaseAck::Linked);
            }
        }
    }

    let data = EdgeData::new(weight, *origin, *derived_by, *created_at_unix_nanos);

    let mut edges_t = wtxn
        .open_table(EDGES_TABLE)
        .map_err(|e| ApplyError::storage("open EDGES", &e))?;
    let mut edges_rev_t = wtxn
        .open_table(EDGES_REVERSE_TABLE)
        .map_err(|e| ApplyError::storage("open EDGES_REVERSE", &e))?;

    // Detect "already-existed" inside the wtxn so we don't double-
    // count the denormalised edge counters. edge::link is upsert
    // (overwrites weight) — bumping the count again would corrupt
    // the denorm. The forward-key encoding matches edge::link's,
    // so a direct table.get is enough.
    let fwd_key = edge::EdgeKey {
        from: *from,
        kind: *kind,
        to: *to,
        disambiguator: *disambiguator,
    }
    .encode();
    let already_existed = edges_t
        .get(fwd_key.as_slice())
        .map_err(|e| ApplyError::storage("EDGES get", &e))?
        .is_some();

    edge::link(
        &mut edges_t,
        &mut edges_rev_t,
        *from,
        *kind,
        *to,
        *disambiguator,
        &data,
    )
    .map_err(|e| edge_op_err("link", e))?;

    // Drop the table borrows before bump_edge_count opens MEMORIES.
    drop(edges_t);
    drop(edges_rev_t);

    // Maintain the denormalised edge counters on Memory endpoints.
    // Entity / Statement endpoints don't carry these counters yet.
    if !already_existed {
        if let (NodeRef::Memory(src), NodeRef::Memory(tgt)) = (*from, *to) {
            bump_edge_count(wtxn, src, true, 1)?;
            bump_edge_count(wtxn, tgt, false, 1)?;
        }
    }

    Ok(PhaseAck::Linked)
}

/// Apply [`Phase::Unlink`].
pub fn apply_unlink(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::Unlink {
        from,
        to,
        kind,
        disambiguator,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected Unlink"));
    };

    // A memory endpoint that is absent, foreign or forgotten leaves the graph unchanged.
    let caller = RowScope::new(write.namespace, write.space_id);
    for endpoint in [from, to] {
        if let NodeRef::Memory(mem_id) = endpoint {
            if !live_owned_memory(wtxn, *mem_id, caller)? {
                return Ok(PhaseAck::Unlinked);
            }
        }
    }

    let removed = {
        let mut edges_t = wtxn
            .open_table(EDGES_TABLE)
            .map_err(|e| ApplyError::storage("open EDGES", &e))?;
        let mut edges_rev_t = wtxn
            .open_table(EDGES_REVERSE_TABLE)
            .map_err(|e| ApplyError::storage("open EDGES_REVERSE", &e))?;

        edge::unlink(
            &mut edges_t,
            &mut edges_rev_t,
            *from,
            *kind,
            *to,
            *disambiguator,
        )
        .map_err(|e| edge_op_err("unlink", e))?
        // Drop borrows on scope exit so bump_edge_count can open MEMORIES.
    };

    // Decrement counters when we actually removed an edge between memories.
    if removed {
        if let (NodeRef::Memory(src), NodeRef::Memory(tgt)) = (*from, *to) {
            bump_edge_count(wtxn, src, true, -1)?;
            bump_edge_count(wtxn, tgt, false, -1)?;
        }
    }

    Ok(PhaseAck::Unlinked)
}

/// Undecodable edge keys are `Invariant`. redb faults retain their retry
/// classification as `Storage`.
fn edge_op_err(ctx: &str, e: EdgeOpError) -> ApplyError {
    let detail = format!("{ctx}: {e}");
    match e {
        EdgeOpError::Storage(e) => ApplyError::Storage {
            fault: e.storage_fault(),
            detail,
        },
        EdgeOpError::Table(e) => ApplyError::Storage {
            fault: e.storage_fault(),
            detail,
        },
        EdgeOpError::KeyDecode(_) => ApplyError::Invariant(detail),
    }
}

pub enum EndpointRefusal {
    NotFound,
    Forgotten,
}

impl EndpointRefusal {
    pub fn into_op_error(self, role: &str, id: MemoryId) -> OpError {
        let id = id.raw();
        match self {
            Self::NotFound => OpError::NotFound {
                what: "memory",
                detail: format!("LINK {role} memory {id} not found"),
            },
            Self::Forgotten => {
                OpError::InvalidRequest(format!("LINK {role} memory {id}: endpoint is forgotten"))
            }
        }
    }
}

/// A foreign endpoint is indistinguishable from a missing endpoint.
pub fn require_live_owned_endpoint(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    caller: RowScope,
    id: MemoryId,
) -> Result<Result<(), EndpointRefusal>, StorageError> {
    let endpoint = edge::require_live_owned_endpoint(memories, caller, id)?;
    Ok(endpoint.map_err(|refusal| match refusal {
        edge::EndpointRefusal::NotFound | edge::EndpointRefusal::Foreign => {
            EndpointRefusal::NotFound
        }
        edge::EndpointRefusal::Forgotten => EndpointRefusal::Forgotten,
    }))
}

fn live_owned_memory(
    wtxn: &WriteTransaction,
    memory_id: MemoryId,
    caller: RowScope,
) -> Result<bool, ApplyError> {
    let memories = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
    Ok(
        edge::require_live_owned_endpoint(&memories, caller, memory_id)
            .map_err(|e| ApplyError::storage("MEMORIES get", &e))?
            .is_ok(),
    )
}

/// Adjust `edges_out_count` (`out=true`) or `edges_in_count` on
/// `memory_id` by `delta`. No-op when the memory row doesn't exist —
/// the apply path validates target existence before queuing the
/// phase; a stale phase racing reclamation just doesn't update the
/// gone row.
fn bump_edge_count(
    wtxn: &WriteTransaction,
    memory_id: MemoryId,
    out: bool,
    delta: i32,
) -> Result<(), ApplyError> {
    let key = memory_id.to_be_bytes();
    let mut row: MemoryMetadata = {
        let t = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
        let Some(g) = t
            .get(key)
            .map_err(|e| ApplyError::storage("MEMORIES get", &e))?
        else {
            return Ok(());
        };
        g.value()
    };

    let cur = if out {
        row.edges_out_count
    } else {
        row.edges_in_count
    };
    let new = if delta >= 0 {
        cur.saturating_add(delta as u32)
    } else {
        cur.saturating_sub((-delta) as u32)
    };
    if out {
        row.edges_out_count = new;
    } else {
        row.edges_in_count = new;
    }

    let mut t = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
    t.insert(key, row)
        .map_err(|e| ApplyError::storage("MEMORIES insert (edge count)", &e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
    use brain_metadata::db::MetadataReopenCause;
    use brain_metadata::tables::edge::zero_disambiguator;
    use brain_metadata::MetadataDb;
    use redb::ReadableTableMetadata;
    use tempfile::TempDir;

    use crate::apply::StorageFault;
    use crate::write::{Phase, Write, WriteId};

    #[test]
    fn edge_storage_error_preserves_fault_classification() {
        let error = edge_op_err(
            "link",
            EdgeOpError::Storage(redb::StorageError::DatabaseClosed),
        );
        assert!(matches!(
            error,
            ApplyError::Storage {
                fault: StorageFault::ReopenRequired(MetadataReopenCause::DatabaseClosed),
                ..
            }
        ));
    }

    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        (dir, db)
    }

    /// Insert an ACTIVE memory row owned by `(namespace, space)` so the LINK
    /// and UNLINK scope check admits it as an
    /// endpoint for a write in that same scope.
    fn seed_memory_in(
        db: &MetadataDb,
        id: MemoryId,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
    ) {
        let wtxn = db.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let row = MemoryMetadata::new_active(
                id,
                namespace,
                space,
                brain_core::SessionId(0),
                0,
                id.version(),
                None,
                brain_core::TrustTier::Observed,
                brain_core::MemoryKind::Episodic,
                [0u8; 16],
                0.5,
                0,
                0,
            );
            t.insert(&id.to_be_bytes(), row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// Seed a row in the system namespace — what the pre-existing
    /// space-axis tests exercise.
    fn seed_memory(db: &MetadataDb, id: MemoryId, space: brain_core::SpaceId) {
        seed_memory_in(db, id, brain_core::NamespaceId::SYSTEM, space);
    }

    fn tombstone_memory(db: &MetadataDb, id: MemoryId) {
        let wtxn = db.write_txn().unwrap();
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
        row.flags &= !brain_metadata::tables::memory::flags::ACTIVE;
        row.tombstoned_at_unix_nanos = Some(1);
        memories.insert(id.to_be_bytes(), row).unwrap();
        drop(memories);
        wtxn.commit().unwrap();
    }

    fn edge_index_counts(db: &MetadataDb) -> (usize, usize) {
        let rtxn = db.read_txn().unwrap();
        let forward = rtxn.open_table(EDGES_TABLE).unwrap();
        let reverse = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        (
            forward.iter().unwrap().count(),
            reverse.iter().unwrap().count(),
        )
    }

    fn empty_write() -> Write {
        Write::single(
            WriteId::new(),
            brain_core::SpaceId::default(),
            Phase::Link {
                from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
                to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
                kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                weight: 0.5,
                origin: 0,
                derived_by: 0,
                disambiguator: zero_disambiguator(),
                created_at_unix_nanos: 0,
            },
        )
    }

    #[test]
    fn link_rejects_invalid_weight_before_writing() {
        let (_dir, db) = open_db();
        let write = empty_write();
        let source = MemoryId::pack(0, 1, 0);
        let target = MemoryId::pack(0, 2, 0);
        seed_memory(&db, source, write.space_id);
        seed_memory(&db, target, write.space_id);

        let phase = Phase::Link {
            from: NodeRef::Memory(source),
            to: NodeRef::Memory(target),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: -0.5,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 0,
        };
        let wtxn = db.write_txn().unwrap();
        assert!(matches!(
            apply_link(&wtxn, &phase, &write),
            Err(ApplyError::InvalidRequest(_))
        ));
        assert!(wtxn.open_table(EDGES_TABLE).unwrap().is_empty().unwrap());
        assert!(wtxn
            .open_table(EDGES_REVERSE_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        let memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        for id in [source, target] {
            let row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
            assert_eq!(row.edges_out_count, 0);
            assert_eq!(row.edges_in_count, 0);
        }
    }

    #[test]
    fn link_writes_a_row_then_unlink_removes_it() {
        let (_dir, db) = open_db();
        let phase_link = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 1,
            derived_by: 2,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let phase_unlink = Phase::Unlink {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            disambiguator: zero_disambiguator(),
        };
        let write = empty_write();

        // Both endpoints must exist in the write's space for the LINK
        // apply tenant-wall to admit them.
        seed_memory(&db, MemoryId::pack(0, 1, 0), write.space_id);
        seed_memory(&db, MemoryId::pack(0, 2, 0), write.space_id);

        {
            let wtxn = db.write_txn().unwrap();
            let ack = apply_link(&wtxn, &phase_link, &write).unwrap();
            assert!(matches!(ack, PhaseAck::Linked));
            wtxn.commit().unwrap();
        }

        // Confirm the edge exists.
        {
            let rtxn = db.read_txn().unwrap();
            use brain_metadata::tables::edge::edge_get;
            let got = edge_get(
                &rtxn,
                NodeRef::Memory(MemoryId::pack(0, 1, 0)),
                EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                NodeRef::Memory(MemoryId::pack(0, 2, 0)),
                zero_disambiguator(),
            )
            .unwrap();
            assert!(got.is_some(), "edge must exist after link");
        }

        {
            let wtxn = db.write_txn().unwrap();
            let ack = apply_unlink(&wtxn, &phase_unlink, &write).unwrap();
            assert!(matches!(ack, PhaseAck::Unlinked));
            wtxn.commit().unwrap();
        }

        // Confirm the edge is gone.
        {
            let rtxn = db.read_txn().unwrap();
            use brain_metadata::tables::edge::edge_get;
            let got = edge_get(
                &rtxn,
                NodeRef::Memory(MemoryId::pack(0, 1, 0)),
                EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                NodeRef::Memory(MemoryId::pack(0, 2, 0)),
                zero_disambiguator(),
            )
            .unwrap();
            assert!(got.is_none(), "edge must be gone after unlink");
        }
    }

    #[test]
    fn link_rejects_mis_shape() {
        let (_dir, db) = open_db();
        let wtxn = db.write_txn().unwrap();
        let phase = Phase::Unlink {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            disambiguator: zero_disambiguator(),
        };
        let err = apply_link(&wtxn, &phase, &empty_write()).unwrap_err();
        assert!(matches!(err, ApplyError::PhaseMisShape(_)));
    }

    fn link_phase(src: MemoryId, tgt: MemoryId) -> Phase {
        Phase::Link {
            from: NodeRef::Memory(src),
            to: NodeRef::Memory(tgt),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.5,
            origin: 1,
            derived_by: 2,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1,
        }
    }

    fn edge_present(db: &MetadataDb, src: MemoryId, tgt: MemoryId) -> bool {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::tables::edge::edge_get(
            &rtxn,
            NodeRef::Memory(src),
            EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            NodeRef::Memory(tgt),
            zero_disambiguator(),
        )
        .unwrap()
        .is_some()
    }

    /// Tenant B linking two of tenant A's memories must NOT create an
    /// edge — the apply tenant-wall reads foreign endpoints as absent and
    /// no-ops (LINK leniency), so nothing is written to A's graph.
    #[test]
    fn link_apply_refuses_cross_tenant_endpoints() {
        let (_dir, db) = open_db();
        let space_a = brain_core::SpaceId::new();
        let space_b = brain_core::SpaceId::new();
        let a1 = MemoryId::pack(0, 1, 0);
        let a2 = MemoryId::pack(0, 2, 0);
        seed_memory(&db, a1, space_a);
        seed_memory(&db, a2, space_a);

        // A write scoped to tenant B links A's ids.
        let write_b = Write::single(WriteId::new(), space_b, link_phase(a1, a2));
        {
            let wtxn = db.write_txn().unwrap();
            let ack = apply_link(&wtxn, &link_phase(a1, a2), &write_b).unwrap();
            assert!(matches!(ack, PhaseAck::Linked)); // lenient no-op
            wtxn.commit().unwrap();
        }
        assert!(
            !edge_present(&db, a1, a2),
            "cross-tenant LINK must not create an edge in A's graph"
        );

        // Tenant A's own LINK of the same ids DOES create the edge.
        let write_a = Write::single(WriteId::new(), space_a, link_phase(a1, a2));
        {
            let wtxn = db.write_txn().unwrap();
            apply_link(&wtxn, &link_phase(a1, a2), &write_a).unwrap();
            wtxn.commit().unwrap();
        }
        assert!(
            edge_present(&db, a1, a2),
            "same-tenant LINK must create the edge"
        );
    }

    // -----------------------------------------------------------------
    // Tenant wall: LINK and UNLINK reach only edges whose memory endpoints
    // the write's own `(namespace, space)` owns.
    //
    // Each case differs from its owner in exactly one half of the scope, and
    // each case carries its OWN edge kind so a write that slipped through
    // cannot hide behind another case's edge — an upsert over the same key
    // would look like a no-op either way. The counters are asserted too,
    // because a wall placed after the mutation would leave them moved.
    // -----------------------------------------------------------------

    fn ns_a() -> brain_core::NamespaceId {
        brain_core::NamespaceId::from(5)
    }

    fn ns_b() -> brain_core::NamespaceId {
        brain_core::NamespaceId::from(7)
    }

    /// The all-zero space: a legitimate owner, not a wildcard.
    fn base_space() -> brain_core::SpaceId {
        brain_core::SpaceId::from(brain_metadata::tables::scope::SPACE_BASE)
    }

    fn real_space() -> brain_core::SpaceId {
        brain_core::SpaceId::from([0xA1_u8; 16])
    }

    fn write_in(
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        phase: Phase,
    ) -> Write {
        Write::single(WriteId::new(), space, phase).with_namespace(namespace)
    }

    fn link_of(src: MemoryId, tgt: MemoryId, kind: EdgeKind) -> Phase {
        Phase::Link {
            from: NodeRef::Memory(src),
            to: NodeRef::Memory(tgt),
            kind: EdgeKindRef::Builtin(kind),
            weight: 0.5,
            origin: 1,
            derived_by: 2,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1,
        }
    }

    fn unlink_of(src: MemoryId, tgt: MemoryId, kind: EdgeKind) -> Phase {
        Phase::Unlink {
            from: NodeRef::Memory(src),
            to: NodeRef::Memory(tgt),
            kind: EdgeKindRef::Builtin(kind),
            disambiguator: zero_disambiguator(),
        }
    }

    fn edge_of(db: &MetadataDb, src: MemoryId, tgt: MemoryId, kind: EdgeKind) -> bool {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::tables::edge::edge_get(
            &rtxn,
            NodeRef::Memory(src),
            EdgeKindRef::Builtin(kind),
            NodeRef::Memory(tgt),
            zero_disambiguator(),
        )
        .unwrap()
        .is_some()
    }

    fn counts(db: &MetadataDb, id: MemoryId) -> (u32, u32) {
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
        (row.edges_out_count, row.edges_in_count)
    }

    /// `(name, owner scope, caller scope, this case's edge kind)`.
    #[allow(clippy::type_complexity)]
    fn foreign_cases() -> Vec<(
        &'static str,
        (brain_core::NamespaceId, brain_core::SpaceId),
        (brain_core::NamespaceId, brain_core::SpaceId),
        EdgeKind,
    )> {
        vec![
            (
                "another namespace at the same base space",
                (ns_a(), base_space()),
                (ns_b(), base_space()),
                EdgeKind::Caused,
            ),
            (
                "another namespace at the same real space",
                (ns_a(), real_space()),
                (ns_b(), real_space()),
                EdgeKind::FollowedBy,
            ),
            (
                "the system namespace reaching tenant endpoints",
                (ns_a(), real_space()),
                (brain_core::NamespaceId::SYSTEM, real_space()),
                EdgeKind::DerivedFrom,
            ),
            (
                "a tenant reaching system-namespace endpoints",
                (brain_core::NamespaceId::SYSTEM, real_space()),
                (ns_a(), real_space()),
                EdgeKind::Supports,
            ),
            (
                "the base space reaching a real space in its own namespace",
                (ns_a(), real_space()),
                (ns_a(), base_space()),
                EdgeKind::References,
            ),
            (
                "a real space reaching the base space in its own namespace",
                (ns_a(), base_space()),
                (ns_a(), real_space()),
                EdgeKind::PartOf,
            ),
        ]
    }

    #[test]
    fn link_reaches_only_endpoints_the_write_owns() {
        for (name, owner, caller, kind) in foreign_cases() {
            let (_dir, db) = open_db();
            let src = MemoryId::pack(0, 1, 0);
            let tgt = MemoryId::pack(0, 2, 0);
            seed_memory_in(&db, src, owner.0, owner.1);
            seed_memory_in(&db, tgt, owner.0, owner.1);

            {
                let wtxn = db.write_txn().unwrap();
                let ack = apply_link(
                    &wtxn,
                    &link_of(src, tgt, kind),
                    &write_in(caller.0, caller.1, link_of(src, tgt, kind)),
                )
                .unwrap();
                assert!(matches!(ack, PhaseAck::Linked), "{name}: lenient no-op ack");
                wtxn.commit().unwrap();
            }
            assert!(
                !edge_of(&db, src, tgt, kind),
                "{name}: a refused LINK must not write into the owner's graph"
            );
            assert_eq!(
                (counts(&db, src), counts(&db, tgt)),
                ((0, 0), (0, 0)),
                "{name}: a refused LINK must not move the edge counters"
            );

            // The owner's own LINK of the very same edge DOES land, so the
            // refusal above is about ownership and not about the edge.
            {
                let wtxn = db.write_txn().unwrap();
                apply_link(
                    &wtxn,
                    &link_of(src, tgt, kind),
                    &write_in(owner.0, owner.1, link_of(src, tgt, kind)),
                )
                .unwrap();
                wtxn.commit().unwrap();
            }
            assert!(
                edge_of(&db, src, tgt, kind),
                "{name}: the owner's LINK must create the edge"
            );
            assert_eq!(
                (counts(&db, src), counts(&db, tgt)),
                ((1, 0), (0, 1)),
                "{name}: the owner's LINK must bump the counters"
            );
        }
    }

    #[test]
    fn unlink_reaches_only_endpoints_the_write_owns() {
        for (name, owner, caller, kind) in foreign_cases() {
            let (_dir, db) = open_db();
            let src = MemoryId::pack(0, 1, 0);
            let tgt = MemoryId::pack(0, 2, 0);
            seed_memory_in(&db, src, owner.0, owner.1);
            seed_memory_in(&db, tgt, owner.0, owner.1);
            {
                let wtxn = db.write_txn().unwrap();
                apply_link(
                    &wtxn,
                    &link_of(src, tgt, kind),
                    &write_in(owner.0, owner.1, link_of(src, tgt, kind)),
                )
                .unwrap();
                wtxn.commit().unwrap();
            }
            assert!(
                edge_of(&db, src, tgt, kind),
                "{name}: fixture edge must exist"
            );

            {
                let wtxn = db.write_txn().unwrap();
                let ack = apply_unlink(
                    &wtxn,
                    &unlink_of(src, tgt, kind),
                    &write_in(caller.0, caller.1, unlink_of(src, tgt, kind)),
                )
                .unwrap();
                assert!(
                    matches!(ack, PhaseAck::Unlinked),
                    "{name}: lenient no-op ack"
                );
                wtxn.commit().unwrap();
            }
            assert!(
                edge_of(&db, src, tgt, kind),
                "{name}: a refused UNLINK must leave the owner's edge standing"
            );
            assert_eq!(
                (counts(&db, src), counts(&db, tgt)),
                ((1, 0), (0, 1)),
                "{name}: a refused UNLINK must not move the edge counters"
            );

            {
                let wtxn = db.write_txn().unwrap();
                apply_unlink(
                    &wtxn,
                    &unlink_of(src, tgt, kind),
                    &write_in(owner.0, owner.1, unlink_of(src, tgt, kind)),
                )
                .unwrap();
                wtxn.commit().unwrap();
            }
            assert!(
                !edge_of(&db, src, tgt, kind),
                "{name}: the owner's UNLINK must remove the edge"
            );
            assert_eq!(
                (counts(&db, src), counts(&db, tgt)),
                ((0, 0), (0, 0)),
                "{name}: the owner's UNLINK must drop the counters"
            );
        }
    }

    /// One foreign endpoint is enough to refuse, whichever end it is — a
    /// wall that only looked at `from`, or only at `to`, would admit one of
    /// these four writes.
    #[test]
    fn link_and_unlink_refuse_a_single_foreign_endpoint() {
        for (axis, foreign_scope) in [
            ("namespace", (ns_b(), real_space())),
            ("space", (ns_a(), base_space())),
        ] {
            for (side, kinds) in [
                ("foreign source", (EdgeKind::Caused, EdgeKind::FollowedBy)),
                ("foreign target", (EdgeKind::Supports, EdgeKind::PartOf)),
            ] {
                let (_dir, db) = open_db();
                let caller_scope = (ns_a(), real_space());
                let mine = MemoryId::pack(0, 1, 0);
                let theirs = MemoryId::pack(0, 2, 0);
                seed_memory_in(&db, mine, caller_scope.0, caller_scope.1);
                seed_memory_in(&db, theirs, foreign_scope.0, foreign_scope.1);
                let (src, tgt) = if side == "foreign source" {
                    (theirs, mine)
                } else {
                    (mine, theirs)
                };
                let label = format!("{side} across {axis}");

                // LINK must not create the edge.
                {
                    let wtxn = db.write_txn().unwrap();
                    apply_link(
                        &wtxn,
                        &link_of(src, tgt, kinds.0),
                        &write_in(caller_scope.0, caller_scope.1, link_of(src, tgt, kinds.0)),
                    )
                    .unwrap();
                    wtxn.commit().unwrap();
                }
                assert!(
                    !edge_of(&db, src, tgt, kinds.0),
                    "{label}: LINK must not create an edge onto a foreign endpoint"
                );

                // UNLINK must not remove an edge the foreign owner holds.
                // Seed it through the foreign owner's own scope so both
                // endpoints are theirs for the setup write.
                seed_memory_in(&db, mine, foreign_scope.0, foreign_scope.1);
                {
                    let wtxn = db.write_txn().unwrap();
                    apply_link(
                        &wtxn,
                        &link_of(src, tgt, kinds.1),
                        &write_in(foreign_scope.0, foreign_scope.1, link_of(src, tgt, kinds.1)),
                    )
                    .unwrap();
                    wtxn.commit().unwrap();
                }
                assert!(edge_of(&db, src, tgt, kinds.1), "{label}: fixture edge");
                // Put `mine` back in the caller's scope so exactly one
                // endpoint is foreign to the UNLINK below.
                seed_memory_in(&db, mine, caller_scope.0, caller_scope.1);
                {
                    let wtxn = db.write_txn().unwrap();
                    apply_unlink(
                        &wtxn,
                        &unlink_of(src, tgt, kinds.1),
                        &write_in(caller_scope.0, caller_scope.1, unlink_of(src, tgt, kinds.1)),
                    )
                    .unwrap();
                    wtxn.commit().unwrap();
                }
                assert!(
                    edge_of(&db, src, tgt, kinds.1),
                    "{label}: UNLINK must not remove an edge with a foreign endpoint"
                );
            }
        }
    }

    /// A refused UNLINK answers exactly what an edge that was never created
    /// answers, so the ack cannot be used to probe another tenant's graph.
    #[test]
    fn a_refused_unlink_is_the_answer_an_absent_edge_gets() {
        let (_dir, db) = open_db();
        let src = MemoryId::pack(0, 1, 0);
        let tgt = MemoryId::pack(0, 2, 0);
        seed_memory_in(&db, src, ns_a(), base_space());
        seed_memory_in(&db, tgt, ns_a(), base_space());
        let owner = |p: Phase| write_in(ns_a(), base_space(), p);
        {
            let wtxn = db.write_txn().unwrap();
            apply_link(
                &wtxn,
                &link_of(src, tgt, EdgeKind::Caused),
                &owner(link_of(src, tgt, EdgeKind::Caused)),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let wtxn = db.write_txn().unwrap();
        let caller = |p: Phase| write_in(ns_b(), base_space(), p);
        let on_existing = apply_unlink(
            &wtxn,
            &unlink_of(src, tgt, EdgeKind::Caused),
            &caller(unlink_of(src, tgt, EdgeKind::Caused)),
        )
        .unwrap();
        let on_absent = apply_unlink(
            &wtxn,
            &unlink_of(src, tgt, EdgeKind::PartOf),
            &caller(unlink_of(src, tgt, EdgeKind::PartOf)),
        )
        .unwrap();
        assert_eq!(
            format!("{on_existing:?}"),
            format!("{on_absent:?}"),
            "UNLINK distinguishes another tenant's edge from an absent one"
        );
    }

    /// A LINK where only one endpoint is foreign is still a no-op — both
    /// endpoints must be in the caller's space.
    #[test]
    fn link_apply_refuses_one_foreign_endpoint() {
        let (_dir, db) = open_db();
        let space_a = brain_core::SpaceId::new();
        let space_b = brain_core::SpaceId::new();
        let a1 = MemoryId::pack(0, 1, 0);
        let b1 = MemoryId::pack(0, 9, 0);
        seed_memory(&db, a1, space_a);
        seed_memory(&db, b1, space_b);

        // B owns b1 but not a1; linking b1 -> a1 must no-op.
        let write_b = Write::single(WriteId::new(), space_b, link_phase(b1, a1));
        {
            let wtxn = db.write_txn().unwrap();
            apply_link(&wtxn, &link_phase(b1, a1), &write_b).unwrap();
            wtxn.commit().unwrap();
        }
        assert!(
            !edge_present(&db, b1, a1),
            "LINK with one foreign endpoint must not create an edge"
        );
    }

    #[test]
    fn link_apply_refuses_tombstoned_endpoint_without_writing_indexes() {
        let (_dir, db) = open_db();
        let source = MemoryId::pack(0, 1, 0);
        let target = MemoryId::pack(0, 2, 0);
        let write = empty_write();
        seed_memory(&db, source, write.space_id);
        seed_memory(&db, target, write.space_id);
        tombstone_memory(&db, target);

        let wtxn = db.write_txn().unwrap();
        let ack = apply_link(&wtxn, &link_of(source, target, EdgeKind::Caused), &write).unwrap();
        assert!(matches!(ack, PhaseAck::Linked));
        wtxn.commit().unwrap();

        assert_eq!(edge_index_counts(&db), (0, 0));
        assert_eq!(counts(&db, source), (0, 0));
        assert_eq!(counts(&db, target), (0, 0));
    }

    #[test]
    fn unlink_apply_refuses_tombstoned_endpoint_without_changing_indexes() {
        let (_dir, db) = open_db();
        let source = MemoryId::pack(0, 1, 0);
        let target = MemoryId::pack(0, 2, 0);
        let write = empty_write();
        seed_memory(&db, source, write.space_id);
        seed_memory(&db, target, write.space_id);

        {
            let wtxn = db.write_txn().unwrap();
            apply_link(&wtxn, &link_of(source, target, EdgeKind::Caused), &write).unwrap();
            wtxn.commit().unwrap();
        }
        assert_eq!(edge_index_counts(&db), (1, 1));
        tombstone_memory(&db, target);

        let wtxn = db.write_txn().unwrap();
        let ack =
            apply_unlink(&wtxn, &unlink_of(source, target, EdgeKind::Caused), &write).unwrap();
        assert!(matches!(ack, PhaseAck::Unlinked));
        wtxn.commit().unwrap();

        assert_eq!(edge_index_counts(&db), (1, 1));
        assert_eq!(counts(&db, source), (1, 0));
        assert_eq!(counts(&db, target), (0, 1));
    }
}
