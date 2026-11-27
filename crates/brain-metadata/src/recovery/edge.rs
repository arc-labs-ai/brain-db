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
//! a pair of memories only when that scope owns every memory endpoint named:
//! a record reaching into another tenant's memory neither creates an edge
//! over it nor removes one from it. An endpoint with no row in the store is
//! not another tenant's, so a record naming one replays as it always has.
//!
//! Entity and statement endpoints carry no by-id wall here. They are minted
//! only by scoped extractor and typed-graph writes, which is the same
//! reason the live apply path walls memory endpoints alone.

use brain_core::{MemoryId, NodeRef};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{LinkPayload, UnlinkPayload};
use redb::{ReadableTable, WriteTransaction};

use crate::db::MetadataDb;
use crate::tables::edge::{self, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;

use super::{names_another_tenants_row, transient};

impl MetadataDb {
    pub(super) fn apply_link(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &LinkPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let record = RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id));
            if names_another_tenants_memory(&wtxn, p.source, p.target, record)? {
                // A link reaching into another tenant's memory is one the
                // write path refused by treating the endpoint as absent.
                // Replay refuses it the same way: no edge is created.
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    source = ?p.source,
                    target = ?p.target,
                    edge_kind = ?p.edge_kind,
                    space_id = ?p.space_id,
                    namespace_id = p.namespace_id.raw(),
                    refusal = "edge endpoint belongs to another tenant",
                    "replayed link refused at write time; skipping",
                );
            } else {
                let data = EdgeData::new(
                    p.weight,
                    p.origin as u8,
                    edge::derived_by::CLIENT,
                    timestamp_ns,
                );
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

            // No RequestId in LinkPayload, so no idempotency entry.
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    pub(super) fn apply_unlink(
        &self,
        lsn: u64,
        _timestamp_ns: u64,
        p: &UnlinkPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let record = RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id));
            if names_another_tenants_memory(&wtxn, p.source, p.target, record)? {
                // An unlink reaching into another tenant's memory leaves
                // that tenant's edge in place.
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    source = ?p.source,
                    target = ?p.target,
                    edge_kind = ?p.edge_kind,
                    space_id = ?p.space_id,
                    namespace_id = p.namespace_id.raw(),
                    refusal = "edge endpoint belongs to another tenant",
                    "replayed unlink refused at write time; skipping",
                );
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
/// an absent memory is not another tenant's, and the edge paths have always
/// replayed a record naming one.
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
