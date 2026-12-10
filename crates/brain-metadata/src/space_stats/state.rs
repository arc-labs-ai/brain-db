use brain_protocol::ops::space_state::{
    Known, SpaceCounts, SpaceStateResponse, StoreClassBytes, UnknownReason,
};
use redb::{ReadTransaction, ReadableTable, ReadableTableMetadata, Value};

use super::{ControlState, SpaceStatsHeader};
use crate::tables::{
    entity::{EntityMetadata, ENTITIES_TABLE},
    memory::{MemoryMetadata, MEMORIES_TABLE},
    relation::{RelationMetadata, RELATION_METADATA_TABLE},
    scope::RowScope,
    session::SESSIONS_TABLE,
};

/// Read a generation's state from one committed records snapshot.
pub fn read_space_state(
    txn: &ReadTransaction,
    scope: RowScope,
) -> Result<SpaceStateResponse, redb::Error> {
    let attempt = match SpaceStatsHeader::read_scoped(txn, scope) {
        Ok(Some(header)) => match header.control().1 {
            ControlState::Ready { attempt } => attempt,
            ControlState::Rebuilding { attempt, .. } => {
                return Ok(unknown(UnknownReason::Rebuilding, attempt));
            }
            ControlState::Unavailable => return Ok(unknown(UnknownReason::Unavailable, 0)),
        },
        Ok(None) => return Ok(unknown(UnknownReason::Unavailable, 0)),
        Err(error) => {
            tracing::warn!(%error, "space stats header unavailable");
            return Ok(unknown(UnknownReason::Unavailable, 0));
        }
    };

    let mut counts = SpaceCounts {
        memories: 0,
        entities: 0,
        relations: 0,
        sessions: txn.open_table(SESSIONS_TABLE)?.len()?,
    };
    let mut bytes = StoreClassBytes {
        records: 0,
        vectors: 0,
        lexical: 0,
        graph: 0,
    };
    for row in txn.open_table(MEMORIES_TABLE)?.iter()? {
        let (_, row) = row?;
        let row = row.value();
        if row.is_active() {
            counts.memories += 1;
            bytes.records += MemoryMetadata::as_bytes(&row).len() as u64;
            bytes.vectors += (brain_core::VECTOR_DIM * size_of::<f32>()) as u64;
            bytes.lexical += u64::from(row.text_size);
        }
    }
    for row in txn.open_table(ENTITIES_TABLE)?.iter()? {
        let (_, row) = row?;
        let row = row.value();
        if !row.is_tombstoned() && !row.is_orphaned() && row.merged_into().is_none() {
            counts.entities += 1;
            bytes.graph += EntityMetadata::as_bytes(&row).len() as u64;
        }
    }
    for row in txn.open_table(RELATION_METADATA_TABLE)?.iter()? {
        let (_, row) = row?;
        let row = row.value();
        if row.is_current() && !row.is_tombstoned() {
            counts.relations += 1;
            bytes.graph += RelationMetadata::as_bytes(&row).len() as u64;
        }
    }
    Ok(SpaceStateResponse {
        counts: Known::Exact { value: counts },
        stored_bytes: Known::Exact { value: bytes },
        stats_epoch: attempt,
    })
}

fn unknown(reason: UnknownReason, stats_epoch: u64) -> SpaceStateResponse {
    SpaceStateResponse {
        counts: Known::Unknown { reason },
        stored_bytes: Known::Unknown { reason },
        stats_epoch,
    }
}
