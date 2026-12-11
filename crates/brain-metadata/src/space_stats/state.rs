use brain_protocol::ops::space_state::{
    Known, SpaceCounts, SpaceStateResponse, StoreClassBytes, UnknownReason,
};
use redb::ReadTransaction;

use super::{ControlState, SpaceStatsHeader};
use crate::tables::scope::RowScope;

/// Read a generation's state from one committed records snapshot.
pub fn read_space_state(
    txn: &ReadTransaction,
    scope: RowScope,
) -> Result<SpaceStateResponse, redb::Error> {
    let (attempt, header) = match SpaceStatsHeader::read_scoped(txn, scope) {
        Ok(Some(header)) => match header.control().1 {
            ControlState::Ready { attempt } => (attempt, header),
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

    let census = header.memory_census();
    let graph = header.graph_census();
    let counts = SpaceCounts {
        memories: census.rows,
        entities: graph.entities(),
        relations: graph.relations(),
        sessions: header.sessions(),
    };
    let bytes = StoreClassBytes {
        records: census.records,
        vectors: header.vector_bytes(),
        lexical: census.lexical,
        graph: graph.bytes(),
    };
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
