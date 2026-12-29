use brain_core::MemoryKind;
use brain_protocol::ops::space::ExtractionMode;
use brain_protocol::ops::space_state::{
    Count, Known, MemoryKindCounts, SpaceCounts, SpaceStateResponse, StoreClassBytes, UnknownReason,
};
use redb::{ReadTransaction, ReadableTable};

use super::{
    ControlState, DerivedReadiness, RedbSpaceStats, SpaceStatsError, SpaceStatsHeader, StatsAnswer,
    StatsDimension, StatsProvider,
};
use crate::cascade::ForgetGrace;
use crate::tables::scope::RowScope;
use crate::tables::space::{space_key, SPACES_TABLE};
use crate::PublishedSpaceRecords;

/// Read a generation's state from one committed records snapshot.
pub fn read_space_state(
    txn: &ReadTransaction,
    scope: RowScope,
    now_unix_nanos: u64,
    forget_grace: ForgetGrace,
) -> Result<SpaceStateResponse, SpaceStatsError> {
    let spaces = txn.open_table(SPACES_TABLE)?;
    let key = space_key(scope.namespace_id, scope.space_id_bytes);
    let extraction = spaces
        .get(key)?
        .ok_or_else(|| {
            redb::StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "space metadata missing from records snapshot",
            ))
        })?
        .value()
        .extraction;

    let header = match SpaceStatsHeader::read_scoped(txn, scope) {
        Ok(header) => header,
        Err(error) => {
            tracing::warn!(%error, "space stats header unavailable");
            return Ok(unknown(UnknownReason::Unavailable, 0, extraction));
        }
    };
    let control = header.map_or(ControlState::Unavailable, |header| header.control().1);
    let attempt = match control {
        ControlState::Ready { attempt } | ControlState::Rebuilding { attempt, .. } => attempt,
        ControlState::Unavailable => 0,
    };

    let generation = match PublishedSpaceRecords::read_snapshot_owner(txn) {
        Ok(Some(owner)) if owner.space() == scope.space() => owner.generation(),
        Ok(_) => return Ok(unknown(UnknownReason::Unavailable, attempt, extraction)),
        Err(error) => {
            tracing::warn!(%error, "space stats owner unavailable");
            return Ok(unknown(UnknownReason::Unavailable, attempt, extraction));
        }
    };
    let stats = RedbSpaceStats::new(txn, scope);
    match stats.derived_readiness(generation) {
        Ok(DerivedReadiness::Published { .. }) => {}
        Ok(DerivedReadiness::Unpublished) => {
            return Ok(unknown(UnknownReason::Rebuilding, attempt, extraction));
        }
        Err(error) => {
            tracing::warn!(%error, "space stats derivation unavailable");
            return Ok(unknown(UnknownReason::Unavailable, attempt, extraction));
        }
    }

    let header = match (control, header) {
        (ControlState::Ready { .. }, Some(header)) => header,
        (ControlState::Rebuilding { .. }, _) => {
            return Ok(unknown(UnknownReason::Rebuilding, attempt, extraction));
        }
        _ => return Ok(unknown(UnknownReason::Unavailable, attempt, extraction)),
    };

    let census = header.memory_census();
    let graph = header.graph_census();
    let exact = |value| Count::Exact { value };
    let counts = SpaceCounts {
        memories: exact(census.rows),
        entities: exact(graph.entities()),
        relations: exact(graph.relations()),
        sessions: exact(header.sessions()),
        statements: exact(graph.statements()),
        forgotten: count(stats.restorable_forgotten(now_unix_nanos, forget_grace.as_nanos())?),
    };
    let kind = |kind: MemoryKind| {
        stats
            .cardinality(StatsDimension::Kind(kind as u8))
            .map(count)
    };
    let by_kind = MemoryKindCounts {
        episodic: kind(MemoryKind::Episodic)?,
        semantic: kind(MemoryKind::Semantic)?,
        consolidated: kind(MemoryKind::Consolidated)?,
    };
    let bytes = StoreClassBytes {
        records: census.records,
        vectors: header.vector_bytes(),
        lexical: census.lexical,
        graph: graph.bytes(),
    };
    Ok(SpaceStateResponse {
        counts: Known::Exact { value: counts },
        by_kind: Known::Exact { value: by_kind },
        stored_bytes: Known::Exact { value: bytes },
        stats_epoch: attempt,
        extraction,
    })
}

fn count(answer: StatsAnswer<u64>) -> Count {
    match answer {
        StatsAnswer::Exact(value) => Count::Exact { value },
        StatsAnswer::Unindexed => Count::Unindexed,
    }
}

fn unknown(
    reason: UnknownReason,
    stats_epoch: u64,
    extraction: ExtractionMode,
) -> SpaceStateResponse {
    SpaceStateResponse {
        counts: Known::Unknown { reason },
        by_kind: Known::Unknown { reason },
        stored_bytes: Known::Unknown { reason },
        stats_epoch,
        extraction,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use brain_core::SpaceId;
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use redb::{Database, ReadableDatabase};

    use super::super::fixtures::{row, NAMESPACE, SPACE};
    use super::super::header::StatsBank;
    use super::super::store::write_control;
    use super::super::{
        publish_derived_readiness, record_transition, StatsBudget, StatsFacet, StatsImage,
        SPACE_STATS_TABLE,
    };
    use super::*;
    use crate::db::SPACE_RECORDS_OWNER_TABLE;
    use crate::tables::space::SpaceMetadata;

    #[test]
    fn memories_state_derived_facets_unpublished() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(NAMESPACE, SPACE);
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from(SPACE),
            uuid::Uuid::from_bytes([2; 16]),
        )
        .unwrap();
        let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
        let write = db.begin_write().unwrap();
        crate::tables::materialize_all_tables(&write).unwrap();
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(identity.namespace().as_bytes());
        owner[16..32].copy_from_slice(identity.space().0.as_bytes());
        owner[32..48].copy_from_slice(identity.generation().as_bytes());
        write
            .open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        write
            .open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(NAMESPACE, SPACE),
                &SpaceMetadata::new(0, "space".into(), None)
                    .with_extraction(ExtractionMode::Disabled),
            )
            .unwrap();
        write_control(
            &mut write.open_table(SPACE_STATS_TABLE).unwrap(),
            scope,
            SpaceStatsHeader::ready(StatsBank::A),
        )
        .unwrap();
        let budget = StatsBudget::PER_SPACE;
        for slot in 1..=10 {
            let memory = row(slot, MemoryKind::Episodic as u8, 0, 5, slot != 10);
            record_transition(&write, &budget, None, Some(StatsImage::of(&memory))).unwrap();
        }
        write.commit().unwrap();

        let before = db.begin_read().unwrap();
        let reason = UnknownReason::Rebuilding;
        let rebuilding = SpaceStateResponse {
            counts: Known::Unknown { reason },
            by_kind: Known::Unknown { reason },
            stored_bytes: Known::Unknown { reason },
            stats_epoch: 0,
            extraction: ExtractionMode::Disabled,
        };
        assert_eq!(
            read_space_state(&before, scope, 15, grace).unwrap(),
            rebuilding
        );

        let write = db.begin_write().unwrap();
        publish_derived_readiness(&write, scope, identity, 0).unwrap();
        assert_eq!(
            read_space_state(&db.begin_read().unwrap(), scope, 15, grace).unwrap(),
            rebuilding
        );
        write.commit().unwrap();
        assert_eq!(
            read_space_state(&before, scope, 15, grace).unwrap(),
            rebuilding
        );

        let published = db.begin_read().unwrap();
        for (now, forgotten) in [(15, 1), (16, 0)] {
            let response = read_space_state(&published, scope, now, grace).unwrap();
            assert_eq!(response.extraction, ExtractionMode::Disabled);
            assert!(matches!(response.counts, Known::Exact { value }
                if value.forgotten == (Count::Exact { value: forgotten })
                    && value.statements == (Count::Exact { value: 0 })));
            assert_eq!(
                response.by_kind,
                Known::Exact {
                    value: MemoryKindCounts {
                        episodic: Count::Exact { value: 9 },
                        semantic: Count::Exact { value: 0 },
                        consolidated: Count::Exact { value: 0 },
                    },
                }
            );
        }

        let mut header = SpaceStatsHeader::read_scoped(&published, scope)
            .unwrap()
            .unwrap();
        header.saturate(StatsFacet::Restorable);
        let write = db.begin_write().unwrap();
        write_control(
            &mut write.open_table(SPACE_STATS_TABLE).unwrap(),
            scope,
            header,
        )
        .unwrap();
        write.commit().unwrap();
        let saturated = read_space_state(&db.begin_read().unwrap(), scope, 15, grace).unwrap();
        let exact = read_space_state(&published, scope, 15, grace).unwrap();
        assert!(matches!(saturated.counts, Known::Exact { value }
            if value.forgotten == Count::Unindexed && value.memories == (Count::Exact { value: 9 })));
        assert_eq!(saturated.by_kind, exact.by_kind);
        assert_eq!(saturated.stored_bytes, exact.stored_bytes);

        let write = db.begin_write().unwrap();
        write
            .open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .remove("generation")
            .unwrap();
        write.commit().unwrap();
        let unavailable = read_space_state(&db.begin_read().unwrap(), scope, 15, grace).unwrap();
        assert_eq!(
            unavailable.counts,
            Known::Unknown {
                reason: UnknownReason::Unavailable
            }
        );
        assert_eq!(unavailable.extraction, ExtractionMode::Disabled);

        let write = db.begin_write().unwrap();
        write
            .open_table(SPACES_TABLE)
            .unwrap()
            .remove(space_key(NAMESPACE, SPACE))
            .unwrap();
        write.commit().unwrap();
        assert!(matches!(
            read_space_state(&db.begin_read().unwrap(), scope, 15, grace),
            Err(SpaceStatsError::Storage(redb::StorageError::Io(error)))
                if error.kind() == std::io::ErrorKind::NotFound
        ));
    }
}
