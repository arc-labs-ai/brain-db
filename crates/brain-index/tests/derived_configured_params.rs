use brain_core::{EntityId, MemoryId, Slot, StatementId};
use brain_index::hype_hnsw::HypeQuestionId;
use brain_index::{
    hype_default_params, statement_question_default_params, EntityHnswError, EntityHnswIndex,
    EntityHnswParams, HypeHnswError, HypeHnswIndex, SnapshotError, StatementHnswError,
    StatementHnswIndex, StatementHnswParams, StatementQuestionHnswError,
    StatementQuestionHnswIndex, VECTOR_DIM,
};

const SNAPSHOT: &str = "derived";
const SHARD: [u8; 16] = [1; 16];
const DIGEST: [u8; 32] = [2; 32];
const LSN: u64 = 42;

fn vector_at(coordinate: usize) -> [f32; VECTOR_DIM] {
    let mut vector = [0.0; VECTOR_DIM];
    vector[coordinate] = 1.0;
    vector
}

#[test]
fn entity_snapshot_uses_configured_query_settings() {
    let dir = tempfile::tempdir().unwrap();
    let params = EntityHnswParams::default();
    let mut index = EntityHnswIndex::new(params).unwrap();
    let ids = std::array::from_fn::<_, 3, _>(|coordinate| {
        let id = EntityId::new();
        let vector = vector_at(coordinate);
        index.insert(id, &vector).unwrap();
        id
    });
    assert!(index
        .save_snapshot(dir.path(), SNAPSHOT, LSN, SHARD, &DIGEST)
        .unwrap());

    let mut configured = params;
    configured.ef_search += 1;
    configured.ef_search_max += 1;
    let (loaded, lsn) =
        EntityHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST).unwrap();
    assert_eq!(lsn, LSN);
    assert_eq!(loaded.params().ef_search, configured.ef_search);
    assert_eq!(loaded.params().ef_search_max, configured.ef_search_max);
    let id = ids[0];
    assert_eq!(loaded.search(&vector_at(0), 1).unwrap(), vec![(id, 1.0)]);

    configured.m += 1;
    assert!(matches!(
        EntityHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST),
        Err(EntityHnswError::Snapshot(SnapshotError::ParamsMismatch {
            snapshot_m,
            configured_m,
            ..
        })) if snapshot_m as usize == params.m && configured_m as usize == configured.m
    ));
}

#[test]
fn statement_snapshot_uses_configured_query_settings() {
    let dir = tempfile::tempdir().unwrap();
    let params = StatementHnswParams::default();
    let mut index = StatementHnswIndex::new(params).unwrap();
    let ids = std::array::from_fn::<_, 3, _>(|coordinate| {
        let id = StatementId::new();
        let vector = vector_at(coordinate);
        index.insert(id, &vector).unwrap();
        id
    });
    assert!(index
        .save_snapshot(dir.path(), SNAPSHOT, LSN, SHARD, &DIGEST)
        .unwrap());

    let mut configured = params;
    configured.ef_search += 1;
    configured.ef_search_max += 1;
    let (loaded, lsn) =
        StatementHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST)
            .unwrap();
    assert_eq!(lsn, LSN);
    assert_eq!(loaded.params().ef_search, configured.ef_search);
    assert_eq!(loaded.params().ef_search_max, configured.ef_search_max);
    let id = ids[0];
    assert_eq!(loaded.search(&vector_at(0), 1).unwrap(), vec![(id, 1.0)]);

    configured.m += 1;
    assert!(matches!(
        StatementHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST),
        Err(StatementHnswError::Snapshot(SnapshotError::ParamsMismatch {
            snapshot_m,
            configured_m,
            ..
        })) if snapshot_m as usize == params.m && configured_m as usize == configured.m
    ));
}

#[test]
fn statement_question_snapshot_uses_configured_query_settings() {
    let dir = tempfile::tempdir().unwrap();
    let params = statement_question_default_params();
    let mut index = StatementQuestionHnswIndex::new(params).unwrap();
    let ids = std::array::from_fn::<_, 3, _>(|coordinate| {
        let id = StatementId::new();
        let vector = vector_at(coordinate);
        index.insert(id, Slot::Object, &vector);
        id
    });
    assert!(index
        .save_snapshot(dir.path(), SNAPSHOT, LSN, SHARD, &DIGEST)
        .unwrap());

    let mut configured = params;
    configured.ef_search += 1;
    configured.ef_search_max += 1;
    let (loaded, lsn) =
        StatementQuestionHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST)
            .unwrap();
    assert_eq!(lsn, LSN);
    assert_eq!(loaded.params().ef_search, configured.ef_search);
    assert_eq!(loaded.params().ef_search_max, configured.ef_search_max);
    let id = ids[0];
    assert_eq!(
        loaded.search(&vector_at(0), 1).unwrap(),
        vec![(id, Slot::Object, 1.0)]
    );

    configured.m += 1;
    assert!(matches!(
        StatementQuestionHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST),
        Err(StatementQuestionHnswError::Snapshot(SnapshotError::ParamsMismatch {
            snapshot_m,
            configured_m,
            ..
        })) if snapshot_m as usize == params.m && configured_m as usize == configured.m
    ));
}

#[test]
fn hype_snapshot_uses_configured_query_settings() {
    let dir = tempfile::tempdir().unwrap();
    let params = hype_default_params();
    let mut index = HypeHnswIndex::new(params).unwrap();
    let ids = std::array::from_fn::<_, 3, _>(|coordinate| {
        let id = HypeQuestionId::new(MemoryId::pack(1, coordinate as u64 + 1, 1), 1, 0);
        let vector = vector_at(coordinate);
        index.insert(id, &vector);
        id
    });
    assert!(index
        .save_snapshot(dir.path(), SNAPSHOT, LSN, SHARD, &DIGEST)
        .unwrap());

    let mut configured = params;
    configured.ef_search += 1;
    configured.ef_search_max += 1;
    let (loaded, lsn) =
        HypeHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST).unwrap();
    assert_eq!(lsn, LSN);
    assert_eq!(loaded.params().ef_search, configured.ef_search);
    assert_eq!(loaded.params().ef_search_max, configured.ef_search_max);
    let id = ids[0];
    assert_eq!(
        loaded.search(&vector_at(0), 1, |_| Some(1)).unwrap(),
        vec![(id, 1.0)]
    );

    configured.m += 1;
    assert!(matches!(
        HypeHnswIndex::load_snapshot(dir.path(), SNAPSHOT, SHARD, configured, &DIGEST),
        Err(HypeHnswError::Snapshot(SnapshotError::ParamsMismatch {
            snapshot_m,
            configured_m,
            ..
        })) if snapshot_m as usize == params.m && configured_m as usize == configured.m
    ));
}
