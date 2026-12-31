use brain_metadata::tables::memory::space_timeline_key;
use brain_metadata::RowScope;
use brain_protocol::{MemoryKindWire, MemoryListDirWire, MemoryListRequest, MemoryListSortWire};

use super::{decode_cursor, encode_cursor, filter_signature, CURSOR_LEN};
use crate::error::OpError;

const SCOPE_A: RowScope = RowScope {
    namespace_id: 7,
    space_id_bytes: [0xA1; 16],
};
const SCOPE_B: RowScope = RowScope {
    namespace_id: 7,
    space_id_bytes: [0xB2; 16],
};

fn request() -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: 2,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state: Default::default(),
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: None,
    }
}

fn key_in(scope: RowScope) -> [u8; super::SPACE_TIMELINE_KEY_LEN] {
    space_timeline_key(
        scope.namespace_id,
        scope.space_id_bytes,
        1_700_000_000_000_000_000,
        0,
        [0x5C; 16],
    )
}

fn minted(scope: RowScope, req: &MemoryListRequest) -> Vec<u8> {
    encode_cursor(req, &filter_signature(req), &key_in(scope))
}

fn opened(
    cursor: &[u8],
    scope: RowScope,
    req: &MemoryListRequest,
) -> Result<[u8; super::SPACE_TIMELINE_KEY_LEN], OpError> {
    decode_cursor(cursor, scope, req, &filter_signature(req))
}

fn refusal(result: Result<[u8; super::SPACE_TIMELINE_KEY_LEN], OpError>) -> String {
    match result {
        Err(OpError::InvalidRequest(message)) => message,
        other => panic!("expected an InvalidRequest refusal, got {other:?}"),
    }
}

#[test]
fn memory_list_cursor_round_trips() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    assert_eq!(cursor.len(), CURSOR_LEN);
    assert_eq!(opened(&cursor, SCOPE_A, &req).unwrap(), key_in(SCOPE_A));

    // The page size is not part of the result set.
    let mut wider = req.clone();
    wider.limit = 50;
    assert_eq!(opened(&cursor, SCOPE_A, &wider).unwrap(), key_in(SCOPE_A));
}

#[test]
fn memory_list_cursor_refuses_every_flipped_byte() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    for index in 0..cursor.len() {
        let mut altered = cursor.clone();
        altered[index] ^= 0x01;
        assert_eq!(
            refusal(opened(&altered, SCOPE_A, &req)),
            "malformed cursor",
            "byte {index} was flipped"
        );
    }
}

#[test]
fn memory_list_cursor_refuses_a_flipped_position_byte() {
    let req = request();
    let mut cursor = minted(SCOPE_A, &req);
    // The last byte of the timeline key belongs to the session ID.
    let position = super::CURSOR_BODY_LEN - 1;
    cursor[position] ^= 0x80;
    assert_eq!(refusal(opened(&cursor, SCOPE_A, &req)), "malformed cursor");
}

#[test]
fn memory_list_cursor_refuses_another_scope() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    assert_eq!(
        refusal(opened(&cursor, SCOPE_B, &req)),
        "cursor does not belong to the caller's tenant"
    );

    let other_namespace = RowScope {
        namespace_id: SCOPE_A.namespace_id + 1,
        space_id_bytes: SCOPE_A.space_id_bytes,
    };
    assert_eq!(
        refusal(opened(&cursor, other_namespace, &req)),
        "cursor does not belong to the caller's tenant"
    );
}

#[test]
fn memory_list_cursor_is_stale_after_a_direction_or_filter_change() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);

    let mut changed = Vec::new();
    let mut asc = req.clone();
    asc.dir = MemoryListDirWire::Asc;
    changed.push(asc);
    let mut lifecycle = req.clone();
    lifecycle.state = brain_protocol::MemoryListStateWire::Forgotten;
    changed.push(lifecycle);
    let mut kinds = req.clone();
    kinds.kinds = vec![MemoryKindWire::Episodic];
    changed.push(kinds);
    let mut ranged = req.clone();
    ranged.ingested_from = Some(1);
    changed.push(ranged);
    let mut pipeline = req.clone();
    pipeline.pipeline = Some(brain_protocol::MemoryListPipelineWire::Failed);
    changed.push(pipeline);

    for changed_req in changed {
        let error = opened(&cursor, SCOPE_A, &changed_req).unwrap_err();
        assert!(
            matches!(&error, OpError::InvalidField { field, reason, .. }
                if field == "cursor" && reason.starts_with("stale_cursor")),
            "{changed_req:?} refused with {error:?}"
        );
    }
}

#[test]
fn memory_list_cursor_refuses_malformed_bytes() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    for bad in [
        Vec::new(),
        vec![0xFF],
        cursor[..cursor.len() - 1].to_vec(),
        [cursor.as_slice(), &[0]].concat(),
        vec![0xA5; cursor.len()],
    ] {
        assert_eq!(refusal(opened(&bad, SCOPE_A, &req)), "malformed cursor");
    }
}

fn list_fixture(
    saturate_sessions: bool,
    forgotten_at: Option<u64>,
    mixed_kinds: bool,
) -> (redb::Database, super::SpaceIdentity) {
    use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier};
    use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
    use brain_metadata::space_stats::{
        initialize_empty_derived_stats, record_transition, StatsBudget, StatsImage,
    };
    use brain_metadata::tables::memory::{
        flags, MemoryMetadata, MemoryVersion, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    };
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::{RecordStamp, VersionWriter};
    use std::num::{NonZeroU32, NonZeroU64};

    let db = redb::Database::builder()
        .create_with_backend(redb::backends::InMemoryBackend::new())
        .unwrap();
    let generation = super::SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes([1; 16]),
        SCOPE_A.space(),
        uuid::Uuid::from_bytes([2; 16]),
    )
    .unwrap();
    let txn = db.begin_write().unwrap();
    brain_metadata::tables::materialize_all_tables(&txn).unwrap();
    let mut owner = [0; 64];
    owner[..16].copy_from_slice(generation.namespace().as_bytes());
    owner[16..32].copy_from_slice(generation.space().0.as_bytes());
    owner[32..48].copy_from_slice(generation.generation().as_bytes());
    txn.open_table(SPACE_RECORDS_OWNER_TABLE)
        .unwrap()
        .insert("generation", owner.as_slice())
        .unwrap();
    let mut space = SpaceMetadata::new(0, "list".into(), None);
    let last_slot = if forgotten_at.is_some() {
        20
    } else if mixed_kinds {
        12
    } else {
        10
    };
    space.memory_count = if forgotten_at.is_some() {
        16
    } else {
        last_slot
    };
    space.tombstone_count = if forgotten_at.is_some() { 4 } else { 0 };
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(SCOPE_A.namespace_id, SCOPE_A.space_id_bytes),
            &space,
        )
        .unwrap();
    initialize_empty_derived_stats(&txn, SCOPE_A, generation).unwrap();
    brain_metadata::initialize_settlement(&txn).unwrap();
    let budget = if saturate_sessions {
        StatsBudget::new(NonZeroU64::new(1 << 20).unwrap(), NonZeroU32::MIN)
    } else {
        StatsBudget::PER_SPACE
    };
    let make_row = |slot: u64| {
        let (session, created) = if forgotten_at.is_some() {
            (21 - slot, slot / 3)
        } else {
            (slot, slot)
        };
        MemoryMetadata::new_active(
            MemoryId::pack(SCOPE_A.namespace_id, slot, 1),
            SCOPE_A.namespace(),
            SCOPE_A.space(),
            SessionId(session),
            slot,
            1,
            None,
            TrustTier::Observed,
            if mixed_kinds && slot > 6 {
                MemoryKind::Semantic
            } else {
                MemoryKind::Episodic
            },
            [0; 16],
            0.5,
            0,
            created,
        )
    };
    let mut rows: Vec<_> = (1..=last_slot).map(make_row).collect();
    if let Some(at) = forgotten_at {
        let (originals, replacements) = rows.split_at_mut(12);
        for (original, replacement) in originals[8..].iter_mut().zip(&mut replacements[..4]) {
            assert!(original.link_replacement(replacement));
        }
        for row in &mut replacements[4..] {
            row.set_flag(flags::ACTIVE, false);
            row.tombstoned_at_unix_nanos = Some(at);
        }
        replacements[7].tombstoned_at_unix_nanos = Some(0);
    }
    if mixed_kinds {
        let (originals, replacements) = rows.split_at_mut(3);
        for (original, replacement) in originals.iter_mut().zip(replacements) {
            assert!(original.link_replacement(replacement));
        }
    }
    let stamp = RecordStamp::new(forgotten_at.unwrap_or(1), 1, 0);
    let mut writer = VersionWriter::open(&txn, SCOPE_A).unwrap();
    for row in rows {
        let key = space_timeline_key(
            SCOPE_A.namespace_id,
            SCOPE_A.space_id_bytes,
            row.ingested_at,
            row.session_id,
            row.memory_id_bytes,
        );
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(row.memory_id_bytes, &row)
            .unwrap();
        if row.is_active() {
            txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                .unwrap()
                .insert(key.as_slice(), ())
                .unwrap();
        }
        record_transition(&txn, &budget, None, Some(StatsImage::of(&row))).unwrap();
        MemoryVersion::publish(&mut writer, stamp, &row).unwrap();
    }
    drop(writer);
    txn.commit().unwrap();
    (db, generation)
}

#[test]
fn memories_list_totals_match_recount_and_hide_saturation() {
    use super::{memory_list_in, MemoryListTotalWire};
    use redb::ReadableDatabase;

    let (db, generation) = list_fixture(true, None, false);
    let txn = db.begin_read().unwrap();
    let keys = brain_metadata::InMemoryEntityKeys::new([8; 32]);
    let mut req = request();
    req.limit = 50;
    let all = memory_list_in(&txn, SCOPE_A, generation, &keys, req.clone(), |_| Ok(None)).unwrap();
    assert_eq!(all.items.len(), 10);
    assert_eq!(all.total, MemoryListTotalWire::Exact { value: 10 });

    req.kinds = vec![MemoryKindWire::Episodic];
    let kind = memory_list_in(&txn, SCOPE_A, generation, &keys, req.clone(), |_| Ok(None)).unwrap();
    assert_eq!(kind.items.len(), 10);
    assert_eq!(kind.total, MemoryListTotalWire::Exact { value: 10 });

    req.session = Some(1);
    let session = memory_list_in(&txn, SCOPE_A, generation, &keys, req, |_| Ok(None)).unwrap();
    assert_eq!(session.items.len(), 1);
    assert_eq!(session.total, MemoryListTotalWire::Unknown);
}

#[test]
fn memories_list_kind_total_counts_current_population() {
    use redb::{ReadableDatabase, TableDefinition};

    use super::{memory_list_in, MemoryListStateWire, MemoryListTotalWire};

    let (db, generation) = list_fixture(false, None, true);
    let keys = brain_metadata::InMemoryEntityKeys::new([8; 32]);
    let mut req = request();
    req.limit = 50;
    {
        let txn = db.begin_read().unwrap();
        for (state, populations) in [
            (MemoryListStateWire::Current, [3, 6, 9]),
            (MemoryListStateWire::Superseded, [3, 0, 3]),
        ] {
            req.state = state;
            for (kinds, expected) in [
                vec![MemoryKindWire::Episodic],
                vec![MemoryKindWire::Semantic],
                vec![MemoryKindWire::Episodic, MemoryKindWire::Semantic],
            ]
            .into_iter()
            .zip(populations)
            {
                req.kinds = kinds;
                let page =
                    memory_list_in(&txn, SCOPE_A, generation, &keys, req.clone(), |_| Ok(None))
                        .unwrap();
                assert!(page.next_cursor.is_empty());
                assert_eq!(page.items.len(), expected);
                assert_eq!(
                    page.total,
                    MemoryListTotalWire::Exact {
                        value: page.items.len() as u64
                    }
                );
            }
        }
    }

    const LIFECYCLE_COUNTS: TableDefinition<[u8; 21], u64> =
        TableDefinition::new("memory_lifecycle_counts");
    let mut key = [0; 21];
    key[..4].copy_from_slice(&SCOPE_A.namespace_id.to_be_bytes());
    key[4..20].copy_from_slice(&SCOPE_A.space_id_bytes);
    key[20] = 3; // Superseded episodic count.
    let write = db.begin_write().unwrap();
    let previous = write
        .open_table(LIFECYCLE_COUNTS)
        .unwrap()
        .insert(key, 7)
        .unwrap()
        .unwrap()
        .value();
    assert_eq!(previous, 3);
    write.commit().unwrap();

    let txn = db.begin_read().unwrap();
    req.state = MemoryListStateWire::Current;
    req.kinds = vec![MemoryKindWire::Episodic, MemoryKindWire::Semantic];
    let err = memory_list_in(&txn, SCOPE_A, generation, &keys, req, |_| Ok(None)).unwrap_err();
    assert!(matches!(err, OpError::Internal(message)
        if message == "memory list: superseded kind count exceeds active kind count"));
}

#[test]
fn memories_list_derived_filters_unpublished() {
    use super::{memory_list_in, MemoryListPipelineWire, MemoryListTotalWire};
    use redb::ReadableDatabase;

    let (db, published) = list_fixture(false, None, false);
    let unpublished = super::SpaceIdentity::new(
        published.namespace(),
        published.space(),
        uuid::Uuid::from_bytes([3; 16]),
    )
    .unwrap();
    let txn = db.begin_read().unwrap();
    let keys = brain_metadata::InMemoryEntityKeys::new([8; 32]);
    let mut req = request();
    req.kinds = vec![MemoryKindWire::Episodic];
    let page =
        memory_list_in(&txn, SCOPE_A, unpublished, &keys, req.clone(), |_| Ok(None)).unwrap();
    assert_eq!(page.items.len(), 2);
    assert_eq!(page.total, MemoryListTotalWire::Unknown);

    req.pipeline = Some(MemoryListPipelineWire::Failed);
    let error = memory_list_in(&txn, SCOPE_A, unpublished, &keys, req, |_| {
        panic!("refused query must not open text");
    })
    .unwrap_err();
    assert!(matches!(error, OpError::InvalidField { field, reason, .. }
        if field == "pipeline" && reason.contains("unindexed")));
}

#[test]
fn memories_list_lifecycle_states() {
    use std::num::NonZeroUsize;

    use brain_core::MemoryId;
    use brain_metadata::cascade::ForgetGrace;
    use brain_metadata::space_stats::purge_space_stats;
    use redb::ReadableDatabase;

    use super::{
        memory_list_with_settings, MemoryListSettings, MemoryListStateWire, MemoryListTotalWire,
    };
    use MemoryListStateWire::{Current, Forgotten, Superseded};
    use MemoryListTotalWire::{Estimate, Exact, Unknown};

    let (db, generation) = list_fixture(false, Some(crate::clock::now_unix_nanos()), false);
    let keys = brain_metadata::InMemoryEntityKeys::new([8; 32]);
    let settings = MemoryListSettings::new(NonZeroUsize::new(2).unwrap(), ForgetGrace::DEFAULT);
    let id = |slot| MemoryId::pack(SCOPE_A.namespace_id, slot, 1).raw();
    let mut superseded_cursor = Vec::new();
    {
        let txn = db.begin_read().unwrap();
        let read = |req| {
            memory_list_with_settings(&txn, SCOPE_A, generation, &keys, req, settings, |_| {
                Ok(None)
            })
        };
        for (state, slots) in [
            (Current, vec![16, 15, 14, 13, 8, 7, 6, 5, 4, 3, 2, 1]),
            (Superseded, vec![12, 11, 10, 9]),
            (Forgotten, vec![19, 18, 17]),
        ] {
            for dir in [MemoryListDirWire::Desc, MemoryListDirWire::Asc] {
                let mut expected: Vec<_> = slots.iter().copied().map(id).collect();
                if dir == MemoryListDirWire::Asc {
                    expected.reverse();
                }
                let mut req = request();
                req.state = state;
                req.dir = dir;
                let mut observed = Vec::new();
                for page_index in 0..=10 {
                    let page = read(req.clone()).unwrap();
                    assert_eq!(
                        page.total,
                        Exact {
                            value: expected.len() as u64
                        }
                    );
                    assert!(page.items.len() <= 2);
                    if page_index == 0 && dir == MemoryListDirWire::Desc {
                        if state == Superseded {
                            superseded_cursor = page.next_cursor.clone();
                        }
                        if state == Forgotten {
                            assert_eq!(page.items.len(), 1);
                            assert_eq!(page.scanned_through, Some(6));
                        }
                    }
                    observed.extend(page.items.into_iter().map(|item| item.memory_id));
                    req.cursor = page.next_cursor;
                    if req.cursor.is_empty() {
                        break;
                    }
                }
                assert!(
                    req.cursor.is_empty(),
                    "pagination did not exhaust for {state:?}"
                );
                assert_eq!(observed, expected);
            }
        }

        let mut req = request();
        req.state = Forgotten;
        assert!(!superseded_cursor.is_empty());
        req.cursor = superseded_cursor;
        assert!(
            matches!(read(req), Err(OpError::InvalidField { field, reason, .. })
            if field == "cursor" && reason.starts_with("stale_cursor"))
        );

        for (state, total) in [
            (Superseded, Exact { value: 4 }),
            (Forgotten, Estimate { value: 3 }),
        ] {
            let mut req = request();
            req.state = state;
            req.kinds = vec![MemoryKindWire::Episodic];
            assert_eq!(read(req).unwrap().total, total);
        }
    }

    let write = db.begin_write().unwrap();
    purge_space_stats(&write, SCOPE_A).unwrap();
    write.commit().unwrap();
    let txn = db.begin_read().unwrap();
    let mut req = request();
    req.state = Forgotten;
    let page = memory_list_with_settings(&txn, SCOPE_A, generation, &keys, req, settings, |_| {
        Ok(None)
    })
    .unwrap();
    assert_eq!(page.total, Unknown);
    assert_eq!(
        page.items
            .iter()
            .map(|item| item.memory_id)
            .collect::<Vec<_>>(),
        vec![id(19)]
    );
    assert!(!page.next_cursor.is_empty());
}
