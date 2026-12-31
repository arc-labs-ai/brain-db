//! Similarity reads over one exact generation's stored memory vectors.

use brain_core::MemoryId;
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::lexical_postings::lexical_key;
use brain_metadata::{RowScope, SubjectDataKeys, SubjectKeyState, TextReader};
use brain_planner::executor::{
    QueryDeadline, QueryExecutionError, ResidentSpaceRead, ResidentSpaceRecordsError,
};
use brain_protocol::ops::memory::MemoryLifecycleWire;
use brain_protocol::{MemoryListItem, MemorySimilarItem};

use super::cursor::PageBudget;
use super::memory_detail::{visible_memory_in, MemoryDetailError, VisibleMemory};
use super::memory_list::MemoryRowProjector;
use crate::error::OpError;

const DEFAULT_LIMIT: u32 = 10;
/// Maximum number of scored memory rows returned by the engine.
const MAX_LIMIT: u32 = 100;

#[derive(Clone, Debug)]
pub struct MemorySimilar {
    memory: MemoryId,
    limit: usize,
    min_score: f32,
    same_speaker: bool,
}

pub struct SimilarMemory {
    pub memory: MemoryListItem,
    pub score: f32,
}

pub struct SimilarMemories {
    pub items: Vec<SimilarMemory>,
    pub incomplete: bool,
}

impl MemorySimilar {
    pub fn new(
        memory: MemoryId,
        limit: Option<u32>,
        min_score: Option<f32>,
        same_speaker: bool,
    ) -> Result<Self, OpError> {
        let limit = limit.unwrap_or(DEFAULT_LIMIT);
        if !(1..=MAX_LIMIT).contains(&limit) {
            return Err(invalid_field(
                "limit",
                &format!("1–{MAX_LIMIT}"),
                limit.to_string(),
            ));
        }
        let min_score = min_score.unwrap_or(0.0);
        if !(0.0..=1.0).contains(&min_score) {
            return Err(invalid_field("min_score", "0–1", min_score.to_string()));
        }
        Ok(Self {
            memory,
            limit: limit as usize,
            min_score,
            same_speaker,
        })
    }

    /// Run on the blocking read lane, using the caller's admitted generation.
    pub fn read(
        self,
        resident: &ResidentSpaceRead,
        keys: &dyn SubjectDataKeys,
        now: u64,
        grace: ForgetGrace,
        deadline: &QueryDeadline,
        scan_rows: u64,
    ) -> Result<SimilarMemories, OpError> {
        check_deadline(deadline)?;
        resident.with_scoped_snapshot(records_error, |txn, scope| {
            self.read_snapshot(
                resident,
                keys,
                (now, grace),
                deadline,
                scan_rows,
                (txn, scope),
            )
            .map(|(result, _)| result)
        })
    }

    fn read_snapshot(
        self,
        resident: &ResidentSpaceRead,
        keys: &dyn SubjectDataKeys,
        at: (u64, ForgetGrace),
        deadline: &QueryDeadline,
        scan_rows: u64,
        snapshot: (&redb::ReadTransaction, RowScope),
    ) -> Result<(SimilarMemories, u64), OpError> {
        let (txn, scope) = snapshot;
        let (now, grace) = at;
        let generation = resident.identity();
        let visible = |memory| visible_memory_in(txn, scope, memory, now, grace, keys);
        let seed = visible(self.memory).map_err(detail_error)?;
        let creator = |row: &brain_metadata::tables::memory::MemoryMetadata| {
            super::memory_list::row_text_source(txn, scope, keys, row)
                .map(|(_, (creator, _))| creator)
                .map_err(ResidentSpaceRecordsError::from)
        };
        let speaker_filter = if self.same_speaker && !seed.row().sealed_source_context().is_empty()
        {
            let key = lexical_key(txn, Some(keys), scope.namespace_id, scope.space())
                .map_err(ResidentSpaceRecordsError::from)
                .map_err(records_error)?;
            let seed_digest = creator(seed.row())
                .map_err(records_error)?
                .map(|speaker| key.speaker_digest(&speaker));
            Some((key, seed_digest))
        } else {
            None
        };
        let peers = resident
            .exact_vector_peers(
                txn,
                seed.row(),
                keys,
                deadline,
                (scan_rows, self.limit, self.min_score),
                |row| {
                    if row.subject().is_some_and(|subject| {
                        keys.subject_key_state(subject) == SubjectKeyState::Erased
                    }) {
                        return Ok(false);
                    }
                    match &speaker_filter {
                        Some((key, seed_digest)) => {
                            let speaker = creator(row)?;
                            Ok(speaker.map(|speaker| key.speaker_digest(&speaker)) == *seed_digest)
                        }
                        None => Ok(!self.same_speaker || row.sealed_source_context().is_empty()),
                    }
                },
            )
            .map_err(query_error)?;
        let mut result = SimilarMemories {
            items: Vec::with_capacity(peers.hits.len()),
            incomplete: peers.incomplete,
        };
        if peers.hits.is_empty() {
            return Ok((result, peers.rows_visited));
        }
        let projector = MemoryRowProjector::new(generation);
        let texts = TextReader::open(txn, Some(keys), scope)
            .map_err(ResidentSpaceRecordsError::from)
            .map_err(records_error)?;
        let mut fill = PageBudget::for_response(self.limit).start();
        let mut encoded_metadata = Vec::new();
        for (id, score) in peers.hits {
            check_deadline(deadline)?;
            let visible = visible(id).map_err(detail_error)?;
            let row = visible.row();
            let item = project_peer(&projector, txn, scope, keys, &visible, score)?;
            encoded_metadata.clear();
            ciborium::into_writer(&item, &mut encoded_metadata).map_err(|error| {
                OpError::Internal(format!("encode similarity item metadata: {error}"))
            })?;
            // A u32-length CBOR text header adds at most four bytes to the empty header.
            if !fill.admit(encoded_metadata.len() + row.text_size as usize + 4) {
                result.incomplete = true;
                break;
            }
            let text = match texts
                .get_string_of_row(row)
                .map_err(ResidentSpaceRecordsError::from)
                .map_err(records_error)?
            {
                Some(text) if text.len() == row.text_size as usize => text,
                None if row.text_size == 0 => String::new(),
                _ => {
                    return Err(records_error(
                        brain_metadata::MemoryPayloadError::Unreadable.into(),
                    ));
                }
            };
            result.items.push(SimilarMemory {
                memory: MemoryListItem {
                    text,
                    ..item.memory
                },
                score: item.score,
            });
        }
        check_deadline(deadline)?;
        Ok((result, peers.rows_visited))
    }
}

fn project_peer(
    projector: &MemoryRowProjector,
    txn: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    visible: &VisibleMemory,
    score: f32,
) -> Result<MemorySimilarItem, OpError> {
    let row = visible.row();
    let (text, source_fields) = super::memory_list::row_text_source(txn, scope, keys, row)
        .map_err(ResidentSpaceRecordsError::from)
        .map_err(records_error)?;
    let id = row.memory_id();
    let source = MemoryRowProjector::read_source(txn, scope, id, keys).map_err(|error| {
        OpError::NamespaceStorageUnavailable {
            detail: format!("memory {}: memory source: {error}", id.raw()),
        }
    })?;
    let (memory, _, _) = projector
        .project_detail(txn, scope, id, source)
        .map_err(query_error)?
        .build_item(row, text, source_fields, MemoryLifecycleWire::Current);
    Ok(MemorySimilarItem { memory, score })
}

fn check_deadline(deadline: &QueryDeadline) -> Result<(), OpError> {
    deadline.check().map_err(OpError::RecallInterrupted)
}

fn records_error(error: ResidentSpaceRecordsError) -> OpError {
    OpError::space_records(error, OpError::RecallRecords)
}

fn query_error(error: QueryExecutionError) -> OpError {
    match error {
        QueryExecutionError::Interrupted(cause) => OpError::RecallInterrupted(cause),
        QueryExecutionError::Records(cause) => records_error(cause),
        other => OpError::RecallPlan(other),
    }
}

fn detail_error(error: MemoryDetailError) -> OpError {
    match error {
        MemoryDetailError::NotFound => OpError::NotFound {
            what: "memory",
            detail: "memory is unavailable".into(),
        },
        other => OpError::Internal(other.to_string()),
    }
}

fn invalid_field(field: &str, expected: &str, actual: String) -> OpError {
    OpError::InvalidField {
        field: field.into(),
        expected: Some(expected.into()),
        actual: Some(actual),
        reason: format!("{field} must be in {expected}"),
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier, VECTOR_DIM};
    use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
    use brain_metadata::tables::memory::{flags, MemoryMetadata};
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::test_support::FixtureGraphWrite;
    use brain_metadata::{
        ensure_lexical_key, memory_vector_pointer_put, FrameCrypto, InMemoryEntityKeys,
        SealedUnder, VectorPointer,
    };
    use brain_storage::frames::{pipeline::FrameAppender, writer::FrameKey};
    use redb::{Database, ReadableDatabase};

    use super::*;

    struct Fixture {
        _root: tempfile::TempDir,
        resident: ResidentSpaceRead,
        db: Database,
        scope: RowScope,
        keys: InMemoryEntityKeys,
    }

    fn id(slot: u64) -> MemoryId {
        MemoryId::pack(7, slot, 1)
    }

    impl Fixture {
        fn new() -> Self {
            let (_root, _records, resident) =
                crate::handlers::recall::tests::recall_test_resident();
            let generation = resident.identity();
            let scope = RowScope::new(id(1).namespace(), generation.space());
            let db = Database::builder()
                .create_with_backend(redb::backends::InMemoryBackend::new())
                .unwrap();
            let keys = InMemoryEntityKeys::new([8; 32]);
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
            txn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(
                    space_key(scope.namespace_id, scope.space_id_bytes),
                    &SpaceMetadata::new(0, "similar".into(), None),
                )
                .unwrap();
            brain_metadata::space_stats::initialize_empty_derived_stats(&txn, scope, generation)
                .unwrap();
            brain_metadata::initialize_settlement(&txn).unwrap();
            ensure_lexical_key(&txn, Some(&keys), scope.namespace_id, scope.space()).unwrap();
            txn.commit().unwrap();
            Self {
                _root,
                resident,
                db,
                scope,
                keys,
            }
        }

        fn seed(&self, slots: std::ops::RangeInclusive<u64>, varied: bool) {
            // Rows of the fixture's space publish as one applied member; a
            // row of another space publishes in that space.
            let txn = FixtureGraphWrite::begin_bare(&self.db, &self.keys, self.scope, 11);
            let mut foreign = Vec::new();
            let space = self.scope.space();
            let frame_key = FrameKey {
                space,
                subject: None,
            };
            let crypto = FrameCrypto::new(self.scope, &self.keys);
            let mut appender = FrameAppender::open(
                self.resident.frame_paths().unwrap(),
                space,
                "memory_embedding",
            )
            .unwrap();
            let mut placements = Vec::new();
            let row = |slot, space| {
                MemoryMetadata::new_active(
                    id(slot),
                    self.scope.namespace(),
                    space,
                    SessionId(1),
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    11,
                )
            };
            for slot in slots {
                let owner = if varied && slot == 10 {
                    SpaceId::from([9; 16])
                } else {
                    space
                };
                let mut memory = row(slot, owner);
                let mut vector = [0.0; VECTOR_DIM];
                if varied {
                    let speaker = match slot {
                        1 | 2 | 5 | 6 => Some("archivist"),
                        3 => Some("editor"),
                        _ => None,
                    };
                    let source = speaker.map(|name| {
                        brain_core::nodes::SourceContext::new(
                            brain_core::nodes::SourceContextParts {
                                created_at: None,
                                creator: Some(
                                    brain_core::nodes::SourceIdentity::new(name.into()).unwrap(),
                                ),
                                submitter: None,
                                audience: Vec::new(),
                                source: None,
                                attachments: Vec::new(),
                                lang: None,
                                region: None,
                                segments: Vec::new(),
                            },
                            "",
                        )
                        .unwrap()
                    });
                    memory = memory.with_sealed_source_context(
                        brain_metadata::recovery::memory::seal_encode_source_context(
                            Some(&self.keys),
                            self.scope,
                            id(slot),
                            None,
                            source.as_ref(),
                        )
                        .unwrap(),
                    );
                    match slot {
                        5 => {
                            memory.flags &= !flags::ACTIVE;
                            memory.tombstoned_at_unix_nanos = Some(1);
                        }
                        6 => assert!(memory.link_replacement(&mut row(7, space))),
                        _ => {}
                    }
                    vector[0] = if slot == 2 { 0.8 } else { 1.0 };
                    vector[1] = if slot == 2 { 0.6 } else { 0.0 };
                } else if slot == 1 || slot == 9 {
                    vector[0] = 1.0;
                } else {
                    vector[0] = 0.25;
                    vector[1] = 0.97;
                }
                if owner != space {
                    foreign.push(memory);
                    continue;
                }
                txn.write_memory_head(&memory);
                placements.extend(
                    appender
                        .push(&crypto, frame_key, id(slot).raw(), vector)
                        .unwrap(),
                );
            }
            placements.extend(appender.flush(&crypto).unwrap());
            for placement in placements {
                let pointer = VectorPointer::new(
                    placement.segment,
                    placement.frame_offset,
                    placement.row_index,
                    SealedUnder::Space,
                )
                .unwrap();
                memory_vector_pointer_put(&txn, MemoryId::from_raw(placement.row_id), pointer)
                    .unwrap();
            }
            txn.publish();
            for row in foreign {
                let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
                let write = FixtureGraphWrite::begin_bare(&self.db, &self.keys, scope, 11);
                write.write_memory_head(&row);
                write.publish();
            }
        }

        fn query(
            &self,
            request: MemorySimilar,
            budget: u64,
        ) -> Result<(SimilarMemories, u64), OpError> {
            let txn = self.db.begin_read().unwrap();
            let deadline =
                QueryDeadline::new(Instant::now() + Duration::from_secs(10), Default::default());
            let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
            request.read_snapshot(
                &self.resident,
                &self.keys,
                (20, grace),
                &deadline,
                budget,
                (&txn, self.scope),
            )
        }
    }

    #[test]
    fn memories_similar_query_ranks_live_peers_and_filters_speaker() {
        let fixture = Fixture::new();
        fixture.seed(1..=10, true);
        // Keep the foreign row outside the scan so it can be tested as an anchor.
        let (all, _) = fixture
            .query(MemorySimilar::new(id(1), Some(1), None, false).unwrap(), 9)
            .unwrap();
        assert_eq!(all.items[0].memory.memory_id, id(3).raw());

        let (same, _) = fixture
            .query(MemorySimilar::new(id(1), Some(1), None, true).unwrap(), 9)
            .unwrap();
        assert_eq!(same.items.len(), 1);
        assert_eq!(same.items[0].memory.memory_id, id(2).raw());
        assert_eq!(same.items[0].memory.speaker.as_deref(), Some("archivist"));
        assert!((same.items[0].score - 0.8).abs() < 0.001);

        let (unnamed, _) = fixture
            .query(MemorySimilar::new(id(4), None, None, true).unwrap(), 9)
            .unwrap();
        assert_eq!(
            unnamed
                .items
                .iter()
                .map(|hit| hit.memory.memory_id)
                .collect::<Vec<_>>(),
            [id(7).raw(), id(8).raw(), id(9).raw(),]
        );
        for memory in [id(5), id(10), id(11), MemoryId::pack(8, 1, 1)] {
            assert!(matches!(
                fixture.query(MemorySimilar::new(memory, None, None, false).unwrap(), 9),
                Err(OpError::NotFound { what: "memory", .. })
            ));
        }
        for limit in [0, MAX_LIMIT + 1] {
            assert!(
                matches!(MemorySimilar::new(id(1), Some(limit), None, false),
                Err(OpError::InvalidField { field, .. }) if field == "limit")
            );
        }
        for score in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            assert!(
                matches!(MemorySimilar::new(id(1), None, Some(score), false),
                Err(OpError::InvalidField { field, .. }) if field == "min_score")
            );
        }
    }

    #[test]
    fn memories_similar_item_source() {
        use brain_metadata::recovery::memory::decode_sealed_payload;
        use brain_metadata::tables::memory_source::{seal_encode_source, MEMORY_SOURCE_TABLE};
        use brain_protocol::ops::memory::MemorySourceWire;

        let fixture = Fixture::new();
        fixture.seed(1..=10, false);
        let attributed = id(9);
        let engine_originated = id(2);
        let source = MemorySourceWire {
            client_request_id: Some("request-42".to_owned().try_into().unwrap()),
            key_id: Some([3; 16]),
        };
        let sealed = seal_encode_source(
            Some(&fixture.keys),
            fixture.scope,
            attributed,
            None,
            &source,
        )
        .unwrap();
        let payload = decode_sealed_payload(&sealed).unwrap();
        let put_source = |memory: MemoryId| {
            let txn = fixture.db.begin_write().unwrap();
            txn.open_table(MEMORY_SOURCE_TABLE)
                .unwrap()
                .insert(memory.to_be_bytes(), &payload)
                .unwrap();
            txn.commit().unwrap();
        };
        let query = || fixture.query(MemorySimilar::new(id(1), None, None, false).unwrap(), 10);

        put_source(attributed);
        let (result, _) = query().unwrap();
        let peer = |id: MemoryId| {
            &result
                .items
                .iter()
                .find(|hit| hit.memory.memory_id == id.raw())
                .unwrap()
                .memory
        };
        assert!(peer(attributed).source.as_ref() == Some(&source));
        assert!(peer(engine_originated).source.is_none());

        put_source(engine_originated);
        let Err(OpError::NamespaceStorageUnavailable { detail }) = query() else {
            panic!("expected a typed storage error for unreadable attribution");
        };
        assert_eq!(
            detail,
            format!(
                "memory {}: memory source: payload did not open",
                engine_originated.raw()
            )
        );
    }

    #[test]
    fn memories_similar_query_bounds_work() {
        let fixture = Fixture::new();
        assert!(matches!(
            MemorySimilar::new(id(1), Some(MAX_LIMIT + 1), None, false),
            Err(OpError::InvalidField { field, .. }) if field == "limit"
        ));
        let query = MemorySimilar::new(id(1), Some(1), None, false).unwrap();
        fixture.seed(1..=10, false);
        let (complete, visits) = fixture.query(query.clone(), 11).unwrap();
        assert!(!complete.incomplete);
        assert_eq!(visits, 10);
        assert_eq!(complete.items.len(), 1);
        assert_eq!(complete.items[0].memory.memory_id, id(9).raw());
        assert!(!fixture.query(query.clone(), 10).unwrap().0.incomplete);

        let (small, small_visits) = fixture.query(query.clone(), 8).unwrap();
        fixture.seed(11..=25, false);
        let (large, large_visits) = fixture.query(query, 8).unwrap();
        for partial in [small, large] {
            assert!(partial.incomplete);
            assert_eq!(partial.items.len(), 1);
            assert_eq!(partial.items[0].memory.memory_id, id(2).raw());
            assert!((0.0..0.5).contains(&partial.items[0].score));
        }
        assert_eq!((small_visits, large_visits), (8, 8));

        let no_match = MemorySimilar::new(id(1), None, Some(0.5), false).unwrap();
        let (partial, _) = fixture.query(no_match, 8).unwrap();
        assert!(partial.incomplete);
        assert!(partial.items.is_empty());

        let expired = QueryDeadline::new(Instant::now(), Default::default());
        let request = MemorySimilar::new(id(1), None, None, false).unwrap();
        assert!(matches!(
            request.read(
                &fixture.resident,
                &fixture.keys,
                20,
                ForgetGrace::new(Duration::from_nanos(10)).unwrap(),
                &expired,
                8,
            ),
            Err(OpError::RecallInterrupted(
                brain_planner::executor::QueryInterrupted::Deadline(_)
            ))
        ));
    }
}
