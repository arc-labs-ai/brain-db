//! Canonical detail for a memory in a scoped records snapshot.

use brain_core::MemoryId;
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::memory::{
    decode_memory_row, restore_deadline, MemoryMetadata, RAW_MEMORIES_TABLE,
};
use brain_metadata::tables::memory_source::MemorySourceError;
use brain_metadata::tables::StoredRowDecodeError;
use brain_metadata::{
    FailureCause, MemoryPayloadError, MemoryPipeline, PipelineStageState, PublishedSpaceRecords,
    ReportedStage, RowScope, SpaceRecordsError, SubjectDataKeys, SubjectKeyState, TextReader,
    WriteKey,
};
use brain_planner::executor::QueryExecutionError;
use brain_protocol::ops::memory::{
    MemoryGetResponse, MemoryLifecycleWire, MemoryPipelineCauseWire as Cause,
    MemoryPipelineDetailWire, MemoryPipelineStageRecordWire, MemoryPipelineStageStateWire as State,
    MemoryPipelineStageWire as WireStage,
};
use brain_protocol::ops::space_state::Known;
use brain_protocol::MemoryListItem;
use brain_storage::SpaceIdentity;
use redb::ReadableTable;

use super::memory_list::MemoryRowProjector;

#[derive(Debug, thiserror::Error)]
pub enum MemoryDetailError {
    #[error("memory not found")]
    NotFound,
    #[error("memory detail generation is outside the requested space")]
    ScopeMismatch,
    #[error("memory row identity differs from its storage key")]
    MemoryKeyMismatch,
    #[error("forgotten memory row has no forget time")]
    MissingForgetTime,
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Decode(#[from] StoredRowDecodeError),
    #[error(transparent)]
    Payload(#[from] MemoryPayloadError),
    #[error("memory source: {0}")]
    Source(#[from] MemorySourceError),
    #[error(transparent)]
    Projection(#[from] QueryExecutionError),
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
}

/// A row admitted to read detail or inspection in the caller's exact space.
pub struct VisibleMemory {
    row: MemoryMetadata,
    lifecycle: MemoryLifecycleWire,
}

impl VisibleMemory {
    pub fn row(&self) -> &MemoryMetadata {
        &self.row
    }

    pub fn lifecycle(&self) -> MemoryLifecycleWire {
        self.lifecycle
    }
}

/// Apply detail and inspection visibility before opening any payload.
pub fn visible_memory_in(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    now: u64,
    grace: ForgetGrace,
    keys: &dyn SubjectDataKeys,
) -> Result<VisibleMemory, MemoryDetailError> {
    if memory.namespace() != scope.namespace() {
        return Err(MemoryDetailError::NotFound);
    }
    let table = txn.open_table(RAW_MEMORIES_TABLE)?;
    let key = memory.to_be_bytes();
    let stored = table.get(key)?.ok_or(MemoryDetailError::NotFound)?;
    let row = decode_memory_row(key, stored.value())?;
    if row.namespace() != scope.namespace() || row.space_id() != scope.space() {
        return Err(MemoryDetailError::NotFound);
    }
    if row.memory_id() != memory {
        return Err(MemoryDetailError::MemoryKeyMismatch);
    }
    if row.is_hard_forgotten() {
        return Err(MemoryDetailError::NotFound);
    }
    let lifecycle = if row.is_tombstoned() {
        let forgotten_at = row
            .tombstoned_at_unix_nanos
            .ok_or(MemoryDetailError::MissingForgetTime)?;
        let deadline = restore_deadline(forgotten_at, grace.as_nanos());
        if now >= deadline {
            return Err(MemoryDetailError::NotFound);
        }
        MemoryLifecycleWire::Forgotten {
            forgotten_at,
            restore_until: Some(deadline),
        }
    } else if let Some(replacement) = row.superseded_by() {
        MemoryLifecycleWire::Superseded {
            superseded_by: replacement.raw(),
        }
    } else {
        MemoryLifecycleWire::Current
    };
    if row
        .subject()
        .is_some_and(|subject| keys.subject_key_state(subject) == SubjectKeyState::Erased)
    {
        return Err(MemoryDetailError::NotFound);
    }
    Ok(VisibleMemory { row, lifecycle })
}

/// The shared row fields and full detail from one records snapshot.
pub struct MemoryDetail {
    pub memory: MemoryListItem,
    pub text_len: u32,
    pub write: Option<WriteKey>,
    pub lsn: u64,
    pub stored_at: u64,
    pub supersedes: Option<MemoryId>,
    pub superseded_by: Option<MemoryId>,
    pub pipeline: Known<MemoryPipeline>,
}

/// Read full text and durable lifecycle, counts and settlement for one memory.
pub fn memory_detail_in(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    generation: SpaceIdentity,
    memory: MemoryId,
    now: u64,
    grace: ForgetGrace,
    keys: &dyn SubjectDataKeys,
) -> Result<MemoryDetail, MemoryDetailError> {
    if generation.space() != scope.space() {
        return Err(MemoryDetailError::ScopeMismatch);
    }
    PublishedSpaceRecords::require_snapshot_owner(txn, generation)?;
    let visible = visible_memory_in(txn, scope, memory, now, grace, keys)?;
    let row = visible.row();
    let payload_error = |error| {
        if error == MemoryPayloadError::SubjectUnnamed
            || (error == MemoryPayloadError::NoSubjectKey
                && row.subject().is_some_and(|subject| {
                    keys.subject_key_state(subject) == SubjectKeyState::Erased
                }))
        {
            MemoryDetailError::NotFound
        } else {
            MemoryDetailError::Payload(error)
        }
    };
    let text = TextReader::open(txn, Some(keys), scope)?
        .get_string_of_row(row)
        .map_err(payload_error)?
        .unwrap_or_default();
    if text.len() != row.text_size as usize {
        return Err(MemoryPayloadError::Unreadable.into());
    }
    let creator = super::memory_list::row_source(row, keys, &text).map_err(payload_error)?;
    let source = MemoryRowProjector::read_source(txn, scope, memory, keys)?;
    let (item, write, pipeline) = MemoryRowProjector::new(generation)
        .project_detail(txn, scope, memory, source)?
        .build_item(row, text, creator, visible.lifecycle());
    Ok(MemoryDetail {
        memory: item,
        text_len: row.text_size,
        write,
        lsn: write.map_or(row.encoded_at_lsn, WriteKey::lsn),
        stored_at: row.ingested_at,
        supersedes: row.supersedes(),
        superseded_by: row.superseded_by(),
        pipeline,
    })
}

impl MemoryDetail {
    /// Convert the scoped projection to its native response.
    pub fn into_response(self) -> MemoryGetResponse {
        MemoryGetResponse {
            memory: self.memory,
            text_len: self.text_len,
            lsn: self.lsn,
            stored_at: self.stored_at,
            supersedes: self.supersedes.map(MemoryId::raw),
            superseded_by: self.superseded_by.map(MemoryId::raw),
            pipeline: match self.pipeline {
                Known::Exact { value } => Known::Exact {
                    value: pipeline_wire(&value),
                },
                Known::Unknown { reason } => Known::Unknown { reason },
            },
        }
    }
}

fn pipeline_wire(pipeline: &MemoryPipeline) -> MemoryPipelineDetailWire {
    let stages = pipeline
        .stages()
        .map(|(stage, record)| MemoryPipelineStageRecordWire {
            stage: match stage {
                ReportedStage::Embedding => WireStage::Embedding,
                ReportedStage::Extraction => WireStage::Extraction,
                ReportedStage::EntityResolution => WireStage::EntityResolution,
                ReportedStage::StatementIndexing => WireStage::StatementIndexing,
                ReportedStage::LexicalPublication => WireStage::LexicalPublication,
                ReportedStage::StatementVectors => WireStage::StatementVectors,
                ReportedStage::AutoEdges => WireStage::AutoEdges,
                ReportedStage::TemporalEdges => WireStage::TemporalEdges,
            },
            state: match record.state() {
                PipelineStageState::Queued => State::Queued,
                PipelineStageState::Started => State::Started,
                PipelineStageState::Retrying => State::Retrying,
                PipelineStageState::Completed => State::Completed,
                PipelineStageState::Failed(cause) => State::Failed {
                    cause: match cause {
                        FailureCause::PermanentProviderFailure => Cause::PermanentProviderFailure,
                        FailureCause::RetryExhausted => Cause::RetryExhausted,
                        FailureCause::PublicationFailed => Cause::PublicationFailed,
                        FailureCause::InvalidData => Cause::InvalidData,
                    },
                },
                PipelineStageState::Skipped => State::Skipped,
            },
            attempt: record.attempt(),
            at: record.at_unix_nanos(),
            queued_at: record.queued_at_unix_nanos(),
        })
        .collect();
    MemoryPipelineDetailWire {
        settled: pipeline.settled(),
        halted: pipeline.halted(),
        stages,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use brain_core::{MemoryKind, SessionId, SubjectId, TrustTier};
    use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
    use brain_metadata::space_stats::initialize_empty_derived_stats;
    use brain_metadata::tables::memory::{flags, MemorySubject, MEMORIES_TABLE};
    use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
    use brain_metadata::tables::memory_source::{put_memory_source, MEMORY_SOURCE_TABLE};
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::{
        apply_memory_count_delta, apply_transition, FailureCause, InMemoryEntityKeys,
        MemoryCountDelta, Obligation, OperationKey, PipelineStageState, ProgressChange, Stage,
        Transition,
    };
    use brain_protocol::ops::{
        memory::{MemoryPipelineWire, MemorySourceWire},
        space_state::UnknownReason,
    };
    use brain_storage::NamespaceUuid;
    use redb::{Database, ReadableDatabase, WriteTransaction};

    use super::*;

    const SCOPE: RowScope = RowScope {
        namespace_id: 7,
        space_id_bytes: [7; 16],
    };
    const TEXT: &str = "Full detail, including Unicode: π.";

    fn row(slot: u64, scope: RowScope, subject: Option<MemorySubject>) -> MemoryMetadata {
        MemoryMetadata::new_active(
            MemoryId::pack(scope.namespace_id, slot, 1),
            scope.namespace(),
            scope.space(),
            SessionId(1),
            slot,
            1,
            subject,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            TEXT.len() as u32,
            11,
        )
    }

    struct Fixture {
        db: Database,
        generation: SpaceIdentity,
        keys: InMemoryEntityKeys,
        grace: ForgetGrace,
    }

    impl Fixture {
        fn new(published: bool) -> Self {
            let db = Database::builder()
                .create_with_backend(redb::backends::InMemoryBackend::new())
                .unwrap();
            let generation = SpaceIdentity::new(
                NamespaceUuid::from_bytes([1; 16]),
                SCOPE.space(),
                uuid::Uuid::from_bytes([2; 16]),
            )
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
                    space_key(SCOPE.namespace_id, SCOPE.space_id_bytes),
                    &SpaceMetadata::new(0, "detail".into(), None),
                )
                .unwrap();
            if published {
                initialize_empty_derived_stats(&txn, SCOPE, generation).unwrap();
            }
            brain_metadata::initialize_settlement(&txn).unwrap();
            for slot in 1..=10 {
                put(&txn, &keys, SCOPE, &row(slot, SCOPE, None));
            }
            apply_memory_count_delta(
                &txn,
                SCOPE,
                generation,
                row(1, SCOPE, None).memory_id(),
                MemoryCountDelta::new(2, 3, 4, 0, 0),
            )
            .unwrap();
            txn.commit().unwrap();
            Self {
                db,
                generation,
                keys,
                grace: ForgetGrace::new(Duration::from_nanos(10)).unwrap(),
            }
        }

        fn detail(&self, id: MemoryId, now: u64) -> Result<MemoryDetail, MemoryDetailError> {
            memory_detail_in(
                &self.db.begin_read().unwrap(),
                SCOPE,
                self.generation,
                id,
                now,
                self.grace,
                &self.keys,
            )
        }

        fn seed_pipeline(&self, id: MemoryId) {
            let txn = self.db.begin_write().unwrap();
            let write = WriteKey::new(12, 3);
            // Point-read address written by admit_memory_write.
            txn.open_table(redb::TableDefinition::<[u8; 16], (u64, u32)>::new(
                "__space_settlement_memory_writes",
            ))
            .unwrap()
            .insert(id.to_be_bytes(), (write.lsn(), write.member()))
            .unwrap();
            let extraction = Obligation::new(Stage::Extraction, id.to_be_bytes(), 12);
            let lexical = Obligation::new(Stage::LexicalPublication, id.to_be_bytes(), 12);
            for (operation, at, change) in [
                (
                    write,
                    100,
                    ProgressChange::Accept {
                        obligations: vec![extraction, lexical],
                    },
                ),
                (WriteKey::new(13, 0), 101, ProgressChange::Skip(lexical)),
                (WriteKey::new(14, 0), 102, ProgressChange::Start(extraction)),
                (
                    WriteKey::new(15, 0),
                    103,
                    ProgressChange::Fail {
                        obligation: extraction,
                        cause: FailureCause::PermanentProviderFailure,
                    },
                ),
            ] {
                apply_transition(
                    &txn,
                    Transition::new(OperationKey::wal_member(operation), write, change)
                        .with_event_time(at),
                )
                .unwrap();
            }
            txn.commit().unwrap();
        }
    }

    fn put(
        txn: &WriteTransaction,
        keys: &InMemoryEntityKeys,
        scope: RowScope,
        row: &MemoryMetadata,
    ) {
        let keying = MemoryKeying::of_row(scope, row).unwrap();
        put_text_keyed(txn, Some(keys), &keying, row.memory_id(), TEXT.as_bytes()).unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(row.memory_id_bytes, row)
            .unwrap();
    }

    #[test]
    fn memories_single_read_adapters_keep_scope() {
        use crate::error::OpError;
        use brain_metadata::tables::session::{session_key, SessionMetadata, SESSIONS_TABLE};
        use brain_protocol::envelope::response::ResponseBody;
        use brain_protocol::ops::{memory::MemoryGetRequest, session::SessionGetRequest};

        let mut fixture = Fixture::new(true);
        let mut soft = row(1, SCOPE, None);
        let memory = soft.memory_id();
        soft.set_flag(flags::ACTIVE, false);
        soft.tombstoned_at_unix_nanos = Some(20);
        let foreign_scope = RowScope::from_bytes(SCOPE.namespace_id, [6; 16]);
        let foreign = row(2, foreign_scope, None);
        let subject = SubjectId::from_bytes([5; 16]);
        fixture.keys.admit_subject(subject, [6; 32]);
        let erased = row(3, SCOPE, Some(MemorySubject::new(subject).unwrap()));
        let txn = fixture.db.begin_write().unwrap();
        for (scope, row) in [(SCOPE, &soft), (foreign_scope, &foreign), (SCOPE, &erased)] {
            put(&txn, &fixture.keys, scope, row);
        }
        {
            let mut sessions = txn.open_table(SESSIONS_TABLE).unwrap();
            for (scope, session_id, title) in [
                (SCOPE, 1, "Local"),
                (foreign_scope, 1, "Foreign"),
                (foreign_scope, 2, "Foreign only"),
            ] {
                sessions
                    .insert(
                        &session_key(scope.namespace_id, scope.space_id_bytes, session_id),
                        &SessionMetadata {
                            created_at_unix_nanos: 10,
                            last_active_unix_nanos: 20,
                            title: Some(title.into()),
                            memory_count: 10,
                        },
                    )
                    .unwrap();
            }
        }
        txn.commit().unwrap();
        fixture.seed_pipeline(memory);
        assert!(fixture.keys.destroy_subject(subject));

        let snapshot = fixture.db.begin_read().unwrap();
        let caller = crate::RequestCaller::for_tests();
        let memory_request = |id: MemoryId| MemoryGetRequest {
            memory_id: id.raw(),
            act_as: None,
        };
        let get = |id, now, keys: &InMemoryEntityKeys| {
            crate::NativeSpaceRead::memory_get(&caller, memory_request(id))
                .unwrap()
                .read(
                    &snapshot,
                    SCOPE,
                    fixture.generation,
                    keys,
                    (now, fixture.grace).into(),
                )
        };
        let ResponseBody::MemoryGet(detail) = get(memory, 29, &fixture.keys).unwrap() else {
            panic!("expected memory detail");
        };
        assert_eq!(detail.memory.text, TEXT);
        assert_eq!(
            detail.memory.lifecycle,
            MemoryLifecycleWire::Forgotten {
                forgotten_at: 20,
                restore_until: Some(30),
            }
        );
        assert_eq!(detail.lsn, 12);
        let Known::Exact { value } = detail.pipeline else {
            panic!("expected durable pipeline");
        };
        assert_eq!(
            value.stages[0].state,
            State::Failed {
                cause: Cause::PermanentProviderFailure
            }
        );
        assert_eq!(value.stages[0].at, Some(103));
        assert_eq!(value.stages[1].state, State::Skipped);
        for (id, now) in [
            (memory, 30),
            (foreign.memory_id(), 29),
            (erased.memory_id(), 29),
        ] {
            assert!(matches!(
                get(id, now, &fixture.keys),
                Err(OpError::NotFound { what: "memory", .. })
            ));
        }

        let session_request = |session_id| SessionGetRequest {
            session_id,
            act_as: None,
        };
        let session = |id| {
            crate::NativeSpaceRead::session_get(&caller, session_request(id))
                .unwrap()
                .read(&snapshot, SCOPE, fixture.generation, &fixture.keys)
        };
        let ResponseBody::SessionGet(local) = session(1).unwrap() else {
            panic!("expected session");
        };
        assert_eq!(local.title.as_deref(), Some("Local"));
        assert_eq!(local.memory_count, 10);
        assert!(matches!(
            session(2),
            Err(OpError::NotFound {
                what: "session",
                ..
            })
        ));

        let mut denied = caller.clone();
        denied.permissions = brain_metadata::api_keys::bits::ENCODE;
        assert!(matches!(
            crate::NativeSpaceRead::memory_get(&denied, memory_request(memory)),
            Err(OpError::Unauthorized(_))
        ));
        assert!(matches!(
            crate::NativeSpaceRead::session_get(&denied, session_request(1)),
            Err(OpError::Unauthorized(_))
        ));

        let mut unavailable_keys = InMemoryEntityKeys::new([8; 32]);
        unavailable_keys.destroy_space();
        assert!(matches!(
            get(memory, 29, &unavailable_keys),
            Err(OpError::Internal(_))
        ));
    }

    #[test]
    fn memories_source_projection() {
        let fixture = Fixture::new(true);
        let attributed = row(1, SCOPE, None).memory_id();
        let engine_originated = row(2, SCOPE, None).memory_id();
        let source = MemorySourceWire {
            client_request_id: Some("request-42".to_owned().try_into().unwrap()),
            key_id: Some([3; 16]),
        };

        let txn = fixture.db.begin_write().unwrap();
        put_memory_source(&txn, Some(&fixture.keys), SCOPE, attributed, &source).unwrap();
        txn.commit().unwrap();

        assert_eq!(
            fixture.detail(attributed, 20).unwrap().memory.source,
            Some(source)
        );
        assert_eq!(
            fixture.detail(engine_originated, 20).unwrap().memory.source,
            None
        );

        let txn = fixture.db.begin_write().unwrap();
        {
            let mut table = txn.open_table(MEMORY_SOURCE_TABLE).unwrap();
            let sealed = table
                .remove(attributed.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            table
                .insert(engine_originated.to_be_bytes(), sealed)
                .unwrap();
        }
        txn.commit().unwrap();

        assert!(matches!(
            fixture.detail(engine_originated, 20),
            Err(MemoryDetailError::Source(MemorySourceError::Payload(_)))
        ));
    }

    #[test]
    fn memories_list_item_source() {
        use crate::error::OpError;
        use crate::handlers::memory_list::memory_list_in;
        use brain_protocol::ops::memory::{
            MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListStateWire,
        };

        let fixture = Fixture::new(true);
        let attributed = row(1, SCOPE, None).memory_id();
        let engine_originated = row(2, SCOPE, None).memory_id();
        let source = MemorySourceWire {
            client_request_id: Some("list-request".to_owned().try_into().unwrap()),
            key_id: Some([3; 16]),
        };
        let txn = fixture.db.begin_write().unwrap();
        put_memory_source(&txn, Some(&fixture.keys), SCOPE, attributed, &source).unwrap();
        txn.commit().unwrap();

        let list = || {
            let txn = fixture.db.begin_read().unwrap();
            let texts = TextReader::open(&txn, Some(&fixture.keys), SCOPE).unwrap();
            memory_list_in(
                &txn,
                SCOPE,
                fixture.generation,
                &fixture.keys,
                MemoryListRequest {
                    sort: MemoryListSortWire::Created,
                    dir: MemoryListDirWire::Asc,
                    limit: 10,
                    cursor: Vec::new(),
                    kinds: Vec::new(),
                    q: None,
                    state: MemoryListStateWire::Current,
                    pipeline: None,
                    speaker: None,
                    entity: None,
                    session: None,
                    ids: vec![attributed.raw(), engine_originated.raw()],
                    ingested_from: None,
                    ingested_to: None,
                    act_as: None,
                },
                |row| {
                    texts
                        .get_string_of_row(row)
                        .map_err(|error| OpError::Internal(error.to_string()))
                },
            )
        };

        let page = list().unwrap();
        assert_eq!(page.items.len(), 2);
        assert_eq!(page.items[0].memory_id, attributed.raw());
        assert!(page.items[0]
            .source
            .as_ref()
            .is_some_and(|item| item == &source));
        assert_eq!(page.items[1].memory_id, engine_originated.raw());
        assert_eq!(page.items[1].source, None);

        let txn = fixture.db.begin_write().unwrap();
        {
            let mut table = txn.open_table(MEMORY_SOURCE_TABLE).unwrap();
            let sealed = table
                .remove(attributed.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            table
                .insert(engine_originated.to_be_bytes(), sealed)
                .unwrap();
        }
        txn.commit().unwrap();

        assert!(matches!(
            list(),
            Err(OpError::NamespaceStorageUnavailable { detail })
                if detail.starts_with(&format!("memory {}: memory source: ", engine_originated.raw()))
        ));
    }

    #[test]
    fn memories_detail_corrupt_forgotten_row() {
        let fixture = Fixture::new(false);
        let mut forgotten = row(1, SCOPE, None);
        forgotten.set_flag(flags::ACTIVE, false);
        let txn = fixture.db.begin_write().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(forgotten.memory_id_bytes, &forgotten)
            .unwrap();
        txn.commit().unwrap();

        assert!(matches!(
            fixture.detail(forgotten.memory_id(), 20),
            Err(MemoryDetailError::MissingForgetTime)
        ));
    }

    #[test]
    fn memories_detail_visibility_window_is_exclusive() {
        let mut fixture = Fixture::new(false);
        let mut soft = row(1, SCOPE, None);
        soft.set_flag(flags::ACTIVE, false);
        soft.tombstoned_at_unix_nanos = Some(20);
        let mut hard = row(2, SCOPE, None);
        hard.set_flag(flags::HARD_FORGOTTEN, true);
        let other_scope = RowScope::from_bytes(SCOPE.namespace_id, [6; 16]);
        let foreign = row(3, other_scope, None);
        let subject = SubjectId::from_bytes([5; 16]);
        fixture.keys.admit_subject(subject, [6; 32]);
        let mut erased = row(4, SCOPE, Some(MemorySubject::new(subject).unwrap()));
        let txn = fixture.db.begin_write().unwrap();
        for (scope, row) in [
            (SCOPE, &soft),
            (SCOPE, &hard),
            (other_scope, &foreign),
            (SCOPE, &erased),
        ] {
            put(&txn, &fixture.keys, scope, row);
        }
        txn.commit().unwrap();
        assert!(fixture.keys.destroy_subject(subject));
        let detail = fixture.detail(soft.memory_id(), 29).unwrap();
        assert_eq!(detail.memory.text, TEXT);
        assert_eq!(
            detail.memory.lifecycle,
            MemoryLifecycleWire::Forgotten {
                forgotten_at: 20,
                restore_until: Some(30),
            }
        );
        for id in [
            soft.memory_id(),
            hard.memory_id(),
            foreign.memory_id(),
            erased.memory_id(),
            MemoryId::pack(SCOPE.namespace_id, 99, 1),
            MemoryId::pack(SCOPE.namespace_id + 1, 1, 1),
        ] {
            assert!(matches!(
                fixture.detail(id, 30),
                Err(MemoryDetailError::NotFound)
            ));
        }
        // Erasure may clear the subject column while leaving sealed text behind.
        erased.subject_bytes = None;
        let txn = fixture.db.begin_write().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(erased.memory_id_bytes, &erased)
            .unwrap();
        txn.commit().unwrap();
        assert!(matches!(
            fixture.detail(erased.memory_id(), 29),
            Err(MemoryDetailError::NotFound)
        ));
        fixture.keys.destroy_space();
        assert!(matches!(
            fixture.detail(soft.memory_id(), 29),
            Err(MemoryDetailError::Payload(MemoryPayloadError::NoSpaceKey))
        ));
    }

    #[test]
    fn memories_detail_uses_durable_lifecycle_and_pipeline() {
        let fixture = Fixture::new(true);
        let mut original = row(1, SCOPE, None);
        let mut replacement = row(2, SCOPE, None);
        assert!(original.link_replacement(&mut replacement));
        let txn = fixture.db.begin_write().unwrap();
        put(&txn, &fixture.keys, SCOPE, &original);
        put(&txn, &fixture.keys, SCOPE, &replacement);
        txn.commit().unwrap();
        fixture.seed_pipeline(original.memory_id());
        let detail = fixture.detail(original.memory_id(), 20).unwrap();
        assert_eq!(
            detail.memory.lifecycle,
            MemoryLifecycleWire::Superseded {
                superseded_by: replacement.memory_id().raw(),
            }
        );
        assert_eq!(detail.superseded_by, Some(replacement.memory_id()));
        assert_eq!(
            fixture
                .detail(replacement.memory_id(), 20)
                .unwrap()
                .supersedes,
            Some(original.memory_id()),
        );
        assert_eq!(detail.lsn, 12);
        assert_eq!(detail.write, Some(WriteKey::new(12, 3)));
        assert_eq!(detail.stored_at, 11);
        assert_eq!(detail.text_len as usize, TEXT.len());
        assert!(matches!(
            detail.memory.counts,
            Known::Exact { value } if value.statements == 2 && value.entities == 3 && value.relations == 4
        ));
        let Known::Exact { value } = detail.pipeline else {
            panic!("durable pipeline missing");
        };
        let extraction = value.stage(Stage::Extraction).unwrap();
        assert_eq!(
            extraction.state(),
            PipelineStageState::Failed(FailureCause::PermanentProviderFailure)
        );
        assert_eq!(extraction.at_unix_nanos(), Some(103));
        assert_eq!(
            value.stage(Stage::LexicalPublication).unwrap().state(),
            PipelineStageState::Skipped
        );
        let wire = pipeline_wire(&value);
        assert!(
            wire.halted,
            "a failed write with nothing in flight reports halted"
        );
        assert!(!wire.settled);
    }

    #[test]
    fn memories_detail_derived_fields_unpublished() {
        let fixture = Fixture::new(false);
        let id = row(1, SCOPE, None).memory_id();
        fixture.seed_pipeline(id);
        let detail = fixture.detail(id, 20).unwrap();
        assert_eq!(detail.memory.memory_id, id.raw());
        assert_eq!(detail.memory.text, TEXT);
        assert_eq!(detail.memory.lifecycle, MemoryLifecycleWire::Current);
        assert_eq!(detail.lsn, 12);
        let reason = UnknownReason::Rebuilding;
        assert!(matches!(
            detail.pipeline,
            Known::Unknown {
                reason: UnknownReason::Rebuilding
            }
        ));
        assert_eq!(
            detail.memory.pipeline,
            MemoryPipelineWire::Unknown { reason }
        );
        assert_eq!(detail.memory.counts, Known::Unknown { reason });
    }
}
