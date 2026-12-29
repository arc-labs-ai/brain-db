#![cfg(target_os = "linux")]

use std::num::{NonZeroU64, NonZeroUsize};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::time::{TimePoint, TimePrecision};
use brain_core::{EntityId, SessionId, SpaceId};
use brain_crypto::{GenerationBindingId, GenerationKeyReader, KeyRing};
use brain_index::tantivy_shard::{EncryptedDirectory, LexicalCoverage, LexicalFrontier};
use brain_index::{
    LexicalFilters, LexicalGenerationIdentity, LexicalIndexes, LexicalQuery, LexicalRetriever,
    LexicalRetrieverConfig, LexicalScope, RankedItemId, SpaceAddress, TantivyLexicalRetriever,
    WriterPermits,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
use brain_metadata::{entity_mention_record, select_active_space, GenerationReadKeys, MetadataDb};
use brain_ops::recall::{RecallTxnContext, ResidentRecall};
use brain_ops::test_support::{
    keyed_ops_context_for_tests, lexical_dirs_for_tests, run_in_glommio,
};
use brain_ops::txn::{BufferedEncode, TxnAuthority};
use brain_ops::{OpError, RequestCaller, TxnStore};
use brain_planner::executor::{
    context::NamespaceStores, QueryDeadline, QueryExecutionError, ResidentSpaceRecords,
};
use brain_protocol::envelope::request::{ForgetMode, RequestBody};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::memory::{
    InspectReaderIndex, InspectReaderParity, InspectReaderState, MultihopRecallTrace,
    RecallResponseFrame, RecallTraceClauseKind, RecallTraceLane, RecallTraceLexicalFallback,
    RecallTraceWork, TracePostingField, TraceReadBackend,
};
use brain_protocol::{
    EncodeRequest, EncodeResponse, EntityCreateRequest, EntityTypeListRequest, ForgetRequest,
    MemoryInspectRequest, RecallRequest, RetrieverNameWire, SchemaScope, SchemaUploadRequest,
    ServerRequestId, SpaceCreateRequest, SpaceStatusRequest, TxnBeginRequest, WaitMode,
};
use brain_server::config;
use brain_server::shard::{keys, tantivy_recovery::lexical_identity};
use brain_storage::SpaceIdentity;
use redb::ReadableTable;
use tantivy::directory::INDEX_WRITER_LOCK;
use tantivy::Directory;

mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, namespace_paths, Client, Space, POLL_DEADLINE, POLL_INTERVAL,
};
use support_extraction_provider::Provider;
use support_harness::{stub_dispatcher, ProviderKey, Server};
use TraceReadBackend::{NativePostings, Tantivy};

const SPACE: Space = Space::new("test", "lexical");
const SESSION: u64 = 17;
const SPEAKER: &str = "Mira Cole";
const ENTITY: &str = "Meridian";
const CUE: &str = "quartz beacon";
const ADJACENT: &str = "quartz beacon linen copper cedar marble velvet amber";
const DISTANT: &str = "quartz linen copper cedar marble velvet amber beacon";
const EXTRA: &str = "quartz beacon current";
const REPLACEMENT: &str = "quartz beacon revised";
const TXN: [u8; 16] = [7; 16];
const BLOCKED_COMMIT_MS: u64 = 3_600_000;
const TIMEOUT: Duration = Duration::from_secs(120);

async fn start(root: &Path, commit_ms: u64, provider: &Provider) -> (Server, Client) {
    let server = support_harness::start_with_provider_from_config(
        root,
        stub_dispatcher(),
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-memory-lexical",
        },
        |cfg| {
            cfg.index.tantivy_commit_n = 1024;
            cfg.index.tantivy_commit_ms = commit_ms;
            cfg.rerank.enabled = false;
        },
    )
    .await;
    let token = server.mint(
        SPACE.namespace,
        SPACE.id(),
        brain_metadata::api_keys::bits::FULL,
    );
    let client = Client::connect_with_token(&server, &token).await;
    (server, client)
}

async fn encode(
    client: &mut Client,
    text: &str,
    creator: &str,
    session_id: u64,
    created_at: u64,
    txn_id: Option<[u8; 16]>,
) -> EncodeResponse {
    match client
        .call(RequestBody::Encode(EncodeRequest {
            source_context: Some(
                (&SourceContext::new(
                    SourceContextParts {
                        created_at: Some(
                            CreatedAt::new(
                                TimePoint::Instant(i128::from(created_at)),
                                TimePrecision::Nanos,
                                None,
                            )
                            .unwrap(),
                        ),
                        creator: Some(SourceIdentity::new(creator.into()).unwrap()),
                        submitter: None,
                        audience: Vec::new(),
                        source: None,
                        attachments: Vec::new(),
                        lang: None,
                        region: None,
                        segments: Vec::new(),
                    },
                    text,
                )
                .unwrap())
                    .into(),
            ),
            text: text.into(),
            session_id,
            txn_id,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: true,
        }))
        .await
        .1
    {
        ResponseBody::Encode(response) => response,
        other => panic!("ENCODE {text:?}: {other:?}"),
    }
}

fn recall_request(cue: &str, txn_id: Option<[u8; 16]>) -> RecallRequest {
    RecallRequest {
        scope: Default::default(),
        trace: true,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 20,
        confidence_threshold: 0.0,
        session_filter: Some(vec![SESSION]),
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id,
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

async fn recall(client: &mut Client, txn_id: Option<[u8; 16]>) -> RecallResponseFrame {
    match client
        .call(RequestBody::Recall(recall_request(CUE, txn_id)))
        .await
        .1
    {
        ResponseBody::Recall(response) => response,
        other => panic!("RECALL: {other:?}"),
    }
}

fn detail(response: &RecallResponseFrame) -> &MultihopRecallTrace {
    response
        .trace
        .as_ref()
        .expect("RECALL trace")
        .diagnostics
        .multihop
        .as_ref()
        .expect("structured trace")
}

async fn reader_parity(client: &mut Client, id: u128) -> InspectReaderParity {
    let response = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: id,
            act_as: None,
            trace: true,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
        }))
        .await
        .1;
    let ResponseBody::MemoryInspect(response) = response else {
        panic!("MEMORY_INSPECT: {response:?}")
    };
    response
        .diagnostics
        .expect("inspection trace")
        .reader_parity
        .expect("reader parity")
        .rows
        .into_iter()
        .find(|row| row.backend == Tantivy && row.index == InspectReaderIndex::MemoryText)
        .expect("memory searcher parity")
}

async fn forget(client: &mut Client, id: u128, txn_id: Option<[u8; 16]>) {
    let response = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id: id,
            mode: ForgetMode::Soft,
            txn_id,
            act_as: None,
        }))
        .await
        .1;
    assert!(
        matches!(response, ResponseBody::Forget(forgotten)
        if forgotten.memory_id == id && !forgotten.was_already_forgotten),
        "{response:?}"
    );
}

fn assert_recall(
    response: &RecallResponseFrame,
    expected: &[(u128, TraceReadBackend)],
    fallback: Option<RecallTraceLexicalFallback>,
) -> Vec<u128> {
    assert!(response.is_final);
    let trace = response.trace.as_ref().expect("RECALL trace");
    let detail = detail(response);
    let lanes = &detail.lanes.as_ref().expect("lane trace").rows;
    assert_eq!(
        lanes
            .iter()
            .filter_map(|row| row.lexical_fallback)
            .collect::<Vec<_>>(),
        fallback.into_iter().collect::<Vec<_>>(),
    );
    let ranks = &detail.ranks.as_ref().expect("rank trace").rows;
    let mut ranked: Vec<_> = ranks
        .iter()
        .filter(|row| row.lane == Some(RecallTraceLane::MemoryLexical))
        .map(|row| (row.raw_rank.unwrap(), row.memory_id, row.backend.unwrap()))
        .collect();
    ranked.sort_unstable_by_key(|row| row.0);
    assert_eq!(ranked.len(), expected.len());
    for (backend, count) in [NativePostings, Tantivy].map(|backend| {
        (
            backend,
            expected
                .iter()
                .filter(|(_, source)| *source == backend)
                .count() as u64,
        )
    }) {
        let observations: Vec<_> = lanes
            .iter()
            .filter(|row| {
                row.lane == RecallTraceLane::MemoryLexical
                    && row.work == RecallTraceWork::Candidates
                    && row.backend == Some(backend)
            })
            .map(|row| row.consumed)
            .collect();
        let wanted = if backend == Tantivy && fallback.is_some() {
            vec![]
        } else {
            vec![count]
        };
        assert_eq!(observations, wanted, "{backend:?} candidates");
    }
    let fusion = &trace.fusion.as_ref().expect("fusion trace").items;
    assert_eq!(fusion.len(), expected.len());
    for (position, &(rank, id, backend)) in ranked.iter().enumerate() {
        assert_eq!(rank as usize, position + 1);
        assert_eq!(ranked.iter().filter(|row| row.1 == id).count(), 1);
        assert!(
            expected.contains(&(id, backend)),
            "unexpected {id:032x} from {backend:?}"
        );
        let mut records = fusion.iter().filter(|item| item.memory_id == id);
        let item = records.next().expect("fused lexical result");
        assert!(records.next().is_none());
        let [(RetrieverNameWire::Lexical, contribution)] = item.lane_scores.as_slice() else {
            panic!(
                "expected one lexical RRF contribution: {:?}",
                item.lane_scores
            );
        };
        let score = 1.0 / (brain_planner::retrieval::fusion::DEFAULT_K + rank) as f32;
        assert!(*contribution > 0.0, "raw lexical score");
        let before_weight = trace
            .diagnostics
            .scores
            .iter()
            .find(|score| score.memory_id == id)
            .unwrap()
            .before_weight;
        assert!(
            (before_weight - f64::from(score)).abs() < 1e-7,
            "one lexical RRF vote"
        );
    }
    let mut returned: Vec<_> = response.memories.iter().map(|row| row.memory_id).collect();
    returned.sort_unstable();
    let mut expected_ids: Vec<_> = expected.iter().map(|&(id, _)| id).collect();
    expected_ids.sort_unstable();
    assert_eq!(returned, expected_ids);
    ranked.into_iter().map(|(_, id, _)| id).collect()
}

struct OfflineGeneration {
    identity: SpaceIdentity,
    address: SpaceAddress,
    keys: Arc<GenerationReadKeys>,
    ring: Arc<KeyRing>,
    custody: Arc<dyn GenerationKeyReader + Send + Sync>,
    records: ResidentSpaceRecords,
    indexes: Arc<LexicalIndexes>,
}

impl OfflineGeneration {
    fn open(root: &Path) -> Self {
        let shard_root = root.join("0");
        let paths = namespace_paths(root, SPACE.namespace, None);
        let control = MetadataDb::open(paths.metadata_db()).unwrap();
        let shard = Arc::new(MetadataDb::open(shard_root.join("metadata.redb")).unwrap());
        let stores = NamespaceStores::try_new(shard, &shard_root).unwrap();
        let catalog = stores.catalog().clone();
        let namespace = stores.admit_namespace(SPACE.namespace).unwrap();
        let source = keys::open(
            &config::KeystoreConfig {
                dir: Some(root.join("keystore")),
                replica_dir: Some(root.join("destruction-log")),
                signing_seed: None,
            },
            root,
            None,
        )
        .unwrap();
        let (_, mut custody, ring) = source
            .open_generation_custody_existing(&paths)
            .unwrap()
            .into_parts();
        let space = SpaceId::from(SPACE.id());
        let selected = select_active_space(
            &control,
            &catalog,
            namespace,
            space,
            &mut custody,
            &ring,
            NonZeroU64::MIN,
        )
        .unwrap();
        let identity = selected.identity();
        let brain_metadata::PlacementState::Active(evidence) = selected.placement().state() else {
            panic!("fixture must retain its active placement");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let pin = selected.pin().unwrap();
        let custody = Arc::new(custody);
        let generation_keys = Arc::new(
            GenerationReadKeys::open(
                identity,
                binding,
                ring.clone(),
                custody.clone(),
                NonZeroUsize::MIN,
            )
            .unwrap(),
        );
        let records = ResidentSpaceRecords::open(
            pin,
            namespace,
            &catalog,
            NonZeroUsize::new(1024 * 1024).unwrap(),
        )
        .unwrap();
        let dirs = lexical_dirs_for_tests(catalog, [(namespace, generation_keys.clone())]);
        Self {
            identity,
            address: SpaceAddress::new(namespace, space),
            keys: generation_keys,
            ring,
            custody,
            records,
            indexes: Arc::new(LexicalIndexes::new(
                dirs,
                1,
                WriterPermits::new(
                    1,
                    std::time::Duration::from_millis(
                        brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS,
                    ),
                ),
            )),
        }
    }

    fn physical(&self) -> LexicalGenerationIdentity {
        lexical_identity(self.identity).unwrap()
    }

    fn rows(&self, ids: &[u128]) -> Vec<MemoryMetadata> {
        self.records
            .try_read(self.identity)
            .unwrap()
            .with_scoped_snapshot(
                |err| panic!("read lexical fixture records: {err}"),
                |txn, _| {
                    let table = txn.open_table(MEMORIES_TABLE).unwrap();
                    Ok::<_, ()>(
                        ids.iter()
                            .map(|id| table.get(id.to_be_bytes()).unwrap().unwrap().value())
                            .collect(),
                    )
                },
            )
            .unwrap()
    }

    fn applied_lsn(&self) -> u64 {
        self.records
            .try_read(self.identity)
            .unwrap()
            .with_scoped_snapshot(
                |err| panic!("read lexical fixture frontier: {err}"),
                |txn, _| {
                    let table = txn.open_table(NEXT_LSN_TABLE).unwrap();
                    let next_lsn = table.get(()).unwrap().unwrap().value();
                    Ok::<_, ()>(next_lsn - 1)
                },
            )
            .unwrap()
    }

    fn check_reader(&self, query: &LexicalQuery) -> (Vec<(u128, f32)>, Option<LexicalFrontier>) {
        let (hits, frontier) = TantivyLexicalRetriever::new(self.indexes.clone())
            .retrieve_memory(
                self.address,
                self.physical(),
                query,
                &LexicalRetrieverConfig::default(),
            )
            .unwrap()
            .into_parts();
        let hits = hits
            .into_iter()
            .map(|item| match item.id {
                RankedItemId::Memory(id) => (id.raw(), item.score),
                other => panic!("expected memory hit: {other:?}"),
            })
            .collect();
        (hits, frontier)
    }
}

fn attach_entity(root: &Path, entity: EntityId, ids: &[u128]) {
    use brain_metadata::entity::ops::MentionWrite;

    let (identity, records_path) = active_records(root, SPACE, None);
    let (memory_path, keys, rows) = {
        let generation = OfflineGeneration::open(root);
        assert_eq!(generation.identity, identity);
        (
            generation
                .indexes
                .dirs()
                .dir(generation.address, LexicalScope::MemoryText)
                .unwrap(),
            generation.keys.clone(),
            generation.rows(ids),
        )
    };
    let db = MetadataDb::open(records_path).unwrap();
    let write = db.write_txn().unwrap();
    for row in rows {
        let mention = MentionWrite::named(
            row.subject().unwrap(),
            SessionId(row.session_id),
            row.memory_id(),
            row.ingested_at,
            ENTITY,
        );
        entity_mention_record(&write, keys.as_ref(), entity, &mention).unwrap();
    }
    write.commit().unwrap();
    std::fs::remove_dir_all(memory_path).unwrap();
}

fn check_fields(
    generation: &OfflineGeneration,
    entity: EntityId,
    adjacent: u128,
    distant: u128,
    lsn: u64,
) {
    let rows = generation.rows(&[adjacent, distant]);
    let filters = LexicalFilters {
        speaker: Some("  MIRA COLE  ".into()),
        session_ids: vec![SESSION],
        entity_ids: vec![entity],
        ..Default::default()
    };
    let terms = vec!["quartz".into(), "beacon".into()];
    let broad = LexicalQuery {
        terms: terms.clone(),
        filters,
        ..Default::default()
    };
    let (mut plain, stamp) = generation.check_reader(&broad);
    let stamp = stamp.expect("reopened authenticated frontier");
    assert_eq!(stamp.identity(), generation.physical());
    assert_eq!(stamp.through_lsn(), lsn);
    assert_eq!(stamp.through_for(generation.physical(), lsn - 1), None);
    plain.sort_unstable_by_key(|row| row.0);
    assert_eq!(
        plain.iter().map(|row| row.0).collect::<Vec<_>>(),
        [adjacent.min(distant), adjacent.max(distant)]
    );
    assert!((plain[0].1 - plain[1].1).abs() < 1e-6);

    let mut positional = LexicalQuery {
        content_terms: terms,
        ..broad
    };
    let (ranked, committed) = generation.check_reader(&positional);
    assert_eq!(committed, Some(stamp));
    let [(first, first_score), (second, second_score)] = ranked.as_slice() else {
        panic!("expected two positional matches: {ranked:?}");
    };
    assert_eq!((*first, *second), (adjacent, distant));
    assert!(first_score > second_score);
    assert!(second_score > &0.0);

    let record_time = rows[0].ingested_at;
    let source = rows[0]
        .open_source_context(Some(generation.keys.as_ref()), ADJACENT)
        .unwrap()
        .expect("dated memory source");
    let created_at = source.created_at().unwrap();
    assert_eq!(
        created_at,
        &CreatedAt::new(TimePoint::Instant(100), TimePrecision::Nanos, None).unwrap()
    );
    let TimePoint::Instant(nanos) = created_at.value() else {
        panic!("source time must be an instant");
    };
    let source_time = u64::try_from(nanos).unwrap();
    assert_ne!(record_time, source_time);
    positional.filters.record_time_ns = Some(record_time..=record_time);
    assert_eq!(
        generation
            .check_reader(&positional)
            .0
            .iter()
            .map(|row| row.0)
            .collect::<Vec<_>>(),
        [adjacent]
    );
    positional.filters.record_time_ns = Some(source_time..=source_time);
    assert!(generation.check_reader(&positional).0.is_empty());
    positional.filters.record_time_ns = None;
    positional.filters.event_time_ns = Some(source_time..=source_time);
    assert!(generation.check_reader(&positional).0.is_empty());
    positional.filters.event_time_ns = Some(record_time..=record_time);
    assert!(generation.check_reader(&positional).0.is_empty());
    positional.filters.event_time_ns = None;
    positional
        .filters
        .entity_ids
        .push(EntityId::from([0x31; 16]));
    assert!(generation.check_reader(&positional).0.is_empty());
}

async fn assert_committed_id_collision_refused(
    generation: &OfflineGeneration,
    context_root: &Path,
    target: u128,
) {
    let row = generation.rows(&[target]).remove(0);
    let source_context = generation
        .records
        .try_read(generation.identity)
        .unwrap()
        .with_scoped_snapshot(
            |err| panic!("read lexical fixture source: {err}"),
            |txn, scope| {
                let text =
                    brain_metadata::TextReader::open(txn, Some(generation.keys.as_ref()), scope)
                        .unwrap()
                        .get_string_of_row(&row)
                        .unwrap()
                        .unwrap();
                Ok::<_, ()>(
                    row.open_source_context(Some(generation.keys.as_ref()), &text)
                        .unwrap(),
                )
            },
        )
        .unwrap();
    let store = Arc::new(TxnStore::new());
    let authority = TxnAuthority::new(
        generation.identity,
        generation.address.namespace(),
        generation.address.space(),
        SPACE.name.into(),
        row.subject(),
        row.tier().unwrap(),
        [3; 16],
    )
    .unwrap();
    store.begin_scoped(TXN, 30, authority.clone()).unwrap();
    let creator = brain_index::tantivy_shard::normalize_speaker_name(SPEAKER);
    let mut fingerprint = blake3::Hasher::new_derive_key("brain encode speaker content");
    fingerprint.update(&(creator.len() as u64).to_be_bytes());
    fingerprint.update(creator.as_bytes());
    fingerprint.update(REPLACEMENT.as_bytes());
    let content_hash = *fingerprint.finalize().as_bytes();
    store
        .with_scoped_buffer(TXN, &authority, |buffer| {
            buffer.push_encode(BufferedEncode {
                source_context,
                source: None,
                memory_id: row.memory_id(),
                text: REPLACEMENT.into(),
                vector: [0.0; brain_embed::VECTOR_DIM],
                edges: Vec::new(),
                kind: row.kind().unwrap(),
                session_id: SessionId(row.session_id),
                salience_initial: row.salience_initial,
                fingerprint: row.embedding_model_fp,
                request_id: [4; 16],
                request_hash: [5; 32],
                content_hash,
                space_id: generation.address.space(),
                subject: row.subject().map(|subject| {
                    brain_metadata::tables::memory::MemorySubject::new(subject).unwrap()
                }),
                tier: row.tier().unwrap(),
                metadata: row,
            })
        })
        .unwrap();
    let caller = RequestCaller::from_scope(
        generation.address.space(),
        [3; 16],
        [2; 16],
        SPACE.namespace.into(),
        brain_metadata::api_keys::bits::FULL,
    )
    .with_space_string(SPACE.name.into());
    let ctx = keyed_ops_context_for_tests(stub_dispatcher(), context_root)
        .ctx
        .with_lexical_retriever(Arc::new(TantivyLexicalRetriever::new(
            generation.indexes.clone(),
        )));
    let result = ResidentRecall::prepare(recall_request(CUE, Some(TXN)), &caller, &ctx)
        .await
        .unwrap()
        .with_trace_identity("lexical-fixture", ServerRequestId(1))
        .execute(
            &generation.records.try_read(generation.identity).unwrap(),
            QueryDeadline::new(Instant::now() + Duration::from_secs(10), Arc::default()),
            Some(RecallTxnContext::new(TXN, authority, store)),
            |_| {
                GenerationReadKeys::open(
                    generation.identity,
                    generation.keys.binding(),
                    generation.ring.clone(),
                    generation.custody.clone(),
                    NonZeroUsize::MIN,
                )
            },
        );
    assert!(
        matches!(
            result,
            Err(OpError::RecallPlan(QueryExecutionError::InvalidRecallPlan))
        ),
        "{result:?}"
    );
}

async fn wait_for_space_settlement(client: &mut Client, lsn: u64) {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let (_, body) = client
                .call(RequestBody::SpaceStatus(SpaceStatusRequest {
                    act_as: None,
                }))
                .await;
            let ResponseBody::SpaceStatus(status) = body else {
                panic!("SPACE_STATUS: {body:?}");
            };
            assert_eq!(status.failed_writes, 0, "{status:?}");
            if status.settled && status.settled_through_lsn >= lsn {
                break;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("space did not settle through write {lsn}"));
}

async fn wait_for_memory_frontier(client: &mut Client, encoded: &EncodeResponse) {
    let deadline = tokio::time::Instant::now() + POLL_DEADLINE;
    loop {
        let reader = tokio::time::timeout_at(deadline, reader_parity(client, encoded.memory_id))
            .await
            .expect("MEMORY_INSPECT answered within the frontier deadline");
        if reader.state == InspectReaderState::Visible
            && reader.reader_frontier == Some(reader.records_frontier)
            && reader.records_frontier >= encoded.lsn
        {
            return;
        }
        assert!(
            tokio::time::Instant::now() + POLL_INTERVAL < deadline,
            "expected Tantivy coverage through the settled records frontier: {reader:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

#[tokio::test]
async fn memory_lexical_lane_runs_on_settled_space() {
    support_harness::install_multi_namespace_bounds();
    let root = tempfile::tempdir().unwrap();
    tokio::time::timeout(TIMEOUT, exercise_settled_memory_lane(root.path()))
        .await
        .expect("settled memory lane fixture finishes");
}

async fn exercise_settled_memory_lane(data: &Path) {
    let provider = Provider::scripted(|_| Some(serde_json::json!({"assertions": []}))).await;
    let commit_ms = brain_ops::index::text_indexer::DEFAULT_COMMIT_MS;
    let (server, mut client) = start(data, commit_ms, &provider).await;
    let (_, created) = client
        .call(RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        }))
        .await;
    assert!(matches!(created, ResponseBody::SpaceCreate(response) if response.created));
    let first = encode(&mut client, ADJACENT, SPEAKER, SESSION, 100, None).await;
    let other_session = encode(&mut client, DISTANT, SPEAKER, SESSION + 1, 200, None).await;
    wait_for_space_settlement(&mut client, other_session.lsn).await;
    wait_for_memory_frontier(&mut client, &first).await;
    let recalled = recall(&mut client, None).await;
    assert_recall(&recalled, &[(first.memory_id, Tantivy)], None);
    assert_eq!(recalled.memories[0].ingested_at, first.ingested_at);
    drop(client);
    server.stop().await;

    let admission = {
        let generation = OfflineGeneration::open(data);
        generation
            .indexes
            .dirs()
            .admit(
                generation.address,
                generation.physical(),
                LexicalScope::MemoryText,
            )
            .unwrap()
    };
    let (server, mut client) = start(data, commit_ms, &provider).await;
    let original = std::fs::metadata(admission.path()).unwrap();
    let directory = EncryptedDirectory::open(admission.clone()).unwrap();
    let writer_lock = directory
        .acquire_lock(&INDEX_WRITER_LOCK)
        .expect("hold the live memory writer lock before ingest");

    let recovered = encode(&mut client, EXTRA, SPEAKER, SESSION, 300, None).await;
    assert!(recovered.lsn > other_session.lsn);
    wait_for_space_settlement(&mut client, recovered.lsn).await;
    wait_for_memory_frontier(&mut client, &recovered).await;
    let replacement = std::fs::metadata(admission.path()).unwrap();
    assert_ne!(
        (original.dev(), original.ino()),
        (replacement.dev(), replacement.ino()),
        "checkout failure must rebuild the locked memory index"
    );
    drop(writer_lock);
    assert_recall(
        &recall(&mut client, None).await,
        &[(first.memory_id, Tantivy), (recovered.memory_id, Tantivy)],
        None,
    );
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn memory_lexical_frontier_fallback_and_single_vote() {
    support_harness::install_multi_namespace_bounds();
    let root = tempfile::tempdir().unwrap();
    tokio::time::timeout(TIMEOUT, exercise_lexical_frontier(root.path()))
        .await
        .expect("lexical fixture reaches each commit boundary");
}

async fn exercise_lexical_frontier(data: &Path) {
    let provider = Provider::scripted(|_| Some(serde_json::json!({"assertions": []}))).await;
    let (server, mut client) = start(
        data,
        brain_ops::index::text_indexer::DEFAULT_COMMIT_MS,
        &provider,
    )
    .await;
    assert!(matches!(
        client.call(RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        })).await.1,
        ResponseBody::SpaceCreate(response) if response.created
    ));
    let (_, schema) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: format!(
                "namespace {}\ndefine entity_type Person {{}}\n",
                SPACE.namespace
            ),
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(schema, ResponseBody::SchemaUpload(ref result) if result.validation_errors.is_empty()),
        "{schema:?}"
    );
    let (_, types) = client
        .call(RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }))
        .await;
    let ResponseBody::EntityTypeList(types) = types else {
        panic!("ENTITY_TYPE_LIST: {types:?}");
    };
    let entity_type_id = types
        .items
        .iter()
        .find(|entry| entry.type_qname == "test:Person")
        .expect("space-local Person type")
        .entity_type_id;
    let entity = match client
        .call(RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id,
            canonical_name: ENTITY.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        }))
        .await
        .1
    {
        ResponseBody::EntityCreate(response) => EntityId::from(response.entity_id),
        other => panic!("ENTITY_CREATE: {other:?}"),
    };
    let near = encode(&mut client, ADJACENT, SPEAKER, SESSION, 100, None).await;
    let far = encode(&mut client, DISTANT, SPEAKER, SESSION, 200, None).await;
    let speaker = encode(
        &mut client,
        "quartz beacon garnet",
        "Mira Cole Jr",
        SESSION,
        100,
        None,
    )
    .await;
    let session = encode(
        &mut client,
        "quartz beacon cobalt",
        SPEAKER,
        SESSION + 1,
        100,
        None,
    )
    .await;
    let unlinked = encode(
        &mut client,
        "quartz beacon maple",
        SPEAKER,
        SESSION,
        100,
        None,
    )
    .await;
    wait_for_space_settlement(&mut client, unlinked.lsn).await;
    drop(client);
    server.stop().await;

    attach_entity(
        data,
        entity,
        &[
            near.memory_id,
            far.memory_id,
            speaker.memory_id,
            session.memory_id,
        ],
    );
    let settled_lsn = OfflineGeneration::open(data).applied_lsn();
    let (server, mut client) = start(data, BLOCKED_COMMIT_MS, &provider).await;
    let baseline = recall(&mut client, None).await;
    let settled = [
        near.memory_id,
        far.memory_id,
        speaker.memory_id,
        unlinked.memory_id,
    ];
    let expected = settled.map(|id| (id, Tantivy));
    let baseline_order = assert_recall(&baseline, &expected, None);
    let frontier = detail(&baseline).identity.records_frontier;
    assert_eq!(frontier, settled_lsn);
    assert!(frontier >= unlinked.lsn);
    let settled_reader = reader_parity(&mut client, near.memory_id).await;
    assert_eq!(settled_reader.state, InspectReaderState::Visible);
    assert_eq!(settled_reader.reader_frontier, Some(frontier));
    assert_eq!(
        settled_reader.reader_generation_id,
        Some(detail(&baseline).identity.generation_id)
    );
    let clauses = &detail(&baseline)
        .clauses
        .as_ref()
        .expect("weak-slot clauses")
        .rows;
    assert!(clauses
        .iter()
        .any(|row| row.field == TracePostingField::Body
            && row.kind == RecallTraceClauseKind::Term
            && row.label.as_deref() == Some("quartz")));
    assert!(clauses
        .iter()
        .all(|row| !matches!(row.kind, RecallTraceClauseKind::Phrase { .. })));
    assert_eq!(
        assert_recall(&recall(&mut client, None).await, &expected, None),
        baseline_order
    );

    let recent = encode(&mut client, EXTRA, SPEAKER, SESSION, 300, None).await;
    assert!(recent.lsn > frontier);
    let lagging_reader = reader_parity(&mut client, recent.memory_id).await;
    assert_eq!(lagging_reader.state, InspectReaderState::Pending);
    assert!(lagging_reader.records_frontier >= recent.lsn);
    assert_eq!(
        lagging_reader.reader_frontier,
        settled_reader.reader_frontier
    );
    assert_eq!(
        lagging_reader.reader_generation_id,
        settled_reader.reader_generation_id
    );
    let mut mixed = expected.to_vec();
    mixed.push((recent.memory_id, NativePostings));
    let mixed_recall = recall(&mut client, None).await;
    assert!(detail(&mixed_recall).identity.records_frontier >= lagging_reader.records_frontier);
    let mixed_order = assert_recall(&mixed_recall, &mixed, None);
    assert_eq!(
        assert_recall(&recall(&mut client, None).await, &mixed, None),
        mixed_order
    );

    assert!(matches!(
        client.call(RequestBody::TxnBegin(TxnBeginRequest { txn_id: TXN, timeout_seconds: 30, act_as: None })).await.1,
        ResponseBody::TxnBegin(response) if response.txn_id == TXN
    ));
    let pending = encode(&mut client, REPLACEMENT, SPEAKER, SESSION, 400, Some(TXN)).await;
    assert_ne!(pending.memory_id, speaker.memory_id);
    forget(&mut client, speaker.memory_id, Some(TXN)).await;
    let overlay_expected: Vec<_> = mixed
        .iter()
        .copied()
        .filter(|(id, _)| *id != speaker.memory_id)
        .chain([(pending.memory_id, NativePostings)])
        .collect();
    let overlay = recall(&mut client, Some(TXN)).await;
    assert_recall(&overlay, &overlay_expected, None);
    assert_eq!(
        overlay
            .memories
            .iter()
            .find(|hit| hit.memory_id == pending.memory_id)
            .unwrap()
            .text,
        REPLACEMENT
    );
    let overlay_identity = detail(&overlay)
        .identity
        .overlay
        .as_ref()
        .expect("transaction overlay trace");
    assert_eq!(overlay_identity.transaction_id, TXN);
    assert_eq!(overlay_identity.frontier, 2);
    assert_eq!(
        assert_recall(&recall(&mut client, None).await, &mixed, None),
        mixed_order
    );
    drop(client);
    server.stop().await;

    let (memory_path, committed_lsn) = {
        let generation = OfflineGeneration::open(data);
        let committed_lsn = generation.applied_lsn();
        assert!(committed_lsn >= recent.lsn);
        check_fields(
            &generation,
            entity,
            near.memory_id,
            far.memory_id,
            committed_lsn,
        );
        let dirs = generation.indexes.dirs();
        let index = generation
            .indexes
            .get_existing_generation(generation.address, generation.physical())
            .unwrap()
            .expect("committed index");
        let handle = &index.memory_text;
        let foreign = LexicalGenerationIdentity::new(
            *generation.physical().namespace(),
            *generation.physical().space(),
            [0x62; 16],
        )
        .unwrap();
        let mut writer = handle
            .index
            .writer::<tantivy::TantivyDocument>(50_000_000)
            .unwrap();
        let mut commit = writer.prepare_commit().unwrap();
        commit.set_payload(
            &LexicalCoverage::Complete(recent.lsn).payload(foreign, LexicalScope::MemoryText),
        );
        commit.commit().unwrap();
        let query = LexicalQuery {
            terms: vec!["quartz".into()],
            ..Default::default()
        };
        let (hits, frontier) = generation.check_reader(&query);
        assert_eq!(hits.len(), 6);
        assert_eq!(
            frontier, None,
            "a committed payload for another generation certifies no coverage"
        );
        (
            dirs.dir(generation.address, LexicalScope::MemoryText)
                .unwrap(),
            committed_lsn,
        )
    };

    // A memory-text index whose coverage certifies another generation proves
    // nothing about this one, so the space rebuilds it at open: recall answers
    // from the rebuilt index with no fallback, and its reader covers every
    // record the space holds.
    let (server, mut client) = start(data, BLOCKED_COMMIT_MS, &provider).await;
    let mut live: Vec<_> = settled.into_iter().chain([recent.memory_id]).collect();
    let rebuilt_at_open: Vec<_> = live.iter().map(|&id| (id, Tantivy)).collect();
    let rebuilt_order = assert_recall(&recall(&mut client, None).await, &rebuilt_at_open, None);
    assert_eq!(
        assert_recall(&recall(&mut client, None).await, &rebuilt_at_open, None),
        rebuilt_order
    );
    let reader = reader_parity(&mut client, recent.memory_id).await;
    assert_eq!(reader.state, InspectReaderState::Visible);
    assert_eq!(reader.reader_frontier, Some(committed_lsn));
    forget(&mut client, speaker.memory_id, None).await;
    live.retain(|id| *id != speaker.memory_id);
    let after_delete = recall(&mut client, None).await;
    assert_recall(
        &after_delete,
        &live.iter().map(|&id| (id, Tantivy)).collect::<Vec<_>>(),
        None,
    );
    let deleted_at = detail(&after_delete).identity.records_frontier;
    assert!(deleted_at > recent.lsn);
    drop(client);
    server.stop().await;

    std::fs::remove_dir_all(memory_path).unwrap();
    let (server, mut client) = start(data, BLOCKED_COMMIT_MS, &provider).await;
    let rebuilt: Vec<_> = live.iter().map(|&id| (id, Tantivy)).collect();
    assert_recall(&recall(&mut client, None).await, &rebuilt, None);
    let reader = reader_parity(&mut client, recent.memory_id).await;
    assert_eq!(reader.state, InspectReaderState::Visible);
    assert_eq!(reader.reader_frontier, Some(deleted_at));
    assert_eq!(
        reader.reader_generation_id,
        settled_reader.reader_generation_id
    );
    drop(client);
    server.stop().await;

    let data = data.to_path_buf();
    tokio::task::spawn_blocking(move || {
        run_in_glommio(move || async move {
            let context_root = tempfile::tempdir().unwrap();
            let generation = OfflineGeneration::open(&data);
            assert_committed_id_collision_refused(&generation, context_root.path(), near.memory_id)
                .await;
        });
    })
    .await
    .expect("transaction fixture executor");
}
