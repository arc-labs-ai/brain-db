//! Tests for the statement text indexer worker.
//!
//! Same runtime discipline as `super::super::memory::tests` — both
//! production and tests run under Glommio.

use std::time::Duration;

use brain_core::{SpaceId, StatementId, StatementKind};
use brain_index::{IndexStatus, SpaceAddress, SpaceLexical};
use glommio::timer::sleep;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::Value;
use tantivy::TantivyDocument;
use tempfile::TempDir;

use brain_metadata::{RowScope, SpaceStatementDocument};

use crate::index::text_indexer::{
    statement::{
        confidence_bucket, run_statement_text_indexer, CanonicalFactDocument,
        StatementTextDispatcher, StatementTextOp,
    },
    CommitPolicy,
};
use crate::test_support::run_in_glommio;

/// The namespace these fixtures write into. A memory id packs its namespace,
/// so the fixture ids and this constant must agree or the indexer routes the
/// op to a different namespace's index than the test reads.
const NS: brain_core::NamespaceId = brain_core::NamespaceId::SYSTEM;

/// The space these fixtures write into.
fn home_space() -> SpaceId {
    SpaceId::from([0x2Au8; 16])
}

fn home() -> SpaceAddress {
    SpaceAddress::new(NS, home_space())
}

/// A canonical fact document for `document` in `namespace`'s copy of its space.
fn fact(namespace: brain_core::NamespaceId, document: SpaceStatementDocument) -> StatementTextOp {
    StatementTextOp::UpsertFact(CanonicalFactDocument {
        scope: RowScope::new(namespace, document.space),
        document,
        sources: Vec::new(),
    })
}

fn fresh_shard() -> (
    TempDir,
    std::sync::Arc<brain_index::LexicalIndexes>,
    brain_index::IndexHandle,
) {
    let (dir, _, indexes, handle) = fresh_shard_with_dirs();
    (dir, indexes, handle)
}

fn fresh_shard_with_dirs() -> (
    TempDir,
    std::sync::Arc<crate::index::text_indexer::ShardLexicalDirs>,
    std::sync::Arc<brain_index::LexicalIndexes>,
    brain_index::IndexHandle,
) {
    fresh_shard_with_spaces(&[], brain_core::bounds::active().text_writers_per_shard)
}

/// A fresh shard whose lexical registry holds the home space and `others`.
fn fresh_shard_with_spaces(
    others: &[SpaceAddress],
    writer_permits: usize,
) -> (
    TempDir,
    std::sync::Arc<crate::index::text_indexer::ShardLexicalDirs>,
    std::sync::Arc<brain_index::LexicalIndexes>,
    brain_index::IndexHandle,
) {
    let dir = TempDir::new().expect("tempdir");
    let catalog =
        brain_storage::NamespaceCatalog::reconcile(dir.path(), &[(NS.raw(), "brain".into())])
            .expect("reconcile fresh shard catalog");
    let dirs = crate::test_support::lexical_addresses_for_tests(
        catalog,
        std::iter::once(home()).chain(others.iter().copied()),
    );
    let startup = SpaceLexical::open(dirs.as_ref(), home()).expect("open");
    assert!(
        matches!(startup.statements_status, IndexStatus::NeedsRebuild { .. }),
        "an empty lexical directory means the space's rows have not been indexed, which a rebuild is what settles",
    );
    let indexes = crate::index::text_indexer::lexical_indexes_sized(
        dirs.clone(),
        writer_permits,
        crate::index::text_indexer::CommitPolicy::default(),
    );
    let handle = indexes
        .get(home())
        .expect("get lexical space")
        .statements
        .clone();
    (dir, dirs, indexes, handle)
}

fn spawn_drain(
    indexes: std::sync::Arc<brain_index::LexicalIndexes>,
    policy: CommitPolicy,
) -> (StatementTextDispatcher, glommio::Task<()>) {
    let (dispatcher, rx) = StatementTextDispatcher::default_channel();
    let ready = dispatcher.ready().clone();
    let (stop_tx, stop_rx) = flume::bounded::<()>(1);
    let (_control_tx, control_rx) = flume::bounded::<crate::index::text_indexer::IndexerControl>(1);
    let task = glommio::spawn_local(async move {
        let _stop_tx = stop_tx;
        // Held so the control channel never closes; see the memory test.
        let _control_tx = _control_tx;
        run_statement_text_indexer(indexes, rx, policy, stop_rx, control_rx, ready).await;
    });
    (dispatcher, task)
}

fn count_hits_on_field(index: &tantivy::Index, field_name: &str, query_text: &str) -> usize {
    let schema = index.schema();
    let field = schema.get_field(field_name).expect("field");
    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let qp = QueryParser::for_index(index, vec![field]);
    let q = qp.parse_query(query_text).expect("parse query");
    let top = searcher
        .search(&q, &TopDocs::with_limit(100).order_by_score())
        .expect("search");
    top.len()
}

#[test]
fn confidence_bucket_round_trip() {
    assert_eq!(confidence_bucket(0.0), 0);
    assert_eq!(confidence_bucket(0.05), 0);
    assert_eq!(confidence_bucket(0.27), 2);
    assert_eq!(confidence_bucket(0.5), 5);
    assert_eq!(confidence_bucket(0.99), 9);
    // Canonical 0..=10 bucketing (shared with the redb index): 1.0 is its
    // own bucket 10, not folded into 9.
    assert_eq!(confidence_bucket(1.0), 10, "1.0 is bucket 10");
    // Defensive: out-of-range inputs clamp.
    assert_eq!(confidence_bucket(-0.5), 0);
    assert_eq!(confidence_bucket(1.5), 10);
}

#[test]
fn dispatch_upsert_then_query_returns_hit() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let id = StatementId::from([7u8; 16]);
        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id,
                    subject_name: "Alice Wong".into(),
                    predicate_id: 42,
                    predicate_name: "lives_in".into(),
                    object_text: "Paris".into(),
                    kind: StatementKind::Fact,
                    confidence: 0.85,
                    extracted_at_unix_ms: 1_700_000_000_000,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");

        drop(dispatcher);
        task.await;

        // Subject + object are TEXT fields routed through the brain
        // analyzer (lowercased + stemmed): `Alice Wong` → `alic wong`
        // (Porter stems both); `Paris` → `pari`.
        assert_eq!(
            count_hits_on_field(&handle.index, "subject_name", "alice"),
            1
        );
        assert_eq!(
            count_hits_on_field(&handle.index, "object_text", "paris"),
            1
        );
        // predicate_name uses the STRING tokenizer — exact match.
        assert_eq!(
            count_hits_on_field(&handle.index, "predicate_name", "lives_in"),
            1
        );
    })
}

#[test]
fn delete_removes_doc() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let id = StatementId::from([13u8; 16]);
        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id,
                    subject_name: "Bob".into(),
                    predicate_id: 1,
                    predicate_name: "works_at".into(),
                    object_text: "Acme".into(),
                    kind: StatementKind::Fact,
                    confidence: 0.6,
                    extracted_at_unix_ms: 0,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(StatementTextOp::Delete {
                namespace: NS,
                space: home_space(),
                id,
            })
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        assert_eq!(count_hits_on_field(&handle.index, "subject_name", "bob"), 0);
    })
}

#[test]
fn supersede_pattern_delete_then_upsert() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let old_id = StatementId::from([1u8; 16]);
        let new_id = StatementId::from([2u8; 16]);

        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id: old_id,
                    subject_name: "Carol".into(),
                    predicate_id: 1,
                    predicate_name: "likes".into(),
                    object_text: "salsa".into(),
                    kind: StatementKind::Preference,
                    confidence: 0.7,
                    extracted_at_unix_ms: 0,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(StatementTextOp::Delete {
                namespace: NS,
                space: home_space(),
                id: old_id,
            })
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id: new_id,
                    subject_name: "Carol".into(),
                    predicate_id: 1,
                    predicate_name: "likes".into(),
                    object_text: "tango".into(),
                    kind: StatementKind::Preference,
                    confidence: 0.9,
                    extracted_at_unix_ms: 1_000,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        assert_eq!(
            count_hits_on_field(&handle.index, "object_text", "salsa"),
            0
        );
        assert_eq!(
            count_hits_on_field(&handle.index, "object_text", "tango"),
            1
        );
    })
}

#[test]
fn commit_by_time_flushes_below_n() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1_000, Duration::from_millis(80));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id: StatementId::from([99u8; 16]),
                    subject_name: "Dora".into(),
                    predicate_id: 1,
                    predicate_name: "owns".into(),
                    object_text: "cabin".into(),
                    kind: StatementKind::Fact,
                    confidence: 0.5,
                    extracted_at_unix_ms: 0,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");

        // The worker commits on its interval, not on a count. Poll rather
        // than sleep a fixed window: see `wait_for_count`.
        let got = wait_for_count(
            || count_hits_on_field(&handle.index, "object_text", "cabin"),
            1,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(got, 1, "the interval commit never landed within 5s");

        drop(dispatcher);
        task.await;
    })
}

#[test]
fn upsert_round_trips_metadata_fields() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let id = StatementId::from([3u8; 16]);
        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id,
                    subject_name: "Eve".into(),
                    predicate_id: 7,
                    predicate_name: "born_in".into(),
                    object_text: "Tokyo".into(),
                    kind: StatementKind::Event,
                    confidence: 0.65,
                    extracted_at_unix_ms: 1_700_000_000_000,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        let schema = handle.index.schema();
        let stmt_id_field = schema.get_field("statement_id").expect("statement_id");
        let predicate_id_field = schema.get_field("predicate_id").expect("predicate_id");
        let reader = handle.index.reader().expect("reader");
        let searcher = reader.searcher();
        let qp = QueryParser::for_index(
            &handle.index,
            vec![schema.get_field("subject_name").expect("subject")],
        );
        let q = qp.parse_query("eve").expect("query");
        let top = searcher
            .search(&q, &TopDocs::with_limit(10).order_by_score())
            .expect("search");
        assert_eq!(top.len(), 1);

        let doc: TantivyDocument = searcher.doc(top[0].1).expect("doc");
        let stored_id_bytes = doc
            .get_first(stmt_id_field)
            .and_then(|v| v.as_bytes())
            .expect("statement_id stored");
        let stored_id_arr: [u8; 16] = stored_id_bytes.try_into().expect("16 bytes");
        let stored_id = StatementId::from(stored_id_arr);
        assert_eq!(stored_id, id);

        // confidence_bucket is INDEXED|FAST but NOT STORED, so
        // `get_first` would return None. Verify by querying the
        // bucket field instead: floor(0.65 * 10) = 6.
        let bucket_qp = QueryParser::for_index(
            &handle.index,
            vec![schema.get_field("confidence_bucket").expect("bucket")],
        );
        let bucket_q = bucket_qp.parse_query("6").expect("query bucket");
        let bucket_hits = searcher
            .search(&bucket_q, &TopDocs::with_limit(10).order_by_score())
            .expect("search bucket");
        assert_eq!(bucket_hits.len(), 1);
        // predicate_id similarly INDEXED-only; query confirms presence.
        let pid_qp = QueryParser::for_index(&handle.index, vec![predicate_id_field]);
        let pid_q = pid_qp.parse_query("7").expect("query predicate_id");
        let pid_hits = searcher
            .search(&pid_q, &TopDocs::with_limit(10).order_by_score())
            .expect("search predicate_id");
        assert_eq!(pid_hits.len(), 1);
    })
}

/// Wait for `probe` to reach `want`, up to `budget`.
///
/// These tests assert that a *time*-triggered commit fires without the count
/// threshold being reached. A fixed `sleep` past the interval expresses that
/// badly: it asserts the drain task was also *scheduled* within that window,
/// which is a property of the machine, not of the commit policy. Under CPU
/// contention it is not, and the test failed while the behaviour it checks
/// was correct.
///
/// Polling keeps the real assertion — nothing committed by count — and drops
/// the accidental one. A run that would have passed still passes in about the
/// same time; one that would have flaked now waits instead.
async fn wait_for_count(mut probe: impl FnMut() -> usize, want: usize, budget: Duration) -> usize {
    let deadline = std::time::Instant::now() + budget;
    loop {
        let got = probe();
        if got >= want || std::time::Instant::now() >= deadline {
            return got;
        }
        sleep(Duration::from_millis(10)).await;
    }
}

/// A statement written in one space is indexed there and a lexical read of
/// another space of the same namespace does not see it; erasing the space
/// removes its statement index directory.
#[test]
fn a_statement_stays_in_its_space_and_leaves_with_it() {
    run_in_glommio(|| async {
        use brain_index::{
            LexicalDirs, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
            TantivyLexicalRetriever,
        };

        let (_dir, dirs, indexes, handle) = fresh_shard_with_dirs();
        let (dispatcher, task) = spawn_drain(
            indexes.clone(),
            CommitPolicy::new(1, Duration::from_secs(60)),
        );
        let space_b = SpaceId::from([0x3Bu8; 16]);
        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id: StatementId::from([21u8; 16]),
                    subject_name: "Farah".into(),
                    predicate_id: 1,
                    predicate_name: "collects".into(),
                    object_text: "astrolabes".into(),
                    kind: StatementKind::Fact,
                    confidence: 0.8,
                    extracted_at_unix_ms: 0,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");
        let got = wait_for_count(
            || count_hits_on_field(&handle.index, "object_text", "astrolabes"),
            1,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(got, 1);

        let retriever = TantivyLexicalRetriever::new(indexes.clone());
        let query = LexicalQuery {
            terms: vec!["astrolabes".into()],
            ..Default::default()
        };
        let cfg = LexicalRetrieverConfig::default();
        let in_b = retriever
            .retrieve(NS, &[space_b], &query, LexicalScope::StatementText, &cfg)
            .expect("read B");
        assert!(in_b.is_empty(), "space B must not see space A's statement");
        let in_a = retriever
            .retrieve(
                NS,
                &[home_space()],
                &query,
                LexicalScope::StatementText,
                &cfg,
            )
            .expect("read A");
        assert_eq!(in_a.len(), 1);

        let dir_a = dirs
            .dir(home(), LexicalScope::StatementText)
            .expect("space A's directory");
        assert!(dir_a.is_dir());
        let (ack_tx, ack_rx) = flume::bounded(1);
        dispatcher
            .dispatch(StatementTextOp::CloseSpace {
                namespace: NS,
                space: home_space(),
                ack: ack_tx,
            })
            .await
            .expect("the indexer accepts the op");
        ack_rx
            .recv_async()
            .await
            .expect("the indexer acknowledges the space erase");
        assert!(
            dir_a.exists(),
            "a close acknowledgment leaves file disposal to retirement",
        );

        assert!(!indexes.is_resident(home()));
        drop(dispatcher);
        task.await;
    })
}

/// One memory-text space per writer permit of the shard, written to leave every
/// permit parked in the memory indexer's pool. A statement update arriving then still
/// becomes searchable: the memory indexer gives up an idle writer when the
/// statement indexer is waiting for a permit.
#[test]
fn statement_update_is_searchable_when_memory_holds_all_writer_permits() {
    run_in_glommio(|| async {
        use crate::index::text_indexer::memory::{
            run_memory_text_indexer, MemoryTextDispatcher, MemoryTextOp,
        };
        use brain_core::{MemoryId, MemoryKind};

        // One registered memory-text space per writer permit of the shard.
        let writer_permits = brain_core::bounds::active().text_writers_per_shard;
        let memory_spaces: Vec<SpaceId> = (0..writer_permits)
            .map(|n| SpaceId::from([0x10 + n as u8; 16]))
            .collect();
        let addresses: Vec<SpaceAddress> = memory_spaces
            .iter()
            .map(|&space| SpaceAddress::new(NS, space))
            .collect();
        let (_dir, _dirs, indexes, handle) = fresh_shard_with_spaces(&addresses, writer_permits);
        assert_eq!(indexes.writers().total(), writer_permits);
        let policy = CommitPolicy::new(1, Duration::from_millis(40));

        let (memory, memory_rx) = MemoryTextDispatcher::default_channel();
        let (memory_stop_tx, memory_stop_rx) = flume::bounded::<()>(1);
        let (memory_control_tx, memory_control_rx) =
            flume::bounded::<crate::index::text_indexer::IndexerControl>(1);
        let memory_task = glommio::spawn_local({
            let indexes = indexes.clone();
            async move {
                let _stop_tx = memory_stop_tx;
                let _control_tx = memory_control_tx;
                run_memory_text_indexer(
                    indexes,
                    memory_rx,
                    policy,
                    memory_stop_rx,
                    memory_control_rx,
                )
                .await;
            }
        });
        for (n, &space) in memory_spaces.iter().enumerate() {
            memory
                .dispatch(MemoryTextOp::Upsert {
                    id: MemoryId::pack(NS.raw(), n as u64 + 1, 1),
                    text: "ordinary prose".into(),
                    speaker: None,
                    described: Vec::new(),
                    space,
                    kind: MemoryKind::Episodic,
                    ingested_at: 0,
                    session: 0,
                })
                .await
                .expect("the memory indexer accepts the op");
        }
        let held = wait_for_count(
            || indexes.writers().total() - indexes.writers().available(),
            indexes.writers().total(),
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(
            held,
            indexes.writers().total(),
            "the memory indexer parks one writer per space it wrote",
        );

        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);
        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id: StatementId::from([31u8; 16]),
                    subject_name: "Farah".into(),
                    predicate_id: 1,
                    predicate_name: "collects".into(),
                    object_text: "astrolabes".into(),
                    kind: StatementKind::Fact,
                    confidence: 0.8,
                    extracted_at_unix_ms: 0,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");
        let got = wait_for_count(
            || count_hits_on_field(&handle.index, "object_text", "astrolabes"),
            1,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(
            got, 1,
            "the statement is committed once an idle memory writer is released",
        );

        drop(dispatcher);
        task.await;
        drop(memory);
        memory_task.await;
    })
}

#[test]
fn memory_shutdown_flush_commits_once_idle_statement_writers_yield() {
    run_in_glommio(|| async {
        use crate::index::text_indexer::memory::{
            run_memory_text_indexer, MemoryTextDispatcher, MemoryTextOp,
        };
        use brain_core::{MemoryId, MemoryKind};
        use brain_index::LexicalDirs as _;
        use tracing::Instrument as _;

        let writer_permits = brain_core::bounds::active().text_writers_per_shard;
        let statement_spaces: Vec<_> = (0..writer_permits)
            .map(|n| SpaceAddress::new(NS, SpaceId::from([0x10 + n as u8; 16])))
            .collect();
        let (_dir, dirs, indexes, _) = fresh_shard_with_spaces(&statement_spaces, writer_permits);
        let interval = Duration::from_secs(60);
        let (statements, statement_task) =
            spawn_drain(indexes.clone(), CommitPolicy::new(1, interval));
        for (n, &space) in statement_spaces.iter().enumerate() {
            let document = CanonicalFactDocument {
                scope: RowScope::new(NS, space.space()),
                document: SpaceStatementDocument {
                    space: space.space(),
                    id: StatementId::from([n as u8; 16]),
                    subject_name: "Farah".into(),
                    predicate_id: 1,
                    predicate_name: "collects".into(),
                    object_text: "astrolabes".into(),
                    kind: StatementKind::Fact,
                    confidence: 0.8,
                    extracted_at_unix_ms: 0,
                    session_id: 0,
                },
                sources: Vec::new(),
            };
            let identity = dirs
                .generation(space)
                .expect("resolve statement space generation")
                .expect("registered statement space");
            glommio::timer::timeout(Duration::from_secs(5), async {
                statements
                    .publish_tracked_documents(
                        space,
                        identity,
                        super::StatementTextBatch::new(vec![document], Vec::new()),
                    )
                    .await
                    .expect("statement publication is searchable");
                Ok(())
            })
            .await
            .expect("statement publication finishes within the test deadline");
        }

        let (memory, memory_rx) = MemoryTextDispatcher::default_channel();
        let (memory_stop_tx, memory_stop_rx) = flume::bounded(1);
        let (_memory_control_tx, memory_control_rx) = flume::bounded(1);
        let memory_task = glommio::spawn_local(
            run_memory_text_indexer(
                indexes.clone(),
                memory_rx,
                CommitPolicy::new(usize::MAX, interval),
                memory_stop_rx,
                memory_control_rx,
            )
            .in_current_span(),
        );

        assert_eq!(indexes.writers().available(), 0);
        memory
            .dispatch(MemoryTextOp::Upsert {
                id: MemoryId::pack(NS.raw(), 1, 1),
                text: "shutdownpayload".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("memory indexer accepts publication");
        memory_stop_tx.send(()).expect("signal memory shutdown");
        glommio::timer::timeout(Duration::from_millis(4_750), async move {
            memory_task.await;
            Ok(())
        })
        .await
        .expect("memory indexer finishes within the shard join budget");

        let lexical = indexes.get(home()).expect("open memory space");
        assert_eq!(
            count_hits_on_field(&lexical.memory_text.index, "text", "shutdownpayload"),
            1,
            "final memory flush commits while the statement indexer is still running",
        );

        drop(statements);
        statement_task.await;
    })
}

/// A tracked statement publication is acknowledged only after every records
/// snapshot opening against its index has opened: while a guard from
/// `hold_publications` is held, the committed publication waits on the gate
/// unacknowledged, and it is acknowledged once the guard drops.
#[test]
fn a_tracked_publication_is_acknowledged_only_after_held_publications_are_released() {
    run_in_glommio(|| async {
        use brain_index::LexicalDirs as _;

        let (_dir, dirs, indexes, handle) = fresh_shard_with_dirs();
        let (dispatcher, task) = spawn_drain(
            indexes.clone(),
            CommitPolicy::new(1, Duration::from_secs(60)),
        );
        let identity = dirs
            .generation(home())
            .expect("resolve the home generation")
            .expect("registered home space");
        let document = CanonicalFactDocument {
            scope: RowScope::new(NS, home_space()),
            document: SpaceStatementDocument {
                space: home_space(),
                id: StatementId::from([7u8; 16]),
                subject_name: "Ines".into(),
                predicate_id: 1,
                predicate_name: "restores".into(),
                object_text: "harpsichords".into(),
                kind: StatementKind::Fact,
                confidence: 0.8,
                extracted_at_unix_ms: 0,
                session_id: 0,
            },
            sources: Vec::new(),
        };

        // A snapshot opening on another thread holds publications until released.
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (holding, held) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn({
            let handle = handle.clone();
            move || {
                let _held = handle.hold_publications();
                holding.send(()).expect("the test awaits the guard");
                released.recv().ok();
            }
        });
        held.recv().expect("the holder takes the guard");
        let publication = dispatcher
            .dispatch_tracked_documents(
                home(),
                identity,
                super::StatementTextBatch::new(vec![document], Vec::new()),
            )
            .await
            .expect("the indexer takes the publication");
        let awaiting =
            wait_for_count(|| handle.awaiting_publications(), 1, Duration::from_secs(5)).await;
        assert_eq!(
            awaiting, 1,
            "the publication never reached the publication gate"
        );
        assert!(
            publication.0.is_empty(),
            "the publication was acknowledged while a snapshot held publications",
        );

        release.send(()).expect("the holder waits for release");
        holder.join().expect("the holder releases the guard");
        glommio::timer::timeout(Duration::from_secs(5), async {
            Ok(publication.searchable().await)
        })
        .await
        .expect("the publication is acknowledged once the guard drops")
        .expect("the acknowledged publication is searchable");
        assert_eq!(
            count_hits_on_field(&handle.index, "object_text", "harpsichords"),
            1
        );

        drop(dispatcher);
        task.await;
    })
}

/// Shard placement that withdraws the home generation from the registry
/// while an open of the home space is admitting its scopes, the window
/// between an open's start and its insert.
#[derive(Debug)]
struct WithdrawHomeDuringOpen {
    inner: std::sync::Arc<crate::index::text_indexer::ShardLexicalDirs>,
    remaining: std::sync::Mutex<usize>,
    registry: std::sync::OnceLock<std::sync::Weak<brain_index::LexicalIndexes>>,
}

impl brain_index::LexicalDirs for WithdrawHomeDuringOpen {
    fn dir(
        &self,
        space: SpaceAddress,
        scope: brain_index::LexicalScope,
    ) -> Result<std::path::PathBuf, brain_index::LexicalOpenError> {
        self.inner.dir(space, scope)
    }

    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<brain_index::LexicalGenerationIdentity>, brain_index::LexicalOpenError> {
        self.inner.generation(space)
    }

    fn admit(
        &self,
        space: SpaceAddress,
        identity: brain_index::LexicalGenerationIdentity,
        scope: brain_index::LexicalScope,
    ) -> Result<brain_index::tantivy_shard::KeyedLexicalDirectory, brain_index::LexicalOpenError>
    {
        let fire = space == home() && scope == brain_index::LexicalScope::MemoryText && {
            let mut remaining = self.remaining.lock().expect("remaining");
            let fire = *remaining > 0;
            *remaining = remaining.saturating_sub(1);
            fire
        };
        if fire {
            if let Some(indexes) = self.registry.get().and_then(std::sync::Weak::upgrade) {
                indexes.withdraw_generation(space, identity);
            }
        }
        self.inner.admit(space, identity, scope)
    }
}

/// A statement batch whose writer checkout keeps racing a withdrawal of its
/// space's own generation stays pending and is indexed by a later flush,
/// rather than being dropped.
#[test]
fn a_batch_whose_checkout_is_withdrawn_is_requeued_and_indexed() {
    run_in_glommio(|| async {
        let (_dir, dirs, plain, _) = fresh_shard_with_dirs();
        let handle = plain.get(home()).expect("read home").statements.clone();
        drop(plain);
        let withdrawing = std::sync::Arc::new(WithdrawHomeDuringOpen {
            inner: dirs,
            remaining: std::sync::Mutex::new(4),
            registry: std::sync::OnceLock::new(),
        });
        let indexes = std::sync::Arc::new(brain_index::LexicalIndexes::new(
            withdrawing.clone(),
            brain_index::DEFAULT_RESIDENT_SPACES,
            brain_index::WriterPermits::new(
                4,
                std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
            ),
        ));
        withdrawing
            .registry
            .set(std::sync::Arc::downgrade(&indexes))
            .expect("registry is set once");

        let policy = CommitPolicy::new(1, Duration::from_millis(40));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);
        dispatcher
            .dispatch(fact(
                NS,
                SpaceStatementDocument {
                    space: home_space(),
                    id: StatementId::from([41u8; 16]),
                    subject_name: "Farah".into(),
                    predicate_id: 1,
                    predicate_name: "collects".into(),
                    object_text: "astrolabes".into(),
                    kind: StatementKind::Fact,
                    confidence: 0.8,
                    extracted_at_unix_ms: 0,
                    session_id: 0,
                },
            ))
            .await
            .expect("the indexer accepts the op");
        let got = wait_for_count(
            || count_hits_on_field(&handle.index, "object_text", "astrolabes"),
            1,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(
            *withdrawing.remaining.lock().expect("remaining"),
            0,
            "every armed withdrawal raced a checkout",
        );
        assert_eq!(got, 1, "the withdrawn batch is indexed by a later flush");

        drop(dispatcher);
        task.await;
    })
}

fn removals(
    sources: std::ops::Range<u64>,
    facts: std::ops::Range<u8>,
) -> super::StatementTextBatch {
    super::StatementTextBatch::default().removing(
        sources
            .map(|slot| brain_core::MemoryId::pack(NS.raw(), slot, 1))
            .collect(),
        facts.map(|byte| StatementId::from([byte; 16])).collect(),
    )
}

fn op_count(batch: super::StatementTextBatch) -> usize {
    batch.into_ops(home()).expect("batch within bounds").len()
}

#[test]
fn merged_batches_remove_each_source_and_fact_once() {
    let mut batch = removals(1..4, 1..4);
    batch
        .merge(removals(3..6, 3..6))
        .unwrap_or_else(|_| panic!("both batches fit one publication"));
    assert_eq!(op_count(batch), 10);
}

#[test]
fn merge_beyond_one_publication_is_refused_and_leaves_the_batch_unchanged() {
    let limit = brain_metadata::MAX_DERIVATIONS_PER_RECORD * brain_metadata::MAX_DERIVED_STATEMENTS;
    let mut batch = removals(0..limit as u64, 0..0);
    let refused = batch
        .merge(removals(limit as u64..limit as u64 + 1, 0..0))
        .expect_err("one source past the bound");
    assert_eq!(op_count(refused), 1);
    assert_eq!(op_count(batch), limit);
}

mod entity_name_pages {
    use std::cell::Cell;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use brain_core::{
        Entity, EntityId, EntityTypeId, EvidenceRef, ExtractorId, MemoryId, MemoryKind, Polarity,
        PredicateId, SessionId, SourceGroup, Statement, StatementId, StatementKind,
        StatementObject, SubjectRef, TrustTier, WriterChannel,
    };
    use brain_crypto::{
        generate_kek, GenerationBindingId, GenerationKeyNames, GenerationKeyReader,
        GenerationKeystore, KeyRing, KeystoreError, LogSigner, MemoryReplica, NameTagMacKey,
    };
    use brain_metadata::entity::ops::{entity_put_named, entity_tombstone};
    use brain_metadata::entity::types::entity_type_intern;
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::{
        DeclScope, GenerationReadKeys, GenerationRootKeys, LexicalSubject, MetadataDb,
    };
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use parking_lot::RwLock;
    use tempfile::TempDir;

    use super::super::{
        page_entity_names, project_lexical_subject, project_lexical_subject_with_names,
        scoped_entity_name, RowScope, ENTITY_NAME_MAX_BYTES,
    };
    use super::{home_space, NS};

    struct Custody(RwLock<GenerationKeystore<Arc<MemoryReplica>>>);

    impl GenerationKeyReader for Custody {
        fn payload_ring(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
            subject: Option<&str>,
        ) -> Result<KeyRing, KeystoreError> {
            self.0.read().payload_ring(ring, names, binding, subject)
        }

        fn root_generation(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
        ) -> Result<u32, KeystoreError> {
            self.0.read().root_generation(ring, names, binding)
        }

        fn name_tag_mac_key(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
            generation: u32,
        ) -> Result<NameTagMacKey, KeystoreError> {
            self.0
                .read()
                .name_tag_mac_key(ring, names, binding, generation)
        }
    }

    struct Records {
        db: MetadataDb,
        keys: GenerationReadKeys,
        custody: Arc<Custody>,
        ring: Arc<KeyRing>,
        signer: LogSigner,
        entity_type: EntityTypeId,
        predicate: PredicateId,
        source: MemoryId,
        _dir: TempDir,
    }

    impl Records {
        fn new() -> Self {
            let dir = TempDir::new().unwrap();
            let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
            let identity = SpaceIdentity::new(
                NamespaceUuid::from_bytes([1; 16]),
                home_space(),
                brain_core::SpaceId::new().0,
            )
            .unwrap();
            let ring = Arc::new(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
            let signer = LogSigner::generate().unwrap();
            let mut custody = GenerationKeystore::create(
                &dir.path().join("custody"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let mut root = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
            let binding = root.mint_root().unwrap().binding();
            for subject in [None, Some(FIXTURE_SUBJECT)] {
                root.admit_payload_key(binding, subject).unwrap();
            }
            let custody = Arc::new(Custody(RwLock::new(custody)));
            let keys = GenerationReadKeys::open(
                identity,
                binding,
                ring.clone(),
                custody.clone(),
                NonZeroUsize::MIN,
            )
            .unwrap();
            let source = MemoryId::pack(NS.raw(), 1, 1);
            let text = b"evidence";
            let row = MemoryMetadata::new_active(
                source,
                NS,
                identity.space(),
                SessionId::NONE,
                1,
                1,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                text.len() as u32,
                1,
            );
            let txn = db.write_txn().unwrap();
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(source.to_be_bytes(), &row)
                .unwrap();
            brain_metadata::tables::memory_payload::put_text_self_scoped(
                &txn,
                Some(&keys),
                source,
                text,
            )
            .unwrap();
            let predicate =
                predicate_intern_or_get(&txn, DeclScope::base("fixture"), "tracks", 0, 0).unwrap();
            let entity_type = entity_type_intern(
                &txn,
                brain_metadata::TypeScope::base(NS.raw()),
                "fixture:Tracked",
                Vec::new(),
                0,
            )
            .unwrap();
            txn.commit().unwrap();

            Self {
                db,
                keys,
                custody,
                ring,
                signer,
                entity_type,
                predicate,
                source,
                _dir: dir,
            }
        }

        fn scope(&self) -> RowScope {
            RowScope::new(NS, self.keys.identity().space())
        }

        fn forget_subject(&self) {
            let mut custody = self.custody.0.write();
            let mut root =
                GenerationRootKeys::new(self.keys.identity(), &mut custody, &self.ring).unwrap();
            root.destroy_subject_payload(&self.signer, self.keys.binding(), FIXTURE_SUBJECT, 1)
                .unwrap();
            self.keys.forget_subject(FIXTURE_SUBJECT);
        }

        fn entity(&self, name: &str) -> EntityId {
            let id = EntityId::new();
            let row = Entity::new_active(id, self.entity_type, name.into(), name.into(), 0);
            let txn = self.db.write_txn().unwrap();
            entity_put_named(
                &txn,
                &self.keys,
                self.scope(),
                &row,
                Some(FIXTURE_SUBJECT),
                SessionId::NONE,
                self.source,
                1,
            )
            .unwrap();
            txn.commit().unwrap();
            id
        }

        fn cite_from(&self, facts: &[(EntityId, EntityId)]) -> MemoryId {
            let txn = self.db.statement_write_txn().unwrap();
            for &(subject, object) in facts {
                let statement = Statement::new_root(
                    StatementId::new(),
                    StatementKind::Fact,
                    SubjectRef::Entity(subject),
                    self.predicate,
                    StatementObject::Entity(object),
                    Polarity::Affirmed,
                    TrustTier::Asserted,
                    WriterChannel::first_party(1),
                    1.0,
                    EvidenceRef::inline_from_slice(&[
                        brain_core::nodes::statement::EvidenceEntry::from_parts(
                            self.source,
                            SourceGroup::from_group_id(1),
                            1.0,
                            1,
                            ExtractorId::default(),
                        ),
                    ]),
                    ExtractorId::default(),
                    0,
                    1,
                );
                txn.create_authored_fact(self.scope(), SessionId::NONE, &statement, &self.keys, 1)
                    .unwrap();
            }
            txn.commit().unwrap();
            self.source
        }
    }

    #[test]
    fn statement_page_reuses_both_name_roles_and_preserves_source_fanout() {
        let records = Records::new();
        let pivot = records.entity("anchor");
        let leaves: Vec<_> = (0..8)
            .map(|index| records.entity(&format!("leaf{index}")))
            .collect();
        let facts: Vec<_> = leaves
            .iter()
            .enumerate()
            .map(|(index, &leaf)| {
                if index % 2 == 0 {
                    (pivot, leaf)
                } else {
                    (leaf, pivot)
                }
            })
            .collect();
        let source = LexicalSubject::Source(records.cite_from(&facts));
        let txn = records.db.read_txn().unwrap();
        let scope = records.scope();
        let identity = records.keys.identity();
        let pivot_reads = Cell::new(0);
        let leaf_reads = Cell::new(0);
        let name = page_entity_names(
            1,
            || records.keys.custody_revision(),
            |entity| {
                let count = if entity == pivot {
                    &pivot_reads
                } else {
                    &leaf_reads
                };
                count.set(count.get() + 1);
                scoped_entity_name(&txn, scope, &records.keys, entity)
            },
        );

        let (expected, expected_count) =
            project_lexical_subject(&txn, identity, scope, &records.keys, source).unwrap();
        let (actual, count) =
            project_lexical_subject_with_names(&txn, identity, scope, &records.keys, source, &name)
                .unwrap();
        assert_eq!(expected_count, facts.len() as u64);
        assert_eq!(count, expected_count);
        assert_eq!(actual.facts, expected.facts);
        assert_eq!(actual.derived, expected.derived);
        assert_eq!(actual.removed_sources, expected.removed_sources);
        assert_eq!(actual.removed_facts, expected.removed_facts);
        assert_eq!(pivot_reads.get(), 1, "both roles share one scoped name");
        assert_eq!(leaf_reads.get(), leaves.len());

        let before = leaf_reads.get();
        for &leaf in &leaves {
            assert!(name(leaf).unwrap().is_some());
        }
        assert_eq!(
            leaf_reads.get() - before,
            leaves.len() - 1,
            "one pending source has two name slots"
        );

        let update = records.db.write_txn().unwrap();
        entity_tombstone(&update, &records.keys, pivot).unwrap();
        update.commit().unwrap();
        let later = records.db.read_txn().unwrap();
        let new_name = page_entity_names(
            1,
            || records.keys.custody_revision(),
            |entity| scoped_entity_name(&later, scope, &records.keys, entity),
        );
        assert_eq!(name(pivot).unwrap().as_deref(), Some("anchor"));
        assert_eq!(new_name(pivot).unwrap(), None);
    }

    #[test]
    fn statement_page_drops_revoked_names_in_a_pinned_snapshot() {
        let records = Records::new();
        let entity = records.entity("anchored");
        let txn = records.db.read_txn().unwrap();
        let lookup = |entity| scoped_entity_name(&txn, records.scope(), &records.keys, entity);
        let name = page_entity_names(1, || records.keys.custody_revision(), lookup);

        assert_eq!(name(entity).unwrap().as_deref(), Some("anchored"));
        // A lookup opened before the fence can finish, but must not retain its result.
        let racing = page_entity_names(
            1,
            || records.keys.custody_revision(),
            |entity| {
                let before = lookup(entity)?;
                if before.is_some() {
                    records.forget_subject();
                }
                Ok(before)
            },
        );
        assert_eq!(racing(entity).unwrap().as_deref(), Some("anchored"));
        assert_eq!(lookup(entity).unwrap(), None);
        assert_eq!(racing(entity).unwrap(), None);
        assert_eq!(name(entity).unwrap(), None);
    }

    #[test]
    fn statement_page_passes_through_names_over_the_retention_limit() {
        let entity = EntityId::new();
        let oversized = "x".repeat(ENTITY_NAME_MAX_BYTES + 1);
        let reads = Cell::new(0);
        let name = page_entity_names(
            1,
            || (),
            |_| {
                reads.set(reads.get() + 1);
                Ok(Some(oversized.clone()))
            },
        );

        assert_eq!(name(entity).unwrap().as_ref(), Some(&oversized));
        assert_eq!(name(entity).unwrap().as_ref(), Some(&oversized));
        assert_eq!(reads.get(), 2);
    }
}
