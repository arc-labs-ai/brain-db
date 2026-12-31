//! Tests for the memory text indexer worker.
//!
//! Production runs the drain loop on a per-shard Glommio executor
//! (`spawn_memory_text_indexer_local` uses `glommio::spawn_local`).
//! These tests use the same runtime — `run_in_glommio` — so the
//! `wait_next` race against `glommio::timer::sleep` is exercised
//! end-to-end. A Tokio-based test cannot prove the production path.

use std::path::Path;
use std::time::Duration;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SpaceId};
use brain_index::{expanded_memory_body, IndexStatus, SpaceAddress, SpaceLexical};
use futures_lite::FutureExt;
use glommio::timer::sleep;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::Value;
use tantivy::TantivyDocument;
use tempfile::TempDir;

use crate::index::text_indexer::{
    lexical_indexes,
    memory::{run_memory_text_indexer, MemoryTextDispatcher, MemoryTextOp},
    CommitPolicy, ShardLexicalDirs,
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

fn fresh_shard_dir(registry: &[(u32, String)]) -> (TempDir, std::sync::Arc<ShardLexicalDirs>) {
    let dir = TempDir::new().expect("tempdir");
    let catalog = brain_storage::NamespaceCatalog::reconcile(dir.path(), registry)
        .expect("reconcile fresh shard catalog");
    let addresses = registry.iter().flat_map(|(raw, _)| {
        [
            home_space(),
            SpaceId::from([0x3B; 16]),
            SpaceId::from([0xD0; 16]),
        ]
        .map(|space| SpaceAddress::new(NamespaceId::from(*raw), space))
    });
    (
        dir,
        crate::test_support::lexical_addresses_for_tests(catalog, addresses),
    )
}

/// Spin up a fresh lexical registry and harvest the home space's memory handle.
fn fresh_shard() -> (
    TempDir,
    std::sync::Arc<brain_index::LexicalIndexes>,
    brain_index::IndexHandle,
) {
    let (dir, _, indexes, handle) = fresh_shard_with_namespaces(&[(NS.raw(), "brain".into())]);
    (dir, indexes, handle)
}

fn fresh_shard_with_namespaces(
    registry: &[(u32, String)],
) -> (
    TempDir,
    std::sync::Arc<ShardLexicalDirs>,
    std::sync::Arc<brain_index::LexicalIndexes>,
    brain_index::IndexHandle,
) {
    let (dir, dirs) = fresh_shard_dir(registry);
    let startup = SpaceLexical::open(dirs.as_ref(), home()).expect("open");
    assert!(
        matches!(startup.memory_status, IndexStatus::NeedsRebuild { .. }),
        "an empty lexical directory means the space's rows have not been indexed, which a rebuild is what settles",
    );
    let indexes = lexical_indexes(dirs.clone());
    let handle = indexes
        .get(home())
        .expect("get lexical namespace")
        .memory_text
        .clone();
    (dir, dirs, indexes, handle)
}

/// Drive the drain loop on the current Glommio executor. Returns the
/// task handle the caller can `.await` after dropping the dispatcher
/// to flush.
fn spawn_drain(
    indexes: std::sync::Arc<brain_index::LexicalIndexes>,
    policy: CommitPolicy,
) -> (MemoryTextDispatcher, glommio::Task<()>) {
    let (dispatcher, rx) = MemoryTextDispatcher::default_channel();
    let (stop_tx, stop_rx) = flume::bounded::<()>(1);
    let (_control_tx, control_rx) = flume::bounded::<crate::index::text_indexer::IndexerControl>(1);
    let task = glommio::spawn_local(async move {
        // Held for the task's lifetime so the loop never observes a
        // shutdown signal: these tests drive the drop-of-Sender
        // (`Disconnected`) path, which must keep working unchanged.
        let _stop_tx = stop_tx;
        // Held so the control channel never closes and the loop keeps
        // serving ops; the rebuild-control path has its own tests.
        let _control_tx = _control_tx;
        run_memory_text_indexer(indexes, rx, policy, stop_rx, control_rx).await;
    });
    (dispatcher, task)
}

fn count_hits(index: &tantivy::Index, query_text: &str) -> usize {
    let schema = index.schema();
    let text_field = schema.get_field("text").expect("text field");
    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let qp = QueryParser::for_index(index, vec![text_field]);
    let q = qp.parse_query(query_text).expect("parse query");
    let top = searcher
        .search(&q, &TopDocs::with_limit(100).order_by_score())
        .expect("search");
    top.len()
}

#[test]
fn speaker_field_does_not_change_text_statistics() {
    use brain_index::{
        LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItemId,
        TantivyLexicalRetriever,
    };

    run_in_glommio(|| async {
        let (_dir, indexes, _) = fresh_shard();
        let (dispatcher, task) = spawn_drain(
            indexes.clone(),
            CommitPolicy::new(2, Duration::from_secs(60)),
        );
        let author = MemoryId::pack(0, 1, 0);
        let other = MemoryId::pack(0, 2, 0);
        for (id, speaker) in [(author, Some("álice quinn".into())), (other, None)] {
            dispatcher
                .dispatch(MemoryTextOp::Upsert {
                    id,
                    text: "conversation at the aquarium".into(),
                    speaker,
                    described: Vec::new(),
                    space: home_space(),
                    kind: MemoryKind::Episodic,
                    ingested_at: 0,
                    session: 0,
                })
                .await
                .expect("write lexical document");
        }
        drop(dispatcher);
        task.await;

        let retriever = TantivyLexicalRetriever::new(indexes);
        let search = |terms: &[&str]| {
            retriever
                .retrieve(
                    NS,
                    &[home_space()],
                    &LexicalQuery {
                        terms: brain_index::tantivy_shard::tokenizer::lexical_query_terms(
                            &terms.join(" "),
                        ),
                        speaker_cue: Some(terms.join(" ")),
                        ..Default::default()
                    },
                    LexicalScope::MemoryText,
                    &LexicalRetrieverConfig::default(),
                )
                .expect("search memory text")
        };
        let body_hits = search(&["aquarium"]);
        assert_eq!(body_hits.len(), 2);
        assert_eq!(body_hits[0].score, body_hits[1].score);
        let speaker_hits = search(&["Who", "is", "ÁLICE", "Quinn?"]);
        assert_eq!(speaker_hits.len(), 1);
        assert_eq!(speaker_hits[0].id, RankedItemId::Memory(author));
        assert!(search(&["Quinn"]).is_empty());
    });
}

#[test]
fn dispatch_upsert_then_query_returns_hit() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: MemoryId::pack(0, 7, 0),
                text: "ticket ACME-1247 broke production".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");

        drop(dispatcher);
        task.await;

        assert_eq!(
            count_hits(&handle.index, "acme-1247"),
            1,
            "BM25 query for the protected code ID must return the doc",
        );
        assert_eq!(
            count_hits(&handle.index, "production"),
            1,
            "stemmed residue must also be findable",
        );
    })
}

#[test]
fn expanded_memory_body_preserves_order_and_skips_blank_questions() {
    let text = "memory";
    let questions = vec!["first cue".into(), "   ".into(), "second cue".into()];
    let expanded = expanded_memory_body(text, &[], &questions);
    assert!(expanded.find("first cue").unwrap() < expanded.find("second cue").unwrap());
    assert_ne!(
        expanded,
        expanded_memory_body(text, &[], &["second cue".into(), "first cue".into()])
    );
    assert_eq!(expanded_memory_body(text, &[], &[]), text);
    assert_eq!(expanded_memory_body(text, &[], &["   ".into()]), text);
}

#[test]
fn a_memory_body_carries_its_attachment_descriptions_before_its_questions() {
    let body = expanded_memory_body(
        "Check it out!",
        &["man with purple hair".into(), "  ".into()],
        &["who dyed their hair?".into()],
    );
    assert_eq!(
        body,
        "Check it out!\nman with purple hair\nwho dyed their hair?"
    );
}

#[test]
fn forget_removes_doc() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let id = MemoryId::pack(0, 42, 0);
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id,
                text: "hello world".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(MemoryTextOp::Forget {
                id,
                space: home_space(),
                hard: false,
            })
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        assert_eq!(count_hits(&handle.index, "hello"), 0);
    })
}

/// Sum of tombstoned-but-still-resident docs across all searchable
/// segments. `delete_term` only marks a doc deleted; its bytes stay on
/// disk until a merge compacts them out. A hard forget must drive this to
/// zero (bytes evicted), whereas a soft forget leaves it positive.
fn total_deleted_docs(index: &tantivy::Index) -> u32 {
    index
        .searchable_segment_metas()
        .expect("segment metas")
        .iter()
        .map(tantivy::index::SegmentMeta::num_deleted_docs)
        .sum()
}

#[test]
fn hard_forget_purges_text_from_segments() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        // n_writes=2 lands both upserts in a single committed segment, so the
        // forgotten doc shares a segment with a live one. Tantivy auto-drops
        // *fully*-deleted segments on commit, so co-residency is what forces
        // the code path under test — the segment survives the delete and only
        // the hard-forget force-merge can evict the secret's bytes.
        let policy = CommitPolicy::new(2, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let secret = MemoryId::pack(0, 100, 0);
        let keep = MemoryId::pack(0, 101, 0);
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: secret,
                text: "confidential plaintext alphaword".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: keep,
                text: "public record betaword".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");

        // Hard forget the secret doc — triggers commit + force-merge inline.
        dispatcher
            .dispatch(MemoryTextOp::Forget {
                id: secret,
                space: home_space(),
                hard: true,
            })
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        // The secret term is unqueryable, the kept doc survives, and the
        // segment carries no residual deleted docs — the plaintext bytes were
        // physically evicted, not merely tombstoned.
        assert_eq!(count_hits(&handle.index, "alphaword"), 0, "secret purged");
        assert_eq!(count_hits(&handle.index, "betaword"), 1, "public retained");
        assert_eq!(
            total_deleted_docs(&handle.index),
            0,
            "hard forget must compact the deleted doc out of the segment",
        );
    })
}

#[test]
fn soft_forget_tombstones_but_retains_bytes() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        // Both docs share one segment (see the hard-forget note); the soft
        // forget must NOT force-merge, so the tombstoned doc stays resident.
        let policy = CommitPolicy::new(2, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let drop_me = MemoryId::pack(0, 200, 0);
        let keep = MemoryId::pack(0, 201, 0);
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: drop_me,
                text: "recoverable gammaword".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: keep,
                text: "retained deltaword".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(MemoryTextOp::Forget {
                id: drop_me,
                space: home_space(),
                hard: false,
            })
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        // Soft forget removes the doc from queries but leaves the deleted
        // doc resident (grace-window recoverable, no force-merge).
        assert_eq!(count_hits(&handle.index, "gammaword"), 0);
        assert_eq!(count_hits(&handle.index, "deltaword"), 1);
        assert_eq!(
            total_deleted_docs(&handle.index),
            1,
            "soft forget must not force-merge; the tombstoned doc stays resident",
        );
    })
}

#[test]
fn commit_by_time_flushes_below_n() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        // n_writes high, interval short — the only way the doc lands
        // is via the time-based flush.
        let policy = CommitPolicy::new(1_000, Duration::from_millis(80));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: MemoryId::pack(0, 1, 0),
                text: "elapsed timeout flushes".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");

        // The worker commits on its interval, not on a count. Poll rather
        // than sleep a fixed window: see `wait_for_count`.
        let got = wait_for_count(
            || count_hits(&handle.index, "timeout"),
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
fn commit_by_count_flushes_at_n() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(3, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        for slot in 1..=3 {
            dispatcher
                .dispatch(MemoryTextOp::Upsert {
                    id: MemoryId::pack(0, slot, 0),
                    text: format!("batchword{slot}"),
                    speaker: None,
                    described: Vec::new(),
                    space: home_space(),
                    kind: MemoryKind::Episodic,
                    ingested_at: 0,
                    session: 0,
                })
                .await
                .expect("the indexer accepts the op");
        }

        let got = wait_for_count(
            || count_hits(&handle.index, "batchword2"),
            1,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(got, 1, "the count commit never landed within 5 s");

        drop(dispatcher);
        task.await;
    })
}

fn stamped_batch(
    identity: brain_index::LexicalGenerationIdentity,
    previous: u64,
    through: u64,
    deltas: Vec<super::MemoryLexicalDelta>,
) -> MemoryTextOp {
    MemoryTextOp::ApplyBatch(
        super::MemoryLexicalBatch::new(home(), identity, previous, through, deltas)
            .expect("valid coverage interval"),
    )
}

fn first_document_batch(handle: &brain_index::IndexHandle) -> MemoryTextOp {
    let document = super::MemoryDocument {
        id: MemoryId::pack(NS.raw(), 1, 0),
        text: "coverage proof".into(),
        speaker: None,
        described: Vec::new(),
        derived: Vec::new(),
        space: home_space(),
        kind: MemoryKind::Episodic,
        ingested_at: 0,
        session: brain_core::SessionId(0),
        record_time_ns: None,
        entities: Vec::new(),
    };
    stamped_batch(
        handle.identity(),
        0,
        1,
        vec![super::MemoryLexicalDelta::upsert(1, document)],
    )
}

fn committed_coverage(handle: &brain_index::IndexHandle) -> super::LexicalCoverage {
    super::LexicalCoverage::load(&handle.index, handle.identity(), handle.scope)
        .expect("load memory-text coverage")
}

async fn wait_for_coverage(handle: &brain_index::IndexHandle, through: u64) {
    let expected = super::LexicalCoverage::Complete(through);
    let reached = wait_for_count(
        || usize::from(committed_coverage(handle) == expected),
        1,
        Duration::from_secs(5),
    )
    .await;
    assert_eq!(
        reached,
        1,
        "expected {expected:?}, got {:?}",
        committed_coverage(handle)
    );
}

#[test]
fn empty_batch_flush_commits_the_advanced_coverage() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let (dispatcher, task) =
            spawn_drain(indexes, CommitPolicy::new(1, Duration::from_secs(60)));
        dispatcher
            .dispatch(first_document_batch(&handle))
            .await
            .expect("dispatch document");
        wait_for_coverage(&handle, 1).await;
        dispatcher
            .dispatch(stamped_batch(handle.identity(), 1, 3, Vec::new()))
            .await
            .expect("dispatch empty proof");
        wait_for_coverage(&handle, 3).await;

        drop(dispatcher);
        task.await;
    });
}

#[test]
fn empty_batch_trailing_at_the_final_flush_is_committed() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let (dispatcher, task) =
            spawn_drain(indexes, CommitPolicy::new(2, Duration::from_secs(60)));
        for _ in 0..2 {
            dispatcher
                .dispatch(first_document_batch(&handle))
                .await
                .expect("dispatch document");
        }
        wait_for_coverage(&handle, 1).await;

        dispatcher
            .dispatch(stamped_batch(handle.identity(), 1, 2, Vec::new()))
            .await
            .expect("dispatch trailing proof");
        drop(dispatcher);
        task.await;
        assert_eq!(
            committed_coverage(&handle),
            super::LexicalCoverage::Complete(2)
        );
    });
}

#[test]
fn empty_batch_for_a_space_without_an_index_creates_no_index() {
    use brain_index::{LexicalDirs, LexicalScope};

    run_in_glommio(|| async {
        let (_dir, dirs) = fresh_shard_dir(&[(NS.raw(), "brain".into())]);
        let identity = dirs
            .generation(home())
            .expect("read generation")
            .expect("active generation");
        let path = dirs
            .dir(home(), LexicalScope::MemoryText)
            .expect("memory-text path");
        let indexes = lexical_indexes(dirs);
        let (dispatcher, task) = spawn_drain(
            indexes.clone(),
            CommitPolicy::new(2, Duration::from_secs(60)),
        );

        dispatcher
            .dispatch(stamped_batch(identity, 0, 2, Vec::new()))
            .await
            .expect("dispatch empty proof");
        drop(dispatcher);
        task.await;

        assert!(!path.try_exists().expect("check memory-text path"));
        assert!(indexes
            .get_existing(home())
            .expect("read existing index")
            .is_none());
    });
}

#[test]
fn commit_payload_survives_reopen() {
    run_in_glommio(|| async {
        let (_dir, dirs) = fresh_shard_dir(&[(NS.raw(), "brain".into())]);
        let policy = CommitPolicy::new(1, Duration::from_secs(60));

        // Run a scope so the drain task fully exits before we
        // Re-open the space lexical indexes after the drain task exits.
        {
            let indexes = lexical_indexes(dirs.clone());
            let _handle = indexes
                .get(home())
                .expect("get lexical namespace")
                .memory_text
                .clone();
            let (dispatcher, task) = spawn_drain(indexes, policy);
            dispatcher
                .dispatch(MemoryTextOp::Upsert {
                    id: MemoryId::pack(0, 1, 0),
                    text: "payload survives".into(),
                    speaker: None,
                    described: Vec::new(),
                    space: home_space(),
                    kind: MemoryKind::Episodic,
                    ingested_at: 0,
                    session: 0,
                })
                .await
                .expect("the indexer accepts the op");
            drop(dispatcher);
            task.await;
            // The space lexical arc drops here; tantivy's directory
            // mutex on Linux requires the writer to be dropped before
            // a fresh open succeeds. The drain task dropped its
            // writer already so we're safe.
        }

        let reopen = SpaceLexical::open(dirs.as_ref(), home()).expect("reopen");
        assert!(
            matches!(reopen.memory_status, IndexStatus::Ready),
            "commit payload must round-trip as Ready, got {:?}",
            reopen.memory_status,
        );
        // And the doc is still queryable.
        let handle = reopen.lexical.memory_text.clone();
        assert_eq!(count_hits(&handle.index, "survives"), 1);
    })
}

#[test]
fn dispatching_without_drain_eventually_blocks() {
    run_in_glommio(|| async {
        // Tiny queue + no drain task. Once full, sends await.
        let (dispatcher, _rx_kept_alive) = MemoryTextDispatcher::channel(2);
        let op = || MemoryTextOp::Upsert {
            id: MemoryId::pack(0, 1, 0),
            text: "x".into(),
            speaker: None,
            described: Vec::new(),
            space: home_space(),
            kind: MemoryKind::Episodic,
            ingested_at: 0,
            session: 0,
        };
        dispatcher
            .dispatch(op())
            .await
            .expect("the indexer accepts the op");
        dispatcher
            .dispatch(op())
            .await
            .expect("the indexer accepts the op");

        // Third send must block — race a 50 ms timer against the
        // dispatch future. `true` means dispatch won (would be a
        // bug); `false` means the timer fired first (expected).
        let dispatch_done = async {
            dispatcher
                .dispatch(op())
                .await
                .expect("the indexer accepts the op");
            true
        };
        let timer_done = async {
            sleep(Duration::from_millis(50)).await;
            false
        };
        let dispatch_won = dispatch_done.or(timer_done).await;
        assert!(!dispatch_won, "dispatch resolved despite full queue");
    })
}

#[test]
fn upsert_round_trips_metadata_fields() {
    run_in_glommio(|| async {
        let (_dir, indexes, handle) = fresh_shard();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let id = MemoryId::pack(0, 13, 4);
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id,
                text: "round trip the stored fields".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Semantic,
                ingested_at: 1_700_000_000_000_000_123,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        // Pull the doc back, decode the stored memory_id, assert
        // round-trip.
        let schema = handle.index.schema();
        let mem_id_field = schema.get_field("memory_id").expect("memory_id");
        let reader = handle.index.reader().expect("reader");
        let searcher = reader.searcher();
        let qp =
            QueryParser::for_index(&handle.index, vec![schema.get_field("text").expect("text")]);
        let q = qp.parse_query("round").expect("query");
        let top = searcher
            .search(&q, &TopDocs::with_limit(10).order_by_score())
            .expect("search");
        assert_eq!(top.len(), 1);

        let addr = top[0].1;
        let doc: TantivyDocument = searcher.doc(addr).expect("doc");
        let stored_id_bytes = doc
            .get_first(mem_id_field)
            .and_then(|v| v.as_bytes())
            .expect("memory_id stored");
        let stored_id_arr: [u8; 16] = stored_id_bytes.try_into().expect("16 bytes");
        let stored_id = MemoryId::from_raw(u128::from_be_bytes(stored_id_arr));
        assert_eq!(stored_id, id);
        assert_eq!(
            searcher
                .segment_reader(addr.segment_ord)
                .fast_fields()
                .u64("ingested_at")
                .expect("ingestion timestamp fast field")
                .first(addr.doc_id),
            Some(1_700_000_000_000_000_123)
        );

        // Suppress unused-path warning on macOS-non-linux builds
        let _ = Path::new(".");
    })
}

#[test]
fn end_to_end_indexer_to_retriever() {
    run_in_glommio(|| async {
        // Smoke: an Upsert via the dispatcher must surface
        // through `TantivyLexicalRetriever::retrieve` against the
        // same shard. Exercises the full write→reload→search path
        // including the protected-token tokenizer.
        use std::sync::Arc;

        use brain_index::{
            LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItemId,
            TantivyLexicalRetriever,
        };

        let (_dir, dirs) = fresh_shard_dir(&[(NS.raw(), "brain".into())]);
        let indexes = lexical_indexes(dirs);
        let _handle = indexes
            .get(home())
            .expect("get lexical namespace")
            .memory_text
            .clone();
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let id = MemoryId::pack(0, 5, 0);
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id,
                text: "ticket ACME-1247 reproduces under load".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        let retriever = TantivyLexicalRetriever::new(indexes.clone());
        let result = retriever
            .retrieve(
                NS,
                &[home_space()],
                &LexicalQuery {
                    terms: vec!["acme-1247".into()],
                    ..Default::default()
                },
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve");

        assert_eq!(result.len(), 1, "indexed protected ID must surface");
        if let RankedItemId::Memory(found) = result[0].id {
            assert_eq!(found, id);
        } else {
            panic!("expected MemoryId");
        }

        // Borrow check — Arc<dyn LexicalRetriever> works.
        let _: Arc<dyn LexicalRetriever> = Arc::new(TantivyLexicalRetriever::new(indexes.clone()));
    })
}

/// Regression: the retriever is built *before* the indexer commits — the
/// production spawn order (the read side is constructed from the opened
/// space lexical indexes, then the indexer worker starts writing to the
/// same space. A freshly-committed doc must become visible to a subsequent
/// `retrieve` on that already-live retriever. This is the exact-token
/// known-answer failure mode: `end_to_end_indexer_to_retriever` builds the
/// retriever *after* every commit, so its first query always reloads off
/// the sentinel and can never catch a reload-gating decoupling. Here the
/// retriever is live across the commit, so the only way the doc surfaces is
/// if the indexer's commit bumped the same `commit_generation` counter the
/// retriever watches — the read-your-commits contract (invariant #7).
#[test]
fn live_retriever_observes_commit_via_shared_generation() {
    run_in_glommio(|| async {
        use brain_index::{
            LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItemId,
            TantivyLexicalRetriever,
        };

        let (_dir, dirs) = fresh_shard_dir(&[(NS.raw(), "brain".into())]);
        let indexes = lexical_indexes(dirs);

        // Read side built FIRST, from the same shard the indexer will write to
        // — mirrors `brain-server::shard::spawn`.
        let retriever = TantivyLexicalRetriever::new(indexes.clone());

        // Now start the real indexer worker on the same shard's handle.
        // N high, short interval — commits land via the time-based flush, the
        // production default shape (n=256, ms=1000) that a small corpus never
        // fills by count.
        let policy = CommitPolicy::new(256, Duration::from_millis(50));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        // Fifty near-duplicate prose docs, each carrying one unique nonce
        // token — the exact shape of the known-answer regression eval.
        let nonces: Vec<String> = (0..50).map(|i| format!("nonce{i:04}zdq")).collect();
        let ids: Vec<MemoryId> = (0..50).map(|i| MemoryId::pack(0, 1000 + i, 0)).collect();
        for (i, (id, nonce)) in ids.iter().zip(&nonces).enumerate() {
            dispatcher
                .dispatch(MemoryTextOp::Upsert {
                    id: *id,
                    text: format!(
                        "the quarterly planning meeting covered roadmap and staffing {nonce} \
                         and the team agreed on next steps for item {i}"
                    ),
                    speaker: None,
                    described: Vec::new(),
                    space: home_space(),
                    kind: MemoryKind::Episodic,
                    ingested_at: 0,
                    session: 0,
                })
                .await
                .expect("the indexer accepts the op");
        }

        // Poll the LIVE retriever (never rebuilt) until it observes the last
        // doc's nonce — proves the commit bumped the generation the retriever
        // watches and the reader reloaded.
        let cfg = LexicalRetrieverConfig::default();
        let last_nonce = nonces.last().unwrap().clone();
        let last_id = *ids.last().unwrap();
        let mut observed = false;
        for _ in 0..400 {
            let hits = retriever
                .retrieve(
                    NS,
                    &[home_space()],
                    &LexicalQuery {
                        terms: vec![last_nonce.clone()],
                        ..Default::default()
                    },
                    LexicalScope::MemoryText,
                    &cfg,
                )
                .expect("retrieve");
            if hits.iter().any(|h| h.id == RankedItemId::Memory(last_id)) {
                observed = true;
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        assert!(
            observed,
            "live retriever never observed the committed doc — reload gating \
             decoupled from the indexer's commit generation",
        );

        // Every nonce must resolve to exactly its own doc as the top hit: the
        // exact-token lexical signal isolates the true document out of 50
        // near-duplicates.
        for (id, nonce) in ids.iter().zip(&nonces) {
            let hits = retriever
                .retrieve(
                    NS,
                    &[home_space()],
                    &LexicalQuery {
                        terms: vec![nonce.clone()],
                        ..Default::default()
                    },
                    LexicalScope::MemoryText,
                    &cfg,
                )
                .expect("retrieve");
            assert!(!hits.is_empty(), "nonce {nonce} returned no lexical hit");
            assert_eq!(
                hits[0].id,
                RankedItemId::Memory(*id),
                "nonce {nonce} must rank its own doc first",
            );
        }

        drop(dispatcher);
        task.await;
    })
}

/// The live-rebuild control plane: `Quiesce` drops the writer (releasing
/// tantivy's exclusive per-directory lock so the shard can rebuild + swap
/// the index), and `Resume` rebuilds the writer on the reopened index and
/// resumes draining. This exercises the indexer half of the hot tantivy
/// rebuild dance end-to-end on the production Glommio runtime.
#[test]
fn quiesce_releases_lock_and_resume_rebuilds_writer() {
    use crate::index::text_indexer::IndexerControl;

    /// Poll until the index reports `want` hits for `query` or give up.
    async fn await_hits(index: &tantivy::Index, query: &str, want: usize) {
        for _ in 0..400 {
            if count_hits(index, query) == want {
                return;
            }
            sleep(Duration::from_millis(5)).await;
        }
        panic!("timed out waiting for {want} hit(s) for {query:?}");
    }

    run_in_glommio(|| async {
        let (_dir, dirs, indexes, _handle) =
            fresh_shard_with_namespaces(&[(NS.raw(), "brain".into())]);
        // N=1 so every op commits immediately — no interval races.
        let policy = CommitPolicy::new(1, Duration::from_secs(60));

        let (dispatcher, rx) = MemoryTextDispatcher::default_channel();
        let (_stop_tx, stop_rx) = flume::bounded::<()>(1);
        let (control_tx, control_rx) = flume::bounded::<IndexerControl>(2);
        let worker_indexes = indexes.clone();
        let task = glommio::spawn_local(async move {
            let _stop_tx = _stop_tx;
            run_memory_text_indexer(worker_indexes, rx, policy, stop_rx, control_rx).await;
        });

        // 1. Normal operation: alpha lands.
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: MemoryId::pack(0, 1, 0),
                text: "alpha".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        {
            let idx = indexes.get(home()).expect("get lexical namespace");
            await_hits(&idx.memory_text.index, "alpha", 1).await;
        }

        // 2. Quiesce: the indexer drops its writer and acks.
        let (ack_tx, ack_rx) = flume::bounded::<()>(1);
        control_tx
            .send_async(IndexerControl::Quiesce {
                space: home(),
                ack: ack_tx,
            })
            .await
            .expect("send quiesce");
        ack_rx.recv_async().await.expect("quiesce ack");

        // 3. Lock released: an external writer opens on the SAME dir (this
        //    would fail with a LockFailure if the indexer still held it).
        //    Write beta through it, mimicking the rebuild populating the dir.
        {
            let startup = SpaceLexical::open(dirs.as_ref(), home()).expect("reopen for rebuild");
            let idx = &startup.lexical.memory_text.index;
            let mut w = idx
                .writer_with_num_threads(1, 50_000_000)
                .expect("writer lock must be free after quiesce");
            let schema = idx.schema();
            let mut doc = TantivyDocument::default();
            doc.add_bytes(schema.get_field("memory_id").unwrap(), &2u128.to_be_bytes());
            doc.add_text(schema.get_field("text").unwrap(), "beta");
            doc.add_u64(schema.get_field("kind").unwrap(), 0);
            doc.add_u64(schema.get_field("ingested_at").unwrap(), 0);
            doc.add_u64(schema.get_field("session").unwrap(), 0);
            w.add_document(doc).expect("add beta");
            w.commit().expect("commit beta");
        }

        // 4. Resume after the registry releases its pre-rebuild space.
        indexes.release(home());
        let resumed = indexes.get(home()).expect("reopen for resume");
        let (ack_tx, ack_rx) = flume::bounded::<()>(1);
        control_tx
            .send_async(IndexerControl::Resume {
                space: home(),
                ack: ack_tx,
            })
            .await
            .expect("send resume");
        ack_rx.recv_async().await.expect("resume ack");

        // 5. Post-resume ops index against the new writer.
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: MemoryId::pack(0, 3, 0),
                text: "gamma".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        await_hits(&resumed.memory_text.index, "gamma", 1).await;

        // beta (external rebuild write) survived and gamma (resumed
        // indexer) is present — the writer genuinely rebuilt on the new
        // index, not the old one.
        assert_eq!(count_hits(&resumed.memory_text.index, "beta"), 1);
        assert_eq!(count_hits(&resumed.memory_text.index, "gamma"), 1);

        drop(dispatcher);
        drop(control_tx);
        task.await;
    })
}

/// A space whose lexical writer cannot be built loses only its own batch, and
/// every other space keeps draining.
///
/// One space's storage fault must not stop the indexer for every other space
/// on the shard: the writer is checked out per space, so a refusal is scoped
/// to the space that refused. The batch is dropped with an error rather than
/// retried forever, because the authoritative rows are in redb and a rebuild
/// reconstructs the index from them.
#[test]
fn a_space_whose_writer_cannot_be_built_does_not_stop_the_others() {
    use crate::index::text_indexer::IndexerControl;

    run_in_glommio(|| async {
        /// Poll until the index reports `want` hits for `query` or give up.
        async fn await_hits(index: &tantivy::Index, query: &str, want: usize) {
            for _ in 0..400 {
                if count_hits(index, query) == want {
                    return;
                }
                sleep(Duration::from_millis(5)).await;
            }
            panic!("timed out waiting for {want} hit(s) for {query:?}");
        }

        let other = SpaceAddress::new(NS, SpaceId::from([0x3Bu8; 16]));
        let (_dir, dirs, indexes, _handle) =
            fresh_shard_with_namespaces(&[(NS.raw(), "brain".into())]);
        // N=1 so each op commits on arrival and the failure is observable
        // without waiting out an interval.
        let policy = CommitPolicy::new(1, Duration::from_secs(60));

        let (dispatcher, rx) = MemoryTextDispatcher::default_channel();
        let (_stop_tx, stop_rx) = flume::bounded::<()>(1);
        let (control_tx, control_rx) = flume::bounded::<IndexerControl>(2);
        let worker_indexes = indexes.clone();
        let task = glommio::spawn_local(async move {
            let _stop_tx = _stop_tx;
            run_memory_text_indexer(worker_indexes, rx, policy, stop_rx, control_rx).await;
        });

        // Hold the home space's per-directory writer lock for the whole test,
        // so the indexer cannot build a writer for it.
        let blocked = brain_index::SpaceLexical::open(dirs.as_ref(), home())
            .expect("open the home space")
            .lexical;
        let lock_hog = blocked
            .memory_text
            .index
            .writer_with_num_threads::<TantivyDocument>(1, 50_000_000)
            .expect("hold the home space's writer lock");

        // An op for the home space cannot be written and is dropped.
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: MemoryId::pack(0, 1, 0),
                text: "alpha".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");

        // An op for a DIFFERENT space of the same namespace still lands. Its
        // arrival is the assertion: the drain loop is alive and serving, and
        // the refusal was scoped to the home space.
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id: MemoryId::pack(0, 2, 0),
                text: "gamma".into(),
                speaker: None,
                described: Vec::new(),
                space: other.space(),
                kind: MemoryKind::Episodic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        let other_index = indexes.get(other).expect("open the other space");
        await_hits(&other_index.memory_text.index, "gamma", 1).await;

        // The home space's document never reached its index: nothing was
        // written through the lock this test holds.
        assert_eq!(
            count_hits(&blocked.memory_text.index, "alpha"),
            0,
            "a space whose writer could not be built indexes nothing",
        );

        drop(control_tx);
        drop(dispatcher);
        task.await;
        drop(lock_hog);
    })
}

/// A memory written in one space is indexed in that space's own directory
/// and a lexical read of another space of the same namespace does not see it.
#[test]
fn a_write_in_one_space_is_indexed_there_and_invisible_from_another() {
    run_in_glommio(|| async {
        use brain_index::{
            LexicalDirs, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
            RankedItemId, TantivyLexicalRetriever,
        };

        let (_dir, dirs, indexes, handle) =
            fresh_shard_with_namespaces(&[(NS.raw(), "brain".into())]);
        let space_b = SpaceAddress::new(NS, SpaceId::from([0x3Bu8; 16]));
        let (dispatcher, task) = spawn_drain(
            indexes.clone(),
            CommitPolicy::new(1, Duration::from_secs(60)),
        );
        let id = MemoryId::pack(0, 41, 0);
        dispatcher
            .dispatch(MemoryTextOp::Upsert {
                id,
                text: "the zeppelin hangar inventory".into(),
                speaker: None,
                described: Vec::new(),
                space: home_space(),
                kind: MemoryKind::Semantic,
                ingested_at: 0,
                session: 0,
            })
            .await
            .expect("the indexer accepts the op");
        drop(dispatcher);
        task.await;

        let dir_a = dirs
            .dir(home(), LexicalScope::MemoryText)
            .expect("space A's directory");
        let dir_b = dirs
            .dir(space_b, LexicalScope::MemoryText)
            .expect("space B's directory");
        assert_ne!(dir_a, dir_b);
        assert!(dir_a.join("meta.json").is_file(), "A's index is on disk");
        assert_eq!(count_hits(&handle.index, "zeppelin"), 1);

        let retriever = TantivyLexicalRetriever::new(indexes.clone());
        let query = LexicalQuery {
            terms: vec!["zeppelin".into()],
            ..Default::default()
        };
        let cfg = LexicalRetrieverConfig::default();
        let in_a = retriever
            .retrieve(NS, &[home_space()], &query, LexicalScope::MemoryText, &cfg)
            .expect("read A");
        assert_eq!(
            in_a.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![RankedItemId::Memory(id)],
        );
        let in_b = retriever
            .retrieve(
                NS,
                &[space_b.space()],
                &query,
                LexicalScope::MemoryText,
                &cfg,
            )
            .expect("read B");
        assert!(in_b.is_empty(), "space B must not see space A's memory");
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

/// A space erase removes the space's index directory before it is
/// acknowledged, while another space's index and documents stand.
#[test]
fn closing_a_space_releases_the_cache_and_preserves_files_until_retirement() {
    run_in_glommio(|| async {
        use brain_index::{LexicalDirs, LexicalScope};

        let (_dir, dirs, indexes, keeper_handle) =
            fresh_shard_with_namespaces(&[(NS.raw(), "brain".into())]);
        let policy = CommitPolicy::new(1, Duration::from_secs(60));
        let (dispatcher, task) = spawn_drain(indexes.clone(), policy);

        let doomed = SpaceAddress::new(NS, SpaceId::from([0xD0u8; 16]));
        for (slot, text, space) in [
            (200u64, "erased alphaword", doomed.space()),
            (201u64, "erased gammaword", doomed.space()),
            (202u64, "retained betaword", home_space()),
        ] {
            dispatcher
                .dispatch(MemoryTextOp::Upsert {
                    id: MemoryId::pack(0, slot, 0),
                    text: text.into(),
                    speaker: None,
                    described: Vec::new(),
                    space,
                    kind: MemoryKind::Episodic,
                    ingested_at: 0,
                    session: 0,
                })
                .await
                .expect("the indexer accepts the op");
        }
        let doomed_dir = dirs
            .dir(doomed, LexicalScope::MemoryText)
            .expect("the doomed space's directory");
        let doomed_handle = indexes.get(doomed).expect("open the doomed space");
        let flushed = wait_for_count(
            || count_hits(&doomed_handle.memory_text.index, "erased"),
            2,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(flushed, 2, "the doomed space's documents were indexed");
        drop(doomed_handle);

        let (ack_tx, ack_rx) = flume::bounded(1);
        dispatcher
            .dispatch(MemoryTextOp::CloseSpace {
                namespace: NS,
                space: doomed.space(),
                ack: ack_tx,
            })
            .await
            .expect("the indexer accepts the op");
        ack_rx
            .recv_async()
            .await
            .expect("the indexer acknowledges the space erase");

        assert!(
            doomed_dir.exists(),
            "a close acknowledgment leaves file disposal to retirement",
        );
        assert!(!indexes.is_resident(doomed));

        drop(dispatcher);
        task.await;
        assert_eq!(
            count_hits(&keeper_handle.index, "betaword"),
            1,
            "another space's documents stand",
        );
    })
}

/// An open that raced a generation withdrawal leaves the directory intact, so
/// the batch is retried rather than parked for a keyed rebuild.
#[cfg(target_os = "linux")]
#[test]
fn a_withdrawn_open_retries_the_checkout_instead_of_requiring_a_rebuild() {
    use super::{CheckoutSchedule, PendingCheckout};
    use crate::index::text_indexer::writers::CheckoutError;

    let schedule =
        CheckoutSchedule::for_pool(&brain_index::WriterPermits::new(1, Duration::from_secs(1)));
    let space = SpaceAddress::new(NS, home_space());
    let mut checkout = PendingCheckout::Ready;
    checkout.failed(
        space,
        None,
        CheckoutError::from(brain_index::LexicalOpenError::Withdrawn { space }),
        schedule,
    );
    assert!(
        matches!(checkout, PendingCheckout::Retry { attempts: 1, .. }),
        "a withdrawn open is transient"
    );

    let mut refused = PendingCheckout::Ready;
    refused.failed(
        space,
        None,
        CheckoutError::from(brain_index::LexicalOpenError::Unaddressed {
            space,
            reason: "no generation".into(),
        }),
        schedule,
    );
    assert!(matches!(refused, PendingCheckout::RebuildRequired(_)));
}

/// Deferred-checkout retries double from the timer resolution up to the
/// pool's release bound, so a slower pool retries more slowly and never
/// further apart than its holders release.
#[cfg(target_os = "linux")]
#[test]
fn checkout_retries_double_up_to_the_pools_release_bound() {
    use super::{CheckoutSchedule, CHECKOUT_RETRY_BASE};

    for bound in [
        Duration::from_millis(250),
        Duration::from_secs(1),
        Duration::from_secs(60),
    ] {
        let pool = brain_index::WriterPermits::new(1, bound);
        let schedule = CheckoutSchedule::for_pool(&pool);
        assert_eq!(schedule.delay(0), CHECKOUT_RETRY_BASE);
        assert_eq!(schedule.delay(1), CHECKOUT_RETRY_BASE * 2);
        assert_eq!(schedule.delay(u32::MAX), bound, "release bound {bound:?}");
        let mut waited = Duration::ZERO;
        for attempt in 0..64 {
            let delay = schedule.delay(attempt);
            assert!(delay <= bound);
            assert!(
                delay <= waited + CHECKOUT_RETRY_BASE,
                "a retry never lags the time already waited by more than one first step: attempt {attempt}"
            );
            waited += delay;
        }
    }
}

/// A transient checkout failure is retried for one shutdown retry window from
/// the first failure and then requires a rebuild; waiting for a free writer
/// does not use up that window.
#[cfg(target_os = "linux")]
#[test]
fn a_transient_checkout_failure_requires_a_rebuild_once_the_retry_window_passes() {
    use std::time::Instant;

    use super::{CheckoutSchedule, PendingCheckout};
    use crate::index::text_indexer::writers::CheckoutError;

    let pool = brain_index::WriterPermits::new(1, Duration::from_secs(1));
    let schedule = CheckoutSchedule::for_pool(&pool);
    let window = crate::index::text_indexer::shutdown_retry_window(&pool);
    let space = SpaceAddress::new(NS, home_space());
    let withdrawn = || CheckoutError::from(brain_index::LexicalOpenError::Withdrawn { space });
    let now = Instant::now();

    let mut within = PendingCheckout::Retry {
        attempts: 3,
        at: now,
        failing_since: Some(now),
    };
    within.failed(space, None, withdrawn(), schedule);
    assert!(matches!(within, PendingCheckout::Retry { attempts: 4, .. }));

    let mut waited_for_a_writer = PendingCheckout::Retry {
        attempts: 40,
        at: now,
        failing_since: None,
    };
    waited_for_a_writer.failed(space, None, withdrawn(), schedule);
    assert!(matches!(waited_for_a_writer, PendingCheckout::Retry { .. }));

    let mut spent = PendingCheckout::Retry {
        attempts: 3,
        at: now,
        failing_since: Some(now - window),
    };
    spent.failed(space, None, withdrawn(), schedule);
    assert!(matches!(spent, PendingCheckout::RebuildRequired(_)));
}

#[cfg(target_os = "linux")]
#[test]
fn successive_permit_deferrals_back_off_without_starting_the_rebuild_window() {
    use super::{CheckoutSchedule, PendingCheckout};
    use std::time::Instant;

    let pool = brain_index::WriterPermits::new(1, Duration::from_millis(250));
    let _permit = pool.try_acquire().expect("hold the only writer permit");
    let schedule = CheckoutSchedule::for_pool(&pool);
    let mut checkout = PendingCheckout::Ready;

    for (attempt, delay_ms) in (1..).zip([1, 2, 4, 8, 16, 32, 64, 128, 250, 250, 250]) {
        let before = Instant::now();
        checkout.defer_for_permit(schedule);
        let after = Instant::now();
        let PendingCheckout::Retry {
            attempts,
            at,
            failing_since,
        } = checkout
        else {
            panic!("expected a retry on attempt {attempt}");
        };
        assert_eq!(attempts, attempt);
        assert_eq!(failing_since, None);
        let delay = Duration::from_millis(delay_ms);
        assert!(
            (before + delay..=after + delay).contains(&at),
            "attempt {attempt} must schedule a retry {delay:?} from the deferral",
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn shutdown_warns_once_and_identifies_the_space_when_the_writer_pool_stays_full() {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use tracing::field::Field;
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Instrument as _, Level, Metadata, Subscriber};

    type CapturedEvent = (Level, BTreeMap<String, String>);

    #[derive(Clone, Default)]
    struct ShutdownEvents(Arc<Mutex<Vec<CapturedEvent>>>);

    impl Subscriber for ShutdownEvents {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event()
                && metadata.target() == "brain_ops::text_indexer"
                && matches!(*metadata.level(), Level::WARN | Level::DEBUG)
        }

        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut fields = BTreeMap::new();
            event.record(&mut |field: &Field, value: &dyn std::fmt::Debug| {
                fields.insert(field.name().to_owned(), format!("{value:?}"));
            });
            self.0
                .lock()
                .unwrap()
                .push((*event.metadata().level(), fields));
        }
    }

    run_in_glommio(|| async {
        let (_dir, dirs) = fresh_shard_dir(&[(NS.raw(), "brain".into())]);
        let policy = CommitPolicy::new(usize::MAX, Duration::from_millis(50));
        let indexes = crate::index::text_indexer::lexical_indexes_sized(dirs, 1, policy);
        let _permit = indexes
            .writers()
            .try_acquire()
            .expect("hold the only writer permit through shutdown");

        let captured = ShutdownEvents::default();
        let _subscriber = tracing::subscriber::set_default(captured.clone());
        let (dispatcher, rx) = MemoryTextDispatcher::default_channel();
        let (stop_tx, stop_rx) = flume::bounded(1);
        let (_control_tx, control_rx) = flume::bounded(1);
        let task = glommio::spawn_local(
            run_memory_text_indexer(indexes, rx, policy, stop_rx, control_rx).in_current_span(),
        );

        dispatcher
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
        stop_tx.send(()).expect("signal memory shutdown");
        glommio::timer::timeout(Duration::from_secs(5), async move {
            task.await;
            Ok(())
        })
        .await
        .expect("memory indexer finishes with the writer permit held");

        let events = captured.0.lock().unwrap();
        let mut warnings = events.iter().filter(|(level, _)| *level == Level::WARN);
        let (_, summary) = warnings.next().expect("one shutdown WARN");
        assert!(warnings.next().is_none(), "only one shutdown WARN");
        assert_eq!(
            summary["message"],
            "memory text publications remain uncommitted at shutdown",
        );
        assert_eq!(summary["pending"], "1");
        assert_eq!(summary.get("spaces").map(String::as_str), Some("1"));
        assert_eq!(summary["awaiting_rebuild"], "0");

        let mut space_details = events.iter().filter(|(level, fields)| {
            *level == Level::DEBUG
                && fields.get("message").map(String::as_str)
                    == Some("memory text space has uncommitted publications at shutdown")
        });
        let (_, details) = space_details
            .next()
            .expect("one shutdown DEBUG for the space");
        assert!(
            space_details.next().is_none(),
            "only one shutdown DEBUG for the space"
        );
        assert_eq!(details["namespace"], NS.raw().to_string());
        assert_eq!(details["space"], home_space().0.to_string());
        assert_eq!(details["pending"], "1");
    });
}
