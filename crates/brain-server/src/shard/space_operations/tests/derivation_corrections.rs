//! Exact-space entity binding during assertion admission and historical recall
//! after an explicit statement retraction.

use std::time::Instant;

use brain_core::nodes::statement::TombstoneReason;
use brain_core::SubjectId;
use brain_index::{
    LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItemId,
    TantivyLexicalRetriever,
};
use brain_metadata::tables::statement::OpenStatementRows;
use brain_ops::index::text_indexer::{
    lexical_indexes, spawn_statement_text_indexer_local, CommitPolicy, LexicalUpdates,
    StatementTextDispatcher,
};
use brain_protocol::RetrieverNameWire;
use brain_workers::workers::DerivationMemberOutcome;
use redb::ReadableTable;

use super::derivation::{encode, target};
use super::*;

const SUBJECT: [u8; 16] = [9; 16];

#[test]
fn detection_catch_up_remains_queued_through_owner_restart() {
    use brain_core::nodes::assertion_derivation::DetectFailure;
    use brain_storage::wal::payload::{SpaceDerivationBody, SpaceDerivationPayload};
    use brain_workers::workers::SpaceDerivationMember;

    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let first = target(&fixture, fixture.first);
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, 1, 2).await;
        let id = fixture.memory(1);
        let [initial]: [_; 1] = owner
            .clone()
            .derivation_tracked_inputs(first, vec![id])
            .await
            .unwrap()
            .try_into()
            .unwrap();
        let deferred = SpaceDerivationMember::detection_catch_up(
            initial.active().unwrap(),
            DetectFailure::Deadline,
        )
        .unwrap();
        let write = glommio::spawn_local(owner.clone().commit_derivations(
            first,
            vec![deferred],
            brain_workers::workers::CommitGate::default(),
        ));
        let message = drain.recv_async().await.unwrap();
        let [record] = message.records.as_slice() else {
            panic!("one catch-up WAL record");
        };
        let payload = SpaceDerivationPayload::decode(&record.payload).unwrap();
        assert!(matches!(
            payload.entries()[0].body(),
            SpaceDerivationBody::DetectionCatchUp(_)
        ));
        deliver(message, &owner, Lsn(3));
        let outcome = write.await.unwrap();
        assert!(matches!(
            outcome.as_slice(),
            [DerivationMemberOutcome::Committed(member)] if member.counts().statements == 0
        ));
        assert_eq!(owner.derivation_backlog().catch_up_pending(), Some(1));
        owner.close().await;

        let (reopened, drain) = fixture.owner();
        reopened.rebuild_derivation_backlog().await;
        assert_eq!(reopened.derivation_backlog().depth(), 1);
        assert_eq!(reopened.derivation_backlog().catch_up_pending(), Some(1));
        let [retry]: [_; 1] = reopened
            .clone()
            .derivation_tracked_inputs(first, vec![id])
            .await
            .unwrap()
            .try_into()
            .unwrap();
        let retry = retry.active().unwrap();
        assert!(retry.detection_catch_up());
        assert_eq!(
            retry.attempt().key(),
            initial.active().unwrap().attempt().key()
        );
        let outcome = commit(&reopened, &drain, first, id, 4).await;
        assert!(matches!(
            outcome,
            DerivationMemberOutcome::Committed(member) if member.counts().statements == 1
        ));
        assert_eq!(reopened.derivation_backlog().depth(), 0);
        assert_eq!(reopened.derivation_backlog().catch_up_pending(), Some(0));
        reopened.close().await;
    });
}

/// The extraction worker's own decision settles a write awaiting detection
/// catch-up through the real adapter and owner. A terminal composition
/// failure settles it at once as a permanent provider failure; a detection
/// that stays unavailable is retried on the configured backoff until the
/// attempt budget is spent, then settles as retries exhausted. Either way
/// the catch-up obligation and the queue row are released.
#[test]
fn the_worker_settles_a_write_it_gives_up_on_during_detection_catch_up() {
    use std::cell::Cell;
    use std::rc::Rc;

    use brain_core::nodes::assertion_derivation::{
        ComposeFailure, ComposedAssertions, DetectFailure, DetectedSpans,
    };
    use brain_core::retry_backoff::RetryBackoff;
    use brain_extractors::framework::assertion_stages::{
        ComposeInput, ComposePort, DetectInput, DetectPort, StageFuture, StageOutput,
    };
    use brain_metadata::{read_events, read_pipeline, FailureCause, ReportedStage, WriteEvent};
    use brain_workers::workers::extractor::ExtractorRetryPolicy;
    use brain_workers::workers::SpaceDerivationPort;
    use brain_workers::{ExtractorWorker, Worker, WorkerContext};

    use super::super::adapters::SpaceDerivationAdapter;

    /// Detection fails with `failure` for its first `failures` runs.
    struct Detector {
        runs: Cell<u32>,
        failures: u32,
        failure: DetectFailure,
    }

    impl DetectPort for Detector {
        fn detect<'a>(
            &'a self,
            input: DetectInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
            Box::pin(async move {
                let run = self.runs.get();
                self.runs.set(run + 1);
                if run < self.failures {
                    return Err(self.failure);
                }
                input.complete(Vec::new())
            })
        }
    }

    /// A provider that refuses every composition.
    struct RefusingComposer {
        runs: Cell<u32>,
    }

    impl ComposePort for RefusingComposer {
        fn compose<'a>(
            &'a self,
            _input: ComposeInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
            self.runs.set(self.runs.get() + 1);
            Box::pin(async { Err(ComposeFailure::ProviderRefused) })
        }
    }

    const BUDGET: u32 = 3;

    for (detect_failures, detect_failure, cause, detections, compositions) in [
        // One unavailable detection records catch-up; the caught-up attempt
        // then meets a provider refusal and settles at once.
        (
            1,
            DetectFailure::Deadline,
            FailureCause::PermanentProviderFailure,
            2,
            1,
        ),
        // The recording attempt plus every budgeted catch-up attempt fails.
        (
            u32::MAX,
            DetectFailure::Unavailable,
            FailureCause::RetryExhausted,
            1 + BUDGET,
            0,
        ),
    ] {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let first = target(&fixture, fixture.first);
            let (owner, drain) = fixture.owner();
            encode(&fixture, &owner, &drain, 1, 2).await;
            let id = fixture.memory(1);

            let detector = Rc::new(Detector {
                runs: Cell::new(0),
                failures: detect_failures,
                failure: detect_failure,
            });
            let composer = Rc::new(RefusingComposer { runs: Cell::new(0) });
            let policy = ExtractorRetryPolicy {
                max_apply_attempts_per_memory: BUDGET,
                backoff: RetryBackoff::new(Duration::from_millis(1), Duration::from_millis(4))
                    .unwrap(),
                ..ExtractorRetryPolicy::default()
            };
            let (_queue, queued) = flume::unbounded();
            let worker = ExtractorWorker::new(queued)
                .with_space_stages(
                    Rc::clone(&detector) as Rc<dyn DetectPort>,
                    Rc::clone(&composer) as Rc<dyn ComposePort>,
                )
                .with_space_derivation(Rc::new(SpaceDerivationAdapter::new(owner.clone()))
                    as Rc<dyn SpaceDerivationPort>)
                .with_retry_policy(policy);
            let root = tempfile::tempdir().unwrap();
            let shard = brain_workers::test_support::shard_fixture(
                root.path(),
                Arc::new(NativeFixtureEmbedder::default()),
            );
            let ctx = WorkerContext {
                ops: Rc::new(
                    brain_ops::test_support::ops_context_for_tests_owning_tempdir(shard.executor),
                ),
                shutdown: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            };
            let delivering = glommio::spawn_local({
                let owner = owner.clone();
                let drain = drain.clone();
                async move {
                    let mut lsn = 3;
                    while let Ok(message) = drain.recv_async().await {
                        deliver(message, &owner, Lsn(lsn));
                        lsn += 1;
                    }
                }
            });

            let deadline = Instant::now() + Duration::from_secs(20);
            while owner.derivation_backlog().depth() != 0 {
                assert!(
                    Instant::now() < deadline,
                    "the worker never settled the write"
                );
                worker.run_cycle(&ctx).await.unwrap();
                glommio::timer::sleep(Duration::from_millis(5)).await;
            }
            drop(delivering);

            assert_eq!(detector.runs.get(), detections, "{cause:?}");
            assert_eq!(composer.runs.get(), compositions, "{cause:?}");
            assert_eq!(owner.derivation_backlog().catch_up_pending(), Some(0));
            assert!(owner
                .clone()
                .derivation_tracked_inputs(first, vec![id])
                .await
                .unwrap()
                .is_empty());

            let key = SlotKey::new(first.namespace(), first.space()).unwrap();
            let read = owner
                .published(key, JobClass::Foreground, None)
                .await
                .unwrap()
                .read()
                .unwrap();
            let failure = read
                .records()
                .with_scoped_snapshot(unavailable, |txn, _| {
                    let (_, journal) = read_events(txn, 0, 1024).map_err(unavailable)?.into_parts();
                    let write = journal
                        .iter()
                        .find_map(|item| match item.event() {
                            WriteEvent::Queued(obligation)
                                if obligation.stage().reported() == ReportedStage::Extraction
                                    && obligation.item() == id.to_be_bytes() =>
                            {
                                Some(item.write())
                            }
                            _ => None,
                        })
                        .expect("the write queued the memory's extraction");
                    Ok(read_pipeline(txn, write)
                        .map_err(unavailable)?
                        .and_then(|pipeline| pipeline.failure()))
                })
                .unwrap()
                .expect("the write reports its extraction failure");
            assert_eq!(failure.stage(), ReportedStage::Extraction);
            assert_eq!(failure.cause(), cause);
            owner.close().await;
        });
    }
}

/// Commit one member's settlement at `lsn` and return its outcome.
async fn commit(
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    target: SpaceDerivationTarget,
    memory: MemoryId,
    lsn: u64,
) -> DerivationMemberOutcome {
    let member = AssertionFixture::PERSON.load(owner, target, memory).await;
    let commit = glommio::spawn_local(owner.clone().commit_derivations(
        target,
        vec![member],
        brain_workers::workers::CommitGate::default(),
    ));
    let message = drain.recv_async().await.unwrap();
    deliver(message, owner, Lsn(lsn));
    let mut outcomes = commit.await.unwrap();
    assert_eq!(outcomes.len(), 1, "{outcomes:?}");
    outcomes.remove(0)
}

/// Repeated cited names resolve to one entity in the publishing space.
#[test]
fn candidates_attach_to_the_spaces_own_entity() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        for slot in 1..=2 {
            encode(&fixture, &owner, &drain, slot, slot * 2).await;
            let outcome = commit(&owner, &drain, first, fixture.memory(slot), slot * 2 + 1).await;
            let DerivationMemberOutcome::Committed(committed) = outcome else {
                panic!("named assertion must commit");
            };
            assert_eq!(committed.fact_documents()[0].subject_name, "Priya Nair");
        }

        let read_entities = |read: super::super::registry::SlotRead| {
            read.records()
                .with_scoped_snapshot(unavailable, |txn, scope| {
                    brain_metadata::entity::ops::entity_resolve_canonical_all_types(
                        txn,
                        read.keys(),
                        scope,
                        "Priya Nair",
                    )
                    .map_err(unavailable)
                })
                .unwrap()
        };
        let first_key = SlotKey::new(first.namespace(), first.space()).unwrap();
        let sibling_key = SlotKey::new(fixture.namespace, fixture.sibling.space()).unwrap();
        assert_eq!(
            read_entities(
                owner
                    .published(first_key, JobClass::Foreground, None)
                    .await
                    .unwrap()
                    .read()
                    .unwrap()
            )
            .len(),
            1
        );
        assert!(read_entities(
            owner
                .published(sibling_key, JobClass::Foreground, None)
                .await
                .unwrap()
                .read()
                .unwrap()
        )
        .is_empty());
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn retraction_preserves_historical_evidence_and_withdraws_it_at_its_recorded_boundary() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let space = fixture.first.space();
        let generation_lexical = Arc::new(crate::shard::tantivy_recovery::GenerationLexical::new(
            fixture.stores.clone(),
            Arc::new(CustodyCache::new(Some(fixture.keys.clone()))),
            brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
        ));
        let indexes = lexical_indexes(generation_lexical.dirs());
        let (dispatcher, documents) = StatementTextDispatcher::channel(16);
        let (shutdown, stopping) = flume::bounded(1);
        let (_control, controls) = flume::bounded(1);
        let indexer = spawn_statement_text_indexer_local(
            Arc::clone(&indexes),
            documents,
            CommitPolicy::new(1, Duration::from_secs(60)),
            stopping,
            controls,
            dispatcher.ready().clone(),
        );
        let lexical = LexicalUpdates::new(None, Some(Arc::new(dispatcher)));
        let (wal, drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_lexical_updates(lexical),
        );
        encode(&fixture, &owner, &drain, 1, 2).await;
        encode(&fixture, &owner, &drain, 2, 3).await;
        let first = target(&fixture, fixture.first);

        let DerivationMemberOutcome::Committed(stated) =
            commit(&owner, &drain, first, fixture.memory(1), 4).await
        else {
            panic!("the stating member commits");
        };
        assert_eq!(stated.counts().statements, 1);
        let [document] = stated
            .into_documents()
            .try_into()
            .expect("one statement document");
        let claim = document.id;

        let key = SlotKey::new(fixture.namespace, space).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !owner
            .pending_lexical_changes(Arc::clone(&published), None, Lsn(u64::MAX), 1)
            .await
            .unwrap()
            .is_empty()
        {
            assert!(
                Instant::now() < deadline,
                "the statement was never published"
            );
            glommio::timer::sleep(Duration::from_millis(5)).await;
        }

        let caller = fixture.caller(fixture.first, Some(SubjectId::from_bytes(SUBJECT)));
        let mut editor = caller.clone().with_operation_key([0xA2; 16]);
        editor.permissions |= brain_metadata::api_keys::bits::RESOLVE;
        let retract = glommio::spawn_local(owner.clone().edit(
            editor,
            brain_protocol::envelope::request::RequestBody::StatementRetract(
                brain_protocol::StatementRetractRequest {
                    statement_id: claim.to_bytes(),
                    reason: TombstoneReason::UserRequest.as_u8(),
                    reason_message: "the source claim was withdrawn".into(),
                    act_as: None,
                },
            ),
        ));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(5));
        assert!(matches!(
            retract.await.unwrap(),
            brain_protocol::envelope::response::ResponseBody::StatementRetract(_)
        ));

        let retriever = Arc::new(TantivyLexicalRetriever::new(indexes));
        let postings = retriever
            .retrieve(
                fixture.namespace,
                &[space],
                &LexicalQuery {
                    terms: vec!["Google".into()],
                    ..Default::default()
                },
                LexicalScope::StatementText,
                &LexicalRetrieverConfig::default(),
            )
            .unwrap();
        assert_eq!(
            postings.len(),
            1,
            "retraction retains the statement posting"
        );
        assert_eq!(postings[0].id, RankedItemId::Statement(claim));
        shutdown.send(()).unwrap();
        indexer.await;

        let key = SlotKey::new(fixture.namespace, space).unwrap();
        let read = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap()
            .read()
            .unwrap();
        let invalidated_at = read
            .records()
            .with_scoped_snapshot(unavailable, |txn, _| {
                let table = txn.open_statement_rows().unwrap();
                let row = table.get(&claim.to_bytes()).unwrap().unwrap().value();
                assert!(row.canonical_citations().next().is_none());
                Ok(row.record_invalidated_at_unix_nanos.unwrap())
            })
            .unwrap();
        drop(read);

        let (index, writer) =
            brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
        let writer = Arc::new(brain_ops::RealWriterHandle::new(
            fixture.stores.clone(),
            writer,
        ));
        let executor = brain_planner::ExecutorContext::new(
            Arc::new(NativeFixtureEmbedder::default()),
            index,
            fixture.stores.clone(),
            writer,
        );
        let ctx = brain_ops::test_support::ops_context_for_tests(executor, fixture._root.path())
            .with_lexical_retriever(retriever);
        let mut request = super::isolation::recall_request(None);
        request.cue_text = "affect Google".into();
        request.subject_name = AssertionFixture::PERSON.referent.into();
        request.as_of_record_time_unix_nanos = Some(invalidated_at - 1);
        let historical = Box::pin(owner.clone().recall(
            caller.clone(),
            request.clone(),
            brain_protocol::envelope::ServerRequestId(1),
            &ctx,
            Instant::now() + Duration::from_secs(3),
            &brain_telemetry::StageClock::start(),
            None,
        ))
        .await
        .unwrap();
        let hit = historical
            .memories
            .iter()
            .find(|hit| hit.memory_id == fixture.memory(1).raw())
            .expect("historical statement recall finds the source memory");
        assert!(hit
            .contributing_retrievers
            .contains(&RetrieverNameWire::Statement));
        assert!(!hit.claims.is_empty());

        request.as_of_record_time_unix_nanos = Some(invalidated_at);
        let current = Box::pin(owner.clone().recall(
            caller,
            request,
            brain_protocol::envelope::ServerRequestId(1),
            &ctx,
            Instant::now() + Duration::from_secs(3),
            &brain_telemetry::StageClock::start(),
            None,
        ))
        .await
        .unwrap();
        assert!(current.memories.iter().all(|hit| {
            hit.claims.is_empty()
                && !hit
                    .contributing_retrievers
                    .contains(&RetrieverNameWire::Statement)
        }));
        owner.close().await;
    });
}
