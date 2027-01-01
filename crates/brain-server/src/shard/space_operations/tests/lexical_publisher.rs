//! Derivation commits answer after apply. The publisher makes statements
//! searchable in pages, settles each change, and resumes pending changes
//! on admission or when the indexer announces it is ready.

use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::Mutex;
use std::time::Instant;

use proptest::prelude::*;

use brain_index::{
    LexicalGenerationIdentity, LexicalIndexes, LexicalQuery, LexicalRetriever,
    LexicalRetrieverConfig, LexicalScope, PinnedStatementTail, RankedItemId, SpaceAddress,
    TantivyLexicalRetriever,
};
use brain_metadata::{
    apply_transition, read_events, read_pipeline, FailureCause, JournalItem, MemoryPipeline,
    Obligation, PipelineStageState, PipelineSummary, ProgressChange, ReportedStage, Transition,
    WriteEvent, WriteKey,
};
use brain_ops::index::text_indexer::statement::StatementPublicationError;
use brain_ops::index::text_indexer::{
    lexical_indexes, read_statement_tail, spawn_statement_text_indexer_local, CommitPolicy,
    IndexerControl, LexicalUpdates, StatementTextDispatcher, StatementTextOp,
};
use brain_ops::AdminRestoreOutcome;
use brain_protocol::{ForgetMode, ForgetRequest, RequestBody, ResponseBody};
use brain_workers::workers::DerivationMemberOutcome;
use tracing::Instrument;

use brain_core::deadline::ServiceDeadline;

use super::super::lexical_publisher::{LaneRefusalReport, ParkedPublications};
use super::derivation::{encode, target};
use super::session_delete::{request, Seeder, DELETED};
use super::*;

/// The statement indexer as a space owner reaches it: the publications it
/// received and when, whether it goes down after a number of publications,
/// dropping every later one unanswered, whether it refuses every publication, or a number of
/// the first ones, with a commit failure, whether it is
/// severed, losing every op as a crash loses its queued batch, and whether
/// it holds the next publication until it is let through.
struct IndexerLink {
    refusing: AtomicBool,
    refusals_left: AtomicUsize,
    severed: AtomicBool,
    publications: AtomicUsize,
    down_after: AtomicUsize,
    arrivals: Mutex<Vec<Instant>>,
    held: Mutex<Option<flume::Receiver<()>>>,
    holding: AtomicBool,
}

impl Default for IndexerLink {
    fn default() -> Self {
        Self {
            refusing: AtomicBool::new(false),
            refusals_left: AtomicUsize::new(0),
            severed: AtomicBool::new(false),
            publications: AtomicUsize::new(0),
            down_after: AtomicUsize::new(usize::MAX),
            arrivals: Mutex::new(Vec::new()),
            held: Mutex::new(None),
            holding: AtomicBool::new(false),
        }
    }
}

impl IndexerLink {
    fn severed() -> Arc<Self> {
        let link = Arc::new(Self::default());
        link.severed.store(true, Ordering::SeqCst);
        link
    }

    /// A link to an indexer that takes every publication and refuses it.
    fn refusing() -> Arc<Self> {
        let link = Arc::new(Self::default());
        link.refusing.store(true, Ordering::SeqCst);
        link
    }

    /// A link to an indexer that refuses its first `publications` and takes
    /// every later one.
    fn refusing_first(publications: usize) -> Arc<Self> {
        let link = Arc::new(Self::default());
        link.refusals_left.store(publications, Ordering::SeqCst);
        link
    }

    /// Whether the publication arriving now is refused.
    fn refuses(&self) -> bool {
        self.refusing.load(Ordering::SeqCst)
            || self
                .refusals_left
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
    }

    fn recover(&self) {
        self.refusing.store(false, Ordering::SeqCst);
    }

    fn publications(&self) -> usize {
        self.publications.load(Ordering::SeqCst)
    }

    /// A link that goes down once it has received `publications`.
    fn down_after(publications: usize) -> Arc<Self> {
        let link = Arc::new(Self::default());
        link.down_after.store(publications, Ordering::SeqCst);
        link
    }

    /// Hold the next publication until the answered sender is dropped or sent to.
    fn hold_next(&self) -> flume::Sender<()> {
        let (release, held) = flume::bounded(1);
        *self.held.lock().unwrap() = Some(held);
        release
    }

    /// Whether a publication is held now.
    fn holding(&self) -> bool {
        self.holding.load(Ordering::SeqCst)
    }

    async fn wait_until_holding(&self, page: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.holding() || self.publications() != page {
            assert!(
                Instant::now() < deadline,
                "publication {page} never reached its hold"
            );
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }
    }

    /// When each publication arrived.
    fn arrivals(&self) -> Vec<Instant> {
        self.arrivals.lock().unwrap().clone()
    }

    /// Forward `ops` to the indexer while it is up; a publication sent while
    /// it is down is dropped, so its caller sees the indexer fail.
    async fn relay(
        self: Arc<Self>,
        ops: flume::Receiver<StatementTextOp>,
        indexer: flume::Sender<StatementTextOp>,
    ) {
        while let Ok(op) = ops.recv_async().await {
            if self.severed.load(Ordering::SeqCst) {
                continue;
            }
            if matches!(op, StatementTextOp::Tracked(_)) {
                self.arrivals.lock().unwrap().push(Instant::now());
                let received = self.publications.fetch_add(1, Ordering::SeqCst);
                let held = self.held.lock().unwrap().take();
                if let Some(held) = held {
                    self.holding.store(true, Ordering::SeqCst);
                    // A send and a dropped sender both let the publication through.
                    let _released = held.recv_async().await;
                    self.holding.store(false, Ordering::SeqCst);
                }
                if received >= self.down_after.load(Ordering::SeqCst) {
                    continue;
                }
            }
            let op = match op {
                StatementTextOp::Tracked(publication) if self.refuses() => {
                    publication.refuse(StatementPublicationError::Commit);
                    continue;
                }
                op => op,
            };
            if indexer.send_async(op).await.is_err() {
                return;
            }
        }
    }
}

/// A space owner whose statement documents go to a live statement indexer
/// committing under `policy`.
struct LexicalOwner {
    owner: Arc<SpaceOperations>,
    drain: flume::Receiver<WalAppendMessage>,
    indexes: Arc<LexicalIndexes>,
    shutdown: flume::Sender<()>,
    control: flume::Sender<IndexerControl>,
    indexer: glommio::Task<()>,
}

impl LexicalOwner {
    fn start(fixture: &Fixture, policy: CommitPolicy) -> Self {
        Self::start_with(fixture, policy, Arc::default(), false)
    }

    /// An owner reaching its statement indexer through `link`; one that
    /// `stops_before_publication` leaves every derivation as a crash between
    /// its commit and its lexical publication leaves it.
    fn start_with(
        fixture: &Fixture,
        policy: CommitPolicy,
        link: Arc<IndexerLink>,
        stops_before_publication: bool,
    ) -> Self {
        let generation_lexical = Arc::new(crate::shard::tantivy_recovery::GenerationLexical::new(
            fixture.stores.clone(),
            Arc::new(CustodyCache::new(Some(fixture.keys.clone()))),
            brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
        ));
        let indexes = lexical_indexes(generation_lexical.dirs());
        let (dispatcher, sent) = StatementTextDispatcher::channel(16);
        let (forward, documents) = flume::bounded(16);
        glommio::spawn_local(link.relay(sent, forward)).detach();
        let (shutdown, stopping) = flume::bounded(1);
        let (control, controls) = flume::bounded(1);
        let indexer = spawn_statement_text_indexer_local(
            Arc::clone(&indexes),
            documents,
            policy,
            stopping,
            controls,
            dispatcher.ready().clone(),
        );
        let lexical = LexicalUpdates::new(None, Some(Arc::new(dispatcher)));
        let (wal, drain) = channel_wal_sink();
        let mut owner = SpaceOperations::new(
            fixture.stores.clone(),
            Some(Arc::clone(&fixture.keys)),
            wal,
            RedbCommittedWatermark::new(),
        )
        .unwrap()
        .with_lexical_updates(lexical);
        owner.stops_before_lexical_publication = stops_before_publication;
        let owner = Arc::new(owner);
        Self {
            owner,
            drain,
            indexes,
            shutdown,
            control,
            indexer,
        }
    }

    /// Commit the person assertion of `slot`'s memory at `lsn`.
    async fn commit(&self, fixture: &Fixture, slot: u64, lsn: u64) -> DerivationMemberOutcome {
        self.commit_assertion(fixture, slot, lsn, AssertionFixture::PERSON)
            .await
    }

    async fn commit_assertion(
        &self,
        fixture: &Fixture,
        slot: u64,
        lsn: u64,
        assertion: AssertionFixture<'_>,
    ) -> DerivationMemberOutcome {
        let first = target(fixture, fixture.first);
        let member = assertion
            .load(&self.owner, first, fixture.memory(slot))
            .await;
        let commit = glommio::spawn_local(self.owner.clone().commit_derivations(
            first,
            vec![member],
            brain_workers::workers::CommitGate::default(),
        ));
        let message = self.drain.recv_async().await.unwrap();
        deliver(message, &self.owner, Lsn(lsn));
        let mut outcomes = commit.await.unwrap();
        assert_eq!(outcomes.len(), 1, "{outcomes:?}");
        outcomes.remove(0)
    }

    /// Give each statement a distinct subject so the fact cell cannot fold
    /// separate changes into evidence for one statement.
    async fn commit_distinct_statement(&self, fixture: &Fixture, slot: u64) -> RankedItemId {
        let index = u8::try_from(slot).unwrap();
        let subject = format!(
            "{}ara {}ell",
            char::from(b'A' + index),
            char::from(b'K' + index)
        );
        let text = format!("{subject} affect Google.");
        let identity = fixture.first;
        let caller = fixture.caller(identity, Some(SubjectId::from_bytes([9; 16])));
        let phase = fixture.memory_phase(identity, &caller, slot, &text, None);
        let intent = fixture.intent_for_phase(identity, RequestId::from([index; 16]), 11, phase);
        let write = glommio::spawn_local(self.owner.clone().persist_encode(caller, intent));
        deliver(
            self.drain.recv_async().await.unwrap(),
            &self.owner,
            Lsn(slot * 2),
        );
        write.await.unwrap();

        let outcome = self
            .commit_assertion(
                fixture,
                slot,
                slot * 2 + 1,
                AssertionFixture {
                    referent: &subject,
                    ..AssertionFixture::PERSON
                },
            )
            .await;
        RankedItemId::Statement(committed_statement(outcome))
    }

    /// Statement postings matching the person assertion's object.
    fn statement_hits(&self, fixture: &Fixture) -> Vec<RankedItemId> {
        TantivyLexicalRetriever::new(Arc::clone(&self.indexes))
            .retrieve(
                fixture.namespace,
                &[fixture.first.space()],
                &LexicalQuery {
                    terms: vec!["Google".into()],
                    ..Default::default()
                },
                LexicalScope::StatementText,
                &LexicalRetrieverConfig::default(),
            )
            .unwrap()
            .into_iter()
            .map(|hit| hit.id)
            .collect()
    }

    /// Search facts over the generation's unpublished tail, pinned beside the
    /// statement documents published when the snapshot it was read from opened.
    async fn search_statements(
        &self,
        fixture: &Fixture,
    ) -> (PinnedStatementTail, Vec<RankedItemId>) {
        let published = self
            .owner
            .published(Self::key(fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        let identity = published.identity();
        let read = published.read().unwrap();
        let generation = LexicalGenerationIdentity::new(
            *identity.namespace().as_bytes(),
            *identity.space().0.as_bytes(),
            *identity.generation().as_bytes(),
        )
        .unwrap();
        let address = SpaceAddress::new(fixture.namespace, identity.space());
        let retriever = TantivyLexicalRetriever::new(Arc::clone(&self.indexes));
        let mut tail = None;
        let published_statements = retriever
            .published_statements(address, generation, &mut || {
                tail = Some(
                    read.records()
                        .with_scoped_snapshot(unavailable, |txn, scope| {
                            read_statement_tail(txn, identity, scope, read.keys())
                                .map_err(unavailable)
                        })
                        .unwrap(),
                );
            })
            .unwrap();
        let tail = tail
            .expect("pinning opens the snapshot")
            .with_published(published_statements)
            .unwrap();
        let hits = retriever
            .retrieve_facts(
                address,
                generation,
                &LexicalQuery {
                    terms: vec!["Google".into()],
                    ..Default::default()
                },
                &tail,
                &LexicalRetrieverConfig::default(),
            )
            .unwrap()
            .into_iter()
            .map(|hit| hit.id)
            .collect();
        (tail, hits)
    }

    /// Take the space's statement writer away from the indexer, as a live
    /// rebuild does: a publication to the space fails until it resumes.
    async fn quiesce(&self, fixture: &Fixture) {
        let (ack, acked) = flume::bounded(1);
        self.control
            .send_async(IndexerControl::Quiesce {
                space: brain_index::SpaceAddress::new(fixture.namespace, fixture.first.space()),
                ack,
            })
            .await
            .unwrap();
        acked.recv_async().await.unwrap();
    }

    /// Hand the space's statement writer back to the indexer, and wait until
    /// the retry the indexer's announcement starts has run to its end.
    async fn resume(&self, fixture: &Fixture) {
        let finished = self.owner.lexical_publisher.finished();
        let (ack, acked) = flume::bounded(1);
        self.control
            .send_async(IndexerControl::Resume {
                space: brain_index::SpaceAddress::new(fixture.namespace, fixture.first.space()),
                ack,
            })
            .await
            .unwrap();
        acked.recv_async().await.unwrap();
        self.finished_since(finished).await;
    }

    /// Wait for the publisher to finish the run after `finished`.
    async fn finished_since(&self, finished: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.owner.lexical_publisher.finished() == finished {
            assert!(
                Instant::now() < deadline,
                "the publisher did not finish its run"
            );
            glommio::timer::sleep(Duration::from_millis(5)).await;
        }
    }

    fn key(fixture: &Fixture) -> SlotKey {
        SlotKey::new(fixture.namespace, fixture.first.space()).unwrap()
    }

    /// Soft-FORGET `slot`'s memory, committed at `lsn`.
    async fn forget(&self, fixture: &Fixture, slot: u64, lsn: u64) {
        let caller = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::FULL,
        );
        let request = RequestBody::Forget(ForgetRequest {
            memory_id: fixture.memory(slot).raw(),
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: None,
        });
        let operation = brain_ops::NativeSingleOperation::prepare(
            &caller
                .clone()
                .with_operation_key(*uuid::Uuid::now_v7().as_bytes()),
            request,
        )
        .unwrap();
        let forget = glommio::spawn_local(
            self.owner
                .clone()
                .single_operation(caller, operation)
                .in_current_span(),
        );
        deliver(
            self.drain.recv_async().await.unwrap(),
            &self.owner,
            Lsn(lsn),
        );
        let ResponseBody::Forget(response) = forget.await.unwrap() else {
            panic!("a FORGET answers with its receipt");
        };
        assert!(!response.was_already_forgotten);
    }

    /// Restore `slot`'s soft-forgotten memory, committed at `lsn`.
    async fn restore(&self, fixture: &Fixture, slot: u64, lsn: u64) {
        let restore = glommio::spawn_local(
            self.owner
                .clone()
                .restore_memory(
                    NAMESPACE.into(),
                    fixture.first.space(),
                    fixture.memory(slot),
                )
                .in_current_span(),
        );
        deliver(
            self.drain.recv_async().await.unwrap(),
            &self.owner,
            Lsn(lsn),
        );
        assert_eq!(restore.await.unwrap(), AdminRestoreOutcome::Restored);
    }

    /// Run `write`, and wait until the recovery it started ran to its end.
    async fn settled_after<F: std::future::Future<Output = ()>>(&self, write: F) {
        let finished = self.owner.lexical_publisher.finished();
        write.await;
        self.finished_since(finished).await;
    }

    /// Run `write`, whose changes are the next publication `link` receives,
    /// and wait until the publication run carrying them has ended. The run is
    /// held at `link` with that publication while the finished count is read;
    /// a generation runs one publication run at a time, so the next run to
    /// finish is that one.
    async fn published_through<F: std::future::Future<Output = ()>>(
        &self,
        link: &IndexerLink,
        write: F,
    ) {
        let publication = link.publications() + 1;
        let release = link.hold_next();
        write.await;
        link.wait_until_holding(publication).await;
        let finished = self.owner.lexical_publisher.finished();
        drop(release);
        self.finished_since(finished).await;
    }

    /// Wait until the space's lane has no job admitted and no driver running:
    /// every lane job already started has then been counted as served. The
    /// deadline is a failure bound for a lane that never drains, not an
    /// assumption about how long a job runs.
    async fn lane_idle(&self, fixture: &Fixture) {
        let slot = self.owner.registry.slot(Self::key(fixture)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !slot.lane().is_idle() {
            assert!(
                Instant::now() < deadline,
                "the space's lane never went idle"
            );
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }
    }

    /// Open the space and wait for the admission's publication run to end.
    async fn reopen_space(&self, fixture: &Fixture) {
        let finished = self.owner.lexical_publisher.finished();
        self.owner
            .published(Self::key(fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        self.finished_since(finished).await;
    }

    /// The settlement journal of the space and the pipeline of the write
    /// whose lexical publication `memory` is.
    async fn settlement(&self, fixture: &Fixture, memory: MemoryId) -> Settlement {
        let read = self
            .owner
            .published(Self::key(fixture), JobClass::Foreground, None)
            .await
            .unwrap()
            .read()
            .unwrap();
        read.records()
            .with_scoped_snapshot(unavailable, |txn, _| {
                let mut journal = Vec::new();
                loop {
                    let after = journal
                        .last()
                        .map_or(0, |item: &JournalItem| item.position());
                    let (_, page) = read_events(txn, after, 1024)
                        .map_err(unavailable)?
                        .into_parts();
                    if page.is_empty() {
                        break;
                    }
                    journal.extend(page);
                }
                let write = journal
                    .iter()
                    .find_map(|item| match item.event() {
                        WriteEvent::Queued(obligation)
                            if obligation.stage().reported()
                                == ReportedStage::LexicalPublication
                                && obligation.item() == memory.to_be_bytes() =>
                        {
                            Some(item.write())
                        }
                        _ => None,
                    })
                    .expect("the derivation queued the memory's lexical publication");
                let pipeline = read_pipeline(txn, write).map_err(unavailable)?.unwrap();
                Ok(Settlement {
                    write,
                    journal,
                    pipeline,
                })
            })
            .unwrap()
    }

    /// Complete `memory`'s link stages, which this fixture runs no worker
    /// for, so its write ends once its lexical publication ends.
    async fn drain_link_stages(&self, fixture: &Fixture, memory: MemoryId) {
        let write = self.settlement(fixture, memory).await.write;
        let published = self
            .owner
            .published(Self::key(fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        let writer = generation_writer(published.records(), published.identity()).await;
        writer
            .resident()
            .commit_with_records(published.placement(), unavailable, |_, txn| {
                for (step, stage) in [
                    brain_metadata::Stage::AutoEdges,
                    brain_metadata::Stage::TemporalEdges,
                ]
                .into_iter()
                .enumerate()
                {
                    let obligation = Obligation::new(stage, memory.to_be_bytes(), write.lsn());
                    apply_transition(
                        &txn,
                        Transition::new(
                            brain_metadata::OperationKey::wal_member(WriteKey::new(
                                write.lsn(),
                                (1 << 30) + step as u32,
                            )),
                            write,
                            ProgressChange::Skip(obligation),
                        )
                        .with_event_time(1),
                    )
                    .map_err(unavailable)?;
                }
                txn.commit().map_err(unavailable)
            })
            .unwrap();
    }

    async fn stop(self) {
        self.owner.close().await;
        self.shutdown.send(()).unwrap();
        self.indexer.await;
    }
}

struct Settlement {
    write: WriteKey,
    journal: Vec<JournalItem>,
    pipeline: MemoryPipeline,
}

impl Settlement {
    fn lexical(&self) -> PipelineStageState {
        self.pipeline
            .stage(brain_metadata::Stage::LexicalPublication)
            .unwrap()
            .state()
    }

    /// The write's lifecycle events, in journal order.
    fn events(&self) -> Vec<WriteEvent> {
        self.journal
            .iter()
            .filter(|item| item.write() == self.write)
            .map(|item| item.event())
            .collect()
    }

    fn lexical_events(&self) -> Vec<WriteEvent> {
        self.events()
            .into_iter()
            .filter(|event| match event {
                WriteEvent::Started(obligation)
                | WriteEvent::Retrying(obligation)
                | WriteEvent::Queued(obligation)
                | WriteEvent::Completed { obligation, .. } => {
                    obligation.stage().reported() == ReportedStage::LexicalPublication
                }
                WriteEvent::Failed(failure) => failure.stage() == ReportedStage::LexicalPublication,
                _ => false,
            })
            .collect()
    }
}

fn committed_statement(outcome: DerivationMemberOutcome) -> brain_core::StatementId {
    let DerivationMemberOutcome::Committed(committed) = outcome else {
        panic!("the person assertion commits");
    };
    let [document] = committed
        .into_documents()
        .try_into()
        .expect("one statement document");
    document.id
}

/// Take the generation's single writer from outside its lane. Each lane job
/// (a publication step, a planning build) holds the writer while it runs and
/// a second writer is refused with `WriterHeld`, so this takes it once the
/// lane is between jobs. The deadline is a failure bound for a writer that is
/// never released, not an assumption about when the lane is free.
async fn generation_writer(
    records: &brain_planner::executor::ResidentSpaceRecords,
    identity: SpaceIdentity,
) -> brain_planner::executor::ResidentSpaceWrite {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match records.try_write(identity) {
            Ok(writer) => return writer,
            Err(brain_planner::executor::ResidentSpaceRecordsError::Access(
                brain_planner::executor::SpaceAccessError::WriterHeld,
            )) => {
                assert!(
                    Instant::now() < deadline,
                    "the space's writer was never released"
                );
                glommio::timer::sleep(Duration::from_millis(1)).await;
            }
            Err(error) => panic!("the space's writer could not be taken: {error}"),
        }
    }
}

/// The reply completes with the tracked publication still held at the indexer.
#[test]
fn a_derivation_commit_is_answered_while_the_statement_indexer_holds_its_publication() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let release = link.hold_next();
        let statement = glommio::timer::timeout(Duration::from_secs(3), async {
            Ok(committed_statement(lexical.commit(&fixture, 1, 3).await))
        })
        .await
        .expect("derivation waited for its held statement publication");

        link.wait_until_holding(1).await;
        assert!(lexical.statement_hits(&fixture).is_empty());
        assert_eq!(lexical.pending(&fixture).await, 1);
        assert_eq!(
            lexical
                .owner
                .processing_flow()
                .lag(LexicalOwner::key(&fixture)),
            1
        );
        assert_eq!(
            lexical
                .settlement(&fixture, fixture.memory(1))
                .await
                .lexical(),
            PipelineStageState::Queued
        );

        let trace_key = (LexicalOwner::key(&fixture), fixture.memory(1), 2);
        let timing = || {
            lexical
                .owner
                .derivation_timing
                .inspect(trace_key)
                .and_then(|trace| {
                    trace.stages.into_iter().find(|row| {
                        row.stage == brain_core::derivation_timing::Stage::LexicalPublication
                    })
                })
        };
        assert!(timing().is_none());

        let finished = lexical.owner.lexical_publisher.finished();
        drop(release);
        lexical.finished_since(finished).await;
        assert_eq!(lexical.pending(&fixture).await, 0);
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)]
        );
        assert_eq!(
            lexical
                .settlement(&fixture, fixture.memory(1))
                .await
                .lexical(),
            PipelineStageState::Completed
        );
        assert_eq!(
            lexical
                .owner
                .processing_flow()
                .lag(LexicalOwner::key(&fixture)),
            0
        );
        assert_eq!(timing().unwrap().outcome, TimingOutcome::Success);
        lexical.stop().await;
    });
}

#[test]
fn a_committed_statement_is_found_by_text_search_before_its_publication() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(
            &fixture,
            CommitPolicy::new(256, Duration::from_secs(60)),
            Arc::clone(&link),
            false,
        );
        let release = link.hold_next();
        let statement = lexical.commit_distinct_statement(&fixture, 1).await;
        link.wait_until_holding(1).await;
        // This fixture runs the statement indexer alone, so open the empty generation indexes.
        lexical
            .indexes
            .get(SpaceAddress::new(fixture.namespace, fixture.first.space()))
            .unwrap();
        assert_eq!(lexical.pending(&fixture).await, 1);
        assert!(lexical.statement_hits(&fixture).is_empty());
        let (tail, hits) = lexical.search_statements(&fixture).await;
        assert!(!tail.tail().is_empty());
        assert_eq!(hits, [statement]);

        drop(release);
        lexical.published_everything(&fixture).await;
        let (tail, hits) = lexical.search_statements(&fixture).await;
        assert!(tail.tail().is_empty());
        assert_eq!(hits, [statement]);
        lexical.stop().await;
    });
}

#[test]
fn the_first_statement_of_a_new_space_is_found_before_its_first_publication() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(
            &fixture,
            CommitPolicy::new(256, Duration::from_secs(60)),
            Arc::clone(&link),
            false,
        );
        let release = link.hold_next();
        let statement = lexical.commit_distinct_statement(&fixture, 1).await;
        link.wait_until_holding(1).await;

        let space = SpaceAddress::new(fixture.namespace, fixture.first.space());
        let path = lexical
            .indexes
            .dirs()
            .dir(space, LexicalScope::StatementText)
            .unwrap();
        assert!(!path.exists());
        assert!(!lexical.indexes.is_resident(space));
        assert_eq!(lexical.pending(&fixture).await, 1);
        let (tail, hits) = lexical.search_statements(&fixture).await;
        assert!(!tail.tail().is_empty());
        assert_eq!(hits, [statement]);
        assert!(!path.exists());

        drop(release);
        lexical.published_everything(&fixture).await;
        let (tail, hits) = lexical.search_statements(&fixture).await;
        assert!(tail.tail().is_empty());
        assert_eq!(hits, [statement]);
        lexical.stop().await;
    });
}

proptest! {
    // Each case opens a resident space and its statement writer.
    #![proptest_config(ProptestConfig::with_cases(4))]

    #[test]
    fn every_applied_change_is_published_once_within_its_window(
        first_burst in 2_u64..=3,
        later_bursts in proptest::collection::vec(1_u64..=3, 0..=1),
    ) {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let policy = CommitPolicy::new(256, Duration::from_secs(60));
            let link = Arc::new(IndexerLink::default());
            let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
            let mut release = link.hold_next();
            let mut held = vec![lexical.commit_distinct_statement(&fixture, 1).await];
            let mut commits = 1;
            let mut pages = 1;
            let mut visible = Vec::new();
            link.wait_until_holding(pages).await;
            assert!(lexical.statement_hits(&fixture).is_empty());

            for burst in std::iter::once(first_burst).chain(later_bursts) {
                let mut next = Vec::new();
                for _ in 0..burst {
                    commits += 1;
                    next.push(lexical.commit_distinct_statement(&fixture, commits).await);
                }
                assert_eq!(link.publications(), pages);
                assert_eq!(lexical.pending(&fixture).await, held.len() + next.len());

                let release_next = link.hold_next();
                drop(release);
                release = release_next;
                pages += 1;
                link.wait_until_holding(pages).await;
                visible.append(&mut held);
                assert_hits(&lexical, &fixture, &visible);
                assert_eq!(lexical.pending(&fixture).await, next.len());
                held = next;
            }

            drop(release);
            lexical.published_everything(&fixture).await;
            visible.extend(held);
            assert_hits(&lexical, &fixture, &visible);
            assert_eq!(link.publications(), pages);
            assert!(pages < commits as usize);
            for slot in 1..=commits {
                let settled = lexical.settlement(&fixture, fixture.memory(slot)).await;
                assert_eq!(settled.lexical(), PipelineStageState::Completed);
                assert!(
                    matches!(
                        settled.lexical_events().as_slice(),
                        [WriteEvent::Queued(_), WriteEvent::Started(_), WriteEvent::Completed { .. }]
                    ),
                    "{:?}", settled.lexical_events()
                );
            }
            lexical.stop().await;
            assert_eq!(link.publications(), pages, "all triggers were drained");
        });
    }
    #[test]
    fn text_search_across_the_publication_handoff_finds_each_statement_exactly_once(
        bursts in proptest::collection::vec(proptest::collection::vec(any::<bool>(), 1..=3), 1..=3),
    ) {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let policy = CommitPolicy::new(256, Duration::from_secs(60));
            let link = Arc::new(IndexerLink::default());
            let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
            lexical.reopen_space(&fixture).await;
            let published = lexical
                .owner
                .published(LexicalOwner::key(&fixture), JobClass::Foreground, None)
                .await
                .unwrap();
            let mut committed = Vec::new();

            for burst in bursts {
                let settled_count = committed.len();
                let first_page = link.publications() + 1;
                let release = link.hold_next();
                for (index, search_after_commit) in burst.into_iter().enumerate() {
                    let slot = committed.len() as u64 + 1;
                    committed.push(lexical.commit_distinct_statement(&fixture, slot).await);
                    if index == 0 {
                        link.wait_until_holding(first_page).await;
                        lexical
                            .indexes
                            .get(SpaceAddress::new(fixture.namespace, fixture.first.space()))
                            .unwrap();
                    }
                    if search_after_commit {
                        let (_, hits) = lexical.search_statements(&fixture).await;
                        assert_each_hit_once(&hits, &committed);
                    }
                }

                assert_hits(&lexical, &fixture, &committed[..settled_count]);
                let (tail, hits) = lexical.search_statements(&fixture).await;
                assert!(!tail.tail().is_empty());
                assert_each_hit_once(&hits, &committed);

                // An occupied writer leaves the searchable page pending until retry.
                let writer = generation_writer(published.records(), published.identity()).await;
                drop(release);
                while !lexical.statement_hits(&fixture).contains(&committed[settled_count]) {
                    glommio::timer::sleep(Duration::from_millis(1)).await;
                }
                assert_eq!(lexical.pending(&fixture).await, committed.len() - settled_count);
                let (tail, hits) = lexical.search_statements(&fixture).await;
                assert!(!tail.tail().is_empty());
                assert_each_hit_once(&hits, &committed);

                drop(writer);
                lexical.trigger_publication(&fixture).await;
                lexical.published_everything(&fixture).await;
                let (tail, hits) = lexical.search_statements(&fixture).await;
                assert!(tail.tail().is_empty());
                assert_each_hit_once(&hits, &committed);
            }
            lexical.stop().await;
        });
    }

}

fn assert_hits(lexical: &LexicalOwner, fixture: &Fixture, expected: &[RankedItemId]) {
    assert_each_hit_once(&lexical.statement_hits(fixture), expected);
}

fn assert_each_hit_once(hits: &[RankedItemId], expected: &[RankedItemId]) {
    assert_eq!(hits.len(), expected.len(), "{hits:?}");
    assert!(hits.iter().all(|id| expected.contains(id)), "{hits:?}");
    for id in expected {
        assert_eq!(hits.iter().filter(|hit| *hit == id).count(), 1, "{id:?}");
    }
}

/// A publication whose completion could not be recorded, another writer
/// holding the space when its statement became searchable, stays pending:
/// the statement indexer's next announcement publishes it again and
/// completes it.
#[test]
fn publication_whose_completion_could_not_be_recorded_completes_on_the_indexers_next_announcement()
{
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(
            &fixture,
            CommitPolicy::new(256, Duration::from_secs(60)),
            Arc::clone(&link),
            false,
        );
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let release = link.hold_next();
        let statement = committed_statement(lexical.commit(&fixture, 1, 3).await);
        link.wait_until_holding(1).await;
        let finished = lexical.owner.lexical_publisher.finished();
        let published = lexical
            .owner
            .published(LexicalOwner::key(&fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        let other_writer = generation_writer(published.records(), published.identity()).await;
        drop(release);
        lexical.finished_since(finished).await;
        assert_hits(&lexical, &fixture, &[RankedItemId::Statement(statement)]);
        let unrecorded = lexical.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(unrecorded.lexical(), PipelineStageState::Queued);
        assert_eq!(lexical.pending(&fixture).await, 1);

        drop(other_writer);
        lexical.quiesce(&fixture).await;
        lexical.resume(&fixture).await;
        let completed = lexical.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(completed.lexical(), PipelineStageState::Completed);
        assert_eq!(lexical.pending(&fixture).await, 0);
        lexical.stop().await;
    });
}

/// A crash between a derivation's commit and its lexical publication leaves
/// the publication open. The next process publishes it when the space is
/// opened: the statement becomes searchable and the publication completes,
/// so the write settles.
#[test]
fn publication_left_open_by_a_crash_after_the_derivation_commit_completes_when_the_space_reopens() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let crashed = LexicalOwner::start_with(&fixture, policy, Arc::default(), true);
        encode(&fixture, &crashed.owner, &crashed.drain, 1, 2).await;
        let statement = committed_statement(crashed.commit(&fixture, 1, 3).await);
        crashed.drain_link_stages(&fixture, fixture.memory(1)).await;
        let open = crashed.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(open.lexical(), PipelineStageState::Queued);
        assert!(crashed.statement_hits(&fixture).is_empty());
        crashed.stop().await;

        let restarted = LexicalOwner::start(&fixture, policy);
        restarted.reopen_space(&fixture).await;

        assert_eq!(
            restarted.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the recovered statement is searchable"
        );
        let settled = restarted.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(settled.lexical(), PipelineStageState::Completed);
        assert!(
            matches!(
                settled.lexical_events().as_slice(),
                [
                    WriteEvent::Queued(_),
                    WriteEvent::Started(_),
                    WriteEvent::Completed { .. }
                ]
            ),
            "{:?}",
            settled.lexical_events()
        );
        assert_eq!(settled.pipeline.summary(), PipelineSummary::Settled);
        assert_eq!(settled.events().last(), Some(&WriteEvent::Settled));
        restarted.stop().await;
    });
}

/// A refused publication stays queued for another attempt. The next write
/// triggers a page that publishes both changes and settles the retried one.
#[test]
fn failed_publication_is_retried_and_completes_once_the_indexer_recovers() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = IndexerLink::refusing();
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let finished = lexical.owner.lexical_publisher.finished();
        let failed = committed_statement(lexical.commit(&fixture, 1, 3).await);
        lexical.finished_since(finished).await;
        lexical.drain_link_stages(&fixture, fixture.memory(1)).await;
        let retrying = lexical.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(retrying.lexical(), PipelineStageState::Retrying);
        assert_eq!(retrying.pipeline.summary(), PipelineSummary::Processing);

        link.recover();
        encode(&fixture, &lexical.owner, &lexical.drain, 2, 4).await;
        let next = committed_statement(lexical.commit(&fixture, 2, 5).await);
        lexical.published_everything(&fixture).await;

        let hits = lexical.statement_hits(&fixture);
        assert!(
            hits.contains(&RankedItemId::Statement(failed))
                && hits.contains(&RankedItemId::Statement(next)),
            "both statements are searchable: {hits:?}"
        );
        let completed = lexical.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(completed.lexical(), PipelineStageState::Completed);
        assert!(
            matches!(
                completed.lexical_events().as_slice(),
                [
                    WriteEvent::Queued(_),
                    WriteEvent::Started(_),
                    WriteEvent::Retrying(_),
                    WriteEvent::Started(_),
                    WriteEvent::Completed { .. }
                ]
            ),
            "{:?}",
            completed.lexical_events()
        );
        assert_eq!(completed.events().last(), Some(&WriteEvent::Settled));
        lexical.stop().await;
    });
}

/// A publication the indexer refuses at every attempt fails its stage after
/// the last one: the write halts with a lexical publication failure.
#[test]
fn publication_that_keeps_failing_halts_its_write_with_a_publication_failure() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let lexical = LexicalOwner::start_with(&fixture, policy, IndexerLink::refusing(), false);
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        lexical.commit(&fixture, 1, 3).await;
        lexical.drain_link_stages(&fixture, fixture.memory(1)).await;
        lexical.stop().await;
        for _ in 1..brain_metadata::MAX_LEXICAL_PUBLICATION_ATTEMPTS {
            let restarted =
                LexicalOwner::start_with(&fixture, policy, IndexerLink::refusing(), false);
            restarted.reopen_space(&fixture).await;
            restarted.stop().await;
        }

        let restarted = LexicalOwner::start(&fixture, policy);
        restarted.reopen_space(&fixture).await;
        assert!(
            restarted.statement_hits(&fixture).is_empty(),
            "a failed publication is not attempted again"
        );
        let halted = restarted.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(
            halted.lexical(),
            PipelineStageState::Failed(FailureCause::PublicationFailed)
        );
        let failure = halted
            .events()
            .into_iter()
            .find_map(|event| match event {
                WriteEvent::Failed(failure) => Some(failure),
                _ => None,
            })
            .expect("the write records its lexical publication failure");
        assert_eq!(failure.stage(), ReportedStage::LexicalPublication);
        assert_eq!(failure.cause(), FailureCause::PublicationFailed);
        assert_eq!(halted.pipeline.summary(), PipelineSummary::Halted(failure));
        assert_eq!(halted.events().last(), Some(&WriteEvent::Halted(failure)));
        restarted.stop().await;
    });
}

/// Opening a space whose publications all completed publishes nothing.
#[test]
fn admission_with_no_open_publications_publishes_nothing() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let lexical = LexicalOwner::start(&fixture, policy);
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        lexical.commit(&fixture, 1, 3).await;
        lexical.stop().await;

        let link = Arc::new(IndexerLink::default());
        let restarted = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        restarted.reopen_space(&fixture).await;
        assert_eq!(link.publications(), 0);
        restarted.stop().await;
    });
}

/// A publication the indexer did not take while it had the space's writer
/// away consumes no attempt: the write's publication stays queued, and is
/// published again when the indexer resumes the space, with no further write
/// to the space. The statement becomes searchable and the write settles.
#[test]
fn failed_publication_is_retried_when_the_indexer_resumes_without_another_write() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let lexical = LexicalOwner::start(&fixture, policy);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let finished = lexical.owner.lexical_publisher.finished();
        lexical.quiesce(&fixture).await;
        let statement = committed_statement(lexical.commit(&fixture, 1, 3).await);
        lexical.finished_since(finished).await;
        lexical.drain_link_stages(&fixture, fixture.memory(1)).await;
        let deferred = lexical.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(deferred.lexical(), PipelineStageState::Queued);
        assert!(lexical.statement_hits(&fixture).is_empty());

        lexical.resume(&fixture).await;

        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the retried statement is searchable"
        );
        let settled = lexical.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(settled.lexical(), PipelineStageState::Completed);
        assert!(
            !settled
                .lexical_events()
                .iter()
                .any(|event| matches!(event, WriteEvent::Retrying(_))),
            "the deferred publication consumed no attempt: {:?}",
            settled.lexical_events()
        );
        assert_eq!(settled.pipeline.summary(), PipelineSummary::Settled);
        assert_eq!(settled.events().last(), Some(&WriteEvent::Settled));
        lexical.stop().await;
    });
}

/// A publication that failed an attempt runs again once the retry backoff
/// for that attempt has passed, with no further write, admission or
/// announcement of the indexer: the statement becomes searchable and the
/// write settles.
#[test]
fn failed_publication_runs_again_after_its_retry_backoff_with_no_other_trigger() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let backoff = Duration::from_millis(300);
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = IndexerLink::refusing_first(1);
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.owner.lexical_publisher.set_retry_backoff(
            brain_core::retry_backoff::RetryBackoff::new(backoff, backoff).unwrap(),
        );
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let statement = committed_statement(lexical.commit(&fixture, 1, 3).await);
        lexical.drain_link_stages(&fixture, fixture.memory(1)).await;

        let deadline = Instant::now() + Duration::from_secs(10);
        let settled = loop {
            let settlement = lexical.settlement(&fixture, fixture.memory(1)).await;
            if settlement.lexical() == PipelineStageState::Completed {
                break settlement;
            }
            assert!(
                Instant::now() < deadline,
                "the failed publication never ran again: {:?}",
                settlement.lexical_events()
            );
            glommio::timer::sleep(Duration::from_millis(5)).await;
        };
        assert!(
            matches!(
                settled.lexical_events().as_slice(),
                [
                    WriteEvent::Queued(_),
                    WriteEvent::Started(_),
                    WriteEvent::Retrying(_),
                    WriteEvent::Started(_),
                    WriteEvent::Completed { .. }
                ]
            ),
            "{:?}",
            settled.lexical_events()
        );
        assert_eq!(settled.pipeline.summary(), PipelineSummary::Settled);
        let arrivals = link.arrivals();
        assert_eq!(arrivals.len(), 2, "one refused publication and one retry");
        assert!(
            arrivals[1].saturating_duration_since(arrivals[0]) >= backoff,
            "the retry waited for its backoff"
        );
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the retried statement is searchable"
        );
        lexical.stop().await;
    });
}

/// A publication whose lane step expires in the lane's queue before it
/// starts runs again on the retry backoff, with no further write, admission
/// or announcement of the indexer: it starts, the statement becomes
/// searchable and the write settles.
#[test]
fn publication_whose_lane_step_expired_starts_and_settles_with_no_other_trigger() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let backoff = Duration::from_millis(300);
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.owner.lexical_publisher.set_retry_backoff(
            brain_core::retry_backoff::RetryBackoff::new(backoff, backoff).unwrap(),
        );
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        lexical
            .owner
            .expired_lexical_steps
            .store(1, Ordering::SeqCst);
        let statement = committed_statement(lexical.commit(&fixture, 1, 3).await);
        lexical.drain_link_stages(&fixture, fixture.memory(1)).await;

        let deadline = Instant::now() + Duration::from_secs(10);
        let settled = loop {
            let settlement = lexical.settlement(&fixture, fixture.memory(1)).await;
            if settlement.lexical() == PipelineStageState::Completed {
                break settlement;
            }
            assert!(
                Instant::now() < deadline,
                "the queued publication never started: {:?}",
                settlement.lexical_events()
            );
            glommio::timer::sleep(Duration::from_millis(5)).await;
        };
        assert_eq!(
            lexical.owner.expired_lexical_steps.load(Ordering::SeqCst),
            0,
            "the lane expired the publication's first step"
        );
        assert!(
            matches!(
                settled.lexical_events().as_slice(),
                [
                    WriteEvent::Queued(_),
                    WriteEvent::Started(_),
                    WriteEvent::Completed { .. }
                ]
            ),
            "{:?}",
            settled.lexical_events()
        );
        assert_eq!(settled.pipeline.summary(), PipelineSummary::Settled);
        assert_eq!(link.publications(), 1, "one publication, after the retry");
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the statement is searchable"
        );
        lexical.stop().await;
    });
}

/// Each announcement of the indexer retries a failed publication once; one
/// the indexer refuses at every attempt halts its write after the last, and
/// later announcements attempt it no more.
#[test]
fn publication_failing_every_announced_retry_halts_after_its_last_attempt() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = IndexerLink::refusing();
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let finished = lexical.owner.lexical_publisher.finished();
        lexical.commit(&fixture, 1, 3).await;
        lexical.finished_since(finished).await;
        lexical.drain_link_stages(&fixture, fixture.memory(1)).await;
        for _ in 1..brain_metadata::MAX_LEXICAL_PUBLICATION_ATTEMPTS {
            lexical.resume(&fixture).await;
        }
        let attempts = link.publications();

        let halted = lexical.settlement(&fixture, fixture.memory(1)).await;
        assert_eq!(
            halted.lexical(),
            PipelineStageState::Failed(FailureCause::PublicationFailed)
        );
        let PipelineSummary::Halted(failure) = halted.pipeline.summary() else {
            panic!("the write halts: {:?}", halted.pipeline.summary());
        };
        assert_eq!(failure.stage(), ReportedStage::LexicalPublication);
        assert_eq!(halted.events().last(), Some(&WriteEvent::Halted(failure)));
        let started = halted
            .lexical_events()
            .into_iter()
            .filter(|event| matches!(event, WriteEvent::Started(_)))
            .count();
        assert_eq!(
            started,
            brain_metadata::MAX_LEXICAL_PUBLICATION_ATTEMPTS as usize
        );
        assert_eq!(
            attempts,
            brain_metadata::MAX_LEXICAL_PUBLICATION_ATTEMPTS as usize
        );

        let (ack, acked) = flume::bounded(1);
        lexical
            .control
            .send_async(IndexerControl::Resume {
                space: brain_index::SpaceAddress::new(fixture.namespace, fixture.first.space()),
                ack,
            })
            .await
            .unwrap();
        acked.recv_async().await.unwrap();
        glommio::timer::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            link.publications(),
            attempts,
            "a halted publication is not retried"
        );
        lexical.stop().await;
    });
}

/// The fact a memory alone evidenced is published; the memory is forgotten
/// in a process that crashed before the statement indexer committed anything
/// of the FORGET. When the space is next opened, the fact leaves statement
/// search.
#[test]
fn forgotten_fact_whose_lexical_removal_was_lost_to_a_crash_leaves_search_when_the_space_reopens() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let live = LexicalOwner::start(&fixture, policy);
        encode(&fixture, &live.owner, &live.drain, 1, 2).await;
        let statement = committed_statement(live.commit(&fixture, 1, 3).await);
        live.stop().await;

        let crashed = LexicalOwner::start_with(&fixture, policy, IndexerLink::severed(), true);
        crashed.forget(&fixture, 1, 4).await;
        assert_eq!(
            crashed.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the crash lost the FORGET's lexical removal"
        );
        crashed.stop().await;

        let restarted = LexicalOwner::start(&fixture, policy);
        restarted.reopen_space(&fixture).await;
        assert!(
            restarted.statement_hits(&fixture).is_empty(),
            "the forgotten memory's fact left statement search"
        );
        restarted.stop().await;
    });
}

/// A FORGET whose lexical removal failed while the indexer had the space's
/// writer away is published again when the indexer resumes the space, with no
/// further write to the space.
#[test]
fn forgotten_fact_whose_lexical_removal_failed_leaves_search_when_the_indexer_resumes() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let lexical = LexicalOwner::start(&fixture, policy);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let statement = committed_statement(lexical.commit(&fixture, 1, 3).await);
        lexical.published_everything(&fixture).await;
        lexical.quiesce(&fixture).await;
        lexical.settled_after(lexical.forget(&fixture, 1, 4)).await;
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the removal failed while the writer was away"
        );

        lexical.resume(&fixture).await;

        assert!(
            lexical.statement_hits(&fixture).is_empty(),
            "the forgotten memory's fact left statement search"
        );
        lexical.stop().await;
    });
}

/// A memory forgotten and then restored, both lost to a crash before the
/// statement indexer committed anything of them, ends with its fact
/// searchable: the restore is published after the FORGET.
#[test]
fn forget_then_restore_lost_to_a_crash_ends_with_the_fact_searchable_when_the_space_reopens() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let live = LexicalOwner::start(&fixture, policy);
        encode(&fixture, &live.owner, &live.drain, 1, 2).await;
        let statement = committed_statement(live.commit(&fixture, 1, 3).await);
        live.stop().await;

        let crashed = LexicalOwner::start_with(&fixture, policy, IndexerLink::severed(), true);
        crashed.forget(&fixture, 1, 4).await;
        crashed.restore(&fixture, 1, 5).await;
        crashed.stop().await;

        let restarted = LexicalOwner::start(&fixture, policy);
        restarted.reopen_space(&fixture).await;
        assert_eq!(
            restarted.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the restored memory's fact is searchable"
        );
        restarted.stop().await;
    });
}

/// A FORGET takes its memory's fact out of statement search, and a restore
/// of the memory brings it back, each published in commit order.
#[test]
fn forgotten_fact_leaves_search_and_returns_when_its_memory_is_restored() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let lexical = LexicalOwner::start(&fixture, policy);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let statement = committed_statement(lexical.commit(&fixture, 1, 3).await);
        lexical.published_everything(&fixture).await;

        lexical.forget(&fixture, 1, 4).await;
        lexical.published_everything(&fixture).await;
        assert!(lexical.statement_hits(&fixture).is_empty());

        lexical.restore(&fixture, 1, 5).await;
        lexical.published_everything(&fixture).await;
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)]
        );
        lexical.stop().await;
    });
}

/// The quiescent verdict of `status` once the link and edge stages this
/// fixture runs no worker for have drained, settling the write they hold.
fn quiescent_once_links_drain(
    status: &brain_protocol::ops::space_state::SpaceStatusResponse,
) -> bool {
    brain_protocol::ops::space_state::SpaceStatusResponse {
        settled: true,
        links_pending: 0,
        auto_edges_pending: 0,
        temporal_edges_pending: 0,
        ..status.clone()
    }
    .with_quiescent_verdict()
    .quiescent
}

/// A FORGET's lexical change, which no write waits on, holds the space's
/// status unquiescent and counted as pending lexical publication until the
/// statement indexer has published it.
#[test]
fn space_status_counts_a_change_no_write_waits_on_until_it_is_published() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        lexical.commit(&fixture, 1, 3).await;
        lexical.published_everything(&fixture).await;
        let before = lexical.status(&fixture).await;
        assert_eq!(before.lexical_publication_pending, 0, "{before:?}");
        assert!(quiescent_once_links_drain(&before), "{before:?}");

        let publication = link.publications() + 1;
        let release = link.hold_next();
        lexical.forget(&fixture, 1, 4).await;
        link.wait_until_holding(publication).await;
        let held = lexical.status(&fixture).await;
        assert!(held.lexical_publication_pending >= 1, "{held:?}");
        assert!(!held.quiescent, "{held:?}");
        assert!(!quiescent_once_links_drain(&held), "{held:?}");

        let finished = lexical.owner.lexical_publisher.finished();
        drop(release);
        lexical.finished_since(finished).await;
        let published = lexical.status(&fixture).await;
        assert_eq!(published.lexical_publication_pending, 0, "{published:?}");
        assert!(quiescent_once_links_drain(&published), "{published:?}");
        lexical.stop().await;
    });
}

/// Once every change is published, a recovery of the space reads one empty
/// range: it takes no lane job, publishes nothing and leaves the registry
/// sample as it was.
#[test]
fn publisher_with_nothing_pending_takes_no_lane_job_and_counts_nothing() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        lexical.commit(&fixture, 1, 3).await;
        lexical.published_everything(&fixture).await;
        lexical
            .published_through(&link, lexical.forget(&fixture, 1, 4))
            .await;
        assert_eq!(lexical.pending(&fixture).await, 0);
        lexical.lane_idle(&fixture).await;
        let publications = link.publications();
        let before = format!("{:?}", lexical.owner.registry_sample());

        let key = LexicalOwner::key(&fixture);
        let slot = lexical.owner.registry.slot(key).unwrap();
        let resident = SpaceRegistry::resident_identity(&slot).unwrap();
        lexical
            .settled_after(async { lexical.owner.lexical_publisher.changed(key, resident) })
            .await;

        assert_eq!(link.publications(), publications);
        assert_eq!(
            format!("{:?}", lexical.owner.registry_sample()),
            before,
            "a recovery with nothing pending changed the registry sample"
        );
        lexical.stop().await;
    });
}

/// The caller every claim, edit and graph write below runs as, for the write
/// committed at `lsn`: each write has an operation key of its own.
fn writer_caller(fixture: &Fixture, lsn: u64) -> RequestCaller {
    fixture
        .caller(fixture.first, Some(SubjectId::from_bytes([9; 16])))
        .with_operation_key(u128::from(lsn).to_be_bytes())
}

fn inline(memories: &[MemoryId]) -> brain_protocol::EvidenceRefWire {
    brain_protocol::EvidenceRefWire::Inline(
        memories.iter().map(|memory| memory.to_be_bytes()).collect(),
    )
}

fn assertion(
    subject: [u8; 16],
    object: &str,
    evidence: &[MemoryId],
) -> brain_protocol::StatementCreateRequest {
    use brain_protocol::{StatementKindWire, StatementObjectWire, StatementValueWire};
    brain_protocol::StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: format!("{NAMESPACE}:affect"),
        object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
        confidence: 0.9,
        evidence: inline(evidence),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    }
}

impl LexicalOwner {
    /// Run `write`, committing the record it appends at `lsn`.
    async fn written<T: 'static>(
        &self,
        lsn: u64,
        write: impl std::future::Future<Output = Result<T, OpError>> + 'static,
    ) -> T {
        let task = glommio::spawn_local(write.in_current_span());
        deliver(
            self.drain.recv_async().await.unwrap(),
            &self.owner,
            Lsn(lsn),
        );
        task.await.unwrap()
    }

    /// Create the entity `name` of the type whose name ends in `kind`.
    async fn entity(&self, fixture: &Fixture, kind: &str, name: &str, lsn: u64) -> [u8; 16] {
        let caller = writer_caller(fixture, lsn);
        let read = brain_ops::NativeSpaceRead::prepare(
            &caller,
            RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: None,
            }),
        )
        .unwrap();
        let ResponseBody::EntityTypeList(types) = self
            .owner
            .clone()
            .read_space(caller.clone(), read)
            .await
            .unwrap()
        else {
            panic!("ENTITY_TYPE_LIST answers a type list");
        };
        let entity_type_id = types
            .items
            .iter()
            .find(|item| item.type_qname.ends_with(kind))
            .expect("the schema declares the entity type")
            .entity_type_id;
        let body = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        });
        let ResponseBody::EntityCreate(created) = self
            .written(lsn, self.owner.clone().write_graph(caller, body))
            .await
        else {
            panic!("ENTITY_CREATE answers the entity it created");
        };
        created.entity_id
    }

    /// Assert `subject` affects `object` directly, on `evidence`.
    async fn claim(
        &self,
        fixture: &Fixture,
        subject: [u8; 16],
        object: &str,
        evidence: &[MemoryId],
        lsn: u64,
    ) -> [u8; 16] {
        let body = RequestBody::StatementCreate(assertion(subject, object, evidence));
        self.written(
            lsn,
            self.owner
                .clone()
                .write_claim(writer_caller(fixture, lsn), body),
        )
        .await
        .statement_id
    }

    /// Supersede `old` with `subject` affecting `object`, on `evidence`.
    async fn supersede(
        &self,
        fixture: &Fixture,
        old: [u8; 16],
        subject: [u8; 16],
        object: &str,
        evidence: &[MemoryId],
        lsn: u64,
    ) {
        let body = RequestBody::StatementSupersede(brain_protocol::StatementSupersedeRequest {
            old_statement_id: old,
            new_statement: assertion(subject, object, evidence),
            act_as: None,
        });
        let answer = self
            .written(
                lsn,
                self.owner.clone().edit(writer_caller(fixture, lsn), body),
            )
            .await;
        assert!(
            matches!(answer, ResponseBody::StatementSupersede(_)),
            "{answer:?}"
        );
    }

    /// Relate `from` to `to`, on `evidence`.
    async fn relate(
        &self,
        fixture: &Fixture,
        from: [u8; 16],
        to: [u8; 16],
        evidence: &[MemoryId],
        lsn: u64,
    ) {
        let body = RequestBody::RelationCreate(brain_protocol::RelationCreateRequest {
            relation_type: "brain:related_to".into(),
            definition: None,
            from_entity: from,
            to_entity: to,
            properties_blob: Vec::new(),
            evidence: inline(evidence),
            extractor_id: 0,
            confidence: 0.9,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            session_id: 0,
            act_as: None,
        });
        let answer = self
            .written(
                lsn,
                self.owner
                    .clone()
                    .write_graph(writer_caller(fixture, lsn), body),
            )
            .await;
        assert!(
            matches!(answer, ResponseBody::RelationCreate(_)),
            "{answer:?}"
        );
    }

    /// Statement postings matching `term`.
    fn hits(&self, fixture: &Fixture, term: &str) -> Vec<RankedItemId> {
        TantivyLexicalRetriever::new(Arc::clone(&self.indexes))
            .retrieve(
                fixture.namespace,
                &[fixture.first.space()],
                &LexicalQuery {
                    terms: vec![term.into()],
                    ..Default::default()
                },
                LexicalScope::StatementText,
                &LexicalRetrieverConfig::default(),
            )
            .unwrap()
            .into_iter()
            .map(|hit| hit.id)
            .collect()
    }

    /// Whether any committed statement document of the space lists `memory`
    /// as a fact's or a derived document's source. A space this process has
    /// not opened an index for lists none.
    fn cites(&self, fixture: &Fixture, memory: MemoryId) -> bool {
        use tantivy::collector::Count;
        use tantivy::query::TermQuery;
        use tantivy::schema::IndexRecordOption;
        let Some(lexical) = self
            .indexes
            .get_existing(brain_index::SpaceAddress::new(
                fixture.namespace,
                fixture.first.space(),
            ))
            .unwrap()
        else {
            return false;
        };
        let index = &lexical.statements.index;
        let searcher = index.reader().unwrap().searcher();
        ["fact_source", "derived_source"].into_iter().any(|name| {
            let field = index.schema().get_field(name).unwrap();
            let query = TermQuery::new(
                tantivy::Term::from_field_bytes(field, &memory.to_be_bytes()),
                IndexRecordOption::Basic,
            );
            searcher.search(&query, &Count).unwrap() > 0
        })
    }
}

/// The two entities every written fact and relation below names, created
/// and published by a live owner, with memories 1 and 2 encoded.
async fn named_entities(fixture: &Fixture, policy: CommitPolicy) -> ([u8; 16], [u8; 16]) {
    let live = LexicalOwner::start(fixture, policy);
    encode(fixture, &live.owner, &live.drain, 1, 2).await;
    encode(fixture, &live.owner, &live.drain, 2, 3).await;
    let person = live.entity(fixture, ":Person", "Peter Gibbons", 4).await;
    let company = live
        .entity(fixture, ":Concept", "Globex Industries", 5)
        .await;
    live.stop().await;
    (person, company)
}

/// The terms the claim and the superseding edit below make searchable.
const WRITTEN_TERMS: [&str; 2] = ["Initech", "Hooli"];

/// A fact asserted directly, a superseding edit's new fact and a relation a
/// graph write created, each written in a process that crashed before the
/// statement indexer committed anything of them, are searchable when the
/// space is next opened.
#[test]
fn asserted_superseding_and_graph_written_facts_lost_to_a_crash_are_searchable_when_the_space_reopens(
) {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let (person, company) = named_entities(&fixture, policy).await;
        let memory = [fixture.memory(1)];

        let crashed = LexicalOwner::start_with(&fixture, policy, IndexerLink::severed(), true);
        let claimed = crashed.claim(&fixture, person, "Initech", &memory, 6).await;
        crashed
            .supersede(&fixture, claimed, person, "Hooli", &memory, 7)
            .await;
        crashed
            .relate(&fixture, person, company, &[fixture.memory(2)], 8)
            .await;
        for term in WRITTEN_TERMS {
            assert!(
                crashed.hits(&fixture, term).is_empty(),
                "the crash lost the write that indexes {term}"
            );
        }
        assert!(
            !crashed.cites(&fixture, fixture.memory(2)),
            "the crash lost the relation's document"
        );
        crashed.stop().await;

        let restarted = LexicalOwner::start(&fixture, policy);
        restarted.reopen_space(&fixture).await;
        for term in WRITTEN_TERMS {
            assert!(
                !restarted.hits(&fixture, term).is_empty(),
                "the write that indexes {term} is searchable after the space reopens"
            );
        }
        assert!(
            restarted.cites(&fixture, fixture.memory(2)),
            "the relation's document is searchable after the space reopens"
        );
        restarted.stop().await;
    });
}

/// A fact asserted directly, a superseding edit's new fact and a relation a
/// graph write created while the indexer has the space's writer away are not
/// searchable; once the indexer resumes the space they are, with no further
/// write to the space.
#[test]
fn asserted_superseding_and_graph_written_facts_whose_index_update_failed_are_searchable_when_the_indexer_resumes(
) {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let (person, company) = named_entities(&fixture, policy).await;
        let memory = [fixture.memory(1)];

        let lexical = LexicalOwner::start(&fixture, policy);
        lexical.reopen_space(&fixture).await;
        lexical.quiesce(&fixture).await;
        let mut claimed = [0; 16];
        lexical
            .settled_after(async {
                claimed = lexical.claim(&fixture, person, "Initech", &memory, 6).await;
            })
            .await;
        lexical
            .settled_after(lexical.supersede(&fixture, claimed, person, "Hooli", &memory, 7))
            .await;
        lexical
            .settled_after(lexical.relate(&fixture, person, company, &[fixture.memory(2)], 8))
            .await;
        for term in WRITTEN_TERMS {
            assert!(
                lexical.hits(&fixture, term).is_empty(),
                "the index update for {term} failed while the writer was away"
            );
        }
        assert!(!lexical.cites(&fixture, fixture.memory(2)));

        lexical.resume(&fixture).await;

        for term in WRITTEN_TERMS {
            assert!(
                !lexical.hits(&fixture, term).is_empty(),
                "the write that indexes {term} is searchable once the indexer resumes"
            );
        }
        assert!(
            lexical.cites(&fixture, fixture.memory(2)),
            "the relation's document is searchable once the indexer resumes"
        );
        lexical.stop().await;
    });
}

/// A fact evidenced by two memories loses one of them to a FORGET in a
/// process that crashed before the statement indexer committed anything of
/// it. When the space is next opened, the fact's document lists only the
/// remaining source.
#[test]
fn fact_losing_one_of_two_evidences_to_a_forget_lost_to_a_crash_lists_only_the_remaining_source_when_the_space_reopens(
) {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let (person, _) = named_entities(&fixture, policy).await;
        let (first, second) = (fixture.memory(1), fixture.memory(2));

        let live = LexicalOwner::start(&fixture, policy);
        live.reopen_space(&fixture).await;
        live.settled_after(async {
            live.claim(&fixture, person, "Initech", &[first, second], 6)
                .await;
        })
        .await;
        assert!(live.cites(&fixture, first) && live.cites(&fixture, second));
        live.stop().await;

        let crashed = LexicalOwner::start_with(&fixture, policy, IndexerLink::severed(), true);
        crashed.forget(&fixture, 1, 7).await;
        assert!(
            crashed.cites(&fixture, first),
            "the crash lost the FORGET's change to the fact's sources"
        );
        crashed.stop().await;

        let restarted = LexicalOwner::start(&fixture, policy);
        restarted.reopen_space(&fixture).await;
        assert!(
            !restarted.hits(&fixture, "Initech").is_empty(),
            "the fact keeps its remaining evidence and stays searchable"
        );
        assert!(
            !restarted.cites(&fixture, first),
            "the forgotten memory is no longer a source of the fact"
        );
        assert!(restarted.cites(&fixture, second));
        restarted.stop().await;
    });
}

/// Memories a session holds for the page tests below: more than one page of
/// pending changes reads.
const SESSION_MEMORIES: u64 = super::super::lexical_publisher::PUBLICATION_PAGE as u64 + 76;

fn run_long<F: std::future::Future<Output = ()> + 'static>(
    make: impl FnOnce() -> F + Send + 'static,
) {
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(Duration::from_secs(300), async move {
                make().await;
                Ok(())
            })
            .await
            .expect("lexical page fixture timed out");
        })
        .unwrap()
        .join()
        .unwrap();
}

impl LexicalOwner {
    /// A seeder writing to this owner, committing its next record at `lsn + 1`.
    fn seeder<'f>(&self, fixture: &'f Fixture, lsn: u64) -> Seeder<'f> {
        Seeder {
            fixture,
            owner: Arc::clone(&self.owner),
            drain: self.drain.clone(),
            lsn,
        }
    }

    /// The lexical changes the space's records hold pending.
    async fn pending(&self, fixture: &Fixture) -> usize {
        let published = self
            .owner
            .published(Self::key(fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        self.owner
            .pending_lexical_changes(published, None, Lsn(u64::MAX), usize::MAX)
            .await
            .unwrap()
            .len()
    }

    /// The space's SPACE_STATUS reply.
    async fn status(
        &self,
        fixture: &Fixture,
    ) -> brain_protocol::ops::space_state::SpaceStatusResponse {
        let caller = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::FULL,
        );
        self.owner.clone().space_status(caller).await.unwrap()
    }

    /// Wait until the space holds no pending lexical change.
    async fn published_everything(&self, fixture: &Fixture) {
        let deadline = Instant::now() + Duration::from_secs(120);
        while self.pending(fixture).await != 0 {
            assert!(
                Instant::now() < deadline,
                "pending lexical changes were never published"
            );
            glommio::timer::sleep(Duration::from_millis(5)).await;
        }
    }
}

/// Encode `memories` memories into the deleted session with a live owner,
/// then delete the session in a process that crashed before publishing any
/// of the FORGETs' lexical changes. Answers the last LSN committed.
async fn session_deleted_by_a_crashed_owner(fixture: &Fixture, memories: u64) -> u64 {
    let policy = CommitPolicy::new(256, Duration::from_secs(60));
    let crashed = LexicalOwner::start_with(fixture, policy, IndexerLink::severed(), true);
    let mut seed = crashed.seeder(fixture, 0);
    seed.encode_many(fixture.first, 1..=memories, DELETED).await;
    let (answer, _) = seed.delete(fixture.first, request(DELETED, false)).await;
    assert_eq!(answer.unwrap().memories_forgotten, memories);
    let lsn = seed.lsn;
    assert!(crashed.pending(fixture).await >= memories as usize);
    drop(seed);
    crashed.stop().await;
    lsn
}

/// A session delete of 200 memories leaves 200 pending changes, published
/// as one statement publication. The publication count, the time from the
/// delete's answer until nothing is pending, and the intervals between
/// publications are printed for the measurement record.
#[test]
fn session_delete_of_many_memories_publishes_in_a_bounded_number_of_index_commits() {
    const MEMORIES: u64 = 200;
    let fixture = Fixture::with_assertion_schema();
    run_long(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = Arc::new(IndexerLink::default());
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        let mut seed = lexical.seeder(&fixture, 0);
        seed.encode_many(fixture.first, 1..=MEMORIES, DELETED).await;
        lexical.published_everything(&fixture).await;
        let before = link.publications();

        let (answer, _) = seed.delete(fixture.first, request(DELETED, false)).await;
        let answered = Instant::now();
        assert_eq!(answer.unwrap().memories_forgotten, MEMORIES);
        lexical.published_everything(&fixture).await;
        let total = answered.elapsed();

        let commits = link.publications() - before;
        let arrivals = link.arrivals()[before..].to_vec();
        let mut gaps: Vec<_> = arrivals
            .windows(2)
            .map(|pair| pair[1].duration_since(pair[0]))
            .collect();
        gaps.sort();
        println!(
            "session delete of {MEMORIES} memories: index commits={commits} \
             total_ms={} gap_p50_ms={} gap_max_ms={}",
            total.as_millis(),
            gaps.get(gaps.len() / 2).map_or(0, Duration::as_millis),
            gaps.last().map_or(0, Duration::as_millis),
        );
        assert!(
            commits <= 2,
            "{MEMORIES} forgotten memories took {commits} index commits"
        );
        drop(seed);
        lexical.stop().await;
    });
}

/// While the first page of a session delete's changes is being published,
/// a foreground write queued on the space is served before the next page:
/// the space's lane is released between pages.
#[test]
fn foreground_write_queued_during_a_page_is_served_before_the_next_page() {
    let fixture = Fixture::with_assertion_schema();
    run_long(move || async move {
        let lsn = session_deleted_by_a_crashed_owner(&fixture, SESSION_MEMORIES).await;

        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = Arc::new(IndexerLink::default());
        let release = link.hold_next();
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        let finished = lexical.owner.lexical_publisher.finished();
        lexical
            .owner
            .published(LexicalOwner::key(&fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        while !link.holding() {
            assert!(
                Instant::now() < deadline,
                "the first page was never published"
            );
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }

        let (published_when_served, ()) = futures_lite::future::zip(
            async {
                encode(&fixture, &lexical.owner, &lexical.drain, 5_000, lsn + 1).await;
                link.publications()
            },
            async {
                glommio::timer::sleep(Duration::from_millis(50)).await;
                drop(release);
            },
        )
        .await;
        assert_eq!(
            published_when_served, 1,
            "the foreground write was served after the second page"
        );

        lexical.finished_since(finished).await;
        assert_eq!(link.publications(), 2, "two pages, one publication each");
        assert_eq!(lexical.pending(&fixture).await, 0);
        lexical.stop().await;
    });
}

/// A recovery holds the space's lane only to dispatch a page and to close
/// its changes: a foreground write arriving while the statement indexer has
/// yet to make the page searchable is served without waiting for it.
#[test]
fn foreground_write_is_served_while_the_indexer_commits_a_recovered_page() {
    let fixture = Fixture::with_assertion_schema();
    run_long(move || async move {
        let lsn = session_deleted_by_a_crashed_owner(&fixture, SESSION_MEMORIES).await;

        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let link = Arc::new(IndexerLink::default());
        let release = link.hold_next();
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        let finished = lexical.owner.lexical_publisher.finished();
        lexical
            .owner
            .published(LexicalOwner::key(&fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        while !link.holding() {
            assert!(
                Instant::now() < deadline,
                "the first page was never published"
            );
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }

        encode(&fixture, &lexical.owner, &lexical.drain, 5_000, lsn + 1).await;
        assert!(
            link.holding(),
            "the foreground write was served while the page was still uncommitted"
        );
        assert_eq!(link.publications(), 1);

        drop(release);
        lexical.finished_since(finished).await;
        assert_eq!(lexical.pending(&fixture).await, 0);
        lexical.stop().await;
    });
}

/// An owner that published the first page of a session delete's changes and
/// then lost its indexer leaves the remaining pages pending; when the space
/// is next opened they are published, and only they.
#[test]
fn pages_left_pending_when_publication_stopped_midway_complete_when_the_space_reopens() {
    let fixture = Fixture::with_assertion_schema();
    run_long(move || async move {
        session_deleted_by_a_crashed_owner(&fixture, SESSION_MEMORIES).await;
        let policy = CommitPolicy::new(256, Duration::from_secs(60));

        let stopped = LexicalOwner::start_with(&fixture, policy, IndexerLink::down_after(1), false);
        let all = stopped.pending(&fixture).await;
        stopped.reopen_space(&fixture).await;
        let left = stopped.pending(&fixture).await;
        assert!(
            left > 0 && left < all,
            "the first page was published and the rest left pending: {left} of {all}"
        );
        stopped.stop().await;

        let link = Arc::new(IndexerLink::default());
        let restarted = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        restarted.reopen_space(&fixture).await;
        assert_eq!(restarted.pending(&fixture).await, 0);
        assert_eq!(
            link.publications(),
            1,
            "only the remaining page is published"
        );
        restarted.stop().await;
    });
}

impl LexicalOwner {
    /// Trigger publication for the resident space, as a write that left lexical
    /// changes does, and wait until it ran to its end.
    async fn trigger_publication(&self, fixture: &Fixture) {
        let key = Self::key(fixture);
        let slot = self.owner.registry.slot(key).unwrap();
        let resident = SpaceRegistry::resident_identity(&slot).unwrap();
        self.settled_after(async { self.owner.lexical_publisher.changed(key, resident) })
            .await;
    }
}

/// A fact published by a live owner whose memory is then forgotten in a
/// process that crashed before publishing the FORGET's lexical changes.
/// Answers the fact and the pending changes the crash left.
async fn fact_whose_forget_was_lost_to_a_crash(
    fixture: &Fixture,
    policy: CommitPolicy,
) -> (brain_core::StatementId, usize) {
    let live = LexicalOwner::start(fixture, policy);
    encode(fixture, &live.owner, &live.drain, 1, 2).await;
    let statement = committed_statement(live.commit(fixture, 1, 3).await);
    live.stop().await;
    let crashed = LexicalOwner::start_with(fixture, policy, IndexerLink::severed(), true);
    crashed.forget(fixture, 1, 4).await;
    let pending = crashed.pending(fixture).await;
    assert!(pending > 0, "the crash left the FORGET's changes pending");
    crashed.stop().await;
    (statement, pending)
}

/// While the indexer has the space's writer away, every recovery of the
/// space's pending changes is deferred, however many there are: none
/// consumes an attempt, so none abandons a change. Once the indexer resumes
/// the space, the changes are published.
#[test]
fn publications_deferred_while_the_writer_is_away_consume_no_attempt_and_publish_on_resume() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let (statement, _) = fact_whose_forget_was_lost_to_a_crash(&fixture, policy).await;

        let lexical = LexicalOwner::start(&fixture, policy);
        lexical.quiesce(&fixture).await;
        lexical.reopen_space(&fixture).await;
        for _ in 0..brain_metadata::MAX_LEXICAL_PUBLICATION_ATTEMPTS + 2 {
            lexical.trigger_publication(&fixture).await;
        }
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the FORGET's removal waits for the writer"
        );
        assert!(lexical.pending(&fixture).await > 0);

        lexical.resume(&fixture).await;

        assert!(
            lexical.statement_hits(&fixture).is_empty(),
            "the forgotten memory's fact left statement search once the indexer resumed"
        );
        assert_eq!(lexical.pending(&fixture).await, 0);
        assert_eq!(
            lexical.owner.registry_sample().lexical_changes_abandoned(),
            0
        );
        lexical.stop().await;
    });
}

/// Recoveries of one space triggered while its recovery is publishing are
/// coalesced: one recovery runs, taking one lane job, and the triggers that
/// arrived meanwhile find nothing left to publish.
#[test]
fn triggers_arriving_during_publication_coalesce_into_one_run() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        fact_whose_forget_was_lost_to_a_crash(&fixture, policy).await;

        let link = Arc::new(IndexerLink::default());
        let release = link.hold_next();
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        let finished = lexical.owner.lexical_publisher.finished();
        lexical
            .owner
            .published(LexicalOwner::key(&fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !link.holding() {
            assert!(Instant::now() < deadline, "the recovery never published");
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }
        planning_builds_settled(&lexical.owner, LexicalOwner::key(&fixture)).await;
        lexical.lane_idle(&fixture).await;
        let jobs = lexical.owner.registry_sample().write_jobs();

        let key = LexicalOwner::key(&fixture);
        for _ in 0..4 {
            let slot = lexical.owner.registry.slot(key).unwrap();
            let resident = SpaceRegistry::resident_identity(&slot).unwrap();
            lexical.owner.lexical_publisher.changed(key, resident);
            glommio::timer::sleep(Duration::from_millis(5)).await;
        }
        drop(release);
        lexical.finished_since(finished).await;
        glommio::timer::sleep(Duration::from_millis(50)).await;
        lexical.lane_idle(&fixture).await;

        assert_eq!(
            lexical.owner.lexical_publisher.finished(),
            finished + 1,
            "the triggers ran as one recovery"
        );
        assert_eq!(
            lexical.owner.registry_sample().write_jobs() - jobs,
            1,
            "one lane job published the space's changes"
        );
        assert_eq!(link.publications(), 1);
        assert_eq!(lexical.pending(&fixture).await, 0);
        lexical.stop().await;
    });
}

/// A change the indexer refuses at every attempt is abandoned after its last
/// one: it leaves the pending set, the space's statement index lags its
/// records for it, the abandonment is counted on the scrape, and later
/// publication runs send nothing more.
#[test]
fn change_refused_at_every_attempt_is_abandoned_after_its_last_and_counted() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let (statement, pending) = fact_whose_forget_was_lost_to_a_crash(&fixture, policy).await;

        let link = IndexerLink::refusing();
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.reopen_space(&fixture).await;
        for _ in 1..brain_metadata::MAX_LEXICAL_PUBLICATION_ATTEMPTS {
            assert_eq!(
                lexical.owner.registry_sample().lexical_changes_abandoned(),
                0
            );
            lexical.trigger_publication(&fixture).await;
        }
        let attempts = link.publications();
        assert_eq!(
            attempts,
            brain_metadata::MAX_LEXICAL_PUBLICATION_ATTEMPTS as usize
        );
        assert_eq!(lexical.pending(&fixture).await, 0);
        assert_eq!(
            lexical.owner.registry_sample().lexical_changes_abandoned(),
            pending as u64
        );
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)],
            "the abandoned removal leaves the index lagging its records"
        );

        lexical.trigger_publication(&fixture).await;
        assert_eq!(
            link.publications(),
            attempts,
            "an abandoned change is not retried"
        );
        lexical.stop().await;
    });
}

/// A graceful close publishes the changes a write left pending before the
/// close began, while the space's lane still takes jobs, even when the
/// recovery the write triggered had not started: the forgotten fact leaves
/// statement search, and the next process finds nothing left to publish.
#[test]
fn close_publishes_the_changes_a_write_triggered_before_the_lanes_close() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let (statement, _) = fact_whose_forget_was_lost_to_a_crash(&fixture, policy).await;

        let link = IndexerLink::severed();
        let lexical = LexicalOwner::start_with(&fixture, policy, Arc::clone(&link), false);
        lexical.reopen_space(&fixture).await;
        assert!(
            lexical.pending(&fixture).await > 0,
            "an unreachable indexer left the FORGET's changes pending"
        );
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)]
        );
        link.severed.store(false, Ordering::SeqCst);

        let key = LexicalOwner::key(&fixture);
        let slot = lexical.owner.registry.slot(key).unwrap();
        let resident = SpaceRegistry::resident_identity(&slot).unwrap();
        let publications = link.publications();
        lexical.owner.lexical_publisher.changed(key, resident);
        lexical.owner.clone().close().await;
        assert_eq!(
            link.publications(),
            publications + 1,
            "the close published the triggered recovery"
        );
        assert!(
            lexical.statement_hits(&fixture).is_empty(),
            "the forgotten fact left statement search before the lanes closed"
        );
        let LexicalOwner {
            shutdown, indexer, ..
        } = lexical;
        shutdown.send(()).unwrap();
        indexer.await;

        let restarted = LexicalOwner::start_with(&fixture, policy, IndexerLink::severed(), false);
        assert_eq!(
            restarted.pending(&fixture).await,
            0,
            "a graceful close leaves no change for the next admission"
        );
        restarted.stop().await;
    });
}

/// A space owner whose writes leave their lexical changes pending without
/// triggering the publisher, with `committed` derivations of their own,
/// published only by a retry. Answers the owner, its link and the
/// committed statements.
async fn changes_left_for_a_retry(
    fixture: &Fixture,
    committed: u64,
) -> (LexicalOwner, Arc<IndexerLink>, Vec<RankedItemId>) {
    let policy = CommitPolicy::new(256, Duration::from_secs(60));
    let link = Arc::new(IndexerLink::default());
    let lexical = LexicalOwner::start_with(fixture, policy, Arc::clone(&link), true);
    lexical.reopen_space(fixture).await;
    let mut statements = Vec::new();
    for slot in 1..=committed {
        statements.push(lexical.commit_distinct_statement(fixture, slot).await);
    }
    lexical.lane_idle(fixture).await;
    assert!(lexical.pending(fixture).await > 0);
    assert!(lexical.statement_hits(fixture).is_empty());
    (lexical, link, statements)
}

impl LexicalOwner {
    /// Park the space's publication as its lane refusing a step with
    /// `retry_after` parks it, answering how the refusal is reported.
    fn lane_refused(&self, fixture: &Fixture, retry_after: Duration) -> Option<LaneRefusalReport> {
        self.owner
            .lexical_publisher
            .lane_refused(fixture.first, Self::key(fixture), retry_after)
    }
}

/// Two resident generations of `fixture`'s namespace, with their slot keys.
fn parked_spaces(fixture: &Fixture) -> [(SpaceIdentity, SlotKey); 2] {
    [fixture.first, fixture.sibling].map(|identity| {
        (
            identity,
            SlotKey::new(fixture.namespace, identity.space()).unwrap(),
        )
    })
}

/// Every parked publication is due at its retry time and not before; the
/// earliest one is due first.
#[test]
fn parked_publication_is_due_at_its_retry_time_and_not_before() {
    let fixture = Fixture::new();
    let [(refused, refused_key), (deferred, deferred_key)] = parked_spaces(&fixture);
    let now = Instant::now();
    let mut parked = ParkedPublications::new(2, ServiceDeadline::DEFAULT);
    assert!(parked.park_unless_parked(deferred, deferred_key, now + Duration::from_millis(90)));
    assert!(parked.retry_at(refused, refused_key, now + Duration::from_millis(44)));

    assert_eq!(parked.next_retry(), Some(now + Duration::from_millis(44)));
    assert!(parked
        .take_due(now + Duration::from_millis(43), 16)
        .is_empty());
    let due = parked.take_due(now + Duration::from_millis(44), 16);
    assert_eq!(due.len(), 1);
    assert_eq!(due[0].0, refused);
    assert_eq!(parked.count(), 1, "the later entry stays parked");
    assert_eq!(parked.next_retry(), Some(now + Duration::from_millis(90)));
    assert_eq!(
        parked.take_due(now + Duration::from_millis(90), 16).len(),
        1
    );
    assert_eq!(parked.next_retry(), None);
}

/// One wake of the retry task takes at most its limit of due publications,
/// earliest first; the rest stay due for the next wake.
#[test]
fn due_publications_beyond_one_wakes_limit_stay_due_for_the_next() {
    let fixture = Fixture::new();
    let [(early, early_key), (late, late_key)] = parked_spaces(&fixture);
    let now = Instant::now();
    let mut parked = ParkedPublications::new(2, ServiceDeadline::DEFAULT);
    parked.retry_at(late, late_key, now + Duration::from_millis(20));
    parked.retry_at(early, early_key, now + Duration::from_millis(10));

    let first = parked.take_due(now + Duration::from_millis(30), 1);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].0, early, "the earliest due publication goes first");
    assert_eq!(parked.next_retry(), Some(now + Duration::from_millis(20)));
    let second = parked.take_due(now + Duration::from_millis(30), 1);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].0, late);
    assert_eq!(parked.count(), 0);
}

/// A generation's runs that end unsettled in a row are counted, so each
/// waits a longer retry backoff; a published page or a run that reads
/// nothing pending starts the count again, and so does leaving residency.
#[test]
fn unsettled_runs_in_a_row_grow_the_retry_backoff_until_one_settles() {
    let fixture = Fixture::new();
    let [(space, _), _] = parked_spaces(&fixture);
    let backoff = brain_core::retry_backoff::RetryBackoff::new(
        Duration::from_secs(1),
        Duration::from_secs(8),
    )
    .unwrap();
    let mut parked = ParkedPublications::new(2, ServiceDeadline::DEFAULT);
    let delays: Vec<_> = (0..5)
        .map(|_| backoff.delay_nanos(parked.ended_unsettled(space)) / 1_000_000_000)
        .collect();
    assert_eq!(delays, [1, 2, 4, 8, 8]);

    parked.drained(space);
    assert_eq!(
        parked.ended_unsettled(space),
        1,
        "a drained run starts again"
    );
    parked.ended_unsettled(space);
    parked.published(space, Instant::now());
    assert_eq!(
        parked.ended_unsettled(space),
        1,
        "a published page starts again"
    );
    parked.forget(space);
    assert_eq!(parked.ended_unsettled(space), 1, "residency ends the count");
}

/// A retry refused again parks with its new hint; an earlier retry time
/// replaces a later one and a later one never postpones an earlier one.
#[test]
fn refused_retry_parks_again_with_the_earliest_retry_time() {
    let fixture = Fixture::new();
    let [(space, key), _] = parked_spaces(&fixture);
    let now = Instant::now();
    let mut parked = ParkedPublications::new(2, ServiceDeadline::DEFAULT);
    assert!(parked.retry_at(space, key, now + Duration::from_millis(300)));
    assert!(parked.retry_at(space, key, now + Duration::from_millis(50)));
    assert!(!parked.retry_at(space, key, now + Duration::from_millis(400)));
    assert_eq!(parked.count(), 1, "one entry per generation");
    assert_eq!(parked.next_retry(), Some(now + Duration::from_millis(50)));
    assert_eq!(
        parked.take_due(now + Duration::from_millis(50), 16).len(),
        1
    );

    assert!(parked.retry_at(space, key, now + Duration::from_millis(120)));
    assert_eq!(parked.next_retry(), Some(now + Duration::from_millis(120)));
    assert!(!parked.park_unless_parked(space, key, now + Duration::from_millis(10)));
    assert_eq!(
        parked.next_retry(),
        Some(now + Duration::from_millis(120)),
        "an unsettled run keeps the retry time it was parked on"
    );
}

/// The indexer's announcement takes every parked publication before its
/// retry time.
#[test]
fn announcement_takes_every_parked_publication_before_its_retry_time() {
    let fixture = Fixture::new();
    let [(refused, refused_key), (deferred, deferred_key)] = parked_spaces(&fixture);
    let mut parked = ParkedPublications::new(2, ServiceDeadline::DEFAULT);
    parked.retry_at(
        refused,
        refused_key,
        Instant::now() + Duration::from_secs(60),
    );
    parked.park_unless_parked(
        deferred,
        deferred_key,
        Instant::now() + Duration::from_secs(5),
    );
    let mut taken: Vec<_> = parked
        .take_all()
        .into_iter()
        .map(|(space, _)| space)
        .collect();
    taken.sort_by_key(|space| space.space().0);
    let mut expected = vec![refused, deferred];
    expected.sort_by_key(|space| space.space().0);
    assert_eq!(taken, expected);
    assert_eq!(parked.count(), 0);
    assert_eq!(parked.next_retry(), None);
}

/// A publication its lane refused runs again once the retry hint has passed,
/// with no announcement, admission or write to wake it, and publishes every
/// pending change in one page in commit order.
#[test]
fn publication_refused_by_its_lane_runs_again_after_the_retry_hint_alone() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (lexical, link, statements) = changes_left_for_a_retry(&fixture, 2).await;
        let finished = lexical.owner.lexical_publisher.finished();
        let hint = Duration::from_millis(150);

        let refused = Instant::now();
        assert_eq!(
            lexical.lane_refused(&fixture, hint),
            Some(LaneRefusalReport::Parked),
            "the first refusal warns"
        );
        assert_eq!(lexical.owner.lexical_publisher.stalled(), 1);
        glommio::timer::sleep(hint / 3).await;
        assert_eq!(
            lexical.owner.lexical_publisher.finished(),
            finished,
            "the retry ran before its hint"
        );
        lexical.finished_since(finished).await;
        let waited = refused.elapsed();

        assert!(waited >= hint, "retried after {waited:?}, before {hint:?}");
        assert!(
            waited < hint + Duration::from_secs(5),
            "retried only after {waited:?}"
        );
        assert_eq!(lexical.pending(&fixture).await, 0);
        assert_eq!(link.publications(), 1, "one page carried both changes");
        assert_hits(&lexical, &fixture, &statements);
        assert_eq!(lexical.owner.lexical_publisher.parked(), 0);
        assert_eq!(
            lexical.owner.lexical_publisher.stalled(),
            0,
            "the published page ends the lane-refusal record"
        );
        lexical.stop().await;
    });
}

/// An earlier retry hint wakes a retry task already sleeping toward a later
/// one: the publication runs at the earliest hint it was given.
#[test]
fn earlier_retry_hint_wakes_the_retry_sleeping_toward_a_later_one() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (lexical, _link, statements) = changes_left_for_a_retry(&fixture, 1).await;
        let finished = lexical.owner.lexical_publisher.finished();

        lexical.lane_refused(&fixture, Duration::from_secs(60));
        glommio::timer::sleep(Duration::from_millis(20)).await;
        let refused = Instant::now();
        lexical.lane_refused(&fixture, Duration::from_millis(50));
        lexical.finished_since(finished).await;

        assert!(
            refused.elapsed() < Duration::from_secs(10),
            "the later hint held the retry"
        );
        assert_eq!(lexical.pending(&fixture).await, 0);
        assert_hits(&lexical, &fixture, &statements);
        lexical.stop().await;
    });
}

/// A parked publication waiting out a long retry hint takes no lane job and
/// runs nothing while it waits, and the close ends its retry at once: the
/// owner stops long before the hint and drops later refusals.
#[test]
fn parked_retry_takes_no_lane_job_while_waiting_and_the_close_cancels_it() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (lexical, link, _) = changes_left_for_a_retry(&fixture, 1).await;
        let finished = lexical.owner.lexical_publisher.finished();
        let steps = lexical.owner.lexical_publisher.steps();

        lexical.lane_refused(&fixture, Duration::from_secs(60));
        glommio::timer::sleep(Duration::from_millis(200)).await;
        assert_eq!(lexical.owner.lexical_publisher.finished(), finished);
        assert_eq!(
            lexical.owner.lexical_publisher.steps(),
            steps,
            "the parked publication ran no step on its lane"
        );
        assert_eq!(link.publications(), 0);
        assert_eq!(lexical.owner.lexical_publisher.parked(), 1);

        let stopping = Instant::now();
        let owner = Arc::clone(&lexical.owner);
        lexical.stop().await;
        assert!(
            stopping.elapsed() < Duration::from_secs(10),
            "the close waited on the parked retry"
        );
        assert_eq!(owner.lexical_publisher.parked(), 0);
        assert_eq!(
            owner.lexical_publisher.lane_refused(
                fixture.first,
                LexicalOwner::key(&fixture),
                Duration::from_millis(5),
            ),
            None,
            "a refusal after the close is not reported"
        );
        assert_eq!(
            owner.lexical_publisher.parked(),
            0,
            "a refusal after the close is dropped"
        );
        glommio::timer::sleep(Duration::from_millis(50)).await;
        assert_eq!(link.publications(), 0, "no retry ran after the close");
    });
}

/// The indexer's announcement publishes a parked publication long before the
/// retry hint its lane gave, and consumes the timed entry.
#[test]
fn announcement_publishes_a_lane_refused_publication_before_its_retry_hint() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let policy = CommitPolicy::new(256, Duration::from_secs(60));
        let lexical = LexicalOwner::start(&fixture, policy);
        lexical.reopen_space(&fixture).await;
        encode(&fixture, &lexical.owner, &lexical.drain, 1, 2).await;
        let finished = lexical.owner.lexical_publisher.finished();
        lexical.quiesce(&fixture).await;
        let statement = committed_statement(lexical.commit(&fixture, 1, 3).await);
        lexical.finished_since(finished).await;
        lexical.lane_refused(&fixture, Duration::from_secs(60));

        let announced = Instant::now();
        lexical.resume(&fixture).await;

        assert!(announced.elapsed() < Duration::from_secs(10));
        assert_eq!(
            lexical.statement_hits(&fixture),
            vec![RankedItemId::Statement(statement)]
        );
        assert_eq!(lexical.pending(&fixture).await, 0);
        assert_eq!(lexical.owner.lexical_publisher.parked(), 0);
        lexical.stop().await;
    });
}

/// A generation's first lane refusal warns, repeat refusals within the stall
/// bound are debug, each further stall bound crossed warns once, and the
/// page that publishes reports how long it was parked and how often refused.
#[test]
fn lane_refusals_warn_on_parking_and_per_stall_bound_and_publication_reports_the_stall() {
    let fixture = Fixture::new();
    let [(space, _), _] = parked_spaces(&fixture);
    let bound = Duration::from_millis(100);
    let mut parked = ParkedPublications::new(2, ServiceDeadline::new(bound).unwrap());
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);

    let first = parked.refused(space, at(0));
    assert_eq!(first, LaneRefusalReport::Parked);
    assert_eq!(first.level(), tracing::Level::WARN);
    let repeat = parked.refused(space, at(40));
    assert_eq!(
        repeat,
        LaneRefusalReport::Refused {
            parked: Duration::from_millis(40),
            refusals: 2
        }
    );
    assert_eq!(repeat.level(), tracing::Level::DEBUG);
    let crossed = parked.refused(space, at(130));
    assert_eq!(
        crossed,
        LaneRefusalReport::PastBound {
            parked: Duration::from_millis(130),
            refusals: 3
        }
    );
    assert_eq!(crossed.level(), tracing::Level::WARN);
    assert_eq!(
        parked.refused(space, at(190)).level(),
        tracing::Level::DEBUG,
        "one warning per bound crossed, not per retry"
    );
    assert_eq!(
        parked.refused(space, at(450)),
        LaneRefusalReport::PastBound {
            parked: Duration::from_millis(450),
            refusals: 5
        },
        "skipped bounds warn once"
    );
    assert_eq!(
        parked.refused(space, at(480)).level(),
        tracing::Level::DEBUG
    );

    let resumed = parked.published(space, at(500)).expect("it had parked");
    assert_eq!(resumed.parked(), Duration::from_millis(500));
    assert_eq!(resumed.refusals(), 6);
    assert_eq!(parked.stalled(), 0);
    assert_eq!(
        parked.published(space, at(510)),
        None,
        "a page with no refusal before it reports nothing"
    );
    assert_eq!(
        parked.refused(space, at(520)),
        LaneRefusalReport::Parked,
        "a refusal after publishing parks afresh"
    );
}

/// A new trigger unparks a lane-refused publication but keeps its refusal
/// record, so its next refusal is a repeat; leaving residency ends the
/// record, and so does the close.
#[test]
fn lane_refusal_record_outlives_a_trigger_and_ends_with_residency() {
    let fixture = Fixture::new();
    let [(space, key), (sibling, sibling_key)] = parked_spaces(&fixture);
    let mut parked = ParkedPublications::new(2, ServiceDeadline::DEFAULT);
    let now = Instant::now();
    assert_eq!(parked.refused(space, now), LaneRefusalReport::Parked);
    parked.retry_at(space, key, now + Duration::from_millis(10));
    parked.remove(space);
    assert_eq!(parked.count(), 0);
    assert_eq!(parked.stalled(), 1, "a trigger keeps the refusal record");
    assert_eq!(
        parked
            .refused(space, now + Duration::from_millis(5))
            .level(),
        tracing::Level::DEBUG
    );

    parked.forget(space);
    assert_eq!(parked.stalled(), 0);
    assert_eq!(parked.refused(space, now), LaneRefusalReport::Parked);
    assert_eq!(parked.refused(sibling, now), LaneRefusalReport::Parked);
    parked.retry_at(sibling, sibling_key, now);
    parked.clear();
    assert_eq!(parked.stalled(), 0);
    assert_eq!(parked.count(), 0);
}
