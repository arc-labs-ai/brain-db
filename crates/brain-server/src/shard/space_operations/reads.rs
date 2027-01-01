//! Reads served from the caller's exact generation: MEMORY_INSPECT, the
//! native space reads, the schema namespaces GET_CAPABILITIES reports,
//! QUERY_EXPLAIN and RECALL. Each read takes the space's
//! published read, admits one reader, and runs on the blocking pool on its
//! own snapshot of the generation, with the generation's read keys.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use super::recall_stages::RecallStage;
use brain_core::deadline::DeadlineStage;
use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{MemoryId, SubjectId};
use brain_crypto::SealedSecret;
use brain_metadata::space_schema::{SchemaRebuildState, SchemaScan};
use brain_metadata::{
    FailureCause, GenerationPayloadKey, MentionKeyError, MetadataDb, ReportedStage, RowAad,
    SpaceRecordsError, StatusFailure, SubjectDataKeys,
};
use brain_ops::dispatch::blocking_storage;
use brain_ops::handlers::capabilities::space_schema_namespaces;
use brain_ops::handlers::cursor::event_cursor;
use brain_ops::handlers::recall::{EventRecall, EventRecallOutcome, MemoryVectorAccess};
use brain_ops::{OpError, OpsContext, RequestCaller};
use brain_planner::executor::{
    HypeAdmission, IvfCalibration, IvfOffer, QueryDeadline, QueryInterrupted, RecallSnapshot,
    ResidentSpaceRead, StatementVectorAdmission,
};
use brain_planner::query::IndexRequest;
use brain_protocol::ops::memory::{
    EventIncompleteReasonWire, MemoryGetRequest, RecallRequest, RecallResponseFrame,
};
use brain_protocol::ops::space_state::{
    SchemaRederivationStatus, SpaceStatusFailure, SpaceStatusResponse,
};
use brain_protocol::shared::enums::{LifecycleFailureCause, LifecycleStage};
use brain_protocol::{
    MemoryInspectRequest, MemoryInspectResponse, MemorySimilarItem, MemorySimilarRequest,
    MemorySimilarResponse, QueryExplainRequest, QueryExplainResponse, ServerRequestId,
};
use redb::ReadableTable;
use zeroize::Zeroizing;

use super::errors::unavailable;
use super::registry::{EventCursor, JobClass, PublishedRead};
use super::{require_scope, RecallCredential, SlotRead, SpaceOperations};

/// Execute `planned` on `snapshot`, with the disk probe's `lane` when its plan chose one,
/// and stamp the answer with the snapshot's write watermarks.
pub fn execute_recall_on(
    planned: brain_ops::handlers::recall::PlannedResidentRecall,
    reader: &ResidentSpaceRead,
    snapshot: &RecallSnapshot<brain_metadata::GenerationReadKeys>,
    lane: Option<brain_planner::executor::PreparedVectorLane>,
    deadline: &QueryDeadline,
    stages: &mut brain_ops::handlers::recall::ResidentRecallStages,
) -> Result<RecallResponseFrame, OpError> {
    let result = (|| {
        let status = brain_metadata::read_status(snapshot.records().phase().transaction())
            .map_err(unavailable)?;
        let mut frame = planned.execute_recorded(
            reader,
            snapshot,
            lane,
            deadline.clone(),
            |subject| {
                #[cfg(feature = "wal-crash-test-hooks")]
                tracing::debug!("recall worker key lookup");
                snapshot.keys().payload_key(subject).map(ReadPayloadKey)
            },
            stages,
        )?;
        frame.accepted_write_lsn = status.accepted_write_lsn();
        frame.settled_through_lsn = status.settled_through_lsn();
        Ok::<_, OpError>(frame)
    })();
    #[cfg(feature = "wal-crash-test-hooks")]
    tracing::debug!(
        cancelled = matches!(
            &result,
            Err(OpError::RecallInterrupted(
                brain_planner::executor::QueryInterrupted::Cancelled
            ))
        ),
        "recall worker finished"
    );
    result
}

pub struct RecallCancellation {
    token: Arc<AtomicBool>,
}

impl RecallCancellation {
    pub fn new() -> Self {
        Self {
            token: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.token)
    }
}

impl Drop for RecallCancellation {
    fn drop(&mut self) {
        self.token.store(true, Ordering::Relaxed);
        #[cfg(feature = "wal-crash-test-hooks")]
        tracing::debug!("recall worker cancellation signalled");
    }
}

/// One existing payload key of a generation, shared with its read-key cache.
struct ReadPayloadKey(Arc<GenerationPayloadKey>);

impl SubjectDataKeys for ReadPayloadKey {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.0.holds_subject(subject)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.0.seal_subject_payload(subject, aad, plaintext)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.0.open_subject_payload(subject, aad, sealed)
    }

    fn holds_space_payload_key(&self) -> bool {
        self.0.holds_space_payload_key()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.0.seal_space_payload(aad, plaintext)
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.0.open_space_payload(aad, sealed)
    }
}

fn status_failure(detail: StatusFailure) -> SpaceStatusFailure {
    let failure = detail.failure();
    let write = failure.write();
    let stage = match failure.stage() {
        ReportedStage::Embedding => LifecycleStage::Embedding,
        ReportedStage::Extraction => LifecycleStage::Extraction,
        ReportedStage::EntityResolution => LifecycleStage::EntityResolution,
        ReportedStage::StatementIndexing => LifecycleStage::StatementIndexing,
        ReportedStage::LexicalPublication => LifecycleStage::LexicalPublication,
        ReportedStage::StatementVectors => LifecycleStage::StatementVectors,
        ReportedStage::AutoEdges => LifecycleStage::AutoEdges,
        ReportedStage::TemporalEdges => LifecycleStage::TemporalEdges,
    };
    let cause = match failure.cause() {
        FailureCause::PermanentProviderFailure => LifecycleFailureCause::PermanentProviderFailure,
        FailureCause::RetryExhausted => LifecycleFailureCause::RetryExhausted,
        FailureCause::PublicationFailed => LifecycleFailureCause::PublicationFailed,
        FailureCause::InvalidData => LifecycleFailureCause::InvalidData,
    };
    SpaceStatusFailure {
        write_lsn: write.lsn(),
        member: write.member(),
        stage,
        cause,
        at_unix_nanos: detail.at_unix_nanos(),
        memory_id: detail.memory_id().map(u128::from),
    }
}

impl SpaceOperations {
    pub async fn inspect(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemoryInspectRequest,
    ) -> Result<MemoryInspectResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_INSPECT")?;
        let memory_id = MemoryId::from_raw(request.memory_id);
        let page = brain_ops::memory_artifact::InspectPageRequest::resolve(
            request.clone(),
            self.memory_inspect_max_rows,
        )?;
        let now = super::now_unix_nanos()?;
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        let lexical = if page.is_some() {
            self.registry.lexical_reader().cloned()
        } else {
            None
        };
        let grace = self.forget_grace;
        let retention = self.registry.history_retention();
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                brain_ops::handlers::memory_inspect::inspect_resident(
                    request,
                    read.records(),
                    read.keys(),
                    brain_ops::handlers::memory_inspect::InspectContext {
                        now,
                        grace,
                        retention,
                        page,
                        lexical: lexical.as_deref(),
                    },
                    |revision| self.derivation_timing.inspect((key, memory_id, revision)),
                )
            })
        })
        .await
    }

    pub async fn memory_history(
        self: Arc<Self>,
        caller: RequestCaller,
        request: brain_protocol::ops::memory::MemoryHistoryRequest,
    ) -> Result<brain_protocol::ops::memory::MemoryHistoryResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_HISTORY")?;
        let retention = self.registry.history_retention();
        self.read_memory_lifecycle(caller, move |snapshot| snapshot.history(request, retention))
            .await
    }

    pub async fn memory_related(
        self: Arc<Self>,
        caller: RequestCaller,
        request: brain_protocol::ops::memory::MemoryRelatedRequest,
    ) -> Result<brain_protocol::ops::memory::MemoryRelatedResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_RELATED")?;
        self.read_memory_lifecycle(caller, move |snapshot| snapshot.related(request))
            .await
    }

    async fn read_memory_lifecycle<T: Send + 'static>(
        self: Arc<Self>,
        caller: RequestCaller,
        read_snapshot: impl FnOnce(
                brain_ops::handlers::memory_inspect::MemoryLifecycleRead<'_>,
            ) -> Result<T, OpError>
            + Send
            + 'static,
    ) -> Result<T, OpError> {
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        blocking_storage(move || {
            let now = super::now_unix_nanos()?;
            let records = read.records();
            records.with_scoped_snapshot(unavailable, |txn, scope| {
                read_snapshot(
                    brain_ops::handlers::memory_inspect::MemoryLifecycleRead::new(
                        txn,
                        scope,
                        records.identity(),
                        read.keys(),
                        now,
                        self.forget_grace,
                    ),
                )
            })
        })
        .await
    }

    /// The namespaces the caller's space schema declares names under: none
    /// for a space without a schema or one that was never created. Any other
    /// failure is logged and also answers none, so capability discovery never
    /// fails a session.
    pub async fn schema_namespaces(self: Arc<Self>, caller: RequestCaller) -> Vec<String> {
        match self.read_schema_namespaces(caller).await {
            Ok(namespaces) => namespaces,
            Err(OpError::NotFound { what: "space", .. }) => Vec::new(),
            Err(error) => {
                tracing::warn!(
                    target: "brain_server::space_operations",
                    error = %error,
                    "space schema read failed; reporting no schema namespaces",
                );
                Vec::new()
            }
        }
    }

    async fn read_schema_namespaces(
        self: Arc<Self>,
        caller: RequestCaller,
    ) -> Result<Vec<String>, OpError> {
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                read.records()
                    .with_scoped_snapshot(unavailable, |txn, scope| {
                        brain_metadata::space_schema::read_space_schema(txn, scope)
                            .map(|schema| space_schema_namespaces(schema.as_ref()))
                            .map_err(unavailable)
                    })
            })
        })
        .await
    }

    pub async fn space_state(
        self: Arc<Self>,
        caller: RequestCaller,
    ) -> Result<brain_protocol::ops::space_state::SpaceStateResponse, OpError> {
        let now = super::now_unix_nanos()?;
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        let grace = self.forget_grace;
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                read.records()
                    .with_scoped_snapshot(unavailable, |txn, scope| {
                        brain_metadata::space_stats::read_space_state(txn, scope, now, grace)
                            .map_err(|error| {
                                unavailable(format_args!("space {}: {error}", scope.space().0))
                            })
                    })
            })
        })
        .await
    }

    pub async fn space_status(
        self: Arc<Self>,
        caller: RequestCaller,
    ) -> Result<SpaceStatusResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "SPACE_STATUS")?;
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        let budget = self.processing_flow().budget_for(key);
        blocking_storage(move || {
            read.records()
                .with_scoped_snapshot(unavailable, |txn, scope| {
                    let status = brain_metadata::read_status(txn).map_err(unavailable)?;
                    let lexical_publication_pending =
                        brain_metadata::lexical_publication_pending(txn, &status)
                            .map_err(unavailable)?;
                    let extraction_queued = match brain_metadata::extraction_queue_len(txn) {
                        Ok(queued) => queued,
                        Err(brain_metadata::ExtractionQueueError::Table(
                            redb::TableError::TableDoesNotExist(_),
                        )) => 0,
                        Err(error) => return Err(unavailable(error)),
                    };
                    let links_pending = brain_metadata::link_queue_len(txn).map_err(unavailable)?;
                    let consolidation_pending =
                        brain_metadata::consolidation_queue_len(txn).map_err(unavailable)?;
                    let lag = extraction_queued.saturating_add(
                        brain_metadata::memory_embed_queue_len(txn).map_err(unavailable)?,
                    );
                    let (first_failure, latest_failure) =
                        status.failure_details(txn).map_err(unavailable)?;
                    let vectors = status.counts(ReportedStage::StatementVectors);
                    let resolution = status.resolution();
                    let generations = txn
                        .open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
                        .map_err(unavailable)?;
                    let (epoch, id) = generations
                        .get(())
                        .map_err(unavailable)?
                        .ok_or_else(|| unavailable(SpaceRecordsError::SchemaGenerationMismatch))?
                        .value();
                    let generation = SchemaGenerationId::from_bytes(id);
                    let rebuild =
                        SchemaRebuildState::load_for_owner(txn, read.records().identity(), scope)
                            .map_err(unavailable)?;
                    let schema_rederivation = match rebuild {
                        None if epoch == 0 => SchemaRederivationStatus::idle(generation),
                        Some(state) if epoch != 0 => SchemaRederivationStatus::new(
                            generation,
                            state.scan() == SchemaScan::Exhausted,
                            state.examined(),
                            state.replaced(),
                            state.skipped(),
                            state.pending(),
                            state.failed(),
                        )
                        .map_err(unavailable)?,
                        _ => return Err(unavailable(SpaceRecordsError::SchemaGenerationMismatch)),
                    };
                    Ok(SpaceStatusResponse {
                        accepted_write_lsn: status.accepted_write_lsn(),
                        settled_through_lsn: status.settled_through_lsn(),
                        settled: status.settled(),
                        quiescent: false,
                        embedding_pending: status.counts(ReportedStage::Embedding).pending(),
                        extraction_pending: status.counts(ReportedStage::Extraction).pending(),
                        entity_resolution_pending: status
                            .counts(ReportedStage::EntityResolution)
                            .pending(),
                        statement_indexing_pending: status
                            .counts(ReportedStage::StatementIndexing)
                            .pending(),
                        lexical_publication_pending,
                        statement_vectors_queued: vectors.queued(),
                        statement_vectors_in_flight: vectors.running(),
                        links_pending,
                        auto_edges_pending: status.counts(ReportedStage::AutoEdges).pending(),
                        temporal_edges_pending: status
                            .counts(ReportedStage::TemporalEdges)
                            .pending(),
                        consolidation_pending,
                        failed_writes: status.failed_writes(),
                        open_references: resolution.open_references(),
                        ambiguous_references: resolution.ambiguous_references(),
                        unkeyed_references: resolution.unkeyed_references(),
                        refused_facts: resolution.refused_facts(),
                        first_failure: first_failure.map(status_failure),
                        latest_failure: latest_failure.map(status_failure),
                        schema_rederivation,
                        processing_lag: lag,
                        processing_lag_budget: budget,
                    }
                    .with_quiescent_verdict())
                })
        })
        .await
    }

    /// Serve a memory, claim, graph, session or schema read from the caller's
    /// exact generation, in that generation's own namespace and space.
    pub async fn read_space(
        self: Arc<Self>,
        caller: RequestCaller,
        request: brain_ops::NativeSpaceRead,
    ) -> Result<brain_protocol::envelope::response::ResponseBody, OpError> {
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        let request = request.with_memory_list_settings(
            brain_ops::handlers::memory_list::MemoryListSettings::new(
                self.list_visit_budget.0,
                self.forget_grace,
            ),
        );
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                let records = read.records();
                records.with_scoped_snapshot(unavailable, |txn, scope| {
                    request.read_with_namespace_schema(
                        txn,
                        scope,
                        records.identity(),
                        read.keys(),
                        |namespace, version| {
                            let store = self.stores.get(key.namespace()).map_err(unavailable)?;
                            let namespace_txn = store.read_txn().map_err(unavailable)?;
                            brain_ops::handlers::schema::namespace_schema_get(
                                &namespace_txn,
                                namespace,
                                version,
                            )
                        },
                    )
                })
            })
        })
        .await
    }

    /// Serve MEMORY_GET at the clock of the caller's scoped snapshot.
    pub async fn memory_get(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemoryGetRequest,
    ) -> Result<brain_protocol::envelope::response::ResponseBody, OpError> {
        let request = brain_ops::NativeSpaceRead::memory_get(&caller, request)?;
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        let grace = self.forget_grace;
        blocking_storage(move || {
            let records = read.records();
            records.with_scoped_snapshot(unavailable, |txn, scope| {
                request.read(
                    txn,
                    scope,
                    records.identity(),
                    read.keys(),
                    (super::now_unix_nanos()?, grace).into(),
                )
            })
        })
        .await
    }

    async fn admit_query_read(
        self: &Arc<Self>,
        caller: &RequestCaller,
        deadline: &QueryDeadline,
    ) -> Result<(Arc<PublishedRead>, SlotRead), OpError> {
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let deadline_at = deadline.expires_at();
        let result = futures_lite::future::or(
            async {
                let key = self.slot_key(caller).await?;
                self.registry
                    .acquire_read(
                        key,
                        JobClass::Foreground,
                        self.wait_until(Some(deadline_at)),
                        Some(deadline),
                    )
                    .await
            },
            async {
                glommio::timer::sleep(deadline_at.saturating_duration_since(Instant::now())).await;
                Err(OpError::RecallInterrupted(QueryInterrupted::Deadline(
                    DeadlineStage::Residency,
                )))
            },
        )
        .await;
        deadline
            .check_during(DeadlineStage::Residency)
            .map_err(OpError::RecallInterrupted)?;
        result
    }

    pub async fn memory_similar(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemorySimilarRequest,
        deadline_at: Instant,
    ) -> Result<MemorySimilarResponse, OpError> {
        let query = brain_ops::handlers::MemorySimilar::new(
            request.memory_id.into(),
            request.limit,
            request.min_score,
            request.same_speaker,
        )?;
        let query = brain_ops::NativeSpaceRead::memory_similar(&caller, query)?;
        let cancellation = RecallCancellation::new();
        let deadline = QueryDeadline::new(deadline_at, cancellation.token());
        let (_, read) = self.admit_query_read(&caller, &deadline).await?;
        let grace = self.forget_grace;
        let scan_rows = self.list_visit_budget.0.get() as u64;
        blocking_storage(move || {
            deadline.check().map_err(OpError::RecallInterrupted)?;
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|error| OpError::Internal(format!("memory similarity clock: {error}")))?;
            let now = u64::try_from(now.as_nanos())
                .map_err(|error| OpError::Internal(format!("memory similarity clock: {error}")))?;
            let result = query.into_query().read(
                read.records(),
                read.keys(),
                now,
                grace,
                &deadline,
                scan_rows,
            );
            deadline.check().map_err(OpError::RecallInterrupted)?;
            let result = result?;
            Ok(MemorySimilarResponse {
                items: result
                    .items
                    .into_iter()
                    .map(|item| MemorySimilarItem {
                        memory: item.memory,
                        score: item.score,
                    })
                    .collect(),
                incomplete: result.incomplete,
            })
        })
        .await
    }

    pub async fn explain(
        self: Arc<Self>,
        caller: RequestCaller,
        request: QueryExplainRequest,
        config: brain_planner::PlannerConfig,
        deadline_at: std::time::Instant,
    ) -> Result<QueryExplainResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "QUERY_EXPLAIN")?;
        require_scope(&caller)?;
        let cancellation = RecallCancellation::new();
        let deadline = QueryDeadline::new(deadline_at, cancellation.token());
        let (published, read) = self.admit_query_read(&caller, &deadline).await?;
        let vectors = Arc::clone(published.vectors());
        drop(published);
        let costs = Arc::clone(&self.vector_costs);
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                deadline.check().map_err(OpError::RecallInterrupted)?;
                // EXPLAIN plans with the disk view a recall would probe now.
                let offer = match vectors.disk_ivf().pin() {
                    Some(pin) => {
                        let backlog =
                            read.records().with_scoped_snapshot(unavailable, |txn, _| {
                                pin.backlog_rows(txn).map_err(unavailable)
                            })?;
                        Some(IvfOffer::new(pin, backlog))
                    }
                    None => None,
                };
                let access = MemoryVectorAccess::new(&vectors, &costs);
                let access = match &offer {
                    Some(offer) => access.with_ivf_offer(offer),
                    None => access,
                };
                let result = brain_ops::handlers::query::handle_query_explain(
                    request,
                    read.records(),
                    Some(access),
                    &deadline,
                    &config,
                );
                deadline.check().map_err(OpError::RecallInterrupted)?;
                result
            })
        })
        .await
    }

    /// RECALL in the caller's exact generation. Inside a transaction it reads
    /// through the transaction's own reader, which must still be the space's
    /// published generation.
    #[expect(clippy::too_many_arguments)]
    pub async fn recall(
        self: Arc<Self>,
        caller: RequestCaller,
        request: RecallRequest,
        request_id: ServerRequestId,
        ctx: &OpsContext,
        deadline_at: std::time::Instant,
        clock: &brain_telemetry::StageClock,
        credential: Option<RecallCredential>,
    ) -> Result<RecallResponseFrame, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "RECALL")?;
        require_scope(&caller)?;
        let cancellation = RecallCancellation::new();
        let deadline = QueryDeadline::new(deadline_at, cancellation.token());
        if let Some((event, cursor)) = EventRecall::prepare(&request)? {
            let cursor = event_cursor::<{ EventCursor::ENCODED_LEN }>(cursor)?;
            let credential = credential.ok_or_else(|| {
                OpError::Unauthorized("event recall requires a live credential".into())
            })?;
            deadline.check().map_err(OpError::RecallInterrupted)?;
            let binding = self
                .event_cursor_binding(
                    caller,
                    credential,
                    event.digest(),
                    request.txn_id,
                    &ctx.txn_store,
                )
                .await?;
            let lease = match cursor {
                Some(cursor) => {
                    self.registry
                        .resume_event_page(cursor, binding, &deadline)
                        .await?
                }
                None => {
                    self.registry
                        .begin_event_page(binding, self.wait_until(Some(deadline_at)), &deadline)
                        .await?
                }
            };
            let span = tracing::Span::current();
            let worker_deadline = deadline.clone();
            let (page, outcome) = brain_blocking::spawn(move || {
                span.in_scope(|| {
                    lease.with_view(&worker_deadline, |view| {
                        event.execute(
                            view.pinned(),
                            view.binding().domain().scope(),
                            view.after(),
                            |posting, time_source| view.posting_visible(posting, time_source),
                        )
                    })
                })
            })
            .await?;
            clock.mark(brain_protocol::receipt::Stage::Execute);
            let outcome = match deadline.check() {
                Ok(()) => outcome,
                Err(QueryInterrupted::Deadline(_)) => {
                    EventRecallOutcome::incomplete(EventIncompleteReasonWire::DeadlineExceeded)
                }
                Err(cancelled) => return Err(OpError::RecallInterrupted(cancelled)),
            };
            return outcome.respond(|next| {
                self.registry
                    .release_event_page(page, next)
                    .map(|cursor| cursor.map(|cursor| cursor.into_bytes().to_vec()))
            });
        }
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let (pinned_reader, txn_context) = if let Some(txn_id) = request.txn_id {
            let authority = ctx
                .transaction_authority()
                .cloned()
                .ok_or(OpError::TxnNotFound)?;
            let reader = ctx
                .transaction_space_reader(txn_id)?
                .ok_or(OpError::TxnNotFound)?;
            (
                Some(reader.clone()),
                Some(brain_ops::handlers::recall::RecallTxnContext::new(
                    txn_id,
                    authority,
                    Arc::clone(&ctx.txn_store),
                )),
            )
        } else {
            (None, None)
        };
        let vectors = self.statement_vector_settings().is_some();
        let remaining = |from: RecallStage| -> &'static [RecallStage] {
            let all: &'static [RecallStage] = if vectors {
                &[
                    RecallStage::CueEmbed,
                    RecallStage::Residency,
                    RecallStage::StatementVectors,
                    RecallStage::Execute,
                ]
            } else {
                &[
                    RecallStage::CueEmbed,
                    RecallStage::Residency,
                    RecallStage::Execute,
                ]
            };
            let start = all.iter().position(|stage| *stage == from).unwrap_or(0);
            &all[start..]
        };
        let request_deadline = deadline.request();
        let stage_started = Instant::now();
        let embed_until = self.recall_stages.until(
            &request_deadline,
            stage_started,
            remaining(RecallStage::CueEmbed),
        );
        let query = glommio::timer::timeout(
            embed_until.saturating_duration_since(Instant::now()),
            async {
                Ok::<_, glommio::GlommioError<()>>(
                    brain_ops::handlers::recall::ResidentRecall::prepare(request, &caller, ctx)
                        .await,
                )
            },
        )
        .await;
        // A stage that ran out of its share is recorded too: what it took is
        // a lower bound on what it costs.
        self.recall_stages
            .record(RecallStage::CueEmbed, stage_started.elapsed());
        let query = query.map_err(|_| {
            OpError::RecallInterrupted(QueryInterrupted::Deadline(DeadlineStage::CueEmbed))
        })?;
        clock.mark(brain_protocol::receipt::Stage::Embed);
        let query = crate::request_traces::prepare_recall_trace(query?, request_id)
            .with_statement_search(Arc::clone(&ctx.lexical_retriever))
            .with_question_subjects()?;
        deadline
            .check_during(DeadlineStage::CueEmbed)
            .map_err(OpError::RecallInterrupted)?;
        let key = self.slot_key(&caller).await?;
        let stage_started = Instant::now();
        let residency_until = self.recall_stages.until(
            &request_deadline,
            stage_started,
            remaining(RecallStage::Residency),
        );
        let resident = async {
            if let Some(pinned) = pinned_reader {
                let published = self
                    .published(key, JobClass::Foreground, Some(residency_until))
                    .await?;
                deadline.check().map_err(OpError::RecallInterrupted)?;
                if pinned.identity() != published.identity() {
                    return Err(OpError::TxnNotFound);
                }
                Ok((published, pinned))
            } else {
                let (published, read) = self
                    .registry
                    .acquire_read(
                        key,
                        JobClass::Foreground,
                        self.wait_until(Some(residency_until)),
                        Some(&deadline),
                    )
                    .await?;
                Ok((published, read.records().clone()))
            }
        }
        .await;
        self.recall_stages
            .record(RecallStage::Residency, stage_started.elapsed());
        let (published, reader) = resident?;
        let identity = published.identity();
        deadline
            .check_during(DeadlineStage::Residency)
            .map_err(OpError::RecallInterrupted)?;
        let query = if let Some(settings) = self.statement_vector_settings() {
            let stage_started = Instant::now();
            let vectors_until = self.recall_stages.until(
                &request_deadline,
                stage_started,
                remaining(RecallStage::StatementVectors),
            );
            let ready = self
                .ready_resident_vectors(key, &published, vectors_until)
                .await;
            self.recall_stages
                .record(RecallStage::StatementVectors, stage_started.elapsed());
            ready?;
            deadline
                .check_during(DeadlineStage::StatementVectors)
                .map_err(OpError::RecallInterrupted)?;
            let (query, admission) =
                query.with_statement_vectors(published.vectors(), settings.width())?;
            if matches!(
                admission,
                StatementVectorAdmission::NotWarm { warm_wanted: true }
            ) {
                self.request_statement_warm(key);
            }
            let (query, hype) = query.with_hype_vectors(published.vectors(), settings.width())?;
            if matches!(hype, HypeAdmission::NotWarm { warm_wanted: true }) {
                self.request_statement_warm(key);
            }
            query
        } else {
            query
        };
        let query = query.with_memory_access(published.vectors(), &self.vector_costs);
        let memory_vectors = Arc::clone(published.vectors());
        let page = query.page_limit();
        let execute_started = Instant::now();
        let lane = super::ivf_files::RecallLane {
            reader,
            keys: Arc::clone(published.keys()),
            vectors: Arc::clone(&memory_vectors),
            costs: Arc::clone(&self.vector_costs),
            budget: Arc::clone(&self.vector_budget),
            rerank_batch_bytes: self.registry.bounds().slot_store().page_cache_bytes(),
            deadline,
            #[cfg(test)]
            share_ends_after_lists: self.ends_disk_probe_share_after_lists(),
        };
        let ended = super::ivf_files::run_recall(lane, query, txn_context).await;
        drop(published);
        self.recall_stages
            .record(RecallStage::Execute, execute_started.elapsed());
        for (stage, end) in ended.stages.ends() {
            clock.mark_at(stage, end);
        }
        self.start_memory_ann_build(key, &memory_vectors);
        if let Some(IndexRequest::Disk(_)) = ended.access.map(|access| access.index_request()) {
            self.start_disk_ivf_build(
                key,
                &memory_vectors,
                IvfCalibration::new(self.ivf_recall_target, page),
            );
        }
        self.start_term_summary_build(key);
        drop(memory_vectors);
        let result = ended.result;
        let response = result?;
        self.recall_accesses
            .record(key, identity, &response.memories);
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};

    use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier};
    use brain_metadata::tables::memory::{MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
    use brain_metadata::{
        append_history, set_related_membership, HistoryChange, HistoryEvent, HistoryRetention,
        InMemoryEntityKeys, RelatedAnchor, RowScope,
    };
    use brain_metadata::{RecordStamp, VersionWriter};
    use brain_ops::handlers::memory_inspect::MemoryLifecycleRead;
    use brain_protocol::ops::memory::{
        MemoryHistoryKind, MemoryHistoryRequest, MemoryRelatedGroupKind, MemoryRelatedRequest,
    };
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use redb::{Database, ReadableDatabase};

    use super::*;

    #[test]
    fn memories_history_reads() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(7, [8; 16]);
        let generation = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([2; 16]),
        )
        .unwrap();
        let retention =
            HistoryRetention::new(NonZeroU32::new(3).unwrap(), NonZeroU64::new(100).unwrap());
        let ids = (1..=10).map(|slot| MemoryId::pack(7, slot, 1));
        let owner = MemoryId::pack(7, 1, 1);
        let peer = MemoryId::pack(7, 2, 1);
        let keys = InMemoryEntityKeys::new([8; 32]);
        let txn = db.begin_write().unwrap();
        brain_metadata::tables::materialize_all_tables(&txn).unwrap();
        brain_metadata::initialize_settlement(&txn).unwrap();
        let mut owner_record = [0; 64];
        owner_record[..16].copy_from_slice(generation.namespace().as_bytes());
        owner_record[16..32].copy_from_slice(generation.space().0.as_bytes());
        owner_record[32..48].copy_from_slice(generation.generation().as_bytes());
        txn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner_record.as_slice())
            .unwrap();
        let third = MemoryId::pack(7, 3, 1);
        for (id, strength) in [(owner, 40), (peer, 30), (third, 20)] {
            set_related_membership(&txn, scope, RelatedAnchor::Entity(42), id, Some(strength))
                .unwrap();
        }

        {
            let stamp = RecordStamp::new(10, 1, 0);
            let mut writer = VersionWriter::open(&txn, scope).unwrap();
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for id in ids {
                let row = MemoryMetadata::new_active(
                    id,
                    scope.namespace(),
                    scope.space(),
                    SessionId(1),
                    1,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    10,
                );
                memories.insert(id.to_be_bytes(), &row).unwrap();
                MemoryVersion::publish(&mut writer, stamp, &row).unwrap();
            }
        }
        let append = |txn: &redb::WriteTransaction, at, change| {
            append_history(
                txn,
                owner,
                at,
                at,
                &[HistoryEvent {
                    change,
                    by_memory: None,
                    actor: None,
                }],
                retention,
            )
            .unwrap();
        };
        append(&txn, 10, HistoryChange::Stored);
        append(&txn, 20, HistoryChange::FactAdded([1; 16]));
        append(&txn, 30, HistoryChange::FactSuperseded([1; 16]));
        txn.commit().unwrap();

        let request = |memory: MemoryId, cursor| MemoryHistoryRequest {
            memory_id: memory.raw(),
            limit: 1,
            cursor,
            act_as: None,
        };
        let grace = brain_metadata::cascade::ForgetGrace::DEFAULT;
        let before = db.begin_read().unwrap();
        let view = MemoryLifecycleRead::new(&before, scope, generation, &keys, 30, grace);
        let related_request = |group, cursor| MemoryRelatedRequest {
            memory_id: owner.raw(),
            limit: 1,
            group: Some(group),
            cursor,
            act_as: None,
        };
        let group = MemoryRelatedGroupKind::SharedEntity;
        let related = view.related(related_request(group, Vec::new())).unwrap();
        let first_group = &related.groups[0];
        assert_eq!(first_group.count, 2);
        assert_eq!(first_group.items[0].memory.memory_id, peer.raw());
        assert_eq!(first_group.items[0].via, [42_u128.to_be_bytes()]);
        let next_group = view
            .related(related_request(group, first_group.next_cursor.clone()))
            .unwrap();
        assert_eq!(next_group.groups[0].count, 2);
        assert_eq!(next_group.groups[0].items[0].memory.memory_id, third.raw());
        assert!(next_group.groups[0].next_cursor.is_empty());
        assert!(matches!(
            view.related(related_request(MemoryRelatedGroupKind::SharedRelation, first_group.next_cursor.clone())),
            Err(OpError::InvalidField { ref field, .. }) if field == "cursor"
        ));
        assert!(matches!(
            view.history(request(owner, first_group.next_cursor.clone()), retention),
            Err(OpError::InvalidField { ref field, .. }) if field == "cursor"
        ));

        let first = view.history(request(owner, Vec::new()), retention).unwrap();
        assert_eq!(first.items[0].change, MemoryHistoryKind::Stored);
        assert_eq!(first.truncated_before, None);
        let next = view
            .history(request(owner, first.next_cursor.clone()), retention)
            .unwrap();
        assert_eq!(next.items[0].object_id, Some([1; 16]));
        assert_eq!(next.items[0].at, 20);
        let mut tampered = first.next_cursor.clone();
        tampered[0] ^= 1;
        for bad in [
            request(owner, tampered),
            request(peer, first.next_cursor.clone()),
        ] {
            assert!(matches!(
                view.history(bad, retention), Err(OpError::InvalidField { ref field, .. })
                    if field == "cursor"
            ));
        }
        for missing in [MemoryId::pack(7, 11, 1), MemoryId::pack(8, 1, 1)] {
            assert!(matches!(
                view.history(request(missing, Vec::new()), retention),
                Err(OpError::NotFound { what: "memory", .. })
            ));
        }

        let txn = db.begin_write().unwrap();
        append(
            &txn,
            40,
            HistoryChange::Forgotten(brain_metadata::HistoryForgetMode::Soft),
        );
        append(&txn, 50, HistoryChange::Restored);
        txn.commit().unwrap();
        let after = db.begin_read().unwrap();
        let view = MemoryLifecycleRead::new(&after, scope, generation, &keys, 50, grace);
        let page = view
            .history(request(owner, first.next_cursor), retention)
            .unwrap();
        assert_eq!(page.truncated_before, Some(20));
        assert_eq!(page.items[0].change, MemoryHistoryKind::FactSuperseded);
        assert_eq!(page.items[0].at, 30);
        let history = brain_metadata::HistorySnapshot::open(&after, retention, 50).unwrap();
        assert!(matches!(
            history.section_changes_since(owner, brain_metadata::HistorySection::Relations, 19),
            Err(brain_metadata::HistoryStoreError::Trimmed(_))
        ));
        assert!(history
            .section_changes_since(owner, brain_metadata::HistorySection::Relations, 20,)
            .is_ok());
    }
}
