//! Reads served from the caller's exact generation: MEMORY_INSPECT, the
//! native space reads, the schema namespaces GET_CAPABILITIES reports,
//! QUERY_EXPLAIN and RECALL. Each read takes the space's
//! published read, admits one reader, and runs on the blocking pool on its
//! own snapshot of the generation, with the generation's read keys.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{MemoryId, SubjectId};
use brain_crypto::SealedSecret;
use brain_metadata::space_schema::{SchemaRebuildState, SchemaScan};
use brain_metadata::{
    Failure, FailureCause, GenerationPayloadKey, MentionKeyError, MetadataDb, RowAad,
    SpaceRecordsError, Stage, SubjectDataKeys,
};
use brain_ops::dispatch::blocking_storage;
use brain_ops::handlers::capabilities::space_schema_namespaces;
use brain_ops::handlers::cursor::event_cursor;
use brain_ops::handlers::recall::{EventRecall, EventRecallOutcome};
use brain_ops::{OpError, OpsContext, RequestCaller};
use brain_planner::executor::{
    HypeAdmission, QueryDeadline, QueryInterrupted, RecallReadPolicy, StatementVectorAdmission,
};
use brain_protocol::ops::memory::{EventIncompleteReasonWire, RecallRequest, RecallResponseFrame};
use brain_protocol::ops::space_state::{
    SchemaRederivationStatus, SpaceStatusFailure, SpaceStatusResponse,
};
use brain_protocol::shared::enums::{LifecycleFailureCause, LifecycleStage};
use brain_protocol::{
    MemoryInspectRequest, MemoryInspectResponse, QueryExplainRequest, QueryExplainResponse,
    ServerRequestId,
};
use redb::ReadableTable;
use zeroize::Zeroizing;

use super::errors::unavailable;
use super::registry::EventCursor;
use super::{now_unix_nanos, require_scope, RecallCredential, SpaceOperations};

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

fn status_failure(failure: Failure) -> SpaceStatusFailure {
    let write = failure.write();
    let stage = match failure.stage() {
        Stage::Extraction => LifecycleStage::Extraction,
        Stage::EntityResolution => LifecycleStage::EntityResolution,
        Stage::StatementIndexing => LifecycleStage::StatementIndexing,
        Stage::LexicalPublication => LifecycleStage::LexicalPublication,
        Stage::StatementVectors => LifecycleStage::StatementVectors,
        Stage::AutoEdges => LifecycleStage::AutoEdges,
        Stage::TemporalEdges => LifecycleStage::TemporalEdges,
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
            request,
            self.memory_inspect_max_rows,
        )?;
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, self.wait_until(None), None)
            .await?;
        let lexical = if page.is_some() {
            self.registry.lexical_reader().cloned()
        } else {
            None
        };
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    brain_ops::handlers::memory_inspect::inspect_resident(
                        memory_id,
                        read.records(),
                        read.keys(),
                        page,
                        lexical.as_deref(),
                        |revision| self.derivation_timing.inspect((key, memory_id, revision)),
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
            .acquire_read(key, self.wait_until(None), None)
            .await?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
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
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, self.wait_until(None), None)
            .await?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    read.records()
                        .with_scoped_snapshot(unavailable, |txn, scope| {
                            brain_metadata::space_stats::read_space_state(txn, scope)
                                .map_err(unavailable)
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
            .acquire_read(key, self.wait_until(None), None)
            .await?;
        blocking_storage(move || {
            read.records()
                .with_scoped_snapshot(unavailable, |txn, scope| {
                    let status = brain_metadata::read_status(txn).map_err(unavailable)?;
                    let vectors = status.counts(Stage::StatementVectors);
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
                        extraction_pending: status.counts(Stage::Extraction).pending(),
                        entity_resolution_pending: status.counts(Stage::EntityResolution).pending(),
                        statement_indexing_pending: status
                            .counts(Stage::StatementIndexing)
                            .pending(),
                        lexical_publication_pending: status
                            .counts(Stage::LexicalPublication)
                            .pending(),
                        statement_vectors_queued: vectors.queued(),
                        statement_vectors_in_flight: vectors.running(),
                        auto_edges_pending: status.counts(Stage::AutoEdges).pending(),
                        temporal_edges_pending: status.counts(Stage::TemporalEdges).pending(),
                        failed_writes: status.failed_writes(),
                        first_failure: status.first_failure().map(status_failure),
                        latest_failure: status.latest_failure().map(status_failure),
                        schema_rederivation,
                    })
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
            .acquire_read(key, self.wait_until(None), None)
            .await?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    read.records()
                        .with_scoped_snapshot(unavailable, |txn, scope| {
                            request.read_with_namespace_schema(
                                txn,
                                scope,
                                read.keys(),
                                |namespace, version| {
                                    let store =
                                        self.stores.get(key.namespace()).map_err(unavailable)?;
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

    pub async fn explain(
        self: Arc<Self>,
        caller: RequestCaller,
        request: QueryExplainRequest,
        deadline_at: std::time::Instant,
    ) -> Result<QueryExplainResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "QUERY_EXPLAIN")?;
        require_scope(&caller)?;
        let cancellation = RecallCancellation::new();
        let deadline =
            brain_planner::executor::QueryDeadline::new(deadline_at, cancellation.token());
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let key = self.slot_key(&caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, self.wait_until(Some(deadline_at)), Some(&deadline))
            .await?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    deadline.check().map_err(OpError::RecallInterrupted)?;
                    let result = brain_ops::handlers::query::handle_query_explain(
                        request,
                        read.records(),
                        deadline_at,
                        |subject| read.keys().payload_key(subject).map(ReadPayloadKey),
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
            let (page, outcome) = glommio::executor()
                .spawn_blocking(move || {
                    span.in_scope(|| {
                        lease.with_view(|view| {
                            let policy = RecallReadPolicy::new(
                                view.keys(),
                                &|_, _| true,
                                &|_| true,
                                &worker_deadline,
                                now_unix_nanos()?,
                            );
                            let pinned = view
                                .records()
                                .recall_read(&view.pinned().phase(), policy)
                                .map_err(OpError::RecallRecords)?;
                            event.execute(&pinned, view.after(), |posting, time_source| {
                                view.posting_visible(posting, time_source)
                            })
                        })
                    })
                })
                .await?;
            clock.mark(brain_protocol::receipt::Stage::Execute);
            let outcome = match deadline.check() {
                Ok(()) => outcome,
                Err(QueryInterrupted::Deadline) => {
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
        let query = glommio::timer::timeout(
            deadline_at.saturating_duration_since(std::time::Instant::now()),
            async {
                Ok::<_, glommio::GlommioError<()>>(
                    brain_ops::handlers::recall::ResidentRecall::prepare(request, &caller, ctx)
                        .await,
                )
            },
        )
        .await
        .map_err(|_| {
            OpError::RecallInterrupted(brain_planner::executor::QueryInterrupted::Deadline)
        })?;
        clock.mark(brain_protocol::receipt::Stage::Embed);
        let query = crate::request_traces::prepare_recall_trace(query?, request_id)
            .with_statement_search(Arc::clone(&ctx.lexical_retriever))
            .with_question_subjects()?;
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let key = self.slot_key(&caller).await?;
        let (published, reader) = if let Some(pinned) = pinned_reader {
            let published = self.published(key, Some(deadline_at)).await?;
            deadline.check().map_err(OpError::RecallInterrupted)?;
            if pinned.identity() != published.identity() {
                return Err(OpError::TxnNotFound);
            }
            (published, pinned)
        } else {
            let (published, read) = self
                .registry
                .acquire_read(key, self.wait_until(Some(deadline_at)), Some(&deadline))
                .await?;
            (published, read.records().clone())
        };
        let identity = published.identity();
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let query = if let Some(settings) = self.statement_vector_settings() {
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
        let span = tracing::Span::current();
        let (result, stages) = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let mut stages = brain_ops::handlers::recall::ResidentRecallStages::default();
                    let keys = published.keys();
                    let result = query
                        .with_occurrence_names(Arc::clone(keys))
                        .execute_recorded(
                            &reader,
                            deadline,
                            txn_context,
                            |subject| {
                                #[cfg(feature = "wal-crash-test-hooks")]
                                tracing::debug!("recall worker key lookup");
                                keys.payload_key(subject).map(ReadPayloadKey)
                            },
                            &mut stages,
                        );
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
                    (result, stages)
                })
            })
            .await;
        for (stage, end) in stages.ends() {
            clock.mark_at(stage, end);
        }
        let response = result?;
        self.recall_accesses
            .record(key, identity, &response.memories);
        Ok(response)
    }
}
