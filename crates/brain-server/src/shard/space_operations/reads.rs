//! Reads served from the caller's exact generation: MEMORY_INSPECT, the
//! native space reads, the schema namespaces GET_CAPABILITIES reports,
//! QUERY_EXPLAIN and RECALL. Each read takes the space's
//! published read, admits one reader, and runs on the blocking pool on its
//! own snapshot of the generation, with the generation's read keys.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, SubjectId};
use brain_crypto::SealedSecret;
use brain_metadata::{GenerationPayloadKey, MentionKeyError, RowAad, SubjectDataKeys};
use brain_ops::handlers::capabilities::space_schema_namespaces;
use brain_ops::metrics::{RecallStage, RecallStageMetrics};
use brain_ops::{OpError, OpsContext, RequestCaller};
use brain_protocol::ops::memory::{RecallRequest, RecallResponseFrame};
use brain_protocol::{
    MemoryInspectRequest, MemoryInspectResponse, QueryExplainRequest, QueryExplainResponse,
};
use zeroize::Zeroizing;

use super::errors::unavailable;
use super::{require_scope, SpaceOperations};

/// Records lookup and reader admission as one sample, including on refusal.
/// The clock is paused between those steps while the blocking job is queued.
struct RecallOwnerWait {
    metrics: Arc<RecallStageMetrics>,
    started_at: Option<Instant>,
    elapsed: Duration,
}

impl RecallOwnerWait {
    fn start(metrics: &Option<Arc<RecallStageMetrics>>) -> Option<Self> {
        if !brain_telemetry::at_least(brain_telemetry::Level::Timers) {
            return None;
        }
        metrics.as_ref().map(|metrics| Self {
            metrics: Arc::clone(metrics),
            started_at: Some(Instant::now()),
            elapsed: Duration::ZERO,
        })
    }

    fn pause(&mut self) {
        if let Some(started_at) = self.started_at.take() {
            self.elapsed += started_at.elapsed();
        }
    }

    fn resume(&mut self) {
        self.started_at = Some(Instant::now());
    }
}

impl Drop for RecallOwnerWait {
    fn drop(&mut self) {
        self.pause();
        self.metrics.record(RecallStage::OwnerWait, self.elapsed);
    }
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

impl SpaceOperations {
    pub async fn inspect(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemoryInspectRequest,
    ) -> Result<MemoryInspectResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_INSPECT")?;
        let key = self.slot_key(&caller).await?;
        let published = self.published(key, None).await?;
        glommio::executor()
            .spawn_blocking(move || {
                let read = published.read()?;
                brain_ops::handlers::memory_inspect::inspect_resident(
                    MemoryId::from_raw(request.memory_id),
                    read.records(),
                    |subject| read.keys().payload_key(subject).map(ReadPayloadKey),
                )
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
        let published = self.published(key, None).await?;
        glommio::executor()
            .spawn_blocking(move || {
                let read = published.read()?;
                read.records()
                    .with_scoped_snapshot(unavailable, |txn, scope| {
                        brain_metadata::space_schema::read_space_schema(txn, scope)
                            .map(|schema| space_schema_namespaces(schema.as_ref()))
                            .map_err(unavailable)
                    })
            })
            .await
    }

    /// Serve a memory, claim or graph read from the caller's exact generation,
    /// in that generation's own namespace and space.
    pub async fn read_space(
        self: Arc<Self>,
        caller: RequestCaller,
        request: brain_ops::NativeSpaceRead,
    ) -> Result<brain_protocol::envelope::response::ResponseBody, OpError> {
        let key = self.slot_key(&caller).await?;
        let published = self.published(key, None).await?;
        glommio::executor()
            .spawn_blocking(move || {
                let read = published.read()?;
                read.records()
                    .with_scoped_snapshot(unavailable, |txn, scope| {
                        request.read(txn, scope, read.keys())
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
        let published = self.published(key, Some(deadline_at)).await?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    deadline.check().map_err(OpError::RecallInterrupted)?;
                    let read = published.read()?;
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
    pub async fn recall(
        self: Arc<Self>,
        caller: RequestCaller,
        request: RecallRequest,
        ctx: &OpsContext,
        deadline_at: std::time::Instant,
    ) -> Result<RecallResponseFrame, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "RECALL")?;
        require_scope(&caller)?;
        let cancellation = RecallCancellation::new();
        let deadline =
            brain_planner::executor::QueryDeadline::new(deadline_at, cancellation.token());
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
        })??;
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let mut owner_wait = RecallOwnerWait::start(&self.recall_stages);
        let key = self.slot_key(&caller).await?;
        let published = self.published(key, Some(deadline_at)).await?;
        if let Some(wait) = &mut owner_wait {
            wait.pause();
        }
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    deadline.check().map_err(OpError::RecallInterrupted)?;
                    let reader = match pinned_reader {
                        Some(pinned) if pinned.identity() == published.identity() => pinned,
                        Some(_) => return Err(OpError::TxnNotFound),
                        None => {
                            if let Some(wait) = &mut owner_wait {
                                wait.resume();
                            }
                            let read = published.read();
                            if let Some(wait) = &mut owner_wait {
                                wait.pause();
                            }
                            read?.records().clone()
                        }
                    };
                    drop(owner_wait);
                    let keys = published.keys();
                    let result = query.execute(&reader, deadline, txn_context, |subject| {
                        #[cfg(feature = "wal-crash-test-hooks")]
                        tracing::debug!("recall worker key lookup");
                        keys.payload_key(subject).map(ReadPayloadKey)
                    });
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
                })
            })
            .await
    }
}
