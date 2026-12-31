//! Statement-vector queue reads, WAL writes and resident warming for an exact space.

use std::cell::Cell;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use brain_core::bounds::STATEMENT_EMBED_TEXT_MAX_BYTES;
use brain_core::{NamespaceId, RequestId, StatementId, VECTOR_DIM};
use brain_metadata::{
    check_space_statement_vectors, class_embed_queue, commit_space_statement_vectors,
    hype_question_count, hype_vector_page, statement_embed_queue, statement_vector_count,
    statement_vector_pointer, statement_vector_revision, statement_vector_rows,
    store_class_vectors, ClassVectorsStored, EmbeddedClassVector, HypeVectorRow, RowScope,
    SealedSpaceStatementVectors, SpaceEntityVectorsCorruption, SpaceEntityVectorsError,
    SpaceEntityVectorsOutcome, SpaceStatementVectors, SpaceStatementVectorsApplied, SpaceWork,
    StatementEmbedCandidate, StatementVectorEntry, StatementVectorSettlement, SubjectDataKeys,
};
use brain_ops::writer::WalSinkError;
use brain_ops::OpError;
use brain_planner::executor::{
    quantize, ready_vector_sets, reduce, HypeRow, QuantizedVector, QueryInterrupted,
    ResidentHypeVectors, ResidentSpaceVectors, ResidentStatementVectors, ResidentVectorSet,
    StatementVectorRow, StatementVectorWidth, StatementVisibility, StatementWarmStep,
    WARM_ROWS_PER_STEP,
};
use brain_storage::layout::SpacePaths;
use brain_storage::wal::payload::SpaceEntityVectorsPayload;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use brain_workers::workers::space_statement_vectors::{
    EmbeddedStatement, StatementEmbedJob, StatementEmbedLoad,
};
use brain_workers::workers::{SpaceDerivationPortError, SpaceDerivationTarget};

use super::derivation::HintClear;
use super::errors::{port_error, port_unavailable, unavailable};
use super::registry::{JobClass, PublishedRead, SlotKey};
use super::statement_vectors::StatementVectorDirectory;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, SlotRead, SpaceOperations};

pub struct StatementVectorsWrite {
    entries: Vec<StatementVectorEntry>,
    width: StatementVectorWidth,
    acknowledges_on_store: bool,
}

pub struct PendingStatementVectors {
    record: SealedSpaceStatementVectors,
    frames: SpacePaths,
    width: StatementVectorWidth,
    acknowledges_on_store: bool,
}

impl StatementVectorsWrite {
    pub fn stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Stage<SpaceStatementVectorsApplied, PendingStatementVectors> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &LaneCtx<'_>,
    ) -> Result<Stage<SpaceStatementVectorsApplied, PendingStatementVectors>, StageError> {
        let identity = ctx.identity();
        let namespace = ctx.namespace();
        let derived_at = now_unix_nanos()?;
        let batch = SealedSpaceStatementVectors::batch_id(identity, derived_at, &self.entries);
        let record =
            SpaceStatementVectors::new(identity, namespace, batch, derived_at, self.entries)
                .map_err(statement_vectors_error)?;
        let keys = ctx.keys();
        let sealed = record.seal(keys).map_err(statement_vectors_error)?;
        let checked = ctx.records().check_usage(unavailable, |txn| {
            check_space_statement_vectors(txn, &sealed, keys).map_err(statement_vectors_error)
        })?;
        if matches!(checked.outcome(), SpaceEntityVectorsOutcome::ExactRepeat(_)) {
            return Ok(Stage::Answer(Ok(checked)));
        }
        let payload = SpaceEntityVectorsPayload::new(
            identity,
            namespace,
            batch,
            derived_at,
            sealed.body().to_vec(),
        )
        .map_err(|error| OpError::InvalidRequest(format!("statement vector record: {error}")))?;
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingStatementVectors {
                record: sealed,
                frames: ctx.frame_paths()?,
                width: self.width,
                acknowledges_on_store: self.acknowledges_on_store,
            },
        })
    }
}

impl PendingStatementVectors {
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SpaceStatementVectorsApplied, OpError>) {
        let request_id = RequestId(uuid::Uuid::from_bytes(self.record.record().batch()));
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space statement vectors", request_id, error),
        };
        let committed = ctx
            .records()
            .commit_usage(ctx.placement(), unavailable, |txn| {
                commit_space_statement_vectors(txn, &self.record, ctx.keys(), &self.frames, lsn)
                    .map_err(statement_vectors_error)
            });
        match committed {
            Ok(applied) => {
                if let Some(revision) = applied.before_revision() {
                    let stored: Vec<_> = self
                        .record
                        .record()
                        .entries()
                        .iter()
                        .zip(applied.settlements())
                        .filter(|(entry, (id, settlement))| {
                            entry.id() == *id && *settlement == StatementVectorSettlement::Stored
                        })
                        .map(|(entry, _)| entry)
                        .collect();
                    let mut rows = Vec::with_capacity(stored.len());
                    let mut rankable = Vec::with_capacity(stored.len());
                    let mut unrankable = Vec::new();
                    for entry in &stored {
                        let resident =
                            entry
                                .model()
                                .zip(entry.vector())
                                .and_then(|(model, vector)| {
                                    Some((
                                        model,
                                        resident_row(entry.id(), model, vector, self.width)?,
                                    ))
                                });
                        match resident {
                            Some((model, row)) => {
                                rows.push(row);
                                rankable.push((entry.id(), entry.token(), model));
                            }
                            None => unrankable.push((entry.id(), entry.token())),
                        }
                    }
                    let statements = ctx.vectors().statements();
                    statements.admit(revision, rows);
                    let visible: Vec<_> = match statements.visibility() {
                        StatementVisibility::Resident { .. } => rankable
                            .into_iter()
                            .filter(|&(id, _, model)| statements.shows(id, model))
                            .map(|(id, token, _)| (id, token))
                            .chain(unrankable)
                            .collect(),
                        StatementVisibility::OnStore => rankable
                            .into_iter()
                            .map(|(id, token, _)| (id, token))
                            .chain(unrankable)
                            .collect(),
                        StatementVisibility::Deferred => unrankable,
                    };
                    if !visible.is_empty() && self.acknowledges_on_store {
                        let published = publish_statement_visibility(ctx, visible);
                        if let Err(error) = published {
                            tracing::error!(wal_lsn = lsn.raw(), error = %error, "statement vector publication acknowledgement failed");
                            return apply_failed(request_id, lsn);
                        }
                    }
                }
                (
                    Effect::Applied {
                        lsn,
                        lexical: Vec::new(),
                    },
                    Ok(applied),
                )
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space statement vectors need replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

impl SpaceOperations {
    pub async fn statement_vector_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        if self.statement_vectors.is_none() {
            return Ok(Vec::new());
        }
        self.hinted_targets(SpaceWork::StatementVectors, limit)
            .await
    }

    pub async fn statement_embed_load(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<StatementEmbedLoad, SpaceDerivationPortError> {
        let Some(settings) = self.statement_vector_settings() else {
            return Ok(StatementEmbedLoad::new(
                Arc::from(""),
                Vec::new(),
                Vec::new(),
            ));
        };
        let limit = limit.min(settings.batch_size()).get();
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let read = match self
            .registry
            .acquire_read(key, JobClass::Background, self.wait_until(None), None)
            .await
        {
            Ok((_, read)) => read,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let operations = Arc::clone(&self);
        let span = tracing::Span::current();
        let (name, queued, classes, pending_visibility) = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let (queued, classes, pending_visibility) =
                    read.records()
                        .with_scoped_snapshot(port_unavailable, |txn, scope| {
                            let queued = statement_embed_queue(txn, read.keys(), scope, limit)
                                .map_err(port_unavailable)?;
                            let classes =
                                class_embed_queue(txn, scope, limit.saturating_sub(queued.len()))
                                    .map_err(port_unavailable)?;
                            let pending = StatementEmbedCandidate::has_pending_visibility(txn)
                                .map_err(port_unavailable)?;
                            Ok((queued, classes, pending))
                        })?;
                let name = operations
                    .namespace_name(target.namespace())
                    .map_err(port_error)?;
                Ok::<_, SpaceDerivationPortError>((name, queued, classes, pending_visibility))
            })
        })
        .await?;
        let claimed = if queued.is_empty() {
            queued
        } else {
            match self
                .submit(
                    key,
                    StatementEmbedClaim { queued },
                    JobClass::Background,
                    None,
                )
                .await
            {
                Ok(claimed) => claimed,
                Err(error) => return Err(self.port_refusal(target, error).await),
            }
        };
        let mut jobs = Vec::with_capacity(claimed.len());
        let mut withdrawn = Vec::new();
        for candidate in claimed {
            match candidate {
                StatementEmbedCandidate::Embed(request) => {
                    let text = request.text();
                    let end = text.floor_char_boundary(STATEMENT_EMBED_TEXT_MAX_BYTES as usize);
                    jobs.push(StatementEmbedJob::new(
                        request.id(),
                        request.token(),
                        text[..end].to_owned(),
                        request.sealed_under(),
                    ));
                }
                StatementEmbedCandidate::Withdrawn { id, token } => withdrawn.push((id, token)),
            }
        }
        let needs_visibility =
            jobs.is_empty() && withdrawn.is_empty() && classes.is_empty() && pending_visibility;
        let load = StatementEmbedLoad::new(Arc::from(name), jobs, withdrawn).with_classes(classes);
        if needs_visibility {
            Arc::clone(&self).warm_statement_vectors(target).await?;
        }
        if load.is_empty() {
            if let Err(error) = self
                .submit(
                    key,
                    HintClear::of(SpaceWork::StatementVectors),
                    JobClass::Background,
                    None,
                )
                .await
            {
                return Err(self.port_refusal(target, error).await);
            }
        }
        Ok(load)
    }

    pub async fn store_statement_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EmbeddedStatement>,
        withdrawn: Vec<(StatementId, u64)>,
    ) -> Result<usize, SpaceDerivationPortError> {
        let Some(settings) = self.statement_vector_settings() else {
            return Ok(0);
        };
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let span = tracing::Span::current();
        let entries = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let mut entries = Vec::with_capacity(vectors.len() + withdrawn.len());
                for vector in vectors {
                    entries.push(
                        StatementVectorEntry::new_vector(
                            vector.id(),
                            vector.token(),
                            vector.sealed_under(),
                            model_fp,
                            Box::new(*vector.vector()),
                        )
                        .map_err(|error| port_error(OpError::InvalidRequest(error.to_string())))?,
                    );
                }
                entries.extend(
                    withdrawn
                        .into_iter()
                        .map(|(id, token)| StatementVectorEntry::withdrawn(id, token)),
                );
                Ok::<_, SpaceDerivationPortError>(entries)
            })
        })
        .await?;
        let applied = self
            .submit(
                key,
                StatementVectorsWrite {
                    entries,
                    width: settings.width(),
                    acknowledges_on_store: !self.stops_before_statement_visibility_ack(),
                },
                JobClass::Background,
                None,
            )
            .await
            .map_err(port_error)?;
        Ok(applied
            .settlements()
            .iter()
            .filter(|(_, settlement)| *settlement == StatementVectorSettlement::Stored)
            .count())
    }

    /// Stores each embedded class still queued in the target under
    /// `model_fp`, as a background job on the space's write lane, and returns
    /// the number stored.
    pub async fn store_class_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        classes: Vec<EmbeddedClassVector>,
    ) -> Result<usize, SpaceDerivationPortError> {
        if self.statement_vector_settings().is_none() || classes.is_empty() {
            return Ok(0);
        }
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let stored = self
            .submit(
                key,
                ClassVectorsStore {
                    model: model_fp,
                    classes,
                },
                JobClass::Background,
                None,
            )
            .await
            .map_err(port_error)?;
        Ok(stored.stored)
    }

    /// Warms the target's statement vectors and answered questions when they
    /// are cold, then acknowledges every stored statement vector visible to
    /// recall whose writes wait for it: each one no resident set can hold,
    /// each one the warm set shows, or every one while the set is over
    /// capacity. The
    /// acknowledgement is a background job on the space's write lane, served
    /// in arrival order with client writes.
    pub async fn warm_statement_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
    ) -> Result<(), SpaceDerivationPortError> {
        let Some(shard) = &self.statement_vectors else {
            return Ok(());
        };
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let published = match self.published(key, JobClass::Background, None).await {
            Ok(published) => published,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let directory = Arc::clone(shard.directory());
        let width = shard.settings().width();
        let cap = self.resident_statement_rows(width);
        let span = tracing::Span::current();
        let visible = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let vectors = published.vectors();
                if vectors.hype().is_cold() {
                    let read = published.read().map_err(port_unavailable)?;
                    warm_resident_hype(vectors, &read, published.identity(), cap, width)?;
                }
                if vectors.statements().is_cold() {
                    let read = published.read().map_err(port_unavailable)?;
                    warm_resident_statements(
                        vectors,
                        &read,
                        published.namespace(),
                        &directory,
                        cap,
                        width,
                    )?;
                }
                resident_awaiting_visibility(&published, width)
            })
        })
        .await?;
        if visible.is_empty() {
            return Ok(());
        }
        match self
            .submit(
                key,
                StatementVisibilityAck { visible, width },
                JobClass::Background,
                None,
            )
            .await
        {
            Ok(()) => Ok(()),
            Err(error) => Err(self.port_refusal(target, error).await),
        }
    }
}

impl SpaceOperations {
    /// Makes the generation's statement vectors and answered questions
    /// resident before a recall ranks and judges its cue against them. Both
    /// sets are readied at once: a cold set is warmed for this recall on the
    /// blocking pool, and a warm in progress is awaited until it ends. A set
    /// over capacity stays settled and the recall runs without its lane. A
    /// recall still waiting at `deadline_at` is interrupted at its deadline.
    /// Stored vectors whose writes still wait to become visible, once this
    /// warm made them resident or settled the set over capacity, are
    /// acknowledged by the statement-vector worker.
    pub async fn ready_resident_vectors(
        &self,
        key: SlotKey,
        published: &PublishedRead,
        deadline_at: Instant,
    ) -> Result<(), OpError> {
        let Some(shard) = &self.statement_vectors else {
            return Ok(());
        };
        let vectors = published.vectors();
        let width = shard.settings().width();
        let cap = self.resident_statement_rows(width);
        let identity = published.identity();
        let namespace = published.namespace();
        let owes_visibility = Cell::new(false);
        let warm = |set: ResidentVectorSet| {
            let read = published.read().map_err(unavailable);
            let vectors = Arc::clone(vectors);
            let directory = Arc::clone(shard.directory());
            let span = tracing::Span::current();
            let owes_visibility = &owes_visibility;
            async move {
                let read = read?;
                let warm = brain_blocking::spawn(move || {
                    span.in_scope(|| {
                        let owed = match set {
                            ResidentVectorSet::Statements if vectors.statements().is_cold() => {
                                warm_resident_statements(
                                    &vectors, &read, namespace, &directory, cap, width,
                                )?
                            }
                            ResidentVectorSet::AnsweredQuestions if vectors.hype().is_cold() => {
                                warm_resident_hype(&vectors, &read, identity, cap, width)?;
                                false
                            }
                            ResidentVectorSet::Statements
                            | ResidentVectorSet::AnsweredQuestions => false,
                        };
                        Ok::<_, SpaceDerivationPortError>((vectors.readiness(set), owed))
                    })
                });
                let (readiness, owed) = warm.await.map_err(unavailable)?;
                owes_visibility.set(owes_visibility.get() || owed);
                Ok::<_, OpError>(readiness)
            }
        };
        let ready = ready_vector_sets(|set| vectors.try_readiness(set), warm);
        within_deadline(deadline_at, ready).await??;
        if owes_visibility.get() {
            self.request_statement_warm(key);
        }
        Ok(())
    }

    fn resident_statement_rows(&self, width: StatementVectorWidth) -> NonZeroUsize {
        self.registry
            .bounds()
            .slot_store()
            .statement_vector_rows(width.get())
    }
}

/// `future`'s output, or the recall's deadline interruption once
/// `deadline_at` passes.
async fn within_deadline<T>(
    deadline_at: Instant,
    future: impl std::future::Future<Output = T>,
) -> Result<T, OpError> {
    glommio::timer::timeout(
        deadline_at.saturating_duration_since(Instant::now()),
        async { Ok(future.await) },
    )
    .await
    .map_err(|_| {
        OpError::RecallInterrupted(QueryInterrupted::Deadline(
            brain_core::deadline::DeadlineStage::StatementVectors,
        ))
    })
}

/// Warms the generation's statement vectors from `read`'s snapshot and binds
/// them for the statement-vector worker. Reports whether a stored vector
/// still waits to be acknowledged visible to recall: one it read, held or
/// not, or any while the warm ended with the set over capacity or taken by
/// another change.
fn warm_resident_statements(
    vectors: &Arc<ResidentSpaceVectors>,
    read: &SlotRead,
    namespace: NamespaceId,
    directory: &StatementVectorDirectory,
    cap: NonZeroUsize,
    width: StatementVectorWidth,
) -> Result<bool, SpaceDerivationPortError> {
    let statements = vectors.statements();
    let start = Instant::now();
    directory.bind(namespace, vectors.identity(), vectors);
    let frames = read.records().frame_paths().map_err(port_unavailable)?;
    read.records()
        .with_scoped_snapshot(port_unavailable, |txn, scope| {
            let count = statement_vector_count(txn).map_err(port_unavailable)?;
            let awaiting_any =
                || StatementEmbedCandidate::has_pending_visibility(txn).map_err(port_unavailable);
            match statements.begin_warm(cap, width, count) {
                StatementWarmStep::Continue => {}
                StatementWarmStep::OverCapacity => return awaiting_any(),
                StatementWarmStep::Published { .. } | StatementWarmStep::Lost => return Ok(false),
            }
            let mut after = None;
            let mut skipped = 0;
            let mut awaiting = false;
            loop {
                let page = match statement_vector_rows(
                    txn,
                    &frames,
                    scope,
                    read.keys(),
                    after,
                    WARM_ROWS_PER_STEP,
                ) {
                    Ok(page) => page,
                    Err(error) => {
                        statements.invalidate();
                        return Err(port_unavailable(error));
                    }
                };
                let rows: Vec<_> = page
                    .rows()
                    .iter()
                    .filter_map(|row| {
                        awaiting |= row.pending_token().is_some();
                        resident_row(row.id(), row.model(), row.vector(), width)
                    })
                    .collect();
                skipped += page.rows().len() - rows.len();
                after = page.next();
                match statements.absorb_page(rows, after.is_none(), page.revision()) {
                    StatementWarmStep::Continue => {}
                    StatementWarmStep::Published { rows } => {
                        tracing::debug!(
                            rows,
                            skipped,
                            ms = start.elapsed().as_millis() as u64,
                            "statement vectors warmed"
                        );
                        return Ok(awaiting);
                    }
                    StatementWarmStep::OverCapacity | StatementWarmStep::Lost => {
                        return awaiting_any()
                    }
                }
            }
        })
}

/// Every stored statement vector visible to recall whose writes wait for it:
/// each one no resident set of `width` can hold, in every set state; each
/// one the warm set shows; and every one while the set is over capacity.
fn resident_awaiting_visibility(
    published: &PublishedRead,
    width: StatementVectorWidth,
) -> Result<Vec<(StatementId, u64)>, SpaceDerivationPortError> {
    let statements = published.vectors().statements();
    let visibility = statements.visibility();
    let read = published.read().map_err(port_unavailable)?;
    read.records()
        .with_scoped_snapshot(port_unavailable, |txn, _| {
            let awaiting =
                StatementEmbedCandidate::awaiting_visibility(txn).map_err(port_unavailable)?;
            if visibility == StatementVisibility::OnStore {
                return Ok(awaiting);
            }
            visible_in_set(txn, statements, visibility, width, awaiting).map_err(port_unavailable)
        })
}

/// The stored vectors of `awaiting` visible to recall while the set is warm
/// (`Resident`) or not yet warm (`Deferred`): each one no resident set of
/// `width` can hold, which recall never ranks, read from its stored pointer
/// without loading the vector; and while the set is warm, each one it holds
/// and each one of a model other than the set's, which recall never ranks in
/// it.
fn visible_in_set(
    txn: &redb::ReadTransaction,
    statements: &ResidentStatementVectors,
    visibility: StatementVisibility,
    width: StatementVectorWidth,
    awaiting: Vec<(StatementId, u64)>,
) -> Result<Vec<(StatementId, u64)>, SpaceEntityVectorsError> {
    let warm = matches!(visibility, StatementVisibility::Resident { .. });
    let mut visible = Vec::with_capacity(awaiting.len());
    for (id, token) in awaiting {
        if warm && statements.holds(id) {
            visible.push((id, token));
            continue;
        }
        let Some(pointer) = statement_vector_pointer(txn, id)? else {
            continue;
        };
        if !width.holds(pointer.leading_zeros()) || (warm && statements.shows(id, pointer.model()))
        {
            visible.push((id, token));
        }
    }
    Ok(visible)
}

/// Claims a page of queued statement embeds for the statement-vector worker
/// under the space's single writer, as a background job on its write lane.
pub struct StatementEmbedClaim {
    queued: Vec<StatementEmbedCandidate>,
}

impl StatementEmbedClaim {
    /// The candidates still queued at the claim, each claimed for the worker.
    pub fn commit(self, ctx: &LaneCtx<'_>) -> Result<Vec<StatementEmbedCandidate>, OpError> {
        ctx.records()
            .commit_usage(ctx.placement(), unavailable, |txn| {
                StatementEmbedCandidate::claim_batch(txn, self.queued).map_err(unavailable)
            })
    }
}

/// Stores embedded class vectors under the space's single writer, as a
/// background job on its write lane; records only.
pub struct ClassVectorsStore {
    model: [u8; 16],
    classes: Vec<EmbeddedClassVector>,
}

impl ClassVectorsStore {
    /// Stores each class still queued when the job runs; a class whose queue
    /// row is gone is skipped.
    pub fn commit(self, ctx: &LaneCtx<'_>) -> Result<ClassVectorsStored, OpError> {
        let scope = RowScope::new(ctx.namespace(), ctx.identity().space());
        ctx.records()
            .commit_usage(ctx.placement(), unavailable, |txn| {
                store_class_vectors(txn, scope, self.model, &self.classes).map_err(unavailable)
            })
    }
}

/// Acknowledges stored statement vectors as visible to recall under the
/// space's single writer, as a background job on its write lane.
pub struct StatementVisibilityAck {
    visible: Vec<(StatementId, u64)>,
    width: StatementVectorWidth,
}

impl StatementVisibilityAck {
    /// Acknowledges the submitted vectors that are visible to recall when the
    /// job runs: each one no resident set can hold, in every set state; those
    /// the warm set shows while it holds the stored revision; or all of them
    /// while the set is over capacity. A set that is otherwise not warm at the
    /// stored revision, and so leaves a submitted vector unacknowledged, is
    /// invalidated and warms again.
    pub fn commit(self, ctx: &LaneCtx<'_>) -> Result<(), OpError> {
        let statements = ctx.vectors().statements();
        let submitted = self.visible.len();
        let visible = match statements.visibility() {
            StatementVisibility::OnStore => self.visible,
            visibility => {
                let (current, visible) =
                    ctx.records().with_scoped_snapshot(unavailable, |txn, _| {
                        let current = match visibility {
                            StatementVisibility::Resident { revision }
                                if revision
                                    != statement_vector_revision(txn).map_err(unavailable)? =>
                            {
                                StatementVisibility::Deferred
                            }
                            visibility => visibility,
                        };
                        let visible =
                            visible_in_set(txn, statements, current, self.width, self.visible)
                                .map_err(unavailable)?;
                        Ok((current, visible))
                    })?;
                if current == StatementVisibility::Deferred && visible.len() < submitted {
                    statements.invalidate();
                }
                visible
            }
        };
        if visible.is_empty() {
            return Ok(());
        }
        publish_statement_visibility(ctx, visible)
    }
}

fn publish_statement_visibility(
    ctx: &LaneCtx<'_>,
    visible: Vec<(StatementId, u64)>,
) -> Result<(), OpError> {
    ctx.records()
        .commit_with_records(ctx.placement(), unavailable, |_, txn| {
            SpaceStatementVectorsApplied::publish_visible_in_txn(&txn, visible)
                .map_err(unavailable)?;
            txn.commit_durable().map_err(unavailable)
        })
}

/// Warms the generation's answered-question vectors from `read`'s snapshot.
fn warm_resident_hype(
    vectors: &ResidentSpaceVectors,
    read: &SlotRead,
    identity: SpaceIdentity,
    cap: NonZeroUsize,
    width: StatementVectorWidth,
) -> Result<(), SpaceDerivationPortError> {
    read.records()
        .with_scoped_snapshot(port_unavailable, |txn, scope| {
            warm_hype(
                vectors.hype(),
                txn,
                identity,
                scope,
                read.keys(),
                cap,
                width,
            )
        })
}

/// Warms the generation's answered-question vectors from its stored rows.
fn warm_hype(
    hype: &ResidentHypeVectors,
    txn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    cap: NonZeroUsize,
    width: StatementVectorWidth,
) -> Result<(), SpaceDerivationPortError> {
    let start = Instant::now();
    let stored = hype_question_count(txn).map_err(port_unavailable)?;
    if !hype.begin_warm(cap, width, stored) {
        return Ok(());
    }
    let mut after = None;
    loop {
        let page = match hype_vector_page(txn, identity, scope, keys, after, WARM_ROWS_PER_STEP) {
            Ok(page) => page,
            Err(error) => {
                hype.abandon_warm();
                return Err(port_unavailable(error));
            }
        };
        if !hype.absorb(page.rows.into_iter().filter_map(hype_row).collect()) {
            return Ok(());
        }
        after = page.next;
        if after.is_none() {
            break;
        }
    }
    if let Some(rows) = hype.publish() {
        tracing::debug!(
            rows,
            ms = start.elapsed().as_millis() as u64,
            "answered-question vectors warmed"
        );
    }
    Ok(())
}

/// The resident form of a stored question vector.
pub fn hype_row(row: HypeVectorRow) -> Option<HypeRow> {
    let HypeVectorRow { source, id, vector } = row;
    let quantized = QuantizedVector::from_parts(vector.values().to_vec(), vector.scale())?;
    let contrast = vector
        .contrast()
        .filter_map(|(values, scale)| QuantizedVector::from_parts(values.to_vec(), scale))
        .collect();
    Some(HypeRow::new(source, id, vector.model(), quantized).with_contrast(contrast))
}

fn resident_row(
    id: StatementId,
    model: [u8; 16],
    vector: &[f32; VECTOR_DIM],
    width: StatementVectorWidth,
) -> Option<StatementVectorRow> {
    let reduced = reduce(vector, width)?;
    Some(StatementVectorRow::new(id, model, quantize(&reduced)))
}

fn statement_vectors_error(error: SpaceEntityVectorsError) -> OpError {
    match error {
        SpaceEntityVectorsError::Invalid(invalid) => OpError::InvalidRequest(invalid.to_string()),
        SpaceEntityVectorsError::Seal(refusal) => {
            OpError::InvalidRequest(format!("statement vector sealing key: {refusal}"))
        }
        SpaceEntityVectorsError::Corruption(SpaceEntityVectorsCorruption::ConflictingRepeat) => {
            OpError::Conflict("statement vector batch id was used with different content".into())
        }
        other => unavailable(other),
    }
}
