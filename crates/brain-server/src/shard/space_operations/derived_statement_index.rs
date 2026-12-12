//! Statement-vector queue reads, WAL writes and resident warming for an exact space.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use brain_core::bounds::STATEMENT_EMBED_TEXT_MAX_BYTES;
use brain_core::{RequestId, StatementId, VECTOR_DIM};
use brain_metadata::{
    check_space_statement_vectors, commit_space_statement_vectors, statement_embed_queue,
    statement_vector_count, statement_vector_rows, SealedSpaceStatementVectors,
    SpaceEntityVectorsCorruption, SpaceEntityVectorsError, SpaceEntityVectorsOutcome,
    SpaceStatementVectors, SpaceStatementVectorsApplied, SpaceWork, StatementEmbedCandidate,
    StatementVectorEntry, StatementVectorSettlement,
};
use brain_ops::writer::WalSinkError;
use brain_ops::OpError;
use brain_planner::executor::{
    quantize, reduce, StatementSetState, StatementVectorRow, StatementVectorWidth,
    StatementWarmStep, WARM_ROWS_PER_STEP,
};
use brain_storage::layout::SpacePaths;
use brain_storage::wal::payload::SpaceEntityVectorsPayload;
use brain_storage::wal::Lsn;
use brain_workers::workers::space_statement_vectors::{
    EmbeddedStatement, StatementEmbedJob, StatementEmbedLoad,
};
use brain_workers::workers::{SpaceDerivationPortError, SpaceDerivationTarget};

use super::derivation::HintClear;
use super::errors::{port_error, port_unavailable, unavailable};
use super::registry::{JobClass, SlotKey};
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, SpaceOperations};

pub struct StatementVectorsWrite {
    entries: Vec<StatementVectorEntry>,
    width: StatementVectorWidth,
}

pub struct PendingStatementVectors {
    record: SealedSpaceStatementVectors,
    frames: SpacePaths,
    width: StatementVectorWidth,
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
                    let rows = self
                        .record
                        .record()
                        .entries()
                        .iter()
                        .zip(applied.settlements())
                        .filter(|(entry, (id, settlement))| {
                            entry.id() == *id && *settlement == StatementVectorSettlement::Stored
                        })
                        .filter_map(|(entry, _)| {
                            resident_row(entry.id(), entry.model()?, entry.vector()?, self.width)
                        })
                        .collect();
                    ctx.vectors().statements().admit(revision, rows);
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
        let (_, read) = match self
            .registry
            .acquire_read(key, self.wait_until(None), None)
            .await
        {
            Ok(read) => read,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let operations = Arc::clone(&self);
        let span = tracing::Span::current();
        let load = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let queued =
                        read.records()
                            .with_scoped_snapshot(port_unavailable, |txn, scope| {
                                statement_embed_queue(txn, read.keys(), scope, limit)
                                    .map_err(port_unavailable)
                            })?;
                    let name = operations
                        .namespace_name(target.namespace())
                        .map_err(port_error)?;
                    let mut jobs = Vec::with_capacity(queued.len());
                    let mut withdrawn = Vec::new();
                    for candidate in queued {
                        match candidate {
                            StatementEmbedCandidate::Embed(request) => {
                                let text = request.text();
                                let end = text
                                    .floor_char_boundary(STATEMENT_EMBED_TEXT_MAX_BYTES as usize);
                                jobs.push(StatementEmbedJob::new(
                                    request.id(),
                                    request.token(),
                                    text[..end].to_owned(),
                                    request.sealed_under(),
                                ));
                            }
                            StatementEmbedCandidate::Withdrawn { id, token } => {
                                withdrawn.push((id, token))
                            }
                        }
                    }
                    Ok::<_, SpaceDerivationPortError>(StatementEmbedLoad::new(
                        Arc::from(name),
                        jobs,
                        withdrawn,
                    ))
                })
            })
            .await?;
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
        let entries = glommio::executor()
            .spawn_blocking(move || {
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
                            .map_err(|error| {
                                port_error(OpError::InvalidRequest(error.to_string()))
                            })?,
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

    pub async fn warm_statement_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
    ) -> Result<(), SpaceDerivationPortError> {
        let Some(shard) = &self.statement_vectors else {
            return Ok(());
        };
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let published = match self.published(key, None).await {
            Ok(published) => published,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let directory = Arc::clone(shard.directory());
        let width = shard.settings().width();
        let cap = self
            .registry
            .bounds()
            .slot_store()
            .statement_vector_rows(width.get());
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let vectors = published.vectors();
                    let statements = vectors.statements();
                    if !matches!(
                        statements.state(),
                        StatementSetState::Cold | StatementSetState::Invalidated
                    ) {
                        return Ok(());
                    }
                    let start = Instant::now();
                    directory.bind(published.namespace(), published.identity(), vectors);
                    let read = published.read().map_err(port_unavailable)?;
                    let frames = read.records().frame_paths().map_err(port_unavailable)?;
                    read.records()
                        .with_scoped_snapshot(port_unavailable, |txn, scope| {
                            let count = statement_vector_count(txn).map_err(port_unavailable)?;
                            if !matches!(
                                statements.begin_warm(cap, width, count),
                                StatementWarmStep::Continue
                            ) {
                                return Ok(());
                            }
                            let mut after = None;
                            let mut skipped = 0;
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
                                        resident_row(row.id(), row.model(), row.vector(), width)
                                    })
                                    .collect();
                                skipped += page.rows().len() - rows.len();
                                after = page.next();
                                match statements.absorb_page(rows, after.is_none(), page.revision())
                                {
                                    StatementWarmStep::Continue => {}
                                    StatementWarmStep::Published { rows } => {
                                        tracing::debug!(
                                            rows,
                                            skipped,
                                            ms = start.elapsed().as_millis() as u64,
                                            "statement vectors warmed"
                                        );
                                        return Ok(());
                                    }
                                    StatementWarmStep::OverCapacity | StatementWarmStep::Lost => {
                                        return Ok(())
                                    }
                                }
                            }
                        })
                })
            })
            .await
    }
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
