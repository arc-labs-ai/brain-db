//! Every step of an exact-space run that awaits the owner or the shard's
//! blocking pool finishes, or is abandoned, within one configured bound and
//! at shutdown. An abandoned step answers
//! [`SpaceDerivationPortError::StepStopped`]: the work it carried stays
//! queued, and the run goes on with its other spaces and memories.

use std::future::Future;
use std::num::NonZeroUsize;
use std::time::Duration;

use brain_core::{MemoryId, NamespaceId, SpaceId};
use futures_lite::FutureExt;

use crate::context::WorkerContext;
use crate::workers::space_derivation::{
    CommitGate, DerivationMemberOutcome, PortFuture, SpaceDerivationInput, SpaceDerivationMember,
    SpaceDerivationPort, SpaceDerivationPortError, SpaceDerivationTarget, SpaceStep, StepStop,
};

/// The bound and the shutdown signal every step of one run is held to.
#[derive(Clone, Copy)]
pub struct StepBound<'a> {
    ctx: &'a WorkerContext,
    bound: Duration,
}

impl<'a> StepBound<'a> {
    pub fn new(ctx: &'a WorkerContext, bound: Duration) -> Self {
        Self { ctx, bound }
    }

    /// `work`'s answer, or `StepStopped` once the bound passes or shutdown
    /// is requested first.
    pub async fn run<T>(
        self,
        step: SpaceStep,
        work: impl Future<Output = Result<T, SpaceDerivationPortError>>,
    ) -> Result<T, SpaceDerivationPortError> {
        let stopped = |stop| Err(SpaceDerivationPortError::StepStopped { step, stop });
        let bound_ms = u64::try_from(self.bound.as_millis()).unwrap_or(u64::MAX);
        work.or(async {
            glommio::timer::sleep(self.bound).await;
            stopped(StepStop::Deadline { bound_ms })
        })
        .or(async {
            self.ctx.wait_for_shutdown().await;
            stopped(StepStop::Shutdown)
        })
        .await
    }
}

/// The owner as one run sees it: every call held to the run's step bound.
pub struct BoundedPort<'a> {
    inner: &'a dyn SpaceDerivationPort,
    steps: StepBound<'a>,
}

impl<'a> BoundedPort<'a> {
    pub fn new(inner: &'a dyn SpaceDerivationPort, steps: StepBound<'a>) -> Self {
        Self { inner, steps }
    }
}

impl SpaceDerivationPort for BoundedPort<'_> {
    fn collect_post_timings(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        source_revision: u64,
        cycle: &brain_core::derivation_timing::Cycle,
    ) {
        self.inner
            .collect_post_timings(target, memory, source_revision, cycle);
    }

    fn observe_pipeline(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        source_revision: u64,
        attempt: &brain_core::derivation_timing::Attempt,
        usage: [u64; 4],
    ) {
        self.inner
            .observe_pipeline(target, memory, source_revision, attempt, usage);
    }

    fn observe_stage(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        source_revision: u64,
        stage: brain_core::derivation_timing::Stage,
        sample: brain_core::derivation_timing::Sample,
    ) {
        self.inner
            .observe_stage(target, memory, source_revision, stage, sample);
    }

    fn pending_spaces<'p>(
        &'p self,
        limit: NonZeroUsize,
        cursor: &'p mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> PortFuture<'p, Vec<SpaceDerivationTarget>> {
        Box::pin(self.steps.run(
            SpaceStep::ListSpaces,
            self.inner.pending_spaces(limit, cursor),
        ))
    }

    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
        Box::pin(
            self.steps
                .run(SpaceStep::Load, self.inner.load(target, limit)),
        )
    }

    fn load_tracked(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
        Box::pin(
            self.steps
                .run(SpaceStep::LoadTracked, self.inner.load_tracked(target, ids)),
        )
    }

    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        members: Vec<SpaceDerivationMember>,
        gate: CommitGate,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(self.steps.run(
            SpaceStep::Commit,
            self.inner.commit_batch(target, members, gate),
        ))
    }

    fn commit_stale(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(
            self.steps
                .run(SpaceStep::CommitStale, self.inner.commit_stale(target, ids)),
        )
    }
}
