//! Native reasoning admits a generation reader before preparing cues and
//! keeps that reader until the blocking walk and trace projection finish.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_metadata::{api_keys::bits, GenerationReadKeys};
use brain_ops::handlers::{plan::PreparedPlan, reason::PreparedReason};
use brain_ops::{DispatchOutcome, OpError, OpsContext, RequestCaller};
use brain_planner::executor::{QueryDeadline, ResidentSpaceRead};
use brain_planner::TxnSnapshot;
use brain_protocol::envelope::request::{PlanRequest, ReasonRequest};
use brain_protocol::envelope::response::ResponseBody;

use super::reads::RecallCancellation;
use super::registry::{JobClass, SlotRead};
use super::SpaceOperations;

impl SpaceOperations {
    pub async fn plan(
        self: Arc<Self>,
        caller: RequestCaller,
        request: PlanRequest,
        ctx: &OpsContext,
    ) -> Result<DispatchOutcome, OpError> {
        caller.require(bits::RECALL, "PLAN")?;
        let deadline_at =
            Instant::now() + Duration::from_millis(request.budget.max_wall_time_ms.into());
        let read = self
            .reasoning_read(&caller, request.txn_id, ctx, deadline_at)
            .await?;
        let txn_id = request.txn_id;
        let plan = PreparedPlan::prepare(&request, &caller, ctx, deadline_at).await?;
        read.execute(ctx, txn_id, move |records, keys, overlay, deadline| {
            plan.execute(records, keys, overlay, deadline)
                .map(|frames| {
                    DispatchOutcome::Stream(frames.into_iter().map(ResponseBody::Plan).collect())
                })
        })
        .await
    }

    pub async fn reason(
        self: Arc<Self>,
        caller: RequestCaller,
        request: ReasonRequest,
        ctx: &OpsContext,
    ) -> Result<DispatchOutcome, OpError> {
        caller.require(bits::RECALL, "REASON")?;
        let deadline_at =
            Instant::now() + Duration::from_millis(request.budget_wall_time_ms.into());
        let read = self
            .reasoning_read(&caller, request.txn_id, ctx, deadline_at)
            .await?;
        let txn_id = request.txn_id;
        let reason = PreparedReason::prepare(&request, &caller, ctx, deadline_at).await?;
        read.execute(ctx, txn_id, move |records, keys, overlay, deadline| {
            reason
                .execute(records, keys, overlay, deadline)
                .map(|frames| {
                    DispatchOutcome::Stream(frames.into_iter().map(ResponseBody::Reason).collect())
                })
        })
        .await
    }

    async fn reasoning_read(
        self: &Arc<Self>,
        caller: &RequestCaller,
        txn_id: Option<[u8; 16]>,
        ctx: &OpsContext,
        deadline_at: Instant,
    ) -> Result<ReasoningRead, OpError> {
        let cancellation = RecallCancellation::new();
        let deadline = QueryDeadline::new(deadline_at, cancellation.token());
        let key = self.slot_key(caller).await?;
        let records = if let Some(txn_id) = txn_id {
            let reader = ctx
                .transaction_space_reader(txn_id)?
                .ok_or(OpError::TxnNotFound)?;
            let published = self
                .published(key, JobClass::Foreground, Some(deadline_at))
                .await?;
            if published.identity() != reader.identity() {
                return Err(OpError::TxnNotFound);
            }
            ReasoningRecords::Transaction(reader.clone(), Arc::clone(published.keys()))
        } else {
            let (_, read) = self
                .registry
                .acquire_read(
                    key,
                    JobClass::Foreground,
                    self.wait_until(Some(deadline_at)),
                    Some(&deadline),
                )
                .await?;
            ReasoningRecords::Published(read)
        };
        Ok(ReasoningRead {
            records,
            deadline,
            cancellation,
        })
    }
}

struct ReasoningRead {
    records: ReasoningRecords,
    deadline: QueryDeadline,
    cancellation: RecallCancellation,
}

enum ReasoningRecords {
    Published(SlotRead),
    Transaction(ResidentSpaceRead, Arc<GenerationReadKeys>),
}

impl ReasoningRecords {
    fn parts(&self) -> (&ResidentSpaceRead, &GenerationReadKeys) {
        match self {
            Self::Published(read) => (read.records(), read.keys()),
            Self::Transaction(records, keys) => (records, keys),
        }
    }
}

impl ReasoningRead {
    async fn execute(
        self,
        ctx: &OpsContext,
        txn_id: Option<[u8; 16]>,
        run: impl FnOnce(
                &ResidentSpaceRead,
                &GenerationReadKeys,
                Option<&TxnSnapshot>,
                &QueryDeadline,
            ) -> Result<DispatchOutcome, OpError>
            + Send
            + 'static,
    ) -> Result<DispatchOutcome, OpError> {
        let transaction = txn_id
            .map(|id| {
                let authority = ctx
                    .transaction_authority()
                    .cloned()
                    .ok_or(OpError::TxnNotFound)?;
                Ok::<_, OpError>((id, authority, Arc::clone(&ctx.txn_store)))
            })
            .transpose()?;
        let Self {
            records,
            deadline,
            cancellation,
        } = self;
        run_reasoning_worker(cancellation, move || {
            let overlay = transaction
                .map(|(id, authority, store)| {
                    store.with_scoped_buffer(id, &authority, |buffer| {
                        Ok(brain_ops::state::txn_lens::txn_snapshot(buffer))
                    })
                })
                .transpose()?;
            let (records, keys) = records.parts();
            run(records, keys, overlay.as_ref(), &deadline)
        })
        .await
    }
}

async fn run_reasoning_worker<T: Send + 'static>(
    _cancellation: RecallCancellation,
    run: impl FnOnce() -> T + Send + 'static,
) -> T {
    let span = tracing::Span::current();
    glommio::executor()
        .spawn_blocking(move || span.in_scope(run))
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_reasoning_worker_yields_and_notices_cancellation() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                glommio::timer::timeout(Duration::from_secs(5), async {
                    let (started_tx, started_rx) = flume::bounded(1);
                    let (finished_tx, finished_rx) = flume::bounded(1);
                    let cancellation = RecallCancellation::new();
                    let deadline = QueryDeadline::new(
                        Instant::now() + Duration::from_secs(2),
                        cancellation.token(),
                    );
                    let worker =
                        glommio::spawn_local(run_reasoning_worker(cancellation, move || {
                            started_tx.send(()).unwrap();
                            loop {
                                if let Err(cause) = deadline.check() {
                                    finished_tx.send(cause).unwrap();
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        }));
                    started_rx.recv_async().await.unwrap();
                    glommio::timer::sleep(Duration::from_millis(5)).await;
                    assert!(
                        finished_rx.is_empty(),
                        "worker must still be running while the reactor ticks"
                    );
                    worker.cancel().await;
                    assert_eq!(
                        finished_rx.recv_async().await.unwrap(),
                        brain_planner::executor::QueryInterrupted::Cancelled,
                    );
                    Ok(())
                })
                .await
                .expect("reasoning cancellation deadline");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
