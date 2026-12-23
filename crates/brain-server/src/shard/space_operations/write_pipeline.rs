//! A space's write pipeline: how its lane driver logs, applies and answers
//! the writes it starts.
//!
//! Native ENCODEs and their content probes flow through three overlapping
//! stages. The driver stages each group it starts under the space's single
//! writer and submits its records to the shard's WAL drain, which assigns
//! their LSNs in submission order and hands them to the shard's committer
//! without waiting for a sync; the driver then takes the next group at once.
//! Each sync covers whatever was submitted, by every space on the shard,
//! since the one before it started. As soon as the oldest submitted group is
//! durable the driver applies every durable group, in LSN order, with each
//! run of consecutive ENCODEs in one metadata commit, then publishes and
//! answers each write. No write is answered before its record is durable
//! and its owner has committed it.
//!
//! A write is staged against the space without the effects of the writes
//! still in flight, so a group whose writes name the request or the content
//! of an in-flight write waits until those are applied. Every other write
//! kind waits until every in-flight write is applied, then runs alone.
//! Once a write faults the space, every write logged behind it is answered
//! faulted without being applied; replay applies them in LSN order.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use brain_ops::writer::{WalSinkError, WalTicket};
use brain_storage::wal::Lsn;

use super::registry::{LaneRunner, LaneRunnerFactory, LaneSeats, Slot, SlotKey};
use super::write_group::{TurnFacts, WriteGroup};
use super::{
    encode, lane_refusal, logged_writes, member_outcomes, LaneHold, LaneJob, LoggedWrite,
    PendingWrite, SpaceOperations, StagedGroup,
};

/// Starts a [`WritePipeline`] for each lane driver of one space.
pub struct WritePipelineStart {
    operations: Arc<SpaceOperations>,
    key: SlotKey,
}

impl WritePipelineStart {
    pub fn new(operations: Arc<SpaceOperations>, key: SlotKey) -> Self {
        Self { operations, key }
    }
}

impl LaneRunnerFactory<LaneJob> for WritePipelineStart {
    type Runner = WritePipeline;

    fn runner(self, slot: Arc<Slot<LaneJob>>) -> WritePipeline {
        WritePipeline {
            operations: self.operations,
            key: self.key,
            slot,
            held: None,
            logged: VecDeque::new(),
            faulted: false,
        }
    }
}

/// One space's writes between staging and their answer, for one driver.
pub struct WritePipeline {
    operations: Arc<SpaceOperations>,
    key: SlotKey,
    slot: Arc<Slot<LaneJob>>,
    /// The space's writer, held while any write is logged and unapplied.
    held: Option<LaneHold>,
    /// Submitted groups, in LSN order.
    logged: VecDeque<LoggedGroup>,
    /// A write this pipeline applied faulted the space.
    faulted: bool,
}

/// A group whose records were submitted, waiting for their sync.
struct LoggedGroup {
    durable: Result<WalTicket, WalSinkError>,
    members: Vec<LoggedWrite>,
    facts: Vec<TurnFacts>,
    submitted: Instant,
    _seats: Option<LaneSeats>,
}

impl LoggedGroup {
    fn is_durable(&mut self) -> bool {
        match &mut self.durable {
            Ok(ticket) => ticket.is_settled(),
            Err(_) => true,
        }
    }

    /// Each member's disposition, once [`Self::is_durable`] holds.
    async fn outcomes(&mut self) -> Vec<Result<Lsn, WalSinkError>> {
        let durable = std::mem::replace(&mut self.durable, Err(WalSinkError::Disconnected));
        let logged = match durable {
            Ok(ticket) => ticket.outcome().await,
            Err(error) => Err(error),
        };
        member_outcomes(logged, self.members.len())
    }
}

impl LaneRunner<LaneJob> for WritePipeline {
    async fn start(&mut self, job: LaneJob, seats: LaneSeats) {
        match job {
            LaneJob::Write(group) => match group.turn_facts() {
                Some(facts) => {
                    if self.in_flight_overlaps(&facts) {
                        self.settle_all().await;
                    }
                    self.log(group, facts, seats).await;
                }
                None => {
                    self.settle_all().await;
                    Arc::clone(&self.operations)
                        .run_write(self.key, Arc::clone(&self.slot), group)
                        .await;
                    drop(seats);
                }
            },
            job => {
                self.settle_all().await;
                Arc::clone(&self.operations)
                    .run_lane_job(self.key, Arc::clone(&self.slot), job)
                    .await;
                drop(seats);
            }
        }
    }

    fn unsettled(&self) -> bool {
        !self.logged.is_empty()
    }

    fn settleable(&mut self) -> bool {
        self.logged.front_mut().is_some_and(LoggedGroup::is_durable)
    }

    async fn until_settleable(&mut self) {
        if let Some(Ok(ticket)) = self.logged.front_mut().map(|group| &mut group.durable) {
            ticket.settled().await;
        }
    }

    async fn settle(&mut self) {
        let mut ready = Vec::new();
        while let Some(group) = self.logged.front_mut() {
            if !group.is_durable() {
                break;
            }
            ready.extend(self.logged.pop_front());
        }
        if !ready.is_empty() {
            self.apply(ready).await;
        }
    }
}

impl WritePipeline {
    /// Whether a write with one of `facts` could read the pending effect of
    /// a write still in flight.
    fn in_flight_overlaps(&self, facts: &[TurnFacts]) -> bool {
        self.logged.iter().any(|group| {
            group
                .facts
                .iter()
                .any(|pending| facts.iter().any(|fact| fact.overlaps(pending)))
        })
    }

    /// Stage `group` under the held writer and submit its records. A write
    /// that faults the space while staging stops the group: every write in
    /// flight is applied, then it is answered and the rest refused.
    async fn log(&mut self, group: WriteGroup, facts: Vec<TurnFacts>, seats: LaneSeats) {
        let (Some(published), Some(custody)) = (
            self.slot.published(),
            self.slot.with_ready(|ready| ready.custody().clone()),
        ) else {
            group.refuse_each(|| lane_refusal(&self.slot));
            return;
        };
        if self.faulted {
            group.refuse_each(|| lane_refusal(&self.slot));
            return;
        }
        let operations = Arc::clone(&self.operations);
        let key = self.key;
        let held = self.held.take();
        let span = tracing::Span::current();
        let StagedGroup {
            held,
            writes,
            stopped,
        } = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| operations.stage_group(key, held, published, custody, group))
            })
            .await;
        self.held = held;
        let mut seats = Some(seats);
        if !writes.is_empty() {
            let (records, members) = logged_writes(writes);
            let durable = self.operations.wal.submit_many(records).await;
            self.logged.push_back(LoggedGroup {
                durable,
                members,
                facts,
                submitted: Instant::now(),
                _seats: if stopped.is_some() {
                    None
                } else {
                    seats.take()
                },
            });
        }
        if let Some(stopped) = stopped {
            self.settle_all().await;
            stopped.settle(&self.operations.registry, key, &self.slot);
        }
        drop(seats);
        self.release_idle_writer();
    }

    /// Apply every write in flight and answer it.
    async fn settle_all(&mut self) {
        while self.unsettled() {
            self.until_settleable().await;
            self.settle().await;
        }
        self.release_idle_writer();
    }

    /// Apply `ready`'s writes, durable and in LSN order, then publish and
    /// answer each.
    async fn apply(&mut self, mut ready: Vec<LoggedGroup>) {
        let mut members = Vec::new();
        for group in &mut ready {
            let outcomes = group.outcomes().await;
            let durable_at = Instant::now();
            self.slot
                .lane()
                .record_append(durable_at.saturating_duration_since(group.submitted));
            if let Some(Ok(last)) = outcomes.last() {
                self.operations
                    .wal
                    .bump_cached_tail(last.raw().saturating_add(1));
            }
            for (mut member, outcome) in
                std::mem::take(&mut group.members).into_iter().zip(outcomes)
            {
                member.outcome = outcome;
                member.durable(durable_at);
                members.push(member);
            }
        }
        let Some(first) = members.first() else {
            return;
        };
        self.operations.hold_after_sync(&first.outcome).await;
        let Some(held) = self.held.take() else {
            // Every logged write was staged under the held writer, which is
            // released only once nothing is in flight; dropping the writes
            // answers each caller that its write ended unanswered.
            tracing::error!(
                writes = members.len(),
                "logged space writes have no writer to apply them"
            );
            return;
        };
        let stages: Vec<_> = members
            .iter()
            .map(|member| {
                (matches!(&member.pending, PendingWrite::Encode(..)) && member.outcome.is_ok())
                    .then(encode::EncodeStages::wal_finished)
            })
            .collect();
        let operations = Arc::clone(&self.operations);
        let key = self.key;
        let faulted = self.faulted;
        let span = tracing::Span::current();
        let (held, applied) = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let applied = operations.apply_group(key, &held, members, faulted);
                    (held, applied)
                })
            })
            .await;
        self.faulted |= applied.iter().any(|applied| applied.faulted());
        let mut published = self
            .slot
            .published()
            .unwrap_or_else(|| Arc::clone(&held.published));
        if self.logged.is_empty() {
            drop(held);
        } else {
            self.held = Some(held);
        }
        for (applied, mut stages) in applied.into_iter().zip(stages) {
            if let Some(stages) = stages.as_mut() {
                stages.apply_finished();
            }
            self.operations
                .publish_applied(
                    key,
                    &self.slot,
                    Arc::clone(&published),
                    applied,
                    stages,
                    self.held.as_ref(),
                )
                .await;
            if let Some(current) = self.slot.published() {
                published = current;
            }
        }
        if let Some(held) = self.held.as_mut() {
            if !held.refresh(&self.slot) {
                self.faulted = true;
            }
        }
        drop(ready);
    }

    /// The writer is held only while a write is in flight.
    fn release_idle_writer(&mut self) {
        if self.logged.is_empty() {
            self.held = None;
        }
    }
}
