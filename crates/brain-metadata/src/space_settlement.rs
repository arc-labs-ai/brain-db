//! Durable settlement state for one exact-space records generation.

use std::collections::BTreeSet;
use std::ops::Bound::{Excluded, Unbounded};

use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};
use rkyv::{Archive, Deserialize, Serialize};

pub mod observations;

use observations::{register, Observation};

type RootKey = (u64, u32);
type ObligationKey = (RootKey, u8, [u8; 16], u64);
type FailureOrder = (RootKey, RootKey);

const SUMMARY: TableDefinition<(), &[u8]> = TableDefinition::new("__settlement_summary");
const PENDING: TableDefinition<RootKey, WriteProgressRow> =
    TableDefinition::new("__settlement_pending");
const OBLIGATIONS: TableDefinition<ObligationKey, bool> =
    TableDefinition::new("__settlement_obligations");
const FAILED: TableDefinition<RootKey, &[u8]> = TableDefinition::new("__settlement_failed");
const FAILURE_ORDER: TableDefinition<FailureOrder, ()> =
    TableDefinition::new("__settlement_failure_order");
const APPLIED: TableDefinition<RootKey, ()> = TableDefinition::new("__settlement_applied");
const JOURNAL: TableDefinition<u64, &[u8]> = TableDefinition::new("__settlement_journal");

const RETAINED_EVENTS: u64 = 1024;
const PAGE_EVENTS: usize = 32;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Archive, Deserialize, Serialize)]
pub struct WriteKey {
    lsn: u64,
    member: u32,
}

impl WriteKey {
    pub fn new(lsn: u64, member: u32) -> Self {
        Self { lsn, member }
    }

    pub fn lsn(self) -> u64 {
        self.lsn
    }

    pub fn member(self) -> u32 {
        self.member
    }

    fn key(self) -> RootKey {
        (self.lsn, self.member)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
#[repr(u8)]
pub enum Stage {
    Extraction,
    EntityResolution,
    StatementIndexing,
    LexicalPublication,
    StatementVectors,
    AutoEdges,
    TemporalEdges,
}

impl Stage {
    const ALL: [Self; 7] = [
        Self::Extraction,
        Self::EntityResolution,
        Self::StatementIndexing,
        Self::LexicalPublication,
        Self::StatementVectors,
        Self::AutoEdges,
        Self::TemporalEdges,
    ];
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Obligation {
    stage: Stage,
    item: [u8; 16],
    token: u64,
}

impl Obligation {
    pub fn new(stage: Stage, item: [u8; 16], token: u64) -> Self {
        Self { stage, item, token }
    }

    pub fn stage(self) -> Stage {
        self.stage
    }

    pub fn item(self) -> [u8; 16] {
        self.item
    }

    pub fn token(self) -> u64 {
        self.token
    }

    fn key(self, root: RootKey) -> ObligationKey {
        (root, self.stage as u8, self.item, self.token)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum FailureCause {
    PermanentProviderFailure,
    RetryExhausted,
    PublicationFailed,
    InvalidData,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Failure {
    write: WriteKey,
    stage: Stage,
    cause: FailureCause,
}

impl Failure {
    pub fn write(self) -> WriteKey {
        self.write
    }

    pub fn stage(self) -> Stage {
        self.stage
    }

    pub fn cause(self) -> FailureCause {
        self.cause
    }
}

#[derive(Clone, Copy, Archive, Deserialize, Serialize)]
struct FailureRow {
    operation: WriteKey,
    attempt: u64,
    failure: Failure,
}

pub enum ProgressChange {
    Accept {
        obligations: Vec<Obligation>,
    },
    Start(Obligation),
    Retry(Obligation),
    Complete {
        obligation: Obligation,
        count: u64,
        successors: Vec<Obligation>,
    },
    Replace {
        obligation: Obligation,
        replacement: Obligation,
    },
    Fail {
        obligation: Obligation,
        cause: FailureCause,
    },
    Repair {
        obligations: Vec<Obligation>,
    },
}

pub struct Transition {
    operation: WriteKey,
    write: WriteKey,
    change: ProgressChange,
}

impl Transition {
    pub fn new(operation: WriteKey, write: WriteKey, change: ProgressChange) -> Self {
        Self {
            operation,
            write,
            change,
        }
    }
}

type WriteProgressRow = (u64, u64);

#[derive(Clone, Copy)]
struct WriteProgress {
    attempt: u64,
    outstanding: u64,
}

impl From<WriteProgressRow> for WriteProgress {
    fn from((attempt, outstanding): WriteProgressRow) -> Self {
        Self {
            attempt,
            outstanding,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum WriteEvent {
    Accepted,
    RepairStarted,
    Queued(Obligation),
    Started(Obligation),
    Retrying(Obligation),
    Completed {
        obligation: Obligation,
        count: u64,
    },
    Replaced {
        obligation: Obligation,
        replacement: Obligation,
    },
    Failed(Failure),
    Settled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct JournalItem {
    position: u64,
    write: WriteKey,
    attempt: u64,
    event: WriteEvent,
}

impl JournalItem {
    pub fn position(self) -> u64 {
        self.position
    }

    pub fn write(self) -> WriteKey {
        self.write
    }

    pub fn attempt(self) -> u64 {
        self.attempt
    }

    pub fn event(self) -> WriteEvent {
        self.event
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MissedEvents {
    first_missed: u64,
    last_missed: u64,
}

impl MissedEvents {
    pub fn first_missed(self) -> u64 {
        self.first_missed
    }

    pub fn last_missed(self) -> u64 {
        self.last_missed
    }
}

pub struct EventPage {
    missed: Option<MissedEvents>,
    items: Vec<JournalItem>,
}

impl EventPage {
    pub fn into_parts(self) -> (Option<MissedEvents>, Vec<JournalItem>) {
        (self.missed, self.items)
    }
}

#[derive(Default, Archive, Deserialize, Serialize)]
struct Summary {
    accepted: Option<WriteKey>,
    queued: [u64; 7],
    running: [u64; 7],
    failed_writes: u64,
    tail: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageCounts {
    queued: u64,
    running: u64,
}

impl StageCounts {
    pub fn queued(self) -> u64 {
        self.queued
    }

    pub fn running(self) -> u64 {
        self.running
    }

    pub fn pending(self) -> u64 {
        self.queued + self.running
    }
}

pub struct SpaceSettlement {
    summary: Summary,
    settled_through_lsn: u64,
    first_failure: Option<Failure>,
    latest_failure: Option<Failure>,
}

impl SpaceSettlement {
    pub fn accepted_write_lsn(&self) -> u64 {
        self.summary.accepted.map_or(0, WriteKey::lsn)
    }

    pub fn settled_through_lsn(&self) -> u64 {
        self.settled_through_lsn
    }

    pub fn settled(&self) -> bool {
        self.settled_through_lsn == self.accepted_write_lsn()
    }

    pub fn counts(&self, stage: Stage) -> StageCounts {
        StageCounts {
            queued: self.summary.queued[stage as usize],
            running: self.summary.running[stage as usize],
        }
    }

    pub fn failed_writes(&self) -> u64 {
        self.summary.failed_writes
    }

    pub fn first_failure(&self) -> Option<Failure> {
        self.first_failure
    }

    pub fn latest_failure(&self) -> Option<Failure> {
        self.latest_failure
    }

    pub fn event_tail(&self) -> u64 {
        self.summary.tail
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SettlementError {
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error("settlement records are inconsistent")]
    Inconsistent,
    #[error("settlement record encoding: {0}")]
    Encoding(#[from] rkyv::rancor::Error),
    #[error("invalid settlement transition: {0}")]
    Invalid(&'static str),
    #[error("settlement counter or position overflow")]
    Overflow,
    #[error("event cursor is ahead of this generation's journal")]
    CursorAhead,
}

/// Initialize the settlement ledger in the transaction creating the generation.
pub fn initialize_settlement(txn: &WriteTransaction) -> Result<(), SettlementError> {
    let mut table = txn.open_table(SUMMARY)?;
    if table.get(())?.is_none() {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&Summary::default())?;
        table.insert((), bytes.as_slice())?;
    }
    txn.open_table(PENDING)?;
    txn.open_table(OBLIGATIONS)?;
    txn.open_table(FAILED)?;
    txn.open_table(FAILURE_ORDER)?;
    txn.open_table(APPLIED)?;
    txn.open_table(JOURNAL)?;
    Ok(())
}

fn decode_summary(
    table: &impl ReadableTable<(), &'static [u8]>,
) -> Result<Summary, SettlementError> {
    let row = table.get(())?.ok_or(SettlementError::Inconsistent)?;
    let bytes = aligned(row.value());
    Ok(rkyv::from_bytes::<Summary, rkyv::rancor::Error>(&bytes)?)
}

fn aligned(bytes: &[u8]) -> rkyv::util::AlignedVec<16> {
    let mut aligned = rkyv::util::AlignedVec::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    aligned
}

fn decode_failure(bytes: &[u8]) -> Result<FailureRow, SettlementError> {
    let bytes = aligned(bytes);
    Ok(rkyv::from_bytes::<FailureRow, rkyv::rancor::Error>(&bytes)?)
}

fn read_summary(txn: &ReadTransaction) -> Result<Option<Summary>, SettlementError> {
    match txn.open_table(SUMMARY) {
        Ok(table) => decode_summary(&table).map(Some),
        Err(redb::TableError::TableDoesNotExist(_)) => match txn.open_table(JOURNAL) {
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
            Ok(_) => Err(SettlementError::Inconsistent),
            Err(error) => Err(error.into()),
        },
        Err(error) => Err(error.into()),
    }
}

/// Outstanding work and terminal failure for one accepted write.
pub enum WriteSettlement {
    Pending,
    Complete,
    Failed(Failure),
}

pub fn read_write_settlement(
    txn: &ReadTransaction,
    write: WriteKey,
) -> Result<WriteSettlement, SettlementError> {
    let failed = txn.open_table(FAILED)?;
    if let Some(row) = failed.get(write.key())? {
        return Ok(WriteSettlement::Failed(
            decode_failure(row.value())?.failure,
        ));
    }
    let pending = txn.open_table(PENDING)?;
    if pending.get(write.key())?.is_some() {
        return Ok(WriteSettlement::Pending);
    }
    Ok(WriteSettlement::Complete)
}

pub fn read_status(txn: &ReadTransaction) -> Result<SpaceSettlement, SettlementError> {
    let Some(summary) = read_summary(txn)? else {
        return Ok(SpaceSettlement {
            summary: Summary::default(),
            settled_through_lsn: 0,
            first_failure: None,
            latest_failure: None,
        });
    };
    let pending = txn.open_table(PENDING)?;
    let failed = txn.open_table(FAILED)?;
    let failure_order = txn.open_table(FAILURE_ORDER)?;
    let first_failure = failed
        .first()?
        .map(|(_, row)| decode_failure(row.value()).map(|row| row.failure))
        .transpose()?;
    let latest_failure = match failure_order.last()? {
        Some((key, _)) => {
            let (_, root) = key.value();
            let row = failed.get(root)?.ok_or(SettlementError::Inconsistent)?;
            Some(decode_failure(row.value())?.failure)
        }
        None => None,
    };
    let earliest_pending = pending.first()?.map(|(key, _)| key.value().0);
    let earliest_blocking = earliest_pending
        .into_iter()
        .chain(first_failure.map(|failure| failure.write.lsn))
        .min();
    let accepted = summary.accepted.map_or(0, WriteKey::lsn);
    let settled_through_lsn = match earliest_blocking {
        Some(lsn) => accepted.min(lsn.checked_sub(1).ok_or(SettlementError::Inconsistent)?),
        None => accepted,
    };
    Ok(SpaceSettlement {
        summary,
        settled_through_lsn,
        first_failure,
        latest_failure,
    })
}

/// Read positions strictly after `after`.
///
/// The caller validates the cursor generation and clips `limit` to the
/// subscription's admitted credit. A lag notification uses one slot.
pub fn read_events(
    txn: &ReadTransaction,
    after: u64,
    limit: usize,
) -> Result<EventPage, SettlementError> {
    let summary = read_summary(txn)?.unwrap_or_default();
    if after > summary.tail {
        return Err(SettlementError::CursorAhead);
    }
    let limit = limit.min(PAGE_EVENTS);
    let evicted_through = summary.tail.saturating_sub(RETAINED_EVENTS);
    if limit == 0 || after == summary.tail {
        return Ok(EventPage {
            missed: None,
            items: Vec::new(),
        });
    }
    let missed = (after < evicted_through).then(|| MissedEvents {
        first_missed: after + 1,
        last_missed: evicted_through,
    });
    let journal = txn.open_table(JOURNAL)?;
    let start = after.max(evicted_through);
    let items = journal
        .range((Excluded(start), Unbounded))?
        .take(limit - usize::from(missed.is_some()))
        .map(|entry| {
            let (_, row) = entry?;
            let bytes = aligned(row.value());
            Ok(rkyv::from_bytes::<JournalItem, rkyv::rancor::Error>(
                &bytes,
            )?)
        })
        .collect::<Result<Vec<_>, SettlementError>>()?;
    Ok(EventPage { missed, items })
}

/// A token is outstanding while it is queued or running for this write.
pub fn has_outstanding_obligation(
    txn: &WriteTransaction,
    write: WriteKey,
    obligation: Obligation,
) -> Result<bool, SettlementError> {
    let obligations = txn.open_table(OBLIGATIONS)?;
    let outstanding = obligations.get(obligation.key(write.key()))?.is_some();
    Ok(outstanding)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum WorkState {
    Queued,
    Running,
}

impl WorkState {
    fn from_running(running: bool) -> Self {
        if running {
            Self::Running
        } else {
            Self::Queued
        }
    }

    fn is_running(self) -> bool {
        self == Self::Running
    }
}

impl Summary {
    fn adjust(
        &mut self,
        stage: Stage,
        previous: Option<WorkState>,
        next: Option<WorkState>,
    ) -> Result<(), SettlementError> {
        let index = stage as usize;
        let mut queued = self.queued[index];
        let mut running = self.running[index];
        if let Some(state) = previous {
            let count = if state.is_running() {
                &mut running
            } else {
                &mut queued
            };
            *count = count.checked_sub(1).ok_or(SettlementError::Inconsistent)?;
        }
        if let Some(state) = next {
            let count = if state.is_running() {
                &mut running
            } else {
                &mut queued
            };
            *count = count.checked_add(1).ok_or(SettlementError::Overflow)?;
        }
        queued
            .checked_add(running)
            .ok_or(SettlementError::Overflow)?;
        self.queued[index] = queued;
        self.running[index] = running;
        Ok(())
    }
}

struct Effects {
    progress: WriteProgress,
    obligations: Vec<(ObligationKey, Option<WorkState>)>,
    events: Vec<WriteEvent>,
    failure: Option<FailureRow>,
}

impl Effects {
    fn new(progress: WriteProgress) -> Self {
        Self {
            progress,
            obligations: Vec::new(),
            events: Vec::new(),
            failure: None,
        }
    }

    fn enqueue(
        &mut self,
        root: RootKey,
        summary: &mut Summary,
        table: &impl ReadableTable<ObligationKey, bool>,
        obligations: Vec<Obligation>,
    ) -> Result<(), SettlementError> {
        let mut seen = BTreeSet::new();
        for obligation in obligations {
            let key = obligation.key(root);
            if !seen.insert(key) || table.get(key)?.is_some() {
                return Err(SettlementError::Invalid("duplicate obligation"));
            }
            self.progress.outstanding = self
                .progress
                .outstanding
                .checked_add(1)
                .ok_or(SettlementError::Overflow)?;
            summary.adjust(obligation.stage, None, Some(WorkState::Queued))?;
            self.obligations.push((key, Some(WorkState::Queued)));
            self.events.push(WriteEvent::Queued(obligation));
        }
        Ok(())
    }

    fn release(
        &mut self,
        key: ObligationKey,
        stage: Stage,
        state: WorkState,
        summary: &mut Summary,
    ) -> Result<(), SettlementError> {
        self.progress.outstanding = self
            .progress
            .outstanding
            .checked_sub(1)
            .ok_or(SettlementError::Inconsistent)?;
        summary.adjust(stage, Some(state), None)?;
        self.obligations.push((key, None));
        Ok(())
    }

    fn change_state(
        &mut self,
        obligation: Obligation,
        key: ObligationKey,
        current: WorkState,
        next: WorkState,
        summary: &mut Summary,
    ) -> Result<(), SettlementError> {
        if current == next {
            return Err(SettlementError::Invalid(
                "obligation already in requested state",
            ));
        }
        summary.adjust(obligation.stage, Some(current), Some(next))?;
        self.obligations.push((key, Some(next)));
        self.events.push(match next {
            WorkState::Queued => WriteEvent::Retrying(obligation),
            WorkState::Running => WriteEvent::Started(obligation),
        });
        Ok(())
    }

    fn update(
        &mut self,
        transition: Transition,
        summary: &mut Summary,
        table: &impl ReadableTable<ObligationKey, bool>,
    ) -> Result<(), SettlementError> {
        let root = transition.write.key();
        let obligation = match &transition.change {
            ProgressChange::Accept { .. } | ProgressChange::Repair { .. } => {
                return Err(SettlementError::Invalid("write already pending"));
            }
            ProgressChange::Start(obligation)
            | ProgressChange::Retry(obligation)
            | ProgressChange::Complete { obligation, .. }
            | ProgressChange::Replace { obligation, .. }
            | ProgressChange::Fail { obligation, .. } => *obligation,
        };
        let key = obligation.key(root);
        let current = table
            .get(key)?
            .map(|row| WorkState::from_running(row.value()))
            .ok_or(SettlementError::Invalid("unknown obligation token"))?;
        match transition.change {
            ProgressChange::Start(_) => {
                self.change_state(obligation, key, current, WorkState::Running, summary)?;
            }
            ProgressChange::Retry(_) => {
                self.change_state(obligation, key, current, WorkState::Queued, summary)?;
            }
            ProgressChange::Complete {
                count, successors, ..
            } => {
                if current != WorkState::Running {
                    return Err(SettlementError::Invalid(
                        "completion requires a running obligation",
                    ));
                }
                self.release(key, obligation.stage, current, summary)?;
                self.events
                    .push(WriteEvent::Completed { obligation, count });
                self.enqueue(root, summary, table, successors)?;
            }
            ProgressChange::Replace { replacement, .. } => {
                if replacement.stage != obligation.stage || replacement.item != obligation.item {
                    return Err(SettlementError::Invalid(
                        "replacement must serve the same stage and item",
                    ));
                }
                self.release(key, obligation.stage, current, summary)?;
                self.events.push(WriteEvent::Replaced {
                    obligation,
                    replacement,
                });
                self.enqueue(root, summary, table, vec![replacement])?;
            }
            ProgressChange::Fail { cause, .. } => {
                if current != WorkState::Running {
                    return Err(SettlementError::Invalid(
                        "failure requires a running obligation",
                    ));
                }
                let first = (root, 0, [0; 16], 0);
                let last = (root, u8::MAX, [u8::MAX; 16], u64::MAX);
                for row in table.range(first..=last)? {
                    let (key, state) = row?;
                    let key = key.value();
                    let stage = *Stage::ALL
                        .get(usize::from(key.1))
                        .ok_or(SettlementError::Inconsistent)?;
                    self.release(key, stage, WorkState::from_running(state.value()), summary)?;
                }
                if self.progress.outstanding != 0 {
                    return Err(SettlementError::Inconsistent);
                }
                let failure = Failure {
                    write: transition.write,
                    stage: obligation.stage,
                    cause,
                };
                self.failure = Some(FailureRow {
                    operation: transition.operation,
                    attempt: self.progress.attempt,
                    failure,
                });
                self.events.push(WriteEvent::Failed(failure));
            }
            ProgressChange::Accept { .. } | ProgressChange::Repair { .. } => {
                return Err(SettlementError::Invalid("write already pending"));
            }
        }
        Ok(())
    }
}

/// Apply one WAL operation member. The owner must abort the transaction on error.
pub fn apply_transition(
    txn: &WriteTransaction,
    transition: Transition,
) -> Result<(), SettlementError> {
    let operation = transition.operation.key();
    let root = transition.write.key();
    if root.0 == 0 || operation.0 < root.0 {
        return Err(SettlementError::Invalid("invalid root or operation LSN"));
    }

    let mut summary_table = txn.open_table(SUMMARY)?;
    let mut summary = decode_summary(&summary_table)?;
    let mut applied = txn.open_table(APPLIED)?;
    if applied.get(operation)?.is_some() {
        return Ok(());
    }

    let mut pending = txn.open_table(PENDING)?;
    let mut failed = txn.open_table(FAILED)?;
    let mut failure_order = txn.open_table(FAILURE_ORDER)?;
    let mut obligations = txn.open_table(OBLIGATIONS)?;
    let mut journal = txn.open_table(JOURNAL)?;
    let previous_failure = failed
        .get(root)?
        .map(|row| decode_failure(row.value()))
        .transpose()?;
    let progress = pending
        .get(root)?
        .map(|row| WriteProgress::from(row.value()));

    let write = transition.write;
    let mut effects = match (transition.change, progress, previous_failure) {
        (
            ProgressChange::Accept {
                obligations: initial,
            },
            None,
            None,
        ) if write.key() == operation
            && summary.accepted.is_none_or(|accepted| write > accepted) =>
        {
            summary.accepted = Some(write);
            if let Some(entry) = initial
                .iter()
                .find(|entry| entry.stage() == Stage::Extraction)
            {
                register(Observation::Accepted {
                    write,
                    memory: brain_core::MemoryId::from_be_bytes(entry.item()),
                });
            }
            let mut effects = Effects::new(WriteProgress {
                attempt: 0,
                outstanding: 0,
            });
            effects.events.push(WriteEvent::Accepted);
            effects.enqueue(root, &mut summary, &obligations, initial)?;
            effects
        }
        (
            ProgressChange::Repair {
                obligations: initial,
            },
            None,
            Some(failure),
        ) if !initial.is_empty() => {
            let attempt = failure
                .attempt
                .checked_add(1)
                .ok_or(SettlementError::Overflow)?;
            let mut effects = Effects::new(WriteProgress {
                attempt,
                outstanding: 0,
            });
            effects.events.push(WriteEvent::RepairStarted);
            effects.enqueue(root, &mut summary, &obligations, initial)?;
            effects
        }
        (change, Some(progress), _) => {
            let mut effects = Effects::new(progress);
            effects.update(
                Transition {
                    change,
                    ..transition
                },
                &mut summary,
                &obligations,
            )?;
            effects
        }
        _ => {
            return Err(SettlementError::Invalid(
                "write cannot accept this transition",
            ))
        }
    };

    let terminal = effects.progress.outstanding == 0;
    if terminal {
        match (previous_failure, effects.failure) {
            (None, Some(_)) => {
                summary.failed_writes = summary
                    .failed_writes
                    .checked_add(1)
                    .ok_or(SettlementError::Overflow)?;
            }
            (Some(_), None) => {
                summary.failed_writes = summary
                    .failed_writes
                    .checked_sub(1)
                    .ok_or(SettlementError::Inconsistent)?;
            }
            _ => {}
        }
        if effects.failure.is_none() {
            effects.events.push(WriteEvent::Settled);
        }
    }

    let event_count = u64::try_from(effects.events.len()).map_err(|_| SettlementError::Overflow)?;
    let previous_tail = summary.tail;
    summary.tail = previous_tail
        .checked_add(event_count)
        .ok_or(SettlementError::Overflow)?;
    let evicted_through = summary.tail.saturating_sub(RETAINED_EVENTS);
    let events = (previous_tail + 1..=summary.tail)
        .zip(effects.events)
        .filter(|(position, _)| *position > evicted_through)
        .map(|(position, event)| {
            let item = JournalItem {
                position,
                write,
                attempt: effects.progress.attempt,
                event,
            };
            Ok((position, rkyv::to_bytes::<rkyv::rancor::Error>(&item)?))
        })
        .collect::<Result<Vec<_>, SettlementError>>()?;
    let summary_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&summary)?;
    let failure_bytes = effects
        .failure
        .map(|row| rkyv::to_bytes::<rkyv::rancor::Error>(&row))
        .transpose()?;

    for (key, state) in effects.obligations {
        match state {
            Some(state) => obligations.insert(key, state.is_running())?,
            None => obligations.remove(key)?,
        };
    }
    if terminal {
        pending.remove(root)?;
        if let Some(previous) = previous_failure {
            failure_order.remove((previous.operation.key(), root))?;
            failed.remove(root)?;
        }
        if let Some(bytes) = failure_bytes {
            failed.insert(root, bytes.as_slice())?;
            failure_order.insert((operation, root), ())?;
        }
    } else {
        pending.insert(
            root,
            (effects.progress.attempt, effects.progress.outstanding),
        )?;
    }

    let previous_eviction = previous_tail.saturating_sub(RETAINED_EVENTS);
    for position in previous_eviction + 1..=evicted_through.min(previous_tail) {
        journal.remove(position)?;
    }
    for (position, bytes) in events {
        journal.insert(position, bytes.as_slice())?;
    }
    summary_table.insert((), summary_bytes.as_slice())?;
    applied.insert(operation, ())?;
    if terminal {
        register(Observation::Terminal {
            write,
            outcome: if effects.failure.is_some() {
                brain_core::derivation_timing::Outcome::Failed
            } else {
                brain_core::derivation_timing::Outcome::Success
            },
        });
    }
    Ok(())
}
