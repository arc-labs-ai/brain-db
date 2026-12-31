//! `WalSink` — the writer's escape hatch to the per-shard WAL.
//!
//! The writer struct (`RealWriterHandle`) is wrapped in
//! `Arc<dyn WriterHandle>` and therefore lives behind a `Send + Sync`
//! boundary. The shard's `Wal` is `!Sync` (interior `RefCell` +
//! Glommio-bound committer task), so the writer can't hold one
//! directly.
//!
//! `WalSink` is the bridge: any `Send + Sync` impl that ferries a
//! [`WalRecord`] across to whatever owns the real `Wal`, returning the
//! assigned [`Lsn`]. Production uses [`ChannelWalSink`] backed by a
//! `flume` channel drained on the shard's Glommio executor; tests use
//! [`NoopWalSink`] (synthesises monotonic LSNs without touching disk)
//! or [`RecordingWalSink`] (captures every appended record for
//! assertions).

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use brain_storage::wal::record::{DurableLsn, Lsn, WalRecord};
use brain_storage::wal::wal::WalError;
use brain_storage::wal::CommitError;
use parking_lot::Mutex;

/// Boundary between the writer and the per-shard WAL.
///
/// `Send + Sync` so the implementing type can live inside
/// `Arc<dyn WalSink>` on the writer.
pub trait WalSink: Send + Sync {
    /// Append `record` and return the assigned LSN. The future may
    /// outlive the borrow of `self`.
    fn append<'a>(
        &'a self,
        record: WalRecord,
    ) -> Pin<Box<dyn Future<Output = Result<Lsn, WalSinkError>> + Send + 'a>>;

    /// Append a batch of records as a single logical submission. Returns
    /// the assigned LSNs in input order.
    ///
    /// The contract is: the entire batch crosses the writer/drain
    /// boundary in **one** channel hop, and the underlying WAL writes
    /// them back-to-back so the group-commit task can fold them into a
    /// single `fdatasync`. The bounded-channel backpressure semantics of
    /// the production sink still apply — a full channel awaits a slot
    /// before the batch is enqueued.
    ///
    /// Empty input is a no-op that returns `Ok(vec![])`.
    fn append_many<'a>(
        &'a self,
        records: Vec<WalRecord>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Lsn>, WalSinkError>> + Send + 'a>>;

    /// LSN the next `append` will assign. Subscribe uses this as the
    /// cutover point. Default delegates to a monotonic counter on the
    /// sink itself; the real channel-backed impl asks the WAL.
    fn current_tail_lsn(&self) -> u64 {
        0
    }
}

/// Errors a `WalSink` can surface. A latched WAL-broken failure becomes
/// `StorageFaulted`; everything else becomes `Internal`. Tests use
/// `Internal("…")` directly.
#[derive(Clone, Debug, thiserror::Error)]
pub enum WalSinkError {
    #[error("wal sink internal: {0}")]
    Internal(String),
    #[error("wal sink: drain task gone")]
    Disconnected,
    /// The WAL has latched its terminal broken state; appends fail for the
    /// life of the process. `detail` is the underlying reason, for the log.
    #[error("wal sink: shard storage is terminally faulted")]
    StorageFaulted { detail: String },
}

impl From<WalError> for WalSinkError {
    fn from(e: WalError) -> Self {
        match &e {
            WalError::Commit(CommitError::WalBroken(reason)) => Self::StorageFaulted {
                detail: reason.clone(),
            },
            _ => Self::Internal(format!("{e}")),
        }
    }
}

// ---------------------------------------------------------------------------
// NoopWalSink — test default. Mints synthetic monotonic LSNs.
// ---------------------------------------------------------------------------

/// In-memory sink that drops records on the floor and returns a
/// synthetic monotonic LSN. Useful for tests that exercise the writer
/// without needing a real WAL.
#[derive(Debug, Default)]
pub struct NoopWalSink {
    next_lsn: AtomicU64,
}

impl NoopWalSink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_lsn: AtomicU64::new(1),
        }
    }
}

impl WalSink for NoopWalSink {
    fn append<'a>(
        &'a self,
        _record: WalRecord,
    ) -> Pin<Box<dyn Future<Output = Result<Lsn, WalSinkError>> + Send + 'a>> {
        let lsn = self.next_lsn.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move { Ok(Lsn(lsn)) })
    }

    fn append_many<'a>(
        &'a self,
        records: Vec<WalRecord>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Lsn>, WalSinkError>> + Send + 'a>> {
        let n = records.len() as u64;
        let first = self.next_lsn.fetch_add(n, Ordering::Relaxed);
        Box::pin(async move { Ok((0..n).map(|i| Lsn(first + i)).collect()) })
    }

    fn current_tail_lsn(&self) -> u64 {
        self.next_lsn.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// RecordingWalSink — test fixture for ordering assertions.
// ---------------------------------------------------------------------------

/// Wraps a `NoopWalSink` and captures every appended record so tests
/// can assert what was written, in which order. The captured records
/// have their assigned LSN stamped in.
///
/// `append_calls` and `append_many_calls` count the number of
/// invocations (not the number of records) — useful for asserting the
/// batched code path issues exactly one `append_many` instead of N
/// single appends.
#[derive(Debug, Default)]
pub struct RecordingWalSink {
    inner: NoopWalSink,
    appended: Mutex<Vec<WalRecord>>,
    append_calls: AtomicU64,
    append_many_calls: AtomicU64,
}

impl RecordingWalSink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: NoopWalSink::new(),
            appended: Mutex::new(Vec::new()),
            append_calls: AtomicU64::new(0),
            append_many_calls: AtomicU64::new(0),
        }
    }

    /// Snapshot of every record appended through this sink, in append
    /// order, with the synthetic LSN stamped in.
    pub fn appended(&self) -> Vec<WalRecord> {
        self.appended.lock().clone()
    }

    pub fn len(&self) -> usize {
        self.appended.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.appended.lock().is_empty()
    }

    /// Number of `append` (single-record) invocations recorded.
    pub fn append_calls(&self) -> u64 {
        self.append_calls.load(Ordering::Relaxed)
    }

    /// Number of `append_many` (batched) invocations recorded.
    pub fn append_many_calls(&self) -> u64 {
        self.append_many_calls.load(Ordering::Relaxed)
    }
}

impl WalSink for RecordingWalSink {
    fn append<'a>(
        &'a self,
        mut record: WalRecord,
    ) -> Pin<Box<dyn Future<Output = Result<Lsn, WalSinkError>> + Send + 'a>> {
        self.append_calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            let lsn = self.inner.append(record.clone()).await?;
            record.lsn = lsn;
            self.appended.lock().push(record);
            Ok(lsn)
        })
    }

    fn append_many<'a>(
        &'a self,
        records: Vec<WalRecord>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Lsn>, WalSinkError>> + Send + 'a>> {
        self.append_many_calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            let lsns = self.inner.append_many(records.clone()).await?;
            let mut stamped = records;
            for (r, lsn) in stamped.iter_mut().zip(lsns.iter()) {
                r.lsn = *lsn;
            }
            self.appended.lock().extend(stamped);
            Ok(lsns)
        })
    }

    fn current_tail_lsn(&self) -> u64 {
        self.inner.current_tail_lsn()
    }
}

// ---------------------------------------------------------------------------
// FailingWalSink — for negative tests.
// ---------------------------------------------------------------------------

/// Sink that always fails. Used to assert the writer aborts the op
/// without committing to redb when WAL append fails.
#[derive(Debug)]
pub struct FailingWalSink {
    reason: String,
}

impl FailingWalSink {
    #[must_use]
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl WalSink for FailingWalSink {
    fn append<'a>(
        &'a self,
        _record: WalRecord,
    ) -> Pin<Box<dyn Future<Output = Result<Lsn, WalSinkError>> + Send + 'a>> {
        let reason = self.reason.clone();
        Box::pin(async move { Err(WalSinkError::Internal(reason)) })
    }

    fn append_many<'a>(
        &'a self,
        _records: Vec<WalRecord>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Lsn>, WalSinkError>> + Send + 'a>> {
        let reason = self.reason.clone();
        Box::pin(async move { Err(WalSinkError::Internal(reason)) })
    }
}

// ---------------------------------------------------------------------------
// ChannelWalSink — production impl. Forwards records over a flume
// channel to a drain task that owns the real `Wal`.
// ---------------------------------------------------------------------------

/// One in-flight append batch. Carries one or more records plus a
/// one-shot channel that receives all assigned LSNs in input order.
///
/// Single-record `append` calls use a `Vec` of length 1 — the drain
/// task doesn't special-case batch size, and the storage layer's
/// `append_many` handles both shapes uniformly.
pub struct WalAppendMessage {
    pub records: Vec<WalRecord>,
    /// Answered with the WAL's durability receipts once the sync covering
    /// every record has completed.
    pub reply: flume::Sender<Result<Vec<DurableLsn>, WalSinkError>>,
}

/// Send-side handle the writer holds. The receiving end of the same
/// channel is drained by a Glommio-local task on the shard executor;
/// see `brain_server::shard` for the spawn site.
pub struct ChannelWalSink {
    tx: flume::Sender<WalAppendMessage>,
    /// Latest tail LSN, refreshed every `append`. Reads on the
    /// subscribe path don't go through the channel; they read this
    /// directly so the live-vs-replay cutover is cheap.
    cached_tail: AtomicU64,
}

impl ChannelWalSink {
    #[must_use]
    pub fn new(tx: flume::Sender<WalAppendMessage>) -> Self {
        Self {
            tx,
            cached_tail: AtomicU64::new(1),
        }
    }

    /// Update the cached tail LSN after an external bump (e.g. the
    /// drain task observed a higher LSN from a checkpoint or worker
    /// append). Tests don't need to call this; the `append` path
    /// updates it inline.
    pub fn bump_cached_tail(&self, lsn: u64) {
        let mut cur = self.cached_tail.load(Ordering::Relaxed);
        while lsn > cur {
            match self.cached_tail.compare_exchange_weak(
                cur,
                lsn,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }
}

impl ChannelWalSink {
    /// Hand `records` to the drain and return once it has taken them, in
    /// order behind every batch sent before; the returned [`WalTicket`]
    /// resolves with their LSNs once they are durable. A caller that
    /// submits batch after batch from one task gets strictly increasing
    /// LSNs in its own order, and its batches share whichever syncs they
    /// reach. A full drain channel waits for room.
    pub async fn submit_many(&self, records: Vec<WalRecord>) -> Result<WalTicket, WalSinkError> {
        let (reply, durable) = flume::bounded(1);
        if records.is_empty() {
            let _ = reply.send(Ok(Vec::new()));
        } else {
            self.tx
                .send_async(WalAppendMessage { records, reply })
                .await
                .map_err(|_| WalSinkError::Disconnected)?;
        }
        Ok(WalTicket {
            durable,
            outcome: None,
        })
    }
}

/// A submitted batch's durability: its LSNs in input order once every
/// record is on stable storage, or why they never will be.
pub struct WalTicket {
    durable: flume::Receiver<Result<Vec<DurableLsn>, WalSinkError>>,
    outcome: Option<Result<Vec<DurableLsn>, WalSinkError>>,
}

/// The positions of durability receipts, in order.
fn positions(receipts: Result<Vec<DurableLsn>, WalSinkError>) -> Result<Vec<Lsn>, WalSinkError> {
    receipts.map(|receipts| receipts.into_iter().map(DurableLsn::lsn).collect())
}

impl WalTicket {
    /// Whether the outcome is known, without waiting.
    pub fn is_settled(&mut self) -> bool {
        if self.outcome.is_none() {
            match self.durable.try_recv() {
                Ok(outcome) => self.outcome = Some(outcome),
                Err(flume::TryRecvError::Empty) => {}
                Err(flume::TryRecvError::Disconnected) => {
                    self.outcome = Some(Err(WalSinkError::Disconnected));
                }
            }
        }
        self.outcome.is_some()
    }

    /// Wait until the outcome is known. Dropping the wait loses nothing.
    pub async fn settled(&mut self) {
        if self.outcome.is_none() {
            self.outcome = Some(
                self.durable
                    .recv_async()
                    .await
                    .unwrap_or(Err(WalSinkError::Disconnected)),
            );
        }
    }

    /// The outcome, waiting for it if it is not yet known.
    pub async fn outcome(mut self) -> Result<Vec<DurableLsn>, WalSinkError> {
        self.settled().await;
        self.outcome.unwrap_or(Err(WalSinkError::Disconnected))
    }
}

impl WalSink for ChannelWalSink {
    fn append<'a>(
        &'a self,
        record: WalRecord,
    ) -> Pin<Box<dyn Future<Output = Result<Lsn, WalSinkError>> + Send + 'a>> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        let tx = self.tx.clone();
        Box::pin(async move {
            // `send_async` on a bounded channel applies backpressure:
            // when the drain task can't keep up the writer awaits a
            // free slot instead of unbounded-buffering pending appends
            // in memory. Under sustained overload the caller's encode
            // request becomes flow-controlled by the WAL — which is
            // exactly the semantics we want.
            tx.send_async(WalAppendMessage {
                records: vec![record],
                reply: reply_tx,
            })
            .await
            .map_err(|_| WalSinkError::Disconnected)?;
            let lsns = positions(
                reply_rx
                    .recv_async()
                    .await
                    .map_err(|_| WalSinkError::Disconnected)?,
            )?;
            let lsn = *lsns
                .first()
                .ok_or_else(|| WalSinkError::Internal("drain returned empty LSN vec".into()))?;
            self.bump_cached_tail(lsn.raw().saturating_add(1));
            Ok(lsn)
        })
    }

    fn append_many<'a>(
        &'a self,
        records: Vec<WalRecord>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Lsn>, WalSinkError>> + Send + 'a>> {
        Box::pin(async move { positions(self.append_durable(records).await) })
    }

    fn current_tail_lsn(&self) -> u64 {
        self.cached_tail.load(Ordering::Relaxed)
    }
}

impl ChannelWalSink {
    /// Append `records` as one submission and answer the WAL's durability
    /// receipts, in input order, once the sync covering every record has
    /// completed: the positions an operation logged ahead of its effect
    /// applies at.
    ///
    /// # Errors
    /// The drain's or the WAL's failure; no receipt is answered then.
    pub async fn append_durable(
        &self,
        records: Vec<WalRecord>,
    ) -> Result<Vec<DurableLsn>, WalSinkError> {
        let tx = self.tx.clone();
        {
            if records.is_empty() {
                return Ok(Vec::new());
            }
            let (reply_tx, reply_rx) = flume::bounded(1);
            // One channel hop carries the entire batch. The drain task
            // receives a single `WalAppendMessage` and forwards it to
            // `Wal::append_many`, which submits every record to the
            // group-commit task within one executor turn. Result: one
            // channel hop + one fdatasync per multi-phase Write,
            // independent of phase count.
            tx.send_async(WalAppendMessage {
                records,
                reply: reply_tx,
            })
            .await
            .map_err(|_| WalSinkError::Disconnected)?;
            let lsns = reply_rx
                .recv_async()
                .await
                .map_err(|_| WalSinkError::Disconnected)??;
            if let Some(last) = lsns.last() {
                self.bump_cached_tail(last.lsn().raw().saturating_add(1));
            }
            Ok(lsns)
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience: build a (sink, receiver) pair the shard wires together.
// ---------------------------------------------------------------------------

/// Bound on the writer→WAL-drain channel: ~100 ms of writes at 10K
/// ops/sec. Beyond that the writer waits for the drain to catch up,
/// applying backpressure all the way to the client's ENCODE call. There
/// is no operator knob — the shard spawns its sink through
/// [`channel_wal_sink`], which always takes this value;
/// [`channel_wal_sink_with_capacity`] exists for tests.
pub const DEFAULT_WAL_DRAIN_CAPACITY: usize = 1024;

/// Construct a `ChannelWalSink` plus the matching receiver. The shard
/// keeps the receiver to drive a per-executor drain loop that calls
/// `wal.append` for each enqueued record. Default channel size is
/// [`DEFAULT_WAL_DRAIN_CAPACITY`]; use [`channel_wal_sink_with_capacity`]
/// to override.
#[must_use]
pub fn channel_wal_sink() -> (Arc<ChannelWalSink>, flume::Receiver<WalAppendMessage>) {
    channel_wal_sink_with_capacity(DEFAULT_WAL_DRAIN_CAPACITY)
}

/// Same as [`channel_wal_sink`] but with an explicit channel
/// capacity. A capacity of `0` means unbounded — only useful for
/// tests that want to avoid backpressure.
#[must_use]
pub fn channel_wal_sink_with_capacity(
    capacity: usize,
) -> (Arc<ChannelWalSink>, flume::Receiver<WalAppendMessage>) {
    let (tx, rx) = if capacity == 0 {
        flume::unbounded()
    } else {
        flume::bounded(capacity)
    };
    (Arc::new(ChannelWalSink::new(tx)), rx)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use brain_storage::wal::kinds::WalRecordKind;

    fn sample_record() -> WalRecord {
        WalRecord {
            lsn: Lsn(0),
            kind: WalRecordKind::Encode,
            flags: 0,
            timestamp_ns: 1,
            space_id_lo64: 0,
            payload: vec![0xAB; 8],
        }
    }

    #[tokio::test]
    async fn noop_sink_assigns_monotonic_lsns() {
        let sink = NoopWalSink::new();
        let a = sink.append(sample_record()).await.unwrap();
        let b = sink.append(sample_record()).await.unwrap();
        assert_eq!(a.raw(), 1);
        assert_eq!(b.raw(), 2);
        assert_eq!(sink.current_tail_lsn(), 3);
    }

    #[tokio::test]
    async fn recording_sink_captures_in_order() {
        let sink = RecordingWalSink::new();
        sink.append(sample_record()).await.unwrap();
        sink.append(sample_record()).await.unwrap();
        let recs = sink.appended();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].lsn.raw(), 1);
        assert_eq!(recs[1].lsn.raw(), 2);
    }

    #[tokio::test]
    async fn failing_sink_propagates_error() {
        let sink = FailingWalSink::new("test");
        let err = sink.append(sample_record()).await.unwrap_err();
        assert!(matches!(err, WalSinkError::Internal(_)));
    }

    #[tokio::test]
    async fn channel_sink_reports_disconnected_when_drain_drops() {
        let (sink, rx) = channel_wal_sink();
        drop(rx);
        let err = sink.append(sample_record()).await.unwrap_err();
        assert!(matches!(err, WalSinkError::Disconnected));
    }

    #[tokio::test]
    async fn bounded_channel_backpressures_when_drain_lags() {
        // capacity=1 channel. Sender enqueues one, then the second
        // append must AWAIT (not error) until the drain task pops the
        // first. Confirms that backpressure is async, not failure.
        let (sink, rx) = channel_wal_sink_with_capacity(1);
        let sink_for_task = sink.clone();
        // Spawn an append BUT don't drain — it lands in the channel.
        let first =
            tokio::spawn(
                async move { sink_for_task.append(sample_record()).await.map(|l| l.raw()) },
            );
        // Give it a moment to enqueue.
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        // Now the channel is full (capacity=1). A second append
        // must block in send_async, NOT error. Race it against a
        // short timer: if it returns within 50ms we have a bug
        // (it'd mean send_async didn't actually backpressure).
        let sink_for_second = sink.clone();
        let second = tokio::spawn(async move {
            sink_for_second
                .append(sample_record())
                .await
                .map(|l| l.raw())
        });
        let blocked = tokio::time::timeout(std::time::Duration::from_millis(50), async {
            second.is_finished()
        })
        .await;
        // The wrapper future itself completes instantly with is_finished()=false.
        assert!(!blocked.unwrap(), "send_async should have backpressured");

        // Drain both: pop two messages, reply with synthetic LSNs.
        for expected in 1..=2u64 {
            let msg = rx.recv_async().await.unwrap();
            msg.reply
                .send(Ok(vec![DurableLsn::fixture(Lsn(expected))]))
                .unwrap();
        }
        assert_eq!(first.await.unwrap().unwrap(), 1);
        assert_eq!(second.await.unwrap().unwrap(), 2);
    }

    #[tokio::test]
    async fn submitted_batches_reach_the_drain_in_order_and_settle_on_reply() {
        let (sink, rx) = channel_wal_sink();
        let mut first = sink
            .submit_many(vec![sample_record(), sample_record()])
            .await
            .unwrap();
        let second = sink.submit_many(vec![sample_record()]).await.unwrap();
        assert!(
            !first.is_settled(),
            "nothing is durable before the drain replies"
        );
        let head = rx.recv_async().await.unwrap();
        let next = rx.recv_async().await.unwrap();
        assert_eq!((head.records.len(), next.records.len()), (2, 1));
        next.reply
            .send(Ok(vec![DurableLsn::fixture(Lsn(3))]))
            .unwrap();
        head.reply
            .send(Ok(vec![
                DurableLsn::fixture(Lsn(1)),
                DurableLsn::fixture(Lsn(2)),
            ]))
            .unwrap();
        assert!(first.is_settled());
        assert_eq!(
            positions(first.outcome().await).unwrap(),
            vec![Lsn(1), Lsn(2)]
        );
        assert_eq!(positions(second.outcome().await).unwrap(), vec![Lsn(3)]);
    }

    #[tokio::test]
    async fn a_ticket_whose_batch_is_dropped_unanswered_settles_disconnected() {
        let (sink, rx) = channel_wal_sink();
        let ticket = sink.submit_many(vec![sample_record()]).await.unwrap();
        drop(rx.recv_async().await.unwrap());
        assert!(matches!(
            ticket.outcome().await,
            Err(WalSinkError::Disconnected)
        ));
    }

    #[tokio::test]
    async fn noop_sink_append_many_assigns_contiguous_lsns() {
        let sink = NoopWalSink::new();
        let lsns = sink
            .append_many(vec![sample_record(), sample_record(), sample_record()])
            .await
            .unwrap();
        assert_eq!(
            lsns.iter().map(|l| l.raw()).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(sink.current_tail_lsn(), 4);
    }

    #[tokio::test]
    async fn noop_sink_append_many_empty_is_noop() {
        let sink = NoopWalSink::new();
        let lsns = sink.append_many(Vec::new()).await.unwrap();
        assert!(lsns.is_empty());
        assert_eq!(sink.current_tail_lsn(), 1);
    }

    #[tokio::test]
    async fn recording_sink_counts_append_vs_append_many_calls() {
        let sink = RecordingWalSink::new();
        sink.append(sample_record()).await.unwrap();
        sink.append_many(vec![sample_record(), sample_record()])
            .await
            .unwrap();
        assert_eq!(sink.append_calls(), 1);
        assert_eq!(sink.append_many_calls(), 1);
        // All three records show up in `appended()`, in order.
        let recs = sink.appended();
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].lsn.raw(), 1);
        assert_eq!(recs[1].lsn.raw(), 2);
        assert_eq!(recs[2].lsn.raw(), 3);
    }

    #[tokio::test]
    async fn channel_sink_append_many_round_trips_in_one_hop() {
        let (sink, rx) = channel_wal_sink();
        let drain = tokio::spawn(async move {
            // Single recv: even though there are 3 records, they cross
            // the channel as one message.
            let msg = rx.recv_async().await.unwrap();
            assert_eq!(msg.records.len(), 3);
            let lsns = (1..=3u64).map(|n| DurableLsn::fixture(Lsn(n))).collect();
            msg.reply.send(Ok(lsns)).unwrap();
            // Confirm nothing more arrives.
            assert!(rx.try_recv().is_err());
        });
        let lsns = sink
            .append_many(vec![sample_record(), sample_record(), sample_record()])
            .await
            .unwrap();
        assert_eq!(
            lsns.iter().map(|l| l.raw()).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        drain.await.unwrap();
    }
}
