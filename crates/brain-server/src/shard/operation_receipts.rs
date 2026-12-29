use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    future::poll_fn,
    rc::Rc,
    sync::Arc,
    task::{Poll, Waker},
    time::{Duration, Instant, SystemTime},
};

use brain_metadata::receipt_store::{CompletedReceipt, ReceiptStore};
use brain_ops::{writer::WalSink, OpError, RedbCommittedWatermark};
use brain_protocol::{
    envelope::ServerRequestId,
    ops::receipt_lookup::{ReceiptLookupBy, ReceiptLookupResponse},
    receipt::Receipt,
};
use brain_storage::wal::record::{Lsn, WalRecord};
use tracing::Instrument;

const FLUSH_WINDOW: Duration = Duration::from_millis(5);
/// How long an operation waits for room among the pending receipts before
/// it is refused. Room frees as operations finish and each flush lands.
const ROOM_WAIT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ReceiptScope {
    pub namespace: [u8; 16],
    pub space: [u8; 16],
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Key {
    scope: ReceiptScope,
    key: [u8; 16],
}

/// What the ledger knows of one idempotency key.
enum Entry {
    /// An admission is reading the key's flushed receipt: the operation may
    /// have completed already, so another admission of the key waits for
    /// that read instead of treating the key as running.
    Resolving(ServerRequestId),
    /// The key's operation is running.
    InFlight(ServerRequestId),
    Complete(Box<Receipt>, u64, Lsn),
}

pub struct OperationReceipts {
    store: Arc<ReceiptStore>,
    wal: Arc<dyn WalSink>,
    watermark: RedbCommittedWatermark,
    pending: RefCell<HashMap<Key, Entry>>,
    #[cfg(feature = "telemetry")]
    pending_receipts: Cell<usize>,
    flush_at: Cell<Option<Instant>>,
    flush_waiter: Cell<Option<Waker>>,
    room_waiters: RefCell<Vec<Waker>>,
    resolve_waiters: RefCell<Vec<Waker>>,
    #[cfg(test)]
    timer_wakeups: Cell<u64>,
    #[cfg(test)]
    flushes: Cell<u64>,
    entries: Cell<u64>,
    evictions: Cell<u64>,
}

pub enum Admission {
    New(Flight),
    Existing(Box<Receipt>),
    InFlight,
}

pub struct Flight {
    ledger: Rc<OperationReceipts>,
    key: Key,
    id: ServerRequestId,
}

impl Flight {
    /// Log the operation's receipt and hand it to the ledger's flush,
    /// returning once its WAL record is durable. The append runs as a
    /// [`ReceiptAppend`] on a task the ledger owns, so a caller that stops
    /// waiting never strands the record's watermark reservation.
    pub async fn complete(self, receipt: Receipt) {
        let Some(append) = ReceiptAppend::new(self, receipt) else {
            return;
        };
        glommio::spawn_local(append.run().in_current_span())
            .detach()
            .await;
    }
}

/// A completed operation's receipt from its WAL append until the ledger
/// holds it for the flush. Once the record is durable its LSN is reserved
/// in the shard watermark, and only the flush settles that reservation,
/// after the receipt is in the store; until then no checkpoint claims past
/// the record. The guard owns the append's reply and the operation's key,
/// and runs on its own task: the operation's caller going away neither
/// drops the reply nor frees the key. If the task ends before the reply
/// (the shard stops), the key is released and the durable record stays
/// reserved below the checkpoint frontier, so boot replay applies it.
struct ReceiptAppend {
    flight: Flight,
    receipt: Receipt,
    at: u64,
    record: WalRecord,
}

impl ReceiptAppend {
    fn new(flight: Flight, receipt: Receipt) -> Option<Self> {
        let at = unix_seconds();
        let completed = CompletedReceipt::new(
            flight.key.scope.namespace,
            flight.key.scope.space,
            flight.key.key,
            receipt,
            at,
        );
        let record = match completed.to_wal() {
            Ok(payload) => payload.wal_record(brain_ops::clock::now_unix_nanos()),
            Err(error) => {
                tracing::warn!(%error, "operation receipt could not be encoded");
                return None;
            }
        };
        Some(Self {
            flight,
            receipt: completed.into_receipt(),
            at,
            record,
        })
    }

    async fn run(self) {
        let Self {
            flight,
            receipt,
            at,
            record,
        } = self;
        let ledger = &flight.ledger;
        let lsn = match ledger.wal.append(record).await {
            Ok(lsn) => lsn,
            Err(error) => {
                tracing::warn!(%error, "operation receipt could not be appended to WAL");
                return;
            }
        };
        ledger
            .pending
            .borrow_mut()
            .insert(flight.key, Entry::Complete(Box::new(receipt), at, lsn));
        #[cfg(feature = "telemetry")]
        ledger
            .pending_receipts
            .set(ledger.pending_receipts.get() + 1);
        ledger.mark_dirty();
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        let mut pending = self.ledger.pending.borrow_mut();
        if matches!(
            pending.get(&self.key),
            Some(Entry::Resolving(id) | Entry::InFlight(id)) if *id == self.id
        ) {
            pending.remove(&self.key);
            drop(pending);
            self.ledger.wake_resolved();
            self.ledger.wake_room();
        }
    }
}

impl OperationReceipts {
    pub fn new(
        store: Arc<ReceiptStore>,
        wal: Arc<dyn WalSink>,
        watermark: RedbCommittedWatermark,
    ) -> Self {
        Self {
            entries: Cell::new(store.startup_entries()),
            store,
            wal,
            watermark,
            pending: RefCell::new(HashMap::with_capacity(ReceiptStore::BATCH_LIMIT)),
            #[cfg(feature = "telemetry")]
            pending_receipts: Cell::new(0),
            flush_at: Cell::new(None),
            flush_waiter: Cell::new(None),
            room_waiters: RefCell::new(Vec::new()),
            resolve_waiters: RefCell::new(Vec::new()),
            #[cfg(test)]
            timer_wakeups: Cell::new(0),
            #[cfg(test)]
            flushes: Cell::new(0),
            evictions: Cell::new(0),
        }
    }

    /// Admit the operation `id` under `key`: its earlier receipt when the
    /// key's operation completed, [`Admission::InFlight`] while it runs, and
    /// otherwise a new flight that holds the key until it completes or
    /// drops. A key whose flushed receipt another admission is reading is
    /// answered from that read, never as in flight.
    pub async fn admit(
        self: &Rc<Self>,
        scope: ReceiptScope,
        key: [u8; 16],
        id: ServerRequestId,
    ) -> Result<Admission, OpError> {
        let map_key = Key { scope, key };
        if let Some(known) = self.known(&map_key).await {
            return Ok(known);
        }
        if !self.room(&map_key).await {
            return Err(OpError::Overloaded("receipt batch capacity reached".into()));
        }
        if let Some(known) = self.known(&map_key).await {
            return Ok(known);
        }
        self.pending
            .borrow_mut()
            .insert(map_key, Entry::Resolving(id));
        let flight = Flight {
            ledger: Rc::clone(self),
            key: map_key,
            id,
        };
        if let Some(receipt) = self
            .lookup_disk(scope, ReceiptLookupBy::IdempotencyKey(key))
            .await?
        {
            return Ok(Admission::Existing(Box::new(receipt)));
        }
        self.pending
            .borrow_mut()
            .insert(map_key, Entry::InFlight(id));
        self.wake_resolved();
        Ok(Admission::New(flight))
    }

    /// The pending ledger's answer for `key`, once no admission is reading
    /// its flushed receipt; `None` when the pending ledger does not hold it.
    async fn known(&self, key: &Key) -> Option<Admission> {
        poll_fn(|cx| match self.pending.borrow().get(key) {
            None => Poll::Ready(None),
            Some(Entry::InFlight(_)) => Poll::Ready(Some(Admission::InFlight)),
            Some(Entry::Complete(receipt, _, _)) => {
                Poll::Ready(Some(Admission::Existing(receipt.clone())))
            }
            Some(Entry::Resolving(_)) => {
                self.resolve_waiters.borrow_mut().push(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
    }

    fn wake_resolved(&self) {
        for waiter in self.resolve_waiters.take() {
            waiter.wake();
        }
    }

    /// Wait until the pending receipts have room for `key`'s operation:
    /// writers wait while every slot is held by an operation in flight or a
    /// receipt waiting for its flush, and are refused only after
    /// [`ROOM_WAIT`]. `false` when no room came in time.
    async fn room(&self, key: &Key) -> bool {
        let deadline = Instant::now() + ROOM_WAIT;
        loop {
            {
                let pending = self.pending.borrow();
                if pending.len() < ReceiptStore::BATCH_LIMIT || pending.contains_key(key) {
                    return true;
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let freed = poll_fn(|cx| {
                if self.pending.borrow().len() < ReceiptStore::BATCH_LIMIT {
                    Poll::Ready(())
                } else {
                    self.room_waiters.borrow_mut().push(cx.waker().clone());
                    Poll::Pending
                }
            });
            futures_lite::future::or(freed, glommio::timer::sleep(deadline - now)).await;
        }
    }

    fn wake_room(&self) {
        for waiter in self.room_waiters.take() {
            waiter.wake();
        }
    }

    pub async fn lookup(
        &self,
        scope: ReceiptScope,
        by: ReceiptLookupBy,
    ) -> Result<ReceiptLookupResponse, OpError> {
        let result = {
            let pending = self.pending.borrow();
            let entry = match by {
                ReceiptLookupBy::IdempotencyKey(key) => pending.get(&Key { scope, key }),
                ReceiptLookupBy::ServerRequestId(id) => pending.iter().find_map(|(key, entry)| {
                    if key.scope != scope {
                        return None;
                    }
                    let request_id = match entry {
                        Entry::Resolving(_) => return None,
                        Entry::InFlight(request_id) => *request_id,
                        Entry::Complete(receipt, _, _) => receipt.server_request_id,
                    };
                    (id == request_id).then_some(entry)
                }),
            };
            // A key being resolved holds no operation of its own: its
            // receipt, if any, is the flushed one.
            entry.and_then(|entry| match entry {
                Entry::Resolving(_) => None,
                Entry::InFlight(_) => Some(ReceiptLookupResponse::InFlight),
                Entry::Complete(receipt, _, _) => Some(ReceiptLookupResponse::Found {
                    receipt: receipt.clone(),
                }),
            })
        };
        if let Some(result) = result {
            return Ok(result);
        }
        Ok(match self.lookup_disk(scope, by).await? {
            Some(receipt) => ReceiptLookupResponse::Found {
                receipt: Box::new(receipt),
            },
            None => ReceiptLookupResponse::NotFound,
        })
    }

    async fn lookup_disk(
        &self,
        scope: ReceiptScope,
        by: ReceiptLookupBy,
    ) -> Result<Option<Receipt>, OpError> {
        let store = self.store.clone();
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| store.lookup(scope.namespace, scope.space, by, unix_seconds()))
        })
        .await
        .map_err(|error| OpError::Internal(format!("receipt lookup: {error}")))
    }

    fn mark_dirty(&self) {
        if self.flush_at.get().is_none() {
            self.flush_at.set(Some(Instant::now() + FLUSH_WINDOW));
            if let Some(waiter) = self.flush_waiter.take() {
                waiter.wake();
            }
        }
    }

    async fn wait_for_flush(&self) {
        let deadline = poll_fn(|cx| match self.flush_at.get() {
            Some(deadline) => Poll::Ready(deadline),
            None => {
                self.flush_waiter.set(Some(cx.waker().clone()));
                Poll::Pending
            }
        })
        .await;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if !remaining.is_zero() {
            glommio::timer::sleep(remaining).await;
            #[cfg(test)]
            self.timer_wakeups.set(self.timer_wakeups.get() + 1);
        }
    }

    pub fn start_flush(self: &Rc<Self>) -> glommio::Task<()> {
        let ledger = Rc::clone(self);
        glommio::spawn_local(
            async move {
                loop {
                    ledger.wait_for_flush().await;
                    ledger.flush().await;
                }
            }
            .in_current_span(),
        )
    }

    pub fn entries(&self) -> u64 {
        self.entries.get()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions.get()
    }

    pub async fn flush(&self) {
        self.flush_at.set(None);
        drop(self.flush_waiter.take());
        let (positions, batch): (Vec<_>, Vec<_>) = {
            let pending = self.pending.borrow();
            let mut completed = Vec::new();
            for (&key, entry) in &*pending {
                if let Entry::Complete(receipt, at, lsn) = entry {
                    completed.push((*lsn, key, receipt.as_ref(), *at));
                }
            }
            // Capacity eviction must observe the same insertion order as WAL replay.
            completed.sort_unstable_by_key(|(lsn, _, _, _)| lsn.raw());
            completed
                .into_iter()
                .map(|(lsn, key, receipt, at)| {
                    let receipt = CompletedReceipt::new(
                        key.scope.namespace,
                        key.scope.space,
                        key.key,
                        receipt.clone(),
                        at,
                    );
                    ((lsn, key), receipt)
                })
                .unzip()
        };
        if batch.is_empty() {
            return;
        }
        #[cfg(test)]
        self.flushes.set(self.flushes.get() + 1);
        let store = self.store.clone();
        let span = tracing::Span::current();
        let result = brain_blocking::spawn(move || {
            span.in_scope(|| store.commit_batch(&batch, unix_seconds()))
        })
        .await;
        match result {
            Ok(summary) => {
                self.entries.set(summary.entries);
                self.evictions
                    .set(self.evictions.get().saturating_add(summary.evicted));
                let mut pending = self.pending.borrow_mut();
                #[cfg(feature = "telemetry")]
                self.pending_receipts
                    .set(self.pending_receipts.get() - positions.len());
                for (lsn, key) in positions {
                    self.watermark.commit(lsn.raw(), lsn.raw());
                    pending.remove(&key);
                }
                drop(pending);
                self.wake_room();
            }
            Err(error) => {
                tracing::warn!(%error, "receipt batch commit failed");
                self.mark_dirty();
            }
        }
    }
}

#[cfg(feature = "telemetry")]
impl brain_telemetry::MemoryFootprint for OperationReceipts {
    fn memory_bytes(&self) -> u64 {
        let table = self.pending.borrow().capacity() * std::mem::size_of::<(Key, Entry)>();
        let receipts = self.pending_receipts.get() * std::mem::size_of::<Receipt>();
        (table + receipts) as u64
    }
}

pub fn unix_seconds() -> u64 {
    match SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) {
        Ok(elapsed) => elapsed.as_secs(),
        Err(error) => {
            tracing::warn!(%error, "receipt clock precedes Unix epoch");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{future::Future, num::NonZeroU64, pin::Pin};

    use brain_ops::writer::{NoopWalSink, WalSinkError};
    use brain_storage::wal::record::WalRecord;

    use brain_protocol::receipt::ReceiptOutcome;
    use glommio::{timer, LocalExecutorBuilder};

    use super::*;

    struct ReservingWal {
        inner: NoopWalSink,
        watermark: RedbCommittedWatermark,
    }

    impl WalSink for ReservingWal {
        fn append<'a>(
            &'a self,
            record: WalRecord,
        ) -> Pin<Box<dyn Future<Output = Result<Lsn, WalSinkError>> + Send + 'a>> {
            Box::pin(async move {
                let lsn = self.inner.append(record).await?;
                self.watermark.reserve(lsn.raw(), lsn.raw());
                Ok(lsn)
            })
        }

        fn append_many<'a>(
            &'a self,
            records: Vec<WalRecord>,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<Lsn>, WalSinkError>> + Send + 'a>> {
            Box::pin(async move {
                let lsns = self.inner.append_many(records).await?;
                if let Some((first, last)) = lsns.first().zip(lsns.last()) {
                    self.watermark.reserve(first.raw(), last.raw());
                }
                Ok(lsns)
            })
        }
    }

    fn open_ledger(dir: &tempfile::TempDir) -> Rc<OperationReceipts> {
        let store = ReceiptStore::open(
            &dir.path().join("receipts.redb"),
            NonZeroU64::new(16).unwrap(),
            NonZeroU64::new(60).unwrap(),
            &Arc::default(),
        )
        .expect("open receipt store");
        let watermark = RedbCommittedWatermark::new();
        let wal = Arc::new(ReservingWal {
            inner: NoopWalSink::new(),
            watermark: watermark.clone(),
        });
        Rc::new(OperationReceipts::new(Arc::new(store), wal, watermark))
    }

    #[cfg(feature = "telemetry")]
    #[test]
    fn pending_receipt_footprint_tracks_owned_boxes() {
        use brain_telemetry::MemoryFootprint;
        let dir = tempfile::tempdir().unwrap();
        let ledger = open_ledger(&dir);
        let scope = ReceiptScope {
            namespace: [1; 16],
            space: [2; 16],
        };
        LocalExecutorBuilder::default()
            .make()
            .expect("create receipt executor")
            .run(async move {
                let id = ServerRequestId(1);
                let baseline = ledger.memory_bytes();
                let Admission::New(flight) = ledger.admit(scope, [3; 16], id).await.unwrap() else {
                    panic!("expected new receipt flight");
                };
                assert_eq!(ledger.memory_bytes(), baseline);
                flight
                    .complete(Receipt::new(1, id, ReceiptOutcome::Ok))
                    .await;
                assert_eq!(
                    ledger.memory_bytes() - baseline,
                    std::mem::size_of::<Receipt>() as u64
                );
                ledger.flush().await;
                assert_eq!(ledger.entries(), 1);
                assert_eq!(ledger.memory_bytes(), baseline);
            });
    }

    #[test]
    fn concurrent_retries_of_a_flushed_operation_both_replay_its_receipt() {
        const SCOPE: ReceiptScope = ReceiptScope {
            namespace: [1; 16],
            space: [2; 16],
        };
        const KEY: [u8; 16] = [7; 16];
        let dir = tempfile::tempdir().unwrap();
        let ledger = open_ledger(&dir);
        LocalExecutorBuilder::default()
            .make()
            .expect("create receipt executor")
            .run(async move {
                let original = ServerRequestId(1);
                let Admission::New(flight) = ledger.admit(SCOPE, KEY, original).await.unwrap()
                else {
                    panic!("expected a new flight");
                };
                flight
                    .complete(Receipt::new(1, original, ReceiptOutcome::Ok))
                    .await;
                ledger.flush().await;
                assert_eq!(ledger.entries(), 1, "the receipt is only on disk");

                let (first, second) = futures_lite::future::zip(
                    ledger.admit(SCOPE, KEY, ServerRequestId(2)),
                    ledger.admit(SCOPE, KEY, ServerRequestId(3)),
                )
                .await;
                for retry in [first, second] {
                    match retry.unwrap() {
                        Admission::Existing(receipt) => {
                            assert_eq!(receipt.server_request_id, original);
                        }
                        Admission::New(_) => panic!("a completed operation ran again"),
                        Admission::InFlight => panic!("a completed operation reported in flight"),
                    }
                }

                let Admission::New(running) = ledger
                    .admit(SCOPE, [8; 16], ServerRequestId(4))
                    .await
                    .unwrap()
                else {
                    panic!("an unseen key starts a new flight");
                };
                assert!(
                    matches!(
                        ledger.admit(SCOPE, [8; 16], ServerRequestId(5)).await,
                        Ok(Admission::InFlight)
                    ),
                    "a running operation is reported in flight"
                );
                drop(running);
            });
    }

    #[test]
    fn a_full_receipt_ledger_makes_a_writer_wait_for_room_instead_of_refusing() {
        const SCOPE: ReceiptScope = ReceiptScope {
            namespace: [1; 16],
            space: [2; 16],
        };
        let dir = tempfile::tempdir().unwrap();
        let ledger = open_ledger(&dir);
        LocalExecutorBuilder::default()
            .make()
            .expect("create receipt executor")
            .run(async move {
                let mut flights = Vec::new();
                for n in 0..ReceiptStore::BATCH_LIMIT as u64 {
                    let mut key = [0; 16];
                    key[..8].copy_from_slice(&n.to_be_bytes());
                    let Admission::New(flight) = ledger
                        .admit(SCOPE, key, ServerRequestId(u128::from(n) + 1))
                        .await
                        .unwrap()
                    else {
                        panic!("expected a new flight");
                    };
                    flights.push(flight);
                }
                let waiting = {
                    let ledger = Rc::clone(&ledger);
                    glommio::spawn_local(async move {
                        ledger
                            .admit(SCOPE, [0xff; 16], ServerRequestId(9_999))
                            .await
                    })
                };
                timer::sleep(Duration::from_millis(20)).await;
                // One operation finishing frees a slot for the waiting writer.
                drop(flights.pop());
                let admitted =
                    timer::timeout(Duration::from_secs(5), async move { Ok(waiting.await) })
                        .await
                        .expect("the writer is admitted once room frees");
                assert!(matches!(admitted, Ok(Admission::New(_))));
            });
    }

    #[test]
    fn idle_shard_does_not_wake_on_a_timer() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = open_ledger(&dir);

        LocalExecutorBuilder::default()
            .make()
            .expect("create receipt executor")
            .run(async move {
                let task = ledger.start_flush();
                timer::sleep(Duration::from_millis(200)).await;
                task.cancel().await;
                assert_eq!(ledger.flushes.get(), 0, "idle receipt flushes");
                assert_eq!(ledger.timer_wakeups.get(), 0, "idle receipt timer wake-ups");
            });
    }

    #[test]
    fn receipt_flush_batches_within_the_window() {
        const SCOPE: ReceiptScope = ReceiptScope {
            namespace: [1; 16],
            space: [2; 16],
        };
        const COUNT: u8 = 4;
        let dir = tempfile::tempdir().unwrap();
        let ledger = open_ledger(&dir);

        LocalExecutorBuilder::default()
            .make()
            .expect("create receipt executor")
            .run(async move {
                let task = ledger.start_flush();
                let mut flights = Vec::new();
                for index in 1..=COUNT {
                    let id = ServerRequestId(u128::from(index));
                    let Admission::New(flight) =
                        ledger.admit(SCOPE, [index; 16], id).await.unwrap()
                    else {
                        panic!("expected a new receipt flight");
                    };
                    flights.push((flight, Receipt::new(1, id, ReceiptOutcome::Ok)));
                }

                let before = Instant::now();
                let mut flights = flights.into_iter();
                let (first, receipt) = flights.next().unwrap();
                first.complete(receipt).await;
                let deadline = ledger.flush_at.get().expect("first receipt arms a flush");
                let after = Instant::now();
                assert!(deadline >= before + Duration::from_millis(5));
                assert!(deadline <= after + Duration::from_millis(5));
                for (flight, receipt) in flights {
                    flight.complete(receipt).await;
                    assert_eq!(ledger.flush_at.get(), Some(deadline));
                }
                assert_eq!(ledger.flushes.get(), 0);
                assert_eq!(ledger.watermark.load(), Lsn::ZERO.raw());

                timer::timeout(Duration::from_secs(2), async {
                    while ledger.entries() < u64::from(COUNT) {
                        timer::sleep(Duration::from_millis(1)).await;
                    }
                    Ok(())
                })
                .await
                .expect("receipt batch commits");
                assert_eq!(ledger.watermark.load(), u64::from(COUNT));
                assert_eq!(ledger.flushes.get(), 1);
                assert_eq!(ledger.flush_at.get(), None);
                let timer_wakeups = ledger.timer_wakeups.get();

                timer::sleep(Duration::from_millis(30)).await;
                task.cancel().await;
                assert_eq!(ledger.timer_wakeups.get(), timer_wakeups);
                assert_eq!(ledger.flushes.get(), 1);
            });

        let reopened = open_ledger(&dir);
        assert_eq!(reopened.entries(), u64::from(COUNT));
        for index in 1..=COUNT {
            let persisted = reopened
                .store
                .lookup(
                    SCOPE.namespace,
                    SCOPE.space,
                    ReceiptLookupBy::IdempotencyKey([index; 16]),
                    unix_seconds(),
                )
                .unwrap();
            assert_eq!(
                persisted,
                Some(Receipt::new(
                    1,
                    ServerRequestId(u128::from(index)),
                    ReceiptOutcome::Ok,
                )),
            );
        }
    }
}
