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
use brain_ops::OpError;
use brain_protocol::{
    envelope::ServerRequestId,
    ops::receipt_lookup::{ReceiptLookupBy, ReceiptLookupResponse},
    receipt::Receipt,
};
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

enum Entry {
    InFlight(ServerRequestId),
    Complete(Box<Receipt>, u64),
}

pub struct OperationReceipts {
    store: Arc<ReceiptStore>,
    pending: RefCell<HashMap<Key, Entry>>,
    #[cfg(feature = "telemetry")]
    pending_receipts: Cell<usize>,
    flush_at: Cell<Option<Instant>>,
    flush_waiter: Cell<Option<Waker>>,
    room_waiters: RefCell<Vec<Waker>>,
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
    pub fn complete(self, receipt: Receipt) {
        self.ledger
            .pending
            .borrow_mut()
            .insert(self.key, Entry::Complete(Box::new(receipt), unix_seconds()));
        #[cfg(feature = "telemetry")]
        self.ledger
            .pending_receipts
            .set(self.ledger.pending_receipts.get() + 1);
        self.ledger.mark_dirty();
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        let mut pending = self.ledger.pending.borrow_mut();
        if matches!(pending.get(&self.key), Some(Entry::InFlight(id)) if *id == self.id) {
            pending.remove(&self.key);
            drop(pending);
            self.ledger.wake_room();
        }
    }
}

impl OperationReceipts {
    pub fn new(store: Arc<ReceiptStore>) -> Self {
        Self {
            entries: Cell::new(store.entries_at_open()),
            store,
            pending: RefCell::new(HashMap::with_capacity(ReceiptStore::BATCH_LIMIT)),
            #[cfg(feature = "telemetry")]
            pending_receipts: Cell::new(0),
            flush_at: Cell::new(None),
            flush_waiter: Cell::new(None),
            room_waiters: RefCell::new(Vec::new()),
            #[cfg(test)]
            timer_wakeups: Cell::new(0),
            #[cfg(test)]
            flushes: Cell::new(0),
            evictions: Cell::new(0),
        }
    }

    pub async fn admit(
        self: &Rc<Self>,
        scope: ReceiptScope,
        key: [u8; 16],
        id: ServerRequestId,
    ) -> Result<Admission, OpError> {
        let map_key = Key { scope, key };
        if let Some(entry) = self.pending.borrow().get(&map_key) {
            return Ok(match entry {
                Entry::InFlight(_) => Admission::InFlight,
                Entry::Complete(receipt, _) => Admission::Existing(receipt.clone()),
            });
        }
        if !self.room(&map_key).await {
            return Err(OpError::Overloaded("receipt batch capacity reached".into()));
        }
        if let Some(entry) = self.pending.borrow().get(&map_key) {
            return Ok(match entry {
                Entry::InFlight(_) => Admission::InFlight,
                Entry::Complete(receipt, _) => Admission::Existing(receipt.clone()),
            });
        }
        self.pending
            .borrow_mut()
            .insert(map_key, Entry::InFlight(id));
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
        Ok(Admission::New(flight))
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
                        Entry::InFlight(request_id) => *request_id,
                        Entry::Complete(receipt, _) => receipt.server_request_id,
                    };
                    (id == request_id).then_some(entry)
                }),
            };
            entry.map(|entry| match entry {
                Entry::InFlight(_) => ReceiptLookupResponse::InFlight,
                Entry::Complete(receipt, _) => ReceiptLookupResponse::Found {
                    receipt: receipt.clone(),
                },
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
        glommio::executor()
            .spawn_blocking(move || {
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
        let mut completed = Vec::new();
        let mut batch = Vec::new();
        for (&key, entry) in &*self.pending.borrow() {
            if let Entry::Complete(receipt, at) = entry {
                completed.push(key);
                batch.push(CompletedReceipt::new(
                    key.scope.namespace,
                    key.scope.space,
                    key.key,
                    receipt.as_ref().clone(),
                    *at,
                ));
            }
        }
        if batch.is_empty() {
            return;
        }
        #[cfg(test)]
        self.flushes.set(self.flushes.get() + 1);
        let store = self.store.clone();
        let span = tracing::Span::current();
        let result = glommio::executor()
            .spawn_blocking(move || span.in_scope(|| store.commit_batch(&batch, unix_seconds())))
            .await;
        match result {
            Ok(summary) => {
                self.entries.set(summary.entries);
                self.evictions
                    .set(self.evictions.get().saturating_add(summary.evicted));
                let mut pending = self.pending.borrow_mut();
                #[cfg(feature = "telemetry")]
                self.pending_receipts
                    .set(self.pending_receipts.get() - completed.len());
                for key in completed {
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

fn unix_seconds() -> u64 {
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
    use std::num::NonZeroU64;

    use brain_protocol::receipt::ReceiptOutcome;
    use glommio::{timer, LocalExecutorBuilder};

    use super::*;

    fn open_ledger(dir: &tempfile::TempDir) -> Rc<OperationReceipts> {
        let store = ReceiptStore::open(
            &dir.path().join("receipts.redb"),
            NonZeroU64::new(16).unwrap(),
            NonZeroU64::new(60).unwrap(),
        )
        .expect("open receipt store");
        Rc::new(OperationReceipts::new(Arc::new(store)))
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
                flight.complete(Receipt::new(1, id, ReceiptOutcome::Ok));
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
                first.complete(receipt);
                let deadline = ledger.flush_at.get().expect("first receipt arms a flush");
                let after = Instant::now();
                assert!(deadline >= before + Duration::from_millis(5));
                assert!(deadline <= after + Duration::from_millis(5));
                for (flight, receipt) in flights {
                    flight.complete(receipt);
                    assert_eq!(ledger.flush_at.get(), Some(deadline));
                }
                assert_eq!(ledger.flushes.get(), 0);

                timer::timeout(Duration::from_secs(2), async {
                    while ledger.entries() < u64::from(COUNT) {
                        timer::sleep(Duration::from_millis(1)).await;
                    }
                    Ok(())
                })
                .await
                .expect("receipt batch commits");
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
