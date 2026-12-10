use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
    sync::Arc,
    time::{Duration, SystemTime},
};

use brain_metadata::receipt_store::{CompletedReceipt, ReceiptStore};
use brain_ops::OpError;
use brain_protocol::{
    envelope::ServerRequestId,
    ops::receipt_lookup::{ReceiptLookupBy, ReceiptLookupResponse},
    receipt::Receipt,
};
use tracing::Instrument;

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
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        let mut pending = self.ledger.pending.borrow_mut();
        if matches!(pending.get(&self.key), Some(Entry::InFlight(id)) if *id == self.id) {
            pending.remove(&self.key);
        }
    }
}

impl OperationReceipts {
    pub fn new(store: Arc<ReceiptStore>) -> Self {
        Self {
            entries: Cell::new(store.entries_at_open()),
            store,
            pending: RefCell::new(HashMap::with_capacity(ReceiptStore::BATCH_LIMIT)),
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
        if self.pending.borrow().len() == ReceiptStore::BATCH_LIMIT {
            return Err(OpError::Overloaded("receipt batch capacity reached".into()));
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

    pub fn start_flush(self: &Rc<Self>) -> glommio::Task<()> {
        let ledger = Rc::clone(self);
        glommio::spawn_local(
            async move {
                loop {
                    glommio::timer::sleep(Duration::from_millis(5)).await;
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
                for key in completed {
                    pending.remove(&key);
                }
            }
            Err(error) => tracing::warn!(%error, "receipt batch commit failed"),
        }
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
