//! The per-scope pool of lexical index writers.
//!
//! At most one writer per space per scope is open, and at most
//! `WriterPermits::total()` writer heaps exist in the process across both
//! scopes and every space. A space that is not being written to holds no
//! writer, so a shard with a thousand spaces allocates no more writer heap than
//! a shard with one under the same write load. Writers sitting in the pool are
//! always freshly committed. When no permit is free, the caller defers; nothing
//! is dropped and no heap is allocated past the pool. A caller that finds no
//! permit asks the pool's other holders to release an idle writer, which they
//! do on their next commit deadline.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Weak};

use brain_index::{
    IndexHandle, LexicalCipherError, LexicalIndexes, LexicalOpenError, LexicalScope, SpaceAddress,
    SpaceLexical, WriterPermit,
};

#[derive(Debug, thiserror::Error)]
pub enum CheckoutError {
    #[error(transparent)]
    CustodyUnavailable(LexicalOpenError),
    #[error(transparent)]
    Withdrawn(LexicalOpenError),
    #[error(transparent)]
    Open(LexicalOpenError),
    #[error("lexical writer admission has a different owner or scope")]
    OwnerMismatch,
    #[error("could not resolve the lexical schema: {0}")]
    Schema(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("could not open the lexical writer: {0}")]
    Writer(#[source] tantivy::TantivyError),
}

impl From<LexicalOpenError> for CheckoutError {
    fn from(error: LexicalOpenError) -> Self {
        match error {
            LexicalOpenError::Key {
                source: LexicalCipherError::Unavailable,
                ..
            } => Self::CustodyUnavailable(error),
            LexicalOpenError::Withdrawn { .. } => Self::Withdrawn(error),
            _ => Self::Open(error),
        }
    }
}

impl From<CheckoutError> for String {
    fn from(error: CheckoutError) -> Self {
        error.to_string()
    }
}

/// Build the group-commit `IndexWriter` shared by both indexers: one writer
/// thread, on the heap [`super::writer_heap::bytes`] holds for every lexical
/// writer in this process, merging under [`super::merge_policy::policy`]. The
/// caller holds a writer permit.
fn build_indexer_writer(
    indexes: &LexicalIndexes,
    space: SpaceAddress,
    scope: LexicalScope,
    lexical: &SpaceLexical,
) -> Result<tantivy::IndexWriter, CheckoutError> {
    let handle = admit_handle(indexes, space, scope, lexical)?;
    let writer = handle
        .index
        .writer_with_num_threads(1, super::writer_heap::bytes())
        .map_err(CheckoutError::Writer)?;
    writer.set_merge_policy(super::merge_policy::policy());
    Ok(writer)
}

fn scope_handle(lexical: &SpaceLexical, scope: LexicalScope) -> &IndexHandle {
    match scope {
        LexicalScope::MemoryText => &lexical.memory_text,
        LexicalScope::StatementText => &lexical.statements,
    }
}

fn admit_handle<'a>(
    indexes: &LexicalIndexes,
    space: SpaceAddress,
    scope: LexicalScope,
    lexical: &'a SpaceLexical,
) -> Result<&'a IndexHandle, CheckoutError> {
    let handle = scope_handle(lexical, scope);
    if handle.space != space || handle.scope != scope || handle.identity() != lexical.identity() {
        return Err(CheckoutError::OwnerMismatch);
    }
    let admission = indexes.dirs().admit(space, handle.identity(), scope)?;
    if admission.identity() != handle.identity() || admission.scope() != scope {
        return Err(CheckoutError::OwnerMismatch);
    }
    Ok(handle)
}

pub struct SpaceWriters<F> {
    indexes: Arc<LexicalIndexes>,
    scope: LexicalScope,
    open: HashMap<SpaceAddress, OpenWriter<F>>,
    quiesced: HashSet<SpaceAddress>,
    clock: u64,
}

pub struct OpenWriter<F> {
    pub writer: tantivy::IndexWriter,
    pub fields: F,
    pub commit_gen: Arc<AtomicU64>,
    /// The admitting bundle identifies the directory and its reload counter.
    lexical: Weak<SpaceLexical>,
    last_used: u64,
    /// Held for as long as the writer exists; dropping it returns the slot to
    /// the pool, so a writer can never outlive its permit.
    _permit: WriterPermit,
}

pub enum Checkout<F, E> {
    /// The space's writer, removed from the pool. The caller must return it
    /// with `give_back` or drop it with `discard`.
    Ready(Box<OpenWriter<F>>),
    /// This space is quiesced for a rebuild. Its ops stay batched.
    Quiesced,
    /// Every writer permit is held and no open writer could be closed to free
    /// one. The caller leaves the batch pending and retries on its next pass.
    NoPermit,
    /// The space's index, writer, or schema fields were refused.
    Failed(E),
}

impl<F> SpaceWriters<F> {
    pub fn new(indexes: Arc<LexicalIndexes>, scope: LexicalScope) -> Self {
        Self {
            indexes,
            scope,
            open: HashMap::new(),
            quiesced: HashSet::new(),
            clock: 0,
        }
    }

    pub fn indexes(&self) -> &Arc<LexicalIndexes> {
        &self.indexes
    }

    pub fn quiesce(&mut self, space: SpaceAddress) -> bool {
        let was_open = self.open.remove(&space).is_some();
        self.quiesced.insert(space);
        was_open
    }

    pub fn resume(&mut self, space: SpaceAddress) -> bool {
        self.quiesced.remove(&space)
    }

    /// Close the space's writer without committing, releasing its directory
    /// lock and its permit. Used when the space is erased, so nothing it
    /// buffered is worth keeping.
    pub fn close(&mut self, space: SpaceAddress) {
        drop(self.open.remove(&space));
    }

    /// Check out the space's writer. Opening or creating the space's index
    /// and building its writer touch the disk, so they run on the blocking
    /// pool, never on the shard's executor.
    pub async fn checkout<R, E>(&mut self, space: SpaceAddress, resolve: R) -> Checkout<F, E>
    where
        R: FnOnce(&IndexHandle) -> Result<F, E> + Send + 'static,
        F: Send + 'static,
        E: From<CheckoutError> + Send + 'static,
    {
        if self.quiesced.contains(&space) {
            return Checkout::Quiesced;
        }
        let scope = self.scope;
        if let Some(open) = self.open.remove(&space) {
            let indexes = Arc::clone(&self.indexes);
            let retained = brain_blocking::spawn(move || -> Result<_, CheckoutError> {
                let Some(previous) = open.lexical.upgrade() else {
                    return Ok(None);
                };
                let current = indexes.get_existing(space)?;
                let Some(current) = current.filter(|current| Arc::ptr_eq(current, &previous))
                else {
                    return Ok(None);
                };
                admit_handle(&indexes, space, scope, &current)?;
                Ok(Some(open))
            })
            .await;
            match retained {
                Ok(Some(open)) => return Checkout::Ready(Box::new(open)),
                Ok(None) => {}
                Err(error) => return Checkout::Failed(error.into()),
            }
        }
        let Some(permit) = self.acquire_permit() else {
            self.indexes.writers().request_release();
            return Checkout::NoPermit;
        };
        let indexes = Arc::clone(&self.indexes);
        let built = brain_blocking::spawn(move || -> Result<_, E> {
            let lexical = indexes.get(space).map_err(CheckoutError::from)?;
            let handle = scope_handle(&lexical, scope);
            let fields = resolve(handle)?;
            let writer = build_indexer_writer(&indexes, space, scope, &lexical)?;
            Ok((
                writer,
                fields,
                handle.commit_generation_counter(),
                Arc::downgrade(&lexical),
            ))
        })
        .await;
        match built {
            Ok((writer, fields, commit_gen, lexical)) => Checkout::Ready(Box::new(OpenWriter {
                writer,
                fields,
                commit_gen,
                lexical,
                last_used: self.tick(),
                _permit: permit,
            })),
            Err(message) => Checkout::Failed(message),
        }
    }

    /// A writer permit, closing the least recently used idle writer when
    /// every permit is held. `None` when no permit can be freed.
    fn acquire_permit(&mut self) -> Option<WriterPermit> {
        let writers = self.indexes.writers().clone();
        if let Some(permit) = writers.try_acquire() {
            return Some(permit);
        }
        // Closing an idle writer frees its permit. A writer in the pool holds
        // no uncommitted work, so this loses nothing.
        self.evict_idle();
        writers.try_acquire()
    }

    /// Give the pool's least recently used writer back when another indexer
    /// sharing the permit pool is waiting for a permit. A pooled writer holds
    /// no uncommitted work, so nothing is lost. An indexer with nothing pooled
    /// leaves the request for the one that holds the permits.
    pub fn release_idle(&mut self) {
        if self.indexes.writers().release_requested() && self.evict_idle() {
            self.indexes.writers().clear_release_request();
        }
    }

    fn evict_idle(&mut self) -> bool {
        let least_recent = self
            .open
            .iter()
            .min_by_key(|(_, open)| (open.lexical.strong_count() != 0, open.last_used))
            .map(|(space, _)| *space);
        least_recent
            .and_then(|space| self.open.remove(&space))
            .is_some()
    }

    /// Park a committed writer for revalidation on its next checkout.
    pub fn give_back(&mut self, space: SpaceAddress, mut open: OpenWriter<F>) {
        let Some(lexical) = open.lexical.upgrade() else {
            return;
        };
        if self.quiesced.contains(&space)
            || lexical.space != space
            || !self.indexes.owns(&lexical)
            || !Arc::ptr_eq(
                &open.commit_gen,
                &scope_handle(&lexical, self.scope).commit_generation_counter(),
            )
        {
            return;
        }
        open.last_used = self.tick();
        self.open.insert(space, open);
    }

    /// Drop a writer rather than returning it to the pool, releasing its
    /// permit. A caller whose commit failed uses this so the next pass builds
    /// a fresh writer instead of reusing one in an unknown state.
    #[allow(clippy::unused_self)]
    pub fn discard(&mut self, open: OpenWriter<F>) {
        drop(open);
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }
}

#[cfg(test)]
mod tests;
