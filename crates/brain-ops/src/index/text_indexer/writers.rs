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
use std::sync::Arc;

use brain_index::{IndexHandle, LexicalIndexes, LexicalScope, SpaceAddress, WriterPermit};

/// Build the group-commit `IndexWriter` shared by both indexers: one writer
/// thread, on the heap [`super::writer_heap::bytes`] holds for every lexical
/// writer in this process. A caller must hold a [`WriterPermit`] before calling
/// it; the permit, not this function, bounds how many writer heaps exist.
pub fn build_indexer_writer(
    handle: &IndexHandle,
) -> Result<tantivy::IndexWriter, tantivy::TantivyError> {
    handle
        .index
        .writer_with_num_threads(1, super::writer_heap::bytes())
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
    last_used: u64,
    /// Held for as long as the writer exists; dropping it returns the slot to
    /// the pool, so a writer can never outlive its permit.
    _permit: WriterPermit,
}

pub enum Checkout<F> {
    /// The space's writer, removed from the pool. The caller must return it
    /// with `give_back` or drop it with `discard`. Boxed so the three
    /// payload-free variants don't each carry the writer's footprint.
    Ready(Box<OpenWriter<F>>),
    /// This space is quiesced for a rebuild. Its ops stay batched.
    Quiesced,
    /// Every writer permit is held and no open writer could be closed to free
    /// one. The caller leaves the batch pending and retries on its next pass.
    NoPermit,
    /// The space's index, writer, or schema fields could not be opened or
    /// resolved. The caller logs and drops this space's batch only.
    Failed(String),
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

    pub fn scope(&self) -> LexicalScope {
        self.scope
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
    pub async fn checkout<R>(&mut self, space: SpaceAddress, resolve: R) -> Checkout<F>
    where
        R: FnOnce(&IndexHandle) -> Result<F, String> + Send + 'static,
        F: Send + 'static,
    {
        if self.quiesced.contains(&space) {
            return Checkout::Quiesced;
        }
        if let Some(open) = self.open.remove(&space) {
            return Checkout::Ready(Box::new(open));
        }
        let Some(permit) = self.acquire_permit() else {
            self.indexes.writers().request_release();
            return Checkout::NoPermit;
        };
        let indexes = Arc::clone(&self.indexes);
        let scope = self.scope;
        let built = glommio::executor()
            .spawn_blocking(move || -> Result<_, String> {
                let lexical = indexes.get(space).map_err(|error| error.to_string())?;
                let handle = match scope {
                    LexicalScope::MemoryText => &lexical.memory_text,
                    LexicalScope::StatementText => &lexical.statements,
                };
                let fields = resolve(handle)?;
                let writer = build_indexer_writer(handle).map_err(|error| error.to_string())?;
                Ok((writer, fields, handle.commit_generation_counter()))
            })
            .await;
        match built {
            Ok((writer, fields, commit_gen)) => Checkout::Ready(Box::new(OpenWriter {
                writer,
                fields,
                commit_gen,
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
        let least_recent = self
            .open
            .iter()
            .min_by_key(|(_, open)| open.last_used)
            .map(|(space, _)| *space);
        if let Some(space) = least_recent {
            drop(self.open.remove(&space));
        }
        writers.try_acquire()
    }

    /// Give the pool's least recently used writer back when another indexer
    /// sharing the permit pool is waiting for a permit. A pooled writer holds
    /// no uncommitted work, so nothing is lost. An indexer with nothing pooled
    /// leaves the request for the one that holds the permits.
    pub fn release_idle(&mut self) {
        let writers = self.indexes.writers();
        if !writers.release_requested() {
            return;
        }
        let least_recent = self
            .open
            .iter()
            .min_by_key(|(_, open)| open.last_used)
            .map(|(space, _)| *space);
        if let Some(space) = least_recent {
            drop(self.open.remove(&space));
            writers.clear_release_request();
        }
    }

    pub fn give_back(&mut self, space: SpaceAddress, mut open: OpenWriter<F>) {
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
