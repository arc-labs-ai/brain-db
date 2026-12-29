//! Keyset discovery of active space placements.

use std::cell::Cell;
use std::future::Future;
use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::Bound::{Excluded, Unbounded};
use std::rc::Rc;
use std::sync::Arc;

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::{PlacementState, SpacePlacements};
use brain_ops::RealWriterHandle;
use brain_planner::executor::context::NamespaceStores;

use crate::{WorkerClock, WorkerConfig, WorkerContext, WorkerError};

#[derive(Clone, Copy)]
pub struct Cursor {
    namespace: NamespaceId,
    after: Option<SpaceId>,
}

pub struct Visit {
    resume: Cursor,
    target: Result<Option<SpaceId>, WorkerError>,
}

impl Cursor {
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
}

impl Visit {
    pub fn resume(&self) -> Cursor {
        self.resume
    }

    pub fn target(self) -> Result<Option<SpaceId>, WorkerError> {
        self.target
    }
}

pub fn discover(stores: &NamespaceStores, cursor: Option<Cursor>) -> Option<Visit> {
    let catalog = stores.catalog();
    let namespaces = catalog.snapshot();
    let (namespace, after) = match cursor {
        Some(Cursor {
            namespace,
            after: Some(after),
        }) if namespaces.contains_key(&namespace) => (namespace, Some(after)),
        previous => {
            let lower = previous.map_or(NamespaceId::SYSTEM, |cursor| cursor.namespace);
            let (&namespace, _) = namespaces.range((Excluded(lower), Unbounded)).next()?;
            (namespace, None)
        }
    };
    let mut resume = Cursor {
        namespace,
        after: None,
    };
    let target = (|| {
        let Some(paths) = catalog.lookup(namespace) else {
            return Ok(None);
        };
        match std::fs::symlink_metadata(paths.metadata_db()) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => return Err(scan_error("namespace control path is not a file")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(scan_error(error)),
        }
        let control = stores.get(namespace).map_err(scan_error)?;
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(scan_error)?;
        let (rows, next_after) = placements
            .catalog_page(after, NonZeroUsize::MIN)
            .map_err(scan_error)?
            .into_parts();
        resume.after = next_after;
        Ok(rows.into_iter().find_map(|row| {
            matches!(row.state(), PlacementState::Active(_))
                .then(|| row.intent().identity().space())
        }))
    })();
    Some(Visit { resume, target })
}

fn scan_error(error: impl std::fmt::Display) -> WorkerError {
    WorkerError::Ops(format!("placement scan: {error}"))
}

/// Owns the rotating placement cursor for one shard.
pub struct PlacementPass {
    writer: Arc<RealWriterHandle>,
    cursor: Cell<Option<Cursor>>,
    row_budget: NonZeroUsize,
    label: &'static str,
    clock: Rc<dyn WorkerClock>,
}

impl PlacementPass {
    pub fn new(
        writer: Arc<RealWriterHandle>,
        row_budget: NonZeroUsize,
        label: &'static str,
        clock: Rc<dyn WorkerClock>,
    ) -> Self {
        Self {
            writer,
            cursor: Cell::new(None),
            row_budget,
            label,
            clock,
        }
    }

    /// Visit at most `config.batch_size` placement steps within `config.max_runtime` of the
    /// pass's clock, all at one decision instant read from it. The owner handles
    /// each active space and reports the rows processed within its budget.
    /// The owner callback must acquire the exact generation's writer and hold
    /// it until its blocking transaction ends.
    pub async fn run_cycle<F, Fut>(
        &self,
        ctx: &WorkerContext,
        config: &WorkerConfig,
        mut process: F,
    ) -> Result<usize, WorkerError>
    where
        F: FnMut(NamespaceId, SpaceId, u64, NonZeroUsize) -> Fut,
        Fut: Future<Output = Result<usize, WorkerError>>,
    {
        if !config.enabled {
            return Ok(0);
        }
        let start = self.clock.monotonic_now();
        let now = self.clock.unix_nanos();
        let mut remaining = self.row_budget.get();
        for _ in 0..config.batch_size {
            let Some(budget) = NonZeroUsize::new(remaining) else {
                break;
            };
            let elapsed = self.clock.monotonic_now().saturating_duration_since(start);
            if ctx.is_shutdown() || elapsed >= config.max_runtime {
                break;
            }
            let stores = ctx.ops.executor.stores.clone();
            let cursor = self.cursor.get();
            let visit = self
                .writer
                .run_frame_reclaim_job(move || discover(&stores, cursor))
                .await
                .map_err(|error| self.error(error))?;
            let Some(visit) = visit else {
                self.cursor.set(None);
                break;
            };
            // A failed placement is retried on the next rotation.
            let resume = visit.resume();
            self.cursor.set(Some(resume));
            if let Some(space) = visit.target()? {
                let processed = process(resume.namespace(), space, now, budget).await?;
                remaining = remaining
                    .checked_sub(processed)
                    .ok_or_else(|| self.error("owner exceeded its row budget"))?;
            }
            futures_lite::future::yield_now().await;
        }
        Ok(self.row_budget.get() - remaining)
    }

    fn error(&self, error: impl std::fmt::Display) -> WorkerError {
        WorkerError::Ops(format!("{}: {error}", self.label))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::provision_placements;

    #[test]
    fn memories_history_expiry_discovers_idle_placements() {
        let root = tempfile::tempdir().unwrap();
        let stores = crate::test_support::shard_parts(root.path())
            .with_open_stores(1)
            .stores;
        let namespace = provision_placements(root.path(), &stores, [1, 2]);
        let other = stores.admit_namespace("other").unwrap();
        drop(stores.get(other).unwrap());
        assert_ne!(stores.last_open_namespace(), Some(namespace));

        let first = discover(&stores, None).unwrap();
        let first_resume = first.resume();
        assert_eq!(first_resume.namespace(), namespace);
        assert_eq!(first.target().unwrap(), Some(SpaceId::from([1; 16])));
        let second = discover(&stores, Some(first_resume)).unwrap();
        let second_resume = second.resume();
        assert_eq!(second.target().unwrap(), Some(SpaceId::from([2; 16])));
        let exhausted = discover(&stores, Some(second_resume)).unwrap();
        let exhausted_resume = exhausted.resume();
        assert_eq!(exhausted_resume.namespace(), namespace);
        assert_eq!(exhausted.target().unwrap(), None);
        let empty = discover(&stores, Some(exhausted_resume)).unwrap();
        let empty_resume = empty.resume();
        assert_eq!(empty_resume.namespace(), other);
        assert_eq!(empty.target().unwrap(), None);
        assert!(discover(&stores, Some(empty_resume)).is_none());
    }
}
