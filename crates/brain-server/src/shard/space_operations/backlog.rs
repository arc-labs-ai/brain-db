//! This shard's count of memories queued for derivation in its space
//! generations.
//!
//! Each count is the queue length a generation reported after the last commit
//! its lane made to it, so an update reads one table's metadata and a read
//! reads one number. Boot rebuilds the counts from the spaces each namespace
//! control store marks as pending, which are the only spaces with queued
//! memories.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use brain_core::NamespaceId;
use brain_metadata::{work_pending_list, SpaceWork};
use brain_ops::OpError;
use brain_planner::executor::ResidentSpaceUse;
use brain_workers::workers::SpaceDerivationTarget;
use parking_lot::Mutex;

use super::registry::{JobClass, SlotKey};
use super::{unavailable, SpaceOperations};

/// The most spaces whose queue length the shard tracks. A space beyond it is
/// left out of the depth, and the backlog reports itself incomplete.
const MAX_TRACKED_SPACES: usize = 65_536;

/// Memories awaiting derivation across this shard's space generations.
/// Clones share one count.
#[derive(Clone, Default)]
pub struct SpaceDerivationBacklog(Arc<Backlog>);

#[derive(Default)]
struct Backlog {
    depth: AtomicU64,
    spaces: Mutex<TrackedSpaces>,
}

#[derive(Default)]
struct TrackedSpaces {
    queued: BTreeMap<SpaceDerivationTarget, u64>,
    unmeasured: BTreeSet<SpaceDerivationTarget>,
    unlisted_namespaces: usize,
    overflow: bool,
}

impl TrackedSpaces {
    fn complete(&self) -> bool {
        self.unmeasured.is_empty() && self.unlisted_namespaces == 0 && !self.overflow
    }
}

impl SpaceDerivationBacklog {
    /// Memories queued across every measured space.
    #[must_use]
    pub fn depth(&self) -> u64 {
        self.0.depth.load(Ordering::Acquire)
    }

    /// `false` while a pending space or namespace could not be measured, or
    /// more spaces hold queued memories than the shard tracks.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.0.spaces.lock().complete()
    }

    /// Record the queue length of the generation `operation` holds for
    /// `namespace`. A failed read leaves the space unmeasured.
    pub fn measure(&self, namespace: NamespaceId, operation: &ResidentSpaceUse) {
        let target = SpaceDerivationTarget::new(namespace, operation.identity().space());
        match operation.derivation_queue_len() {
            Ok(queued) => self.record(target, queued),
            Err(error) => {
                tracing::warn!(space = %target.space().0, %error, "space derivation queue length read failed");
                self.unmeasured(target);
            }
        }
    }

    /// Set `target`'s queue length. A length of zero stops tracking it.
    pub fn record(&self, target: SpaceDerivationTarget, queued: u64) {
        let mut spaces = self.0.spaces.lock();
        spaces.unmeasured.remove(&target);
        let previous = if queued == 0 {
            spaces.queued.remove(&target)
        } else if spaces.queued.len() < MAX_TRACKED_SPACES || spaces.queued.contains_key(&target) {
            spaces.queued.insert(target, queued)
        } else {
            spaces.overflow = true;
            return;
        };
        let previous = previous.unwrap_or(0);
        if queued >= previous {
            self.0.depth.fetch_add(queued - previous, Ordering::AcqRel);
        } else {
            self.0.depth.fetch_sub(previous - queued, Ordering::AcqRel);
        }
    }

    /// Drop a drained space, or a space that no longer exists.
    pub fn clear(&self, target: SpaceDerivationTarget) {
        self.record(target, 0);
    }

    fn unmeasured(&self, target: SpaceDerivationTarget) {
        let mut spaces = self.0.spaces.lock();
        if let Some(previous) = spaces.queued.remove(&target) {
            self.0.depth.fetch_sub(previous, Ordering::AcqRel);
        }
        spaces.unmeasured.insert(target);
    }

    fn unlisted_namespace(&self) {
        self.0.spaces.lock().unlisted_namespaces += 1;
    }
}

impl SpaceOperations {
    /// Count this shard's queued derivations in `backlog`, which its
    /// operator surfaces read.
    #[must_use]
    pub fn with_derivation_backlog(mut self, backlog: SpaceDerivationBacklog) -> Self {
        self.derivation_backlog = backlog;
        self
    }

    /// The shard's space derivation backlog, shared with its readers.
    #[must_use]
    pub fn derivation_backlog(&self) -> &SpaceDerivationBacklog {
        &self.derivation_backlog
    }

    /// Count every pending space's queued memories once, at boot, before the
    /// shard serves. Work is one queue-length read per space a namespace
    /// control store marks as pending, each through the space's slot. A
    /// space that no longer exists counts nothing; one that cannot be read
    /// leaves the backlog incomplete.
    pub async fn rebuild_derivation_backlog(self: &Arc<Self>) {
        let operations = Arc::clone(self);
        let marked = glommio::executor()
            .spawn_blocking(move || operations.marked_derivation_spaces())
            .await;
        for key in marked {
            let target = SpaceDerivationTarget::new(key.namespace(), key.space());
            let measured = match self.published(key, JobClass::Background, None).await {
                Ok(published) => {
                    let read = published.read();
                    drop(published);
                    glommio::executor()
                        .spawn_blocking(move || {
                            read?.records().derivation_queue_len().map_err(unavailable)
                        })
                        .await
                }
                Err(error) => Err(error),
            };
            match measured {
                Ok(queued) => self.derivation_backlog.record(target, queued),
                Err(OpError::NotFound { .. }) => self.derivation_backlog.clear(target),
                Err(error) => {
                    tracing::warn!(namespace = key.namespace().raw(), space = %key.space().0, %error, "space derivation backlog could not be measured");
                    self.derivation_backlog.unmeasured(target);
                }
            }
        }
        tracing::debug!(
            depth = self.derivation_backlog.depth(),
            complete = self.derivation_backlog.complete(),
            "space derivation backlog rebuilt"
        );
    }

    /// Every space a namespace control store marks as awaiting derivation.
    /// A namespace whose marks cannot be listed leaves the backlog
    /// incomplete. Blocking pool only.
    fn marked_derivation_spaces(&self) -> Vec<SlotKey> {
        let catalog = self.stores.catalog();
        let mut marked = Vec::new();
        for namespace in catalog.snapshot().keys().copied() {
            if namespace.is_system() {
                continue;
            }
            let Some(paths) = catalog.lookup(namespace) else {
                continue;
            };
            if !paths.metadata_db().is_file() {
                continue;
            }
            let listed = self
                .stores
                .get(namespace)
                .map_err(unavailable)
                .and_then(|control| {
                    let txn = control.read_txn().map_err(unavailable)?;
                    work_pending_list(&txn, Some(SpaceWork::Derivation), None, usize::MAX)
                        .map_err(unavailable)
                })
                .and_then(|rows| {
                    rows.into_iter()
                        .map(|(space, _)| SlotKey::new(namespace, space))
                        .collect::<Result<Vec<_>, _>>()
                });
            match listed {
                Ok(keys) => marked.extend(keys),
                Err(error) => {
                    tracing::warn!(namespace = namespace.raw(), %error, "pending derivation spaces could not be listed");
                    self.derivation_backlog.unlisted_namespace();
                }
            }
        }
        marked
    }
}

#[cfg(test)]
mod tests {
    use brain_core::SpaceId;

    use super::*;

    fn target(byte: u8) -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(7u32), SpaceId::from([byte; 16]))
    }

    #[test]
    fn space_derivation_backlog_sums_the_last_length_of_each_space() {
        let backlog = SpaceDerivationBacklog::default();
        backlog.record(target(1), 2);
        backlog.record(target(2), 3);
        assert_eq!(backlog.depth(), 5);
        backlog.record(target(1), 1);
        assert_eq!(backlog.depth(), 4);
        backlog.record(target(2), 3);
        assert_eq!(backlog.depth(), 4);
        backlog.clear(target(2));
        assert_eq!(backlog.depth(), 1);
        backlog.clear(target(9));
        assert_eq!(backlog.depth(), 1);
        assert!(backlog.complete());
    }

    #[test]
    fn space_derivation_backlog_is_incomplete_until_an_unmeasured_space_is_read() {
        let backlog = SpaceDerivationBacklog::default();
        backlog.record(target(1), 4);
        backlog.unmeasured(target(1));
        assert_eq!(backlog.depth(), 0);
        assert!(!backlog.complete());
        backlog.record(target(1), 2);
        assert_eq!(backlog.depth(), 2);
        assert!(backlog.complete());
    }
}
