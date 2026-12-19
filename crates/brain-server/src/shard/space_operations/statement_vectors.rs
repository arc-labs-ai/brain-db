//! One statement-vector directory per shard. Each directory has its own lock.
//! Commit callbacks run on the shard blocking pool (see `stage_write` and
//! `finish_write` in space_operations.rs:868 and :913) or on the recovery
//! thread, never on the executor.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::{Arc, Weak};

use brain_core::bounds::MAX_STATEMENT_VECTORS_PER_RECORD;
use brain_core::{NamespaceId, StatementId};
use brain_metadata::statement::StatementEligibility;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::{
    ResidentStatementChanges, ResidentStatementIndexMaintainer, StatementEmbedInput,
};
use brain_planner::executor::{ResidentSpaceVectors, StatementVectorWidth};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;

use super::{SlotKey, SpaceWorkHints};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatementVectorSettings {
    width: StatementVectorWidth,
    batch_size: NonZeroUsize,
    permits: NonZeroUsize,
}

impl StatementVectorSettings {
    pub fn new(
        width: StatementVectorWidth,
        batch_size: NonZeroUsize,
        permits: NonZeroUsize,
    ) -> Option<Self> {
        (batch_size.get() <= MAX_STATEMENT_VECTORS_PER_RECORD).then_some(Self {
            width,
            batch_size,
            permits,
        })
    }

    pub fn width(&self) -> StatementVectorWidth {
        self.width
    }

    pub fn batch_size(&self) -> NonZeroUsize {
        self.batch_size
    }

    pub fn permits(&self) -> NonZeroUsize {
        self.permits
    }
}

pub struct StatementVectorWake {
    pending: Mutex<VecDeque<SlotKey>>,
    capacity: NonZeroUsize,
}

impl StatementVectorWake {
    pub fn new(capacity: NonZeroUsize) -> Self {
        Self {
            pending: Mutex::new(VecDeque::new()),
            capacity,
        }
    }

    pub fn post(&self, key: SlotKey) -> bool {
        let mut pending = self.pending.lock();
        if pending.len() == self.capacity.get() || pending.contains(&key) {
            return false;
        }
        pending.push_back(key);
        true
    }

    pub fn take(&self, limit: NonZeroUsize) -> Vec<SlotKey> {
        let mut pending = self.pending.lock();
        let count = limit.get().min(pending.len());
        pending.drain(..count).collect()
    }
}

type GenerationSets = Vec<(SpaceIdentity, Weak<ResidentSpaceVectors>)>;

pub struct StatementVectorDirectory {
    sets: Mutex<HashMap<RowScope, GenerationSets>>,
    prune_above: usize,
}

impl StatementVectorDirectory {
    pub fn new(max_resident: usize) -> Self {
        Self {
            sets: Mutex::new(HashMap::new()),
            prune_above: max_resident.max(1).saturating_mul(2),
        }
    }

    pub fn bind(
        &self,
        namespace: NamespaceId,
        identity: SpaceIdentity,
        vectors: &Arc<ResidentSpaceVectors>,
    ) {
        let scope = RowScope::new(namespace, identity.space());
        let mut sets = self.sets.lock();
        let mut count = Self::prune(&mut sets);
        let entries = sets.entry(scope).or_default();
        let weak = Arc::downgrade(vectors);
        if !entries
            .iter()
            .any(|(bound, existing)| *bound == identity && existing.ptr_eq(&weak))
        {
            entries.push((identity, weak));
            count += 1;
        }
        if count > self.prune_above {
            Self::prune(&mut sets);
        }
    }

    fn prune(sets: &mut HashMap<RowScope, GenerationSets>) -> usize {
        let mut count = 0;
        sets.retain(|_, entries| {
            entries.retain(|(_, vectors)| vectors.strong_count() != 0);
            count += entries.len();
            !entries.is_empty()
        });
        count
    }

    fn live_sets(&self, scope: RowScope) -> Vec<Arc<ResidentSpaceVectors>> {
        self.sets
            .lock()
            .get(&scope)
            .into_iter()
            .flatten()
            .filter_map(|(_, vectors)| vectors.upgrade())
            .collect()
    }
}

impl ResidentStatementIndexMaintainer for StatementVectorDirectory {
    fn committed(&self, changes: &ResidentStatementChanges) {
        match changes {
            ResidentStatementChanges::Changes(changes) => {
                let mut removals: HashMap<RowScope, Vec<StatementId>> = HashMap::new();
                for change in changes {
                    let after = change.after();
                    let Some(row) = after.or(change.before()) else {
                        continue;
                    };
                    let scope = row.scope();
                    if after.is_none_or(|after| {
                        StatementEligibility::for_embedding(after, scope).is_none()
                            || StatementEmbedInput::needs_new_vector(change.before(), after, scope)
                    }) {
                        removals
                            .entry(scope)
                            .or_default()
                            .push(StatementId::from(row.statement_id_bytes));
                    }
                }
                for (scope, ids) in removals {
                    for vectors in self.live_sets(scope) {
                        vectors.statements().remove(&ids);
                    }
                }
            }
            ResidentStatementChanges::InvalidateScopes(scopes) => {
                for &scope in scopes {
                    for vectors in self.live_sets(scope) {
                        vectors.statements().invalidate();
                    }
                }
            }
            ResidentStatementChanges::InvalidateAll => {
                let live: Vec<_> = self
                    .sets
                    .lock()
                    .values()
                    .flatten()
                    .filter_map(|(_, vectors)| vectors.upgrade())
                    .collect();
                for vectors in live {
                    vectors.statements().invalidate();
                }
            }
        }
    }
}

pub struct StatementVectorShard {
    directory: Arc<StatementVectorDirectory>,
    wake: StatementVectorWake,
    settings: StatementVectorSettings,
}

impl StatementVectorShard {
    pub fn new(
        directory: Arc<StatementVectorDirectory>,
        settings: StatementVectorSettings,
    ) -> Self {
        Self {
            directory,
            wake: StatementVectorWake::new(SpaceWorkHints::tracking_capacity()),
            settings,
        }
    }

    pub fn directory(&self) -> &Arc<StatementVectorDirectory> {
        &self.directory
    }

    pub fn wake(&self) -> &StatementVectorWake {
        &self.wake
    }

    pub fn settings(&self) -> StatementVectorSettings {
        self.settings
    }
}
