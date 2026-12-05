//! Blocking access to the generation selected by a native read.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, SpaceId};
use brain_crypto::{FileReplica, GenerationBindingId};
use brain_metadata::{select_active_space, GenerationRootKeys, PlacementState, SpacePlacement};
use brain_ops::{OpError, OpsContext, RequestCaller};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRecords, ResidentSpaceUse};
use brain_protocol::ops::memory::{RecallRequest, RecallResponseFrame};
use brain_protocol::{MemoryInspectRequest, MemoryInspectResponse};
use parking_lot::Mutex;

use super::keys::{KeystoreKeySources, NamespaceGenerationCustody};

/// One cached records engine per shard. Admission never waits on the blocking pool.
pub struct SpaceReads {
    stores: NamespaceStores,
    custody: Option<Arc<KeystoreKeySources>>,
    owner: Mutex<Option<ReadOwner>>,
}

struct ReadOwner {
    resident: ResidentSpaceRecords,
    custody: NamespaceGenerationCustody,
    namespace: NamespaceId,
    placement: SpacePlacement,
}

impl SpaceReads {
    pub fn new(stores: NamespaceStores, custody: Option<Arc<KeystoreKeySources>>) -> Self {
        Self {
            stores,
            custody,
            owner: Mutex::new(None),
        }
    }

    pub async fn inspect(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemoryInspectRequest,
    ) -> Result<MemoryInspectResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_INSPECT")?;
        require_scope(&caller)?;
        glommio::executor()
            .spawn_blocking(move || {
                self.with_resident(&caller, |resident, scope, binding| {
                    brain_ops::handlers::memory_inspect::inspect_resident(
                        MemoryId::from_raw(request.memory_id),
                        resident,
                        |subject| scope.replay_payload_key(binding, subject),
                    )
                })
            })
            .await
    }

    pub async fn close(self: Arc<Self>) {
        glommio::executor()
            .spawn_blocking(move || drop(self.owner.lock().take()))
            .await;
    }

    pub async fn recall(
        self: Arc<Self>,
        caller: RequestCaller,
        request: RecallRequest,
        ctx: &OpsContext,
    ) -> Result<RecallResponseFrame, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "RECALL")?;
        require_scope(&caller)?;
        let query =
            brain_ops::handlers::recall::ResidentRecall::prepare(request, &caller, ctx).await?;
        glommio::executor()
            .spawn_blocking(move || {
                self.with_resident(&caller, |resident, scope, binding| {
                    query.execute(resident, |subject| {
                        scope.replay_payload_key(binding, subject)
                    })
                })
            })
            .await
    }

    fn with_resident<T>(
        &self,
        caller: &RequestCaller,
        read: impl FnOnce(
            &ResidentSpaceUse,
            &GenerationRootKeys<'_, Arc<FileReplica>>,
            GenerationBindingId,
        ) -> Result<T, OpError>,
    ) -> Result<T, OpError> {
        require_scope(caller)?;
        let sources = self
            .custody
            .as_ref()
            .ok_or_else(|| unavailable("generation custody is unavailable"))?;
        let mut owner = self
            .owner
            .try_lock()
            .ok_or_else(|| OpError::Overloaded("space read owner is busy".into()))?;
        let namespace = {
            let txn = self.stores.shared().read_txn().map_err(unavailable)?;
            brain_metadata::namespace::namespace_lookup_by_name(&txn, &caller.namespace)
                .map_err(unavailable)?
                .filter(|id| !id.is_system())
                .ok_or_else(|| OpError::NotFound {
                    what: "space",
                    detail: "no active space for this authenticated scope".into(),
                })?
        };
        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        if !std::fs::symlink_metadata(paths.metadata_db())
            .map_err(unavailable)?
            .is_file()
        {
            return Err(unavailable("namespace has no existing control store"));
        }
        let control = self.stores.get(namespace).map_err(unavailable)?;
        let prior = owner.take();
        let (mut custody, resident) = match prior {
            Some(prior) if prior.namespace == namespace => {
                (prior.custody, Some((prior.resident, prior.placement)))
            }
            other => {
                drop(other);
                let custody = sources
                    .open_generation_custody_existing(&paths)
                    .map_err(unavailable)?;
                (custody, None)
            }
        };
        let (keystore, ring) = custody.parts_mut();
        // Selection reads placement and uses no creation admission credits.
        let selected = select_active_space(
            &control,
            catalog,
            namespace,
            caller.space_id,
            keystore,
            ring,
            NonZeroU64::MIN,
        )
        .map_err(unavailable)?;
        let identity = selected.identity();
        let placement = selected.placement();
        let PlacementState::Active(evidence) = placement.state() else {
            return Err(unavailable("space placement is no longer active"));
        };
        let binding =
            GenerationBindingId::from_bytes(evidence.key_binding()).map_err(unavailable)?;
        let pin = selected.pin().map_err(unavailable)?;
        let resident = match resident {
            Some((resident, previous)) if previous == placement => {
                drop(pin);
                resident
            }
            other => {
                drop(other);
                let cache = NonZeroUsize::new(brain_metadata::page_cache::metadata_bytes())
                    .unwrap_or(NonZeroUsize::MIN);
                ResidentSpaceRecords::open(pin, namespace, catalog, cache, 1)
                    .map_err(unavailable)?
            }
        };
        let use_permit = resident.try_acquire(identity).map_err(unavailable)?;
        let keys = GenerationRootKeys::new(identity, keystore, ring).map_err(unavailable)?;
        let result = read(&use_permit, &keys, binding);
        drop(use_permit);
        *owner = Some(ReadOwner {
            resident,
            custody,
            namespace,
            placement,
        });
        result
    }
}

fn require_scope(caller: &RequestCaller) -> Result<(), OpError> {
    if caller.space_id == SpaceId::NIL || caller.namespace.is_empty() {
        return Err(OpError::Unauthorized(
            "read requires an authenticated namespace and space".into(),
        ));
    }
    Ok(())
}

fn unavailable(error: impl std::fmt::Display) -> OpError {
    OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}
