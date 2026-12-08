//! SPACE_CREATE: publishing and admitting a space through the shard's owner.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::SpaceId;
use brain_crypto::{FileReplica, GenerationKeystore, KeyRing};
use brain_metadata::{
    SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_ops::{OpError, RequestCaller};
use brain_protocol::{SpaceCreateRequest, SpaceCreateResponse};

use super::errors::{custody_refusal, owner_busy, unavailable, use_refusal};
use super::{owner_serves, ResidentState, SpaceOperations};

impl SpaceOperations {
    /// Publish and admit a space through the same blocking owner that serves
    /// its exact generation. Scope is validated before any control or custody
    /// file is opened or initialized.
    pub async fn create(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
    ) -> Result<SpaceCreateResponse, OpError> {
        let prepared = brain_ops::dispatch::prepare_native_space_create(caller.clone(), request)?;
        let (namespace_name, space, label, request) = prepared.into_parts();
        let now_unix_nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(unavailable)?
            .as_nanos();
        let now_unix_nanos = u64::try_from(now_unix_nanos)
            .map_err(|_| OpError::PermanentFault("space creation clock exceeds u64".into()))?;
        glommio::executor()
            .spawn_blocking(move || {
                self.create_blocking(
                    caller,
                    namespace_name,
                    space,
                    label,
                    request,
                    now_unix_nanos,
                )
            })
            .await
    }

    fn create_blocking(
        &self,
        caller: RequestCaller,
        namespace_name: String,
        space: SpaceId,
        label: String,
        request: SpaceCreateRequest,
        now_unix_nanos: u64,
    ) -> Result<SpaceCreateResponse, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        owner_serves(&owner)?;
        if caller.namespace != namespace_name || caller.space_id != space {
            return Err(OpError::Unauthorized(
                "SPACE_CREATE effective scope changed after validation".into(),
            ));
        }
        // SPACE_CREATE is the one operation that brings the caller's namespace
        // into existence; every other operation refuses an unknown namespace.
        let namespace = self.stores.admit_namespace(&caller.namespace)?;
        self.custody
            .sources()
            .ok_or_else(|| unavailable("generation custody is unavailable"))?;
        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        let control = self.stores.get(namespace).map_err(unavailable)?;

        // This is the explicit namespace-space creation boundary. A partial
        // pair is corruption and remains a refusal in SpacePlacements.
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(unavailable)?;
        placements.initialize().map_err(unavailable)?;

        let previous = std::mem::replace(&mut owner.state, ResidentState::Empty);
        let custody = match previous {
            ResidentState::Ready(ready) if ready.namespace == namespace => {
                // The generation engine closes before publication can open a
                // new generation; the exact namespace custody stays owned.
                drop(ready.resident);
                ready.custody
            }
            other => {
                drop(other);
                let custody = self.custody.open_or_initialize(&paths, || {
                    let (existing, _) = placements
                        .placement_page(None, NonZeroUsize::MIN)
                        .map_err(unavailable)?
                        .into_parts();
                    Ok(!existing.is_empty())
                })?;
                self.custody.release_idle();
                custody
            }
        };

        let registration = StagedSpaceRegistration::new(
            paths.uuid(),
            space,
            request.request_id,
            now_unix_nanos,
            label,
            request.metadata,
        )
        .map_err(unavailable)?;
        let publish = |keystore: &mut GenerationKeystore<Arc<FileReplica>>,
                       ring: &KeyRing|
         -> Result<_, OpError> {
            let mut publication = SpacePublicationContinuation::new(
                &control,
                catalog,
                namespace,
                keystore,
                ring,
                NonZeroUsize::new(brain_metadata::page_cache::metadata_bytes())
                    .unwrap_or(NonZeroUsize::MIN),
                NonZeroU64::MIN,
            )
            .map_err(unavailable)?;
            match publication
                .provision_first(registration)
                .map_err(unavailable)?
            {
                SpaceProvisionOutcome::Published(receipt) => publication
                    .active_after_publication(receipt)
                    .map_err(unavailable),
                SpaceProvisionOutcome::Active(active) => Ok(active),
                SpaceProvisionOutcome::Pending(_) => Err(OpError::Overloaded(
                    "space publication is pending for this exact scope".into(),
                )),
            }
        };
        let active = custody
            .write(|keystore, ring| Ok(publish(keystore, ring)))
            .map_err(custody_refusal)??;
        // `ready_for` takes this namespace's cached custody and validates the
        // current Active placement against this boot's WAL reconciliation.
        drop(custody);
        let ready = self.ready_for(&mut owner, namespace, space)?;
        if ready.placement != active.placement()
            || ready.resident.identity() != active.placement().intent().identity()
        {
            return Err(OpError::Conflict(
                "space placement changed during native creation".into(),
            ));
        }
        let operation = ready
            .resident
            .try_acquire(ready.resident.identity())
            .map_err(use_refusal)?;
        let (created, row) = operation
            .read_active_creation(active)
            .map_err(unavailable)?;
        Ok(SpaceCreateResponse {
            space: row.space_string,
            created,
            created_at_unix_nanos: row.created_at_unix_nanos,
            last_active_unix_nanos: row.last_active_unix_nanos,
            memory_count: row.memory_count,
            session_count: row.session_count,
        })
    }
}
