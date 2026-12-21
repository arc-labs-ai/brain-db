//! SPACE_CREATE: publishing a space under its namespace custody, then
//! serving its first answer from the space's slot.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{CacheConsumer, SpaceId};
use brain_crypto::{FileReplica, GenerationKeystore, KeyRing};
use brain_metadata::{
    db::StoreAdmission, ActiveSpaceProvision, MetadataDbError, SpacePlacements,
    SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_ops::{OpError, RequestCaller};
use brain_protocol::{ExtractionMode, SpaceCreateRequest, SpaceCreateResponse};

use super::super::PublicationCache;
use super::errors::{custody_refusal, unavailable};
use super::registry::{JobClass, SlotKey};
use super::SpaceOperations;

impl SpaceOperations {
    #[cfg(test)]
    pub async fn create(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
    ) -> Result<SpaceCreateResponse, OpError> {
        self.create_admitted(caller, request, PublicationCache::fixture())
            .await
    }

    #[cfg(test)]
    pub async fn publish(
        self: &Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
    ) -> Result<(SlotKey, ActiveSpaceProvision), OpError> {
        self.publish_admitted(caller, request, PublicationCache::fixture())
            .await
    }

    /// Publish a space under its namespace custody, then answer from the
    /// space's slot, which opens the published generation as every later
    /// request does. Scope is validated before any control or custody file is
    /// opened or initialized. No resident generation is closed: a space
    /// already published answers from its slot as it stands. A space whose
    /// SPACE_DELETE is under way is refused as retryable until the delete
    /// finishes; the space can then be created again as a new generation.
    pub async fn create_admitted(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
        cache: PublicationCache,
    ) -> Result<SpaceCreateResponse, OpError> {
        let extraction = request.extraction;
        let (key, active) = self.publish_admitted(caller, request, cache).await?;
        self.answer_active_creation(key, active, Some(extraction))
            .await
    }

    /// Publish the space a SPACE_CREATE names, or find its Active
    /// generation, under its namespace custody.
    async fn publish_admitted(
        self: &Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
        cache: PublicationCache,
    ) -> Result<(SlotKey, ActiveSpaceProvision), OpError> {
        let prepared = brain_ops::dispatch::prepare_native_space_create(caller.clone(), request)?;
        let now_unix_nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(unavailable)?
            .as_nanos();
        let now_unix_nanos = u64::try_from(now_unix_nanos)
            .map_err(|_| OpError::PermanentFault("space creation clock exceeds u64".into()))?;
        let operations = Arc::clone(self);
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    operations.publish_blocking(
                        caller,
                        prepared.into_parts(),
                        now_unix_nanos,
                        cache,
                    )
                })
            })
            .await
    }

    /// Answer a SPACE_CREATE from the slot of the space `active` published.
    /// A published space the slot no longer finds was deleted since its
    /// publication, and the create is refused as retryable.
    #[cfg(test)]
    pub async fn answer_created(
        self: Arc<Self>,
        key: SlotKey,
        active: ActiveSpaceProvision,
    ) -> Result<SpaceCreateResponse, OpError> {
        self.answer_active_creation(key, active, None).await
    }

    async fn answer_active_creation(
        self: Arc<Self>,
        key: SlotKey,
        active: ActiveSpaceProvision,
        extraction: Option<ExtractionMode>,
    ) -> Result<SpaceCreateResponse, OpError> {
        let published = match self.published(key, JobClass::Foreground, None).await {
            Err(OpError::NotFound { what: "space", .. }) => return Err(space_being_deleted()),
            published => published?,
        };
        if published.placement() != active.placement()
            || published.identity() != active.placement().intent().identity()
        {
            return Err(OpError::Conflict(
                "space placement changed during native creation".into(),
            ));
        }
        let read = published.read()?;
        drop(published);
        let span = tracing::Span::current();
        let (created, row) = glommio::executor()
            .spawn_blocking(move || span.in_scope(|| read.records().read_active_creation(active)))
            .await
            .map_err(unavailable)?;
        if extraction.is_some_and(|mode| mode != row.extraction) {
            return Err(OpError::InvalidField {
                field: "extraction".into(),
                expected: None,
                actual: None,
                reason: "must match the extraction mode set at space creation".into(),
            });
        }
        Ok(SpaceCreateResponse {
            space: row.space_string,
            created,
            created_at_unix_nanos: row.created_at_unix_nanos,
            last_active_unix_nanos: row.last_active_unix_nanos,
            memory_count: row.memory_count,
            session_count: row.session_count,
        })
    }

    /// Admit the namespace and publish the space's first generation, or find
    /// its Active one. Blocking pool only.
    fn publish_blocking(
        &self,
        caller: RequestCaller,
        (namespace_name, space, label, request_id, request): (
            String,
            SpaceId,
            String,
            [u8; 16],
            SpaceCreateRequest,
        ),
        now_unix_nanos: u64,
        cache: PublicationCache,
    ) -> Result<(SlotKey, ActiveSpaceProvision), OpError> {
        if caller.namespace != namespace_name || caller.space_id != space {
            return Err(OpError::Unauthorized(
                "SPACE_CREATE effective scope changed after validation".into(),
            ));
        }
        let _publication_grant = cache
            .budget
            .reserve(
                CacheConsumer::SpacePublicationPageCaches,
                cache.bytes.get() as u64,
            )
            .map_err(StoreAdmission::from)
            .map_err(MetadataDbError::from)?;
        // SPACE_CREATE is the one operation that brings the caller's namespace
        // into existence; every other operation refuses an unknown namespace.
        let namespace = self.stores.admit_namespace(&caller.namespace)?;
        let key = SlotKey::new(namespace, space)?;
        if self.registry.is_retiring(key) {
            return Err(space_being_deleted());
        }
        let custody_cache = self.registry.custody();
        custody_cache
            .sources()
            .ok_or_else(|| unavailable("generation custody is unavailable"))?;
        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        let control = self.stores.get(namespace).map_err(OpError::from)?;

        // This is the explicit namespace-space creation boundary. A partial
        // pair is corruption and remains a refusal in SpacePlacements.
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(unavailable)?;
        placements.initialize().map_err(unavailable)?;

        let custody = custody_cache.open_or_initialize(namespace, &paths, || {
            let (existing, _) = placements
                .placement_page(None, NonZeroUsize::MIN)
                .map_err(unavailable)?
                .into_parts();
            Ok(!existing.is_empty())
        })?;

        let registration = StagedSpaceRegistration::new(
            paths.uuid(),
            space,
            request_id,
            now_unix_nanos,
            label,
            request.metadata,
        )
        .and_then(|registration| registration.with_extraction(request.extraction))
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
                cache.bytes,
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
                SpaceProvisionOutcome::Pending(_) => Err(unavailable(
                    "space publication is pending for this exact scope",
                )),
            }
        };
        let active = custody
            .write(|keystore, ring| Ok(publish(keystore, ring)))
            .map_err(custody_refusal)??;
        Ok((key, active))
    }
}

/// A SPACE_CREATE that meets the space's SPACE_DELETE waits for it to finish.
fn space_being_deleted() -> OpError {
    unavailable("this space is being deleted; retry once the delete finishes")
}
