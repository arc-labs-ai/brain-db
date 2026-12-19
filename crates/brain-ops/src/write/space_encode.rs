//! Checked input for one ENCODE against a caller-selected space generation.

use brain_core::{MemoryId, NamespaceId, RequestId};
use brain_metadata::api_keys::KeyId;
use brain_protocol::ops::memory::ClientRequestId;
use brain_storage::{NamespaceCatalog, SpaceIdentity};

use super::{Phase, Write, WriteId};

/// Request identity for idempotency under one exact space generation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SpaceEncodeRequestKey {
    identity: SpaceIdentity,
    request_id: RequestId,
}

impl SpaceEncodeRequestKey {
    #[must_use]
    pub const fn identity(self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub const fn request_id(self) -> RequestId {
        self.request_id
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpaceEncodeIntentError {
    #[error("the system namespace cannot own a space ENCODE")]
    SystemNamespace,
    #[error("the local ENCODE namespace has no catalog address")]
    UnknownNamespace,
    #[error("the ENCODE namespace address differs from the selected space owner")]
    NamespaceMismatch,
    #[error("the ENCODE space differs from the selected space owner")]
    SpaceMismatch,
    #[error("space ENCODE requires exactly one memory upsert")]
    ExpectedMemoryUpsert,
    #[error("space ENCODE requires an allocated memory identifier")]
    InvalidMemoryId,
    #[error("the memory identifier namespace differs from the ENCODE namespace")]
    MemoryNamespaceMismatch,
    #[error("the ENCODE arena slot differs from the packed memory slot")]
    ArenaSlotMismatch,
    #[error("the ENCODE write identifier differs from the scoped request identifier")]
    WriteIdMismatch,
    #[error("space ENCODE requires the canonical request hash")]
    MissingRequestHash,
}

/// Attribution for an ENCODE issued by an authenticated caller.
#[derive(Clone)]
pub struct EncodeSource {
    client_request_id: Option<ClientRequestId>,
    key_id: KeyId,
}

impl std::fmt::Debug for EncodeSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EncodeSource")
            .finish_non_exhaustive()
    }
}

impl EncodeSource {
    #[must_use]
    pub const fn new(client_request_id: Option<ClientRequestId>, key_id: KeyId) -> Self {
        Self {
            client_request_id,
            key_id,
        }
    }

    #[must_use]
    pub const fn client_request_id(&self) -> Option<&ClientRequestId> {
        self.client_request_id.as_ref()
    }

    #[must_use]
    pub const fn key_id(&self) -> KeyId {
        self.key_id
    }
}

/// Owns a validated write and its exact request scope. The consuming owner
/// must independently hold current placement, file and key authority.
/// The write carries the accepted ingestion stamp and optional source provenance.
pub struct SpaceEncodeIntent {
    request_key: SpaceEncodeRequestKey,
    memory_id: MemoryId,
    request_hash: [u8; 32],
    write: Write,
    source: Option<EncodeSource>,
}

impl SpaceEncodeIntent {
    pub fn new(
        identity: SpaceIdentity,
        catalog: &NamespaceCatalog,
        request_id: RequestId,
        write: Write,
    ) -> Result<Self, SpaceEncodeIntentError> {
        use SpaceEncodeIntentError as Error;

        if write.namespace.is_system() {
            return Err(Error::SystemNamespace);
        }
        // Read the published shared map without constructing namespace paths.
        let namespace_address = catalog
            .snapshot()
            .get(&write.namespace)
            .map(|entry| entry.uuid)
            .ok_or(Error::UnknownNamespace)?;
        if namespace_address != identity.namespace() {
            return Err(Error::NamespaceMismatch);
        }
        if write.space_id != identity.space() {
            return Err(Error::SpaceMismatch);
        }
        let [Phase::UpsertMemory { id, arena_slot, .. }] = write.phases.as_slice() else {
            return Err(Error::ExpectedMemoryUpsert);
        };
        let memory_id = *id;
        if memory_id.version() == 0 || memory_id.reserved() != 0 {
            return Err(Error::InvalidMemoryId);
        }
        if memory_id.namespace() != write.namespace {
            return Err(Error::MemoryNamespaceMismatch);
        }
        if memory_id.slot() != *arena_slot {
            return Err(Error::ArenaSlotMismatch);
        }
        if write.write_id != WriteId::from_request(request_id, identity.space()) {
            return Err(Error::WriteIdMismatch);
        }
        let request_hash = write
            .request_hash
            .filter(|hash| *hash != [0; 32])
            .ok_or(Error::MissingRequestHash)?;
        Ok(Self {
            request_key: SpaceEncodeRequestKey {
                identity,
                request_id,
            },
            memory_id,
            request_hash,
            write,
            source: None,
        })
    }

    #[must_use]
    pub fn with_source(mut self, source: EncodeSource) -> Self {
        self.source = Some(source);
        self
    }

    #[must_use]
    pub const fn source(&self) -> Option<&EncodeSource> {
        self.source.as_ref()
    }

    #[must_use]
    pub const fn request_key(&self) -> SpaceEncodeRequestKey {
        self.request_key
    }

    #[must_use]
    pub const fn namespace(&self) -> NamespaceId {
        self.write.namespace
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    #[must_use]
    pub const fn request_hash(&self) -> &[u8; 32] {
        &self.request_hash
    }

    #[must_use]
    pub const fn write(&self) -> &Write {
        &self.write
    }

    #[must_use]
    pub fn into_parts(self) -> (SpaceEncodeRequestKey, Write) {
        (self.request_key, self.write)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
    use brain_core::time::{TimePoint, TimePrecision};
    use brain_core::{MemoryKind, Salience, SessionId, SpaceId, TrustTier, MAX_SLOT_INDEX};

    const PRIMARY: u32 = 17;
    const FOREIGN: u32 = 49;
    const REQUEST_HASH: [u8; 32] = [41; 32];

    fn with_catalog(test: impl FnOnce(&NamespaceCatalog)) {
        let root = tempfile::tempdir().unwrap();
        let catalog = NamespaceCatalog::reconcile(
            root.path(),
            &[
                (0, "brain".into()),
                (PRIMARY, "acme".into()),
                (FOREIGN, "other".into()),
            ],
        )
        .unwrap();
        test(&catalog);
    }

    fn owner(
        catalog: &NamespaceCatalog,
        namespace: u32,
        space: u8,
        generation: u8,
    ) -> SpaceIdentity {
        let paths = catalog.lookup(NamespaceId::from(namespace)).unwrap();
        SpaceIdentity::new(
            paths.uuid(),
            SpaceId::from([space; 16]),
            uuid::Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn write(identity: SpaceIdentity, namespace: u32, request: RequestId, slot: u64) -> Write {
        let source_context = SourceContext::new(
            SourceContextParts {
                created_at: Some(
                    CreatedAt::new(TimePoint::Instant(21), TimePrecision::Nanos, None).unwrap(),
                ),
                creator: None,
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: Some("en-US".into()),
                region: None,
                segments: Vec::new(),
            },
            "quarterly garden plans",
        )
        .unwrap();
        let phase = Phase::UpsertMemory {
            source_context: Some(source_context),
            id: MemoryId::pack(namespace, slot, 1),
            text: "quarterly garden plans".into(),
            vector: Some(Box::new([0.25; brain_embed::VECTOR_DIM])),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId(6),
            subject: None,
            tier: TrustTier::Observed,
            ingested_at: 22,
            arena_slot: slot,
            embedding_model_fp: [59; 16],
            content_hash: None,
            deduplicate: false,
        };
        Write::single(
            WriteId::from_request(request, identity.space()),
            identity.space(),
            phase,
        )
        .with_namespace(NamespaceId::from(namespace))
        .with_request_hash(REQUEST_HASH)
    }

    #[test]
    fn request_keys_distinguish_siblings_namespaces_and_recreated_generations() {
        with_catalog(|catalog| {
            let request = RequestId::from([31; 16]);
            let [(original, original_write), (sibling, sibling_write), (recreated, recreated_write), (foreign, foreign_write)] =
                [
                    (PRIMARY, 1, 1),
                    (PRIMARY, 2, 1),
                    (PRIMARY, 1, 2),
                    (FOREIGN, 1, 1),
                ]
                .map(|(namespace, space, generation)| {
                    let identity = owner(catalog, namespace, space, generation);
                    let intent = SpaceEncodeIntent::new(
                        identity,
                        catalog,
                        request,
                        write(identity, namespace, request, 1),
                    )
                    .unwrap();
                    assert_eq!(intent.request_key().identity(), identity);
                    assert_eq!(intent.request_key().request_id(), request);
                    (intent.request_key(), intent.write().write_id)
                });
            assert_ne!(original_write, sibling_write);
            assert_eq!(original_write, recreated_write);
            assert_eq!(original_write, foreign_write);
            assert_eq!(
                std::collections::HashSet::from([original, sibling, recreated, foreign]).len(),
                4
            );
        });
    }

    #[test]
    fn rejects_system_missing_and_foreign_catalog_owners() {
        with_catalog(|catalog| {
            let identity = owner(catalog, PRIMARY, 1, 1);
            let request = RequestId::from([31; 16]);
            for (namespace, expected) in [
                (0, SpaceEncodeIntentError::SystemNamespace),
                (99, SpaceEncodeIntentError::UnknownNamespace),
                (FOREIGN, SpaceEncodeIntentError::NamespaceMismatch),
            ] {
                let result = SpaceEncodeIntent::new(
                    identity,
                    catalog,
                    request,
                    write(identity, namespace, request, 1),
                );
                assert_eq!(result.err(), Some(expected));
            }
        });
    }

    #[test]
    fn rejects_an_alternate_space_or_request_identity() {
        with_catalog(|catalog| {
            let identity = owner(catalog, PRIMARY, 1, 1);
            let sibling = owner(catalog, PRIMARY, 2, 1);
            let request = RequestId::from([31; 16]);
            let result = SpaceEncodeIntent::new(
                identity,
                catalog,
                request,
                write(sibling, PRIMARY, request, 1),
            );
            assert_eq!(result.err(), Some(SpaceEncodeIntentError::SpaceMismatch));
            let result = SpaceEncodeIntent::new(
                identity,
                catalog,
                RequestId::from([32; 16]),
                write(identity, PRIMARY, request, 1),
            );
            assert_eq!(result.err(), Some(SpaceEncodeIntentError::WriteIdMismatch));
        });
    }

    #[test]
    fn requires_one_memory_upsert() {
        with_catalog(|catalog| {
            let identity = owner(catalog, PRIMARY, 1, 1);
            let request = RequestId::from([31; 16]);
            let mut empty = write(identity, PRIMARY, request, 1);
            empty.phases.clear();
            let mut wrong_kind = write(identity, PRIMARY, request, 1);
            wrong_kind.phases[0] = Phase::SpaceCreate {
                created_at_unix_nanos: 21,
                space_string: "test".into(),
                metadata: None,
            };
            let mut multiple = write(identity, PRIMARY, request, 1);
            multiple
                .phases
                .append(&mut write(identity, PRIMARY, request, 2).phases);
            for invalid in [empty, wrong_kind, multiple] {
                let result = SpaceEncodeIntent::new(identity, catalog, request, invalid);
                assert_eq!(
                    result.err(),
                    Some(SpaceEncodeIntentError::ExpectedMemoryUpsert)
                );
            }
        });
    }

    #[test]
    fn rejects_noncanonical_allocated_ids_and_mismatched_row_address() {
        with_catalog(|catalog| {
            let identity = owner(catalog, PRIMARY, 1, 1);
            let request = RequestId::from([31; 16]);
            let reserved = MemoryId::from_raw(MemoryId::pack(PRIMARY, 1, 1).raw() | 1);
            for (id, slot, expected) in [
                (MemoryId::NULL, 0, SpaceEncodeIntentError::InvalidMemoryId),
                (
                    MemoryId::pack(PRIMARY, 1, 0),
                    1,
                    SpaceEncodeIntentError::InvalidMemoryId,
                ),
                (reserved, 1, SpaceEncodeIntentError::InvalidMemoryId),
                (
                    MemoryId::pack(FOREIGN, 1, 1),
                    1,
                    SpaceEncodeIntentError::MemoryNamespaceMismatch,
                ),
                (
                    MemoryId::pack(PRIMARY, 1, 1),
                    2,
                    SpaceEncodeIntentError::ArenaSlotMismatch,
                ),
                (
                    MemoryId::pack(PRIMARY, 0, 1),
                    MAX_SLOT_INDEX + 1,
                    SpaceEncodeIntentError::ArenaSlotMismatch,
                ),
            ] {
                let mut invalid = write(identity, PRIMARY, request, 1);
                let Phase::UpsertMemory {
                    id: memory_id,
                    arena_slot,
                    ..
                } = &mut invalid.phases[0]
                else {
                    unreachable!();
                };
                *memory_id = id;
                *arena_slot = slot;
                let result = SpaceEncodeIntent::new(identity, catalog, request, invalid);
                assert_eq!(result.err(), Some(expected));
            }
        });
    }

    #[test]
    fn requires_the_supplied_request_hash() {
        with_catalog(|catalog| {
            let identity = owner(catalog, PRIMARY, 1, 1);
            let request = RequestId::from([31; 16]);
            for missing_hash in [None, Some([0; 32])] {
                let mut missing = write(identity, PRIMARY, request, 1);
                missing.request_hash = missing_hash;
                let result = SpaceEncodeIntent::new(identity, catalog, request, missing);
                assert_eq!(
                    result.err(),
                    Some(SpaceEncodeIntentError::MissingRequestHash)
                );
            }
        });
    }

    #[test]
    fn accepts_slot_zero_and_moves_the_original_write_buffers() {
        with_catalog(|catalog| {
            let identity = owner(catalog, PRIMARY, 1, 1);
            let request = RequestId::from([31; 16]);
            let write = write(identity, PRIMARY, request, 0);
            let [Phase::UpsertMemory {
                text,
                vector,
                source_context,
                ..
            }] = write.phases.as_slice()
            else {
                unreachable!();
            };
            let buffers = (
                text.as_ptr(),
                vector.as_deref().map(|vector| vector.as_ptr()),
            );
            let expected_source = source_context.clone();
            let intent = SpaceEncodeIntent::new(identity, catalog, request, write).unwrap();
            assert_eq!(intent.namespace(), NamespaceId::from(PRIMARY));
            assert_eq!(intent.memory_id(), MemoryId::pack(PRIMARY, 0, 1));
            assert_eq!(intent.request_hash(), &REQUEST_HASH);
            let (key, write) = intent.into_parts();
            assert_eq!(key.identity(), identity);
            assert_eq!(key.request_id(), request);
            assert_eq!(
                write.write_id,
                WriteId::from_request(request, identity.space())
            );
            assert_eq!(write.request_hash, Some(REQUEST_HASH));
            let [Phase::UpsertMemory {
                text,
                vector,
                source_context,
                ingested_at,
                arena_slot,
                ..
            }] = write.phases.as_slice()
            else {
                unreachable!();
            };
            assert_eq!(
                buffers,
                (
                    text.as_ptr(),
                    vector.as_deref().map(|vector| vector.as_ptr())
                )
            );
            assert_eq!(text, "quarterly garden plans");
            assert_eq!(source_context, &expected_source);
            assert_eq!(*ingested_at, 22);
            let created_at = source_context.as_ref().unwrap().created_at().unwrap();
            assert_eq!(created_at.value(), TimePoint::Instant(21));
            assert_eq!(*arena_slot, 0);
        });
    }
}
