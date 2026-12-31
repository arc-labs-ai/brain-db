//! One tenant-store space's keystore as the custody its key rotations run
//! through, for exercising the rotation apply against a store.

use std::marker::PhantomData;
use std::ops::Deref;

use brain_crypto::{
    KeystoreError, RotationCompletion, RotationId, RotationTagKeys, StagedRotation,
    WriteOnceReplica,
};

use super::KeystoreEntityKeys;
use crate::entity::rotation::{RotationTurns, SpaceKeyCustody, SpaceKeyRotationError};
use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::scope::RowScope;

impl<R: WriteOnceReplica> KeystoreEntityKeys<R> {
    /// This handle as the rotation custody of the one space it keys.
    #[must_use]
    pub fn custody(&self) -> KeystoreSpaceCustody<R, &Self> {
        KeystoreSpaceCustody::new(self)
    }
}

/// A space's keystore as the custody its key rotations run through, over
/// a borrowed or shared [`KeystoreEntityKeys`].
///
/// Its space is the one the keys were built for, so a custody of one space
/// over another space's keys cannot be built, and a record for any other
/// space is refused.
/// Each custody holds its own rotation turns.
pub struct KeystoreSpaceCustody<R: WriteOnceReplica, K> {
    keys: K,
    scope: RowScope,
    turns: RotationTurns,
    replica: PhantomData<fn() -> R>,
}

impl<R: WriteOnceReplica, K: Deref<Target = KeystoreEntityKeys<R>>> KeystoreSpaceCustody<R, K> {
    /// The custody of the space `keys` key.
    pub fn new(keys: K) -> Self {
        let scope = keys.scope;
        Self {
            keys,
            scope,
            turns: RotationTurns::default(),
            replica: PhantomData,
        }
    }
}

/// Prints shape only.
impl<R: WriteOnceReplica, K: Deref<Target = KeystoreEntityKeys<R>>> std::fmt::Debug
    for KeystoreSpaceCustody<R, K>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeystoreSpaceCustody")
            .field("keys", &*self.keys)
            .field("scope", &self.scope)
            .finish()
    }
}

impl<R, K> SpaceKeyCustody for KeystoreSpaceCustody<R, K>
where
    R: WriteOnceReplica + Send + Sync,
    K: Deref<Target = KeystoreEntityKeys<R>> + Send + Sync,
{
    fn scope(&self) -> RowScope {
        self.scope
    }

    fn turns(&self) -> &RotationTurns {
        &self.turns
    }

    fn stage(&self) -> Result<StagedRotation, KeystoreError> {
        let keys = &self.keys;
        keys.keystore
            .write()
            .stage_space_key_rotation(&keys.ring, &keys.namespace, &keys.space)
    }

    fn staged(&self) -> Option<StagedRotation> {
        let keys = &self.keys;
        keys.keystore
            .read()
            .staged_space_key_rotation(&keys.namespace, &keys.space)
    }

    fn active_generation(&self) -> Option<u32> {
        self.keys.space_key_generation()
    }

    fn tag_keys(
        &self,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationTagKeys, KeystoreError> {
        let keys = &self.keys;
        keys.keystore.read().rotation_tag_keys(
            &keys.ring,
            &keys.namespace,
            &keys.space,
            rotation,
            to_generation,
        )
    }

    /// Holds the keystore's write lock across `publish`'s durable commit
    /// and the keystore's own durable state write: every tag and key read
    /// of the space waits for both.
    fn activate(
        &self,
        rotation: RotationId,
        to_generation: u32,
        publish: &mut dyn FnMut() -> Result<(), SpaceKeyRotationError>,
    ) -> Result<RotationCompletion, SpaceKeyRotationError> {
        let keys = &self.keys;
        let mut keystore = keys.keystore.write();
        publish()?;
        Ok(keystore.complete_space_key_rotation(
            &keys.ring,
            &keys.namespace,
            &keys.space,
            rotation,
            to_generation,
        )?)
    }

    fn abandon(&self, rotation: RotationId) -> Result<bool, KeystoreError> {
        let keys = &self.keys;
        keys.keystore
            .write()
            .abandon_space_key_rotation(&keys.namespace, &keys.space, rotation)
    }

    fn drop_retired(&self) {
        let keys = &self.keys;
        keys.keystore
            .write()
            .drop_retired_space_key(&keys.namespace, &keys.space);
    }

    fn mentions(&self) -> &dyn SubjectDataKeys {
        &*self.keys
    }
}
