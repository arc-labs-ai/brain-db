//! Explicit generation custody. Proofs are authenticated observations,
//! not lifecycle leases or exported plaintext keys.

use crate::{
    Collected, CryptoError, Destroyed, GenerationRootProof, KeyId, KeyRing, Keystore,
    KeystoreError, LogSigner, LogVerifier, NameTagMacKey, PurgeReleased, Purged,
    RotationCompletion, RotationId, RotationTagKeys, StagedRotation, Tombstone, WriteOnceReplica,
};
use aws_lc_rs::rand::fill;
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum GenerationInputError {
    #[error("generation owner names must contain canonical nonnil UUIDs")]
    InvalidNames,
    #[error("generation binding ID is zero")]
    ZeroBinding,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GenerationBindingId([u8; 16]);

impl GenerationBindingId {
    pub fn from_bytes(bytes: [u8; 16]) -> Result<Self, GenerationInputError> {
        if bytes == [0; 16] {
            Err(GenerationInputError::ZeroBinding)
        } else {
            Ok(Self(bytes))
        }
    }
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
    pub fn generate() -> Result<Self, CryptoError> {
        let mut bytes = [0; 16];
        fill(&mut bytes).map_err(|_| CryptoError::SealFailed)?;
        Self::from_bytes(bytes).map_err(|_| CryptoError::SealFailed)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationKeyNames {
    namespace: String,
    space: String,
}

impl GenerationKeyNames {
    pub fn new(namespace: &str, space: &str) -> Result<Self, GenerationInputError> {
        let owner = space
            .strip_prefix("space/")
            .and_then(|value| value.split_once('/'));
        if !canonical_uuid(namespace)
            || !owner.is_some_and(|(space, generation)| {
                canonical_uuid(space) && canonical_uuid(generation)
            })
        {
            return Err(GenerationInputError::InvalidNames);
        }
        Ok(Self {
            namespace: namespace.to_owned(),
            space: space.to_owned(),
        })
    }
    pub fn namespace(&self) -> &str {
        &self.namespace
    }
    pub fn space(&self) -> &str {
        &self.space
    }
}

fn canonical_uuid(value: &str) -> bool {
    value.len() == 36
        && value != "00000000-0000-0000-0000-000000000000"
        && value.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
            }
        })
}

#[derive(Debug)]
pub enum GenerationProbe {
    Live(GenerationRootProof),
    Absent,
    Destroyed(Tombstone),
}

/// What erasing one subject from one generation destroyed: the subject's
/// payload data key and every row-key wrapping the subject held beneath it,
/// each with its own replicated destruction record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubjectPayloadDestroyed {
    data_key: Destroyed,
    wrappings: Vec<Destroyed>,
}

impl SubjectPayloadDestroyed {
    /// The subject data key's destruction. `key_was_live` is false when the
    /// subject was already erased or never held a key in this generation.
    #[must_use]
    pub fn data_key(&self) -> &Destroyed {
        &self.data_key
    }
    /// The destructions of the wrappings still present beneath the data key,
    /// in key-id order. Empty once a previous erasure of the subject finished.
    #[must_use]
    pub fn wrappings(&self) -> &[Destroyed] {
        &self.wrappings
    }
}

#[derive(Debug)]
pub struct GenerationKeystore<R: WriteOnceReplica> {
    owner: Keystore<R>,
}

impl<R: WriteOnceReplica> GenerationKeystore<R> {
    pub fn create(path: &Path, replica: R, verifier: LogVerifier) -> Result<Self, KeystoreError> {
        Ok(Self {
            owner: Keystore::create_generation(path, replica, verifier)?,
        })
    }
    pub fn open_existing(
        path: &Path,
        replica: R,
        verifier: LogVerifier,
    ) -> Result<Self, KeystoreError> {
        Ok(Self {
            owner: Keystore::open_existing_generation(path, replica, verifier)?,
        })
    }
    pub fn mint_root(
        &mut self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
    ) -> Result<GenerationRootProof, KeystoreError> {
        self.owner.mint_generation_root(ring, names)
    }
    /// Reservation reconciliation discovers only the exact existing root.
    pub fn lookup_existing(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
    ) -> Result<GenerationProbe, KeystoreError> {
        self.owner.probe_generation_root(ring, names, None)
    }
    /// Activation additionally matches its persisted nonsecret binding ID.
    pub fn probe_exact(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
    ) -> Result<GenerationProbe, KeystoreError> {
        self.owner.probe_generation_root(ring, names, Some(binding))
    }

    /// Load one existing key using the admitted binding. The caller retains
    /// exclusive custody from root authentication through payload use.
    pub fn payload_ring(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<KeyRing, KeystoreError> {
        let material = self
            .owner
            .unwrap_generation_payload(ring, names, binding, subject)?;
        Ok(KeyRing::new(0, &material)?)
    }
    /// Admit a durable payload key after authenticating this exact root binding.
    pub fn admit_payload_ring(
        &mut self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<KeyRing, KeystoreError> {
        let material = self
            .owner
            .admit_generation_payload(ring, names, binding, subject)?;
        Ok(KeyRing::new(0, &material)?)
    }

    /// The generation the root is on, after proving this exact root binding.
    /// A root is minted on generation 1 and each completed rotation advances
    /// it by one.
    ///
    /// # Errors
    /// [`KeystoreError::UnknownSpaceKey`] when the generation has no root,
    /// [`KeystoreError::SpaceKeyDestroyed`] after a purge, and
    /// [`KeystoreError::GenerationBindingMismatch`] for another binding.
    pub fn root_generation(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
    ) -> Result<u32, KeystoreError> {
        Ok(self.live_root(ring, names, binding)?.rotation())
    }

    /// The name-tag MAC key of root generation `generation`, after proving
    /// this exact root binding: the active generation, a staged one, or the
    /// generation the last activation retired. Every tag dies with the root,
    /// and no two roots or root generations share a tag key.
    ///
    /// # Errors
    /// [`KeystoreError::UnknownSpaceKey`] when the generation has no root,
    /// [`KeystoreError::SpaceKeyDestroyed`] after a purge,
    /// [`KeystoreError::GenerationBindingMismatch`] for another binding, and
    /// [`KeystoreError::TagGenerationUnavailable`] for a root generation
    /// custody no longer serves.
    pub fn name_tag_mac_key(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        generation: u32,
    ) -> Result<NameTagMacKey, KeystoreError> {
        self.live_root(ring, names, binding)?;
        self.owner
            .name_tag_mac_key_at(ring, names.namespace(), names.space(), generation)
    }

    fn live_root(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
    ) -> Result<GenerationRootProof, KeystoreError> {
        let key_id = KeyId::space_key(names.namespace(), names.space());
        match self
            .owner
            .probe_generation_root(ring, names, Some(binding))?
        {
            GenerationProbe::Live(proof) => Ok(proof),
            GenerationProbe::Absent => Err(KeystoreError::UnknownSpaceKey { key_id }),
            GenerationProbe::Destroyed(tombstone) => Err(KeystoreError::SpaceKeyDestroyed {
                key_id,
                seq: tombstone.seq,
            }),
        }
    }

    /// The root's staged rotation, if one is not complete.
    #[must_use]
    pub fn staged_root_rotation(&self, names: &GenerationKeyNames) -> Option<StagedRotation> {
        self.owner
            .staged_space_key_rotation(names.namespace(), names.space())
    }

    /// Whether any root this custody holds has a staged rotation.
    #[must_use]
    pub fn holds_staged_rotation(&self) -> bool {
        self.owner.holds_staged_rotation()
    }

    /// Stop serving the root generation the last activation retired.
    pub fn drop_retired_root(&mut self, names: &GenerationKeyNames) {
        self.owner
            .drop_retired_space_key(names.namespace(), names.space());
    }

    /// Stage the root's next rotation; see [`Keystore::stage_space_key_rotation`].
    pub fn stage_root_rotation(
        &mut self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
    ) -> Result<StagedRotation, KeystoreError> {
        self.owner
            .stage_space_key_rotation(ring, names.namespace(), names.space())
    }

    /// The staged rotation's tag keys; see [`Keystore::rotation_tag_keys`].
    pub fn root_rotation_tag_keys(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationTagKeys, KeystoreError> {
        self.owner.rotation_tag_keys(
            ring,
            names.namespace(),
            names.space(),
            rotation,
            to_generation,
        )
    }

    /// Activate a staged rotation; see [`Keystore::complete_space_key_rotation`].
    pub fn complete_root_rotation(
        &mut self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationCompletion, KeystoreError> {
        self.owner.complete_space_key_rotation(
            ring,
            names.namespace(),
            names.space(),
            rotation,
            to_generation,
        )
    }

    /// Drop a staged rotation; see [`Keystore::abandon_space_key_rotation`].
    pub fn abandon_root_rotation(
        &mut self,
        names: &GenerationKeyNames,
        rotation: RotationId,
    ) -> Result<bool, KeystoreError> {
        self.owner
            .abandon_space_key_rotation(names.namespace(), names.space(), rotation)
    }
    pub fn destroy_root(
        &mut self,
        signer: &LogSigner,
        names: &GenerationKeyNames,
        at: u64,
    ) -> Result<Purged, KeystoreError> {
        self.owner
            .destroy_space_key(signer, names.namespace(), names.space(), at)
    }

    /// Drop the unopenable slots beneath a destroyed generation root once the
    /// generation's files are released. The root's tombstone and its signed
    /// record stay, so the retirement remains provable and the root name can
    /// never be minted again. A repeat collects nothing and succeeds.
    ///
    /// # Errors
    /// [`KeystoreError::SpaceKeyLive`] while the root is live,
    /// [`KeystoreError::UnknownSpaceKey`] when the generation never had a
    /// root, and [`KeystoreError::CollectionRefused`] when `released` cannot
    /// certify that the generation's storage is gone.
    pub fn collect_retired_root(
        &mut self,
        names: &GenerationKeyNames,
        released: &impl PurgeReleased,
    ) -> Result<Collected, KeystoreError> {
        self.owner
            .collect_purged_space(names.namespace(), names.space(), released)
    }

    /// Erase `subject` from one live generation: destroy its payload data key,
    /// then every row-key wrapping beneath that key, each with a signed,
    /// replicated record. The root, the space-level payload key and every
    /// other subject stay live. A destroyed data key refuses later admission
    /// of the subject in this generation. A rerun after an interruption
    /// destroys the wrappings that remain and records nothing twice.
    ///
    /// # Errors
    /// [`KeystoreError::UnknownSpaceKey`] when the generation has no root,
    /// [`KeystoreError::SpaceKeyDestroyed`] after the generation retired,
    /// [`KeystoreError::GenerationBindingMismatch`] for another binding, and
    /// the errors of [`Keystore::destroy_data_key`].
    pub fn destroy_subject_payload(
        &mut self,
        ring: &KeyRing,
        signer: &LogSigner,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: &str,
        at: u64,
    ) -> Result<SubjectPayloadDestroyed, KeystoreError> {
        let root = KeyId::space_key(names.namespace(), names.space());
        match self
            .owner
            .probe_generation_root(ring, names, Some(binding))?
        {
            GenerationProbe::Live(_) => {}
            GenerationProbe::Absent => return Err(KeystoreError::UnknownSpaceKey { key_id: root }),
            GenerationProbe::Destroyed(tombstone) => {
                return Err(KeystoreError::SpaceKeyDestroyed {
                    key_id: root,
                    seq: tombstone.seq,
                })
            }
        }
        let key_id = KeyId::subject_data_key(names.namespace(), names.space(), subject);
        let data_key = self.owner.destroy_data_key(signer, key_id, at)?;
        let wrappings = self
            .owner
            .wrappings_beneath(key_id)
            .into_iter()
            .map(|wrapping| self.owner.destroy_data_key(signer, wrapping, at))
            .collect::<Result<_, _>>()?;
        Ok(SubjectPayloadDestroyed {
            data_key,
            wrappings,
        })
    }
}

/// Opens keys that already exist under one admitted generation root. A reader
/// never mints, admits, rotates or destroys a key, so it needs no exclusive
/// custody; each result is checked against the exact root binding.
pub trait GenerationKeyReader {
    /// The existing payload key of `subject`, or the space-wide key for `None`.
    fn payload_ring(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<KeyRing, KeystoreError>;

    /// The generation the root is on; proves the root live under `binding`.
    fn root_generation(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
    ) -> Result<u32, KeystoreError>;

    /// The name-tag MAC key of root generation `generation`.
    fn name_tag_mac_key(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        generation: u32,
    ) -> Result<NameTagMacKey, KeystoreError>;
}

impl<R: WriteOnceReplica> GenerationKeyReader for GenerationKeystore<R> {
    fn payload_ring(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<KeyRing, KeystoreError> {
        GenerationKeystore::payload_ring(self, ring, names, binding, subject)
    }

    fn root_generation(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
    ) -> Result<u32, KeystoreError> {
        GenerationKeystore::root_generation(self, ring, names, binding)
    }

    fn name_tag_mac_key(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        generation: u32,
    ) -> Result<NameTagMacKey, KeystoreError> {
        GenerationKeystore::name_tag_mac_key(self, ring, names, binding, generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        generate_kek, Confirmation, KeyId, KeyPersistenceError, MemoryReplica, ReplicaError,
        SignedRecord,
    };
    use std::fs;
    use std::sync::Arc;

    const NS: &str = "11111111-1111-1111-1111-111111111111";
    const SPACE: &str = "22222222-2222-2222-2222-222222222222";
    const GEN: &str = "33333333-3333-3333-3333-333333333333";

    fn names(namespace: &str, generation: &str) -> GenerationKeyNames {
        GenerationKeyNames::new(namespace, &format!("space/{SPACE}/{generation}")).unwrap()
    }
    struct Fixture {
        dir: tempfile::TempDir,
        ring: KeyRing,
        signer: LogSigner,
        replica: Arc<MemoryReplica>,
    }
    impl Fixture {
        fn new() -> Self {
            Self {
                dir: tempfile::tempdir().unwrap(),
                ring: KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap(),
                signer: LogSigner::generate().unwrap(),
                replica: Arc::new(MemoryReplica::new()),
            }
        }
        fn path(&self) -> std::path::PathBuf {
            self.dir.path().join("custody")
        }
        fn create(&self) -> GenerationKeystore<Arc<MemoryReplica>> {
            GenerationKeystore::create(
                &self.path(),
                Arc::clone(&self.replica),
                self.signer.verifier(),
            )
            .unwrap()
        }
        fn reopen(&self) -> Result<GenerationKeystore<Arc<MemoryReplica>>, KeystoreError> {
            GenerationKeystore::open_existing(
                &self.path(),
                Arc::clone(&self.replica),
                self.signer.verifier(),
            )
        }
    }
    #[test]
    fn generation_payload_admission_reuses_keys_across_reopen_and_isolates_subjects() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let sibling = names(NS, "66666666-6666-6666-6666-666666666666");
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let other = owner.mint_root(&f.ring, &sibling).unwrap();
        let binding = crate::Binding::row(NS, "memory", "text");
        for subject in [None, Some("subject-a")] {
            assert!(owner
                .payload_ring(&f.ring, &target, proof.binding(), subject)
                .is_err());
            let first = owner
                .admit_payload_ring(&f.ring, &target, proof.binding(), subject)
                .unwrap();
            let sealed = first.seal(b"payload", binding).unwrap();
            let repeat = owner
                .admit_payload_ring(&f.ring, &target, proof.binding(), subject)
                .unwrap();
            assert_eq!(
                repeat.open(&sealed, binding).unwrap().as_slice(),
                b"payload"
            );
            let foreign = owner
                .admit_payload_ring(&f.ring, &sibling, other.binding(), subject)
                .unwrap();
            assert!(foreign.open(&sealed, binding).is_err());
            let different_subject = owner
                .admit_payload_ring(&f.ring, &target, proof.binding(), Some("subject-b"))
                .unwrap();
            assert!(different_subject.open(&sealed, binding).is_err());
            drop(owner);
            owner = f.reopen().unwrap();
            let reopened = owner
                .payload_ring(&f.ring, &target, proof.binding(), subject)
                .unwrap();
            assert_eq!(
                reopened.open(&sealed, binding).unwrap().as_slice(),
                b"payload"
            );
        }
    }

    #[test]
    fn generation_payload_admission_refuses_foreign_missing_and_destroyed_roots_without_writes() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let missing = names(NS, "66666666-6666-6666-6666-666666666666");
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let before = fs::read(f.path()).unwrap();
        assert!(owner
            .admit_payload_ring(
                &f.ring,
                &target,
                GenerationBindingId::from_bytes([7; 16]).unwrap(),
                None
            )
            .is_err());
        assert!(owner
            .admit_payload_ring(&f.ring, &missing, proof.binding(), None)
            .is_err());
        assert_eq!(fs::read(f.path()).unwrap(), before);
        owner.destroy_root(&f.signer, &target, 1).unwrap();
        let before = fs::read(f.path()).unwrap();
        assert!(owner
            .admit_payload_ring(&f.ring, &target, proof.binding(), None)
            .is_err());
        assert_eq!(fs::read(f.path()).unwrap(), before);
    }

    #[test]
    fn generation_payload_admission_preserves_subject_tombstone() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        owner
            .admit_payload_ring(&f.ring, &target, proof.binding(), Some("subject"))
            .unwrap();
        drop(owner);
        let mut custody = Keystore::open_existing_generation(
            &f.path(),
            Arc::clone(&f.replica),
            f.signer.verifier(),
        )
        .unwrap();
        let key = KeyId::subject_data_key(target.namespace(), target.space(), "subject");
        custody.destroy_data_key(&f.signer, key, 1).unwrap();
        drop(custody);
        let mut owner = f.reopen().unwrap();
        let before = fs::read(f.path()).unwrap();
        assert!(matches!(
            owner.admit_payload_ring(&f.ring, &target, proof.binding(), Some("subject")),
            Err(KeystoreError::KeyDestroyed { .. })
        ));
        assert_eq!(fs::read(f.path()).unwrap(), before);
        owner
            .admit_payload_ring(&f.ring, &target, proof.binding(), None)
            .unwrap();
    }

    #[test]
    fn generation_payload_admission_refuses_unreconciled_custody() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        fs::write(f.path().with_extension("tmp"), b"uncertain").unwrap();
        let before = fs::read(f.path()).unwrap();
        assert!(matches!(
            owner.admit_payload_ring(&f.ring, &target, proof.binding(), None),
            Err(KeystoreError::GenerationUnreconciled)
        ));
        assert_eq!(fs::read(f.path()).unwrap(), before);
    }

    fn live(probe: GenerationProbe) -> GenerationRootProof {
        match probe {
            GenerationProbe::Live(proof) => proof,
            _ => panic!("expected verified root"),
        }
    }

    #[test]
    fn checked_names_and_binding_ids_refuse_noncanonical_or_nil_inputs() {
        assert!(GenerationBindingId::from_bytes([0; 16]).is_err());
        assert_eq!(
            GenerationBindingId::from_bytes([1; 16]).unwrap().as_bytes(),
            &[1; 16]
        );
        for namespace in [
            "1",
            "entity-graph",
            "00000000-0000-0000-0000-000000000000",
            "AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA",
        ] {
            assert!(GenerationKeyNames::new(namespace, &format!("space/{SPACE}/{GEN}")).is_err());
        }
        for space in [
            SPACE.to_owned(),
            format!("space/{SPACE}/{GEN}/extra"),
            format!("space/{SPACE}/00000000-0000-0000-0000-000000000000"),
            "space/../foreign".into(),
        ] {
            assert!(GenerationKeyNames::new(NS, &space).is_err());
        }
    }

    #[test]
    fn exact_authenticated_root_reopens_with_identical_binding_and_bytes() {
        let f = Fixture::new();
        let names = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &names).unwrap();
        let binding = proof.binding();
        let key_id = proof.key_id();
        assert_eq!(proof.names(), &names);
        assert_eq!(proof.rotation(), 1);
        let bytes = fs::read(f.path()).unwrap();
        drop(owner);
        let mut reopened = f.reopen().unwrap();
        let checked = live(reopened.probe_exact(&f.ring, &names, binding).unwrap());
        assert_eq!(checked.binding(), binding);
        assert_eq!(checked.key_id(), key_id);
        assert!(matches!(
            reopened.mint_root(&f.ring, &names),
            Err(KeystoreError::SpaceKeyExists { .. })
        ));
        assert_eq!(fs::read(f.path()).unwrap(), bytes);
    }

    #[test]
    fn namespace_incarnation_binding_and_wrong_kek_never_fall_back() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        for foreign in [
            names("44444444-4444-4444-4444-444444444444", GEN),
            names(NS, "55555555-5555-5555-5555-555555555555"),
        ] {
            assert!(matches!(
                owner
                    .probe_exact(&f.ring, &foreign, proof.binding())
                    .unwrap(),
                GenerationProbe::Absent
            ));
        }
        assert!(matches!(
            owner.probe_exact(
                &f.ring,
                &target,
                GenerationBindingId::from_bytes([99; 16]).unwrap()
            ),
            Err(KeystoreError::GenerationBindingMismatch)
        ));
        let wrong = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        assert!(matches!(
            owner.lookup_existing(&wrong, &target),
            Err(KeystoreError::Crypto(_))
        ));
        assert_eq!(
            live(owner.lookup_existing(&f.ring, &target).unwrap()).binding(),
            proof.binding()
        );
    }

    #[test]
    fn name_tag_key_is_per_generation_and_stable_across_reopen() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let sibling = names(NS, "66666666-6666-6666-6666-666666666666");
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let other = owner.mint_root(&f.ring, &sibling).unwrap();
        let first = owner
            .name_tag_mac_key(&f.ring, &target, proof.binding(), 1)
            .unwrap();
        let foreign = owner
            .name_tag_mac_key(&f.ring, &sibling, other.binding(), 1)
            .unwrap();
        assert_ne!(first.mac(b"alice"), foreign.mac(b"alice"));
        drop(owner);
        let reopened = f
            .reopen()
            .unwrap()
            .name_tag_mac_key(&f.ring, &target, proof.binding(), 1)
            .unwrap();
        assert_eq!(first.mac(b"alice"), reopened.mac(b"alice"));
    }

    #[test]
    fn name_tag_key_refuses_absent_foreign_binding_and_destroyed_roots() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let missing = names(NS, "66666666-6666-6666-6666-666666666666");
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        assert!(matches!(
            owner.name_tag_mac_key(&f.ring, &missing, proof.binding(), 1),
            Err(KeystoreError::UnknownSpaceKey { .. })
        ));
        assert!(matches!(
            owner.name_tag_mac_key(
                &f.ring,
                &target,
                GenerationBindingId::from_bytes([7; 16]).unwrap(),
                1
            ),
            Err(KeystoreError::GenerationBindingMismatch)
        ));
        owner.destroy_root(&f.signer, &target, 1).unwrap();
        assert!(matches!(
            owner.name_tag_mac_key(&f.ring, &target, proof.binding(), 1),
            Err(KeystoreError::SpaceKeyDestroyed { seq: 1, .. })
        ));
    }

    #[test]
    fn a_rotated_root_keys_tags_per_generation_and_keeps_every_payload_readable() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let row = crate::Binding::row(NS, "memory", "text");
        let sealed = owner
            .admit_payload_ring(&f.ring, &target, proof.binding(), Some("subject-a"))
            .unwrap()
            .seal(b"payload", row)
            .unwrap();
        let first = owner
            .name_tag_mac_key(&f.ring, &target, proof.binding(), 1)
            .unwrap()
            .mac(b"alice");
        let staged = owner.stage_root_rotation(&f.ring, &target).unwrap();
        assert_eq!(owner.staged_root_rotation(&target), Some(staged));
        assert!(owner.holds_staged_rotation());
        assert_eq!(
            owner
                .root_generation(&f.ring, &target, proof.binding())
                .unwrap(),
            1
        );
        let next = owner
            .name_tag_mac_key(&f.ring, &target, proof.binding(), 2)
            .unwrap()
            .mac(b"alice");
        assert_ne!(first, next);
        owner
            .complete_root_rotation(&f.ring, &target, staged.rotation, staged.to_generation)
            .unwrap();
        assert_eq!(owner.staged_root_rotation(&target), None);
        assert!(!owner.holds_staged_rotation());
        assert_eq!(
            owner
                .root_generation(&f.ring, &target, proof.binding())
                .unwrap(),
            2
        );
        let tag = |owner: &GenerationKeystore<_>, generation| {
            owner
                .name_tag_mac_key(&f.ring, &target, proof.binding(), generation)
                .map(|key| key.mac(b"alice"))
        };
        assert_eq!(tag(&owner, 1).unwrap(), first);
        assert_eq!(tag(&owner, 2).unwrap(), next);
        owner.drop_retired_root(&target);
        assert!(matches!(
            tag(&owner, 1),
            Err(KeystoreError::TagGenerationUnavailable { generation: 1, .. })
        ));
        let opened = owner
            .payload_ring(&f.ring, &target, proof.binding(), Some("subject-a"))
            .unwrap();
        assert_eq!(opened.open(&sealed, row).unwrap().as_slice(), b"payload");
        drop(owner);
        let reopened = f.reopen().unwrap();
        assert_eq!(tag(&reopened, 2).unwrap(), next);
        assert!(tag(&reopened, 1).is_err());
        let opened = reopened
            .payload_ring(&f.ring, &target, proof.binding(), Some("subject-a"))
            .unwrap();
        assert_eq!(opened.open(&sealed, row).unwrap().as_slice(), b"payload");
    }

    #[test]
    fn a_rotated_root_keeps_the_space_payload_key_and_its_payloads_across_reopen() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let credential = crate::Binding::row(NS, "space-credential", "provider-key");
        let sealed = owner
            .admit_payload_ring(&f.ring, &target, proof.binding(), None)
            .unwrap()
            .seal(b"provider-key", credential)
            .unwrap();
        let subject = owner
            .admit_payload_ring(&f.ring, &target, proof.binding(), Some("subject-a"))
            .unwrap()
            .seal(b"payload", credential)
            .unwrap();

        let staged = owner.stage_root_rotation(&f.ring, &target).unwrap();
        let RotationCompletion::Activated(rotated) = owner
            .complete_root_rotation(&f.ring, &target, staged.rotation, staged.to_generation)
            .unwrap()
        else {
            panic!("a staged rotation activates");
        };
        assert_eq!(
            rotated.data_keys_rewrapped, 2,
            "the space payload key is rewrapped with the subject's key"
        );
        drop(owner);

        let mut reopened = f.reopen().unwrap();
        assert_eq!(
            reopened
                .root_generation(&f.ring, &target, proof.binding())
                .unwrap(),
            2
        );
        let opened = reopened
            .payload_ring(&f.ring, &target, proof.binding(), None)
            .unwrap();
        assert_eq!(
            opened.open(&sealed, credential).unwrap().as_slice(),
            b"provider-key"
        );
        let admitted = reopened
            .admit_payload_ring(&f.ring, &target, proof.binding(), None)
            .unwrap();
        assert_eq!(
            admitted.open(&sealed, credential).unwrap().as_slice(),
            b"provider-key",
            "admission after a rotation reuses the space payload key"
        );
        assert!(
            opened.open(&subject, credential).is_err(),
            "the space payload key never opens a subject's payload"
        );
    }

    #[test]
    fn rotation_changes_crypto_rotation_and_preserves_application_binding() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let before = owner.mint_root(&f.ring, &target).unwrap();
        let staged = owner.stage_root_rotation(&f.ring, &target).unwrap();
        owner
            .complete_root_rotation(&f.ring, &target, staged.rotation, staged.to_generation)
            .unwrap();
        let after = live(
            owner
                .probe_exact(&f.ring, &target, before.binding())
                .unwrap(),
        );
        assert_eq!(after.rotation(), 2);
        assert_eq!(after.binding(), before.binding());
        assert_eq!(after.key_id(), before.key_id());
        drop(owner);
        assert_eq!(
            live(
                f.reopen()
                    .unwrap()
                    .probe_exact(&f.ring, &target, before.binding())
                    .unwrap()
            )
            .rotation(),
            2
        );
    }

    #[test]
    fn binding_prefix_is_authenticated_not_plaintext_permission() {
        for bytes in [[7; 16], [0; 16]] {
            let f = Fixture::new();
            let target = names(NS, GEN);
            let mut owner = f.create();
            let proof = owner.mint_root(&f.ring, &target).unwrap();
            drop(owner);
            Keystore::<Arc<MemoryReplica>>::rewrite_generation_binding_fixture(
                &f.path(),
                proof.key_id(),
                bytes,
            )
            .unwrap();
            match f.reopen() {
                Err(KeystoreError::InvalidGenerationEnvelope) if bytes == [0; 16] => {}
                Ok(owner) => assert!(matches!(
                    owner.lookup_existing(&f.ring, &target),
                    Err(KeystoreError::Crypto(_))
                )),
                other => panic!("unexpected envelope admission {other:?}"),
            }
        }
    }

    #[test]
    fn explicit_kind_openers_never_decode_each_others_files() {
        let f = Fixture::new();
        let mut namespace_keystore =
            Keystore::open(&f.path(), Arc::clone(&f.replica), f.signer.verifier()).unwrap();
        namespace_keystore
            .mint_space_key(&f.ring, "local", "old-space")
            .unwrap();
        drop(namespace_keystore);
        let bytes = fs::read(f.path()).unwrap();
        match f.reopen().map(|_| ()) {
            Err(KeystoreError::StateMalformed { reason, .. }) => {
                assert!(
                    reason.contains("Namespace") && reason.contains("Generation"),
                    "{reason}"
                );
            }
            other => panic!("expected StateMalformed, got {other:?}"),
        }
        assert_eq!(fs::read(f.path()).unwrap(), bytes);
        let f = Fixture::new();
        let mut owner = f.create();
        owner.mint_root(&f.ring, &names(NS, GEN)).unwrap();
        drop(owner);
        let bytes = fs::read(f.path()).unwrap();
        match Keystore::open(&f.path(), Arc::clone(&f.replica), f.signer.verifier()).map(|_| ()) {
            Err(KeystoreError::StateMalformed { reason, .. }) => {
                assert!(
                    reason.contains("Namespace") && reason.contains("Generation"),
                    "{reason}"
                );
            }
            other => panic!("expected StateMalformed, got {other:?}"),
        }
        assert_eq!(fs::read(f.path()).unwrap(), bytes);
        assert!(matches!(
            GenerationKeystore::create(&f.path(), Arc::clone(&f.replica), f.signer.verifier()),
            Err(KeystoreError::GenerationStateExists)
        ));
    }

    #[test]
    fn existing_only_refuses_missing_malformed_and_unsafe_custody() {
        let f = Fixture::new();
        assert!(matches!(
            f.reopen(),
            Err(KeystoreError::GenerationStateMissing)
        ));
        assert!(!f.path().exists());
        fs::write(f.path(), b"malformed synthetic custody").unwrap();
        assert!(matches!(
            f.reopen(),
            Err(KeystoreError::StateMalformed { .. })
        ));
        assert_eq!(fs::read(f.path()).unwrap(), b"malformed synthetic custody");
        fs::remove_file(f.path()).unwrap();
        fs::create_dir(f.path()).unwrap();
        assert!(matches!(
            f.reopen(),
            Err(KeystoreError::GenerationUnreconciled)
        ));
    }

    #[test]
    fn preserved_stage_and_latched_uncertainty_cannot_supply_proof() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        owner.owner.generation_sync_fault(true);
        assert!(matches!(
            owner.mint_root(&f.ring, &target),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::PublishedUncertain(_)
            ))
        ));
        owner.owner.generation_sync_fault(false);
        assert!(matches!(
            owner.lookup_existing(&f.ring, &target),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        drop(owner);
        let owner = f.reopen().unwrap();
        assert!(matches!(
            owner.lookup_existing(&f.ring, &target).unwrap(),
            GenerationProbe::Live(_)
        ));
        let stage = f.path().with_extension("tmp");
        fs::write(&stage, b"unexplained").unwrap();
        assert!(matches!(
            owner.lookup_existing(&f.ring, &target),
            Err(KeystoreError::GenerationUnreconciled)
        ));
        assert!(f.reopen().is_err());
        assert_eq!(fs::read(stage).unwrap(), b"unexplained");
    }

    #[test]
    fn changed_persisted_owner_cannot_prove_from_stale_memory() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut original = f.create();
        original.mint_root(&f.ring, &target).unwrap();
        let mut replacement = f.reopen().unwrap();
        let staged = replacement.stage_root_rotation(&f.ring, &target).unwrap();
        replacement
            .complete_root_rotation(&f.ring, &target, staged.rotation, staged.to_generation)
            .unwrap();
        assert!(matches!(
            original.lookup_existing(&f.ring, &target),
            Err(KeystoreError::GenerationStateChanged)
        ));
        assert_eq!(
            live(replacement.lookup_existing(&f.ring, &target).unwrap()).rotation(),
            2
        );
        fs::remove_file(f.path()).unwrap();
        assert!(matches!(
            replacement.lookup_existing(&f.ring, &target),
            Err(KeystoreError::GenerationStateMissing)
        ));
    }

    struct LostConfirmation(Arc<MemoryReplica>);
    impl WriteOnceReplica for LostConfirmation {
        fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
            self.0.append(record)?;
            Err(ReplicaError::Unavailable {
                detail: "fixture confirmation lost".into(),
            })
        }
        fn head_seq(&self) -> Result<u64, ReplicaError> {
            self.0.head_seq()
        }
        fn read_from(&self, first: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
            self.0.read_from(first)
        }
    }

    #[test]
    fn unconfirmed_destruction_refuses_until_reopen_proves_exact_tombstone() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let sibling = names(NS, "66666666-6666-6666-6666-666666666666");
        let mut owner = GenerationKeystore::create(
            &f.path(),
            LostConfirmation(Arc::clone(&f.replica)),
            f.signer.verifier(),
        )
        .unwrap();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let other = owner.mint_root(&f.ring, &sibling).unwrap();
        assert!(matches!(
            owner.destroy_root(&f.signer, &target, 1),
            Err(KeystoreError::ErasureUnconfirmed { .. })
        ));
        assert!(matches!(
            owner.lookup_existing(&f.ring, &target),
            Err(KeystoreError::GenerationUnreconciled)
        ));
        drop(owner);
        let mut owner = f.reopen().unwrap();
        match owner
            .probe_exact(&f.ring, &target, proof.binding())
            .unwrap()
        {
            GenerationProbe::Destroyed(tombstone) => assert_eq!(tombstone.seq, 1),
            _ => panic!("destruction proof required"),
        }
        assert!(matches!(
            owner.mint_root(&f.ring, &target),
            Err(KeystoreError::SpaceKeyDestroyed { .. })
        ));
        assert_eq!(
            live(
                owner
                    .probe_exact(&f.ring, &sibling, other.binding())
                    .unwrap()
            )
            .binding(),
            other.binding()
        );
        assert_ne!(
            proof.key_id(),
            KeyId::space_key(sibling.namespace(), sibling.space())
        );
    }

    #[test]
    fn generation_key_reader_opens_the_same_keys_as_the_owner() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let binding = crate::Binding::row(NS, "memory", "text");
        let mut sealed = Vec::new();
        for subject in [None, Some("subject-a")] {
            let admitted = owner
                .admit_payload_ring(&f.ring, &target, proof.binding(), subject)
                .unwrap();
            sealed.push((subject, admitted.seal(b"payload", binding).unwrap()));
        }
        let owner_tag = owner
            .name_tag_mac_key(&f.ring, &target, proof.binding(), 1)
            .unwrap()
            .mac(b"alice");
        let reader: &dyn GenerationKeyReader = &owner;
        for (subject, sealed) in &sealed {
            let ring = reader
                .payload_ring(&f.ring, &target, proof.binding(), *subject)
                .unwrap();
            assert_eq!(ring.open(sealed, binding).unwrap().as_slice(), b"payload");
        }
        assert_eq!(
            reader
                .name_tag_mac_key(&f.ring, &target, proof.binding(), 1)
                .unwrap()
                .mac(b"alice"),
            owner_tag
        );
        assert!(reader
            .payload_ring(&f.ring, &target, proof.binding(), Some("never-admitted"))
            .is_err());
        assert!(matches!(
            reader.name_tag_mac_key(
                &f.ring,
                &target,
                GenerationBindingId::from_bytes([7; 16]).unwrap(),
                1
            ),
            Err(KeystoreError::GenerationBindingMismatch)
        ));
    }

    #[test]
    fn retired_root_collection_keeps_the_tombstone_and_drops_only_its_slots() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let sibling = names(NS, "66666666-6666-6666-6666-666666666666");
        let never = names(NS, "77777777-7777-7777-7777-777777777777");
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let other = owner.mint_root(&f.ring, &sibling).unwrap();
        for subject in [None, Some("subject-a")] {
            owner
                .admit_payload_ring(&f.ring, &target, proof.binding(), subject)
                .unwrap();
        }
        let binding = crate::Binding::row(NS, "memory", "text");
        let sealed = owner
            .admit_payload_ring(&f.ring, &sibling, other.binding(), Some("subject-a"))
            .unwrap()
            .seal(b"sibling", binding)
            .unwrap();
        assert!(matches!(
            owner.collect_retired_root(&target, &crate::SpaceStorageReleased),
            Err(KeystoreError::SpaceKeyLive { .. })
        ));
        let purged = owner.destroy_root(&f.signer, &target, 1).unwrap();
        assert_eq!(purged.keys_orphaned, 2);
        let before = fs::read(f.path()).unwrap();
        assert!(matches!(
            owner.collect_retired_root(&target, &crate::RefuseCollection),
            Err(KeystoreError::CollectionRefused { .. })
        ));
        assert_eq!(fs::read(f.path()).unwrap(), before);
        let slots = owner.owner.wrapped_count();
        let collected = owner
            .collect_retired_root(&target, &crate::SpaceStorageReleased)
            .unwrap();
        assert_eq!(collected.slots_collected, 2);
        assert_eq!(collected.destroyed_by_seq, purged.space_key.tombstone.seq);
        assert_eq!(collected.space_key, proof.key_id());
        assert_eq!(owner.owner.wrapped_count(), slots - 2);
        assert!(owner
            .owner
            .keys_rooted_in_space(target.namespace(), target.space())
            .is_empty());
        let head = f.replica.head_seq().unwrap();
        let repeat = owner.destroy_root(&f.signer, &target, 2).unwrap();
        assert!(!repeat.space_key.key_was_live);
        let repeat = owner
            .collect_retired_root(&target, &crate::SpaceStorageReleased)
            .unwrap();
        assert_eq!(repeat.slots_collected, 0);
        assert_eq!(f.replica.head_seq().unwrap(), head);
        assert_eq!(owner.owner.wrapped_count(), slots - 2);
        drop(owner);
        let mut owner = f.reopen().unwrap();
        match owner.lookup_existing(&f.ring, &target).unwrap() {
            GenerationProbe::Destroyed(tombstone) => {
                assert_eq!(tombstone.seq, purged.space_key.tombstone.seq)
            }
            _ => panic!("retired root must stay provably destroyed"),
        }
        assert!(matches!(
            owner.mint_root(&f.ring, &target),
            Err(KeystoreError::SpaceKeyDestroyed { .. })
        ));
        let opened = owner
            .payload_ring(&f.ring, &sibling, other.binding(), Some("subject-a"))
            .unwrap();
        assert_eq!(
            opened.open(&sealed, binding).unwrap().as_slice(),
            b"sibling"
        );
        assert!(matches!(
            owner.collect_retired_root(&never, &crate::SpaceStorageReleased),
            Err(KeystoreError::UnknownSpaceKey { .. })
        ));
    }

    fn wrap_row(
        owner: &mut GenerationKeystore<Arc<MemoryReplica>>,
        f: &Fixture,
        target: &GenerationKeyNames,
        subject: &str,
        row: &str,
    ) -> KeyId {
        let wrapping = KeyId::row_key_wrapping(target.namespace(), target.space(), subject, row);
        owner
            .owner
            .wrap_row_key(
                &f.ring,
                target.namespace(),
                KeyId::subject_data_key(target.namespace(), target.space(), subject),
                wrapping,
                crate::generate_data_key().unwrap().as_ref(),
            )
            .unwrap();
        wrapping
    }

    #[test]
    fn subject_destroy_reaches_every_wrapping_and_leaves_root_and_other_subjects_live() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        let binding = crate::Binding::row(NS, "memory", "text");
        let mut sealed = Vec::new();
        for subject in [None, Some("subject-a"), Some("subject-b")] {
            let ring = owner
                .admit_payload_ring(&f.ring, &target, proof.binding(), subject)
                .unwrap();
            sealed.push((subject, ring.seal(b"payload", binding).unwrap()));
        }
        let mut erased_rows = vec![
            wrap_row(&mut owner, &f, &target, "subject-a", "row-1"),
            wrap_row(&mut owner, &f, &target, "subject-a", "row-2"),
        ];
        erased_rows.sort();
        let kept_row = wrap_row(&mut owner, &f, &target, "subject-b", "row-1");
        let head = f.replica.head_seq().unwrap();

        let erased = owner
            .destroy_subject_payload(&f.ring, &f.signer, &target, proof.binding(), "subject-a", 5)
            .unwrap();
        let data_key = KeyId::subject_data_key(target.namespace(), target.space(), "subject-a");
        assert_eq!(erased.data_key().key_id, data_key);
        assert!(erased.data_key().key_was_live);
        assert_eq!(
            erased
                .wrappings()
                .iter()
                .map(|destroyed| destroyed.key_id)
                .collect::<Vec<_>>(),
            erased_rows
        );
        assert!(erased.wrappings().iter().all(|d| d.key_was_live));
        assert_eq!(f.replica.head_seq().unwrap(), head + 3);
        for key in erased_rows.iter().chain([&data_key]) {
            assert!(owner.owner.tombstone(*key).is_some());
            assert!(!owner.owner.holds_data_key(*key));
        }
        assert!(owner.owner.holds_data_key(kept_row));
        assert!(matches!(
            owner
                .probe_exact(&f.ring, &target, proof.binding())
                .unwrap(),
            GenerationProbe::Live(_)
        ));
        for (subject, sealed) in &sealed {
            let opened = owner.payload_ring(&f.ring, &target, proof.binding(), *subject);
            if *subject == Some("subject-a") {
                assert!(matches!(opened, Err(KeystoreError::KeyDestroyed { .. })));
            } else {
                assert_eq!(
                    opened.unwrap().open(sealed, binding).unwrap().as_slice(),
                    b"payload"
                );
            }
        }
        assert!(matches!(
            owner.admit_payload_ring(&f.ring, &target, proof.binding(), Some("subject-a")),
            Err(KeystoreError::KeyDestroyed { .. })
        ));

        let repeat = owner
            .destroy_subject_payload(&f.ring, &f.signer, &target, proof.binding(), "subject-a", 6)
            .unwrap();
        assert!(!repeat.data_key().key_was_live);
        assert_eq!(repeat.data_key().tombstone, erased.data_key().tombstone);
        assert!(repeat.wrappings().is_empty());
        assert_eq!(f.replica.head_seq().unwrap(), head + 3);

        let data_key_b = KeyId::subject_data_key(target.namespace(), target.space(), "subject-b");
        owner
            .owner
            .destroy_data_key(&f.signer, data_key_b, 7)
            .unwrap();
        let resumed = owner
            .destroy_subject_payload(&f.ring, &f.signer, &target, proof.binding(), "subject-b", 8)
            .unwrap();
        assert!(!resumed.data_key().key_was_live);
        assert_eq!(resumed.wrappings().len(), 1);
        assert_eq!(resumed.wrappings()[0].key_id, kept_row);
        assert!(resumed.wrappings()[0].key_was_live);
        assert!(owner.owner.tombstone(kept_row).is_some());
    }

    #[test]
    fn subject_destroy_refuses_foreign_binding_and_absent_or_retired_roots_without_writes() {
        let f = Fixture::new();
        let target = names(NS, GEN);
        let missing = names(NS, "66666666-6666-6666-6666-666666666666");
        let mut owner = f.create();
        let proof = owner.mint_root(&f.ring, &target).unwrap();
        owner
            .admit_payload_ring(&f.ring, &target, proof.binding(), Some("subject"))
            .unwrap();
        let before = fs::read(f.path()).unwrap();
        let head = f.replica.head_seq().unwrap();
        assert!(matches!(
            owner.destroy_subject_payload(
                &f.ring,
                &f.signer,
                &target,
                GenerationBindingId::from_bytes([7; 16]).unwrap(),
                "subject",
                1
            ),
            Err(KeystoreError::GenerationBindingMismatch)
        ));
        assert!(matches!(
            owner.destroy_subject_payload(
                &f.ring,
                &f.signer,
                &missing,
                proof.binding(),
                "subject",
                1
            ),
            Err(KeystoreError::UnknownSpaceKey { .. })
        ));
        assert_eq!(fs::read(f.path()).unwrap(), before);
        assert_eq!(f.replica.head_seq().unwrap(), head);
        owner.destroy_root(&f.signer, &target, 2).unwrap();
        let before = fs::read(f.path()).unwrap();
        let head = f.replica.head_seq().unwrap();
        assert!(matches!(
            owner.destroy_subject_payload(
                &f.ring,
                &f.signer,
                &target,
                proof.binding(),
                "subject",
                3
            ),
            Err(KeystoreError::SpaceKeyDestroyed { .. })
        ));
        assert_eq!(fs::read(f.path()).unwrap(), before);
        assert_eq!(f.replica.head_seq().unwrap(), head);
    }

    #[test]
    fn generation_keystore_is_shareable_across_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GenerationKeystore<Arc<MemoryReplica>>>();
    }
}
