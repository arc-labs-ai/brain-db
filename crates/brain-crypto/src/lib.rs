//! # brain-crypto
//!
//! Brain's key material: the secrets it holds on a tenant's behalf, and the
//! keys whose destruction is how a subject's data is erased.
//!
//! Two things live here. **Sealing** keeps the LLM provider keys that pay for
//! extraction and HyPE as ciphertext at rest ([`sealed`], [`kek_file`]). The
//! **keystore** holds the key tree that payloads are encrypted under — a
//! space key per `(namespace, space)` under the deployment key ring, a
//! subject's data key under its space key, a shared row's key under each
//! listed subject's data key ([`keystore`], [`space_key`]) — and destroys one
//! when a subject is erased, which makes every ciphertext under it
//! unrecoverable wherever that ciphertext exists, backups included.
//!
//! The space key is also where the MAC key for entity name tags comes from
//! ([`space_key::NameTagMacKey`]): a tag has to be comparable across every
//! subject in a space, so it cannot be keyed below space level — which is
//! equally why no subject's erasure reaches a tag, and why a space purge
//! destroys the space key first.
//!
//! Erasure by key destruction has exactly one way to fail: a keystore backup
//! taken before a destruction carries the wrapped key live again. So a
//! destruction is a **record** before it is an absence — signed, hash-chained,
//! and replicated to write-once storage under separate custody before the key
//! is destroyed ([`destruction_log`], [`write_once`]) — and a keystore opens
//! only at or ahead of that log.
//!
//! The crate exists as its own unit so that every use of a cipher in Brain is
//! in one place to review, and so that crates which never touch a secret do
//! not link a cryptographic implementation.

#![forbid(unsafe_code)]

pub mod destruction_log;
mod frame_rows;
mod generation;
pub mod kek_file;
pub mod keystore;
pub mod sealed;
pub mod space_key;
pub mod write_once;

pub use destruction_log::{
    verify_chain, ChainHash, DestructionRecord, LogError, LogSigner, LogVerifier, SignedRecord,
    GENESIS, RECORD_LEN, SIGNATURE_LEN, SIGNED_RECORD_LEN, SIGNING_SEED_LEN,
};
pub use frame_rows::{FrameRowKey, FRAME_ROW_KEY_LEN, FRAME_ROW_TAG_LEN};
pub use generation::{
    GenerationBindingId, GenerationInputError, GenerationKeyNames, GenerationKeyReader,
    GenerationKeystore, GenerationProbe,
};
pub use kek_file::{from_supplied, from_supplied_hex, load_or_create, KekFileError, KEK_FILE_NAME};
pub use keystore::{
    generate_data_key, reanchor_destruction_log, replay_destructions, Collected, CustodyKind,
    Destroyed, DestructionEvidence, GenerationRootProof, KeyId, KeyPersistenceError, Keystore,
    KeystoreError, PurgeIncomplete, PurgeReleased, Purged, Reanchored, RefuseCollection, Replayed,
    Rotated, RotationCompletion, RotationId, RotationTagKeys, SpaceStorageReleased, StagedRotation,
    Tombstone, DATA_KEY_LEN,
};
pub use sealed::{
    fingerprint, generate_kek, Binding, CryptoError, KekId, KeyRing, SealedSecret, KEK_LEN,
};
pub use space_key::{NameTagMacKey, SpaceKey, NAME_TAG_MAC_KEY_LEN, SPACE_KEY_LEN};
pub use write_once::{Confirmation, FileReplica, MemoryReplica, ReplicaError, WriteOnceReplica};
