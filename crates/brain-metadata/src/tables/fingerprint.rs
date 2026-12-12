//! `fingerprints` table: the per-shard opt-in content-dedup index, and the
//! per-partition MAC key its digests are computed under.
//!
//! When an `EncodeRequest` arrives with `deduplicate = true`, the substrate
//! consults this table; on a hit, the existing `MemoryId` is returned
//! without allocating a new slot.
//!
//! ## The digest is keyed, and the key is erasable
//!
//! §4c rule 1 scopes exact dedup to `(space, subject)` and specifies the
//! digest as a keyed one rather than a bare content hash, because a bare
//! hash is a **membership oracle**: anyone who can compute the digest of a
//! guess can test whether that exact text was ever written, and the digest
//! outlives the erasure of the text it names. The digest here is a keyed
//! BLAKE3 under a 256-bit stored-random MAC key held per `(space, subject)`
//! and sealed under that subject's data key, so computing a probe requires
//! key material that erasure destroys, and a pre-erasure copy of the index
//! is closed by the same destruction as the live one.
//!
//! The MAC key is stored random and sealed rather than derived from the data
//! key, which is §9a's treatment of a shared row's key: its own
//! stored-random key, sealed under each listed subject's data key, so it
//! dies with that key. Erasure deletes the row the key lives in, so a
//! re-created subject mints fresh material and no digest written before an
//! erasure can collide with one written after it.
//!
//! ## Which of these two tables is a sealed table
//!
//! [`DEDUP_MAC_KEYS_TABLE`] is: its values are `MemoryPayload` ciphertext,
//! so it belongs in the format-stamp gate's set of sealed tables and
//! [`holds_sealed_dedup_keys`] is what the gate asks.
//! [`FINGERPRINTS_TABLE`] is not: its keys are keyed digests and its values
//! are a memory id and a timestamp in the clear. Nothing opens a digest, so
//! a change to the authenticated encoding cannot make that table unreadable.
//!
//! ## Key
//!
//! [`FINGERPRINTS_TABLE`], `[u8; 64]` packed big-endian:
//!
//! ```text
//!   0..16   space_id       (UUID bytes)
//!  16..32   subject        (SubjectId bytes; all-zero = NO SUBJECT)
//!  32..64   content MAC    (keyed BLAKE3 over the content hash)
//! ```
//!
//! Partitioning by `space_id` and by `subject` is §4c rule 1's own scope:
//! two subjects saying the same thing are two facts, not one, and an
//! unscoped dedup makes the returned id a cross-subject membership oracle
//! (§12b). The subject prefix is also the enumeration §9a phase 1 walks to
//! destroy one subject's entries.
//!
//! The all-zero subject is the partition of a memory that names none — the
//! delegated, hosted write (§3c). Its MAC key is sealed under the
//! space-level payload key, so it buys cover and not erasure: a space purge
//! destroys it and no subject erasure can name it, exactly as for that
//! class's text and embedding. `MemorySubject` refuses the all-zero subject,
//! so no attributed write is ever filed in that partition.
//!
//! The index key carries no `namespace_id`: a space id folds its namespace,
//! which is what makes one space's entries a contiguous keyspace for the
//! purge. The namespace is in the MAC key's associated data, where it comes
//! off the memory row.
//!
//! ## Value
//!
//! [`FingerprintEntry`] — the `MemoryId` of the Active memory and the
//! `inserted_at_unix_nanos` for diagnostics. Only Active memories are
//! reachable here; FORGET / reclamation evict the row in the same write
//! transaction as the tombstone.
//!
//! ## What does NOT live here
//!
//! - A refcount. A dedup hit returns the **same** `MemoryId`, not a new one
//!   backed by shared storage.
//! - A re-assertion counter. A hit refreshes nothing and writes nothing, so
//!   re-submitting old text cannot manufacture a recency boost (§12).
//! - Cross-shard entries. The table is per-shard; routing already hashes the
//!   space to one shard.
//! - Tombstone state. The eviction discipline keeps this table Active-only
//!   by construction.

use brain_core::{MemoryId, SpaceId};
use redb::{ReadableTable, TableDefinition};
use zeroize::Zeroizing;

use super::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys, SubjectId};
use super::memory_payload::MemoryPayload;
use crate::row_aad::{push_hex, SPACE_KEYED};

/// The `fingerprints` table. See module docs for key layout.
pub const FINGERPRINTS_TABLE: TableDefinition<'static, [u8; 64], FingerprintEntry> =
    TableDefinition::new("fingerprints");

/// The MAC key one `(space, subject)` partition's digests are computed
/// under, sealed under that partition's key.
///
/// Key: `space_id | subject`, the index key's own prefix, so a purge ranges
/// over it by space and an erasure addresses one subject's row directly.
pub const DEDUP_MAC_KEYS_TABLE: TableDefinition<'static, [u8; 32], MemoryPayload> =
    TableDefinition::new("dedup_mac_keys");

/// Bytes in a dedup MAC key: one data key's worth, from the same generator,
/// because it is key material under the same tree.
pub const DEDUP_MAC_KEY_LEN: usize = brain_crypto::DATA_KEY_LEN;

/// The row class the MAC key's associated data carries. A dedup key does not
/// open as a memory's text, bundle or embedding, and none of those opens as
/// a dedup key.
const DEDUP_MAC_KEY_PURPOSE: &str = "brain:dedup-mac-key:v1";

/// What can go wrong reaching a partition's MAC key.
///
/// Coarse at the surface, as every key failure is: a caller learns that the
/// key is unreachable, never why (**I5**). Operators get the detail from
/// logs. The variants exist so a log can name which key was missing.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum DedupKeyError {
    /// The partition names a subject whose data key is absent or destroyed.
    #[error("no data key for subject")]
    NoSubjectKey,

    /// The partition names no subject, and the space-level payload key its
    /// MAC key is sealed under is absent, destroyed by a purge, or was never
    /// attached.
    #[error("no space-level payload key")]
    NoSpaceKey,

    /// The stored key did not open: a wrong key, a tampered row, or a seal
    /// made for another partition. One value for all three.
    #[error("dedup key did not open")]
    Unreadable,

    /// The stored variant is not the one the partition permits: a
    /// space-sealed key in a subject partition, or a subject-sealed one in
    /// the subjectless partition. Never repaired by reading the other way.
    #[error("dedup key variant does not match its partition")]
    VariantMismatch,

    /// The stored key opened and is not key-sized, which only a corrupt file
    /// produces.
    #[error("dedup key is not key-sized")]
    MalformedKey,

    /// redb failed.
    #[error("storage: {0}")]
    Storage(String),
}

impl From<MentionKeyError> for DedupKeyError {
    fn from(e: MentionKeyError) -> Self {
        match e {
            MentionKeyError::NoSubjectKey => Self::NoSubjectKey,
            MentionKeyError::NoSpaceKey => Self::NoSpaceKey,
            _ => Self::Unreadable,
        }
    }
}

/// The MAC key one `(space, subject)` partition's digests are computed
/// under.
///
/// Zeroized on drop and never printed: whoever holds it can compute a probe
/// for any text, which is the whole of what the keyed digest denies.
pub struct DedupMac(Zeroizing<[u8; DEDUP_MAC_KEY_LEN]>);

impl std::fmt::Debug for DedupMac {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DedupMac(..)")
    }
}

impl DedupMac {
    /// The index digest of a content hash.
    ///
    /// Keyed over the content hash rather than over the text: the hash is
    /// computed once on the write path and carried to the apply that files
    /// the entry, and keying a collision-resistant hash of the content is
    /// the same claim about the content as keying the content.
    #[must_use]
    pub fn digest(&self, content_hash: &[u8; 32]) -> [u8; 32] {
        *blake3::keyed_hash(&self.0, content_hash).as_bytes()
    }
}

/// Value row in [`FINGERPRINTS_TABLE`]. Compact: the MemoryId of the Active
/// memory and a timestamp for diagnostics.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct FingerprintEntry {
    /// `MemoryId` of the Active memory whose content digests to this row's
    /// MAC. Stored as the 16-byte big-endian wire form (matches
    /// `MEMORIES_TABLE`'s key).
    pub memory_id_bytes: [u8; 16],
    /// Unix-nanos timestamp this row was inserted. Diagnostic only; the
    /// dedup hit path doesn't read it.
    pub inserted_at_unix_nanos: u64,
}

impl FingerprintEntry {
    #[must_use]
    pub fn new(memory_id: MemoryId, inserted_at_unix_nanos: u64) -> Self {
        Self {
            memory_id_bytes: memory_id.to_be_bytes(),
            inserted_at_unix_nanos,
        }
    }

    #[must_use]
    pub fn memory_id(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory_id_bytes)
    }
}

impl redb::Value for FingerprintEntry {
    type SelfType<'a> = FingerprintEntry;
    type AsBytes<'a> = Vec<u8>;

    fn fixed_width() -> Option<usize> {
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        // rkyv 0.7's validation requires 8-byte alignment for archives
        // containing u64 fields. redb hands us &[u8] borrowed from the
        // backing page at arbitrary alignment — frequently 4-aligned,
        // which trips the validator on every recall whose row didn't
        // happen to land on an 8-byte boundary. Copy into an
        // AlignedVec first, matching IdempotencyEntry / MemoryMetadata
        // / EdgeData / CheckpointMeta which all hit the same hazard.
        let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(data.len());
        buf.extend_from_slice(data);
        rkyv::from_bytes::<FingerprintEntry, rkyv::rancor::Error>(&buf)
            .expect("FingerprintEntry bytes failed rkyv validation; redb file is corrupt")
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'a,
        Self: 'b,
    {
        rkyv::to_bytes::<rkyv::rancor::Error>(value)
            .expect("invariant: serialize")
            .into_vec()
    }

    fn type_name() -> redb::TypeName {
        redb::TypeName::new("brain_metadata::FingerprintEntry")
    }
}

/// Pack the `(space_id, subject, mac)` triple into the 64-byte key used by
/// [`FINGERPRINTS_TABLE`].
///
/// `None` renders as the all-zero subject, which `MemorySubject` refuses, so
/// the subjectless partition cannot be reached by any attributed write.
#[must_use]
pub fn fingerprint_key(space_id: SpaceId, subject: Option<SubjectId>, mac: &[u8; 32]) -> [u8; 64] {
    let mut key = [0u8; 64];
    let space_bytes: [u8; 16] = space_id.into();
    key[0..16].copy_from_slice(&space_bytes);
    key[16..32].copy_from_slice(&subject.unwrap_or(SubjectId::KNOWLEDGE_BASE).to_bytes());
    key[32..64].copy_from_slice(mac);
    key
}

/// The inclusive bounds of one `(space, subject)` partition — the
/// enumeration §9a phase 1 walks to destroy a subject's index entries.
#[must_use]
pub fn partition_bounds(space_id: SpaceId, subject: Option<SubjectId>) -> ([u8; 64], [u8; 64]) {
    (
        fingerprint_key(space_id, subject, &[0x00; 32]),
        fingerprint_key(space_id, subject, &[0xFF; 32]),
    )
}

/// The row in [`DEDUP_MAC_KEYS_TABLE`] holding one partition's MAC key.
#[must_use]
pub fn dedup_mac_key_row(space_id: SpaceId, subject: Option<SubjectId>) -> [u8; 32] {
    let mut key = [0u8; 32];
    let space_bytes: [u8; 16] = space_id.into();
    key[0..16].copy_from_slice(&space_bytes);
    key[16..32].copy_from_slice(&subject.unwrap_or(SubjectId::KNOWLEDGE_BASE).to_bytes());
    key
}

/// Compute the canonical content hash for the given text: a BLAKE3 over the
/// raw UTF-8 bytes, with no Unicode normalisation.
///
/// Not an index key and never stored. It is the write path's one-pass digest
/// of the content, handed to [`DedupMac::digest`], which is what the index
/// is keyed on.
#[must_use]
pub fn content_hash(text: &str) -> [u8; 32] {
    *blake3::hash(text.as_bytes()).as_bytes()
}

/// The associated data the MAC key is sealed against: the space, the
/// partition's subject and the key's own row class.
///
/// Rendered the way every other row binding in this crate is, so a dedup key
/// cannot be relocated to another space or another subject and still open.
/// No timestamp: it would add no binding the pair does not give, and a row
/// whose timestamp was later rewritten would stop opening.
fn dedup_mac_key_aad(namespace_id: u32, space_id: SpaceId, subject: Option<SubjectId>) -> RowAad {
    let space_bytes: [u8; 16] = space_id.into();
    let mut row = String::with_capacity(72);
    push_hex(&mut row, &space_bytes);
    row.push(':');
    match subject {
        Some(s) => push_hex(&mut row, &s.to_bytes()),
        None => row.push_str(SPACE_KEYED),
    }
    RowAad::new(namespace_id.to_string(), row, DEDUP_MAC_KEY_PURPOSE)
}

/// The refusal a partition with no key source answers with, named by which
/// key it would have needed.
fn no_key_for(subject: Option<SubjectId>) -> DedupKeyError {
    match subject {
        Some(_) => DedupKeyError::NoSubjectKey,
        None => DedupKeyError::NoSpaceKey,
    }
}

/// Open a stored MAC key under whichever key its partition names.
fn open_mac(
    payload: &MemoryPayload,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
    subject: Option<SubjectId>,
) -> Result<DedupMac, DedupKeyError> {
    let keys = keys.ok_or_else(|| no_key_for(subject))?;
    let aad = dedup_mac_key_aad(namespace_id, space_id, subject);
    let plain = match (payload, subject) {
        (MemoryPayload::Subject(sealed), Some(s)) => keys.open_subject_payload(s, &aad, sealed)?,
        (MemoryPayload::Space(sealed), None) => keys.open_space_payload(&aad, sealed)?,
        _ => return Err(DedupKeyError::VariantMismatch),
    };
    let material: [u8; DEDUP_MAC_KEY_LEN] = plain
        .as_slice()
        .try_into()
        .map_err(|_| DedupKeyError::MalformedKey)?;
    Ok(DedupMac(Zeroizing::new(material)))
}

/// The stored MAC key row for a partition, read through a write transaction.
fn stored_key_in_write(
    wtxn: &redb::WriteTransaction,
    space_id: SpaceId,
    subject: Option<SubjectId>,
) -> Result<Option<MemoryPayload>, DedupKeyError> {
    let t = wtxn
        .open_table(DEDUP_MAC_KEYS_TABLE)
        .map_err(|e| DedupKeyError::Storage(e.to_string()))?;
    let found = t
        .get(&dedup_mac_key_row(space_id, subject))
        .map_err(|e| DedupKeyError::Storage(e.to_string()))?
        .map(|g| g.value());
    Ok(found)
}

/// The MAC key a partition's digests are computed under, or `None` when the
/// partition holds no key because nothing has ever been filed in it.
///
/// A key row that is present and will not open is an **error, never
/// `None`**. An index entry whose digest cannot be computed is not evidence
/// that the text is new, and a lookup that reported a miss there would admit
/// a duplicate write — a correctness failure, not a privacy one. The caller
/// refuses the write instead.
///
/// Mints nothing: a read path that minted would create the key it was asked
/// about and make a destroyed one unobservable.
///
/// # Errors
/// [`DedupKeyError`] when the key is present and unreachable, and on a redb
/// failure.
pub fn dedup_mac(
    rtxn: &redb::ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
    subject: Option<SubjectId>,
) -> Result<Option<DedupMac>, DedupKeyError> {
    let stored = match rtxn.open_table(DEDUP_MAC_KEYS_TABLE) {
        Ok(t) => t
            .get(&dedup_mac_key_row(space_id, subject))
            .map_err(|e| DedupKeyError::Storage(e.to_string()))?
            .map(|g| g.value()),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(e) => return Err(DedupKeyError::Storage(e.to_string())),
    };
    stored
        .map(|p| open_mac(&p, keys, namespace_id, space_id, subject))
        .transpose()
}

/// Open an existing partition key in the transaction binding a content hit.
/// Missing keys return None. Present keys that cannot be opened refuse the
/// lookup. This operation never mints or replaces key material.
pub fn dedup_mac_in_write(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
    subject: Option<SubjectId>,
) -> Result<Option<DedupMac>, DedupKeyError> {
    stored_key_in_write(wtxn, space_id, subject)?
        .map(|stored| open_mac(&stored, keys, namespace_id, space_id, subject))
        .transpose()
}

/// The MAC key a partition's digests are computed under, minting one on the
/// partition's first indexed write.
///
/// The key is 256-bit stored random, sealed under the partition's own key in
/// this same transaction, so the index entry and the key that can recompute
/// it commit together. A key that cannot be sealed refuses the write rather
/// than leaving a bare digest behind: a dedup entry under no key is the
/// membership oracle this table exists not to be.
///
/// # Errors
/// [`DedupKeyError`] when the partition's key is absent, destroyed or
/// unreachable, and on a redb failure.
pub fn ensure_dedup_mac(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
    subject: Option<SubjectId>,
) -> Result<DedupMac, DedupKeyError> {
    if let Some(stored) = stored_key_in_write(wtxn, space_id, subject)? {
        return open_mac(&stored, keys, namespace_id, space_id, subject);
    }
    let keys = keys.ok_or_else(|| no_key_for(subject))?;
    let material = brain_crypto::generate_data_key().map_err(|_| DedupKeyError::Unreadable)?;
    let aad = dedup_mac_key_aad(namespace_id, space_id, subject);
    let payload = match subject {
        Some(s) => {
            MemoryPayload::Subject(keys.seal_subject_payload(s, &aad, material.as_slice())?)
        }
        None => MemoryPayload::Space(keys.seal_space_payload(&aad, material.as_slice())?),
    };
    {
        let mut t = wtxn
            .open_table(DEDUP_MAC_KEYS_TABLE)
            .map_err(|e| DedupKeyError::Storage(e.to_string()))?;
        t.insert(&dedup_mac_key_row(space_id, subject), &payload)
            .map_err(|e| DedupKeyError::Storage(e.to_string()))?;
    }
    Ok(DedupMac(Zeroizing::new(*material)))
}

/// Destroy one partition's MAC key — §9a phase 1, for a subject partition.
///
/// Returns whether a row was present. Afterwards no probe against that
/// partition's surviving digests is computable, which is what makes a
/// pre-erasure copy of the index as closed as the live one.
///
/// # Errors
/// [`DedupKeyError::Storage`] on a redb failure.
pub fn remove_dedup_mac_key(
    wtxn: &redb::WriteTransaction,
    space_id: SpaceId,
    subject: Option<SubjectId>,
) -> Result<bool, DedupKeyError> {
    let mut t = wtxn
        .open_table(DEDUP_MAC_KEYS_TABLE)
        .map_err(|e| DedupKeyError::Storage(e.to_string()))?;
    let removed = t
        .remove(&dedup_mac_key_row(space_id, subject))
        .map_err(|e| DedupKeyError::Storage(e.to_string()))?
        .is_some();
    Ok(removed)
}

/// Whether this store holds a sealed dedup MAC key.
///
/// The format-stamp gate ORs this in with the other sealed tables, and it is
/// a clause of its own rather than a detail of theirs: a store whose only
/// sealed payload is a dedup key — every memory in it hard-forgotten, which
/// drops the texts and keeps the keys — would otherwise be stamped at the
/// current binding and then fail per row.
///
/// Both `MemoryPayload` variants count: a space-sealed key is bound to the
/// same authenticated encoding as a subject-sealed one.
///
/// # Errors
/// [`crate::storage_version::SchemaError`] on a redb failure.
pub fn holds_sealed_dedup_keys(
    db: &redb::Database,
) -> Result<bool, crate::storage_version::SchemaError> {
    use redb::ReadableDatabase;

    let rtxn = db.begin_read()?;
    match rtxn.open_table(DEDUP_MAC_KEYS_TABLE) {
        Ok(t) => {
            if let Some(entry) = t.iter()?.next() {
                match entry?.1.value() {
                    MemoryPayload::Subject(_) | MemoryPayload::Space(_) => return Ok(true),
                }
            }
            Ok(false)
        }
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use brain_core::ShardId;
    use redb::{ReadableDatabase, ReadableTableMetadata};
    use tempfile::TempDir;
    use uuid::Uuid;

    const NS: u32 = 7;

    fn fresh_db() -> (TempDir, redb::Database) {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("fp.redb");
        let db = redb::Database::create(&path).expect("open");
        (dir, db)
    }

    fn space(seed: u8) -> SpaceId {
        SpaceId(Uuid::from_bytes([seed; 16]))
    }

    fn subject(seed: u8) -> SubjectId {
        SubjectId::from_bytes([seed; 16])
    }

    fn memory(shard: ShardId, slot: u64) -> MemoryId {
        MemoryId::pack(shard.into(), slot, 1)
    }

    /// A key source holding data keys for both test subjects.
    fn keys() -> InMemoryEntityKeys {
        let mut k = InMemoryEntityKeys::new([0x5A; 32]);
        k.mint_subject(subject(1)).expect("mint alice");
        k.mint_subject(subject(2)).expect("mint bob");
        k
    }

    #[test]
    fn dedup_mac_in_write_does_not_mint_absent_keys() {
        let (_dir, db) = fresh_db();
        let keys = keys();
        let txn = db.begin_write().unwrap();
        for partition in [None, Some(subject(1))] {
            assert!(
                dedup_mac_in_write(&txn, Some(&keys), NS, space(1), partition)
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(
            txn.open_table(DEDUP_MAC_KEYS_TABLE).unwrap().len().unwrap(),
            0
        );
        txn.commit().unwrap();
    }

    #[test]
    fn dedup_mac_in_write_reuses_existing_keys_without_changing_partitions() {
        for partition in [None, Some(subject(1))] {
            let (_dir, db) = fresh_db();
            let keys = keys();
            let hash = content_hash("existing transaction-bound content");
            let txn = db.begin_write().unwrap();
            let expected = ensure_dedup_mac(&txn, Some(&keys), NS, space(1), partition)
                .unwrap()
                .digest(&hash);
            let before = stored_key_in_write(&txn, space(1), partition).unwrap();
            for _ in 0..2 {
                let actual = dedup_mac_in_write(&txn, Some(&keys), NS, space(1), partition)
                    .unwrap()
                    .unwrap();
                assert_eq!(actual.digest(&hash), expected);
            }
            assert!(
                dedup_mac_in_write(&txn, Some(&keys), NS, space(2), partition)
                    .unwrap()
                    .is_none()
            );
            assert!(stored_key_in_write(&txn, space(1), partition).unwrap() == before);
            assert_eq!(
                txn.open_table(DEDUP_MAC_KEYS_TABLE).unwrap().len().unwrap(),
                1
            );
            txn.commit().unwrap();
            let read = db.begin_read().unwrap();
            assert_eq!(
                dedup_mac(&read, Some(&keys), NS, space(1), partition)
                    .unwrap()
                    .unwrap()
                    .digest(&hash),
                expected,
            );
        }
    }

    #[test]
    fn dedup_mac_in_write_refuses_destroyed_subject_without_replacing_key() {
        let (_dir, db) = fresh_db();
        let mut keys = keys();
        let txn = db.begin_write().unwrap();
        ensure_dedup_mac(&txn, Some(&keys), NS, space(1), Some(subject(1))).unwrap();
        let before = stored_key_in_write(&txn, space(1), Some(subject(1))).unwrap();
        keys.destroy_subject(subject(1));
        assert!(matches!(
            dedup_mac_in_write(&txn, Some(&keys), NS, space(1), Some(subject(1))),
            Err(DedupKeyError::NoSubjectKey)
        ));
        assert!(stored_key_in_write(&txn, space(1), Some(subject(1))).unwrap() == before);
        assert_eq!(
            txn.open_table(DEDUP_MAC_KEYS_TABLE).unwrap().len().unwrap(),
            1
        );
        txn.commit().unwrap();
    }

    #[test]
    fn key_packing_is_deterministic_and_partitions_by_space_and_subject() {
        let mac = [9u8; 32];
        let a = fingerprint_key(space(1), Some(subject(1)), &mac);
        assert_eq!(a, fingerprint_key(space(1), Some(subject(1)), &mac));

        assert_ne!(
            a,
            fingerprint_key(space(2), Some(subject(1)), &mac),
            "different space → different key",
        );
        assert_ne!(
            a,
            fingerprint_key(space(1), Some(subject(2)), &mac),
            "different subject → different key",
        );
        assert_ne!(
            a,
            fingerprint_key(space(1), None, &mac),
            "the subjectless partition is its own",
        );
        assert_ne!(
            a,
            fingerprint_key(space(1), Some(subject(1)), &[8u8; 32]),
            "different digest → different key",
        );
    }

    #[test]
    fn content_hash_stable_across_calls() {
        assert_eq!(content_hash("hello world"), content_hash("hello world"));
        assert_ne!(content_hash("hello world"), content_hash("hello  world"));
    }

    /// The semantics §4c r1 chooses: two subjects saying the same thing are
    /// two facts, not one. They are in different partitions AND under
    /// different MAC keys, so neither the key nor the digest collides.
    #[test]
    fn the_same_text_from_two_subjects_shares_no_digest() {
        let (_dir, db) = fresh_db();
        let keys = keys();
        let hash = content_hash("Priya Patel works at Acme Corp");

        let (alice_mac, bob_mac) = {
            let wtxn = db.begin_write().unwrap();
            let a = ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(1)))
                .expect("alice key");
            let b = ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(2)))
                .expect("bob key");
            let out = (a.digest(&hash), b.digest(&hash));
            wtxn.commit().unwrap();
            out
        };

        assert_ne!(
            alice_mac, bob_mac,
            "one subject's digest must not name another's content",
        );
        assert_ne!(
            fingerprint_key(space(1), Some(subject(1)), &alice_mac),
            fingerprint_key(space(1), Some(subject(2)), &bob_mac),
        );
    }

    /// The membership oracle, closed. Without the partition's key there is
    /// no digest to probe with, so holding the index tells an attacker
    /// nothing about what text it indexes.
    #[test]
    fn a_probe_needs_the_partitions_key() {
        let (_dir, db) = fresh_db();
        let keys = keys();

        let rtxn = db.begin_read().unwrap();
        assert!(
            dedup_mac(&rtxn, Some(&keys), NS, space(1), Some(subject(1)))
                .expect("no key is not an error")
                .is_none(),
            "a partition nothing was filed in holds no key",
        );
    }

    /// Erasure destroys the data key the MAC key is sealed under. The
    /// digests stay in the file and stop meaning anything, because nothing
    /// can recompute one.
    #[test]
    fn a_destroyed_subject_key_makes_its_digests_incomputable() {
        let (_dir, db) = fresh_db();
        let mut keys = keys();

        {
            let wtxn = db.begin_write().unwrap();
            ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(1))).expect("mint");
            wtxn.commit().unwrap();
        }

        keys.destroy_subject(subject(1));

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            dedup_mac(&rtxn, Some(&keys), NS, space(1), Some(subject(1))).unwrap_err(),
            DedupKeyError::NoSubjectKey,
            "an erased subject's key is unreachable, and that is not a miss",
        );
    }

    /// A key row present that will not open refuses. Reading it as "no
    /// match" would admit a duplicate write, which is a correctness bug.
    #[test]
    fn a_key_row_that_will_not_open_is_an_error_not_a_miss() {
        let (_dir, db) = fresh_db();
        let keys = keys();

        // Seal Bob's partition's key, then file it under Alice's row. The
        // binding names Bob's subject, so it does not open there.
        {
            let wtxn = db.begin_write().unwrap();
            let bobs = {
                let aad = dedup_mac_key_aad(NS, space(1), Some(subject(2)));
                MemoryPayload::Subject(
                    keys.seal_subject_payload(subject(2), &aad, &[3u8; DEDUP_MAC_KEY_LEN])
                        .expect("seal"),
                )
            };
            let mut t = wtxn.open_table(DEDUP_MAC_KEYS_TABLE).unwrap();
            t.insert(&dedup_mac_key_row(space(1), Some(subject(1))), &bobs)
                .unwrap();
            drop(t);
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            dedup_mac(&rtxn, Some(&keys), NS, space(1), Some(subject(1))).unwrap_err(),
            DedupKeyError::Unreadable,
        );
    }

    /// A space-sealed key in a subject partition is refused rather than read
    /// the other way: a seal that could fall back to another key is not a
    /// seal.
    #[test]
    fn a_space_sealed_key_does_not_open_in_a_subject_partition() {
        let (_dir, db) = fresh_db();
        let keys = keys();

        {
            let wtxn = db.begin_write().unwrap();
            let aad = dedup_mac_key_aad(NS, space(1), None);
            let spaced = MemoryPayload::Space(
                keys.seal_space_payload(&aad, &[4u8; DEDUP_MAC_KEY_LEN])
                    .expect("seal"),
            );
            let mut t = wtxn.open_table(DEDUP_MAC_KEYS_TABLE).unwrap();
            t.insert(&dedup_mac_key_row(space(1), Some(subject(1))), &spaced)
                .unwrap();
            drop(t);
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            dedup_mac(&rtxn, Some(&keys), NS, space(1), Some(subject(1))).unwrap_err(),
            DedupKeyError::VariantMismatch,
        );
    }

    /// The key is minted once and read back after. A second write must
    /// digest the same text to the same entry, or dedup stops working on the
    /// second encode.
    #[test]
    fn the_minted_key_is_stable_across_transactions() {
        let (_dir, db) = fresh_db();
        let keys = keys();
        let hash = content_hash("stable");

        let first = {
            let wtxn = db.begin_write().unwrap();
            let mac =
                ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(1))).expect("mint");
            let d = mac.digest(&hash);
            wtxn.commit().unwrap();
            d
        };
        let second = {
            let wtxn = db.begin_write().unwrap();
            let mac = ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(1)))
                .expect("reuse");
            let d = mac.digest(&hash);
            wtxn.commit().unwrap();
            d
        };
        assert_eq!(first, second);

        let rtxn = db.begin_read().unwrap();
        let read = dedup_mac(&rtxn, Some(&keys), NS, space(1), Some(subject(1)))
            .expect("read")
            .expect("present");
        assert_eq!(read.digest(&hash), first);
    }

    /// The subjectless partition — the delegated, hosted write — dedups
    /// under the space-level payload key. Cover and not erasure: a purge
    /// reaches it and no subject erasure can name it.
    #[test]
    fn the_subjectless_partition_keys_under_the_space_payload_key() {
        let (_dir, db) = fresh_db();
        let mut keys = keys();
        let hash = content_hash("a delegated write");

        let digest = {
            let wtxn = db.begin_write().unwrap();
            let mac = ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), None).expect("mint");
            let d = mac.digest(&hash);
            wtxn.commit().unwrap();
            d
        };

        keys.destroy_subject(subject(1));
        {
            let rtxn = db.begin_read().unwrap();
            let mac = dedup_mac(&rtxn, Some(&keys), NS, space(1), None)
                .expect("read")
                .expect("present");
            assert_eq!(
                mac.digest(&hash),
                digest,
                "a subject's erasure does not reach the subjectless partition",
            );
        }

        keys.destroy_space();
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            dedup_mac(&rtxn, Some(&keys), NS, space(1), None).unwrap_err(),
            DedupKeyError::NoSpaceKey,
            "a purge is this partition's remedy",
        );
    }

    #[test]
    fn removing_a_partitions_key_leaves_the_other_partitions() {
        let (_dir, db) = fresh_db();
        let keys = keys();

        {
            let wtxn = db.begin_write().unwrap();
            ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(1))).unwrap();
            ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(2))).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.begin_write().unwrap();
            assert!(remove_dedup_mac_key(&wtxn, space(1), Some(subject(1))).unwrap());
            assert!(!remove_dedup_mac_key(&wtxn, space(1), Some(subject(1))).unwrap());
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        assert!(
            dedup_mac(&rtxn, Some(&keys), NS, space(1), Some(subject(1)))
                .unwrap()
                .is_none()
        );
        assert!(
            dedup_mac(&rtxn, Some(&keys), NS, space(1), Some(subject(2)))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn the_gate_sees_a_store_whose_only_seal_is_a_dedup_key() {
        let (_dir, db) = fresh_db();
        let keys = keys();

        assert!(!holds_sealed_dedup_keys(&db).unwrap());
        {
            let wtxn = db.begin_write().unwrap();
            ensure_dedup_mac(&wtxn, Some(&keys), NS, space(1), Some(subject(1))).unwrap();
            wtxn.commit().unwrap();
        }
        assert!(
            holds_sealed_dedup_keys(&db).unwrap(),
            "the format-stamp gate must refuse a store sealed under an older binding \
             even when a dedup key is the only seal in it",
        );
    }

    /// Regression for the 2026-05-20 panic. redb hands `from_bytes` a
    /// `&[u8]` borrowed from the backing page at arbitrary alignment,
    /// frequently 4 instead of 8. The earlier `check_archived_root`
    /// path rejected anything not 8-aligned, which manifested as a
    /// shard-killing panic on the second dedup lookup of the session
    /// (the first one happened to land aligned, the second didn't).
    /// Force the path on a deliberately-misaligned slice.
    #[test]
    fn from_bytes_handles_misaligned_input() {
        use redb::Value;

        let entry = FingerprintEntry::new(memory(0, 17), 1_700_000_000_000_000_000);
        let bytes = <FingerprintEntry as Value>::as_bytes(&entry);

        let mut misaligned = vec![0u8; bytes.len() + 1];
        misaligned[1..].copy_from_slice(&bytes);

        let decoded = <FingerprintEntry as Value>::from_bytes(&misaligned[1..]);
        assert_eq!(decoded, entry);
    }

    #[test]
    fn round_trip_insert_get_remove() {
        let (_dir, db) = fresh_db();
        let key = fingerprint_key(space(1), Some(subject(1)), &[0xAB; 32]);
        let mid = memory(0, 42);
        let entry = FingerprintEntry::new(mid, 1_700_000_000_000_000_000);

        {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(FINGERPRINTS_TABLE).unwrap();
                t.insert(key, entry).unwrap();
            }
            wtxn.commit().unwrap();
        }
        {
            let rtxn = db.begin_read().unwrap();
            let t = rtxn.open_table(FINGERPRINTS_TABLE).unwrap();
            let got = t.get(key).unwrap().expect("present").value();
            assert_eq!(got.memory_id(), mid);
            assert_eq!(got.inserted_at_unix_nanos, entry.inserted_at_unix_nanos);
        }
        {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(FINGERPRINTS_TABLE).unwrap();
                let removed = t.remove(key).unwrap();
                assert!(removed.is_some());
            }
            wtxn.commit().unwrap();
        }
        {
            let rtxn = db.begin_read().unwrap();
            let t = rtxn.open_table(FINGERPRINTS_TABLE).unwrap();
            assert!(t.get(key).unwrap().is_none());
        }
    }

    /// One subject's prefix is exactly that subject's entries. This is the
    /// enumeration §9a phase 1 walks, and it must not reach a neighbour.
    #[test]
    fn a_partitions_bounds_enclose_only_its_own_entries() {
        let (_dir, db) = fresh_db();
        let mine = fingerprint_key(space(1), Some(subject(1)), &[0x01; 32]);
        let also_mine = fingerprint_key(space(1), Some(subject(1)), &[0xFE; 32]);
        let theirs = fingerprint_key(space(1), Some(subject(2)), &[0x01; 32]);
        let delegated = fingerprint_key(space(1), None, &[0x01; 32]);

        {
            let wtxn = db.begin_write().unwrap();
            let mut t = wtxn.open_table(FINGERPRINTS_TABLE).unwrap();
            for (i, k) in [mine, also_mine, theirs, delegated].iter().enumerate() {
                t.insert(k, FingerprintEntry::new(memory(0, i as u64 + 1), 1))
                    .unwrap();
            }
            drop(t);
            wtxn.commit().unwrap();
        }

        let (low, high) = partition_bounds(space(1), Some(subject(1)));
        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(FINGERPRINTS_TABLE).unwrap();
        let found: Vec<[u8; 64]> = t
            .range(low..=high)
            .unwrap()
            .map(|e| e.unwrap().0.value())
            .collect();
        assert_eq!(found, vec![mine, also_mine]);
    }
}
