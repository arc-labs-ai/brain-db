//! Lexical postings: the term index of one generation's records database,
//! kept in the same transaction that commits the rows it indexes.
//!
//! ## What is stored
//!
//! - [`LEXICAL_POSTINGS_TABLE`]: term digest to the memories containing the
//!   term.
//! - [`LEXICAL_FORWARD_TABLE`]: memory to the term digests it was filed
//!   under. Removing a memory reads this table, so a removal needs neither
//!   the term key nor a tokenizer.
//! - [`LEXICAL_KEY_TABLE`] and [`LEXICAL_STAMP_TABLE`]: the generation's
//!   term key, sealed under the space payload ring, and the stamp naming
//!   the analyzer and key the postings were built under.
//!
//! ## The digest is keyed, and the key is erasable
//!
//! A bare term hash is a membership oracle: anyone who can hash a guess can
//! test whether a word was ever written, and the hash outlives the text. A
//! [`TermDigest`] exists only as the output of a [`LexicalTermKey`]. The key
//! is 256-bit stored random, sealed under the space payload ring and stored
//! beside the rows, so destroying the ring closes the oracle together with
//! the text.
//!
//! ## Stamp
//!
//! The stamp records the analyzer language, the tokenizer version and the
//! id of the key. A generation without a stamp, or with one that differs
//! from the analyzer in use, has no usable postings: the lexical lane
//! refuses with [`LexicalPostingsError`] and never reads a partial index.

use std::fmt;

use brain_core::{MemoryId, SpaceId};
use redb::{
    MultimapTableDefinition, MultimapValue, ReadableDatabase, ReadableMultimapTable, ReadableTable,
    TableDefinition,
};
use zeroize::Zeroizing;

use super::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys};
use super::memory_payload::MemoryPayload;
use crate::row_aad::{push_hex, SPACE_KEYED};

/// Term digest to the memories containing the term.
pub const LEXICAL_POSTINGS_TABLE: MultimapTableDefinition<'static, [u8; 32], [u8; 16]> =
    MultimapTableDefinition::new("lexical_postings");

/// Memory to the term digests it was filed under.
pub const LEXICAL_FORWARD_TABLE: MultimapTableDefinition<'static, [u8; 16], [u8; 32]> =
    MultimapTableDefinition::new("lexical_forward");

/// The sealed term key. One row, [`SINGLETON_ROW`].
pub const LEXICAL_KEY_TABLE: TableDefinition<'static, u8, MemoryPayload> =
    TableDefinition::new("lexical_key");

/// The stamp the postings were built under. One row, [`SINGLETON_ROW`].
pub const LEXICAL_STAMP_TABLE: TableDefinition<'static, u8, &'static [u8]> =
    TableDefinition::new("lexical_stamp");

const SINGLETON_ROW: u8 = 0;

/// Bytes in a term key: one data key's worth, from the same generator.
pub const LEXICAL_TERM_KEY_LEN: usize = brain_crypto::DATA_KEY_LEN;

/// Bytes in a key id.
pub const LEXICAL_KEY_ID_LEN: usize = 16;

const LEXICAL_KEY_PURPOSE: &str = "brain:lexical-term-key:v1";
const TERM_DIGEST_DOMAIN: &[u8] = b"brain:lexical-term:v1";

/// The term key one generation's digests are computed under.
///
/// Zeroized on drop and never printed: whoever holds it can compute a probe
/// for any word. Neither `Clone` nor `Debug`-revealing.
pub struct LexicalTermKey {
    id: [u8; LEXICAL_KEY_ID_LEN],
    material: Zeroizing<[u8; LEXICAL_TERM_KEY_LEN]>,
}

impl fmt::Debug for LexicalTermKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LexicalTermKey(..)")
    }
}

impl LexicalTermKey {
    /// The id the stamp names this key by.
    #[must_use]
    pub fn id(&self) -> [u8; LEXICAL_KEY_ID_LEN] {
        self.id
    }

    /// The digest of one analyzed term.
    ///
    /// Domain-separated and length-prefixed, so a term cannot be presented
    /// as a different one by shifting bytes between fields.
    #[must_use]
    pub fn digest(&self, term: &str) -> TermDigest {
        let mut h = blake3::Hasher::new_keyed(&self.material);
        h.update(TERM_DIGEST_DOMAIN);
        h.update(&(term.len() as u64).to_be_bytes());
        h.update(term.as_bytes());
        TermDigest(*h.finalize().as_bytes())
    }
}

/// A keyed digest of one term. Constructible only by [`LexicalTermKey::digest`];
/// equal within one key and unrelated across keys.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TermDigest([u8; 32]);

impl fmt::Debug for TermDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TermDigest(..)")
    }
}

impl TermDigest {
    /// The digest bytes, as stored.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// The analyzer a generation's postings were built under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalAnalyzerStamp {
    language: String,
    tokenizer_version: u32,
}

impl LexicalAnalyzerStamp {
    /// A stamp for `language` analyzed by tokenizer `tokenizer_version`.
    #[must_use]
    pub fn new(language: impl Into<String>, tokenizer_version: u32) -> Self {
        Self {
            language: language.into(),
            tokenizer_version,
        }
    }

    /// The analyzer language.
    #[must_use]
    pub fn language(&self) -> &str {
        &self.language
    }

    /// The tokenizer version.
    #[must_use]
    pub const fn tokenizer_version(&self) -> u32 {
        self.tokenizer_version
    }
}

/// The stored stamp: an analyzer and the id of the key its digests use.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StoredStamp {
    analyzer: LexicalAnalyzerStamp,
    key_id: [u8; LEXICAL_KEY_ID_LEN],
}

impl StoredStamp {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(LEXICAL_KEY_ID_LEN + 4 + self.analyzer.language.len());
        out.extend_from_slice(&self.key_id);
        out.extend_from_slice(&self.analyzer.tokenizer_version.to_be_bytes());
        out.extend_from_slice(self.analyzer.language.as_bytes());
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, LexicalPostingsError> {
        if bytes.len() < LEXICAL_KEY_ID_LEN + 4 {
            return Err(LexicalPostingsError::MalformedStamp);
        }
        let (id, rest) = bytes.split_at(LEXICAL_KEY_ID_LEN);
        let (version, language) = rest.split_at(4);
        let language = String::from_utf8(language.to_vec())
            .map_err(|_| LexicalPostingsError::MalformedStamp)?;
        Ok(Self {
            analyzer: LexicalAnalyzerStamp::new(
                language,
                u32::from_be_bytes(version.try_into().expect("split at 4")),
            ),
            key_id: id.try_into().expect("split at key id length"),
        })
    }
}

/// Why the postings or their key cannot be used.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum LexicalPostingsError {
    /// No stamp: the generation's postings were never built.
    #[error("lexical postings stamp is absent")]
    StampAbsent,

    /// The stamp names a different analyzer than the one in use.
    #[error(
        "lexical postings were built by {found_language} v{found_version}, \
         analyzer in use is {expected_language} v{expected_version}"
    )]
    StampMismatch {
        /// Language in the stamp.
        found_language: String,
        /// Tokenizer version in the stamp.
        found_version: u32,
        /// Language of the analyzer in use.
        expected_language: String,
        /// Tokenizer version of the analyzer in use.
        expected_version: u32,
    },

    /// The stamp row does not decode, which only a corrupt file produces.
    #[error("lexical postings stamp is malformed")]
    MalformedStamp,

    /// The stamp exists with no key row: the key was removed.
    #[error("lexical term key is absent")]
    KeyAbsent,

    /// No key source was supplied, or the space payload ring it seals under
    /// is absent or destroyed.
    #[error("no space-level payload key")]
    NoSpaceKey,

    /// The sealed key did not open: a wrong ring, a tampered row or a seal
    /// made for another space.
    #[error("lexical term key did not open")]
    KeyUnreadable,

    /// The key row is not space-sealed.
    #[error("lexical term key variant does not match the space ring")]
    VariantMismatch,

    /// The opened key is not key-sized, or names a different key id than the
    /// stamp.
    #[error("lexical term key does not match its stamp")]
    KeyStampMismatch,

    /// redb failed; the message is the cause.
    #[error("storage: {0}")]
    Storage(String),
}

impl From<MentionKeyError> for LexicalPostingsError {
    fn from(e: MentionKeyError) -> Self {
        match e {
            MentionKeyError::NoSpaceKey | MentionKeyError::NoSubjectKey => Self::NoSpaceKey,
            _ => Self::KeyUnreadable,
        }
    }
}

fn storage(e: impl fmt::Display) -> LexicalPostingsError {
    LexicalPostingsError::Storage(e.to_string())
}

fn key_aad(namespace_id: u32, space_id: SpaceId) -> RowAad {
    let space_bytes: [u8; 16] = space_id.into();
    let mut row = String::with_capacity(40);
    push_hex(&mut row, &space_bytes);
    row.push(':');
    row.push_str(SPACE_KEYED);
    RowAad::new(namespace_id.to_string(), row, LEXICAL_KEY_PURPOSE)
}

fn check_stamp(
    stored: &StoredStamp,
    expected: &LexicalAnalyzerStamp,
) -> Result<(), LexicalPostingsError> {
    if &stored.analyzer == expected {
        return Ok(());
    }
    Err(LexicalPostingsError::StampMismatch {
        found_language: stored.analyzer.language.clone(),
        found_version: stored.analyzer.tokenizer_version,
        expected_language: expected.language.clone(),
        expected_version: expected.tokenizer_version,
    })
}

fn open_key(
    payload: &MemoryPayload,
    stamp: &StoredStamp,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
) -> Result<LexicalTermKey, LexicalPostingsError> {
    let keys = keys.ok_or(LexicalPostingsError::NoSpaceKey)?;
    let MemoryPayload::Space(sealed) = payload else {
        return Err(LexicalPostingsError::VariantMismatch);
    };
    let plain = keys.open_space_payload(&key_aad(namespace_id, space_id), sealed)?;
    if plain.len() != LEXICAL_KEY_ID_LEN + LEXICAL_TERM_KEY_LEN {
        return Err(LexicalPostingsError::KeyStampMismatch);
    }
    let (id, material) = plain.split_at(LEXICAL_KEY_ID_LEN);
    if id != stamp.key_id {
        return Err(LexicalPostingsError::KeyStampMismatch);
    }
    let material: [u8; LEXICAL_TERM_KEY_LEN] = material.try_into().expect("length checked above");
    Ok(LexicalTermKey {
        id: stamp.key_id,
        material: Zeroizing::new(material),
    })
}

/// The term key, minting it and the stamp on the generation's first indexed
/// write.
///
/// The key is sealed under the space payload ring in this same transaction,
/// so the postings and the key that can recompute them commit together. An
/// existing stamp must match `analyzer`.
///
/// # Errors
/// [`LexicalPostingsError`] when the stamp differs from `analyzer`, the ring
/// is absent or cannot open the stored key, or redb fails. Nothing is
/// written on error.
pub fn ensure_lexical_key(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
    analyzer: &LexicalAnalyzerStamp,
) -> Result<LexicalTermKey, LexicalPostingsError> {
    let stored = {
        let t = wtxn.open_table(LEXICAL_STAMP_TABLE).map_err(storage)?;
        let row = t.get(&SINGLETON_ROW).map_err(storage)?;
        row.map(|g| StoredStamp::decode(g.value())).transpose()?
    };
    if let Some(stamp) = stored {
        check_stamp(&stamp, analyzer)?;
        let payload = {
            let t = wtxn.open_table(LEXICAL_KEY_TABLE).map_err(storage)?;
            let row = t.get(&SINGLETON_ROW).map_err(storage)?;
            row.map(|g| g.value())
        }
        .ok_or(LexicalPostingsError::KeyAbsent)?;
        return open_key(&payload, &stamp, keys, namespace_id, space_id);
    }

    let keys = keys.ok_or(LexicalPostingsError::NoSpaceKey)?;
    let material =
        brain_crypto::generate_data_key().map_err(|_| LexicalPostingsError::KeyUnreadable)?;
    let id_source =
        brain_crypto::generate_data_key().map_err(|_| LexicalPostingsError::KeyUnreadable)?;
    let mut key_id = [0u8; LEXICAL_KEY_ID_LEN];
    key_id.copy_from_slice(&id_source[..LEXICAL_KEY_ID_LEN]);

    let mut plain = Zeroizing::new(Vec::with_capacity(
        LEXICAL_KEY_ID_LEN + LEXICAL_TERM_KEY_LEN,
    ));
    plain.extend_from_slice(&key_id);
    plain.extend_from_slice(material.as_slice());
    let sealed = keys.seal_space_payload(&key_aad(namespace_id, space_id), &plain)?;
    let stamp = StoredStamp {
        analyzer: analyzer.clone(),
        key_id,
    };
    {
        let mut t = wtxn.open_table(LEXICAL_KEY_TABLE).map_err(storage)?;
        t.insert(&SINGLETON_ROW, &MemoryPayload::Space(sealed))
            .map_err(storage)?;
    }
    {
        let mut t = wtxn.open_table(LEXICAL_STAMP_TABLE).map_err(storage)?;
        t.insert(&SINGLETON_ROW, stamp.encode().as_slice())
            .map_err(storage)?;
    }
    let mut bytes = [0u8; LEXICAL_TERM_KEY_LEN];
    bytes.copy_from_slice(material.as_slice());
    Ok(LexicalTermKey {
        id: key_id,
        material: Zeroizing::new(bytes),
    })
}

/// The term key of a generation whose postings exist, for a RECALL
/// snapshot. Mints nothing.
///
/// # Errors
/// [`LexicalPostingsError::StampAbsent`] when the postings were never built,
/// [`LexicalPostingsError::StampMismatch`] when they were built by another
/// analyzer, and the key errors of [`ensure_lexical_key`].
pub fn lexical_key(
    rtxn: &redb::ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
    analyzer: &LexicalAnalyzerStamp,
) -> Result<LexicalTermKey, LexicalPostingsError> {
    let stamp = read_stamp(rtxn)?;
    check_stamp(&stamp, analyzer)?;
    let payload = match rtxn.open_table(LEXICAL_KEY_TABLE) {
        Ok(t) => t.get(&SINGLETON_ROW).map_err(storage)?.map(|g| g.value()),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(e) => return Err(storage(e)),
    }
    .ok_or(LexicalPostingsError::KeyAbsent)?;
    open_key(&payload, &stamp, keys, namespace_id, space_id)
}

/// Whether the snapshot's postings exist and were built by `analyzer`,
/// without opening the key.
///
/// # Errors
/// [`LexicalPostingsError::StampAbsent`], [`LexicalPostingsError::StampMismatch`]
/// or a storage failure.
pub fn verify_stamp(
    rtxn: &redb::ReadTransaction,
    analyzer: &LexicalAnalyzerStamp,
) -> Result<(), LexicalPostingsError> {
    check_stamp(&read_stamp(rtxn)?, analyzer)
}

fn read_stamp(rtxn: &redb::ReadTransaction) -> Result<StoredStamp, LexicalPostingsError> {
    match rtxn.open_table(LEXICAL_STAMP_TABLE) {
        Ok(t) => {
            let row = t.get(&SINGLETON_ROW).map_err(storage)?;
            match row {
                Some(g) => StoredStamp::decode(g.value()),
                None => Err(LexicalPostingsError::StampAbsent),
            }
        }
        Err(redb::TableError::TableDoesNotExist(_)) => Err(LexicalPostingsError::StampAbsent),
        Err(e) => Err(storage(e)),
    }
}

/// File `id` under each digest, in both tables. Repeating a digest or
/// re-filing a memory changes nothing.
///
/// # Errors
/// [`LexicalPostingsError::Storage`] on a redb failure.
pub fn insert_terms(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    digests: &[TermDigest],
) -> Result<(), LexicalPostingsError> {
    let id_bytes = id.to_be_bytes();
    let mut postings = wtxn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?;
    let mut forward = wtxn
        .open_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?;
    for d in digests {
        postings.insert(d.as_bytes(), &id_bytes).map_err(storage)?;
        forward.insert(&id_bytes, d.as_bytes()).map_err(storage)?;
    }
    Ok(())
}

/// Remove every posting of `id`, using the forward table alone. Needs no
/// key and no tokenizer. Returns how many digests were removed; a memory
/// with none is a no-op.
///
/// # Errors
/// [`LexicalPostingsError::Storage`] on a redb failure.
pub fn remove_memory(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<usize, LexicalPostingsError> {
    let id_bytes = id.to_be_bytes();
    let mut forward = wtxn
        .open_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?;
    let mut digests = Vec::new();
    for v in forward.remove_all(&id_bytes).map_err(storage)? {
        digests.push(v.map_err(storage)?.value());
    }
    let mut postings = wtxn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?;
    for d in &digests {
        postings.remove(d, &id_bytes).map_err(storage)?;
    }
    Ok(digests.len())
}

/// The postings of a RECALL snapshot.
pub struct PostingsReader {
    table: Option<redb::ReadOnlyMultimapTable<[u8; 32], [u8; 16]>>,
}

impl PostingsReader {
    /// Open the postings table in `rtxn`. A snapshot with no table reads as
    /// empty; [`verify_stamp`] is what refuses an unbuilt generation.
    ///
    /// # Errors
    /// [`LexicalPostingsError::Storage`] on a redb failure.
    pub fn open(rtxn: &redb::ReadTransaction) -> Result<Self, LexicalPostingsError> {
        match rtxn.open_multimap_table(LEXICAL_POSTINGS_TABLE) {
            Ok(table) => Ok(Self { table: Some(table) }),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(Self { table: None }),
            Err(e) => Err(storage(e)),
        }
    }

    /// The memories filed under `digest`, in id order.
    ///
    /// # Errors
    /// [`LexicalPostingsError::Storage`] on a redb failure.
    pub fn memories(&self, digest: &TermDigest) -> Result<PostingIter<'_>, LexicalPostingsError> {
        let inner = match &self.table {
            Some(t) => Some(t.get(digest.as_bytes()).map_err(storage)?),
            None => None,
        };
        Ok(PostingIter { inner })
    }

    /// How many memories are filed under `digest` in this snapshot: one key
    /// lookup, and the count redb keeps with each posting list, so no posting
    /// is read. A digest never filed has zero.
    ///
    /// # Errors
    /// [`LexicalPostingsError::Storage`] on a redb failure.
    pub fn document_frequency(&self, digest: &TermDigest) -> Result<u64, LexicalPostingsError> {
        match &self.table {
            Some(t) => Ok(t.get(digest.as_bytes()).map_err(storage)?.len()),
            None => Ok(0),
        }
    }
}

/// The memories under one digest.
pub struct PostingIter<'a> {
    inner: Option<MultimapValue<'a, [u8; 16]>>,
}

impl Iterator for PostingIter<'_> {
    type Item = Result<MemoryId, LexicalPostingsError>;

    fn next(&mut self) -> Option<Self::Item> {
        let next = self.inner.as_mut()?.next()?;
        Some(
            next.map(|g| MemoryId::from_be_bytes(g.value()))
                .map_err(storage),
        )
    }
}

/// Whether the store holds a sealed lexical key, for the format-stamp gate
/// that lists the tables whose values are authenticated ciphertext.
///
/// # Errors
/// [`crate::storage_version::SchemaError`] on a redb failure.
pub fn holds_sealed_lexical_key(
    db: &redb::Database,
) -> Result<bool, crate::storage_version::SchemaError> {
    let rtxn = db.begin_read()?;
    match rtxn.open_table(LEXICAL_KEY_TABLE) {
        Ok(t) => Ok(t.iter()?.next().is_some()),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use brain_core::ShardId;
    use tempfile::TempDir;
    use uuid::Uuid;

    const NS: u32 = 7;

    fn fresh_db() -> (TempDir, redb::Database) {
        let dir = TempDir::new().expect("tempdir");
        let db = redb::Database::create(dir.path().join("lp.redb")).expect("open");
        (dir, db)
    }

    fn space(seed: u8) -> SpaceId {
        SpaceId(Uuid::from_bytes([seed; 16]))
    }

    fn analyzer() -> LexicalAnalyzerStamp {
        LexicalAnalyzerStamp::new("english", 1)
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(ShardId::from(1u16).into(), slot, 1)
    }

    fn mint(db: &redb::Database, keys: &InMemoryEntityKeys) -> LexicalTermKey {
        let w = db.begin_write().unwrap();
        let key = ensure_lexical_key(&w, Some(keys), NS, space(1), &analyzer()).unwrap();
        w.commit().unwrap();
        key
    }

    fn ids(db: &redb::Database, d: &TermDigest) -> Vec<MemoryId> {
        let r = db.begin_read().unwrap();
        PostingsReader::open(&r)
            .unwrap()
            .memories(d)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    #[test]
    fn insert_then_lookup() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let (cat, dog) = (key.digest("cat"), key.digest("dog"));
        let w = db.begin_write().unwrap();
        insert_terms(&w, memory(1), &[cat, dog]).unwrap();
        insert_terms(&w, memory(2), &[cat, cat]).unwrap();
        w.commit().unwrap();
        assert_eq!(ids(&db, &cat), vec![memory(1), memory(2)]);
        assert_eq!(ids(&db, &dog), vec![memory(1)]);
        assert!(ids(&db, &key.digest("bird")).is_empty());
    }

    #[test]
    fn remove_memory_clears_both_tables() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let (cat, dog) = (key.digest("cat"), key.digest("dog"));
        let w = db.begin_write().unwrap();
        insert_terms(&w, memory(1), &[cat, dog]).unwrap();
        insert_terms(&w, memory(2), &[cat]).unwrap();
        w.commit().unwrap();

        let w = db.begin_write().unwrap();
        assert_eq!(remove_memory(&w, memory(1)).unwrap(), 2);
        assert_eq!(remove_memory(&w, memory(1)).unwrap(), 0);
        w.commit().unwrap();

        assert_eq!(ids(&db, &cat), vec![memory(2)]);
        assert!(ids(&db, &dog).is_empty());
        let r = db.begin_read().unwrap();
        let fwd = r.open_multimap_table(LEXICAL_FORWARD_TABLE).unwrap();
        assert_eq!(fwd.get(&memory(1).to_be_bytes()).unwrap().count(), 0);
        assert_eq!(fwd.get(&memory(2).to_be_bytes()).unwrap().count(), 1);
    }

    fn df(db: &redb::Database, d: &TermDigest) -> u64 {
        let r = db.begin_read().unwrap();
        PostingsReader::open(&r)
            .unwrap()
            .document_frequency(d)
            .unwrap()
    }

    #[test]
    fn document_frequency_counts_filed_memories() {
        let (_d, db) = fresh_db();
        {
            let r = db.begin_read().unwrap();
            let key = LexicalTermKey {
                id: [0; LEXICAL_KEY_ID_LEN],
                material: Zeroizing::new([1; LEXICAL_TERM_KEY_LEN]),
            };
            let reader = PostingsReader::open(&r).unwrap();
            assert_eq!(reader.document_frequency(&key.digest("x")).unwrap(), 0);
        }
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let (cat, dog) = (key.digest("cat"), key.digest("dog"));
        let w = db.begin_write().unwrap();
        for slot in 1..=300 {
            insert_terms(&w, memory(slot), &[cat]).unwrap();
        }
        insert_terms(&w, memory(1), &[dog, dog]).unwrap();
        w.commit().unwrap();
        assert_eq!(df(&db, &cat), 300);
        assert_eq!(df(&db, &cat), ids(&db, &cat).len() as u64);
        assert_eq!(df(&db, &dog), 1);
        assert_eq!(df(&db, &key.digest("bird")), 0);

        let w = db.begin_write().unwrap();
        remove_memory(&w, memory(1)).unwrap();
        remove_memory(&w, memory(2)).unwrap();
        w.commit().unwrap();
        assert_eq!(df(&db, &cat), 298);
        assert_eq!(df(&db, &dog), 0);
    }

    #[test]
    fn digests_are_keyed() {
        let keys_a = InMemoryEntityKeys::new([0x11; 32]);
        let (_d1, db1) = fresh_db();
        let (_d2, db2) = fresh_db();
        let a1 = mint(&db1, &keys_a);
        let a2 = mint(&db2, &keys_a);
        assert_eq!(a1.digest("cat"), a1.digest("cat"));
        assert_ne!(a1.digest("cat"), a1.digest("dog"));
        assert_ne!(a1.digest("cat"), a2.digest("cat"));
        assert_ne!(a1.id(), a2.id());
        assert_eq!(format!("{a1:?}"), "LexicalTermKey(..)");
    }

    #[test]
    fn key_round_trips_sealed() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let minted = mint(&db, &keys);
        let r = db.begin_read().unwrap();
        let opened = lexical_key(&r, Some(&keys), NS, space(1), &analyzer()).unwrap();
        assert_eq!(minted.id(), opened.id());
        assert_eq!(minted.digest("cat"), opened.digest("cat"));
        drop(r);
        let w = db.begin_write().unwrap();
        let again = ensure_lexical_key(&w, Some(&keys), NS, space(1), &analyzer()).unwrap();
        assert_eq!(again.digest("cat"), minted.digest("cat"));
        drop(w);
        assert!(holds_sealed_lexical_key(&db).unwrap());
    }

    #[test]
    fn lexical_key_refuses_wrong_ring() {
        let (_d, db) = fresh_db();
        mint(&db, &InMemoryEntityKeys::new([0x11; 32]));
        let r = db.begin_read().unwrap();
        let foreign = InMemoryEntityKeys::new([0x22; 32]);
        assert_eq!(
            lexical_key(&r, Some(&foreign), NS, space(1), &analyzer()).unwrap_err(),
            LexicalPostingsError::KeyUnreadable
        );
        let mut destroyed = InMemoryEntityKeys::new([0x11; 32]);
        destroyed.destroy_space();
        assert!(matches!(
            lexical_key(&r, Some(&destroyed), NS, space(1), &analyzer()).unwrap_err(),
            LexicalPostingsError::NoSpaceKey | LexicalPostingsError::KeyUnreadable
        ));
        assert_eq!(
            lexical_key(&r, None, NS, space(1), &analyzer()).unwrap_err(),
            LexicalPostingsError::NoSpaceKey
        );
        // A seal made for another space does not open here.
        assert_eq!(
            lexical_key(
                &r,
                Some(&InMemoryEntityKeys::new([0x11; 32])),
                NS,
                space(2),
                &analyzer()
            )
            .unwrap_err(),
            LexicalPostingsError::KeyUnreadable
        );
    }

    #[test]
    fn mint_refuses_without_ring_and_writes_nothing() {
        let (_d, db) = fresh_db();
        let w = db.begin_write().unwrap();
        assert_eq!(
            ensure_lexical_key(&w, None, NS, space(1), &analyzer()).unwrap_err(),
            LexicalPostingsError::NoSpaceKey
        );
        w.commit().unwrap();
        let r = db.begin_read().unwrap();
        assert_eq!(
            verify_stamp(&r, &analyzer()).unwrap_err(),
            LexicalPostingsError::StampAbsent
        );
    }

    #[test]
    fn postings_stamp_mismatch_refuses() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        mint(&db, &keys);
        let other = LexicalAnalyzerStamp::new("english", 2);
        let r = db.begin_read().unwrap();
        let err = verify_stamp(&r, &other).unwrap_err();
        assert!(matches!(
            err,
            LexicalPostingsError::StampMismatch {
                found_version: 1,
                expected_version: 2,
                ..
            }
        ));
        assert_eq!(
            lexical_key(&r, Some(&keys), NS, space(1), &other).unwrap_err(),
            err
        );
        drop(r);
        let w = db.begin_write().unwrap();
        assert_eq!(
            ensure_lexical_key(&w, Some(&keys), NS, space(1), &other).unwrap_err(),
            err
        );
    }

    #[test]
    fn postings_stamp_absent_refuses() {
        let (_d, db) = fresh_db();
        let r = db.begin_read().unwrap();
        assert_eq!(
            verify_stamp(&r, &analyzer()).unwrap_err(),
            LexicalPostingsError::StampAbsent
        );
        assert_eq!(
            lexical_key(&r, None, NS, space(1), &analyzer()).unwrap_err(),
            LexicalPostingsError::StampAbsent
        );
        assert!(ids_empty_on_unmaterialized(&r));
        assert!(!holds_sealed_lexical_key(&db).unwrap());
    }

    fn ids_empty_on_unmaterialized(r: &redb::ReadTransaction) -> bool {
        let key = LexicalTermKey {
            id: [0; LEXICAL_KEY_ID_LEN],
            material: Zeroizing::new([1; LEXICAL_TERM_KEY_LEN]),
        };
        PostingsReader::open(r)
            .unwrap()
            .memories(&key.digest("x"))
            .unwrap()
            .next()
            .is_none()
    }

    #[test]
    fn materialize_all_tables_creates_postings_tables() {
        let (_d, db) = fresh_db();
        let w = db.begin_write().unwrap();
        crate::tables::materialize_all_tables(&w).unwrap();
        w.commit().unwrap();
        let r = db.begin_read().unwrap();
        r.open_multimap_table(LEXICAL_POSTINGS_TABLE).unwrap();
        r.open_multimap_table(LEXICAL_FORWARD_TABLE).unwrap();
        r.open_table(LEXICAL_KEY_TABLE).unwrap();
        r.open_table(LEXICAL_STAMP_TABLE).unwrap();
    }
}
