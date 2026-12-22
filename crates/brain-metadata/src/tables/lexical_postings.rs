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
//! - [`LEXICAL_KEY_TABLE`] and [`LEXICAL_KEY_ID_TABLE`]: the sealed term key
//!   and the key identity required by the postings.
//! - Derived-term postings and their forward rows: the terms a memory's
//!   derivation states about it beyond its own text — its answered questions
//!   and the names it binds — as a field of their own. They never count
//!   toward a text length or the corpus totals, a term the text holds is
//!   never filed again as derived, and only a memory whose text is filed
//!   holds any.
//!
//! ## The digest is keyed, and the key is erasable
//!
//! A bare term hash is a membership oracle: anyone who can hash a guess can
//! test whether a word was ever written, and the hash outlives the text. A
//! [`TermDigest`] exists only as the output of a [`LexicalTermKey`]. The key
//! is 256-bit stored random, sealed under the space payload ring and stored
//! beside the rows, so destroying the ring closes the oracle together with
//! the text.

use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use brain_core::{MemoryId, SpaceId};
use redb::{
    MultimapTableDefinition, MultimapValue, ReadableMultimapTable, ReadableTable,
    ReadableTableMetadata, TableDefinition,
};
use zeroize::Zeroizing;

use super::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys};
use super::memory_payload::MemoryPayload;
use crate::row_aad::{push_hex, SPACE_KEYED};

type PostingValue = ([u8; 16], u32);
type ForwardValue = ([u8; 32], u32);

#[cfg(target_os = "linux")]
pub use crate::space_memory_search::{
    MemoryCandidateQuery, MemoryCandidateQueryError, MemoryCandidateReadError,
    MemoryCandidateReader,
};

#[cfg(target_os = "linux")]
struct LexicalMembership {
    table: redb::ReadOnlyMultimapTable<[u8; 16], ForwardValue>,
    body: Vec<TermDigest>,
    literal_speaker: Option<TermDigest>,
    literal: bool,
    speaker: Option<TermDigest>,
}

#[cfg(target_os = "linux")]
impl LexicalMembership {
    fn matches(&self, memory: MemoryId) -> Result<bool, LexicalPostingsError> {
        let mut terms_found = 0;
        let mut literal_speaker = false;
        let mut speaker = self.speaker.is_none();
        for row in self.table.get(memory.to_be_bytes()).map_err(storage)? {
            let (digest, frequency) = row.map_err(storage)?.value();
            let digest = TermDigest(digest);
            if frequency == 0 {
                literal_speaker |= self.literal_speaker == Some(digest);
                speaker |= self.speaker == Some(digest);
            } else if self.body.binary_search(&digest).is_ok() {
                terms_found += 1;
            }
            let body = !self.body.is_empty() && terms_found == self.body.len();
            if speaker && (!self.literal || literal_speaker || body) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(target_os = "linux")]
enum LexicalFilterState {
    All,
    Empty,
    Indexed(Box<LexicalMembership>),
}

/// Prepared term and speaker constraints for a pinned lexical snapshot.
#[cfg(target_os = "linux")]
pub struct LexicalCandidateFilter(LexicalFilterState);

#[cfg(target_os = "linux")]
impl LexicalCandidateFilter {
    pub fn open(
        txn: &redb::ReadTransaction,
        scope: crate::RowScope,
        keys: Option<&dyn SubjectDataKeys>,
        literal: Option<&(Vec<String>, String)>,
        speaker: Option<&str>,
    ) -> Result<Self, LexicalPostingsError> {
        if literal.is_none() && speaker.is_none() {
            return Ok(Self(LexicalFilterState::All));
        }
        let table = txn
            .open_multimap_table(LEXICAL_FORWARD_TABLE)
            .map_err(storage)?;
        let key = match lexical_key(txn, keys, scope.namespace_id, scope.space()) {
            Err(LexicalPostingsError::KeyAbsent) if table.is_empty().map_err(storage)? => {
                return Ok(Self(LexicalFilterState::Empty));
            }
            result => result?,
        };
        let mut body = Vec::new();
        let mut literal_speaker = None;
        if let Some((terms, name)) = literal {
            body.extend(terms.iter().map(|term| key.digest(term)));
            body.sort_unstable();
            body.dedup();
            if !name.is_empty() {
                literal_speaker = Some(key.speaker_digest(name));
            }
        }
        Ok(Self(LexicalFilterState::Indexed(Box::new(
            LexicalMembership {
                table,
                body,
                literal_speaker,
                literal: literal.is_some(),
                speaker: speaker.map(|name| key.speaker_digest(name)),
            },
        ))))
    }

    pub fn matches(&self, memory: MemoryId) -> Result<bool, LexicalPostingsError> {
        match &self.0 {
            LexicalFilterState::All => Ok(true),
            LexicalFilterState::Empty => Ok(false),
            LexicalFilterState::Indexed(index) => index.matches(memory),
        }
    }
}

/// Term digest to each memory and its term frequency.
pub const LEXICAL_POSTINGS_TABLE: MultimapTableDefinition<'static, [u8; 32], PostingValue> =
    MultimapTableDefinition::new("lexical_postings");

/// Memory to its term digests and their frequencies.
pub const LEXICAL_FORWARD_TABLE: MultimapTableDefinition<'static, [u8; 16], ForwardValue> =
    MultimapTableDefinition::new("lexical_forward");

// One length per indexed memory and one token total per generation.
const LENGTHS: TableDefinition<[u8; 16], u32> = TableDefinition::new("lexical_lengths");
const TOKEN_TOTAL: TableDefinition<u8, u64> = TableDefinition::new("lexical_token_total");
const SPEAKER_TOTAL: TableDefinition<u8, u64> = TableDefinition::new("lexical_speaker_total");
const DERIVED_POSTINGS: MultimapTableDefinition<[u8; 32], PostingValue> =
    MultimapTableDefinition::new("lexical_derived_postings");
const DERIVED_FORWARD: MultimapTableDefinition<[u8; 16], ForwardValue> =
    MultimapTableDefinition::new("lexical_derived_forward");
const SOFT_FORGOTTEN_FORWARD: MultimapTableDefinition<[u8; 16], ForwardValue> =
    MultimapTableDefinition::new("lexical_soft_forgotten_forward");
type SoftForgottenPosting = (u64, [u8; LEXICAL_KEY_ID_LEN], Option<u32>);
const SOFT_FORGOTTEN_LENGTHS: TableDefinition<[u8; 16], SoftForgottenPosting> =
    TableDefinition::new("lexical_soft_forgotten_lengths");

/// The sealed term key. One row, [`SINGLETON_ROW`].
pub const LEXICAL_KEY_TABLE: TableDefinition<'static, u8, MemoryPayload> =
    TableDefinition::new("lexical_key");

/// The key identity required by the postings. One row, [`SINGLETON_ROW`].
pub const LEXICAL_KEY_ID_TABLE: TableDefinition<'static, u8, [u8; LEXICAL_KEY_ID_LEN]> =
    TableDefinition::new("lexical_key_id");

const SINGLETON_ROW: u8 = 0;
const SPEAKER_MEMBERSHIP: u32 = 0;

/// Distinct derived terms one memory holds at most.
pub const MAX_DERIVED_TERMS: usize = 64;

/// Bytes in a term key: one data key's worth, from the same generator.
pub const LEXICAL_TERM_KEY_LEN: usize = brain_crypto::DATA_KEY_LEN;

/// Bytes in a key id.
pub const LEXICAL_KEY_ID_LEN: usize = 16;

const LEXICAL_KEY_PURPOSE: &str = "brain:lexical-term-key";
const TERM_DIGEST_DOMAIN: &[u8] = b"brain:lexical-term";
const SPEAKER_DIGEST_DOMAIN: &[u8] = b"brain:lexical-speaker";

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
    /// The id bound to the key material.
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
        self.digest_in(TERM_DIGEST_DOMAIN, term)
    }

    /// The digest of an exact normalized speaker name.
    #[must_use]
    pub fn speaker_digest(&self, speaker: &str) -> TermDigest {
        self.digest_in(SPEAKER_DIGEST_DOMAIN, speaker)
    }

    fn digest_in(&self, domain: &[u8], term: &str) -> TermDigest {
        let mut h = blake3::Hasher::new_keyed(&self.material);
        h.update(domain);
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

/// Why the postings or their key cannot be used.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum LexicalPostingsError {
    /// The index has no term key.
    #[error("lexical term key is absent")]
    KeyAbsent,

    /// The term key and its identity must be present together.
    #[error("lexical term key and key identity disagree")]
    IncompleteKey,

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

    /// The opened key has the wrong length or identity.
    #[error("lexical term key does not match its required identity")]
    KeyIdentityMismatch,

    /// The postings and corpus statistics disagree.
    #[error("inconsistent lexical corpus statistics")]
    CorpusStats,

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

fn open_key(
    payload: &MemoryPayload,
    key_id: [u8; LEXICAL_KEY_ID_LEN],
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
        return Err(LexicalPostingsError::KeyIdentityMismatch);
    }
    let (id, material) = plain.split_at(LEXICAL_KEY_ID_LEN);
    if id != key_id {
        return Err(LexicalPostingsError::KeyIdentityMismatch);
    }
    let material: [u8; LEXICAL_TERM_KEY_LEN] = material.try_into().expect("length checked above");
    Ok(LexicalTermKey {
        id: key_id,
        material: Zeroizing::new(material),
    })
}

/// Open the term key or mint it on the generation's first indexed write.
/// The key and its identity commit in the same transaction as the postings.
/// The caller aborts the transaction on error.
pub fn ensure_lexical_key(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
) -> Result<LexicalTermKey, LexicalPostingsError> {
    let mut identities = wtxn.open_table(LEXICAL_KEY_ID_TABLE).map_err(storage)?;
    let mut payloads = wtxn.open_table(LEXICAL_KEY_TABLE).map_err(storage)?;
    let key_id = identities
        .get(SINGLETON_ROW)
        .map_err(storage)?
        .map(|row| row.value());
    let payload = payloads
        .get(SINGLETON_ROW)
        .map_err(storage)?
        .map(|row| row.value());
    match (key_id, payload) {
        (Some(key_id), Some(payload)) => {
            return open_key(&payload, key_id, keys, namespace_id, space_id)
        }
        (None, None) => {}
        _ => return Err(LexicalPostingsError::IncompleteKey),
    }
    let keys = keys.ok_or(LexicalPostingsError::NoSpaceKey)?;
    if !wtxn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?
        .is_empty()
        .map_err(storage)?
        || !wtxn
            .open_multimap_table(LEXICAL_FORWARD_TABLE)
            .map_err(storage)?
            .is_empty()
            .map_err(storage)?
        || !wtxn
            .open_table(LENGTHS)
            .map_err(storage)?
            .is_empty()
            .map_err(storage)?
        || wtxn
            .open_table(TOKEN_TOTAL)
            .map_err(storage)?
            .get(SINGLETON_ROW)
            .map_err(storage)?
            .is_some()
    {
        return Err(LexicalPostingsError::IncompleteKey);
    }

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
    payloads
        .insert(SINGLETON_ROW, &MemoryPayload::Space(sealed))
        .map_err(storage)?;
    identities.insert(SINGLETON_ROW, key_id).map_err(storage)?;
    wtxn.open_table(TOKEN_TOTAL)
        .map_err(storage)?
        .insert(SINGLETON_ROW, 0)
        .map_err(storage)?;
    let mut bytes = [0u8; LEXICAL_TERM_KEY_LEN];
    bytes.copy_from_slice(material.as_slice());
    Ok(LexicalTermKey {
        id: key_id,
        material: Zeroizing::new(bytes),
    })
}

/// Open the generation's term key from the same snapshot as its postings.
pub fn lexical_key(
    rtxn: &redb::ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    namespace_id: u32,
    space_id: SpaceId,
) -> Result<LexicalTermKey, LexicalPostingsError> {
    let (key_id, payload) = read_key(rtxn)?;
    open_key(&payload.value(), key_id, keys, namespace_id, space_id)
}

/// Require the term key and its identity without decrypting the key.
pub fn require_lexical_key(rtxn: &redb::ReadTransaction) -> Result<(), LexicalPostingsError> {
    read_key(rtxn).map(|_| ())
}

fn read_key(
    rtxn: &redb::ReadTransaction,
) -> Result<
    (
        [u8; LEXICAL_KEY_ID_LEN],
        redb::OwnedAccessGuard<MemoryPayload>,
    ),
    LexicalPostingsError,
> {
    let key_id = match rtxn.open_table(LEXICAL_KEY_ID_TABLE) {
        Ok(table) => table
            .get(SINGLETON_ROW)
            .map_err(storage)?
            .map(|row| row.value()),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(storage(error)),
    };
    let payload = match rtxn.open_table(LEXICAL_KEY_TABLE) {
        Ok(table) => table.get_owned(SINGLETON_ROW).map_err(storage)?,
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(storage(error)),
    };
    match (key_id, payload) {
        (Some(key_id), Some(payload)) => Ok((key_id, payload)),
        (None, None) => Err(LexicalPostingsError::KeyAbsent),
        _ => Err(LexicalPostingsError::IncompleteKey),
    }
}

/// File the term occurrences of `id`. Re-filing keeps the maximum frequency
/// for each term. The caller aborts the transaction on any error.
pub fn insert_terms(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    digests: &[TermDigest],
) -> Result<(), LexicalPostingsError> {
    let id = id.to_be_bytes();
    let mut postings = wtxn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?;
    let mut forward = wtxn
        .open_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?;
    let mut lengths = wtxn.open_table(LENGTHS).map_err(storage)?;
    let previous = lengths.get(id).map_err(storage)?.map(|row| row.value());
    let existing = if previous.is_some() {
        forward
            .get(id)
            .map_err(storage)?
            .map(|row| row.map(|row| row.value()).map_err(storage))
            .collect::<Result<HashMap<_, _>, _>>()?
    } else {
        HashMap::new()
    };

    let mut sorted = digests.to_vec();
    sorted.sort_unstable();
    let mut length = previous.unwrap_or(0);
    for group in sorted.chunk_by(|a, b| a == b) {
        let digest = group[0].as_bytes();
        let count = u32::try_from(group.len()).map_err(|_| LexicalPostingsError::CorpusStats)?;
        let old = existing.get(digest).copied().unwrap_or(0);
        if count <= old {
            continue;
        }
        length = length
            .checked_add(count - old)
            .ok_or(LexicalPostingsError::CorpusStats)?;
        if old != 0 {
            postings.remove(digest, (id, old)).map_err(storage)?;
            forward.remove(id, (*digest, old)).map_err(storage)?;
        }
        postings.insert(digest, (id, count)).map_err(storage)?;
        forward.insert(id, (*digest, count)).map_err(storage)?;
    }
    if previous != Some(length) {
        update_token_total(wtxn, previous.unwrap_or(0), length)?;
        lengths.insert(id, length).map_err(storage)?;
    }
    Ok(())
}

/// File an exact speaker match outside the body corpus. The zero frequency
/// records membership without contributing to the document's token count.
/// The caller aborts the transaction on any error.
pub fn insert_speaker(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    digest: TermDigest,
) -> Result<(), LexicalPostingsError> {
    let id = id.to_be_bytes();
    let digest = *digest.as_bytes();
    let existed = wtxn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?
        .insert(digest, (id, SPEAKER_MEMBERSHIP))
        .map_err(storage)?;
    wtxn.open_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?
        .insert(id, (digest, SPEAKER_MEMBERSHIP))
        .map_err(storage)?;
    if !existed {
        update_speaker_total(wtxn, 0, 1)?;
    }
    Ok(())
}

/// Remove every posting of `id` without a term key or tokenizer.
/// Returns the number of distinct terms removed. The caller aborts on error.
pub fn remove_memory(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<usize, LexicalPostingsError> {
    erase_soft_forgotten(wtxn, id)?;
    remove_postings(wtxn, id, None)
}

/// Whether the text of `id` is filed: a memory that is forgotten, soft
/// forgotten or never indexed has no filed text.
pub fn memory_text_filed(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<bool, LexicalPostingsError> {
    Ok(wtxn
        .open_table(LENGTHS)
        .map_err(storage)?
        .get(id.to_be_bytes())
        .map_err(storage)?
        .is_some())
}

/// File `digests` as the derived terms of `id`, replacing every derived term
/// filed for it before, each with its number of occurrences. A term the
/// memory's text already holds is left out, terms past the first
/// [`MAX_DERIVED_TERMS`] distinct ones are left out, and a memory whose text
/// is not filed holds none. Returns the number of distinct terms filed. The
/// caller aborts the transaction on any error.
pub fn replace_derived_terms(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    digests: &[TermDigest],
) -> Result<usize, LexicalPostingsError> {
    remove_derived_terms(wtxn, id)?;
    if digests.is_empty() || !memory_text_filed(wtxn, id)? {
        return Ok(0);
    }
    let id = id.to_be_bytes();
    let text: HashSet<[u8; 32]> = wtxn
        .open_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?
        .get(id)
        .map_err(storage)?
        .filter_map(|row| match row {
            Ok(row) => {
                let (digest, count) = row.value();
                (count != SPEAKER_MEMBERSHIP).then_some(Ok(digest))
            }
            Err(error) => Some(Err(storage(error))),
        })
        .collect::<Result<_, _>>()?;
    let mut terms: Vec<([u8; 32], u32)> = Vec::new();
    for digest in digests {
        let digest = *digest.as_bytes();
        if text.contains(&digest) {
            continue;
        }
        match terms.iter().position(|(filed, _)| *filed == digest) {
            Some(at) => {
                terms[at].1 = terms[at]
                    .1
                    .checked_add(1)
                    .ok_or(LexicalPostingsError::CorpusStats)?;
            }
            None if terms.len() < MAX_DERIVED_TERMS => terms.push((digest, 1)),
            None => {}
        }
    }
    let mut postings = wtxn
        .open_multimap_table(DERIVED_POSTINGS)
        .map_err(storage)?;
    let mut forward = wtxn.open_multimap_table(DERIVED_FORWARD).map_err(storage)?;
    for (digest, count) in &terms {
        postings.insert(digest, (id, *count)).map_err(storage)?;
        forward.insert(id, (*digest, *count)).map_err(storage)?;
    }
    Ok(terms.len())
}

/// Remove every derived term of `id` without a term key or tokenizer.
/// Returns the number of distinct terms removed. The caller aborts on error.
pub fn remove_derived_terms(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<usize, LexicalPostingsError> {
    let id = id.to_be_bytes();
    let mut forward = wtxn.open_multimap_table(DERIVED_FORWARD).map_err(storage)?;
    let mut postings = wtxn
        .open_multimap_table(DERIVED_POSTINGS)
        .map_err(storage)?;
    let mut removed = 0;
    for entry in forward.remove_all(id).map_err(storage)? {
        let (digest, count) = entry.map_err(storage)?.value();
        if !postings.remove(digest, (id, count)).map_err(storage)? {
            return Err(LexicalPostingsError::CorpusStats);
        }
        removed += 1;
    }
    Ok(removed)
}

/// Move a source's exact postings out of the searchable corpus until restore.
pub fn soft_forget_memory(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    encoded_at_lsn: u64,
) -> Result<(), LexicalPostingsError> {
    remove_postings(wtxn, id, Some(encoded_at_lsn))?;
    Ok(())
}

fn remove_postings(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    archive_at: Option<u64>,
) -> Result<usize, LexicalPostingsError> {
    remove_derived_terms(wtxn, id)?;
    let id = id.to_be_bytes();
    let mut lengths = wtxn.open_table(LENGTHS).map_err(storage)?;
    let length = lengths.remove(id).map_err(storage)?.map(|row| row.value());
    let mut forward = wtxn
        .open_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?;
    let mut postings = wtxn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?;
    let mut removed = 0;
    let mut speakers_removed = 0;
    let mut archived = archive_at
        .map(|_| wtxn.open_multimap_table(SOFT_FORGOTTEN_FORWARD))
        .transpose()
        .map_err(storage)?;
    for entry in forward.remove_all(id).map_err(storage)? {
        let (digest, count) = entry.map_err(storage)?.value();
        if !postings.remove(digest, (id, count)).map_err(storage)? {
            return Err(LexicalPostingsError::CorpusStats);
        }
        removed += 1;
        speakers_removed += u64::from(count == SPEAKER_MEMBERSHIP);
        if let Some(archived) = archived.as_mut() {
            archived.insert(id, (digest, count)).map_err(storage)?;
        }
    }
    if speakers_removed != 0 {
        update_speaker_total(wtxn, speakers_removed, 0)?;
    }
    if let Some(length) = length {
        update_token_total(wtxn, length, 0)?;
    }
    if let Some(lsn) = archive_at.filter(|_| length.is_some() || removed != 0) {
        let key_id = posting_key_id(wtxn)?;
        wtxn.open_table(SOFT_FORGOTTEN_LENGTHS)
            .map_err(storage)?
            .insert(id, (lsn, key_id, length))
            .map_err(storage)?;
    }
    Ok(removed)
}

fn erase_soft_forgotten(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<(), LexicalPostingsError> {
    let id = id.to_be_bytes();
    let mut archived = wtxn.open_table(SOFT_FORGOTTEN_LENGTHS).map_err(storage)?;
    if archived.remove(id).map_err(storage)?.is_some() {
        wtxn.open_multimap_table(SOFT_FORGOTTEN_FORWARD)
            .map_err(storage)?
            .remove_all(id)
            .map_err(storage)?;
    }
    Ok(())
}

fn posting_key_id(
    wtxn: &redb::WriteTransaction,
) -> Result<[u8; LEXICAL_KEY_ID_LEN], LexicalPostingsError> {
    wtxn.open_table(LEXICAL_KEY_ID_TABLE)
        .map_err(storage)?
        .get(SINGLETON_ROW)
        .map_err(storage)?
        .map(|key| key.value())
        .ok_or(LexicalPostingsError::IncompleteKey)
}

/// Restore the checked source revision's original body and speaker memberships.
pub fn restore_memory(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    encoded_at_lsn: u64,
) -> Result<(), LexicalPostingsError> {
    let id = id.to_be_bytes();
    let mut lengths = wtxn.open_table(SOFT_FORGOTTEN_LENGTHS).map_err(storage)?;
    let Some((lsn, key, length)) = lengths.remove(id).map_err(storage)?.map(|row| row.value())
    else {
        return Ok(());
    };
    if lsn != encoded_at_lsn || key != posting_key_id(wtxn)? {
        return Err(LexicalPostingsError::KeyIdentityMismatch);
    }
    let mut archived = wtxn
        .open_multimap_table(SOFT_FORGOTTEN_FORWARD)
        .map_err(storage)?;
    let mut postings = wtxn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?;
    let mut forward = wtxn
        .open_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?;
    let mut speakers = 0;
    let mut tokens = 0;
    for entry in archived.remove_all(id).map_err(storage)? {
        let (digest, count) = entry.map_err(storage)?.value();
        if postings.insert(digest, (id, count)).map_err(storage)?
            || forward.insert(id, (digest, count)).map_err(storage)?
        {
            return Err(LexicalPostingsError::CorpusStats);
        }
        speakers += u64::from(count == SPEAKER_MEMBERSHIP);
        tokens += u64::from(count);
    }
    if tokens != u64::from(length.unwrap_or(0)) {
        return Err(LexicalPostingsError::CorpusStats);
    }
    if speakers != 0 {
        update_speaker_total(wtxn, 0, speakers)?;
    }
    if let Some(length) = length {
        if wtxn
            .open_table(LENGTHS)
            .map_err(storage)?
            .insert(id, length)
            .map_err(storage)?
            .is_some()
        {
            return Err(LexicalPostingsError::CorpusStats);
        }
        update_token_total(wtxn, 0, length)?;
    }
    Ok(())
}

/// Whether this row version still owns physical lexical membership.
pub fn has_memory_postings(
    txn: &redb::ReadTransaction,
    id: MemoryId,
) -> Result<bool, LexicalPostingsError> {
    let id = id.to_be_bytes();
    match txn.open_table(LENGTHS) {
        Ok(table) if table.get(id).map_err(storage)?.is_some() => return Ok(true),
        Ok(_) | Err(redb::TableError::TableDoesNotExist(_)) => {}
        Err(error) => return Err(storage(error)),
    }
    match txn.open_multimap_table(LEXICAL_FORWARD_TABLE) {
        Ok(table) => Ok(!table.get(id).map_err(storage)?.is_empty()),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(error) => Err(storage(error)),
    }
}

fn update_speaker_total(
    txn: &redb::WriteTransaction,
    removed: u64,
    added: u64,
) -> Result<(), LexicalPostingsError> {
    let mut table = txn.open_table(SPEAKER_TOTAL).map_err(storage)?;
    let count = table
        .get(SINGLETON_ROW)
        .map_err(storage)?
        .map_or(0, |row| row.value());
    let count = count
        .checked_sub(removed)
        .and_then(|count| count.checked_add(added))
        .ok_or(LexicalPostingsError::CorpusStats)?;
    table.insert(SINGLETON_ROW, count).map_err(storage)?;
    Ok(())
}

/// Whether this generation snapshot contains any speaker postings.
pub fn has_speaker_postings(rtxn: &redb::ReadTransaction) -> Result<bool, LexicalPostingsError> {
    match rtxn.open_table(SPEAKER_TOTAL) {
        Ok(table) => Ok(table
            .get(SINGLETON_ROW)
            .map_err(storage)?
            .is_some_and(|row| row.value() != 0)),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(error) => Err(storage(error)),
    }
}

fn update_token_total(
    txn: &redb::WriteTransaction,
    old: u32,
    new: u32,
) -> Result<(), LexicalPostingsError> {
    let mut table = txn.open_table(TOKEN_TOTAL).map_err(storage)?;
    let tokens = table
        .get(SINGLETON_ROW)
        .map_err(storage)?
        .map_or(0_u64, |row| row.value());
    let tokens = tokens
        .checked_sub(u64::from(old))
        .and_then(|tokens| tokens.checked_add(u64::from(new)))
        .ok_or(LexicalPostingsError::CorpusStats)?;
    table.insert(SINGLETON_ROW, tokens).map_err(storage)?;
    Ok(())
}

/// Whether a term held by `holders` of `documents` documents tells them
/// apart: some documents hold it, fewer than half. This is where the
/// Robertson–Spärck Jones relevance weight `ln((N − n + 0.5) / (n + 0.5))` is
/// positive; a term in half the documents or more is at least as likely in a
/// document that does not answer as in one that does. Robertson and Zaragoza,
/// "The Probabilistic Relevance Framework: BM25 and Beyond",
/// <https://doi.org/10.1561/1500000019>.
pub const fn term_tells_apart(holders: u64, documents: u64) -> bool {
    holders > 0 && holders.saturating_mul(2) < documents
}

/// The corpus statistics visible to one records snapshot.
#[derive(Clone, Copy)]
pub struct CorpusStats {
    documents: u64,
    tokens: u64,
}

impl CorpusStats {
    /// Number of indexed memories, including those with no tokens.
    pub const fn documents(self) -> u64 {
        self.documents
    }

    /// Average indexed token count per memory.
    pub fn average_length(self) -> f64 {
        if self.documents == 0 {
            0.0
        } else {
            self.tokens as f64 / self.documents as f64
        }
    }

    /// Adjust the totals for one document entering or leaving the read view.
    pub fn replace_document(
        self,
        old: Option<u32>,
        new: Option<u32>,
    ) -> Result<Self, LexicalPostingsError> {
        let documents = self
            .documents
            .checked_sub(u64::from(old.is_some()))
            .and_then(|count| count.checked_add(u64::from(new.is_some())))
            .ok_or(LexicalPostingsError::CorpusStats)?;
        let tokens = self
            .tokens
            .checked_sub(u64::from(old.unwrap_or(0)))
            .and_then(|count| count.checked_add(u64::from(new.unwrap_or(0))))
            .ok_or(LexicalPostingsError::CorpusStats)?;
        Ok(Self { documents, tokens })
    }

    /// Whether a term held by `frequency` of these documents tells them apart
    /// ([`term_tells_apart`]).
    pub const fn discriminates(self, frequency: u64) -> bool {
        term_tells_apart(frequency, self.documents)
    }

    /// Lucene's non-negative BM25 inverse document frequency.
    /// <https://lucene.apache.org/core/10_3_1/core/org/apache/lucene/search/similarities/BM25Similarity.html>
    pub fn inverse_document_frequency(self, frequency: u64) -> Result<f64, LexicalPostingsError> {
        let absent = self
            .documents
            .checked_sub(frequency)
            .ok_or(LexicalPostingsError::CorpusStats)?;
        Ok(((absent as f64 + 0.5) / (frequency as f64 + 0.5)).ln_1p())
    }
}

/// The postings of a RECALL snapshot.
pub struct PostingsReader {
    table: Option<redb::ReadOnlyMultimapTable<[u8; 32], PostingValue>>,
}

impl PostingsReader {
    /// Open the postings table in `rtxn`. A snapshot with no table reads as empty.
    pub fn open(rtxn: &redb::ReadTransaction) -> Result<Self, LexicalPostingsError> {
        match rtxn.open_multimap_table(LEXICAL_POSTINGS_TABLE) {
            Ok(table) => Ok(Self { table: Some(table) }),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(Self { table: None }),
            Err(e) => Err(storage(e)),
        }
    }

    /// Open document lengths and the corpus total from the query snapshot.
    pub fn corpus(
        &self,
        rtxn: &redb::ReadTransaction,
    ) -> Result<CorpusReader, LexicalPostingsError> {
        let lengths = match rtxn.open_table(LENGTHS) {
            Ok(table) => Some(table),
            Err(redb::TableError::TableDoesNotExist(_)) => None,
            Err(error) => return Err(storage(error)),
        };
        let documents = lengths
            .as_ref()
            .map_or(Ok(0), ReadableTableMetadata::len)
            .map_err(storage)?;
        let tokens = match rtxn.open_table(TOKEN_TOTAL) {
            Ok(table) => table
                .get(SINGLETON_ROW)
                .map_err(storage)?
                .ok_or(LexicalPostingsError::CorpusStats)?
                .value(),
            Err(redb::TableError::TableDoesNotExist(_)) if documents == 0 => 0,
            Err(error) => return Err(storage(error)),
        };
        if documents == 0 && tokens != 0 {
            return Err(LexicalPostingsError::CorpusStats);
        }
        Ok(CorpusReader {
            lengths,
            stats: CorpusStats { documents, tokens },
        })
    }

    /// The memories filed under `digest`, in id order.
    pub fn memories(&self, digest: &TermDigest) -> Result<PostingIter<'_>, LexicalPostingsError> {
        Ok(PostingIter(self.term_postings(digest)?))
    }

    /// Term frequencies and memory ids, in memory id order.
    pub fn term_postings(
        &self,
        digest: &TermDigest,
    ) -> Result<TermPostings<'_>, LexicalPostingsError> {
        let inner = self
            .table
            .as_ref()
            .map(|table| table.get(digest.as_bytes()))
            .transpose()
            .map_err(storage)?;
        Ok(TermPostings { inner })
    }

    /// Document frequency, from the posting-list count redb maintains.
    pub fn document_frequency(&self, digest: &TermDigest) -> Result<u64, LexicalPostingsError> {
        Ok(self.term_postings(digest)?.document_frequency())
    }
}

/// The derived-term postings of a RECALL snapshot: per term digest, each
/// memory holding it as a derived term and its occurrences there.
pub struct DerivedPostingsReader {
    table: Option<redb::ReadOnlyMultimapTable<[u8; 32], PostingValue>>,
}

impl DerivedPostingsReader {
    /// Open the derived postings in `rtxn`. A snapshot with none reads as empty.
    pub fn open(rtxn: &redb::ReadTransaction) -> Result<Self, LexicalPostingsError> {
        match rtxn.open_multimap_table(DERIVED_POSTINGS) {
            Ok(table) => Ok(Self { table: Some(table) }),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(Self { table: None }),
            Err(e) => Err(storage(e)),
        }
    }

    /// Occurrences and memory ids under `digest`, in memory id order.
    pub fn term_postings(
        &self,
        digest: &TermDigest,
    ) -> Result<TermPostings<'_>, LexicalPostingsError> {
        let inner = self
            .table
            .as_ref()
            .map(|table| table.get(digest.as_bytes()))
            .transpose()
            .map_err(storage)?;
        Ok(TermPostings { inner })
    }
}

/// The document lengths and corpus totals of a RECALL snapshot.
pub struct CorpusReader {
    lengths: Option<redb::ReadOnlyTable<[u8; 16], u32>>,
    stats: CorpusStats,
}

impl CorpusReader {
    /// Corpus-wide values for scoring each term.
    pub const fn stats(&self) -> CorpusStats {
        self.stats
    }

    /// Indexed token count for a memory referenced by a posting.
    pub fn length(&self, id: MemoryId) -> Result<u32, LexicalPostingsError> {
        self.indexed_length(id)?
            .ok_or(LexicalPostingsError::CorpusStats)
    }

    /// Indexed length, including zero, when this snapshot contains the document.
    pub fn indexed_length(&self, id: MemoryId) -> Result<Option<u32>, LexicalPostingsError> {
        match &self.lengths {
            Some(lengths) => Ok(lengths
                .get(id.to_be_bytes())
                .map_err(storage)?
                .map(|row| row.value())),
            None => Ok(None),
        }
    }
}

/// The postings under one digest.
pub struct TermPostings<'a> {
    inner: Option<MultimapValue<'a, PostingValue>>,
}

impl TermPostings<'_> {
    /// Number of memories remaining in this list.
    pub fn document_frequency(&self) -> u64 {
        self.inner.as_ref().map_or(0, MultimapValue::len)
    }
}

impl Iterator for TermPostings<'_> {
    type Item = Result<(MemoryId, u32), LexicalPostingsError>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(
            self.inner
                .as_mut()?
                .next()?
                .map(|row| {
                    let (id, count) = row.value();
                    (MemoryId::from_be_bytes(id), count)
                })
                .map_err(storage),
        )
    }
}

/// The memories under one digest.
pub struct PostingIter<'a>(TermPostings<'a>);

impl Iterator for PostingIter<'_> {
    type Item = Result<MemoryId, LexicalPostingsError>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.0.next()?.map(|(id, _)| id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use brain_core::ShardId;
    use redb::ReadableDatabase;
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

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(ShardId::from(1u16).into(), slot, 1)
    }

    fn mint(db: &redb::Database, keys: &InMemoryEntityKeys) -> LexicalTermKey {
        let w = db.begin_write().unwrap();
        let key = ensure_lexical_key(&w, Some(keys), NS, space(1)).unwrap();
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
    fn bm25_postings_stats_match_recount() {
        let (dir, mut db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let terms = ["ant", "bat", "cat", "dog"];
        let key = mint(&db, &keys);
        let mut digests = terms.map(|term| key.digest(term));
        let occurrences = |digests: [TermDigest; 4], counts: [u32; 4]| {
            digests
                .into_iter()
                .zip(counts)
                .flat_map(|(digest, count)| std::iter::repeat_n(digest, count as usize))
                .collect::<Vec<_>>()
        };
        let mut expected = [None; 12];
        let mut seed = 222_u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as usize
        };
        for step in 0..120 {
            let slot = random() % expected.len();
            let id = memory(slot as u64 + 1);
            let write = db.begin_write().unwrap();
            if random() % 3 == 0 {
                remove_memory(&write, id).unwrap();
                expected[slot] = None;
            } else {
                let counts = digests.map(|_| (random() % 4) as u32);
                insert_terms(&write, id, &occurrences(digests, counts)).unwrap();
                let stored = expected[slot].get_or_insert([0; 4]);
                for (current, count) in stored.iter_mut().zip(counts) {
                    *current = (*current).max(count);
                }
            }
            write.commit().unwrap();

            if step == 60 {
                db = redb::Database::create(dir.path().join("rebuilt.redb")).unwrap();
                let key = mint(&db, &keys);
                digests = terms.map(|term| key.digest(term));
                let rebuilt = db.begin_write().unwrap();
                for (slot, counts) in expected.iter().enumerate() {
                    if let Some(counts) = counts {
                        insert_terms(
                            &rebuilt,
                            memory(slot as u64 + 1),
                            &occurrences(digests, *counts),
                        )
                        .unwrap();
                    }
                }
                rebuilt.commit().unwrap();
            }
            let read = db.begin_read().unwrap();
            let postings = PostingsReader::open(&read).unwrap();
            let corpus = postings.corpus(&read).unwrap();
            let documents = expected.iter().flatten().count() as u64;
            let tokens = expected.iter().flatten().flatten().copied().sum::<u32>();
            assert_eq!(corpus.stats().documents(), documents, "step {step}");
            let average = if documents == 0 {
                0.0
            } else {
                f64::from(tokens) / documents as f64
            };
            assert_eq!(corpus.stats().average_length(), average, "step {step}");
            for (index, digest) in digests.iter().enumerate() {
                let expected_postings: Vec<_> = expected
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, counts)| {
                        let count = counts.as_ref()?[index];
                        (count != 0).then(|| (memory(slot as u64 + 1), count))
                    })
                    .collect();
                let list = postings.term_postings(digest).unwrap();
                assert_eq!(
                    list.document_frequency(),
                    expected_postings.len() as u64,
                    "step {step}, term {index}"
                );
                assert_eq!(
                    list.collect::<Result<Vec<_>, _>>().unwrap(),
                    expected_postings
                );
            }
            for (slot, counts) in expected.iter().enumerate() {
                if let Some(counts) = counts {
                    assert_eq!(
                        corpus.length(memory(slot as u64 + 1)).unwrap(),
                        counts.iter().sum::<u32>()
                    );
                }
            }
        }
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
        let opened = lexical_key(&r, Some(&keys), NS, space(1)).unwrap();
        assert_eq!(minted.id(), opened.id());
        assert_eq!(minted.digest("cat"), opened.digest("cat"));
        drop(r);
        let w = db.begin_write().unwrap();
        let again = ensure_lexical_key(&w, Some(&keys), NS, space(1)).unwrap();
        assert_eq!(again.digest("cat"), minted.digest("cat"));
        drop(w);
    }

    #[test]
    fn lexical_key_refuses_wrong_ring() {
        let (_d, db) = fresh_db();
        mint(&db, &InMemoryEntityKeys::new([0x11; 32]));
        let r = db.begin_read().unwrap();
        let foreign = InMemoryEntityKeys::new([0x22; 32]);
        assert_eq!(
            lexical_key(&r, Some(&foreign), NS, space(1)).unwrap_err(),
            LexicalPostingsError::KeyUnreadable
        );
        let mut destroyed = InMemoryEntityKeys::new([0x11; 32]);
        destroyed.destroy_space();
        assert!(matches!(
            lexical_key(&r, Some(&destroyed), NS, space(1)).unwrap_err(),
            LexicalPostingsError::NoSpaceKey | LexicalPostingsError::KeyUnreadable
        ));
        assert_eq!(
            lexical_key(&r, None, NS, space(1)).unwrap_err(),
            LexicalPostingsError::NoSpaceKey
        );
        // A seal made for another space does not open here.
        assert_eq!(
            lexical_key(&r, Some(&InMemoryEntityKeys::new([0x11; 32])), NS, space(2)).unwrap_err(),
            LexicalPostingsError::KeyUnreadable
        );
    }

    #[test]
    fn mint_refuses_without_ring_and_writes_nothing() {
        let (_d, db) = fresh_db();
        let w = db.begin_write().unwrap();
        assert_eq!(
            ensure_lexical_key(&w, None, NS, space(1)).unwrap_err(),
            LexicalPostingsError::NoSpaceKey
        );
        w.commit().unwrap();
        let r = db.begin_read().unwrap();
        assert_eq!(
            require_lexical_key(&r).unwrap_err(),
            LexicalPostingsError::KeyAbsent
        );
    }

    #[test]
    fn foreign_key_identity_refuses_read_and_write() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let minted = mint(&db, &keys);
        let mut foreign = minted.id();
        foreign[0] ^= 1;
        let w = db.begin_write().unwrap();
        w.open_table(LEXICAL_KEY_ID_TABLE)
            .unwrap()
            .insert(SINGLETON_ROW, foreign)
            .unwrap();
        w.commit().unwrap();

        let r = db.begin_read().unwrap();
        assert_eq!(
            lexical_key(&r, Some(&keys), NS, space(1)).unwrap_err(),
            LexicalPostingsError::KeyIdentityMismatch
        );
        let w = db.begin_write().unwrap();
        assert_eq!(
            ensure_lexical_key(&w, Some(&keys), NS, space(1)).unwrap_err(),
            LexicalPostingsError::KeyIdentityMismatch
        );
    }

    #[test]
    fn postings_without_a_key_refuse() {
        let (_d, db) = fresh_db();
        let r = db.begin_read().unwrap();
        assert_eq!(
            require_lexical_key(&r).unwrap_err(),
            LexicalPostingsError::KeyAbsent
        );
        assert_eq!(
            lexical_key(&r, None, NS, space(1)).unwrap_err(),
            LexicalPostingsError::KeyAbsent
        );
        assert!(ids_empty_on_unmaterialized(&r));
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
    fn a_term_in_half_the_memories_or_more_never_tells_them_apart() {
        let stats = |documents| CorpusStats {
            documents,
            tokens: documents,
        };
        assert!(stats(16).discriminates(1));
        assert!(stats(16).discriminates(7));
        assert!(!stats(16).discriminates(8));
        assert!(!stats(16).discriminates(16));
        assert!(!stats(16).discriminates(0));
        assert!(!stats(1).discriminates(1));
        assert!(!stats(2).discriminates(1));
        assert!(stats(3).discriminates(1));
        assert!(!stats(u64::MAX).discriminates(u64::MAX / 2 + 1));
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
        r.open_table(LEXICAL_KEY_ID_TABLE).unwrap();
    }

    fn derived(db: &redb::Database, d: &TermDigest) -> Vec<(MemoryId, u32)> {
        let r = db.begin_read().unwrap();
        DerivedPostingsReader::open(&r)
            .unwrap()
            .term_postings(d)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn derived_forward(db: &redb::Database, id: MemoryId) -> u64 {
        let r = db.begin_read().unwrap();
        match r.open_multimap_table(DERIVED_FORWARD) {
            Ok(table) => table.get(id.to_be_bytes()).unwrap().len(),
            Err(redb::TableError::TableDoesNotExist(_)) => 0,
            Err(error) => panic!("{error}"),
        }
    }

    fn corpus(db: &redb::Database) -> (u64, f64, Option<u32>) {
        let r = db.begin_read().unwrap();
        let reader = PostingsReader::open(&r).unwrap();
        let corpus = reader.corpus(&r).unwrap();
        let stats = corpus.stats();
        (
            stats.documents(),
            stats.average_length(),
            corpus.indexed_length(memory(1)).unwrap(),
        )
    }

    #[test]
    fn derived_terms_leave_text_statistics_unchanged_and_skip_terms_the_text_holds() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let (mix, genre, joanna) = (key.digest("mix"), key.digest("genre"), key.digest("joanna"));
        let w = db.begin_write().unwrap();
        insert_terms(&w, memory(1), &[mix, key.digest("drama")]).unwrap();
        insert_terms(&w, memory(2), &[genre]).unwrap();
        w.commit().unwrap();
        let before = corpus(&db);

        let w = db.begin_write().unwrap();
        let filed = replace_derived_terms(&w, memory(1), &[genre, joanna, joanna, mix]).unwrap();
        w.commit().unwrap();

        assert_eq!(filed, 2);
        assert_eq!(corpus(&db), before);
        assert_eq!(derived(&db, &genre), vec![(memory(1), 1)]);
        assert_eq!(derived(&db, &joanna), vec![(memory(1), 2)]);
        assert!(
            derived(&db, &mix).is_empty(),
            "a text term is never derived"
        );
        assert_eq!(
            ids(&db, &genre),
            vec![memory(2)],
            "the text postings are untouched"
        );
    }

    #[test]
    fn refiling_derived_terms_replaces_the_earlier_set_exactly() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let (genre, turtles, nate) = (
            key.digest("genre"),
            key.digest("turtles"),
            key.digest("nate"),
        );
        let w = db.begin_write().unwrap();
        insert_terms(&w, memory(1), &[key.digest("them")]).unwrap();
        w.commit().unwrap();

        for _ in 0..2 {
            let w = db.begin_write().unwrap();
            replace_derived_terms(&w, memory(1), &[genre, turtles]).unwrap();
            w.commit().unwrap();
        }
        assert_eq!(derived(&db, &genre), vec![(memory(1), 1)]);
        assert_eq!(derived_forward(&db, memory(1)), 2);

        let w = db.begin_write().unwrap();
        replace_derived_terms(&w, memory(1), &[nate]).unwrap();
        w.commit().unwrap();
        assert!(derived(&db, &genre).is_empty());
        assert!(derived(&db, &turtles).is_empty());
        assert_eq!(derived(&db, &nate), vec![(memory(1), 1)]);
        assert_eq!(derived_forward(&db, memory(1)), 1);
    }

    #[test]
    fn forgetting_a_memory_removes_every_derived_term_it_filed() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let (genre, joanna) = (key.digest("genre"), key.digest("joanna"));
        let w = db.begin_write().unwrap();
        for slot in [1, 2] {
            insert_terms(&w, memory(slot), &[key.digest("mix")]).unwrap();
            replace_derived_terms(&w, memory(slot), &[genre, joanna]).unwrap();
        }
        w.commit().unwrap();

        let w = db.begin_write().unwrap();
        remove_memory(&w, memory(1)).unwrap();
        soft_forget_memory(&w, memory(2), 9).unwrap();
        w.commit().unwrap();
        for digest in [genre, joanna] {
            assert!(derived(&db, &digest).is_empty());
        }
        assert_eq!(derived_forward(&db, memory(1)), 0);
        assert_eq!(derived_forward(&db, memory(2)), 0);

        let w = db.begin_write().unwrap();
        restore_memory(&w, memory(2), 9).unwrap();
        w.commit().unwrap();
        assert_eq!(ids(&db, &key.digest("mix")), vec![memory(2)]);
        assert!(
            derived(&db, &genre).is_empty(),
            "restore files the text alone"
        );
    }

    #[test]
    fn a_memory_whose_text_is_not_filed_holds_no_derived_terms() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let genre = key.digest("genre");
        let w = db.begin_write().unwrap();
        assert_eq!(replace_derived_terms(&w, memory(3), &[genre]).unwrap(), 0);
        w.commit().unwrap();
        assert!(derived(&db, &genre).is_empty());
        assert_eq!(derived_forward(&db, memory(3)), 0);
    }

    #[test]
    fn a_memory_holds_at_most_the_first_bounded_number_of_derived_terms() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let terms: Vec<TermDigest> = (0..=MAX_DERIVED_TERMS)
            .map(|n| key.digest(&format!("term{n}")))
            .collect();
        let w = db.begin_write().unwrap();
        insert_terms(&w, memory(1), &[key.digest("text")]).unwrap();
        let filed = replace_derived_terms(&w, memory(1), &terms).unwrap();
        w.commit().unwrap();
        assert_eq!(filed, MAX_DERIVED_TERMS);
        assert_eq!(derived_forward(&db, memory(1)), MAX_DERIVED_TERMS as u64);
        assert!(derived(&db, &terms[MAX_DERIVED_TERMS]).is_empty());
    }
}
