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
//! - The speaker registry (`lexical_speaker_names`): each speaker digest to
//!   the speaker's display name, sealed under the space payload ring, and
//!   the number of memories filed under it, current or soft forgotten. A
//!   hard removal releases the memory's memberships, and a speaker's row
//!   goes with its last one, so no erased speaker's name outlives its
//!   memories.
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
    collections::{BTreeSet, HashMap},
    fmt,
    ops::Bound,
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
use crate::AnalyzerFingerprint;

mod generation_terms;
pub use generation_terms::{
    answered_question_terms, apply_generation_term_deltas, carry_generation_term_frontier,
    erase_answered_question_terms, file_answered_question_terms, generation_term_frontier,
    generation_term_key_changed, generation_terms_cover, records_lexical_frontier,
    written_answered_question_terms, GenerationTermApply, GenerationTermContribution,
    GenerationTermDelta, GenerationTermError, GenerationTermReader, GenerationTermRebuild,
};

#[cfg(target_os = "linux")]
pub use generation_terms::{
    generation_terms_can_advance, invalidate_generation_term_coverage, record_generation_term_basis,
};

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

/// The native body memberships of one memory in the supplied forward snapshot.
pub fn native_body_terms(
    forward: &impl ReadableMultimapTable<[u8; 16], ForwardValue>,
    memory: MemoryId,
) -> Result<BTreeSet<TermDigest>, LexicalPostingsError> {
    let mut terms = BTreeSet::new();
    for row in forward.get(memory.to_be_bytes()).map_err(storage)? {
        let (digest, frequency) = row.map_err(storage)?.value();
        if frequency != SPEAKER_MEMBERSHIP {
            terms.insert(TermDigest(digest));
        }
    }
    Ok(terms)
}

// One length per indexed memory and one totals row per generation.
const ANALYZER: TableDefinition<(), [u8; 32]> = TableDefinition::new("lexical_analyzer");

pub fn analyzer_fingerprint(
    txn: &redb::ReadTransaction,
) -> Result<Option<AnalyzerFingerprint>, LexicalPostingsError> {
    match txn.open_table(ANALYZER) {
        Ok(table) => Ok(table
            .get(())
            .map_err(storage)?
            .map(|row| AnalyzerFingerprint::new(row.value()))),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(storage(error)),
    }
}

/// Stamp an empty corpus on its first filing. Mixed filings leave the corpus
/// unstamped until all live and archived terms have been rebuilt.
pub fn record_analyzer(
    txn: &redb::WriteTransaction,
    fingerprint: AnalyzerFingerprint,
) -> Result<(), LexicalPostingsError> {
    let mut table = txn.open_table(ANALYZER).map_err(storage)?;
    let current = table.get(()).map_err(storage)?.map(|row| row.value());
    match current {
        Some(bytes) if &bytes != fingerprint.as_bytes() => {
            table.remove(()).map_err(storage)?;
        }
        None if txn
            .open_table(LENGTHS)
            .map_err(storage)?
            .is_empty()
            .map_err(storage)?
            && txn
                .open_table(SOFT_FORGOTTEN_LENGTHS)
                .map_err(storage)?
                .is_empty()
                .map_err(storage)? =>
        {
            table.insert((), fingerprint.as_bytes()).map_err(storage)?;
        }
        _ => {}
    }
    Ok(())
}

pub fn stamp_analyzer(
    txn: &redb::WriteTransaction,
    fingerprint: AnalyzerFingerprint,
) -> Result<(), LexicalPostingsError> {
    txn.open_table(ANALYZER)
        .map_err(storage)?
        .insert((), fingerprint.as_bytes())
        .map_err(storage)?;
    Ok(())
}

pub fn archived_memory(
    txn: &redb::ReadTransaction,
    id: MemoryId,
) -> Result<bool, LexicalPostingsError> {
    match txn.open_table(SOFT_FORGOTTEN_LENGTHS) {
        Ok(table) => Ok(table.get(id.to_be_bytes()).map_err(storage)?.is_some()),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(error) => Err(storage(error)),
    }
}

pub fn clear_corpus(txn: &redb::WriteTransaction) -> Result<(), LexicalPostingsError> {
    txn.delete_multimap_table(LEXICAL_POSTINGS_TABLE)
        .map_err(storage)?;
    txn.delete_multimap_table(LEXICAL_FORWARD_TABLE)
        .map_err(storage)?;
    txn.delete_multimap_table(SOFT_FORGOTTEN_FORWARD)
        .map_err(storage)?;
    txn.delete_table(SOFT_FORGOTTEN_LENGTHS).map_err(storage)?;
    txn.delete_table(LENGTHS).map_err(storage)?;
    txn.delete_table(SPEAKER_NAMES).map_err(storage)?;
    txn.delete_table(SPEAKER_TOTAL).map_err(storage)?;
    drop(
        txn.open_multimap_table(LEXICAL_POSTINGS_TABLE)
            .map_err(storage)?,
    );
    drop(
        txn.open_multimap_table(LEXICAL_FORWARD_TABLE)
            .map_err(storage)?,
    );
    let mut table = txn.open_table(POSTINGS_TOTALS).map_err(storage)?;
    let existing = table
        .get(SINGLETON_ROW)
        .map_err(storage)?
        .map(|row| PostingsTotals::from_row(row.value()));
    if let Some(mut totals) = existing {
        totals.tokens = 0;
        table
            .insert(SINGLETON_ROW, totals.into_row())
            .map_err(storage)?;
    }
    Ok(())
}

const LENGTHS: TableDefinition<[u8; 16], u32> = TableDefinition::new("lexical_lengths");
const POSTINGS_TOTALS: TableDefinition<u8, (u64, u64, u64)> =
    TableDefinition::new("lexical_postings_totals");
const SPEAKER_TOTAL: TableDefinition<u8, u64> = TableDefinition::new("lexical_speaker_total");
const SOFT_FORGOTTEN_FORWARD: MultimapTableDefinition<[u8; 16], ForwardValue> =
    MultimapTableDefinition::new("lexical_soft_forgotten_forward");
type SoftForgottenPosting = (u64, [u8; LEXICAL_KEY_ID_LEN], Option<u32>);
const SOFT_FORGOTTEN_LENGTHS: TableDefinition<[u8; 16], SoftForgottenPosting> =
    TableDefinition::new("lexical_soft_forgotten_lengths");

/// The speaker registry: speaker digest to the speaker's sealed display
/// name and its membership count.
const SPEAKER_NAMES: TableDefinition<[u8; 32], SpeakerNameRow> =
    TableDefinition::new("lexical_speaker_names");

/// One registered speaker: the display name first filed under its digest,
/// sealed under the space payload ring and bound to the digest, and the
/// number of memories holding a membership, current or soft forgotten.
/// Never zero: the row is deleted with its last membership.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
struct SpeakerNameRow {
    name: MemoryPayload,
    refs: u64,
}

crate::impl_redb_rkyv_value!(SpeakerNameRow, "brain_metadata::SpeakerNameRow");

/// The sealed term key. One row, `SINGLETON_ROW`.
pub const LEXICAL_KEY_TABLE: TableDefinition<'static, u8, MemoryPayload> =
    TableDefinition::new("lexical_key");

/// The key identity required by the postings. One row, `SINGLETON_ROW`.
pub const LEXICAL_KEY_ID_TABLE: TableDefinition<'static, u8, [u8; LEXICAL_KEY_ID_LEN]> =
    TableDefinition::new("lexical_key_id");

// Singleton tables address their only row at zero.
const SINGLETON_ROW: u8 = 0;
const SPEAKER_MEMBERSHIP: u32 = 0;

/// Bytes in a term key: one data key's worth, from the same generator.
pub const LEXICAL_TERM_KEY_LEN: usize = brain_crypto::DATA_KEY_LEN;

/// Bytes in a key id.
pub const LEXICAL_KEY_ID_LEN: usize = 16;

const LEXICAL_KEY_PURPOSE: &str = "brain:lexical-term-key";
const SPEAKER_NAME_PURPOSE: &str = "brain:lexical-speaker-name";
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

    /// `creator` as a memory's speaker: filed under the digest of its
    /// exact-match name and listed under the name as written.
    #[must_use]
    pub fn speaker<'a>(&self, creator: &'a brain_core::nodes::SourceIdentity) -> FiledSpeaker<'a> {
        FiledSpeaker {
            digest: self.speaker_digest(&creator.lookup_name()),
            name: creator.name(),
        }
    }

    fn digest_in(&self, domain: &[u8], term: &str) -> TermDigest {
        let mut h = blake3::Hasher::new_keyed(&self.material);
        h.update(domain);
        h.update(&(term.len() as u64).to_be_bytes());
        h.update(term.as_bytes());
        TermDigest(*h.finalize().as_bytes())
    }
}

/// A memory's speaker as filed: the digest every speaker lookup probes and
/// the display name the speaker registry lists. Constructible only by
/// [`LexicalTermKey::speaker`].
#[derive(Clone, Copy, Debug)]
pub struct FiledSpeaker<'a> {
    digest: TermDigest,
    name: &'a str,
}

impl FiledSpeaker<'_> {
    /// The digest the membership is filed under.
    #[must_use]
    pub const fn digest(&self) -> TermDigest {
        self.digest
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

fn speaker_name_aad(namespace_id: u32, space_id: SpaceId, digest: &[u8; 32]) -> RowAad {
    let space_bytes: [u8; 16] = space_id.into();
    let mut row = String::with_capacity(104);
    push_hex(&mut row, &space_bytes);
    row.push(':');
    push_hex(&mut row, digest);
    row.push(':');
    row.push_str(SPACE_KEYED);
    RowAad::new(namespace_id.to_string(), row, SPEAKER_NAME_PURPOSE)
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
            .open_table(POSTINGS_TOTALS)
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
    wtxn.open_table(POSTINGS_TOTALS)
        .map_err(storage)?
        .insert(SINGLETON_ROW, PostingsTotals::default().into_row())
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
    let key_id = lexical_key_id(rtxn)?;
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

/// The identity bound to the snapshot's postings, if present.
pub fn lexical_key_id(
    rtxn: &redb::ReadTransaction,
) -> Result<Option<[u8; LEXICAL_KEY_ID_LEN]>, LexicalPostingsError> {
    match rtxn.open_table(LEXICAL_KEY_ID_TABLE) {
        Ok(table) => Ok(table
            .get(SINGLETON_ROW)
            .map_err(storage)?
            .map(|row| row.value())),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(storage(error)),
    }
}

/// File the term occurrences of `id`. Re-filing keeps the maximum frequency
/// for each term. Returns the distinct digests that gained a posting, in
/// digest order. The caller aborts the transaction on any error.
pub fn insert_terms(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    digests: &[TermDigest],
) -> Result<Vec<TermDigest>, LexicalPostingsError> {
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
    // An unindexed memory starts with zero tokens and no new postings.
    let old_length = previous.unwrap_or(0);
    let mut length = old_length;
    let mut new_postings = 0;
    let mut cursor = 0;
    while let Some(term) = sorted.get(cursor).copied() {
        let digest = term.as_bytes();
        let occurrences = sorted[cursor..]
            .iter()
            .take_while(|&&other| other == term)
            .count();
        cursor += occurrences;
        let count = u32::try_from(occurrences).map_err(|_| LexicalPostingsError::CorpusStats)?;
        // A missing forward row has frequency zero.
        let old = existing.get(digest).copied().unwrap_or(0);
        if count <= old {
            continue;
        }
        length = length
            .checked_add(count - old)
            .ok_or(LexicalPostingsError::CorpusStats)?;
        if old == 0 {
            sorted[new_postings] = term;
            // Each distinct digest contributes at most one new posting.
            new_postings += 1;
        } else {
            postings.remove(digest, (id, old)).map_err(storage)?;
            forward.remove(id, (*digest, old)).map_err(storage)?;
        }
        postings.insert(digest, (id, count)).map_err(storage)?;
        forward.insert(id, (*digest, count)).map_err(storage)?;
    }
    sorted.truncate(new_postings);
    if previous != Some(length) {
        update_totals(wtxn, |totals| {
            let mut totals = totals.with_token_change(old_length, length)?;
            totals.filed = totals.filed.checked_add(u64::from(!sorted.is_empty()))?;
            Some(totals)
        })?;
        lengths.insert(id, length).map_err(storage)?;
    }
    Ok(sorted)
}

/// File an exact speaker match outside the body corpus. The zero frequency
/// records membership without contributing to the document's token count.
/// A new membership registers the speaker: its first membership seals the
/// display name under the space payload ring of `keys`, and every later one
/// counts toward the row. Re-filing an existing membership changes nothing.
/// The caller aborts the transaction on any error.
pub fn insert_speaker(
    wtxn: &redb::WriteTransaction,
    keys: &dyn SubjectDataKeys,
    namespace_id: u32,
    space_id: SpaceId,
    id: MemoryId,
    speaker: &FiledSpeaker<'_>,
) -> Result<(), LexicalPostingsError> {
    let id = id.to_be_bytes();
    let digest = *speaker.digest.as_bytes();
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
        let mut names = wtxn.open_table(SPEAKER_NAMES).map_err(storage)?;
        let registered = names.get(digest).map_err(storage)?.map(|row| row.value());
        let row = match registered {
            Some(row) => SpeakerNameRow {
                refs: row
                    .refs
                    .checked_add(1)
                    .ok_or(LexicalPostingsError::CorpusStats)?,
                name: row.name,
            },
            None => SpeakerNameRow {
                name: MemoryPayload::Space(keys.seal_space_payload(
                    &speaker_name_aad(namespace_id, space_id, &digest),
                    speaker.name.as_bytes(),
                )?),
                refs: 1,
            },
        };
        names.insert(digest, &row).map_err(storage)?;
    }
    Ok(())
}

/// Release one speaker membership per digest, deleting a registry row with
/// its last membership.
fn release_speakers(
    wtxn: &redb::WriteTransaction,
    digests: &[[u8; 32]],
) -> Result<(), LexicalPostingsError> {
    if digests.is_empty() {
        return Ok(());
    }
    let mut names = wtxn.open_table(SPEAKER_NAMES).map_err(storage)?;
    for digest in digests {
        let row = names
            .get(digest)
            .map_err(storage)?
            .map(|row| row.value())
            .ok_or(LexicalPostingsError::CorpusStats)?;
        match row.refs {
            0 => return Err(LexicalPostingsError::CorpusStats),
            1 => {
                names.remove(digest).map_err(storage)?;
            }
            refs => {
                names
                    .insert(
                        digest,
                        &SpeakerNameRow {
                            name: row.name,
                            refs: refs - 1,
                        },
                    )
                    .map_err(storage)?;
            }
        }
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
    let mut released = Vec::new();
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
        match archived.as_mut() {
            Some(archived) => {
                archived.insert(id, (digest, count)).map_err(storage)?;
            }
            None if count == SPEAKER_MEMBERSHIP => released.push(digest),
            None => {}
        }
    }
    if speakers_removed != 0 {
        update_speaker_total(wtxn, speakers_removed, 0)?;
    }
    release_speakers(wtxn, &released)?;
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
    if archived.remove(id).map_err(storage)?.is_none() {
        return Ok(());
    }
    let mut released = Vec::new();
    for entry in wtxn
        .open_multimap_table(SOFT_FORGOTTEN_FORWARD)
        .map_err(storage)?
        .remove_all(id)
        .map_err(storage)?
    {
        let (digest, count) = entry.map_err(storage)?.value();
        if count == SPEAKER_MEMBERSHIP {
            released.push(digest);
        }
    }
    release_speakers(wtxn, &released)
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
    }
    update_totals(wtxn, |mut totals| {
        totals.tokens = totals.tokens.checked_add(tokens)?;
        // One restored archive reverses one soft forget.
        totals.restored = totals.restored.checked_add(1)?;
        Some(totals)
    })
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

/// Where a speaker page resumes: after the registry row the page before
/// visited last.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SpeakerCursor([u8; 32]);

impl fmt::Debug for SpeakerCursor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SpeakerCursor(..)")
    }
}

impl SpeakerCursor {
    /// Bytes in a cursor on the wire.
    pub const LEN: usize = 32;

    /// The cursor `bytes` carries, or `None` for anything but [`Self::LEN`]
    /// bytes.
    #[must_use]
    pub fn from_wire(bytes: &[u8]) -> Option<Self> {
        bytes.try_into().ok().map(Self)
    }

    /// The cursor as the wire carries it.
    #[must_use]
    pub fn to_wire(self) -> Vec<u8> {
        self.0.to_vec()
    }
}

/// One page of the speaker registry.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SpeakerPage {
    names: Vec<String>,
    next: Option<SpeakerCursor>,
}

impl SpeakerPage {
    /// The listed names, and the cursor to resume after when rows remain.
    #[must_use]
    pub fn into_parts(self) -> (Vec<String>, Option<SpeakerCursor>) {
        (self.names, self.next)
    }
}

/// A page of the registered speakers after `after`, in digest order: the
/// display name of each speaker with at least one current membership. A
/// speaker filed only under soft-forgotten memories is skipped, and listed
/// again once a restore refiles one. The page holds at most `limit` names
/// and visits at most `max_scan` rows, and carries a cursor whenever rows
/// remain past the last one it visited. A generation without speakers
/// answers an empty page.
///
/// # Errors
/// [`LexicalPostingsError::NoSpaceKey`] or
/// [`LexicalPostingsError::KeyUnreadable`] when a listed name does not
/// open under `keys`, and `Storage` when redb fails.
pub fn speaker_page(
    rtxn: &redb::ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    scope: crate::RowScope,
    after: Option<SpeakerCursor>,
    limit: usize,
    max_scan: usize,
) -> Result<SpeakerPage, LexicalPostingsError> {
    let names = match rtxn.open_table(SPEAKER_NAMES) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(SpeakerPage::default()),
        Err(error) => return Err(storage(error)),
    };
    let postings = match rtxn.open_multimap_table(LEXICAL_POSTINGS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(SpeakerPage::default()),
        Err(error) => return Err(storage(error)),
    };
    let lower = after.map_or(Bound::Unbounded, |cursor| Bound::Excluded(cursor.0));
    let upper: Bound<[u8; 32]> = Bound::Unbounded;
    let mut rows = names.range((lower, upper)).map_err(storage)?;
    let mut page = SpeakerPage::default();
    let mut scanned = 0;
    let mut stopped_at = None;
    for row in rows.by_ref() {
        let (digest, row) = row.map_err(storage)?;
        let digest = digest.value();
        scanned += 1;
        if !postings.get(digest).map_err(storage)?.is_empty() {
            page.names
                .push(open_speaker_name(&row.value(), keys, scope, &digest)?);
        }
        if page.names.len() >= limit || scanned >= max_scan {
            stopped_at = Some(digest);
            break;
        }
    }
    if let Some(digest) = stopped_at {
        if rows.next().transpose().map_err(storage)?.is_some() {
            page.next = Some(SpeakerCursor(digest));
        }
    }
    Ok(page)
}

fn open_speaker_name(
    row: &SpeakerNameRow,
    keys: Option<&dyn SubjectDataKeys>,
    scope: crate::RowScope,
    digest: &[u8; 32],
) -> Result<String, LexicalPostingsError> {
    let keys = keys.ok_or(LexicalPostingsError::NoSpaceKey)?;
    let MemoryPayload::Space(sealed) = &row.name else {
        return Err(LexicalPostingsError::VariantMismatch);
    };
    let plain = keys.open_space_payload(
        &speaker_name_aad(scope.namespace_id, scope.space(), digest),
        sealed,
    )?;
    String::from_utf8(plain.to_vec()).map_err(|_| LexicalPostingsError::KeyUnreadable)
}

/// Whether this generation snapshot contains any speaker postings.
pub fn has_speaker_postings(rtxn: &redb::ReadTransaction) -> Result<bool, LexicalPostingsError> {
    Ok(speaker_postings_total(rtxn)? != 0)
}

/// The number of live speaker postings in this generation.
pub fn speaker_postings_total(rtxn: &redb::ReadTransaction) -> Result<u64, LexicalPostingsError> {
    match rtxn.open_table(SPEAKER_TOTAL) {
        Ok(table) => Ok(table
            .get(SINGLETON_ROW)
            .map_err(storage)?
            .map_or(0, |row| row.value())),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(storage(error)),
    }
}

/// Read the speaker digests filed for one memory, in digest order.
pub struct SpeakerPostings {
    forward: Option<redb::ReadOnlyMultimapTable<[u8; 16], ForwardValue>>,
}

impl SpeakerPostings {
    pub fn open(txn: &redb::ReadTransaction) -> Result<Self, LexicalPostingsError> {
        let forward = match txn.open_multimap_table(LEXICAL_FORWARD_TABLE) {
            Ok(table) => Some(table),
            Err(redb::TableError::TableDoesNotExist(_)) => None,
            Err(error) => return Err(storage(error)),
        };
        Ok(Self { forward })
    }

    pub fn visit(
        &self,
        memory: MemoryId,
        mut visit: impl FnMut([u8; 32]),
    ) -> Result<(), LexicalPostingsError> {
        if let Some(table) = &self.forward {
            for entry in table.get(memory.to_be_bytes()).map_err(storage)? {
                let (digest, frequency) = entry.map_err(storage)?.value();
                if frequency == SPEAKER_MEMBERSHIP {
                    visit(digest);
                }
            }
        }
        Ok(())
    }
}

/// Live speaker members in ascending memory-id order. A changed key or absent table is unavailable.
pub fn speaker_posting_members(
    txn: &redb::ReadTransaction,
    key_id: [u8; LEXICAL_KEY_ID_LEN],
    digest: TermDigest,
) -> Result<Option<Vec<MemoryId>>, LexicalPostingsError> {
    if lexical_key_id(txn)? != Some(key_id) {
        return Ok(None);
    }
    let postings = match txn.open_multimap_table(LEXICAL_POSTINGS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(storage(error)),
    };
    let mut ids = Vec::new();
    for entry in postings.get(*digest.as_bytes()).map_err(storage)? {
        let (memory, frequency) = entry.map_err(storage)?.value();
        if frequency == SPEAKER_MEMBERSHIP {
            ids.push(MemoryId::from_be_bytes(memory));
        }
    }
    Ok(Some(ids))
}

/// Corpus tokens and counts of calls that added postings to the generation.
/// Filing and restore counts commit and roll back with their postings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostingsTotals {
    tokens: u64,
    filed: u64,
    restored: u64,
}

impl PostingsTotals {
    /// Total indexed body tokens, including repeated terms.
    pub const fn tokens(self) -> u64 {
        self.tokens
    }

    /// Calls to `insert_terms` that filed at least one new (term, memory) posting.
    pub const fn filed(self) -> u64 {
        self.filed
    }

    /// Calls to `restore_memory` that put archived postings back.
    pub const fn restored(self) -> u64 {
        self.restored
    }

    fn from_row((tokens, filed, restored): (u64, u64, u64)) -> Self {
        Self {
            tokens,
            filed,
            restored,
        }
    }

    fn into_row(self) -> (u64, u64, u64) {
        (self.tokens, self.filed, self.restored)
    }

    fn with_token_change(mut self, old: u32, new: u32) -> Option<Self> {
        self.tokens = self
            .tokens
            .checked_sub(u64::from(old))?
            .checked_add(u64::from(new))?;
        Some(self)
    }
}

/// Read one snapshot's postings totals. An absent table or row has zero totals.
pub fn postings_totals(
    rtxn: &redb::ReadTransaction,
) -> Result<PostingsTotals, LexicalPostingsError> {
    match rtxn.open_table(POSTINGS_TOTALS) {
        Ok(table) => Ok(table
            .get(SINGLETON_ROW)
            .map_err(storage)?
            .map_or_else(PostingsTotals::default, |row| {
                PostingsTotals::from_row(row.value())
            })),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(PostingsTotals::default()),
        Err(error) => Err(storage(error)),
    }
}

/// Count indexed documents using the length table's row count.
pub fn indexed_documents(rtxn: &redb::ReadTransaction) -> Result<u64, LexicalPostingsError> {
    match rtxn.open_table(LENGTHS) {
        Ok(table) => table.len().map_err(storage),
        // An absent lengths table indexes zero documents.
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(storage(error)),
    }
}

fn update_totals(
    txn: &redb::WriteTransaction,
    change: impl FnOnce(PostingsTotals) -> Option<PostingsTotals>,
) -> Result<(), LexicalPostingsError> {
    let mut table = txn.open_table(POSTINGS_TOTALS).map_err(storage)?;
    let totals = table
        .get(SINGLETON_ROW)
        .map_err(storage)?
        .map_or_else(PostingsTotals::default, |row| {
            PostingsTotals::from_row(row.value())
        });
    let totals = change(totals).ok_or(LexicalPostingsError::CorpusStats)?;
    table
        .insert(SINGLETON_ROW, totals.into_row())
        .map_err(storage)?;
    Ok(())
}

fn update_token_total(
    txn: &redb::WriteTransaction,
    old: u32,
    new: u32,
) -> Result<(), LexicalPostingsError> {
    update_totals(txn, |totals| totals.with_token_change(old, new))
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
        let tokens = match rtxn.open_table(POSTINGS_TOTALS) {
            Ok(table) => PostingsTotals::from_row(
                table
                    .get(SINGLETON_ROW)
                    .map_err(storage)?
                    .ok_or(LexicalPostingsError::CorpusStats)?
                    .value(),
            )
            .tokens(),
            // An absent totals table is valid only for an empty corpus.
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
    fn native_body_terms_exclude_speakers_in_pending_and_committed_snapshots() {
        let (_dir, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let body = key.digest("observer");
        let id = memory(1);
        let speaker_only = memory(2);
        let creator = creator("observer");
        let speaker = key.speaker(&creator);

        let write = db.begin_write().unwrap();
        insert_terms(&write, id, &[body, body]).unwrap();
        for memory in [id, speaker_only] {
            insert_speaker(&write, &keys, NS, space(1), memory, &speaker).unwrap();
        }
        {
            let forward = write.open_multimap_table(LEXICAL_FORWARD_TABLE).unwrap();
            assert_eq!(
                native_body_terms(&forward, id).unwrap(),
                BTreeSet::from([body])
            );
            assert!(native_body_terms(&forward, speaker_only)
                .unwrap()
                .is_empty());
        }
        write.commit().unwrap();

        let read = db.begin_read().unwrap();
        let forward = read.open_multimap_table(LEXICAL_FORWARD_TABLE).unwrap();
        assert_eq!(
            native_body_terms(&forward, id).unwrap(),
            BTreeSet::from([body])
        );
        assert!(native_body_terms(&forward, speaker_only)
            .unwrap()
            .is_empty());
        assert!(native_body_terms(&forward, memory(3)).unwrap().is_empty());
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
    fn creator(name: &str) -> brain_core::nodes::SourceIdentity {
        brain_core::nodes::SourceIdentity::new(name.into()).unwrap()
    }

    fn file_speaker(
        db: &redb::Database,
        keys: &InMemoryEntityKeys,
        key: &LexicalTermKey,
        id: MemoryId,
        name: &str,
    ) {
        let creator = creator(name);
        let w = db.begin_write().unwrap();
        insert_terms(&w, id, &[key.digest("note")]).unwrap();
        insert_speaker(&w, keys, NS, space(1), id, &key.speaker(&creator)).unwrap();
        w.commit().unwrap();
    }

    fn speakers_after(
        db: &redb::Database,
        keys: &InMemoryEntityKeys,
        after: Option<SpeakerCursor>,
        limit: usize,
        max_scan: usize,
    ) -> (Vec<String>, Option<SpeakerCursor>) {
        let r = db.begin_read().unwrap();
        speaker_page(
            &r,
            Some(keys),
            crate::RowScope::from_bytes(NS, space(1).into()),
            after,
            limit,
            max_scan,
        )
        .unwrap()
        .into_parts()
    }

    fn all_speakers(db: &redb::Database, keys: &InMemoryEntityKeys) -> Vec<String> {
        speakers_after(db, keys, None, 100, 1024).0
    }

    fn registry_refs(db: &redb::Database, key: &LexicalTermKey, name: &str) -> Option<u64> {
        let digest = *key.speaker(&creator(name)).digest().as_bytes();
        let r = db.begin_read().unwrap();
        let table = r.open_table(SPEAKER_NAMES).unwrap();
        let refs = table.get(digest).unwrap().map(|row| row.value().refs);
        refs
    }

    #[test]
    fn speaker_postings_members_and_total_agree_in_a_pinned_snapshot() {
        let (_dir, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([4; 32]);
        let key = mint(&db, &keys);
        file_speaker(&db, &keys, &key, memory(3), "Ada");
        file_speaker(&db, &keys, &key, memory(1), "ADA");
        file_speaker(&db, &keys, &key, memory(2), "Other");
        let read = db.begin_read().unwrap();
        let ada = key.speaker_digest("ada");
        assert_eq!(speaker_postings_total(&read).unwrap(), 3);
        assert_eq!(
            speaker_posting_members(&read, key.id(), ada)
                .unwrap()
                .unwrap(),
            [memory(1), memory(3)]
        );
        let mut forward = Vec::new();
        SpeakerPostings::open(&read)
            .unwrap()
            .visit(memory(1), |digest| forward.push(digest))
            .unwrap();
        assert_eq!(forward, [*ada.as_bytes()]);
        let write = db.begin_write().unwrap();
        remove_memory(&write, memory(3)).unwrap();
        write.commit().unwrap();
        assert_eq!(speaker_postings_total(&read).unwrap(), 3);
        let after = db.begin_read().unwrap();
        assert_eq!(speaker_postings_total(&after).unwrap(), 2);
        assert_eq!(
            speaker_posting_members(&after, key.id(), ada)
                .unwrap()
                .unwrap(),
            [memory(1)]
        );
    }

    #[test]
    fn speaker_registry_counts_memberships_and_drops_a_name_with_its_last_memory() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        assert!(all_speakers(&db, &keys).is_empty());

        file_speaker(&db, &keys, &key, memory(1), "Ada Lovelace");
        file_speaker(&db, &keys, &key, memory(2), "ADA  lovelace");
        file_speaker(&db, &keys, &key, memory(3), "Grace");
        // Re-filing a membership the memory already holds counts nothing.
        file_speaker(&db, &keys, &key, memory(1), "Ada Lovelace");
        assert_eq!(registry_refs(&db, &key, "ada lovelace"), Some(2));
        assert_eq!(registry_refs(&db, &key, "Grace"), Some(1));
        let mut names = all_speakers(&db, &keys);
        names.sort();
        assert_eq!(names, ["Ada Lovelace", "Grace"]);

        let w = db.begin_write().unwrap();
        remove_memory(&w, memory(1)).unwrap();
        w.commit().unwrap();
        assert_eq!(registry_refs(&db, &key, "Ada Lovelace"), Some(1));

        let w = db.begin_write().unwrap();
        remove_memory(&w, memory(2)).unwrap();
        remove_memory(&w, memory(3)).unwrap();
        w.commit().unwrap();
        assert_eq!(registry_refs(&db, &key, "Ada Lovelace"), None);
        assert_eq!(registry_refs(&db, &key, "Grace"), None);
        assert!(all_speakers(&db, &keys).is_empty());
        let r = db.begin_read().unwrap();
        assert!(r.open_table(SPEAKER_NAMES).unwrap().is_empty().unwrap());
    }

    #[test]
    fn a_soft_forgotten_speaker_is_hidden_until_restored_and_erased_with_its_archive() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        file_speaker(&db, &keys, &key, memory(1), "Ada");
        file_speaker(&db, &keys, &key, memory(2), "Grace");

        let w = db.begin_write().unwrap();
        soft_forget_memory(&w, memory(1), 41).unwrap();
        w.commit().unwrap();
        assert_eq!(all_speakers(&db, &keys), ["Grace"]);
        assert_eq!(registry_refs(&db, &key, "Ada"), Some(1));

        let w = db.begin_write().unwrap();
        restore_memory(&w, memory(1), 41).unwrap();
        w.commit().unwrap();
        let mut names = all_speakers(&db, &keys);
        names.sort();
        assert_eq!(names, ["Ada", "Grace"]);
        assert_eq!(registry_refs(&db, &key, "Ada"), Some(1));

        // A hard removal of a soft-forgotten memory releases its archived
        // membership.
        let w = db.begin_write().unwrap();
        soft_forget_memory(&w, memory(1), 42).unwrap();
        w.commit().unwrap();
        let w = db.begin_write().unwrap();
        remove_memory(&w, memory(1)).unwrap();
        w.commit().unwrap();
        assert_eq!(registry_refs(&db, &key, "Ada"), None);
        assert_eq!(all_speakers(&db, &keys), ["Grace"]);
    }

    #[test]
    fn speaker_pages_resume_after_their_cursor_and_stop_at_the_scan_bound() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        let names = ["Ada", "Grace", "Hedy", "Katherine", "Radia"];
        for (slot, name) in (1..).zip(names) {
            file_speaker(&db, &keys, &key, memory(slot), name);
        }

        let mut listed = Vec::new();
        let mut cursor = None;
        let mut pages = 0;
        loop {
            let (page, next) = speakers_after(&db, &keys, cursor, 2, 1024);
            assert!(page.len() <= 2);
            listed.extend(page);
            pages += 1;
            match next {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        assert_eq!(pages, 3);
        listed.sort();
        assert_eq!(listed, names);

        // Soft forget all but the last speaker in digest order: a page that
        // visits only hidden rows is empty and still resumes.
        let order: Vec<String> = speakers_after(&db, &keys, None, 100, 1024).0;
        let w = db.begin_write().unwrap();
        for (slot, name) in (1..).zip(names) {
            if name != order[4] {
                soft_forget_memory(&w, memory(slot), 7).unwrap();
            }
        }
        w.commit().unwrap();
        let (page, next) = speakers_after(&db, &keys, None, 100, 2);
        assert!(page.is_empty());
        let (page, next) = speakers_after(&db, &keys, next, 100, 2);
        assert!(page.is_empty());
        let (page, next) = speakers_after(&db, &keys, next, 100, 2);
        assert_eq!(page, [order[4].clone()]);
        assert_eq!(next, None);

        let full = speakers_after(&db, &keys, None, 1, 1024);
        assert_eq!(full, (vec![order[4].clone()], None));
    }

    #[test]
    fn a_speaker_cursor_is_exactly_one_digest() {
        assert_eq!(SpeakerCursor::from_wire(&[]), None);
        assert_eq!(SpeakerCursor::from_wire(&[1; 31]), None);
        assert_eq!(SpeakerCursor::from_wire(&[1; 33]), None);
        let cursor = SpeakerCursor::from_wire(&[1; SpeakerCursor::LEN]).unwrap();
        assert_eq!(cursor.to_wire(), vec![1; SpeakerCursor::LEN]);
    }

    #[test]
    fn a_speaker_name_opens_only_under_its_own_digest_and_ring() {
        let (_d, db) = fresh_db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let key = mint(&db, &keys);
        file_speaker(&db, &keys, &key, memory(1), "Ada");
        file_speaker(&db, &keys, &key, memory(2), "Grace");
        let (ada, grace) = (
            *key.speaker(&creator("Ada")).digest().as_bytes(),
            *key.speaker(&creator("Grace")).digest().as_bytes(),
        );
        let w = db.begin_write().unwrap();
        {
            let mut names = w.open_table(SPEAKER_NAMES).unwrap();
            let moved = names.get(ada).unwrap().unwrap().value();
            names.insert(grace, &moved).unwrap();
        }
        w.commit().unwrap();
        let r = db.begin_read().unwrap();
        let scope = crate::RowScope::from_bytes(NS, space(1).into());
        assert!(speaker_page(&r, Some(&keys), scope, None, 100, 1024).is_err());
        let other = InMemoryEntityKeys::new([0x22; 32]);
        assert!(speaker_page(&r, Some(&other), scope, None, 100, 1024).is_err());
    }
}
