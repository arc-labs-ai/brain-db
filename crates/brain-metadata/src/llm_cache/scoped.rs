//! The scoped, sealed LLM response cache: `llm_responses_sealed`.
//!
//! A cached provider response is a payload. It is derived from a memory's
//! text and can quote that text back verbatim, so §9a's rule applies to it
//! unchanged — *everything derived from a payload is encrypted under the same
//! key* — and so does **I5**: scope comes from the key, never from the
//! request.
//!
//! The table this module replaces satisfied neither. Its key was a bare
//! content hash above every namespace, so two tenants whose input hashed
//! alike shared one row and read each other's provider output; its values
//! were plaintext; and no key destruction could name an entry, because the
//! key carried no subject. **I4** lists the values in its not-reached column
//! for exactly that reason and strikes their stated cover — "a keyed digest"
//! — because a bare content hash is not one.
//!
//! ## What the key carries, and in which order
//!
//! `(namespace, space, subject, row, digest, extractor, version, model)`
//!
//! Scope leads, so every reach the rest of the engine needs is a range over a
//! prefix of one key:
//!
//! - erasure phase 1 enumerates one subject's entries — `(ns, space, subject)`
//! - a space purge takes the space's — `(ns, space)`
//! - `FORGET` range-deletes by row id (§9, §2) — `(ns, space, subject, row)`
//!
//! The extractor, its version and the model trail the digest so one TTL hint
//! still resolves to every row sharing an input: expiry is a property of the
//! row, not of which extractor produced it.
//!
//! ## The digest is keyed, and why that is not optional
//!
//! A cache keyed on content is a membership oracle unless the key is keyed.
//! A bare hash lets anyone who can compute the digest of a guess test whether
//! that text was ever processed — and the digest survives the key that was
//! supposed to reach the text. So the digest is a keyed digest under the
//! **subject's own data key** (§2, §9a, and the same argument §4c rule 1
//! makes for the dedup index): computing a probe needs the key, so destroying
//! the key closes the oracle together with the content.
//!
//! One consequence, stated rather than discovered: a subject whose key is
//! gone has no computable cache key at all, so its entries are not merely
//! unopenable but unaddressable. That is the guarantee working, not a fault.
//!
//! ## An unopenable entry is a MISS, and this is the one place that is right
//!
//! Everywhere else in this crate a payload that will not open is a refusal: a
//! sealed class that reads as an absent one is how a store starts lying about
//! what it holds. A cache is the exception, and only because nothing here is
//! the only copy of anything — every row is recomputable by re-asking the
//! model. So [`CacheRead`] has three non-hit answers and they are **not**
//! interchangeable:
//!
//! - [`CacheRead::Miss`] — no row. The cache has nothing to say.
//! - [`CacheRead::Unopenable`] — a row exists and will not open.
//! - [`CacheRead::KeyUnavailable`] — no key, so no address was even computed.
//!
//! All three make the caller re-derive. Only the first says the cache was
//! empty, and conflating them is how a destroyed key would read as a cold
//! cache in every metric and every log.
//!
//! ## What is not cached
//!
//! A memory that names **no subject** — §3c's delegated, hosted write. §9a
//! gives that class a space-level payload key, which buys cover and not
//! erasure; this module declines to cache it at all instead, because a cache
//! entry is the one payload class the engine can simply not create. The cost
//! is that the hosted path re-asks the model where a first-party write would
//! have hit. The alternative is a cached provider response that no subject
//! erasure can ever name, which is the column **I4** is trying to empty.

use std::time::Duration;

use brain_core::MemoryId;
use brain_crypto::SealedSecret;
use redb::{
    ReadTransaction, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition,
    WriteTransaction,
};

use crate::tables::entity_mention::{
    push_hex, MentionKeyError, RowAad, SubjectDataKeys, SubjectId, SUBJECT_DIGEST_LEN,
};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Bindings.
// ---------------------------------------------------------------------------

/// The row class the AEAD associated data carries for a cached response.
///
/// A cache entry and the memory's own text are bound to overlapping row ids,
/// so the purpose is what stops one opening as the other.
pub const CACHE_RESPONSE_PURPOSE: &str = "brain:llm-cache-response:v1";

/// The keyed digest's domain, separating this module's digests from every
/// other user of the same subject key.
pub const CACHE_DIGEST_DOMAIN: &str = "brain:llm-cache-request:v1";

// ---------------------------------------------------------------------------
// Key and value types.
// ---------------------------------------------------------------------------

/// `(namespace, space, subject, row, digest, extractor_id, extractor_version,
/// model_id)`.
///
/// Fixed-width throughout, so redb's lexicographic order over the tuple is
/// the scope-major order every prefix range in this module depends on.
pub type LlmCacheScopedKey = (
    u32,
    [u8; 16],
    [u8; 16],
    [u8; 16],
    [u8; SUBJECT_DIGEST_LEN],
    u32,
    u32,
    u64,
);

/// `(expiry_unix_secs, namespace, space, subject, row, digest)` — the sweep
/// index, sorted by expiry.
///
/// It carries the whole scope because the main table is scope-major: a hint
/// holding the digest alone could not find the row it is about.
pub type LlmCacheScopedTtlKey = (
    u64,
    u32,
    [u8; 16],
    [u8; 16],
    [u8; 16],
    [u8; SUBJECT_DIGEST_LEN],
);

/// The sealed cache rows.
pub const LLM_RESPONSES_SEALED_TABLE: TableDefinition<
    'static,
    LlmCacheScopedKey,
    SealedLlmResponse,
> = TableDefinition::new("llm_responses_sealed");

/// The sweep index over [`LLM_RESPONSES_SEALED_TABLE`].
pub const LLM_RESPONSE_SEALED_TTL_TABLE: TableDefinition<'static, LlmCacheScopedTtlKey, ()> =
    TableDefinition::new("llm_response_sealed_ttl");

/// One cached provider response, sealed.
///
/// The response is ciphertext; the four scalars beside it are not. They are
/// bookkeeping the sweep and the cost ledger read without opening anything,
/// and none of them is content. The timestamps are deliberately **outside**
/// the associated data: a row whose expiry is later extended must keep
/// opening.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SealedLlmResponse {
    /// The provider's reply, sealed under the row's subject data key and
    /// bound to the whole cache key.
    pub sealed: SealedSecret,
    /// Wall-clock nanoseconds when this row was first cached.
    pub created_at_unix_nanos: u64,
    /// Wall-clock nanoseconds when this row should be evicted. The TTL
    /// index carries second granularity of the same value.
    pub expires_at_unix_nanos: u64,
    /// Tokens the call that produced this row consumed.
    pub token_count: u32,
    /// The model identifier's digest, mirrored from the key for scans that
    /// do not re-derive it.
    pub model_id: u64,
}

crate::impl_redb_rkyv_value!(SealedLlmResponse, "brain_metadata::SealedLlmResponse");

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// What can go wrong writing or reaching a scoped cache row.
///
/// There is no error on the read path: a cache read answers [`CacheRead`] and
/// never fails the caller, because a cache that can fail a write is not a
/// cache.
#[derive(thiserror::Error, Debug)]
pub enum ScopedCacheError {
    /// No data key for the row's subject — absent, never minted, or
    /// destroyed. Nothing is written: a response that cannot be sealed is
    /// not cached, and there is no plaintext fallback.
    #[error("no data key for subject")]
    NoSubjectKey,

    /// The response would not seal.
    #[error("the response could not be sealed")]
    Unsealable,

    /// redb failed.
    #[error("storage: {0}")]
    Storage(String),
}

/// Why a memory cannot key a cache entry.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum LlmCacheKeyingError {
    /// No memory row, or a row belonging to another scope — one answer for
    /// both, exactly as a scoped row read gives one (**I5**).
    #[error("no memory row in scope")]
    NoRow,

    /// The memory names no subject, so no cache entry can be attributed to
    /// one, sealed under one, or reached by one's erasure. Not cached.
    #[error("the memory names no subject")]
    NoSubject,
}

// ---------------------------------------------------------------------------
// Keying.
// ---------------------------------------------------------------------------

/// Everything a cache entry is scoped by, taken off the memory row.
///
/// Read from the row rather than supplied, because the row is the one place
/// that states whose content this is: a caller passing its own subject would
/// be choosing the key it wants rather than the key the row names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmCacheKeying {
    scope: RowScope,
    row: MemoryId,
    subject: SubjectId,
}

/// One cache lookup's non-content components.
///
/// `content` is whatever the caller keys its request over — the prompt input,
/// the neighbourhood, anything that must invalidate the entry. It never
/// reaches the key except through the keyed digest.
#[derive(Debug, Clone, Copy)]
pub struct LlmCacheRequest<'a> {
    /// The interned extractor id.
    pub extractor_id: u32,
    /// The extractor's version, bumped when its prompt or parsing changes.
    pub extractor_version: u32,
    /// The model identifier's digest.
    pub model_id: u64,
    /// The request content the entry is keyed on.
    pub content: &'a [u8],
}

impl LlmCacheKeying {
    /// The keying a memory row's parts imply.
    ///
    /// The parts come off a row the caller has already read; nothing here
    /// invents a subject.
    ///
    /// # Errors
    /// [`LlmCacheKeyingError::NoSubject`] for a memory naming none — §3c's
    /// delegated write, which this module does not cache.
    pub fn of_row_parts(
        scope: RowScope,
        row: MemoryId,
        subject: Option<SubjectId>,
    ) -> Result<Self, LlmCacheKeyingError> {
        let subject = subject.ok_or(LlmCacheKeyingError::NoSubject)?;
        Ok(Self {
            scope,
            row,
            subject,
        })
    }

    /// The keying a memory row implies, asserted against the caller's scope.
    ///
    /// # Errors
    /// [`LlmCacheKeyingError::NoRow`] when the row belongs to another scope;
    /// [`LlmCacheKeyingError::NoSubject`] when it names no subject.
    pub fn of_row(scope: RowScope, row: &MemoryMetadata) -> Result<Self, LlmCacheKeyingError> {
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return Err(LlmCacheKeyingError::NoRow);
        }
        Self::of_row_parts(scope, row.memory_id(), row.subject())
    }

    /// The keying a memory row implies, taking the scope from the row itself.
    ///
    /// For a derivation worker, which has no caller scope to assert: it runs
    /// on the row it was handed, and the row names the space and the subject.
    ///
    /// # Errors
    /// [`LlmCacheKeyingError::NoSubject`] when the row names no subject.
    pub fn of_row_unscoped(row: &MemoryMetadata) -> Result<Self, LlmCacheKeyingError> {
        Self::of_row_parts(
            RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
            row.memory_id(),
            row.subject(),
        )
    }

    /// The keying the committed memory row for `id` implies.
    ///
    /// # Errors
    /// [`LlmCacheKeyingError::NoRow`] when no row exists or it cannot be
    /// read; [`LlmCacheKeyingError::NoSubject`] when it names no subject.
    pub fn of_memory(rtxn: &ReadTransaction, id: MemoryId) -> Result<Self, LlmCacheKeyingError> {
        let t = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|_| LlmCacheKeyingError::NoRow)?;
        let row = t
            .get(id.to_be_bytes())
            .map_err(|_| LlmCacheKeyingError::NoRow)?
            .ok_or(LlmCacheKeyingError::NoRow)?;
        Self::of_row_unscoped(&row.value())
    }

    /// The scope this entry belongs to.
    #[must_use]
    pub const fn scope(&self) -> RowScope {
        self.scope
    }

    /// The memory the entry was derived from.
    #[must_use]
    pub const fn row(&self) -> MemoryId {
        self.row
    }

    /// The subject whose key the entry is under.
    #[must_use]
    pub const fn subject(&self) -> SubjectId {
        self.subject
    }

    /// The keyed digest of one request under the row's subject key.
    ///
    /// The preimage is scope, subject, row, extractor, version and model —
    /// all fixed-width — followed by the content, so no two requests can
    /// produce one preimage however the content ends.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSubjectKey`] once the subject's key is gone, at
    /// which point the entry has no computable address.
    fn digest(
        &self,
        keys: &dyn SubjectDataKeys,
        req: &LlmCacheRequest<'_>,
    ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
        let mut preimage = Vec::with_capacity(68 + req.content.len());
        preimage.extend_from_slice(&self.scope.namespace_id.to_be_bytes());
        preimage.extend_from_slice(&self.scope.space_id_bytes);
        preimage.extend_from_slice(&self.subject.to_bytes());
        preimage.extend_from_slice(&self.row.to_be_bytes());
        preimage.extend_from_slice(&req.extractor_id.to_be_bytes());
        preimage.extend_from_slice(&req.extractor_version.to_be_bytes());
        preimage.extend_from_slice(&req.model_id.to_be_bytes());
        preimage.extend_from_slice(req.content);
        keys.subject_keyed_digest(
            self.subject,
            &self.routing_aad(),
            CACHE_DIGEST_DOMAIN,
            &preimage,
        )
    }

    /// The binding a routing key source reads to pick a key tree. Only its
    /// namespace is load-bearing here; the digest has no ciphertext to bind.
    fn routing_aad(&self) -> RowAad {
        let mut row = String::with_capacity(72);
        push_hex(&mut row, &self.scope.space_id_bytes);
        row.push(':');
        push_hex(&mut row, &self.row.to_be_bytes());
        row.push(':');
        push_hex(&mut row, &self.subject.to_bytes());
        RowAad::new(
            self.scope.namespace_id.to_string(),
            row,
            CACHE_RESPONSE_PURPOSE,
        )
    }

    /// The associated data a cached response is sealed against: the whole
    /// cache key, rendered.
    ///
    /// Every component of the key is in it, so a ciphertext cannot be moved
    /// to another space, subject, memory, request, extractor, version or
    /// model and still open. The timestamps are absent on purpose — they add
    /// no binding the key does not already give, and a re-cached row whose
    /// expiry moves would otherwise stop opening.
    fn aad(&self, digest: &[u8; SUBJECT_DIGEST_LEN], req: &LlmCacheRequest<'_>) -> RowAad {
        let mut row = String::with_capacity(176);
        push_hex(&mut row, &self.scope.space_id_bytes);
        row.push(':');
        push_hex(&mut row, &self.row.to_be_bytes());
        row.push(':');
        push_hex(&mut row, &self.subject.to_bytes());
        row.push(':');
        push_hex(&mut row, digest);
        row.push(':');
        push_hex(&mut row, &req.extractor_id.to_be_bytes());
        row.push(':');
        push_hex(&mut row, &req.extractor_version.to_be_bytes());
        row.push(':');
        push_hex(&mut row, &req.model_id.to_be_bytes());
        RowAad::new(
            self.scope.namespace_id.to_string(),
            row,
            CACHE_RESPONSE_PURPOSE,
        )
    }

    /// The table key for one request.
    fn table_key(
        &self,
        digest: [u8; SUBJECT_DIGEST_LEN],
        req: &LlmCacheRequest<'_>,
    ) -> LlmCacheScopedKey {
        (
            self.scope.namespace_id,
            self.scope.space_id_bytes,
            self.subject.to_bytes(),
            self.row.to_be_bytes(),
            digest,
            req.extractor_id,
            req.extractor_version,
            req.model_id,
        )
    }
}

// ---------------------------------------------------------------------------
// Reading.
// ---------------------------------------------------------------------------

/// What a cache read found.
///
/// Three different non-hits, because a destroyed key must not read as a cold
/// cache. Every one of them tells the caller to re-derive; only
/// [`Self::Miss`] says the cache was empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheRead {
    /// The row opened. Plaintext response bytes.
    Hit(Vec<u8>),
    /// No row for this key.
    Miss,
    /// A row exists and will not open: the key is wrong, the ciphertext does
    /// not authenticate, or it was sealed for another row. One value for all
    /// three — telling them apart answers questions about data the caller is
    /// not entitled to (**I5**).
    Unopenable,
    /// No key material for the subject, so no address was computed and no
    /// lookup was attempted. After an erasure this is the expected answer.
    KeyUnavailable,
}

impl CacheRead {
    /// The response bytes, for the one variant that has them.
    #[must_use]
    pub fn into_hit(self) -> Option<Vec<u8>> {
        match self {
            Self::Hit(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Whether this is a hit.
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        matches!(self, Self::Hit(_))
    }

    /// The operator-facing name of a non-hit, for a log line or a counter.
    /// `None` for a hit.
    #[must_use]
    pub const fn miss_reason(&self) -> Option<&'static str> {
        match self {
            Self::Hit(_) => None,
            Self::Miss => Some("absent"),
            Self::Unopenable => Some("unopenable"),
            Self::KeyUnavailable => Some("key_unavailable"),
        }
    }
}

/// Look one request up.
///
/// Never returns an error: every failure is a named non-hit, warned once, and
/// the caller re-derives. A cache read that could fail a write would make the
/// cache a correctness dependency, which it is not.
pub fn scoped_get(
    rtxn: &ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &LlmCacheKeying,
    req: &LlmCacheRequest<'_>,
) -> CacheRead {
    let Some(keys) = keys else {
        return CacheRead::KeyUnavailable;
    };
    let digest = match keying.digest(keys, req) {
        Ok(digest) => digest,
        Err(error) => {
            tracing::debug!(
                target: "brain_metadata::llm_cache",
                namespace = keying.scope.namespace_id,
                %error,
                "no key for this subject, so a cached response has no computable \
                 address; treating as a miss",
            );
            return CacheRead::KeyUnavailable;
        }
    };
    let table = match rtxn.open_table(LLM_RESPONSES_SEALED_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return CacheRead::Miss,
        Err(error) => {
            tracing::warn!(
                target: "brain_metadata::llm_cache",
                %error,
                "sealed cache table would not open; treating as a miss",
            );
            return CacheRead::Miss;
        }
    };
    let stored = match table.get(&keying.table_key(digest, req)) {
        Ok(Some(row)) => row.value(),
        Ok(None) => return CacheRead::Miss,
        Err(error) => {
            tracing::warn!(
                target: "brain_metadata::llm_cache",
                %error,
                "sealed cache read failed; treating as a miss",
            );
            return CacheRead::Miss;
        }
    };
    match keys.open_subject_payload(keying.subject, &keying.aad(&digest, req), &stored.sealed) {
        Ok(plaintext) => CacheRead::Hit(plaintext.to_vec()),
        Err(error) => {
            // The row is present and its content is not readable, which is a
            // different fact from an empty cache and is logged as one. After
            // an erasure it is also the correct state for the row to be in.
            tracing::warn!(
                target: "brain_metadata::llm_cache",
                namespace = keying.scope.namespace_id,
                %error,
                "a cached provider response did not open; treating as a miss, not an error",
            );
            CacheRead::Unopenable
        }
    }
}

// ---------------------------------------------------------------------------
// Writing.
// ---------------------------------------------------------------------------

/// Seal `response` and store it, with its sweep hint, inside `wtxn`.
///
/// The caller commits. Both tables are written in the one transaction: a row
/// without its hint is a row the sweep can never find, which is how a cache
/// with a TTL grows without bound.
///
/// # Errors
/// [`ScopedCacheError::NoSubjectKey`] when the subject's key is absent or
/// destroyed, [`ScopedCacheError::Unsealable`] when the AEAD fails, and
/// [`ScopedCacheError::Storage`] on a redb fault. Nothing is written in any
/// of the three: a response that cannot be sealed is not cached.
#[allow(clippy::too_many_arguments)]
pub fn scoped_put(
    wtxn: &WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &LlmCacheKeying,
    req: &LlmCacheRequest<'_>,
    response: &[u8],
    token_count: u32,
    now_unix_nanos: u64,
    ttl: Duration,
) -> Result<(), ScopedCacheError> {
    let keys = keys.ok_or(ScopedCacheError::NoSubjectKey)?;
    let digest = keying
        .digest(keys, req)
        .map_err(|_| ScopedCacheError::NoSubjectKey)?;
    let aad = keying.aad(&digest, req);
    let sealed = keys
        .seal_subject_payload(keying.subject, &aad, response)
        .map_err(|e| match e {
            MentionKeyError::NoSubjectKey => ScopedCacheError::NoSubjectKey,
            _ => ScopedCacheError::Unsealable,
        })?;

    let expires_at_unix_nanos = now_unix_nanos.saturating_add(ttl.as_nanos() as u64);
    let key = keying.table_key(digest, req);
    let value = SealedLlmResponse {
        sealed,
        created_at_unix_nanos: now_unix_nanos,
        expires_at_unix_nanos,
        token_count,
        model_id: req.model_id,
    };
    {
        let mut table = wtxn
            .open_table(LLM_RESPONSES_SEALED_TABLE)
            .map_err(|e| ScopedCacheError::Storage(format!("open sealed responses: {e}")))?;
        table
            .insert(&key, &value)
            .map_err(|e| ScopedCacheError::Storage(format!("insert sealed response: {e}")))?;
    }
    {
        let mut ttl_table = wtxn
            .open_table(LLM_RESPONSE_SEALED_TTL_TABLE)
            .map_err(|e| ScopedCacheError::Storage(format!("open sealed ttl: {e}")))?;
        ttl_table
            .insert(&ttl_key(&key, expires_at_unix_nanos / 1_000_000_000), &())
            .map_err(|e| ScopedCacheError::Storage(format!("insert sealed ttl: {e}")))?;
    }
    Ok(())
}

/// The sweep hint for one row.
fn ttl_key(key: &LlmCacheScopedKey, expiry_unix_secs: u64) -> LlmCacheScopedTtlKey {
    (expiry_unix_secs, key.0, key.1, key.2, key.3, key.4)
}

// ---------------------------------------------------------------------------
// Reach: erasure, purge and FORGET.
// ---------------------------------------------------------------------------

/// Delete every cache entry one subject's text produced, in one space.
///
/// Erasure phase 1's enumeration. It runs **beside** the key destruction
/// rather than instead of it: the destruction is what makes the ciphertext
/// unreadable everywhere, including in a snapshot, and this is what leaves
/// no addressable row behind in the live store.
///
/// # Errors
/// [`ScopedCacheError::Storage`] on a redb fault.
pub fn drop_subject(
    wtxn: &WriteTransaction,
    namespace: u32,
    space: [u8; 16],
    subject: SubjectId,
) -> Result<usize, ScopedCacheError> {
    let subject = subject.to_bytes();
    drop_range(
        wtxn,
        (namespace, space, subject, [0u8; 16], [0u8; 32], 0, 0, 0),
        (
            namespace,
            space,
            subject,
            [0xFFu8; 16],
            [0xFFu8; 32],
            u32::MAX,
            u32::MAX,
            u64::MAX,
        ),
    )
}

/// Delete every cache entry in one space, whatever subject produced it.
///
/// A space purge. The space key dies with the space, so every entry is
/// already unopenable; this removes the rows as well, because a purge
/// releases a directory rather than relying on a key.
///
/// # Errors
/// [`ScopedCacheError::Storage`] on a redb fault.
pub fn drop_space(
    wtxn: &WriteTransaction,
    namespace: u32,
    space: [u8; 16],
) -> Result<usize, ScopedCacheError> {
    drop_range(
        wtxn,
        (namespace, space, [0u8; 16], [0u8; 16], [0u8; 32], 0, 0, 0),
        (
            namespace,
            space,
            [0xFFu8; 16],
            [0xFFu8; 16],
            [0xFFu8; 32],
            u32::MAX,
            u32::MAX,
            u64::MAX,
        ),
    )
}

/// Delete every cache entry one memory produced.
///
/// `FORGET`'s "its `llm_cache` entries are range-deleted by row id" (§9).
/// The row id is a key prefix precisely so this is a range and not a scan.
///
/// # Errors
/// [`ScopedCacheError::Storage`] on a redb fault.
pub fn drop_row(
    wtxn: &WriteTransaction,
    namespace: u32,
    space: [u8; 16],
    subject: SubjectId,
    row: MemoryId,
) -> Result<usize, ScopedCacheError> {
    let subject = subject.to_bytes();
    let row = row.to_be_bytes();
    drop_range(
        wtxn,
        (namespace, space, subject, row, [0u8; 32], 0, 0, 0),
        (
            namespace,
            space,
            subject,
            row,
            [0xFFu8; 32],
            u32::MAX,
            u32::MAX,
            u64::MAX,
        ),
    )
}

/// Remove every row in `lo..=hi`, and the sweep hint each one owns.
///
/// Collected first and removed after: a delete while an iterator's borrow is
/// alive is the one thing redb will not do here.
fn drop_range(
    wtxn: &WriteTransaction,
    lo: LlmCacheScopedKey,
    hi: LlmCacheScopedKey,
) -> Result<usize, ScopedCacheError> {
    let victims = match wtxn.open_table(LLM_RESPONSES_SEALED_TABLE) {
        Ok(table) => {
            let mut acc: Vec<(LlmCacheScopedKey, u64)> = Vec::new();
            let iter = table
                .range(lo..=hi)
                .map_err(|e| ScopedCacheError::Storage(format!("range sealed responses: {e}")))?;
            for entry in iter {
                let (k, v) =
                    entry.map_err(|e| ScopedCacheError::Storage(format!("scan sealed: {e}")))?;
                acc.push((k.value(), v.value().expires_at_unix_nanos / 1_000_000_000));
            }
            acc
        }
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(0),
        Err(e) => return Err(ScopedCacheError::Storage(format!("open sealed: {e}"))),
    };

    let mut removed = 0usize;
    {
        let mut table = wtxn
            .open_table(LLM_RESPONSES_SEALED_TABLE)
            .map_err(|e| ScopedCacheError::Storage(format!("open sealed: {e}")))?;
        let mut ttl_table = wtxn
            .open_table(LLM_RESPONSE_SEALED_TTL_TABLE)
            .map_err(|e| ScopedCacheError::Storage(format!("open sealed ttl: {e}")))?;
        for (key, expiry_secs) in &victims {
            if table
                .remove(key)
                .map_err(|e| ScopedCacheError::Storage(format!("remove sealed: {e}")))?
                .is_some()
            {
                removed += 1;
            }
            let _ = ttl_table
                .remove(&ttl_key(key, *expiry_secs))
                .map_err(|e| ScopedCacheError::Storage(format!("remove sealed ttl: {e}")))?;
        }
    }
    Ok(removed)
}

// ---------------------------------------------------------------------------
// Sweeping.
// ---------------------------------------------------------------------------

/// Retire every sealed row whose own expiry has passed, inside `wtxn`.
///
/// Walks the hint index in expiry order and, for each hint, range-scans the
/// trailing extractor / version / model components so one hint reaches every
/// row sharing an input. A row is removed only when **its own** expiry has
/// passed: re-caching the same key with a longer TTL overwrites the row and
/// leaves the earlier hint behind, and that stale hint must not evict a row
/// that is live again.
///
/// Returns the number of hints retired.
///
/// # Errors
/// [`ScopedCacheError::Storage`] on a redb fault.
pub fn sweep_expired_sealed(
    wtxn: &WriteTransaction,
    now_unix_secs: u64,
) -> Result<usize, ScopedCacheError> {
    let hints: Vec<LlmCacheScopedTtlKey> = match wtxn.open_table(LLM_RESPONSE_SEALED_TTL_TABLE) {
        Ok(table) => {
            let lo: LlmCacheScopedTtlKey = (0, 0, [0u8; 16], [0u8; 16], [0u8; 16], [0u8; 32]);
            let hi: LlmCacheScopedTtlKey = (
                now_unix_secs,
                u32::MAX,
                [0xFFu8; 16],
                [0xFFu8; 16],
                [0xFFu8; 16],
                [0xFFu8; 32],
            );
            let mut acc = Vec::new();
            let iter = table
                .range(lo..=hi)
                .map_err(|e| ScopedCacheError::Storage(format!("range sealed ttl: {e}")))?;
            for entry in iter {
                let (k, _) = entry
                    .map_err(|e| ScopedCacheError::Storage(format!("scan sealed ttl: {e}")))?;
                acc.push(k.value());
            }
            acc
        }
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(0),
        Err(e) => return Err(ScopedCacheError::Storage(format!("open sealed ttl: {e}"))),
    };

    let mut victims: Vec<LlmCacheScopedKey> = Vec::new();
    if !hints.is_empty() {
        let table = wtxn
            .open_table(LLM_RESPONSES_SEALED_TABLE)
            .map_err(|e| ScopedCacheError::Storage(format!("open sealed: {e}")))?;
        for hint in &hints {
            let lo: LlmCacheScopedKey = (hint.1, hint.2, hint.3, hint.4, hint.5, 0, 0, 0);
            let hi: LlmCacheScopedKey = (
                hint.1,
                hint.2,
                hint.3,
                hint.4,
                hint.5,
                u32::MAX,
                u32::MAX,
                u64::MAX,
            );
            let iter = table
                .range(lo..=hi)
                .map_err(|e| ScopedCacheError::Storage(format!("range sealed: {e}")))?;
            for entry in iter {
                let (k, v) =
                    entry.map_err(|e| ScopedCacheError::Storage(format!("scan sealed: {e}")))?;
                if v.value().expires_at_unix_nanos / 1_000_000_000 <= now_unix_secs {
                    victims.push(k.value());
                }
            }
        }
    }

    let mut retired = 0usize;
    {
        let mut table = wtxn
            .open_table(LLM_RESPONSES_SEALED_TABLE)
            .map_err(|e| ScopedCacheError::Storage(format!("open sealed: {e}")))?;
        let mut ttl_table = wtxn
            .open_table(LLM_RESPONSE_SEALED_TTL_TABLE)
            .map_err(|e| ScopedCacheError::Storage(format!("open sealed ttl: {e}")))?;
        for key in &victims {
            let _ = table
                .remove(key)
                .map_err(|e| ScopedCacheError::Storage(format!("remove sealed: {e}")))?;
        }
        for hint in &hints {
            if ttl_table
                .remove(hint)
                .map_err(|e| ScopedCacheError::Storage(format!("remove sealed ttl: {e}")))?
                .is_some()
            {
                retired += 1;
            }
        }
    }
    Ok(retired)
}

/// Whether this file already holds a sealed cache row.
///
/// The question the sealed-payload format stamp's initialization turns on: a
/// file with nothing sealed is bound to no format, and stamping it current
/// claims nothing.
///
/// # Errors
/// [`ScopedCacheError::Storage`] on a redb fault.
pub fn holds_sealed_rows(db: &redb::Database) -> Result<bool, ScopedCacheError> {
    let rtxn = db
        .begin_read()
        .map_err(|e| ScopedCacheError::Storage(format!("begin_read: {e}")))?;
    match rtxn.open_table(LLM_RESPONSES_SEALED_TABLE) {
        Ok(table) => Ok(!table
            .is_empty()
            .map_err(|e| ScopedCacheError::Storage(format!("is_empty: {e}")))?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(e) => Err(ScopedCacheError::Storage(format!("open sealed: {e}"))),
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_crypto::KeyRing;
    use redb::Database;
    use zeroize::Zeroizing;

    const NS: u32 = 7;
    const SPACE_A: [u8; 16] = [0xA1; 16];
    const SPACE_B: [u8; 16] = [0xB2; 16];

    /// A key source holding one subject data key and one digest key, with
    /// each independently removable.
    ///
    /// Two keys rather than one so the tests can separate the two failures
    /// the production path keeps separate: a digest that cannot be computed
    /// (no address) and a ciphertext that will not open (an unreadable row).
    struct TestKeys {
        dk: Option<[u8; 32]>,
        mac: Option<[u8; 32]>,
    }

    impl TestKeys {
        fn new(seed: u8) -> Self {
            Self {
                dk: Some([seed; 32]),
                mac: Some([seed ^ 0x5A; 32]),
            }
        }

        /// The subject's data key destroyed, its digest key intact: the row
        /// is still addressable and no longer readable.
        fn without_data_key(seed: u8) -> Self {
            Self {
                dk: None,
                mac: Some([seed ^ 0x5A; 32]),
            }
        }

        /// Both gone, which is what an erasure actually leaves.
        fn erased() -> Self {
            Self {
                dk: None,
                mac: None,
            }
        }

        /// A different data key under the same digest key: the row is found
        /// and does not authenticate.
        fn with_foreign_data_key(seed: u8) -> Self {
            Self {
                dk: Some([0xEE; 32]),
                mac: Some([seed ^ 0x5A; 32]),
            }
        }
    }

    impl SubjectDataKeys for TestKeys {
        fn holds_subject(&self, _subject: SubjectId) -> bool {
            self.dk.is_some()
        }

        fn seal_subject_payload(
            &self,
            _subject: SubjectId,
            aad: &RowAad,
            plaintext: &[u8],
        ) -> Result<SealedSecret, MentionKeyError> {
            let dk = self.dk.ok_or(MentionKeyError::NoSubjectKey)?;
            Ok(KeyRing::new(0, &dk)?.seal(plaintext, aad.binding())?)
        }

        fn open_subject_payload(
            &self,
            _subject: SubjectId,
            aad: &RowAad,
            sealed: &SealedSecret,
        ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
            let dk = self.dk.ok_or(MentionKeyError::NoSubjectKey)?;
            Ok(KeyRing::new(0, &dk)?.open(sealed, aad.binding())?)
        }

        fn holds_space_payload_key(&self) -> bool {
            false
        }

        fn seal_space_payload(
            &self,
            _aad: &RowAad,
            _plaintext: &[u8],
        ) -> Result<SealedSecret, MentionKeyError> {
            Err(MentionKeyError::NoSpaceKey)
        }

        fn open_space_payload(
            &self,
            _aad: &RowAad,
            _sealed: &SealedSecret,
        ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
            Err(MentionKeyError::NoSpaceKey)
        }

        fn subject_keyed_digest(
            &self,
            _subject: SubjectId,
            _aad: &RowAad,
            domain: &str,
            preimage: &[u8],
        ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
            let mac = self.mac.ok_or(MentionKeyError::NoSubjectKey)?;
            Ok(crate::tables::entity_mention::subject_keyed_digest_with(
                &mac, domain, preimage,
            ))
        }
    }

    fn db(dir: &tempfile::TempDir, name: &str) -> Database {
        let db = Database::create(dir.path().join(name)).unwrap();
        let wtxn = db.begin_write().unwrap();
        {
            let _ = wtxn.open_table(LLM_RESPONSES_SEALED_TABLE).unwrap();
            let _ = wtxn.open_table(LLM_RESPONSE_SEALED_TTL_TABLE).unwrap();
        }
        wtxn.commit().unwrap();
        db
    }

    fn keying(space: [u8; 16], subject: u8, slot: u64) -> LlmCacheKeying {
        LlmCacheKeying::of_row_parts(
            RowScope::from_bytes(NS, space),
            MemoryId::from_raw(u128::from(slot)),
            Some(SubjectId::from_bytes([subject; 16])),
        )
        .unwrap()
    }

    fn request(content: &[u8]) -> LlmCacheRequest<'_> {
        LlmCacheRequest {
            extractor_id: 3,
            extractor_version: 1,
            model_id: 0x0123_4567_89AB_CDEF,
            content,
        }
    }

    fn put(db: &Database, keys: &TestKeys, k: &LlmCacheKeying, content: &[u8], body: &[u8]) {
        put_at(db, keys, k, content, body, 1_000_000_000_000_000_000);
    }

    fn put_at(
        db: &Database,
        keys: &TestKeys,
        k: &LlmCacheKeying,
        content: &[u8],
        body: &[u8],
        now_nanos: u64,
    ) {
        let wtxn = db.begin_write().unwrap();
        scoped_put(
            &wtxn,
            Some(keys),
            k,
            &request(content),
            body,
            42,
            now_nanos,
            Duration::from_secs(3600),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn get(db: &Database, keys: &TestKeys, k: &LlmCacheKeying, content: &[u8]) -> CacheRead {
        let rtxn = db.begin_read().unwrap();
        scoped_get(&rtxn, Some(keys), k, &request(content))
    }

    #[test]
    fn a_response_round_trips_under_its_own_subject() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        put(&db, &keys, &k, b"the input", b"the reply");
        assert_eq!(
            get(&db, &keys, &k, b"the input"),
            CacheRead::Hit(b"the reply".to_vec())
        );
    }

    #[test]
    fn two_subjects_with_identical_input_do_not_share_a_row() {
        // The cross-tenant read, asserted closed. Identical content,
        // identical extractor, version and model: two rows, and neither
        // subject's lookup reaches the other's.
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let a_keys = TestKeys::new(1);
        let b_keys = TestKeys::new(2);
        let a = keying(SPACE_A, 0x11, 1);
        let b = keying(SPACE_A, 0x22, 2);
        put(&db, &a_keys, &a, b"same text", b"a's reply");
        assert_eq!(get(&db, &b_keys, &b, b"same text"), CacheRead::Miss);
        put(&db, &b_keys, &b, b"same text", b"b's reply");
        assert_eq!(
            get(&db, &a_keys, &a, b"same text"),
            CacheRead::Hit(b"a's reply".to_vec())
        );
        assert_eq!(
            get(&db, &b_keys, &b, b"same text"),
            CacheRead::Hit(b"b's reply".to_vec())
        );
    }

    #[test]
    fn two_spaces_do_not_share_a_row() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let a = keying(SPACE_A, 0x11, 1);
        let b = keying(SPACE_B, 0x11, 1);
        put(&db, &keys, &a, b"same text", b"a's reply");
        assert_eq!(get(&db, &keys, &b, b"same text"), CacheRead::Miss);
    }

    #[test]
    fn the_key_is_a_keyed_digest_and_not_a_content_hash() {
        // Two key sources, same content, same scope: different addresses. A
        // bare content hash would make these one row, which is the
        // membership oracle §4c r1 names.
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let k = keying(SPACE_A, 0x11, 1);
        let one = TestKeys::new(1);
        let two = TestKeys::new(9);
        put(&db, &one, &k, b"secret text", b"reply");
        assert_eq!(
            get(&db, &two, &k, b"secret text"),
            CacheRead::Miss,
            "a prober without the subject's digest key must not be able to \
             address the row at all"
        );
    }

    #[test]
    fn an_erased_subject_cannot_even_address_its_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        put(&db, &keys, &k, b"the input", b"the reply");
        let erased = TestKeys::erased();
        assert_eq!(
            get(&db, &erased, &k, b"the input"),
            CacheRead::KeyUnavailable,
            "a destroyed key leaves no computable address, and that is a \
             named non-hit rather than an error"
        );
    }

    #[test]
    fn a_row_that_will_not_open_is_a_miss_with_its_own_name() {
        // The one place a fail-closed read would be wrong. The row is found
        // and does not authenticate; the caller re-derives, and the answer
        // is NOT the same value an empty cache gives.
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        put(&db, &keys, &k, b"the input", b"the reply");

        let no_dk = TestKeys::without_data_key(1);
        assert_eq!(get(&db, &no_dk, &k, b"the input"), CacheRead::Unopenable);

        let foreign = TestKeys::with_foreign_data_key(1);
        assert_eq!(get(&db, &foreign, &k, b"the input"), CacheRead::Unopenable);
    }

    #[test]
    fn an_absent_row_and_an_unopenable_one_are_different_answers() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        put(&db, &keys, &k, b"stored", b"reply");
        let no_dk = TestKeys::without_data_key(1);
        assert_eq!(get(&db, &keys, &k, b"never stored"), CacheRead::Miss);
        assert_eq!(get(&db, &no_dk, &k, b"stored"), CacheRead::Unopenable);
        assert_ne!(
            CacheRead::Miss.miss_reason(),
            CacheRead::Unopenable.miss_reason()
        );
        assert_ne!(
            CacheRead::Miss.miss_reason(),
            CacheRead::KeyUnavailable.miss_reason()
        );
    }

    #[test]
    fn a_memory_naming_no_subject_is_not_cacheable() {
        assert_eq!(
            LlmCacheKeying::of_row_parts(
                RowScope::from_bytes(NS, SPACE_A),
                MemoryId::from_raw(1),
                None
            ),
            Err(LlmCacheKeyingError::NoSubject)
        );
    }

    #[test]
    fn a_ciphertext_does_not_open_on_another_request() {
        // The seal is bound to the whole cache key, so a row moved to
        // another request's address is unopenable rather than readable as
        // that request's answer.
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        put(&db, &keys, &k, b"input one", b"reply one");
        put(&db, &keys, &k, b"input two", b"reply two");

        let (key_one, key_two, value_one) = {
            let rtxn = db.begin_read().unwrap();
            let t = rtxn.open_table(LLM_RESPONSES_SEALED_TABLE).unwrap();
            let mut rows: Vec<(LlmCacheScopedKey, SealedLlmResponse)> = Vec::new();
            for entry in t.iter().unwrap() {
                let (k, v) = entry.unwrap();
                rows.push((k.value(), v.value()));
            }
            assert_eq!(rows.len(), 2);
            (rows[0].0, rows[1].0, rows[0].1.clone())
        };
        assert_ne!(key_one, key_two);
        {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(LLM_RESPONSES_SEALED_TABLE).unwrap();
                t.insert(&key_two, &value_one).unwrap();
            }
            wtxn.commit().unwrap();
        }
        let outcomes = [
            get(&db, &keys, &k, b"input one"),
            get(&db, &keys, &k, b"input two"),
        ];
        assert!(
            outcomes.contains(&CacheRead::Unopenable),
            "a relocated ciphertext must fail to open, not decrypt as the \
             other request's answer: {outcomes:?}"
        );
    }

    #[test]
    fn put_writes_the_sweep_hint_with_the_row() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        put(&db, &keys, &k, b"the input", b"the reply");
        let rtxn = db.begin_read().unwrap();
        let hints = rtxn
            .open_table(LLM_RESPONSE_SEALED_TTL_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        assert_eq!(
            hints, 1,
            "a row with no hint is a row the sweep never finds"
        );
    }

    #[test]
    fn drop_subject_takes_its_own_rows_and_leaves_a_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let a_keys = TestKeys::new(1);
        let b_keys = TestKeys::new(2);
        let a = keying(SPACE_A, 0x11, 1);
        let b = keying(SPACE_A, 0x22, 2);
        put(&db, &a_keys, &a, b"one", b"r1");
        put(&db, &a_keys, &a, b"two", b"r2");
        put(&db, &b_keys, &b, b"one", b"r3");

        let wtxn = db.begin_write().unwrap();
        let removed = drop_subject(&wtxn, NS, SPACE_A, a.subject()).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(removed, 2);
        assert_eq!(get(&db, &a_keys, &a, b"one"), CacheRead::Miss);
        assert_eq!(
            get(&db, &b_keys, &b, b"one"),
            CacheRead::Hit(b"r3".to_vec())
        );
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            rtxn.open_table(LLM_RESPONSE_SEALED_TTL_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            1,
            "the hints go with the rows"
        );
    }

    #[test]
    fn drop_space_takes_every_subject_in_it_and_no_other_space() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let a1 = keying(SPACE_A, 0x11, 1);
        let a2 = keying(SPACE_A, 0x22, 2);
        let b1 = keying(SPACE_B, 0x11, 1);
        put(&db, &keys, &a1, b"x", b"r1");
        put(&db, &keys, &a2, b"x", b"r2");
        put(&db, &keys, &b1, b"x", b"r3");

        let wtxn = db.begin_write().unwrap();
        let removed = drop_space(&wtxn, NS, SPACE_A).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(removed, 2);
        assert_eq!(get(&db, &keys, &b1, b"x"), CacheRead::Hit(b"r3".to_vec()));
    }

    #[test]
    fn drop_row_takes_one_memorys_entries_only() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let one = keying(SPACE_A, 0x11, 1);
        let two = keying(SPACE_A, 0x11, 2);
        put(&db, &keys, &one, b"a", b"r1");
        put(&db, &keys, &one, b"b", b"r2");
        put(&db, &keys, &two, b"a", b"r3");

        let wtxn = db.begin_write().unwrap();
        let removed = drop_row(&wtxn, NS, SPACE_A, one.subject(), one.row()).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(removed, 2);
        assert_eq!(get(&db, &keys, &one, b"a"), CacheRead::Miss);
        assert_eq!(get(&db, &keys, &two, b"a"), CacheRead::Hit(b"r3".to_vec()));
    }

    #[test]
    fn the_sweep_retires_only_rows_whose_own_expiry_passed() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        // The TTL is one hour, so these expire at 3_700s and 11_600s.
        put_at(&db, &keys, &k, b"old", b"r1", 100 * 1_000_000_000);
        put_at(&db, &keys, &k, b"new", b"r2", 8_000 * 1_000_000_000);

        let wtxn = db.begin_write().unwrap();
        let retired = sweep_expired_sealed(&wtxn, 5_000).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(retired, 1);
        assert_eq!(get(&db, &keys, &k, b"old"), CacheRead::Miss);
        assert_eq!(get(&db, &keys, &k, b"new"), CacheRead::Hit(b"r2".to_vec()));
    }

    #[test]
    fn holds_sealed_rows_sees_a_row_and_an_empty_file_apart() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(&dir, "c.redb");
        assert!(!holds_sealed_rows(&db).unwrap());
        let keys = TestKeys::new(1);
        let k = keying(SPACE_A, 0x11, 1);
        put(&db, &keys, &k, b"x", b"r");
        assert!(holds_sealed_rows(&db).unwrap());
    }
}

// ---------------------------------------------------------------------------
// Through a space store.
// ---------------------------------------------------------------------------

/// The cached response for memory `id`'s request, read from the cache beside
/// `store` and opened under the memory's subject key.
///
/// `None` for every non-hit — a cold cache, a memory naming no subject, a
/// destroyed key — because the caller re-asks the model in each case.
#[must_use]
pub fn store_get(
    store: &crate::MetadataDb,
    id: MemoryId,
    req: &LlmCacheRequest<'_>,
) -> Option<Vec<u8>> {
    let cache = store.llm_cache()?;
    let keying = LlmCacheKeying::of_memory(&store.read_txn().ok()?, id).ok()?;
    let db = cache.lock();
    let rtxn = db.read_txn().ok()?;
    scoped_get(&rtxn, store.subject_keys(), &keying, req).into_hit()
}

/// Seal and store `response` for memory `id`'s request in the cache beside
/// `store`. A store with no cache, or a memory naming no subject, caches
/// nothing and is not an error: the response is recomputable.
///
/// # Errors
/// The seal or the write.
pub fn store_put(
    store: &crate::MetadataDb,
    id: MemoryId,
    req: &LlmCacheRequest<'_>,
    response: &[u8],
    token_count: u32,
    now_unix_nanos: u64,
    ttl: Duration,
) -> Result<(), ScopedCacheError> {
    let Some(cache) = store.llm_cache() else {
        return Ok(());
    };
    let rtxn = store
        .read_txn()
        .map_err(|e| ScopedCacheError::Storage(format!("read memory row: {e}")))?;
    let Ok(keying) = LlmCacheKeying::of_memory(&rtxn, id) else {
        return Ok(());
    };
    drop(rtxn);
    let mut db = cache.lock();
    let wtxn = db
        .write_txn()
        .map_err(|e| ScopedCacheError::Storage(format!("cache write txn: {e}")))?;
    scoped_put(
        &wtxn,
        store.subject_keys(),
        &keying,
        req,
        response,
        token_count,
        now_unix_nanos,
        ttl,
    )?;
    wtxn.commit()
        .map_err(|e| ScopedCacheError::Storage(format!("cache commit: {e}")))
}
