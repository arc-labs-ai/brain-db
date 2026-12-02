//! Recovery apply paths for memory-row WAL payloads.
//!
//! Covers:
//! - [`EncodePayload`] — insert memory + text + idempotency + fingerprint + edges
//! - [`ForgetPayload`] — tombstone (clear ACTIVE + stamp tombstoned_at),
//!   drop timeline + dedup fingerprint; hard mode also sets HARD_FORGOTTEN
//!   and purges text + artifact + vector rows and the vector pointer
//! - [`UpdateKindPayload`] — change a memory's kind
//! - [`UpdateSessionPayload`] — change a memory's session_id and refile its
//!   timeline entry under the new session
//! - [`MigrateEmbeddingPayload`] — swap the embedding fingerprint and copy the
//!   record's sealed new vector into the embedding's durable home, within the
//!   record's own `(namespace, space)` scope
//!
//! Every helper opens its own write txn, applies, calls
//! `MetadataDb::bump_next_lsn_in_txn`, then commits.
//!
//! ## Sealed row payloads are copied; frame payloads are opened and re-sealed
//!
//! An ENCODE record carries its text and its embedding already sealed: the
//! encode path seals them before the append, under the key the memory's
//! subject column names and bound to `space : memory : subject` plus the
//! class's purpose tag. That binding is exactly the one the row store uses,
//! so replay inserts the ciphertext verbatim and needs **no key** for either
//! class.
//!
//! The same holds for the two sibling kinds, and the producer halves of all
//! three live in this module so the seal and the copy cannot drift apart:
//! [`seal_encode_payloads`] under the row's subject key or the space-level
//! payload key, [`seal_consolidate_payloads`] always under the space-level
//! payload key because a summary names no subject, and
//! [`seal_migrate_vector`] under the key the target row named at the moment of
//! the migration.
//!
//! **A record sealed under a subject whose key has since been destroyed is
//! still copied.** The variant check is against the subject the record names,
//! not against the row's column, so phase 1 having unnamed that row does not
//! turn the copy into corruption and does not abort the boot. The refusal
//! lands at the first read instead, as a destroyed-key answer rather than an
//! absence.
//!
//! Two consequences, and both are the point. Replay cannot read an erased
//! subject's text, so it cannot put it back in the clear. And the row it
//! rebuilds answers a later read with "the key that opens this is gone"
//! rather than with "there is no text here" — the destroyed-key answer is
//! the citation §9a asks a later unwrap to give, and an absence is not one.
//!
//! Frame-aware ENCODE replay opens the row's sealed embedding and re-seals it
//! into a frame. Each record produces a one-row frame, even when the live
//! transaction grouped several rows into a frame; compaction may repack them.
//! A destroyed subject or space key skips the frame and pointer with a warning.
//! This skip is valid only during dual write, while the by-id sealed embedding
//! is still copied into the row store. The write-artifact bundle also needs a
//! key because replay produces it. Missing keys skip that bundle too, without
//! making a shard unbootable.
//!
//! ## The tenant wall on a replayed mutation
//!
//! A FORGET or a RESTORE names a memory by a global id, and the record
//! carries the `(namespace, space)` scope the write ran under. Replay
//! retires or re-activates only a memory that same scope owns: a record
//! naming another tenant's row leaves it exactly as its owner left it, and
//! one naming no row writes nothing. Both are refusals the write path had
//! already made, so replay reproducing them is a skip — one warning, and
//! the boot completes.

use brain_protocol::envelope::response::{EncodeStageArtifact, EncodeStageRecord};
use brain_storage::frames::pipeline::{FrameAppender, PipelineError};
use brain_storage::frames::writer::FrameKey;
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{
    EncodePayload, ForgetMode, ForgetPayload, MigrateEmbeddingPayload, RestorePayload,
    UpdateKindPayload, UpdateSessionPayload,
};
use redb::ReadableTable;

use crate::db::MetadataDb;
use crate::frame_crypto::{FrameCrypto, FrameCryptoError};
use crate::tables::edge::{self, zero_disambiguator, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::fingerprint::{
    ensure_dedup_mac, fingerprint_key, FingerprintEntry, FINGERPRINTS_TABLE,
};
use crate::tables::idempotency::{response_kind, IdempotencyEntry, IDEMPOTENCY_TABLE};
use crate::tables::memory::{
    flags, memory_kind_to_u8, memory_scope_index_put, space_timeline_key, MemoryMetadata,
    MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
};
use crate::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
use crate::tables::memory_payload::{
    MemoryKeying, MemoryPayload, MemoryPayloadClass, MemoryPayloadError,
};
use crate::tables::memory_vector::MEMORY_VECTORS_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::slot_version::SLOT_VERSIONS_TABLE;
use crate::tables::text::TEXTS_TABLE;
use crate::tables::vector_pointer::{
    memory_vector_pointer_put, memory_vector_pointer_remove, SealedUnder, VectorPointer,
};

use super::{edge_payload_to_data, names_another_tenants_row, transient};

// ---------------------------------------------------------------------------
// The producer's half: sealing a WAL ENCODE record's payloads.
// ---------------------------------------------------------------------------

/// The sealed text and embedding one WAL record carries.
///
/// One shape for all three kinds that carry a memory's content — ENCODE,
/// CONSOLIDATE and MIGRATE_EMBEDDING — because the seal, the binding and the
/// pair of lengths beside the blobs are the same for each. Which key they are
/// under differs, and that is decided by the subject the producer passes, not
/// by this type.
///
/// Built by the WRITE path before the record is appended, so the log never
/// holds a plaintext text or a plaintext embedding, and replay has ciphertext
/// to copy rather than plaintext to re-seal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedMemoryPayloads {
    /// The sealed text, as [`encode_sealed_payload`] renders it. Empty only
    /// for a kind that carries no text — MIGRATE_EMBEDDING moves a vector and
    /// nothing else.
    pub sealed_text: Vec<u8>,
    /// Byte length of the plaintext behind `sealed_text`.
    pub text_len: u32,
    /// The sealed embedding. Empty when the write excluded the vector, which
    /// only ENCODE's optional-include mode does.
    pub sealed_vector: Vec<u8>,
    /// Element count behind `sealed_vector`; `0` when it is empty.
    pub vector_dims: u16,
}

/// A memory's embedding in the plaintext shape the row store seals: a flat
/// little-endian `f32` run.
///
/// One function, so the producer and replay cannot disagree about the
/// encoding of the bytes under one seal.
#[must_use]
pub fn vector_to_plaintext(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// A sealed payload as the WAL carries it.
///
/// The WAL layer treats these bytes as opaque and links no cryptographic
/// implementation; this is the one place that renders them, so the producer
/// and replay share an encoding by construction rather than by convention.
#[must_use]
pub fn encode_sealed_payload(payload: &MemoryPayload) -> Vec<u8> {
    rkyv::to_bytes::<rkyv::rancor::Error>(payload)
        .expect("MemoryPayload is rkyv-serializable")
        .into_vec()
}

/// The sealed payload a WAL record carries.
///
/// # Errors
/// [`MemoryPayloadError::Unreadable`] when the bytes are not a `MemoryPayload`
/// — which, inside a CRC-checked WAL record, is corruption and not a wrong
/// key.
pub fn decode_sealed_payload(bytes: &[u8]) -> Result<MemoryPayload, MemoryPayloadError> {
    let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    buf.extend_from_slice(bytes);
    rkyv::from_bytes::<MemoryPayload, rkyv::rancor::Error>(&buf)
        .map_err(|_| MemoryPayloadError::Unreadable)
}

/// The keying a memory's payloads seal under, before the memory row exists.
///
/// [`MemoryKeying::of_row`] is the one place the associated data is rendered,
/// and it reads exactly four things off a row: the namespace, the space, the
/// memory id and the subject column. So the row this builds carries those
/// four and leaves everything else at a placeholder — the timestamps are
/// deliberately outside the binding, and nothing else reaches it.
///
/// It exists because the encode path seals BEFORE it writes the row, and the
/// seal must bind the row the write is about to commit. A second rendering of
/// the binding here instead would be a second place for it to drift.
fn keying_before_the_row(
    scope: RowScope,
    memory_id: brain_core::MemoryId,
    subject: Option<crate::tables::memory::MemorySubject>,
) -> Result<MemoryKeying, MemoryPayloadError> {
    let row = MemoryMetadata::new_active(
        memory_id,
        brain_core::NamespaceId::from(scope.namespace_id),
        brain_core::SpaceId::from(scope.space_id_bytes),
        brain_core::SessionId(0),
        memory_id.slot(),
        memory_id.version(),
        subject,
        brain_core::TrustTier::Asserted,
        brain_core::MemoryKind::Episodic,
        [0u8; 16],
        0.0,
        0,
        0,
    );
    MemoryKeying::of_row(scope, &row)
}

/// Seal one ENCODE's text and embedding for the WAL record that is about to
/// carry them.
///
/// The seal happens at the producer and not in the log, because the log sits
/// above the subject key: a plaintext payload there would outlive the
/// destruction of the key every other copy is protected by. The key is the one
/// the row's subject column names — a subject's data key, or the space-level
/// payload key for a memory that names no contributing end user.
///
/// # Errors
/// [`MemoryPayloadError::NoSubjectKey`] when the named subject's key is
/// absent or destroyed; [`MemoryPayloadError::NoSpaceKey`] when the memory
/// names no subject and the space-level payload key is absent or purged. A
/// record that cannot be sealed is not appended: §9a refuses a guarantee it
/// cannot honour, and the write side of that rule is the same.
pub fn seal_encode_payloads(
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    memory_id: brain_core::MemoryId,
    subject: Option<crate::tables::memory::MemorySubject>,
    text: &str,
    vector: &[f32],
) -> Result<SealedMemoryPayloads, MemoryPayloadError> {
    let keying = keying_before_the_row(scope, memory_id, subject)?;
    let sealed_text = encode_sealed_payload(&crate::tables::memory_payload::seal(
        keys,
        &keying,
        MemoryPayloadClass::Text,
        text.as_bytes(),
    )?);
    let (sealed_vector, vector_dims) = if vector.is_empty() {
        (Vec::new(), 0u16)
    } else {
        let sealed = encode_sealed_payload(&crate::tables::memory_payload::seal(
            keys,
            &keying,
            MemoryPayloadClass::Vector,
            &vector_to_plaintext(vector),
        )?);
        (
            sealed,
            u16::try_from(vector.len()).map_err(|_| MemoryPayloadError::Unreadable)?,
        )
    };
    Ok(SealedMemoryPayloads {
        sealed_text,
        text_len: u32::try_from(text.len()).unwrap_or(u32::MAX),
        sealed_vector,
        vector_dims,
    })
}

/// Seal one CONSOLIDATE's summary text and embedding for the WAL record that
/// is about to carry them.
///
/// **There is no subject parameter, and its absence is the design.** §8a
/// clusters within one `(space, subject)`, but a summary names no single
/// contributing end user and §3c refuses every candidate attribution for one —
/// the delegating credential, the knowledge-base subject, an all-zero id —
/// because each would put content beyond the reach of every erasure. So both
/// classes seal under the **space-level payload key**, and the binding's third
/// component renders as the space literal rather than as any subject's id.
///
/// That buys **cover and not erasure**: a space purge destroys the key, and no
/// subject erasure can name it. The class stays in **I4**'s not-reached column
/// with its cover changed from plaintext to a purge, which is a different
/// outcome from being reached.
///
/// # Errors
/// [`MemoryPayloadError::NoSpaceKey`] when the space-level payload key is
/// absent, purged, or no key source is attached. A record that cannot be
/// sealed is not appended: §9a refuses a guarantee it cannot honour, and the
/// write side of that rule is the same.
pub fn seal_consolidate_payloads(
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    memory_id: brain_core::MemoryId,
    text: &str,
    vector: &[f32],
) -> Result<SealedMemoryPayloads, MemoryPayloadError> {
    let keying = keying_before_the_row(scope, memory_id, None)?;
    let sealed_text = encode_sealed_payload(&crate::tables::memory_payload::seal(
        keys,
        &keying,
        MemoryPayloadClass::Text,
        text.as_bytes(),
    )?);
    let sealed_vector = encode_sealed_payload(&crate::tables::memory_payload::seal(
        keys,
        &keying,
        MemoryPayloadClass::Vector,
        &vector_to_plaintext(vector),
    )?);
    Ok(SealedMemoryPayloads {
        sealed_text,
        text_len: u32::try_from(text.len()).unwrap_or(u32::MAX),
        sealed_vector,
        vector_dims: u16::try_from(vector.len()).map_err(|_| MemoryPayloadError::Unreadable)?,
    })
}

/// Seal one MIGRATE_EMBEDDING's new vector for the WAL record that is about to
/// carry it.
///
/// `subject` is the subject the target row names at the moment of the
/// migration, and it is pinned into the record beside the ciphertext. §8b's
/// shadow vector set is written under the *new* model's keys for the *same*
/// subject, so that subject's data key still reaches it and an erasure still
/// does — which is only true if the key is the row's own, and not whichever
/// identity happens to be connected when a replay runs.
///
/// Returns the sealed blob and the element count behind it. No text: a
/// re-embedding moves a vector and changes nothing else about the memory.
///
/// # Errors
/// [`MemoryPayloadError::NoSubjectKey`] when the named subject's key is absent
/// or destroyed; [`MemoryPayloadError::NoSpaceKey`] when the row names no
/// subject and the space-level payload key is absent or purged. A migration
/// that cannot seal is refused rather than written in the clear.
pub fn seal_migrate_vector(
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    memory_id: brain_core::MemoryId,
    subject: Option<crate::tables::memory::MemorySubject>,
    vector: &[f32],
) -> Result<SealedMemoryPayloads, MemoryPayloadError> {
    let keying = keying_before_the_row(scope, memory_id, subject)?;
    let sealed_vector = encode_sealed_payload(&crate::tables::memory_payload::seal(
        keys,
        &keying,
        MemoryPayloadClass::Vector,
        &vector_to_plaintext(vector),
    )?);
    Ok(SealedMemoryPayloads {
        sealed_text: Vec::new(),
        text_len: 0,
        sealed_vector,
        vector_dims: u16::try_from(vector.len()).map_err(|_| MemoryPayloadError::Unreadable)?,
    })
}

/// Insert a sealed payload a WAL record carried, verbatim, into `table`.
///
/// **The variant is checked against the subject the RECORD names, not against
/// the subject column of the row in the store.** For an ENCODE the two are the
/// same value, because replay builds that row out of this record. For a
/// MIGRATE_EMBEDDING they can differ, and the difference is legitimate: §9a
/// phase 1 overwrites a row's plaintext subject column, so a record sealed
/// under a subject can arrive at a row that now names none.
///
/// Reading the row instead would call that state corruption and **abort the
/// recovery** — one erased subject would make a shard unbootable. So the copy
/// proceeds, and the refusal lands where it belongs: a later read goes through
/// `memory_payload::open`, which keys off the row's column and answers
/// `SubjectUnnamed`. That is the guarantee holding, and it is the destroyed-key
/// citation §9a asks a later unwrap to give — where "nothing here" is not one.
///
/// What remains corruption is a record inconsistent with **itself**: a
/// space-sealed payload in a record that names a subject, or a subject-sealed
/// one in a record that names none. That check needs no key, which is the whole
/// reason replay can copy a payload whose key is gone.
pub(super) fn copy_sealed_into(
    wtxn: &redb::WriteTransaction,
    table: redb::TableDefinition<'static, [u8; 16], MemoryPayload>,
    memory_id: brain_core::MemoryId,
    record_names_a_subject: bool,
    bytes: &[u8],
) -> Result<(), MetadataSinkError> {
    let payload = decode_sealed_payload(bytes)
        .map_err(|e| MetadataSinkError::Corruption(format!("sealed WAL payload: {e}")))?;
    let variant_matches = match &payload {
        MemoryPayload::Subject(_) => record_names_a_subject,
        MemoryPayload::Space(_) => !record_names_a_subject,
    };
    if !variant_matches {
        return Err(MetadataSinkError::Corruption(format!(
            "sealed WAL payload for memory {memory_id:?} is keyed under the wrong half of the \
             key tree for the subject column its own record names"
        )));
    }
    wtxn.open_table(table)
        .map_err(transient)?
        .insert(&memory_id.to_be_bytes(), payload)
        .map_err(transient)?;
    Ok(())
}

impl MetadataDb {
    pub(super) fn apply_encode(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
    ) -> Result<(), MetadataSinkError> {
        self.apply_encode_inner(lsn, timestamp_ns, p, None)
    }

    /// Replay an ENCODE into its row store and its space's vector frames.
    ///
    /// An existing memory row skips both the metadata writes and the frame append.
    /// Each new vector record seals a one-row frame; live writes may group rows
    /// per frame, and compaction may repack recovered frames. The frame and tip are
    /// synced before its pointer commits in the same transaction as the memory row.
    /// A crash after tip publication but before commit may leave an orphan frame.
    ///
    /// Missing subject or space keys skip the frame and pointer with a warning.
    /// This is valid only during dual write: the by-id sealed vector is still
    /// written, so an erased memory retains its unreadable ciphertext.
    ///
    /// All frame I/O runs inline. Call during synchronous recovery with exclusive
    /// access to the space's frames; no executor or reactor is required.
    ///
    /// ```no_run
    /// # fn replay(
    /// #     db: &brain_metadata::MetadataDb,
    /// #     paths: &brain_storage::NamespacePaths,
    /// #     payload: &brain_storage::wal::payload::EncodePayload,
    /// # ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
    /// let space_paths = paths.space(payload.space_id);
    /// db.apply_encode_with_frames(1, payload.created_at_unix_nanos, payload, &space_paths)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Refuses malformed or unopenable payloads except for missing keys, and
    /// propagates storage failures. `paths` must belong to the record's space.
    pub fn apply_encode_with_frames(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
        paths: &brain_storage::layout::SpacePaths,
    ) -> Result<(), MetadataSinkError> {
        self.apply_encode_inner(lsn, timestamp_ns, p, Some(paths))
    }

    fn apply_encode_inner(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
        frame_paths: Option<&brain_storage::layout::SpacePaths>,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        'encode: {
            let memory_id = p.memory_id;
            let already_applied = {
                let t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&memory_id.to_be_bytes()).map_err(transient)?;
                existing.is_some()
            };
            // An existing row proves ENCODE committed. Preserve all later state,
            // including tombstones and hard-forget payload erasure.
            if already_applied {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?memory_id,
                    "replayed ENCODE already committed; skipping",
                );
                break 'encode;
            }

            let slot_id = memory_id.slot();
            let slot_version = memory_id.version();

            // Stamp the dedup back-reference on the memory row when the
            // originating ENCODE opted in. Forget reads it to evict the
            // matching FINGERPRINTS entry in the same write txn.
            // The owning namespace rides the WAL Encode payload, so recovery
            // rebuilds the row under its real tenant — never the SYSTEM
            // fallback — and cross-tenant isolation survives a restart.
            // The subject and the tier come off the record, never from the
            // engine replaying it: a replay that re-derived either would
            // file the memory under whatever identity is connected now and
            // at whatever tier that identity may write — the two things the
            // record pins precisely so replay cannot decide them (I3).
            let subject = match p.subject {
                None => None,
                Some(b) => Some(
                    crate::tables::memory::MemorySubject::new(
                        crate::tables::entity_mention::SubjectId::from_bytes(b),
                    )
                    .map_err(|e| MetadataSinkError::Corruption(e.to_string()))?,
                ),
            };
            let tier = crate::statement::resolve::tier_from_byte(p.tier).ok_or_else(|| {
                MetadataSinkError::Corruption(format!(
                    "WAL Encode record carries tier byte {} which is not a trust tier",
                    p.tier
                ))
            })?;
            let mut mem = MemoryMetadata::new_active(
                memory_id,
                p.namespace_id,
                p.space_id,
                p.session_id,
                slot_id,
                slot_version,
                subject,
                tier,
                p.kind,
                p.embedding_model_fp,
                p.salience_initial,
                p.text_len,
                p.created_at_unix_nanos,
            )
            // Stamp the replayed-from LSN so the rebuilt row carries
            // the same provenance the live writer would have written.
            .with_encoded_at_lsn(lsn)
            // Carry the client-supplied event time through replay so the
            // rebuilt row keeps the same timeline the live write stored.
            .with_occurred_at(p.occurred_at_unix_nanos);
            // The dedup index digest, under the `(space, subject)`
            // partition's own MAC key (§4c r1), minted here when the
            // partition has none — a replay into a fresh store is that
            // partition's first indexed write.
            //
            // The BLAKE3 preimage rides the record, because the text in it is
            // sealed and replay cannot compute one. A record that opted in
            // and carries no preimage, and a partition whose MAC key is gone,
            // both rebuild the memory row with no index entry: a digest
            // nothing can recompute is a dedup that stopped deduplicating,
            // and an absent entry says so where a wrong one would not.
            let row_subject = mem.subject();
            let content_hash = match (p.deduplicate, p.content_hash) {
                (false, _) => None,
                (true, None) => {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        memory_id = ?memory_id,
                        "replayed ENCODE opted into dedup but carries no content hash; \
                         the memory row is rebuilt with no dedup index entry",
                    );
                    None
                }
                (true, Some(h)) => match ensure_dedup_mac(
                    &wtxn,
                    self.subject_keys(),
                    p.namespace_id.raw(),
                    p.space_id,
                    row_subject,
                ) {
                    Ok(mac) => {
                        let digest = mac.digest(&h);
                        mem.content_hash = Some(digest);
                        Some(digest)
                    }
                    Err(e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            memory_id = ?memory_id,
                            refusal = %e,
                            "replayed ENCODE rebuilt its memory row without its dedup \
                             index entry; the partition's key is gone",
                        );
                        None
                    }
                },
            };

            // memories
            let memory_is_new = {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let displaced = t
                    .insert(&memory_id.to_be_bytes(), &mem)
                    .map_err(transient)?;
                displaced.is_none()
            };

            // texts — the record's own ciphertext, copied in. The encode path
            // sealed it under the key this row's subject column names and
            // bound it to this row id, which is the binding the row store
            // uses, so the copy needs no key and an erased subject's text
            // cannot be put back in the clear by a replay.
            //
            // A row whose key is destroyed therefore holds ciphertext nothing
            // opens, and a read of it answers "the key that opens this is
            // gone" rather than "there is nothing here". That is the citation
            // §9a asks a later unwrap to give; an absence is not one.
            // The record's own claim, read back off the row replay just built
            // out of it. `copy_sealed_into` checks the sealed variant against
            // the record and not against a stored column, and for an ENCODE
            // the two are the same value by construction.
            let record_names_a_subject = mem.subject().is_some();
            copy_sealed_into(
                &wtxn,
                TEXTS_TABLE,
                memory_id,
                record_names_a_subject,
                &p.sealed_text,
            )?;
            // Frames and write-artifact bundles seal under the record's own scope
            // and subject. The by-id payloads retain their original seals.
            let payload_keying = crate::tables::memory_payload::MemoryKeying::of_row(
                RowScope::from_bytes(p.namespace_id.raw(), p.space_id.into()),
                &mem,
            )
            .map_err(|e| MetadataSinkError::Corruption(e.to_string()))?;
            // `subject_keys`, not `entity_keys`: recovery replays into the
            // SHARD store, which holds rows from more than one namespace and
            // can therefore carry no space-scoped `EntityKeys` handle. What
            // it carries instead is a payload-key source routed on the row
            // binding's own namespace. Reaching for `entity_keys` here would
            // find none and leave every replayed memory with no write-artifact
            // bundle.
            let payload_keys = self.subject_keys();
            // idempotency — populated from the WAL payload so a retry
            // after restart with the same request_id returns the original
            // response bytes; mismatching params surface as Conflict.
            // Persist the replayed-from LSN so a post-restart retry can
            // chain `subscribe --start-lsn=lsn+1` against the same
            // durable position the original write reached.
            {
                let entry = IdempotencyEntry::new(
                    response_kind::ENCODE,
                    Some(memory_id.to_be_bytes()),
                    p.response_payload.clone(),
                    p.request_hash,
                    timestamp_ns,
                    lsn,
                );
                let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).map_err(transient)?;
                t.insert(&<[u8; 16]>::from(p.request_id), &entry)
                    .map_err(transient)?;
            }

            // fingerprints — restore the dedup index for opt-in ENCODEs so a
            // later ENCODE+dedup of the same text by the same subject in the
            // same space collapses onto the existing memory.
            if let Some(digest) = content_hash {
                let key = fingerprint_key(p.space_id, row_subject, &digest);
                let entry = FingerprintEntry::new(memory_id, timestamp_ns);
                let mut t = wtxn.open_table(FINGERPRINTS_TABLE).map_err(transient)?;
                t.insert(&key, &entry).map_err(transient)?;
            }

            // edges
            if !p.edges.is_empty() {
                let mut out = wtxn.open_table(EDGES_TABLE).map_err(transient)?;
                let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).map_err(transient)?;
                for e in &p.edges {
                    let data = edge_payload_to_data(e, timestamp_ns);
                    edge::link(
                        &mut out,
                        &mut rev,
                        e.source,
                        e.kind,
                        e.target,
                        zero_disambiguator(),
                        &data,
                    )
                    .map_err(transient)?;
                }
            }

            // slot_versions — direct insert with the WAL-recorded version
            // (recovery replays the version verbatim; we don't use the
            // `increment` helper).
            {
                let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).map_err(transient)?;
                t.insert(&slot_id, &slot_version).map_err(transient)?;
            }

            // The timeline index is the durable predecessor surface for temporal
            // edges. Derive its coordinates from the stored row so encode and
            // forget use the same canonical key even if row construction evolves.
            {
                let key = space_timeline_key(
                    mem.namespace_id,
                    mem.space_id_bytes,
                    mem.created_at_unix_nanos,
                    mem.session_id,
                    mem.memory_id_bytes,
                );
                let mut t = wtxn
                    .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                    .map_err(transient)?;
                t.insert(key.as_slice(), ()).map_err(transient)?;
            }

            // The space holds this memory from here until its row is deleted.
            memory_scope_index_put(
                &wtxn,
                mem.namespace_id,
                mem.space_id_bytes,
                mem.memory_id_bytes,
            )
            .map_err(transient)?;

            // The vector table is the embedding's durable home and the source
            // the post-restart search index is rebuilt from. An empty sealed
            // vector means the optional-include write excluded the embedding,
            // which is the only reason it is ever empty.
            //
            // Copied, like the text, and for the sharper reason: §14's physics
            // says a stored embedding reconstructs an approximation of its
            // source text, so a replay that wrote one in the clear would undo
            // exactly what an erasure did.
            if !p.sealed_vector.is_empty() {
                if p.vector_dims as usize != brain_core::VECTOR_DIM {
                    return Err(MetadataSinkError::Corruption(format!(
                        "WAL Encode record declares a {}-dimension embedding; this build stores \
                         {}",
                        p.vector_dims,
                        brain_core::VECTOR_DIM
                    )));
                }
                copy_sealed_into(
                    &wtxn,
                    MEMORY_VECTORS_TABLE,
                    memory_id,
                    record_names_a_subject,
                    &p.sealed_vector,
                )?;
                if let Some(paths) = frame_paths {
                    if let Some(pointer) =
                        self.append_encode_frame(lsn, p, &payload_keying, paths)?
                    {
                        memory_vector_pointer_put(&wtxn, memory_id, pointer).map_err(transient)?;
                    }
                }
            }

            // Recovery cannot run the tantivy analyzer owned by brain-index, so
            // keyword_fields intentionally remains empty; inspect still exposes
            // the recovered record and the text remains available in TEXTS_TABLE.
            // Recovery knows the WAL position, unlike the live apply path, so the
            // artifact records the real LSN for the same provenance as the row.
            {
                let artifact = EncodeStageArtifact {
                    record: Some(EncodeStageRecord {
                        memory_id: u128::from_be_bytes(memory_id.to_be_bytes()),
                        kind: memory_kind_to_u8(p.kind),
                        salience: p.salience_initial,
                        created_at_unix_nanos: p.created_at_unix_nanos,
                        occurred_at_unix_nanos: p.occurred_at_unix_nanos.unwrap_or(0),
                        vector_dim: u32::from(p.vector_dims),
                        text_len: p.text_len,
                        lsn,
                    }),
                    ..Default::default()
                };
                let json = serde_json::to_string(&artifact).map_err(|e| {
                    MetadataSinkError::Corruption(format!("encode artifact serialization: {e}"))
                })?;
                // The bundle is replay's OWN artifact, not a copy of one, so
                // it has to be sealed and therefore needs a key. Two keys,
                // one outcome, and the refusal names which was missing: a
                // subject whose data key is destroyed, or a space whose
                // payload key is purged or was never attached. §2 settles
                // both — "a record whose subject has been erased fails to
                // decrypt on replay, which is the correct outcome rather than
                // an error" — so the memory ROW stands, the bundle is left
                // out, and one warning says so. Every other error is
                // corruption and propagates: one erased subject must not make
                // a shard unbootable.
                match crate::tables::memory_payload::put_artifacts_keyed(
                    &wtxn,
                    payload_keys,
                    &payload_keying,
                    memory_id,
                    json.as_bytes(),
                ) {
                    Ok(()) => {}
                    Err(e @ crate::MemoryPayloadError::NoSubjectKey) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            memory_id = ?memory_id,
                            refusal = %e,
                            "replayed ENCODE rebuilt its memory row and copied its sealed text \
                             and embedding, but sealed no write-artifact bundle; the subject's \
                             key is gone",
                        );
                    }
                    Err(e @ crate::MemoryPayloadError::NoSpaceKey) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            memory_id = ?memory_id,
                            refusal = %e,
                            "replayed ENCODE rebuilt its memory row and copied its sealed text \
                             and embedding, but sealed no write-artifact bundle; the \
                             space-level payload key is gone",
                        );
                    }
                    Err(e) => return Err(MetadataSinkError::Corruption(e.to_string())),
                }
            }

            // This keyed upsert is the source of truth for pending extraction;
            // replaying the same WAL record therefore cannot duplicate work.
            crate::extraction_queue_enqueue(&wtxn, memory_id, timestamp_ns).map_err(transient)?;

            // Registry rows are created on first sight, and counts rise only
            // when the memory row comes into being in this transaction.
            // A write into a space whose key a purge destroyed provisions no
            // registry row and completes the boot: the record that purged the
            // space replays at its own, later LSN and takes the rest with it.
            match crate::registry::touch_on_write(
                &wtxn,
                self.space_keys(),
                p.namespace_id.raw(),
                p.space_id.into(),
                // The ENCODE WAL payload does not carry the human space
                // string; an implicit space's string is restored from its
                // own SpaceCreate record (if any). The registry is derived,
                // recomputable view state, so an empty string here is a
                // display-only gap the counter-reconcile worker can heal.
                "",
                p.session_id.raw(),
                p.created_at_unix_nanos,
                memory_is_new,
            ) {
                Ok(()) => {}
                Err(e) if super::registry_rejection_is_replayable(&e) => {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        memory_id = ?memory_id,
                        refusal = %e,
                        "replayed ENCODE names a space whose key was destroyed; \
                         its registry rows are not provisioned",
                    );
                }
                Err(e) => {
                    return Err(MetadataSinkError::Corruption(format!(
                        "registry touch: {e}"
                    )));
                }
            }
        }
        self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    fn append_encode_frame(
        &self,
        lsn: u64,
        p: &EncodePayload,
        keying: &MemoryKeying,
        paths: &brain_storage::layout::SpacePaths,
    ) -> Result<Option<VectorPointer>, MetadataSinkError> {
        let stored = decode_sealed_payload(&p.sealed_vector)
            .map_err(|e| MetadataSinkError::Corruption(format!("sealed WAL vector: {e}")))?;
        let plaintext = match crate::tables::memory_payload::open(
            self.subject_keys(),
            keying,
            MemoryPayloadClass::Vector,
            &stored,
        ) {
            Ok(plaintext) => plaintext,
            Err(e @ (MemoryPayloadError::NoSubjectKey | MemoryPayloadError::NoSpaceKey)) => {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    memory_id = ?p.memory_id,
                    refusal = %e,
                    "replayed ENCODE copied its by-id sealed vector but skipped its frame \
                     and pointer; the payload key is gone",
                );
                return Ok(None);
            }
            Err(e) => return Err(MetadataSinkError::Corruption(e.to_string())),
        };
        if plaintext.len() != usize::from(p.vector_dims) * 4 {
            return Err(MetadataSinkError::Corruption(format!(
                "WAL Encode vector has {} bytes for {} dimensions",
                plaintext.len(),
                p.vector_dims,
            )));
        }
        let mut vector = [0.0; brain_core::VECTOR_DIM];
        let (lanes, _) = plaintext.as_chunks::<4>();
        for (value, bytes) in vector.iter_mut().zip(lanes) {
            *value = f32::from_le_bytes(*bytes);
        }
        let key = FrameKey {
            space: p.space_id,
            subject: keying.subject(),
        };
        let keys = self
            .subject_keys()
            .expect("a successfully opened WAL vector has a payload key source");
        let crypto = FrameCrypto::new(RowScope::new(p.namespace_id, p.space_id), keys);
        let mut appender = FrameAppender::open(paths.clone(), p.space_id, "memory_embedding")
            .map_err(transient)?;
        let appended = (|| {
            let mut placements = appender.push(&crypto, key, p.memory_id.raw(), vector)?;
            placements.extend(appender.flush(&crypto)?);
            Ok::<_, PipelineError>(placements)
        })();
        let placements = match appended {
            Ok(placements) => placements,
            Err(PipelineError::Seal { source, .. })
                if matches!(
                    source.downcast_ref::<FrameCryptoError>(),
                    Some(FrameCryptoError::NoSubjectKey | FrameCryptoError::NoSpaceKey),
                ) =>
            {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    memory_id = ?p.memory_id,
                    refusal = %source,
                    "replayed ENCODE copied its by-id sealed vector but skipped its frame \
                     and pointer; the payload key was destroyed before sealing",
                );
                return Ok(None);
            }
            Err(e) => return Err(transient(e)),
        };
        let placement = placements.first().ok_or_else(|| {
            MetadataSinkError::Corruption("replayed ENCODE has no frame placement".into())
        })?;
        let sealed_under = if key.subject.is_some() {
            SealedUnder::Subject
        } else {
            SealedUnder::Space
        };
        VectorPointer::new(
            placement.segment,
            placement.frame_offset,
            placement.row_index,
            sealed_under,
        )
        .map(Some)
        .map_err(|e| MetadataSinkError::Corruption(e.to_string()))
    }

    /// Tombstone a memory owned by the record's scope and purge its payloads in hard mode.
    ///
    /// Hard mode removes the vector pointer; an absent pointer is a no-op. This does
    /// not reclaim frame bytes: the frame retains the row's sealed vector until
    /// compaction rewrites it. Erasure relies on destroying the sealing key, not
    /// overwriting the frame.
    pub(super) fn apply_forget(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &ForgetPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let key = p.memory_id.to_be_bytes();
            let is_hard = p.mode == ForgetMode::Hard;

            // Converge on the exact redb end-state the live tombstone apply
            // produces (crates/brain-ops apply_tombstone_memory), so replay is
            // idempotent and indistinguishable from the live write:
            //
            //   Both modes: clear ACTIVE, stamp tombstoned_at, drop the
            //   timeline-index entry, evict the dedup FINGERPRINTS row.
            //   Hard mode only: additionally set HARD_FORGOTTEN and purge the
            //   text row + write-artifact bundle + stored embedding.
            //
            // The prior implementation set HARD_FORGOTTEN + forgot_at
            // unconditionally and never cleared ACTIVE — a crash before
            // checkpoint replayed the FORGET but left the row ACTIVE, so every
            // is_active()-filtered read resurrected the forgotten memory and
            // the never-stamped tombstoned_at blocked slot reclamation.
            //
            // Capture the timeline/fingerprint coordinates while the row is in
            // hand so the follow-up index deletes run in this same write txn.
            struct RowCoords {
                namespace_id: u32,
                space_id_bytes: [u8; 16],
                created_at_unix_nanos: u64,
                session_id: u64,
                memory_id_bytes: [u8; 16],
                subject: Option<crate::tables::entity_mention::SubjectId>,
                content_hash: Option<[u8; 32]>,
            }
            let coords: Option<RowCoords> = {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                let owner = existing
                    .as_ref()
                    .map(|mem| RowScope::from_bytes(mem.namespace_id, mem.space_id_bytes));
                if names_another_tenants_row(owner, forget_scope(p)) {
                    // A forget naming another tenant's memory is one the
                    // write path answered as absent. Replay refuses it the
                    // same way: the row stays exactly as its owner left it.
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        skipped_id = ?p.memory_id,
                        space_id = ?p.space_id,
                        namespace_id = p.namespace_id.raw(),
                        hard = is_hard,
                        refusal = "memory belongs to another tenant",
                        "replayed forget refused at write time; skipping",
                    );
                    None
                } else if let Some(mut mem) = existing {
                    let captured = RowCoords {
                        namespace_id: mem.namespace_id,
                        space_id_bytes: mem.space_id_bytes,
                        created_at_unix_nanos: mem.created_at_unix_nanos,
                        session_id: mem.session_id,
                        memory_id_bytes: mem.memory_id_bytes,
                        subject: mem.subject(),
                        content_hash: mem.content_hash,
                    };
                    let was_active = mem.flags & flags::ACTIVE != 0;
                    mem.flags &= !flags::ACTIVE;
                    mem.tombstoned_at_unix_nanos = Some(timestamp_ns);
                    if is_hard {
                        mem.flags |= flags::HARD_FORGOTTEN;
                        mem.forgot_at_unix_nanos = Some(timestamp_ns);
                    }
                    t.insert(&key, &mem).map_err(transient)?;
                    if was_active {
                        crate::registry::tombstone_space_memory(
                            &wtxn,
                            mem.namespace_id,
                            mem.space_id_bytes,
                        )
                        .map_err(transient)?;
                    }
                    Some(captured)
                } else {
                    // A forget naming no row is one the write path refused:
                    // the memory was never encoded. Replay reproduces that
                    // refusal; the warning is the operator's only handle on
                    // which write produced the record.
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        skipped_id = ?p.memory_id,
                        hard = is_hard,
                        refusal = "memory absent",
                        "replayed forget refused at write time; skipping",
                    );
                    None
                }
            };

            if let Some(c) = coords {
                // Drop the timeline-index entry — a tombstoned memory must not
                // surface as a temporal predecessor for future encodes.
                {
                    let mut t = wtxn
                        .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                        .map_err(transient)?;
                    let tkey = space_timeline_key(
                        c.namespace_id,
                        c.space_id_bytes,
                        c.created_at_unix_nanos,
                        c.session_id,
                        c.memory_id_bytes,
                    );
                    let _ = t.remove(tkey.as_slice()).map_err(transient)?;
                }

                // Evict the dedup FINGERPRINTS row in the same txn as the
                // tombstone so a re-encode of the same text can't fold into
                // the dead memory. Live apply evicts it for both soft and hard
                // FORGET, so recovery does too.
                if let Some(digest) = c.content_hash {
                    let fp_key = fingerprint_key(
                        brain_core::SpaceId::from(c.space_id_bytes),
                        c.subject,
                        &digest,
                    );
                    let mut t = wtxn.open_table(FINGERPRINTS_TABLE).map_err(transient)?;
                    let _ = t.remove(&fp_key).map_err(transient)?;
                }

                // Hard FORGET removes text, artifact and vector rows and the
                // vector pointer. Soft FORGET keeps them until slot reclamation
                // runs after grace.
                if is_hard {
                    {
                        let mut t = wtxn.open_table(TEXTS_TABLE).map_err(transient)?;
                        let _ = t.remove(&key).map_err(transient)?;
                    }
                    {
                        let mut t = wtxn.open_table(MEMORY_ARTIFACTS_TABLE).map_err(transient)?;
                        let _ = t.remove(&key).map_err(transient)?;
                    }
                    {
                        let mut t = wtxn.open_table(MEMORY_VECTORS_TABLE).map_err(transient)?;
                        let _ = t.remove(&key).map_err(transient)?;
                    }
                    memory_vector_pointer_remove(&wtxn, p.memory_id).map_err(transient)?;
                }
            }

            // Idempotency entry.
            {
                let entry = IdempotencyEntry::new(
                    response_kind::FORGET,
                    Some(key),
                    Vec::new(),
                    [0u8; 32],
                    timestamp_ns,
                    lsn,
                );
                let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).map_err(transient)?;
                t.insert(&<[u8; 16]>::from(p.request_id), &entry)
                    .map_err(transient)?;
            }

            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    pub(super) fn apply_restore_memory(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &RestorePayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let key = p.memory_id.to_be_bytes();

            // Invert exactly what the soft-FORGET redb end-state produced
            // (see `apply_forget`): re-set ACTIVE, drop `tombstoned_at`,
            // re-insert the timeline-index entry, and re-insert the dedup
            // FINGERPRINTS row. All of these are idempotent, so a re-replay
            // after a crash between commit and checkpoint is a structural
            // no-op — restoring an already-active memory changes nothing.
            //
            // A hard-forgotten row is never the subject of a RestoreMemory
            // record (hard forget is irreversible and purges the text +
            // artifact), so if we ever see one here we leave it untouched:
            // resurrecting the flags over purged data would be a zombie.
            struct RowCoords {
                namespace_id: u32,
                space_id_bytes: [u8; 16],
                created_at_unix_nanos: u64,
                session_id: u64,
                memory_id_bytes: [u8; 16],
                subject: Option<crate::tables::entity_mention::SubjectId>,
                content_hash: Option<[u8; 32]>,
            }
            let coords: Option<RowCoords> = {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                let owner = existing
                    .as_ref()
                    .map(|mem| RowScope::from_bytes(mem.namespace_id, mem.space_id_bytes));
                match existing {
                    // A restore naming another tenant's memory is one the
                    // write path answered as absent. Replay refuses it the
                    // same way: a forgotten memory stays forgotten unless
                    // its own tenant asked for it back.
                    Some(_) if names_another_tenants_row(owner, restore_scope(p)) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?p.memory_id,
                            space_id = ?p.space_id,
                            namespace_id = p.namespace_id.raw(),
                            refusal = "memory belongs to another tenant",
                            "replayed restore refused at write time; skipping",
                        );
                        None
                    }
                    Some(mut mem) if mem.flags & flags::HARD_FORGOTTEN == 0 => {
                        let captured = RowCoords {
                            namespace_id: mem.namespace_id,
                            space_id_bytes: mem.space_id_bytes,
                            created_at_unix_nanos: mem.created_at_unix_nanos,
                            session_id: mem.session_id,
                            memory_id_bytes: mem.memory_id_bytes,
                            subject: mem.subject(),
                            content_hash: mem.content_hash,
                        };
                        let was_active = mem.flags & flags::ACTIVE != 0;
                        mem.flags |= flags::ACTIVE;
                        mem.tombstoned_at_unix_nanos = None;
                        t.insert(&key, &mem).map_err(transient)?;
                        if !was_active {
                            crate::registry::restore_space_memory(
                                &wtxn,
                                mem.namespace_id,
                                mem.space_id_bytes,
                            )
                            .map_err(transient)?;
                        }
                        Some(captured)
                    }
                    // A hard-forgotten row stays untouched: the restore is a
                    // no-op over purged data, not a refusal.
                    Some(_) => None,
                    None => {
                        // A restore naming no row is one the write path
                        // refused, and replay reproduces the refusal.
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?p.memory_id,
                            refusal = "memory absent",
                            "replayed restore refused at write time; skipping",
                        );
                        None
                    }
                }
            };

            if let Some(c) = coords {
                // Re-insert the timeline-index entry so the restored memory
                // is once again a temporal predecessor for future encodes.
                {
                    let mut t = wtxn
                        .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                        .map_err(transient)?;
                    let tkey = space_timeline_key(
                        c.namespace_id,
                        c.space_id_bytes,
                        c.created_at_unix_nanos,
                        c.session_id,
                        c.memory_id_bytes,
                    );
                    t.insert(tkey.as_slice(), ()).map_err(transient)?;
                }

                // Restore the dedup FINGERPRINTS row the forget evicted, so a
                // re-encode of the same text once again folds onto this
                // memory. Only present when the original encode opted in.
                if let Some(digest) = c.content_hash {
                    let fp_key = fingerprint_key(
                        brain_core::SpaceId::from(c.space_id_bytes),
                        c.subject,
                        &digest,
                    );
                    let entry = FingerprintEntry::new(p.memory_id, timestamp_ns);
                    let mut t = wtxn.open_table(FINGERPRINTS_TABLE).map_err(transient)?;
                    t.insert(&fp_key, &entry).map_err(transient)?;
                }
            }

            // Idempotency entry.
            {
                let entry = IdempotencyEntry::new(
                    response_kind::RESTORE,
                    Some(key),
                    Vec::new(),
                    [0u8; 32],
                    timestamp_ns,
                    lsn,
                );
                let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).map_err(transient)?;
                t.insert(&<[u8; 16]>::from(p.request_id), &entry)
                    .map_err(transient)?;
            }

            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    pub(super) fn apply_update_kind(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UpdateKindPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let key = p.memory_id.to_be_bytes();
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                if let Some(mut mem) = existing {
                    mem.kind = memory_kind_to_u8(p.new_kind);
                    t.insert(&key, &mem).map_err(transient)?;
                }
            }
            // No RequestId in UpdateKindPayload — skip idempotency table.
            let _ = timestamp_ns; // currently unused; reserved for future audit
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    pub(super) fn apply_update_session(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UpdateSessionPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let key = p.memory_id.to_be_bytes();
            // The timeline index files a memory under its session, so moving
            // the session refiles it: the memory holds exactly one timeline
            // entry, under its current session. That keeps the entry on the
            // key a later forget derives from the row, so a forgotten memory
            // leaves the timeline and never surfaces as a temporal
            // predecessor.
            let refile = {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                match existing {
                    Some(mut mem) => {
                        let old_key = space_timeline_key(
                            mem.namespace_id,
                            mem.space_id_bytes,
                            mem.created_at_unix_nanos,
                            mem.session_id,
                            mem.memory_id_bytes,
                        );
                        mem.session_id = p.new_session_id.raw();
                        let new_key = space_timeline_key(
                            mem.namespace_id,
                            mem.space_id_bytes,
                            mem.created_at_unix_nanos,
                            mem.session_id,
                            mem.memory_id_bytes,
                        );
                        t.insert(&key, &mem).map_err(transient)?;
                        Some((old_key, new_key))
                    }
                    None => None,
                }
            };
            if let Some((old_key, new_key)) = refile {
                let mut t = wtxn
                    .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                    .map_err(transient)?;
                let _ = t.remove(old_key.as_slice()).map_err(transient)?;
                t.insert(new_key.as_slice(), ()).map_err(transient)?;
            }
            let _ = timestamp_ns;
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay one re-embedding: stamp the new model fingerprint on the row and
    /// copy the record's sealed vector into the embedding's durable home.
    ///
    /// **The vector is copied, not skipped.** Skipping it would leave the row
    /// claiming the new model while the stored embedding was still the old
    /// model's — and for an erased subject it would downgrade the read from a
    /// destroyed-key answer to an absent-row answer, throwing away the citation
    /// that makes erasure provable.
    ///
    /// **The tenant wall is the record's own scope.** A migration names a
    /// memory by a global id, so replay touches only a row the record's
    /// `(namespace, space)` owns. A record naming another tenant's row leaves
    /// it exactly as its owner left it, and one naming no row writes nothing:
    /// both are refusals the write path had already made, so one warning and
    /// the boot completes.
    pub(super) fn apply_migrate_embedding(
        &self,
        lsn: u64,
        p: &MigrateEmbeddingPayload,
    ) -> Result<(), MetadataSinkError> {
        let record_scope = RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id));
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let key = p.memory_id.to_be_bytes();
            let applies = {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let existing = t.get(&key).map_err(transient)?.map(|a| a.value());
                let owner = existing
                    .as_ref()
                    .map(|mem| RowScope::from_bytes(mem.namespace_id, mem.space_id_bytes));
                if names_another_tenants_row(owner, record_scope) {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        memory_id = ?p.memory_id,
                        record_namespace = p.namespace_id.raw(),
                        "a MIGRATE_EMBEDDING record names a memory another tenant owns; the row \
                         and its embedding stay exactly as its owner left them",
                    );
                    false
                } else if let Some(mut mem) = existing {
                    mem.embedding_model_fp = p.new_fingerprint;
                    t.insert(&key, &mem).map_err(transient)?;
                    true
                } else {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        memory_id = ?p.memory_id,
                        "a MIGRATE_EMBEDDING record names no memory in this store; nothing is \
                         re-embedded",
                    );
                    false
                }
            };
            if applies {
                // The dimension is checked against this build's, because the
                // row store's vector class is a fixed-width little-endian run
                // and a record declaring another width would be stamped on a
                // row whose readers all assume this one.
                if p.vector_dims as usize != brain_core::VECTOR_DIM {
                    return Err(MetadataSinkError::Corruption(format!(
                        "WAL MigrateEmbedding record declares a {}-dimension embedding; this \
                         build stores {}",
                        p.vector_dims,
                        brain_core::VECTOR_DIM
                    )));
                }
                copy_sealed_into(
                    &wtxn,
                    MEMORY_VECTORS_TABLE,
                    p.memory_id,
                    p.subject.is_some(),
                    &p.sealed_vector,
                )?;
            }
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }
}

/// The tenant a FORGET record was issued by: the `(namespace, space)` scope
/// the write ran under. A forget reaches only the memories that scope owns.
///
/// Both halves are load-bearing. A space id is unique only inside its
/// namespace — the `spaces` registry is keyed on the pair, and the all-zero
/// base space is byte-identical in every namespace — so a space compared
/// alone would let one tenant's forget retire another tenant's memory.
fn forget_scope(p: &ForgetPayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
}

/// The tenant a RESTORE record was issued by, with the same meaning the
/// scope carries on a FORGET.
fn restore_scope(p: &RestorePayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::vector_pointer::{
        memory_vector_pointer_get, memory_vector_pointer_put, SealedUnder, VectorPointer,
    };
    use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId};
    use brain_storage::wal::payload::ForgetReason;

    #[test]
    fn hard_forget_removes_vector_pointer_and_accepts_its_absence() {
        for has_pointer in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
            let id = MemoryId::pack(1, 1, 1);
            let namespace = NamespaceId::from(1u32);
            let space = SpaceId::from([1; 16]);
            let pointer =
                has_pointer.then(|| VectorPointer::new(1, 0, 0, SealedUnder::Space).unwrap());
            let wtxn = db.write_txn().unwrap();
            crate::test_support::write_memory(&wtxn, RowScope::new(namespace, space), id).unwrap();
            if let Some(pointer) = pointer {
                memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
            }
            wtxn.commit().unwrap();
            assert_eq!(
                memory_vector_pointer_get(&db.read_txn().unwrap(), id).unwrap(),
                pointer,
            );

            db.apply_forget(
                1,
                1_700_000_000_000_000_001,
                &ForgetPayload {
                    memory_id: id,
                    request_id: RequestId::from([1; 16]),
                    space_id: space,
                    namespace_id: namespace,
                    mode: ForgetMode::Hard,
                    reason: ForgetReason::ClientRequest,
                },
            )
            .unwrap();

            let rtxn = db.read_txn().unwrap();
            assert!(memory_vector_pointer_get(&rtxn, id).unwrap().is_none());
            let row = rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            assert_ne!(row.flags & flags::HARD_FORGOTTEN, 0);
        }
    }
}
