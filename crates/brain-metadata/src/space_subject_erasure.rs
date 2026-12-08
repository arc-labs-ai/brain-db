//! Erasing one subject from one space generation's records, in bounded steps.
//!
//! The subject's payload key in the generation is destroyed first, and a
//! [`GenerationSubjectErased`] carries that destruction record: it is the only
//! licence a step accepts. Each step hard-forgets up to its limit of the
//! subject's memories, at the time the destruction was recorded: each memory
//! leaves the active set, the timeline, the session index, the dedup
//! fingerprints and the lexical postings, loses its text, artifacts and
//! vector pointer, and takes its FORGET cascade, which journals no undo and
//! discards the undo a soft FORGET left. Its derived edges and link-queue row
//! are removed, and the row's subject and content hash are overwritten, as
//! subject erasure phase 1 overwrites them. A step that finds more of the
//! subject's memories than its limit answers [`SubjectSweep::More`]. The step
//! that finds no more runs the live-store half of phase 1 over the generation
//! (mentions, relation attributions, statements, dedup and citation records)
//! and answers [`SubjectSweep::Done`]; a step after that changes nothing.
//!
//! A step selects from the state it runs against, so a replayed step selects
//! the same memories as the live one and writes the same rows. A memory row
//! keeps its place and its session.
//!
//! The generation's tenant rows, sealed under the space payload key, name no
//! subject: no step selects them, and the knowledge-base subject is refused.

use brain_core::{MemoryId, NamespaceId, RequestId};
use brain_crypto::{Destroyed, GenerationBindingId, KeyId, WriteOnceReplica};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
use brain_storage::SpaceIdentity;
use redb::{ReadableTable, WriteTransaction};
use zeroize::Zeroizing;

use crate::db::MetadataDb;
use crate::entity::erasure::{subject_erase_phase1_live_store, LiveStoreReport, Phase1Error};
use crate::generation_keys::{GenerationKeyError, GenerationKeyScope, GenerationRootKeys};
use crate::recovery::memory::cascade_space_forget;
use crate::space_link::{unlink_derived_memory_edges, SpaceLinkError};
use crate::tables::entity_mention::{
    MentionAad, MentionKeyError, MentionSeal, NameTag, NameTagKey, RowAad, SubjectDataKeys,
    SubjectId, SubjectKeyState, SUBJECT_DIGEST_LEN,
};
use crate::tables::memory::{MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::vector_pointer::{mark_reclaim_identity_changed, VectorPointerOpError};

/// The most memories one step withdraws.
pub const MAX_SUBJECT_SWEEP_MEMORIES: usize = 1024;

#[derive(Debug, thiserror::Error)]
pub enum SpaceSubjectErasureError {
    #[error("the knowledge-base subject is outside every erasure")]
    KnowledgeBaseSubject,
    #[error("a subject sweep step takes 1 to {MAX_SUBJECT_SWEEP_MEMORIES} memories, not {0}")]
    Limit(usize),
    #[error("the destruction record names another key than the subject's payload key in this generation")]
    ForeignDestruction,
    #[error("the generation keys belong to another generation than the erasure")]
    ForeignGeneration,
    #[error("the subject's payload key in this generation still opens")]
    KeyStillLive,
    #[error("generation keys: {0}")]
    Keys(#[from] GenerationKeyError),
    #[error("derived edges: {0}")]
    Link(#[from] SpaceLinkError),
    #[error("hard forget: {0}")]
    Forget(#[from] MetadataSinkError),
    #[error("live store: {0}")]
    LiveStore(#[from] Phase1Error),
    #[error("memory rows: {0}")]
    Store(#[from] redb::Error),
    #[error("vector reclaim watch: {0}")]
    Reclaim(#[from] VectorPointerOpError),
}

/// How many memories one step withdraws, 1 to [`MAX_SUBJECT_SWEEP_MEMORIES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubjectSweepLimit(usize);

impl SubjectSweepLimit {
    pub fn new(memories: usize) -> Result<Self, SpaceSubjectErasureError> {
        if (1..=MAX_SUBJECT_SWEEP_MEMORIES).contains(&memories) {
            Ok(Self(memories))
        } else {
            Err(SpaceSubjectErasureError::Limit(memories))
        }
    }

    #[must_use]
    pub fn get(self) -> usize {
        self.0
    }
}

/// One subject's payload key in one generation, proven destroyed by its
/// destruction record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationSubjectErased {
    identity: SpaceIdentity,
    subject: SubjectId,
    erased_at_unix_nanos: u64,
}

impl GenerationSubjectErased {
    /// Accepts `data_key` only when it names `subject`'s payload key in
    /// `identity`'s generation.
    pub fn new(
        identity: SpaceIdentity,
        subject: SubjectId,
        data_key: &Destroyed,
    ) -> Result<Self, SpaceSubjectErasureError> {
        if subject.is_knowledge_base() {
            return Err(SpaceSubjectErasureError::KnowledgeBaseSubject);
        }
        let scope = GenerationKeyScope::new(identity)?;
        let names = scope.names();
        let expected =
            KeyId::subject_data_key(names.namespace(), names.space(), &subject_key_name(subject));
        if data_key.key_id != expected {
            return Err(SpaceSubjectErasureError::ForeignDestruction);
        }
        Ok(Self {
            identity,
            subject,
            erased_at_unix_nanos: data_key
                .tombstone
                .recorded_at_unix_ms
                .saturating_mul(1_000_000),
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn subject(&self) -> SubjectId {
        self.subject
    }

    /// When the destruction was recorded: the forget time of every memory
    /// the sweep removes.
    #[must_use]
    pub fn erased_at_unix_nanos(&self) -> u64 {
        self.erased_at_unix_nanos
    }
}

/// What one step changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SubjectSweepStep {
    memories: Vec<MemoryId>,
    edges_unlinked: usize,
    dequeued: usize,
    live_store: Option<LiveStoreReport>,
}

impl SubjectSweepStep {
    /// The memories this step hard-forgot and unnamed, in memory-id order.
    #[must_use]
    pub fn memories(&self) -> &[MemoryId] {
        &self.memories
    }
    /// Derived edge rows removed with those memories.
    #[must_use]
    pub fn edges_unlinked(&self) -> usize {
        self.edges_unlinked
    }
    /// Those memories that were waiting to be linked.
    #[must_use]
    pub fn dequeued(&self) -> usize {
        self.dequeued
    }
    /// The live-store half of phase 1, present on the final step only.
    #[must_use]
    pub fn live_store(&self) -> Option<&LiveStoreReport> {
        self.live_store.as_ref()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubjectSweep {
    /// More of the subject's memories remain for another step.
    More(SubjectSweepStep),
    /// The subject is gone from the generation's live store.
    Done(SubjectSweepStep),
}

impl SubjectSweep {
    #[must_use]
    pub fn step(&self) -> &SubjectSweepStep {
        match self {
            Self::More(step) | Self::Done(step) => step,
        }
    }
}

/// Runs one step of `erased`'s sweep in `txn`, a write transaction of
/// `records`, the generation's records. `root` and `binding` must name the
/// erased generation's live root, and the subject's payload key must no
/// longer open under it. The caller commits `txn`; a refusal leaves it for
/// the caller to drop.
pub fn space_subject_sweep<R: WriteOnceReplica>(
    records: &MetadataDb,
    txn: &WriteTransaction,
    root: &GenerationRootKeys<'_, R>,
    binding: GenerationBindingId,
    erased: &GenerationSubjectErased,
    namespace: NamespaceId,
    limit: SubjectSweepLimit,
) -> Result<SubjectSweep, SpaceSubjectErasureError> {
    if root.scope().identity() != erased.identity {
        return Err(SpaceSubjectErasureError::ForeignGeneration);
    }
    let keys = root.entity_keys(binding)?;
    if keys.holds_subject(erased.subject) {
        return Err(SpaceSubjectErasureError::KeyStillLive);
    }
    let scope = RowScope::new(namespace, erased.identity.space());
    let mut named = named_memories(txn, scope, erased.subject, limit.get() + 1)?;
    let more = named.len() > limit.get();
    named.truncate(limit.get());

    let unlinked = unlink_derived_memory_edges(txn, &named)?;
    hard_forget(records, txn, erased, namespace, &named)?;
    unname(txn, scope, &named)?;
    let mut step = SubjectSweepStep {
        memories: named,
        edges_unlinked: unlinked.edges(),
        dequeued: unlinked.dequeued(),
        live_store: None,
    };
    if more {
        return Ok(SubjectSweep::More(step));
    }
    let keys = ErasedSubjectKeys {
        inner: &keys,
        subject: erased.subject,
    };
    step.live_store = Some(subject_erase_phase1_live_store(
        txn,
        None,
        &keys,
        scope,
        erased.subject,
    )?);
    Ok(SubjectSweep::Done(step))
}

/// The custody name of a subject's payload key in a generation.
fn subject_key_name(subject: SubjectId) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut name = String::with_capacity(32);
    for byte in subject.to_bytes() {
        name.push(char::from(HEX[usize::from(byte >> 4)]));
        name.push(char::from(HEX[usize::from(byte & 0x0F)]));
    }
    name
}

/// Up to `take` memories of `scope` still filed under `subject`, in memory-id
/// order.
fn named_memories(
    txn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    take: usize,
) -> Result<Vec<MemoryId>, redb::Error> {
    let members = txn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let rows = txn.open_table(MEMORIES_TABLE)?;
    let low = (scope.namespace_id, scope.space_id_bytes, [0u8; 16]);
    let high = (scope.namespace_id, scope.space_id_bytes, [0xFFu8; 16]);
    let mut out = Vec::with_capacity(take.min(MAX_SUBJECT_SWEEP_MEMORIES + 1));
    for entry in members.range(low..=high)? {
        let (key, _) = entry?;
        let id = key.value().2;
        let Some(row) = rows.get(&id)? else {
            continue;
        };
        if row.value().subject() == Some(subject) {
            out.push(MemoryId::from_be_bytes(id));
            if out.len() == take {
                break;
            }
        }
    }
    Ok(out)
}

/// Hard-forgets each memory with its FORGET cascade, at the erasure's time.
/// Each memory's state before the forget decides its cascade: an active one
/// is cascaded with no undo, a soft-forgotten one loses the undo its FORGET
/// left, and a hard-forgotten one changes no dependent row.
fn hard_forget(
    records: &MetadataDb,
    txn: &WriteTransaction,
    erased: &GenerationSubjectErased,
    namespace: NamespaceId,
    memories: &[MemoryId],
) -> Result<(), MetadataSinkError> {
    for memory in memories {
        let forget = ForgetPayload {
            memory_id: *memory,
            request_id: RequestId(uuid::Uuid::nil()),
            space_id: erased.identity.space(),
            namespace_id: namespace,
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        };
        // Every memory here is a row of the forget's own scope: the forget
        // refuses none, and the LSN it reports only with a refusal is unread.
        let prior = records.forget_memory_in_txn(txn, 0, erased.erased_at_unix_nanos, &forget)?;
        cascade_space_forget(txn, &forget, prior, erased.erased_at_unix_nanos)?;
    }
    Ok(())
}

/// Overwrites the subject and content hash of each memory row.
fn unname(
    txn: &WriteTransaction,
    scope: RowScope,
    memories: &[MemoryId],
) -> Result<(), SpaceSubjectErasureError> {
    if memories.is_empty() {
        return Ok(());
    }
    mark_reclaim_identity_changed(txn, scope)?;
    let mut rows = txn.open_table(MEMORIES_TABLE).map_err(redb::Error::from)?;
    for memory in memories {
        let key = memory.to_be_bytes();
        let row = rows
            .get(&key)
            .map_err(redb::Error::from)?
            .map(|row| row.value());
        let Some(mut row) = row else {
            continue;
        };
        row.subject_bytes = None;
        row.content_hash = None;
        rows.insert(&key, &row).map_err(redb::Error::from)?;
    }
    Ok(())
}

/// A generation's entity keys that cite the destruction of one subject's
/// payload key. Every other answer is the inner source's.
struct ErasedSubjectKeys<'k, K: ?Sized> {
    inner: &'k K,
    subject: SubjectId,
}

impl<K: NameTagKey + ?Sized> NameTagKey for ErasedSubjectKeys<'_, K> {
    fn name_tag(
        &self,
        entity_type: brain_core::EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        self.inner.name_tag(entity_type, normalized_name)
    }
}

impl<K: SubjectDataKeys + ?Sized> SubjectDataKeys for ErasedSubjectKeys<'_, K> {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.inner.holds_subject(subject)
    }

    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        if subject == self.subject && !self.inner.holds_subject(subject) {
            SubjectKeyState::Erased
        } else {
            self.inner.subject_key_state(subject)
        }
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<brain_crypto::SealedSecret, MentionKeyError> {
        self.inner.seal_subject_payload(subject, aad, plaintext)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &brain_crypto::SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.inner.open_subject_payload(subject, aad, sealed)
    }

    fn subject_keyed_digest(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        domain: &str,
        preimage: &[u8],
    ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
        self.inner
            .subject_keyed_digest(subject, aad, domain, preimage)
    }

    fn holds_space_payload_key(&self) -> bool {
        self.inner.holds_space_payload_key()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<brain_crypto::SealedSecret, MentionKeyError> {
        self.inner.seal_space_payload(aad, plaintext)
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &brain_crypto::SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.inner.open_space_payload(aad, sealed)
    }

    fn seal_mention(
        &self,
        subject: Option<SubjectId>,
        aad: &MentionAad,
        plaintext: &[u8],
    ) -> Result<MentionSeal, MentionKeyError> {
        self.inner.seal_mention(subject, aad, plaintext)
    }

    fn open_mention(
        &self,
        subject: Option<SubjectId>,
        aad: &MentionAad,
        sealed: &MentionSeal,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.inner.open_mention(subject, aad, sealed)
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use brain_core::{EdgeKind, EdgeKindRef, EntityId, EntityType, NodeRef, SessionId, SpaceId};
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_storage::NamespaceUuid;

    use crate::space_session_index::refile_session_memory;
    use crate::tables::edge::{
        derived_by, link, list_memory_edges_from, list_memory_edges_to, origin, zero_disambiguator,
        EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use crate::tables::fingerprint::{fingerprint_key, FingerprintEntry, FINGERPRINTS_TABLE};
    use crate::tables::forget_undo::{
        forget_undo_key, outcome, record_kind, ForgetUndoRecord, FORGET_UNDO_LOG_TABLE,
    };
    use crate::tables::memory::{
        space_timeline_key, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    };
    use crate::test_support::write_memory;
    use crate::{
        entity_get, entity_identity_get, entity_resolve_or_create, link_queue, link_queue_enqueue,
        session_memories_first_n, EntityKeys, MentionWrite,
    };

    type Custody = GenerationKeystore<Arc<MemoryReplica>>;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const ALICE: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const BOB: SubjectId = SubjectId::from_bytes([0x23; 16]);
    const AT: u64 = 1_700_000_000_000_000_000;
    const DESTROYED_AT_MS: u64 = 1_700_000_100_000;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap()
    }

    fn other_generation() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x18; 16]),
        )
        .unwrap()
    }

    fn scope() -> RowScope {
        RowScope::new(NAMESPACE, identity().space())
    }

    fn mem(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    /// One generation: its custody with a live root, payload keys for Alice,
    /// Bob and the space, and its records file.
    struct Generation {
        _dir: tempfile::TempDir,
        ring: KeyRing,
        signer: LogSigner,
        custody: Custody,
        binding: GenerationBindingId,
        db: MetadataDb,
    }

    impl Generation {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let signer = LogSigner::generate().unwrap();
            let mut custody = GenerationKeystore::create(
                &dir.path().join("custody"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let binding = {
                let mut root = GenerationRootKeys::new(identity(), &mut custody, &ring).unwrap();
                let binding = root.mint_root().unwrap().binding();
                for subject in [Some(ALICE), Some(BOB), None] {
                    root.admit_payload_key(binding, subject).unwrap();
                }
                binding
            };
            let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
            Self {
                _dir: dir,
                ring,
                signer,
                custody,
                binding,
                db,
            }
        }

        fn destroy(&mut self, subject: SubjectId) -> Destroyed {
            let scope = GenerationKeyScope::new(identity()).unwrap();
            *self
                .custody
                .destroy_subject_payload(
                    &self.ring,
                    &self.signer,
                    scope.names(),
                    self.binding,
                    &subject_key_name(subject),
                    DESTROYED_AT_MS,
                )
                .unwrap()
                .data_key()
        }

        fn sweep(
            &mut self,
            erased: &GenerationSubjectErased,
            limit: usize,
        ) -> Result<SubjectSweep, SpaceSubjectErasureError> {
            let root = GenerationRootKeys::new(identity(), &mut self.custody, &self.ring).unwrap();
            let txn = self.db.write_txn().unwrap();
            let out = space_subject_sweep(
                &self.db,
                &txn,
                &root,
                self.binding,
                erased,
                NAMESPACE,
                SubjectSweepLimit::new(limit).unwrap(),
            )?;
            txn.commit().unwrap();
            Ok(out)
        }
    }

    fn timeline_key(row: &MemoryMetadata) -> Vec<u8> {
        space_timeline_key(
            row.namespace_id,
            row.space_id_bytes,
            row.created_at_unix_nanos,
            row.session_id,
            row.memory_id_bytes,
        )
        .to_vec()
    }

    fn fingerprint_of(subject: Option<SubjectId>, slot: u64) -> [u8; 64] {
        fingerprint_key(identity().space(), subject, &[slot as u8; 32])
    }

    /// An active memory filed as the encode path files it: its row, scope
    /// and session index entries, its timeline entry, its dedup fingerprint
    /// and its link-queue row.
    fn memory(txn: &WriteTransaction, slot: u64, subject: Option<SubjectId>, session: u64) {
        write_memory(txn, scope(), mem(slot)).unwrap();
        let row = {
            let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = rows.get(&mem(slot).to_be_bytes()).unwrap().unwrap().value();
            row.subject_bytes = subject.map(|s| s.to_bytes());
            row.session_id = session;
            row.content_hash = Some([slot as u8; 32]);
            rows.insert(&mem(slot).to_be_bytes(), &row).unwrap();
            row
        };
        txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .unwrap()
            .insert(timeline_key(&row).as_slice(), ())
            .unwrap();
        txn.open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .insert(
                fingerprint_of(subject, slot),
                FingerprintEntry::new(mem(slot), AT),
            )
            .unwrap();
        refile_session_memory(txn, mem(slot)).unwrap();
        link_queue_enqueue(txn, mem(slot), AT).unwrap();
    }

    fn derived(txn: &WriteTransaction, from: u64, kind: EdgeKind, to: u64) {
        let mut edges = txn.open_table(EDGES_TABLE).unwrap();
        let mut reverse = txn.open_table(EDGES_REVERSE_TABLE).unwrap();
        link(
            &mut edges,
            &mut reverse,
            NodeRef::Memory(mem(from)),
            EdgeKindRef::Builtin(kind),
            NodeRef::Memory(mem(to)),
            zero_disambiguator(),
            &EdgeData::new(0.9, origin::AUTO_DERIVED, derived_by::SIMILARITY_WORKER, AT),
        )
        .unwrap();
    }

    fn name(txn: &WriteTransaction, keys: &dyn EntityKeys, mention: &MentionWrite) -> EntityId {
        entity_resolve_or_create(
            txn,
            keys,
            scope(),
            EntityId::new(),
            EntityType::PERSON_ID,
            mention,
        )
        .unwrap()
    }

    struct Seeded {
        alice: EntityId,
        bob: EntityId,
        tenant: EntityId,
    }

    /// Alice: memories 1..=`alice_memories` across sessions 1..=3, derived
    /// edges among 1, 2 and 3, and an entity named from memory 1. Bob:
    /// memories 100 and 101 in session 1, linked, and an entity. The tenant:
    /// memory 200 in session 1 and an entity named under the space payload key.
    fn seed(g: &mut Generation, alice_memories: u64) -> Seeded {
        let root = GenerationRootKeys::new(identity(), &mut g.custody, &g.ring).unwrap();
        let keys = root.entity_keys(g.binding).unwrap();
        let txn = g.db.write_txn().unwrap();
        for slot in 1..=alice_memories {
            memory(&txn, slot, Some(ALICE), 1 + slot % 3);
        }
        memory(&txn, 100, Some(BOB), 1);
        memory(&txn, 101, Some(BOB), 1);
        memory(&txn, 200, None, 1);
        derived(&txn, 1, EdgeKind::SimilarTo, 2);
        derived(&txn, 1, EdgeKind::FollowedBy, 3);
        derived(&txn, 100, EdgeKind::SimilarTo, 101);
        let alice = name(
            &txn,
            &keys,
            &MentionWrite::named(ALICE, SessionId(1), mem(1), AT, "Priya Patel"),
        );
        let bob = name(
            &txn,
            &keys,
            &MentionWrite::named(BOB, SessionId(1), mem(100), AT, "Bob Jones"),
        );
        let tenant = name(
            &txn,
            &keys,
            &MentionWrite::tenant_named(SessionId(1), mem(200), AT, "Acme Corp"),
        );
        txn.commit().unwrap();
        Seeded { alice, bob, tenant }
    }

    /// Soft-forgets `slot` as a client FORGET does and journals one undo
    /// record for it, as its cascade does for a statement it changed.
    fn soft_forget_with_undo(g: &Generation, slot: u64) {
        let txn = g.db.write_txn().unwrap();
        let forget = ForgetPayload {
            memory_id: mem(slot),
            request_id: RequestId(uuid::Uuid::from_bytes([9; 16])),
            space_id: identity().space(),
            namespace_id: NAMESPACE,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        let prior = g.db.forget_memory_in_txn(&txn, 1, AT, &forget).unwrap();
        cascade_space_forget(&txn, &forget, prior, AT).unwrap();
        txn.open_table(FORGET_UNDO_LOG_TABLE)
            .unwrap()
            .insert(
                forget_undo_key(scope(), mem(slot).to_be_bytes(), [0x51; 16]),
                ForgetUndoRecord {
                    record_kind: record_kind::STATEMENT,
                    dropped_memory_id_bytes: mem(slot).to_be_bytes(),
                    dropped_source_group_id: 1,
                    dropped_confidence_milli: 900,
                    dropped_timestamp_unix_nanos: AT,
                    dropped_extractor_id: 1,
                    prior_confidence: 0.9,
                    prior_is_current: 1,
                    prior_tombstone_reason: 0,
                    prior_overflow_id_bytes: None,
                    outcome: outcome::EVIDENCE_DROPPED,
                    grace_expiry_unix_nanos: u64::MAX,
                },
            )
            .unwrap();
        txn.commit().unwrap();
    }

    fn row(db: &MetadataDb, slot: u64) -> MemoryMetadata {
        let rtxn = db.read_txn().unwrap();
        let rows = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = rows.get(&mem(slot).to_be_bytes()).unwrap().unwrap().value();
        row
    }

    fn edges_of(db: &MetadataDb, slot: u64) -> u64 {
        let rtxn = db.read_txn().unwrap();
        list_memory_edges_from(&rtxn, mem(slot), None, 0)
            .unwrap()
            .total
            + list_memory_edges_to(&rtxn, mem(slot), None, 0)
                .unwrap()
                .total
    }

    /// The memory-facing records of a generation: rows, timeline, session
    /// index, fingerprints, derived edges, link queue and undo journal.
    #[derive(Debug, PartialEq)]
    struct Records {
        rows: Vec<MemoryMetadata>,
        timeline: Vec<Vec<u8>>,
        sessions: BTreeMap<u64, Vec<MemoryId>>,
        fingerprints: Vec<([u8; 64], [u8; 16])>,
        edges: Vec<u64>,
        queue: Vec<MemoryId>,
        undo: usize,
    }

    fn records(db: &MetadataDb) -> Records {
        let txn = db.write_txn().unwrap();
        let rows = {
            let table = txn.open_table(MEMORIES_TABLE).unwrap();
            let rows: Vec<MemoryMetadata> = table
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().1.value())
                .collect();
            rows
        };
        let timeline = {
            let table = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
            let keys: Vec<Vec<u8>> = table
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value().to_vec())
                .collect();
            keys
        };
        let sessions = (0..=4)
            .map(|s| {
                let ids = session_memories_first_n(&txn, SessionId(s), usize::MAX).unwrap();
                (s, ids)
            })
            .filter(|(_, ids)| !ids.is_empty())
            .collect();
        let fingerprints = {
            let table = txn.open_table(FINGERPRINTS_TABLE).unwrap();
            let entries: Vec<([u8; 64], [u8; 16])> = table
                .iter()
                .unwrap()
                .map(|entry| {
                    let (key, value) = entry.unwrap();
                    (key.value(), value.value().memory_id_bytes)
                })
                .collect();
            entries
        };
        let undo = txn
            .open_table(FORGET_UNDO_LOG_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        drop(txn);
        let edges = rows
            .iter()
            .map(|row| edges_of(db, MemoryId::from_be_bytes(row.memory_id_bytes).slot()))
            .collect();
        let queue = link_queue(&db.read_txn().unwrap(), usize::MAX).unwrap();
        Records {
            rows,
            timeline,
            sessions,
            fingerprints,
            edges,
            queue,
            undo,
        }
    }

    /// The session index holds exactly each session's active memories.
    fn assert_session_index_exact(db: &MetadataDb) {
        let state = records(db);
        let mut expected: BTreeMap<u64, Vec<MemoryId>> = BTreeMap::new();
        for row in state.rows.iter().filter(|row| row.is_active()) {
            expected
                .entry(row.session_id)
                .or_default()
                .push(MemoryId::from_be_bytes(row.memory_id_bytes));
        }
        assert_eq!(state.sessions, expected);
    }

    /// `slot` is gone from every recall-facing index: inactive and
    /// hard-forgotten at the erasure's time, unnamed, and absent from the
    /// timeline, the session index, the fingerprints and the derived graph.
    fn assert_erased(g: &Generation, state: &Records, subject: SubjectId, slot: u64) {
        let row = row(&g.db, slot);
        assert!(!row.is_active(), "{slot}");
        assert!(row.is_hard_forgotten(), "{slot}");
        let erased_at = DESTROYED_AT_MS * 1_000_000;
        assert_eq!(row.tombstoned_at_unix_nanos, Some(erased_at), "{slot}");
        assert_eq!(row.forgot_at_unix_nanos, Some(erased_at), "{slot}");
        assert_eq!((row.subject(), row.content_hash), (None, None), "{slot}");
        assert_eq!(row.session_id, 1 + slot % 3, "{slot}");
        assert!(!state.timeline.contains(&timeline_key(&row)), "{slot}");
        assert!(state.sessions.values().all(|ids| !ids.contains(&mem(slot))));
        let key = fingerprint_of(Some(subject), slot);
        assert!(state.fingerprints.iter().all(|(k, _)| *k != key), "{slot}");
        assert_eq!(edges_of(&g.db, slot), 0, "{slot}");
        assert!(!state.queue.contains(&mem(slot)), "{slot}");
    }

    /// `slot` is exactly as seeded: active, named, in the timeline, its
    /// session and the fingerprints.
    fn assert_intact(g: &Generation, state: &Records, subject: Option<SubjectId>, slot: u64) {
        let row = row(&g.db, slot);
        assert!(row.is_active(), "{slot}");
        assert_eq!(row.subject(), subject, "{slot}");
        assert_eq!(row.content_hash, Some([slot as u8; 32]), "{slot}");
        assert!(state.timeline.contains(&timeline_key(&row)), "{slot}");
        assert!(
            state.sessions[&row.session_id].contains(&mem(slot)),
            "{slot}"
        );
        let key = fingerprint_of(subject, slot);
        assert!(
            state.fingerprints.contains(&(key, mem(slot).to_be_bytes())),
            "{slot}"
        );
        assert!(state.queue.contains(&mem(slot)), "{slot}");
    }

    #[test]
    fn space_subject_erasure_sweeps_in_bounded_steps_and_leaves_bob_and_the_tenant() {
        let mut g = Generation::new();
        let seeded = seed(&mut g, 5);
        let destroyed = g.destroy(ALICE);
        let erased = GenerationSubjectErased::new(identity(), ALICE, &destroyed).unwrap();
        assert_eq!(erased.erased_at_unix_nanos(), DESTROYED_AT_MS * 1_000_000);

        let first = g.sweep(&erased, 2).unwrap();
        let SubjectSweep::More(step) = &first else {
            panic!("expected More, got {first:?}");
        };
        assert_eq!(step.memories(), &[mem(1), mem(2)]);
        // 1↔2 similar (two stored rows) and 1→3 followed.
        assert_eq!((step.edges_unlinked(), step.dequeued()), (3, 2));
        assert!(step.live_store().is_none());
        assert_session_index_exact(&g.db);
        let state = records(&g.db);
        for slot in [1, 2] {
            assert_erased(&g, &state, ALICE, slot);
        }
        assert!(row(&g.db, 3).is_active());

        let second = g.sweep(&erased, 2).unwrap();
        assert!(matches!(&second, SubjectSweep::More(s) if s.memories() == [mem(3), mem(4)]));
        assert_eq!(second.step().edges_unlinked(), 0);

        let last = g.sweep(&erased, 2).unwrap();
        let SubjectSweep::Done(step) = &last else {
            panic!("expected Done, got {last:?}");
        };
        assert_eq!(step.memories(), &[mem(5)]);
        let live = step.live_store().unwrap();
        assert_eq!(live.entity.mentions_removed, 1);
        assert_eq!(live.entity.orphaned, vec![seeded.alice]);
        assert_session_index_exact(&g.db);

        let state = records(&g.db);
        for slot in 1..=5 {
            assert_erased(&g, &state, ALICE, slot);
        }
        for slot in [100, 101] {
            assert_intact(&g, &state, Some(BOB), slot);
            assert_eq!(edges_of(&g.db, slot), 2, "{slot}");
        }
        assert_intact(&g, &state, None, 200);
        assert_eq!(state.queue, vec![mem(100), mem(101), mem(200)]);
        assert_eq!(state.undo, 0);

        let root = GenerationRootKeys::new(identity(), &mut g.custody, &g.ring).unwrap();
        let keys = root.entity_keys(g.binding).unwrap();
        let rtxn = g.db.read_txn().unwrap();
        assert!(entity_identity_get(&rtxn, seeded.alice)
            .unwrap()
            .unwrap()
            .is_orphaned());
        let rendered = |id| {
            entity_get(&rtxn, &keys, id)
                .unwrap()
                .unwrap()
                .canonical_name
        };
        assert_eq!(rendered(seeded.bob).as_deref(), Some("Bob Jones"));
        assert_eq!(rendered(seeded.tenant).as_deref(), Some("Acme Corp"));
        assert!(keys.holds_subject(BOB));
        assert!(keys.holds_space_payload_key());
        drop(rtxn);
        drop(keys);
        drop(root);

        let repeat = g.sweep(&erased, 2).unwrap();
        let SubjectSweep::Done(step) = &repeat else {
            panic!("expected Done, got {repeat:?}");
        };
        assert!(step.memories().is_empty());
        assert!(step.live_store().unwrap().is_empty());
        assert_eq!(records(&g.db), state);
    }

    #[test]
    fn space_subject_erasure_discards_the_undo_of_a_soft_forgotten_memory() {
        let mut g = Generation::new();
        seed(&mut g, 3);
        soft_forget_with_undo(&g, 2);
        let before = row(&g.db, 2);
        assert!(!before.is_active() && !before.is_hard_forgotten());
        assert_eq!(records(&g.db).undo, 1);

        let destroyed = g.destroy(ALICE);
        let erased = GenerationSubjectErased::new(identity(), ALICE, &destroyed).unwrap();
        let out = g.sweep(&erased, 3).unwrap();
        assert!(matches!(&out, SubjectSweep::Done(s) if s.memories() == [mem(1), mem(2), mem(3)]));

        let state = records(&g.db);
        assert_eq!(state.undo, 0);
        for slot in 1..=3 {
            assert_erased(&g, &state, ALICE, slot);
        }
        assert_session_index_exact(&g.db);
    }

    #[test]
    fn space_subject_erasure_replayed_steps_write_the_same_records() {
        let mut live = Generation::new();
        let mut replay = Generation::new();
        seed(&mut live, 7);
        seed(&mut replay, 7);
        let live_erased =
            GenerationSubjectErased::new(identity(), ALICE, &live.destroy(ALICE)).unwrap();
        let replay_erased =
            GenerationSubjectErased::new(identity(), ALICE, &replay.destroy(ALICE)).unwrap();
        assert_eq!(records(&live.db), records(&replay.db));
        loop {
            let a = live.sweep(&live_erased, 3).unwrap();
            let b = replay.sweep(&replay_erased, 3).unwrap();
            assert_eq!(a.step().memories(), b.step().memories());
            assert_eq!(records(&live.db), records(&replay.db));
            if matches!(a, SubjectSweep::Done(_)) {
                assert!(matches!(b, SubjectSweep::Done(_)));
                break;
            }
        }
        let settled = records(&live.db);
        assert!(live
            .sweep(&live_erased, 3)
            .unwrap()
            .step()
            .memories()
            .is_empty());
        assert_eq!(records(&live.db), settled);
    }

    #[test]
    fn space_subject_erasure_steps_never_exceed_their_limit() {
        for alice_memories in [7u64, 40] {
            let mut g = Generation::new();
            seed(&mut g, alice_memories);
            let destroyed = g.destroy(ALICE);
            let erased = GenerationSubjectErased::new(identity(), ALICE, &destroyed).unwrap();
            let mut sizes = Vec::new();
            loop {
                let out = g.sweep(&erased, 3).unwrap();
                sizes.push(out.step().memories().len());
                assert_session_index_exact(&g.db);
                if matches!(out, SubjectSweep::Done(_)) {
                    break;
                }
            }
            assert!(sizes.iter().all(|n| *n <= 3), "{sizes:?}");
            assert_eq!(sizes.iter().sum::<usize>() as u64, alice_memories);
            assert_eq!(sizes.len() as u64, alice_memories.div_ceil(3));
        }
    }

    #[test]
    fn space_subject_erasure_refuses_without_a_destruction_of_this_key() {
        let mut live = Generation::new();
        seed(&mut live, 3);
        // The same key name destroyed in another custody licenses nothing
        // here: the payload key still opens.
        let mut elsewhere = Generation::new();
        let foreign = elsewhere.destroy(ALICE);
        let erased = GenerationSubjectErased::new(identity(), ALICE, &foreign).unwrap();
        assert!(matches!(
            live.sweep(&erased, 2),
            Err(SpaceSubjectErasureError::KeyStillLive)
        ));
        assert_eq!(row(&live.db, 1).subject(), Some(ALICE));
        assert!(row(&live.db, 1).is_active());
        assert_eq!(edges_of(&live.db, 1), 3);

        let bob = live.destroy(BOB);
        assert!(matches!(
            GenerationSubjectErased::new(identity(), ALICE, &bob),
            Err(SpaceSubjectErasureError::ForeignDestruction)
        ));
        assert!(matches!(
            GenerationSubjectErased::new(other_generation(), BOB, &bob),
            Err(SpaceSubjectErasureError::ForeignDestruction)
        ));
        assert!(matches!(
            GenerationSubjectErased::new(identity(), SubjectId::KNOWLEDGE_BASE, &bob),
            Err(SpaceSubjectErasureError::KnowledgeBaseSubject)
        ));

        let erased_bob = GenerationSubjectErased::new(identity(), BOB, &bob).unwrap();
        let root =
            GenerationRootKeys::new(other_generation(), &mut live.custody, &live.ring).unwrap();
        let txn = live.db.write_txn().unwrap();
        assert!(matches!(
            space_subject_sweep(
                &live.db,
                &txn,
                &root,
                live.binding,
                &erased_bob,
                NAMESPACE,
                SubjectSweepLimit::new(1).unwrap(),
            ),
            Err(SpaceSubjectErasureError::ForeignGeneration)
        ));
    }

    #[test]
    fn space_subject_erasure_limit_is_one_to_1024() {
        for bad in [0, MAX_SUBJECT_SWEEP_MEMORIES + 1] {
            assert!(matches!(
                SubjectSweepLimit::new(bad),
                Err(SpaceSubjectErasureError::Limit(n)) if n == bad
            ));
        }
        assert_eq!(SubjectSweepLimit::new(1).unwrap().get(), 1);
        assert_eq!(
            SubjectSweepLimit::new(MAX_SUBJECT_SWEEP_MEMORIES)
                .unwrap()
                .get(),
            MAX_SUBJECT_SWEEP_MEMORIES
        );
    }
}
