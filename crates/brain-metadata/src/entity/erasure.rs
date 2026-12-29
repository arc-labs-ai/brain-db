//! Erasure phase 1: the destruction, and the live store that follows it.
//!
//! §9a's phase 1 is the guarantee. It is two halves with a hard order
//! between them:
//!
//! ```text
//!  KEY HALF      append the destruction to the destruction log and
//!                confirm its write-once replica, or REFUSE — the record
//!                precedes the absence; then destroy the subject's data
//!                key and every row-key wrapping beneath it
//!
//!  LIVE-STORE    remove the subject's mentions, drop the relation
//!  HALF          attributions, mark ORPHANED every entity row the
//!                subject's mentions leave nameless, overwrite the
//!                plaintext identifier columns of the rows that survive
//!                the erasure, and delete the citation records nothing
//!                can read any more
//! ```
//!
//! **The halves are not one transaction and cannot be.** The keystore is
//! a separate durable store under separate custody, so a crash between
//! them is a real state: the keys are destroyed — the guarantee holds,
//! the payload is unrecoverable in every copy a key reaches — and the
//! live store still carries the membership residue and the un-orphaned
//! entity rows. That state is **resumable**, and that is why the
//! live-store half is a function of its own:
//! [`subject_erase_phase1_live_store`] takes only the row store and a
//! key source that can cite the destruction, so the scheduled sweep can
//! finish a run the process died in the middle of.
//!
//! **Who calls this.** An explicit erasure request, through the surface
//! that accepts one — never a schedule and never a cascade. Phase 1 is
//! immediate by design, a legal hold **refuses** it with the hold named
//! (§8), a destruction that cannot be confirmed **refuses** it (§13a),
//! and it emits a receipt: three answers that need a requester to answer
//! to. A `FORGET` is not that trigger either — §9 is explicit that a
//! forget destroys no key, and the keystore refuses to re-mint a
//! tombstoned subject slot, so deriving an erasure from the last forget
//! would make a forget a permanent ban on the subject writing again,
//! which §9b forbids in as many words. What a schedule can do is finish
//! a run that was interrupted, which is a fact about durable state and
//! not a decision:
//! [`crate::subject_erase_phase1_live_store`] is that half.
//!
//! **A recorded destruction is the only licence.** The live-store half
//! refuses unless the key source answers
//! [`SubjectKeyState::Erased`] — not merely that the key does not open.
//! A purged space, a keystore opened behind its destruction log and a
//! namespace with no key material all make every subject's key
//! unopenable, and a sweep that read those as erasures would strip a
//! whole namespace's live store with no destruction record justifying
//! one row of it.
//!
//! ## The reserved knowledge space is outside every erasure
//!
//! A namespace's reserved KNOWLEDGE SPACE holds what is true for the
//! **tenant**. Its memories, mentions and relations name no contributing
//! end user and their payloads are sealed under the **space-level payload
//! key**, so no subject key this phase destroys opens one and no
//! enumeration this phase walks reaches one:
//!
//! - a knowledge-space mention's subject column holds
//!   [`SubjectId::KNOWLEDGE_BASE`], so it sits in a band of the by-subject
//!   index that [`crate::tables::entity_mention::mentions_of_subject_bounds`]
//!   can only be given by a caller naming that id — and no application
//!   string derives it;
//! - a knowledge-space relation writes no by-subject index row at all, so
//!   [`crate::relations_asserted_by`] never names it and the sweep that
//!   unnames a surviving relation never sees it.
//!
//! Naming that subject is therefore **refused** rather than swept
//! ([`Phase1Error::KnowledgeBaseSubject`]), before a hold is consulted or a
//! record appended: an erasure that accepted it would destroy one tenant's
//! shared knowledge on one end user's request, which is the opposite of
//! what §9a asks for.
//!
//! A space **purge** is the only thing that reaches this content, and that
//! is the cover the class is registered with: it dies with its space, not
//! with any person in it.
//!
//! ## What this does not reach, and why
//!
//! §9a's phase 1 names steps no row store can perform: zeroing the
//! resident plaintext and draining the pooled writer, removing the
//! subject's `ns.meta` entry, marking the operator-plane partitions
//! dirty, and emitting the receipt. Each belongs to the layer that owns
//! the thing — the activation cache, the namespace catalog, the
//! publisher, the connection surface — and none of them is reachable
//! from here. The receipt's completeness is therefore the caller's claim
//! and not this module's.
//!
//! **A legal hold refuses the erasure, and the gate is the destruction
//! record.** §8 puts the hold on a scope — a space or a
//! `(space, subject)` — with who set it and when, and §9a refuses phase 1
//! while one is in force, naming the hold. [`subject_erase_phase1`]
//! consults [`crate::legal_hold`] before it appends anything and refuses
//! with [`Phase1Error::LegalHold`], which carries the hold so the refusal
//! names both obligations and routes them to a human.
//!
//! **That consult is the last moment a hold can act, and the live-store
//! half deliberately does not run it.** Once the destruction record is
//! confirmed and the key is gone, the payload is unrecoverable in every
//! copy a key reaches; a hold arriving after that has nothing left to
//! preserve, and refusing the resume would strand the membership residue
//! and the un-orphaned entity rows in a store §9a says to sweep. So a
//! hold placed mid-erasure is too late, and the honest answer is to say
//! so rather than to wedge the sweep.
//!
//! **One space's consult is not the erasure's consult.** An erasure is
//! namespace-wide and the key half is namespace-scoped, so a caller
//! driving the run must consult every space the registry names for the
//! subject **before** the first call — see
//! [`crate::legal_hold::legal_holds_covering`]. The gate here closes the
//! single-space case and is the floor, not the whole check.
//!
//! **The subject's plaintext scope columns are overwritten on every row
//! that names one, memory rows included.** §9a's phase 1 overwrites the
//! columns that state which subject held a row; **I2** names `subject`
//! among them. Three kinds of row name one and each is reached
//! differently: a mention row is removed outright, a relation row that
//! survives has its attribution dropped and its subject column blanked,
//! and a **memory row** keeps its place in the space while its subject
//! column goes to `None` and its dedup back-reference with it.
//!
//! **Key destruction makes the memory's sealed content unreadable.** Text and
//! write-artifact ciphertext remain and refuse reads after the subject column is
//! cleared. Embeddings live in sealed frames: their bytes remain until compaction,
//! and the subject pointer cannot be opened under the space key. Replaying an
//! erased memory creates no vector when its subject key is destroyed.
//!
//! **What the overwrite does not reach on a memory row.** Its timestamps
//! and its space stay: the timeline and membership indexes are keyed on
//! them, and blanking them would unfile the row rather than unname it.
//! So "this space held some row at this instant" survives an erasure,
//! and that residue is **I4**'s, bounded by snapshot retention and by
//! nothing here. The row carries no writer identity columns, so phase
//! 1's writer overwrite has nothing to do on it.
//!
//! **No index answers "which memory rows are this subject's".** The
//! sweep ranges the space's own membership index and filters on the
//! column, which costs that space's memories and never another tenant's
//! rows. An index keyed on the subject would cost every memory write a
//! second entry, and the enumeration this phase actually needs — the
//! subject's dedup prefix and its row-key wrappings — already exists.
//!
//! **A citation's writer id is overwritten only where the citation is
//! attributable.** **I4** requires phase 1's identifier overwrite to
//! name the citations and not only the row, so that a subject's writer
//! id does not survive on an evidence entry after being erased from the
//! row that holds it. The overwrite needs to know **which** writer id is
//! the erased subject's, and nothing computes that: a `writer_key_id` is
//! a digest of the writing credential's `(org, user)` pair, a
//! `SubjectId` is supplied by the application, and no index relates
//! them. §3c asserts the correspondence as a rule — a first-party write
//! names itself — and no code realises it. Blanking the writer on every
//! entry citing an erased memory would therefore destroy §12a's audit
//! chain for parties who were not erased, which is worse than leaving
//! it. What this module overwrites is the citation residue that **is**
//! attributable: the forget-undo record about a memory this erasure made
//! unreadable, whose only purpose was to restore something that can no
//! longer be restored, and whose dropped-entry columns carry the writer
//! that cited it.
//!
//! **Crypto-shredding reaches five payload classes, not the whole row
//! store.** A destroyed subject key reaches entity names on their
//! mentions, a relation row's properties, and a subject-named memory's
//! text and write-artifact bundle ([`crate::tables::memory_payload`]), and its
//! sealed frame embedding ([`crate::memory_frames`]). It reaches nothing belonging to
//! a memory that names no subject: those three classes are sealed under
//! the **space-level payload key**, which is cover and not erasure, and
//! whose remedy is a space purge. The arena's slot metadata, the aid vectors,
//! the trigram index, the entity vectors,
//! lexical terms, edge adjacency, the LLM cache, the pinned context,
//! the plaintext scope columns and a statement row's object values are
//! outside every key in the tree, and the receipt
//! ([`crate::erasure_receipt`]) is where that limit travels.

use crate::space_stats::GraphRowTable;
use crate::StatementWriteTransaction;
use std::num::NonZeroUsize;

use brain_crypto::{LogSigner, WriteOnceReplica};
use redb::WriteTransaction;

use super::keys::{KeystoreEntityKeys, SubjectDestruction};
use super::lifecycle::{entity_erase_subject_step, ErasureReport};
use super::ops::EntityOpError;
use super::wtxn_rows::memory_mention_keys;
use crate::db::MetadataDb;
use crate::legal_hold::{LegalHold, LegalHoldError};
use crate::tables::entity_mention::{SubjectId, SubjectKeyState};
use crate::tables::fingerprint::{
    dedup_mac_key_row, partition_bounds, DEDUP_MAC_KEYS_TABLE, FINGERPRINTS_TABLE,
};
use crate::tables::forget_undo::{forget_undo_memory_bounds, ForgetUndoKey, FORGET_UNDO_LOG_TABLE};
use crate::tables::memory::{MemoryMetadata, MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use crate::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::statement::{OpenStatementRows, StatementMetadata};
use brain_core::{MemoryId, RelationId};
use redb::ReadableTable;

/// Why erasure phase 1 could not proceed.
///
/// Every variant is a refusal rather than a partial erasure: §9a's rule
/// is that a deletion guarantee which cannot be honoured must not be
/// offered, and a phase 1 that half-ran would leave rows marked as the
/// consequence of a destruction that never happened.
#[derive(thiserror::Error, Debug)]
pub enum Phase1Error {
    /// The subject's data key is still unwrappable. The live-store half
    /// runs only after the destruction that justifies it.
    #[error("subject's data key is still live: the destruction has not happened")]
    KeyStillLive,

    /// The key does not open and no destruction record names it. Not an
    /// erasure: a purge, a keystore behind its log, or a subject that
    /// never had a key.
    #[error(
        "no destruction record for this subject: its key is unopenable for some other reason, \
         and phase 1 will not mark rows as erased without the record that erased them"
    )]
    NoDestructionRecord,

    /// The destruction could not be recorded, replicated and applied.
    /// The keys stand, so a retry can still make the guarantee.
    #[error("the destruction was not recorded: {0}")]
    Destruction(#[from] brain_crypto::KeystoreError),

    /// The row store refused the live-store half. The keys are already
    /// destroyed, so the guarantee holds and the residue is resumable.
    #[error("the live store could not be swept: {0}")]
    Store(#[from] EntityOpError),

    /// A transaction could not be opened or committed.
    #[error("{0}")]
    Transaction(String),

    /// The retrieval aids could not be dropped. The keys are already
    /// destroyed, so the guarantee for every SEALED class holds; what is
    /// left is a plaintext cache whose only cover is this drop, so the
    /// failure is reported rather than folded into the row-store error.
    #[error("the retrieval aids could not be dropped: {0}")]
    Aids(String),

    /// A legal hold covers this scope (§8). Nothing was destroyed and
    /// nothing was swept: a hold and an erasure request are legally
    /// irreconcilable, the engine cannot adjudicate between them, and only
    /// the refusal is recoverable. The hold travels in the error so the
    /// refusal names the obligation, its scope and who set it.
    #[error("refused: {0}")]
    LegalHold(LegalHold),

    /// The hold table could not be consulted. Refused rather than
    /// proceeding: an erasure that could not read the holds is one that
    /// does not know whether it is permitted.
    #[error("the legal holds could not be consulted: {0}")]
    Hold(#[from] LegalHoldError),

    /// The erasure named [`SubjectId::KNOWLEDGE_BASE`]. Nothing was
    /// consulted, recorded, destroyed or swept.
    ///
    /// Those bytes are the subject column of every knowledge-space row —
    /// a memory, a mention, a relation that belongs to the tenant and to
    /// no end user — so accepting them would destroy one tenant's shared
    /// knowledge on one end user's request. No application string derives
    /// that id, so no honest request carries it.
    #[error("the knowledge-base subject is outside every erasure")]
    KnowledgeBaseSubject,
}

/// What the live-store half of phase 1 did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveStoreReport {
    /// The entity graph's half: mentions removed, relation rows removed,
    /// entity rows orphaned, entities that kept a name.
    pub entity: ErasureReport,
    /// Sorted, deduplicated memories reached through subject ownership or
    /// mentions belonging solely to the erased subject. The caller must hide
    /// these memories from the live memory and HyPE indexes before receipting.
    /// Orphaned entity ids are carried by `entity.orphaned`; shared entities
    /// keep their surviving mentions and must remain searchable.
    pub affected_memory_ids: Vec<MemoryId>,
    /// Relation rows that **survive** this erasure — another subject
    /// still asserts them — whose plaintext subject column named the
    /// erased subject and now names nobody.
    pub rows_unattributed: usize,
    /// Memory rows whose plaintext subject column named the erased
    /// subject and now names nobody, and whose dedup back-reference went
    /// with it.
    ///
    /// The row keeps its place in the space and keeps its ciphertext. The
    /// payload is under a destroyed key, so it reads as a refusal, and a
    /// row with no payload would read as nothing stored.
    pub memories_unnamed: usize,
    /// Statement rows whose plaintext `asserted_by` column named the erased
    /// subject and now names nobody.
    ///
    /// A claim is not sealed, so the row, its object and its place in the
    /// cell stay; what goes is the one column that tied the claim to an
    /// erased person.
    pub statements_unnamed: usize,
    /// Sealed property blobs dropped from those surviving rows. The key
    /// that opened them is destroyed, so the bytes are a payload nothing
    /// can read on a row that outlives their subject.
    pub properties_dropped: usize,
    /// Forget-undo records deleted: one citation each, carrying the
    /// writer that cited a memory whose payload is now unrecoverable.
    pub citations_dropped: usize,
    /// Content-dedup index entries deleted, so a later identical write
    /// is admitted on its own merits rather than folding into an erased
    /// memory's id.
    pub dedup_entries_dropped: usize,
    /// Retrieval-aid rows dropped from `aids.cache` (§2) for the memories
    /// this pass found were this subject's alone.
    ///
    /// Dropped rather than shredded, and that is the whole cover an aid has:
    /// an aid vector is plaintext, no key reaches it, and sealing it at rest
    /// would be undone the moment the in-RAM pool it is loaded into is built
    /// — §14 rules out a decrypted-vector cache precisely because it survives
    /// a key destruction. A cache in its own file can be dropped instead, and
    /// §9a phase 2's "being a cache (§4a) they are dropped as well" is this
    /// number.
    ///
    /// **Bounded by what this pass can name.** The aid key carries no
    /// subject, so the drop covers memories filed under this subject and
    /// memories whose every mention was this subject's. A memory this subject
    /// contributed to but did not solely own keeps its aids.
    pub aids_dropped: usize,
}

impl LiveStoreReport {
    /// Whether this pass decided about anything at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// What one erasure phase 1 did, both halves.
#[derive(Debug, Clone)]
pub struct Phase1Report {
    /// The destroyed keys and the records that prove it. The evidence a
    /// receipt cites; the rest of this report is bookkeeping.
    pub destruction: SubjectDestruction,
    /// The live store after it.
    pub live_store: LiveStoreReport,
}

/// Erasure phase 1 for one subject in one scope: destroy the keys, then
/// sweep the live store.
///
/// The destruction is recorded, replicated and confirmed before any key
/// is destroyed, and an append that cannot be confirmed **refuses the
/// erasure** rather than recording it only where a rollback can lose it.
///
/// This is the whole of phase 1 that a row store can perform. It is not
/// the whole of §9a's phase 1: the resident plaintext, the pooled
/// writer, `ns.meta`, the operator-plane partitions and the receipt are
/// owned elsewhere and are the caller's to drive.
///
/// **One scope per call, and an erasure is namespace-wide.** §3c makes a
/// subject one id across every space in its namespace and §9a covers
/// them all with one receipt, so a namespace-wide erasure is a run of
/// these calls over the spaces the registry names. The two halves scope
/// differently and that is why the run works: the key tree is
/// **namespace**-scoped — one keystore serves every space in the
/// namespace and exposes one entity key source — so the key half is
/// performed by the first call and is idempotent in every later one,
/// while each call sweeps its own space's rows. A single space's call
/// therefore destroys the subject's key for the whole namespace, which
/// is the cost §9a states for a namespace-scoped tree: the guarantee
/// cannot be given one space at a time.
///
/// **A legal hold refuses this call, and the refusal is the whole of it.**
/// The hold is consulted first and nothing is appended, destroyed or swept
/// when one covers the scope. The refusal carries the hold so a human sees
/// both obligations.
///
/// # Errors
/// [`Phase1Error::KnowledgeBaseSubject`] for the subject every
/// knowledge-space row carries — refused before anything is consulted;
/// [`Phase1Error::Destruction`] when the destruction cannot be made
/// durable — nothing is destroyed and nothing is swept;
/// [`Phase1Error::LegalHold`] when a hold covers the scope — nothing is
/// recorded, destroyed or swept;
/// [`Phase1Error::Store`] when the keys are destroyed and the live-store
/// half failed, which is the resumable state the scheduled sweep
/// finishes.
pub fn subject_erase_phase1<R: WriteOnceReplica>(
    db: &MetadataDb,
    keys: &KeystoreEntityKeys<R>,
    signer: &LogSigner,
    scope: RowScope,
    subject: SubjectId,
    now_unix_ms: u64,
) -> Result<Phase1Report, Phase1Error> {
    // The knowledge-base subject names the tenant and no end user, and
    // every knowledge-space row carries it. Refused before the hold is
    // consulted, because there is no scope in which it is a request to
    // adjudicate.
    if subject.is_knowledge_base() {
        return Err(Phase1Error::KnowledgeBaseSubject);
    }
    // The hold is consulted before the destruction is recorded, because
    // the record is the point of no return: after it the payload is
    // unrecoverable and there is nothing left for a hold to preserve.
    // The broadest obligation is reported first.
    {
        let rtxn = db
            .read_txn()
            .map_err(|e| Phase1Error::Transaction(format!("phase 1 hold txn: {e}")))?;
        if let Some(hold) = crate::legal_hold::legal_holds_covering(&rtxn, scope, subject)?
            .into_iter()
            .next()
        {
            return Err(Phase1Error::LegalHold(hold));
        }
    }
    let destruction = keys.destroy_subject(signer, subject, now_unix_ms)?;
    let wtxn = db
        .statement_write_txn()
        .map_err(|e| Phase1Error::Transaction(format!("phase 1 write txn: {e}")))?;
    let live_store = subject_erase_phase1_live_store(&wtxn, db.aids(), keys, scope, subject)?;
    wtxn.commit()
        .map_err(|e| Phase1Error::Transaction(format!("phase 1 commit: {e}")))?;
    Ok(Phase1Report {
        destruction,
        live_store,
    })
}

/// The live-store half of phase 1, against a destruction that has
/// already happened.
///
/// Separate from the key half because the two cannot share a
/// transaction, so this is both the second step of a live erasure and
/// the **resume** path for one the process died inside. It is
/// idempotent: a second run finds the mentions gone, the attributions
/// dropped and the identifier columns already overwritten, and reports
/// nothing.
///
/// **This half does not consult the legal hold.** A recorded destruction
/// is the licence, and the hold's gate is before that record. A hold
/// arriving afterwards cannot un-destroy a key, so refusing here would
/// leave the membership residue and the un-orphaned entity rows standing
/// with nothing left to preserve — a store half-erased in the one
/// direction that serves neither obligation.
///
/// # Errors
/// [`Phase1Error::KnowledgeBaseSubject`] for the subject every
/// knowledge-space row carries — tenant content that no erasure reaches;
/// [`Phase1Error::KeyStillLive`] or [`Phase1Error::NoDestructionRecord`]
/// when no destruction licenses the sweep; [`Phase1Error::Store`] on a
/// storage failure.
pub fn subject_erase_phase1_live_store(
    wtxn: &StatementWriteTransaction,
    aids: Option<&crate::AidsCache>,
    keys: &dyn crate::EntityKeys,
    scope: RowScope,
    subject: SubjectId,
) -> Result<LiveStoreReport, Phase1Error> {
    match subject_erase_live_store_step(wtxn, aids, keys, scope, subject, NonZeroUsize::MAX)? {
        LiveStoreSweep::More(report) | LiveStoreSweep::Done(report) => Ok(report),
    }
}

/// One bounded step of the live-store half of phase 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveStoreSweep {
    /// The step spent its limit and more of the subject's rows remain.
    More(LiveStoreReport),
    /// No row of the scope names the subject any more.
    Done(LiveStoreReport),
}

impl LiveStoreSweep {
    #[must_use]
    pub fn report(&self) -> &LiveStoreReport {
        match self {
            Self::More(report) | Self::Done(report) => report,
        }
    }
}

/// The live-store half of phase 1, changing at most `limit` rows that name
/// the subject: relation attributions and mentions first, then dedup
/// entries, memory rows and statements, in that order. Citation records and
/// retrieval aids go with the memories this step erased.
///
/// Each step selects from the state it runs against, so repeating steps
/// until [`LiveStoreSweep::Done`] reaches the state
/// [`subject_erase_phase1_live_store`] reaches in one call, and a step after
/// that changes nothing. Each report counts only its own step.
///
/// # Errors
/// As [`subject_erase_phase1_live_store`].
pub fn subject_erase_live_store_step(
    wtxn: &StatementWriteTransaction,
    aids: Option<&crate::AidsCache>,
    keys: &dyn crate::EntityKeys,
    scope: RowScope,
    subject: SubjectId,
    limit: NonZeroUsize,
) -> Result<LiveStoreSweep, Phase1Error> {
    if subject.is_knowledge_base() {
        return Err(Phase1Error::KnowledgeBaseSubject);
    }
    match keys.subject_key_state(subject) {
        SubjectKeyState::Erased => {}
        SubjectKeyState::Live => return Err(Phase1Error::KeyStillLive),
        SubjectKeyState::Unknown => return Err(Phase1Error::NoDestructionRecord),
    }

    let graph = entity_erase_subject_step(wtxn, keys, scope, subject, limit)?;
    let mut budget = limit.get() - graph.changed();
    let mut report = LiveStoreReport::default();
    for relation in graph.surviving() {
        let (unattributed, properties) = unname_surviving_relation(wtxn, *relation, subject)?;
        report.rows_unattributed += usize::from(unattributed);
        report.properties_dropped += usize::from(properties);
    }
    let mut erased: Vec<MemoryId> = Vec::new();
    for memory in graph.cited() {
        // Every mention of this memory was the erased subject's: the
        // entity graph attributed it to nobody else, so what is left of
        // it here is a record about one subject.
        if memory_mention_keys(wtxn, scope, *memory)?.is_empty() {
            report.citations_dropped += drop_citation_records(wtxn, scope, *memory)?;
            erased.push(*memory);
        }
    }
    let mut more = graph.more();
    report.entity = graph.into_report();
    if !more {
        let dropped = drop_dedup_entries(wtxn, scope, subject, budget)?;
        report.dedup_entries_dropped += dropped.changed;
        budget -= dropped.changed;
        more = dropped.more;
    }
    if !more {
        let unnamed = unname_subject_memory_rows(wtxn, scope, subject, budget)?;
        report.memories_unnamed += unnamed.changed.len();
        budget -= unnamed.changed.len();
        more = unnamed.more;
        // A memory has exactly one subject, so its aids are not shared with
        // surviving subjects. Drop aids for every memory filed under this
        // subject, including those with no mentions, as well as the
        // memories reached through this subject's mentions alone.
        erased.extend(unnamed.changed);
    }
    if !more {
        let unnamed = unname_subject_statements(wtxn, scope, subject, budget)?;
        report.statements_unnamed += unnamed.changed;
        more = unnamed.more;
    }
    erased.sort_unstable();
    erased.dedup();
    report.aids_dropped += drop_aids(aids, &erased)?;
    report.affected_memory_ids = erased;
    Ok(if more {
        LiveStoreSweep::More(report)
    } else {
        LiveStoreSweep::Done(report)
    })
}

/// How many rows one bounded pass changed, and whether rows it did not
/// reach remain.
struct Bounded<T> {
    changed: T,
    more: bool,
}

/// Drop every retrieval aid belonging to `memories`, in the aid cache's own
/// transaction.
///
/// A separate transaction because the aid cache is a separate file (§2), so
/// this cannot be atomic with the row-store sweep. The direction that can go
/// wrong is survival, not loss: a crash between the two commits leaves aids
/// for memories whose payload is already unrecoverable, and the resume path
/// runs this again because `subject_erase_phase1_live_store` is idempotent.
///
/// `None` is a cold cache — no file, so nothing plaintext to reach.
///
/// A memory's question vectors and the generation record that gates them go
/// together, and the returned count covers both.
fn drop_aids(aids: Option<&crate::AidsCache>, memories: &[MemoryId]) -> Result<usize, Phase1Error> {
    let Some(aids) = aids else {
        return Ok(0);
    };
    if memories.is_empty() {
        return Ok(0);
    }
    let wtxn = aids
        .write_txn()
        .map_err(|e| Phase1Error::Aids(format!("write txn: {e}")))?;
    let mut dropped = 0usize;
    for memory in memories {
        dropped += crate::aids::hype::hype_vectors_delete_memory(&wtxn, *memory)
            .map_err(|e| Phase1Error::Aids(format!("aid delete: {e}")))?;
    }
    wtxn.commit()
        .map_err(|e| Phase1Error::Aids(format!("commit: {e}")))?;
    Ok(dropped)
}

/// Overwrite the plaintext identifier columns of a relation row that
/// **survives** this subject's erasure, and drop the payload its
/// destroyed key used to open.
///
/// A relation row carries one subject column and is attributed to every
/// subject that asserted the same edge, so a row can outlive the subject
/// its column names. Such a row keeps two things it must not: the id of
/// an erased subject, in the clear, and a sealed property blob under a
/// destroyed key — ciphertext that can only ever answer "unreadable" on
/// a row another subject still asserts. The column goes to `None`, which
/// is the state the write path gives a row that names no contributing
/// subject, and the properties go with it, because a row with no subject
/// holds no properties by construction.
///
/// Returns whether the column was overwritten and whether properties
/// were dropped.
fn unname_surviving_relation(
    wtxn: &WriteTransaction,
    relation: RelationId,
    subject: SubjectId,
) -> Result<(bool, bool), EntityOpError> {
    let row: Option<RelationMetadata> = {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        let found = t.get(&relation.to_bytes())?.map(|g| g.value());
        found
    };
    // Gone already: the erasure took the row because nothing else
    // attributed it, which is stronger than any overwrite.
    let Some(mut row) = row else {
        return Ok((false, false));
    };
    if row.asserted_by() != Some(subject) {
        return Ok((false, false));
    }
    let properties = row.sealed_properties.take().is_some();
    row.asserted_by_bytes = None;
    let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
    t.put_graph_row(wtxn, &relation.to_bytes(), &row)?;
    Ok((true, properties))
}

/// Overwrite the plaintext identifier columns of every memory row this
/// subject held.
///
/// §9a's phase 1 overwrites the columns that state which subject held a
/// row: the payload becomes unrecoverable and the membership does not,
/// and those are two different claims. This closes the second one in the
/// live store for memory rows, as
/// [`unname_surviving_relation`] does for relation rows.
///
/// Two columns go, and only two. The **subject** column goes to `None`,
/// which is the state the write path gives a row that names no
/// contributing end user. The **dedup back-reference** goes with it: it
/// addresses an index row this phase has already deleted, so leaving it
/// would point a later forget, restore or reclamation at nothing.
///
/// The row, its space, its session and its timestamps stay. The
/// membership and timeline indexes are keyed on them, so blanking them
/// would unfile the row rather than unname it — and the row's three
/// payloads stay too, as ciphertext under a key this phase destroyed, so
/// a read of them refuses rather than reporting nothing stored.
///
/// Ranges the space's own membership index and filters on the column:
/// the cost is this space's memories, never another tenant's rows.
/// Idempotent — a second pass finds no row naming the subject.
/// Unnames at most `limit` rows and returns their ids, whose retrieval aids
/// erasure reaches.
fn unname_subject_memory_rows(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    limit: usize,
) -> Result<Bounded<Vec<MemoryId>>, EntityOpError> {
    let in_space: Vec<[u8; 16]> = {
        let t = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
        let low = (scope.namespace_id, scope.space_id_bytes, [0u8; 16]);
        let high = (scope.namespace_id, scope.space_id_bytes, [0xFFu8; 16]);
        let mut found = Vec::new();
        for entry in t.range(low..=high)? {
            let (k, _) = entry?;
            found.push(k.value().2);
        }
        found
    };

    let held = subject.to_bytes();
    let mut more = false;
    let doomed: Vec<([u8; 16], MemoryMetadata)> = {
        let t = wtxn.open_table(MEMORIES_TABLE)?;
        let mut found = Vec::new();
        for id in in_space {
            let Some(row) = t.get(&id)? else { continue };
            let row = row.value();
            if row.subject_bytes == Some(held) {
                if found.len() == limit {
                    more = true;
                    break;
                }
                found.push((id, row));
            }
        }
        found
    };

    let mut unnamed = Vec::with_capacity(doomed.len());
    if !doomed.is_empty() {
        match crate::tables::vector_pointer::mark_reclaim_identity_changed(wtxn, scope) {
            Ok(()) => {}
            Err(crate::VectorPointerOpError::Table(error)) => return Err(error.into()),
            Err(crate::VectorPointerOpError::Storage(error)) => return Err(error.into()),
            Err(error) => return Err(redb::StorageError::Corrupted(error.to_string()).into()),
        }
    }
    let mut t = wtxn.open_table(MEMORIES_TABLE)?;
    for (id, mut row) in doomed {
        row.subject_bytes = None;
        row.content_hash = None;
        t.insert(&id, &row)?;
        unnamed.push(MemoryId::from_be_bytes(id));
    }
    Ok(Bounded {
        changed: unnamed,
        more,
    })
}

/// Overwrite the plaintext `asserted_by` column of every statement row this
/// subject asserted, in this scope.
///
/// A statement row carries one such column and nothing sealed under the
/// subject's key, so erasure cannot make the claim unreadable; it can only
/// stop the row naming the erased person. The column goes to `None`, the state
/// the write path gives a claim with no contributing end user. The row, its
/// object, its cell and its history stay.
///
/// Scans the namespace store's statement rows and filters on the row's own
/// `(namespace, space)` and column, because no index lists every statement of
/// a space regardless of its currency: the cost is this namespace's
/// statements per call. Unnames at most `limit` rows. Idempotent — a second
/// pass finds no row naming the subject.
fn unname_subject_statements(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    limit: usize,
) -> Result<Bounded<usize>, EntityOpError> {
    let held = subject.to_bytes();
    let mut more = false;
    let doomed: Vec<([u8; 16], StatementMetadata)> = {
        let t = wtxn.open_statement_rows()?;
        let mut found = Vec::new();
        for entry in t.iter()? {
            let (k, v) = entry?;
            let row = v.value();
            if row.namespace_id == scope.namespace_id
                && row.space_id_bytes == scope.space_id_bytes
                && row.asserted_by_bytes == Some(held)
            {
                if found.len() == limit {
                    more = true;
                    break;
                }
                found.push((k.value(), row));
            }
        }
        found
    };

    let mut unnamed = 0usize;
    let mut t = wtxn.open_statement_rows_mut()?;
    for (id, mut row) in doomed {
        row.asserted_by_bytes = None;
        t.put_graph_row(&id, &row)?;
        unnamed += 1;
    }
    Ok(Bounded {
        changed: unnamed,
        more,
    })
}

/// Destroy this subject's content-dedup index entries and the MAC key they
/// were computed under.
///
/// §9a's phase 1 destroys "the subject's content-HMAC index entries", and
/// §4c r1 is explicit about why: an index that outlives an erasure turns the
/// id a dedup hit returns into a **membership oracle** for erased content —
/// write the text again, get the erased memory's id back.
///
/// The index key carries the subject, so this is the enumeration §9a names:
/// one range over `(space, subject)`, not a scan matching entries by the
/// memory their value happens to name. And the digests are keyed, so
/// destroying the partition's MAC key closes the oracle in every copy of the
/// index rather than only the live one: a pre-erasure snapshot is left
/// holding digests nothing can compute a probe against.
///
/// Drops at most `limit` entries; the MAC key goes with the last of them.
///
/// The subjectless partition is left alone. No subject erasure can name the
/// space-level payload key its digests are under, and a space purge is that
/// class's remedy (**I4**).
fn drop_dedup_entries(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    limit: usize,
) -> Result<Bounded<usize>, EntityOpError> {
    let space = brain_core::SpaceId::from(scope.space_id_bytes);
    let (low, high) = partition_bounds(space, Some(subject));

    let mut more = false;
    let doomed: Vec<[u8; 64]> = {
        let t = wtxn.open_table(FINGERPRINTS_TABLE)?;
        let mut found = Vec::new();
        for entry in t.range(low..=high)? {
            if found.len() == limit {
                more = true;
                break;
            }
            found.push(entry?.0.value());
        }
        found
    };
    let mut dropped = 0;
    {
        let mut t = wtxn.open_table(FINGERPRINTS_TABLE)?;
        for key in doomed {
            if t.remove(&key)?.is_some() {
                dropped += 1;
            }
        }
    }
    if !more {
        let mut t = wtxn.open_table(DEDUP_MAC_KEYS_TABLE)?;
        let _ = t.remove(&dedup_mac_key_row(space, Some(subject)))?;
    }
    Ok(Bounded {
        changed: dropped,
        more,
    })
}

/// Delete every forget-undo record about `memory`.
///
/// The records exist to re-attach a forgotten memory to the rows that
/// cited it, and they carry the citation's own columns to do it with —
/// the **writer that cited the memory** above all, which is an
/// identifier in the clear that no key destruction reaches. An erasure
/// has no grace window: this memory's payload is unrecoverable, so there
/// is no restoration left for the record to perform and nothing it holds
/// but a citation of something unreadable and the identity of whoever
/// made it.
fn drop_citation_records(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<usize, EntityOpError> {
    let m = memory.to_be_bytes();
    let doomed: Vec<ForgetUndoKey> = {
        let t = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
        let mut found = Vec::new();
        let (lo, hi) = forget_undo_memory_bounds(scope, m);
        for entry in t.range(lo..=hi)? {
            let (k, _) = entry?;
            found.push(k.value());
        }
        found
    };
    let mut t = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
    let mut dropped = 0;
    for key in doomed {
        if t.remove(&key)?.is_some() {
            dropped += 1;
        }
    }
    Ok(dropped)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{EntityId, EntityType, SessionId};
    use tempfile::TempDir;

    use crate::tables::entity_mention::{InMemoryEntityKeys, KEY_LEN};
    use crate::tables::fingerprint::{fingerprint_key, FingerprintEntry};
    use crate::test_support::write_memory;
    use crate::{entity_resolve_or_create, MentionWrite};

    const AT: u64 = 1_700_000_000_000_000_000;
    const ALICE: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const BOB: SubjectId = SubjectId::from_bytes([0x23; 16]);

    fn scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn mem(slot: u64) -> MemoryId {
        MemoryId::pack(brain_core::NamespaceId::SYSTEM.raw(), slot, 1)
    }

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    /// Alice: memories 1..=3, each with a dedup entry, and four mentions
    /// across three entities (two of "Priya Patel", "Zed" alone, "Acme"
    /// shared with Bob's memory 10).
    fn seeded(dir: &TempDir) -> (MetadataDb, InMemoryEntityKeys) {
        let db = crate::test_support::open_fixture_store(
            dir.path().join("records.redb"),
            scope().namespace_id,
        );
        let mut keys = InMemoryEntityKeys::new([7; KEY_LEN]);
        keys.admit_subject(ALICE, [0x31; KEY_LEN]);
        keys.admit_subject(BOB, [0x32; KEY_LEN]);
        let txn = db.write_txn().unwrap();
        for (slot, subject) in [(1, ALICE), (2, ALICE), (3, ALICE), (10, BOB)] {
            write_memory(&txn, scope(), mem(slot)).unwrap();
            let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = rows.get(&mem(slot).to_be_bytes()).unwrap().unwrap().value();
            row.subject_bytes = Some(subject.to_bytes());
            row.content_hash = Some([slot as u8; 32]);
            rows.insert(&mem(slot).to_be_bytes(), &row).unwrap();
            txn.open_table(FINGERPRINTS_TABLE)
                .unwrap()
                .insert(
                    fingerprint_key(scope().space(), Some(subject), &[slot as u8; 32]),
                    FingerprintEntry::new(mem(slot), AT),
                )
                .unwrap();
        }
        for (id, subject, slot, name) in [
            (0x41, ALICE, 1, "Priya Patel"),
            (0x41, ALICE, 2, "Priya Patel"),
            (0x42, ALICE, 3, "Acme"),
            (0x42, BOB, 10, "Acme"),
            (0x43, ALICE, 1, "Zed"),
        ] {
            let mention = MentionWrite::named(subject, SessionId(1), mem(slot), AT, name);
            let got = entity_resolve_or_create(
                &txn,
                &keys,
                scope(),
                entity(id),
                EntityType::PERSON_ID,
                &mention,
            )
            .unwrap();
            assert_eq!(got, entity(id));
        }
        txn.commit().unwrap();
        keys.destroy_subject(ALICE);
        (db, keys)
    }

    fn rows_changed(report: &LiveStoreReport) -> usize {
        report.entity.mentions_removed
            + report.dedup_entries_dropped
            + report.memories_unnamed
            + report.statements_unnamed
    }

    #[test]
    fn live_store_steps_stay_within_their_limit_and_reach_the_unbounded_state() {
        let (whole_dir, stepped_dir) = (TempDir::new().unwrap(), TempDir::new().unwrap());
        let (whole_db, whole_keys) = seeded(&whole_dir);
        let (stepped_db, stepped_keys) = seeded(&stepped_dir);

        let txn = whole_db.statement_write_txn().unwrap();
        let whole =
            subject_erase_phase1_live_store(&txn, None, &whole_keys, scope(), ALICE).unwrap();
        txn.commit().unwrap();
        assert_eq!(whole.entity.mentions_removed, 4);
        assert_eq!(whole.entity.orphaned, [entity(0x41), entity(0x43)]);
        assert_eq!(whole.entity.renamed, [entity(0x42)]);
        assert_eq!(
            (whole.dedup_entries_dropped, whole.memories_unnamed),
            (3, 3)
        );

        let one = NonZeroUsize::new(1).unwrap();
        let mut steps = Vec::new();
        loop {
            let txn = stepped_db.statement_write_txn().unwrap();
            let step =
                subject_erase_live_store_step(&txn, None, &stepped_keys, scope(), ALICE, one)
                    .unwrap();
            txn.commit().unwrap();
            let done = matches!(step, LiveStoreSweep::Done(_));
            assert!(rows_changed(step.report()) <= 1, "{step:?}");
            steps.push(step);
            if done {
                break;
            }
            assert!(steps.len() < 20, "the steps never finish");
        }
        assert_eq!(steps.len(), 10);
        assert!(steps.iter().all(|s| rows_changed(s.report()) == 1));
        let mut orphaned: Vec<EntityId> = steps
            .iter()
            .flat_map(|s| s.report().entity.orphaned.clone())
            .collect();
        orphaned.sort_unstable();
        let renamed: Vec<EntityId> = steps
            .iter()
            .flat_map(|s| s.report().entity.renamed.clone())
            .collect();
        assert_eq!(orphaned, whole.entity.orphaned);
        assert_eq!(renamed, whole.entity.renamed);
        let mut affected: Vec<MemoryId> = steps
            .iter()
            .flat_map(|s| s.report().affected_memory_ids.clone())
            .collect();
        affected.sort_unstable();
        affected.dedup();
        assert_eq!(affected, whole.affected_memory_ids);

        for (db, keys) in [(&whole_db, &whole_keys), (&stepped_db, &stepped_keys)] {
            let txn = db.statement_write_txn().unwrap();
            let again = subject_erase_live_store_step(&txn, None, keys, scope(), ALICE, one);
            assert!(matches!(again, Ok(LiveStoreSweep::Done(r)) if r.is_empty()));
        }
    }

    #[test]
    fn live_store_step_refuses_without_a_recorded_destruction() {
        let dir = TempDir::new().unwrap();
        let (db, mut keys) = seeded(&dir);
        let one = NonZeroUsize::new(1).unwrap();
        let txn = db.statement_write_txn().unwrap();
        assert!(matches!(
            subject_erase_live_store_step(&txn, None, &keys, scope(), BOB, one),
            Err(Phase1Error::KeyStillLive)
        ));
        keys.destroy_space();
        let stranger = SubjectId::from_bytes([0x24; 16]);
        assert!(matches!(
            subject_erase_live_store_step(&txn, None, &keys, scope(), stranger, one),
            Err(Phase1Error::NoDestructionRecord)
        ));
    }
}
