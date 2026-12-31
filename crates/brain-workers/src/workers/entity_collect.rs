//! Entity collection worker — the scheduled half of §9's entity
//! lifecycle.
//!
//! Storage already implements the lifecycle: `entity_forget_memory`
//! archives a memory's mentions, `entity_forget_grace_expire`
//! range-deletes them once the window closes,
//! `subject_erase_phase1_live_store` sweeps an erased subject's rows and
//! marks the nameless ones `ORPHANED`, and `entity_collect_orphaned`
//! collects the orphaned rows nothing readable cites. Nothing drove any
//! of it on a schedule, so an archived mention outlived every grace
//! window, an erased subject's rows were never swept and an orphaned row
//! was never collected. This worker is what drives them.
//!
//! ## Three passes
//!
//! **Erasure phase 1, resumed.** Phase 1 is two halves that cannot share
//! a transaction: the keystore destroys the subject's data key and every
//! row-key wrapping beneath it, and the row store then removes the
//! mentions, drops the attributions and marks the nameless entity rows
//! `ORPHANED`. A crash between them leaves the guarantee intact — the
//! payload is unrecoverable in every copy a key reaches — and the live
//! store still carrying the membership residue. This pass finishes it,
//! and it is the only thing that does.
//!
//! **It does not originate an erasure, and must not.** The trigger is an
//! explicit erasure request: phase 1 is immediate by design, a legal
//! hold **refuses** it with the hold named, an unconfirmable destruction
//! **refuses** it, and it emits a receipt — three answers that need a
//! requester to answer to. A schedule has none. What a schedule can do
//! is notice that a destruction **already recorded** has live-store work
//! outstanding, which is a fact about durable state and not a decision.
//!
//! So the pass runs only against [`SubjectKeyState::Erased`] — a key
//! source that can cite the destruction record. A key that merely does
//! not open is refused, because a purged space, a keystore opened behind
//! its destruction log and a namespace with no key material all look
//! exactly like that, and sweeping on it would strip a whole namespace's
//! live store with no record justifying one row of it.
//!
//! **FORGET grace expiry**, on the `grace window`. A `FORGET` moves a
//! memory's mentions and relation rows to the archive. They stay
//! restorable for the window — the same window used by
//! [`crate::workers::slot_reclaim`] for the memory row.
//! At expiry the archived rows are range-deleted and every entity left
//! with neither a recoverable mention nor a readable citation is
//! collected.
//!
//! **Erasure phase 2**, on the `erasure phase 2 deadline`. Phase 1
//! destroyed the subject's data key and marked every entity it left
//! nameless `ORPHANED`; phase 2 collects those rows. The deadline is a
//! promise the receipt carries, so a window that closes with collectable
//! rows still outstanding is **reported**, not retried in silence: the
//! pass returns the overdue scopes, the worker logs them at `error` and
//! fails the cycle, and the scope's checkpoint row records the miss with
//! a monotonic `attempts` count.
//!
//! ## Two rules this must not defeat
//!
//! Both are enforced in storage. The worker's job is to not schedule
//! around them.
//!
//! **Collection is on unrecoverability, never on residency.** An
//! archived mention is ciphertext under a live key, so an entity whose
//! mentions are all archived is still named and must not be collected.
//! The worker therefore never collects on "no live mention": it expires
//! one memory's archived rows and asks storage, per entity, whether
//! anything recoverable is left. [`GracePassReport::kept_named_archived`]
//! counts the rows that survived for exactly this reason, which is the
//! count that distinguishes the rule being honoured from the rule being
//! accidentally satisfied by there being no such row.
//!
//! **A row is collected only when nothing readable cites it.** A
//! surviving statement or relation keeps the row alive and unnamed.
//! [`GracePassReport::kept_cited`] and [`Phase2Report::kept_cited`]
//! count those.
//!
//! ## Why it ships enabled
//!
//! The other reclaimers ([`crate::workers::entity_gc`],
//! [`crate::workers::statement_reclaim`]) are optional housekeeping and
//! ship off. These two passes are not housekeeping: one is the second
//! half of an erasure guarantee against a deadline, the other is the
//! only thing that ever removes an archived mention. A disabled default
//! would mean the deadline is never met on any deployment.
//!
//! ## What a store with no key source does
//!
//! Collection reads names through the space's key source. A store with
//! none is in the state a purged space is in — no tag is computable and
//! no mention is readable — so neither pass runs against it and nothing
//! is destroyed. Phase 2 still counts the scope as outstanding, because
//! a scope whose rows can never be collected is exactly the condition
//! the deadline exists to surface.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::pin::Pin;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::{EntityId, MemoryId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::entity::ENTITIES_TABLE;
use brain_metadata::tables::entity_collect_cursor;
use brain_metadata::tables::entity_mention::{
    citation_key_of_by_memory, citations_for_mention_bounds, mentions_of_entity_bounds,
    MentionByMemoryKey, ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_BY_SUBJECT_TABLE,
    ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE,
    ENTITY_MENTION_CITATIONS_TABLE, RELATIONS_BY_SUBJECT_TABLE,
};
use brain_metadata::tables::memory::{restore_deadline, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::worker_checkpoints::{self, CheckpointSubject};
use brain_metadata::{
    entity_collect_orphaned, entity_forget_grace_expire, subject_erase_phase1_live_store,
    MetadataDb, RowScope, SubjectId, SubjectKeyState,
};
use parking_lot::Mutex;
use redb::ReadableTable;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// Checkpoint id for the per-scope erasure phase-2 deadline rows.
pub const WORKER_ID: &str = "entity_collect";

/// §15's `erasure phase 2 deadline`, in the unit §15 gives it: hours.
/// 24 h is the window a receipt can promise and a shard can meet; the
/// shard overrides it from configuration, and a deployment under a
/// tighter regime lowers it.
pub const DEFAULT_ERASURE_PHASE2_DEADLINE: Duration = Duration::from_secs(24 * 3600);

// ---------------------------------------------------------------------------
// Reports.
// ---------------------------------------------------------------------------

/// What one erasure phase-1 resume pass did.
///
/// Every field counts **decisions**, so a pass that found a recorded
/// destruction with nothing left to do is distinguishable from a pass
/// that found no destruction at all — which is the distinction that
/// tells "erasure is complete" from "erasure never happened".
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Phase1ResumeReport {
    /// Subjects still holding live-store rows whose data key carries a
    /// destruction record. Phase 1's live-store half was swept for each.
    pub subjects_resumed: usize,
    /// Subjects holding rows whose key is live. Nothing was swept: no
    /// erasure has been requested for them.
    pub subjects_live: usize,
    /// Subjects holding rows whose key does not open and whose
    /// destruction this store's key source cannot cite. **Refused and
    /// reported**: a purge, a keystore behind its log, or a key source
    /// that cannot answer the question. Never swept.
    pub subjects_unrecorded: usize,
    /// Mentions removed across the pass.
    pub mentions_removed: usize,
    /// Relation rows removed because the erased subject was their last
    /// contributor.
    pub relations_removed: usize,
    /// Entity rows marked `ORPHANED` — the input phase 2 collects.
    pub orphaned: usize,
    /// Entity rows that kept a name from a surviving subject's mention.
    pub renamed: usize,
    /// Surviving relation rows whose plaintext subject column named the
    /// erased subject and now names nobody.
    pub rows_unattributed: usize,
    /// Dead sealed property blobs dropped from those rows.
    pub properties_dropped: usize,
    /// Forget-undo citation records deleted with the memories they
    /// cite.
    pub citations_dropped: usize,
    /// Content-dedup index entries deleted, so a later identical write
    /// is admitted on its own merits rather than folding into an erased
    /// memory's id.
    pub dedup_entries_dropped: usize,
    /// Subjects whose sweep failed, with the reason. Reported, never
    /// retried in silence: until one of these is swept, the live store
    /// states that a subject held rows the engine has certified it
    /// destroyed.
    pub failed: Vec<(RowScope, String)>,
}

/// What one FORGET grace-expiry pass did.
///
/// Every field is a count of **decisions**, so a pass that did nothing is
/// distinguishable from a pass that found nothing. One entity row can
/// appear under two fields across a pass that expires two of its
/// memories: kept while one archived mention remained, collected when the
/// last one went. That is the sequence, and flattening it to rows would
/// hide it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GracePassReport {
    /// Forgotten memories whose grace window had closed and whose
    /// archived entity rows this pass range-deleted.
    pub memories_expired: usize,
    /// Forgotten memories still inside their grace window. Their
    /// archived mentions are restorable and were left alone.
    pub deferred_in_grace: usize,
    /// Mentions range-deleted.
    pub deleted_mentions: usize,
    /// Relation rows removed with them.
    pub deleted_relations: usize,
    /// Entity rows collected: no recoverable mention and no readable
    /// citation, so the id has stopped resolving.
    pub collected: usize,
    /// Entity rows kept **unnamed** because a surviving statement or
    /// relation still cites them. A citation never points at nothing.
    pub kept_cited: usize,
    /// Entity rows kept **named** although no live mention remains:
    /// every surviving mention is archived, which is ciphertext under a
    /// live key and therefore a restorable name. This is the count that
    /// proves collection is on unrecoverability and not on residency.
    pub kept_named_archived: usize,
    /// Entity rows that still hold a live mention, so the forget reached
    /// only part of what names them.
    pub kept_named_live: usize,
}

/// What one erasure phase-2 pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Phase2Report {
    /// Scopes holding orphaned rows that this pass visited.
    pub scopes_visited: usize,
    /// Orphaned entity rows collected.
    pub collected: usize,
    /// Orphaned rows kept because something readable still cites them.
    /// Not a deficit: phase 2 collects the orphaned rows **nothing
    /// readable cites**, and a cited row is outside its scope.
    pub kept_cited: usize,
    /// Scopes whose phase-2 window closed with collectable rows still
    /// outstanding. A missed deadline is a reportable failure.
    pub overdue: Vec<OverdueScope>,
}

/// One scope that missed its phase-2 deadline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverdueScope {
    pub scope: RowScope,
    /// Nanoseconds past the deadline the receipt named.
    pub overdue_by_nanos: u64,
    /// Orphaned rows still present that nothing readable cites.
    pub outstanding: usize,
    /// How many deadlines this scope has now missed.
    pub misses: u32,
    /// Why the pass could not finish.
    pub reason: String,
}

/// The most recent pass of each kind, for an operator asking what the
/// worker last did without reading a log.
#[derive(Debug, Clone, Default)]
pub struct LastPasses {
    pub phase1: Phase1ResumeReport,
    pub grace: GracePassReport,
    pub phase2: Phase2Report,
}

// ---------------------------------------------------------------------------
// Pass 0 — erasure phase 1, resumed.
// ---------------------------------------------------------------------------

/// Every `(scope, subject)` pair this store still holds live-store rows
/// for, in index order, bounded at `limit` pairs.
///
/// Both enumerations §9a names are read: the by-subject mention index and
/// the relation attribution index. A subject with a relation attribution
/// and no mention left is still a subject whose rows an erasure must
/// reach, and keying the pass on mentions alone would leave its edges
/// standing.
fn residual_subjects(
    metadata: &MetadataDb,
    limit: usize,
) -> Result<Vec<(RowScope, SubjectId)>, WorkerError> {
    let rtxn = metadata
        .read_txn()
        .map_err(|e| WorkerError::Ops(format!("phase1 resume rtxn: {e}")))?;
    let mut found: BTreeSet<(u32, [u8; 16], [u8; 16])> = BTreeSet::new();
    {
        let t = rtxn
            .open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open entity_mentions_by_subject: {e}")))?;
        for entry in t
            .iter()
            .map_err(|e| WorkerError::Ops(format!("iter entity_mentions_by_subject: {e}")))?
        {
            let (k, _) = entry.map_err(|e| WorkerError::Ops(format!("mention index row: {e}")))?;
            let (namespace_id, space_id_bytes, subject_bytes, _, _, _) = k.value();
            if found.len() >= limit
                && !found.contains(&(namespace_id, space_id_bytes, subject_bytes))
            {
                continue;
            }
            found.insert((namespace_id, space_id_bytes, subject_bytes));
        }
    }
    {
        let t = rtxn
            .open_table(RELATIONS_BY_SUBJECT_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open relations_by_subject: {e}")))?;
        for entry in t
            .iter()
            .map_err(|e| WorkerError::Ops(format!("iter relations_by_subject: {e}")))?
        {
            let (k, _) = entry.map_err(|e| WorkerError::Ops(format!("relation index row: {e}")))?;
            let (namespace_id, space_id_bytes, subject_bytes, _) = k.value();
            if found.len() >= limit
                && !found.contains(&(namespace_id, space_id_bytes, subject_bytes))
            {
                continue;
            }
            found.insert((namespace_id, space_id_bytes, subject_bytes));
        }
    }
    Ok(found
        .into_iter()
        .map(|(ns, space, subject)| {
            (
                RowScope::from_bytes(ns, space),
                SubjectId::from_bytes(subject),
            )
        })
        .collect())
}

/// Finish erasure phase 1 for every subject in `metadata` whose data key
/// carries a destruction record and whose live-store rows are still
/// there.
///
/// Idempotent: a swept subject holds no mention and no attribution, so
/// it is no longer a candidate. A subject whose key is live, or whose
/// key is unopenable with no destruction record to cite, is **counted
/// and left alone** — this pass finishes erasures, it never starts one.
///
/// # Errors
/// Storage errors. A store with no key source cannot answer whether a
/// destruction happened, so every subject in it is counted
/// `subjects_unrecorded` and nothing is swept.
pub fn erasure_phase1_resume_pass(
    metadata: &MetadataDb,
    limit: usize,
) -> Result<Phase1ResumeReport, WorkerError> {
    let mut report = Phase1ResumeReport::default();
    if limit == 0 {
        return Ok(report);
    }
    let candidates = residual_subjects(metadata, limit)?;
    if candidates.is_empty() {
        return Ok(report);
    }
    for (scope, subject) in candidates {
        let Ok(keys) = metadata.entity_keys(scope) else {
            // No key source for the space: the question "was this subject's
            // key destroyed" has no answer here, and an unanswerable question
            // is not a licence. Counted, so a deployment that lost its key
            // material does not look like one with no erasures outstanding.
            report.subjects_unrecorded += 1;
            continue;
        };
        let keys = &*keys;
        match keys.subject_key_state(subject) {
            SubjectKeyState::Live => {
                report.subjects_live += 1;
                continue;
            }
            SubjectKeyState::Unknown => {
                report.subjects_unrecorded += 1;
                continue;
            }
            SubjectKeyState::Erased => {}
        }
        let wtxn = metadata
            .statement_write_txn()
            .map_err(|e| WorkerError::Ops(format!("phase1 resume wtxn: {e}")))?;
        match subject_erase_phase1_live_store(&wtxn, metadata.aids(), keys, scope, subject) {
            Err(e) => {
                drop(wtxn);
                report.failed.push((scope, e.to_string()));
            }
            Ok(pass) => {
                wtxn.commit()
                    .map_err(|e| WorkerError::Ops(format!("phase1 resume commit: {e}")))?;
                report.subjects_resumed += 1;
                report.mentions_removed += pass.entity.mentions_removed;
                report.relations_removed += pass.entity.relations_removed;
                report.orphaned += pass.entity.orphaned.len();
                report.renamed += pass.entity.renamed.len();
                report.rows_unattributed += pass.rows_unattributed;
                report.properties_dropped += pass.properties_dropped;
                report.citations_dropped += pass.citations_dropped;
                report.dedup_entries_dropped += pass.dedup_entries_dropped;
            }
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Pass 1 — FORGET grace expiry.
// ---------------------------------------------------------------------------

type ScopeKey = (u32, [u8; 16]);
type MemoryGroup = (u32, [u8; 16], [u8; 16]);

/// Maximum memory groups examined per candidate slot.
const GRACE_SCAN_STEPS_PER_CANDIDATE: usize = 16;

fn first_mention(group: MemoryGroup) -> MentionByMemoryKey {
    (group.0, group.1, group.2, [0; 16], 0, [0; 16])
}

fn last_mention(group: MemoryGroup) -> MentionByMemoryKey {
    (
        group.0,
        group.1,
        group.2,
        [u8::MAX; 16],
        u64::MAX,
        [u8::MAX; 16],
    )
}

fn cursor_error(error: impl std::fmt::Display) -> WorkerError {
    WorkerError::Ops(format!("entity collect cursor: {error}"))
}

/// A bounded candidate batch and the cursor positions before and after its scan.
struct GracePage {
    candidates: Vec<MemoryGroup>,
    start: Option<MemoryGroup>,
    next: Option<MemoryGroup>,
}

/// Page through the by-memory mention index, whose archived entries survive
/// memory-row reclamation, selecting up to `limit` past-grace or row-less memories.
/// In-grace memories count as deferred and leave candidate slots available.
/// Each pass examines at most `limit * GRACE_SCAN_STEPS_PER_CANDIDATE` memory
/// groups after the saved cursor. Reaching the end restarts the next pass at
/// the beginning of the index.
fn grace_candidates(
    metadata: &MetadataDb,
    now: u64,
    grace: u64,
    limit: usize,
    report: &mut GracePassReport,
) -> Result<GracePage, WorkerError> {
    let rtxn = metadata
        .read_txn()
        .map_err(|e| WorkerError::Ops(format!("entity collect grace rtxn: {e}")))?;
    let by_memory = rtxn
        .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mentions_by_memory: {e}")))?;
    let citations = rtxn
        .open_table(ENTITY_MENTION_CITATIONS_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mention_citations: {e}")))?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open memories: {e}")))?;
    let mut cursor = entity_collect_cursor::read_grace(&rtxn)
        .map_err(cursor_error)?
        .map(|(scope, memory)| {
            (
                scope.namespace_id,
                scope.space_id_bytes,
                memory.to_be_bytes(),
            )
        });
    let start = cursor;
    let mut candidates = Vec::new();
    for _ in 0..limit.saturating_mul(GRACE_SCAN_STEPS_PER_CANDIDATE) {
        let lower = cursor.map_or(Unbounded, |group| Excluded(last_mention(group)));
        let Some(entry) = by_memory
            .range((lower, Unbounded))
            .map_err(|e| WorkerError::Ops(format!("seek entity_mentions_by_memory: {e}")))?
            .next()
        else {
            cursor = None;
            break;
        };
        let (key, _) = entry.map_err(|e| WorkerError::Ops(format!("mention index row: {e}")))?;
        let key = key.value();
        let group = (key.0, key.1, key.2);
        cursor = Some(group);
        // FORGET archives a memory's mentions together.
        let citation = citations
            .get(&citation_key_of_by_memory(key))
            .map_err(|e| WorkerError::Ops(format!("citation get: {e}")))?
            .ok_or_else(|| WorkerError::Ops("missing citation for memory index".into()))?;
        if !citation.value().is_archived() {
            continue;
        }
        if grace_has_closed(&memories, group.2, now, grace)? {
            candidates.push(group);
            if candidates.len() == limit {
                break;
            }
        } else {
            report.deferred_in_grace += 1;
        }
    }
    Ok(GracePage {
        candidates,
        start,
        next: cursor,
    })
}

/// Find the entities with archived citations for the candidate memory.
fn grace_candidate_entities(
    wtxn: &redb::WriteTransaction,
    group: MemoryGroup,
) -> Result<BTreeSet<EntityId>, WorkerError> {
    let by_memory = wtxn
        .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mentions_by_memory: {e}")))?;
    let citations = wtxn
        .open_table(ENTITY_MENTION_CITATIONS_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mention_citations: {e}")))?;
    let spellings = wtxn
        .open_table(ENTITY_MENTIONS_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mentions: {e}")))?;
    let by_session = wtxn
        .open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mention_citations_by_session: {e}")))?;
    let by_subject = wtxn
        .open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mentions_by_subject: {e}")))?;

    let mut entities = BTreeSet::new();
    for entry in by_memory
        .range(first_mention(group)..=last_mention(group))
        .map_err(|e| WorkerError::Ops(format!("range entity_mentions_by_memory: {e}")))?
    {
        let (k, _) = entry.map_err(|e| WorkerError::Ops(format!("mention index row: {e}")))?;
        let key = k.value();
        let (namespace_id, space_id_bytes, memory_bytes, entity_bytes, _, _) = key;
        let citation_key = citation_key_of_by_memory(key);
        let citation = citations
            .get(&citation_key)
            .map_err(|e| WorkerError::Ops(format!("citation get: {e}")))?
            .map(|g| g.value())
            .ok_or_else(|| WorkerError::Ops("missing citation for memory index".into()))?;
        let scope = RowScope::from_bytes(namespace_id, space_id_bytes);
        let spelling = spellings
            .get(&citation.stable_key())
            .map_err(|e| WorkerError::Ops(format!("stable spelling get: {e}")))?
            .map(|g| g.value())
            .ok_or_else(|| WorkerError::Ops("missing stable spelling for citation".into()))?;
        if citation.key() != citation_key
            || citation.by_memory_key() != key
            || citation.scope() != scope
            || citation.memory_id() != MemoryId::from_be_bytes(memory_bytes)
            || spelling.scope() != scope
            || spelling.key() != citation.stable_key()
            || by_session
                .get(&citation.by_session_key())
                .map_err(|e| WorkerError::Ops(format!("citation session index get: {e}")))?
                .is_none()
        {
            return Err(WorkerError::Ops("citation index invariant failed".into()));
        }
        if by_subject
            .get(&spelling.by_subject_key())
            .map_err(|e| WorkerError::Ops(format!("stable subject index get: {e}")))?
            .is_none()
        {
            return Err(WorkerError::Ops("missing stable subject index".into()));
        }
        if citation.is_archived() {
            entities.insert(EntityId::from(entity_bytes));
        }
    }
    Ok(entities)
}

/// Whether this memory's grace window has closed.
///
/// A row that is still live was never forgotten. A row that is gone had
/// its window close already — slot reclamation removes it at the same
/// expiry — so its archived mentions are past restoring and expire now.
fn grace_has_closed(
    table: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    memory: [u8; 16],
    now_unix_nanos: u64,
    grace_nanos: u64,
) -> Result<bool, WorkerError> {
    let row = table
        .get(&memory)
        .map_err(|e| WorkerError::Ops(format!("memories get: {e}")))?
        .map(|g| g.value());
    match row {
        None => Ok(true),
        Some(meta) => match meta.tombstoned_at_unix_nanos {
            None => Ok(false),
            Some(at) => Ok(now_unix_nanos >= restore_deadline(at, grace_nanos)),
        },
    }
}

/// Citation-backed residency of an entity row after a collection test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Residency {
    /// At least one citation is live.
    Live,
    /// Citations remain and every one of them is archived — a restorable
    /// name, so the row is correctly still named.
    ArchivedOnly,
    /// No citation remains.
    None,
}

/// Which mentions of `entity` remain, by residency.
///
/// Read inside the collection transaction so the answer is the one the
/// collection test saw, not a later state.
fn residency_of(
    wtxn: &redb::WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<Residency, WorkerError> {
    let spellings = wtxn
        .open_table(ENTITY_MENTIONS_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mentions: {e}")))?;
    let citations = wtxn
        .open_table(ENTITY_MENTION_CITATIONS_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mention_citations: {e}")))?;
    let by_session = wtxn
        .open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mention_citations_by_session: {e}")))?;
    let by_memory = wtxn
        .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mentions_by_memory: {e}")))?;
    let by_subject = wtxn
        .open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entity_mentions_by_subject: {e}")))?;
    let (lo, hi) = mentions_of_entity_bounds(scope, entity);
    let mut any_citation = false;
    for entry in spellings
        .range(lo..=hi)
        .map_err(|e| WorkerError::Ops(format!("range entity_mentions: {e}")))?
    {
        let (stable_key, spelling) =
            entry.map_err(|e| WorkerError::Ops(format!("stable spelling row: {e}")))?;
        let spelling = spelling.value();
        if spelling.scope() != scope
            || spelling.key() != stable_key.value()
            || by_subject
                .get(&spelling.by_subject_key())
                .map_err(|e| WorkerError::Ops(format!("stable subject index get: {e}")))?
                .is_none()
        {
            return Err(WorkerError::Ops(
                "stable spelling scope/key mismatch".into(),
            ));
        }
        let (c_lo, c_hi) = citations_for_mention_bounds(spelling.key());
        let mut spelling_has_citation = false;
        for cite_entry in citations
            .range(c_lo..=c_hi)
            .map_err(|e| WorkerError::Ops(format!("range entity citations: {e}")))?
        {
            let (key, row) =
                cite_entry.map_err(|e| WorkerError::Ops(format!("entity citation row: {e}")))?;
            let citation = row.value();
            if citation.key() != key.value()
                || citation.scope() != scope
                || citation.stable_key() != spelling.key()
                || by_memory
                    .get(&citation.by_memory_key())
                    .map_err(|e| WorkerError::Ops(format!("citation memory index get: {e}")))?
                    .is_none()
                || by_session
                    .get(&citation.by_session_key())
                    .map_err(|e| WorkerError::Ops(format!("citation session index get: {e}")))?
                    .is_none()
            {
                return Err(WorkerError::Ops(
                    "entity citation index invariant failed".into(),
                ));
            }
            spelling_has_citation = true;
            any_citation = true;
            if !citation.is_archived() {
                return Ok(Residency::Live);
            }
        }
        if !spelling_has_citation {
            return Err(WorkerError::Ops("stable spelling has no citation".into()));
        }
    }
    Ok(if any_citation {
        Residency::ArchivedOnly
    } else {
        Residency::None
    })
}

/// Expire every forgotten memory in `metadata` whose grace window has
/// closed, and collect the entity rows that then qualify.
///
/// Examines a bounded page of memory groups and expires at most `limit`.
/// Idempotent: an expired memory's
/// archived rows are gone, so it is no longer a candidate.
///
/// # Errors
/// Storage errors. A store with no key source is skipped — no tag is
/// computable there and no mention is readable, so nothing could be
/// collected safely.
pub fn forget_grace_expire_pass(
    metadata: &MetadataDb,
    now_unix_nanos: u64,
    grace_nanos: u64,
    limit: usize,
) -> Result<GracePassReport, WorkerError> {
    let mut report = GracePassReport::default();
    if limit == 0 || metadata.entity_key_source().is_none() {
        return Ok(report);
    }
    let page = grace_candidates(metadata, now_unix_nanos, grace_nanos, limit, &mut report)?;
    for group in page.candidates {
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Ops(format!("entity collect grace wtxn: {e}")))?;
        {
            let memories = wtxn
                .open_table(MEMORIES_TABLE)
                .map_err(|e| WorkerError::Ops(format!("open memories: {e}")))?;
            if !grace_has_closed(&memories, group.2, now_unix_nanos, grace_nanos)? {
                report.deferred_in_grace += 1;
                continue;
            }
        }
        let entities = grace_candidate_entities(&wtxn, group)?;
        if entities.is_empty() {
            continue;
        }
        let scope = RowScope::from_bytes(group.0, group.1);
        let keys = metadata
            .entity_keys(scope)
            .map_err(|e| WorkerError::Ops(format!("entity keys: {e}")))?;
        let pass =
            entity_forget_grace_expire(&wtxn, &*keys, scope, MemoryId::from_be_bytes(group.2))
                .map_err(|e| WorkerError::Ops(format!("grace expire: {e}")))?;
        report.memories_expired += 1;
        report.deleted_mentions += pass.deleted_mentions;
        report.deleted_relations += pass.deleted_relations;
        report.collected += pass.collected.len();
        report.kept_cited += pass.kept_unnamed.len();

        // Every entity this memory named that storage neither collected
        // nor kept-unnamed is one storage judged STILL NAMED. Split
        // those by residency: the archived-only half is the residency
        // rule being honoured, and counting it is the only way to tell
        // that apart from there being no such row.
        for entity in &entities {
            if pass.collected.contains(entity) || pass.kept_unnamed.contains(entity) {
                continue;
            }
            match residency_of(&wtxn, scope, *entity)? {
                Residency::ArchivedOnly => report.kept_named_archived += 1,
                Residency::Live => report.kept_named_live += 1,
                // Named by nothing yet neither collected nor kept: the
                // entity row is already gone, collected by an earlier
                // memory's expiry in this same pass.
                Residency::None => {}
            }
        }
        wtxn.commit()
            .map_err(|e| WorkerError::Ops(format!("entity collect grace commit: {e}")))?;
    }
    if page.start != page.next {
        let wtxn = metadata.write_txn().map_err(cursor_error)?;
        let next = page.next.map(|(namespace, space, memory)| {
            (
                RowScope::from_bytes(namespace, space),
                MemoryId::from_be_bytes(memory),
            )
        });
        entity_collect_cursor::write_grace(&wtxn, next).map_err(cursor_error)?;
        wtxn.commit().map_err(cursor_error)?;
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Pass 2 — erasure phase 2.
// ---------------------------------------------------------------------------

/// The subject of one scope's phase-2 deadline.
#[must_use]
fn checkpoint_subject(scope: RowScope) -> CheckpointSubject {
    CheckpointSubject::Scope {
        namespace_id: scope.namespace_id,
        space_id_bytes: scope.space_id_bytes,
    }
}

fn start_phase2(
    metadata: &MetadataDb,
    subject: &CheckpointSubject,
    now: u64,
) -> Result<(), WorkerError> {
    let wtxn = metadata
        .write_txn()
        .map_err(|e| WorkerError::Ops(format!("phase2 checkpoint wtxn: {e}")))?;
    worker_checkpoints::mark_started(&wtxn, WORKER_ID, subject, now)
        .map_err(|e| WorkerError::Ops(format!("phase2 mark started: {e}")))?;
    wtxn.commit()
        .map_err(|e| WorkerError::Ops(format!("phase2 checkpoint commit: {e}")))
}

/// Scopes in `metadata` holding at least one `ORPHANED` entity row, and
/// how many each holds.
fn orphaned_scopes(rtxn: &redb::ReadTransaction) -> Result<BTreeMap<ScopeKey, usize>, WorkerError> {
    let table = rtxn
        .open_table(ENTITIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open entities: {e}")))?;
    let mut out: BTreeMap<ScopeKey, usize> = BTreeMap::new();
    for entry in table
        .iter()
        .map_err(|e| WorkerError::Ops(format!("iter entities: {e}")))?
    {
        let (_, v) = entry.map_err(|e| WorkerError::Ops(format!("entity row: {e}")))?;
        let row = v.value();
        if row.is_orphaned() {
            let scope = row.scope();
            let orphaned = out
                .entry((scope.namespace_id, scope.space_id_bytes))
                .or_insert(0);
            *orphaned = orphaned.saturating_add(1);
        }
    }
    Ok(out)
}

/// Collect the orphaned rows erasure phase 1 left behind, in every scope
/// of `metadata` that holds one, against the deadline the receipt named.
///
/// The deadline is measured from the instant this pass first observed
/// the scope to hold orphaned rows, recorded in the `worker_checkpoints`
/// row for `(WORKER_ID, scope)`. That row is the deadline's durable
/// anchor across restarts, and it is written into the same store as the
/// rows it is about so it survives a per-namespace store split.
///
/// Each pass resumes after the last scope visited and wraps in scope order.
/// A scope that finishes is marked `Completed`. A scope whose window has
/// closed with collectable rows still outstanding is marked `Failed`
/// with the reason, its `attempts` counter is the number of deadlines it
/// has missed, and it appears in [`Phase2Report::overdue`] — a missed
/// deadline is reported, never retried in silence.
///
/// # Errors
/// Storage errors.
pub fn erasure_phase2_pass(
    metadata: &MetadataDb,
    now_unix_nanos: u64,
    deadline_nanos: u64,
    limit: usize,
) -> Result<Phase2Report, WorkerError> {
    let mut report = Phase2Report::default();
    if limit == 0 {
        return Ok(report);
    }
    let (scopes, cursor) = {
        let rtxn = metadata
            .read_txn()
            .map_err(|e| WorkerError::Ops(format!("entity collect phase2 rtxn: {e}")))?;
        let cursor = entity_collect_cursor::read_phase2(&rtxn)
            .map_err(cursor_error)?
            .map(|scope| (scope.namespace_id, scope.space_id_bytes));
        (orphaned_scopes(&rtxn)?, cursor)
    };
    let lower = cursor.map_or(Unbounded, Excluded);
    let upper = cursor.map_or(Unbounded, Included);
    let mut last_visited = None;
    for (&(namespace_id, space_id_bytes), &orphaned) in scopes
        .range((lower, Unbounded))
        .chain(scopes.range((Unbounded, upper)))
        .take(limit.min(scopes.len()))
    {
        last_visited = Some((namespace_id, space_id_bytes));
        let scope = RowScope::from_bytes(namespace_id, space_id_bytes);
        let subject = checkpoint_subject(scope);
        report.scopes_visited += 1;

        // The deadline's start: an existing non-terminal checkpoint
        // carries the instant this scope was first seen outstanding, and
        // re-stamping it on every cycle would make the deadline
        // unreachable by construction.
        let existing = {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Ops(format!("phase2 checkpoint rtxn: {e}")))?;
            worker_checkpoints::get(&rtxn, WORKER_ID, &subject)
                .map_err(|e| WorkerError::Ops(format!("phase2 checkpoint get: {e}")))?
        };
        let completed = existing.as_ref().is_some_and(|row| row.is_completed());
        if existing.is_none() {
            start_phase2(metadata, &subject, now_unix_nanos)?;
        }
        // Collect. A store with no key source cannot answer what is
        // still readable, so the pass does not run there — and that is
        // the condition the deadline exists to surface, not one to hide.
        let outcome = match metadata.entity_keys(scope) {
            Err(e) => Err(format!("no key source for this store: {e}")),
            Ok(keys) => {
                let wtxn = metadata
                    .write_txn()
                    .map_err(|err| WorkerError::Ops(format!("phase2 wtxn: {err}")))?;
                match entity_collect_orphaned(&wtxn, &*keys, scope) {
                    Err(e) => Err(format!("collect orphaned: {e}")),
                    Ok(collected) => {
                        if completed
                            && collected.collected.is_empty()
                            && collected.kept_unnamed.len() >= orphaned
                        {
                            report.kept_cited += collected.kept_unnamed.len();
                            continue;
                        }
                        if completed {
                            worker_checkpoints::mark_started(
                                &wtxn,
                                WORKER_ID,
                                &subject,
                                now_unix_nanos,
                            )
                            .map_err(|e| WorkerError::Ops(format!("phase2 mark started: {e}")))?;
                        }
                        wtxn.commit()
                            .map_err(|err| WorkerError::Ops(format!("phase2 commit: {err}")))?;
                        Ok(collected)
                    }
                }
            }
        };

        if completed && outcome.is_err() {
            start_phase2(metadata, &subject, now_unix_nanos)?;
        }
        let observed_at = existing
            .as_ref()
            .filter(|_| !completed)
            .map_or(now_unix_nanos, |row| row.started_at_unix_nanos);
        let misses = existing.as_ref().map_or(0, |row| row.attempts);
        let overdue_by = now_unix_nanos
            .saturating_sub(observed_at)
            .saturating_sub(deadline_nanos);

        match outcome {
            Ok(collected) => {
                report.collected += collected.collected.len();
                report.kept_cited += collected.kept_unnamed.len();
                // Nothing collectable is left: every row still orphaned
                // is one something readable cites, which phase 2 is not
                // asked to remove.
                let outstanding = orphaned
                    .saturating_sub(collected.collected.len())
                    .saturating_sub(collected.kept_unnamed.len());
                if outstanding == 0 {
                    let wtxn = metadata
                        .write_txn()
                        .map_err(|e| WorkerError::Ops(format!("phase2 done wtxn: {e}")))?;
                    worker_checkpoints::mark_completed(&wtxn, WORKER_ID, &subject, now_unix_nanos)
                        .map_err(|e| WorkerError::Ops(format!("phase2 mark completed: {e}")))?;
                    wtxn.commit()
                        .map_err(|e| WorkerError::Ops(format!("phase2 done commit: {e}")))?;
                } else if overdue_by > 0 {
                    report.overdue.push(record_miss(
                        metadata,
                        scope,
                        now_unix_nanos,
                        overdue_by,
                        outstanding,
                        misses,
                        format!("{outstanding} orphaned rows unvisited after the pass"),
                    )?);
                }
            }
            Err(reason) => {
                if overdue_by > 0 {
                    report.overdue.push(record_miss(
                        metadata,
                        scope,
                        now_unix_nanos,
                        overdue_by,
                        orphaned,
                        misses,
                        reason,
                    )?);
                }
            }
        }
    }
    if let Some(scope) = last_visited.filter(|scope| Some(*scope) != cursor) {
        let wtxn = metadata.write_txn().map_err(cursor_error)?;
        entity_collect_cursor::write_phase2(&wtxn, Some(RowScope::from_bytes(scope.0, scope.1)))
            .map_err(cursor_error)?;
        wtxn.commit().map_err(cursor_error)?;
    }
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn record_miss(
    metadata: &MetadataDb,
    scope: RowScope,
    now_unix_nanos: u64,
    overdue_by_nanos: u64,
    outstanding: usize,
    misses: u32,
    reason: String,
) -> Result<OverdueScope, WorkerError> {
    let wtxn = metadata
        .write_txn()
        .map_err(|e| WorkerError::Ops(format!("phase2 miss wtxn: {e}")))?;
    worker_checkpoints::mark_failed(
        &wtxn,
        WORKER_ID,
        &checkpoint_subject(scope),
        reason.clone(),
        now_unix_nanos,
    )
    .map_err(|e| WorkerError::Ops(format!("phase2 mark failed: {e}")))?;
    wtxn.commit()
        .map_err(|e| WorkerError::Ops(format!("phase2 miss commit: {e}")))?;
    Ok(OverdueScope {
        scope,
        overdue_by_nanos,
        outstanding,
        misses: misses.saturating_add(1),
        reason,
    })
}

// ---------------------------------------------------------------------------
// Worker.
// ---------------------------------------------------------------------------

pub struct EntityCollectWorker {
    config: WorkerConfig,
    /// §15's `grace window`. Defaults to the one slot reclamation uses,
    /// so a memory's row and its entity rows expire on one window.
    grace_period: ForgetGrace,
    /// §15's `erasure phase 2 deadline`.
    phase2_deadline: Duration,
    last: Mutex<LastPasses>,
}

impl EntityCollectWorker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::EntityCollect),
            grace_period: ForgetGrace::DEFAULT,
            phase2_deadline: DEFAULT_ERASURE_PHASE2_DEADLINE,
            last: Mutex::new(LastPasses::default()),
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    /// Use the slot reclamation window so archived mentions remain
    /// recoverable while their memory can still be restored.
    #[must_use]
    pub fn with_forget_grace(mut self, grace: ForgetGrace) -> Self {
        self.grace_period = grace;
        self
    }

    /// Override the erasure phase-2 deadline. The shard wires
    /// `[workers.entity_collect] phase2_deadline_seconds` from the window
    /// its receipts promise.
    #[must_use]
    pub fn with_phase2_deadline_seconds(mut self, seconds: u64) -> Self {
        self.phase2_deadline = Duration::from_secs(seconds);
        self
    }

    #[must_use]
    pub fn grace_period(&self) -> Duration {
        self.grace_period.duration()
    }

    #[must_use]
    pub fn phase2_deadline(&self) -> Duration {
        self.phase2_deadline
    }

    /// The cadence, batch bound and enabled flag both passes ride. One
    /// `WorkerConfig` covers the grace window and the phase-2 deadline
    /// alike: the two passes are one cycle, not two schedules.
    #[must_use]
    pub fn config(&self) -> WorkerConfig {
        self.config.clone()
    }

    /// The most recent pass of each kind. What the worker published,
    /// readable without parsing a log line.
    #[must_use]
    pub fn last_passes(&self) -> LastPasses {
        self.last.lock().clone()
    }

    async fn run_once(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        let cfg = self.config.clone();
        if cfg.batch_size == 0 {
            return Ok(0);
        }
        let now = now_unix_nanos();
        let grace_nanos = self.grace_period.as_nanos();
        let deadline_nanos = u64::try_from(self.phase2_deadline.as_nanos()).unwrap_or(u64::MAX);
        let started = Instant::now();

        let mut phase1 = Phase1ResumeReport::default();
        let mut grace = GracePassReport::default();
        let mut phase2 = Phase2Report::default();

        for metadata in ctx.ops.executor.stores.sweep_targets() {
            if ctx.is_shutdown() || started.elapsed() >= cfg.max_runtime {
                break;
            }
            // Phase 1 first, every cycle and before the collection:
            // phase 2 collects the rows phase 1 marks, so a cycle that
            // collected before resuming would publish a deadline miss
            // for work this cycle was about to make collectable.
            let phase1_metadata = std::sync::Arc::clone(&metadata);
            let phase1_limit = cfg.batch_size;
            let pass = ctx
                .ops
                .hype_cleanup()
                .run(move || erasure_phase1_resume_pass(phase1_metadata.as_ref(), phase1_limit))
                .await
                .map_err(|error| WorkerError::Ops(format!("phase1 resume worker: {error}")))??;
            phase1.subjects_resumed += pass.subjects_resumed;
            phase1.subjects_live += pass.subjects_live;
            phase1.subjects_unrecorded += pass.subjects_unrecorded;
            phase1.mentions_removed += pass.mentions_removed;
            phase1.relations_removed += pass.relations_removed;
            phase1.orphaned += pass.orphaned;
            phase1.renamed += pass.renamed;
            phase1.rows_unattributed += pass.rows_unattributed;
            phase1.properties_dropped += pass.properties_dropped;
            phase1.citations_dropped += pass.citations_dropped;
            phase1.dedup_entries_dropped += pass.dedup_entries_dropped;
            phase1.failed.extend(pass.failed);
            glommio::executor().yield_if_needed().await;

            let pass =
                forget_grace_expire_pass(metadata.as_ref(), now, grace_nanos, cfg.batch_size)?;
            grace.memories_expired += pass.memories_expired;
            grace.deferred_in_grace += pass.deferred_in_grace;
            grace.deleted_mentions += pass.deleted_mentions;
            grace.deleted_relations += pass.deleted_relations;
            grace.collected += pass.collected;
            grace.kept_cited += pass.kept_cited;
            grace.kept_named_archived += pass.kept_named_archived;
            grace.kept_named_live += pass.kept_named_live;
            glommio::executor().yield_if_needed().await;

            let pass = erasure_phase2_pass(metadata.as_ref(), now, deadline_nanos, cfg.batch_size)?;
            phase2.scopes_visited += pass.scopes_visited;
            phase2.collected += pass.collected;
            phase2.kept_cited += pass.kept_cited;
            phase2.overdue.extend(pass.overdue);
            glommio::executor().yield_if_needed().await;
        }

        let units = phase1.subjects_resumed
            + grace.memories_expired
            + grace.collected
            + grace.kept_cited
            + grace.kept_named_archived
            + phase2.collected
            + phase2.kept_cited;

        // Publish what the pass did. A pass that silently never happened
        // is the failure these counts exist to prevent, so the line is
        // emitted whenever the pass decided about anything — and the
        // archived count is in it, because that is the one that shows the
        // residency rule was honoured rather than vacuously satisfied.
        if units > 0 || grace.deferred_in_grace > 0 {
            tracing::info!(
                target: "brain_workers::entity_collect",
                phase1_resumed = phase1.subjects_resumed,
                phase1_orphaned = phase1.orphaned,
                phase1_mentions_removed = phase1.mentions_removed,
                phase1_rows_unattributed = phase1.rows_unattributed,
                phase1_citations_dropped = phase1.citations_dropped,
                phase1_dedup_entries_dropped = phase1.dedup_entries_dropped,
                memories_expired = grace.memories_expired,
                deferred_in_grace = grace.deferred_in_grace,
                deleted_mentions = grace.deleted_mentions,
                deleted_relations = grace.deleted_relations,
                collected = grace.collected,
                kept_cited = grace.kept_cited,
                kept_named_archived = grace.kept_named_archived,
                kept_named_live = grace.kept_named_live,
                phase2_scopes = phase2.scopes_visited,
                phase2_collected = phase2.collected,
                phase2_kept_cited = phase2.kept_cited,
                "entity collection pass complete",
            );
        }
        // A recorded destruction whose live store could not be swept is
        // the loudest thing this worker can find: the engine has
        // certified an erasure the row store has not performed.
        for (scope, reason) in &phase1.failed {
            tracing::error!(
                target: "brain_workers::entity_collect",
                namespace = scope.namespace_id,
                reason = %reason,
                "erasure phase 1 is recorded for a subject whose live-store rows could not be \
                 swept",
            );
        }
        // A subject holding rows whose key is unopenable with no
        // destruction record is not an erasure and is not swept. Said
        // out loud because the alternative reading — sweeping it — is
        // the one that would destroy a purged namespace's live store.
        if phase1.subjects_unrecorded > 0 {
            tracing::warn!(
                target: "brain_workers::entity_collect",
                subjects = phase1.subjects_unrecorded,
                "subjects hold rows whose data key does not open and whose destruction no \
                 record names; their rows were left alone",
            );
        }
        for miss in &phase2.overdue {
            tracing::error!(
                target: "brain_workers::entity_collect",
                namespace = miss.scope.namespace_id,
                overdue_by_seconds = miss.overdue_by_nanos / 1_000_000_000,
                outstanding = miss.outstanding,
                misses = miss.misses,
                reason = %miss.reason,
                "erasure phase 2 missed the deadline named in its receipt",
            );
        }

        let overdue = phase2.overdue.len();
        let first = phase2.overdue.first().map(|m| m.reason.clone());
        let unswept = phase1.failed.len();
        let unswept_first = phase1.failed.first().map(|(_, r)| r.clone());
        *self.last.lock() = LastPasses {
            phase1,
            grace,
            phase2,
        };

        if unswept > 0 {
            return Err(WorkerError::Ops(format!(
                "erasure phase 1 recorded but not swept in {unswept} subject(s): {}",
                unswept_first.unwrap_or_default()
            )));
        }
        if overdue > 0 {
            return Err(WorkerError::BudgetExceeded(format!(
                "erasure phase 2 past deadline in {overdue} scope(s): {}",
                first.unwrap_or_default()
            )));
        }
        Ok(units)
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

impl Default for EntityCollectWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker for EntityCollectWorker {
    fn name(&self) -> &'static str {
        WorkerKind::EntityCollect.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::EntityCollect
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(self.run_once(ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    use brain_core::{EntityType, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
    use brain_embed::Dispatcher;
    use brain_metadata::aids::tables::HYPE_QUESTION_VECTORS_TABLE;
    use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
    use brain_metadata::tables::memory::MemoryMetadata;
    use brain_metadata::{
        entity_forget_memory, entity_identity_get, entity_put, hype_has_vectors, hype_vector_put,
        InMemoryEntityKeys, MentionWrite,
    };
    use brain_planner::executor::context::{NamespaceKeyError, NamespaceKeySources, NamespaceKeys};
    use futures_lite::FutureExt;

    const FIXTURE_REVISION: u64 = 1;

    #[test]
    fn the_grace_window_is_the_one_slot_reclamation_uses() {
        // Two windows would let the entity side delete an archived
        // mention while the memory row is still restorable, or leave it
        // after the row is gone.
        assert_eq!(
            EntityCollectWorker::new().grace_period(),
            ForgetGrace::DEFAULT.duration(),
        );
    }

    #[test]
    fn both_passes_ship_enabled() {
        // One pass is the second half of an erasure guarantee against a
        // deadline; the other is the only thing that removes an archived
        // mention. Off by default would mean neither ever happens.
        assert!(EntityCollectWorker::new().config().enabled);
    }

    #[test]
    fn a_zero_batch_collects_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("m.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        assert_eq!(
            forget_grace_expire_pass(&db, 0, 0, 0).unwrap(),
            GracePassReport::default(),
        );
        assert_eq!(
            erasure_phase2_pass(&db, 0, 0, 0).unwrap(),
            Phase2Report::default(),
        );
    }

    #[test]
    fn grace_scan_resumes_after_the_budgeted_page() {
        const NOW: u64 = 100;
        const GRACE: u64 = 50;
        let budget = GRACE_SCAN_STEPS_PER_CANDIDATE;
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::from([0xab; 16]);
        let scope = RowScope::new(namespace, space);

        for recent in [budget + 1, budget + 4] {
            let directory = tempfile::tempdir().unwrap();
            let mut keys = InMemoryEntityKeys::new([0x5a; 32]);
            keys.admit_subject(FIXTURE_SUBJECT, [0x42; 32]);
            let db = brain_metadata::test_support::open_fixture_store(
                directory.path().join("m.redb"),
                brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
            )
            .with_entity_keys(Arc::new(keys));
            let keys = db.entity_keys(scope).unwrap();
            let keys = &*keys;
            let expired = EntityId::new();
            let write = db.write_txn().unwrap();
            for index in 1..=recent + 1 {
                let memory = MemoryId::from_raw(index as u128);
                let (entity, forgotten_at) = if index <= recent {
                    (EntityId::new(), NOW - 1)
                } else {
                    (expired, NOW - GRACE - 1)
                };
                let mut row = MemoryMetadata::new_active(
                    memory,
                    namespace,
                    space,
                    SessionId::NONE,
                    index as u64,
                    0,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    1.0,
                    16,
                    1,
                );
                row.forgot_at_unix_nanos = Some(forgotten_at);
                row.tombstoned_at_unix_nanos = Some(forgotten_at);
                entity_put(
                    &write,
                    keys,
                    scope,
                    entity,
                    EntityType::PERSON_ID,
                    &MentionWrite::named(
                        FIXTURE_SUBJECT,
                        SessionId::NONE,
                        memory,
                        1,
                        format!("person {index}"),
                    ),
                )
                .unwrap();
                entity_forget_memory(&write, keys, scope, memory).unwrap();
                write
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(&memory.to_be_bytes(), &row)
                    .unwrap();
            }
            write.commit().unwrap();

            let first = forget_grace_expire_pass(&db, NOW, GRACE, 1).unwrap();
            assert_eq!(first.deferred_in_grace, budget);
            assert_eq!(first.memories_expired, 0);
            let second = forget_grace_expire_pass(&db, NOW, GRACE, 1).unwrap();
            assert_eq!(second.memories_expired, 1, "the second pass must resume");
            assert_eq!(second.deferred_in_grace, recent - budget);
            assert!(entity_identity_get(&db.read_txn().unwrap(), expired)
                .unwrap()
                .is_none());
        }
    }

    #[test]
    fn checkpoint_subject_names_the_namespace_and_space() {
        let scope = RowScope::from_bytes(7, [0xAB; 16]);
        let subject = checkpoint_subject(scope);
        assert_eq!(
            subject,
            CheckpointSubject::Scope {
                namespace_id: 7,
                space_id_bytes: [0xAB; 16],
            }
        );
        assert_eq!(CheckpointSubject::decode(&subject.encode()), Ok(subject));
        assert_ne!(
            subject,
            checkpoint_subject(RowScope::from_bytes(8, [0xAB; 16]))
        );
        assert_ne!(
            subject,
            checkpoint_subject(RowScope::from_bytes(7, [0xAC; 16]))
        );
    }

    struct ResumeDispatcher;

    impl Dispatcher for ResumeDispatcher {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async { Ok([0.0; brain_embed::VECTOR_DIM]) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0; brain_embed::VECTOR_DIM]; texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    struct ResumeKeys(SubjectId);

    impl NamespaceKeySources for ResumeKeys {
        fn key_sources(
            &self,
            _: &brain_storage::NamespacePaths,
        ) -> Result<NamespaceKeys, NamespaceKeyError> {
            let mut keys = InMemoryEntityKeys::new([0x5a; 32]);
            keys.destroy_subject(self.0);
            keys.admit_subject(FIXTURE_SUBJECT, [0x42; 32]);
            Ok(NamespaceKeys {
                entity: Arc::new(brain_metadata::EveryScopeEntityKeys::new(Arc::new(keys))),
                space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
            })
        }
    }

    struct ResumeFixture {
        context: WorkerContext,
        metadata: brain_planner::SharedMetadataDb,
        entity: EntityId,
        erased_memory: MemoryId,
        sentinel_memory: MemoryId,
        _directory: tempfile::TempDir,
    }

    fn phase1_resume_fixture() -> ResumeFixture {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let subject = SubjectId::from_bytes([77; 16]);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xab; 16]);
        let erased_memory = MemoryId::from_raw(77);
        let sentinel_memory = MemoryId::from_raw(188);
        let entity = EntityId::new();
        let paths = brain_storage::NamespaceCatalog::reconcile(root, &[])
            .unwrap()
            .resolve(NamespaceId::SYSTEM)
            .unwrap();
        brain_storage::ensure_namespace_dirs_at(&paths).unwrap();
        let path = paths.metadata_db();
        {
            let mut keys = InMemoryEntityKeys::new([0x5a; 32]);
            keys.admit_subject(subject, [0x77; 32]);
            let aids = Arc::new(brain_metadata::AidsCache::open_beside(&path).unwrap());
            let metadata = brain_metadata::test_support::open_fixture_store(
                &path,
                brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
            )
            .with_entity_keys(Arc::new(keys))
            .with_aids(aids);
            let write = metadata.write_txn().unwrap();
            entity_put(
                &write,
                &*metadata.entity_keys(scope).unwrap(),
                scope,
                entity,
                EntityType::PERSON_ID,
                &MentionWrite::named(subject, SessionId::NONE, erased_memory, 1, "erased subject"),
            )
            .unwrap();
            write.commit().unwrap();
            let write = metadata.aids().unwrap().write_txn().unwrap();
            let mut vector = [0.0; brain_embed::VECTOR_DIM];
            vector[0] = 1.0;
            hype_vector_put(&write, erased_memory, FIXTURE_REVISION, 0, &vector).unwrap();
            hype_vector_put(&write, sentinel_memory, FIXTURE_REVISION, 0, &vector).unwrap();
            write.commit().unwrap();
        }
        let crate::test_support::ShardParts {
            stores,
            index,
            hnsw_writer,
            shard: _,
        } = crate::test_support::shard_parts(root);
        let stores = stores.with_key_sources(Arc::new(ResumeKeys(subject)));
        let cleanup = Arc::new(brain_ops::handlers::HypeCleanup::new());
        cleanup.ready().unwrap();
        let writer = Arc::new(brain_ops::RealWriterHandle::new_with_hype_cleanup(
            stores.clone(),
            hnsw_writer,
            Arc::clone(&cleanup),
        ));
        let embedder: Arc<dyn Dispatcher> = Arc::new(ResumeDispatcher);
        let executor = crate::test_support::executor_over(
            &stores,
            index.clone(),
            Arc::clone(&embedder),
            writer,
        );
        let metadata = crate::test_support::tenant_store(&executor);
        let (lexical, semantic, graph) =
            brain_ops::test_support::retrievers_for_tests(embedder, index, stores);
        let ops = brain_ops::OpsContext::new_with_hype_cleanup(
            executor, lexical, semantic, graph, cleanup,
        );
        ResumeFixture {
            context: WorkerContext {
                ops: Rc::new(ops),
                shutdown: Arc::new(AtomicBool::new(false)),
            },
            metadata,
            entity,
            erased_memory,
            sentinel_memory,
            _directory: directory,
        }
    }

    fn resume_has_aid(fixture: &ResumeFixture, memory: MemoryId) -> bool {
        hype_has_vectors(
            &fixture.metadata.aids().unwrap().read_txn().unwrap(),
            memory,
            FIXTURE_REVISION,
        )
        .unwrap()
    }

    fn resume_entity_is_orphaned(fixture: &ResumeFixture) -> bool {
        let read = fixture.metadata.read_txn().unwrap();
        entity_identity_get(&read, fixture.entity)
            .unwrap()
            .unwrap()
            .flags
            & brain_metadata::tables::entity::flags::ORPHANED
            != 0
    }

    #[test]
    fn memories_forget_grace_reaches_workers_entity_collect() {
        brain_ops::test_support::run_in_glommio(|| async {
            let fixture = phase1_resume_fixture();
            let metadata = &fixture.metadata;
            let space = SpaceId::from([0xab; 16]);
            let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xab; 16]);
            let memory = fixture.sentinel_memory;
            let keys = metadata.entity_keys(scope).unwrap();
            let keys = &*keys;
            let now = now_unix_nanos();
            let mut row = MemoryMetadata::new_active(
                memory,
                NamespaceId::SYSTEM,
                space,
                SessionId::NONE,
                188,
                0,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                1.0,
                16,
                now,
            );
            {
                let write = metadata.write_txn().unwrap();
                entity_put(
                    &write,
                    keys,
                    scope,
                    EntityId::new(),
                    EntityType::PERSON_ID,
                    &MentionWrite::named(
                        FIXTURE_SUBJECT,
                        SessionId::NONE,
                        memory,
                        now,
                        "archived subject",
                    ),
                )
                .unwrap();
                entity_forget_memory(&write, keys, scope, memory).unwrap();
                write.commit().unwrap();
            }

            let grace = ForgetGrace::new(Duration::from_secs(2)).unwrap();
            let worker = EntityCollectWorker::new().with_forget_grace(grace);
            // Leave room for scheduler delays on both sides of the deadline.
            for (tombstoned_at, deferred, deleted) in [
                (now + Duration::from_secs(60).as_nanos() as u64, 1, 0),
                (now - Duration::from_secs(60).as_nanos() as u64, 0, 1),
            ] {
                row.forgot_at_unix_nanos = Some(tombstoned_at);
                row.tombstoned_at_unix_nanos = Some(tombstoned_at);
                let write = metadata.write_txn().unwrap();
                write
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(&memory.to_be_bytes(), &row)
                    .unwrap();
                write.commit().unwrap();

                worker.run_cycle(&fixture.context).await.unwrap();
                let pass = worker.last_passes().grace;
                assert_eq!(pass.deferred_in_grace, deferred);
                assert_eq!(pass.deleted_mentions, deleted);
            }
        });
    }

    #[test]
    fn phase1_resume_waits_for_shared_hype_admission() {
        brain_ops::test_support::run_in_glommio(|| async {
            let fixture = phase1_resume_fixture();
            let fence = fixture.context.ops.hype_cleanup().restore_fence().await;
            let worker = EntityCollectWorker::new();
            let mut cycle = std::pin::pin!(worker.run_cycle(&fixture.context));
            assert!(futures_lite::future::poll_once(cycle.as_mut())
                .await
                .is_none());
            assert!(resume_has_aid(&fixture, fixture.erased_memory));
            assert!(resume_has_aid(&fixture, fixture.sentinel_memory));
            assert!(!resume_entity_is_orphaned(&fixture));

            drop(fence);
            let units = cycle
                .or(async {
                    glommio::timer::sleep(Duration::from_secs(5)).await;
                    Err(WorkerError::Internal("phase1 resume test timed out".into()))
                })
                .await
                .unwrap();
            assert!(units > 0);
            assert!(!resume_has_aid(&fixture, fixture.erased_memory));
            assert!(resume_has_aid(&fixture, fixture.sentinel_memory));
            let report = worker.last_passes();
            assert_eq!(report.phase1.subjects_resumed, 1);
            assert_eq!(report.phase1.mentions_removed, 1);
            assert!(report.phase1.failed.is_empty());
        });
    }

    #[test]
    fn phase1_resume_reports_aid_storage_failure() {
        brain_ops::test_support::run_in_glommio(|| async {
            let fixture = phase1_resume_fixture();
            let write = fixture.metadata.aids().unwrap().write_txn().unwrap();
            let inner = write.inner();
            let _ = inner.open_table(HYPE_QUESTION_VECTORS_TABLE).unwrap();
            assert!(inner.delete_table(HYPE_QUESTION_VECTORS_TABLE).unwrap());
            let wrong = redb::TableDefinition::<[u8; 16], [u8; 1]>::new("hype_question_vectors");
            {
                let mut table = inner.open_table(wrong).unwrap();
                table.insert(&[0; 16], &[0]).unwrap();
            }
            write.commit().unwrap();

            let worker = EntityCollectWorker::new();
            let result = worker
                .run_cycle(&fixture.context)
                .or(async {
                    glommio::timer::sleep(Duration::from_secs(5)).await;
                    Err(WorkerError::Internal("phase1 resume test timed out".into()))
                })
                .await;
            let Err(WorkerError::Ops(reason)) = result else {
                panic!("storage failure must fail the worker cycle");
            };
            assert!(reason.contains("erasure phase 1 recorded but not swept"));
            assert!(reason.contains("aid delete"));
            let report = worker.last_passes();
            assert_eq!(report.phase1.subjects_resumed, 0);
            assert_eq!(report.phase1.failed.len(), 1);
            assert!(!resume_entity_is_orphaned(&fixture));
        });
    }
}
