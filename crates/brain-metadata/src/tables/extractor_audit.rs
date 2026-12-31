//! Per-memory pipeline audit table — `extractor_pipeline_audit`.
//!
//! Captures one row per ENCODE the worker processed: which tiers fired,
//! what they emitted, how much the LLM tier cost. Used for two purposes:
//!
//! 1. **Idempotency.** Before re-running extraction on a memory, the
//!    worker probes `has_extracted` to skip memories already audited.
//!    Queue replay on worker restart therefore can't double-write
//!    entities / statements / mention edges.
//! 2. **Observability.** Operators can ask "how many memories has the
//!    extractor pipeline visited?", "how much did the LLM tier cost
//!    last week?", "which memories partial-failed?".
//!
//! This is distinct from `extractor_audit` (per-extractor, per-run)
//! in [`crate::tables::audit`]. That table records each
//! individual `Extractor::run` invocation; this one records the
//! per-memory dispatch outcome the worker decided to commit.

use crate::impl_redb_rkyv_value;
use brain_core::nodes::assertion_derivation::{DerivationAttemptContext, DerivationReceipt};
use brain_core::MemoryId;
use brain_core::{NamespaceId, SpaceId};
use brain_storage::wal::payload::{
    decode_failed_derivation_receipt, encode_failed_derivation_receipt, AssertionSetCodecError,
};
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, TableDefinition, WriteTransaction,
};

// ---------------------------------------------------------------------------
// Table.
// ---------------------------------------------------------------------------

/// `memory_id_be_bytes → ExtractorPipelineAuditEntry`.
pub const EXTRACTOR_PIPELINE_AUDIT_TABLE: TableDefinition<
    'static,
    [u8; 16],
    ExtractorPipelineAuditEntry,
> = TableDefinition::new("extractor_pipeline_audit");

// ---------------------------------------------------------------------------
// Status discriminants.
// ---------------------------------------------------------------------------

/// `ExtractorPipelineAuditEntry.status` byte values. Stable; never
/// reassigned.
pub mod pipeline_status {
    /// All enabled tiers ran successfully and at least one tier produced
    /// items (or all tiers produced none, but none errored either).
    pub const SUCCESS: u8 = 1;
    /// One or more tiers failed but the worker committed what other
    /// tiers produced. Memory is still audited so it won't be retried.
    pub const PARTIAL_FAILURE: u8 = 2;
    /// All tiers failed or the apply path errored; nothing was
    /// committed downstream. Auditing prevents infinite retry; an
    /// operator-triggered backfill is the recovery path.
    pub const FAILURE: u8 = 3;
    /// Worker decided not to run any tier (e.g., the registry was
    /// empty for this deployment).
    pub const SKIPPED: u8 = 4;
}

/// `ExtractorPipelineAuditEntry.failure_class` byte values — whether a
/// failed LLM tier is worth retrying. Stable; never reassigned.
pub mod failure_class {
    /// Not a failure, or a failure carrying no retry signal. Treated as
    /// retryable (a transient blip is the safe default — retry-with-backoff
    /// is bounded and cheap; dropping grounding on an unclassified failure
    /// is not).
    pub const UNCLASSIFIED: u8 = 0;
    /// The provider blipped (timeout / rate-limit / network / 5xx) — the
    /// same call can succeed later. Retried with widening backoff until
    /// its retry budget is spent, at which point the row is terminal.
    pub const TRANSIENT: u8 = 1;
    /// The call can't succeed as-is (bad/absent key, no balance, malformed
    /// request, schema mismatch). Terminal immediately so the operator sees
    /// it instead of a silent retry loop.
    pub const PERMANENT: u8 = 2;
}

/// Backoff before re-attempting a transient extraction failure:
/// `min(RETRY_BACKOFF_CAP, RETRY_BACKOFF_BASE * 2^(attempts-1))`. Keeps a
/// passing provider outage from hot-looping while still recovering on its
/// own once the provider returns — no permanent grounding loss.
pub const RETRY_BACKOFF_BASE_NANOS: u64 = 1_000_000_000; // 1s
pub const RETRY_BACKOFF_CAP_NANOS: u64 = 3_600_000_000_000; // 1h

/// Nanos to wait before the `attempts`-th retry of a transient failure.
#[must_use]
pub fn retry_backoff_nanos(attempts: u8) -> u64 {
    let shift = attempts.saturating_sub(1).min(63);
    RETRY_BACKOFF_BASE_NANOS
        .saturating_mul(1u64 << shift)
        .min(RETRY_BACKOFF_CAP_NANOS)
}

/// Provider-outage coverage the absolute attempt budget is sized for. Two days
/// is long past the point the abandonment metric and the error log have
/// surfaced an outage, and short of holding a memory's grounding hostage
/// indefinitely.
const PROVIDER_OUTAGE_COVERAGE_NANOS: u64 = 2 * 24 * 3_600 * 1_000_000_000;

/// The two retry budgets a transient extraction failure is held to.
///
/// Both end the retries on their own: the per-item one catches a memory failing
/// on its own content, the absolute one catches a provider that never comes
/// back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransientRetryBudget {
    /// Transient failures a memory may accrue *while the provider is reachable*
    /// before its extraction is abandoned.
    ///
    /// Policy. A failure that lands while other memories' LLM calls are
    /// succeeding is the memory's own, and the same text fails the same way on
    /// the next attempt, so this is small by choice rather than by derivation.
    pub max_item_attributable_failures: u8,
    /// Absolute ceiling on extraction attempts for one memory, whatever the
    /// cause. An attempt not attributable to the memory is charged to the
    /// provider, and a provider outage must not convert a shard's whole queue
    /// into permanent derivation loss.
    pub max_attempts: u8,
}

impl Default for TransientRetryBudget {
    fn default() -> Self {
        Self {
            max_item_attributable_failures: 5,
            // Retries widen to one attempt per `RETRY_BACKOFF_CAP_NANOS`, so the
            // attempts that cover a stated outage window is that window divided
            // by the capped interval.
            max_attempts: (PROVIDER_OUTAGE_COVERAGE_NANOS / RETRY_BACKOFF_CAP_NANOS) as u8,
        }
    }
}

/// Whether a transient-failure row has spent its retry budget and is therefore
/// terminal. Either bound alone ends the retries: the per-item one catches a
/// memory failing on its own content, the absolute one catches a provider that
/// never comes back.
#[must_use]
pub fn transient_budget_spent(
    attempts: u8,
    item_attributable_failures: u8,
    budget: TransientRetryBudget,
) -> bool {
    item_attributable_failures >= budget.max_item_attributable_failures
        || attempts >= budget.max_attempts
}

/// `TierStatus` byte values. Mirrors per-tier outcome inside one
/// audit row. Stable; never reassigned.
pub mod tier_status {
    /// Tier executed and produced (possibly zero) items.
    pub const RAN: u8 = 1;
    /// Tier was skipped — either disabled, budget exhausted, or
    /// schema-gated.
    pub const SKIPPED: u8 = 2;
    /// Tier executed but returned an error or malformed output.
    pub const FAILED: u8 = 3;
    /// Tier not present in the registry (e.g., LLM extractor not
    /// configured for this deployment).
    pub const ABSENT: u8 = 4;
}

// ---------------------------------------------------------------------------
// Value struct.
// ---------------------------------------------------------------------------

/// Counts of items the worker resolved + committed for one memory.
/// Mirrors the `ExtractedItem` discriminants in `brain_extractors`.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractorItemCounts {
    pub entities: u32,
    pub statements: u32,
    pub relations: u32,
    pub mention_edges: u32,
    /// Candidates the apply pass discarded.
    ///
    /// Every count above is a survivor, so this is the other half of a yield
    /// rate's denominator. A total, not a taxonomy — the per-reason
    /// breakdown stays in the shard-level metrics.
    pub dropped: u32,
    /// Statements this apply committed that landed in a Fact-vs-Fact
    /// contradiction: a new Fact disagreeing with an already-active one on
    /// the same `(subject, predicate)` with overlapping validity.
    ///
    /// Counted from the durable audit row rather than inferred. The insert
    /// proceeds — coexisting Facts are allowed — and
    /// `contradiction_audit_record` files the conflict, so only the audit row
    /// carries the answer.
    pub contradictions: u32,
    /// Entities whose type no schema declares — neither the system's nor the
    /// writing namespace's.
    ///
    /// Such a type is not rejected: the resolver interns it into the tenant's
    /// namespace, so the entity commits and `dropped` never sees it. Counting
    /// these is what lets a junk rate account for entity noise as well as
    /// discarded triples.
    pub entities_undeclared: u32,
    /// Whether the writing namespace had an active schema.
    ///
    /// The denominator for `entities_undeclared`. A schema is optional, so
    /// with none declared there is no vocabulary to be outside of and a
    /// coined type is ordinary discovery rather than noise.
    pub had_active_schema: bool,
}

impl ExtractorItemCounts {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            entities: 0,
            statements: 0,
            relations: 0,
            mention_edges: 0,
            dropped: 0,
            contradictions: 0,
            entities_undeclared: 0,
            had_active_schema: false,
        }
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.entities == 0 && self.statements == 0 && self.relations == 0 && self.mention_edges == 0
    }
}

/// Per-memory dispatch audit row.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct ExtractorPipelineAuditEntry {
    pub memory_id_bytes: [u8; 16],
    pub extracted_at_unix_nanos: u64,
    /// One of the [`pipeline_status`] constants.
    pub status: u8,
    /// Free-form reason; empty on `SUCCESS`. Populated with the first
    /// tier's error message on `PARTIAL_FAILURE` / `FAILURE`.
    pub status_reason: String,
    /// One of the [`tier_status`] constants.
    pub tier_pattern: u8,
    pub tier_classifier: u8,
    pub tier_llm: u8,
    pub item_counts: ExtractorItemCounts,
    /// LLM cost in dollar-micro-units (1e-6 USD). 0 when the LLM tier
    /// didn't run.
    pub llm_micro_usd_spent: u64,
    /// Counts extraction attempts, starting at 1. Drives the transient retry
    /// backoff exponent via [`retry_backoff_nanos`] and is the absolute bound
    /// checked by [`transient_budget_spent`].
    pub attempts: u8,
    /// One of the [`failure_class`] constants. Set on a failed LLM tier so
    /// the retry decision can keep transient failures reprocessable and
    /// terminate permanent ones. `UNCLASSIFIED` for success / skip / non-LLM
    /// outcomes.
    pub failure_class: u8,
    /// Transient LLM failures this memory accrued while the provider was
    /// demonstrably reachable — another LLM-tier run on the shard succeeded
    /// inside the worker's reachability window. A transient failure with no such
    /// evidence is charged to the provider and counts only toward `attempts`, so
    /// an outage cannot spend this budget on memories that are perfectly fine.
    /// Read by [`transient_budget_spent`].
    pub item_attributable_failures: u8,
}

impl ExtractorPipelineAuditEntry {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        memory_id: MemoryId,
        extracted_at_unix_nanos: u64,
        status: u8,
        status_reason: String,
        tier_pattern: u8,
        tier_classifier: u8,
        tier_llm: u8,
        item_counts: ExtractorItemCounts,
        llm_micro_usd_spent: u64,
    ) -> Self {
        Self {
            memory_id_bytes: memory_id.to_be_bytes(),
            extracted_at_unix_nanos,
            status,
            status_reason,
            tier_pattern,
            tier_classifier,
            tier_llm,
            item_counts,
            llm_micro_usd_spent,
            // First attempt by default; the worker bumps this via
            // `with_attempts` when re-recording a retryable LLM failure.
            attempts: 1,
            failure_class: failure_class::UNCLASSIFIED,
            // No failure has yet been shown to be attributable to this memory.
            item_attributable_failures: 0,
        }
    }

    /// Override the attempt counter (the worker sets `prior + 1` when
    /// re-recording a retryable failure so the backoff schedule advances).
    #[must_use]
    pub fn with_attempts(mut self, attempts: u8) -> Self {
        self.attempts = attempts;
        self
    }

    /// Tag the failure class (one of [`failure_class`]) the worker derived
    /// from the LLM error, so the retry gate can distinguish a transient
    /// blip (retry with backoff) from a permanent failure (terminal).
    #[must_use]
    pub fn with_failure_class(mut self, class: u8) -> Self {
        self.failure_class = class;
        self
    }

    #[must_use]
    pub fn with_item_attributable_failures(mut self, failures: u8) -> Self {
        self.item_attributable_failures = failures;
        self
    }

    #[must_use]
    pub fn memory_id(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory_id_bytes)
    }
}

impl_redb_rkyv_value!(
    ExtractorPipelineAuditEntry,
    "brain_metadata::ExtractorPipelineAuditEntry"
);

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Errors produced by [`has_extracted`] / [`record_extracted`].
#[derive(thiserror::Error, Debug)]
pub enum ExtractorPipelineAuditError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("invalid apply failure receipt: {0}")]
    ApplyReceipt(#[from] AssertionSetCodecError),
}

/// Whether a failed audit `entry` is a retryable transient LLM failure.
///
/// Retryable only when the LLM tier itself failed, the failure is not
/// classified permanent, and neither retry budget is spent. A pattern or
/// classifier-only failure is never retryable: its rows already committed, so
/// re-running would duplicate. A permanent LLM failure is terminal because
/// retrying cannot help and only hides the problem.
fn is_retryable_transient(
    entry: &ExtractorPipelineAuditEntry,
    budget: TransientRetryBudget,
) -> bool {
    entry.tier_llm == tier_status::FAILED
        && entry.failure_class != failure_class::PERMANENT
        && !transient_budget_spent(entry.attempts, entry.item_attributable_failures, budget)
}

/// Probe whether `memory_id`'s extraction is **terminal** — i.e. the
/// worker should skip it on queue replay. Terminal means: it succeeded,
/// there was nothing to extract, it failed permanently / in a non-LLM tier, or
/// its transient retry budget is spent. An unspent transient LLM failure
/// returns `false` so the worker re-runs it subject to backoff. Absent row →
/// `false`.
pub fn has_extracted(
    rtxn: &ReadTransaction,
    memory_id: MemoryId,
    budget: TransientRetryBudget,
) -> Result<bool, ExtractorPipelineAuditError> {
    let table = rtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
    let Some(row) = table.get(&memory_id.to_be_bytes())? else {
        return Ok(false);
    };
    let entry = row.value();
    let terminal = match entry.status {
        pipeline_status::SUCCESS | pipeline_status::SKIPPED => true,
        _ => !is_retryable_transient(&entry, budget),
    };
    Ok(terminal)
}

/// Whether a memory queued for extraction is **due** to (re)run at `now`.
///
/// A memory with no audit row, or a non-failure / terminal row, is due
/// (the terminal case is filtered separately by [`has_extracted`] and
/// removed from the queue). An unspent retryable transient failure is due only
/// once its exponential backoff has elapsed since the last attempt. Absent row
/// → due.
pub fn extraction_retry_due(
    rtxn: &ReadTransaction,
    memory_id: MemoryId,
    now_unix_nanos: u64,
    budget: TransientRetryBudget,
) -> Result<bool, ExtractorPipelineAuditError> {
    let table = rtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
    let Some(row) = table.get(&memory_id.to_be_bytes())? else {
        return Ok(true);
    };
    let entry = row.value();
    if !is_retryable_transient(&entry, budget) {
        return Ok(true);
    }
    let due_at = entry
        .extracted_at_unix_nanos
        .saturating_add(retry_backoff_nanos(entry.attempts));
    Ok(now_unix_nanos >= due_at)
}

/// Read the full pipeline audit entry for `memory_id`, if one exists.
/// Returns the owned [`ExtractorPipelineAuditEntry`] so callers can inspect
/// per-tier status and item counts (e.g. to confirm which tiers ran and what
/// they produced). Absent row → `None`.
pub fn pipeline_audit_entry(
    rtxn: &ReadTransaction,
    memory_id: MemoryId,
) -> Result<Option<ExtractorPipelineAuditEntry>, ExtractorPipelineAuditError> {
    let table = rtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
    let entry = table.get(&memory_id.to_be_bytes())?.map(|r| r.value());
    Ok(entry)
}

/// Commit the pipeline outcome for one memory. Idempotent under
/// repeated calls (later write overwrites prior).
pub fn record_extracted(
    wtxn: &WriteTransaction,
    entry: &ExtractorPipelineAuditEntry,
) -> Result<(), ExtractorPipelineAuditError> {
    let mut t = wtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
    t.insert(&entry.memory_id_bytes, entry)?;
    Ok(())
}

/// One exact-space identity owns at most one apply retry record.
const EXTRACTOR_APPLY_ATTEMPTS_TABLE: TableDefinition<'static, [u8; 36], ApplyAttempts> =
    TableDefinition::new("extractor_apply_attempts");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApplyAttemptKey([u8; 36]);

impl ApplyAttemptKey {
    pub fn new(namespace: NamespaceId, space: SpaceId, memory: MemoryId) -> Self {
        let mut key = [0; 36];
        key[..4].copy_from_slice(&namespace.raw().to_be_bytes());
        key[4..20].copy_from_slice(space.0.as_bytes());
        key[20..].copy_from_slice(&memory.to_be_bytes());
        Self(key)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApplyAttemptScope {
    key: ApplyAttemptKey,
    fence: ApplyAttemptFence,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
struct ApplyAttemptFence {
    generation: u64,
    source_revision: u64,
    schema: [u8; 32],
}

impl ApplyAttemptScope {
    pub fn new(namespace: NamespaceId, space: SpaceId, attempt: &DerivationAttemptContext) -> Self {
        Self {
            key: ApplyAttemptKey::new(namespace, space, attempt.key().memory_id()),
            fence: ApplyAttemptFence {
                generation: attempt.key().generation().get(),
                source_revision: attempt.source_revision(),
                schema: *attempt.schema_generation_id().as_bytes(),
            },
        }
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug)]
pub struct ApplyAttempts {
    fence: ApplyAttemptFence,
    attempts: u32,
    failed_at_unix_nanos: u64,
    state: ApplyAttemptState,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug)]
enum ApplyAttemptState {
    Retrying,
    Abandoning { receipt: Vec<u8> },
}

impl_redb_rkyv_value!(ApplyAttempts, "brain_metadata::ApplyAttempts");

impl ApplyAttempts {
    pub fn attempts(&self) -> u32 {
        self.attempts
    }

    pub fn failed_at_unix_nanos(&self) -> u64 {
        self.failed_at_unix_nanos
    }

    pub fn matches(&self, scope: ApplyAttemptScope) -> bool {
        self.fence == scope.fence
    }

    pub fn abandonment(&self) -> Result<Option<DerivationReceipt>, ExtractorPipelineAuditError> {
        match &self.state {
            ApplyAttemptState::Retrying => Ok(None),
            ApplyAttemptState::Abandoning { receipt } => {
                Ok(Some(decode_failed_derivation_receipt(
                    receipt,
                    crate::space_derivation::ASSERTION_LIMITS,
                )?))
            }
        }
    }
}

/// Read the current row by identity, including rows left by a superseded fence.
pub fn apply_attempts(
    rtxn: &ReadTransaction,
    key: ApplyAttemptKey,
) -> Result<Option<ApplyAttempts>, ExtractorPipelineAuditError> {
    let table = match rtxn.open_table(EXTRACTOR_APPLY_ATTEMPTS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let row = table.get(key.0)?.map(|row| row.value());
    Ok(row)
}

/// Charge a failed apply against its current source and schema.
pub fn record_apply_failure(
    wtxn: &WriteTransaction,
    scope: ApplyAttemptScope,
    receipt: &DerivationReceipt,
    now: u64,
    max: u32,
    terminal: bool,
) -> Result<(u32, bool), ExtractorPipelineAuditError> {
    let mut table = wtxn.open_table(EXTRACTOR_APPLY_ATTEMPTS_TABLE)?;
    let attempts = table
        .get(scope.key.0)?
        .map(|row| row.value())
        .filter(|row| row.matches(scope))
        .map_or(1, |row| row.attempts.saturating_add(1));
    let abandon = terminal || attempts >= max;
    let state = if abandon {
        ApplyAttemptState::Abandoning {
            receipt: encode_failed_derivation_receipt(
                receipt,
                crate::space_derivation::ASSERTION_LIMITS,
            )?,
        }
    } else {
        ApplyAttemptState::Retrying
    };
    table.insert(
        scope.key.0,
        &ApplyAttempts {
            fence: scope.fence,
            attempts,
            failed_at_unix_nanos: now,
            state,
        },
    )?;
    Ok((attempts, abandon))
}

/// Remove the retry records for settled identities in the caller's transaction.
pub fn clear_apply_attempts(
    wtxn: &WriteTransaction,
    keys: impl IntoIterator<Item = ApplyAttemptKey>,
) -> Result<(), ExtractorPipelineAuditError> {
    let mut table = wtxn.open_table(EXTRACTOR_APPLY_ATTEMPTS_TABLE)?;
    for key in keys {
        table.remove(key.0)?;
    }
    Ok(())
}

/// Total number of pipeline audit rows present in the shard.
///
/// No production call site: nothing reports this count.
pub fn audit_count(rtxn: &ReadTransaction) -> Result<u64, ExtractorPipelineAuditError> {
    let table = rtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
    Ok(table.len()?)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::MetadataDb;
    use tempfile::TempDir;

    fn db(dir: &TempDir) -> MetadataDb {
        MetadataDb::open(dir.path().join("metadata.redb")).expect("open")
    }

    fn scope(space: u8) -> ApplyAttemptScope {
        ApplyAttemptScope {
            key: ApplyAttemptKey::new(
                NamespaceId::from(7),
                SpaceId::from([space; 16]),
                MemoryId::pack(7, 1, 1),
            ),
            fence: ApplyAttemptFence {
                generation: 1,
                source_revision: 1,
                schema: [0; 32],
            },
        }
    }

    fn charge(db: &MetadataDb, scope: ApplyAttemptScope, max: u32) -> (u32, bool) {
        use brain_core::nodes::assertion_derivation::{DetectFailure, StageState};

        let receipt = DerivationReceipt::new(
            StageState::Failed(DetectFailure::Deadline),
            StageState::NotRun,
            StageState::NotRun,
        )
        .unwrap();
        let txn = db.write_txn().unwrap();
        let verdict = record_apply_failure(&txn, scope, &receipt, 42, max, false).unwrap();
        txn.commit().unwrap();
        verdict
    }

    #[test]
    fn apply_attempts_are_counted_per_space() {
        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let first = scope(1);
        let second = scope(2);
        assert_eq!(charge(&db, first, 2), (1, false));
        assert_eq!(charge(&db, second, 2), (1, false));
        assert_eq!(charge(&db, first, 2), (2, true));
        let txn = db.read_txn().unwrap();
        let abandoned = apply_attempts(&txn, first.key).unwrap().unwrap();
        let retrying = apply_attempts(&txn, second.key).unwrap().unwrap();
        assert_eq!(abandoned.attempts(), 2);
        assert!(abandoned.abandonment().unwrap().is_some());
        assert_eq!(retrying.attempts(), 1);
        assert!(retrying.abandonment().unwrap().is_none());
    }

    #[test]
    fn a_new_source_revision_restarts_the_count() {
        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let old = scope(1);
        assert_eq!(charge(&db, old, 2), (1, false));
        assert_eq!(charge(&db, old, 2), (2, true));
        let mut new = old;
        new.fence.source_revision += 1;
        assert_eq!(charge(&db, new, 2), (1, false));
        let txn = db.read_txn().unwrap();
        let row = apply_attempts(&txn, new.key).unwrap().unwrap();
        assert!(row.matches(new));
        assert!(row.abandonment().unwrap().is_none());
        assert_eq!(row.failed_at_unix_nanos(), 42);
    }

    #[test]
    fn cleared_attempts_read_as_absent() {
        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let settled = [scope(1), scope(2)];
        let pending = scope(3);
        for scope in settled.into_iter().chain([pending]) {
            assert_eq!(charge(&db, scope, 1), (1, true));
        }
        let txn = db.write_txn().unwrap();
        clear_apply_attempts(&txn, settled.map(|scope| scope.key)).unwrap();
        txn.commit().unwrap();
        let txn = db.read_txn().unwrap();
        for scope in settled {
            assert!(apply_attempts(&txn, scope.key).unwrap().is_none());
        }
        assert!(apply_attempts(&txn, pending.key).unwrap().is_some());
    }

    fn make_entry(memory_id: MemoryId) -> ExtractorPipelineAuditEntry {
        ExtractorPipelineAuditEntry::new(
            memory_id,
            1_700_000_000_000_000_000,
            pipeline_status::SUCCESS,
            String::new(),
            tier_status::RAN,
            tier_status::ABSENT,
            tier_status::ABSENT,
            ExtractorItemCounts {
                entities: 2,
                statements: 1,
                relations: 0,
                mention_edges: 2,
                dropped: 0,
                contradictions: 0,
                entities_undeclared: 0,
                had_active_schema: false,
            },
            0,
        )
    }

    #[test]
    fn has_extracted_returns_false_on_empty_db() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let rtxn = d.read_txn().unwrap();
        let id = MemoryId::pack(0, 1, 1);
        assert!(!has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap());
    }

    #[test]
    fn record_then_has_extracted_returns_true() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let id = MemoryId::pack(0, 42, 1);
        let entry = make_entry(id);
        {
            let wtxn = d.write_txn().unwrap();
            record_extracted(&wtxn, &entry).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = d.read_txn().unwrap();
        assert!(has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap());
        // A different id is still untouched.
        assert!(!has_extracted(
            &rtxn,
            MemoryId::pack(0, 43, 1),
            TransientRetryBudget::default()
        )
        .unwrap());
    }

    /// A transient LLM-tier failure stays retryable while its bounded budgets
    /// remain, so a passing provider outage has time to recover, and backoff
    /// rate-limits attempts. A permanent LLM failure (bad key / no balance), a
    /// spent transient budget, and a non-LLM failure are terminal.
    #[test]
    fn transient_llm_failure_retries_with_backoff_permanent_is_terminal() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let id = MemoryId::pack(0, 100, 1);
        let base = 1_700_000_000_000_000_000u64;

        let llm_fail = |attempts: u8, class: u8, attributable: u8| {
            ExtractorPipelineAuditEntry::new(
                id,
                base,
                pipeline_status::PARTIAL_FAILURE,
                "provider request timed out".into(),
                tier_status::RAN,    // pattern ran
                tier_status::RAN,    // classifier ran
                tier_status::FAILED, // llm failed
                ExtractorItemCounts::zero(),
                0,
            )
            .with_attempts(attempts)
            .with_failure_class(class)
            .with_item_attributable_failures(attributable)
        };
        let put = |entry: &ExtractorPipelineAuditEntry| {
            let wtxn = d.write_txn().unwrap();
            record_extracted(&wtxn, entry).unwrap();
            wtxn.commit().unwrap();
        };

        // Transient remains retryable while neither bound is spent.
        put(&llm_fail(7, failure_class::TRANSIENT, 0));
        {
            let rtxn = d.read_txn().unwrap();
            assert!(!has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap());
            // Not due immediately after the attempt (backoff in effect)…
            assert!(
                !extraction_retry_due(&rtxn, id, base + 1, TransientRetryBudget::default())
                    .unwrap()
            );
            // …but due once the backoff window elapses.
            let due_at = base + retry_backoff_nanos(7);
            assert!(
                extraction_retry_due(&rtxn, id, due_at, TransientRetryBudget::default()).unwrap()
            );
        }

        put(&llm_fail(
            TransientRetryBudget::default().max_attempts - 1,
            failure_class::TRANSIENT,
            TransientRetryBudget::default().max_item_attributable_failures - 1,
        ));
        {
            let rtxn = d.read_txn().unwrap();
            assert!(
                !has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap(),
                "attempts and attributable failures below both bounds remain retryable"
            );
        }

        put(&llm_fail(
            5,
            failure_class::TRANSIENT,
            TransientRetryBudget::default().max_item_attributable_failures,
        ));
        {
            let rtxn = d.read_txn().unwrap();
            assert!(
                has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap(),
                "the attributable-failure bound makes the row terminal"
            );
            assert!(
                extraction_retry_due(&rtxn, id, base + 1, TransientRetryBudget::default()).unwrap(),
                "a terminal attributable-failure row reports due for queue removal"
            );
        }

        put(&llm_fail(
            TransientRetryBudget::default().max_attempts,
            failure_class::TRANSIENT,
            0,
        ));
        {
            let rtxn = d.read_txn().unwrap();
            assert!(
                has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap(),
                "the absolute attempt bound ends an outage with no attributable failures"
            );
        }

        // Unclassified LLM failure is treated as transient (retryable).
        put(&llm_fail(1, failure_class::UNCLASSIFIED, 0));
        {
            let rtxn = d.read_txn().unwrap();
            assert!(!has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap());
        }

        // Permanent → terminal immediately (no retry loop).
        put(&llm_fail(1, failure_class::PERMANENT, 0));
        {
            let rtxn = d.read_txn().unwrap();
            assert!(has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap());
            // Terminal rows report "due" (the queue removes them separately).
            assert!(
                extraction_retry_due(&rtxn, id, base + 1, TransientRetryBudget::default()).unwrap()
            );
        }

        // A non-LLM failure (classifier failed, llm ok) is terminal — its
        // statements committed; a retry would duplicate.
        let classifier_fail = ExtractorPipelineAuditEntry::new(
            id,
            base,
            pipeline_status::PARTIAL_FAILURE,
            "classifier failed".into(),
            tier_status::RAN,
            tier_status::FAILED, // classifier failed
            tier_status::RAN,    // llm ok
            ExtractorItemCounts::zero(),
            0,
        )
        .with_attempts(1);
        put(&classifier_fail);
        {
            let rtxn = d.read_txn().unwrap();
            assert!(has_extracted(&rtxn, id, TransientRetryBudget::default()).unwrap());
        }
    }

    #[test]
    fn backoff_grows_then_caps() {
        assert_eq!(retry_backoff_nanos(1), RETRY_BACKOFF_BASE_NANOS);
        assert_eq!(retry_backoff_nanos(2), RETRY_BACKOFF_BASE_NANOS * 2);
        assert_eq!(retry_backoff_nanos(3), RETRY_BACKOFF_BASE_NANOS * 4);
        // Far out, it saturates at the cap rather than overflowing.
        assert_eq!(retry_backoff_nanos(200), RETRY_BACKOFF_CAP_NANOS);
    }

    #[test]
    fn record_overwrites_prior_entry() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let id = MemoryId::pack(0, 7, 1);
        let mut first = make_entry(id);
        first.item_counts.entities = 1;
        {
            let wtxn = d.write_txn().unwrap();
            record_extracted(&wtxn, &first).unwrap();
            wtxn.commit().unwrap();
        }
        let mut second = make_entry(id);
        second.item_counts.entities = 9;
        {
            let wtxn = d.write_txn().unwrap();
            record_extracted(&wtxn, &second).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = d.read_txn().unwrap();
        let table = rtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE).unwrap();
        let got = table.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(got.item_counts.entities, 9);
    }

    #[test]
    fn audit_count_grows_with_records() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        {
            let rtxn = d.read_txn().unwrap();
            assert_eq!(audit_count(&rtxn).unwrap(), 0);
        }
        {
            let wtxn = d.write_txn().unwrap();
            record_extracted(&wtxn, &make_entry(MemoryId::pack(0, 1, 1))).unwrap();
            record_extracted(&wtxn, &make_entry(MemoryId::pack(0, 2, 1))).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = d.read_txn().unwrap();
        assert_eq!(audit_count(&rtxn).unwrap(), 2);
    }

    #[test]
    fn entry_round_trips_through_rkyv() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let id = MemoryId::pack(2, 99, 5);
        let entry = ExtractorPipelineAuditEntry::new(
            id,
            42,
            pipeline_status::PARTIAL_FAILURE,
            "LLM 5xx".into(),
            tier_status::RAN,
            tier_status::RAN,
            tier_status::FAILED,
            ExtractorItemCounts {
                entities: 4,
                statements: 2,
                relations: 1,
                mention_edges: 4,
                dropped: 0,
                contradictions: 0,
                entities_undeclared: 0,
                had_active_schema: false,
            },
            12_345,
        );
        {
            let wtxn = d.write_txn().unwrap();
            record_extracted(&wtxn, &entry).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = d.read_txn().unwrap();
        let table = rtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE).unwrap();
        let got = table.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(got, entry);
        assert_eq!(got.memory_id(), id);
    }
}
