//! Source-time recency boost.
//!
//! A soft, additive ranking signal that nudges more-recent memories up
//! the fused list. It is the one post-fusion scoring term: it folds the
//! `temporal` per-retriever weight into `fused_score` *after* the filter
//! chain and *before* rerank, so a fresh memory both enters the rerank
//! window and carries its recency into the rerank blend.
//!
//! - **Additive, at RRF scale.** A single top-rank retriever contributes
//!   `w / (k + 1)` to `fused_score` (≈ 0.0164 at the default `k = 60`).
//!   The recency term is `temporal_weight · (1 / (k + 1)) · decay`, so a
//!   brand-new memory at the default `temporal_weight = 0.5` earns at
//!   most half of one top-rank vote: it breaks ties and cannot override
//!   relevance. The term is sized in RRF units, so under the
//!   score-normalising fusion methods it is a smaller nudge still.
//! - **Exponential decay on source time.** Age runs from the start of
//!   the `created_at` precision interval to the reference instant. A memory
//!   one half-life old gets half the freshness boost. A future source
//!   time gets full freshness. An absent or incomparable clock contributes
//!   no boost.
//! - **Gated on a temporal signal.** The executor applies the boost only
//!   when the query carries an `as_of` anchor, an explicit time filter,
//!   or cue text matching the router's temporal regex. A query with none
//!   of those three is ranked without any recency term, so timeless
//!   facts are never penalised for being old.
//!
//! Memory hits only. Statements and relations carry their own
//! bi-temporal validity, which the filter chain enforces, and are left
//! untouched here.

use brain_core::time::TimePoint;
use brain_index::RankedItemId;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::memory_payload::MemoryPayloadError;
use brain_metadata::MetadataDb;
use redb::ReadableTable;

use crate::retrieval::filters::{read_created_at, source_time_interval};
use crate::retrieval::fusion::{sort_by_fused_score, FusedItem};

/// Half-life of the recency boost, in days. A memory whose source time is
/// one half-life in the past receives half the freshness boost a
/// just-now memory would. "Recent" is therefore scaled to
/// weeks-to-months: the decay is negligible across a conversation and
/// year-old memories no longer compete on recency.
pub const RECENCY_HALF_LIFE_DAYS: f64 = 90.0;

const NANOS_PER_DAY: f64 = 86_400.0 * 1_000_000_000.0;

#[derive(Debug, thiserror::Error)]
pub enum RecencyError {
    #[error("metadata: {0}")]
    Metadata(String),
    #[error("source context read: {0}")]
    SourceContext(#[from] MemoryPayloadError),
}

/// Fold the source-time recency boost into `items` in place, then re-sort
/// by `fused_score`.
///
/// `reference_time_unix_nanos` is the "now" the decay is measured
/// against — the query's `as_of` anchor when set, otherwise wall-clock
/// now. `temporal_weight` is the `temporal` field of the active
/// [`crate::retrieval::router::PerRetrieverWeights`] — the only thing
/// that reads it; `k` is the RRF smoothing constant the fusion stage
/// actually used, which keeps the boost on the same scale as the
/// retriever contributions. A non-positive weight or an empty list is a
/// no-op.
pub fn apply_recency_boost(
    items: &mut [FusedItem],
    metadata: &MetadataDb,
    reference_time_unix_nanos: u64,
    temporal_weight: f32,
    k: u32,
) -> Result<(), RecencyError> {
    if temporal_weight <= 0.0 || items.is_empty() {
        return Ok(());
    }

    let rtxn = metadata
        .read_txn()
        .map_err(|e| RecencyError::Metadata(format!("read_txn: {e}")))?;
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| RecencyError::Metadata(format!("open MEMORIES_TABLE: {e}")))?;

    // One top-rank retriever vote, the natural unit for an RRF-scale
    // additive term.
    let unit = 1.0_f64 / (f64::from(k) + 1.0);
    let weight = f64::from(temporal_weight);
    let half_life_nanos = RECENCY_HALF_LIFE_DAYS * NANOS_PER_DAY;
    let reference = i128::from(reference_time_unix_nanos);
    let keys = metadata.subject_keys();

    for item in items.iter_mut() {
        let RankedItemId::Memory(id) = item.id else {
            continue;
        };
        let row = table
            .get(&id.raw().to_be_bytes())
            .map_err(|e| RecencyError::Metadata(format!("memory get: {e}")))?
            .map(|g| g.value());
        let Some(row) = row else { continue };

        let Some(TimePoint::Instant(start)) = read_created_at(&rtxn, &row, keys)?
            .as_ref()
            .and_then(source_time_interval)
            .and_then(|interval| interval.start().point())
        else {
            continue;
        };
        let age_nanos = reference.saturating_sub(start).max(0) as f64;
        let decay = 0.5_f64.powf(age_nanos / half_life_nanos);
        item.fused_score += weight * unit * decay;
    }

    sort_by_fused_score(items);
    Ok(())
}

#[cfg(test)]
#[path = "recency_tests.rs"]
mod tests;
