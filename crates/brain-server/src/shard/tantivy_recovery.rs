//! Tantivy recovery on shard startup.
//!
//! Opens each space's two lexical indexes, rebuilds any that report
//! `NeedsRebuild`, and publishes the result into the shard's registry. A
//! space's index is derived from that space's own rows, so a fresh directory
//! means "rebuild me from this store" rather than "this space has no
//! documents" — which is why a cold start rebuilds every space once and a
//! space holding no rows costs an empty, stamped index.

use brain_index::{IndexStatus, LexicalKey, LexicalScope};
use brain_ops::index::text_indexer::{RebuildError, RebuildReport};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RecoveryError {
    #[error("tantivy open: {0}")]
    Open(#[from] brain_index::LexicalOpenError),
    #[error("memory_text rebuild: {0}")]
    MemoryRebuild(#[source] RebuildError),
    #[error("statements rebuild: {0}")]
    StatementsRebuild(#[source] RebuildError),
    /// Not every space's store could be opened. Recovery must publish an
    /// index for every space on the shard, so one unopenable store is a
    /// refusal rather than a space quietly left with no index.
    #[error("namespace stores: {0}")]
    Stores(String),
}

/// One space and the store its rows live in.
pub type SpaceRows<'a> = (LexicalKey, &'a brain_metadata::MetadataDb);

/// `spaces` is every space on the shard with its store. Complete or refused: a
/// space left out of the list is a space whose index is never published, so
/// its reads answer from nothing.
pub fn recover_tantivy_on_open(
    indexes: &brain_index::LexicalIndexes,
    dirs: &dyn brain_index::LexicalDirs,
    spaces: &[SpaceRows<'_>],
) -> Result<(), RecoveryError> {
    for &(key, store) in spaces {
        let startup = brain_index::SpaceLexical::open(dirs, key)?;
        let memory_needs_rebuild =
            matches!(&startup.memory_status, IndexStatus::NeedsRebuild { .. });
        let statements_needs_rebuild =
            matches!(&startup.statements_status, IndexStatus::NeedsRebuild { .. });

        if !memory_needs_rebuild && !statements_needs_rebuild {
            indexes.replace(startup.lexical);
            continue;
        }

        if memory_needs_rebuild {
            log_reason(key, LexicalScope::MemoryText, &startup.memory_status);
        }
        if statements_needs_rebuild {
            log_reason(key, LexicalScope::StatementText, &startup.statements_status);
        }
        drop(startup);
        indexes.release(key);

        if memory_needs_rebuild {
            let report = brain_ops::index::text_indexer::rebuild_memory_text(dirs, key, store)
                .map_err(RecoveryError::MemoryRebuild)?;
            log_report(key, &report);
        }
        if statements_needs_rebuild {
            let report = brain_ops::index::text_indexer::rebuild_statements(dirs, key, store)
                .map_err(RecoveryError::StatementsRebuild)?;
            log_report(key, &report);
        }

        let fresh = indexes.open_with_status(key)?;
        debug_assert!(
            matches!(fresh.memory_status, IndexStatus::Ready),
            "space {key:?} memory_text still NeedsRebuild after rebuild: {:?}",
            fresh.memory_status,
        );
        debug_assert!(
            matches!(fresh.statements_status, IndexStatus::Ready),
            "space {key:?} statements still NeedsRebuild after rebuild: {:?}",
            fresh.statements_status,
        );
    }
    Ok(())
}

fn log_reason(key: LexicalKey, scope: LexicalScope, status: &IndexStatus) {
    if let IndexStatus::NeedsRebuild { reason } = status {
        tracing::warn!(
            target: "brain_server::shard",
            namespace = key.namespace.raw(),
            space_ord = key.space_ord,
            ?scope,
            ?reason,
            "tantivy rebuild scheduled at shard startup",
        );
    }
}

fn log_report(key: LexicalKey, report: &RebuildReport) {
    tracing::info!(
        target: "brain_server::shard",
        namespace = key.namespace.raw(),
        space_ord = key.space_ord,
        scope = ?report.scope,
        rows = report.rows_processed,
        duration_ms = report.duration.as_millis() as u64,
        "tantivy rebuild complete",
    );
}

#[cfg(test)]
mod tests;
