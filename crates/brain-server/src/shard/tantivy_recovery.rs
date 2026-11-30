//! Tantivy recovery on shard startup.
//!
//! Opens each namespace's two lexical indexes, rebuilds any that report
//! `NeedsRebuild`, and publishes the result into the shard's registry. A
//! namespace's index is derived from that namespace's own rows, so a fresh
//! directory means "rebuild me from this store" rather than "this tenant has
//! no documents" — which is why a cold start rebuilds every namespace once and
//! a namespace holding no rows costs an empty, stamped index.

use brain_index::{IndexStatus, LexicalScope};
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
    /// Not every namespace's store could be opened. Recovery must publish an
    /// index for every namespace on the shard, so one unopenable store is a
    /// refusal rather than a namespace quietly left with no index.
    #[error("namespace stores: {0}")]
    Stores(String),
}

/// One namespace, its `ns.meta`, and the stores its rows live in (one per
/// space).
pub type NamespaceRows<'a> = (
    brain_core::NamespaceId,
    &'a brain_metadata::MetadataDb,
    Vec<&'a brain_metadata::MetadataDb>,
);

/// `namespaces` is every namespace on the shard with the stores its rows live
/// in. Complete or refused: a namespace left out of the list is a namespace
/// whose index is never published, so its reads answer from nothing.
pub fn recover_tantivy_on_open(
    indexes: &brain_index::LexicalIndexes,
    dirs: &dyn brain_index::LexicalDirs,
    namespaces: &[NamespaceRows<'_>],
) -> Result<(), RecoveryError> {
    for (namespace, meta, stores) in namespaces {
        let (namespace, meta) = (*namespace, *meta);
        let startup = brain_index::NamespaceLexical::open(dirs, namespace)?;
        let memory_needs_rebuild =
            matches!(&startup.memory_status, IndexStatus::NeedsRebuild { .. });
        let statements_needs_rebuild =
            matches!(&startup.statements_status, IndexStatus::NeedsRebuild { .. });

        if !memory_needs_rebuild && !statements_needs_rebuild {
            indexes.replace(startup.lexical);
            continue;
        }

        if memory_needs_rebuild {
            log_reason(namespace, LexicalScope::MemoryText, &startup.memory_status);
        }
        if statements_needs_rebuild {
            log_reason(
                namespace,
                LexicalScope::StatementText,
                &startup.statements_status,
            );
        }
        drop(startup);
        indexes.release(namespace);

        if memory_needs_rebuild {
            let report =
                brain_ops::index::text_indexer::rebuild_memory_text_from(dirs, namespace, stores)
                    .map_err(RecoveryError::MemoryRebuild)?;
            log_report(namespace, &report);
        }
        if statements_needs_rebuild {
            let report = brain_ops::index::text_indexer::rebuild_statements_from(
                dirs, namespace, meta, stores,
            )
            .map_err(RecoveryError::StatementsRebuild)?;
            log_report(namespace, &report);
        }

        let fresh = indexes.open_with_status(namespace)?;
        debug_assert!(
            matches!(fresh.memory_status, IndexStatus::Ready),
            "namespace {} memory_text still NeedsRebuild after rebuild: {:?}",
            namespace.raw(),
            fresh.memory_status,
        );
        debug_assert!(
            matches!(fresh.statements_status, IndexStatus::Ready),
            "namespace {} statements still NeedsRebuild after rebuild: {:?}",
            namespace.raw(),
            fresh.statements_status,
        );
    }
    Ok(())
}

fn log_reason(namespace: brain_core::NamespaceId, scope: LexicalScope, status: &IndexStatus) {
    if let IndexStatus::NeedsRebuild { reason } = status {
        tracing::warn!(
            target: "brain_server::shard",
            namespace = namespace.raw(),
            ?scope,
            ?reason,
            "tantivy rebuild scheduled at shard startup",
        );
    }
}

fn log_report(namespace: brain_core::NamespaceId, report: &RebuildReport) {
    tracing::info!(
        target: "brain_server::shard",
        namespace = namespace.raw(),
        scope = ?report.scope,
        rows = report.rows_processed,
        duration_ms = report.duration.as_millis() as u64,
        "tantivy rebuild complete",
    );
}

#[cfg(test)]
mod tests;
