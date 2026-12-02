//! Tantivy recovery on shard startup.
//!
//! Opens each namespace's two lexical indexes and rebuilds any index that
//! needs recovery from that namespace's rows.

use std::borrow::Cow;

use brain_core::NamespaceId;
use brain_index::{IndexStatus, TantivyRebuildReason};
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

/// Startup outcome for one lexical index in a namespace.
enum LexicalIndexOutcome {
    /// The index opened as-is.
    Ready,
    /// The directory was absent and the namespace held no rows, so an empty index was created.
    Initialised,
    /// The index was rebuilt from stored rows for the given reason, including a missing
    /// directory when the namespace holds rows.
    Rebuilt {
        reason: TantivyRebuildReason,
        report: RebuildReport,
    },
}

impl LexicalIndexOutcome {
    fn recover(
        status: IndexStatus,
        rebuild: impl FnOnce() -> Result<RebuildReport, RecoveryError>,
    ) -> Result<Self, RecoveryError> {
        match status {
            IndexStatus::Ready => Ok(Self::Ready),
            IndexStatus::NeedsRebuild { reason } => {
                let report = rebuild()?;
                if matches!(reason, TantivyRebuildReason::FreshDirectory)
                    && report.rows_processed == 0
                {
                    Ok(Self::Initialised)
                } else {
                    Ok(Self::Rebuilt { reason, report })
                }
            }
        }
    }
}

struct RebuiltIndex {
    namespace: NamespaceId,
    reason: TantivyRebuildReason,
    report: RebuildReport,
}

/// Shard startup outcomes counted per lexical index, with two indexes per
/// namespace (memory text and statement text).
pub struct RecoverySummary {
    namespaces: usize,
    ready: usize,
    initialised: usize,
    rebuilt: Vec<RebuiltIndex>,
}

impl RecoverySummary {
    fn new(namespaces: usize) -> Self {
        Self {
            namespaces,
            ready: 0,
            initialised: 0,
            rebuilt: Vec::new(),
        }
    }

    fn record(&mut self, namespace: NamespaceId, outcome: LexicalIndexOutcome) {
        match outcome {
            LexicalIndexOutcome::Ready => self.ready += 1,
            LexicalIndexOutcome::Initialised => self.initialised += 1,
            LexicalIndexOutcome::Rebuilt { reason, report } => self.rebuilt.push(RebuiltIndex {
                namespace,
                reason,
                report,
            }),
        }
    }

    pub fn index_count(&self) -> usize {
        self.ready + self.initialised_count() + self.rebuilt_count()
    }

    pub fn initialised_count(&self) -> usize {
        self.initialised
    }

    pub fn rebuilt_count(&self) -> usize {
        self.rebuilt.len()
    }

    /// Emits one WARN per rebuilt index, then one DEBUG line for the shard.
    pub fn log(&self) {
        for rebuilt in &self.rebuilt {
            tracing::warn!(
                target: "brain_server::shard",
                namespace = rebuilt.namespace.raw(),
                scope = ?rebuilt.report.scope,
                reason = %reason_text(&rebuilt.reason),
                rows = rebuilt.report.rows_processed,
                duration_ms = rebuilt.report.duration.as_millis() as u64,
                "lexical index rebuilt",
            );
        }
        tracing::debug!(
            target: "brain_server::shard",
            namespaces = self.namespaces,
            ready = self.ready,
            initialised = self.initialised_count(),
            rebuilt = self.rebuilt_count(),
            "lexical indexes ready",
        );
    }
}

fn reason_text(reason: &TantivyRebuildReason) -> Cow<'static, str> {
    match reason {
        TantivyRebuildReason::FreshDirectory => "index directory was missing".into(),
        TantivyRebuildReason::OpenFailed(error) => {
            format!("index could not be opened: {error}").into()
        }
        TantivyRebuildReason::IndexedFormMismatch { .. } => "indexed form changed".into(),
        TantivyRebuildReason::LexicalLanguageMismatch { .. } => "stemming language changed".into(),
        TantivyRebuildReason::PayloadCorrupt(_) => "index metadata is corrupt".into(),
    }
}

/// Publishes both lexical indexes for every namespace supplied. Callers must
/// supply every namespace on the shard with its metadata store.
pub fn recover_tantivy_on_open(
    indexes: &brain_index::LexicalIndexes,
    dirs: &dyn brain_index::LexicalDirs,
    namespaces: &[(NamespaceId, &brain_metadata::MetadataDb)],
) -> Result<RecoverySummary, RecoveryError> {
    let mut summary = RecoverySummary::new(namespaces.len());
    for &(namespace, store) in namespaces {
        let startup = brain_index::NamespaceLexical::open(dirs, namespace)?;
        if matches!(startup.memory_status, IndexStatus::Ready)
            && matches!(startup.statements_status, IndexStatus::Ready)
        {
            indexes.replace(startup.lexical);
            summary.record(namespace, LexicalIndexOutcome::Ready);
            summary.record(namespace, LexicalIndexOutcome::Ready);
            continue;
        }

        drop(startup.lexical);
        indexes.release(namespace);

        let memory = LexicalIndexOutcome::recover(startup.memory_status, || {
            brain_ops::index::text_indexer::rebuild_memory_text(dirs, namespace, store)
                .map_err(RecoveryError::MemoryRebuild)
        })?;
        let statements = LexicalIndexOutcome::recover(startup.statements_status, || {
            brain_ops::index::text_indexer::rebuild_statements(dirs, namespace, store)
                .map_err(RecoveryError::StatementsRebuild)
        })?;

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
        summary.record(namespace, memory);
        summary.record(namespace, statements);
    }
    Ok(summary)
}

#[cfg(test)]
mod tests;
