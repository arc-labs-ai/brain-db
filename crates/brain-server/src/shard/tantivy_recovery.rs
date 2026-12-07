//! Tantivy recovery on shard startup.
//!
//! Opens the two lexical indexes of every space of every namespace and
//! rebuilds any index that needs recovery from that space's rows. The spaces of
//! a namespace are those its registry holds, together with the namespace's
//! reserved knowledge space.
//!
//! Before any index is recovered, the shard's space directories are swept for
//! derived indexes of spaces that no longer exist (see `derived_sweep`).

use std::borrow::Cow;

use brain_core::{NamespaceId, SpaceId};
use brain_index::{IndexStatus, SpaceAddress, TantivyRebuildReason};
use brain_ops::index::text_indexer::{RebuildError, RebuildReport};
use thiserror::Error;

use super::derived_sweep::{self, SweepError, SweepNamespace, SweepSummary};

#[derive(Debug, Error)]
pub enum RecoveryError {
    #[error("tantivy open: {0}")]
    Open(#[from] brain_index::LexicalOpenError),
    #[error("memory_text rebuild: {0}")]
    MemoryRebuild(#[source] RebuildError),
    #[error("statements rebuild: {0}")]
    StatementsRebuild(#[source] RebuildError),
    /// Not every namespace's store could be opened. Recovery must publish an
    /// index for every space on the shard, so one unopenable store is a
    /// refusal rather than a namespace quietly left with no index.
    #[error("namespace stores: {0}")]
    Stores(String),
    /// A namespace's space registry could not be read, so its spaces are
    /// unknown and none of their indexes can be recovered.
    #[error("space registry of namespace {namespace}: {detail}")]
    Spaces { namespace: u32, detail: String },
    /// The sweep of orphaned derived indexes could not judge a namespace's
    /// space directories.
    #[error("derived index sweep: {0}")]
    Sweep(#[from] SweepError),
}

/// Startup outcome for one lexical index of a space.
enum LexicalIndexOutcome {
    /// The index opened as-is.
    Ready,
    /// The directory was absent and the space held no rows, so an empty index was created.
    Initialised,
    /// The index was rebuilt from stored rows for the given reason, including a missing
    /// directory when the space holds rows.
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
    space: SpaceAddress,
    reason: TantivyRebuildReason,
    report: RebuildReport,
}

/// Shard startup outcomes counted per lexical index, with two indexes per
/// space (memory text and statement text).
pub struct RecoverySummary {
    namespaces: usize,
    spaces: usize,
    ready: usize,
    initialised: usize,
    rebuilt: Vec<RebuiltIndex>,
    sweep: SweepSummary,
}

impl RecoverySummary {
    fn new(namespaces: usize, sweep: SweepSummary) -> Self {
        Self {
            namespaces,
            spaces: 0,
            ready: 0,
            initialised: 0,
            rebuilt: Vec::new(),
            sweep,
        }
    }

    fn record(&mut self, space: SpaceAddress, outcome: LexicalIndexOutcome) {
        match outcome {
            LexicalIndexOutcome::Ready => self.ready += 1,
            LexicalIndexOutcome::Initialised => self.initialised += 1,
            LexicalIndexOutcome::Rebuilt { reason, report } => self.rebuilt.push(RebuiltIndex {
                space,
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

    /// Emits the shard's derived index sweep summary, one WARN per rebuilt
    /// index, then one DEBUG line for the shard.
    pub fn log(&self) {
        self.sweep.log();
        for rebuilt in &self.rebuilt {
            tracing::warn!(
                target: "brain_server::shard",
                namespace = rebuilt.space.namespace().raw(),
                space = %rebuilt.space.space().0,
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
            spaces = self.spaces,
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

/// Sweeps orphaned derived indexes, then recovers both lexical indexes of
/// every space of every namespace supplied. Callers must supply every
/// namespace on the shard with its metadata store, opened from its namespace
/// directory.
///
/// An index is opened only to learn its status and is not kept resident: the
/// registry opens a space's indexes when the space is next read or written,
/// so a shard with many spaces holds open only the spaces in use.
pub fn recover_tantivy_on_open(
    indexes: &brain_index::LexicalIndexes,
    dirs: &dyn brain_index::LexicalDirs,
    namespaces: &[(NamespaceId, &brain_metadata::MetadataDb)],
) -> Result<RecoverySummary, RecoveryError> {
    let settled = namespaces
        .iter()
        .map(|&(namespace, store)| namespace_spaces(namespace, store))
        .collect::<Result<Vec<_>, _>>()?;
    let targets: Vec<SweepNamespace<'_>> = namespaces
        .iter()
        .zip(&settled)
        .map(|(&(namespace, store), spaces)| SweepNamespace::new(namespace, store, spaces))
        .collect();
    let sweep = derived_sweep::sweep(dirs, &targets)?;
    let mut summary = RecoverySummary::new(namespaces.len(), sweep);
    for (&(namespace, store), spaces) in namespaces.iter().zip(settled) {
        for space in spaces {
            summary.spaces += 1;
            recover_space(
                indexes,
                dirs,
                SpaceAddress::new(namespace, space),
                store,
                &mut summary,
            )?;
        }
    }
    Ok(summary)
}

/// The spaces of `namespace` whose lexical indexes recovery settles: every
/// space its registry holds and its reserved knowledge space, each once.
pub fn namespace_spaces(
    namespace: NamespaceId,
    store: &brain_metadata::MetadataDb,
) -> Result<Vec<SpaceId>, RecoveryError> {
    let refused = |detail: String| RecoveryError::Spaces {
        namespace: namespace.raw(),
        detail,
    };
    let rtxn = store.read_txn().map_err(|e| refused(e.to_string()))?;
    let registered = brain_metadata::space_list(&rtxn, namespace.raw(), 0)
        .map_err(|e| refused(e.to_string()))?;
    let knowledge = SpaceId::from(brain_metadata::knowledge_space(namespace.raw()));
    let mut spaces = vec![knowledge];
    spaces.extend(
        registered
            .into_iter()
            .map(|entry| SpaceId::from(entry.space_id))
            .filter(|space| *space != knowledge),
    );
    Ok(spaces)
}

fn recover_space(
    indexes: &brain_index::LexicalIndexes,
    dirs: &dyn brain_index::LexicalDirs,
    space: SpaceAddress,
    store: &brain_metadata::MetadataDb,
    summary: &mut RecoverySummary,
) -> Result<(), RecoveryError> {
    let startup = brain_index::SpaceLexical::open(dirs, space)?;
    let memory_status = startup.memory_status;
    let statements_status = startup.statements_status;
    drop(startup.lexical);
    indexes.release(space);

    let memory = LexicalIndexOutcome::recover(memory_status, || {
        brain_ops::index::text_indexer::rebuild_memory_text(dirs, space, store)
            .map_err(RecoveryError::MemoryRebuild)
    })?;
    let statements = LexicalIndexOutcome::recover(statements_status, || {
        brain_ops::index::text_indexer::rebuild_statements(dirs, space, store)
            .map_err(RecoveryError::StatementsRebuild)
    })?;
    summary.record(space, memory);
    summary.record(space, statements);
    Ok(())
}

#[cfg(test)]
mod tests;
