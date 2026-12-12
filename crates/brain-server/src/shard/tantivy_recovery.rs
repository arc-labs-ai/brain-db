//! Tantivy recovery on shard startup.
//!
//! Opens the two lexical indexes of every space of every namespace and
//! rebuilds any index that needs recovery from that space's rows. The spaces of
//! a namespace are those its registry holds, together with the namespace's
//! reserved knowledge space.
//!
//! Before any index of a namespace is recovered, that namespace's space
//! directories are swept for derived indexes of spaces that no longer exist
//! (see `derived_sweep`).

use std::borrow::Cow;

use brain_core::{NamespaceId, SpaceId};
use brain_index::{IndexStatus, SpaceAddress, TantivyRebuildReason};
use brain_ops::index::text_indexer::{RebuildError, RebuildReport};
use thiserror::Error;

use super::derived_sweep::{SweepError, SweepNamespace, SweepSummary};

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
        TantivyRebuildReason::SchemaMismatch => "index schema differs from its scope".into(),
        TantivyRebuildReason::LexicalLanguageMismatch { .. } => "stemming language changed".into(),
        TantivyRebuildReason::PayloadCorrupt(_) => "index metadata is corrupt".into(),
    }
}

/// Lexical recovery of one shard, fed one namespace at a time, so the caller
/// holds one namespace store open at a time. Each namespace is swept for
/// orphaned derived indexes, then both lexical indexes of each of its spaces
/// are recovered. The caller must feed every namespace on the shard before
/// `finish`.
pub struct LexicalRecovery<'a> {
    indexes: &'a brain_index::LexicalIndexes,
    dirs: &'a dyn brain_index::LexicalDirs,
    summary: RecoverySummary,
}

impl<'a> LexicalRecovery<'a> {
    pub fn new(
        indexes: &'a brain_index::LexicalIndexes,
        dirs: &'a dyn brain_index::LexicalDirs,
    ) -> Self {
        Self {
            indexes,
            dirs,
            summary: RecoverySummary::new(0, SweepSummary::default()),
        }
    }

    pub fn recover_namespace(
        &mut self,
        namespace: NamespaceId,
        store: &brain_metadata::MetadataDb,
    ) -> Result<(), RecoveryError> {
        let spaces = namespace_spaces(namespace, store)?;
        self.summary
            .sweep
            .sweep(self.dirs, &SweepNamespace::new(namespace, store, &spaces))?;
        self.summary.namespaces += 1;
        for space in spaces {
            self.summary.spaces += 1;
            recover_space(
                self.indexes,
                self.dirs,
                SpaceAddress::new(namespace, space),
                store,
                &mut self.summary,
            )?;
        }
        Ok(())
    }

    pub fn finish(self) -> RecoverySummary {
        self.summary
    }
}

/// Recovers the namespaces given, whose stores the caller already holds.
pub fn recover_tantivy_on_open(
    indexes: &brain_index::LexicalIndexes,
    dirs: &dyn brain_index::LexicalDirs,
    namespaces: &[(NamespaceId, &brain_metadata::MetadataDb)],
) -> Result<RecoverySummary, RecoveryError> {
    let mut recovery = LexicalRecovery::new(indexes, dirs);
    for &(namespace, store) in namespaces {
        recovery.recover_namespace(namespace, store)?;
    }
    Ok(recovery.finish())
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
