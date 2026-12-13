//! Tantivy recovery on shard startup.
//!
//! Opens the two lexical indexes of each space and rebuilds any index that
//! needs recovery from that space's rows. Startup isolates generations that
//! require records repair and namespaces with missing or malformed generation
//! custody. A namespace's spaces are its active placements and its reserved
//! knowledge space.
//!
//! Before any index of a namespace is recovered, that namespace's space
//! directories are swept for derived indexes of spaces that no longer exist
//! (see `derived_sweep`).

use std::borrow::Cow;
use std::collections::HashSet;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::bounds::SlotStoreBounds;
use brain_core::{NamespaceId, SpaceId};
use brain_crypto::{GenerationBindingId, KeystoreError};
use brain_index::{IndexStatus, SpaceAddress, TantivyRebuildReason};
use brain_metadata::{
    select_active_space, ActiveSpaceSelectionError, MetadataDb, PlacementState,
    SelectedActiveSpace, SpacePlacements,
};
use brain_ops::index::text_indexer::{RebuildError, RebuildReport};
use brain_storage::{NamespaceCatalog, NamespacePaths, SpaceIdentity};
use thiserror::Error;

use super::derived_sweep::{SweepError, SweepNamespace, SweepSummary};
use super::keys::{KeystoreKeySources, NamespaceKeystoreError};
use super::space_operations::{CustodyCache, CustodyOpenError, NamespaceCustody};
use super::space_recovery::{StartupRecords, StartupRecordsError, StartupRecordsRecovery};

#[derive(Debug, Error)]
pub enum RecoveryError {
    #[error("tantivy open: {0}")]
    Open(#[from] brain_index::LexicalOpenError),
    #[error("memory_text rebuild: {0}")]
    MemoryRebuild(#[source] RebuildError),
    #[error("statements rebuild: {0}")]
    StatementsRebuild(#[source] RebuildError),
    #[error("statement records for {space:?}: {detail}")]
    StatementRecords { space: SpaceAddress, detail: String },
    #[error("generation custody for {space:?}: {source}")]
    CustodyOpen {
        space: SpaceAddress,
        #[source]
        source: Box<CustodyOpenError>,
    },
    #[error("statement records for {space:?}: {source}")]
    StatementRecordsOpen {
        space: SpaceAddress,
        generation: SpaceIdentity,
        #[source]
        source: Box<StartupRecordsError>,
    },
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
    repaired_statements: Vec<(SpaceAddress, RebuildReport)>,
    sweep: SweepSummary,
    custody_faults: Vec<(NamespaceId, Box<CustodyOpenError>)>,
    repair_faults: HashSet<SpaceIdentity>,
    records_repairs: HashSet<SpaceIdentity>,
}

impl RecoverySummary {
    fn new(namespaces: usize, sweep: SweepSummary) -> Self {
        Self {
            namespaces,
            spaces: 0,
            ready: 0,
            initialised: 0,
            rebuilt: Vec::new(),
            repaired_statements: Vec::new(),
            sweep,
            custody_faults: Vec::new(),
            repair_faults: HashSet::new(),
            records_repairs: HashSet::new(),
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
        self.rebuilt.len() + self.repaired_statements.len()
    }

    pub fn records_repaired_count(&self) -> usize {
        self.records_repairs.len()
    }

    pub fn into_repair_faults(self) -> HashSet<SpaceIdentity> {
        self.repair_faults
    }

    /// Emits the sweep summary, isolated custody faults, lexical rebuilds,
    /// and the shard's lexical totals.
    pub fn log(&self) {
        self.sweep.log();
        for (namespace, source) in &self.custody_faults {
            tracing::warn!(
                target: "brain_server::shard",
                namespace = namespace.raw(),
                error = %source,
                "namespace generation custody recovery failed",
            );
        }
        let rebuilt = self
            .rebuilt
            .iter()
            .map(|index| (index.space, &index.report, reason_text(&index.reason)));
        let repaired = self
            .repaired_statements
            .iter()
            .map(|(space, report)| (*space, report, "space records repaired".into()));
        for (space, report, reason) in rebuilt.chain(repaired) {
            tracing::warn!(
                target: "brain_server::shard",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                scope = ?report.scope,
                reason = %reason,
                rows = report.rows_processed,
                duration_ms = report.duration.as_millis() as u64,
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

/// Statement sources for an exclusively held namespace during recovery.
pub struct RecoveryStatements<'a> {
    catalog: &'a NamespaceCatalog,
    custody: CustodyCache,
}

impl<'a> RecoveryStatements<'a> {
    pub fn new(catalog: &'a NamespaceCatalog, keys: Option<Arc<KeystoreKeySources>>) -> Self {
        Self {
            catalog,
            custody: CustodyCache::new(keys),
        }
    }

    pub fn recover(
        &self,
        recovery: &mut LexicalRecovery<'_>,
        namespace: NamespaceId,
        control: &MetadataDb,
    ) -> Result<(), RecoveryError> {
        let refused = |detail| RecoveryError::Spaces {
            namespace: namespace.raw(),
            detail,
        };
        let paths = self
            .catalog
            .lookup(namespace)
            .ok_or_else(|| refused("namespace missing from catalog".into()))?;
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(|e| refused(e.to_string()))?;
        let page_rows = NonZeroUsize::new(128).expect("nonzero placement page");
        let mut after = None;
        let mut spaces = Vec::new();
        let mut generations = std::collections::HashMap::new();
        loop {
            let (page, next) = placements
                .catalog_page(after, page_rows)
                .map_err(|e| refused(e.to_string()))?
                .into_parts();
            for placement in page {
                if matches!(placement.state(), PlacementState::Active(_)) {
                    let identity = placement.intent().identity();
                    spaces.push(identity.space());
                    generations.insert(identity.space(), identity);
                }
            }
            if next.is_none() {
                break;
            }
            after = next;
        }
        let knowledge = SpaceId::from(brain_metadata::knowledge_space(namespace.raw()));
        let control_knowledge = !spaces.contains(&knowledge);
        if control_knowledge {
            // The control knowledge space recovers independently of generation custody.
            spaces.insert(0, knowledge);
        }
        let dirs = recovery.dirs;
        let policy = recovery.policy;
        let prepare = |space: SpaceAddress| {
            let Some(&generation) = generations.get(&space.space()) else {
                return Ok(None);
            };
            let records = match policy {
                RecoveryPolicy::Refuse => StartupRecords::Clean,
                RecoveryPolicy::Startup(owner) => {
                    self.reconcile(owner, space, control, &paths, generation)?
                }
            };
            Ok(Some((generation, records)))
        };
        recovery.recover_namespace(namespace, control, &spaces, prepare, |space| {
            if control_knowledge && space.space() == knowledge {
                brain_ops::index::text_indexer::rebuild_statements(dirs, space, control)
                    .map_err(RecoveryError::StatementsRebuild)
            } else {
                self.rebuild(dirs, space, control, &paths)
            }
        })
    }

    fn existing_custody(
        &self,
        space: SpaceAddress,
        paths: &NamespacePaths,
    ) -> Result<NamespaceCustody, RecoveryError> {
        self.custody
            .existing(space.namespace(), paths)
            .map_err(|source| RecoveryError::CustodyOpen {
                space,
                source: Box::new(source),
            })
    }

    fn reconcile(
        &self,
        owner: &StartupRecordsRecovery<'_>,
        space: SpaceAddress,
        control: &MetadataDb,
        paths: &NamespacePaths,
        generation: SpaceIdentity,
    ) -> Result<StartupRecords, RecoveryError> {
        let custody = self.existing_custody(space, paths)?;
        let selected = self.select(space, control, &custody)?;
        let refused = |source| RecoveryError::StatementRecordsOpen {
            space,
            generation,
            source: Box::new(source),
        };
        let placement = selected.placement();
        let pin = selected.pin().map_err(|error| match error {
            ActiveSpaceSelectionError::Records(source) => refused(source.into()),
            error => RecoveryError::StatementRecords {
                space,
                detail: error.to_string(),
            },
        })?;
        let bounds = SlotStoreBounds::for_machine(brain_core::bounds::active());
        owner
            .reconcile(pin, space.namespace(), placement, bounds.page_cache_bytes())
            .map_err(refused)
    }

    fn select(
        &self,
        space: SpaceAddress,
        control: &MetadataDb,
        custody: &NamespaceCustody,
    ) -> Result<SelectedActiveSpace, RecoveryError> {
        let refused = |detail| RecoveryError::StatementRecords { space, detail };
        custody
            .write(|keystore, ring| {
                Ok(select_active_space(
                    control,
                    self.catalog,
                    space.namespace(),
                    space.space(),
                    keystore,
                    ring,
                    NonZeroU64::MIN,
                ))
            })
            .map_err(|e| refused(e.to_string()))?
            .map_err(|e| refused(e.to_string()))
    }

    fn rebuild(
        &self,
        dirs: &dyn brain_index::LexicalDirs,
        space: SpaceAddress,
        control: &MetadataDb,
        paths: &NamespacePaths,
    ) -> Result<RebuildReport, RecoveryError> {
        let refused = |detail| RecoveryError::StatementRecords { space, detail };
        let custody = self.existing_custody(space, paths)?;
        let selected = self.select(space, control, &custody)?;
        let PlacementState::Active(active) = selected.placement().state() else {
            return Err(refused("selected placement is not active".into()));
        };
        let binding = GenerationBindingId::from_bytes(active.key_binding())
            .map_err(|e| refused(e.to_string()))?;
        let bounds = SlotStoreBounds::for_machine(brain_core::bounds::active());
        let generation = selected.identity();
        let keys = custody
            .read_keys(generation, binding, bounds.read_keys())
            .map_err(|e| refused(e.to_string()))?;
        let records = selected
            .pin()
            .map_err(|e| refused(e.to_string()))?
            .open_clean(bounds.page_cache_bytes())
            .map_err(|source| RecoveryError::StatementRecordsOpen {
                space,
                generation,
                source: Box::new(source.into()),
            })?
            .with_entity_keys(Arc::new(keys));
        brain_ops::index::text_indexer::rebuild_statements(dirs, space, &records)
            .map_err(RecoveryError::StatementsRebuild)
    }
}

fn missing_or_malformed_custody(error: &CustodyOpenError) -> bool {
    matches!(
        error,
        CustodyOpenError::Keystore(NamespaceKeystoreError::Unopenable {
            source: KeystoreError::GenerationStateMissing | KeystoreError::StateMalformed { .. },
            ..
        })
    )
}

#[derive(Clone, Copy)]
enum RecoveryPolicy<'a> {
    Refuse,
    Startup(&'a StartupRecordsRecovery<'a>),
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
    policy: RecoveryPolicy<'a>,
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
            policy: RecoveryPolicy::Refuse,
        }
    }

    pub fn for_startup(
        indexes: &'a brain_index::LexicalIndexes,
        dirs: &'a dyn brain_index::LexicalDirs,
        owner: &'a StartupRecordsRecovery<'a>,
    ) -> Self {
        Self {
            policy: RecoveryPolicy::Startup(owner),
            ..Self::new(indexes, dirs)
        }
    }

    pub fn with_records_repairs(mut self, repairs: HashSet<SpaceIdentity>) -> Self {
        self.summary.records_repairs = repairs;
        self
    }

    fn recover_namespace(
        &mut self,
        namespace: NamespaceId,
        store: &MetadataDb,
        spaces: &[SpaceId],
        prepare: impl Fn(SpaceAddress) -> Result<Option<(SpaceIdentity, StartupRecords)>, RecoveryError>,
        rebuild_statements: impl Fn(SpaceAddress) -> Result<RebuildReport, RecoveryError>,
    ) -> Result<(), RecoveryError> {
        self.summary
            .sweep
            .sweep(self.dirs, &SweepNamespace::new(namespace, store, spaces))?;
        self.summary.namespaces += 1;
        for &space in spaces {
            self.summary.spaces += 1;
            let space = SpaceAddress::new(namespace, space);
            let prepared = prepare(space).and_then(|records| {
                let force_statement_rebuild = records.is_some_and(|(identity, records)| {
                    if matches!(records, StartupRecords::Repaired) {
                        self.summary.records_repairs.insert(identity);
                    }
                    matches!(records, StartupRecords::PendingRepair)
                        || self.summary.records_repairs.contains(&identity)
                });
                recover_space(
                    self.indexes,
                    self.dirs,
                    space,
                    store,
                    &rebuild_statements,
                    force_statement_rebuild,
                    &mut self.summary,
                )
            });
            match prepared {
                Ok(()) => {}
                Err(RecoveryError::CustodyOpen { source, .. })
                    if matches!(self.policy, RecoveryPolicy::Startup(_))
                        && missing_or_malformed_custody(&source) =>
                {
                    self.summary.custody_faults.push((namespace, source));
                    break;
                }
                Err(RecoveryError::StatementRecordsOpen {
                    space,
                    generation,
                    source,
                }) if matches!(self.policy, RecoveryPolicy::Startup(_)) => {
                    self.summary.repair_faults.insert(generation);
                    tracing::warn!(
                        namespace = space.namespace().raw(),
                        space = %space.space().0,
                        generation = %generation.generation(),
                        error = %source,
                        "space records recovery failed",
                    );
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    pub fn finish(self) -> RecoverySummary {
        self.summary
    }
}

/// Recovers the namespaces given, whose stores the caller already holds.
#[cfg(test)]
pub fn recover_tantivy_on_open(
    indexes: &brain_index::LexicalIndexes,
    dirs: &dyn brain_index::LexicalDirs,
    namespaces: &[(NamespaceId, &brain_metadata::MetadataDb)],
) -> Result<RecoverySummary, RecoveryError> {
    let mut recovery = LexicalRecovery::new(indexes, dirs);
    for &(namespace, store) in namespaces {
        let spaces = namespace_spaces(namespace, store)?;
        recovery.recover_namespace(
            namespace,
            store,
            &spaces,
            |_| Ok(None),
            |space| {
                brain_ops::index::text_indexer::rebuild_statements(dirs, space, store)
                    .map_err(RecoveryError::StatementsRebuild)
            },
        )?;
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
    store: &MetadataDb,
    rebuild_statements: impl FnOnce(SpaceAddress) -> Result<RebuildReport, RecoveryError>,
    force_statement_rebuild: bool,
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
    summary.record(space, memory);
    if force_statement_rebuild {
        summary
            .repaired_statements
            .push((space, rebuild_statements(space)?));
    } else {
        let statements =
            LexicalIndexOutcome::recover(statements_status, || rebuild_statements(space))?;
        summary.record(space, statements);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
