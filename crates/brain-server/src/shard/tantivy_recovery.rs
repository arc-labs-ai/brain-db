//! Keyed lexical admission and startup recovery of active space generations.

use std::collections::{HashMap, HashSet};
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::bounds::SlotStoreBounds;
use brain_core::{NamespaceId, SpaceId};
use brain_crypto::sealed::{DerivedLexicalFile, DerivedLexicalRecord, DerivedLexicalScope};
use brain_crypto::{GenerationBindingId, KeystoreError, SealedSecret};
use brain_index::tantivy_shard::LexicalCoverage;
use brain_index::{
    IndexStatus, LexicalCipher, LexicalCipherError, LexicalDirs, LexicalFileRecord,
    LexicalGenerationIdentity, LexicalIndexes, LexicalOpenError, LexicalRecordKind, LexicalScope,
    SpaceAddress, SpaceLexical, TantivyRebuildReason,
};
use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
use brain_metadata::{
    select_active_space, ActiveSpaceSelectionError, GenerationKeyError, GenerationLexicalKey,
    GenerationReadKeys, MetadataDb, PlacementState, PublishedSpaceRecords, RowScope,
    SpacePlacement, SpacePlacements,
};
use brain_ops::index::text_indexer::{
    rebuild_memory_text, rebuild_statements, RebuildError, RebuildReport, RebuildSnapshot,
    ShardLexicalDirs, ShardLexicalKeys, ShardLexicalLayout,
};
use brain_planner::executor::context::NamespaceStores;
use brain_storage::layout::{MEMORY_TEXT_TANTIVY_DIR, STATEMENTS_TANTIVY_DIR};
use brain_storage::{NamespacePaths, SpaceGenerationPaths, SpaceIdentity};
use redb::ReadableTable;
use tantivy::directory::error::OpenReadError;
use tantivy::TantivyError;
use thiserror::Error;

use super::derived_sweep::{SweepError, SweepNamespace, SweepSummary};
use super::keys::NamespaceKeystoreError;
use super::space_operations::{CustodyCache, CustodyOpenError, NamespaceCustody};
use super::space_recovery::{StartupRecords, StartupRecordsError, StartupRecordsRecovery};

#[derive(Debug, Error)]
pub enum RecoveryError {
    #[error("lexical open: {0}")]
    Open(#[source] LexicalOpenError),
    #[error("lexical authentication is ambiguous: {0}")]
    Authentication(#[source] LexicalOpenError),
    #[error("lexical key unavailable: {0}")]
    KeyUnavailable(#[source] LexicalOpenError),
    #[error("lexical rebuild: {0}")]
    Rebuild(#[from] RebuildError),
    #[error("active placement for {space}: {source}")]
    Placement {
        space: SpaceAddress,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("generation custody for {space}: {source}")]
    CustodyOpen {
        space: SpaceAddress,
        #[source]
        source: Box<CustodyOpenError>,
    },
    #[error("generation key for {space}: {source}")]
    GenerationKey {
        space: SpaceAddress,
        #[source]
        source: GenerationKeyError,
    },
    #[error("generation records for {space}: {source}")]
    Records {
        space: SpaceAddress,
        generation: SpaceIdentity,
        #[source]
        source: Box<StartupRecordsError>,
    },
    #[error("namespace stores: {0}")]
    Stores(String),
    #[error("space placements of namespace {namespace}: {detail}")]
    Spaces { namespace: u32, detail: String },
    #[error("derived index sweep: {0}")]
    Sweep(#[from] SweepError),
}

impl From<LexicalOpenError> for RecoveryError {
    fn from(error: LexicalOpenError) -> Self {
        if error.is_authentication_failure() {
            return Self::Authentication(error);
        }
        match error {
            LexicalOpenError::Key { .. } => Self::KeyUnavailable(error),
            _ => Self::Open(error),
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct LexicalReadiness {
    memory_ready: usize,
    statements_ready: usize,
    deferred_empty: usize,
    custody_faults: usize,
    authentication_faults: usize,
    records_faults: usize,
}

impl LexicalReadiness {
    fn record_scope(&mut self, scope: LexicalScope) {
        match scope {
            LexicalScope::MemoryText => self.memory_ready += 1,
            LexicalScope::StatementText => self.statements_ready += 1,
        }
    }

    pub fn memory_ready(self) -> usize {
        self.memory_ready
    }
    pub fn statements_ready(self) -> usize {
        self.statements_ready
    }
    pub fn deferred_empty(self) -> usize {
        self.deferred_empty
    }
    pub fn custody_faults(self) -> usize {
        self.custody_faults
    }
    pub fn authentication_faults(self) -> usize {
        self.authentication_faults
    }
    pub fn records_faults(self) -> usize {
        self.records_faults
    }
}

#[derive(Clone, Copy)]
enum RebuildCause {
    Missing,
    Open,
    Schema,
    Language,
    Analyzer,
    Commit,
    RecordsReconciled,
    CoverageBehindRecords {
        index_lsn: Option<u64>,
        records_lsn: u64,
    },
}

impl RebuildCause {
    fn name(self) -> &'static str {
        match self {
            Self::Missing => "missing_index",
            Self::Open => "incomplete_index",
            Self::Schema => "schema_mismatch",
            Self::Language => "language_mismatch",
            Self::Analyzer => "analyzer_changed",
            Self::Commit => "invalid_commit",
            Self::RecordsReconciled => "records_reconciled",
            Self::CoverageBehindRecords { .. } => "coverage_behind_records",
        }
    }
}

impl From<TantivyRebuildReason> for RebuildCause {
    fn from(reason: TantivyRebuildReason) -> Self {
        match reason {
            TantivyRebuildReason::FreshDirectory => Self::Missing,
            TantivyRebuildReason::OpenFailed(_) => Self::Open,
            TantivyRebuildReason::SchemaMismatch => Self::Schema,
            TantivyRebuildReason::LexicalLanguageMismatch { .. } => Self::Language,
            TantivyRebuildReason::AnalyzerChanged => Self::Analyzer,
            TantivyRebuildReason::PayloadCorrupt(_) => Self::Commit,
        }
    }
}

/// Recovery counts and the generations that could not reconcile their records.
#[derive(Default)]
pub struct RecoverySummary {
    readiness: LexicalReadiness,
    initialised: usize,
    rebuilt: usize,
    sweep: SweepSummary,
    repair_faults: HashMap<SpaceIdentity, String>,
    records_repairs: HashSet<SpaceIdentity>,
}

impl RecoverySummary {
    pub fn readiness(&self) -> LexicalReadiness {
        self.readiness
    }
    pub fn index_count(&self) -> usize {
        self.readiness.memory_ready + self.readiness.statements_ready
    }
    pub fn initialised_count(&self) -> usize {
        self.initialised
    }
    pub fn rebuilt_count(&self) -> usize {
        self.rebuilt
    }
    pub fn records_repaired_count(&self) -> usize {
        self.records_repairs.len()
    }
    /// Every generation recovery could not admit, with the failed check that
    /// refuses it.
    pub fn into_repair_faults(self) -> HashMap<SpaceIdentity, String> {
        self.repair_faults
    }

    fn record_rebuild(&mut self, space: SpaceAddress, cause: RebuildCause, report: RebuildReport) {
        if matches!(cause, RebuildCause::Missing) && report.rows_processed == 0 {
            self.initialised += 1;
            return;
        }
        self.rebuilt += 1;
        let (index_lsn, records_lsn) = match cause {
            RebuildCause::CoverageBehindRecords {
                index_lsn,
                records_lsn,
            } => (index_lsn, Some(records_lsn)),
            _ => (None, None),
        };
        tracing::warn!(
            namespace = space.namespace().raw(),
            space = %space.space().0,
            scope = scope_name(report.scope),
            reason = cause.name(),
            index_lsn = index_lsn,
            records_lsn = records_lsn,
            rows = report.rows_processed,
            duration_ms = report.duration.as_millis() as u64,
            "lexical index rebuilt",
        );
    }

    pub fn log(&self) {
        self.sweep.log();
    }
}

fn scope_name(scope: LexicalScope) -> &'static str {
    match scope {
        LexicalScope::MemoryText => "memory_text",
        LexicalScope::StatementText => "statements",
    }
}

#[derive(Clone)]
pub struct GenerationLexical {
    stores: NamespaceStores,
    custody: Arc<CustodyCache>,
    bounds: SlotStoreBounds,
}

#[derive(Debug, Error)]
enum CipherAdmissionError {
    #[error("lexical namespace address: {0}")]
    Path(#[source] RecoveryError),
    #[error("lexical placement: {0}")]
    Placement(#[source] RecoveryError),
    #[error("space has no active lexical generation")]
    NoActivePlacement,
    #[error("lexical records pin: {0}")]
    Pin(#[source] RecoveryError),
    #[error("lexical cipher owner does not match the pinned generation")]
    ScopeMismatch,
    #[error("lexical custody refused: {0}")]
    Custody(#[source] RecoveryError),
    #[error("space payload custody has not been admitted: {0}")]
    PayloadNotAdmitted(#[source] GenerationKeyError),
}

impl std::fmt::Debug for GenerationLexical {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GenerationLexical")
            .finish_non_exhaustive()
    }
}

impl GenerationLexical {
    pub fn new(
        stores: NamespaceStores,
        custody: Arc<CustodyCache>,
        bounds: SlotStoreBounds,
    ) -> Self {
        Self {
            stores,
            custody,
            bounds,
        }
    }

    /// Admit offline lexical reads through the deployment's existing custody.
    pub fn with_key_sources(
        stores: NamespaceStores,
        sources: Arc<super::keys::KeystoreKeySources>,
        bounds: SlotStoreBounds,
    ) -> Self {
        Self::new(stores, Arc::new(CustodyCache::new(Some(sources))), bounds)
    }

    pub fn admitting(&self, namespace: NamespaceId) -> Self {
        Self {
            stores: self.stores.admitting(namespace),
            ..self.clone()
        }
    }

    pub fn dirs(self: &Arc<Self>) -> Arc<ShardLexicalDirs> {
        Arc::new(ShardLexicalDirs::new(
            ShardLexicalLayout::new(self.stores.catalog().clone()),
            Arc::clone(self) as Arc<dyn ShardLexicalKeys>,
        ))
    }

    fn paths(&self, space: SpaceAddress) -> Result<NamespacePaths, RecoveryError> {
        self.stores
            .catalog()
            .lookup(space.namespace())
            .ok_or_else(|| placement_error(space, "namespace has no catalog address"))
    }

    fn custody(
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

    fn placement(
        &self,
        space: SpaceAddress,
        paths: &NamespacePaths,
        control: &MetadataDb,
    ) -> Result<Option<SpacePlacement>, RecoveryError> {
        if paths.metadata_db() != control.path() {
            return Err(placement_error(
                space,
                "control store has a different owner",
            ));
        }
        SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .and_then(|placements| placements.lookup(space.space()))
            .map(|placement| placement.filter(|p| matches!(p.state(), PlacementState::Active(_))))
            .map_err(|error| placement_error(space, error))
    }

    fn pin(
        &self,
        space: SpaceAddress,
        control: &MetadataDb,
        placement: SpacePlacement,
        custody: &NamespaceCustody,
    ) -> Result<PublishedSpaceRecords, RecoveryError> {
        let generation = placement.intent().identity();
        let selected = custody
            .write(|keystore, ring| {
                Ok(select_active_space(
                    control,
                    self.stores.catalog(),
                    space.namespace(),
                    space.space(),
                    keystore,
                    ring,
                    NonZeroU64::MIN,
                ))
            })
            .map_err(|error| placement_error(space, error))?
            .map_err(|error| placement_error(space, error))?;
        if selected.placement() != placement {
            return Err(placement_error(space, "active placement changed"));
        }
        selected.pin().map_err(|error| match error {
            ActiveSpaceSelectionError::Records(error) => {
                records_error(space, generation, error.into())
            }
            error => placement_error(space, error),
        })
    }

    fn read_keys(
        &self,
        space: SpaceAddress,
        placement: SpacePlacement,
        custody: &NamespaceCustody,
    ) -> Result<GenerationReadKeys, RecoveryError> {
        let PlacementState::Active(evidence) = placement.state() else {
            return Err(placement_error(space, "expected an active placement"));
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding())
            .map_err(|error| placement_error(space, error))?;
        custody
            .read_keys(
                placement.intent().identity(),
                binding,
                self.bounds.read_keys(),
            )
            .map_err(|source| RecoveryError::GenerationKey { space, source })
    }

    fn admit_cipher(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<GenerationCipher, CipherAdmissionError> {
        let paths = self.paths(space).map_err(CipherAdmissionError::Path)?;
        let control = self
            .stores
            .get(space.namespace())
            .map_err(|error| CipherAdmissionError::Placement(placement_error(space, error)))?;
        let placement = self
            .placement(space, &paths, &control)
            .map_err(CipherAdmissionError::Placement)?
            .ok_or(CipherAdmissionError::NoActivePlacement)?;
        let custody = self
            .custody(space, &paths)
            .map_err(CipherAdmissionError::Custody)?;
        let pin = self
            .pin(space, &control, placement, &custody)
            .map_err(CipherAdmissionError::Pin)?;
        if lexical_identity(pin.identity()).ok() != Some(identity) {
            return Err(CipherAdmissionError::ScopeMismatch);
        }
        let key = self
            .read_keys(space, placement, &custody)
            .map_err(CipherAdmissionError::Custody)?
            .lexical_key()
            .map_err(|source| match source {
                GenerationKeyError::Custody(KeystoreError::UnknownDataKey { .. }) => {
                    CipherAdmissionError::PayloadNotAdmitted(source)
                }
                source => {
                    CipherAdmissionError::Custody(RecoveryError::GenerationKey { space, source })
                }
            })?;
        Ok(GenerationCipher {
            identity,
            scope,
            key,
        })
    }

    fn cipher_open_error(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
        error: CipherAdmissionError,
    ) -> LexicalOpenError {
        let source = match error {
            CipherAdmissionError::PayloadNotAdmitted(_) => LexicalCipherError::Unavailable,
            CipherAdmissionError::ScopeMismatch => LexicalCipherError::ScopeMismatch,
            error => {
                let catalog = self.stores.catalog();
                let leaf = match scope {
                    LexicalScope::MemoryText => MEMORY_TEXT_TANTIVY_DIR,
                    LexicalScope::StatementText => STATEMENTS_TANTIVY_DIR,
                };
                let path = catalog.lookup(space.namespace()).map_or_else(
                    || catalog.shard_root().to_path_buf(),
                    |paths| {
                        SpaceIdentity::new(
                            paths.uuid(),
                            space.space(),
                            uuid::Uuid::from_bytes(*identity.generation()),
                        )
                        .ok()
                        .and_then(|owner| {
                            SpaceGenerationPaths::new(catalog.shard_root(), &paths, owner).ok()
                        })
                        .map_or_else(
                            || paths.root().to_path_buf(),
                            |paths| paths.derived().join(leaf),
                        )
                    },
                );
                return LexicalOpenError::Open {
                    space,
                    scope,
                    path,
                    source: TantivyError::IoError(std::io::Error::other(error).into()),
                };
            }
        };
        LexicalOpenError::Key {
            space,
            scope,
            source,
        }
    }

    pub fn recover(
        &self,
        recovery: &mut LexicalRecovery<'_>,
        namespace: NamespaceId,
        control: &MetadataDb,
    ) -> Result<(), RecoveryError> {
        let paths = self.paths(SpaceAddress::new(
            namespace,
            SpaceId::from(brain_metadata::knowledge_space(namespace.raw())),
        ))?;
        let knowledge = SpaceId::from(brain_metadata::knowledge_space(namespace.raw()));
        recovery.summary.sweep.sweep(
            &paths,
            &SweepNamespace::new(namespace, control, &[knowledge]),
        )?;
        let active = namespace_placements(namespace, control, &paths)?;
        let recover = || {
            for placement in active {
                let identity = placement.intent().identity();
                let space = SpaceAddress::new(namespace, identity.space());
                let outcome = self.recover_space(recovery, space, placement, control, &paths);
                match outcome {
                    Ok(()) => {}
                    Err(RecoveryError::CustodyOpen { source, .. })
                        if recovery.startup.is_some() && missing_or_malformed_custody(&source) =>
                    {
                        recovery.summary.readiness.custody_faults += 1;
                        tracing::warn!(namespace = namespace.raw(), error = %source, "namespace generation custody recovery failed");
                        break;
                    }
                    Err(RecoveryError::GenerationKey { source, .. })
                        if recovery.startup.is_some() =>
                    {
                        recovery.summary.readiness.custody_faults += 1;
                        recovery.summary.repair_faults.insert(
                            identity,
                            format!("generation lexical custody unavailable: {source}"),
                        );
                        tracing::warn!(namespace = namespace.raw(), space = %space.space().0, generation = %identity.generation(), error = %source, "generation lexical custody unavailable");
                    }
                    Err(RecoveryError::Records { source, .. }) if recovery.startup.is_some() => {
                        recovery.summary.readiness.records_faults += 1;
                        recovery
                            .summary
                            .repair_faults
                            .insert(identity, format!("space records recovery failed: {source}"));
                        tracing::warn!(namespace = namespace.raw(), space = %space.space().0, generation = %identity.generation(), error = %source, "space records recovery failed");
                    }
                    Err(error @ RecoveryError::Authentication(_)) => {
                        recovery.summary.readiness.authentication_faults += 1;
                        tracing::warn!(
                            namespace = namespace.raw(),
                            space = %space.space().0,
                            generation = %identity.generation(),
                            reason = "authentication",
                            "generation lexical recovery refused",
                        );
                        return Err(error);
                    }
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        };
        let outcome = recover();
        self.custody.release_idle();
        outcome
    }

    fn recover_space(
        &self,
        recovery: &mut LexicalRecovery<'_>,
        space: SpaceAddress,
        placement: SpacePlacement,
        control: &MetadataDb,
        paths: &NamespacePaths,
    ) -> Result<(), RecoveryError> {
        let identity = placement.intent().identity();
        let custody = self.custody(space, paths)?;
        let pin = self.pin(space, control, placement, &custody)?;
        let reconcile = if let Some(owner) = recovery.startup {
            owner
                .reconcile(
                    pin,
                    space.namespace(),
                    placement,
                    self.bounds.page_cache_bytes(),
                )
                .map_err(|error| records_error(space, identity, error))?
        } else {
            drop(pin);
            StartupRecords::Clean
        };
        if matches!(reconcile, StartupRecords::Repaired) {
            recovery.summary.records_repairs.insert(identity);
        }
        let records_reconciled = matches!(reconcile, StartupRecords::PendingRepair)
            || recovery.summary.records_repairs.contains(&identity);
        if self.placement(space, paths, control)? != Some(placement) {
            return Err(placement_error(
                space,
                "placement changed during records reconciliation",
            ));
        }

        let keys = self.read_keys(space, placement, &custody)?;
        if let Err(source) = keys.lexical_key() {
            // The space payload key is admitted before the generation's first
            // memory or statement row is sealed. A generation that never
            // admitted it holds nothing a lexical index is built from, however
            // many other records it committed, so its indexes wait for that
            // first write. A key that is absent while such a row exists is a
            // custody fault.
            let never_admitted = matches!(
                &source,
                GenerationKeyError::Custody(KeystoreError::UnknownDataKey { .. })
            ) && lexical_paths_absent(recovery.dirs, space)?
                && !self.holds_lexical_rows(space, control, placement, &custody)?;
            if never_admitted {
                recovery.summary.readiness.deferred_empty += 1;
                return Ok(());
            }
            return Err(RecoveryError::GenerationKey { space, source });
        }

        let physical = lexical_identity(identity).map_err(|error| placement_error(space, error))?;
        let opened = SpaceLexical::open_generation(recovery.dirs, space, physical)?;
        let mut memory = rebuild_cause(
            recovery.dirs,
            opened.memory_status,
            &opened.lexical.memory_text,
        )?;
        let statements = rebuild_cause(
            recovery.dirs,
            opened.statements_status,
            &opened.lexical.statements,
        )?;
        let statements = if records_reconciled {
            Some(RebuildCause::RecordsReconciled)
        } else {
            statements
        };
        {
            let pinned = self
                .pin(space, control, placement, &custody)?
                .open_clean_pinned(self.bounds.page_cache_bytes())
                .map_err(|error| records_error(space, identity, error.into()))?;
            let txn = pinned
                .0
                .read_txn()
                .map_err(|error| placement_error(space, error))?;
            if memory.is_none() {
                let records_lsn = txn
                    .open_table(NEXT_LSN_TABLE)
                    .map_err(|error| placement_error(space, error))?
                    .get(())
                    .map_err(|error| placement_error(space, error))?
                    .map_or(0, |row| row.value().saturating_sub(1));
                let handle = &opened.lexical.memory_text;
                let path = recovery.dirs.dir(space, handle.scope)?;
                let coverage = LexicalCoverage::committed(&handle.index, physical, handle.scope)
                    .map_err(|source| LexicalOpenError::Open {
                        space,
                        scope: handle.scope,
                        path,
                        source,
                    })?;
                memory = coverage_rebuild_cause(coverage, records_lsn);
            }
            drop(opened.lexical);
            recovery.indexes.release(space);
            if memory.is_some() || statements.is_some() {
                let source = RebuildSnapshot::new(
                    identity,
                    RowScope::new(space.namespace(), space.space()),
                    &txn,
                    &keys,
                )?;
                if let Some(reason) = memory {
                    let report =
                        rebuild_memory_text(recovery.dirs, recovery.indexes.writers(), &source)
                            .map_err(rebuild_error)?;
                    recovery.summary.record_rebuild(space, reason, report);
                }
                if let Some(reason) = statements {
                    let report =
                        rebuild_statements(recovery.dirs, recovery.indexes.writers(), &source)
                            .map_err(rebuild_error)?;
                    recovery.summary.record_rebuild(space, reason, report);
                }
            }
        }
        recovery
            .summary
            .readiness
            .record_scope(LexicalScope::MemoryText);
        recovery
            .summary
            .readiness
            .record_scope(LexicalScope::StatementText);
        Ok(())
    }

    /// Whether the generation's records hold a memory or a statement row:
    /// the rows its lexical indexes are built from.
    fn holds_lexical_rows(
        &self,
        space: SpaceAddress,
        control: &MetadataDb,
        placement: SpacePlacement,
        custody: &NamespaceCustody,
    ) -> Result<bool, RecoveryError> {
        let identity = placement.intent().identity();
        let (records, pin) = self
            .pin(space, control, placement, custody)?
            .open_clean_pinned(self.bounds.page_cache_bytes())
            .map_err(|error| records_error(space, identity, error.into()))?;
        let held = lexical_rows_present(&records).map_err(|error| {
            records_error(
                space,
                identity,
                brain_metadata::SpaceRecordsError::from(error).into(),
            )
        });
        drop(records);
        drop(pin);
        held
    }
}

fn lexical_rows_present(records: &MetadataDb) -> Result<bool, brain_metadata::MetadataDbError> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::statement::OpenStatementRows;
    use redb::{ReadableTableMetadata, TableError};

    let txn = records.read_txn()?;
    let memories = match txn.open_table(MEMORIES_TABLE) {
        Ok(table) => !table.is_empty()?,
        Err(TableError::TableDoesNotExist(_)) => false,
        Err(error) => return Err(error.into()),
    };
    if memories {
        return Ok(true);
    }
    let statements = match txn.open_statement_rows() {
        Ok(table) => !table.is_empty()?,
        Err(TableError::TableDoesNotExist(_)) => false,
        Err(error) => return Err(error.into()),
    };
    Ok(statements)
}

impl ShardLexicalKeys for GenerationLexical {
    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError> {
        let resolve = || {
            let paths = self.paths(space)?;
            let control = self
                .stores
                .get(space.namespace())
                .map_err(|error| placement_error(space, error))?;
            self.placement(space, &paths, &control)?
                .map(|placement| {
                    lexical_identity(placement.intent().identity())
                        .map_err(|error| placement_error(space, error))
                })
                .transpose()
        };
        resolve().map_err(|error| LexicalOpenError::Unaddressed {
            space,
            reason: error.to_string(),
        })
    }

    fn cipher(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<Arc<dyn LexicalCipher>, LexicalOpenError> {
        let cipher = self
            .admit_cipher(space, identity, scope)
            .map_err(|error| self.cipher_open_error(space, identity, scope, error))?;
        Ok(Arc::new(cipher))
    }
}

pub fn lexical_identity(
    identity: SpaceIdentity,
) -> Result<LexicalGenerationIdentity, LexicalCipherError> {
    LexicalGenerationIdentity::new(
        *identity.namespace().as_bytes(),
        *identity.space().0.as_bytes(),
        *identity.generation().as_bytes(),
    )
}

struct GenerationCipher {
    identity: LexicalGenerationIdentity,
    scope: LexicalScope,
    key: GenerationLexicalKey,
}

impl GenerationCipher {
    fn binding<'a>(
        &self,
        record: &'a LexicalFileRecord<'_>,
    ) -> Result<(DerivedLexicalFile<'a>, DerivedLexicalRecord), LexicalCipherError> {
        let binding = record.binding();
        binding.check_scope(self.identity, self.scope)?;
        let scope = match self.scope {
            LexicalScope::MemoryText => DerivedLexicalScope::MemoryText,
            LexicalScope::StatementText => DerivedLexicalScope::StatementText,
        };
        let file = DerivedLexicalFile::new(
            binding.format_version(),
            scope,
            binding.filename_bytes(),
            binding.file_id(),
        );
        let record = match record.kind() {
            LexicalRecordKind::Header => DerivedLexicalRecord::Header,
            LexicalRecordKind::Chunk {
                index,
                plaintext_len,
            } => DerivedLexicalRecord::Chunk {
                index,
                plaintext_len,
            },
            LexicalRecordKind::Eof {
                total_plaintext_len,
                chunk_count,
            } => DerivedLexicalRecord::Eof {
                total_plaintext_len,
                chunk_count,
            },
        };
        Ok((file, record))
    }
}

impl LexicalCipher for GenerationCipher {
    fn identity(&self) -> LexicalGenerationIdentity {
        self.identity
    }
    fn scope(&self) -> LexicalScope {
        self.scope
    }

    fn new_file_id(&self) -> Result<[u8; 16], LexicalCipherError> {
        self.key
            .new_file_id()
            .map_err(|_| LexicalCipherError::SealFailed)
    }

    fn seal(
        &self,
        record: &LexicalFileRecord<'_>,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        let (file, record) = self.binding(record)?;
        let sealed = self
            .key
            .seal_lexical(file, record, plaintext)
            .map_err(|_| LexicalCipherError::SealFailed)?;
        let mut bytes = Vec::with_capacity(16 + sealed.ciphertext.len());
        bytes.extend_from_slice(&sealed.kek_id.to_be_bytes());
        bytes.extend_from_slice(&sealed.nonce);
        bytes.extend_from_slice(&sealed.ciphertext);
        Ok(bytes)
    }

    fn open(
        &self,
        record: &LexicalFileRecord<'_>,
        bytes: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        let (file, record) = self.binding(record)?;
        if bytes.len() < self.sealed_overhead() {
            return Err(LexicalCipherError::MalformedEnvelope);
        }
        let (kek_id, bytes) = bytes.split_at(4);
        let (nonce, ciphertext) = bytes.split_at(12);
        let sealed = SealedSecret {
            kek_id: u32::from_be_bytes(
                kek_id
                    .try_into()
                    .map_err(|_| LexicalCipherError::MalformedEnvelope)?,
            ),
            nonce: nonce
                .try_into()
                .map_err(|_| LexicalCipherError::MalformedEnvelope)?,
            ciphertext: ciphertext.to_vec(),
        };
        self.key
            .open_lexical(file, record, &sealed)
            .map(|mut plaintext| std::mem::take(&mut *plaintext))
            .map_err(|_| LexicalCipherError::AuthenticationFailed)
    }
}

fn placement_error(
    space: SpaceAddress,
    error: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> RecoveryError {
    RecoveryError::Placement {
        space,
        source: error.into(),
    }
}

fn records_error(
    space: SpaceAddress,
    generation: SpaceIdentity,
    source: StartupRecordsError,
) -> RecoveryError {
    RecoveryError::Records {
        space,
        generation,
        source: Box::new(source),
    }
}

fn rebuild_error(error: RebuildError) -> RecoveryError {
    match error {
        RebuildError::Directory(error) => error.into(),
        error => error.into(),
    }
}

fn coverage_rebuild_cause(
    coverage: Option<LexicalCoverage>,
    records_lsn: u64,
) -> Option<RebuildCause> {
    let index_lsn = match coverage {
        Some(LexicalCoverage::Complete(index_lsn)) if index_lsn < records_lsn => Some(index_lsn),
        Some(LexicalCoverage::Unavailable) if records_lsn > 0 => None,
        None if records_lsn > 0 => return Some(RebuildCause::Missing),
        _ => return None,
    };
    Some(RebuildCause::CoverageBehindRecords {
        index_lsn,
        records_lsn,
    })
}

fn rebuild_cause(
    dirs: &dyn LexicalDirs,
    status: IndexStatus,
    handle: &brain_index::IndexHandle,
) -> Result<Option<RebuildCause>, RecoveryError> {
    if let IndexStatus::NeedsRebuild { reason } = status {
        return Ok(Some(reason.into()));
    }
    match handle.index.reader() {
        Ok(_) => Ok(None),
        Err(TantivyError::OpenReadError(OpenReadError::FileDoesNotExist(_))) => {
            Ok(Some(RebuildCause::Open))
        }
        Err(source) => Err(LexicalOpenError::Open {
            space: handle.space,
            scope: handle.scope,
            path: dirs.dir(handle.space, handle.scope)?,
            source,
        }
        .into()),
    }
}

fn lexical_paths_absent(
    dirs: &dyn LexicalDirs,
    space: SpaceAddress,
) -> Result<bool, RecoveryError> {
    use brain_index::{TANTIVY_BACKUP_SUFFIX, TANTIVY_REBUILD_SUFFIX};

    for scope in [LexicalScope::MemoryText, LexicalScope::StatementText] {
        let live = dirs.dir(space, scope)?;
        for suffix in ["", TANTIVY_BACKUP_SUFFIX, TANTIVY_REBUILD_SUFFIX] {
            let mut candidate = live.as_os_str().to_owned();
            candidate.push(suffix);
            match std::fs::symlink_metadata(std::path::Path::new(&candidate)) {
                Ok(_) => return Ok(false),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(source) => {
                    return Err(LexicalOpenError::Reconcile {
                        space,
                        path: candidate.into(),
                        source,
                    }
                    .into())
                }
            }
        }
    }
    Ok(true)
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

/// Resolves the active placements of the namespace's admitted control store.
pub fn namespace_placements(
    namespace: NamespaceId,
    control: &MetadataDb,
    paths: &NamespacePaths,
) -> Result<Vec<SpacePlacement>, RecoveryError> {
    let refused = |detail| RecoveryError::Spaces {
        namespace: namespace.raw(),
        detail,
    };
    if paths.metadata_db() != control.path() {
        return Err(refused("control store has a different owner".into()));
    }
    let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
        .map_err(|error| refused(error.to_string()))?;
    let page_rows = NonZeroUsize::new(128).expect("nonzero placement page");
    let mut after = None;
    let mut active = Vec::new();
    loop {
        let (page, next) = placements
            .catalog_page(after, page_rows)
            .map_err(|error| refused(error.to_string()))?
            .into_parts();
        active.extend(
            page.into_iter()
                .filter(|placement| matches!(placement.state(), PlacementState::Active(_))),
        );
        let Some(cursor) = next else { break };
        after = Some(cursor);
    }
    Ok(active)
}

/// The caller holds one namespace store at a time while recovering its active generations.
pub struct LexicalRecovery<'a> {
    indexes: &'a LexicalIndexes,
    dirs: &'a dyn LexicalDirs,
    startup: Option<&'a StartupRecordsRecovery<'a>>,
    summary: RecoverySummary,
}

impl<'a> LexicalRecovery<'a> {
    pub fn new(indexes: &'a LexicalIndexes, dirs: &'a dyn LexicalDirs) -> Self {
        Self {
            indexes,
            dirs,
            startup: None,
            summary: RecoverySummary::default(),
        }
    }

    pub fn for_startup(
        indexes: &'a LexicalIndexes,
        dirs: &'a dyn LexicalDirs,
        owner: &'a StartupRecordsRecovery<'a>,
    ) -> Self {
        Self {
            startup: Some(owner),
            ..Self::new(indexes, dirs)
        }
    }

    pub fn with_records_repairs(mut self, repairs: HashSet<SpaceIdentity>) -> Self {
        self.summary.records_repairs = repairs;
        self
    }

    pub fn finish(self) -> RecoverySummary {
        self.summary
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod coverage_tests {
    use super::{coverage_rebuild_cause, LexicalCoverage, RebuildCause};

    #[test]
    fn unavailable_coverage_requires_rebuild_for_committed_records() {
        assert!(matches!(
            coverage_rebuild_cause(Some(LexicalCoverage::Unavailable), 1),
            Some(RebuildCause::CoverageBehindRecords {
                index_lsn: None,
                records_lsn: 1,
            })
        ));
        assert!(coverage_rebuild_cause(Some(LexicalCoverage::Unavailable), 0).is_none());
    }

    #[test]
    fn uncommitted_coverage_requires_initialization_for_committed_records() {
        assert!(matches!(
            coverage_rebuild_cause(None, 1),
            Some(RebuildCause::Missing)
        ));
    }

    #[test]
    fn uncommitted_coverage_needs_no_rebuild_without_committed_records() {
        assert!(coverage_rebuild_cause(None, 0).is_none());
    }
}
