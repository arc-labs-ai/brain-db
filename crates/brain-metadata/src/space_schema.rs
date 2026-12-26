//! Exact-space schema activation, with the effective generation and initial
//! rebuild state published in the same owner transaction.

mod active;
mod body;
mod decl;
mod rebuild;
mod receipt;
mod store;

#[cfg(test)]
mod tests;

use crate::StatementWriteTransaction;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use brain_core::{
    MemoryId, NamespaceId, Predicate, PredicateId, RelationId, RequestId, StatementId,
    StatementKind,
};
use brain_protocol::schema::{render_schema, Schema, SchemaItem};
use brain_storage::wal::payload::{
    SchemaActivationRecord, SchemaActivationRecordError, SchemaScanStart, SpaceSchemaPayload,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::db::SPACE_RECORDS_OWNER_TABLE as OWNER_TABLE;
use crate::entity::types::entity_type_lookup;
use crate::schema::apply::{
    apply_space_schema_definitions, declared_object_entity_type, object_type_constraint_byte,
    SchemaApplyError,
};
use crate::schema::predicate::{statement_conforms, ObjectConstraint};
use crate::statement::StatementOpError;
use crate::system_schema::{system_declarations, SystemDeclarationError, SYSTEM_SCHEMA_NAMESPACE};
use crate::tables::entity::ENTITIES_TABLE;
use crate::tables::entity_type::ENTITY_TYPES_BY_SCOPE_TABLE;
use crate::tables::memory::MEMORIES_BY_SCOPE_TABLE;
use crate::tables::next_lsn::NEXT_LSN_TABLE;
use crate::tables::predicate::{PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE};
use crate::tables::relation::RELATION_METADATA_TABLE;
use crate::tables::relation_type::RELATION_TYPES_BY_SCOPE_TABLE;
use crate::tables::scope::{DeclScope, RowScope, TypeScope, SPACE_BASE};
use crate::tables::space::{space_key, SpaceActivity, SPACES_TABLE};
use crate::tables::statement::{
    OpenStatementRows, StatementMetadata, STATEMENTS_BY_PREDICATE_ID_TABLE,
};
use crate::MetadataDb;

pub use active::{
    ActiveSchemaError, ActiveSchemaSnapshot, PreparedSchemaActivation, SchemaSnapshotLimits,
    SystemSchemaBaseline,
};
pub use body::SpaceSchemaBodyError;
pub use decl::{
    PredicateCardinality, PredicateDecl, QualifiedName, RelationTypeDecl, SpaceSchemaDecls,
    MAX_SPACE_DROP_NAMES, MAX_SPACE_ENTITY_TYPES, MAX_SPACE_PREDICATES, MAX_SPACE_RELATION_TYPES,
};
pub use rebuild::{
    SchemaRebuildError, SchemaRebuildState, SchemaRebuildTicket, SchemaScan, SchemaTicketOutcome,
};
pub use receipt::{read_space_schema_receipt, SpaceSchemaReceipt};
pub use store::ActiveSpaceSchema;

const OWNER_KEY: &str = "generation";

/// A schema request that is malformed on its own, before any row is read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SpaceSchemaInvalid {
    #[error("schema requires a user namespace")]
    SystemNamespace,
    #[error("schema request digest must be nonzero")]
    ZeroDigest,
    #[error("schema versions start at 1")]
    ZeroVersion,
    #[error("name {name:?} {reason}")]
    Name { name: String, reason: String },
    #[error("{0:?} is in the reserved system namespace")]
    ReservedNamespace(String),
    #[error("predicate kind constraint Custom({0}) is not a built-in kind")]
    CustomKind(u8),
    #[error("{0:?} is declared twice")]
    Duplicate(String),
    #[error("a merge must declare something")]
    EmptyMerge,
    #[error("a drop must name 1..={MAX_SPACE_DROP_NAMES} distinct declarations")]
    DropNames,
    #[error("a schema declares at most {limit} {kind}")]
    TooMany { kind: &'static str, limit: usize },
}

/// A schema request the space's active schema refuses.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SpaceSchemaRefusal {
    #[error("schema request expects version {expected}; the space's next version is {next}")]
    VersionMismatch { expected: u32, next: u32 },
    #[error("{0:?} is not declared in the space's schema")]
    NotDeclared(String),
    #[error("the resulting schema would declare more than {limit} {kind}")]
    TooMany { kind: &'static str, limit: usize },
    #[error("{kind} {name:?} already has a different declaration")]
    DeclarationConflict { kind: &'static str, name: String },
    #[error("{kind} {name:?} still has referencing rows")]
    VocabularyInUse { kind: &'static str, name: String },
    #[error("predicate {predicate:?} cannot adopt statement {}: it violates the declaration", .statement.0)]
    AdoptionViolated {
        predicate: String,
        statement: StatementId,
    },
}

/// Stored schema data is corrupt when a receipt is inconsistent with its key,
/// its owner or the request repeating it, or a stored schema does not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpaceSchemaCorruption {
    #[error("schema request id was repeated with different content")]
    ConflictingRepeat,
    #[error("schema receipt encoding is invalid")]
    ReceiptEncoding,
    #[error("schema receipt belongs to another owner")]
    WrongOwner,
    #[error("schema receipt request key does not match its row")]
    RequestKeyMismatch,
    #[error("stored space schema encoding is invalid")]
    SchemaEncoding,
    #[error("sealed schema activation does not match the owner snapshot or receipt")]
    ActivationMismatch,
}

/// A schema request was refused or met a storage fault.
#[derive(Debug, thiserror::Error)]
pub enum SpaceSchemaError {
    #[error("invalid schema request: {0}")]
    Invalid(#[from] SpaceSchemaInvalid),
    #[error("schema request refused: {0}")]
    Refused(#[from] SpaceSchemaRefusal),
    #[error("space schema requires the actual WAL sequence number")]
    MissingLsn,
    #[error("space schema corruption: {0}")]
    Corruption(#[from] SpaceSchemaCorruption),
    #[error("predicate {0:?} has no registry row")]
    UnknownPredicate(PredicateId),
    #[error("active schema: {0}")]
    ActiveSchema(#[from] crate::schema::store::EffectiveSchemaError),
    #[error("effective schema: {0}")]
    Effective(#[from] ActiveSchemaError),
    #[error("system schema: {0}")]
    System(#[from] SystemDeclarationError),
    #[error("schema overlay encoding: {0}")]
    Body(#[from] SpaceSchemaBodyError),
    #[error("sealed schema activation: {0}")]
    Activation(#[from] SchemaActivationRecordError),
    #[error("schema rebuild: {0}")]
    Rebuild(#[from] SchemaRebuildError),
    #[error("schema registry: {0}")]
    Registry(#[from] SchemaApplyError),
    #[error("predicate registry: {0}")]
    Predicate(#[from] crate::schema::predicate::PredicateOpError),
    #[error("statement references: {0}")]
    Statement(#[from] StatementOpError),
    #[error("relation type registry: {0}")]
    RelationType(#[from] crate::relation::types::RelationTypeOpError),
    #[error("relation references: {0}")]
    Relation(#[from] crate::relation::ops::RelationOpError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
}

/// How a request combines with the space's active schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceSchemaMode {
    /// Add declarations without changing existing declarations.
    Merge(SpaceSchemaDecls),
    /// The declarations become the whole active schema.
    Replace(SpaceSchemaDecls),
    /// Remove the named declarations from the active schema.
    Drop { qualified_names: Vec<QualifiedName> },
}

impl SpaceSchemaMode {
    #[must_use]
    pub fn kind(&self) -> SpaceSchemaModeKind {
        match self {
            Self::Merge(_) => SpaceSchemaModeKind::Merge,
            Self::Replace(_) => SpaceSchemaModeKind::Replace,
            Self::Drop { .. } => SpaceSchemaModeKind::Drop,
        }
    }

    /// Materializes the namespace fallback with the first exact-space merge.
    pub fn with_namespace_base(
        self,
        base: &SpaceSchemaDecls,
        namespace: &str,
    ) -> Result<Self, SpaceSchemaError> {
        let Self::Merge(proposal) = self else {
            return Ok(self);
        };
        if proposal.is_empty() {
            return Err(SpaceSchemaInvalid::EmptyMerge.into());
        }
        let base_items = base.to_schema(namespace)?.items;
        let proposed_items = proposal.to_schema(namespace)?.items;
        let declarations: BTreeMap<_, _> = proposed_items
            .iter()
            .map(|item| (declaration_key(item), item))
            .collect();
        for item in &base_items {
            let (kind, name) = declaration_key(item);
            if declarations
                .get(&(kind, name))
                .is_some_and(|candidate| !same_declaration(item, candidate))
            {
                return Err(SpaceSchemaRefusal::DeclarationConflict {
                    kind,
                    name: name.to_owned(),
                }
                .into());
            }
        }
        Ok(Self::Merge(base.merged(&proposal)))
    }

    fn validate(&self) -> Result<(), SpaceSchemaInvalid> {
        match self {
            Self::Merge(decls) if decls.is_empty() => Err(SpaceSchemaInvalid::EmptyMerge),
            Self::Merge(_) | Self::Replace(_) => Ok(()),
            Self::Drop { qualified_names } => {
                let unique: std::collections::HashSet<_> = qualified_names.iter().collect();
                if qualified_names.is_empty()
                    || qualified_names.len() > MAX_SPACE_DROP_NAMES
                    || unique.len() != qualified_names.len()
                {
                    return Err(SpaceSchemaInvalid::DropNames);
                }
                Ok(())
            }
        }
    }

    fn resulting_overlay<'a>(
        &'a self,
        prior: Option<&SpaceSchemaDecls>,
    ) -> Result<Cow<'a, SpaceSchemaDecls>, SpaceSchemaRefusal> {
        match self {
            Self::Merge(declarations) => {
                let Some(old) = prior else {
                    return Ok(Cow::Borrowed(declarations));
                };
                for (name, group) in declarations.label_groups() {
                    if old
                        .label_group(name)
                        .is_some_and(|existing| existing != group)
                    {
                        return Err(SpaceSchemaRefusal::DeclarationConflict {
                            kind: "label group",
                            name: name.to_string(),
                        });
                    }
                }
                Ok(Cow::Owned(old.merged(declarations)))
            }
            Self::Replace(declarations) => Ok(Cow::Borrowed(declarations)),
            Self::Drop { qualified_names } => prior
                .ok_or_else(|| SpaceSchemaRefusal::NotDeclared(qualified_names[0].to_string()))?
                .without(qualified_names)
                .map(Cow::Owned)
                .map_err(|name| SpaceSchemaRefusal::NotDeclared(name.to_string())),
        }
    }
}

/// The mode a request names; its byte is stored in the request's receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceSchemaModeKind {
    Merge,
    Replace,
    Drop,
}

impl SpaceSchemaModeKind {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Merge => 1,
            Self::Replace => 2,
            Self::Drop => 3,
        }
    }

    #[must_use]
    pub const fn from_u8(byte: u8) -> Option<Self> {
        Some(match byte {
            1 => Self::Merge,
            2 => Self::Replace,
            3 => Self::Drop,
            _ => return None,
        })
    }
}

/// Who asked for a schema change, when, and under which request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceSchemaOrigin {
    pub identity: SpaceIdentity,
    pub namespace: NamespaceId,
    pub request_id: RequestId,
    /// Nonzero; it binds the request id to the request's content.
    pub request_digest: [u8; 32],
    pub at_unix_nanos: u64,
}

/// One validated schema change, ready to check and commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceSchemaRequest {
    origin: SpaceSchemaOrigin,
    mode: SpaceSchemaMode,
    expected_version: u32,
}

impl SpaceSchemaRequest {
    /// Refuses a system namespace, a zero digest, version 0, an empty merge,
    /// and a drop naming no declaration, a repeated one or more than
    /// [`MAX_SPACE_DROP_NAMES`].
    pub fn new(
        origin: SpaceSchemaOrigin,
        mode: SpaceSchemaMode,
        expected_version: u32,
    ) -> Result<Self, SpaceSchemaInvalid> {
        if origin.namespace.is_system() {
            return Err(SpaceSchemaInvalid::SystemNamespace);
        }
        if origin.request_digest == [0; 32] {
            return Err(SpaceSchemaInvalid::ZeroDigest);
        }
        if expected_version == 0 {
            return Err(SpaceSchemaInvalid::ZeroVersion);
        }
        mode.validate()?;
        Ok(Self {
            origin,
            mode,
            expected_version,
        })
    }

    #[must_use]
    pub fn origin(&self) -> &SpaceSchemaOrigin {
        &self.origin
    }
    #[must_use]
    pub fn mode(&self) -> &SpaceSchemaMode {
        &self.mode
    }
    /// The version this request creates for its space.
    #[must_use]
    pub fn expected_version(&self) -> u32 {
        self.expected_version
    }

    fn scope(&self) -> RowScope {
        RowScope::from_bytes(
            self.origin.namespace.raw(),
            self.origin.identity.space().into(),
        )
    }
}

/// How applying a schema record ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceSchemaOutcome {
    /// The record created this schema version for the space.
    Applied { version: u32 },
    /// The receipt already held this request; the version it created is
    /// returned and nothing changed.
    ExactRepeat { version: u32 },
}

/// The result of preparing a schema request on the exact-space owner.
#[derive(Debug)]
pub enum SpaceSchemaPreparation {
    Ready(Box<SealedSchemaActivation>),
    ExactRepeat(SpaceSchemaReceipt),
}

/// A checked effective result and the record that seals its publication.
#[derive(Debug)]
pub struct SealedSchemaActivation {
    activation: PreparedSchemaActivation,
    record: SpaceSchemaPayload,
}

impl SealedSchemaActivation {
    pub fn activation(&self) -> &PreparedSchemaActivation {
        &self.activation
    }

    pub fn record(&self) -> &SpaceSchemaPayload {
        &self.record
    }

    pub fn into_record(self) -> SpaceSchemaPayload {
        self.record
    }
}

/// Checks the proposal without publishing schema, registry, or queue rows.
pub fn check_space_schema(
    txn: &StatementWriteTransaction,
    request: &SpaceSchemaRequest,
) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
    let cutoff = Lsn(next_lsn(txn)?.saturating_sub(1));
    match prepare_schema_activation(txn, request, SchemaSnapshotLimits::EMBEDDED, cutoff)? {
        SpaceSchemaPreparation::Ready(sealed) => Ok(SpaceSchemaOutcome::Applied {
            version: sealed.activation.revision(),
        }),
        SpaceSchemaPreparation::ExactRepeat(receipt) => Ok(SpaceSchemaOutcome::ExactRepeat {
            version: receipt.version(),
        }),
    }
}

/// Prepares and commits a schema request in the same owner transaction.
pub fn commit_space_schema(
    txn: StatementWriteTransaction,
    request: &SpaceSchemaRequest,
    lsn: Lsn,
) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
    require_record_lsn(lsn)?;
    let cutoff = Lsn(next_lsn(&txn)?.saturating_sub(1));
    match prepare_schema_activation(&txn, request, SchemaSnapshotLimits::EMBEDDED, cutoff)? {
        SpaceSchemaPreparation::Ready(sealed) => {
            apply_schema_activation(txn, sealed.record(), lsn, SchemaSnapshotLimits::EMBEDDED)
        }
        SpaceSchemaPreparation::ExactRepeat(receipt) => Ok(SpaceSchemaOutcome::ExactRepeat {
            version: receipt.version(),
        }),
    }
}

/// Checks the current exact owner and revision before yielding a schema WAL record.
/// The accepted write frontier comes from the same serialized owner snapshot.
pub fn prepare_schema_activation(
    txn: &StatementWriteTransaction,
    request: &SpaceSchemaRequest,
    limits: SchemaSnapshotLimits,
    accepted_frontier: Lsn,
) -> Result<SpaceSchemaPreparation, SpaceSchemaError> {
    let scope = request.scope();
    require_owner(txn, request.origin.identity, scope)?;
    if let Some(receipt) = receipt::repeat_version(txn, request)? {
        return Ok(SpaceSchemaPreparation::ExactRepeat(receipt));
    }

    let current = CurrentSchema::load(txn, request.origin.identity, scope, limits)?;
    current.require_version(request.expected_version)?;
    let declarations = request.mode.resulting_overlay(current.declarations())?;
    declarations
        .check_bounds()
        .map_err(|(kind, limit)| SpaceSchemaRefusal::TooMany { kind, limit })?;
    let overlay = overlay_document(&declarations)?;
    let scan = scan_upper(txn, scope)?
        .map(|upper| SchemaScanStart::new(upper, accepted_frontier))
        .transpose()?;
    let activation = current.prepare(request.expected_version, overlay.as_ref(), limits, scan)?;
    let snapshot = activation.snapshot();
    if activation.rebuild().is_some() {
        check_vocabulary(
            txn,
            scope,
            request.mode.kind(),
            &current.snapshot,
            snapshot,
            &declarations,
        )?;
    }
    let scan = scan.filter(|_| activation.rebuild().is_some());
    let record = seal_activation(request, &declarations, snapshot, scan)?;
    Ok(SpaceSchemaPreparation::Ready(Box::new(
        SealedSchemaActivation { activation, record },
    )))
}

/// Applies a synced activation. Replaying a previously committed request cannot
/// restore its generation or move the owner's WAL position backward.
pub fn apply_schema_activation(
    txn: StatementWriteTransaction,
    record: &SpaceSchemaPayload,
    lsn: Lsn,
    limits: SchemaSnapshotLimits,
) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
    let next = require_record_lsn(lsn)?;
    let scope = RowScope::new(record.local_namespace(), record.identity().space());
    require_owner(&txn, record.identity(), scope)?;
    let (request, sealed, declarations) = open_activation(record)?;
    if let Some(receipt) = receipt::repeat_version(&txn, &request)? {
        if !receipt_matches_activation(&receipt, &request, &sealed, lsn) {
            return Err(SpaceSchemaCorruption::ActivationMismatch.into());
        }
        return Ok(SpaceSchemaOutcome::ExactRepeat {
            version: receipt.version(),
        });
    }
    let frontier = next_lsn(&txn)?;
    if lsn.raw() < frontier {
        return Err(SpaceSchemaCorruption::ActivationMismatch.into());
    }

    let current = CurrentSchema::load(&txn, record.identity(), scope, limits)?;
    current.require_version(sealed.expected_version())?;
    if matches!(
        request.mode(),
        SpaceSchemaMode::Merge(_) | SpaceSchemaMode::Drop { .. }
    ) && request
        .mode
        .resulting_overlay(current.declarations())?
        .as_ref()
        != &declarations
    {
        return Err(SpaceSchemaCorruption::ActivationMismatch.into());
    }
    let overlay = overlay_document(&declarations)?;
    let activation = current.prepare(
        sealed.expected_version(),
        overlay.as_ref(),
        limits,
        sealed.rebuild(),
    )?;
    let snapshot = activation.snapshot();
    if snapshot.effective_epoch() != sealed.effective_epoch()
        || snapshot.generation_id() != sealed.schema_generation_id()
    {
        return Err(SpaceSchemaCorruption::ActivationMismatch.into());
    }
    if let Some(rebuild) = activation.rebuild() {
        let bound = sealed.rebuild();
        if bound.map(SchemaScanStart::upper) != scan_upper(&txn, scope)?
            || bound.is_some_and(|start| {
                let cutoff = start.cutoff_lsn();
                cutoff >= lsn || cutoff.raw() < frontier.saturating_sub(1)
            })
        {
            return Err(SpaceSchemaCorruption::ActivationMismatch.into());
        }
        let retired = check_vocabulary(
            &txn,
            scope,
            request.mode.kind(),
            &current.snapshot,
            snapshot,
            &declarations,
        )?;
        publish_registry(&txn, scope, &request, overlay.as_ref(), &retired)?;
        txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?
            .insert(
                (),
                (
                    snapshot.effective_epoch(),
                    *snapshot.generation_id().as_bytes(),
                ),
            )?;
        rebuild.start(&txn, record.identity(), record.local_namespace())?;
    } else if sealed.rebuild().is_some() {
        return Err(SpaceSchemaCorruption::ActivationMismatch.into());
    }

    let version = activation.revision();
    let prior = current.declarations();
    let stored = if activation.rebuild().is_some() {
        &declarations
    } else {
        prior.unwrap_or(&declarations)
    };
    store::write(&txn, scope, prior, version, stored)?;
    receipt::write(
        &txn,
        &request,
        lsn,
        version,
        snapshot.effective_epoch(),
        snapshot.generation_id(),
    )?;
    txn.open_table(NEXT_LSN_TABLE)?.insert((), next)?;
    txn.commit()?;
    Ok(SpaceSchemaOutcome::Applied { version })
}

/// Verifies a sealed activation in a committed repair prefix without applying it.
pub fn verify_schema_activation_receipt(
    txn: &ReadTransaction,
    record: &SpaceSchemaPayload,
    lsn: Lsn,
) -> Result<bool, SpaceSchemaError> {
    let (request, sealed, _) = open_activation(record)?;
    let receipt = read_space_schema_receipt(
        txn,
        record.identity(),
        record.local_namespace(),
        record.request_id(),
    )?;
    Ok(receipt.is_some_and(|receipt| receipt_matches_activation(&receipt, &request, &sealed, lsn)))
}

fn receipt_matches_activation(
    receipt: &SpaceSchemaReceipt,
    request: &SpaceSchemaRequest,
    sealed: &SchemaActivationRecord,
    lsn: Lsn,
) -> bool {
    receipt.request_digest() == request.origin().request_digest
        && receipt.mode() == request.mode().kind()
        && receipt.version() == sealed.expected_version()
        && receipt.effective_epoch() == sealed.effective_epoch()
        && receipt.schema_generation_id() == sealed.schema_generation_id()
        && receipt.lsn() == lsn
}

fn require_record_lsn(lsn: Lsn) -> Result<u64, SpaceSchemaError> {
    lsn.raw()
        .checked_add(1)
        .filter(|_| lsn != Lsn::ZERO)
        .ok_or(SpaceSchemaError::MissingLsn)
}

fn next_lsn(txn: &WriteTransaction) -> Result<u64, SpaceSchemaError> {
    Ok(txn
        .open_table(NEXT_LSN_TABLE)?
        .get(())?
        .map_or(0, |row| row.value()))
}

fn require_owner(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
) -> Result<(), SpaceSchemaError> {
    let owners = txn.open_table(OWNER_TABLE)?;
    let owner = owners
        .get(OWNER_KEY)?
        .ok_or(SpaceSchemaCorruption::WrongOwner)?;
    let bytes = owner.value();
    if bytes.len() != 64
        || bytes.get(..16) != Some(identity.namespace().as_bytes())
        || bytes.get(16..32) != Some(identity.space().0.as_bytes())
        || bytes.get(32..48) != Some(identity.generation().as_bytes())
    {
        return Err(SpaceSchemaCorruption::WrongOwner.into());
    }
    let spaces = txn.open_table(SPACES_TABLE)?;
    let key = space_key(scope.namespace_id, scope.space_id_bytes);
    if !spaces
        .get(key)?
        .is_some_and(|row| row.value().activity == SpaceActivity::Active)
    {
        return Err(SpaceSchemaCorruption::WrongOwner.into());
    }
    Ok(())
}

fn scan_upper(
    txn: &WriteTransaction,
    scope: RowScope,
) -> Result<Option<MemoryId>, SpaceSchemaError> {
    let members = txn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let lower = (scope.namespace_id, scope.space_id_bytes, [0; 16]);
    let upper = (scope.namespace_id, scope.space_id_bytes, [u8::MAX; 16]);
    let last = members.range(lower..=upper)?.next_back().transpose()?;
    Ok(last.map(|(key, _)| MemoryId::from_be_bytes(key.value().2)))
}

struct CurrentSchema {
    stored: Option<ActiveSpaceSchema>,
    snapshot: ActiveSchemaSnapshot,
}

impl CurrentSchema {
    fn load(
        txn: &WriteTransaction,
        identity: SpaceIdentity,
        scope: RowScope,
        limits: SchemaSnapshotLimits,
    ) -> Result<Self, SpaceSchemaError> {
        let stored = store::read(&txn.open_table(store::SCHEMAS)?, scope)?;
        Self::from_rows(
            identity,
            stored,
            &txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?,
            limits,
        )
    }

    fn from_rows(
        identity: SpaceIdentity,
        stored: Option<ActiveSpaceSchema>,
        generations: &impl ReadableTable<(), (u64, [u8; 32])>,
        limits: SchemaSnapshotLimits,
    ) -> Result<Self, SpaceSchemaError> {
        let (epoch, id) = generations
            .get(())?
            .ok_or(SpaceSchemaCorruption::SchemaEncoding)?
            .value();
        if epoch != 0 && stored.is_none() {
            return Err(SpaceSchemaCorruption::ActivationMismatch.into());
        }
        let system = system_declarations()?;
        let overlay = stored
            .as_ref()
            .map(|row| overlay_document(row.decls()))
            .transpose()?
            .flatten();
        let snapshot = if epoch == 0 && overlay.is_none() {
            system.baseline().initial(identity)?
        } else {
            ActiveSchemaSnapshot::compose(
                identity,
                epoch,
                Arc::clone(system.baseline()),
                overlay.as_ref(),
                limits,
            )?
        };
        if snapshot.generation_id().as_bytes() != &id {
            return Err(SpaceSchemaCorruption::ActivationMismatch.into());
        }
        Ok(Self { stored, snapshot })
    }

    fn declarations(&self) -> Option<&SpaceSchemaDecls> {
        self.stored.as_ref().map(ActiveSpaceSchema::decls)
    }

    fn version(&self) -> u32 {
        self.stored.as_ref().map_or(0, ActiveSpaceSchema::version)
    }

    fn require_version(&self, expected: u32) -> Result<(), SpaceSchemaError> {
        let next = self
            .version()
            .checked_add(1)
            .ok_or(ActiveSchemaError::RevisionExhausted)?;
        if expected != next {
            return Err(SpaceSchemaRefusal::VersionMismatch { expected, next }.into());
        }
        Ok(())
    }

    fn prepare(
        &self,
        expected_version: u32,
        overlay: Option<&Schema>,
        limits: SchemaSnapshotLimits,
        scan: Option<SchemaScanStart>,
    ) -> Result<PreparedSchemaActivation, SpaceSchemaError> {
        Ok(PreparedSchemaActivation::prepare(
            &self.snapshot,
            self.version(),
            expected_version,
            overlay,
            limits,
            scan,
        )?)
    }
}

fn overlay_document(declarations: &SpaceSchemaDecls) -> Result<Option<Schema>, SpaceSchemaError> {
    let name = declarations
        .entity_types()
        .next()
        .or_else(|| declarations.label_groups().next().map(|(name, _)| name))
        .or_else(|| declarations.predicates().next().map(PredicateDecl::name))
        .or_else(|| {
            declarations
                .relation_types()
                .next()
                .map(RelationTypeDecl::name)
        });
    name.map(|name| declarations.to_schema(name.namespace()))
        .transpose()
        .map_err(Into::into)
}

fn seal_activation(
    request: &SpaceSchemaRequest,
    declarations: &SpaceSchemaDecls,
    snapshot: &ActiveSchemaSnapshot,
    scan: Option<SchemaScanStart>,
) -> Result<SpaceSchemaPayload, SpaceSchemaError> {
    let mut overlay = vec![request.mode.kind().as_u8()];
    if let SpaceSchemaMode::Drop { qualified_names } = &request.mode {
        overlay.extend_from_slice(&(qualified_names.len() as u32).to_le_bytes());
        for name in qualified_names {
            store::put_name(&mut overlay, name.as_str())?;
        }
    }
    store::put_decls(&mut overlay, declarations)?;
    let sealed = SchemaActivationRecord::new(
        request.expected_version,
        snapshot.effective_epoch(),
        snapshot.generation_id(),
        overlay,
        scan,
    )?;
    let origin = request.origin();
    Ok(SpaceSchemaPayload::new_activation(
        origin.identity,
        origin.namespace,
        origin.request_id,
        origin.at_unix_nanos,
        origin.request_digest,
        &sealed,
    )?)
}

fn open_activation(
    record: &SpaceSchemaPayload,
) -> Result<(SpaceSchemaRequest, SchemaActivationRecord, SpaceSchemaDecls), SpaceSchemaError> {
    let (request_digest, sealed) = record.activation_record()?;
    let mut reader = store::Reader::new(sealed.overlay());
    let kind = reader
        .u8()
        .and_then(SpaceSchemaModeKind::from_u8)
        .ok_or(SpaceSchemaBodyError::Malformed)?;
    let qualified_names = if kind == SpaceSchemaModeKind::Drop {
        let count = reader.u32().ok_or(SpaceSchemaBodyError::Malformed)? as usize;
        if count == 0 || count > MAX_SPACE_DROP_NAMES {
            return Err(SpaceSchemaInvalid::DropNames.into());
        }
        (0..count)
            .map(|_| {
                let name = reader.name().ok_or(SpaceSchemaBodyError::Malformed)?;
                Ok(QualifiedName::new(name)?)
            })
            .collect::<Result<Vec<_>, SpaceSchemaError>>()?
    } else {
        Vec::new()
    };
    let declarations = store::read_decls(&mut reader).ok_or(SpaceSchemaBodyError::Malformed)?;
    if !reader.is_empty() {
        return Err(SpaceSchemaBodyError::Malformed.into());
    }
    let mode = match kind {
        SpaceSchemaModeKind::Merge => SpaceSchemaMode::Merge(declarations.clone()),
        SpaceSchemaModeKind::Replace => SpaceSchemaMode::Replace(declarations.clone()),
        SpaceSchemaModeKind::Drop => SpaceSchemaMode::Drop { qualified_names },
    };
    let origin = SpaceSchemaOrigin {
        identity: record.identity(),
        namespace: record.local_namespace(),
        request_id: record.request_id(),
        request_digest,
        at_unix_nanos: record.at_unix_nanos(),
    };
    let request = SpaceSchemaRequest::new(origin, mode, sealed.expected_version())?;
    Ok((request, sealed, declarations))
}

#[derive(Default)]
struct RetiredVocabulary<'a> {
    predicates: BTreeMap<u32, &'a str>,
    relations: BTreeMap<u32, &'a str>,
}

const PROJECTIONS: TableDefinition<[u8; 17], ()> =
    TableDefinition::new("__space_schema_projections");

/// A statement or relation owned by an assertion set.
#[derive(Clone, Copy, Debug)]
pub enum SchemaProjection {
    Statement(StatementId),
    Relation(RelationId),
}

impl SchemaProjection {
    fn key(self) -> [u8; 17] {
        let (tag, id) = match self {
            Self::Statement(id) => (1, id.to_bytes()),
            Self::Relation(id) => (2, id.to_bytes()),
        };
        let mut key = [0; 17];
        key[0] = tag;
        key[1..].copy_from_slice(&id);
        key
    }
}

/// Records assertion projection ownership alongside the row it describes.
pub fn record_schema_projection(
    txn: &WriteTransaction,
    projection: SchemaProjection,
) -> Result<(), SpaceSchemaError> {
    txn.open_table(PROJECTIONS)?.insert(projection.key(), ())?;
    Ok(())
}

/// Releases assertion projection ownership when its row is physically removed.
pub fn remove_schema_projection(
    txn: &WriteTransaction,
    projection: SchemaProjection,
) -> Result<(), SpaceSchemaError> {
    txn.open_table(PROJECTIONS)?.remove(projection.key())?;
    Ok(())
}

fn check_vocabulary<'a>(
    txn: &WriteTransaction,
    scope: RowScope,
    mode: SpaceSchemaModeKind,
    prior: &'a ActiveSchemaSnapshot,
    next: &ActiveSchemaSnapshot,
    declarations: &SpaceSchemaDecls,
) -> Result<RetiredVocabulary<'a>, SpaceSchemaError> {
    let mut retired = RetiredVocabulary::default();
    let next: BTreeMap<_, _> = next
        .declarations()
        .iter()
        .map(|item| (declaration_key(item), item))
        .collect();
    let predicates = txn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
    let relations = txn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    for item in prior.declarations() {
        // The merge rule checks authored groups before composing the effective prompts.
        if matches!(item, SchemaItem::DetectionLabelGroup(_)) {
            continue;
        }
        let (kind, name) = declaration_key(item);
        if next
            .get(&(kind, name))
            .is_some_and(|candidate| same_declaration(item, candidate))
        {
            continue;
        }
        check_vocabulary_change(mode, kind, name)?;
        match item {
            SchemaItem::Predicate(_) => {
                let id = predicates
                    .get((scope.space_id_bytes, name))?
                    .ok_or(SpaceSchemaCorruption::SchemaEncoding)?;
                retired.predicates.insert(id.value(), name);
            }
            SchemaItem::RelationType(_) => {
                let id = relations
                    .get((scope.space_id_bytes, name))?
                    .ok_or(SpaceSchemaCorruption::SchemaEncoding)?;
                retired.relations.insert(id.value(), name);
            }
            _ => {}
        }
    }

    drop(predicates);
    check_predicate_adoptions(txn, scope, declarations)?;

    let projections = txn.open_table(PROJECTIONS)?;
    if !retired.predicates.is_empty() {
        for row in txn.open_statement_rows()?.iter()? {
            let (id, row) = row?;
            let Some(name) = retired.predicates.get(&row.value().predicate_id) else {
                continue;
            };
            if projections
                .get(SchemaProjection::Statement(id.value().into()).key())?
                .is_none()
            {
                return Err(vocabulary_in_use("predicate", name));
            }
        }
    }
    if !retired.relations.is_empty() {
        for row in txn.open_table(RELATION_METADATA_TABLE)?.iter()? {
            let (id, row) = row?;
            let Some(name) = retired.relations.get(&row.value().relation_type_id) else {
                continue;
            };
            if projections
                .get(SchemaProjection::Relation(id.value().into()).key())?
                .is_none()
            {
                return Err(vocabulary_in_use("relation type", name));
            }
        }
    }
    Ok(retired)
}

fn check_predicate_adoptions(
    txn: &WriteTransaction,
    scope: RowScope,
    declarations: &SpaceSchemaDecls,
) -> Result<(), SpaceSchemaError> {
    let bindings = txn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
    let predicates = txn.open_table(PREDICATES_TABLE)?;
    let index = txn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
    let entities = txn.open_table(ENTITIES_TABLE)?;
    let rows = txn.open_statement_rows()?;
    for declaration in declarations.predicates() {
        let name = declaration.name().as_str();
        let Some(id) = bindings.get((scope.space_id_bytes, name))? else {
            continue;
        };
        let id = id.value();
        let predicate = predicates
            .get(id)?
            .ok_or(SpaceSchemaError::UnknownPredicate(PredicateId::from(id)))?;
        if predicate.value().origin().is_schema_declared() {
            continue;
        }
        let object = adoption_object_constraint(txn, scope, declarations, declaration)?;
        let check = |row: &StatementMetadata| -> Result<(), SpaceSchemaError> {
            if let Some(object) = object {
                if statement_conforms(&entities, declaration.kind(), object, row)? {
                    return Ok(());
                }
            }
            Err(SpaceSchemaRefusal::AdoptionViolated {
                predicate: name.to_owned(),
                statement: StatementId::from(row.statement_id_bytes),
            }
            .into())
        };
        let start = (scope.namespace_id, scope.space_id_bytes, id, [0; 16]);
        let end = (scope.namespace_id, scope.space_id_bytes, id, [u8::MAX; 16]);
        for entry in index.range(start..=end)? {
            let (key, _) = entry?;
            if let Some(row) = rows.get(key.value().3)? {
                check(&row.value())?;
            }
        }
    }
    Ok(())
}

/// A newly declared entity type with no exact binding has no existing instances.
fn adoption_object_constraint(
    txn: &WriteTransaction,
    scope: RowScope,
    declarations: &SpaceSchemaDecls,
    declaration: &PredicateDecl,
) -> Result<Option<ObjectConstraint>, SpaceSchemaError> {
    let object = &declaration.definition().object;
    let Some(name) = declared_object_entity_type(object) else {
        return Ok(Some(ObjectConstraint::from(object_type_constraint_byte(
            object,
        ))));
    };
    let namespace = declaration.name().namespace();
    let (owner, local) = name.split_once(':').unwrap_or((namespace, name));
    if owner == namespace
        && declarations
            .entity_types()
            .any(|name| name.local_name() == local)
    {
        let types = txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        let id = types.get((scope.namespace_id, scope.space_id_bytes, local))?;
        return Ok(id.map(|id| ObjectConstraint::entity(id.value())));
    }
    let type_scope = if owner == SYSTEM_SCHEMA_NAMESPACE {
        TypeScope::base(NamespaceId::SYSTEM.raw())
    } else {
        TypeScope::space(scope.namespace_id, scope.space_id_bytes)
    };
    let entity_type = entity_type_lookup(txn, type_scope, local)
        .map_err(SchemaApplyError::from)?
        .filter(|entity| !name.contains(':') || entity.namespace_id == type_scope.namespace_id());
    Ok(Some(ObjectConstraint::entity(
        entity_type.map_or(0, |entity| entity.id().raw()),
    )))
}

fn declaration_key(item: &SchemaItem) -> (&'static str, &str) {
    match item {
        SchemaItem::EntityType(item) => ("entity type", &item.name),
        SchemaItem::DetectionLabelGroup(item) => ("label group", &item.name),
        SchemaItem::Predicate(item) => ("predicate", &item.name),
        SchemaItem::RelationType(item) => ("relation type", &item.name),
        SchemaItem::Extractor(item) => ("extractor", &item.name),
        SchemaItem::Kind(item) => ("kind", &item.name),
    }
}

fn same_declaration(prior: &SchemaItem, next: &SchemaItem) -> bool {
    fn canonical(item: &SchemaItem) -> String {
        render_schema(&Schema {
            namespace: String::new(),
            items: vec![item.clone()],
            source: None,
        })
    }

    prior == next || canonical(prior) == canonical(next)
}

fn check_vocabulary_change(
    mode: SpaceSchemaModeKind,
    kind: &'static str,
    name: &str,
) -> Result<(), SpaceSchemaError> {
    if mode == SpaceSchemaModeKind::Merge {
        return Err(SpaceSchemaRefusal::DeclarationConflict {
            kind,
            name: name.to_owned(),
        }
        .into());
    }
    Ok(())
}

fn vocabulary_in_use(kind: &'static str, name: &str) -> SpaceSchemaError {
    SpaceSchemaRefusal::VocabularyInUse {
        kind,
        name: name.to_owned(),
    }
    .into()
}

/// Retire lookup bindings while keeping their registry rows readable by ID.
fn publish_registry(
    txn: &WriteTransaction,
    scope: RowScope,
    request: &SpaceSchemaRequest,
    overlay: Option<&Schema>,
    retired: &RetiredVocabulary<'_>,
) -> Result<(), SpaceSchemaError> {
    {
        let mut predicates = txn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
        for &name in retired.predicates.values() {
            predicates.remove((scope.space_id_bytes, name))?;
        }
        let mut relations = txn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
        for &name in retired.relations.values() {
            relations.remove((scope.space_id_bytes, name))?;
        }
    }
    if let Some(overlay) = overlay {
        let system = system_declarations()?;
        let validated = active::validate_registry_overlay(overlay, system.schema().as_schema())
            .map_err(ActiveSchemaError::Validation)?;
        apply_space_schema_definitions(
            txn,
            &validated,
            scope,
            request.expected_version,
            request.origin.at_unix_nanos,
        )?;
    }
    Ok(())
}

/// `scope`'s active schema, or `None` when the space declared none.
pub fn read_space_schema(
    rtxn: &ReadTransaction,
    scope: RowScope,
) -> Result<Option<ActiveSpaceSchema>, SpaceSchemaError> {
    store::read(&rtxn.open_table(store::SCHEMAS)?, scope)
}

/// `scope`'s active schema read inside a write transaction, or `None` when
/// the space declared none.
pub fn read_space_schema_inside_wtxn(
    wtxn: &WriteTransaction,
    scope: RowScope,
) -> Result<Option<ActiveSpaceSchema>, SpaceSchemaError> {
    store::read(&wtxn.open_table(store::SCHEMAS)?, scope)
}

/// The checked effective schema of the exact owner pinned by this transaction.
pub fn read_active_schema_snapshot(
    rtxn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    limits: SchemaSnapshotLimits,
) -> Result<ActiveSchemaSnapshot, SpaceSchemaError> {
    if scope.space() != identity.space() {
        return Err(SpaceSchemaCorruption::WrongOwner.into());
    }
    let stored = read_space_schema(rtxn, scope)?;
    let generations = rtxn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?;
    Ok(CurrentSchema::from_rows(identity, stored, &generations, limits)?.snapshot)
}

/// Classify a stored statement against the active vocabulary in its scope.
pub fn statement_outside_active_schema(
    rtxn: &ReadTransaction,
    statement: &crate::tables::statement::StatementMetadata,
) -> Result<bool, SpaceSchemaError> {
    let scope = statement.scope();
    let predicate = rtxn
        .open_table(PREDICATES_TABLE)?
        .get(&statement.predicate_id)?
        .map(|row| row.value())
        .ok_or(SpaceSchemaError::UnknownPredicate(PredicateId::from(
            statement.predicate_id,
        )))?;
    if predicate.namespace == SYSTEM_SCHEMA_NAMESPACE {
        return Ok(false);
    }
    if scope.space_id_bytes != SPACE_BASE {
        if let Some(schema) = read_space_schema(rtxn, scope)? {
            let name = format!("{}:{}", predicate.namespace, predicate.name);
            let bindings = rtxn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
            return Ok(schema.decls().predicate(&name).is_none()
                || bindings
                    .get((scope.space_id_bytes, name.as_str()))?
                    .is_none_or(|id| id.value() != statement.predicate_id));
        }
    }
    let decl_scope = DeclScope::space(&predicate.namespace, scope.space_id_bytes);
    let Some(schema) = crate::schema::store::effective_schema(rtxn, decl_scope)? else {
        return Ok(false);
    };
    Ok(!schema.schema().items.iter().any(|item| {
        matches!(item, brain_protocol::schema::SchemaItem::Predicate(decl) if decl.name == predicate.name)
    }))
}

/// `predicate` as the truth ladder weighs it in `scope`: a predicate the
/// space's schema declares is single-valued and volatile exactly as declared;
/// any other, and every predicate at a namespace base, is the registry row.
/// A stored declaration that does not decode fails the read.
pub fn space_declared_predicate(
    wtxn: &WriteTransaction,
    scope: RowScope,
    mut predicate: Predicate,
) -> Result<Predicate, StatementOpError> {
    if scope.space_id_bytes == SPACE_BASE {
        return Ok(predicate);
    }
    let qname = format!("{}:{}", predicate.namespace, predicate.name);
    let bindings = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
    if bindings
        .get((scope.space_id_bytes, qname.as_str()))?
        .is_none_or(|id| id.value() != predicate.id.raw())
    {
        return Ok(predicate);
    }
    let overlay = wtxn.open_table(store::PREDICATES)?;
    let declared = store::predicate(&overlay, scope, &qname).map_err(statement_error)?;
    if let Some(row) = declared {
        predicate.is_stateful = row.cardinality == PredicateCardinality::Single;
        predicate.volatile = row.volatile;
    }
    Ok(predicate)
}

/// What a space's active schema says about a claim's predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpacePredicateRule {
    /// A space without an active schema, and a namespace base, admit every
    /// predicate with every kind.
    Open,
    /// The active schema declares the predicate. `Some(kind)` admits only
    /// claims of that kind; `None` admits every kind.
    Declared { kind: Option<StatementKind> },
    /// The active schema does not declare the predicate, so a claim naming
    /// it is refused.
    Undeclared,
}

/// The rule `scope`'s active schema sets for a claim naming `qname`. A
/// stored declaration that does not decode fails the read.
pub fn space_predicate_rule(
    wtxn: &WriteTransaction,
    scope: RowScope,
    qname: &str,
) -> Result<SpacePredicateRule, StatementOpError> {
    if scope.space_id_bytes == SPACE_BASE {
        return Ok(SpacePredicateRule::Open);
    }
    let (namespace, space) = (scope.namespace_id, scope.space_id_bytes);
    let schemas = wtxn.open_table(store::SCHEMAS)?;
    if schemas.get(&(namespace, space))?.is_none() {
        return Ok(SpacePredicateRule::Open);
    }
    let overlay = wtxn.open_table(store::PREDICATES)?;
    let declared = store::predicate(&overlay, scope, qname).map_err(statement_error)?;
    Ok(declared.map_or(SpacePredicateRule::Undeclared, |row| {
        SpacePredicateRule::Declared { kind: row.kind }
    }))
}

fn statement_error(error: SpaceSchemaError) -> StatementOpError {
    match error {
        SpaceSchemaError::Storage(error) => StatementOpError::Storage(error),
        SpaceSchemaError::Table(error) => StatementOpError::Table(error),
        _ => StatementOpError::DecodeFailed,
    }
}

/// Creates the space schema tables in `wtxn`, so a read transaction finds
/// them on a fresh generation.
pub fn materialize_space_schema_tables(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    store::materialize(wtxn)?;
    wtxn.open_table(receipt::RECEIPTS)?;
    wtxn.open_table(PROJECTIONS)?;
    Ok(())
}
