//! Schema overlays declared per space.
//!
//! A space's schema lives in its own generation, scoped to that space, so the
//! predicates its claims and extractions intern carry the cardinality and
//! volatility the space declared. Each upload, replace or drop is one
//! `SpaceSchema` WAL record carrying the validated schema and the validator
//! version that accepted it; replay applies the record and never re-validates
//! text, so a newer validator cannot change history.
//!
//! A record names the version it expects to create. The apply refuses when
//! the space's next version is a different one, and a repeat of the request
//! id is answered from its receipt: the same digest and mode is an exact
//! repeat, anything else under that id is corruption.
//!
//! A space schema declares entity types, predicates and relation types under
//! names outside the reserved `brain` namespace, each category within its
//! bound. A declared predicate's cardinality and volatility override the
//! predicate registry's for that space; an undeclared predicate keeps the
//! registry's, which leaves an open-vocabulary predicate multi-valued. A
//! claim in a space with an active schema must name a predicate that schema
//! declares, with the kind it declares when it declares one.

mod body;
mod decl;
mod receipt;
mod store;

#[cfg(test)]
mod tests;

use crate::StatementWriteTransaction;
use std::collections::{BTreeMap, BTreeSet};

use brain_core::{NamespaceId, Predicate, PredicateId, RequestId, StatementKind};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::relation::ops::relation_reference_count_by_type;
use crate::relation::types::relation_type_lookup_by_qname_wtxn;
use crate::schema::predicate::predicate_id_by_qname;
use crate::statement::crud::statement_any_reference_by_predicate;
use crate::statement::StatementOpError;
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::scope::{DeclScope, RowScope, SPACE_BASE};
use crate::tables::statement::{statement_flags, STATEMENTS_BY_PREDICATE_ID_TABLE};

pub use body::SpaceSchemaBodyError;
pub use decl::{
    PredicateCardinality, PredicateDecl, QualifiedName, RelationTypeDecl, SpaceSchemaDecls,
    MAX_SPACE_DROP_NAMES, MAX_SPACE_ENTITY_TYPES, MAX_SPACE_PREDICATES, MAX_SPACE_RELATION_TYPES,
};
pub use receipt::{read_space_schema_receipt, SpaceSchemaReceipt};
pub use store::ActiveSpaceSchema;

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
    #[error("relation type {relation:?} names undeclared entity type {endpoint:?}")]
    UndeclaredEndpoint { relation: String, endpoint: String },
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
    #[error("statement index names a statement with no row")]
    StatementIndex,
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
    /// Add the declarations, replacing same-named ones.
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

/// Runs `request` in `txn` and answers what committing it would answer. The
/// caller rolls `txn` back. A request id already on record answers the
/// version it created; under a different digest or mode it is corruption.
pub fn check_space_schema(
    txn: &StatementWriteTransaction,
    request: &SpaceSchemaRequest,
) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
    if let Some(version) = receipt::repeat_version(txn, request)? {
        return Ok(SpaceSchemaOutcome::ExactRepeat { version });
    }
    apply(txn, request, Admission::Check).map(|version| SpaceSchemaOutcome::Applied { version })
}

/// Applies `request` and its receipt, advances the generation's next LSN past
/// `lsn`, and commits `txn` as one atomic step. A refusal commits nothing. A
/// request id already on record changes nothing but the next LSN.
pub fn commit_space_schema(
    txn: StatementWriteTransaction,
    request: &SpaceSchemaRequest,
    lsn: Lsn,
) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
    if lsn.raw() == 0 {
        return Err(SpaceSchemaError::MissingLsn);
    }
    let outcome = match receipt::repeat_version(&txn, request)? {
        Some(version) => SpaceSchemaOutcome::ExactRepeat { version },
        None => {
            let version = apply(&txn, request, Admission::Accepted)?;
            receipt::write(&txn, request, lsn, version)?;
            SpaceSchemaOutcome::Applied { version }
        }
    };
    {
        let mut table = txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?;
        let current = table.get(&())?.map_or(0, |value| value.value());
        table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    }
    txn.commit()?;
    Ok(outcome)
}

enum Admission {
    Check,
    Accepted,
}

/// Writes the schema `request` produces and returns its version. Every check
/// runs before the first write.
fn apply(
    txn: &StatementWriteTransaction,
    request: &SpaceSchemaRequest,
    admission: Admission,
) -> Result<u32, SpaceSchemaError> {
    let scope = request.scope();
    let active = store::read(&txn.open_table(store::SCHEMAS)?, scope)?;
    let next_version = active
        .as_ref()
        .map_or(1, |active| active.version().saturating_add(1));
    if request.expected_version != next_version {
        return Err(SpaceSchemaRefusal::VersionMismatch {
            expected: request.expected_version,
            next: next_version,
        }
        .into());
    }
    let prior = active.as_ref().map(ActiveSpaceSchema::decls);
    let next = match &request.mode {
        SpaceSchemaMode::Merge(decls) => prior.map_or_else(|| decls.clone(), |p| p.merged(decls)),
        SpaceSchemaMode::Replace(decls) => decls.clone(),
        SpaceSchemaMode::Drop { qualified_names } => prior
            .ok_or_else(|| SpaceSchemaRefusal::NotDeclared(qualified_names[0].to_string()))?
            .without(qualified_names)
            .map_err(|name| SpaceSchemaRefusal::NotDeclared(name.to_string()))?,
    };
    next.check_bounds()
        .map_err(|(kind, limit)| SpaceSchemaRefusal::TooMany { kind, limit })?;
    if let Some((relation, endpoint)) = next.undeclared_endpoint() {
        return Err(SpaceSchemaRefusal::UndeclaredEndpoint { relation, endpoint }.into());
    }
    if let (Admission::Check, Some(prior), false) = (
        admission,
        prior,
        matches!(request.mode, SpaceSchemaMode::Drop { .. }),
    ) {
        check_vocabulary(txn, scope, &request.mode, prior, &next)?;
    }
    store::write(txn, scope, prior, next_version, &next)?;
    flag_statements_outside(txn, scope, prior, &next)?;
    Ok(next_version)
}

/// An additive change cannot redefine a declaration. A destructive change
/// can remove or redefine vocabulary only while no rows reference it.
fn check_vocabulary(
    txn: &WriteTransaction,
    scope: RowScope,
    mode: &SpaceSchemaMode,
    prior: &SpaceSchemaDecls,
    next: &SpaceSchemaDecls,
) -> Result<(), SpaceSchemaError> {
    for predicate in prior.predicates() {
        if next.predicate(predicate.name().as_str()) == Some(predicate) {
            continue;
        }
        check_vocabulary_change(
            scope,
            mode,
            "predicate",
            predicate.name(),
            |scope, local| match predicate_id_by_qname(txn, scope, local)? {
                Some(id) => Ok(statement_any_reference_by_predicate(txn, id)?),
                None => Ok(false),
            },
        )?;
    }
    let relations: BTreeMap<_, _> = next
        .relation_types()
        .map(|relation| (relation.name().as_str(), relation))
        .collect();
    for relation in prior.relation_types() {
        if relations.get(relation.name().as_str()).copied() == Some(relation) {
            continue;
        }
        check_vocabulary_change(
            scope,
            mode,
            "relation type",
            relation.name(),
            |scope, local| match relation_type_lookup_by_qname_wtxn(txn, scope, local)? {
                Some(row) => Ok(relation_reference_count_by_type(txn, row.id, 1)? != 0),
                None => Ok(false),
            },
        )?;
    }
    Ok(())
}

fn check_vocabulary_change(
    scope: RowScope,
    mode: &SpaceSchemaMode,
    kind: &'static str,
    name: &QualifiedName,
    in_use: impl FnOnce(DeclScope<'_>, &str) -> Result<bool, SpaceSchemaError>,
) -> Result<(), SpaceSchemaError> {
    if matches!(mode, SpaceSchemaMode::Merge(_)) {
        return Err(SpaceSchemaRefusal::DeclarationConflict {
            kind,
            name: name.local_name().to_owned(),
        }
        .into());
    }
    let (namespace, local) = name.as_str().split_once(':').expect("qualified name");
    if in_use(DeclScope::space(namespace, scope.space_id_bytes), local)? {
        return Err(SpaceSchemaRefusal::VocabularyInUse {
            kind,
            name: name.as_str().to_owned(),
        }
        .into());
    }
    Ok(())
}

/// Sets [`statement_flags::OUTSIDE_ACTIVE_SCHEMA`] on each of `scope`'s
/// statements whose predicate is in a namespace `prior` or `next` declares
/// predicates in and that `next` does not declare, and clears it on each
/// whose predicate `next` declares. The work is one seek per predicate the
/// space's statements use plus one row per statement under those namespaces.
fn flag_statements_outside(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    prior: Option<&SpaceSchemaDecls>,
    next: &SpaceSchemaDecls,
) -> Result<(), SpaceSchemaError> {
    let namespaces: BTreeSet<&str> = prior
        .into_iter()
        .flat_map(SpaceSchemaDecls::predicates)
        .chain(next.predicates())
        .filter_map(|decl| decl.name().as_str().split_once(':'))
        .map(|(namespace, _)| namespace)
        .collect();
    if namespaces.is_empty() {
        return Ok(());
    }
    let (namespace, space) = (scope.namespace_id, scope.space_id_bytes);
    let registry = txn.open_table(PREDICATES_TABLE)?;
    let by_predicate = txn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
    let mut statements = txn.open_statement_rows_mut()?;
    let mut from = 0u32;
    loop {
        let Some(first) = by_predicate
            .range((namespace, space, from, [0u8; 16])..=(namespace, space, u32::MAX, [0xFF; 16]))?
            .next()
        else {
            return Ok(());
        };
        let predicate = first?.0.value().2;
        let row = registry.get(&predicate)?.map(|row| row.value()).ok_or(
            SpaceSchemaError::UnknownPredicate(PredicateId::from(predicate)),
        )?;
        if namespaces.contains(row.namespace.as_str()) {
            let outside = next
                .predicate(&format!("{}:{}", row.namespace, row.name))
                .is_none();
            let cell = (namespace, space, predicate, [0u8; 16])
                ..=(namespace, space, predicate, [0xFF; 16]);
            for entry in by_predicate.range(cell)? {
                let id = entry?.0.value().3;
                let mut statement = statements
                    .get(id)?
                    .map(|row| row.value())
                    .ok_or(SpaceSchemaCorruption::StatementIndex)?;
                if statement.has_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA) != outside {
                    if outside {
                        statement.set_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA);
                    } else {
                        statement.clear_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA);
                    }
                    statements.put_graph_row(&id, &statement)?;
                }
            }
        }
        let Some(after) = predicate.checked_add(1) else {
            return Ok(());
        };
        from = after;
    }
}

/// `scope`'s active schema, or `None` when the space declared none.
pub fn read_space_schema(
    rtxn: &ReadTransaction,
    scope: RowScope,
) -> Result<Option<ActiveSpaceSchema>, SpaceSchemaError> {
    store::read(&rtxn.open_table(store::SCHEMAS)?, scope)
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
    let overlay = wtxn.open_table(store::PREDICATES)?;
    let qname = format!("{}:{}", predicate.namespace, predicate.name);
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
    Ok(())
}
