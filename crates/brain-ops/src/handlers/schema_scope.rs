//! Shared ground for the three schema-mutating handlers.
//!
//! `SCHEMA_UPLOAD`, `SCHEMA_REPLACE` and `SCHEMA_DROP` each need the same four
//! things before they touch anything: the caller's namespace name, the
//! namespace's active version, the set of type names a document may reference
//! without re-declaring, and a mapping from the stores' error types to
//! [`OpError`].
//!
//! The write handlers share one question from here too —
//! [`has_active_schema`], the presence answer every ENCODE response carries.

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::schema::store::{declared_context, schema_active, SchemaStoreError};
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_metadata::tables::scope::SPACE_BASE;
use brain_metadata::DeclScope;
use brain_planner::WriterError;
use brain_protocol::schema::DeclaredContext;
use brain_protocol::SchemaScope;

use crate::context::OpsContext;
use crate::error::OpError;

/// Resolve the scope a `SCHEMA_UPLOAD` declares at into the 16-byte space
/// the entity-type registry is keyed on.
///
/// `SchemaScope::Namespace` is [`SPACE_BASE`] — the namespace-wide base every
/// space in the tenant resolves.
///
/// [`SPACE_BASE`]: brain_metadata::tables::scope::SPACE_BASE
///
/// `SchemaScope::Space` is the caller's **own** effective space, taken from
/// the request context. The wire field is a two-state selector and never a
/// space id, so a caller cannot name a space it is not acting as: the only
/// space reachable from here is the one dispatch already authorized for this
/// request. Widening this to a caller-supplied id would hand any key with
/// `SCHEMA_UPLOAD` the ability to plant declarations in a sibling space.
///
/// A `Space` scope with no effective space is a refusal, not a silent
/// downgrade. `SpaceId::NIL` is byte-equal to `SPACE_BASE`, so resolving it
/// would write the caller's "private overlay" straight into the namespace
/// base, visible to every other space — the precise outcome the caller asked
/// to avoid. Better to reject the request than to honour it inside out.
pub fn declaration_space(ctx: &OpsContext, scope: SchemaScope) -> Result<[u8; 16], OpError> {
    match scope {
        SchemaScope::Namespace => Ok(SPACE_BASE),
        SchemaScope::Space => {
            let space: [u8; 16] = ctx.executor.caller_space.into();
            if space == SPACE_BASE {
                return Err(OpError::InvalidRequest(
                    "schema_upload: scope=space needs an effective space; this connection has \
                     none (pass act_as.space, or omit scope to declare at the namespace base)"
                        .into(),
                ));
            }
            Ok(space)
        }
    }
}

/// Resolve the authenticated caller's namespace id to its registered name,
/// for comparison against a client-supplied namespace string.
///
/// Every schema mutation binds to this before writing: a caller may only
/// declare, replace or narrow their own namespace's vocabulary. The caller
/// namespace is interned at dispatch time, so a live request always has a
/// registry row; a miss is an internal invariant break (surfaced as
/// `Internal`, never as a client-visible authz bypass).
pub fn caller_namespace_name(ctx: &OpsContext) -> Result<String, OpError> {
    let caller = ctx.executor.caller_namespace;
    // The name→id registry is shard-level and never split per tenant: a store
    // cannot be chosen before the name is resolved. A tenant's own database
    // holds no registry row at all, so reading one from there reports every
    // live caller as unregistered.
    let rtxn = ctx
        .executor
        .stores
        .shared()
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    brain_metadata::namespace::namespace_name(&rtxn, caller)
        .map_err(|e| OpError::Internal(format!("namespace_name lookup: {e}")))?
        .ok_or_else(|| {
            OpError::Internal(format!(
                "caller namespace id {} has no registry row",
                caller.raw()
            ))
        })
}

/// The active schema version `space` resolves to — its own document's when
/// it declares one, otherwise the namespace's — or `None` when neither has.
///
/// `space` is the scope the caller is acting in, not a filter. Answering
/// from the namespace base alone would report an overlay's version as the
/// tenant's, so a dry-run inside a space would quote a version that space
/// is not on.
pub fn current_active(
    ctx: &OpsContext,
    namespace: &str,
    space: [u8; 16],
) -> Result<Option<u32>, OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    schema_active(&rtxn, DeclScope::space(namespace, space)).map_err(map_schema_store_error)
}

/// Whether a user schema is declared for the scope the caller writes into —
/// the `has_active_schema` answer an ENCODE response carries.
///
/// `true` means a vocabulary is declared, so an extraction that yielded
/// nothing found no sentence matching a declared predicate. `false` means
/// nothing is declared, so there were no predicates to match and the empty
/// yield is the deployment's configuration rather than the memory's content.
///
/// The system namespace declares built-ins, not a user schema, and answers
/// `false`.
///
/// A read fault answers `false` — no declaration was established — and logs
/// at WARN. The lookup never fails the write it describes.
#[must_use]
pub fn has_active_schema(ctx: &OpsContext) -> bool {
    let namespace = ctx.executor.caller_namespace;
    let stores = &ctx.executor.stores;
    let opened = stores
        .shared()
        .read_txn()
        .map_err(brain_metadata::MetadataDbError::from)
        .and_then(|registry| {
            ctx.executor
                .tenant_store()?
                .read_txn()
                .map(|tenant| (registry, tenant))
                .map_err(Into::into)
        });
    match opened {
        Ok((registry, tenant)) => {
            has_active_schema_rtxn(&registry, &tenant, namespace, ctx.executor.caller_space)
        }
        Err(e) => {
            tracing::warn!(
                target: "brain_ops::schema",
                namespace_id = namespace.raw(),
                error = %e,
                "schema presence unresolved; reporting no active schema",
            );
            false
        }
    }
}

/// [`has_active_schema`] against already-open read transactions.
///
/// **Two transactions, over two stores, and the split is not optional.** The
/// name→id registry is shard-level and is never split per tenant, so `registry`
/// is the shard store; the declarations an upload wrote belong to one tenant,
/// so `tenant` is the caller namespace's own database. A single transaction
/// over either store answers one of the two questions and nothing about the
/// other. A unit test may pass the same transaction twice when both halves
/// live in one file.
///
/// The vocabulary is resolved in the WRITE's own scope, narrowest first: a
/// space that declares its own document is answered by that document, and
/// one that declares none is answered by the tenant's. Reading the namespace
/// base for both would report a space's own declarations as absent from the
/// writes landing in it.
#[must_use]
pub fn has_active_schema_rtxn(
    registry: &redb::ReadTransaction,
    tenant: &redb::ReadTransaction,
    namespace: NamespaceId,
    space: SpaceId,
) -> bool {
    let name = match brain_metadata::namespace::namespace_name(registry, namespace) {
        Ok(Some(name)) => name,
        Ok(None) => {
            tracing::warn!(
                target: "brain_ops::schema",
                namespace_id = namespace.raw(),
                "caller namespace has no registry row; reporting no active schema",
            );
            return false;
        }
        Err(e) => {
            tracing::warn!(
                target: "brain_ops::schema",
                namespace_id = namespace.raw(),
                error = %e,
                "namespace name unresolved; reporting no active schema",
            );
            return false;
        }
    };
    let name = name.as_str();
    match brain_metadata::declared_vocabulary(tenant, DeclScope::space(name, space.into())) {
        Ok(vocabulary) => vocabulary.is_some(),
        Err(e) => {
            tracing::warn!(
                target: "brain_ops::schema",
                namespace = %name,
                error = %e,
                "declared vocabulary read failed; reporting no active schema",
            );
            false
        }
    }
}

/// Type names an **additive** upload to `namespace` may reference without
/// re-declaring: the namespace's own active schema plus the system schema.
///
/// This is the context for a document that merges into what is already there.
/// A narrowing operation must not use it — see [`system_declared_context`].
pub fn merge_declared_context(
    ctx: &OpsContext,
    namespace: &str,
    space: [u8; 16],
) -> Result<DeclaredContext, OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    declared_context(&rtxn, DeclScope::space(namespace, space)).map_err(map_schema_store_error)
}

/// Type names the **system** schema declares, and nothing else.
///
/// This is the context for re-validating a document after something has been
/// taken out of it, and the distinction from [`merge_declared_context`] is the
/// whole point of having two.
///
/// A drop re-validates to answer one question: does removing this type leave a
/// reference dangling? Resolving against the namespace's active schema would
/// answer "no" every time, because the active schema is the pre-drop document
/// and still declares the type being removed. Resolving against nothing at all
/// is the opposite mistake, and was the live bug: the system schema declares
/// the shared entity types (`Person`, `Organization`, `Place`, …), a tenant
/// document references them without re-declaring them, and validating with an
/// empty context therefore reported every one of them as undeclared. Every
/// `SCHEMA_DROP` against a namespace with a single relation_type failed that
/// way, whatever the caller was trying to drop.
///
/// The system schema plus the narrowed document is the only pairing that
/// answers the question asked.
pub fn system_declared_context(ctx: &OpsContext) -> Result<DeclaredContext, OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    // Built-ins belong to the deployment, so they are always read at the base.
    declared_context(&rtxn, DeclScope::base(SYSTEM_SCHEMA_NAMESPACE))
        .map_err(map_schema_store_error)
}

/// Map a schema-store fault to the status the caller should see.
pub fn map_schema_store_error(e: SchemaStoreError) -> OpError {
    match e {
        SchemaStoreError::VersionOverflow { namespace } => OpError::Conflict(format!(
            "schema_version overflow for namespace {namespace:?}"
        )),
        other => OpError::Internal(other.to_string()),
    }
}

/// Map a writer fault to the status the caller should see.
pub fn map_writer_err(err: WriterError) -> OpError {
    match err {
        WriterError::Conflict(msg) => OpError::Conflict(msg),
        WriterError::Refused(refusal) => OpError::Refused(refusal),
        WriterError::NotFound { what, detail } => OpError::NotFound { what, detail },
        WriterError::InvalidRequest(msg) => OpError::InvalidRequest(msg),
        err @ WriterError::PendingIndexFull { .. } => OpError::Overloaded(err.to_string()),
        WriterError::Internal(msg) => OpError::Internal(msg),
        WriterError::StorageFaulted { detail } => OpError::ShardStorageFaulted { detail },
        err @ (WriterError::StoreAdmission(_)
        | WriterError::MetadataOpen(_)
        | WriterError::MetadataCommit(_)
        | WriterError::IdempotencyLookup(_)
        | WriterError::MetadataReopenRequired(_)) => {
            OpError::ExecError(brain_planner::ExecError::WriterFailed(err))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::schema::store::schema_upload;
    use brain_metadata::MetadataDb;

    const NOW: u64 = 1_700_000_000_000_000_000;

    const ACME: &str = r#"
namespace acme

define entity_type Widget { attributes {} }

define predicate blocked_by {
    kind: Fact
    object: Value<text>
}
"#;

    fn open_db() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("metadata.redb")).expect("open metadata");
        (dir, db)
    }

    fn intern(db: &MetadataDb, name: &str) -> NamespaceId {
        let wtxn = db.write_txn().expect("write txn");
        let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, NOW)
            .expect("intern namespace");
        wtxn.commit().expect("commit");
        id
    }

    fn upload(db: &MetadataDb, source: &str, space: [u8; 16]) {
        let parsed = brain_protocol::schema::parse_schema(source).expect("parse");
        let validated = brain_protocol::schema::validate(&parsed).expect("validate");
        let wtxn = db.write_txn().expect("write txn");
        schema_upload(&wtxn, &validated, space, NOW).expect("schema upload");
        wtxn.commit().expect("commit");
    }

    fn declared(db: &MetadataDb, namespace: NamespaceId, space: [u8; 16]) -> bool {
        let rtxn = db.read_txn().expect("read txn");
        // One database for both halves: on a live shard the registry is the
        // shard store and the declarations are the tenant's, and what these
        // tests exercise is the scope resolution between them.
        has_active_schema_rtxn(
            &rtxn,
            &rtxn,
            namespace,
            SpaceId(uuid::Uuid::from_bytes(space)),
        )
    }

    /// A deployment that declared nothing must say so. Answering `true` here
    /// tells every client that an empty extractor yield was the memory's
    /// content failing to match declared predicates, when in fact there were
    /// no predicates to match.
    #[test]
    fn a_tenant_that_declared_nothing_has_no_active_schema() {
        let (_dir, db) = open_db();
        let acme = intern(&db, "acme");
        assert!(!declared(&db, acme, SPACE_BASE));
        assert!(!declared(&db, acme, [0x11; 16]));
    }

    #[test]
    fn a_tenant_document_is_active_for_the_base_and_for_every_space_in_it() {
        let (_dir, db) = open_db();
        let acme = intern(&db, "acme");
        upload(&db, ACME, SPACE_BASE);
        assert!(declared(&db, acme, SPACE_BASE));
        assert!(declared(&db, acme, [0x11; 16]));
    }

    /// A space's own declarations are visible to the writes landing in it,
    /// and belong to no other space.
    #[test]
    fn a_space_document_is_active_for_that_space_alone() {
        let (_dir, db) = open_db();
        let acme = intern(&db, "acme");
        let space = [0x11; 16];
        upload(&db, ACME, space);
        assert!(declared(&db, acme, space));
        assert!(!declared(&db, acme, [0x22; 16]));
        assert!(!declared(&db, acme, SPACE_BASE));
    }

    /// Another tenant's document is not this tenant's vocabulary.
    #[test]
    fn a_document_does_not_cross_namespaces() {
        let (_dir, db) = open_db();
        let globex = intern(&db, "globex");
        intern(&db, "acme");
        upload(&db, ACME, SPACE_BASE);
        assert!(!declared(&db, globex, SPACE_BASE));
    }

    /// The built-ins are the deployment's, not a tenant's declaration.
    #[test]
    fn the_system_namespace_declares_no_user_schema() {
        let (_dir, db) = open_db();
        assert!(!declared(&db, NamespaceId::SYSTEM, SPACE_BASE));
    }

    /// An id with no registry row leaves the question unanswerable, and an
    /// unanswered question is not an active schema.
    #[test]
    fn an_unregistered_namespace_has_no_active_schema() {
        let (_dir, db) = open_db();
        assert!(!declared(&db, NamespaceId::from(4242), SPACE_BASE));
    }
}
