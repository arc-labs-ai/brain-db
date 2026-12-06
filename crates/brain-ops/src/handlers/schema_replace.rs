//! `SCHEMA_REPLACE` handler — destructive counterpart to the
//! associative-merge `SCHEMA_UPLOAD`.
//!
//! Replaces every schema-declared predicate, relation_type, and
//! extractor row in the target namespace with the supplied DSL.
//! Implicit-from-write rows (those created by schemaless
//! STATEMENT_CREATE / RELATION_CREATE before the schema landed) stay
//! put — they aren't part of the declared vocabulary. Entity types
//! are global in the v1 storage model (no namespace key) and are not
//! dropped: removing them would race with rows in other namespaces
//! that reference the same shared type.
//!
//! All work commits inside a single redb wtxn so the destructive
//! reset is atomic. If the new schema's apply step fails (e.g. an
//! Any-target relation_type pointing at a missing entity type), the
//! whole txn is dropped and the previous schema state survives.
//!
//! Requires `force_drop_existing: true`. The flag is the wire
//! contract's explicit-confirmation step for an irreversible
//! operation — a `false` value is rejected with `InvalidRequest` so
//! a typo in a client can't accidentally wipe a deployment's schema. A
//! replace that would drop a predicate or relation type still named by rows
//! is refused outright, whatever that flag says, because the dropped
//! declaration would leave those rows unable to name their type.

use crate::clock::now_unix_nanos;
use brain_core::RequestId;
use brain_metadata::entity::types::EntityTypeOpError;
use brain_metadata::extractor::ops::ExtractorOpError;
use brain_metadata::relation::ops::{relation_reference_count_by_type, RelationOpError};
use brain_metadata::relation::types::{relation_type_schema_declared_victims, RelationTypeOpError};
use brain_metadata::schema::apply::SchemaApplyError;
use brain_metadata::schema::hierarchy::HierarchyError;
use brain_metadata::schema::kind::KindOpError;
use brain_metadata::schema::predicate::{predicate_schema_declared_victims, PredicateOpError};
use brain_metadata::statement::crud::statement_reference_count_by_predicate;
use brain_metadata::statement::StatementOpError;
use brain_planner::executor::writer::WriteRefusal;
use brain_protocol::schema::{parse_schema, validate_located_with};
use brain_protocol::{SchemaReplaceRequest, SchemaReplaceResponse};

use crate::apply::RedbFault;
use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::limits::{check_byte_len, SCHEMA_DOCUMENT_MAX_BYTES};
use crate::handlers::schema_scope;
use crate::handlers::schema_wire;
use crate::write::{Phase, PhaseAck, Write, WriteId};

/// Cap on the per-type reference scan. The gate only needs enough of a count
/// for an operator to recognise what is blocking them, so the scan stops
/// early; a count that reaches the cap is rendered with a trailing `+` and is
/// never presented as exact.
const REFERENCING_ROW_SCAN_CAP: usize = 64;

fn format_reference_count(count: usize) -> String {
    if count >= REFERENCING_ROW_SCAN_CAP {
        format!("{count}+")
    } else {
        count.to_string()
    }
}

fn storage_error(operation: &str, error: impl RedbFault + std::fmt::Display) -> OpError {
    let detail = format!("{operation}: {error}");
    if error.storage_fault().is_deterministic() {
        OpError::PermanentFault(detail)
    } else {
        OpError::Internal(detail)
    }
}

fn declaration_conflict(error: impl std::fmt::Display) -> OpError {
    OpError::Refused(WriteRefusal::StateConflict(error.to_string()))
}

fn predicate_error(operation: &str, error: PredicateOpError) -> OpError {
    match error {
        PredicateOpError::Storage(error) => storage_error(operation, error),
        PredicateOpError::Table(error) => storage_error(operation, error),
        PredicateOpError::InvalidIdentifier { .. } => OpError::InvalidRequest(error.to_string()),
        PredicateOpError::AlreadyExists { .. } => declaration_conflict(error),
        PredicateOpError::Dependency(_) | PredicateOpError::NotFound(_) => {
            OpError::Internal(format!("{operation}: {error}"))
        }
    }
}

fn relation_type_error(operation: &str, error: RelationTypeOpError) -> OpError {
    match error {
        RelationTypeOpError::Storage(error) => storage_error(operation, error),
        RelationTypeOpError::Table(error) => storage_error(operation, error),
        RelationTypeOpError::InvalidIdentifier { .. } => OpError::InvalidRequest(error.to_string()),
        RelationTypeOpError::AlreadyExists { .. } => declaration_conflict(error),
    }
}

fn redeclaration_error(error: SchemaApplyError) -> OpError {
    const OPERATION: &str = "resolve redeclarations";
    match error {
        SchemaApplyError::Predicate(error) => predicate_error(OPERATION, error),
        SchemaApplyError::RelationType(error) => relation_type_error(OPERATION, error),
        SchemaApplyError::Storage(error)
        | SchemaApplyError::EntityType(EntityTypeOpError::Storage(error))
        | SchemaApplyError::Extractor(ExtractorOpError::Storage(error))
        | SchemaApplyError::Kind(KindOpError::Storage(error))
        | SchemaApplyError::Hierarchy(HierarchyError::Storage(error)) => {
            storage_error(OPERATION, error)
        }
        SchemaApplyError::Table(error)
        | SchemaApplyError::EntityType(EntityTypeOpError::Table(error))
        | SchemaApplyError::Extractor(ExtractorOpError::Table(error))
        | SchemaApplyError::Kind(KindOpError::Table(error))
        | SchemaApplyError::Hierarchy(HierarchyError::Table(error)) => {
            storage_error(OPERATION, error)
        }
        SchemaApplyError::Kind(KindOpError::Commit(error)) => storage_error(OPERATION, error),
        SchemaApplyError::EntityType(EntityTypeOpError::AlreadyExists { .. })
        | SchemaApplyError::Extractor(ExtractorOpError::AlreadyExists { .. })
        | SchemaApplyError::Kind(KindOpError::Conflict(_) | KindOpError::Capacity) => {
            declaration_conflict(error)
        }
        SchemaApplyError::Extractor(
            ExtractorOpError::InvalidIdentifier { .. } | ExtractorOpError::NotSystemNamespace(_),
        )
        | SchemaApplyError::Hierarchy(
            HierarchyError::NotFound(_)
            | HierarchyError::TierTooLow { .. }
            | HierarchyError::AlreadyCyclic { .. }
            | HierarchyError::WouldCloseCycle { .. }
            | HierarchyError::SearchTooLarge(_),
        ) => OpError::InvalidRequest(error.to_string()),
        SchemaApplyError::ExtractorEncode(_)
        | SchemaApplyError::Extractor(ExtractorOpError::NotFound { .. })
        | SchemaApplyError::Hierarchy(HierarchyError::KeyDecode(_)) => {
            OpError::Internal(format!("{OPERATION}: {error}"))
        }
    }
}

fn statement_scan_error(error: StatementOpError) -> OpError {
    use StatementOpError as E;

    const OPERATION: &str = "statement reference count";
    match error {
        E::Storage(error) => storage_error(OPERATION, error),
        E::Table(error) => storage_error(OPERATION, error),
        E::Kind(_)
        | E::NotFound(_)
        | E::AlreadyExists(_)
        | E::UnknownPredicate(_)
        | E::UnknownSubject(_)
        | E::UnknownEvidenceMemory(_)
        | E::UnknownObjectEntity(_)
        | E::ObjectEntityTypeMismatch { .. }
        | E::SubjectEntityTypeMismatch { .. }
        | E::InvalidArgument(_)
        | E::AlreadySuperseded(..)
        | E::AlreadyTombstoned(_)
        | E::EventCannotSupersede
        | E::KindMismatch { .. }
        | E::SubjectMismatch
        | E::PredicateMismatch
        | E::DecodeFailed
        | E::PredicateOp(_)
        | E::EntityOp(_) => OpError::Internal(format!("{OPERATION}: {error}")),
    }
}

fn relation_scan_error(error: RelationOpError) -> OpError {
    use RelationOpError as E;

    const OPERATION: &str = "relation reference count";
    match error {
        E::Storage(error) => storage_error(OPERATION, error),
        E::Table(error) => storage_error(OPERATION, error),
        E::EdgeOp(_)
        | E::EdgeKey(_)
        | E::NotFound(_)
        | E::AlreadyExists(_)
        | E::UnknownRelationType(_)
        | E::UnknownEntity(_)
        | E::InvalidArgument(_)
        | E::AlreadySuperseded(..)
        | E::AlreadyTombstoned(_)
        | E::TypeMismatch { .. }
        | E::EndpointMismatch
        | E::CardinalityViolation { .. }
        | E::EndpointTypeViolation { .. }
        | E::Hierarchy(_)
        | E::RelationTypeOp(_)
        | E::EntityOp(_)
        | E::Properties(_) => OpError::Internal(format!("{OPERATION}: {error}")),
    }
}

/// Handle a `SCHEMA_REPLACE` request. Dispatch requires `SCHEMA_ADMIN`;
/// this function trusts the caller to be authorised.
pub async fn handle_schema_replace(
    req: SchemaReplaceRequest,
    ctx: &OpsContext,
) -> Result<SchemaReplaceResponse, OpError> {
    // 1. Confirmation flag — explicit, no defaults.
    if !req.force_drop_existing {
        return Err(OpError::InvalidRequest(
            "schema_replace: force_drop_existing must be true to confirm a destructive replace"
                .into(),
        ));
    }

    // 2. Document size cap — same as SCHEMA_UPLOAD.
    if req.schema_document.is_empty() {
        return Err(OpError::InvalidRequest(
            "schema_document must be non-empty".into(),
        ));
    }
    check_byte_len(
        "schema_document",
        req.schema_document.len(),
        SCHEMA_DOCUMENT_MAX_BYTES,
    )?;

    // 3. Parse + validate. Failures don't return SchemaConflict /
    //    InvalidRequest — they ride on `validation_errors` in the
    //    response body, matching the SCHEMA_UPLOAD shape.
    let parsed = match parse_schema(&req.schema_document) {
        Ok(s) => s,
        Err(e) => {
            return Ok(SchemaReplaceResponse {
                namespace: String::new(),
                schema_version: 0,
                dropped_count: 0,
                validation_errors: vec![brain_protocol::SchemaValidationErrorWire {
                    code: "ParseError".into(),
                    message: e.to_string(),
                    line: 0,
                    column: 0,
                    length: 0,
                    severity: 2,
                }],
            });
        }
    };
    // Validate against the system schema, and only the system schema.
    //
    // Not against the namespace's active schema: REPLACE discards it, so
    // resolving a reference there would accept a document that is broken the
    // moment it lands. Not against nothing either, which was the bug —
    // `Person`, `Organization`, `Place` and the rest are declared once in the
    // `brain` namespace and referenced by tenant documents without being
    // re-declared, so a standalone validation rejected every REPLACE that
    // named one. Reading the system schema here needs no tenant binding
    // (which happens below): it is the same public vocabulary any caller can
    // already read through SCHEMA_GET.
    let declared = schema_scope::system_declared_context(ctx)?;
    let validated = match validate_located_with(&req.schema_document, &parsed, &declared) {
        Ok(v) => v,
        Err(errs) => {
            return Ok(SchemaReplaceResponse {
                namespace: parsed.namespace.clone(),
                schema_version: 0,
                dropped_count: 0,
                validation_errors: schema_wire::validation_errors(errs.iter()),
            });
        }
    };
    let namespace = validated.as_schema().namespace.clone();

    // 3a. Tenant binding. A caller may destructively replace schema only
    //     for their own namespace. Reject a DSL targeting any other
    //     namespace before opening the write txn, so a cross-tenant
    //     replace can neither mutate a foreign tenant's declared
    //     vocabulary nor use the `dropped_count` / conflict response as an
    //     existence oracle. The seeded `brain` system namespace is never a
    //     user's own name (dispatch refuses a caller that resolves to
    //     SYSTEM), so this also blocks replacing the system schema.
    let caller_name = schema_scope::caller_namespace_name(ctx)?;
    if namespace != caller_name {
        return Err(OpError::Unauthorized(format!(
            "schema_replace: caller in namespace {caller_name:?} cannot replace schema for namespace {namespace:?}"
        )));
    }

    // These values are resolved before the gate so the gate and the submitted
    // write agree on the scope and the version it is replacing.
    let now = now_unix_nanos();
    // The scope this replace narrows, resolved before any state-dependent
    // step: a scope the caller has no space for is a refusal that should
    // cost nothing.
    let space = schema_scope::declaration_space(ctx, req.scope)?;
    // The version superseded is the one THIS scope is on, not the tenant's —
    // a space on its own overlay must not be renumbered from the base.
    let from_version = schema_scope::current_active(ctx, &namespace, space)?.unwrap_or(0);

    // 3b. Refuse a replace whose exact victim set is still named by rows.
    //     This gate belongs in the handler, not apply_schema_delta: apply is
    //     also the WAL-replay path, and refusing a replay would wedge recovery
    //     on a write that was already acknowledged. The write txn is used
    //     only for reads and temporary interning needed to resolve the
    //     document; dropping it rolls back those writes before submit opens
    //     its own transaction. Single-writer-per-shard means the gate cannot
    //     become stale between this check and the submitted write.
    //     `force_drop_existing` confirms that the caller means to replace the
    //     document; it cannot authorise an unbounded unnamed set of orphans.
    //     Re-declaring a type unchanged preserves its id, and removing rows
    //     first is the non-destructive alternative.
    let blockers = {
        let wtxn = ctx
            .executor
            .tenant_store()?
            .write_txn()
            .map_err(|error| storage_error("open replace pre-check transaction", error))?;
        let redeclared =
            brain_metadata::schema::apply::resolve_redeclarations(&wtxn, &validated, space, now)
                .map_err(redeclaration_error)?;
        let scope = brain_metadata::DeclScope::space(&namespace, space);
        let predicates = predicate_schema_declared_victims(&wtxn, scope, &redeclared.predicates)
            .map_err(|error| predicate_error("predicate victims", error))?;
        let relation_types =
            relation_type_schema_declared_victims(&wtxn, scope, &redeclared.relation_types)
                .map_err(|error| relation_type_error("relation type victims", error))?;
        let mut blockers = Vec::new();
        for victim in predicates {
            let count =
                statement_reference_count_by_predicate(&wtxn, victim.id, REFERENCING_ROW_SCAN_CAP)
                    .map_err(statement_scan_error)?;
            if count != 0 {
                blockers.push(("predicate", victim.name, count));
            }
        }
        for victim in relation_types {
            let count =
                relation_reference_count_by_type(&wtxn, victim.id, REFERENCING_ROW_SCAN_CAP)
                    .map_err(relation_scan_error)?;
            if count != 0 {
                blockers.push(("relation_type", victim.name, count));
            }
        }
        drop(wtxn);
        blockers
    };
    if !blockers.is_empty() {
        let shown = blockers.iter().take(8).map(|(kind, name, count)| {
            format!(
                "{kind} {name:?} still has {} rows",
                format_reference_count(*count)
            )
        });
        let mut parts: Vec<String> = shown.collect();
        if blockers.len() > 8 {
            parts.push(format!("and {} more", blockers.len() - 8));
        }
        return Err(OpError::Conflict(format!(
            "schema_replace: namespace {namespace:?} cannot drop vocabulary that rows \
             still name: {}; re-declare each unchanged in the document, or remove \
             those rows first",
            parts.join(", ")
        )));
    }

    // 4. Route the destructive replace through the unified submit(Write)
    //    path so it is WAL-durable and replayed on recovery: the WAL is the
    //    source of truth, and a redb-only mutation is silently lost if redb is
    //    ever rebuilt from the WAL. The `UpsertSchema` apply (with
    //    `replace_all`) drops every declared predicate / relation type /
    //    extractor in the namespace and then uploads the new document inside
    //    one wtxn — atomic, so a failing upload leaves the prior schema
    //    intact. submit also supplies the WriteId idempotency replay and the
    //    post-commit OUTSIDE_ACTIVE_SCHEMA flag sweep, which this handler
    //    would otherwise hand-roll.
    let real_writer = crate::handlers::writer_handle::real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_schema_replace_request(&req);
    let phase = Phase::UpsertSchema {
        namespace: namespace.clone(),
        // Informational; apply recomputes the assigned version. Set to the
        // next version so the WAL body carries the value recovery's
        // skip-if-(namespace,version)-exists check compares against.
        version: from_version.saturating_add(1),
        // The scope the caller named. Its destructive half
        // (`replace_all` below) reaches exactly this scope's own
        // declarations, so a space replace cannot touch the vocabulary
        // its siblings resolve.
        space,
        blob: req.schema_document.as_bytes().to_vec(),
        declared_predicates: Vec::new(),
        declared_relation_types: Vec::new(),
        declared_entity_types: Vec::new(),
        created_at_unix_nanos: now,
        // REPLACE: drop all declared vocabulary before the (additive) upload.
        replace_all: true,
        drops: Vec::new(),
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer
        .submit(write)
        .await
        .map_err(schema_scope::map_writer_err)?;
    let (schema_version, dropped_count) = match ack.single_phase() {
        PhaseAck::UpsertedSchema {
            version, dropped, ..
        } => (*version, *dropped),
        other => {
            return Err(OpError::Internal(format!(
                "submit(UpsertSchema) returned unexpected PhaseAck: {other:?}"
            )));
        }
    };

    // The replace dropped every declared extractor in the scope and
    // re-declared whatever the new document carries, so the registry the
    // shard is dispatching against no longer matches what is stored. Flag
    // it dirty and let the extractor worker rebuild it off the request
    // path; until it does, the shard would keep firing extractors whose
    // rows this replace deleted.
    ctx.extractors_dirty
        .store(true, std::sync::atomic::Ordering::Release);

    Ok(SchemaReplaceResponse {
        namespace,
        schema_version,
        dropped_count,
        validation_errors: Vec::new(),
    })
}

/// BLAKE3 over the canonical SCHEMA_REPLACE request fields. Excludes
/// `request_id` (the idempotency-table key). `force_drop_existing` folds
/// in so a replay that flips the confirmation flag is treated as a
/// distinct intent; in practice the handler rejects `false` before this
/// runs, so the hash always covers a `true`.
fn hash_schema_replace_request(req: &SchemaReplaceRequest) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"schema_replace:");
    h.update(req.schema_document.as_bytes());
    h.update(b"\0");
    h.update(&[u8::from(req.force_drop_existing)]);
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::{IndexParams, SharedHnsw};
    use brain_metadata::schema::store::{schema_active, schema_upload};
    use brain_metadata::MetadataDb;
    use brain_planner::{SharedMetadataDb, WriterHandle};
    use std::sync::Arc;

    struct MockDispatcher;
    impl Dispatcher for MockDispatcher {
        fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(texts.iter().map(|_| [0.0; VECTOR_DIM]).collect()) })
        }
        fn embed_query<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0xAB; 16]
        }
    }

    const V1: &str =
        "namespace acme\ndefine predicate prefers { kind: Preference object: Value<text> }\n";
    const V2: &str =
        "namespace acme\ndefine predicate likes { kind: Preference object: Value<text> }\n";
    const V3: &str =
        "namespace acme\ndefine predicate loves { kind: Preference object: Value<text> }\n";

    /// Build a ctx whose authenticated caller is bound to the given
    /// namespace, interning it so the tenant-binding guard can resolve its
    /// name. The `acme` schemas seeded by these tests are declared under
    /// that same namespace, so the replace guard admits them.
    fn build_ctx_for(caller_ns: &str) -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let metadata: SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("meta.redb")).unwrap());
        let ns_id = {
            let wtxn = metadata.write_txn().unwrap();
            let id =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, caller_ns, 0).unwrap();
            wtxn.commit().unwrap();
            id
        };
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let executor = crate::test_support::keyed_executor_for_tests(
            Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
            shared,
            hnsw_writer,
            metadata.clone(),
            dir.path(),
        )
        .with_caller_namespace(ns_id);
        let ctx = crate::test_support::ops_context_for_tests(executor, dir.path());
        // The declarations these tests seed and assert belong to the caller's
        // namespace, so the handle returned is that namespace's own store —
        // not the shard store, which holds the registry and nothing a tenant
        // owns.
        let metadata = ctx
            .executor
            .tenant_store()
            .expect("caller namespace store must open");
        (dir, ctx, metadata)
    }

    fn build_ctx() -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
        build_ctx_for("acme")
    }

    /// Like [`build_ctx_for`] but wires a `schema_flag_sweep` channel onto
    /// the concrete `RealWriterHandle` before it's Arc-wrapped, and returns
    /// the receiver so a test can assert the post-commit sweep enqueue.
    fn build_ctx_with_sweep(
        caller_ns: &str,
    ) -> (
        tempfile::TempDir,
        OpsContext,
        SharedMetadataDb,
        flume::Receiver<crate::writer::SchemaFlagSweepJob>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let metadata: SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("meta.redb")).unwrap());
        let ns_id = {
            let wtxn = metadata.write_txn().unwrap();
            let id =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, caller_ns, 0).unwrap();
            wtxn.commit().unwrap();
            id
        };
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let (tx, rx) = flume::unbounded::<crate::writer::SchemaFlagSweepJob>();
        // One keyed resolver, shared by this writer and the executor below: a
        // second over the same shard root could not open the per-namespace
        // file redb already holds.
        let stores = crate::test_support::keyed_stores_for_tests(metadata.clone(), dir.path());
        let mut real = crate::writer::RealWriterHandle::new(stores.clone(), hnsw_writer);
        real.set_schema_flag_sweep_sender(tx);
        let writer = Arc::new(real);
        let executor = crate::test_support::executor_sharing_stores(
            Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
            shared,
            stores,
            writer as Arc<dyn WriterHandle>,
        )
        .with_caller_namespace(ns_id);
        let ctx = crate::test_support::ops_context_for_tests(executor, dir.path());
        // The declarations these tests seed and assert belong to the caller's
        // namespace, so the handle returned is that namespace's own store —
        // not the shard store, which holds the registry and nothing a tenant
        // owns.
        let metadata = ctx
            .executor
            .tenant_store()
            .expect("caller namespace store must open");
        (dir, ctx, metadata, rx)
    }

    /// Seed an initial active schema directly through the storage helper
    /// (bypassing the upload handler) so the replace path has declared
    /// rows to drop.
    fn seed_schema(metadata: &SharedMetadataDb, doc: &str) {
        let parsed = parse_schema(doc).unwrap();
        let validated = brain_protocol::schema::validate(&parsed).unwrap();
        let wtxn = metadata.write_txn().unwrap();
        schema_upload(
            &wtxn,
            &validated,
            brain_metadata::tables::scope::SPACE_BASE,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn replace_req(doc: &str, rid: [u8; 16]) -> SchemaReplaceRequest {
        SchemaReplaceRequest {
            schema_document: doc.into(),
            force_drop_existing: true,
            request_id: rid,
            act_as: None,
            scope: brain_protocol::SchemaScope::Namespace,
        }
    }

    fn active(metadata: &SharedMetadataDb) -> Option<u32> {
        let rtxn = metadata.read_txn().unwrap();
        schema_active(&rtxn, brain_metadata::DeclScope::base("acme")).unwrap()
    }

    fn assert_replace_rolled_back(
        metadata: &SharedMetadataDb,
        scope: brain_metadata::tables::scope::TypeScope,
    ) {
        assert_eq!(active(metadata), Some(1));
        let rtxn = metadata.read_txn().unwrap();
        assert!(
            brain_metadata::entity::types::entity_type_lookup_rtxn(&rtxn, scope, "Temporary")
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn conflicting_redeclaration_refuses_replace_and_rolls_back() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        let scope = brain_metadata::tables::scope::TypeScope::space(
            ctx.executor.caller_namespace.raw(),
            brain_metadata::tables::scope::SPACE_BASE,
        );
        let wtxn = metadata.write_txn().unwrap();
        brain_metadata::entity::types::entity_type_intern(&wtxn, scope, "Widget", vec![1], 0)
            .unwrap();
        wtxn.commit().unwrap();

        let document = "namespace acme\n\
                        define entity_type Temporary {}\n\
                        define entity_type Widget {}\n";
        let error = handle_schema_replace(replace_req(document, [61; 16]), &ctx)
            .await
            .expect_err("incompatible entity type redeclaration must refuse replace");

        assert_eq!(error.error_code(), crate::error::ErrorCode::StateConflict);
        assert!(matches!(
            error,
            OpError::Refused(WriteRefusal::StateConflict(detail)) if detail.contains("Widget")
        ));
        assert_replace_rolled_back(&metadata, scope);
    }

    #[tokio::test]
    async fn replace_reference_scan_table_fault_is_storage_error_and_rolls_back() {
        use brain_metadata::tables::statement::STATEMENTS_TABLE;
        use redb::TableDefinition;

        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        let wtxn = metadata.write_txn().unwrap();
        wtxn.delete_table(STATEMENTS_TABLE).unwrap();
        let wrong_statements = TableDefinition::<u32, u32>::new("statements");
        drop(wtxn.open_table(wrong_statements).unwrap());
        wtxn.commit().unwrap();

        let document = "namespace acme\ndefine entity_type Temporary {}\n";
        let error = handle_schema_replace(replace_req(document, [62; 16]), &ctx)
            .await
            .expect_err("a redb table mismatch must fail replace");

        assert_eq!(error.error_code(), crate::error::ErrorCode::PermanentFault);
        assert!(matches!(
            error,
            OpError::PermanentFault(detail) if detail.starts_with("statement reference count: ")
        ));
        let scope = brain_metadata::tables::scope::TypeScope::space(
            ctx.executor.caller_namespace.raw(),
            brain_metadata::tables::scope::SPACE_BASE,
        );
        assert_replace_rolled_back(&metadata, scope);
    }

    /// Seed one statement on `acme:prefers` so the replace gate has a row to
    /// find before it can remove the predicate registry entry.
    fn seed_prefers_statement(
        metadata: &SharedMetadataDb,
        ns_id: brain_core::NamespaceId,
    ) -> brain_core::StatementId {
        use brain_core::{
            Entity, EntityId, EntityType, EvidenceRef, ExtractorId, SessionId, Statement,
            StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
        };
        use brain_metadata::entity::ops::normalize_name;
        use brain_metadata::schema::predicate::predicate_id_by_qname;
        use brain_metadata::statement::crud::statement_create;
        use brain_metadata::tables::scope::RowScope;

        let scope = RowScope::from_bytes(ns_id.raw(), [0x11; 16]);
        let subject = EntityId::new();
        let wtxn = metadata.write_txn().unwrap();
        let entity = Entity::new_active(
            subject,
            EntityType::PERSON_ID,
            "Priya".into(),
            normalize_name("Priya"),
            1,
        );
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &entity,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        let predicate =
            predicate_id_by_qname(&wtxn, brain_metadata::DeclScope::base("acme"), "prefers")
                .unwrap()
                .expect("prefers declared by seed");
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Preference,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("tea".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        let id = statement_create(
            &wtxn,
            scope,
            SessionId::DEFAULT,
            &statement,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[tokio::test]
    async fn a_replace_that_omits_a_predicate_rows_still_name_is_refused() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        seed_prefers_statement(&metadata, ctx.executor.caller_namespace);
        let err = handle_schema_replace(replace_req(V2, [31u8; 16]), &ctx)
            .await
            .expect_err("rows naming an omitted predicate must refuse replace");
        assert!(
            matches!(err, OpError::Conflict(ref message) if message.contains("prefers")),
            "the conflict names the blocking predicate"
        );
        assert_eq!(
            active(&metadata),
            Some(1),
            "a refused replace must not re-version"
        );
        let rtxn = metadata.read_txn().unwrap();
        assert!(
            brain_metadata::schema::predicate::predicate_lookup_by_qname(
                &rtxn,
                brain_metadata::DeclScope::base("acme"),
                "prefers",
            )
            .unwrap()
            .is_some(),
            "the referenced predicate remains registered"
        );
    }

    #[tokio::test]
    async fn a_replace_that_omits_an_unused_predicate_still_succeeds() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        handle_schema_replace(replace_req(V2, [32u8; 16]), &ctx)
            .await
            .expect("an unused predicate may be replaced");
        assert_eq!(
            active(&metadata),
            Some(2),
            "an unblocked replace advances the version"
        );
    }

    #[tokio::test]
    async fn a_replace_that_restates_its_vocabulary_succeeds_with_rows_present_and_keeps_ids() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        let sid = seed_prefers_statement(&metadata, ctx.executor.caller_namespace);
        let before = {
            let rtxn = metadata.read_txn().unwrap();
            brain_metadata::schema::predicate::predicate_lookup_by_qname(
                &rtxn,
                brain_metadata::DeclScope::base("acme"),
                "prefers",
            )
            .unwrap()
            .unwrap()
            .id
        };
        handle_schema_replace(replace_req(V1, [33u8; 16]), &ctx)
            .await
            .expect("an unchanged redeclaration preserves references");
        let rtxn = metadata.read_txn().unwrap();
        let after = brain_metadata::schema::predicate::predicate_lookup_by_qname(
            &rtxn,
            brain_metadata::DeclScope::base("acme"),
            "prefers",
        )
        .unwrap()
        .unwrap()
        .id;
        assert_eq!(before, after, "redeclaring a predicate preserves its id");
        let statement = brain_metadata::statement::crud::statement_get(&rtxn, sid)
            .unwrap()
            .unwrap();
        assert_eq!(
            statement.predicate, before,
            "the existing statement keeps naming the preserved predicate id"
        );
    }

    #[tokio::test]
    async fn a_predicate_whose_statements_are_all_tombstoned_is_still_in_use() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        let sid = seed_prefers_statement(&metadata, ctx.executor.caller_namespace);
        let wtxn = metadata.write_txn().unwrap();
        brain_metadata::statement::tombstone::statement_tombstone(
            &wtxn,
            sid,
            brain_core::TombstoneReason::UserRequest,
            1_700_000_000_000_000_001,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let err = handle_schema_replace(replace_req(V2, [34u8; 16]), &ctx)
            .await
            .expect_err("tombstoned history still pins its predicate");
        assert!(
            matches!(err, OpError::Conflict(_)),
            "history and soft-FORGET restore still need the predicate name"
        );
    }

    #[tokio::test]
    async fn a_statement_in_another_namespace_still_pins_its_predicate() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        let other = {
            let wtxn = metadata.write_txn().unwrap();
            let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "other", 0).unwrap();
            wtxn.commit().unwrap();
            id
        };
        seed_prefers_statement(&metadata, other);
        let err = handle_schema_replace(replace_req(V2, [35u8; 16]), &ctx)
            .await
            .expect_err("a cross-namespace statement still pins its predicate");
        assert!(
            matches!(err, OpError::Conflict(_)),
            "a row namespace need not match the coined namespace"
        );
    }

    #[tokio::test]
    async fn force_drop_existing_does_not_bypass_the_in_use_refusal() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        seed_prefers_statement(&metadata, ctx.executor.caller_namespace);
        let err = handle_schema_replace(replace_req(V2, [36u8; 16]), &ctx)
            .await
            .expect_err("force confirms replacement but cannot orphan rows");
        assert!(
            matches!(err, OpError::Conflict(_)),
            "force is not permission to leave rows unable to name their type"
        );
    }

    #[tokio::test]
    async fn replace_marks_the_extractor_registry_dirty() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1);
        assert!(!ctx
            .extractors_dirty
            .load(std::sync::atomic::Ordering::Acquire));

        handle_schema_replace(replace_req(V2, [21u8; 16]), &ctx)
            .await
            .expect("replace");

        assert!(
            ctx.extractors_dirty
                .load(std::sync::atomic::Ordering::Acquire),
            "without the dirty flag, the shard would keep dispatching extractors \
             the replace deleted"
        );
    }

    #[tokio::test]
    async fn same_request_id_same_doc_replays_without_reapplying() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1); // active version 1
        let rid = [7u8; 16];

        let first = handle_schema_replace(replace_req(V2, rid), &ctx)
            .await
            .expect("first replace");
        assert_eq!(first.schema_version, 2, "replace bumps version once");
        assert!(
            first.dropped_count >= 1,
            "the pre-existing declared predicate must be dropped"
        );
        let version_after_first = active(&metadata);
        assert_eq!(version_after_first, Some(2));

        // Replay: same request_id + same doc. Must return the cached
        // response and must NOT drop+re-upload (version stays at 2).
        let second = handle_schema_replace(replace_req(V2, rid), &ctx)
            .await
            .expect("replay");
        assert_eq!(
            first, second,
            "replay must return the byte-identical cached response"
        );
        assert_eq!(
            active(&metadata),
            version_after_first,
            "replay must not bump the schema version a second time"
        );
    }

    #[tokio::test]
    async fn cross_namespace_replace_is_rejected_without_mutation() {
        // Caller bound to `other`; the DSL declares `acme`. The replace
        // must be refused as Unauthorized before any drop/re-upload, and
        // acme's seeded schema must survive untouched.
        let (_dir, ctx, metadata) = build_ctx_for("other");
        seed_schema(&metadata, V1); // acme active version 1
        let before = active(&metadata);
        assert_eq!(before, Some(1));

        let err = handle_schema_replace(replace_req(V2, [3u8; 16]), &ctx)
            .await
            .expect_err("cross-namespace replace must be rejected");
        assert!(
            matches!(err, OpError::Unauthorized(_)),
            "expected Unauthorized, got {err:?}"
        );
        assert_eq!(
            active(&metadata),
            before,
            "a rejected cross-namespace replace must not mutate the foreign schema"
        );
    }

    #[tokio::test]
    async fn replace_enqueues_flag_sweep_for_new_version() {
        // Mirrors the SCHEMA_UPLOAD sweep test: after a destructive
        // SCHEMA_REPLACE drops the old predicate, a SchemaFlagSweepJob for
        // the affected namespace + new version must be enqueued so the
        // migration worker marks old-schema statements stale.
        let (_dir, ctx, metadata, rx) = build_ctx_with_sweep("acme");
        seed_schema(&metadata, V1); // active version 1 (declares `prefers`)

        let resp = handle_schema_replace(replace_req(V2, [11u8; 16]), &ctx)
            .await
            .expect("replace");
        assert_eq!(resp.schema_version, 2);
        assert!(
            resp.dropped_count >= 1,
            "the pre-existing `prefers` predicate must be dropped"
        );

        let job = rx
            .try_recv()
            .expect("SCHEMA_REPLACE must enqueue a flag-sweep job");
        assert_eq!(job.namespace, "acme");
        assert_eq!(
            job.new_version, 2,
            "sweep must target the version the replace committed"
        );
        // Exactly one job — no double-enqueue.
        assert!(
            rx.try_recv().is_err(),
            "a single replace must enqueue exactly one sweep"
        );
    }

    #[tokio::test]
    async fn replace_replay_does_not_reenqueue_flag_sweep() {
        // A same-request_id replay short-circuits at the idempotency check
        // and must NOT enqueue a second sweep.
        let (_dir, ctx, metadata, rx) = build_ctx_with_sweep("acme");
        seed_schema(&metadata, V1);
        let rid = [12u8; 16];

        handle_schema_replace(replace_req(V2, rid), &ctx)
            .await
            .expect("first replace");
        let _first_job = rx.try_recv().expect("first replace enqueues a sweep");

        handle_schema_replace(replace_req(V2, rid), &ctx)
            .await
            .expect("replay");
        assert!(
            rx.try_recv().is_err(),
            "replay must not enqueue a second sweep"
        );
    }

    #[tokio::test]
    async fn same_request_id_different_doc_conflicts() {
        let (_dir, ctx, metadata) = build_ctx();
        seed_schema(&metadata, V1); // active version 1
        let rid = [9u8; 16];

        handle_schema_replace(replace_req(V2, rid), &ctx)
            .await
            .expect("first replace");
        let version_after = active(&metadata);
        assert_eq!(version_after, Some(2));

        // Same request_id, different document → Conflict, no mutation.
        let err = handle_schema_replace(replace_req(V3, rid), &ctx)
            .await
            .expect_err("same request_id with different params must conflict");
        assert!(
            matches!(err, OpError::Conflict(_)),
            "expected Conflict, got {err:?}"
        );
        assert_eq!(
            active(&metadata),
            version_after,
            "a conflicting replay must not mutate the schema"
        );
    }
}
