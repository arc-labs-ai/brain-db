//! Schema wire-op handlers — `SCHEMA_UPLOAD / _GET / _LIST /
//! _VALIDATE`.
//!
//! Each handler:
//!
//! 1. Validates wire-layer input (1 MiB cap on `schema_document`).
//! 2. Parses via `brain_protocol::schema::parse_schema`.
//! 3. Validates via `brain_protocol::schema::validate`.
//! 4. For UPLOAD: submits a `Phase::UpsertSchema` through the unified
//!    writer — apply re-parses the document and calls
//!    `brain_metadata::schema::store::schema_upload` inside the write's
//!    own transaction — then emits the `SchemaUpdated` subscription
//!    event.
//! 5. For GET / LIST / VALIDATE: opens an rtxn and reads.
//!
//! Parse/validate failures don't become `OpError`s — they ride in
//! the response body's `validation_errors` field with
//! `schema_version = 0`.

use crate::clock::now_unix_nanos;
use brain_core::{Cardinality, RequestId, StatementKind};
use brain_metadata::entity::types::entity_type_lookup_rtxn;
use brain_metadata::extractor::ops::extractor_lookup_by_qname;
use brain_metadata::relation::types::relation_type_lookup_by_qname;
use brain_metadata::space_schema::{read_space_schema, SpaceSchemaDecls};
use brain_metadata::{DeclScope, RowScope, SchemaVersionRow, VALIDATOR_VERSION};
// One encoding of an object declaration, shared with the apply path, so
// the pre-flight can't classify a re-upload differently than apply does.
use brain_metadata::schema::apply::{declared_object_entity_type, object_type_constraint_byte};
use brain_metadata::schema::predicate::predicate_lookup_by_qname;
use brain_metadata::schema::store::{
    active_source_covers, declaring_scope, effective_schema, schema_active, schema_get,
    schema_list, EffectiveSchemaError,
};
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_metadata::tables::scope::SPACE_BASE;
use brain_protocol::envelope::response::EventType;
use brain_protocol::schema::render::render_schema_verified;
use brain_protocol::schema::{parse_schema, validate_located_with, validate_namespace, ParseError};
use brain_protocol::schema::{
    CardinalityAst, EntityTypeDef, ExtractorKindAst, ObjectTypeDecl, PredicateDef, RelationTypeDef,
    Schema, SchemaItem, StatementKindAst, SubjectTypeDecl, ValidatedSchema,
};
use brain_protocol::{
    GraphEventPayload, SchemaGetRequest, SchemaGetResponse, SchemaListItemWire, SchemaListRequest,
    SchemaListResponseFrame, SchemaUpdatedEvent, SchemaUploadRequest, SchemaUploadResponse,
    SchemaValidateRequest, SchemaValidateResponse,
};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::events::emit_graph_event;
use crate::handlers::limits::{
    check_byte_len, MERGED_SCHEMA_SOURCE_MAX_BYTES, SCHEMA_DOCUMENT_MAX_BYTES,
};
use crate::handlers::schema_scope;
use crate::handlers::schema_wire;
use crate::handlers::writer_handle::real_writer_handle;
use crate::write::{Phase, PhaseAck, Write, WriteId};

// ---------------------------------------------------------------------------
// SCHEMA_UPLOAD
// ---------------------------------------------------------------------------

pub async fn handle_schema_upload(
    req: SchemaUploadRequest,
    ctx: &OpsContext,
) -> Result<SchemaUploadResponse, OpError> {
    check_document_cap(&req.schema_document)?;

    // 1. Parse.
    let schema = match parse_schema(&req.schema_document) {
        Ok(s) => s,
        Err(e) => return Ok(parse_failed_upload_response(e)),
    };

    // 2. The `namespace` declaration's own checks run first, so a reserved or
    //    malformed namespace is still reported as a validation error rather
    //    than the authorization failure the tenant check below would give.
    if let Err(errs) = validate_namespace(&schema) {
        return Ok(SchemaUploadResponse {
            namespace: schema.namespace.clone(),
            schema_version: 0,
            validation_errors: schema_wire::validation_errors(errs.iter()),
            backward_compatible: true,
            migration_summary_blob: Vec::new(),
        });
    }

    // 2c. Tenant binding, BEFORE the rest of validation, because it consults
    //    persisted state (step 2a) and that state must stay invisible to a
    //    caller targeting someone else's namespace. A caller may only declare
    //    schema for their own namespace; otherwise a cross-tenant upload could
    //    use the merge-conflict response as an existence oracle for the
    //    foreign namespace's declarations. The seeded `brain` system namespace
    //    is never a user's own name (dispatch refuses a caller that resolves
    //    to SYSTEM), so this also blocks writing the system schema.
    let namespace = schema.namespace.clone();
    let caller_name = schema_scope::caller_namespace_name(ctx)?;
    if namespace != caller_name {
        return Err(OpError::Unauthorized(format!(
            "schema_upload: caller in namespace {caller_name:?} cannot declare schema for namespace {namespace:?}"
        )));
    }

    // 2d. Resolve the scope this document declares at — the namespace base by
    //     default, or an overlay at the caller's own effective space when the
    //     request explicitly asks for one. Resolved here, straight after the
    //     tenant binding and before any state-dependent step: the merge
    //     pre-flight below has to ask its questions from the scope the upload
    //     will land at, and a scope the caller has no space for is a refusal
    //     that should cost nothing.
    let space = schema_scope::declaration_space(ctx, req.scope)?;

    // 2a. Validate against what this document will MERGE INTO, not against
    //     the document alone. UPLOAD is additive, so naming a type an earlier
    //     upload (or the system schema) declared is legitimate — validating in
    //     isolation rejected it as "not a declared entity_type".
    let declared = schema_scope::merge_declared_context(ctx, &namespace, space)?;

    // 2b. Validate.
    let validated = match validate_located_with(&req.schema_document, &schema, &declared) {
        Ok(v) => v,
        Err(errs) => {
            return Ok(SchemaUploadResponse {
                namespace,
                schema_version: 0,
                validation_errors: schema_wire::validation_errors(errs.iter()),
                backward_compatible: true,
                migration_summary_blob: Vec::new(),
            });
        }
    };

    // 3. Associative-merge pre-flight against current state. For each
    //    declared item, classify as Insert / Idempotent / Conflict.
    //    Conflict aborts the upload before any commit; if every item is
    //    Idempotent we return the current active version without
    //    bumping (re-upload of an unchanged schema is a no-op so
    //    operators can safely re-apply the same DSL).
    //
    //    Runs BEFORE the dry-run exit: a dry run must predict the real
    //    upload, conflicts included. Returning early here would report a
    //    conflicting document as an accepted next version.
    let merge_summary = classify_schema_merge(ctx, &validated, space)?;

    // 3a. A document is only a no-op if the stored SOURCE already carries it
    //     too. `all_idempotent` is judged against the interned definitions
    //     alone, so without this a namespace whose source had been narrowed
    //     stayed narrowed forever: re-uploading the full schema was classified
    //     idempotent and skipped. An unchanged re-upload still short-circuits.
    let source_covers = active_source_covers_for(ctx, &namespace, space, validated.as_schema())?;

    // 3b. SCHEMA_GET returns the whole merged document in one frame and takes
    //     no limit, so the merged source is bounded here, at the only point a
    //     client can still act on the refusal. A document the stored source
    //     already carries adds nothing to that total, so only a growing upload
    //     is projected against the cap.
    if !source_covers {
        check_merged_schema_source_cap(ctx, &namespace, space, req.schema_document.len())?;
    }

    let is_no_op = merge_summary.all_idempotent && source_covers;

    // 4. Dry-run → don't persist. An all-idempotent document would not
    //    bump the version, so report the current one.
    if req.dry_run {
        let current = schema_scope::current_active(ctx, &namespace, space)?;
        let would_be = match (is_no_op, current) {
            (true, Some(version)) => version,
            _ => current.unwrap_or(0).saturating_add(1),
        };
        return Ok(SchemaUploadResponse {
            namespace,
            schema_version: would_be,
            validation_errors: Vec::new(),
            backward_compatible: true,
            migration_summary_blob: Vec::new(),
        });
    }

    if let (true, Some(version)) = (is_no_op, merge_summary.current_version) {
        return Ok(SchemaUploadResponse {
            namespace,
            schema_version: version,
            validation_errors: Vec::new(),
            backward_compatible: true,
            migration_summary_blob: Vec::new(),
        });
    }

    // 5. Persist via the unified submit(Write) path.
    let now = now_unix_nanos();
    let from_version = schema_scope::current_active(ctx, &namespace, space)?.unwrap_or(0);

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_schema_upload_request(&req);
    let phase = Phase::UpsertSchema {
        namespace: namespace.clone(),
        // Informational; apply::apply_upsert_schema recomputes inside
        // its wtxn via the canonical schema_store::schema_upload helper
        // (which calls next_version_in). Kept on the Phase for trace /
        // metric labels.
        version: from_version.saturating_add(1),
        // Where the declarations land. Carried on the phase so the apply and
        // the WAL body it feeds both read one value chosen here — see
        // `Phase::UpsertSchema::space`.
        space,
        // Source text — apply re-parses + re-validates. We deliberately
        // don't ship an rkyv-encoded ValidatedSchema through the Phase
        // because brain-ops doesn't carry the serde infrastructure;
        // parsing is cheap and SCHEMA_UPLOAD is an operator-rate op.
        blob: req.schema_document.as_bytes().to_vec(),
        declared_predicates: Vec::new(),
        declared_relation_types: Vec::new(),
        declared_entity_types: Vec::new(),
        created_at_unix_nanos: now,
        // Plain UPLOAD is additive: no destructive delta.
        replace_all: false,
        drops: Vec::new(),
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer
        .submit(write)
        .await
        .map_err(schema_scope::map_writer_err)?;
    let new_version = match ack.single_phase() {
        PhaseAck::UpsertedSchema { version, .. } => *version,
        other => {
            return Err(OpError::Internal(format!(
                "submit(UpsertSchema) returned unexpected PhaseAck: {other:?}"
            )));
        }
    };

    // The upload committed and may have added or changed extractor
    // rows. Flag the registry dirty so the extractor worker rebuilds it
    // from the freshly-persisted `EXTRACTORS_TABLE` on its next cycle;
    // a newly-declared extractor then fires without a shard restart. We
    // only flip the flag here (cheap) — the actual rebuild, which needs
    // the classifier model / LLM router, runs off the request path in
    // the worker. Reaching this point means the merge was non-idempotent
    // (the all-idempotent short-circuit above already returned), so a
    // byte-equal re-upload never thrashes the registry.
    ctx.extractors_dirty
        .store(true, std::sync::atomic::Ordering::Release);

    // 5. Emit event post-commit.
    emit_graph_event(
        ctx,
        EventType::SchemaUpdated,
        GraphEventPayload::SchemaUpdated(SchemaUpdatedEvent {
            namespace: namespace.clone(),
            from_version,
            to_version: new_version,
            backward_compatible: true,
        }),
        now,
    )
    .await;

    Ok(SchemaUploadResponse {
        namespace,
        schema_version: new_version,
        validation_errors: Vec::new(),
        backward_compatible: true,
        migration_summary_blob: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// SCHEMA_GET
// ---------------------------------------------------------------------------

/// Version 0 returns the effective document, merging the base with the space's
/// overlay. The overlay wins on the same kind and name. The reported version
/// is the space's active version, or the base's when the space declares nothing.
/// An explicit version returns that stored version from the declaring scope.
pub async fn handle_schema_get(
    req: SchemaGetRequest,
    ctx: &OpsContext,
) -> Result<SchemaGetResponse, OpError> {
    let caller_name = schema_scope::caller_namespace_name(ctx)?;
    let namespace = readable_namespace(&caller_name, req.namespace)?;
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    stored_schema_get(
        &rtxn,
        DeclScope::space(&namespace, ctx.executor.caller_space.into()),
        req.version,
    )
}

/// SCHEMA_GET from one read transaction of the caller's exact generation,
/// which owns `scope`.
///
/// The caller's own namespace answers with the space's active schema: version
/// 0 or the active version renders its declarations qualified under that
/// namespace, and any other version is NotFound, because a space keeps only
/// its active schema. A space that declared no schema is NotFound. The `brain`
/// system namespace answers from the system schema seeded into the
/// generation. Any other namespace is NotFound.
///
/// # Errors
/// NotFound as above, and Internal for a store fault or a declaration the
/// schema language cannot express.
pub fn schema_get_in(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    caller_namespace: &str,
    req: SchemaGetRequest,
) -> Result<SchemaGetResponse, OpError> {
    let namespace = readable_namespace(caller_namespace, req.namespace)?;
    if namespace == SYSTEM_SCHEMA_NAMESPACE {
        return stored_schema_get(
            txn,
            DeclScope::space(&namespace, scope.space_id_bytes),
            req.version,
        );
    }
    let active = read_space_schema(txn, scope)
        .map_err(|e| OpError::Internal(format!("space schema read: {e}")))?
        .ok_or_else(|| no_active_schema(&namespace))?;
    if req.version != 0 && req.version != active.version() {
        return Err(OpError::NotFound {
            what: "schema",
            detail: format!("namespace={namespace:?} version={}", req.version),
        });
    }
    let schema_document = render_space_schema(&namespace, active.decls())?;
    Ok(SchemaGetResponse {
        namespace,
        schema_version: active.version(),
        schema_document,
        uploaded_at_unix_nanos: 0,
        validator_version: VALIDATOR_VERSION,
    })
}

/// The namespace a schema read names, an empty one meaning the caller's own.
/// Only their own namespace and the always-public `brain` system namespace
/// are readable; any other is NotFound.
fn readable_namespace(caller_name: &str, requested: String) -> Result<String, OpError> {
    let namespace = if requested.is_empty() {
        caller_name.to_owned()
    } else {
        requested
    };
    if caller_may_read_namespace(caller_name, &namespace) {
        Ok(namespace)
    } else {
        Err(no_active_schema(&namespace))
    }
}

/// The refusal for a namespace with no readable schema. A foreign namespace
/// gets the same answer, so it cannot be probed for existence.
fn no_active_schema(namespace: &str) -> OpError {
    OpError::NotFound {
        what: "schema",
        detail: format!("no active schema for namespace {namespace:?}"),
    }
}

/// SCHEMA_GET over the schema version tables at `scope`.
fn stored_schema_get(
    rtxn: &redb::ReadTransaction,
    scope: DeclScope<'_>,
    version: u32,
) -> Result<SchemaGetResponse, OpError> {
    let namespace = scope.namespace();
    if version == 0 {
        let effective = effective_schema(rtxn, scope)
            .map_err(map_effective_schema_error)?
            .ok_or_else(|| no_active_schema(namespace))?;
        let row = effective.reported_row();
        let schema_document = render_schema_verified(effective.schema())
            .or_else(|| row.source_text.clone())
            .unwrap_or_default();
        return Ok(SchemaGetResponse {
            namespace: namespace.to_owned(),
            schema_version: row.version,
            schema_document,
            uploaded_at_unix_nanos: row.uploaded_at_unix_nanos,
            validator_version: row.validator_version,
        });
    }

    let read_space = declaring_scope(rtxn, scope)
        .map_err(schema_scope::map_schema_store_error)?
        .unwrap_or(scope.space_id());
    let row = schema_get(rtxn, DeclScope::space(namespace, read_space), version)
        .map_err(schema_scope::map_schema_store_error)?
        .ok_or_else(|| OpError::NotFound {
            what: "schema",
            detail: format!("namespace={namespace:?} version={version}"),
        })?;

    // `source_text` is the single document uploaded for this version. Since
    // UPLOAD became additive, that document is only a fragment of what the
    // version actually declares — the merged AST in `source` is the schema —
    // so the document handed back is rendered from the AST, which is also
    // what makes `schema get` output re-uploadable. Falls back to the stored
    // text if the AST holds something the DSL cannot express.
    let schema_document =
        serde_json::from_slice::<brain_protocol::schema::ast::Schema>(&row.source)
            .ok()
            .and_then(|s| render_schema_verified(&s))
            .or(row.source_text)
            .unwrap_or_default();

    Ok(SchemaGetResponse {
        namespace: row.namespace,
        schema_version: row.version,
        schema_document,
        uploaded_at_unix_nanos: row.uploaded_at_unix_nanos,
        validator_version: row.validator_version,
    })
}

fn map_effective_schema_error(err: EffectiveSchemaError) -> OpError {
    match err {
        EffectiveSchemaError::Store(err) => schema_scope::map_schema_store_error(err),
        EffectiveSchemaError::Decode { .. } | EffectiveSchemaError::ForeignNamespace { .. } => {
            OpError::Internal(err.to_string())
        }
    }
}

/// The space's declarations qualified under `namespace`, as one schema
/// document. A predicate states its kind (`Any` when unconstrained), `object:
/// Any`, its statefulness and volatility; a relation type names each endpoint
/// by its local name, `Any` when unconstrained, at `many_to_many`.
///
/// # Errors
/// Internal when the document does not parse back to the same declarations.
fn render_space_schema(namespace: &str, decls: &SpaceSchemaDecls) -> Result<String, OpError> {
    let local = |qualified: &str| -> Option<String> {
        qualified
            .split_once(':')
            .filter(|(owner, _)| *owner == namespace)
            .map(|(_, name)| name.to_owned())
    };
    let endpoint = |name: Option<&str>| {
        name.and_then(|name| name.split_once(':'))
            .map_or_else(|| "Any".to_owned(), |(_, local)| local.to_owned())
    };
    let entity_types = decls.entity_types().filter_map(|name| {
        local(name.as_str()).map(|name| {
            SchemaItem::EntityType(EntityTypeDef {
                name,
                attributes: Vec::new(),
            })
        })
    });
    let predicates = decls.predicates().filter_map(|decl| {
        local(decl.name().as_str()).map(|name| {
            SchemaItem::Predicate(PredicateDef {
                name,
                kind: decl
                    .kind()
                    .map_or(StatementKindAst::Any, statement_kind_ast),
                subject: None,
                object: ObjectTypeDecl::Any,
                stateful: Some(decl.is_stateful()),
                volatile: decl.volatile(),
                description: None,
                retention: None,
            })
        })
    });
    let relation_types = decls.relation_types().filter_map(|decl| {
        local(decl.name().as_str()).map(|name| {
            SchemaItem::RelationType(RelationTypeDef {
                name,
                from_type: endpoint(decl.from()),
                to_type: endpoint(decl.to()),
                cardinality: CardinalityAst::ManyToMany,
                symmetric: false,
                hierarchy: None,
                properties: Vec::new(),
                description: None,
            })
        })
    });
    let schema = Schema {
        namespace: namespace.to_owned(),
        items: entity_types
            .chain(predicates)
            .chain(relation_types)
            .collect(),
        source: None,
    };
    render_schema_verified(&schema).ok_or_else(|| {
        OpError::Internal(format!(
            "the space schema of namespace {namespace:?} is not expressible as a schema document"
        ))
    })
}

fn statement_kind_ast(kind: StatementKind) -> StatementKindAst {
    match kind {
        StatementKind::Fact => StatementKindAst::Fact,
        StatementKind::Preference => StatementKindAst::Preference,
        StatementKind::Event => StatementKindAst::Event,
        StatementKind::Attribute => StatementKindAst::Attribute,
        StatementKind::Relation => StatementKindAst::Relation,
        StatementKind::Directive => StatementKindAst::Directive,
        // A space schema admits built-in kinds only.
        StatementKind::Custom(_) => StatementKindAst::Any,
    }
}

// ---------------------------------------------------------------------------
// SCHEMA_LIST
// ---------------------------------------------------------------------------

/// Lists the space's history followed by the base's, newest first within
/// each scope. A base caller sees only the base history.
pub async fn handle_schema_list(
    req: SchemaListRequest,
    ctx: &OpsContext,
) -> Result<SchemaListResponseFrame, OpError> {
    let caller_name = schema_scope::caller_namespace_name(ctx)?;
    let listing = SchemaListing::of(&caller_name, ctx.executor.caller_space.into(), req)?;
    let Some(namespace) = listing.readable(&caller_name) else {
        return Ok(listing.empty());
    };
    let rows = {
        let rtxn = ctx
            .executor
            .tenant_store()?
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        stored_schema_rows(&rtxn, DeclScope::space(namespace, listing.space))?
    };
    Ok(listing.page(rows))
}

/// SCHEMA_LIST from one read transaction of the caller's exact generation,
/// which owns `scope`.
///
/// The caller's own namespace lists the space's active version alone, since a
/// space keeps no earlier versions; a space that declared no schema lists
/// nothing. The `brain` system namespace lists the system schema seeded into
/// the generation. Any other namespace lists nothing.
///
/// # Errors
/// InvalidField for a cursor of another scope, and Internal for a store fault.
pub fn schema_list_in(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    caller_namespace: &str,
    req: SchemaListRequest,
) -> Result<SchemaListResponseFrame, OpError> {
    let listing = SchemaListing::of(caller_namespace, scope.space_id_bytes, req)?;
    let Some(namespace) = listing.readable(caller_namespace) else {
        return Ok(listing.empty());
    };
    if namespace == SYSTEM_SCHEMA_NAMESPACE {
        let rows = stored_schema_rows(txn, DeclScope::space(namespace, listing.space))?;
        return Ok(listing.page(rows));
    }
    let active = read_space_schema(txn, scope)
        .map_err(|e| OpError::Internal(format!("space schema read: {e}")))?;
    let space_rows = active
        .map(|active| SchemaListItemWire {
            schema_version: active.version(),
            uploaded_at_unix_nanos: 0,
            validator_version: VALIDATOR_VERSION,
            has_source_text: false,
        })
        .into_iter()
        .collect();
    Ok(listing.page(SchemaRows {
        space: space_rows,
        base: Vec::new(),
    }))
}

/// A SCHEMA_LIST request resolved against its caller: the namespace it names
/// (an empty one meaning the caller's own), the space whose overlay it lists,
/// and where a cursor resumes it.
struct SchemaListing {
    req: SchemaListRequest,
    space: [u8; 16],
    resume_after: Option<(SchemaCursorSegment, u32)>,
}

/// One scope's listed versions, newest first: the space overlay's, then the
/// namespace base's.
struct SchemaRows {
    space: Vec<SchemaListItemWire>,
    base: Vec<SchemaListItemWire>,
}

impl SchemaListing {
    fn of(caller_name: &str, space: [u8; 16], req: SchemaListRequest) -> Result<Self, OpError> {
        let req = SchemaListRequest {
            namespace: if req.namespace.is_empty() {
                caller_name.to_owned()
            } else {
                req.namespace
            },
            ..req
        };
        let resume_after =
            decode_schema_cursor(DeclScope::space(&req.namespace, space), &req.cursor)?;
        Ok(Self {
            req,
            space,
            resume_after,
        })
    }

    /// The listed namespace when the caller may read it.
    fn readable(&self, caller_name: &str) -> Option<&str> {
        caller_may_read_namespace(caller_name, &self.req.namespace)
            .then_some(self.req.namespace.as_str())
    }

    /// The answer for a namespace the caller may not read: the shape of a
    /// namespace with no declared schema, so a foreign tenant's declarations
    /// cannot be probed for existence.
    fn empty(self) -> SchemaListResponseFrame {
        SchemaListResponseFrame {
            namespace: self.req.namespace,
            items: Vec::new(),
            total: 0,
            next_cursor: Vec::new(),
            is_final: true,
        }
    }

    fn page(self, rows: SchemaRows) -> SchemaListResponseFrame {
        let scope = DeclScope::space(&self.req.namespace, self.space);
        let (space_rows, base_rows) = (rows.space, rows.base);
        let total = (space_rows.len() + base_rows.len()) as u32;
        let (space_start, base_start) = match self.resume_after {
            Some((SchemaCursorSegment::Base, version)) => (
                space_rows.len(),
                base_rows.partition_point(|row| row.schema_version >= version),
            ),
            Some((SchemaCursorSegment::Overlay, version)) => (
                space_rows.partition_point(|row| row.schema_version >= version),
                0,
            ),
            None => (0, 0),
        };
        let space_remaining = &space_rows[space_start..];
        let base_remaining = &base_rows[base_start..];
        let remaining_len = space_remaining.len() + base_remaining.len();
        let page_len = if self.req.limit == 0 {
            remaining_len
        } else {
            remaining_len.min(self.req.limit as usize)
        };
        let is_final = page_len == remaining_len;
        let next_cursor = if is_final {
            Vec::new()
        } else if page_len <= space_remaining.len() {
            encode_schema_cursor(
                scope,
                SchemaCursorSegment::Overlay,
                space_remaining[page_len - 1].schema_version,
            )
        } else {
            let row = &base_remaining[page_len - space_remaining.len() - 1];
            encode_schema_cursor(scope, SchemaCursorSegment::Base, row.schema_version)
        };
        let items = space_remaining
            .iter()
            .chain(base_remaining)
            .take(page_len)
            .cloned()
            .collect();
        SchemaListResponseFrame {
            namespace: self.req.namespace,
            items,
            total,
            next_cursor,
            is_final,
        }
    }
}

/// The versions stored in the schema version tables for `scope`'s overlay,
/// none for a base scope, and for its namespace base.
fn stored_schema_rows(
    rtxn: &redb::ReadTransaction,
    scope: DeclScope<'_>,
) -> Result<SchemaRows, OpError> {
    let listed = |rows: Vec<SchemaVersionRow>| {
        rows.into_iter()
            .map(|row| SchemaListItemWire {
                schema_version: row.version,
                uploaded_at_unix_nanos: row.uploaded_at_unix_nanos,
                validator_version: row.validator_version,
                has_source_text: row.source_text.is_some(),
            })
            .collect()
    };
    let space = if scope.space_id() == SPACE_BASE {
        Vec::new()
    } else {
        schema_list(rtxn, scope).map_err(schema_scope::map_schema_store_error)?
    };
    let base = schema_list(rtxn, DeclScope::base(scope.namespace()))
        .map_err(schema_scope::map_schema_store_error)?;
    Ok(SchemaRows {
        space: listed(space),
        base: listed(base),
    })
}

const SCHEMA_CURSOR_TAG: u8 = 2;
const SCHEMA_CURSOR_HEADER_LEN: usize = 1 + 1 + 16 + 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchemaCursorSegment {
    Overlay = 0,
    Base = 1,
}

impl SchemaCursorSegment {
    fn to_byte(self) -> u8 {
        self as u8
    }

    fn from_byte(byte: u8) -> Option<Self> {
        const OVERLAY: u8 = SchemaCursorSegment::Overlay as u8;
        const BASE: u8 = SchemaCursorSegment::Base as u8;
        match byte {
            OVERLAY => Some(Self::Overlay),
            BASE => Some(Self::Base),
            _ => None,
        }
    }
}

fn encode_schema_cursor(
    scope: DeclScope<'_>,
    segment: SchemaCursorSegment,
    version: u32,
) -> Vec<u8> {
    let namespace = scope.namespace().as_bytes();
    let mut cursor = Vec::with_capacity(SCHEMA_CURSOR_HEADER_LEN + namespace.len());
    cursor.push(SCHEMA_CURSOR_TAG);
    cursor.push(segment.to_byte());
    cursor.extend_from_slice(&scope.space_id());
    cursor.extend_from_slice(&version.to_le_bytes());
    cursor.extend_from_slice(namespace);
    cursor
}

fn decode_schema_cursor(
    scope: DeclScope<'_>,
    cursor: &[u8],
) -> Result<Option<(SchemaCursorSegment, u32)>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    let resume_after = match cursor.split_first_chunk::<SCHEMA_CURSOR_HEADER_LEN>() {
        Some(([SCHEMA_CURSOR_TAG, segment, space @ .., a, b, c, d], namespace))
            if *space == scope.space_id() && namespace == scope.namespace().as_bytes() =>
        {
            SchemaCursorSegment::from_byte(*segment)
                .map(|segment| (segment, u32::from_le_bytes([*a, *b, *c, *d])))
        }
        _ => None,
    };
    resume_after.map(Some).ok_or_else(|| OpError::InvalidField {
        field: "cursor".into(),
        expected: None,
        actual: None,
        reason: "malformed cursor or cursor for another schema scope".into(),
    })
}

// ---------------------------------------------------------------------------
// SCHEMA_VALIDATE
// ---------------------------------------------------------------------------

pub async fn handle_schema_validate(
    req: SchemaValidateRequest,
    ctx: &OpsContext,
) -> Result<SchemaValidateResponse, OpError> {
    check_document_cap(&req.schema_document)?;

    let schema = match parse_schema(&req.schema_document) {
        Ok(s) => s,
        Err(e) => {
            return Ok(SchemaValidateResponse {
                namespace: String::new(),
                would_be_version: 0,
                validation_errors: vec![schema_wire::parse_error(&e)],
            });
        }
    };

    // Namespace-shape errors first, for the same reason as SCHEMA_UPLOAD.
    if let Err(errs) = validate_namespace(&schema) {
        return Ok(SchemaValidateResponse {
            namespace: schema.namespace.clone(),
            would_be_version: 0,
            validation_errors: schema_wire::validation_errors(errs.iter()),
        });
    }

    // Tenant binding, mirroring SCHEMA_UPLOAD: a caller may only validate a
    // DSL targeting their own namespace, checked before any persisted state is
    // consulted so neither `would_be_version` nor the merge context can serve
    // as an existence oracle for another tenant.
    let namespace = schema.namespace.clone();
    let caller_name = schema_scope::caller_namespace_name(ctx)?;
    if namespace != caller_name {
        return Err(OpError::Unauthorized(format!(
            "schema_validate: caller in namespace {caller_name:?} cannot validate schema for namespace {namespace:?}"
        )));
    }
    // VALIDATE must predict UPLOAD, so it resolves references against the
    // same merge target.
    let space = schema_scope::declaration_space(ctx, req.scope)?;
    // VALIDATE predicts UPLOAD's merged-source refusal too, under the same
    // "a covered document grows nothing" guard, so a dry run never reports a
    // document the upload would reject.
    if !active_source_covers_for(ctx, &namespace, space, &schema)? {
        check_merged_schema_source_cap(ctx, &namespace, space, req.schema_document.len())?;
    }
    let declared = schema_scope::merge_declared_context(ctx, &namespace, space)?;

    match validate_located_with(&req.schema_document, &schema, &declared) {
        Ok(v) => {
            let namespace = v.as_schema().namespace.clone();
            let would_be = schema_scope::current_active(ctx, &namespace, space)?
                .unwrap_or(0)
                .saturating_add(1);
            Ok(SchemaValidateResponse {
                namespace,
                would_be_version: would_be,
                validation_errors: Vec::new(),
            })
        }
        Err(errs) => Ok(SchemaValidateResponse {
            namespace: schema.namespace,
            would_be_version: 0,
            validation_errors: schema_wire::validation_errors(errs.iter()),
        }),
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// BLAKE3 over the canonical SCHEMA_UPLOAD request fields. Excludes
/// `request_id` (cache key) and `dry_run` (dry_run never reaches the
/// writer). `allow_breaking` folds in because flipping it counts as a
/// different operator intent and should surface as `Conflict` on
/// matching-request_id reuse.
///
/// `scope` folds in for the same reason, and more sharply: the same document
/// declared at the namespace base and declared as a space overlay are two
/// different writes landing in two different places. Leaving it out would let
/// a retried request_id replay the first one's ack for the second one's
/// intent, so the caller would be told its overlay landed when the base
/// upload is what exists.
///
/// The hash takes the wire `scope`, not the resolved 16-byte space: the space
/// is already pinned by the `WriteId`, which is keyed on
/// `(request_id, caller_space)`.
fn hash_schema_upload_request(req: &SchemaUploadRequest) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"schema_upload:");
    h.update(req.schema_document.as_bytes());
    h.update(b"\0");
    h.update(&[u8::from(req.allow_breaking)]);
    h.update(&[req.scope as u8]);
    *h.finalize().as_bytes()
}

fn check_document_cap(doc: &str) -> Result<(), OpError> {
    if doc.is_empty() {
        return Err(OpError::InvalidRequest(
            "schema_document must be non-empty".into(),
        ));
    }
    check_byte_len("schema_document", doc.len(), SCHEMA_DOCUMENT_MAX_BYTES)?;
    Ok(())
}

fn check_merged_schema_source_cap(
    ctx: &OpsContext,
    namespace: &str,
    space: [u8; 16],
    document_len: usize,
) -> Result<(), OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    let current = schema_active(&rtxn, DeclScope::space(namespace, space))
        .map_err(schema_scope::map_schema_store_error)?;
    let stored_len = match current {
        Some(version) => schema_get(&rtxn, DeclScope::space(namespace, space), version)
            .map_err(schema_scope::map_schema_store_error)?
            .map(|row| row.source.len())
            .unwrap_or(0),
        None => 0,
    };
    let projected = stored_len.saturating_add(document_len);
    check_byte_len(
        "merged schema source",
        projected,
        MERGED_SCHEMA_SOURCE_MAX_BYTES,
    )
}

/// True when the client-supplied namespace is one the caller may read:
/// their own tenant, or the always-public `brain` system namespace.
fn caller_may_read_namespace(caller_name: &str, requested: &str) -> bool {
    requested == caller_name || requested == SYSTEM_SCHEMA_NAMESPACE
}

/// Whether `namespace`'s stored source already declares everything in
/// `schema` — the second half of the upload no-op test.
fn active_source_covers_for(
    ctx: &OpsContext,
    namespace: &str,
    space: [u8; 16],
    schema: &brain_protocol::schema::Schema,
) -> Result<bool, OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    active_source_covers(&rtxn, DeclScope::space(namespace, space), schema)
        .map_err(schema_scope::map_schema_store_error)
}

fn parse_failed_upload_response(e: ParseError) -> SchemaUploadResponse {
    SchemaUploadResponse {
        namespace: String::new(),
        schema_version: 0,
        validation_errors: vec![schema_wire::parse_error(&e)],
        backward_compatible: true,
        migration_summary_blob: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Associative-merge pre-flight.
// ---------------------------------------------------------------------------

/// Outcome of a single declaration's merge classification.
#[derive(Debug)]
struct MergeSummary {
    /// `Some` if the namespace already has a schema active.
    current_version: Option<u32>,
    /// `true` when every declared item already exists with matching
    /// constraints — the upload is a no-op.
    all_idempotent: bool,
}

/// Walk `validated.items` and classify each declaration against the
/// current persisted state. Returns the conflict-free summary; on the
/// first conflict produces `OpError::SchemaConflict` so the upload
/// aborts before any writer txn opens. This keeps the merge
/// all-or-nothing under the associative-merge contract: a single
/// conflict reverts the whole upload, the previous active version
/// remains live.
/// Pre-flight entity-type lookup for a namespace that may not be
/// registered yet. `None` namespace → no rows of its own; fall back to the
/// shared system namespace so built-ins still classify as existing.
///
/// `space` is the scope the upload will land at, not a filter: the lookup
/// walks `(ns, space) → (ns, base) → (system, base)` exactly as a reader
/// will. The pre-flight exists to predict the real upload, so it has to ask
/// the question from where the declaration is going — asking from the base
/// while the document lands in a space would classify an existing overlay as
/// absent and bump the namespace version on every re-upload of an unchanged
/// overlay.
fn lookup_entity_type(
    rtxn: &redb::ReadTransaction,
    namespace_id: Option<brain_core::NamespaceId>,
    space: [u8; 16],
    name: &str,
) -> Result<Option<brain_metadata::tables::entity_type::EntityTypeDefinition>, OpError> {
    let ns = namespace_id
        .unwrap_or(brain_core::NamespaceId::SYSTEM)
        .raw();
    entity_type_lookup_rtxn(rtxn, brain_metadata::TypeScope::space(ns, space), name)
        .map_err(|err| OpError::Internal(format!("entity_type lookup: {err}")))
}

fn classify_schema_merge(
    ctx: &OpsContext,
    validated: &ValidatedSchema,
    space: [u8; 16],
) -> Result<MergeSummary, OpError> {
    let schema = validated.as_schema();
    let namespace = schema.namespace.as_str();

    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;

    let current_version = schema_active(&rtxn, DeclScope::space(namespace, space))
        .map_err(schema_scope::map_schema_store_error)?;

    // Entity types are scoped per tenant, so the pre-flight must classify
    // against THIS namespace's registry. An unregistered namespace (a
    // first-ever upload) has no rows of its own, and `0` would mean the
    // system namespace — so a miss reads as "nothing declared here yet",
    // which is exactly right for a first upload.
    let namespace_id = brain_metadata::namespace::namespace_lookup_by_name(&rtxn, namespace)
        .map_err(|e| OpError::Internal(format!("namespace lookup: {e}")))?;

    let mut all_idempotent = true;
    for item in &schema.items {
        match item {
            SchemaItem::EntityType(e) => {
                let existing = lookup_entity_type(&rtxn, namespace_id, space, &e.name)
                    .map_err(|err| OpError::Internal(format!("entity_type lookup: {err}")))?;
                match existing {
                    None => all_idempotent = false,
                    Some(row) => {
                        // Apply currently passes `Vec::new()` for the
                        // schema_blob, so any pre-existing row with an
                        // empty blob is a match. A non-empty blob from a
                        // prior cut would diverge — flag as conflict.
                        if !row.schema_blob.is_empty() {
                            return Err(OpError::SchemaConflict {
                                kind: "entity_type",
                                name: e.name.clone(),
                                namespace: namespace.to_string(),
                                conflict: "stored schema_blob is non-empty; merge requires a matching blob".to_string(),
                            });
                        }
                    }
                }
            }
            SchemaItem::Predicate(p) => {
                let existing =
                    predicate_lookup_by_qname(&rtxn, DeclScope::space(namespace, space), &p.name)
                        .map_err(|err| OpError::Internal(format!("predicate lookup: {err}")))?;
                match existing {
                    None => all_idempotent = false,
                    Some(row) => {
                        let new_kind = map_statement_kind(p.kind);
                        let new_object = object_type_constraint_byte(&p.object);
                        // A declared `Entity<Type>` range resolves to the
                        // same id apply will store; an unknown name
                        // resolves to `0` there too, so the comparison
                        // stays exact.
                        let new_object_entity_type = match declared_object_entity_type(&p.object) {
                            Some(name) => lookup_entity_type(&rtxn, namespace_id, space, name)
                                .map_err(|err| {
                                    OpError::Internal(format!("entity_type lookup: {err}"))
                                })?
                                .map_or(0, |d| d.id().raw()),
                            None => 0,
                        };
                        // Same resolution for the declared subject domain.
                        // Must be compared here or the two layers disagree:
                        // this pre-flight would classify an added `subject:`
                        // as "unchanged" and store nothing, while
                        // `predicate_intern` counts it as a differing
                        // constraint and refuses. The upload then answered
                        // `200 backward_compatible` for a document it had
                        // silently discarded.
                        let new_subject_entity_type = match &p.subject {
                            Some(SubjectTypeDecl::Entity { entity_type }) => {
                                lookup_entity_type(&rtxn, namespace_id, space, entity_type)
                                    .map_err(|err| {
                                        OpError::Internal(format!("entity_type lookup: {err}"))
                                    })?
                                    .map_or(0, |d| d.id().raw())
                            }
                            Some(SubjectTypeDecl::Any) | None => 0,
                        };
                        let new_stateful = p.resolved_stateful();
                        if row.kind_constraint != new_kind
                            || row.object_type_constraint_byte != new_object
                            || row.object_entity_type_id != new_object_entity_type
                            || row.subject_entity_type_id != new_subject_entity_type
                            || row.is_stateful != new_stateful
                        {
                            let mut diff = Vec::new();
                            if row.kind_constraint != new_kind {
                                diff.push(format!(
                                    "kind: stored={:?} new={:?}",
                                    row.kind_constraint, new_kind
                                ));
                            }
                            if row.object_type_constraint_byte != new_object {
                                diff.push(format!(
                                    "object_type: stored={} new={}",
                                    row.object_type_constraint_byte, new_object
                                ));
                            }
                            if row.object_entity_type_id != new_object_entity_type {
                                diff.push(format!(
                                    "object entity_type: stored={} new={}",
                                    row.object_entity_type_id, new_object_entity_type
                                ));
                            }
                            if row.subject_entity_type_id != new_subject_entity_type {
                                diff.push(format!(
                                    "subject entity_type: stored={} new={}",
                                    row.subject_entity_type_id, new_subject_entity_type
                                ));
                            }
                            if row.is_stateful != new_stateful {
                                diff.push(format!(
                                    "stateful: stored={} new={}",
                                    row.is_stateful, new_stateful
                                ));
                            }
                            return Err(OpError::SchemaConflict {
                                kind: "predicate",
                                name: p.name.clone(),
                                namespace: namespace.to_string(),
                                conflict: diff.join(", "),
                            });
                        }
                    }
                }
            }
            SchemaItem::RelationType(r) => {
                let existing = relation_type_lookup_by_qname(
                    &rtxn,
                    DeclScope::space(namespace, space),
                    &r.name,
                )
                .map_err(|err| OpError::Internal(format!("relation_type lookup: {err}")))?;
                match existing {
                    None => all_idempotent = false,
                    Some(row) => {
                        // from/to entity types are resolved by name at
                        // apply time; we compare the declared names by
                        // re-resolving the stored row's ids. For the
                        // pre-flight a strict-equal name check is enough:
                        // identical declarations resolve to identical
                        // ids, divergent declarations either trip here or
                        // get caught at apply time.
                        let new_cardinality = map_cardinality(r.cardinality);
                        if row.cardinality != new_cardinality || row.is_symmetric != r.symmetric {
                            let mut diff = Vec::new();
                            if row.cardinality != new_cardinality {
                                diff.push(format!(
                                    "cardinality: stored={:?} new={:?}",
                                    row.cardinality, new_cardinality
                                ));
                            }
                            if row.is_symmetric != r.symmetric {
                                diff.push(format!(
                                    "symmetric: stored={} new={}",
                                    row.is_symmetric, r.symmetric
                                ));
                            }
                            return Err(OpError::SchemaConflict {
                                kind: "relation_type",
                                name: r.name.clone(),
                                namespace: namespace.to_string(),
                                conflict: diff.join(", "),
                            });
                        }
                    }
                }
            }
            SchemaItem::Extractor(e) => {
                let existing =
                    extractor_lookup_by_qname(&rtxn, DeclScope::space(namespace, space), &e.name)
                        .map_err(|err| OpError::Internal(format!("extractor lookup: {err}")))?;
                match existing {
                    None => all_idempotent = false,
                    Some(row) => {
                        let new_kind = map_extractor_kind_byte(e.kind);
                        if row.kind != new_kind {
                            return Err(OpError::SchemaConflict {
                                kind: "extractor",
                                name: e.name.clone(),
                                namespace: namespace.to_string(),
                                conflict: format!("kind: stored={} new={}", row.kind, new_kind),
                            });
                        }
                        // Blob comparison (the encoded `ExtractorDef`)
                        // happens at apply time. Apply maps a mismatch
                        // to `ApplyError::Metadata` which surfaces as
                        // `OpError::Internal` — sub-optimal but rare;
                        // matching it precisely here would require
                        // re-encoding the AST as JSON, which couples
                        // brain-ops to serde_json for one pre-flight
                        // check.
                    }
                }
            }
            SchemaItem::Kind(_k) => {
                // Conservative pre-flight: treat a kind declaration as a
                // potential change. The authoritative idempotency /
                // conflict check is `kind_intern` at apply time, which
                // returns `KindOpError::Conflict` on a divergent
                // re-declaration.
                all_idempotent = false;
            }
        }
    }

    Ok(MergeSummary {
        current_version,
        all_idempotent,
    })
}

fn map_statement_kind(k: StatementKindAst) -> Option<StatementKind> {
    match k {
        StatementKindAst::Fact => Some(StatementKind::Fact),
        StatementKindAst::Preference => Some(StatementKind::Preference),
        StatementKindAst::Event => Some(StatementKind::Event),
        StatementKindAst::Attribute => Some(StatementKind::Attribute),
        StatementKindAst::Relation => Some(StatementKind::Relation),
        StatementKindAst::Directive => Some(StatementKind::Directive),
        StatementKindAst::Any => None,
    }
}

fn map_cardinality(c: CardinalityAst) -> Cardinality {
    match c {
        CardinalityAst::OneToOne => Cardinality::OneToOne,
        CardinalityAst::OneToMany => Cardinality::OneToMany,
        CardinalityAst::ManyToOne => Cardinality::ManyToOne,
        CardinalityAst::ManyToMany => Cardinality::ManyToMany,
    }
}

fn map_extractor_kind_byte(k: ExtractorKindAst) -> u8 {
    match k {
        ExtractorKindAst::Pattern => brain_core::ExtractorKind::Pattern.as_u8(),
        ExtractorKindAst::Classifier => brain_core::ExtractorKind::Classifier.as_u8(),
        ExtractorKindAst::Llm => brain_core::ExtractorKind::Llm.as_u8(),
    }
}

// ---------------------------------------------------------------------------
// Tests — handler-level integration tests live in
// `crates/brain-server/tests/`. Pure-function helpers covered here.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------
    // Tenant-binding tests. These drive the handlers directly with a
    // caller-namespace-stamped ctx (no dispatch layer), matching the
    // schema_replace handler tests.
    // -----------------------------------------------------------------
    mod tenant {
        use super::super::*;
        use brain_embed::{Dispatcher, VECTOR_DIM};
        use brain_index::{IndexParams, SharedHnsw};
        use brain_metadata::schema::store::schema_upload;
        use brain_metadata::MetadataDb;
        use brain_planner::SharedMetadataDb;
        use brain_protocol::{
            SchemaGetRequest, SchemaListRequest, SchemaScope, SchemaUploadRequest,
            SchemaValidateRequest,
        };
        use std::sync::Arc;

        struct MockDispatcher;
        impl Dispatcher for MockDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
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

        const ACME_V1: &str =
            "namespace acme\ndefine predicate prefers { kind: Preference object: Value<text> }\n";
        const OTHER_V1: &str =
            "namespace other\ndefine predicate dislikes { kind: Preference object: Value<text> }\n";

        /// Build a ctx whose authenticated caller is bound to `caller_ns`,
        /// interning it so the tenant-binding guard resolves its name.
        fn build_ctx_for(caller_ns: &str) -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
            let dir = tempfile::tempdir().unwrap();
            let metadata: SharedMetadataDb =
                Arc::new(MetadataDb::open(dir.path().join("meta.redb")).unwrap());
            let ns_id = {
                let wtxn = metadata.write_txn().unwrap();
                let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, caller_ns, 0)
                    .unwrap();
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
            // The declarations these tests seed and assert belong to the
            // caller's namespace, so this is that namespace's own store and
            // not the shard store that holds the registry.
            let metadata = ctx
                .executor
                .tenant_store()
                .expect("caller namespace store must open");
            (dir, ctx, metadata)
        }

        /// Seed an active schema directly through the storage helper so a
        /// read path has rows to (not) find.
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

        fn upload_req(doc: &str) -> SchemaUploadRequest {
            SchemaUploadRequest {
                schema_document: doc.into(),
                allow_breaking: false,
                dry_run: false,
                request_id: [1u8; 16],
                act_as: None,
                scope: SchemaScope::Namespace,
            }
        }

        #[tokio::test]
        async fn same_namespace_upload_succeeds() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            let resp = handle_schema_upload(upload_req(ACME_V1), &ctx)
                .await
                .expect("same-namespace upload");
            assert!(resp.validation_errors.is_empty());
            assert_eq!(resp.namespace, "acme");
            assert!(resp.schema_version >= 1);
        }

        /// `scope: Space` from a caller with no effective space is refused,
        /// and nothing is written.
        ///
        /// The tempting alternative is to fall back to the base, which is
        /// what the caller's space would do on its own: an absent space is
        /// `SpaceId::NIL`, byte-equal to `SPACE_BASE`, so the "private
        /// overlay" would land where every space in the namespace reads it.
        /// Refusing is the only answer that cannot be mistaken for the one
        /// the caller asked for.
        ///
        /// Driven against the handler rather than through `dispatch`, because
        /// `SpaceId::NIL` is dispatch's anonymous-request marker: a caller
        /// with no space never reaches a tenant-bound schema handler, so the
        /// refusal has no reachable path there to test.
        #[tokio::test]
        async fn space_scope_without_an_effective_space_is_refused() {
            let (_dir, ctx, md) = build_ctx_for("acme");
            let req = SchemaUploadRequest {
                scope: SchemaScope::Space,
                ..upload_req(ACME_V1)
            };
            let err = handle_schema_upload(req, &ctx)
                .await
                .expect_err("an overlay with no space to put it in");
            match err {
                OpError::InvalidRequest(msg) => assert!(
                    msg.contains("effective space"),
                    "the refusal should name what is missing, got {msg:?}"
                ),
                other => panic!("expected InvalidRequest, got {other:?}"),
            }
            let rtxn = md.read_txn().unwrap();
            assert_eq!(
                schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
                None,
                "a refused upload must not bump the namespace's schema version"
            );
        }

        const ACME_TYPED_V1: &str = "namespace acme\n\
            define entity_type Builder { attributes {} }\n\
            define entity_type CloneEnv { attributes {} }\n\
            define predicate prefers { kind: Preference object: Value<text> }\n";

        /// Adding `subject:` to an existing predicate is a declared-constraint
        /// change and must be refused like any other.
        ///
        /// It was not compared in the merge pre-flight, so the upload
        /// classified the document as idempotent, stored nothing, and
        /// answered `200 backward_compatible` — while `predicate_intern`
        /// counted the same change as a conflict. The operator saw success
        /// and got a schema that had not moved.
        #[tokio::test]
        async fn adding_a_subject_to_an_existing_predicate_is_a_conflict() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            handle_schema_upload(upload_req(ACME_TYPED_V1), &ctx)
                .await
                .expect("v1");

            let narrowed = "namespace acme\n\
                define entity_type Builder { attributes {} }\n\
                define entity_type CloneEnv { attributes {} }\n\
                define predicate prefers { kind: Preference subject: Entity<Builder> \
                 object: Value<text> }\n";
            let err = handle_schema_upload(upload_req(narrowed), &ctx)
                .await
                .expect_err("a narrowed subject must not be accepted silently");
            match err {
                OpError::SchemaConflict { conflict, name, .. } => {
                    assert_eq!(name, "prefers");
                    assert!(
                        conflict.contains("subject entity_type"),
                        "the conflict must name the subject, not something else: {conflict}",
                    );
                }
                other => panic!("expected SchemaConflict, got {other:?}"),
            }
        }

        /// Changing WHICH type the subject is pinned to is also a conflict —
        /// not just going from unset to set.
        #[tokio::test]
        async fn repinning_a_subject_to_another_type_is_a_conflict() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            let with_builder = "namespace acme\n\
                define entity_type Builder { attributes {} }\n\
                define entity_type CloneEnv { attributes {} }\n\
                define predicate prefers { kind: Preference subject: Entity<Builder> \
                 object: Value<text> }\n";
            handle_schema_upload(upload_req(with_builder), &ctx)
                .await
                .expect("v1");

            let repinned = with_builder.replace("Entity<Builder>", "Entity<CloneEnv>");
            let err = handle_schema_upload(upload_req(&repinned), &ctx)
                .await
                .expect_err("re-pinning must be refused");
            assert!(matches!(err, OpError::SchemaConflict { .. }), "{err:?}");
        }

        /// Re-uploading the SAME subject must stay idempotent — the new
        /// comparison must not turn every unchanged re-upload into a
        /// conflict.
        #[tokio::test]
        async fn re_uploading_an_unchanged_subject_is_idempotent() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            let doc = "namespace acme\n\
                define entity_type Builder { attributes {} }\n\
                define predicate prefers { kind: Preference subject: Entity<Builder> \
                 object: Value<text> }\n";
            handle_schema_upload(upload_req(doc), &ctx)
                .await
                .expect("v1");
            handle_schema_upload(upload_req(doc), &ctx)
                .await
                .expect("an unchanged re-upload must still succeed");
        }

        /// A dry run must predict the real upload. Exiting before the merge
        /// pre-flight would report a conflicting document as an accepted next
        /// version, which the real upload then refuses.
        #[tokio::test]
        async fn dry_run_reports_the_same_conflict_the_upload_would() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            handle_schema_upload(upload_req(ACME_V1), &ctx)
                .await
                .expect("v1");
            // Same predicate, flipped `stateful` — a declared-constraint change.
            let changed = "namespace acme\ndefine predicate prefers { kind: Preference object: Value<text> stateful: true }\n";
            let dry = SchemaUploadRequest {
                dry_run: true,
                ..upload_req(changed)
            };
            let err = handle_schema_upload(dry, &ctx)
                .await
                .expect_err("dry run must surface the conflict");
            assert!(
                matches!(err, OpError::SchemaConflict { .. }),
                "expected SchemaConflict, got {err:?}"
            );
        }

        #[tokio::test]
        async fn dry_run_of_an_unchanged_schema_reports_the_current_version() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            let v1 = handle_schema_upload(upload_req(ACME_V1), &ctx)
                .await
                .expect("v1");
            let dry = SchemaUploadRequest {
                dry_run: true,
                ..upload_req(ACME_V1)
            };
            let resp = handle_schema_upload(dry, &ctx).await.expect("dry run");
            assert_eq!(
                resp.schema_version, v1.schema_version,
                "no bump for a no-op"
            );
        }

        #[tokio::test]
        async fn cross_namespace_upload_is_rejected_and_creates_nothing() {
            // Caller bound to `acme`; the DSL targets `other`.
            let (_dir, ctx, metadata) = build_ctx_for("acme");
            let err = handle_schema_upload(upload_req(OTHER_V1), &ctx)
                .await
                .expect_err("cross-namespace upload must be rejected");
            assert!(
                matches!(err, OpError::Unauthorized(_)),
                "expected Unauthorized, got {err:?}"
            );
            // No schema landed for the foreign namespace.
            let rtxn = metadata.read_txn().unwrap();
            assert_eq!(
                schema_active(&rtxn, DeclScope::base("other")).unwrap(),
                None,
                "a rejected cross-namespace upload must not create foreign schema"
            );
        }

        #[tokio::test]
        async fn cross_namespace_get_is_notfound_indistinguishable_from_absent() {
            let (_dir, ctx, metadata) = build_ctx_for("acme");
            // Foreign namespace `other` HAS an active schema.
            seed_schema(&metadata, OTHER_V1);

            let existing_foreign = handle_schema_get(
                SchemaGetRequest {
                    namespace: "other".into(),
                    version: 0,
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect_err("cross-namespace get must not return a foreign row");
            assert!(matches!(existing_foreign, OpError::NotFound { .. }));

            // A foreign namespace that has NO schema yields the same shape.
            let absent_foreign = handle_schema_get(
                SchemaGetRequest {
                    namespace: "never_existed".into(),
                    version: 0,
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect_err("absent foreign get must be NotFound");
            assert!(matches!(absent_foreign, OpError::NotFound { .. }));
        }

        #[tokio::test]
        async fn cross_namespace_list_is_empty() {
            let (_dir, ctx, metadata) = build_ctx_for("acme");
            seed_schema(&metadata, OTHER_V1); // foreign has a schema version

            let resp = handle_schema_list(
                SchemaListRequest {
                    namespace: "other".into(),
                    limit: 0,
                    cursor: Vec::new(),
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect("list returns a frame");
            assert_eq!(resp.total, 0, "foreign namespace must list as empty");
            assert!(resp.items.is_empty());
        }

        #[tokio::test]
        async fn same_namespace_get_and_list_work() {
            let (_dir, ctx, metadata) = build_ctx_for("acme");
            seed_schema(&metadata, ACME_V1);

            let got = handle_schema_get(
                SchemaGetRequest {
                    namespace: "acme".into(),
                    version: 0,
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect("own-namespace get");
            assert_eq!(got.namespace, "acme");

            let listed = handle_schema_list(
                SchemaListRequest {
                    namespace: "acme".into(),
                    limit: 0,
                    cursor: Vec::new(),
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect("own-namespace list");
            assert!(listed.total >= 1, "own namespace lists its schema versions");
        }

        /// A caller's own space with no declared schema reads as a not-found
        /// naming the schema, not as an invalid request; once a schema is
        /// declared the same read returns it.
        #[tokio::test]
        async fn own_space_get_without_schema_is_not_found_then_returns_the_schema() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            let get = || SchemaGetRequest {
                namespace: String::new(),
                version: 0,
                act_as: None,
            };

            let err = handle_schema_get(get(), &ctx)
                .await
                .expect_err("a space with no schema has nothing to read");
            assert!(
                matches!(err, OpError::NotFound { what: "schema", .. }),
                "expected a schema NotFound, got {err:?}"
            );
            assert_eq!(err.error_code(), crate::error::ErrorCode::NotFound);

            let uploaded = handle_schema_upload(upload_req(ACME_V1), &ctx)
                .await
                .expect("upload");
            let got = handle_schema_get(get(), &ctx)
                .await
                .expect("the declared schema reads back");
            assert_eq!(got.namespace, "acme");
            assert_eq!(got.schema_version, uploaded.schema_version);
            assert!(
                got.schema_document.contains("prefers"),
                "{}",
                got.schema_document
            );
        }

        fn schema_page_request(cursor: Vec<u8>) -> SchemaListRequest {
            SchemaListRequest {
                namespace: String::new(),
                limit: 2,
                cursor,
                act_as: None,
            }
        }

        #[tokio::test]
        async fn schema_list_pages_newest_first_with_scope_total() {
            let (_dir, ctx, metadata) = build_ctx_for("acme");
            for _ in 0..5 {
                seed_schema(&metadata, ACME_V1);
            }
            let mut cursor = Vec::new();
            for (expected, is_final) in
                [(&[5, 4][..], false), (&[3, 2][..], false), (&[1][..], true)]
            {
                let page = handle_schema_list(schema_page_request(cursor), &ctx)
                    .await
                    .unwrap();
                let versions: Vec<_> = page.items.iter().map(|item| item.schema_version).collect();
                assert_eq!(versions.as_slice(), expected);
                assert_eq!(page.total, 5);
                assert_eq!(page.is_final, is_final);
                assert_eq!(page.next_cursor.is_empty(), is_final);
                cursor = page.next_cursor;
            }
        }

        #[tokio::test]
        async fn schema_list_refuses_malformed_and_foreign_cursors() {
            let (_dir, ctx, _metadata) = build_ctx_for("acme");
            let caller_space: [u8; 16] = ctx.executor.caller_space.into();
            let mut foreign_space = caller_space;
            foreign_space[0] ^= 1;
            let mut unknown_segment = encode_schema_cursor(
                DeclScope::space("acme", caller_space),
                SchemaCursorSegment::Base,
                1,
            );
            unknown_segment[1] = u8::MAX;
            for cursor in [
                vec![SCHEMA_CURSOR_TAG],
                unknown_segment,
                encode_schema_cursor(
                    DeclScope::space("other", caller_space),
                    SchemaCursorSegment::Base,
                    1,
                ),
                encode_schema_cursor(
                    DeclScope::space("acme", foreign_space),
                    SchemaCursorSegment::Overlay,
                    1,
                ),
            ] {
                let result = handle_schema_list(schema_page_request(cursor), &ctx).await;
                assert!(
                    matches!(result, Err(OpError::InvalidField { field, .. }) if field == "cursor")
                );
            }
        }

        #[tokio::test]
        async fn schema_list_cursor_at_last_version_returns_empty_final_page() {
            let (_dir, ctx, metadata) = build_ctx_for("acme");
            seed_schema(&metadata, ACME_V1);
            let scope = DeclScope::space("acme", ctx.executor.caller_space.into());
            let cursor = encode_schema_cursor(scope, SchemaCursorSegment::Base, 1);
            let page = handle_schema_list(schema_page_request(cursor), &ctx)
                .await
                .unwrap();
            assert!(page.items.is_empty());
            assert_eq!(page.total, 1);
            assert!(page.is_final);
            assert!(page.next_cursor.is_empty());
        }

        #[tokio::test]
        async fn system_namespace_is_readable_by_any_caller() {
            // MetadataDb::open seeds the `brain` system schema at v1.
            let (_dir, ctx, _md) = build_ctx_for("acme");

            let got = handle_schema_get(
                SchemaGetRequest {
                    namespace: SYSTEM_SCHEMA_NAMESPACE.into(),
                    version: 0,
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect("system namespace must be readable by any caller");
            assert_eq!(got.namespace, SYSTEM_SCHEMA_NAMESPACE);

            let listed = handle_schema_list(
                SchemaListRequest {
                    namespace: SYSTEM_SCHEMA_NAMESPACE.into(),
                    limit: 0,
                    cursor: Vec::new(),
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect("system namespace list readable by any caller");
            assert!(listed.total >= 1);
        }

        #[tokio::test]
        async fn cross_namespace_validate_is_rejected() {
            // Caller bound to `acme`; the DSL targets `other`, which HAS a
            // schema — so would_be_version would otherwise reveal its version.
            let (_dir, ctx, metadata) = build_ctx_for("acme");
            seed_schema(&metadata, OTHER_V1);

            let err = handle_schema_validate(
                SchemaValidateRequest {
                    schema_document: OTHER_V1.into(),
                    act_as: None,
                    scope: SchemaScope::Namespace,
                },
                &ctx,
            )
            .await
            .expect_err("cross-namespace validate must be rejected");
            assert!(
                matches!(err, OpError::Unauthorized(_)),
                "expected Unauthorized (no would_be_version oracle), got {err:?}"
            );
        }

        #[tokio::test]
        async fn same_namespace_validate_succeeds() {
            let (_dir, ctx, _md) = build_ctx_for("acme");
            let resp = handle_schema_validate(
                SchemaValidateRequest {
                    schema_document: ACME_V1.into(),
                    act_as: None,
                    scope: SchemaScope::Namespace,
                },
                &ctx,
            )
            .await
            .expect("own-namespace validate");
            assert!(resp.validation_errors.is_empty());
            assert_eq!(resp.namespace, "acme");
            assert!(resp.would_be_version >= 1);
        }
    }

    #[test]
    fn check_document_cap_rejects_empty_and_oversized() {
        assert!(check_document_cap("").is_err());
        let big = "x".repeat(SCHEMA_DOCUMENT_MAX_BYTES + 1);
        assert!(check_document_cap(&big).is_err());
        assert!(check_document_cap("namespace acme").is_ok());
    }

    #[test]
    fn parse_failed_upload_response_zero_version() {
        let resp = parse_failed_upload_response(ParseError::Syntax {
            line: 1,
            col: 1,
            message: "x".into(),
        });
        assert_eq!(resp.schema_version, 0);
        assert!(resp.namespace.is_empty());
        assert_eq!(resp.validation_errors.len(), 1);
    }
}
