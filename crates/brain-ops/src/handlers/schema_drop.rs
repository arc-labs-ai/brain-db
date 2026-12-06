//! `SCHEMA_DROP` handler — the surgical counterpart to the
//! namespace-wide `SCHEMA_REPLACE`.
//!
//! Removes (narrows) a single declared predicate or relation_type from
//! the active schema set, then bumps the namespace to a new schema
//! version whose document no longer declares the dropped type. Everything
//! else about the namespace's declared vocabulary is left untouched — the
//! difference from `SCHEMA_REPLACE`, which wipes the whole namespace and
//! re-applies a fresh document.
//!
//! Entity types are deliberately not droppable: they are global in the v1
//! storage model (no namespace key), so dropping one would race rows in
//! other namespaces that reference the same shared type — the same reason
//! `SCHEMA_REPLACE` never drops them. The handler rejects an
//! entity-type target with `InvalidRequest`.
//!
//! Safety posture (mirrors `SCHEMA_REPLACE`'s explicit-confirmation
//! contract for an irreversible operation): dropping a type that still has
//! rows naming it, tombstoned included, requires `force: true`. With such
//! rows present and `force` unset the handler rejects with `Conflict` and
//! mutates nothing. A type with no rows naming it drops without `force`.
//! Rows on a dropped type stay as orphans — readable as plain memories, no
//! longer enriched from the typed-graph tables — exactly as under
//! `SCHEMA_REPLACE`.
//!
//! All work commits inside a single redb wtxn so the narrow + re-version
//! is atomic. Idempotency, tenant binding, and the post-commit
//! OUTSIDE_ACTIVE_SCHEMA flag-sweep all follow the `SCHEMA_REPLACE`
//! handler's shape.

use crate::clock::now_unix_nanos;
use brain_core::RequestId;
use brain_metadata::relation::ops::relation_reference_count_by_type;
use brain_metadata::relation::types::relation_type_id_by_qname;
use brain_metadata::schema::predicate::predicate_id_by_qname;
use brain_metadata::schema::store::schema_active_row;
use brain_metadata::statement::crud::statement_reference_count_by_predicate;
use brain_metadata::DeclScope;
use brain_protocol::schema::{validate_with, Schema, SchemaItem};
use brain_protocol::{schema_drop_target, SchemaDropRequest, SchemaDropResponse};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::limits::{check_byte_len, check_printable, SCHEMA_DROP_TARGET_MAX_BYTES};
use crate::handlers::schema_scope;
use crate::handlers::schema_wire;
use crate::write::{Phase, PhaseAck, Write, WriteId};

/// Cap on the in-use scan: the gate asks whether any row still names the
/// type, counting tombstoned rows because history and a soft-FORGET restore
/// still have to name it.
const REFERENCING_ROW_SCAN_CAP: usize = 1;

/// Handle a `SCHEMA_DROP` request. Dispatch requires `SCHEMA_ADMIN`;
/// this function trusts the caller to be authorised.
pub async fn handle_schema_drop(
    req: SchemaDropRequest,
    ctx: &OpsContext,
) -> Result<SchemaDropResponse, OpError> {
    // 1. Target kind must be one we support. Entity types are global in
    //    v1 and are never dropped (see module docs).
    if req.target_kind != schema_drop_target::PREDICATE
        && req.target_kind != schema_drop_target::RELATION_TYPE
    {
        return Err(OpError::InvalidRequest(format!(
            "schema_drop: unsupported target_kind {} (0 = predicate, 1 = relation_type; \
             entity types are global in v1 and cannot be dropped)",
            req.target_kind
        )));
    }
    check_byte_len(
        "target_name",
        req.target_name.len(),
        SCHEMA_DROP_TARGET_MAX_BYTES,
    )?;
    check_printable("target_name", &req.target_name)?;

    // 2. Tenant binding. A caller may narrow schema only for their own
    //    namespace. Reject a request targeting any other namespace before
    //    opening the write txn, so a cross-tenant drop can neither mutate a
    //    foreign tenant's vocabulary nor use the response as an existence
    //    oracle. The seeded `brain` system namespace is never a user's own
    //    name, so this also blocks narrowing the system schema.
    let caller_name = schema_scope::caller_namespace_name(ctx)?;
    if req.namespace != caller_name {
        return Err(OpError::Unauthorized(format!(
            "schema_drop: caller in namespace {caller_name:?} cannot drop from namespace {:?}",
            req.namespace
        )));
    }
    let target_name = normalize_target_name(&req.namespace, &req.target_name)?;
    let namespace = req.namespace.clone();
    // Resolved before any state-dependent step, as in `schema_upload`.
    let space = schema_scope::declaration_space(ctx, req.scope)?;

    // 3. Read-only pre-checks against committed state. The actual narrow +
    //    re-version is then applied through the unified submit(Write) path so
    //    it is WAL-durable and replayed on recovery (the WAL is the source of
    //    truth; a redb-only mutation is lost if redb is ever rebuilt from it).
    let now = now_unix_nanos();

    // 3a. Load the active schema document. No active version → nothing is
    //     declared, so the target cannot be dropped: a no-op success,
    //     mirroring FORGET's leniency on an already-absent target.
    let (current_version, mut schema, prior_text): (u32, Schema, Option<String>) = {
        let rtxn = ctx
            .executor
            .tenant_store()?
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        let Some(active_row) = schema_active_row(&rtxn, DeclScope::space(&namespace, space))
            .map_err(|e| OpError::Internal(format!("schema_active_row: {e}")))?
        else {
            return Ok(not_declared_response(&req, 0, target_name));
        };
        let schema: Schema = serde_json::from_slice(&active_row.source)
            .map_err(|e| OpError::Internal(format!("decode stored schema document: {e}")))?;
        (active_row.version, schema, active_row.source_text.clone())
    };

    // 3b. Find the declared item in the document (the authority for "what is
    //     declared"). Absent → no-op success (idempotent re-drop).
    let target_kind = req.target_kind;
    let item_idx = schema
        .items
        .iter()
        .position(|item| match (target_kind, item) {
            (schema_drop_target::PREDICATE, SchemaItem::Predicate(p)) => p.name == target_name,
            (schema_drop_target::RELATION_TYPE, SchemaItem::RelationType(r)) => {
                r.name == target_name
            }
            _ => false,
        });
    let Some(item_idx) = item_idx else {
        return Ok(not_declared_response(&req, current_version, target_name));
    };

    // 3c. In-use safety gate. Count every row that names the target, including
    //     tombstoned rows; reject if any exist and `force` is unset. These helpers take
    //     a write txn but only read — open one for the reads and drop it
    //     (rolling back, writing nothing) before submit opens its own.
    //     Single-writer-per-shard means no other writer runs in between, so the
    //     gate can't go stale.
    let referencing_rows = {
        let wtxn = ctx
            .executor
            .tenant_store()?
            .write_txn()
            .map_err(|e| OpError::Internal(format!("write_txn: {e}")))?;
        let n = match target_kind {
            schema_drop_target::PREDICATE => {
                match predicate_id_by_qname(&wtxn, DeclScope::space(&namespace, space), target_name)
                    .map_err(|e| OpError::Internal(format!("predicate_id_by_qname: {e}")))?
                {
                    Some(pid) => {
                        statement_reference_count_by_predicate(&wtxn, pid, REFERENCING_ROW_SCAN_CAP)
                            .map_err(|e| {
                                OpError::Internal(format!("statement reference count: {e}"))
                            })?
                    }
                    None => 0,
                }
            }
            schema_drop_target::RELATION_TYPE => {
                match relation_type_id_by_qname(
                    &wtxn,
                    DeclScope::space(&namespace, space),
                    target_name,
                )
                .map_err(|e| OpError::Internal(format!("relation_type_id_by_qname: {e}")))?
                {
                    Some(rid) => {
                        relation_reference_count_by_type(&wtxn, rid, REFERENCING_ROW_SCAN_CAP)
                            .map_err(|e| {
                                OpError::Internal(format!("relation reference count: {e}"))
                            })?
                    }
                    None => 0,
                }
            }
            // Unreachable: guarded at step 1.
            _ => 0,
        };
        drop(wtxn); // read-only: roll back, write nothing.
        n
    };
    if referencing_rows > 0 && !req.force {
        return Err(OpError::Conflict(format!(
            "schema_drop: {} {:?} still has {referencing_rows} rows naming it in \
             namespace {namespace:?}; set force to drop it and leave those rows as orphans",
            target_kind_label(target_kind),
            target_name
        )));
    }

    // 4. Narrow the document and route the drop through submit(Write). The
    //    narrowed document (item removed) is carried as serde_json, and the
    //    `drops` delta
    //    tells apply which typed-graph table row to remove. Live apply and WAL
    //    recovery reconstruct identical narrowed state; submit also supplies
    //    the WriteId idempotency replay and the post-commit flag sweep this
    //    handler used to hand-roll.
    schema.items.remove(item_idx);
    // Keep the version readable: the prior DSL text with the dropped block
    // cut out, kept only if it re-parses to exactly the narrowed document.
    // It used to be cleared, so every drop left a version with no source
    // text (a blank document to anyone reading or editing it).
    schema.source = narrowed_source(prior_text.as_deref(), &schema, target_kind, target_name);
    // A narrowed document that no longer validates is a REFUSAL carrying its
    // reasons, not an internal fault.
    //
    // Dropping a predicate that a relation type still references leaves a
    // document the validator rejects — caused by what the caller asked for,
    // and answerable: `SchemaDropResponse.validation_errors` exists for
    // exactly this and was never populated. Reporting it as `Internal`
    // discarded the errors and surfaced at the edge as a bare 502
    // `engine.error`, which tells a caller nothing about the drop they
    // requested and sends whoever debugs it looking for an engine fault that
    // is not there.
    //
    // `dropped: false` is the shape `not_declared_response` already uses for
    // "I did not drop it"; this is the same answer with the reasons attached.
    // Re-validate the narrowed document against the system schema — not
    // against an empty context, and not against this namespace's active
    // schema. `schema_scope::system_declared_context` carries the reasoning;
    // the short version is that an empty context reported every shared entity
    // type (`Person`, `Organization`, …) as undeclared, which made every drop
    // in a namespace with one relation_type fail no matter what was targeted,
    // and the active schema would resolve a reference to the very type being
    // dropped and so never catch a dangling one.
    let declared = schema_scope::system_declared_context(ctx)?;
    let validated = match validate_with(&schema, &declared) {
        Ok(v) => v,
        Err(errs) => {
            return Ok(SchemaDropResponse {
                namespace,
                schema_version: current_version,
                target_kind,
                target_name: target_name.to_owned(),
                dropped: false,
                live_rows: referencing_rows as u32,
                validation_errors: schema_wire::validation_errors(errs.iter()),
            });
        }
    };
    let narrowed_json = serde_json::to_vec(validated.as_schema())
        .map_err(|e| OpError::Internal(format!("encode narrowed schema: {e}")))?;

    let real_writer = crate::handlers::writer_handle::real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_schema_drop_request(&req, target_name);
    let phase = Phase::UpsertSchema {
        namespace: namespace.clone(),
        version: current_version.saturating_add(1),
        // The scope the caller named. The narrowing reaches exactly
        // this scope's own declaration, so a space cannot drop a name
        // it merely inherits from the tenant.
        space,
        blob: narrowed_json,
        declared_predicates: Vec::new(),
        declared_relation_types: Vec::new(),
        declared_entity_types: Vec::new(),
        created_at_unix_nanos: now,
        replace_all: false,
        drops: vec![(target_kind, target_name.to_owned())],
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer
        .submit(write)
        .await
        .map_err(schema_scope::map_writer_err)?;
    let (schema_version, dropped_n) = match ack.single_phase() {
        PhaseAck::UpsertedSchema {
            version, dropped, ..
        } => (*version, *dropped),
        other => {
            return Err(OpError::Internal(format!(
                "submit(UpsertSchema) returned unexpected PhaseAck: {other:?}"
            )));
        }
    };

    // The extractor registry is not invalidated here, unlike SCHEMA_REPLACE.
    // A drop reaches only a declared predicate or relation_type — the two
    // kinds this handler accepts — and the registry is derived from the
    // extractor rows and the entity-type snapshot, neither of which a
    // narrow touches. Nothing the worker would rebuild has moved.

    Ok(SchemaDropResponse {
        namespace,
        schema_version,
        target_kind,
        target_name: target_name.to_owned(),
        dropped: dropped_n > 0,
        live_rows: referencing_rows as u32,
        validation_errors: Vec::new(),
    })
}

/// A `SCHEMA_DROP` that matched no declared type: a success no-op. The
/// version is left where it was and `dropped` is false, so a client can
/// tell "nothing to do" from "narrowed to a new version".
fn not_declared_response(
    req: &SchemaDropRequest,
    current_version: u32,
    target_name: &str,
) -> SchemaDropResponse {
    SchemaDropResponse {
        namespace: req.namespace.clone(),
        schema_version: current_version,
        target_kind: req.target_kind,
        target_name: target_name.to_owned(),
        dropped: false,
        live_rows: 0,
        validation_errors: Vec::new(),
    }
}

/// Resolve a local or own-namespace-qualified name to its bare name.
/// Foreign namespace prefixes and multiple separators are refused.
fn normalize_target_name<'a>(namespace: &str, target_name: &'a str) -> Result<&'a str, OpError> {
    match target_name.split_once(':') {
        None => Ok(target_name),
        Some((_, name)) if name.contains(':') => Err(OpError::InvalidRequest(
            "schema_drop: target_name must contain at most one ':'".into(),
        )),
        Some((prefix, _)) if prefix != namespace => Err(OpError::InvalidRequest(format!(
            "schema_drop: target_name names foreign namespace {prefix:?}; \
             expected namespace {namespace:?}"
        ))),
        Some((_, name)) => Ok(name),
    }
}

fn target_kind_label(kind: u8) -> &'static str {
    match kind {
        schema_drop_target::PREDICATE => "predicate",
        schema_drop_target::RELATION_TYPE => "relation_type",
        _ => "type",
    }
}

/// BLAKE3 over the canonical SCHEMA_DROP request fields. Excludes
/// `request_id` (the idempotency-table key). `force` folds in so a replay
/// that flips the confirmation flag is treated as a distinct intent.
/// `target_name` is the normalized bare name.
fn hash_schema_drop_request(req: &SchemaDropRequest, target_name: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"schema_drop:");
    h.update(req.namespace.as_bytes());
    h.update(b"\0");
    h.update(&[req.target_kind]);
    h.update(b"\0");
    h.update(target_name.as_bytes());
    h.update(b"\0");
    h.update(&[u8::from(req.force)]);
    *h.finalize().as_bytes()
}

/// The prior DSL `text` with the `define <kind> <name> { … }` block (and the
/// comment lines attached directly above it) removed — `Some` only when that
/// text re-parses to exactly `narrowed`, so the stored text can never
/// disagree with the stored document. `None` falls back to no source text.
fn narrowed_source(
    text: Option<&str>,
    narrowed: &Schema,
    target_kind: u8,
    name: &str,
) -> Option<String> {
    let keyword = match target_kind {
        schema_drop_target::PREDICATE => "predicate",
        schema_drop_target::RELATION_TYPE => "relation_type",
        _ => return None,
    };
    let cut = remove_definition(text?, keyword, name)?;
    let reparsed = brain_protocol::schema::parse_schema(&cut).ok()?;
    (reparsed.namespace == narrowed.namespace && reparsed.items == narrowed.items).then_some(cut)
}

/// Cut `define <keyword> <name> { … }` out of `text`: brace-balanced,
/// skipping braces inside `"…"` / `"""…"""` strings and `#` comments. Also
/// removes the comment lines directly above the block and one of the blank
/// lines it leaves behind.
fn remove_definition(text: &str, keyword: &str, name: &str) -> Option<String> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let is_header = |l: &str| {
        let mut w = l
            .split(|c: char| c.is_whitespace() || c == '{')
            .filter(|w| !w.is_empty());
        w.next() == Some("define") && w.next() == Some(keyword) && w.next() == Some(name)
    };
    let start_line = lines.iter().position(|l| is_header(l))?;
    let offset = |line: usize| lines[..line].iter().map(|l| l.len()).sum::<usize>();

    // Scan from the header for the matching close brace.
    let bytes = text.as_bytes();
    let mut i = offset(start_line);
    let mut depth = 0usize;
    let mut opened = false;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'"' if text[i..].starts_with("\"\"\"") => {
                i += text[i + 3..].find("\"\"\"")? + 6;
                continue;
            }
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'{' => {
                depth += 1;
                opened = true;
            }
            b'}' if opened => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if !opened || depth != 0 || i >= bytes.len() {
        return None;
    }
    // End of the line holding the close brace.
    let end = text[i..].find('\n').map_or(text.len(), |n| i + n + 1);
    let end_line = lines
        .iter()
        .scan(0usize, |acc, l| {
            *acc += l.len();
            Some(*acc)
        })
        .position(|acc| acc >= end)?
        + 1;

    // Attached comments directly above.
    let mut first = start_line;
    while first > 0 && lines[first - 1].trim_start().starts_with('#') {
        first -= 1;
    }
    // Drop one of the two blank lines the cut would leave adjacent.
    let mut last = end_line;
    let blank = |l: &str| l.trim().is_empty();
    if last < lines.len() && blank(lines[last]) && (first == 0 || blank(lines[first - 1])) {
        last += 1;
    }
    let mut out = String::with_capacity(text.len());
    for (n, l) in lines.iter().enumerate() {
        if n < first || n >= last {
            out.push_str(l);
        }
    }
    Some(out)
}
#[cfg(test)]
mod narrow_text_tests {
    use super::*;

    const DOC: &str = "namespace acme\n\n# Likes.\n# Two lines.\ndefine predicate prefers {\n    kind: Preference\n    object: Value<text>\n    description: \"a { brace } in a string\" # and } in a comment\n}\n\ndefine predicate dislikes {\n    kind: Preference\n    object: Value<text>\n}\n";

    #[test]
    fn cuts_the_block_its_comments_and_one_blank_line() {
        let out = remove_definition(DOC, "predicate", "prefers").unwrap();
        assert_eq!(
            out,
            "namespace acme\n\ndefine predicate dislikes {\n    kind: Preference\n    object: Value<text>\n}\n"
        );
    }

    #[test]
    fn leaves_other_definitions_and_ignores_prefix_names() {
        assert!(remove_definition(DOC, "predicate", "pref").is_none());
        let out = remove_definition(DOC, "predicate", "dislikes").unwrap();
        assert!(out.contains("define predicate prefers"));
        assert!(!out.contains("dislikes"));
    }

    #[test]
    fn narrowed_source_only_when_it_reparses_to_the_narrowed_document() {
        let mut schema = brain_protocol::schema::parse_schema(DOC).unwrap();
        schema
            .items
            .retain(|i| !matches!(i, SchemaItem::Predicate(p) if p.name == "prefers"));
        schema.source = None;
        let text = narrowed_source(Some(DOC), &schema, schema_drop_target::PREDICATE, "prefers")
            .expect("text kept");
        assert!(!text.contains("prefers"));
        // No prior text → nothing to keep.
        assert!(narrowed_source(None, &schema, schema_drop_target::PREDICATE, "prefers").is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::{IndexParams, SharedHnsw};
    use brain_metadata::schema::store::{schema_active, schema_upload as store_schema_upload};
    use brain_metadata::MetadataDb;
    use brain_planner::SharedMetadataDb;
    use brain_protocol::schema::parse_schema;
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

    // Two predicates and one relation_type so a drop of one leaves the
    // others intact.
    const DOC: &str = "namespace acme\n\
        define entity_type Person { attributes {} }\n\
        define predicate prefers { kind: Preference object: Value<text> }\n\
        define predicate dislikes { kind: Preference object: Value<text> }\n\
        define relation_type mentors { from: Person to: Person cardinality: many-to-many }\n";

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

    fn seed(metadata: &SharedMetadataDb, doc: &str) {
        let parsed = parse_schema(doc).unwrap();
        // The seed document declares its own types, so an empty context is
        // right here — unlike the handler, which must resolve the shared
        // system entity types.
        let validated = brain_protocol::schema::validate(&parsed).unwrap();
        let wtxn = metadata.write_txn().unwrap();
        store_schema_upload(
            &wtxn,
            &validated,
            brain_metadata::tables::scope::SPACE_BASE,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn drop_req(kind: u8, name: &str, force: bool, rid: [u8; 16]) -> SchemaDropRequest {
        SchemaDropRequest {
            namespace: "acme".into(),
            target_kind: kind,
            target_name: name.into(),
            force,
            request_id: rid,
            act_as: None,
            scope: brain_protocol::SchemaScope::Namespace,
        }
    }

    fn active(metadata: &SharedMetadataDb) -> Option<u32> {
        let rtxn = metadata.read_txn().unwrap();
        schema_active(&rtxn, DeclScope::base("acme")).unwrap()
    }

    fn predicate_declared(metadata: &SharedMetadataDb, name: &str) -> bool {
        let wtxn = metadata.write_txn().unwrap();
        let got = predicate_id_by_qname(&wtxn, DeclScope::base("acme"), name).unwrap();
        // read-only use of a wtxn; drop without commit
        got.is_some()
    }

    #[tokio::test]
    async fn target_name_at_cap_returns_the_not_declared_response() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);
        let name = "x".repeat(SCHEMA_DROP_TARGET_MAX_BYTES);

        let resp = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, &name, false, [24u8; 16]),
            &ctx,
        )
        .await
        .expect("a target at the byte cap is accepted");

        assert!(!resp.dropped);
        assert_eq!(resp.target_name, name);
        assert_eq!(resp.schema_version, 1);
        assert_eq!(active(&metadata), Some(1));
    }

    #[tokio::test]
    async fn oversized_target_name_is_rejected_without_echoing_it() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);
        let name = "x".repeat(SCHEMA_DROP_TARGET_MAX_BYTES + 1);
        let err = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, &name, false, [25u8; 16]),
            &ctx,
        )
        .await
        .expect_err("an oversized target must be refused");

        assert!(matches!(&err, OpError::InvalidField { field, .. } if field == "target_name"));
        assert!(!format!("{err:?}").contains(name.as_str()));
        assert_eq!(active(&metadata), Some(1));
        assert!(predicate_declared(&metadata, "prefers"));
    }

    #[tokio::test]
    async fn blank_or_control_target_name_is_rejected() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);

        for name in ["prefers\n", "", " "] {
            let err = handle_schema_drop(
                drop_req(schema_drop_target::PREDICATE, name, false, [26u8; 16]),
                &ctx,
            )
            .await
            .expect_err("a blank target or one containing an ASCII control must be refused");

            assert!(matches!(&err, OpError::InvalidField { field, .. } if field == "target_name"));
        }
        assert_eq!(active(&metadata), Some(1));
        assert!(predicate_declared(&metadata, "prefers"));
    }

    #[tokio::test]
    async fn dropping_a_predicate_or_relation_type_leaves_the_extractor_registry_alone() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);

        let predicate = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, [22u8; 16]),
            &ctx,
        )
        .await
        .expect("drop predicate");
        assert!(predicate.dropped, "the declared predicate must be dropped");

        let relation_type = handle_schema_drop(
            drop_req(
                schema_drop_target::RELATION_TYPE,
                "mentors",
                false,
                [23u8; 16],
            ),
            &ctx,
        )
        .await
        .expect("drop relation_type");
        assert!(
            relation_type.dropped,
            "the declared relation_type must be dropped"
        );

        assert!(
            !ctx.extractors_dirty
                .load(std::sync::atomic::Ordering::Acquire),
            "neither droppable kind can change the extractor set, so a rebuild would be pure churn"
        );
    }

    #[tokio::test]
    async fn dropping_a_predicate_bumps_version_and_removes_only_that_predicate() {
        use brain_metadata::schema::predicate::predicates_active_for_schema;

        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC); // active version 1
        assert!(predicate_declared(&metadata, "prefers"));
        assert!(predicate_declared(&metadata, "dislikes"));

        let resp = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, [1u8; 16]),
            &ctx,
        )
        .await
        .expect("drop prefers");
        assert!(resp.dropped, "the declared predicate must be dropped");
        assert_eq!(resp.schema_version, 2, "a narrow bumps the version once");
        assert_eq!(active(&metadata), Some(2));

        // `prefers` is gone; `dislikes` survives.
        assert!(!predicate_declared(&metadata, "prefers"));
        assert!(predicate_declared(&metadata, "dislikes"));

        // The two conditions `handle_statement_create` checks to reject a
        // write against a non-declared predicate are now both true for
        // `prefers` under the new active version: the qname resolves to no
        // predicate row, and even if it did the active-schema set excludes
        // it. A subsequent STATEMENT_CREATE with `acme:prefers` therefore
        // fails with `PredicateNotInSchema`.
        let rtxn = metadata.read_txn().unwrap();
        let active_set = predicates_active_for_schema(&rtxn, DeclScope::base("acme"), 2).unwrap();
        let dislikes_id = {
            let wtxn = metadata.write_txn().unwrap();
            predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "dislikes").unwrap()
        }
        .expect("dislikes still declared");
        assert!(
            active_set.contains(&dislikes_id),
            "surviving predicate stays in the active-schema set"
        );
        // Nothing in the active set is the dropped predicate: its row is
        // gone, so it cannot appear.
        let prefers_id = {
            let wtxn = metadata.write_txn().unwrap();
            predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "prefers").unwrap()
        };
        assert!(
            prefers_id.is_none(),
            "dropped predicate no longer resolves — a write against it is rejected"
        );
    }

    #[tokio::test]
    async fn dropping_by_qualified_name_drops_the_declared_predicate() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);

        let resp = handle_schema_drop(
            drop_req(
                schema_drop_target::PREDICATE,
                "acme:prefers",
                false,
                [9u8; 16],
            ),
            &ctx,
        )
        .await
        .expect("drop qualified predicate");

        assert!(resp.dropped);
        assert_eq!(resp.schema_version, 2);
        assert_eq!(resp.target_name, "prefers");
        assert!(!predicate_declared(&metadata, "prefers"));
        assert!(predicate_declared(&metadata, "dislikes"));
    }

    #[tokio::test]
    async fn dropping_with_a_foreign_namespace_prefix_is_refused() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);

        let err = handle_schema_drop(
            drop_req(
                schema_drop_target::PREDICATE,
                "brain:prefers",
                false,
                [10u8; 16],
            ),
            &ctx,
        )
        .await
        .expect_err("foreign namespace prefix must be refused");

        assert!(
            matches!(&err, OpError::InvalidRequest(message) if message.contains("brain")),
            "got {err:?}"
        );
        assert!(predicate_declared(&metadata, "prefers"));
        assert_eq!(active(&metadata), Some(1));
    }

    #[tokio::test]
    async fn dropping_with_multiple_namespace_separators_is_refused() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);

        let err = handle_schema_drop(
            drop_req(
                schema_drop_target::PREDICATE,
                "acme:prefers:extra",
                false,
                [11u8; 16],
            ),
            &ctx,
        )
        .await
        .expect_err("multiple namespace separators must be refused");

        assert!(matches!(err, OpError::InvalidRequest(_)), "got {err:?}");
        assert!(predicate_declared(&metadata, "prefers"));
        assert_eq!(active(&metadata), Some(1));
    }

    #[test]
    fn both_spellings_of_one_name_hash_to_one_request() {
        let bare = drop_req(schema_drop_target::PREDICATE, "prefers", false, [9u8; 16]);
        let qualified = drop_req(
            schema_drop_target::PREDICATE,
            "acme:prefers",
            false,
            [9u8; 16],
        );
        let bare_name = normalize_target_name(&bare.namespace, &bare.target_name).unwrap();
        let qualified_name =
            normalize_target_name(&qualified.namespace, &qualified.target_name).unwrap();

        assert_eq!(
            hash_schema_drop_request(&bare, bare_name),
            hash_schema_drop_request(&qualified, qualified_name),
        );
    }

    #[tokio::test]
    async fn dropped_predicate_is_gone_from_the_new_version_document() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);

        handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, [2u8; 16]),
            &ctx,
        )
        .await
        .expect("drop");

        // The new active version's document must not declare `prefers`.
        let rtxn = metadata.read_txn().unwrap();
        let row = schema_active_row(&rtxn, DeclScope::base("acme"))
            .unwrap()
            .unwrap();
        let schema: Schema = serde_json::from_slice(&row.source).unwrap();
        let still_there = schema
            .items
            .iter()
            .any(|i| matches!(i, SchemaItem::Predicate(p) if p.name == "prefers"));
        assert!(!still_there, "narrowed document must not declare `prefers`");
        // `dislikes` still declared.
        let dislikes = schema
            .items
            .iter()
            .any(|i| matches!(i, SchemaItem::Predicate(p) if p.name == "dislikes"));
        assert!(dislikes, "narrowed document must keep `dislikes`");
    }

    #[tokio::test]
    async fn dropping_a_relation_type_narrows_and_keeps_predicates() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);

        let resp = handle_schema_drop(
            drop_req(
                schema_drop_target::RELATION_TYPE,
                "mentors",
                false,
                [3u8; 16],
            ),
            &ctx,
        )
        .await
        .expect("drop relation_type");
        assert!(resp.dropped);
        assert_eq!(resp.schema_version, 2);

        let rtxn = metadata.read_txn().unwrap();
        let row = schema_active_row(&rtxn, DeclScope::base("acme"))
            .unwrap()
            .unwrap();
        let schema: Schema = serde_json::from_slice(&row.source).unwrap();
        assert!(
            !schema
                .items
                .iter()
                .any(|i| matches!(i, SchemaItem::RelationType(r) if r.name == "mentors")),
            "mentors must be gone"
        );
        assert!(
            schema
                .items
                .iter()
                .any(|i| matches!(i, SchemaItem::Predicate(p) if p.name == "prefers")),
            "predicates must survive a relation_type drop"
        );
    }

    #[tokio::test]
    async fn dropping_an_undeclared_type_is_a_noop_success() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC); // version 1

        let resp = handle_schema_drop(
            drop_req(
                schema_drop_target::PREDICATE,
                "never_declared",
                false,
                [4u8; 16],
            ),
            &ctx,
        )
        .await
        .expect("no-op drop");
        assert!(!resp.dropped, "nothing was declared under that name");
        assert_eq!(
            resp.schema_version, 1,
            "a no-op drop must not bump the version"
        );
        assert_eq!(active(&metadata), Some(1));
    }

    #[tokio::test]
    async fn entity_type_target_is_rejected() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);
        // 2 is beyond the supported kinds; entity types are global in v1.
        let err = handle_schema_drop(drop_req(2, "Person", false, [5u8; 16]), &ctx)
            .await
            .expect_err("entity type / unknown kind must be rejected");
        assert!(matches!(err, OpError::InvalidRequest(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn cross_namespace_drop_is_rejected() {
        // Caller bound to `other`; request targets `acme`.
        let (_dir, ctx, metadata) = build_ctx_for("other");
        seed(&metadata, DOC);
        let err = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, [6u8; 16]),
            &ctx,
        )
        .await
        .expect_err("cross-namespace drop must be rejected");
        assert!(matches!(err, OpError::Unauthorized(_)), "got {err:?}");
        // acme's schema untouched.
        assert_eq!(active(&metadata), Some(1));
    }

    #[tokio::test]
    async fn same_request_id_same_params_replays() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);
        let rid = [7u8; 16];

        let first = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, rid),
            &ctx,
        )
        .await
        .expect("first drop");
        assert!(first.dropped);
        assert_eq!(first.schema_version, 2);

        // Replay after a completed drop: the predicate is already gone, so the
        // retry is a safe no-op success at the same version — nothing left to
        // drop and no re-narrow. This is the spec's idempotency contract
        // (retries are *safe*, "already done → success", like FORGET's
        // was_already_forgotten and already-tombstoned entities), not a
        // byte-cached echo of the first response.
        let second = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, rid),
            &ctx,
        )
        .await
        .expect("replay");
        assert!(
            !second.dropped,
            "replay of a completed drop reports nothing left to drop"
        );
        assert_eq!(
            second.schema_version, 2,
            "replay must not bump the version again"
        );
        assert_eq!(second.target_name, first.target_name);
        assert_eq!(active(&metadata), Some(2), "replay must not re-narrow");
    }

    /// Seed one live Preference statement on `acme:prefers` in the
    /// caller's namespace so the in-use safety gate has a live row to find.
    fn seed_live_prefers(metadata: &SharedMetadataDb, ns_id: brain_core::NamespaceId) {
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
            1_700_000_000_000_000_000,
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
        let pred = predicate_id_by_qname(&wtxn, DeclScope::base("acme"), "prefers")
            .unwrap()
            .expect("prefers declared by seed");
        let s = Statement::new_root(
            StatementId::new(),
            StatementKind::Preference,
            SubjectRef::Entity(subject),
            pred,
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
        statement_create(
            &wtxn,
            scope,
            SessionId::DEFAULT,
            &s,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[tokio::test]
    async fn dropping_a_predicate_with_live_rows_requires_force() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);
        seed_live_prefers(&metadata, ctx.executor.caller_namespace);

        // Without force: refused with Conflict, nothing mutated.
        let err = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, [20u8; 16]),
            &ctx,
        )
        .await
        .expect_err("in-use predicate must not drop without force");
        assert!(matches!(err, OpError::Conflict(_)), "got {err:?}");
        assert_eq!(
            active(&metadata),
            Some(1),
            "refused drop must not re-version"
        );
        assert!(predicate_declared(&metadata, "prefers"), "still declared");

        // With force (and a fresh request_id): drops, leaving orphan rows.
        let resp = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", true, [21u8; 16]),
            &ctx,
        )
        .await
        .expect("force drop");
        assert!(resp.dropped);
        assert!(resp.live_rows >= 1, "force drop reports the orphaned rows");
        assert_eq!(resp.schema_version, 2);
        assert!(!predicate_declared(&metadata, "prefers"));
    }

    #[tokio::test]
    async fn same_request_id_different_params_conflicts() {
        let (_dir, ctx, metadata) = build_ctx();
        seed(&metadata, DOC);
        let rid = [8u8; 16];

        handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "prefers", false, rid),
            &ctx,
        )
        .await
        .expect("first drop");

        let err = handle_schema_drop(
            drop_req(schema_drop_target::PREDICATE, "dislikes", false, rid),
            &ctx,
        )
        .await
        .expect_err("same request_id with different target must conflict");
        assert!(matches!(err, OpError::Conflict(_)), "got {err:?}");
    }
}
