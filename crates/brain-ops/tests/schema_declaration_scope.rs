//! Where a `SCHEMA_UPLOAD` declares: the namespace base, or one space.
//!
//! Entity-type declarations resolve narrowest-first — `(namespace, space)` →
//! `(namespace, base)` → `(system, base)` — so an upload can either extend
//! the base every space in the tenant reads, or lay an overlay only one space
//! reads. Which one it does is a field on the request, and this file exists
//! because getting that wrong is silent in both directions.
//!
//! The requests here all run through the real `dispatch` → handler path with
//! an effective caller the gateway would materialize from `act_as`, i.e. with
//! a space already named — which is the normal case, not the exotic one. That
//! is the whole reason the scope cannot be read off `act_as.space`:
//!
//!   - `scope` omitted (`SchemaScope::Namespace`, the serde default and what
//!     every already-encoded request means) declares at the base, even though
//!     the caller named a space. Inferring the scope from `act_as` would turn
//!     every ordinary tenant upload into a per-space overlay that the
//!     tenant's other spaces cannot see.
//!   - `scope: Space` declares at the caller's own space and nowhere else: a
//!     sibling space does not resolve it, and neither does the base.
//!   - A caller supplies a two-state selector, never a space id, so it can
//!     only ever target the space dispatch already authorized for the
//!     request.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_core::SpaceId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::api_keys::bits;
use brain_metadata::entity::types::entity_type_lookup_rtxn;
use brain_metadata::tables::scope::SPACE_BASE;
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpError, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::schema::{parse_schema, SchemaItem};
use brain_protocol::{
    schema_drop_target, ActAs, EntityCreateRequest, EvidenceRefWire, RelationCreateRequest,
    SchemaDropRequest, SchemaGetRequest, SchemaGetResponse, SchemaListRequest,
    SchemaListResponseFrame, SchemaScope, SchemaUploadRequest, StatementCreateRequest,
    StatementKindWire, StatementObjectWire, StatementValueWire,
};

struct NopDispatcher;

impl Dispatcher for NopDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

const NS: &str = "acme";
/// One entity type per document, with distinct names, so each assertion is
/// about the scope a declaration landed at and never about the merge
/// pre-flight classifying a re-declaration.
const BASE_DOC: &str = "namespace acme\ndefine entity_type Invoice { attributes {} }\n";
const OVERLAY_DOC: &str = "namespace acme\ndefine entity_type Ticket { attributes {} }\n";

fn build_ctx() -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
        shared,
        hnsw_writer,
        metadata.clone(),
        dir.path(),
    );
    let ctx = brain_ops::test_support::ops_context_for_tests(executor, dir.path());
    (dir, ctx, metadata)
}

/// The wire selector a shared-pool gateway sends for one of its end users.
fn act_as(space: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: NS.into(),
        space: space.into(),
        subject: String::new(),
        grant: bits::SCHEMA_UPLOAD,
    })
}

/// The effective caller the server materializes for `act_as(space)`.
fn caller_in(space: &str) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::derive_from_string(NS, space),
        [0x6A; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        NS.into(),
        bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD | bits::SCHEMA_ADMIN,
    )
    .with_space_string(space.into())
}

async fn upload(
    ctx: &OpsContext,
    caller: RequestCaller,
    space_selector: &str,
    doc: &str,
    scope: SchemaScope,
    rid: u8,
) -> Result<u32, OpError> {
    let out = dispatch(
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: doc.into(),
            dry_run: false,
            allow_breaking: false,
            request_id: [rid; 16],
            act_as: act_as(space_selector),
            scope,
        }),
        caller,
        ctx,
    )
    .await?;
    match single_body(out) {
        ResponseBody::SchemaUpload(r) => {
            assert!(r.validation_errors.is_empty(), "{:?}", r.validation_errors);
            Ok(r.schema_version)
        }
        other => panic!("expected SchemaUpload, got {other:?}"),
    }
}

/// Does `name` resolve for a reader in `space`? Walks the real overlay chain,
/// so this is the question a reader asks, not a scope-exact probe.
/// Two stores: the name→id registry is shard-level, the declared types are
/// the tenant's own. A single handle answers one of the two questions.
fn resolved_entity_type_id(ctx: &OpsContext, space: [u8; 16], name: &str) -> Option<u32> {
    let ns = {
        let rtxn = ctx.executor.stores.shared().read_txn().unwrap();
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, NS)
            .unwrap()
            .expect("the upload interns its namespace")
    };
    let store = brain_ops::test_support::tenant_store_for(ctx, ns);
    let rtxn = store.read_txn().unwrap();
    entity_type_lookup_rtxn(
        &rtxn,
        brain_metadata::TypeScope::space(ns.raw(), space),
        name,
    )
    .unwrap()
    .map(|row| row.entity_type_id)
}

fn resolves_in(ctx: &OpsContext, space: [u8; 16], name: &str) -> bool {
    resolved_entity_type_id(ctx, space, name).is_some()
}

fn space_bytes(selector: &str) -> [u8; 16] {
    SpaceId::derive_from_string(NS, selector).into()
}

/// The default scope is the namespace base — including for a caller that
/// named a space, which is nearly every caller.
///
/// This is the regression that the explicit opt-in exists to prevent. The
/// request below is byte-identical to one written before the `scope` field
/// existed, and it has to keep meaning what it meant: a declaration the
/// tenant's other spaces can see. Deriving the scope from `act_as.space`
/// would flip this single assertion, and with it every tenant's schema.
#[test]
fn upload_without_a_scope_declares_at_the_namespace_base() {
    run_in_glommio(|| async {
        let (_dir, ctx, _metadata) = build_ctx();

        let v = upload(
            &ctx,
            caller_in("gateway:user-a"),
            "gateway:user-a",
            BASE_DOC,
            SchemaScope::Namespace,
            1,
        )
        .await
        .expect("default-scope upload");
        assert_eq!(v, 1);

        assert!(
            resolves_in(&ctx, SPACE_BASE, "Invoice"),
            "the default scope is the namespace base"
        );
        assert!(
            resolves_in(&ctx, space_bytes("gateway:user-a"), "Invoice"),
            "the uploading space still resolves it, through the base"
        );
        assert!(
            resolves_in(&ctx, space_bytes("gateway:user-b"), "Invoice"),
            "and so does every sibling space — that is what a base declaration is"
        );
    })
}

/// An explicit `scope: Space` lands in the caller's space and nowhere else.
#[test]
fn upload_with_space_scope_is_invisible_to_a_sibling_space() {
    run_in_glommio(|| async {
        let (_dir, ctx, _metadata) = build_ctx();

        upload(
            &ctx,
            caller_in("gateway:user-a"),
            "gateway:user-a",
            OVERLAY_DOC,
            SchemaScope::Space,
            2,
        )
        .await
        .expect("space-scoped upload");

        assert!(
            resolves_in(&ctx, space_bytes("gateway:user-a"), "Ticket"),
            "the declaring space must resolve its own overlay"
        );
        assert!(
            !resolves_in(&ctx, SPACE_BASE, "Ticket"),
            "an overlay must not land at the namespace base"
        );
        assert!(
            !resolves_in(&ctx, space_bytes("gateway:user-b"), "Ticket"),
            "a sibling space must not see another space's overlay"
        );
    })
}

/// The two scopes are independent: a base declaration and an overlay coexist,
/// each visible exactly where it was declared.
///
/// Worth asserting together rather than only apart, because the registry key
/// is shared — a scope that was being ignored somewhere would show up here as
/// one of the two uploads shadowing or erasing the other.
#[test]
fn a_base_declaration_and_a_space_overlay_coexist_at_their_own_scopes() {
    run_in_glommio(|| async {
        let (_dir, ctx, _metadata) = build_ctx();

        upload(
            &ctx,
            caller_in("gateway:user-a"),
            "gateway:user-a",
            BASE_DOC,
            SchemaScope::Namespace,
            3,
        )
        .await
        .expect("base upload");
        upload(
            &ctx,
            caller_in("gateway:user-a"),
            "gateway:user-a",
            OVERLAY_DOC,
            SchemaScope::Space,
            4,
        )
        .await
        .expect("overlay upload");

        let a = space_bytes("gateway:user-a");
        let b = space_bytes("gateway:user-b");

        // The declaring space sees both.
        assert!(resolves_in(&ctx, a, "Invoice"));
        assert!(resolves_in(&ctx, a, "Ticket"));
        // A sibling space sees the base one only.
        assert!(resolves_in(&ctx, b, "Invoice"));
        assert!(!resolves_in(&ctx, b, "Ticket"));
        // And the base itself carries only what was declared at it.
        assert!(resolves_in(&ctx, SPACE_BASE, "Invoice"));
        assert!(!resolves_in(&ctx, SPACE_BASE, "Ticket"));
    })
}

// The remaining case — `scope: Space` from a caller with no effective space —
// cannot be driven from here. `SpaceId::NIL` is dispatch's "anonymous request"
// marker, so a caller with no space never reaches a schema handler bound to a
// tenant namespace at all. It is covered against the handler directly, in
// `brain_ops::handlers::schema`'s
// `space_scope_without_an_effective_space_is_refused`.

const STRICT_SPACE: &str = "gateway:strict";

async fn upload_strict_deltas(ctx: &OpsContext, first_doc: &str) {
    for (rid, doc, version) in [(10, first_doc, 1), (11, OVERLAY_DOC, 2)] {
        assert_eq!(
            upload(
                ctx,
                caller_in(STRICT_SPACE),
                STRICT_SPACE,
                doc,
                SchemaScope::Namespace,
                rid
            )
            .await
            .unwrap(),
            version,
        );
    }
}

async fn create_invoice(ctx: &OpsContext, name: &str, rid: u8) -> [u8; 16] {
    let entity_type_id =
        resolved_entity_type_id(ctx, space_bytes(STRICT_SPACE), "Invoice").unwrap();
    let outcome = dispatch(
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: [rid; 16],
            act_as: None,
        }),
        caller_in(STRICT_SPACE),
        ctx,
    )
    .await
    .expect("create invoice");
    match single_body(outcome) {
        ResponseBody::EntityCreate(response) => response.entity_id,
        other => panic!("expected EntityCreate, got {other:?}"),
    }
}

#[test]
fn strict_statement_create_accepts_a_predicate_from_an_earlier_upload() {
    run_in_glommio(|| async {
        let (_dir, ctx, _metadata) = build_ctx();
        upload_strict_deltas(
            &ctx,
            "namespace acme\n\
             define entity_type Invoice { attributes {} }\n\
             define predicate label { kind: Fact object: Value<text> }\n",
        )
        .await;
        let subject = create_invoice(&ctx, "invoice-a", 12).await;
        let create = |rid| {
            dispatch(
                RequestBody::StatementCreate(StatementCreateRequest {
                    kind: StatementKindWire::Fact,
                    subject,
                    predicate: "acme:label".into(),
                    object: StatementObjectWire::Value(StatementValueWire::Text("open".into())),
                    confidence: 0.95,
                    evidence: EvidenceRefWire::Inline(Vec::new()),
                    extractor_id: 0,
                    valid_from_unix_nanos: 0,
                    valid_to_unix_nanos: 0,
                    event_at_unix_nanos: 0,
                    schema_version: 0,
                    session_id: 0,
                    request_id: [rid; 16],
                    act_as: None,
                }),
                caller_in(STRICT_SPACE),
                &ctx,
            )
        };

        let response = create(13).await.expect("write with v1 predicate at v2");
        assert!(matches!(
            single_body(response),
            ResponseBody::StatementCreate(_)
        ));

        let outcome = dispatch(
            RequestBody::SchemaDrop(SchemaDropRequest {
                namespace: NS.into(),
                target_kind: schema_drop_target::PREDICATE,
                target_name: "label".into(),
                force: true,
                request_id: [14; 16],
                act_as: None,
                scope: SchemaScope::Namespace,
            }),
            caller_in(STRICT_SPACE),
            &ctx,
        )
        .await
        .expect("drop predicate");
        assert!(matches!(
            single_body(outcome),
            ResponseBody::SchemaDrop(response) if response.dropped && response.schema_version == 3
        ));
        assert!(matches!(
            create(15).await,
            Err(OpError::PredicateNotInSchema { predicate, version: 3, .. }) if predicate == "acme:label"
        ));
    })
}

#[test]
fn strict_relation_create_accepts_a_type_from_an_earlier_upload() {
    run_in_glommio(|| async {
        let (_dir, ctx, _metadata) = build_ctx();
        upload_strict_deltas(
            &ctx,
            "namespace acme\n\
             define entity_type Invoice { attributes {} }\n\
             define relation_type references { from: Invoice to: Invoice cardinality: many-to-many }\n",
        )
        .await;
        let from = create_invoice(&ctx, "invoice-a", 12).await;
        let to = create_invoice(&ctx, "invoice-b", 13).await;
        let outcome = dispatch(
            RequestBody::RelationCreate(RelationCreateRequest {
                relation_type: "acme:references".into(),
                from_entity: from,
                to_entity: to,
                properties_blob: Vec::new(),
                evidence: EvidenceRefWire::Inline(Vec::new()),
                extractor_id: 0,
                confidence: 0.95,
                valid_from_unix_nanos: 0,
                valid_to_unix_nanos: 0,
                session_id: 0,
                request_id: [14; 16],
                act_as: None,
            }),
            caller_in(STRICT_SPACE),
            &ctx,
        )
        .await
        .expect("write with v1 relation type at v2");
        assert!(matches!(
            single_body(outcome),
            ResponseBody::RelationCreate(_)
        ));
    })
}

async fn get_schema(ctx: &OpsContext, space: &str, version: u32) -> SchemaGetResponse {
    let outcome = dispatch(
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: NS.into(),
            version,
            act_as: None,
        }),
        caller_in(space),
        ctx,
    )
    .await
    .unwrap();
    match single_body(outcome) {
        ResponseBody::SchemaGet(response) => response,
        other => panic!("expected SchemaGet, got {other:?}"),
    }
}

async fn list_schema(
    ctx: &OpsContext,
    space: &str,
    cursor: Vec<u8>,
) -> Result<SchemaListResponseFrame, OpError> {
    let outcome = dispatch(
        RequestBody::SchemaList(SchemaListRequest {
            namespace: NS.into(),
            limit: 1,
            cursor,
            act_as: None,
        }),
        caller_in(space),
        ctx,
    )
    .await?;
    match single_body(outcome) {
        ResponseBody::SchemaList(response) => Ok(response),
        other => panic!("expected SchemaList, got {other:?}"),
    }
}

#[test]
fn schema_reads_merge_active_scopes_and_page_their_histories() {
    run_in_glommio(|| async {
        const SPACE: &str = "gateway:user-a";
        const SIBLING: &str = "gateway:user-b";
        const BASE_P1: &str = "namespace acme
            define predicate p1 { kind: Fact object: Value<text> description: \"base\" }";
        const OVERLAY_P2: &str = "namespace acme
            define predicate p2 { kind: Fact object: Value<text> }";
        const OVERLAY_P1: &str = "namespace acme
            define predicate p1 { kind: Fact object: Value<text> description: \"overlay\" }
            define entity_type Ticket { attributes {} }";

        let (_dir, ctx, _metadata) = build_ctx();
        let missing = dispatch(
            RequestBody::SchemaGet(SchemaGetRequest {
                namespace: NS.into(),
                version: 0,
                act_as: None,
            }),
            caller_in(SPACE),
            &ctx,
        )
        .await;
        assert!(matches!(
            missing,
            Err(OpError::NotFound { what: "schema", .. })
        ));

        let apply = |doc, scope, rid| upload(&ctx, caller_in(SPACE), SPACE, doc, scope, rid);
        assert_eq!(apply(BASE_P1, SchemaScope::Namespace, 21).await.unwrap(), 1);
        assert_eq!(apply(OVERLAY_P2, SchemaScope::Space, 22).await.unwrap(), 1);
        assert_eq!(
            apply(BASE_DOC, SchemaScope::Namespace, 23).await.unwrap(),
            2
        );

        let effective = get_schema(&ctx, SPACE, 0).await;
        assert_eq!(effective.schema_version, 1);
        let base = get_schema(&ctx, SIBLING, 0).await;
        assert_eq!(base.schema_version, 2);

        let mut expected = parse_schema(BASE_P1).unwrap().items;
        expected.extend(parse_schema(BASE_DOC).unwrap().items);
        assert_eq!(parse_schema(&base.schema_document).unwrap().items, expected);
        expected.extend(parse_schema(OVERLAY_P2).unwrap().items);
        let merged = parse_schema(&effective.schema_document).unwrap();
        assert_eq!(merged.items.len(), expected.len());
        assert!(expected.iter().all(|item| merged.items.contains(item)));

        assert_eq!(apply(OVERLAY_P1, SchemaScope::Space, 24).await.unwrap(), 2);
        let effective = get_schema(&ctx, SPACE, 0).await;
        assert_eq!(effective.schema_version, 2);
        let parsed = parse_schema(&effective.schema_document).unwrap();
        let p1_descriptions: Vec<_> = parsed
            .items
            .iter()
            .filter_map(|item| match item {
                SchemaItem::Predicate(p) if p.name == "p1" => Some(p.description.as_deref()),
                _ => None,
            })
            .collect();
        assert_eq!(p1_descriptions, [Some("overlay")]);

        let mut cursor = Vec::new();
        for (space, version, cursor_space, is_final) in [
            (SPACE, 2, space_bytes(SPACE), false),
            (SPACE, 1, space_bytes(SPACE), false),
            (SIBLING, 2, SPACE_BASE, false),
            (SIBLING, 1, SPACE_BASE, true),
        ] {
            let stored = get_schema(&ctx, space, version).await;
            let page = list_schema(&ctx, SPACE, cursor).await.unwrap();
            assert_eq!(page.total, 4);
            assert_eq!(page.items.len(), 1);
            assert_eq!(page.items[0].schema_version, version);
            assert_eq!(
                page.items[0].uploaded_at_unix_nanos,
                stored.uploaded_at_unix_nanos
            );
            assert_eq!(page.is_final, is_final);
            assert_eq!(page.next_cursor.is_empty(), is_final);
            if !is_final {
                assert_eq!(&page.next_cursor[1..17], &cursor_space);
            }
            if space == SPACE && version == 1 {
                assert!(matches!(
                    list_schema(&ctx, SIBLING, page.next_cursor.clone()).await,
                    Err(OpError::InvalidField { field, .. }) if field == "cursor"
                ));
            }
            cursor = page.next_cursor;
        }
    })
}
