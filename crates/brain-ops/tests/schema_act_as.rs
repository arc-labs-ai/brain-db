//! Delegated (`act_as`) capabilities + schema ops.
//!
//! The shared-pool gateway authenticates ONE service principal and runs each
//! tenant's op under a per-request `act_as`. The server materializes the
//! effective caller (`RequestScope::to_effective_caller`): namespace/space of
//! the tenant, permissions `grant & delegator & DELEGABLE`. There is no floor,
//! so the grant is the whole of what the delegate holds. This file drives the
//! real `dispatch` → handler path with exactly those effective callers on ONE
//! shard's metadata and proves:
//!
//!   - schema GET / VALIDATE / UPLOAD / REPLACE bind to the effective
//!     (tenant) namespace, and a delegated caller cannot read or write another
//!     tenant's schema;
//!   - a grant that names nothing receives nothing, so even a read is refused;
//!     a grant naming `RECALL` reads, one naming `SCHEMA_UPLOAD` uploads, and
//!     one naming `SCHEMA_ADMIN` replaces or drops declared types within the
//!     effective tenant's scope. `ADMIN` never survives the hop;
//!   - a grant naming `INTROSPECT` may list the tenant's extractors;
//!   - `GET_CAPABILITIES.schema_namespaces` lists only the caller's own
//!     namespace — never the roster of tenants on the shard.
//!
//! The wire-level gate (R1/R2 + the grant-bound check) and the effective
//! caller's permission arithmetic are covered in brain-server
//! (`network::auth` unit tests and `tests/act_as_isolation.rs`).

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_core::SpaceId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::api_keys::bits;
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpError, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::{GetCapabilitiesRequest, ResponseBody};
use brain_protocol::{
    ActAs, ExtractorListRequest, SchemaDropRequest, SchemaGetRequest, SchemaReplaceRequest,
    SchemaScope, SchemaUploadRequest, SchemaValidateRequest,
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

const ACME_V1: &str =
    "namespace acme\ndefine predicate prefers { kind: Preference object: Value<text> }\n";
const ACME_V2: &str =
    "namespace acme\ndefine predicate avoids { kind: Preference object: Value<text> }\n";
const GLOBEX_V1: &str =
    "namespace globex\ndefine predicate dislikes { kind: Preference object: Value<text> }\n";

fn build_ctx() -> (tempfile::TempDir, OpsContext) {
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
    (dir, ctx)
}

/// The wire selector the gateway sends for `namespace`.
fn act_as(namespace: &str, grant: u32) -> Option<ActAs> {
    Some(ActAs {
        namespace: namespace.into(),
        space: format!("{namespace}:gateway-user"),
        subject: String::new(),
        grant,
    })
}

/// The effective caller the server materializes for `act_as(namespace,
/// grant)` from a service principal holding every bit the engine defines —
/// mirrors `RequestScope::to_effective_caller`, which is
/// `bits::delegated_permissions` and nothing else.
fn delegated(namespace: &str, grant: u32) -> RequestCaller {
    let space = format!("{namespace}:gateway-user");
    RequestCaller::from_scope(
        SpaceId::derive_from_string(namespace, &space),
        [0x6A; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        namespace.into(),
        bits::delegated_permissions(bits::ALL, grant),
    )
    .with_space_string(space)
    .delegated(None)
}

async fn upload(
    ctx: &OpsContext,
    caller: RequestCaller,
    doc: &str,
    grant: u32,
    rid: u8,
) -> Result<u32, OpError> {
    let ns = caller.namespace.clone();
    let out = dispatch(
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: doc.into(),
            dry_run: false,
            allow_breaking: false,
            request_id: [rid; 16],
            act_as: act_as(&ns, grant),
            scope: brain_protocol::SchemaScope::Namespace,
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

async fn get(ctx: &OpsContext, caller: RequestCaller, namespace: &str) -> Result<u32, OpError> {
    let ns = caller.namespace.clone();
    let out = dispatch(
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: namespace.into(),
            version: 0,
            act_as: act_as(&ns, bits::RECALL),
        }),
        caller,
        ctx,
    )
    .await?;
    match single_body(out) {
        ResponseBody::SchemaGet(r) => {
            assert_eq!(r.namespace, namespace);
            Ok(r.schema_version)
        }
        other => panic!("expected SchemaGet, got {other:?}"),
    }
}

async fn capabilities(ctx: &OpsContext, caller: RequestCaller) -> Vec<String> {
    let ns = caller.namespace.clone();
    let out = dispatch(
        RequestBody::GetCapabilities(GetCapabilitiesRequest {
            act_as: if ns.is_empty() {
                None
            } else {
                act_as(&ns, bits::RECALL)
            },
        }),
        caller,
        ctx,
    )
    .await
    .unwrap();
    match single_body(out) {
        ResponseBody::GetCapabilities(r) => {
            let mut v = r.capabilities.schema_namespaces;
            v.sort();
            v
        }
        other => panic!("expected GetCapabilities, got {other:?}"),
    }
}

fn assert_unauthorized<T: std::fmt::Debug>(r: Result<T, OpError>, what: &str) {
    match r {
        Err(OpError::Unauthorized(_)) => {}
        other => panic!("{what}: expected Unauthorized, got {other:?}"),
    }
}

#[test]
fn a_delegation_that_names_nothing_can_do_nothing() {
    run_in_glommio(|| async {
        let (_dir, ctx) = build_ctx();

        // A grant naming nothing receives nothing. The write is refused, and
        // so is the read the removed floor used to cover.
        assert_eq!(delegated("acme", 0).permissions, 0);
        assert_unauthorized(
            upload(&ctx, delegated("acme", 0), ACME_V1, 0, 1).await,
            "upload under a grant that names nothing",
        );
        let replace = dispatch(
            RequestBody::SchemaReplace(SchemaReplaceRequest {
                schema_document: ACME_V1.into(),
                force_drop_existing: true,
                request_id: [2; 16],
                act_as: act_as("acme", 0),
                scope: SchemaScope::Namespace,
            }),
            delegated("acme", 0),
            &ctx,
        )
        .await;
        assert_unauthorized(replace, "replace under a grant that names nothing");

        assert_unauthorized(
            get(&ctx, delegated("acme", 0), "acme").await,
            "read under a grant that names nothing",
        );

        // Naming RECALL is how a delegation reads, and the read binds to the
        // effective namespace.
        let validate = dispatch(
            RequestBody::SchemaValidate(SchemaValidateRequest {
                schema_document: ACME_V1.into(),
                act_as: act_as("acme", bits::RECALL),
                scope: SchemaScope::Namespace,
            }),
            delegated("acme", bits::RECALL),
            &ctx,
        )
        .await
        .expect("delegated validate of own namespace under a RECALL grant");
        match single_body(validate) {
            ResponseBody::SchemaValidate(r) => {
                assert!(r.validation_errors.is_empty());
                assert_eq!(r.namespace, "acme");
                assert_eq!(r.would_be_version, 1);
            }
            other => panic!("expected SchemaValidate, got {other:?}"),
        }
    })
}

#[test]
fn delegated_schema_ops_with_grant_are_scoped_to_the_tenant() {
    run_in_glommio(|| async {
        let (_dir, ctx) = build_ctx();
        let su = bits::SCHEMA_UPLOAD;

        // Granted SCHEMA_UPLOAD: each tenant uploads its own schema.
        let v = upload(&ctx, delegated("acme", su), ACME_V1, su, 10)
            .await
            .expect("acme upload");
        assert_eq!(v, 1);
        upload(&ctx, delegated("globex", su), GLOBEX_V1, su, 11)
            .await
            .expect("globex upload");

        // Cross-tenant write: acme's delegated caller submitting globex's DSL.
        assert_unauthorized(
            upload(&ctx, delegated("acme", su), GLOBEX_V1, su, 12).await,
            "cross-tenant upload",
        );

        // Own-namespace read works; a foreign namespace is refused by the
        // dispatch namespace gate (bound to the EFFECTIVE namespace) before
        // the handler ever reads it.
        assert_eq!(
            get(&ctx, delegated("acme", bits::RECALL), "acme")
                .await
                .unwrap(),
            1
        );
        assert_unauthorized(
            get(&ctx, delegated("acme", bits::RECALL), "globex").await,
            "cross-tenant get",
        );
        // Validate of a foreign DSL is rejected too (no version oracle).
        let foreign_validate = dispatch(
            RequestBody::SchemaValidate(SchemaValidateRequest {
                schema_document: GLOBEX_V1.into(),
                act_as: act_as("acme", bits::RECALL),
                scope: SchemaScope::Namespace,
            }),
            delegated("acme", bits::RECALL),
            &ctx,
        )
        .await;
        assert_unauthorized(foreign_validate, "cross-tenant validate");

        // Replacing declared types requires a grant naming SCHEMA_ADMIN.
        let replace = |grant: u32, doc: &'static str, rid: u8| {
            dispatch(
                RequestBody::SchemaReplace(SchemaReplaceRequest {
                    schema_document: doc.into(),
                    force_drop_existing: true,
                    request_id: [rid; 16],
                    act_as: act_as("acme", grant),
                    scope: SchemaScope::Namespace,
                }),
                delegated("acme", grant),
                &ctx,
            )
        };
        for (grant, label) in [
            (su, "replace with only SCHEMA_UPLOAD"),
            (bits::ADMIN, "replace under a grant naming ADMIN"),
            (bits::READ_WRITE, "replace with the write bundle"),
        ] {
            assert_eq!(
                delegated("acme", grant).permissions & bits::ADMIN,
                0,
                "{label}: ADMIN must not survive the hop"
            );
            assert_unauthorized(replace(grant, ACME_V2, 20).await, label);
        }
        assert_unauthorized(
            replace(bits::SCHEMA_ADMIN, GLOBEX_V1, 21).await,
            "cross-tenant replace",
        );
        let replaced = replace(bits::SCHEMA_ADMIN, ACME_V2, 22)
            .await
            .expect("SCHEMA_ADMIN delegates within the tenant's scope");
        match single_body(replaced) {
            ResponseBody::SchemaReplace(r) => assert_eq!(r.schema_version, 2),
            other => panic!("expected SchemaReplace, got {other:?}"),
        }
        assert_eq!(
            get(&ctx, delegated("acme", bits::RECALL), "acme")
                .await
                .unwrap(),
            2
        );

        let drop = |namespace: &str, grant: u32, rid: u8| {
            dispatch(
                RequestBody::SchemaDrop(SchemaDropRequest {
                    namespace: namespace.into(),
                    target_kind: brain_protocol::schema_drop_target::PREDICATE,
                    target_name: "avoids".into(),
                    force: true,
                    request_id: [rid; 16],
                    act_as: act_as("acme", grant),
                    scope: SchemaScope::Namespace,
                }),
                delegated("acme", grant),
                &ctx,
            )
        };
        assert_unauthorized(
            drop("acme", bits::READ_WRITE, 23).await,
            "drop with the write bundle",
        );
        assert_unauthorized(
            drop("globex", bits::SCHEMA_ADMIN, 24).await,
            "cross-tenant drop",
        );
        let dropped = drop("acme", bits::SCHEMA_ADMIN, 25)
            .await
            .expect("SCHEMA_ADMIN permits dropping the tenant's declared type");
        assert!(matches!(single_body(dropped), ResponseBody::SchemaDrop(_)));
        // globex is untouched.
        assert_eq!(
            get(&ctx, delegated("globex", bits::RECALL), "globex")
                .await
                .unwrap(),
            1
        );
    })
}

#[test]
fn delegated_introspection_reaches_extractor_listing() {
    run_in_glommio(|| async {
        let (_dir, ctx) = build_ctx();
        let request = |grant| {
            RequestBody::ExtractorList(ExtractorListRequest {
                act_as: act_as("acme", grant),
            })
        };
        let listed = dispatch(
            request(bits::INTROSPECT),
            delegated("acme", bits::INTROSPECT),
            &ctx,
        )
        .await
        .expect("a grant naming INTROSPECT permits extractor listing");
        match single_body(listed) {
            ResponseBody::ExtractorList(r) => {
                assert!(r.is_final);
                assert!(r.items.iter().all(|item| {
                    item.namespace == "acme" || item.namespace == brain_extractors::SYSTEM_NAMESPACE
                }));
            }
            other => panic!("expected ExtractorList, got {other:?}"),
        }
        assert_unauthorized(
            dispatch(request(bits::ADMIN), delegated("acme", bits::ADMIN), &ctx).await,
            "extractor listing under a grant naming ADMIN",
        );
    })
}

#[test]
fn capabilities_list_only_the_callers_own_schema_namespace() {
    run_in_glommio(|| async {
        let (_dir, ctx) = build_ctx();
        let su = bits::SCHEMA_UPLOAD;
        upload(&ctx, delegated("acme", su), ACME_V1, su, 30)
            .await
            .unwrap();
        upload(&ctx, delegated("globex", su), GLOBEX_V1, su, 31)
            .await
            .unwrap();

        // Delegated callers see only their own tenant.
        assert_eq!(
            capabilities(&ctx, delegated("acme", bits::RECALL)).await,
            ["acme"]
        );
        assert_eq!(
            capabilities(&ctx, delegated("globex", bits::RECALL)).await,
            ["globex"]
        );
        // A tenant with no schema learns nothing about the others.
        assert!(capabilities(&ctx, delegated("initech", bits::RECALL))
            .await
            .is_empty());

        // A direct (non-delegated) key-bound caller is filtered the same way.
        let direct = RequestCaller::from_scope(
            SpaceId::derive_from_string("globex", "direct"),
            [0u8; 16],
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
            "globex".into(),
            bits::STANDARD_SPACE,
        );
        assert_eq!(capabilities(&ctx, direct).await, ["globex"]);

        // CHANGED ASSERTION. The list used to be the shard's, filtered by
        // name, and a caller carrying no namespace lock saw every tenant that
        // had declared schema. A declaration now lives in its own tenant's
        // store, so there is no shard-wide list to see: this caller resolves
        // the system namespace's store, which holds no user declaration.
        // The roster is unreachable from any caller rather than from all but
        // one.
        assert!(capabilities(&ctx, RequestCaller::for_tests())
            .await
            .is_empty());
    })
}
