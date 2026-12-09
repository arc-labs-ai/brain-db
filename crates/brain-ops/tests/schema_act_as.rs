//! Schema authorization for effective delegated callers.

#![cfg(target_os = "linux")]

#[allow(dead_code)]
#[path = "support/published_space.rs"]
mod published_space;

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_ops::dispatch::authorize_native_request;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, NativeSpaceRead, OpError, RequestCaller};
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::{
    ActAs, ExtractorListRequest, SchemaDropRequest, SchemaGetRequest, SchemaReplaceRequest,
    SchemaScope, SchemaUploadRequest, SchemaValidateRequest,
};
use published_space::{PublishedSpace, NAMESPACE_NAME};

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

const SPACE: &str = "gateway-user";
const SCHEMA: &str =
    "namespace fixture\ndefine predicate prefers { kind: Preference object: Value<text> }\n";

fn fixture() -> PublishedSpace {
    PublishedSpace::new(Arc::new(NopDispatcher), &[SPACE])
}

fn act_as(grant: u32) -> Option<ActAs> {
    Some(ActAs {
        namespace: NAMESPACE_NAME.into(),
        space: SPACE.into(),
        subject: String::new(),
        grant,
    })
}

fn delegated(fixture: &PublishedSpace, grant: u32) -> RequestCaller {
    fixture
        .caller(
            fixture.space(SPACE),
            bits::delegated_permissions(bits::ALL, grant),
        )
        .delegated(None)
}

fn assert_unauthorized<T: std::fmt::Debug>(result: Result<T, OpError>, what: &str) {
    match result {
        Err(OpError::Unauthorized(_)) => {}
        other => panic!("{what}: expected Unauthorized, got {other:?}"),
    }
}

fn upload(grant: u32) -> RequestBody {
    RequestBody::SchemaUpload(SchemaUploadRequest {
        schema_document: SCHEMA.into(),
        dry_run: false,
        allow_breaking: false,
        request_id: [1; 16],
        act_as: act_as(grant),
        scope: SchemaScope::Space,
    })
}

fn replace(grant: u32) -> RequestBody {
    RequestBody::SchemaReplace(SchemaReplaceRequest {
        schema_document: SCHEMA.into(),
        force_drop_existing: true,
        request_id: [2; 16],
        act_as: act_as(grant),
        scope: SchemaScope::Space,
    })
}

fn get(namespace: &str, grant: u32) -> RequestBody {
    RequestBody::SchemaGet(SchemaGetRequest {
        namespace: namespace.into(),
        version: 0,
        act_as: act_as(grant),
    })
}

#[test]
fn a_delegation_that_names_nothing_can_do_nothing() {
    run_in_glommio(|| async {
        let fixture = fixture();
        let caller = delegated(&fixture, 0);
        assert_eq!(caller.permissions, 0);
        assert_unauthorized(
            authorize_native_request(&caller, &upload(0)),
            "upload under a grant that names nothing",
        );
        assert_unauthorized(
            authorize_native_request(&caller, &replace(0)),
            "replace under a grant that names nothing",
        );
        assert_unauthorized(
            NativeSpaceRead::prepare(&caller, get(NAMESPACE_NAME, 0)),
            "read under a grant that names nothing",
        );

        let validate = RequestBody::SchemaValidate(SchemaValidateRequest {
            schema_document: SCHEMA.into(),
            act_as: act_as(bits::RECALL),
            scope: SchemaScope::Space,
        });
        authorize_native_request(&delegated(&fixture, bits::RECALL), &validate)
            .expect("RECALL permits schema validation");
    })
}

#[test]
fn delegated_schema_ops_with_grant_are_scoped_to_the_tenant() {
    run_in_glommio(|| async {
        let fixture = fixture();
        let su = bits::SCHEMA_UPLOAD;
        authorize_native_request(&delegated(&fixture, su), &upload(su)).unwrap();

        let recall = delegated(&fixture, bits::RECALL);
        NativeSpaceRead::prepare(&recall, get(NAMESPACE_NAME, bits::RECALL)).unwrap();
        assert_unauthorized(
            NativeSpaceRead::prepare(&recall, get("globex", bits::RECALL)),
            "cross-tenant get",
        );

        for (grant, label) in [
            (su, "replace with only SCHEMA_UPLOAD"),
            (bits::ADMIN, "replace under a grant naming ADMIN"),
            (bits::READ_WRITE, "replace with the write bundle"),
        ] {
            let caller = delegated(&fixture, grant);
            assert_eq!(
                caller.permissions & bits::ADMIN,
                0,
                "{label}: ADMIN must not survive the hop"
            );
            assert_unauthorized(authorize_native_request(&caller, &replace(grant)), label);
        }
        let admin = delegated(&fixture, bits::SCHEMA_ADMIN);
        authorize_native_request(&admin, &replace(bits::SCHEMA_ADMIN)).unwrap();

        let drop = |grant| {
            RequestBody::SchemaDrop(SchemaDropRequest {
                namespace: NAMESPACE_NAME.into(),
                target_kind: brain_protocol::schema_drop_target::PREDICATE,
                target_name: "prefers".into(),
                force: true,
                request_id: [3; 16],
                act_as: act_as(grant),
                scope: SchemaScope::Space,
            })
        };
        assert_unauthorized(
            authorize_native_request(
                &delegated(&fixture, bits::READ_WRITE),
                &drop(bits::READ_WRITE),
            ),
            "drop with the write bundle",
        );
        authorize_native_request(&admin, &drop(bits::SCHEMA_ADMIN)).unwrap();
    })
}

#[test]
fn delegated_introspection_reaches_extractor_listing() {
    run_in_glommio(|| async {
        let fixture = fixture();
        let ctx = fixture.context();
        let request = |grant| {
            RequestBody::ExtractorList(ExtractorListRequest {
                act_as: act_as(grant),
            })
        };
        let listed = dispatch(
            request(bits::INTROSPECT),
            delegated(&fixture, bits::INTROSPECT),
            ctx,
        )
        .await
        .expect("a grant naming INTROSPECT permits extractor listing");
        match single_body(listed) {
            ResponseBody::ExtractorList(r) => {
                assert!(r.is_final);
                assert!(r.items.iter().all(|item| {
                    item.namespace == NAMESPACE_NAME
                        || item.namespace == brain_extractors::SYSTEM_NAMESPACE
                }));
            }
            other => panic!("expected ExtractorList, got {other:?}"),
        }
        assert_unauthorized(
            dispatch(request(bits::ADMIN), delegated(&fixture, bits::ADMIN), ctx).await,
            "extractor listing under a grant naming ADMIN",
        );
    })
}
