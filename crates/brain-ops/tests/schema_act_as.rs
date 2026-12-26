//! Schema authorization for effective delegated callers.

#![cfg(target_os = "linux")]

#[allow(dead_code)]
#[path = "support/published_space.rs"]
mod published_space;

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, NativeRoute, NativeSpaceRead, OpError, OwnerRequest, RequestCaller};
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
        act_as: act_as(grant),
        scope: SchemaScope::Space,
    })
}

fn replace(grant: u32) -> RequestBody {
    RequestBody::SchemaReplace(SchemaReplaceRequest {
        schema_document: SCHEMA.into(),
        force_drop_existing: true,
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

fn assert_schema_owner(caller: &RequestCaller, request: RequestBody) {
    assert_eq!(
        NativeRoute::for_caller(request.clone(), caller).unwrap(),
        NativeRoute::Owner(OwnerRequest::Schema(request)),
    );
}

#[test]
fn a_delegation_that_names_nothing_can_do_nothing() {
    run_in_glommio(|| async {
        let fixture = fixture();
        let caller = delegated(&fixture, 0);
        assert_eq!(caller.permissions, 0);
        assert_unauthorized(
            NativeRoute::for_caller(upload(0), &caller),
            "upload under a grant that names nothing",
        );
        assert_unauthorized(
            NativeRoute::for_caller(replace(0), &caller),
            "replace under a grant that names nothing",
        );
        assert_unauthorized(
            NativeSpaceRead::prepare(&caller, get(NAMESPACE_NAME, 0)),
            "read under a grant that names nothing",
        );

        let validate = RequestBody::SchemaValidate(SchemaValidateRequest {
            schema_document: SCHEMA.into(),
            act_as: act_as(bits::RECALL),
            scope: Some(SchemaScope::Space),
        });
        assert_schema_owner(&delegated(&fixture, bits::RECALL), validate);
    })
}

#[test]
fn delegated_schema_ops_with_grant_are_scoped_to_the_tenant() {
    run_in_glommio(|| async {
        let fixture = fixture();
        let su = bits::SCHEMA_UPLOAD;
        assert_schema_owner(&delegated(&fixture, su), upload(su));

        let recall = delegated(&fixture, bits::RECALL);
        let read = fixture.read(fixture.space(SPACE));
        let prepared = NativeSpaceRead::prepare(
            &recall,
            get(
                brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE,
                bits::RECALL,
            ),
        )
        .unwrap();
        let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        let result = read
            .with_scoped_snapshot(
                |error| OpError::Internal(error.to_string()),
                |txn, scope| prepared.read(txn, scope, read.identity(), &keys),
            )
            .expect("delegated RECALL can read the system schema in its generation");
        assert!(matches!(
            result,
            ResponseBody::SchemaGet(response) if response.schema_version > 0
        ));
        assert_unauthorized(
            NativeSpaceRead::prepare(&recall, get("globex", bits::RECALL)),
            "cross-tenant get",
        );

        let frontier = || {
            read.with_phase_snapshot(|error| error, |snapshot| snapshot.frontier())
                .unwrap()
        };
        let before = frontier();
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
            assert_unauthorized(NativeRoute::for_caller(replace(grant), &caller), label);
        }
        let admin = delegated(&fixture, bits::SCHEMA_ADMIN);
        assert_schema_owner(&admin, replace(bits::SCHEMA_ADMIN));

        let drop = |grant| {
            RequestBody::SchemaDrop(SchemaDropRequest {
                namespace: NAMESPACE_NAME.into(),
                target_kind: brain_protocol::schema_drop_target::PREDICATE,
                target_name: "prefers".into(),
                force: true,
                act_as: act_as(grant),
                scope: SchemaScope::Space,
            })
        };
        assert_unauthorized(
            NativeRoute::for_caller(
                drop(bits::READ_WRITE),
                &delegated(&fixture, bits::READ_WRITE),
            ),
            "drop with the write bundle",
        );
        assert_schema_owner(&admin, drop(bits::SCHEMA_ADMIN));
        assert_eq!(frontier(), before);
        let active = read
            .with_scoped_snapshot(
                |error| error.to_string(),
                |txn, scope| {
                    brain_metadata::space_schema::read_space_schema(txn, scope)
                        .map_err(|error| error.to_string())
                },
            )
            .unwrap();
        assert!(active.is_none());
    })
}

#[test]
fn delegated_introspection_reaches_extractor_listing() {
    run_in_glommio(|| async {
        let fixture = fixture();
        let ctx = fixture.context();
        let request = |grant| {
            RequestBody::ExtractorList(ExtractorListRequest {
                limit: brain_protocol::EXTRACTOR_LIST_MAX_LIMIT,
                cursor: Vec::new(),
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
                assert!(r.next_cursor.is_empty(), "one page holds the listing");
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
