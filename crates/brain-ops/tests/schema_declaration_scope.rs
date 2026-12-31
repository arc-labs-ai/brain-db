//! Visibility of schema declarations in published space generations.

#![cfg(target_os = "linux")]

#[allow(dead_code)]
#[path = "support/published_space.rs"]
mod published_space;

use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::{RequestId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_metadata::space_schema::{
    commit_space_schema, read_space_schema, ActiveSpaceSchema, SpaceSchemaDecls, SpaceSchemaMode,
    SpaceSchemaOrigin, SpaceSchemaRequest,
};
use brain_metadata::{InMemoryEntityKeys, RowScope, SpacePlacements};
use brain_ops::test_support::run_in_glommio;
use brain_ops::{NativeSpaceRead, OpError};
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::schema::{parse_schema, validate, SchemaItem};
use brain_protocol::SchemaGetRequest;
use brain_storage::SpaceGenerationPaths;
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

fn seed_ticket_declaration(fixture: &PublishedSpace, space: SpaceId) {
    let namespace = fixture.namespace();
    let stores = &fixture.context_for(space).executor.stores;
    let catalog = stores.catalog();
    let locator = catalog.lookup(namespace).unwrap();
    let tenant = stores.get(namespace).unwrap();
    let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
        .unwrap()
        .lookup(space)
        .unwrap()
        .unwrap();
    let identity = placement.intent().identity();
    let paths = SpaceGenerationPaths::new(catalog.shard_root(), &locator, identity).unwrap();
    let records = redb::Database::open(paths.records()).unwrap();
    let schema = parse_schema(&format!(
        r#"
        namespace {NAMESPACE_NAME}
        define entity_type Ticket {{ attributes {{}} }}
        define label_group records {{ kind: Entity labels: [ticket: "ticket" -> Ticket] }}
        "#,
    ))
    .unwrap();
    let declarations = SpaceSchemaDecls::from_schema(validate(&schema).unwrap()).unwrap();
    let origin = SpaceSchemaOrigin {
        identity,
        namespace,
        request_id: RequestId::from([2; 16]),
        request_digest: [2; 32],
        at_unix_nanos: 1,
    };
    let request = SpaceSchemaRequest::new(origin, SpaceSchemaMode::Merge(declarations), 1).unwrap();
    let txn = brain_metadata::StatementWriteTransaction::begin(&records, None).unwrap();
    let position = txn
        .next_fixture_position(brain_metadata::RowScope::new(namespace, identity.space()))
        .unwrap();
    commit_space_schema(txn, &request, position).unwrap();
}

fn get(fixture: &PublishedSpace, space: SpaceId) -> Result<ResponseBody, OpError> {
    let request = NativeSpaceRead::prepare(
        &fixture.caller(space, bits::RECALL),
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: NAMESPACE_NAME.into(),
            version: 0,
            act_as: None,
        }),
    )?;
    let resident = fixture.read(space);
    resident.with_scoped_snapshot(
        |error| OpError::Internal(error.to_string()),
        |txn, scope| {
            request.read(
                txn,
                scope,
                resident.identity(),
                &InMemoryEntityKeys::new([8; 32]),
            )
        },
    )
}

fn read_overlay(fixture: &PublishedSpace, space: SpaceId) -> Option<ActiveSpaceSchema> {
    fixture
        .read(space)
        .with_scoped_snapshot(
            |error| OpError::Internal(error.to_string()),
            |txn, scope| {
                read_space_schema(txn, scope).map_err(|error| OpError::Internal(error.to_string()))
            },
        )
        .unwrap()
}

#[test]
fn a_space_declaration_is_invisible_to_a_sibling_space() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(
            Arc::new(NopDispatcher),
            &["gateway:user-a", "gateway:user-b"],
        );
        let owner = fixture.space("gateway:user-a");
        let sibling = fixture.space("gateway:user-b");
        seed_ticket_declaration(&fixture, owner);

        let ResponseBody::SchemaGet(response) = get(&fixture, owner).unwrap() else {
            panic!("expected SCHEMA_GET response");
        };
        let schema = parse_schema(&response.schema_document).unwrap();
        assert!(schema
            .items
            .iter()
            .any(|item| matches!(item, SchemaItem::EntityType(entity) if entity.name == "Ticket")));
        let overlay = read_overlay(&fixture, owner).unwrap();
        let (_, group) = overlay.decls().label_groups().next().unwrap();
        assert_eq!(group.name, "records");
        assert_eq!(group.labels[0].entity_type.as_deref(), Some("Ticket"));
        assert!(read_overlay(&fixture, sibling).is_none());

        assert!(fixture
            .read(owner)
            .with_scoped_snapshot(
                |error| OpError::Internal(error.to_string()),
                |txn, _| read_space_schema(txn, RowScope::new(fixture.namespace(), SpaceId::NIL))
                    .map_err(|error| OpError::Internal(error.to_string())),
            )
            .unwrap()
            .is_none());
        assert!(matches!(
            get(&fixture, sibling),
            Err(OpError::NotFound { what: "schema", .. })
        ));
    })
}
