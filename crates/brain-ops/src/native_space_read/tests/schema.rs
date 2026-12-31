use super::*;
use brain_core::{NamespaceId, SpaceId};
use brain_metadata::space_schema::{
    commit_space_schema, SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaRequest,
};
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_protocol::schema::{
    parse_schema, validate, ObjectTypeDecl, SchemaItem, StatementKindAst,
};
use brain_protocol::{SchemaGetResponse, SchemaListResponseFrame};
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceUuid, SpaceIdentity};

fn acme_caller() -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        "acme".to_owned(),
        brain_metadata::api_keys::bits::FULL,
    )
}

fn schema_get(namespace: &str, version: u32) -> RequestBody {
    RequestBody::SchemaGet(SchemaGetRequest {
        namespace: namespace.to_owned(),
        version,
        act_as: None,
    })
}

fn schema_list(namespace: &str, limit: u32) -> RequestBody {
    RequestBody::SchemaList(SchemaListRequest {
        namespace: namespace.to_owned(),
        limit,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn read(db: &MetadataDb, scope: RowScope, body: RequestBody) -> Result<ResponseBody, OpError> {
    let txn = db.read_txn().unwrap();
    NativeSpaceRead::prepare(&acme_caller(), body)
        .unwrap()
        .read(
            &txn,
            scope,
            super::generation(scope, 1),
            &fixture_entity_keys(),
        )
}

fn get(db: &MetadataDb, scope: RowScope, body: RequestBody) -> SchemaGetResponse {
    match read(db, scope, body).unwrap() {
        ResponseBody::SchemaGet(response) => response,
        other => panic!("a SCHEMA_GET answers a schema: {other:?}"),
    }
}

fn listed(db: &MetadataDb, scope: RowScope, body: RequestBody) -> SchemaListResponseFrame {
    match read(db, scope, body).unwrap() {
        ResponseBody::SchemaList(page) => page,
        other => panic!("a SCHEMA_LIST answers a list: {other:?}"),
    }
}

/// Declares in `scope` an `acme:Team` entity type, a single-valued volatile
/// `acme:role` constrained to attributes, a multi-valued `acme:likes`, and an
/// `acme:member_of` relation from any type to `acme:Team`.
fn declare(db: &MetadataDb, scope: RowScope) {
    let schema = parse_schema(
        r#"
        namespace acme
        define entity_type Team { attributes {} }
        define predicate role { kind: Attribute object: Any stateful: true volatile: true }
        define predicate likes { kind: Any object: Any stateful: false }
        define relation_type member_of { from: Any to: Team cardinality: many-to-many }
        "#,
    )
    .unwrap();
    let decls = SpaceSchemaDecls::from_schema(validate(&schema).unwrap()).unwrap();
    let identity = SpaceIdentity::new(
        NamespaceUuid::allocate(),
        SpaceId::from(scope.space_id_bytes),
        uuid::Uuid::now_v7(),
    )
    .unwrap();
    let origin = SpaceSchemaOrigin {
        identity,
        namespace: NamespaceId::from(scope.namespace_id),
        request_id: brain_core::RequestId::from([9; 16]),
        request_digest: [9; 32],
        at_unix_nanos: 1,
    };
    own_generation(db, identity, scope);
    let request = SpaceSchemaRequest::new(origin, SpaceSchemaMode::Merge(decls), 1).unwrap();
    commit_space_schema(db.statement_write_txn().unwrap(), &request, Lsn(1)).unwrap();
}

/// Records `identity` as the generation that owns the store, `scope` as an
/// active space and the built-in schema as the generation's baseline: a
/// space schema commits only into its own generation, over that baseline.
fn own_generation(db: &MetadataDb, identity: SpaceIdentity, scope: RowScope) {
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    let baseline = brain_metadata::system_schema::system_declarations()
        .unwrap()
        .baseline()
        .initial(identity)
        .unwrap();
    let mut owner = [0; 64];
    owner[..16].copy_from_slice(identity.namespace().as_bytes());
    owner[16..32].copy_from_slice(identity.space().0.as_bytes());
    owner[32..48].copy_from_slice(identity.generation().as_bytes());
    let txn = db.write_txn().unwrap();
    txn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
        .unwrap()
        .insert("generation", owner.as_slice())
        .unwrap();
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(scope.namespace_id, scope.space_id_bytes),
            SpaceMetadata::new(1, "acme:fixture".into(), None),
        )
        .unwrap();
    txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
        .unwrap()
        .insert(
            (),
            (
                baseline.effective_epoch(),
                *baseline.generation_id().as_bytes(),
            ),
        )
        .unwrap();
    txn.commit().unwrap();
}

fn generation() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    (dir, db)
}

#[test]
fn schema_reads_are_space_reads_under_the_recall_permission() {
    for body in [schema_get("acme", 0), schema_list("acme", 0)] {
        assert!(is_space_read(&body), "{body:?}");
        let error = NativeSpaceRead::prepare(&caller(brain_metadata::api_keys::bits::ENCODE), body)
            .unwrap_err();
        assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
    }
}

#[test]
fn a_space_without_a_schema_gets_not_found_and_lists_nothing() {
    let (_dir, db) = generation();
    let scope = own_scope();
    for body in [
        schema_get("acme", 0),
        schema_get("", 0),
        schema_get("acme", 1),
    ] {
        let error = read(&db, scope, body).unwrap_err();
        assert!(
            matches!(error, OpError::NotFound { what: "schema", .. }),
            "{error:?}"
        );
    }
    let page = listed(&db, scope, schema_list("acme", 10));
    assert_eq!(page.namespace, "acme");
    assert!(page.items.is_empty());
    assert_eq!(page.total, 0);
    assert!(page.is_final);
}

#[test]
fn the_space_schema_is_rendered_and_listed_at_its_active_version() {
    let (_dir, db) = generation();
    let scope = own_scope();
    declare(&db, scope);

    for body in [
        schema_get("acme", 0),
        schema_get("", 0),
        schema_get("acme", 1),
    ] {
        let response = get(&db, scope, body);
        assert_eq!(response.namespace, "acme");
        assert_eq!(response.schema_version, 1);
        let schema = parse_schema(&response.schema_document).unwrap();
        assert_eq!(schema.namespace, "acme");
        let mut entity_types = Vec::new();
        let mut predicates = Vec::new();
        let mut relations = Vec::new();
        for item in schema.items {
            match item {
                SchemaItem::EntityType(entity) => entity_types.push(entity.name),
                SchemaItem::Predicate(p) => {
                    assert_eq!(p.object, ObjectTypeDecl::Any);
                    predicates.push((p.name, p.kind, p.stateful, p.volatile));
                }
                SchemaItem::RelationType(r) => relations.push((r.name, r.from_type, r.to_type)),
                other => panic!("a space schema declares no {other:?}"),
            }
        }
        assert_eq!(entity_types, ["Team"]);
        assert_eq!(
            predicates,
            [
                (
                    "likes".to_owned(),
                    StatementKindAst::Any,
                    Some(false),
                    false
                ),
                (
                    "role".to_owned(),
                    StatementKindAst::Attribute,
                    Some(true),
                    true
                ),
            ]
        );
        assert_eq!(
            relations,
            [("member_of".to_owned(), "Any".to_owned(), "Team".to_owned())]
        );
    }
    let error = read(&db, scope, schema_get("acme", 2)).unwrap_err();
    assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");

    let page = listed(&db, scope, schema_list("acme", 10));
    assert_eq!(page.total, 1);
    assert!(page.is_final);
    assert_eq!(page.items.len(), 1);
    assert_eq!(page.items[0].schema_version, 1);
    assert!(!page.items[0].has_source_text);
}

#[test]
fn a_sibling_space_schema_is_not_read() {
    let (_dir, db) = generation();
    let sibling = RowScope::new(NamespaceId::from(3u32), SpaceId::from([8u8; 16]));
    declare(&db, sibling);
    let error = read(&db, own_scope(), schema_get("acme", 0)).unwrap_err();
    assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");
    assert_eq!(listed(&db, own_scope(), schema_list("acme", 0)).total, 0);
}

#[test]
fn the_system_schema_is_read_from_the_generation_and_a_foreign_namespace_is_refused() {
    let (_dir, db) = generation();
    let scope = own_scope();
    let system = get(&db, scope, schema_get(SYSTEM_SCHEMA_NAMESPACE, 0));
    assert_eq!(system.namespace, SYSTEM_SCHEMA_NAMESPACE);
    assert!(system.schema_version >= 1);
    assert!(!system.schema_document.is_empty());
    let page = listed(&db, scope, schema_list(SYSTEM_SCHEMA_NAMESPACE, 0));
    assert!(page.total >= 1);

    for body in [schema_get("globex", 0), schema_list("globex", 0)] {
        let error = NativeSpaceRead::prepare(&acme_caller(), body).unwrap_err();
        assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
    }
}
