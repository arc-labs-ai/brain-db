//! SCHEMA_UPLOAD, SCHEMA_REPLACE and SCHEMA_DROP at `scope = space` change
//! the schema of the caller's exact space.
//!
//! Each change creates the space's next schema version as one `SpaceSchema`
//! WAL record (`0x6C`). A sibling space keeps its own versions. A repeat of a
//! request id with the same content answers the version it created and writes
//! nothing; under another operation it is a conflict. A record that synced
//! before a crash replays on the next boot, exactly once.
//!
//! A predicate the space declares single-valued and volatile is one current
//! claim per subject: a later claim supersedes the earlier one; one it
//! declares multi-valued keeps every claim, and a claim of a predicate it does
//! not declare is refused. A caller acting for a space declares schema
//! at `scope = space` only, and SCHEMA_VALIDATE there predicts the space's
//! next version.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::schema::ops::schema_drop_target;
use brain_protocol::{
    ActAs, EncodeRequest, EntityCreateRequest, ErrorCodeWire, EvidenceRefWire, Frame,
    SchemaDropRequest, SchemaDropResponse, SchemaGetRequest, SchemaGetResponse,
    SchemaReplaceRequest, SchemaScope, SchemaUploadRequest, SchemaValidateRequest,
    SpaceDeleteRequest, StatementCreateRequest, StatementKindWire, StatementListRequest,
    StatementObjectWire, StatementValueWire,
};
use brain_storage::wal::WalRecordKind;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{read_one_frame, Space, FLAG_EOS};
use support_harness::{start_with_real_keystore, Server};

const NAMESPACE: &str = "tenant_space_schema";
const TARGET: Space = Space::new(NAMESPACE, "space-schema-target");
const SIBLING: Space = Space::new(NAMESPACE, "space-schema-sibling");
const SUBJECT: &str = "end-user-1";
const GRANT: u32 = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD | bits::SCHEMA_ADMIN;

const ROLES: &str = r#"
namespace tenant_space_schema
define entity_type Person {}
define entity_type Team {}
define predicate role {
    kind: Attribute
    object: Value<text>
    volatile: true
}
define relation_type member_of {
    from: Person
    to: Team
    cardinality: many-to-one
}
"#;

const LIKES: &str = r#"
namespace tenant_space_schema
define predicate likes {
    kind: Preference
    object: Any
}
"#;

/// A service principal that may change schemas of the spaces it acts for.
struct Client {
    stream: TcpStream,
    next_stream: u32,
}

impl Client {
    async fn connect(server: &Server) -> Self {
        let token = server.mint_with_may_act(
            "svc",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | GRANT,
            vec![NAMESPACE.to_owned()],
        );
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect service principal");
        let hello = HelloPayload {
            client_id: "space-schema-tester".into(),
            protocol_version: brain_protocol::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        };
        send(&mut stream, Opcode::Hello, 0, RequestBody::Hello(hello)).await;
        let welcome = read_one_frame(&mut stream).await;
        assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
        let auth = AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(token),
        };
        send(&mut stream, Opcode::Auth, 0, RequestBody::Auth(auth)).await;
        let auth_ok = read_one_frame(&mut stream).await;
        assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
        Self {
            stream,
            next_stream: 1,
        }
    }

    async fn call(&mut self, request: RequestBody) -> ResponseBody {
        self.call_with_key(request, None).await
    }

    async fn call_keyed(&mut self, (key, request): ([u8; 16], RequestBody)) -> ResponseBody {
        self.call_with_key(request, Some(key)).await
    }

    async fn call_with_key(&mut self, request: RequestBody, key: Option<[u8; 16]>) -> ResponseBody {
        let stream_id = self.next_stream;
        self.next_stream += 2;
        let frame = Frame::new(
            request.opcode().as_u16(),
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&request, key),
        );
        self.stream
            .write_all(&frame.encode())
            .await
            .expect("send request");
        self.stream.flush().await.expect("flush request");
        let response = read_one_frame(&mut self.stream).await;
        ResponseBody::decode(
            Opcode::from_u16(response.header.opcode_u16()).expect("known opcode"),
            support_harness::operation_response(&response.payload),
        )
        .expect("decode response")
    }

    async fn create_space(&mut self, space: Space) {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: act_as(space),
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        match self.call(request).await {
            ResponseBody::SpaceCreate(response) => assert!(response.created, "{space:?}"),
            other => panic!("SPACE_CREATE {space:?} failed: {other:?}"),
        }
    }

    /// The version an upload of `document` created, or would create when
    /// `dry_run`.
    async fn upload(
        &mut self,
        space: Space,
        request_id: [u8; 16],
        document: &str,
        dry_run: bool,
    ) -> u32 {
        match self
            .call_keyed(upload_request(space, request_id, document, dry_run))
            .await
        {
            ResponseBody::SchemaUpload(response) => {
                assert!(
                    response.validation_errors.is_empty(),
                    "{:?}",
                    response.validation_errors
                );
                assert_eq!(response.namespace, NAMESPACE);
                response.schema_version
            }
            other => panic!("SCHEMA_UPLOAD into {space:?} failed: {other:?}"),
        }
    }

    /// The version the space's next schema change creates.
    async fn next_version(&mut self, space: Space) -> u32 {
        self.upload(space, *uuid::Uuid::now_v7().as_bytes(), LIKES, true)
            .await
    }

    /// The space's active schema, or the error code that refused the read.
    async fn get(&mut self, space: Space) -> Result<SchemaGetResponse, u16> {
        let request = RequestBody::SchemaGet(SchemaGetRequest {
            namespace: NAMESPACE.into(),
            version: 0,
            act_as: act_as(space),
        });
        match self.call(request).await {
            ResponseBody::SchemaGet(response) => Ok(response),
            ResponseBody::Error(error) => Err(error.code as u16),
            other => panic!("SCHEMA_GET in {space:?} answered {other:?}"),
        }
    }

    async fn drop_predicate(&mut self, space: Space, name: &str) -> SchemaDropResponse {
        let request = RequestBody::SchemaDrop(SchemaDropRequest {
            namespace: NAMESPACE.into(),
            target_kind: schema_drop_target::PREDICATE,
            target_name: name.into(),
            force: false,
            act_as: act_as(space),
            scope: SchemaScope::Space,
        });
        match self.call(request).await {
            ResponseBody::SchemaDrop(response) => response,
            other => panic!("SCHEMA_DROP in {space:?} failed: {other:?}"),
        }
    }
}

async fn send(stream: &mut TcpStream, opcode: Opcode, stream_id: u32, request: RequestBody) {
    let frame = Frame::new(opcode.as_u16(), FLAG_EOS, stream_id, request.encode());
    stream.write_all(&frame.encode()).await.expect("send");
    stream.flush().await.expect("flush");
}

fn act_as(space: Space) -> Option<ActAs> {
    Some(ActAs {
        namespace: space.namespace.to_owned(),
        space: space.name.to_owned(),
        subject: SUBJECT.to_owned(),
        grant: GRANT,
    })
}

fn upload_request(
    space: Space,
    request_id: [u8; 16],
    document: &str,
    dry_run: bool,
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: document.into(),
            dry_run,
            act_as: act_as(space),
            scope: SchemaScope::Space,
        }),
    )
}

fn error_code(body: &ResponseBody) -> u16 {
    match body {
        ResponseBody::Error(error) => error.code as u16,
        other => panic!("expected an error frame, got {other:?}"),
    }
}

/// The shard's synced `SpaceSchema` records.
fn schema_records(data_dir: &std::path::Path) -> usize {
    let shard = data_dir.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .filter(|record| record.kind == WalRecordKind::SpaceSchema)
        .count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_schema_versions_per_space_and_answers_a_repeat() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;
    svc.create_space(SIBLING).await;

    let first = *uuid::Uuid::now_v7().as_bytes();
    assert_eq!(svc.upload(TARGET, first, ROLES, true).await, 1, "dry run");
    assert_eq!(
        schema_records(data_dir.path()),
        0,
        "a dry run writes nothing"
    );
    assert_eq!(svc.upload(TARGET, first, ROLES, false).await, 1);
    let read = svc.get(TARGET).await.expect("the target reads its schema");
    assert_eq!(read.schema_version, 1);
    assert!(
        read.schema_document.contains("role"),
        "{}",
        read.schema_document
    );
    assert_eq!(svc.next_version(TARGET).await, 2);
    assert_eq!(
        svc.next_version(SIBLING).await,
        1,
        "the sibling is untouched"
    );
    assert_eq!(
        svc.get(SIBLING).await.map(|read| read.schema_version),
        Err(ErrorCodeWire::MemoryNotFound as u16),
        "the sibling declares nothing"
    );

    assert_eq!(
        svc.upload(TARGET, first, ROLES, false).await,
        1,
        "a repeat answers the version it created"
    );
    assert_eq!(svc.next_version(TARGET).await, 2);
    let second = *uuid::Uuid::now_v7().as_bytes();
    assert_eq!(svc.upload(TARGET, second, LIKES, false).await, 2);
    let read = svc.get(TARGET).await.expect("the target reads its schema");
    assert_eq!(read.schema_version, 2);
    assert!(
        read.schema_document.contains("likes"),
        "{}",
        read.schema_document
    );
    assert_eq!(schema_records(data_dir.path()), 2);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_schema_refuses_a_conflicting_repeat_and_drops_only_declarations() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;

    let request_id = *uuid::Uuid::now_v7().as_bytes();
    assert_eq!(svc.upload(TARGET, request_id, ROLES, false).await, 1);
    let replace = RequestBody::SchemaReplace(SchemaReplaceRequest {
        schema_document: ROLES.into(),
        force_drop_existing: true,
        act_as: act_as(TARGET),
        scope: SchemaScope::Space,
    });
    assert_eq!(
        error_code(&svc.call_keyed((request_id, replace)).await),
        ErrorCodeWire::IdempotencyConflict as u16,
        "one request id under another operation"
    );
    let changed = svc
        .call_keyed(upload_request(TARGET, request_id, LIKES, false))
        .await;
    assert_eq!(
        error_code(&changed),
        ErrorCodeWire::IdempotencyConflict as u16,
        "one request id with another document"
    );

    let undeclared = svc.drop_predicate(TARGET, "likes").await;
    assert!(!undeclared.dropped);
    assert_eq!(undeclared.schema_version, 0);
    let dropped = svc.drop_predicate(TARGET, "role").await;
    assert!(dropped.dropped);
    assert_eq!(dropped.schema_version, 2);
    assert_eq!(svc.next_version(TARGET).await, 3);

    let foreign = ROLES.replace("namespace tenant_space_schema", "namespace other_tenant");
    let refused = svc
        .call_keyed(upload_request(
            TARGET,
            *uuid::Uuid::now_v7().as_bytes(),
            &foreign,
            false,
        ))
        .await;
    assert_eq!(error_code(&refused), ErrorCodeWire::PermissionDenied as u16);
    assert_eq!(schema_records(data_dir.path()), 2);

    server.stop().await;
}

/// What a claim of `predicate` about `subject` writes.
fn claim(subject: [u8; 16], evidence: u128, predicate: &str, object: &str) -> RequestBody {
    RequestBody::StatementCreate(StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: format!("{NAMESPACE}:{predicate}"),
        object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
        confidence: 0.8,
        evidence: EvidenceRefWire::Inline(vec![
            brain_core::MemoryId::from_raw(evidence).to_be_bytes()
        ]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: act_as(TARGET),
    })
}

impl Client {
    async fn claim(&mut self, subject: [u8; 16], evidence: u128, predicate: &str, object: &str) {
        match self.call(claim(subject, evidence, predicate, object)).await {
            ResponseBody::StatementCreate(_) => {}
            other => panic!("STATEMENT_CREATE {predicate}={object} failed: {other:?}"),
        }
    }

    /// The objects of the subject's current claims of `predicate`, sorted.
    async fn current(&mut self, subject: [u8; 16], predicate: &str) -> Vec<String> {
        let request = RequestBody::StatementList(StatementListRequest {
            subject,
            predicate: format!("{NAMESPACE}:{predicate}"),
            kind: 0,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: true,
            include_tombstoned: false,
            limit: 10,
            cursor: Vec::new(),
            act_as: act_as(TARGET),
        });
        let ResponseBody::StatementList(page) = self.call(request).await else {
            panic!("STATEMENT_LIST {predicate} failed");
        };
        let mut objects: Vec<String> = page
            .items
            .into_iter()
            .map(|item| match item.object {
                StatementObjectWire::Value(StatementValueWire::Text(text)) => text,
                other => panic!("a text claim answered {other:?}"),
            })
            .collect();
        objects.sort();
        objects
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_declared_single_volatile_predicate_supersedes_and_an_undeclared_one_is_refused() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;
    let declares = r#"
namespace tenant_space_schema
define entity_type Person {}
define predicate role {
    kind: Fact
    object: Value<text>
    stateful: true
    volatile: true
}
define predicate hobby {
    kind: Fact
    object: Value<text>
}
"#;
    svc.upload(TARGET, *uuid::Uuid::now_v7().as_bytes(), declares, false)
        .await;
    let ResponseBody::Encode(memory) = svc
        .call(RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: "Priya was an engineer, became a manager, and plays chess and go".into(),
            session_id: 0,
            txn_id: None,
            act_as: act_as(TARGET),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await
    else {
        panic!("ENCODE failed");
    };
    let ResponseBody::EntityCreate(priya) = svc
        .call(RequestBody::EntityCreate(EntityCreateRequest {
            // Person is the first entity type this fresh store declares.
            entity_type_id: 1,
            canonical_name: "priya".into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: act_as(TARGET),
        }))
        .await
    else {
        panic!("ENTITY_CREATE failed");
    };
    let (subject, evidence) = (priya.entity_id, memory.memory_id);

    svc.claim(subject, evidence, "role", "engineer").await;
    svc.claim(subject, evidence, "role", "manager").await;
    assert_eq!(
        svc.current(subject, "role").await,
        ["manager"],
        "the later role supersedes the earlier one"
    );
    svc.claim(subject, evidence, "hobby", "chess").await;
    svc.claim(subject, evidence, "hobby", "go").await;
    assert_eq!(
        svc.current(subject, "hobby").await,
        ["chess", "go"],
        "a multi-valued predicate keeps every claim"
    );
    let refused = svc.call(claim(subject, evidence, "pet", "cat")).await;
    assert_eq!(
        error_code(&refused),
        ErrorCodeWire::InvalidArgument as u16,
        "a predicate the space schema does not declare is refused: {refused:?}"
    );
    assert!(svc.current(subject, "pet").await.is_empty());

    let records_before = schema_records(data_dir.path());
    let changed = declares.replace("volatile: true", "volatile: false");
    let (key, upload) = upload_request(TARGET, *uuid::Uuid::now_v7().as_bytes(), &changed, false);
    let ResponseBody::Error(conflict) = svc.call_keyed((key, upload)).await else {
        panic!("a conflicting additive redeclaration was accepted");
    };
    assert_eq!(conflict.code, ErrorCodeWire::InvalidArgument);
    assert!(conflict.message.contains("schema conflict"), "{conflict:?}");

    let replace = RequestBody::SchemaReplace(SchemaReplaceRequest {
        schema_document: LIKES.into(),
        force_drop_existing: true,
        act_as: act_as(TARGET),
        scope: SchemaScope::Space,
    });
    let ResponseBody::Error(conflict) = svc.call(replace).await else {
        panic!("a replacement removed vocabulary with referencing rows");
    };
    assert_eq!(conflict.code, ErrorCodeWire::IdempotencyConflict);
    assert!(
        conflict.message.contains("referencing rows"),
        "{conflict:?}"
    );
    assert_eq!(schema_records(data_dir.path()), records_before);
    assert_eq!(svc.get(TARGET).await.unwrap().schema_version, 1);
    assert_eq!(svc.current(subject, "role").await, ["manager"]);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_caller_declares_and_validates_at_space_scope_only() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;

    let at_namespace = RequestBody::SchemaUpload(SchemaUploadRequest {
        schema_document: ROLES.into(),
        dry_run: false,
        act_as: act_as(TARGET),
        scope: SchemaScope::Namespace,
    });
    assert_eq!(
        error_code(&svc.call(at_namespace).await),
        ErrorCodeWire::InvalidArgument as u16,
        "scope=namespace is refused for a space caller"
    );

    let validate = |scope| {
        RequestBody::SchemaValidate(SchemaValidateRequest {
            schema_document: LIKES.into(),
            act_as: act_as(TARGET),
            scope,
        })
    };
    assert_eq!(
        error_code(&svc.call(validate(Some(SchemaScope::Namespace))).await),
        ErrorCodeWire::InvalidArgument as u16,
        "validating at scope=namespace is refused for a space caller"
    );
    let would_be = |body: ResponseBody| match body {
        ResponseBody::SchemaValidate(response) => {
            assert!(response.validation_errors.is_empty(), "{response:?}");
            response.would_be_version
        }
        other => panic!("SCHEMA_VALIDATE failed: {other:?}"),
    };
    assert_eq!(
        would_be(svc.call(validate(Some(SchemaScope::Space))).await),
        1
    );
    svc.upload(TARGET, *uuid::Uuid::now_v7().as_bytes(), ROLES, false)
        .await;
    assert_eq!(
        would_be(svc.call(validate(None)).await),
        2,
        "omitted scope validates against the space's next version"
    );
    assert_eq!(
        schema_records(data_dir.path()),
        1,
        "validate writes nothing"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_override_survives_restart_and_dies_with_its_space() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;
    svc.create_space(SIBLING).await;
    server.stop().await;

    // Populate the namespace's schema version table before starting the server.
    let base = format!("namespace {NAMESPACE}\ndefine entity_type Department {{}}");
    let document = brain_protocol::schema::parse_schema(&base).unwrap();
    let validated = brain_protocol::schema::validate(&document).unwrap();
    let control = support_derived::control_store(data_dir.path(), NAMESPACE, None);
    {
        let store = brain_metadata::MetadataDb::open(control).unwrap();
        let txn = store.write_txn().unwrap();
        brain_metadata::schema::store::schema_upload(
            &txn,
            &validated,
            brain_metadata::tables::scope::SPACE_BASE,
            1,
        )
        .unwrap();
        txn.commit().unwrap();
    }

    let dependent_document = format!(
        "namespace {NAMESPACE}\ndefine relation_type department_subunit_of {{\nfrom: Department\nto: Department\ncardinality: many-to-one\n}}"
    );
    let against_department = |space| {
        RequestBody::SchemaValidate(SchemaValidateRequest {
            schema_document: dependent_document.clone(),
            act_as: act_as(space),
            scope: None,
        })
    };
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = Client::connect(&server).await;
    for space in [TARGET, SIBLING] {
        let read = svc.get(space).await.unwrap();
        assert!(read.schema_document.contains("Department"), "{read:?}");
        let ResponseBody::SchemaValidate(validation) = svc.call(against_department(space)).await
        else {
            panic!("validate did not answer");
        };
        assert!(validation.validation_errors.is_empty(), "{validation:?}");
        assert_eq!(validation.would_be_version, 1);
    }
    let override_result = svc
        .call(RequestBody::SchemaReplace(SchemaReplaceRequest {
            schema_document: ROLES.into(),
            force_drop_existing: true,
            act_as: act_as(TARGET),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(&override_result, ResponseBody::SchemaReplace(result)
            if result.schema_version == 1 && result.validation_errors.is_empty()),
        "{override_result:?}"
    );
    server.stop().await;

    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = Client::connect(&server).await;
    let read = svc.get(TARGET).await.unwrap();
    assert!(read.schema_document.contains("role"), "{read:?}");
    assert!(!read.schema_document.contains("Department"), "{read:?}");
    let ResponseBody::SchemaValidate(validation) = svc.call(against_department(TARGET)).await
    else {
        panic!("validate did not answer");
    };
    assert!(!validation.validation_errors.is_empty(), "{validation:?}");
    let sibling = svc.get(SIBLING).await.unwrap();
    assert!(
        sibling.schema_document.contains("Department"),
        "{sibling:?}"
    );

    let replaced = svc
        .call(RequestBody::SchemaReplace(SchemaReplaceRequest {
            schema_document: LIKES.into(),
            force_drop_existing: true,
            act_as: act_as(TARGET),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(&replaced, ResponseBody::SchemaReplace(result)
        if result.schema_version == 2 && result.validation_errors.is_empty()),
        "{replaced:?}"
    );
    assert!(svc
        .get(TARGET)
        .await
        .unwrap()
        .schema_document
        .contains("likes"));

    let deleted = svc
        .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
            act_as: act_as(TARGET),
        }))
        .await;
    assert!(
        matches!(deleted, ResponseBody::SpaceDelete(_)),
        "{deleted:?}"
    );
    assert_eq!(
        svc.get(TARGET).await.unwrap_err(),
        ErrorCodeWire::InvalidArgument as u16
    );
    svc.create_space(TARGET).await;
    let read = svc.get(TARGET).await.unwrap();
    assert!(read.schema_document.contains("Department"), "{read:?}");
    assert!(!read.schema_document.contains("likes"), "{read:?}");
    let request_id = *uuid::Uuid::now_v7().as_bytes();
    assert_eq!(
        svc.upload(TARGET, request_id, &dependent_document, false)
            .await,
        1
    );
    let read = svc.get(TARGET).await.unwrap();
    assert!(
        read.schema_document.contains("department_subunit_of"),
        "{read:?}"
    );
    assert!(read.schema_document.contains("Department"), "{read:?}");
    let replaced = svc
        .call(RequestBody::SchemaReplace(SchemaReplaceRequest {
            schema_document: LIKES.into(),
            force_drop_existing: true,
            act_as: act_as(TARGET),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(&replaced, ResponseBody::SchemaReplace(result)
        if result.schema_version == 2 && result.validation_errors.is_empty()),
        "{replaced:?}"
    );
    let records = schema_records(data_dir.path());
    assert_eq!(
        svc.upload(TARGET, request_id, &dependent_document, false)
            .await,
        1
    );
    assert_eq!(schema_records(data_dir.path()), records);
    assert_eq!(svc.get(TARGET).await.unwrap().schema_version, 2);
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
mod crash {
    use std::path::Path;
    use std::time::{Duration, Instant};

    use super::support_derived::{POLL_DEADLINE, POLL_INTERVAL};
    use super::support_harness::start_with_real_keystore_paused_after_sync;
    use super::*;

    /// The data directory of the child that crashes after one sync.
    const CHILD_ENV: &str = "BRAIN_SPACE_SCHEMA_CHILD";
    const CHILD_TEST: &str = "crash::space_schema_crash_child";
    const MARKER: &str = "space-schema.marker";
    const REQUEST: [u8; 16] = [0x6C; 16];

    struct KillOnDrop(std::process::Child);

    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// The crashing child: boots paused after the first synced space write,
    /// uploads the target's schema, and exits once its record has synced.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn space_schema_crash_child() {
        let Ok(data_dir) = std::env::var(CHILD_ENV) else {
            return;
        };
        let data_dir = Path::new(&data_dir);
        let marker = data_dir.join(MARKER);
        let server = start_with_real_keystore_paused_after_sync(data_dir, &marker).await;
        let mut svc = Client::connect(&server).await;
        tokio::spawn(async move {
            svc.call_keyed(upload_request(TARGET, REQUEST, ROLES, false))
                .await;
        });
        let started = Instant::now();
        while !marker.is_file() {
            assert!(started.elapsed() < POLL_DEADLINE, "no schema record synced");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        std::process::exit(0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_schema_record_synced_before_a_crash_replays_once() {
        let data_dir = tempfile::tempdir().expect("isolated data directory");
        {
            let server = start_with_real_keystore(data_dir.path()).await;
            Client::connect(&server).await.create_space(TARGET).await;
            server.stop().await;
        }

        let marker = data_dir.path().join(MARKER);
        let mut child = KillOnDrop(
            std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", CHILD_TEST, "--nocapture"])
                .env(CHILD_ENV, data_dir.path())
                .spawn()
                .expect("start crashing child"),
        );
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.0.try_wait().expect("poll child") {
                break status;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE * 2,
                "the child never synced its schema record"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        };
        assert!(status.success(), "the child exited with {status}");
        assert!(marker.is_file(), "the child stopped after a synced write");
        assert_eq!(schema_records(data_dir.path()), 1);

        let server = start_with_real_keystore(data_dir.path()).await;
        let mut svc = Client::connect(&server).await;
        let read = svc.get(TARGET).await.expect("replay declared the schema");
        assert_eq!(read.schema_version, 1);
        assert!(
            read.schema_document.contains("role"),
            "{}",
            read.schema_document
        );
        assert_eq!(
            svc.next_version(TARGET).await,
            2,
            "replay applied the synced change"
        );
        assert_eq!(
            svc.upload(TARGET, REQUEST, ROLES, false).await,
            1,
            "the replayed change answers its repeat"
        );
        assert_eq!(
            schema_records(data_dir.path()),
            1,
            "nothing is written twice"
        );
        server.stop().await;
    }
}
