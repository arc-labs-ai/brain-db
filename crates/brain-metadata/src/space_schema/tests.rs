use super::*;
use crate::tables::statement::OpenStatementRows;
use brain_core::{SpaceId, StatementKind};
use brain_storage::NamespaceUuid;

use crate::schema::predicate::predicate_intern_or_get;
use crate::tables::schema_version::VALIDATOR_VERSION;
use crate::tables::scope::DeclScope;

const T0: u64 = 1_700_000_000_000_000_000;

struct Fixture {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    scope: RowScope,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let wtxn = db.write_txn().unwrap();
    materialize_space_schema_tables(&wtxn).unwrap();
    wtxn.commit().unwrap();
    Fixture {
        _dir: dir,
        db,
        identity,
        namespace,
        scope: RowScope::new(namespace, space),
    }
}

fn name(qualified: &str) -> QualifiedName {
    QualifiedName::new(qualified).unwrap()
}

fn predicate(qualified: &str, cardinality: PredicateCardinality, volatile: bool) -> PredicateDecl {
    PredicateDecl::new(name(qualified), cardinality, volatile, None).unwrap()
}

fn decls(entity_types: &[&str], predicates: Vec<PredicateDecl>) -> SpaceSchemaDecls {
    SpaceSchemaDecls::new(
        entity_types
            .iter()
            .map(|qualified| name(qualified))
            .collect(),
        predicates,
        Vec::new(),
    )
    .unwrap()
}

impl Fixture {
    fn request(&self, id: u8, mode: SpaceSchemaMode, version: u32) -> SpaceSchemaRequest {
        self.request_with_digest(id, [id; 32], mode, version)
    }

    fn request_with_digest(
        &self,
        id: u8,
        digest: [u8; 32],
        mode: SpaceSchemaMode,
        version: u32,
    ) -> SpaceSchemaRequest {
        let origin = SpaceSchemaOrigin {
            identity: self.identity,
            namespace: self.namespace,
            request_id: RequestId::from([id; 16]),
            request_digest: digest,
            at_unix_nanos: T0,
        };
        SpaceSchemaRequest::new(origin, mode, version).unwrap()
    }

    fn commit(
        &self,
        request: &SpaceSchemaRequest,
        lsn: u64,
    ) -> Result<SpaceSchemaOutcome, SpaceSchemaError> {
        commit_space_schema(self.db.statement_write_txn().unwrap(), request, Lsn(lsn))
    }

    fn active(&self) -> Option<ActiveSpaceSchema> {
        read_space_schema(&self.db.read_txn().unwrap(), self.scope).unwrap()
    }

    fn intern(&self, qualified: &str) -> PredicateId {
        let (namespace, local) = qualified.split_once(':').unwrap();
        let wtxn = self.db.write_txn().unwrap();
        let id = predicate_intern_or_get(
            &wtxn,
            DeclScope::space(namespace, self.scope.space_id_bytes),
            local,
            1,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// `predicate` as the truth ladder weighs it in `scope`.
    fn declared_in(&self, scope: RowScope, predicate: PredicateId) -> Predicate {
        let wtxn = self.db.write_txn().unwrap();
        let row = wtxn
            .open_table(PREDICATES_TABLE)
            .unwrap()
            .get(&predicate.raw())
            .unwrap()
            .unwrap()
            .value()
            .to_predicate();
        space_declared_predicate(&wtxn, scope, row).unwrap()
    }

    fn declared(&self, predicate: PredicateId) -> Predicate {
        self.declared_in(self.scope, predicate)
    }

    fn rule_in(&self, scope: RowScope, qname: &str) -> SpacePredicateRule {
        space_predicate_rule(&self.db.write_txn().unwrap(), scope, qname).unwrap()
    }

    fn admits_in(&self, scope: RowScope, qname: &str) -> bool {
        self.rule_in(scope, qname) != SpacePredicateRule::Undeclared
    }
}

fn names(decls: &SpaceSchemaDecls) -> Vec<String> {
    decls
        .entity_types()
        .map(ToString::to_string)
        .chain(decls.predicates().map(|decl| decl.name().to_string()))
        .collect()
}

#[test]
fn merge_replace_and_drop_version_the_space_schema() {
    let fx = fixture();
    let role = predicate("org:role", PredicateCardinality::Single, true);
    let skill = predicate("org:skill", PredicateCardinality::Multi, false);
    let first = fx.request(
        1,
        SpaceSchemaMode::Merge(decls(&["org:person"], vec![role])),
        1,
    );
    assert_eq!(
        fx.commit(&first, 10).unwrap(),
        SpaceSchemaOutcome::Applied { version: 1 }
    );
    let second = fx.request(
        2,
        SpaceSchemaMode::Merge(decls(&["org:team"], vec![skill])),
        2,
    );
    assert_eq!(
        fx.commit(&second, 11).unwrap(),
        SpaceSchemaOutcome::Applied { version: 2 }
    );
    let merged = fx.active().unwrap();
    assert_eq!(merged.version(), 2);
    assert_eq!(
        names(merged.decls()),
        ["org:person", "org:team", "org:role", "org:skill"]
    );

    let replaced = predicate("org:level", PredicateCardinality::Single, false);
    let third = fx.request(3, SpaceSchemaMode::Replace(decls(&[], vec![replaced])), 3);
    assert_eq!(
        fx.commit(&third, 12).unwrap(),
        SpaceSchemaOutcome::Applied { version: 3 }
    );
    assert_eq!(names(fx.active().unwrap().decls()), ["org:level"]);

    let drop = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:level")],
    };
    assert_eq!(
        fx.commit(&fx.request(4, drop, 4), 13).unwrap(),
        SpaceSchemaOutcome::Applied { version: 4 }
    );
    let dropped = fx.active().unwrap();
    assert_eq!(dropped.version(), 4);
    assert!(dropped.decls().is_empty());

    let missing = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:level")],
    };
    assert!(matches!(
        fx.commit(&fx.request(5, missing, 5), 14),
        Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::NotDeclared(n))) if n == "org:level"
    ));
    let stale = fx.request(6, SpaceSchemaMode::Merge(decls(&["org:x"], vec![])), 4);
    assert!(matches!(
        fx.commit(&stale, 15),
        Err(SpaceSchemaError::Refused(
            SpaceSchemaRefusal::VersionMismatch {
                expected: 4,
                next: 5
            }
        ))
    ));
    assert_eq!(fx.active().unwrap().version(), 4);
}

#[test]
fn a_repeat_is_exact_and_changes_nothing() {
    let fx = fixture();
    let mode = SpaceSchemaMode::Merge(decls(&["org:person"], vec![]));
    let request = fx.request(1, mode, 1);
    assert_eq!(
        fx.commit(&request, 10).unwrap(),
        SpaceSchemaOutcome::Applied { version: 1 }
    );
    let before = fx.active().unwrap();

    let check_txn = fx.db.statement_write_txn().unwrap();
    assert_eq!(
        check_space_schema(&check_txn, &request).unwrap(),
        SpaceSchemaOutcome::ExactRepeat { version: 1 }
    );
    drop(check_txn);
    assert_eq!(
        fx.commit(&request, 11).unwrap(),
        SpaceSchemaOutcome::ExactRepeat { version: 1 }
    );
    assert_eq!(fx.active().unwrap(), before);

    let rtxn = fx.db.read_txn().unwrap();
    let receipt =
        read_space_schema_receipt(&rtxn, fx.identity, fx.namespace, request.origin.request_id)
            .unwrap()
            .unwrap();
    assert_eq!(receipt.version(), 1);
    assert_eq!(receipt.lsn(), Lsn(10));
    assert_eq!(receipt.mode(), SpaceSchemaModeKind::Merge);
    assert_eq!(receipt.request_digest(), [1; 32]);
}

#[test]
fn a_conflicting_repeat_is_corruption() {
    let fx = fixture();
    let request = fx.request(1, SpaceSchemaMode::Merge(decls(&["org:person"], vec![])), 1);
    fx.commit(&request, 10).unwrap();

    let other_digest = fx.request_with_digest(
        1,
        [9; 32],
        SpaceSchemaMode::Merge(decls(&["org:person"], vec![])),
        1,
    );
    assert!(matches!(
        fx.commit(&other_digest, 11),
        Err(SpaceSchemaError::Corruption(
            SpaceSchemaCorruption::ConflictingRepeat
        ))
    ));
    let other_mode = fx.request(
        1,
        SpaceSchemaMode::Replace(decls(&["org:person"], vec![])),
        1,
    );
    let check_txn = fx.db.statement_write_txn().unwrap();
    assert!(matches!(
        check_space_schema(&check_txn, &other_mode),
        Err(SpaceSchemaError::Corruption(
            SpaceSchemaCorruption::ConflictingRepeat
        ))
    ));
    drop(check_txn);
    assert_eq!(fx.active().unwrap().version(), 1);
}

#[test]
fn bounds_refuse() {
    let fx = fixture();
    let many = |prefix: &str, n: usize| -> Vec<QualifiedName> {
        (0..n).map(|i| name(&format!("org:{prefix}{i}"))).collect()
    };
    let too_many = SpaceSchemaDecls::new(many("t", MAX_SPACE_ENTITY_TYPES + 1), vec![], vec![]);
    assert_eq!(
        too_many,
        Err(SpaceSchemaInvalid::TooMany {
            kind: "entity types",
            limit: MAX_SPACE_ENTITY_TYPES
        })
    );

    let full = SpaceSchemaDecls::new(many("t", MAX_SPACE_ENTITY_TYPES), vec![], vec![]).unwrap();
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(full), 1), 10)
        .unwrap();
    let one_more = fx.request(2, SpaceSchemaMode::Merge(decls(&["org:extra"], vec![])), 2);
    assert!(matches!(
        fx.commit(&one_more, 11),
        Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::TooMany {
            kind: "entity types",
            limit: MAX_SPACE_ENTITY_TYPES
        }))
    ));
    assert_eq!(fx.active().unwrap().version(), 1);

    let origin = *fx
        .request(3, SpaceSchemaMode::Replace(decls(&[], vec![])), 1)
        .origin();
    let drop_none = SpaceSchemaMode::Drop {
        qualified_names: vec![],
    };
    assert_eq!(
        SpaceSchemaRequest::new(origin, drop_none, 2),
        Err(SpaceSchemaInvalid::DropNames)
    );
    assert_eq!(
        SpaceSchemaRequest::new(origin, SpaceSchemaMode::Merge(decls(&[], vec![])), 2),
        Err(SpaceSchemaInvalid::EmptyMerge)
    );
    assert!(matches!(
        QualifiedName::new("brain:person"),
        Err(SpaceSchemaInvalid::ReservedNamespace(_))
    ));
    assert!(matches!(
        PredicateDecl::new(
            name("org:role"),
            PredicateCardinality::Single,
            false,
            Some(StatementKind::Custom(9))
        ),
        Err(SpaceSchemaInvalid::CustomKind(9))
    ));
    let dangling = SpaceSchemaDecls::new(
        vec![],
        vec![],
        vec![RelationTypeDecl::new(name("org:reports_to"), Some("org:person"), None).unwrap()],
    )
    .unwrap();
    assert!(matches!(
        fx.commit(&fx.request(4, SpaceSchemaMode::Merge(dangling), 2), 12),
        Err(SpaceSchemaError::Refused(
            SpaceSchemaRefusal::UndeclaredEndpoint { .. }
        ))
    ));
}

#[test]
fn declared_predicates_take_the_overlay() {
    let fx = fixture();
    let role = fx.intern("org:role");
    let born = fx.intern("org:born_in");
    let declared = decls(
        &[],
        vec![
            PredicateDecl::new(
                name("org:role"),
                PredicateCardinality::Single,
                true,
                Some(StatementKind::Attribute),
            )
            .unwrap(),
            predicate("org:born_in", PredicateCardinality::Single, false),
        ],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(declared), 1), 10)
        .unwrap();

    let role_row = fx.declared(role);
    assert!(role_row.is_stateful);
    assert!(role_row.volatile);
    let born_row = fx.declared(born);
    assert!(born_row.is_stateful);
    assert!(!born_row.volatile);

    let other_space = RowScope::new(fx.namespace, SpaceId::new());
    assert!(!fx.declared_in(other_space, role).is_stateful);
    let base = RowScope::new(fx.namespace, SpaceId::NIL);
    assert!(!fx.declared_in(base, role).is_stateful);

    let drop = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:role")],
    };
    fx.commit(&fx.request(2, drop, 2), 11).unwrap();
    let role_row = fx.declared(role);
    assert!(!role_row.is_stateful);
    assert!(!role_row.volatile);
    assert!(fx.declared(born).is_stateful);
}

#[test]
fn undeclared_predicates_stay_multi_valued() {
    let fx = fixture();
    let hobby = fx.intern("org:hobby");
    let row = fx.declared(hobby);
    assert!(!row.is_stateful);
    assert!(!row.volatile);
    let declared = decls(
        &[],
        vec![predicate("org:role", PredicateCardinality::Single, true)],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(declared), 1), 10)
        .unwrap();
    let row = fx.declared(hobby);
    assert!(!row.is_stateful);
    assert!(!row.volatile);
}

/// A space without a schema, and a namespace base, admit every predicate; a
/// space with one admits only what it declares, even once every declaration
/// is dropped.
#[test]
fn a_space_schema_admits_only_declared_predicates() {
    let fx = fixture();
    let base = RowScope::new(fx.namespace, SpaceId::NIL);
    assert!(fx.admits_in(fx.scope, "org:hobby"));
    let declared = decls(
        &[],
        vec![predicate("org:role", PredicateCardinality::Single, true)],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(declared), 1), 10)
        .unwrap();
    assert!(fx.admits_in(fx.scope, "org:role"));
    assert!(!fx.admits_in(fx.scope, "org:hobby"));
    assert!(fx.admits_in(base, "org:hobby"));
    assert!(fx.admits_in(RowScope::new(fx.namespace, SpaceId::new()), "org:hobby"));

    let drop = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:role")],
    };
    fx.commit(&fx.request(2, drop, 2), 11).unwrap();
    assert!(!fx.admits_in(fx.scope, "org:role"));
}

/// A declared predicate's rule carries the kind it declares, and a space
/// without a schema and a namespace base are open.
#[test]
fn a_space_schema_rule_carries_the_declared_kind() {
    let fx = fixture();
    let base = RowScope::new(fx.namespace, SpaceId::NIL);
    assert_eq!(fx.rule_in(fx.scope, "org:role"), SpacePredicateRule::Open);
    let role = PredicateDecl::new(
        name("org:role"),
        PredicateCardinality::Single,
        false,
        Some(StatementKind::Attribute),
    )
    .unwrap();
    let declared = decls(
        &[],
        vec![
            role,
            predicate("org:hobby", PredicateCardinality::Multi, false),
        ],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(declared), 1), 10)
        .unwrap();
    assert_eq!(
        fx.rule_in(fx.scope, "org:role"),
        SpacePredicateRule::Declared {
            kind: Some(StatementKind::Attribute)
        }
    );
    assert_eq!(
        fx.rule_in(fx.scope, "org:hobby"),
        SpacePredicateRule::Declared { kind: None }
    );
    assert_eq!(
        fx.rule_in(fx.scope, "org:title"),
        SpacePredicateRule::Undeclared
    );
    assert_eq!(fx.rule_in(base, "org:title"), SpacePredicateRule::Open);
}

/// A store no schema request has reached reads no schema, no receipt, and
/// the registry's row for every predicate, and admits every predicate.
#[test]
fn a_fresh_store_reads_no_schema() {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let identity =
        SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
    let scope = RowScope::new(namespace, space);
    let wtxn = db.write_txn().unwrap();
    let role = predicate_intern_or_get(
        &wtxn,
        DeclScope::space("org", scope.space_id_bytes),
        "role",
        1,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    assert_eq!(read_space_schema(&rtxn, scope).unwrap(), None);
    assert!(
        read_space_schema_receipt(&rtxn, identity, namespace, RequestId::from([1; 16]))
            .unwrap()
            .is_none()
    );
    drop(rtxn);
    let wtxn = db.write_txn().unwrap();
    let row = wtxn
        .open_table(PREDICATES_TABLE)
        .unwrap()
        .get(&role.raw())
        .unwrap()
        .unwrap()
        .value()
        .to_predicate();
    assert!(
        !space_declared_predicate(&wtxn, scope, row)
            .unwrap()
            .is_stateful
    );
    assert_eq!(
        space_predicate_rule(&wtxn, scope, "org:role").unwrap(),
        SpacePredicateRule::Open
    );
}

impl Fixture {
    /// A request of `identity`'s space, a sibling of the fixture's space in
    /// the same namespace.
    fn request_in(
        &self,
        identity: SpaceIdentity,
        id: u8,
        mode: SpaceSchemaMode,
        version: u32,
    ) -> SpaceSchemaRequest {
        let origin = SpaceSchemaOrigin {
            identity,
            namespace: self.namespace,
            request_id: RequestId::from([id; 16]),
            request_digest: [id.wrapping_add(100); 32],
            at_unix_nanos: T0,
        };
        SpaceSchemaRequest::new(origin, mode, version).unwrap()
    }

    fn sibling(&self) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap()
    }
}

/// Two spaces of one namespace may use the same request id: each answers
/// from its own receipt.
#[test]
fn a_request_id_is_scoped_to_its_space() {
    let fx = fixture();
    let sibling = fx.sibling();
    let mine = fx.request(1, SpaceSchemaMode::Merge(decls(&["org:person"], vec![])), 1);
    let theirs = fx.request_in(
        sibling,
        1,
        SpaceSchemaMode::Replace(decls(&["org:team"], vec![])),
        1,
    );
    fx.commit(&mine, 10).unwrap();
    assert_eq!(
        fx.commit(&theirs, 11).unwrap(),
        SpaceSchemaOutcome::Applied { version: 1 }
    );

    let rtxn = fx.db.read_txn().unwrap();
    let request_id = RequestId::from([1; 16]);
    let own = read_space_schema_receipt(&rtxn, fx.identity, fx.namespace, request_id)
        .unwrap()
        .unwrap();
    assert_eq!(own.mode(), SpaceSchemaModeKind::Merge);
    let other = read_space_schema_receipt(&rtxn, sibling, fx.namespace, request_id)
        .unwrap()
        .unwrap();
    assert_eq!(other.mode(), SpaceSchemaModeKind::Replace);
    assert_eq!(other.lsn(), Lsn(11));
}

/// A request travels through its WAL record unchanged, and replaying the
/// record of a committed request is an exact repeat.
#[test]
fn replay_repeat_exact() {
    use brain_storage::wal::payload::SpaceSchemaPayload;

    let fx = fixture();
    let relation = RelationTypeDecl::new(name("org:reports_to"), Some("org:person"), None).unwrap();
    let declared = SpaceSchemaDecls::new(
        vec![name("org:person")],
        vec![
            PredicateDecl::new(
                name("org:role"),
                PredicateCardinality::Single,
                true,
                Some(StatementKind::Attribute),
            )
            .unwrap(),
            predicate("org:skill", PredicateCardinality::Multi, false),
        ],
        vec![relation],
    )
    .unwrap();
    let requests = [
        fx.request(1, SpaceSchemaMode::Merge(declared.clone()), 1),
        fx.request(2, SpaceSchemaMode::Replace(declared), 2),
        fx.request(
            3,
            SpaceSchemaMode::Drop {
                qualified_names: vec![name("org:skill"), name("org:role")],
            },
            3,
        ),
    ];
    for (lsn, request) in (10..).zip(&requests) {
        let record = request.to_record().unwrap();
        let replayed =
            SpaceSchemaRequest::from_record(&SpaceSchemaPayload::decode(&record.encode()).unwrap())
                .unwrap();
        assert_eq!(&replayed, request);
        let applied = fx.commit(request, lsn).unwrap();
        assert_eq!(
            fx.commit(&replayed, lsn).unwrap(),
            SpaceSchemaOutcome::ExactRepeat {
                version: match applied {
                    SpaceSchemaOutcome::Applied { version } => version,
                    SpaceSchemaOutcome::ExactRepeat { .. } => unreachable!(),
                }
            }
        );
    }
    assert_eq!(fx.active().unwrap().version(), 3);

    let record = requests[0].to_record().unwrap();
    let rebuilt = |body: Vec<u8>| {
        SpaceSchemaPayload::new(
            record.identity(),
            record.local_namespace(),
            record.request_id(),
            record.at_unix_nanos(),
            body,
        )
        .unwrap()
    };
    let mut newer = record.body().to_vec();
    newer[33..37].copy_from_slice(&(VALIDATOR_VERSION + 1).to_be_bytes());
    assert!(matches!(
        SpaceSchemaRequest::from_record(&rebuilt(newer)),
        Err(SpaceSchemaBodyError::Validator(v)) if v == VALIDATOR_VERSION + 1
    ));
    let mut trailing = record.body().to_vec();
    trailing.push(0);
    assert!(matches!(
        SpaceSchemaRequest::from_record(&rebuilt(trailing)),
        Err(SpaceSchemaBodyError::Malformed)
    ));
    let mut zero_version = record.body().to_vec();
    zero_version[37..41].copy_from_slice(&0u32.to_be_bytes());
    assert!(matches!(
        SpaceSchemaRequest::from_record(&rebuilt(zero_version)),
        Err(SpaceSchemaBodyError::Invalid(
            SpaceSchemaInvalid::ZeroVersion
        ))
    ));
}

impl Fixture {
    /// Stores one statement of `scope` under `predicate` with the indexes the
    /// schema sweep walks, and returns its id.
    fn seed_statement(&self, scope: RowScope, predicate: PredicateId) -> [u8; 16] {
        use brain_core::{
            EntityId, EvidenceRef, ExtractorId, Polarity, Statement, StatementId, StatementObject,
            StatementValue, SubjectRef, TrustTier, WriterChannel,
        };
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            predicate,
            StatementObject::Value(StatementValue::Text("x".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::Inline(Box::default()),
            ExtractorId::from(0),
            T0,
            1,
        );
        let row = crate::tables::statement::metadata_from_statement(&statement, scope);
        let id = row.statement_id_bytes;
        let wtxn = self.db.statement_write_txn().unwrap();
        wtxn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&id, &row)
            .unwrap();
        wtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)
            .unwrap()
            .insert(
                &(
                    scope.namespace_id,
                    scope.space_id_bytes,
                    row.predicate_id,
                    id,
                ),
                &(),
            )
            .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn outside(&self, id: [u8; 16]) -> bool {
        let rtxn = self.db.read_txn().unwrap();
        let row = rtxn
            .open_statement_rows()
            .unwrap()
            .get(&id)
            .unwrap()
            .unwrap()
            .value();
        row.has_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA)
    }
}

/// A schema change marks the space's statements under its namespaces'
/// undeclared predicates, clears the mark once their predicate is declared,
/// and leaves other namespaces and other spaces alone.
#[test]
fn drop_flags_outside_statements() {
    let fx = fixture();
    let role = fx.intern("org:role");
    let hobby = fx.intern("org:hobby");
    let other = fx.intern("misc:note");
    let role_row = fx.seed_statement(fx.scope, role);
    let hobby_row = fx.seed_statement(fx.scope, hobby);
    let other_row = fx.seed_statement(fx.scope, other);
    let sibling_scope = RowScope::new(fx.namespace, fx.sibling().space());
    let sibling_row = fx.seed_statement(sibling_scope, hobby);

    let declared = decls(
        &[],
        vec![predicate("org:role", PredicateCardinality::Single, true)],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(declared), 1), 10)
        .unwrap();
    assert!(!fx.outside(role_row));
    assert!(fx.outside(hobby_row));
    assert!(!fx.outside(other_row));
    assert!(!fx.outside(sibling_row));

    let drop = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:role")],
    };
    fx.commit(&fx.request(2, drop, 2), 11).unwrap();
    assert!(fx.outside(role_row));
    assert!(fx.outside(hobby_row));

    let adopt = decls(
        &[],
        vec![predicate("org:hobby", PredicateCardinality::Multi, false)],
    );
    fx.commit(&fx.request(3, SpaceSchemaMode::Merge(adopt), 3), 12)
        .unwrap();
    assert!(fx.outside(role_row));
    assert!(!fx.outside(hobby_row));
    assert!(!fx.outside(other_row));
    assert!(!fx.outside(sibling_row));
}
