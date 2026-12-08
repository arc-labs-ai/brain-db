use super::*;
use brain_core::{SpaceId, StatementKind};
use brain_storage::NamespaceUuid;

use crate::schema::predicate::predicate_intern_or_get;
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
        commit_space_schema(self.db.write_txn().unwrap(), request, Lsn(lsn))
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

    fn facts(&self, predicate: PredicateId) -> PredicateFacts {
        space_predicate_facts(&self.db.read_txn().unwrap(), self.scope, predicate).unwrap()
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

    let check_txn = fx.db.write_txn().unwrap();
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
    let check_txn = fx.db.write_txn().unwrap();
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
fn predicate_facts_come_from_the_overlay() {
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

    let role_facts = fx.facts(role);
    assert_eq!(role_facts.cardinality, Cardinality::ManyToOne);
    assert!(role_facts.volatile);
    assert!(role_facts.single_valued());
    let born_facts = fx.facts(born);
    assert!(born_facts.single_valued());
    assert!(!born_facts.volatile);

    let wtxn = fx.db.write_txn().unwrap();
    assert_eq!(
        space_predicate_facts_in(&wtxn, fx.scope, role).unwrap(),
        role_facts
    );
    drop(wtxn);

    let other_space = RowScope::new(fx.namespace, SpaceId::new());
    let rtxn = fx.db.read_txn().unwrap();
    assert!(!space_predicate_facts(&rtxn, other_space, role)
        .unwrap()
        .single_valued());
    drop(rtxn);

    let drop = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:role")],
    };
    fx.commit(&fx.request(2, drop, 2), 11).unwrap();
    assert!(!fx.facts(role).single_valued());
    assert!(fx.facts(born).single_valued());
}

#[test]
fn undeclared_predicates_stay_multi_valued() {
    let fx = fixture();
    let hobby = fx.intern("org:hobby");
    assert_eq!(
        fx.facts(hobby),
        PredicateFacts {
            cardinality: Cardinality::OneToMany,
            volatile: false
        }
    );
    let declared = decls(
        &[],
        vec![predicate("org:role", PredicateCardinality::Single, true)],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(declared), 1), 10)
        .unwrap();
    let facts = fx.facts(hobby);
    assert!(!facts.single_valued());
    assert!(!facts.volatile);
    assert!(matches!(
        space_predicate_facts(
            &fx.db.read_txn().unwrap(),
            fx.scope,
            PredicateId::from(u32::MAX)
        ),
        Err(SpaceSchemaError::UnknownPredicate(_))
    ));
}

/// A store no schema request has reached reads no schema, no receipt, and
/// the registry's facts for every predicate.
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
    assert!(!space_predicate_facts(&rtxn, scope, role)
        .unwrap()
        .single_valued());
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
