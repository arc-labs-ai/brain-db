use super::*;
use crate::tables::space::SpaceMetadata;
use crate::tables::statement::{OpenStatementRows, STATEMENTS_BY_PREDICATE_ID_TABLE};
use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{SpaceId, StatementKind};
use brain_protocol::schema::{parse_schema, validator::ValidationErrorCode};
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
    fixture_in(NamespaceUuid::allocate())
}

fn fixture_in(namespace_uuid: NamespaceUuid) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let namespace = NamespaceId::from(7);
    let space = SpaceId::new();
    let identity = SpaceIdentity::new(namespace_uuid, space, uuid::Uuid::now_v7()).unwrap();
    let scope = RowScope::new(namespace, space);
    let system = system_declarations().unwrap();
    let baseline = system.baseline().initial(identity).unwrap();
    let wtxn = db.write_txn().unwrap();
    materialize_space_schema_tables(&wtxn).unwrap();
    let mut owner = [0; 64];
    owner[..16].copy_from_slice(identity.namespace().as_bytes());
    owner[16..32].copy_from_slice(identity.space().0.as_bytes());
    owner[32..48].copy_from_slice(identity.generation().as_bytes());
    wtxn.open_table(OWNER_TABLE)
        .unwrap()
        .insert(OWNER_KEY, owner.as_slice())
        .unwrap();
    wtxn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(scope.namespace_id, scope.space_id_bytes),
            SpaceMetadata::new(T0, "org:fixture".into(), None),
        )
        .unwrap();
    wtxn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
        .unwrap()
        .insert(
            (),
            (
                baseline.effective_epoch(),
                *baseline.generation_id().as_bytes(),
            ),
        )
        .unwrap();
    wtxn.commit().unwrap();
    Fixture {
        _dir: dir,
        db,
        identity,
        namespace,
        scope,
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

fn overlay(source: &str) -> SpaceSchemaDecls {
    let schema = parse_schema(source).unwrap();
    let system = system_declarations().unwrap();
    SpaceSchemaDecls::from_schema(
        active::validate_registry_overlay(&schema, system.schema().as_schema()).unwrap(),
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

    fn activation(&self) -> (u64, SchemaGenerationId, Option<SchemaRebuildState>) {
        let txn = self.db.read_txn().unwrap();
        let (epoch, generation) = txn
            .open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
            .unwrap()
            .get(())
            .unwrap()
            .unwrap()
            .value();
        let rebuild = SchemaRebuildState::load_for_owner(&txn, self.identity, self.scope).unwrap();
        (epoch, SchemaGenerationId::from_bytes(generation), rebuild)
    }

    fn intern(&self, qualified: &str) -> PredicateId {
        self.intern_in(self.scope, qualified)
    }

    fn intern_in(&self, scope: RowScope, qualified: &str) -> PredicateId {
        let (namespace, local) = qualified.split_once(':').unwrap();
        let wtxn = self.db.write_txn().unwrap();
        let id = predicate_intern_or_get(
            &wtxn,
            DeclScope::space(namespace, scope.space_id_bytes),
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
fn a_merge_can_override_defaults_and_extend_type_prompts() {
    let fx = fixture();
    let first = overlay(
        r#"
namespace org
define entity_type Medication { gliner_label: "medication" }
define label_group staff { kind: Entity labels: [person: "on-call clinician"] }
"#,
    );
    let second = overlay(
        r#"
namespace org
define entity_type Instrument { gliner_label: "named thing or product" }
"#,
    );
    for (version, declarations) in [(1, first), (2, second)] {
        let request = fx.request(
            version,
            SpaceSchemaMode::Merge(declarations),
            u32::from(version),
        );
        fx.commit(&request, u64::from(version)).unwrap();
    }
    let changed = overlay(
        r#"
namespace org
define label_group staff { kind: Entity labels: [person: "visiting clinician"] }
"#,
    );
    let request = fx.request(3, SpaceSchemaMode::Merge(changed), 3);
    assert!(matches!(
        fx.commit(&request, 3),
        Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::DeclarationConflict { name, .. }))
            if name == "org:staff"
    ));
    let txn = fx.db.read_txn().unwrap();
    let snapshot =
        read_active_schema_snapshot(&txn, fx.identity, fx.scope, SchemaSnapshotLimits::EMBEDDED)
            .unwrap();
    let dsl = snapshot.canonical_dsl();
    assert!(dsl.contains("\"on-call clinician\""));
    assert!(dsl.contains("\"medication\" -> org:Medication"));
    assert!(dsl.contains("\"named thing or product\" -> org:Instrument"));
    assert!(!dsl.contains("\"named person\""));
}

#[test]
fn a_repeat_is_exact_and_changes_nothing() {
    let fx = fixture();
    let mode = SpaceSchemaMode::Merge(overlay("namespace org\ndefine entity_type person {}"));
    let request = fx.request(1, mode.clone(), 1);
    assert_eq!(
        fx.commit(&request, 10).unwrap(),
        SpaceSchemaOutcome::Applied { version: 1 }
    );
    let before = fx.active().unwrap();
    let activation = fx.activation();
    assert_eq!(activation.0, 1);
    assert_eq!(
        activation.2,
        Some(SchemaRebuildState::new(activation.1, SchemaScan::Exhausted).unwrap())
    );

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
    assert_eq!(fx.activation(), activation);

    let identical = fx.request(2, mode, 2);
    assert_eq!(
        fx.commit(&identical, 11).unwrap(),
        SpaceSchemaOutcome::Applied { version: 2 }
    );
    assert_eq!(fx.activation(), activation);

    let rtxn = fx.db.read_txn().unwrap();
    let receipt =
        read_space_schema_receipt(&rtxn, fx.identity, fx.namespace, request.origin.request_id)
            .unwrap()
            .unwrap();
    assert_eq!(receipt.version(), 1);
    assert_eq!(receipt.lsn(), Lsn(10));
    assert_eq!(receipt.mode(), SpaceSchemaModeKind::Merge);
    assert_eq!(receipt.request_digest(), [1; 32]);
    assert_eq!(receipt.effective_epoch(), activation.0);
    assert_eq!(receipt.schema_generation_id(), activation.1);
    let identical_receipt = read_space_schema_receipt(
        &rtxn,
        fx.identity,
        fx.namespace,
        identical.origin().request_id,
    )
    .unwrap()
    .unwrap();
    assert_eq!(identical_receipt.version(), 2);
    assert_eq!(identical_receipt.effective_epoch(), activation.0);
    assert_eq!(identical_receipt.schema_generation_id(), activation.1);
    drop(rtxn);

    let changed = fx.request(
        3,
        SpaceSchemaMode::Merge(overlay("namespace org\ndefine entity_type team {}")),
        3,
    );
    fx.commit(&changed, 12).unwrap();
    let newer = fx.activation();
    assert_eq!(newer.0, 2);
    assert_ne!(newer.1, activation.1);
    assert_eq!(
        fx.commit(&request, 13).unwrap(),
        SpaceSchemaOutcome::ExactRepeat { version: 1 }
    );
    assert_eq!(fx.active().unwrap().version(), 3);
    assert_eq!(fx.activation(), newer);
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
        vec![RelationTypeDecl::new(name("org:managed_by"), Some("org:person"), None).unwrap()],
    )
    .unwrap();
    assert!(matches!(
        fx.commit(&fx.request(4, SpaceSchemaMode::Merge(dangling), 2), 12),
        Err(SpaceSchemaError::Effective(ActiveSchemaError::Validation(issues)))
            if issues.iter().any(|issue| issue.code == ValidationErrorCode::UnresolvedTypeRef)
    ));
}

#[test]
fn declared_predicates_take_the_overlay() {
    let fx = fixture();
    let role = fx.intern("org:role");
    let born = fx.intern("org:born_in");
    let other_space = RowScope::new(fx.namespace, SpaceId::new());
    let other_role = fx.intern_in(other_space, "org:role");
    let base = RowScope::new(fx.namespace, SpaceId::NIL);
    let base_role = fx.intern_in(base, "org:role");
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

    assert!(!fx.declared_in(other_space, other_role).is_stateful);
    assert!(!fx.declared_in(base, base_role).is_stateful);

    let drop = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:role")],
    };
    fx.commit(&fx.request(2, drop, 2), 11).unwrap();
    assert!(!fx.admits_in(fx.scope, "org:role"));
    let role_row = fx.declared(role);
    assert!(role_row.is_stateful);
    assert!(role_row.volatile);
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
    fn sibling(&self) -> SpaceIdentity {
        SpaceIdentity::new(
            self.identity.namespace(),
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
    let sibling = fixture_in(fx.identity.namespace());
    let mine = fx.request(1, SpaceSchemaMode::Merge(decls(&["org:person"], vec![])), 1);
    let theirs = sibling.request_with_digest(
        1,
        [101; 32],
        SpaceSchemaMode::Replace(decls(&["org:team"], vec![])),
        1,
    );
    fx.commit(&mine, 10).unwrap();
    assert_eq!(
        sibling.commit(&theirs, 11).unwrap(),
        SpaceSchemaOutcome::Applied { version: 1 }
    );

    let rtxn = fx.db.read_txn().unwrap();
    let request_id = RequestId::from([1; 16]);
    let own = read_space_schema_receipt(&rtxn, fx.identity, fx.namespace, request_id)
        .unwrap()
        .unwrap();
    assert_eq!(own.mode(), SpaceSchemaModeKind::Merge);
    assert!(
        read_space_schema_receipt(&rtxn, sibling.identity, fx.namespace, request_id)
            .unwrap()
            .is_none()
    );
    let other = read_space_schema_receipt(
        &sibling.db.read_txn().unwrap(),
        sibling.identity,
        sibling.namespace,
        request_id,
    )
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
    let declared = overlay(
        r#"
namespace org

define entity_type person {}
define label_group personnel {
    kind: Entity
    labels: [staff: "staff member" -> person]
}
define relation_type supervises {
    from: person
    to: person
    cardinality: many-to-one
}
define predicate role {
    kind: Attribute
    subject: Entity<person>
    object: Value<text>
    stateful: true
    volatile: true
}
define predicate skill {
    kind: Fact
    subject: Entity<person>
    object: Value<text>
}
"#,
    );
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
    for (index, request) in requests.iter().enumerate() {
        let lsn = Lsn(10 + index as u64);
        let limits = SchemaSnapshotLimits::EMBEDDED;
        let txn = fx.db.statement_write_txn().unwrap();
        let SpaceSchemaPreparation::Ready(prepared) =
            prepare_schema_activation(&txn, request, limits, Lsn(lsn.raw() - 1)).unwrap()
        else {
            panic!("expected a new schema request");
        };
        let record = prepared.record();
        let replayed = SpaceSchemaPayload::decode(&record.encode()).unwrap();
        assert_eq!(
            replayed.activation_record().unwrap(),
            record.activation_record().unwrap()
        );
        let (digest, sealed) = replayed.activation_record().unwrap();
        let snapshot = prepared.activation().snapshot();
        assert_eq!(digest, request.origin().request_digest);
        assert_eq!(sealed.schema_generation_id(), snapshot.generation_id());
        assert_eq!(sealed.effective_epoch(), snapshot.effective_epoch());
        assert_eq!(sealed.rebuild(), None);

        let rebuilt = |body| {
            SpaceSchemaPayload::new(
                record.identity(),
                record.local_namespace(),
                record.request_id(),
                record.at_unix_nanos(),
                body,
            )
            .unwrap()
        };
        let truncated = record.body()[..record.body().len() - 1].to_vec();
        assert!(rebuilt(truncated).activation_record().is_err());
        let mut trailing = record.body().to_vec();
        trailing.push(0);
        assert!(rebuilt(trailing).activation_record().is_err());
        let zero_revision = SchemaActivationRecord::new(
            0,
            sealed.effective_epoch(),
            sealed.schema_generation_id(),
            sealed.overlay().to_vec(),
            sealed.rebuild(),
        )
        .unwrap();
        let invalid = SpaceSchemaPayload::new_activation(
            record.identity(),
            record.local_namespace(),
            record.request_id(),
            record.at_unix_nanos(),
            digest,
            &zero_revision,
        )
        .unwrap();
        assert!(matches!(
            open_activation(&invalid),
            Err(SpaceSchemaError::Invalid(SpaceSchemaInvalid::ZeroVersion))
        ));

        let version = request.expected_version();
        assert_eq!(
            apply_schema_activation(txn, &replayed, lsn, limits).unwrap(),
            SpaceSchemaOutcome::Applied { version }
        );
        let activation = fx.activation();
        assert_eq!(
            (activation.0, activation.1),
            (sealed.effective_epoch(), sealed.schema_generation_id())
        );
        assert_eq!(
            apply_schema_activation(fx.db.statement_write_txn().unwrap(), &replayed, lsn, limits)
                .unwrap(),
            SpaceSchemaOutcome::ExactRepeat { version }
        );
        assert_eq!(fx.activation(), activation);
    }
    let active = fx.active().unwrap();
    assert_eq!(active.version(), 3);
    let (group_name, group) = active.decls().label_groups().next().unwrap();
    assert_eq!(group_name.as_str(), "org:personnel");
    assert_eq!(group.labels.len(), 1);
    assert_eq!(group.labels[0].key, "staff");
    assert_eq!(group.labels[0].prompt, "staff member");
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
        statement_outside_active_schema(&rtxn, &row).unwrap()
    }
}

fn assert_prepare_refused(
    fx: &Fixture,
    request: &SpaceSchemaRequest,
    expected: SpaceSchemaRefusal,
) {
    let activation = fx.activation();
    let active = fx.active().unwrap();
    let txn = fx.db.statement_write_txn().unwrap();
    let err = prepare_schema_activation(&txn, request, SchemaSnapshotLimits::EMBEDDED, Lsn(10))
        .unwrap_err();
    let SpaceSchemaError::Refused(refusal) = err else {
        panic!("expected schema refusal, got {err:?}");
    };
    assert_eq!(refusal, expected);
    txn.commit().unwrap();
    assert_eq!(fx.activation(), activation);
    let after = fx.active().unwrap();
    assert_eq!(after.version(), active.version());
    assert_eq!(after.decls(), active.decls());
}

#[test]
fn prepare_refuses_violating_adoption_before_sealing() {
    let fx = fixture();
    let initial = decls(&["org:person"], vec![]);
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(initial), 1), 10)
        .unwrap();
    let role = fx.intern("org:role");
    let statement = fx.seed_statement(fx.scope, role);
    let upload = overlay(
        r#"
namespace org

define entity_type person {}
define predicate role {
    kind: Attribute
    subject: Entity<person>
    object: Value<text>
    stateful: true
    volatile: true
}
"#,
    );
    assert_prepare_refused(
        &fx,
        &fx.request(2, SpaceSchemaMode::Merge(upload), 2),
        SpaceSchemaRefusal::AdoptionViolated {
            predicate: "org:role".into(),
            statement: statement.into(),
        },
    );
}

#[test]
fn prepare_refuses_removing_vocabulary_in_use_before_sealing() {
    let fx = fixture();
    let role = fx.intern("org:role");
    let initial = decls(
        &[],
        vec![predicate("org:role", PredicateCardinality::Single, true)],
    );
    fx.commit(&fx.request(1, SpaceSchemaMode::Merge(initial), 1), 10)
        .unwrap();
    fx.seed_statement(fx.scope, role);
    let upload = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:role")],
    };
    assert_prepare_refused(
        &fx,
        &fx.request(2, upload, 2),
        SpaceSchemaRefusal::VocabularyInUse {
            kind: "predicate",
            name: "org:role".into(),
        },
    );
}

/// Classification follows the space vocabulary and leaves sibling spaces independent.
#[test]
fn classification_follows_active_space_declarations() {
    let fx = fixture();
    let role = fx.intern("org:role");
    let hobby = fx.intern("org:hobby");
    let other = fx.intern("org:note");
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
    assert!(fx.outside(other_row));
    assert!(!fx.outside(sibling_row));

    let drop = SpaceSchemaMode::Drop {
        qualified_names: vec![name("org:role")],
    };
    let drop = fx.request(2, drop, 2);
    assert!(matches!(
        fx.commit(&drop, 11),
        Err(SpaceSchemaError::Refused(SpaceSchemaRefusal::VocabularyInUse {
            kind: "predicate",
            name,
        })) if name == "org:role"
    ));
    let txn = fx.db.statement_write_txn().unwrap();
    record_schema_projection(&txn, SchemaProjection::Statement(role_row.into())).unwrap();
    txn.commit().unwrap();
    fx.commit(&drop, 11).unwrap();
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
    assert!(fx.outside(other_row));
    assert!(!fx.outside(sibling_row));
}

mod vocabulary_guards;
