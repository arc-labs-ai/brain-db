use brain_core::{Entity, EntityTypeId, MemoryId, NamespaceId, Relation, SpaceId};
use brain_metadata::api_keys::bits;
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::relation::ops::relation_create;
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::space_edit::{
    check_space_edit, commit_space_edit, materialize_space_edit_receipts, SpaceEdit,
    SpaceEditOutcome,
};
use brain_metadata::tables::entity_mention::{
    fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT,
};
use brain_metadata::tables::relation::RelationAttribution;
use brain_metadata::test_support::FixtureGraphWrite;
use brain_metadata::{DeclScope, MetadataDb};
use brain_protocol::{
    EntityMergeRequest, EntityRenameRequest, EntityTombstoneRequest, EntityUnmergeRequest,
    EntityUpdateRequest, EvidenceRefWire, RelationSupersedeRequest, RelationTombstoneRequest,
};
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceUuid, SpaceIdentity};

use super::*;
use crate::dispatch::RequestCaller;
use crate::native_edit::{edit_refusal, EditTarget, EditView, NativeSpaceEdit};
use crate::{NativeRoute, OwnerRequest};

const T0: u64 = 1_700_000_000_000_000_000;
const NS: u32 = 7;
const PERSON: EntityTypeId = EntityTypeId(1);

fn space() -> SpaceId {
    SpaceId(uuid::Uuid::from_bytes([0x5A; 16]))
}

fn caller() -> RequestCaller {
    RequestCaller::from_scope(
        space(),
        [0; 16],
        FIXTURE_SUBJECT.to_bytes(),
        String::new(),
        bits::FULL,
    )
}

struct Generation {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: InMemoryEntityKeys,
    evidence: MemoryId,
}

impl Generation {
    fn open() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space(), uuid::Uuid::now_v7()).unwrap();
        let scope = RowScope::new(NamespaceId::from(NS), space());
        let evidence = MemoryId::pack(NS, 1, 1);
        let wtxn = db.write_txn().unwrap();
        materialize_space_edit_receipts(&wtxn).unwrap();
        brain_metadata::test_support::fixture_entity_type(&wtxn, scope.namespace_id, "Person");
        brain_metadata::test_support::write_memory(&wtxn, scope, evidence).unwrap();
        wtxn.commit().unwrap();
        Self {
            _dir: dir,
            db,
            identity,
            scope,
            keys: fixture_entity_keys(),
            evidence,
        }
    }

    fn entity(&self, name: &str) -> EntityId {
        let id = EntityId::new();
        let wtxn = FixtureGraphWrite::begin(&self.db, self.scope, T0);
        entity_put_named(
            &wtxn,
            &self.keys,
            self.scope,
            &Entity::new_active(id, PERSON, name.into(), name.into(), T0),
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            self.evidence,
            T0,
        )
        .unwrap();
        wtxn.publish();
        id
    }

    fn relation(&self, from: EntityId, to: EntityId) -> RelationId {
        let id = RelationId::new();
        let wtxn = FixtureGraphWrite::begin(&self.db, self.scope, T0);
        let relation_type = relation_type_intern(
            &wtxn,
            DeclScope::space("facts", self.scope.space_id_bytes),
            "knows",
            None,
            None,
            brain_core::Cardinality::ManyToMany,
            false,
            1,
            "",
            T0,
        )
        .unwrap();
        relation_create(
            &wtxn,
            self.scope,
            &RelationAttribution::Unattributed,
            SessionId::NONE,
            &Relation::new_root(
                id,
                relation_type,
                from,
                to,
                0.9,
                vec![self.evidence],
                ExtractorId::default(),
                T0,
                false,
            ),
            T0,
        )
        .unwrap();
        wtxn.publish();
        id
    }

    fn prepare(&self, body: ([u8; 16], RequestBody)) -> NativeSpaceEdit {
        prepare(body).unwrap()
    }

    fn stage(&self, edit: &NativeSpaceEdit) -> Result<SpaceEdit, OpError> {
        let target = EditTarget {
            identity: self.identity,
            namespace: NamespaceId::from(NS),
            at_unix_nanos: T0,
        };
        edit.stage(&self.db.read_txn().unwrap(), target)
    }

    fn check(&self, edit: &SpaceEdit) -> Result<SpaceEditAnswer, OpError> {
        let wtxn = self.db.statement_write_txn().unwrap();
        check_space_edit(&wtxn, edit, &self.keys).map_err(edit_refusal)
    }

    /// Stages, checks and commits `body`, and answers as the lane does.
    fn run(&self, body: ([u8; 16], RequestBody), lsn: u64) -> Result<ResponseBody, OpError> {
        let request = self.prepare(body);
        let staged = self.stage(&request)?;
        request.check_answer(&self.check(&staged)?)?;
        let outcome = commit_space_edit(
            self.db.statement_write_txn().unwrap(),
            &staged,
            &self.keys,
            Lsn(lsn),
        )
        .map_err(edit_refusal)?
        .into_parts()
        .0;
        assert!(
            matches!(outcome, SpaceEditOutcome::Applied(_)),
            "{outcome:?}"
        );
        let snapshot = self.db.read_txn().unwrap();
        request.response(
            &staged,
            &outcome,
            &EditView {
                snapshot: &snapshot,
                scope: self.scope,
                keys: &self.keys,
            },
        )
    }
}

fn update(id: EntityId, name: &str, aliases: &[&str], request: u8) -> ([u8; 16], RequestBody) {
    (
        [request; 16],
        RequestBody::EntityUpdate(EntityUpdateRequest {
            entity_id: id.to_bytes(),
            canonical_name: name.into(),
            aliases: aliases.iter().map(|alias| (*alias).into()).collect(),
            attributes_blob: Vec::new(),
            act_as: None,
        }),
    )
}

fn rename(id: EntityId, name: &str, request: u8) -> ([u8; 16], RequestBody) {
    (
        [request; 16],
        RequestBody::EntityRename(EntityRenameRequest {
            entity_id: id.to_bytes(),
            new_canonical_name: name.into(),
            act_as: None,
        }),
    )
}

fn merge(
    survivor: EntityId,
    merged: EntityId,
    confidence: f32,
    request: u8,
) -> ([u8; 16], RequestBody) {
    (
        [request; 16],
        RequestBody::EntityMerge(EntityMergeRequest {
            survivor: survivor.to_bytes(),
            merged: merged.to_bytes(),
            confidence,
            reason: "same person".into(),
            act_as: None,
        }),
    )
}

fn unmerge(merged: EntityId, request: u8) -> ([u8; 16], RequestBody) {
    (
        [request; 16],
        RequestBody::EntityUnmerge(EntityUnmergeRequest {
            merged_entity: merged.to_bytes(),
            act_as: None,
        }),
    )
}

fn entity_tombstone(id: EntityId, reason: &str, request: u8) -> ([u8; 16], RequestBody) {
    (
        [request; 16],
        RequestBody::EntityTombstone(EntityTombstoneRequest {
            entity_id: id.to_bytes(),
            reason: reason.into(),
            act_as: None,
        }),
    )
}

fn supersede(
    old: RelationId,
    from: EntityId,
    to: EntityId,
    request: u8,
) -> ([u8; 16], RequestBody) {
    (
        [request; 16],
        RequestBody::RelationSupersede(RelationSupersedeRequest {
            old_relation_id: old.to_bytes(),
            new_relation: RelationCreateRequest {
                relation_type: "facts:knows".into(),
                definition: None,
                from_entity: from.to_bytes(),
                to_entity: to.to_bytes(),
                properties_blob: Vec::new(),
                evidence: EvidenceRefWire::Inline(Vec::new()),
                extractor_id: 0,
                confidence: 0.6,
                valid_from_unix_nanos: 0,
                valid_to_unix_nanos: 0,
                session_id: 0,
                act_as: None,
            },
            act_as: None,
        }),
    )
}

fn relation_tombstone(id: RelationId, reason: u8, request: u8) -> ([u8; 16], RequestBody) {
    (
        [request; 16],
        RequestBody::RelationTombstone(RelationTombstoneRequest {
            relation_id: id.to_bytes(),
            reason,
            reason_message: "no longer true".into(),
            act_as: None,
        }),
    )
}

fn prepare((key, body): ([u8; 16], RequestBody)) -> Result<NativeSpaceEdit, OpError> {
    NativeSpaceEdit::prepare(&caller().with_operation_key(key), body)
}

fn invalid(body: ([u8; 16], RequestBody), needle: &str) {
    match prepare(body) {
        Err(OpError::InvalidRequest(reason) | OpError::InvalidField { reason, .. }) => {
            assert!(reason.contains(needle), "{reason:?} lacks {needle:?}");
        }
        other => panic!("expected an invalid request naming {needle:?}, got {other:?}"),
    }
}

#[test]
fn native_edit_graph_ops_are_edits_bound_by_their_digest() {
    let a = EntityId::new();
    let b = EntityId::new();
    let r = RelationId::new();
    for body in [
        update(a, "ada", &["ada l"], 1),
        rename(a, "ada lovelace", 1),
        merge(a, b, 0.9, 1),
        unmerge(b, 1),
        entity_tombstone(a, "gone", 1),
        supersede(r, a, b, 1),
        relation_tombstone(r, 2, 1),
    ] {
        assert!(
            matches!(
                NativeRoute::of(body.1.clone(), brain_core::SpaceId::from([7; 16])),
                NativeRoute::Owner(OwnerRequest::Edit(_))
            ),
            "{body:?}"
        );
        let first = prepare(body.clone()).unwrap();
        let again = prepare(body).unwrap();
        assert_eq!(first.digest(), again.digest());
        assert_eq!(first.request_id(), brain_core::RequestId::from([1; 16]));
    }
    let one = prepare(entity_tombstone(a, "gone", 1)).unwrap();
    let other = prepare(entity_tombstone(a, "moved", 1)).unwrap();
    assert_ne!(one.digest(), other.digest(), "the reason is content");
    let tea = prepare(update(a, "ada", &["tea"], 1)).unwrap();
    let coffee = prepare(update(a, "ada", &["coffee"], 1)).unwrap();
    assert_ne!(tea.digest(), coffee.digest(), "aliases are content");
}

#[test]
fn native_edit_graph_refuses_malformed_requests_as_invalid() {
    let a = EntityId::new();
    let b = EntityId::new();
    let nil = EntityId::from_bytes([0; 16]);
    invalid(entity_tombstone(nil, "", 1), "nonzero");
    invalid(update(a, "  ", &[], 1), "non-blank");
    invalid(update(a, "ada", &["ADA"], 1), "distinct");
    let nine: Vec<String> = (0..ENTITY_SPELLINGS_MAX)
        .map(|n| format!("alias {n}"))
        .collect();
    let nine: Vec<&str> = nine.iter().map(String::as_str).collect();
    invalid(update(a, "ada", &nine, 1), "aliases");
    invalid(merge(a, a, 0.9, 1), "itself");
    invalid(merge(a, b, 0.5, 1), "confidence");
    invalid(
        entity_tombstone(a, &"x".repeat(REASON_MESSAGE_MAX_BYTES + 1), 1),
        "reason",
    );
    invalid(
        relation_tombstone(RelationId::new(), 0, 1),
        "tombstone_reason",
    );
    let (with_properties_key, RequestBody::RelationSupersede(mut with_properties)) =
        supersede(RelationId::new(), a, b, 1)
    else {
        unreachable!()
    };
    with_properties.new_relation.properties_blob = vec![1];
    assert!(matches!(
        prepare((
            with_properties_key,
            RequestBody::RelationSupersede(with_properties),
        )),
        Err(OpError::ExactSpaceUnsupported(refusal))
            if refusal.operation() == "RELATION_SUPERSEDE"
                && refusal.reason() == crate::ExactSpaceRefusalReason::RelationProperties
    ));
}

/// An update records every alias, a rename keeps the old spelling, and both
/// answer the entity as the committed generation reads it.
#[test]
fn native_edit_entity_update_and_rename_answer_the_committed_view() {
    let generation = Generation::open();
    let ada = generation.entity("ada");
    let ResponseBody::EntityUpdate(updated) = generation
        .run(update(ada, "ada", &["countess lovelace"], 1), 10)
        .unwrap()
    else {
        panic!("expected an update answer");
    };
    assert_eq!(updated.entity.entity_id, ada.to_bytes());
    assert!(
        updated
            .entity
            .aliases
            .iter()
            .any(|alias| alias == "countess lovelace"),
        "{updated:?}"
    );
    let ResponseBody::EntityRename(renamed) =
        generation.run(rename(ada, "ada lovelace", 2), 11).unwrap()
    else {
        panic!("expected a rename answer");
    };
    assert!(
        renamed
            .entity
            .aliases
            .iter()
            .any(|alias| alias == "ada lovelace"),
        "{renamed:?}"
    );
    let absent = generation.prepare(update(EntityId::new(), "x", &[], 3));
    let staged = generation.stage(&absent).unwrap();
    assert!(matches!(
        generation.check(&staged),
        Err(OpError::NotFound { what: "entity", .. })
    ));
}

/// A merge answers its audit id and grace; an unmerge restores; a second
/// unmerge is a merge conflict; a tombstone answers its instant again for an
/// entity already retired.
#[test]
fn native_edit_entity_merge_unmerge_and_tombstone() {
    let generation = Generation::open();
    let ada = generation.entity("ada");
    let lovelace = generation.entity("lovelace");
    let ResponseBody::EntityMerge(merged) =
        generation.run(merge(ada, lovelace, 0.9, 1), 10).unwrap()
    else {
        panic!("expected a merge answer");
    };
    assert_ne!(merged.audit_id, [0; 16]);
    assert_eq!(merged.grace_period_seconds, MERGE_GRACE_MAX_SECONDS);
    assert_eq!(
        generation.run(unmerge(lovelace, 2), 11).unwrap(),
        ResponseBody::EntityUnmerge(EntityUnmergeResponse {
            restored_entity_id: lovelace.to_bytes(),
        })
    );
    assert!(matches!(
        generation.run(unmerge(lovelace, 3), 12),
        Err(OpError::Refused(WriteRefusal::EntityMergeConflict(_)))
    ));
    let tombstoned = ResponseBody::EntityTombstone(EntityTombstoneResponse {
        tombstoned_at_unix_nanos: T0,
    });
    assert_eq!(
        generation.run(entity_tombstone(ada, "", 4), 13).unwrap(),
        tombstoned
    );
    assert_eq!(
        generation.run(entity_tombstone(ada, "", 5), 14).unwrap(),
        tombstoned
    );
}

/// A relation supersede must name the old relation's type and endpoints; a
/// tombstone of a retired relation answers that it is retired.
#[test]
fn native_edit_relation_supersede_and_tombstone() {
    let generation = Generation::open();
    let ada = generation.entity("ada");
    let bob = generation.entity("bob");
    let knows = generation.relation(ada, bob);
    let reversed = generation.prepare(supersede(knows, bob, ada, 1));
    assert!(matches!(
        generation.stage(&reversed),
        Err(OpError::InvalidRequest(reason)) if reason.contains("endpoints")
    ));
    let (other_type_key, RequestBody::RelationSupersede(mut other_type)) =
        supersede(knows, ada, bob, 2)
    else {
        unreachable!()
    };
    other_type.new_relation.relation_type = "facts:likes".into();
    let other_type =
        generation.prepare((other_type_key, RequestBody::RelationSupersede(other_type)));
    assert!(matches!(
        generation.stage(&other_type),
        Err(OpError::InvalidRequest(reason)) if reason.contains("relation_type")
    ));
    let absent = generation.prepare(supersede(RelationId::new(), ada, bob, 3));
    assert!(matches!(
        generation.stage(&absent),
        Err(OpError::NotFound {
            what: "relation",
            ..
        })
    ));

    let ResponseBody::RelationSupersede(superseded) =
        generation.run(supersede(knows, ada, bob, 4), 10).unwrap()
    else {
        panic!("expected a supersede answer");
    };
    assert_eq!(superseded.version, 2);
    let tombstoned = ResponseBody::RelationTombstone(RelationTombstoneResponse {
        tombstoned_at_unix_nanos: T0,
    });
    assert_eq!(
        generation.run(relation_tombstone(knows, 2, 5), 11).unwrap(),
        tombstoned
    );
    let new = RelationId::from_bytes(superseded.new_relation_id);
    assert_eq!(
        generation.run(relation_tombstone(new, 2, 6), 12).unwrap(),
        tombstoned
    );
    assert_eq!(
        generation.run(relation_tombstone(new, 2, 7), 13).unwrap(),
        tombstoned
    );
}
