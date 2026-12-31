use std::collections::BTreeSet;
use std::sync::Arc;

use brain_core::{EntityId, EntityType, EntityTypeId, MemoryId, SessionId, TrustTier};
use brain_crypto::{generate_kek, KeyRing, Keystore, LogSigner, LogVerifier, MemoryReplica};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::entity::lifecycle::entity_erase_subject_phase1;
use brain_metadata::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use brain_metadata::entity::ops::{entity_retype, entity_tombstone, resolve_survivor};
use brain_metadata::entity::rotation::TagSnapshot;
use brain_metadata::entity::subject_names::{
    subject_name_tag, SubjectNames, SUBJECT_NAMES_BY_ENTITY_TABLE, SUBJECT_NAMES_TABLE,
};
use brain_metadata::registry::{keys::InMemorySpaceKeys, space_create};
use brain_metadata::space::purge::space_purge;
use brain_metadata::tables::entity::{
    ENTITIES_TABLE, ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE,
};
use brain_metadata::tables::entity_mention::{NameTag, TagGeneration};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::test_support::rotate_space_key;
use brain_metadata::{
    entity_mention_record, entity_mentions, entity_put, entity_rename, name_tag_of, DeclScope,
    EntityOpError, MentionKeyError, MentionWrite, MetadataDb, RowScope, SubjectId,
};
use redb::ReadableTable;

const NOW: u64 = 1_700_000_000_000_000_000;
const SPELLINGS: &[&str] = &[
    "Avery Quinn",
    "AQ",
    "Avery North",
    "Avery Q",
    "Blair Winter",
    "Sibling",
    "Una Pham",
];
const ALICE: SubjectId = SubjectId::from_bytes([1; 16]);
const BOB: SubjectId = SubjectId::from_bytes([2; 16]);

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;
type Names = BTreeSet<(NameTag, [u8; 16])>;

fn key_source(dir: &tempfile::TempDir, signer: &LogSigner, space: &str, scope: RowScope) -> Keys {
    let store = Keystore::open(
        &dir.path().join(space),
        Arc::new(MemoryReplica::new()),
        LogVerifier::from_bytes(signer.verifier().as_bytes()).unwrap(),
    )
    .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    KeystoreEntityKeys::for_space(store, ring, scope)
}

fn mention(
    db: &MetadataDb,
    scope: RowScope,
    subject: SubjectId,
    slot: u64,
    spelling: &str,
) -> MentionWrite {
    let txn = db.write_txn().unwrap();
    let memory = MemoryId::pack(scope.namespace_id, slot, 0);
    let row = MemoryMetadata::new_active(
        memory,
        scope.namespace(),
        scope.space(),
        SessionId::NONE,
        slot,
        0,
        None,
        TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        NOW,
    );
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&memory.to_be_bytes(), &row)
        .unwrap();
    memory_scope_index_put(
        &txn,
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    )
    .unwrap();
    txn.commit().unwrap();
    MentionWrite::named(subject, SessionId::NONE, memory, NOW + slot, spelling)
}

/// The tag generation `scope` is on in `db`'s current snapshot.
fn generation(db: &MetadataDb, scope: RowScope) -> TagGeneration {
    db.read_txn().unwrap().tag_generation(scope).unwrap()
}

fn check(db: &MetadataDb, scope: RowScope, keys: &Keys, stage: &str) -> Names {
    let txn = db.read_txn().unwrap();
    let generation = txn.tag_generation(scope).unwrap();
    let canonical = txn.open_table(ENTITY_BY_NAME_TAG_TABLE).unwrap();
    let aliases = txn.open_table(ENTITY_ALIAS_TAGS_TABLE).unwrap();
    let mut expected = Names::new();
    for entry in txn.open_table(ENTITIES_TABLE).unwrap().iter().unwrap() {
        let (_, row) = entry.unwrap();
        let row = row.value();
        if row.scope() != scope {
            continue;
        }
        let id = row.entity_id_bytes;
        for spelling in SPELLINGS {
            let tag = name_tag_of(keys, generation, row.entity_type(), spelling).unwrap();
            let (ns, space, kind) = (scope.namespace_id, scope.space_id_bytes, row.entity_type_id);
            let is_canonical = canonical
                .get((ns, space, kind, tag))
                .unwrap()
                .is_some_and(|found| found.value() == id);
            if is_canonical || aliases.get((ns, space, kind, tag, id)).unwrap().is_some() {
                expected.insert((
                    subject_name_tag(keys, generation, spelling)
                        .unwrap()
                        .unwrap(),
                    id,
                ));
            }
        }
    }
    let forward: Names = txn
        .open_table(SUBJECT_NAMES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().0.value())
        .filter(|(ns, space, _, _)| (*ns, *space) == (scope.namespace_id, scope.space_id_bytes))
        .map(|(_, _, tag, entity)| (tag, entity))
        .collect();
    let reverse: Names = txn
        .open_table(SUBJECT_NAMES_BY_ENTITY_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().0.value())
        .filter(|(ns, space, _, _)| (*ns, *space) == (scope.namespace_id, scope.space_id_bytes))
        .map(|(_, _, entity, tag)| (tag, entity))
        .collect();
    assert_eq!(forward, expected, "{stage}: forward names");
    assert_eq!(reverse, expected, "{stage}: reverse names");
    forward
}

#[test]
fn subject_names_follow_entity_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    let signer = LogSigner::generate().unwrap();
    let target = RowScope::from_bytes(1, [1; 16]);
    let sibling = RowScope::from_bytes(1, [2; 16]);
    let keys = key_source(&dir, &signer, "target", target);
    let sibling_keys = key_source(&dir, &signer, "sibling", sibling);
    let missing = key_source(&dir, &signer, "missing", RowScope::from_bytes(1, [3; 16]));
    let space_keys = InMemorySpaceKeys::new();
    for (scope, key, name) in [
        (target, &keys, "target"),
        (sibling, &sibling_keys, "sibling"),
    ] {
        key.mint_space_key().unwrap();
        key.mint_subject(ALICE).unwrap();
        key.mint_subject(BOB).unwrap();
        let txn = db.write_txn().unwrap();
        space_create(
            &txn,
            &space_keys,
            scope.namespace_id,
            scope.space_id_bytes,
            name.into(),
            NOW,
            None,
        )
        .unwrap();
        txn.commit().unwrap();
    }
    let put = |scope, keys: &Keys, slot, spelling| {
        let input = mention(&db, scope, BOB, slot, spelling);
        let txn = db.write_txn().unwrap();
        let id = EntityId::new();
        entity_put(&txn, keys, scope, id, EntityType::PERSON_ID, &input).unwrap();
        txn.commit().unwrap();
        id
    };
    let sibling_id = put(sibling, &sibling_keys, 1, "Sibling");
    let sibling_names = Names::from([(
        subject_name_tag(&sibling_keys, generation(&db, sibling), "Sibling")
            .unwrap()
            .unwrap(),
        sibling_id.to_bytes(),
    )]);
    let verify = |stage| {
        assert_eq!(
            check(&db, sibling, &sibling_keys, stage),
            sibling_names,
            "{stage}: sibling"
        );
        check(&db, target, &keys, stage)
    };
    let avery = put(target, &keys, 2, "Avery Quinn");
    let initial = verify("put");
    assert_eq!(initial.len(), 1);
    let rejected = mention(&db, target, BOB, 3, "Una Pham");
    let txn = db.write_txn().unwrap();
    let missing_id = EntityId::new();
    assert!(matches!(
        entity_put(
            &txn,
            &missing,
            target,
            missing_id,
            EntityType::PERSON_ID,
            &rejected
        ),
        Err(EntityOpError::Key(MentionKeyError::NoSpaceKey))
    ));
    txn.commit().unwrap();
    assert_eq!(verify("missing key"), initial);
    assert!(db
        .read_txn()
        .unwrap()
        .open_table(ENTITIES_TABLE)
        .unwrap()
        .get(missing_id.to_bytes())
        .unwrap()
        .is_none());

    let change = |slot, spelling, rename| {
        let input = mention(&db, target, BOB, slot, spelling);
        let txn = db.write_txn().unwrap();
        if rename {
            entity_rename(&txn, &keys, avery, &input).unwrap();
        } else {
            entity_mention_record(&txn, &keys, avery, &input).unwrap();
        }
        txn.commit().unwrap();
    };
    change(4, "AQ", false);
    assert!(verify("alias mention").contains(&(
        subject_name_tag(&keys, generation(&db, target), "AQ")
            .unwrap()
            .unwrap(),
        avery.to_bytes()
    )));
    change(5, "Avery North", true);
    assert!(verify("rename").contains(&(
        subject_name_tag(&keys, generation(&db, target), "Avery North")
            .unwrap()
            .unwrap(),
        avery.to_bytes()
    )));

    for (stage, kind) in [
        ("retype", EntityTypeId(2)),
        ("retype back", EntityType::PERSON_ID),
    ] {
        let txn = db.write_txn().unwrap();
        entity_retype(&txn, &keys, avery, kind).unwrap();
        txn.commit().unwrap();
        assert!(!verify(stage).is_empty());
        assert_eq!(
            db.read_txn()
                .unwrap()
                .open_table(ENTITIES_TABLE)
                .unwrap()
                .get(avery.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .entity_type(),
            kind
        );
    }

    let retired = put(target, &keys, 6, "Una Pham");
    assert!(verify("put retired control")
        .iter()
        .any(|(_, id)| *id == retired.to_bytes()));
    let txn = db.write_txn().unwrap();
    entity_tombstone(&txn, &keys, retired).unwrap();
    txn.commit().unwrap();
    assert!(verify("tombstone")
        .iter()
        .all(|(_, id)| *id != retired.to_bytes()));

    let blair = put(target, &keys, 7, "Blair Winter");
    let before_merge = verify("put merge control");
    let actor = MergeActor::Space(target.space_id_bytes);
    let txn = db.statement_write_txn().unwrap();
    merge_entity(
        &txn,
        avery,
        blair,
        1.0,
        "fixture merge".into(),
        actor,
        brain_metadata::entity::merge::MergeAuthority::Reviewer,
        60,
        NOW + 8,
    )
    .unwrap();
    txn.commit().unwrap();
    assert_eq!(verify("merge"), before_merge);
    {
        let txn = db.read_txn().unwrap();
        let tag = subject_name_tag(&keys, generation(&db, target), "Blair Winter")
            .unwrap()
            .unwrap();
        let ids = SubjectNames::open(&txn)
            .unwrap()
            .entities(target, tag)
            .unwrap()
            .map(|id| resolve_survivor(&txn, &keys, id.unwrap()).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec![avery]);
    }
    let txn = db.statement_write_txn().unwrap();
    assert_eq!(unmerge_entity(&txn, blair, actor, NOW + 9).unwrap(), avery);
    txn.commit().unwrap();
    assert_eq!(verify("unmerge"), before_merge);

    rotate_space_key(&db, &keys.custody(), NOW + 1_000).unwrap();
    let rekeyed = verify("rekey");
    assert!(before_merge.is_disjoint(&rekeyed));
    assert!(rekeyed.contains(&(
        subject_name_tag(&keys, generation(&db, target), "Blair Winter")
            .unwrap()
            .unwrap(),
        blair.to_bytes()
    )));

    let input = mention(&db, target, ALICE, 10, "Avery Q");
    let txn = db.write_txn().unwrap();
    entity_mention_record(&txn, &keys, avery, &input).unwrap();
    txn.commit().unwrap();
    let before_partial = verify("alias from second contributor");
    let retained = (
        subject_name_tag(&keys, generation(&db, target), "Avery Q")
            .unwrap()
            .unwrap(),
        avery.to_bytes(),
    );
    assert!(before_partial.contains(&retained));
    let mention_count = || {
        entity_mentions(&db.read_txn().unwrap(), avery)
            .unwrap()
            .len()
    };
    let before_count = mention_count();
    keys.destroy_subject(&signer, ALICE, NOW / 1_000_000)
        .unwrap();
    let txn = db.write_txn().unwrap();
    let report = entity_erase_subject_phase1(&txn, &keys, target, ALICE).unwrap();
    txn.commit().unwrap();
    assert!(report.orphaned.is_empty());
    assert_eq!(mention_count(), before_count - 1);
    assert!(verify("partial erasure").contains(&retained));
    let txn = db.read_txn().unwrap();
    let person_alias = name_tag_of(
        &keys,
        txn.tag_generation(target).unwrap(),
        EntityType::PERSON_ID,
        "Avery Q",
    )
    .unwrap();
    assert!(txn
        .open_table(ENTITY_ALIAS_TAGS_TABLE)
        .unwrap()
        .get((
            target.namespace_id,
            target.space_id_bytes,
            EntityType::PERSON_ID.raw(),
            person_alias,
            avery.to_bytes()
        ))
        .unwrap()
        .is_some());
    drop(txn);

    keys.destroy_subject(&signer, BOB, NOW / 1_000_000 + 1)
        .unwrap();
    let txn = db.write_txn().unwrap();
    let report = entity_erase_subject_phase1(&txn, &keys, target, BOB).unwrap();
    txn.commit().unwrap();
    assert!(report.orphaned.contains(&avery));
    assert!(verify("orphan erasure").is_empty());

    keys.mint_subject(SubjectId::from_bytes([3; 16])).unwrap();
    let input = mention(
        &db,
        target,
        SubjectId::from_bytes([3; 16]),
        11,
        "Avery Quinn",
    );
    let txn = db.write_txn().unwrap();
    entity_put(
        &txn,
        &keys,
        target,
        EntityId::new(),
        EntityType::PERSON_ID,
        &input,
    )
    .unwrap();
    txn.commit().unwrap();
    assert_eq!(verify("reseed before purge").len(), 1);
    let txn = db.statement_write_txn().unwrap();
    space_purge(
        &txn,
        None,
        &space_keys,
        None,
        target.namespace_id,
        DeclScope::space("test", target.space_id_bytes),
        NOW / 1_000_000 + 2,
    )
    .unwrap();
    txn.commit().unwrap();
    assert!(verify("purge").is_empty());
}
