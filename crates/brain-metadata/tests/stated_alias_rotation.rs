//! A space-key rotation re-keys every stated spelling: after it, each
//! spelling names the entity it named before, with its stating memory,
//! instant and standing unchanged, and no row is lost.

use std::sync::Arc;

use brain_core::nodes::entity::AliasEvidence;
use brain_core::{EntityId, EntityType, MemoryId, SessionId, TrustTier};
use brain_crypto::{generate_kek, KeyRing, Keystore, LogSigner, LogVerifier, MemoryReplica};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::entity::ops::{entity_record_resolved_alias, MentionOrder};
use brain_metadata::entity::reindex::{subjects_in_scope, EntityTagReindex};
use brain_metadata::entity::stated_aliases::{stated_holder, StatedHolder};
use brain_metadata::registry::{keys::InMemorySpaceKeys, space_create};
use brain_metadata::tables::entity::{StatedAlias, ENTITY_STATED_ALIASES_TABLE};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{entity_put, MentionWrite, MetadataDb, RowScope, SubjectId};
use redb::ReadableTable;

const NOW: u64 = 1_700_000_000_000_000_000;
const STATER: SubjectId = SubjectId::from_bytes([3; 16]);

/// One domain: an entity's name and the spelling a memory stated for it.
const DOMAINS: [(&str, &str); 3] = [
    ("Imani Okafor", "IO"),
    ("Lindgren Textiles", "LT"),
    ("Router rtr-07", "Seven"),
];

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

fn key_source(dir: &tempfile::TempDir, signer: &LogSigner) -> Keys {
    let store = Keystore::open(
        &dir.path().join("rotating"),
        Arc::new(MemoryReplica::new()),
        LogVerifier::from_bytes(signer.verifier().as_bytes()).unwrap(),
    )
    .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    KeystoreEntityKeys::new(store, ring, "test", "rotating")
}

/// An active memory of `scope` in `slot`, and `spelling` as its mention.
fn mention(db: &MetadataDb, scope: RowScope, slot: u64, spelling: &str) -> MentionWrite {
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
    MentionWrite::named(STATER, SessionId::NONE, memory, NOW + slot, spelling)
}

fn stated_rows(db: &MetadataDb) -> Vec<(EntityId, StatedAlias)> {
    let txn = db.read_txn().unwrap();
    let table = txn.open_table(ENTITY_STATED_ALIASES_TABLE).unwrap();
    let mut rows: Vec<(EntityId, StatedAlias)> = table
        .iter()
        .unwrap()
        .map(|entry| {
            let (key, row) = entry.unwrap();
            (EntityId::from_bytes(key.value().3), row.value())
        })
        .collect();
    rows.sort_by_key(|(entity, _)| *entity);
    rows
}

fn holder(db: &MetadataDb, keys: &Keys, scope: RowScope, spelling: &str) -> StatedHolder {
    let txn = db.write_txn().unwrap();
    let found = stated_holder(&txn, keys, scope, spelling).unwrap();
    txn.abort().unwrap();
    found
}

#[test]
fn a_key_rotation_rekeys_every_stated_spelling_without_loss() {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    let signer = LogSigner::generate().unwrap();
    let keys = key_source(&dir, &signer);
    let scope = RowScope::from_bytes(1, [5; 16]);
    keys.mint_space_key().unwrap();
    keys.mint_subject(STATER).unwrap();
    let txn = db.write_txn().unwrap();
    space_create(
        &txn,
        &InMemorySpaceKeys::new(),
        scope.namespace_id,
        scope.space_id_bytes,
        "rotating".into(),
        NOW,
        None,
    )
    .unwrap();
    txn.commit().unwrap();

    let mut entities = Vec::new();
    for (slot, (name, spelling)) in (1..).step_by(2).zip(DOMAINS) {
        let named = mention(&db, scope, slot, name);
        let txn = db.write_txn().unwrap();
        let id = EntityId::new();
        entity_put(&txn, &keys, scope, id, EntityType::PERSON_ID, &named).unwrap();
        txn.commit().unwrap();
        let stated = mention(&db, scope, slot + 1, spelling);
        let txn = db.write_txn().unwrap();
        entity_record_resolved_alias(
            &txn,
            &keys,
            id,
            AliasEvidence::Stated,
            &stated,
            MentionOrder::Arrival,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(holder(&db, &keys, scope, spelling), StatedHolder::One(id));
        entities.push((id, spelling));
    }
    let before = stated_rows(&db);
    assert_eq!(before.len(), DOMAINS.len());

    let subjects = subjects_in_scope(&db.read_txn().unwrap(), scope).unwrap();
    let snapshot = keys.subject_keys(subjects).unwrap();
    let mut reindex = EntityTagReindex::new(&db, "test", "rotating", scope, &snapshot);
    keys.rotate_space_key(&mut reindex).unwrap();

    assert_eq!(
        stated_rows(&db),
        before,
        "every stated row survives with its memory, instant, standing and seal"
    );
    for (id, spelling) in entities {
        assert_eq!(
            holder(&db, &keys, scope, spelling),
            StatedHolder::One(id),
            "{spelling}: the spelling names its entity under the new key"
        );
    }
}
