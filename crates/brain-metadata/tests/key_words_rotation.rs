//! A space-key rotation re-keys every tag derived from kept words: an open
//! entity's name key and identity, a description scoped to its holder, and
//! a speaker's group identity. After it each key finds the entity it found
//! before, and no row is left under the old tag key.

use std::sync::Arc;

use brain_core::{EntityId, EntityKind, EntityType, MemoryId, SessionId, TrustTier};
use brain_crypto::{generate_kek, KeyRing, Keystore, LogSigner, LogVerifier, MemoryReplica};
use brain_metadata::entity::descriptions::{
    describe_entity, description_holder, DescriptionHolder,
};
use brain_metadata::entity::key_words::{keep_words, StatedBy, Words};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::entity::ops::{
    described_tag, name_tag_of, put_open_entity_ordered, put_speaker_group_ordered,
    speaker_group_tag, MentionOrder, OPEN_ASSERTION_ENTITY_TYPE,
};
use brain_metadata::entity::rotation::TagSnapshot;
use brain_metadata::open_reference::{self, OpenReferenceKey};
use brain_metadata::registry::{keys::InMemorySpaceKeys, space_create};
use brain_metadata::tables::entity::{
    KeyWordsUse, OpenIdentity, ENTITY_BY_NAME_TAG_TABLE, ENTITY_DESCRIPTION_KEYS_TABLE,
    ENTITY_DESCRIPTION_WORDS_TABLE, ENTITY_KEY_WORDS_TABLE,
};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::open_reference::OPEN_REFERENCE_KEYS_TABLE;
use brain_metadata::test_support::rotate_space_key;
use brain_metadata::{entity_put, MentionWrite, MetadataDb, RowScope, SubjectId, TagGeneration};
use redb::{ReadableTable, ReadableTableMetadata, TableDefinition};

const NOW: u64 = 1_700_000_000_000_000_000;
const STATER: SubjectId = SubjectId::from_bytes([3; 16]);

/// One domain: a speaker, the name an open referent waits under, the
/// description the speaker gives an entity it holds, that entity's name,
/// and the description of a group the speaker speaks for.
const DOMAINS: [(&str, &str, &str, &str, &str); 3] = [
    (
        "Imani Okafor",
        "Dr. Patel",
        "night nurse",
        "Ruth Adeyemi",
        "ward",
    ),
    (
        "Priya Raman",
        "gen-b2",
        "standby generator",
        "Lena Dorsey",
        "on-call team",
    ),
    (
        "Harriet Vance",
        "Marsh Quill",
        "opposing counsel",
        "Kofi Mensah",
        "litigation team",
    ),
];

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

fn key_source(dir: &tempfile::TempDir, signer: &LogSigner, scope: RowScope) -> Keys {
    let store = Keystore::open(
        &dir.path().join("rotating"),
        Arc::new(MemoryReplica::new()),
        LogVerifier::from_bytes(signer.verifier().as_bytes()).unwrap(),
    )
    .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    KeystoreEntityKeys::for_space(store, ring, scope)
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

fn rows<K: redb::Key + 'static, V: redb::Value + 'static>(
    db: &MetadataDb,
    table: TableDefinition<'static, K, V>,
) -> u64 {
    db.read_txn()
        .unwrap()
        .open_table(table)
        .unwrap()
        .len()
        .unwrap()
}

/// The entities held under the description words `words`, whatever anchor
/// each description is scoped to.
fn words_holders(db: &MetadataDb, scope: RowScope, words: &[u8; 32]) -> Vec<EntityId> {
    let (ns, space, words) = (scope.namespace_id, scope.space_id_bytes, *words);
    let read = db.read_txn().unwrap();
    let table = read.open_table(ENTITY_DESCRIPTION_WORDS_TABLE).unwrap();
    let mut holders: Vec<EntityId> = table
        .range((ns, space, words, [0; 16], [0; 32])..=(ns, space, words, [0xFF; 16], [0xFF; 32]))
        .unwrap()
        .map(|row| EntityId::from_bytes(row.unwrap().0.value().3))
        .collect();
    holders.dedup();
    holders
}

/// The entity of the open type holding the identity tag `tag`.
fn identity_holder(db: &MetadataDb, scope: RowScope, tag: [u8; 32]) -> Option<EntityId> {
    let txn = db.read_txn().unwrap();
    let table = txn.open_table(ENTITY_BY_NAME_TAG_TABLE).unwrap();
    let held = table
        .get((
            scope.namespace_id,
            scope.space_id_bytes,
            OPEN_ASSERTION_ENTITY_TYPE.raw(),
            tag,
        ))
        .unwrap()
        .map(|held| EntityId::from(held.value()));
    held
}

/// What each domain wrote: the open named entity, the speaker, the
/// described entity and the speaker's group.
struct Written {
    open: EntityId,
    speaker: EntityId,
    described: EntityId,
    group: EntityId,
}

#[allow(clippy::too_many_lines)]
#[test]
fn a_key_rotation_rekeys_open_description_and_group_keys_without_stale_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    let signer = LogSigner::generate().unwrap();
    let scope = RowScope::from_bytes(1, [5; 16]);
    let keys = key_source(&dir, &signer, scope);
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

    let mut written = Vec::new();
    for (slot, (speaker_name, waiting_name, description, described_name, group_description)) in
        (1..).step_by(4).zip(DOMAINS)
    {
        let words = format!("that {waiting_name} person");
        let cited = mention(&db, scope, slot, &words);
        let txn = db.write_txn().unwrap();
        let open = EntityId::new();
        put_open_entity_ordered(
            &txn,
            &keys,
            scope,
            open,
            OpenIdentity::Named,
            waiting_name,
            None,
            &cited,
            MentionOrder::Arrival,
        )
        .unwrap();
        let key = OpenReferenceKey::name(&keys, TagGeneration::FIRST, waiting_name)
            .unwrap()
            .unwrap();
        keep_words(
            &txn,
            &keys,
            scope,
            open,
            KeyWordsUse::NameKey,
            key.tag(),
            Words {
                text: waiting_name,
                anchor: None,
                shape: None,
            },
            StatedBy {
                memory: cited.memory_id,
                subject: Some(STATER),
            },
        )
        .unwrap();
        open_reference::register(&txn, scope, open, &[key]).unwrap();
        txn.commit().unwrap();

        let spoken = mention(&db, scope, slot + 1, speaker_name);
        let txn = db.write_txn().unwrap();
        let speaker = EntityId::new();
        entity_put(&txn, &keys, scope, speaker, EntityType::PERSON_ID, &spoken).unwrap();
        txn.commit().unwrap();

        let named = mention(&db, scope, slot + 2, described_name);
        let txn = db.write_txn().unwrap();
        let described = EntityId::new();
        entity_put(&txn, &keys, scope, described, EntityType::PERSON_ID, &named).unwrap();
        describe_entity(
            &txn,
            &keys,
            scope,
            described,
            description,
            Some(speaker),
            StatedBy {
                memory: named.memory_id,
                subject: Some(STATER),
            },
        )
        .unwrap()
        .unwrap();
        txn.commit().unwrap();

        let ours = mention(&db, scope, slot + 3, group_description);
        let txn = db.write_txn().unwrap();
        let group = EntityId::new();
        put_speaker_group_ordered(
            &txn,
            &keys,
            scope,
            group,
            speaker,
            Some(group_description),
            EntityKind::new(EntityKind::ORGANIZATION).as_ref(),
            &ours,
            MentionOrder::Arrival,
        )
        .unwrap();
        txn.commit().unwrap();
        written.push(Written {
            open,
            speaker,
            described,
            group,
        });
    }
    let before = (
        rows(&db, OPEN_REFERENCE_KEYS_TABLE),
        rows(&db, ENTITY_DESCRIPTION_KEYS_TABLE),
        rows(&db, ENTITY_KEY_WORDS_TABLE),
    );
    let words_before = rows(&db, ENTITY_DESCRIPTION_WORDS_TABLE);
    let old_words: Vec<[u8; 32]> = DOMAINS
        .iter()
        .map(|(_, _, description, _, _)| {
            OpenReferenceKey::description(&keys, TagGeneration::FIRST, description)
                .unwrap()
                .unwrap()
                .tag()
        })
        .collect();

    rotate_space_key(&db, &keys.custody(), NOW + 1_000).unwrap();
    let rotated = db.read_txn().unwrap().tag_generation(scope).unwrap();
    assert_eq!(rotated, TagGeneration::from_keystore(2));

    assert_eq!(
        (
            rows(&db, OPEN_REFERENCE_KEYS_TABLE),
            rows(&db, ENTITY_DESCRIPTION_KEYS_TABLE),
            rows(&db, ENTITY_KEY_WORDS_TABLE),
        ),
        before,
        "every keyed row moves to its new tag and none stays under the old one"
    );
    assert_eq!(
        rows(&db, ENTITY_DESCRIPTION_WORDS_TABLE),
        words_before,
        "every description's words row moves with it"
    );
    for ((entity, (_, _, description, _, _)), old) in written.iter().zip(DOMAINS).zip(&old_words) {
        let now = OpenReferenceKey::description(&keys, rotated, description)
            .unwrap()
            .unwrap()
            .tag();
        assert_eq!(
            words_holders(&db, scope, &now),
            vec![entity.described],
            "{description}: its holder is held under the words' new tag"
        );
        assert!(
            words_holders(&db, scope, old).is_empty(),
            "{description}: nothing is left under the words' old tag"
        );
    }
    for (entity, (_, waiting_name, description, _, group_description)) in
        written.iter().zip(DOMAINS)
    {
        let txn = db.write_txn().unwrap();
        let key = OpenReferenceKey::name(&keys, rotated, waiting_name)
            .unwrap()
            .unwrap();
        let found = open_reference::matching(&txn, scope, key, 8).unwrap();
        assert_eq!(
            found.entities(),
            &[entity.open],
            "{waiting_name}: still waits"
        );
        let anchored = OpenReferenceKey::anchored_description(
            &keys,
            rotated,
            description,
            Some(entity.speaker),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            description_holder(&txn, scope, anchored.tag()).unwrap(),
            DescriptionHolder::One(entity.described),
            "{description}: the scoped description names its entity"
        );
        txn.abort().unwrap();
        assert_eq!(
            identity_holder(
                &db,
                scope,
                name_tag_of(&keys, rotated, OPEN_ASSERTION_ENTITY_TYPE, waiting_name).unwrap()
            ),
            Some(entity.open),
            "{waiting_name}: the open entity keeps its name identity, not its words"
        );
        assert_eq!(
            identity_holder(
                &db,
                scope,
                speaker_group_tag(&keys, rotated, entity.speaker, Some(group_description)).unwrap()
            ),
            Some(entity.group),
            "{group_description}: the group keeps its speaker's identity"
        );
        assert_eq!(
            identity_holder(
                &db,
                scope,
                described_tag(
                    &keys,
                    rotated,
                    OPEN_ASSERTION_ENTITY_TYPE,
                    description,
                    None
                )
                .unwrap()
            ),
            None,
            "{description}: a confirmed entity's description is no identity"
        );
    }
}
