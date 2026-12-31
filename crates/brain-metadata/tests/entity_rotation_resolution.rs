//! What a space-key rotation leaves readable, and where it is ordered.
//!
//! A read admits an entity binding only through its published version, so
//! a rotation that re-keyed the bindings without publishing them would
//! leave every name lookup empty. After a rotation every entity is found by
//! every name and alias it had, and the relations and claims that cite it
//! by id still resolve. The rotation is one WAL record at its own position:
//! it applies to an idle space, including one whose last frame settled
//! empty, a write on either side of it finds the same entity, applying it
//! again changes nothing, and a second rotation waits for the first.

use std::sync::Arc;

use brain_core::{
    EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Relation, RelationId,
    SessionId, Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
};
use brain_crypto::KeystoreError;
use brain_crypto::{generate_kek, KeyRing, Keystore, LogSigner, LogVerifier, MemoryReplica};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::entity::rotation::{
    RotationApplied, SpaceKeyCustody, SpaceKeyRotationError, StagedSpaceKeyRotation, TagSnapshot,
};
use brain_metadata::relation::types::relation_type_intern_or_get;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::test_support::{
    durable_wal_position, next_wal_position, rotate_space_key, FixtureGraphWrite,
};
use brain_metadata::{
    entity_get, entity_lookup_by_alias, entity_lookup_by_name_tag, entity_mention_record,
    entity_resolve_or_create, relation_create, relation_list_from, relation_list_to,
    statement_create, statement_list, DeclScope, EntityOpError, MentionKeyError, MentionWrite,
    MetadataDb, RelationAttribution, RelationListFilter, RowScope, StatementListFilter, SubjectId,
};

const NS: &str = "acme";
const NOW: u64 = 1_700_000_000_000_000_000;
const SEC: u64 = 1_000_000_000;

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}

fn bob() -> SubjectId {
    SubjectId::from_bytes([2; 16])
}

/// A keystore with the space key, the space payload key a claim is sealed
/// under, and both subjects' data keys minted, and a store whose entity graph reads it.
fn deployment(dir: &tempfile::TempDir) -> (Arc<Keys>, MetadataDb) {
    let signer = LogSigner::generate().unwrap();
    let keystore = Keystore::open(
        &dir.path().join("keystore"),
        Arc::new(MemoryReplica::new()),
        LogVerifier::from_bytes(signer.verifier().as_bytes()).unwrap(),
    )
    .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let keys = Arc::new(KeystoreEntityKeys::for_space(keystore, ring, scope()));
    keys.mint_space_key().unwrap();
    keys.mint_space_payload_key().unwrap();
    keys.mint_subject(alice()).unwrap();
    keys.mint_subject(bob()).unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(keys.clone());
    (keys, db)
}

fn mention(subject: SubjectId, memory: u128, at: u64, spelling: &str) -> MentionWrite {
    MentionWrite::named(
        subject,
        SessionId::NONE,
        MemoryId::from_raw(memory),
        at,
        spelling,
    )
}

fn name_it(db: &MetadataDb, keys: &Keys, memory: u128, at: u64, spelling: &str) -> EntityId {
    let wtxn = FixtureGraphWrite::begin(db, scope(), at);
    let id = entity_resolve_or_create(
        &wtxn,
        keys,
        scope(),
        EntityId::new(),
        EntityType::PERSON_ID,
        &mention(alice(), memory, at, spelling),
    )
    .unwrap();
    wtxn.publish();
    id
}

/// A claim about `subject`, citing one live source memory.
fn claim_about(db: &MetadataDb, subject: EntityId) -> StatementId {
    let wtxn = FixtureGraphWrite::begin(db, scope(), NOW);
    let memory = MemoryId::pack(1, SessionId::NONE.into(), 0);
    let row = MemoryMetadata::new_active(
        memory,
        scope().namespace(),
        scope().space(),
        SessionId::NONE,
        memory.slot(),
        memory.version(),
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        NOW,
    );
    wtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&memory.to_be_bytes(), &row)
        .unwrap();
    memory_scope_index_put(
        &wtxn,
        scope().namespace_id,
        scope().space_id_bytes,
        memory.to_be_bytes(),
    )
    .unwrap();
    let predicate = predicate_intern_or_get(&wtxn, DeclScope::base(NS), "prefers", 0, NOW).unwrap();
    let statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Preference,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text("tea".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            memory,
            brain_core::SourceGroup::from_group_id(1),
            1.0,
            0,
            ExtractorId::default(),
        )]),
        ExtractorId::default(),
        NOW,
        0,
    );
    let id = statement_create(&wtxn, scope(), SessionId::NONE, &statement, NOW).unwrap();
    wtxn.publish();
    id
}

fn relate(db: &MetadataDb, from: EntityId, to: EntityId) -> RelationId {
    let wtxn = FixtureGraphWrite::begin(db, scope(), NOW);
    let ty = relation_type_intern_or_get(&wtxn, DeclScope::base(NS), "works_at", 0, NOW).unwrap();
    let relation = Relation::new_root(
        RelationId::new(),
        ty,
        from,
        to,
        0.9,
        vec![],
        ExtractorId::from(0),
        NOW,
        false,
    );
    let id = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        &relation,
        NOW,
    )
    .unwrap();
    wtxn.publish();
    id
}

/// Stage, log at the next WAL position, and apply one rotation.
fn rotate(db: &MetadataDb, keys: &Keys) -> RotationApplied {
    rotate_space_key(db, &keys.custody(), NOW + 100 * SEC).unwrap()
}

fn lookup(db: &MetadataDb, keys: &Keys, name: &str) -> Option<EntityId> {
    let rtxn = db.read_txn().unwrap();
    entity_lookup_by_name_tag(&rtxn, keys, scope(), EntityType::PERSON_ID, name).unwrap()
}

fn alias(db: &MetadataDb, keys: &Keys, name: &str) -> Vec<EntityId> {
    let rtxn = db.read_txn().unwrap();
    entity_lookup_by_alias(&rtxn, keys, scope(), EntityType::PERSON_ID, name).unwrap()
}

/// The generation and rotation the space's tags were last re-keyed by in
/// the store's current snapshot.
fn applied_rotation(db: &MetadataDb) -> Option<(u32, RotationId)> {
    db.read_txn()
        .unwrap()
        .applied_rotation(scope())
        .unwrap()
        .map(|applied| (applied.generation().get(), applied.rotation()))
}

/// The WAL position the space's latest publication sits at.
fn published_at(db: &MetadataDb) -> Option<(u64, u32)> {
    let rtxn = db.read_txn().unwrap();
    brain_metadata::VersionRead::open(&rtxn, scope(), None)
        .unwrap()
        .record()
        .map(|stamp| stamp.wal_order())
}

/// Alice Smith, with Bob's alias "Ally".
fn seed(db: &MetadataDb, keys: &Keys) -> EntityId {
    let id = name_it(db, keys, 1, NOW, "Alice Smith");
    let wtxn = FixtureGraphWrite::begin(db, scope(), NOW + 2 * SEC);
    entity_mention_record(&wtxn, keys, id, &mention(bob(), 3, NOW + 2 * SEC, "Ally")).unwrap();
    wtxn.publish();
    id
}

#[test]
fn after_a_rotation_every_entity_is_found_by_every_name_and_alias_and_its_relations_and_claims_resolve(
) {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let person = EntityType::PERSON_ID;

    let alice_row = name_it(&db, &keys, 1, NOW, "Alice Smith");
    let globex = name_it(&db, &keys, 2, NOW + SEC, "Globex");
    {
        let wtxn = FixtureGraphWrite::begin(&db, scope(), NOW + 2 * SEC);
        entity_mention_record(
            &wtxn,
            keys.as_ref(),
            alice_row,
            &mention(bob(), 3, NOW + 2 * SEC, "Ally"),
        )
        .unwrap();
        wtxn.publish();
    }
    let works_at = relate(&db, alice_row, globex);
    let prefers = claim_about(&db, alice_row);

    rotate(&db, &keys);
    rotate(&db, &keys);

    let rtxn = db.read_txn().unwrap();
    for (name, id) in [("Alice Smith", alice_row), ("Globex", globex)] {
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person, name).unwrap(),
            Some(id),
            "{name} is found by its name under the rotated key"
        );
    }
    assert_eq!(
        entity_lookup_by_alias(&rtxn, keys.as_ref(), scope(), person, "Ally").unwrap(),
        vec![alice_row],
        "an alias is found under the rotated key"
    );

    let filter = RelationListFilter::default();
    assert!(
        relation_list_from(&rtxn, scope(), alice_row, &filter)
            .unwrap()
            .iter()
            .any(|row| row.id == works_at),
        "a relation is read from its source entity"
    );
    assert!(
        relation_list_to(&rtxn, scope(), globex, &filter)
            .unwrap()
            .iter()
            .any(|row| row.id == works_at),
        "a relation is read from its target entity"
    );
    let claims = statement_list(
        &rtxn,
        scope(),
        &StatementListFilter {
            subject: Some(alice_row),
            ..StatementListFilter::default()
        },
    )
    .unwrap();
    assert!(
        claims.iter().any(|row| row.id == prefers),
        "a claim is read by its subject entity"
    );
}

#[test]
fn a_rotation_applies_to_an_idle_space_whose_last_frame_settled_empty() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let empty = next_wal_position(&db, scope());
    db.statement_write_txn()
        .unwrap()
        .commit_empty_record_frame(scope(), empty, NOW + 3 * SEC)
        .unwrap();

    let custody = keys.custody();
    let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();
    let at = next_wal_position(&db, scope());
    assert!(
        at > empty,
        "the rotation takes the position after the empty frame"
    );
    let applied = staged
        .logged(brain_storage::wal::DurableLsn::fixture(at), NOW + 4 * SEC)
        .apply(&db, &custody)
        .unwrap();
    assert!(
        matches!(applied, RotationApplied::Rotated { .. }),
        "{applied:?}"
    );
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(
        published_at(&db),
        Some((at.raw(), 0)),
        "the re-keyed bindings are published at the rotation's own position"
    );
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
    assert_eq!(alias(&db, &keys, "Ally"), vec![alice_row]);
    assert_eq!(
        name_it(&db, &keys, 9, NOW + 5 * SEC, "Alice Smith"),
        alice_row,
        "a later write finds the entity instead of creating a duplicate"
    );
}

#[test]
fn writes_before_and_after_a_rotation_resolve_to_one_entity_per_name() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let carol = name_it(&db, &keys, 4, NOW + 3 * SEC, "Carol");

    rotate(&db, &keys);

    assert_eq!(name_it(&db, &keys, 5, NOW + 200 * SEC, "Carol"), carol);
    assert_eq!(
        name_it(&db, &keys, 6, NOW + 201 * SEC, "Alice Smith"),
        alice_row
    );
    let dave = name_it(&db, &keys, 7, NOW + 202 * SEC, "Dave");
    assert_ne!(dave, carol);

    rotate(&db, &keys);

    assert_eq!(keys.space_key_generation(), Some(3));
    for (name, id) in [("Alice Smith", alice_row), ("Carol", carol), ("Dave", dave)] {
        assert_eq!(lookup(&db, &keys, name), Some(id), "{name}");
    }
    assert_eq!(alias(&db, &keys, "Ally"), vec![alice_row]);
    assert_eq!(name_it(&db, &keys, 8, NOW + 300 * SEC, "Dave"), dave);
}

#[test]
fn applying_a_rotation_record_again_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let custody = keys.custody();
    let logged = StagedSpaceKeyRotation::stage(&custody)
        .unwrap()
        .logged(durable_wal_position(&db, scope()), NOW + 10 * SEC);

    assert!(matches!(
        logged.apply(&db, &custody).unwrap(),
        RotationApplied::Rotated { .. }
    ));
    let published = published_at(&db);
    let generation = applied_rotation(&db);
    assert_eq!(generation, Some((2, logged.rotation())));

    for _ in 0..2 {
        assert!(matches!(
            logged.apply(&db, &custody).unwrap(),
            RotationApplied::AlreadyApplied(brain_crypto::RotationCompletion::AlreadyActive {
                generation: 2
            })
        ));
    }
    assert_eq!(published_at(&db), published, "no second publication");
    assert_eq!(applied_rotation(&db), generation);
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
    assert_eq!(alias(&db, &keys, "Ally"), vec![alice_row]);
}

#[test]
fn a_second_rotation_is_refused_while_the_first_is_incomplete() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let custody = keys.custody();
    let first = StagedSpaceKeyRotation::stage(&custody).unwrap();

    let refused = rotate_space_key(&db, &custody, NOW + 20 * SEC).unwrap_err();
    assert!(
        matches!(refused, SpaceKeyRotationError::InFlight(held) if held == scope()),
        "the first rotation holds the space's turn: {refused:?}"
    );
    let other_holder = keys.custody();
    let refused = rotate_space_key(&db, &other_holder, NOW + 20 * SEC).unwrap_err();
    assert!(
        matches!(
            refused,
            SpaceKeyRotationError::Keystore(KeystoreError::RotationPending { rotation, .. })
                if rotation == first.rotation()
        ),
        "the keystore refuses a second staging: {refused:?}"
    );
    assert_eq!(keys.space_key_generation(), Some(1));
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));

    let applied = first
        .logged(durable_wal_position(&db, scope()), NOW + 21 * SEC)
        .apply(&db, &custody)
        .unwrap();
    assert!(matches!(applied, RotationApplied::Rotated { .. }));
    assert_eq!(custody.staged(), None);
    assert!(matches!(
        rotate(&db, &keys),
        RotationApplied::Rotated { .. }
    ));
    assert_eq!(keys.space_key_generation(), Some(3));
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
}

#[test]
fn a_rotation_of_a_space_with_no_entities_activates_the_new_generation() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    match rotate(&db, &keys) {
        RotationApplied::Rotated { tags, rotated } => {
            assert_eq!(tags.rewritten, 0);
            assert_eq!(rotated.to_generation, 2);
        }
        other => panic!("{other:?}"),
    }
    let carol = name_it(&db, &keys, 1, NOW + 200 * SEC, "Carol");
    assert_eq!(lookup(&db, &keys, "Carol"), Some(carol));
}

#[test]
fn a_snapshot_opened_before_a_rotation_still_finds_every_name_and_alias_after_it_activates() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let before = db.read_txn().unwrap();
    assert!(matches!(
        rotate(&db, &keys),
        RotationApplied::Rotated { .. }
    ));
    assert_eq!(keys.space_key_generation(), Some(2));

    assert_eq!(
        entity_lookup_by_name_tag(
            &before,
            keys.as_ref(),
            scope(),
            EntityType::PERSON_ID,
            "Alice Smith"
        )
        .unwrap(),
        Some(alice_row),
        "the snapshot's tags are on the retired generation and are computed under it"
    );
    assert_eq!(
        entity_lookup_by_alias(
            &before,
            keys.as_ref(),
            scope(),
            EntityType::PERSON_ID,
            "Ally"
        )
        .unwrap(),
        vec![alice_row]
    );
    assert_eq!(
        entity_get(&before, keys.as_ref(), alice_row)
            .unwrap()
            .unwrap()
            .canonical_name
            .as_deref(),
        Some("Alice Smith")
    );
    drop(before);
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
    assert_eq!(alias(&db, &keys, "Ally"), vec![alice_row]);
}

#[test]
fn a_snapshot_two_rotations_old_is_refused_rather_than_answered_under_another_key() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let oldest = db.read_txn().unwrap();
    rotate(&db, &keys);
    rotate(&db, &keys);
    assert_eq!(keys.space_key_generation(), Some(3));
    assert!(matches!(
        entity_lookup_by_name_tag(
            &oldest,
            keys.as_ref(),
            scope(),
            EntityType::PERSON_ID,
            "Alice Smith"
        ),
        Err(EntityOpError::Key(
            MentionKeyError::TagGenerationUnavailable { generation: 1 }
        ))
    ));
    drop(oldest);
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
}

// ---------------------------------------------------------------------------
// Crash and recovery: the logged rotation record replayed into a reopened
// store and keystore.
// ---------------------------------------------------------------------------

use brain_crypto::{RotationCompletion, RotationId, RotationTagKeys, StagedRotation};
use brain_metadata::entity::rotation::{
    purge_tag_generation, reconcile_space_key_rotation, LoggedSpaceKeyRotation, RotationReconciled,
    RotationTurns,
};
use brain_storage::wal::record::Lsn;

/// A deployment whose keystore and store can be closed and reopened, as a
/// crash and a restart do.
struct Restartable {
    dir: tempfile::TempDir,
    replica: Arc<MemoryReplica>,
    signer: LogSigner,
    kek: zeroize::Zeroizing<[u8; brain_crypto::KEK_LEN]>,
}

impl Restartable {
    fn new() -> Self {
        let d = Self {
            dir: tempfile::tempdir().unwrap(),
            replica: Arc::new(MemoryReplica::new()),
            signer: LogSigner::generate().unwrap(),
            kek: generate_kek().unwrap(),
        };
        let keys = d.keys();
        keys.mint_space_key().unwrap();
        keys.mint_space_payload_key().unwrap();
        keys.mint_subject(alice()).unwrap();
        keys.mint_subject(bob()).unwrap();
        d
    }

    /// The keystore, opened from its state file.
    fn keys(&self) -> Arc<Keys> {
        let keystore = Keystore::open(
            &self.dir.path().join("keystore"),
            Arc::clone(&self.replica),
            LogVerifier::from_bytes(self.signer.verifier().as_bytes()).unwrap(),
        )
        .unwrap();
        let ring = KeyRing::new(1, self.kek.as_ref()).unwrap();
        Arc::new(KeystoreEntityKeys::for_space(keystore, ring, scope()))
    }

    /// The store, opened from its file, reading `keys`.
    fn store(&self, keys: &Arc<Keys>) -> Arc<MetadataDb> {
        Arc::new(
            brain_metadata::test_support::open_fixture_store(
                self.dir.path().join("meta.redb"),
                brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
            )
            .with_entity_keys(keys.clone()),
        )
    }

    /// Make `rotation`'s record durable at `at`, as the WAL does: the one
    /// rotation record this deployment's log holds.
    fn log(&self, rotation: &StagedSpaceKeyRotation, at: Lsn) {
        let mut record = Vec::with_capacity(28);
        record.extend_from_slice(&at.raw().to_le_bytes());
        record.extend_from_slice(rotation.rotation().as_bytes());
        record.extend_from_slice(&rotation.target_generation().to_le_bytes());
        std::fs::write(self.dir.path().join("rotation.log"), record).unwrap();
    }

    /// Replay the logged rotation record into `db` through `keys`' custody,
    /// as a restart does before the space serves, and answer the refusal
    /// replay stops on. A log with no rotation record replays nothing.
    fn replay(&self, db: &MetadataDb, keys: &Keys) -> Result<(), SpaceKeyRotationError> {
        let Ok(record) = std::fs::read(self.dir.path().join("rotation.log")) else {
            return Ok(());
        };
        let lsn = Lsn(u64::from_le_bytes(record[..8].try_into().unwrap()));
        let rotation = RotationId::from_bytes(record[8..24].try_into().unwrap());
        let to = u32::from_le_bytes(record[24..28].try_into().unwrap());
        let logged = LoggedSpaceKeyRotation::replayed(
            scope(),
            rotation,
            to,
            brain_storage::wal::DurableLsn::fixture(lsn),
            NOW + 50 * SEC,
        )
        .unwrap();
        match logged.apply(db, &keys.custody()) {
            Ok(_) | Err(SpaceKeyRotationError::Refused { .. }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Replay the log into `db`; it must not stop.
    fn recover(&self, db: &MetadataDb, keys: &Keys) {
        self.replay(db, keys).unwrap();
    }
}

/// Where a simulated crash stops a rotation's apply.
#[derive(Clone, Copy)]
enum CrashAt {
    /// After the re-key, before the index commits: the transaction is lost.
    BeforeIndexCommit,
    /// After the index commits, before the keystore activates.
    BeforeActivation,
}

/// A custody whose activation crashes at one point.
struct Crashing<'a> {
    inner: &'a dyn SpaceKeyCustody,
    at: CrashAt,
}

impl SpaceKeyCustody for Crashing<'_> {
    fn scope(&self) -> RowScope {
        self.inner.scope()
    }
    fn turns(&self) -> &RotationTurns {
        self.inner.turns()
    }
    fn stage(&self) -> Result<StagedRotation, KeystoreError> {
        self.inner.stage()
    }
    fn staged(&self) -> Option<StagedRotation> {
        self.inner.staged()
    }
    fn active_generation(&self) -> Option<u32> {
        self.inner.active_generation()
    }
    fn tag_keys(&self, rotation: RotationId, to: u32) -> Result<RotationTagKeys, KeystoreError> {
        self.inner.tag_keys(rotation, to)
    }
    fn drop_retired(&self) {
        self.inner.drop_retired();
    }
    fn activate(
        &self,
        _rotation: RotationId,
        _to: u32,
        publish: &mut dyn FnMut() -> Result<(), SpaceKeyRotationError>,
    ) -> Result<RotationCompletion, SpaceKeyRotationError> {
        if matches!(self.at, CrashAt::BeforeActivation) {
            publish()?;
        }
        Err(KeystoreError::State {
            path: "simulated crash".into(),
            source: std::io::Error::other("simulated crash"),
        }
        .into())
    }
    fn abandon(&self, rotation: RotationId) -> Result<bool, KeystoreError> {
        self.inner.abandon(rotation)
    }
    fn mentions(&self) -> &dyn brain_metadata::SubjectDataKeys {
        self.inner.mentions()
    }
}

/// What a space holds before its rotation: Alice Smith aliased "Ally", her
/// employer, a relation between them and a claim about her.
struct Seeded {
    alice: EntityId,
    globex: EntityId,
    works_at: RelationId,
    prefers: StatementId,
}

fn seed_graph(db: &MetadataDb, keys: &Keys) -> Seeded {
    let alice = seed(db, keys);
    let globex = name_it(db, keys, 2, NOW + SEC, "Globex");
    Seeded {
        alice,
        globex,
        works_at: relate(db, alice, globex),
        prefers: claim_about(db, alice),
    }
}

/// Log `rotation`'s record at the position after the seeded history, as
/// the WAL places it, and answer that position.
fn log_history(d: &Restartable, db: &MetadataDb, rotation: &StagedSpaceKeyRotation) -> Lsn {
    let at = next_wal_position(db, scope());
    d.log(rotation, at);
    at
}

/// After recovery and reconciliation: the space is on generation 2 with
/// nothing staged, every name, alias, relation and claim resolves, and a
/// later write of a known name finds its entity.
fn assert_recovered_on_the_new_generation(d: &Restartable, rotation: RotationId, seeded: &Seeded) {
    let keys = d.keys();
    let db = d.store(&keys);
    d.recover(&db, &keys);
    let custody = keys.custody();
    assert_eq!(
        reconcile_space_key_rotation(&*db, &custody).unwrap(),
        RotationReconciled::Nothing,
        "replay settled the rotation"
    );
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(custody.staged(), None);
    assert_eq!(
        applied_rotation(&db),
        Some((2, rotation)),
        "the index and the keystore are on one generation"
    );
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(seeded.alice));
    assert_eq!(lookup(&db, &keys, "Globex"), Some(seeded.globex));
    assert_eq!(alias(&db, &keys, "Ally"), vec![seeded.alice]);
    {
        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter::default();
        assert!(relation_list_from(&rtxn, scope(), seeded.alice, &filter)
            .unwrap()
            .iter()
            .any(|row| row.id == seeded.works_at));
        assert!(relation_list_to(&rtxn, scope(), seeded.globex, &filter)
            .unwrap()
            .iter()
            .any(|row| row.id == seeded.works_at));
        let claims = statement_list(
            &rtxn,
            scope(),
            &StatementListFilter {
                subject: Some(seeded.alice),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert!(claims.iter().any(|row| row.id == seeded.prefers));
    }
    assert_eq!(
        name_it(&db, &keys, 9, NOW + 500 * SEC, "Alice Smith"),
        seeded.alice,
        "a write after recovery finds the entity instead of creating a duplicate"
    );
}

/// Seed, stage and log a rotation, then crash at `crash` (`None`: after
/// the record is durable and before any apply).
fn crash_rotation(crash: Option<CrashAt>) -> (Restartable, RotationId, Seeded) {
    let d = Restartable::new();
    let keys = d.keys();
    let db = d.store(&keys);
    let seeded = seed_graph(&db, &keys);
    let custody = keys.custody();
    let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();
    let rotation = staged.rotation();
    let at = log_history(&d, &db, &staged);
    if let Some(crash) = crash {
        let crashing = Crashing {
            inner: &custody,
            at: crash,
        };
        staged
            .logged(brain_storage::wal::DurableLsn::fixture(at), NOW + 50 * SEC)
            .apply(&*db, &crashing)
            .unwrap_err();
    }
    assert_eq!(
        keys.space_key_generation(),
        Some(1),
        "the crash left the old key active"
    );
    (d, rotation, seeded)
}

#[test]
fn a_crash_after_the_rotation_is_logged_and_before_it_applies_recovers_on_the_new_generation() {
    let (d, rotation, seeded) = crash_rotation(None);
    assert_recovered_on_the_new_generation(&d, rotation, &seeded);
}

#[test]
fn a_crash_mid_apply_before_the_index_commits_recovers_on_the_new_generation() {
    let (d, rotation, seeded) = crash_rotation(Some(CrashAt::BeforeIndexCommit));
    {
        let keys = d.keys();
        let db = d.store(&keys);
        assert_eq!(
            applied_rotation(&db),
            None,
            "the lost transaction left the index on the old key"
        );
        assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(seeded.alice));
    }
    assert_recovered_on_the_new_generation(&d, rotation, &seeded);
}

#[test]
fn a_crash_between_the_index_commit_and_the_key_activation_recovers_on_the_new_generation() {
    let (d, rotation, seeded) = crash_rotation(Some(CrashAt::BeforeActivation));
    {
        let keys = d.keys();
        let db = d.store(&keys);
        assert_eq!(
            applied_rotation(&db),
            Some((2, rotation)),
            "the index committed before the crash"
        );
        assert_eq!(keys.custody().staged().map(|s| s.rotation), Some(rotation));
    }
    assert_recovered_on_the_new_generation(&d, rotation, &seeded);
}

#[test]
fn reconciling_a_committed_index_activates_its_rotation_without_replay() {
    let (d, rotation, seeded) = crash_rotation(Some(CrashAt::BeforeActivation));
    let keys = d.keys();
    let db = d.store(&keys);
    match reconcile_space_key_rotation(&*db, &keys.custody()).unwrap() {
        RotationReconciled::Activated(RotationCompletion::Activated(rotated)) => {
            assert_eq!(rotated.to_generation, 2);
        }
        other => panic!("the index is on the staged rotation, so it activates: {other:?}"),
    }
    assert_eq!(applied_rotation(&db), Some((2, rotation)));
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(seeded.alice));
    assert_eq!(alias(&db, &keys, "Ally"), vec![seeded.alice]);
}

#[test]
fn a_crash_after_the_rotation_completed_replays_it_as_a_no_op() {
    let d = Restartable::new();
    let (rotation, seeded, published) = {
        let keys = d.keys();
        let db = d.store(&keys);
        let seeded = seed_graph(&db, &keys);
        let custody = keys.custody();
        let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();
        let rotation = staged.rotation();
        let at = log_history(&d, &db, &staged);
        assert!(matches!(
            staged
                .logged(brain_storage::wal::DurableLsn::fixture(at), NOW + 50 * SEC)
                .apply(&*db, &custody)
                .unwrap(),
            RotationApplied::Rotated { .. }
        ));
        (rotation, seeded, published_at(&db))
    };
    assert_recovered_on_the_new_generation(&d, rotation, &seeded);
    let keys = d.keys();
    let db = d.store(&keys);
    let after_first = published_at(&db);
    assert_ne!(
        after_first, published,
        "the later write published after the rotation"
    );
    d.recover(&db, &keys);
    assert_eq!(
        published_at(&db),
        after_first,
        "a second replay changes nothing"
    );
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(seeded.alice));
}

#[test]
fn a_rotation_staged_and_never_logged_is_abandoned_on_recovery() {
    let d = Restartable::new();
    let seeded = {
        let keys = d.keys();
        let db = d.store(&keys);
        let seeded = seed_graph(&db, &keys);
        StagedSpaceKeyRotation::stage(&keys.custody()).unwrap();
        seeded
    };
    let keys = d.keys();
    let db = d.store(&keys);
    d.recover(&db, &keys);
    let custody = keys.custody();
    assert!(matches!(
        reconcile_space_key_rotation(&*db, &custody).unwrap(),
        RotationReconciled::Abandoned(_)
    ));
    assert_eq!(
        keys.space_key_generation(),
        Some(1),
        "the old generation stays active"
    );
    assert_eq!(custody.staged(), None);
    assert_eq!(applied_rotation(&db), None);
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(seeded.alice));
    assert_eq!(alias(&db, &keys, "Ally"), vec![seeded.alice]);
    assert_eq!(
        name_it(&db, &keys, 9, NOW + 500 * SEC, "Alice Smith"),
        seeded.alice
    );
}

/// A custody that, between publishing the re-keyed index and activating the
/// keystore, lets `write` run, as a write admitted in that window does.
struct Racing<'a> {
    inner: &'a dyn SpaceKeyCustody,
    write: &'a (dyn Fn() + Sync),
}

impl SpaceKeyCustody for Racing<'_> {
    fn scope(&self) -> RowScope {
        self.inner.scope()
    }
    fn turns(&self) -> &RotationTurns {
        self.inner.turns()
    }
    fn stage(&self) -> Result<StagedRotation, KeystoreError> {
        self.inner.stage()
    }
    fn staged(&self) -> Option<StagedRotation> {
        self.inner.staged()
    }
    fn active_generation(&self) -> Option<u32> {
        self.inner.active_generation()
    }
    fn tag_keys(&self, rotation: RotationId, to: u32) -> Result<RotationTagKeys, KeystoreError> {
        self.inner.tag_keys(rotation, to)
    }
    fn drop_retired(&self) {
        self.inner.drop_retired();
    }
    fn activate(
        &self,
        rotation: RotationId,
        to: u32,
        publish: &mut dyn FnMut() -> Result<(), SpaceKeyRotationError>,
    ) -> Result<RotationCompletion, SpaceKeyRotationError> {
        publish()?;
        (self.write)();
        self.inner.activate(rotation, to, &mut || Ok(()))
    }
    fn abandon(&self, rotation: RotationId) -> Result<bool, KeystoreError> {
        self.inner.abandon(rotation)
    }
    fn mentions(&self) -> &dyn brain_metadata::SubjectDataKeys {
        self.inner.mentions()
    }
}

#[test]
fn a_write_between_the_index_commit_and_the_key_activation_tags_under_the_index_generation() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let custody = keys.custody();
    let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();
    let at = next_wal_position(&db, scope());
    let in_window = std::sync::Mutex::new(None);
    let write = || {
        assert_eq!(
            keys.space_key_generation(),
            Some(1),
            "the keystore has not activated yet"
        );
        let known = name_it(&db, &keys, 7, NOW + 60 * SEC, "Alice Smith");
        let fresh = name_it(&db, &keys, 8, NOW + 61 * SEC, "Dana Reyes");
        *in_window.lock().unwrap() = Some((known, fresh));
    };
    let racing = Racing {
        inner: &custody,
        write: &write,
    };
    assert!(matches!(
        staged
            .logged(brain_storage::wal::DurableLsn::fixture(at), NOW + 50 * SEC)
            .apply(&db, &racing)
            .unwrap(),
        RotationApplied::Rotated { .. }
    ));
    let (known, dana) = in_window
        .into_inner()
        .unwrap()
        .expect("the window write ran");
    assert_eq!(known, alice_row, "a known name resolves to its entity");
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(
        lookup(&db, &keys, "Dana Reyes"),
        Some(dana),
        "the window write's tag is on the generation that activated"
    );
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
    assert_eq!(alias(&db, &keys, "Ally"), vec![alice_row]);
}

#[test]
fn a_failed_activation_leaves_writes_resolving_on_the_index_generation_until_reconcile() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let custody = keys.custody();
    let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();
    let rotation = staged.rotation();
    let at = next_wal_position(&db, scope());
    let crashing = Crashing {
        inner: &custody,
        at: CrashAt::BeforeActivation,
    };
    match staged
        .logged(brain_storage::wal::DurableLsn::fixture(at), NOW + 50 * SEC)
        .apply(&db, &crashing)
    {
        Err(SpaceKeyRotationError::ActivationPending {
            rotation: pending, ..
        }) => {
            assert_eq!(pending, rotation);
        }
        other => panic!("the index committed and the key did not activate: {other:?}"),
    }
    assert_eq!(keys.space_key_generation(), Some(1));
    assert_eq!(applied_rotation(&db), Some((2, rotation)));

    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
    assert_eq!(alias(&db, &keys, "Ally"), vec![alice_row]);
    assert_eq!(
        name_it(&db, &keys, 9, NOW + 60 * SEC, "Alice Smith"),
        alice_row,
        "a write in the window finds the entity instead of creating a duplicate"
    );
    let dana = name_it(&db, &keys, 10, NOW + 61 * SEC, "Dana Reyes");

    match reconcile_space_key_rotation(&db, &custody).unwrap() {
        RotationReconciled::Activated(RotationCompletion::Activated(rotated)) => {
            assert_eq!(rotated.to_generation, 2);
        }
        other => panic!("the index is on the staged rotation, so it activates: {other:?}"),
    }
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
    assert_eq!(lookup(&db, &keys, "Dana Reyes"), Some(dana));
    assert_eq!(
        name_it(&db, &keys, 11, NOW + 70 * SEC, "Alice Smith"),
        alice_row
    );
}

#[test]
fn a_rotation_record_of_a_space_purged_before_it_applied_is_consumed_and_recovery_boots() {
    let d = Restartable::new();
    let at = {
        let keys = d.keys();
        let db = d.store(&keys);
        seed_graph(&db, &keys);
        let staged = StagedSpaceKeyRotation::stage(&keys.custody()).unwrap();
        let at = log_history(&d, &db, &staged);
        keys.purge_space(&d.signer, 1_700_000_100_000).unwrap();
        at
    };
    let keys = d.keys();
    let db = d.store(&keys);
    d.replay(&db, &keys)
        .expect("a purged space's rotation never stops the boot");
    assert!(
        next_wal_position(&db, scope()).raw() > at.raw(),
        "the void rotation consumed its position"
    );
    assert_eq!(keys.space_key_generation(), None, "the space stays purged");
    assert_eq!(applied_rotation(&db), None);
    assert!(lookup_refused(&db, &keys));
}

#[test]
fn a_rotation_replayed_after_the_space_was_purged_keeps_the_space_purged() {
    let d = Restartable::new();
    {
        let keys = d.keys();
        let db = d.store(&keys);
        seed_graph(&db, &keys);
        let custody = keys.custody();
        let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();
        let at = log_history(&d, &db, &staged);
        staged
            .logged(brain_storage::wal::DurableLsn::fixture(at), NOW + 50 * SEC)
            .apply(&*db, &custody)
            .unwrap();
        keys.purge_space(&d.signer, 1_700_000_100_000).unwrap();
        let txn = db.write_txn().unwrap();
        purge_tag_generation(&txn, scope()).unwrap();
        txn.commit().unwrap();
    }
    let keys = d.keys();
    let db = d.store(&keys);
    d.replay(&db, &keys)
        .expect("a purged space's rotation never stops the boot");
    assert_eq!(keys.space_key_generation(), None, "the space stays purged");
    assert_eq!(applied_rotation(&db), None);
    assert!(lookup_refused(&db, &keys));
}

/// Whether a name lookup in the space is refused for want of its key.
fn lookup_refused(db: &MetadataDb, keys: &Keys) -> bool {
    let rtxn = db.read_txn().unwrap();
    matches!(
        entity_lookup_by_name_tag(&rtxn, keys, scope(), EntityType::PERSON_ID, "Alice Smith"),
        Err(EntityOpError::Key(MentionKeyError::NoSpaceKey))
    )
}

#[test]
fn a_reconcile_never_abandons_a_rotation_whose_holder_is_still_logging_it() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, db) = deployment(&dir);
    let alice_row = seed(&db, &keys);
    let custody = keys.custody();
    let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();

    let refused = reconcile_space_key_rotation(&db, &custody).unwrap_err();
    assert!(
        matches!(refused, SpaceKeyRotationError::InFlight(held) if held == scope()),
        "{refused:?}"
    );
    assert_eq!(
        custody.staged().map(|s| s.rotation),
        Some(staged.rotation())
    );

    let at = next_wal_position(&db, scope());
    assert!(matches!(
        staged
            .logged(brain_storage::wal::DurableLsn::fixture(at), NOW + 50 * SEC)
            .apply(&db, &custody)
            .unwrap(),
        RotationApplied::Rotated { .. }
    ));
    assert_eq!(
        reconcile_space_key_rotation(&db, &custody).unwrap(),
        RotationReconciled::Nothing,
        "the turn is free once the apply finished"
    );
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(lookup(&db, &keys, "Alice Smith"), Some(alice_row));
}
