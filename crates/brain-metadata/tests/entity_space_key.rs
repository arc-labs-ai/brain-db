//! The entity graph on the real space key, and the rotation that
//! re-keys it.
//!
//! Every test names the property it protects and asserts the mechanism:
//!
//! - a name tag is MAC'd under the space key, so it is stable within one
//!   space and agrees across no two spaces;
//! - destroying the space key makes every tag in it incomputable and
//!   every subject data key under it unopenable, in one act;
//! - a rotation re-derives every tag from the mentions, and the same
//!   name still resolves to the same entity id afterwards;
//! - a rotation staged and never applied, or applied with the custody of
//!   another space, leaves every old tag valid and the space on its old
//!   key;
//! - a space with no key refuses rather than defaulting to any key;
//! - a row with no surviving mention has no preimage, so a rotation
//!   hands it to collection instead of carrying it forward.

use std::sync::Arc;

use brain_core::{EntityId, EntityType, EntityTypeId, MemoryId, SessionId};
use brain_crypto::{generate_kek, KeyRing, Keystore, LogSigner, LogVerifier, MemoryReplica};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::entity::rotation::{
    reconcile_space_key_rotation, RotationApplied, RotationReconciled, SpaceKeyCustody,
    SpaceKeyRotationError, StagedSpaceKeyRotation,
};
use brain_metadata::test_support::{durable_wal_position, rotate_space_key, FixtureGraphWrite};
use brain_metadata::{
    entity_get, entity_identity_get, entity_lookup_by_alias, entity_lookup_by_name_tag,
    entity_mention_record, entity_resolve_or_create, name_tag_of, MentionKeyError, MentionWrite,
    MetadataDb, RowScope, SubjectDataKeys, SubjectId, TagGeneration,
};

const NOW: u64 = 1_700_000_000_000_000_000;
const SEC: u64 = 1_000_000_000;
const AT_MS: u64 = 1_700_000_000_000;

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

/// The space the rows are keyed on, and the one the keys are built for.
fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn other_scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xCD; 16])
}

fn person() -> EntityTypeId {
    EntityType::PERSON_ID
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}

fn bob() -> SubjectId {
    SubjectId::from_bytes([2; 16])
}

fn carol() -> SubjectId {
    SubjectId::from_bytes([3; 16])
}

/// A deployment: one destruction log, one key ring per keystore, and as
/// many spaces as a test mints keys for.
struct Deployment {
    dir: tempfile::TempDir,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
}

impl Deployment {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            signer: LogSigner::generate().unwrap(),
            replica: Arc::new(MemoryReplica::new()),
        }
    }

    /// A key source for `space`, with no space key minted yet.
    fn unkeyed(&self, space: RowScope) -> Arc<Keys> {
        let ks = Keystore::open(
            &self
                .dir
                .path()
                .join(format!("keystore-{:02x}", space.space_id_bytes[0])),
            Arc::clone(&self.replica),
            LogVerifier::from_bytes(self.signer.verifier().as_bytes()).unwrap(),
        )
        .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        Arc::new(KeystoreEntityKeys::for_space(ks, ring, space))
    }

    /// A key source for `space` with its space key minted and `subjects`
    /// data keys wrapped beneath it.
    fn keyed(&self, space: RowScope, subjects: &[SubjectId]) -> Arc<Keys> {
        let keys = self.unkeyed(space);
        keys.mint_space_key().unwrap();
        for s in subjects {
            keys.mint_subject(*s).unwrap();
        }
        keys
    }
}

/// A store whose entity graph reads the keystore.
fn store(keys: &Arc<Keys>) -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(keys.clone());
    (dir, db)
}

/// What a refused rotation says it could not do. A rotation that failed
/// for any other reason has no refusal to report, so the match is the
/// first half of the assertion.
fn refusal(err: &SpaceKeyRotationError) -> String {
    match err {
        SpaceKeyRotationError::Refused { source, .. } => source.to_string(),
        other => panic!("not a refused rotation: {other:?}"),
    }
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

/// Create or resolve one entity by name, with one mention.
fn name_it(
    db: &MetadataDb,
    keys: &Arc<Keys>,
    scope: RowScope,
    subject: SubjectId,
    memory: u128,
    at: u64,
    spelling: &str,
) -> EntityId {
    let wtxn = FixtureGraphWrite::begin(db, scope, at);
    let id = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope,
        EntityId::new(),
        person(),
        &mention(subject, memory, at, spelling),
    )
    .unwrap();
    wtxn.publish();
    id
}

/// The rotation, as a caller performs it: staged, logged at the next WAL
/// position and applied. Answers how many rows were re-keyed.
fn rotate(db: &MetadataDb, keys: &Arc<Keys>) -> Result<usize, SpaceKeyRotationError> {
    let custody = keys.custody();
    match rotate_space_key(db, &custody, NOW + 100 * SEC)? {
        RotationApplied::Rotated { tags, .. } => Ok(tags.rewritten),
        other => panic!("a logged rotation applies: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// §9a — the tag is keyed by the space key, and by nothing else.
// ---------------------------------------------------------------------------

#[test]
fn a_name_tag_from_the_space_key_is_stable_and_differs_across_two_spaces() {
    // The MAC key is derived from the space key, so the same name in two
    // spaces is two different index keys — which is what makes each
    // tenant's tag space private, and why no tag lookup can cross a
    // space boundary even inside one namespace.
    let d = Deployment::new();
    let here = d.keyed(scope(), &[alice()]);
    let there = d.keyed(other_scope(), &[alice()]);
    let (_dir, db) = store(&here);

    let id = name_it(&db, &here, scope(), alice(), 1, NOW, "Acme Corp");

    let tag_here = name_tag_of(here.as_ref(), TagGeneration::FIRST, person(), "Acme Corp").unwrap();
    assert_eq!(
        tag_here,
        name_tag_of(here.as_ref(), TagGeneration::FIRST, person(), "ACME  corp").unwrap(),
        "one space, one key, one tag — spellings that normalise alike are one entity"
    );
    assert_ne!(
        tag_here,
        name_tag_of(there.as_ref(), TagGeneration::FIRST, person(), "Acme Corp").unwrap(),
        "two space keys never agree on a tag"
    );

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, here.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        Some(id),
    );
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, there.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        None,
        "the other space's key computes a tag this index does not hold"
    );
}

#[test]
fn a_space_with_no_key_refuses_rather_than_defaulting_to_any_key() {
    // No fallback, in either direction: a write cannot name an entity
    // and a read cannot resolve one. A handle that invented a key would
    // file rows under a tag no later write computes.
    let d = Deployment::new();
    let keys = d.unkeyed(scope());
    let (_dir, db) = store(&keys);

    assert!(matches!(
        name_tag_of(keys.as_ref(), TagGeneration::FIRST, person(), "Acme Corp"),
        Err(brain_metadata::EntityOpError::Key(
            MentionKeyError::NoSpaceKey
        )),
    ));

    let wtxn = db.write_txn().unwrap();
    let refused = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(alice(), 1, NOW, "Acme Corp"),
    );
    assert!(matches!(
        refused,
        Err(brain_metadata::EntityOpError::Key(
            MentionKeyError::NoSpaceKey
        )),
    ));
}

#[test]
fn destroying_the_space_key_makes_every_tag_incomputable_and_every_mention_unreadable() {
    // A purge destroys the space key first, and that single act is what
    // makes the space's contents unrecoverable — before any row is
    // unlinked.
    let d = Deployment::new();
    let keys = d.keyed(scope(), &[alice()]);
    let (_dir, db) = store(&keys);
    let id = name_it(&db, &keys, scope(), alice(), 1, NOW, "Acme Corp");

    {
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, keys.as_ref(), id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Acme Corp")
        );
    }

    keys.purge_space(&d.signer, AT_MS).unwrap();

    assert!(matches!(
        name_tag_of(keys.as_ref(), TagGeneration::FIRST, person(), "Acme Corp"),
        Err(brain_metadata::EntityOpError::Key(
            MentionKeyError::NoSpaceKey
        )),
    ));
    assert!(
        !keys.holds_subject(alice()),
        "every subject data key under the space key dies with it"
    );
    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_get(&rtxn, keys.as_ref(), id)
            .unwrap()
            .unwrap()
            .canonical_name,
        None,
        "the row survives the purge as an unnamed row; the name does not"
    );
}

// ---------------------------------------------------------------------------
// §9a — the rotation, and the reindex that is its precondition.
// ---------------------------------------------------------------------------

#[test]
fn a_rotation_reindexes_the_tags_and_the_same_name_resolves_to_the_same_id() {
    // A new space key is a new MAC key, so every stored tag is
    // incomputable the moment it commits. The reindex re-derives each
    // one from the mentions, which is why resolution survives a
    // rotation at all — asserted by resolving the same name afterwards
    // AND by checking the index moved rather than kept both keys.
    let d = Deployment::new();
    let keys = d.keyed(scope(), &[alice(), bob()]);
    let (_dir, db) = store(&keys);

    let acme = name_it(&db, &keys, scope(), alice(), 1, NOW, "Acme Corp");
    let globex = name_it(&db, &keys, scope(), bob(), 2, NOW + SEC, "Globex");
    // A second spelling of Acme: an alias tag, which the reindex has to
    // carry across too or the alias stops resolving.
    {
        let wtxn = FixtureGraphWrite::begin(&db, scope(), NOW);
        entity_mention_record(
            &wtxn,
            keys.as_ref(),
            acme,
            &mention(bob(), 3, NOW + 2 * SEC, "Acme Corporation"),
        )
        .unwrap();
        wtxn.publish();
    }

    let tag_before =
        name_tag_of(keys.as_ref(), TagGeneration::FIRST, person(), "Acme Corp").unwrap();
    assert_eq!(keys.space_key_generation(), Some(1));

    assert_eq!(rotate(&db, &keys).unwrap(), 2, "both rows were re-keyed");
    assert_eq!(keys.space_key_generation(), Some(2));

    let tag_after = name_tag_of(
        keys.as_ref(),
        TagGeneration::from_keystore(2),
        person(),
        "Acme Corp",
    )
    .unwrap();
    assert_ne!(tag_before, tag_after, "the MAC key moved");

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        Some(acme),
        "the same name, the same entity id"
    );
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Globex").unwrap(),
        Some(globex),
    );
    assert_eq!(
        entity_lookup_by_alias(&rtxn, keys.as_ref(), scope(), person(), "Acme Corporation")
            .unwrap(),
        vec![acme],
        "an alias tag is re-derived from its mention like every other tag"
    );
    assert_eq!(
        entity_get(&rtxn, keys.as_ref(), acme)
            .unwrap()
            .unwrap()
            .canonical_name
            .as_deref(),
        Some("Acme Corp"),
        "a rotation rewrites no payload, so the rendered name is untouched"
    );
}

#[test]
fn a_rotation_staged_and_never_logged_leaves_the_old_tags_valid_and_is_abandoned() {
    // Staging persists the next generation and changes nothing else: until
    // its record applies, every tag is on the old key. Recovery drops a
    // staged rotation no applied record reached.
    let d = Deployment::new();
    let keys = d.keyed(scope(), &[alice()]);
    let (_dir, db) = store(&keys);
    let acme = name_it(&db, &keys, scope(), alice(), 1, NOW, "Acme Corp");
    let tag_before =
        name_tag_of(keys.as_ref(), TagGeneration::FIRST, person(), "Acme Corp").unwrap();
    let custody = keys.custody();

    let staged = StagedSpaceKeyRotation::stage(&custody).unwrap();
    assert_eq!(keys.space_key_generation(), Some(1), "still the old key");
    assert_eq!(
        name_tag_of(keys.as_ref(), TagGeneration::FIRST, person(), "Acme Corp").unwrap(),
        tag_before,
        "and therefore still the old tag"
    );
    let lookup = |db: &MetadataDb| {
        let rtxn = db.read_txn().unwrap();
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Acme Corp").unwrap()
    };
    assert_eq!(lookup(&db), Some(acme));
    assert!(
        matches!(
            reconcile_space_key_rotation(&db, &custody),
            Err(SpaceKeyRotationError::InFlight(held)) if held == scope()
        ),
        "a rotation still held by its stager is never abandoned"
    );

    let rotation = staged.rotation();
    drop(staged);
    match reconcile_space_key_rotation(&db, &custody).unwrap() {
        RotationReconciled::Abandoned(abandoned) => {
            assert_eq!(abandoned.rotation, rotation);
        }
        other => panic!("an unlogged rotation is abandoned: {other:?}"),
    }
    assert_eq!(custody.staged(), None);
    assert_eq!(keys.space_key_generation(), Some(1));
    assert_eq!(lookup(&db), Some(acme));

    assert_eq!(rotate(&db, &keys).unwrap(), 1, "a later rotation runs");
    assert_eq!(keys.space_key_generation(), Some(2));
    assert_eq!(lookup(&db), Some(acme));
}

#[test]
fn a_rotation_record_applied_with_another_spaces_custody_is_refused() {
    // A custody re-keys exactly one space. Applying a record through the
    // custody of another would re-key tags under keys that are not theirs.
    let d = Deployment::new();
    let keys = d.keyed(scope(), &[alice()]);
    let there = d.keyed(other_scope(), &[alice()]);
    let (_dir, db) = store(&keys);
    let acme = name_it(&db, &keys, scope(), alice(), 1, NOW, "Acme Corp");

    let custody = keys.custody();
    let logged = StagedSpaceKeyRotation::stage(&custody)
        .unwrap()
        .logged(durable_wal_position(&db, scope()), NOW + 10 * SEC);
    let err = logged.apply(&db, &there.custody()).unwrap_err();
    assert!(
        matches!(err, SpaceKeyRotationError::ForeignScope { .. }),
        "{err:?}"
    );
    assert_eq!(keys.space_key_generation(), Some(1));
    assert_eq!(there.space_key_generation(), Some(1));
    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        Some(acme),
    );
}

#[test]
fn a_custody_keys_exactly_the_space_its_keys_were_built_for() {
    // The custody's space is read off the keys, so no custody of one space
    // can be built over another space's keys.
    let d = Deployment::new();
    let here = d.keyed(scope(), &[alice()]);
    let there = d.keyed(other_scope(), &[alice()]);
    assert_eq!(here.custody().scope(), scope());
    assert_eq!(there.custody().scope(), other_scope());
}

#[test]
fn a_rotation_hands_a_row_with_no_surviving_mention_to_collection() {
    // Every subject that named it has been erased, so there is no
    // preimage to re-derive from and the row can never be named again.
    // Carrying its tag forward would leave an index key nothing can
    // compute.
    let d = Deployment::new();
    let keys = d.keyed(scope(), &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let only_alice = name_it(&db, &keys, scope(), alice(), 1, NOW, "Acme Corp");
    let survives = name_it(&db, &keys, scope(), bob(), 2, NOW + SEC, "Globex");

    keys.destroy_subject(&d.signer, alice(), AT_MS).unwrap();

    assert_eq!(
        rotate(&db, &keys).unwrap(),
        1,
        "only the row with a readable mention was re-keyed"
    );

    let rtxn = db.read_txn().unwrap();
    let row = entity_identity_get(&rtxn, only_alice).unwrap().unwrap();
    assert!(row.is_orphaned(), "marked for collection, not re-keyed");
    assert!(
        !row.has_name_tag(),
        "a row nothing can name holds no tag either"
    );
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        None,
        "and it resolves by no name"
    );
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Globex").unwrap(),
        Some(survives),
    );
}

#[test]
fn a_rotation_refuses_when_two_rows_would_claim_one_identity_tag() {
    // An erasure can move which mention is earliest, so two rows can end
    // up named the same thing. The uniqueness index is single-valued per
    // (scope, type), so deciding which one keeps the identity key is a
    // merge — and the rotation refuses rather than making that choice.
    let d = Deployment::new();
    let keys = d.keyed(scope(), &[alice(), bob(), carol()]);
    let (_dir, db) = store(&keys);

    let acme = name_it(&db, &keys, scope(), alice(), 1, NOW, "Acme Corp");
    let globex = name_it(&db, &keys, scope(), alice(), 2, NOW + SEC, "Globex");
    {
        let wtxn = FixtureGraphWrite::begin(&db, scope(), NOW);
        // Bob calls the Globex row "Acme Corp"; an alias, while Alice's
        // "Globex" is still the earliest surviving mention.
        entity_mention_record(
            &wtxn,
            keys.as_ref(),
            globex,
            &mention(bob(), 3, NOW + 2 * SEC, "Acme Corp"),
        )
        .unwrap();
        // Carol names the Acme row the same way Alice did.
        entity_mention_record(
            &wtxn,
            keys.as_ref(),
            acme,
            &mention(carol(), 4, NOW + 3 * SEC, "Acme Corp"),
        )
        .unwrap();
        wtxn.publish();
    }

    keys.destroy_subject(&d.signer, alice(), AT_MS).unwrap();

    let err = rotate(&db, &keys).unwrap_err();
    assert!(
        refusal(&err).contains("already names"),
        "the refusal is the uniqueness constraint, not a storage failure: {err}"
    );
    assert_eq!(keys.space_key_generation(), Some(1));
    assert_eq!(
        keys.custody().staged(),
        None,
        "a refused rotation abandons its staged generation"
    );

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        Some(acme),
        "nothing was rewritten: the refused reindex committed no transaction"
    );
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Globex").unwrap(),
        Some(globex),
    );
}

#[test]
fn a_rotation_keeps_a_person_and_a_place_spelled_alike_as_two_entities() {
    // The place's identity tag is its kind-qualified spelling, because the
    // person holds the plain one; the reindex re-derives each the same way,
    // so neither claims the other's tag and the plain spelling still names
    // both.
    use brain_metadata::entity::ops::{
        put_assertion_entity, put_kind_qualified_entity, OPEN_ASSERTION_ENTITY_TYPE,
    };
    let d = Deployment::new();
    let keys = d.keyed(scope(), &[alice()]);
    let (_dir, db) = store(&keys);
    let (person_id, place_id) = (EntityId::new(), EntityId::new());
    {
        let wtxn = FixtureGraphWrite::begin(&db, scope(), NOW);
        put_assertion_entity(
            &wtxn,
            keys.as_ref(),
            scope(),
            person_id,
            OPEN_ASSERTION_ENTITY_TYPE,
            brain_core::EntityKind::new("person").as_ref(),
            &mention(alice(), 1, NOW, "Paris"),
        )
        .unwrap();
        put_kind_qualified_entity(
            &wtxn,
            keys.as_ref(),
            scope(),
            place_id,
            OPEN_ASSERTION_ENTITY_TYPE,
            &brain_core::EntityKind::new("place").unwrap(),
            &mention(alice(), 2, NOW, "Paris"),
            brain_metadata::entity::ops::MentionOrder::Arrival,
        )
        .unwrap();
        wtxn.publish();
    }

    assert_eq!(rotate(&db, &keys).unwrap(), 2, "both rows were re-keyed");

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_lookup_by_name_tag(
            &rtxn,
            keys.as_ref(),
            scope(),
            OPEN_ASSERTION_ENTITY_TYPE,
            "Paris"
        )
        .unwrap(),
        Some(person_id),
    );
    assert_eq!(
        entity_lookup_by_alias(
            &rtxn,
            keys.as_ref(),
            scope(),
            OPEN_ASSERTION_ENTITY_TYPE,
            "Paris"
        )
        .unwrap(),
        vec![place_id],
    );
}
