//! A knowledge-space row survives one end user's erasure; an ordinary
//! space's row does not.
//!
//! A namespace's reserved KNOWLEDGE SPACE holds what is true for the whole
//! tenant. An entity named there and a relation asserted there name no
//! contributing end user, so their payloads seal under the **space-level
//! payload key** and no subject erasure reaches them. Every test here runs
//! through the real keystore, because the claim is about which key opens a
//! payload and a fixture that holds its keys in process proves nothing about
//! a destruction.
//!
//! What each test protects:
//!
//! - an entity CAN be created in the knowledge space, its mention names no
//!   subject, and a subject named there is **refused** rather than carried;
//!   an ordinary space takes a name written with no end user as the
//!   tenant's own, under its space-level payload key;
//! - erasing an end user who wrote into the knowledge space leaves the
//!   entity named, un-orphaned and resolvable, and leaves the relation's
//!   properties readable;
//! - the **same** end user's entity and relation in an ORDINARY space still
//!   lose their name and their properties — the existing guarantee, intact;
//! - the erasure sweep does not enumerate a knowledge-space mention, and
//!   cannot be pointed at one by naming the knowledge-base subject.

use brain_metadata::test_support::FixtureGraphWrite;
use redb::ReadableTable;
use std::sync::Arc;

use brain_core::{
    Cardinality, EntityId, EntityType, EntityTypeId, ExtractorId, MemoryId, Relation, RelationId,
    RelationTypeId, SessionId,
};
use brain_crypto::{
    generate_kek, KeyRing, Keystore, KeystoreError, LogSigner, LogVerifier, MemoryReplica,
};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::entity::lifecycle::entity_erase_subject_phase1;
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::tables::entity_mention::{
    mentions_of_subject_bounds, MentionSeal, ENTITY_MENTIONS_BY_SUBJECT_TABLE,
};
use brain_metadata::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use brain_metadata::{
    entity_identity_get, entity_lookup_by_name_tag, entity_mentions, entity_resolve_or_create,
    knowledge_space, relation_create, relation_properties, subject_erase_phase1, DeclScope,
    InMemorySpaceKeys, MentionKeyError, MentionWrite, MetadataDb, Phase1Error, RelationAttribution,
    RowScope, SubjectId,
};

const OWN_SPACE: &str = "prod";
const KNOWLEDGE: &str = "knowledge";
const NOW: u64 = 1_700_000_000_000_000_000;
const SEC: u64 = 1_000_000_000;
const AT_MS: u64 = 1_700_000_000_000;
const PROPERTIES: &[u8] = b"since=2024-03-01;weight=0.80";

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

fn namespace() -> u32 {
    brain_core::NamespaceId::SYSTEM.raw()
}

/// The caller's own space: an ordinary space, reached by a space string.
fn own_scope() -> RowScope {
    RowScope::from_bytes(namespace(), [0xAB; 16])
}

/// The namespace's reserved knowledge space, by the only construction that
/// names it.
fn knowledge_scope() -> RowScope {
    RowScope::from_bytes(namespace(), knowledge_space(namespace()))
}

fn person() -> EntityTypeId {
    EntityType::PERSON_ID
}

/// The end user whose erasure every test below runs.
fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}

/// One destruction log under separate custody, and a keystore per space.
struct Deployment {
    dir: tempfile::TempDir,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
    kek: [u8; 32],
}

impl Deployment {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            signer: LogSigner::generate().unwrap(),
            replica: Arc::new(MemoryReplica::new()),
            kek: *generate_kek().unwrap(),
        }
    }

    fn open_keystore(&self, space: &str) -> Result<Keystore<Arc<MemoryReplica>>, KeystoreError> {
        Keystore::open(
            &self.dir.path().join(format!("keystore-{space}")),
            Arc::clone(&self.replica),
            LogVerifier::from_bytes(self.signer.verifier().as_bytes()).unwrap(),
        )
    }

    /// A key source for `space` with its space key, its **space-level
    /// payload key** and a data key for each of `subjects`.
    fn keyed(&self, space: &str, subjects: &[SubjectId]) -> Arc<Keys> {
        let keys = Arc::new(KeystoreEntityKeys::for_space(
            self.open_keystore(space).unwrap(),
            KeyRing::new(1, &self.kek).unwrap(),
            labelled(space),
        ));
        keys.mint_space_key().unwrap();
        keys.mint_space_payload_key().unwrap();
        for s in subjects {
            keys.mint_subject(*s).unwrap();
        }
        keys
    }
}

fn store(keys: &Arc<Keys>) -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(keys.clone())
    .with_space_keys(Arc::new(InMemorySpaceKeys::new()));
    (dir, db)
}

/// Create or resolve one entity by name in `scope`, with one mention.
fn name_it(db: &MetadataDb, keys: &Arc<Keys>, scope: RowScope, mention: &MentionWrite) -> EntityId {
    let wtxn = FixtureGraphWrite::begin(db, scope, NOW);
    let id = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope,
        EntityId::new(),
        person(),
        mention,
    )
    .unwrap();
    wtxn.publish();
    id
}

fn intern_type(db: &MetadataDb, name: &str) -> RelationTypeId {
    let wtxn = db.write_txn().unwrap();
    let id = relation_type_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn relation(t: RelationTypeId, from: EntityId, to: EntityId, memory: u128) -> Relation {
    let mut r = Relation::new_root(
        RelationId::new(),
        t,
        from,
        to,
        0.9,
        vec![MemoryId::from_raw(memory)],
        ExtractorId::from(0),
        NOW,
        false,
    );
    r.properties_blob = PROPERTIES.to_vec();
    r
}

fn stored_relation(db: &MetadataDb, id: RelationId) -> Option<RelationMetadata> {
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let row = t.get(&id.to_bytes()).unwrap().map(|g| g.value());
    row
}

/// The name a read renders for `id`: the earliest surviving mention's
/// spelling, or `None` when no mention of it opens.
fn rendered_name(db: &MetadataDb, keys: &Arc<Keys>, id: EntityId) -> Option<String> {
    let rtxn = db.read_txn().unwrap();
    brain_metadata::entity_get(&rtxn, keys.as_ref(), id)
        .unwrap()
        .and_then(|e| e.canonical_name)
}

fn is_orphaned(db: &MetadataDb, id: EntityId) -> bool {
    let rtxn = db.read_txn().unwrap();
    entity_identity_get(&rtxn, id)
        .unwrap()
        .expect("the entity row is still there")
        .is_orphaned()
}

// ---------------------------------------------------------------------------
// A knowledge-space entity exists, and names no end user.
// ---------------------------------------------------------------------------

#[test]
fn a_knowledge_space_entity_is_created_and_its_mention_names_no_subject() {
    // Question one. The entity is created, it is readable, and the row that
    // carries its name is under the space-level payload key — which is the
    // whole claim, because that is the key no subject erasure reaches.
    let d = Deployment::new();
    let keys = d.keyed(KNOWLEDGE, &[alice()]);
    let (_dir, db) = store(&keys);

    let id = name_it(
        &db,
        &keys,
        knowledge_scope(),
        &MentionWrite::tenant_named(SessionId::NONE, MemoryId::from_raw(1), NOW, "Acme Corp"),
    );

    assert_eq!(rendered_name(&db, &keys, id).as_deref(), Some("Acme Corp"));

    let rtxn = db.read_txn().unwrap();
    let mentions = entity_mentions(&rtxn, id).unwrap();
    assert_eq!(mentions.len(), 1);
    assert_eq!(
        mentions[0].subject(),
        None,
        "a knowledge-space mention names no contributing end user"
    );
    assert!(
        mentions[0].sealed().is_space_keyed(),
        "and its spelling is under the space-level payload key, not a subject's"
    );
}

#[test]
fn a_knowledge_space_mention_refuses_a_subject_and_an_ordinary_one_takes_a_tenant_name() {
    // Naming an end user in the knowledge space would seal the tenant's
    // name under that one user's key, so it is refused. An ordinary space
    // takes a name written with no end user as the tenant's own: it names
    // no subject and seals under that space's payload key.
    let d = Deployment::new();
    let keys = d.keyed(KNOWLEDGE, &[alice()]);
    let (_dir, db) = store(&keys);

    let wtxn = db.write_txn().unwrap();
    let attributed = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        knowledge_scope(),
        EntityId::new(),
        person(),
        &MentionWrite::named(
            alice(),
            SessionId::NONE,
            MemoryId::from_raw(1),
            NOW,
            "Acme Corp",
        ),
    );
    assert!(
        matches!(
            attributed,
            Err(brain_metadata::entity::ops::EntityOpError::Key(
                MentionKeyError::SubjectScopeMismatch
            ))
        ),
        "a knowledge-space entity may not be named under one end user: {attributed:?}"
    );
    drop(wtxn);

    let own_keys = d.keyed(OWN_SPACE, &[alice()]);
    let (_own_dir, own_db) = store(&own_keys);
    let id = name_it(
        &own_db,
        &own_keys,
        own_scope(),
        &MentionWrite::tenant_named(SessionId::NONE, MemoryId::from_raw(1), NOW, "Acme Corp"),
    );
    assert_eq!(
        rendered_name(&own_db, &own_keys, id).as_deref(),
        Some("Acme Corp")
    );
    let rtxn = own_db.read_txn().unwrap();
    let mentions = entity_mentions(&rtxn, id).unwrap();
    assert_eq!(mentions.len(), 1);
    assert_eq!(
        mentions[0].subject(),
        None,
        "an ordinary space's tenant name names no contributing end user"
    );
    assert!(
        mentions[0].sealed().is_space_keyed(),
        "and its spelling is under the space-level payload key"
    );
}

#[test]
fn a_knowledge_space_relation_refuses_a_subject_and_an_ordinary_one_refuses_tenant_keying() {
    // The same gate for a relation's properties. `Tenant` outside the
    // knowledge space is the dangerous direction: it would seal one end
    // user's own content under a key their erasure cannot name.
    let d = Deployment::new();
    let keys = d.keyed(KNOWLEDGE, &[alice()]);
    let (_dir, db) = store(&keys);
    let ty = intern_type(&db, "works_at");
    let from = name_it(
        &db,
        &keys,
        knowledge_scope(),
        &MentionWrite::tenant_named(SessionId::NONE, MemoryId::from_raw(1), NOW, "Priya Patel"),
    );
    let to = name_it(
        &db,
        &keys,
        knowledge_scope(),
        &MentionWrite::tenant_named(SessionId::NONE, MemoryId::from_raw(1), NOW, "Acme Corp"),
    );

    let wtxn = db.write_txn().unwrap();
    let attributed = relation_create(
        &wtxn,
        knowledge_scope(),
        &RelationAttribution::Subject {
            subject: alice(),
            keys: keys.as_ref(),
        },
        SessionId::NONE,
        &relation(ty, from, to, 1),
        NOW,
    );
    assert!(
        format!("{attributed:?}").contains("SubjectInKnowledgeSpace"),
        "a knowledge-space relation may not seal under one end user: {attributed:?}"
    );

    let tenant_in_own_space = relation_create(
        &wtxn,
        own_scope(),
        &RelationAttribution::Tenant {
            keys: keys.as_ref(),
        },
        SessionId::NONE,
        &relation(ty, from, to, 1),
        NOW,
    );
    assert!(
        format!("{tenant_in_own_space:?}").contains("TenantOutsideKnowledgeSpace"),
        "space-level keying is for the knowledge space only: {tenant_in_own_space:?}"
    );
}

// ---------------------------------------------------------------------------
// The erasure.
// ---------------------------------------------------------------------------

/// One end user, two spaces: the same person writes a named entity and a
/// relation with properties into the knowledge space and into their own
/// space, and is then erased.
///
/// **One key source, as a deployment has.** The key tree is
/// NAMESPACE-scoped — one keystore serves every space in the namespace —
/// so the key half of an erasure is performed once and is idempotent in
/// every later call, while each call sweeps its own space's rows. A
/// fixture with a keystore per space would not be able to run the second
/// sweep at all.
struct TwoSpaces {
    _dir: tempfile::TempDir,
    d: Deployment,
    keys: Arc<Keys>,
    db: MetadataDb,
    knowledge_entity: EntityId,
    knowledge_relation: RelationId,
    own_entity: EntityId,
    own_relation: RelationId,
}

fn two_spaces() -> TwoSpaces {
    let d = Deployment::new();
    let keys = d.keyed(OWN_SPACE, &[alice()]);
    let (dir, db) = store(&keys);
    let ty = intern_type(&db, "works_at");

    // The knowledge space: a tenant-level entity and edge, written while
    // Alice is the one at the keyboard, naming her nowhere.
    let k_from = name_it(
        &db,
        &keys,
        knowledge_scope(),
        &MentionWrite::tenant_named(SessionId::NONE, MemoryId::from_raw(1), NOW, "Priya Patel"),
    );
    let k_to = name_it(
        &db,
        &keys,
        knowledge_scope(),
        &MentionWrite::tenant_named(
            SessionId::NONE,
            MemoryId::from_raw(1),
            NOW + SEC,
            "Acme Corp",
        ),
    );
    let wtxn = FixtureGraphWrite::begin(&db, knowledge_scope(), NOW);
    let knowledge_relation = relation_create(
        &wtxn,
        knowledge_scope(),
        &RelationAttribution::Tenant {
            keys: keys.as_ref(),
        },
        SessionId::from(31),
        &relation(ty, k_from, k_to, 1),
        NOW,
    )
    .unwrap();
    wtxn.publish();

    // Alice's own space: the same shapes, under her own key.
    let o_from = name_it(
        &db,
        &keys,
        own_scope(),
        &MentionWrite::named(
            alice(),
            SessionId::NONE,
            MemoryId::from_raw(2),
            NOW,
            "Priya Patel",
        ),
    );
    let o_to = name_it(
        &db,
        &keys,
        own_scope(),
        &MentionWrite::named(
            alice(),
            SessionId::NONE,
            MemoryId::from_raw(2),
            NOW + SEC,
            "Acme Corp",
        ),
    );
    let wtxn = FixtureGraphWrite::begin(&db, own_scope(), NOW);
    let own_relation = relation_create(
        &wtxn,
        own_scope(),
        &RelationAttribution::Subject {
            subject: alice(),
            keys: keys.as_ref(),
        },
        SessionId::from(32),
        &relation(ty, o_from, o_to, 2),
        NOW,
    )
    .unwrap();
    wtxn.publish();

    TwoSpaces {
        _dir: dir,
        d,
        keys,
        db,
        knowledge_entity: k_to,
        knowledge_relation,
        own_entity: o_to,
        own_relation,
    }
}

#[test]
fn erasing_an_end_user_leaves_the_knowledge_space_entity_named_and_unorphaned() {
    // Question two, and the gap this change closes. Before the split, the
    // knowledge-space mention was sealed under Alice's key and removed by
    // her sweep, and the entity every space in the namespace reads was left
    // nameless and ORPHANED.
    let w = two_spaces();
    assert_eq!(
        rendered_name(&w.db, &w.keys, w.knowledge_entity).as_deref(),
        Some("Acme Corp")
    );

    subject_erase_phase1(
        &w.db,
        w.keys.as_ref(),
        &w.d.signer,
        own_scope(),
        alice(),
        AT_MS,
    )
    .expect("phase 1 in Alice's own space");
    subject_erase_phase1(
        &w.db,
        w.keys.as_ref(),
        &w.d.signer,
        knowledge_scope(),
        alice(),
        AT_MS,
    )
    .expect("phase 1 swept over the knowledge space too");

    assert_eq!(
        rendered_name(&w.db, &w.keys, w.knowledge_entity).as_deref(),
        Some("Acme Corp"),
        "the tenant's name for the entity outlives one end user's erasure"
    );
    assert!(
        !is_orphaned(&w.db, w.knowledge_entity),
        "and the row is not orphaned: a surviving mention still names it"
    );
    // Still reachable the way a read reaches it, not only by id: the name
    // tag an orphaning would have destroyed is intact.
    let rtxn = w.db.read_txn().unwrap();
    assert_eq!(
        entity_lookup_by_name_tag(
            &rtxn,
            w.keys.as_ref(),
            knowledge_scope(),
            person(),
            "Acme Corp",
        )
        .unwrap(),
        Some(w.knowledge_entity),
        "and it still resolves by name"
    );
}

#[test]
fn erasing_an_end_user_leaves_the_knowledge_space_relations_properties_readable() {
    // The relation half of the same claim. The properties are under the
    // space-level payload key, so the destroyed subject key is not the key
    // that opens them.
    let w = two_spaces();
    subject_erase_phase1(
        &w.db,
        w.keys.as_ref(),
        &w.d.signer,
        knowledge_scope(),
        alice(),
        AT_MS,
    )
    .expect("phase 1");

    let row = stored_relation(&w.db, w.knowledge_relation).expect("the edge is still a row");
    assert_eq!(
        row.asserted_by(),
        None,
        "a knowledge-space edge names no contributing end user"
    );
    assert!(
        matches!(row.sealed_properties, Some(MentionSeal::Space(_))),
        "and its properties are under the space-level payload key"
    );
    assert_eq!(
        relation_properties(
            w.keys.as_ref(),
            knowledge_scope(),
            w.knowledge_relation,
            &row,
        )
        .unwrap()
        .map(|p| p.to_vec()),
        Some(PROPERTIES.to_vec()),
        "and they still open after the erasure"
    );
}

#[test]
fn the_same_end_users_own_space_still_loses_its_name_and_its_properties() {
    // The behaviour that must NOT change. Alice's own entity and her own
    // edge's properties are hers, and her erasure still takes both.
    let w = two_spaces();
    assert_eq!(
        rendered_name(&w.db, &w.keys, w.own_entity).as_deref(),
        Some("Acme Corp")
    );

    let report = subject_erase_phase1(
        &w.db,
        w.keys.as_ref(),
        &w.d.signer,
        own_scope(),
        alice(),
        AT_MS,
    )
    .expect("phase 1");

    assert_eq!(
        rendered_name(&w.db, &w.keys, w.own_entity),
        None,
        "the erased end user's spelling is gone, so the entity has no name"
    );
    assert!(
        is_orphaned(&w.db, w.own_entity),
        "and the row nobody's surviving mention names is orphaned"
    );
    assert!(
        report.live_store.entity.orphaned.contains(&w.own_entity),
        "which the report says, rather than it being inferred"
    );

    // Her edge was hers alone, so the row goes with it. A row that another
    // subject still asserted would survive with its properties dropped;
    // either way the properties are unreadable.
    match stored_relation(&w.db, w.own_relation) {
        None => {}
        Some(row) => {
            assert_eq!(row.asserted_by(), None, "the erased subject is unnamed");
            assert!(
                row.sealed_properties.is_none(),
                "and the properties under her destroyed key are dropped"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The index: a knowledge-space mention is not in the sweep's enumeration.
// ---------------------------------------------------------------------------

#[test]
fn the_erasure_sweep_does_not_enumerate_a_knowledge_space_mention() {
    // The guarantee the index gives. The sweep ranges the by-subject index
    // over `(namespace, space, subject, ..)` for a real subject. A
    // knowledge-space mention sits in the all-zero band, which no derived
    // subject id can ever be, so no range an erasure takes covers it.
    let w = two_spaces();
    let rtxn = w.db.read_txn().unwrap();
    let t = rtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE).unwrap();

    let (lo, hi) = mentions_of_subject_bounds(knowledge_scope(), alice());
    assert_eq!(
        t.range(lo..=hi).unwrap().count(),
        0,
        "Alice contributed no mention the knowledge space's sweep can name"
    );

    // The rows ARE there — this is not an empty table.
    let (lo, hi) = mentions_of_subject_bounds(knowledge_scope(), SubjectId::KNOWLEDGE_BASE);
    assert_eq!(
        t.range(lo..=hi).unwrap().count(),
        2,
        "they are in the all-zero band instead"
    );

    // And her own space's mentions are in the sweep's reach, which is what
    // makes the first assertion a property of the space and not of the test.
    let (lo, hi) = mentions_of_subject_bounds(own_scope(), alice());
    assert_eq!(t.range(lo..=hi).unwrap().count(), 2);
}

#[test]
fn an_erasure_cannot_be_pointed_at_the_knowledge_base_subject() {
    // The all-zero band is only out of reach while nothing may range over
    // it. No application string derives that id, so a request carrying it
    // is refused rather than swept — before any hold is consulted, any
    // record is appended or any key is destroyed.
    let w = two_spaces();
    assert!(matches!(
        subject_erase_phase1(
            &w.db,
            w.keys.as_ref(),
            &w.d.signer,
            knowledge_scope(),
            SubjectId::KNOWLEDGE_BASE,
            AT_MS,
        ),
        Err(Phase1Error::KnowledgeBaseSubject)
    ));

    // The entity-graph sweep refuses it on its own, so a caller that
    // reached it directly gets the same answer.
    let wtxn = w.db.write_txn().unwrap();
    assert!(matches!(
        entity_erase_subject_phase1(
            &wtxn,
            w.keys.as_ref(),
            knowledge_scope(),
            SubjectId::KNOWLEDGE_BASE,
        ),
        Err(brain_metadata::entity::ops::EntityOpError::Key(
            MentionKeyError::KnowledgeBaseSubject
        ))
    ));

    // Nothing moved: the names are still there.
    drop(wtxn);
    assert_eq!(
        rendered_name(&w.db, &w.keys, w.knowledge_entity).as_deref(),
        Some("Acme Corp")
    );
}

// ---------------------------------------------------------------------------
// The payload cannot be moved between the two keys.
// ---------------------------------------------------------------------------

#[test]
fn a_space_sealed_payload_is_not_presentable_as_a_subjects_own() {
    // The split is two keys, not two formats. Relocating a knowledge-space
    // relation's ciphertext onto a row that names a subject must refuse,
    // rather than letting a reader choose the key that works.
    let w = two_spaces();
    let row = stored_relation(&w.db, w.knowledge_relation).unwrap();
    let mut claimed = row.clone();
    claimed.asserted_by_bytes = Some(alice().to_bytes());
    assert_eq!(
        relation_properties(
            w.keys.as_ref(),
            knowledge_scope(),
            w.knowledge_relation,
            &claimed,
        )
        .err(),
        Some(MentionKeyError::VariantMismatch),
    );

    // And replay cannot smuggle the other direction past the gate either: a
    // space-sealed blob offered for an ordinary space is refused.
    let properties = row.sealed_properties.clone().unwrap();
    let ty = intern_type(&w.db, "works_at");
    let wtxn = w.db.write_txn().unwrap();
    let out_of_place = relation_create(
        &wtxn,
        own_scope(),
        &RelationAttribution::Sealed {
            subject: None,
            properties: Some(&properties),
        },
        SessionId::NONE,
        &relation(ty, w.own_entity, w.own_entity, 9),
        NOW,
    );
    assert!(
        format!("{out_of_place:?}").contains("TenantOutsideKnowledgeSpace"),
        "{out_of_place:?}"
    );
}

/// The space a test names by `label`, distinct for every label.
fn labelled(label: &str) -> brain_metadata::RowScope {
    let mut id = [0u8; 16];
    for (slot, byte) in id.iter_mut().zip(label.bytes()) {
        *slot = byte;
    }
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), id)
}
