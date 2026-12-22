//! Unit tests for tantivy recovery.

use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{
    EntityId, EvidenceRef, ExtractorId, MemoryId, MemoryKind, Polarity, SessionId, SpaceId,
    Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
    WriterChannel,
};
use brain_index::{IndexStatus, LexicalDirs, LexicalScope, SpaceLexical};
use brain_metadata::entity::ops::{entity_put, MentionWrite};
use brain_metadata::entity::types::entity_type_intern;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use brain_ops::index::text_indexer::{lexical_indexes, ShardLexicalDirs};
use brain_storage::layout::{MEMORY_TEXT_TANTIVY_DIR, STATEMENTS_TANTIVY_DIR};
use tempfile::TempDir;

use super::{GenerationLexical, LexicalRecovery, RecoveryError};

struct Shard {
    dir: TempDir,
    metadata: Arc<MetadataDb>,
    dirs: Arc<ShardLexicalDirs>,
    lexical: Arc<GenerationLexical>,
    namespace: brain_storage::NamespacePaths,
}

impl Shard {
    fn open() -> Self {
        let dir = TempDir::new().expect("tempdir");
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(dir.path(), &[(NS.raw(), "brain".into())])
                .unwrap();
        let namespace = catalog.lookup(NS).expect("namespace address");
        fs::create_dir_all(namespace.root()).expect("namespace dir");
        let shared = Arc::new(
            MetadataDb::open(brain_storage::ShardPaths::at(dir.path()).metadata_db())
                .expect("open shard store"),
        );
        let stores =
            brain_planner::executor::context::NamespaceStores::from_catalog(shared, catalog);
        // The namespace's control store is the one the shard's resolver
        // opens; control-store initialization creates its placement tables.
        let metadata = stores.get(NS).expect("open control");
        brain_metadata::SpacePlacements::new(
            metadata.db(),
            namespace.uuid(),
            std::num::NonZeroU64::new(8).unwrap(),
        )
        .expect("placements")
        .initialize()
        .expect("placement tables");
        let source = Arc::new(
            crate::shard::keys::open(
                &crate::config::KeystoreConfig {
                    dir: Some(dir.path().join("keys")),
                    replica_dir: Some(dir.path().join("replica")),
                    signing_seed: None,
                },
                dir.path(),
                None,
            )
            .unwrap(),
        );
        let lexical = Arc::new(GenerationLexical::with_key_sources(
            stores,
            source,
            brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
        ));
        let dirs = lexical.dirs();
        Self {
            dir,
            metadata,
            dirs,
            lexical,
            namespace,
        }
    }

    fn provision(&self, space: SpaceId) -> brain_metadata::SpacePlacement {
        self.provision_admitting(space, true)
    }

    /// Publishes `space`; its payload keys are admitted only when
    /// `admit_payload_keys`, as a generation's first lexical write admits them.
    fn provision_admitting(
        &self,
        space: SpaceId,
        admit_payload_keys: bool,
    ) -> brain_metadata::SpacePlacement {
        let sources = self.lexical.custody.sources().unwrap();
        let (_, mut keystore, ring) = sources
            .initialize_generation_custody(&self.namespace)
            .unwrap()
            .into_parts();
        let mut publish = brain_metadata::SpacePublicationContinuation::new(
            &self.metadata,
            self.lexical.stores.catalog(),
            NS,
            &mut keystore,
            &ring,
            self.lexical.bounds.page_cache_bytes(),
            NonZeroU64::new(8).unwrap(),
        )
        .unwrap();
        let registration = brain_metadata::StagedSpaceRegistration::new(
            self.namespace.uuid(),
            space,
            *space.0.as_bytes(),
            1,
            format!("space-{}", space.0),
            None,
        )
        .unwrap();
        let brain_metadata::SpaceProvisionOutcome::Published(receipt) =
            publish.provision_first(registration).unwrap()
        else {
            panic!("expected fresh generation");
        };
        let placement = publish
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let mut roots = brain_metadata::GenerationRootKeys::new(
            placement.intent().identity(),
            &mut keystore,
            &ring,
        )
        .unwrap();
        let brain_metadata::GenerationKeyState::Live(snapshot) = roots.lookup_existing().unwrap()
        else {
            panic!("expected live generation key");
        };
        if admit_payload_keys {
            roots.admit_payload_key(snapshot.binding(), None).unwrap();
            roots
                .admit_payload_key(snapshot.binding(), Some(FIXTURE_SUBJECT))
                .unwrap();
        }
        placement
    }

    /// Commits `write` into the generation's records, as an applied record does.
    fn commit_records(
        &self,
        placement: brain_metadata::SpacePlacement,
        write: impl FnOnce(&redb::WriteTransaction),
    ) {
        let custody = self.lexical.custody(home(), &self.namespace).unwrap();
        let (records, pin) = self
            .lexical
            .pin(home(), &self.metadata, placement, &custody)
            .unwrap()
            .open_clean_pinned(NonZeroUsize::new(4 * 1024 * 1024).unwrap())
            .unwrap();
        let txn = records.write_txn().unwrap();
        write(&txn);
        txn.commit().unwrap();
        drop(records);
        drop(pin);
    }

    fn recover(&self) -> Result<super::RecoverySummary, RecoveryError> {
        let indexes = lexical_indexes(self.dirs.clone());
        let mut recovery = LexicalRecovery::new(&indexes, self.dirs.as_ref());
        self.lexical.recover(&mut recovery, NS, &self.metadata)?;
        assert!(
            !indexes.is_resident(home()),
            "recovery releases its indexes"
        );
        Ok(recovery.finish())
    }

    fn sweep(&self) -> super::SweepSummary {
        let retained: Vec<_> = super::namespace_placements(NS, &self.metadata, &self.namespace)
            .unwrap()
            .iter()
            .map(|placement| placement.intent().identity().space())
            .collect();
        let mut summary = super::SweepSummary::default();
        summary
            .sweep(
                &self.namespace,
                &super::SweepNamespace::new(NS, &self.metadata, &retained),
            )
            .unwrap();
        summary
    }

    fn space_root(&self, space: [u8; 16]) -> std::path::PathBuf {
        self.namespace
            .space(brain_core::SpaceId::from(space))
            .root()
            .to_path_buf()
    }

    /// A space directory holding both lexical indexes with content, as a
    /// space's live indexes would.
    fn plant_derived(&self, space: [u8; 16]) -> std::path::PathBuf {
        let paths = self.namespace.space(brain_core::SpaceId::from(space));
        for index in [paths.memory_text_tantivy(), paths.statements_tantivy()] {
            fs::create_dir_all(&index).expect("index dir");
            fs::write(index.join("meta.json"), b"{}").expect("index file");
        }
        paths.derived()
    }

    /// Records a placement for `space`: pending (Reserved) or Active.
    fn place(&self, space: [u8; 16], active: bool) {
        let placements = brain_metadata::SpacePlacements::new(
            self.metadata.db(),
            self.namespace.uuid(),
            std::num::NonZeroU64::new(8).unwrap(),
        )
        .expect("placements");
        placements.initialize().expect("placement tables");
        let identity = brain_storage::SpaceIdentity::new(
            self.namespace.uuid(),
            brain_core::SpaceId::from(space),
            uuid::Uuid::from_bytes([7; 16]),
        )
        .expect("identity");
        let intent = brain_metadata::CreatePlacement::new(identity, space, [3; 32], 1);
        placements.reserve(intent).expect("reserve");
        if active {
            let evidence = brain_metadata::RecordsEvidence::new(
                [9; 16],
                brain_storage::GenerationFileIdentity::new([42; 16]).expect("file identity"),
            )
            .expect("evidence");
            placements
                .attest_initializing(intent, evidence)
                .expect("initializing");
            let prepared = placements.prepare(intent, evidence).expect("prepare");
            placements.activate(prepared).expect("activate");
        }
    }
}

/// The namespace these tests recover.
const NS: brain_core::NamespaceId = brain_core::NamespaceId::SYSTEM;

/// The registered space the fixtures write into.
const HOME: [u8; 16] = [0xA1; 16];

fn home() -> brain_index::SpaceAddress {
    brain_index::SpaceAddress::new(NS, brain_core::SpaceId::from(HOME))
}

#[test]
fn recover_makes_a_fresh_space_ready() {
    let shard = Shard::open();
    shard.provision(home().space());
    let before = SpaceLexical::open(shard.dirs.as_ref(), home()).unwrap();
    assert!(matches!(
        before.memory_status,
        IndexStatus::NeedsRebuild {
            reason: brain_index::TantivyRebuildReason::FreshDirectory,
        }
    ));
    assert!(matches!(
        before.statements_status,
        IndexStatus::NeedsRebuild {
            reason: brain_index::TantivyRebuildReason::FreshDirectory,
        }
    ));
    drop(before);

    let summary = shard.recover().unwrap();
    assert_eq!(summary.index_count(), 2);
    assert_eq!(summary.initialised_count(), 2);
    assert_eq!(summary.rebuilt_count(), 0);

    let after = SpaceLexical::open(shard.dirs.as_ref(), home()).unwrap();
    assert!(matches!(after.memory_status, IndexStatus::Ready));
    assert!(matches!(after.statements_status, IndexStatus::Ready));
    drop(after);

    let summary = shard.recover().unwrap();
    assert_eq!(summary.index_count(), 2);
    assert_eq!(summary.initialised_count(), 0);
    assert_eq!(summary.rebuilt_count(), 0);
    for scope in [LexicalScope::MemoryText, LexicalScope::StatementText] {
        let live = shard.dirs.dir(home(), scope).unwrap();
        for suffix in [".rebuild", ".backup"] {
            let name = live.file_name().unwrap().to_string_lossy();
            assert!(!live.with_file_name(format!("{name}{suffix}")).exists());
        }
    }
}

#[test]
fn recover_refuses_ambiguous_authentication_without_replacing_the_index() {
    let shard = Shard::open();
    shard.provision(home().space());
    shard.recover().unwrap();
    let meta = shard
        .dirs
        .dir(home(), LexicalScope::MemoryText)
        .unwrap()
        .join("meta.json");
    let mut bytes = fs::read(&meta).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&meta, &bytes).unwrap();
    assert!(matches!(
        shard.recover(),
        Err(RecoveryError::Authentication(_))
    ));
    assert_eq!(fs::read(&meta).unwrap(), bytes);
}

#[test]
fn recover_with_foreign_schema_rebuilds() {
    let shard = Shard::open();
    let placement = shard.provision(home().space());
    let owner = super::lexical_identity(placement.intent().identity()).unwrap();
    let directory = shard
        .dirs
        .admit(home(), owner, LexicalScope::MemoryText)
        .unwrap();
    let index = brain_index::tantivy_shard::create_fresh(
        directory,
        brain_index::tantivy_shard::statements_schema(),
    )
    .unwrap();
    let mut writer = index
        .writer_with_num_threads::<tantivy::TantivyDocument>(
            1,
            usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).unwrap(),
        )
        .unwrap();
    let mut commit = writer.prepare_commit().unwrap();
    commit.set_payload(&brain_index::tantivy_shard::schema_payload_json());
    commit.commit().unwrap();
    drop(writer);
    drop(index);

    let before = SpaceLexical::open(shard.dirs.as_ref(), home()).unwrap();
    assert!(matches!(
        before.memory_status,
        IndexStatus::NeedsRebuild {
            reason: brain_index::TantivyRebuildReason::SchemaMismatch,
        }
    ));
    assert!(matches!(
        before.statements_status,
        IndexStatus::NeedsRebuild {
            reason: brain_index::TantivyRebuildReason::FreshDirectory,
        }
    ));
    drop(before);

    let summary = shard.recover().unwrap();
    assert_eq!(summary.rebuilt_count(), 1);
    assert_eq!(summary.initialised_count(), 1);
    assert_eq!(summary.index_count(), 2);
    let after = SpaceLexical::open(shard.dirs.as_ref(), home()).unwrap();
    assert!(matches!(after.memory_status, IndexStatus::Ready));
}

#[test]
fn recover_rebuilds_statements_with_join() {
    let shard = Shard::open();
    let placement = shard.provision(home().space());
    let custody = shard.lexical.custody(home(), &shard.namespace).unwrap();
    let keys = shard
        .lexical
        .read_keys(home(), placement, &custody)
        .unwrap();
    let (records, _) = shard
        .lexical
        .pin(home(), &shard.metadata, placement, &custody)
        .unwrap()
        .open_clean_pinned(NonZeroUsize::new(4 * 1024 * 1024).unwrap())
        .unwrap();
    let memory = MemoryId::pack(NS.raw(), 1, 1);
    let text = "Alice knows Bob";
    let scope = RowScope::new(NS, home().space());
    let alice = EntityId::new();
    let txn = records.write_txn().unwrap();
    let row = MemoryMetadata::new_active(
        memory,
        NS,
        home().space(),
        SessionId::DEFAULT,
        1,
        1,
        None,
        TrustTier::Observed,
        MemoryKind::Episodic,
        [1; 16],
        0.5,
        text.len() as u32,
        1,
    );
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(memory.to_be_bytes(), &row)
        .unwrap();
    brain_metadata::tables::memory_payload::put_text_self_scoped(
        &txn,
        Some(&keys),
        memory,
        text.as_bytes(),
    )
    .unwrap();
    let entity_type = entity_type_intern(
        &txn,
        brain_metadata::TypeScope::base(NS.raw()),
        "fixture:Person",
        Vec::new(),
        0,
    )
    .unwrap();
    entity_put(
        &txn,
        &keys,
        scope,
        alice,
        entity_type,
        &MentionWrite::named(FIXTURE_SUBJECT, SessionId::DEFAULT, memory, 0, "Alice"),
    )
    .unwrap();
    let predicate = predicate_intern_or_get(&txn, DeclScope::base("brain"), "knows", 0, 0).unwrap();
    txn.commit().unwrap();

    let txn = records.statement_write_txn().unwrap();
    let statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(alice),
        predicate,
        StatementObject::Value(StatementValue::Text("Bob".into())),
        Polarity::Affirmed,
        TrustTier::Asserted,
        WriterChannel::first_party(1),
        0.7,
        EvidenceRef::inline_from_slice(&[brain_core::nodes::statement::EvidenceEntry::from_parts(
            memory,
            brain_core::truth::claim::SourceGroup::from_group_id(1),
            0.7,
            1,
            ExtractorId::from(0),
        )]),
        ExtractorId::from(0),
        0,
        1,
    );
    txn.create_authored_fact(scope, SessionId::DEFAULT, &statement, &keys, 1)
        .unwrap();
    txn.commit().unwrap();
    drop(records);

    let summary = shard.recover().unwrap();
    assert_eq!(summary.index_count(), 2);
    assert_eq!(summary.rebuilt_count(), 2);

    use brain_index::{
        LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, TantivyLexicalRetriever,
    };
    let retriever = TantivyLexicalRetriever::new(lexical_indexes(shard.dirs.clone()));
    let result = retriever
        .retrieve(
            NS,
            &[home().space()],
            &LexicalQuery {
                terms: vec!["bob".into()],
                ..Default::default()
            },
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )
        .unwrap();
    assert_eq!(
        result.len(),
        1,
        "the rebuilt statement index finds the canonical fact"
    );
}

/// An applied record that seals nothing under a payload key: it moves the
/// generation's durable LSN and leaves its lexical sources empty.
fn commit_checkpoint(txn: &redb::WriteTransaction) {
    use brain_metadata::tables::checkpoint::{CheckpointMeta, CHECKPOINTS_TABLE};
    txn.open_table(CHECKPOINTS_TABLE)
        .unwrap()
        .insert(1, CheckpointMeta::new(1, 7, 0, 0, 0))
        .unwrap();
}

fn commit_memory_row(txn: &redb::WriteTransaction) {
    let memory = MemoryId::pack(NS.raw(), 1, 1);
    let row = MemoryMetadata::new_active(
        memory,
        NS,
        home().space(),
        SessionId::DEFAULT,
        1,
        1,
        None,
        TrustTier::Observed,
        MemoryKind::Episodic,
        [1; 16],
        0.5,
        4,
        1,
    );
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(memory.to_be_bytes(), &row)
        .unwrap();
}

fn lexical_dirs_absent(shard: &Shard) -> bool {
    [LexicalScope::MemoryText, LexicalScope::StatementText]
        .into_iter()
        .all(|scope| !shard.dirs.dir(home(), scope).unwrap().exists())
}

#[test]
fn a_generation_with_applied_records_and_no_lexical_write_waits_for_its_first_write_across_restarts(
) {
    let shard = Shard::open();
    let placement = shard.provision_admitting(home().space(), false);
    shard.commit_records(placement, commit_checkpoint);

    for _restart in 0..2 {
        let summary = shard.recover().unwrap();
        assert_eq!(summary.readiness().deferred_empty(), 1);
        assert_eq!(summary.readiness().custody_faults(), 0);
        assert_eq!(summary.index_count(), 0);
        assert!(summary.into_repair_faults().is_empty());
        assert!(lexical_dirs_absent(&shard));
    }
}

#[test]
fn a_generation_holding_a_memory_without_its_lexical_key_is_refused_as_a_custody_fault() {
    let shard = Shard::open();
    let placement = shard.provision_admitting(home().space(), false);
    shard.commit_records(placement, commit_checkpoint);
    shard.commit_records(placement, commit_memory_row);

    let refused = shard
        .recover()
        .err()
        .expect("an absent key over a memory row");
    assert!(
        matches!(
            &refused,
            RecoveryError::GenerationKey {
                source: brain_metadata::GenerationKeyError::Custody(
                    brain_crypto::KeystoreError::UnknownDataKey { .. }
                ),
                ..
            }
        ),
        "{refused}"
    );
    assert!(lexical_dirs_absent(&shard));
}

#[test]
fn a_generation_whose_lexical_key_was_admitted_before_its_write_committed_opens_empty_indexes() {
    let shard = Shard::open();
    let placement = shard.provision_admitting(home().space(), true);
    shard.commit_records(placement, commit_checkpoint);

    let summary = shard.recover().unwrap();
    assert_eq!(summary.readiness().deferred_empty(), 0);
    assert_eq!(summary.index_count(), 2);
    assert_eq!(summary.initialised_count(), 2);
}

/// A space with no placement whose directory holds only derived indexes.
const ORPHAN: [u8; 16] = [0xB2; 16];

/// A space whose creation is still pending.
const PENDING: [u8; 16] = [0xC3; 16];

/// A space with an Active placement, outside the namespace registry.
const LIVE: [u8; 16] = [0xD4; 16];

#[test]
/// A crash in the middle of a space delete leaves the space's derived indexes
/// behind; boot removes them and the space directory they leave empty.
fn sweep_removes_an_orphaned_derived_dir_and_its_empty_space_dir() {
    let shard = Shard::open();
    shard.plant_derived(ORPHAN);

    let summary = shard.sweep();

    assert!(!shard.space_root(ORPHAN).exists());
    assert_eq!(summary.orphans_removed(), 1);
    assert_eq!(summary.spaces_checked(), 1);
}

#[test]
fn sweep_leaves_an_active_space_index_untouched() {
    let shard = Shard::open();
    let derived = shard.plant_derived(LIVE);
    shard.place(LIVE, true);

    let summary = shard.sweep();

    assert_eq!(summary.orphans_removed(), 0);
    for index in [MEMORY_TEXT_TANTIVY_DIR, STATEMENTS_TANTIVY_DIR] {
        assert_eq!(
            fs::read(derived.join(index).join("meta.json")).expect("index kept"),
            b"{}"
        );
    }
}

#[test]
/// A pending placement's creation may resume, so none of its directories is an
/// orphan's.
fn sweep_keeps_a_pending_placement_space() {
    let shard = Shard::open();
    let derived = shard.plant_derived(PENDING);
    let staging = shard.space_root(PENDING).join(".staging").join("gen");
    fs::create_dir_all(&staging).expect("staging dir");
    shard.place(PENDING, false);

    let summary = shard.sweep();

    assert_eq!(summary.orphans_removed(), 0);
    assert!(derived
        .join(MEMORY_TEXT_TANTIVY_DIR)
        .join("meta.json")
        .is_file());
    assert!(derived
        .join(STATEMENTS_TANTIVY_DIR)
        .join("meta.json")
        .is_file());
    assert!(staging.is_dir());
}

#[test]
/// Generations are authoritative: an orphan loses only its derived content.
fn sweep_removes_only_derived_content_beside_generations() {
    let shard = Shard::open();
    let derived = shard.plant_derived(ORPHAN);
    let generation = shard.space_root(ORPHAN).join("generations").join("gen");
    fs::create_dir_all(&generation).expect("generation dir");
    fs::write(generation.join("records.redb"), b"rows").expect("records");

    let summary = shard.sweep();

    assert_eq!(summary.orphans_removed(), 1);
    assert!(!derived.exists());
    assert_eq!(
        fs::read(generation.join("records.redb")).expect("records kept"),
        b"rows"
    );
}

#[test]
/// A second sweep finds nothing to do and leaves the same tree, and a sweep
/// interrupted after its rename is finished by the next one.
fn sweep_is_idempotent_and_finishes_an_interrupted_removal() {
    let shard = Shard::open();
    shard.plant_derived(ORPHAN);
    let generation = shard.space_root(ORPHAN).join("generations").join("gen");
    fs::create_dir_all(&generation).expect("generation dir");
    let interrupted = [0xE5; 16];
    let tombstone = shard
        .space_root(interrupted)
        .join(crate::shard::derived_sweep::DERIVED_TOMBSTONE);
    fs::create_dir_all(tombstone.join(MEMORY_TEXT_TANTIVY_DIR)).expect("tombstone");

    let first = shard.sweep();
    assert_eq!(first.orphans_removed(), 2);
    assert!(!shard.space_root(interrupted).exists());
    let spaces_root = shard.namespace.spaces_root();
    let after_first = tree(&spaces_root);

    let second = shard.sweep();
    assert_eq!(second.orphans_removed(), 0);
    assert_eq!(
        second.spaces_checked(),
        1,
        "the remaining space contains only authoritative generations",
    );
    assert_eq!(tree(&spaces_root), after_first);
    assert!(generation.is_dir());
}

#[test]
/// Placements are judged only against the namespace's own control store.
fn sweep_refuses_a_store_outside_its_namespace_directory() {
    let shard = Shard::open();
    let outside = shard.dir.path().join("stray");
    fs::create_dir_all(&outside).expect("stray dir");
    let stray = MetadataDb::open(outside.join("metadata.redb")).expect("open stray store");
    let indexes = lexical_indexes(shard.dirs.clone());
    let mut recovery = LexicalRecovery::new(&indexes, shard.dirs.as_ref());
    let refused = shard.lexical.recover(&mut recovery, NS, &stray);

    assert!(matches!(refused, Err(RecoveryError::Sweep(_))));
}

/// Every path under `root`, sorted.
fn tree(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut paths = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                pending.push(path.clone());
            }
            paths.push(path);
        }
    }
    paths.sort();
    paths
}
