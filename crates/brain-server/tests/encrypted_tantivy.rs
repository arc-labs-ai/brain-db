#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brain_core::bounds::{self, SlotStoreBounds};
use brain_core::{MemoryId, SpaceId, StatementId};
use brain_crypto::GenerationBindingId;
use brain_index::tantivy_shard::{create_fresh, EncryptedDirectory, KeyedLexicalDirectory};
use brain_index::{
    build_analyzer, memory_text_schema, statements_schema, IndexStatus, LexicalCipher,
    LexicalCipherError, LexicalDirs, LexicalFileRecord, LexicalGenerationIdentity,
    LexicalOpenError, LexicalRecordKind, LexicalScope, SpaceAddress, SpaceLexical,
    BRAIN_TOKENIZER_NAME, TANTIVY_BACKUP_SUFFIX,
};
use brain_metadata::{GenerationReadKeys, MetadataDb, PlacementState, RowScope, SpacePlacements};
use brain_ops::index::text_indexer::rebuild::RebuildError;
use brain_ops::index::text_indexer::{
    rebuild_memory_text, rebuild_statements, RebuildSnapshot, ShardLexicalDirs, ShardLexicalKeys,
    ShardLexicalLayout,
};
use brain_planner::executor::context::NamespaceStores;
use brain_protocol::{
    EvidenceRefWire, RequestBody, ResponseBody, SpaceDeleteRequest, StatementCreateRequest,
    StatementKindWire, StatementObjectWire, StatementValueWire,
};
use brain_server::config;
use brain_server::shard::keys::{self, KeystoreKeySources};
use brain_server::shard::tantivy_recovery::GenerationLexical;
use brain_server::shard::RebuildTarget;
use brain_storage::{NamespacePaths, ShardPaths, SpaceGenerationPaths};
use redb::ReadableDatabase;
use tantivy::collector::TopDocs;
use tantivy::directory::error::OpenReadError;
use tantivy::directory::TerminatingWrite;
use tantivy::index::SegmentComponent;
use tantivy::query::QueryParser;
use tantivy::schema::Value;
use tantivy::{Directory, Index, TantivyDocument};
use tempfile::TempDir;

mod support_derived;
mod support_harness;

use support_derived::{declare_fixture_vocabulary, memory_bytes, Client, Space, POLL_DEADLINE};
use support_harness::{install_multi_namespace_bounds, start_with_real_keystore};

const NAMESPACE: &str = "tenant_encrypted_lexical";
const SCOPES: [LexicalScope; 2] = [LexicalScope::MemoryText, LexicalScope::StatementText];
const META: &str = "meta.json";
const MANAGED: &str = ".managed.json";
const PROBE: &str = "range-probe";
const CHUNK_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy)]
struct Input {
    space: Space,
    subject: &'static str,
    memory: &'static str,
    statement: &'static str,
}

const INPUTS: [Input; 2] = [
    Input {
        space: Space::new(NAMESPACE, "amber"),
        subject: "amber-owner",
        memory: "mbxqzpwtfgjlnvcskdhqyr",
        statement: "sjkfgydvcwnztqpxhmblrs",
    },
    Input {
        space: Space::new(NAMESPACE, "violet"),
        subject: "violet-owner",
        memory: "vtxqrnzkdlfybwjcmpghsx",
        statement: "qhfgwczxjrpnvlmyktdsbn",
    },
];

struct Owner {
    input: Input,
    memory: MemoryId,
    statement: StatementId,
}

impl Owner {
    fn address(&self) -> SpaceAddress {
        SpaceAddress::new(
            self.memory.namespace(),
            SpaceId::from(self.input.space.id()),
        )
    }

    fn expected(&self, scope: LexicalScope) -> (&'static str, [u8; 16]) {
        match scope {
            LexicalScope::MemoryText => (self.input.memory, self.memory.to_be_bytes()),
            LexicalScope::StatementText => (self.input.statement, *self.statement.0.as_bytes()),
        }
    }
}

/// The Fact predicate each fixture statement claims, declared in its space.
const COLLECTS: &str = "namespace tenant_encrypted_lexical
define predicate collects {
    kind: Fact
    object: Any
}
";

/// Declares [`COLLECTS`] in `space` through a principal that may upload schema.
async fn declare_collects(server: &support_harness::Server, space: Space, subject: &str) {
    use brain_metadata::api_keys::bits;
    let token = server.mint_with_may_act(
        "fixture-predicates",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![space.namespace.to_owned()],
    );
    let mut uploader = Client::connect_with_token(server, &token).await;
    let mut actor = space.act_as(subject).expect("exact space");
    actor.grant |= bits::SCHEMA_UPLOAD;
    let (_, body) = uploader
        .call(RequestBody::SchemaUpload(
            brain_protocol::SchemaUploadRequest {
                schema_document: COLLECTS.into(),
                dry_run: false,
                act_as: Some(actor),
                scope: brain_protocol::SchemaScope::Space,
            },
        ))
        .await;
    assert!(
        matches!(&body, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "collects upload failed: {body:?}"
    );
}

async fn committed_fixture(path: &Path) -> [Owner; 2] {
    install_multi_namespace_bounds();
    let server = start_with_real_keystore(path).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    let mut owners = Vec::with_capacity(INPUTS.len());
    for input in INPUTS {
        client.create_space(input.space, input.subject).await;
        let types = declare_fixture_vocabulary(&server, input.space, input.subject).await;
        declare_collects(&server, input.space, input.subject).await;
        let memory = client
            .encode(input.space, input.subject, input.memory)
            .await;
        let entity = client
            .create_entity(input.space, input.subject, types.person, "Sample owner")
            .await;
        let request = StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject: entity,
            predicate: format!("{NAMESPACE}:collects"),
            object: StatementObjectWire::Value(StatementValueWire::Text(input.statement.into())),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(vec![memory_bytes(memory.memory_id)]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: input.space.act_as(input.subject),
        };
        let response = client.call(RequestBody::StatementCreate(request)).await.1;
        let ResponseBody::StatementCreate(statement) = response else {
            panic!("fixture fact write failed: {response:?}");
        };
        owners.push(Owner {
            input,
            memory: MemoryId::from_raw(memory.memory_id),
            statement: StatementId::from(statement.statement_id),
        });
    }
    // The fixture is committed once both spaces are quiescent: nothing is left
    // for a later boot to publish into their indexes.
    for input in INPUTS {
        tokio::time::timeout(POLL_DEADLINE, async {
            while !client
                .space_status(input.space, input.subject)
                .await
                .quiescent
            {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{:?} never became quiescent", input.space));
    }
    drop(client);
    server.stop().await;
    owners
        .try_into()
        .unwrap_or_else(|_| panic!("expected two committed owners"))
}

struct OfflineIndexes {
    resolver: Arc<GenerationLexical>,
    dirs: Arc<ShardLexicalDirs>,
    stores: NamespaceStores,
    sources: Arc<KeystoreKeySources>,
    bounds: SlotStoreBounds,
}

impl OfflineIndexes {
    fn open(data: &Path) -> Self {
        let shard = data.join("0");
        let metadata = Arc::new(MetadataDb::open(ShardPaths::at(&shard).metadata_db()).unwrap());
        let stores = NamespaceStores::try_new(metadata, &shard).unwrap();
        let sources = Arc::new(
            keys::open(
                &config::KeystoreConfig {
                    dir: Some(data.join("keystore")),
                    replica_dir: Some(data.join("destruction-log")),
                    signing_seed: None,
                },
                data,
                None,
            )
            .unwrap(),
        );
        let bounds = SlotStoreBounds::for_machine(bounds::active());
        let resolver = Arc::new(GenerationLexical::with_key_sources(
            stores.clone(),
            sources.clone(),
            bounds,
        ));
        let dirs = resolver.dirs();
        Self {
            resolver,
            dirs,
            stores,
            sources,
            bounds,
        }
    }

    fn namespace(&self, address: SpaceAddress) -> NamespacePaths {
        self.stores.catalog().lookup(address.namespace()).unwrap()
    }

    fn identity(&self, address: SpaceAddress) -> LexicalGenerationIdentity {
        self.dirs
            .generation(address)
            .unwrap()
            .expect("active owner")
    }

    fn admit(&self, address: SpaceAddress, scope: LexicalScope) -> KeyedLexicalDirectory {
        self.dirs
            .admit(address, self.identity(address), scope)
            .unwrap()
    }

    fn derived(&self, address: SpaceAddress) -> PathBuf {
        self.admit(address, LexicalScope::MemoryText)
            .path()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn with_records<T>(
        &self,
        address: SpaceAddress,
        run: impl FnOnce(&redb::ReadTransaction, &GenerationReadKeys) -> T,
    ) -> T {
        let namespace = self.namespace(address);
        let control = self.stores.get(address.namespace()).unwrap();
        let placements =
            SpacePlacements::new(control.db(), namespace.uuid(), NonZeroU64::MIN).unwrap();
        let placement = placements.lookup(address.space()).unwrap().unwrap();
        let PlacementState::Active(evidence) = placement.state() else {
            panic!("fixture has no active records");
        };
        let identity = placement.intent().identity();
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let (_, keystore, ring) = self
            .sources
            .open_generation_custody_existing(&namespace)
            .unwrap()
            .into_parts();
        let keys = GenerationReadKeys::open(
            identity,
            binding,
            ring,
            Arc::new(keystore),
            self.bounds.read_keys(),
        )
        .unwrap();
        let paths =
            SpaceGenerationPaths::new(self.stores.catalog().shard_root(), &namespace, identity)
                .unwrap();
        let records = redb::Database::builder()
            .open_read_only(paths.records())
            .unwrap();
        run(&records.begin_read().unwrap(), &keys)
    }
}

fn index_for(lexical: &SpaceLexical, scope: LexicalScope) -> &Index {
    match scope {
        LexicalScope::MemoryText => &lexical.memory_text.index,
        LexicalScope::StatementText => &lexical.statements.index,
    }
}

fn search(index: &Index, scope: LexicalScope, term: &str) -> Vec<[u8; 16]> {
    let (text, id) = match scope {
        LexicalScope::MemoryText => ("text", "memory_id"),
        LexicalScope::StatementText => ("object_text", "statement_id"),
    };
    let schema = index.schema();
    let text = schema.get_field(text).unwrap();
    let id = schema.get_field(id).unwrap();
    let query = QueryParser::for_index(index, vec![text])
        .parse_query(term)
        .unwrap();
    let reader = index.reader().unwrap();
    let searcher = reader.searcher();
    searcher
        .search(&query, &TopDocs::with_limit(4).order_by_score())
        .unwrap()
        .into_iter()
        .map(|(_, address)| {
            let hit: TantivyDocument = searcher.doc(address).unwrap();
            hit.get_first(id)
                .unwrap()
                .as_bytes()
                .unwrap()
                .try_into()
                .unwrap()
        })
        .collect()
}

fn assert_owner_search(dirs: &dyn LexicalDirs, owner: &Owner, foreign: &Owner) {
    let opened = SpaceLexical::open_existing(dirs, owner.address())
        .unwrap()
        .unwrap();
    assert!(matches!(opened.memory_status, IndexStatus::Ready));
    assert!(matches!(opened.statements_status, IndexStatus::Ready));
    for scope in SCOPES {
        let index = index_for(&opened.lexical, scope);
        let (term, id) = owner.expected(scope);
        assert_eq!(search(index, scope, term), [id], "{scope:?}");
        assert!(
            search(index, scope, foreign.expected(scope).0).is_empty(),
            "{scope:?}"
        );
    }
}

type Tree = BTreeMap<PathBuf, Option<Vec<u8>>>;

fn snapshot(root: &Path) -> Tree {
    fn visit(path: &Path, tree: &mut Tree) {
        let kind = fs::symlink_metadata(path).unwrap().file_type();
        if kind.is_dir() {
            tree.insert(path.to_owned(), None);
            for child in fs::read_dir(path).unwrap() {
                visit(&child.unwrap().path(), tree);
            }
        } else {
            assert!(kind.is_file(), "unexpected index entry {path:?}");
            tree.insert(path.to_owned(), Some(fs::read(path).unwrap()));
        }
    }
    let mut tree = Tree::new();
    visit(root, &mut tree);
    tree
}

fn assert_no_plaintext(tree: &Tree) {
    assert!(tree.values().any(Option::is_some), "scan needs index files");
    for (path, bytes) in tree
        .iter()
        .filter_map(|(path, bytes)| Some((path, bytes.as_ref()?)))
    {
        for sentinel in INPUTS
            .iter()
            .flat_map(|input| [input.memory, input.statement])
        {
            assert!(
                !bytes
                    .windows(sentinel.len())
                    .any(|window| window == sentinel.as_bytes()),
                "sentinel appeared in {path:?}"
            );
        }
    }
}

fn assert_sealed_metadata(admission: &KeyedLexicalDirectory) {
    let dir = EncryptedDirectory::open(admission.clone()).unwrap();
    for file in [META, MANAGED] {
        let authenticated = dir.atomic_read(Path::new(file)).unwrap();
        assert!(
            serde_json::from_slice::<serde_json::Value>(&authenticated).is_ok(),
            "{file}"
        );
        let disk = fs::read(admission.path().join(file)).unwrap();
        assert!(
            serde_json::from_slice::<serde_json::Value>(&disk).is_err(),
            "{file}"
        );
    }
}

fn assert_sealed_postings(admission: &KeyedLexicalDirectory) {
    let dir = EncryptedDirectory::open(admission.clone()).unwrap();
    let index = Index::open(dir.clone()).unwrap();
    let metas = index.load_metas().unwrap();
    assert!(!metas.segments.is_empty());
    for segment in metas.segments {
        for component in [SegmentComponent::Terms, SegmentComponent::Postings] {
            let file = segment.relative_path(component);
            let plaintext = dir.atomic_read(&file).unwrap();
            let disk = fs::read(admission.path().join(&file)).unwrap();
            assert!(disk != plaintext, "unsealed segment component {file:?}");
        }
    }
}

fn backup_path(live: &Path) -> PathBuf {
    let mut backup = live.as_os_str().to_owned();
    backup.push(TANTIVY_BACKUP_SUFFIX);
    backup.into()
}

fn move_to_backup(live: &Path) -> PathBuf {
    let backup = backup_path(live);
    assert!(!backup.exists());
    fs::rename(live, &backup).unwrap();
    File::open(live.parent().unwrap())
        .unwrap()
        .sync_all()
        .unwrap();
    backup
}

fn copy_to_backup(live: &Path) -> PathBuf {
    let backup = backup_path(live);
    fs::create_dir(&backup).unwrap();
    for (path, contents) in snapshot(live) {
        if let Some(contents) = contents {
            fs::write(backup.join(path.strip_prefix(live).unwrap()), contents).unwrap();
        }
    }
    backup
}

fn unavailable(space: SpaceAddress, scope: LexicalScope) -> LexicalOpenError {
    LexicalOpenError::Key {
        space,
        scope,
        source: LexicalCipherError::Unavailable,
    }
}

#[derive(Debug)]
struct PauseBeforeSwap<'a> {
    dirs: &'a ShardLexicalDirs,
    scope: LexicalScope,
}

impl LexicalDirs for PauseBeforeSwap<'_> {
    fn dir(&self, space: SpaceAddress, scope: LexicalScope) -> Result<PathBuf, LexicalOpenError> {
        self.dirs.dir(space, scope)
    }

    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError> {
        self.dirs.generation(space)
    }

    fn admit(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<KeyedLexicalDirectory, LexicalOpenError> {
        let live = self.dirs.admit(space, identity, scope)?;
        if scope == self.scope && live.rebuild().path().join(META).is_file() {
            return Err(unavailable(space, scope));
        }
        Ok(live)
    }
}

fn rebuild_scope(
    dirs: &dyn LexicalDirs,
    source: &RebuildSnapshot<'_>,
    scope: LexicalScope,
) -> Result<brain_ops::index::text_indexer::RebuildReport, RebuildError> {
    let writers = brain_index::WriterPermits::new(
        1,
        std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
    );
    match scope {
        LexicalScope::MemoryText => rebuild_memory_text(dirs, &writers, source),
        LexicalScope::StatementText => rebuild_statements(dirs, &writers, source),
    }
}

fn stage_rebuild(offline: &OfflineIndexes, owner: &Owner, foreign: &Owner, scope: LexicalScope) {
    let address = owner.address();
    let admission = offline.admit(address, scope);
    let dir = EncryptedDirectory::open(admission.clone()).unwrap();
    let live = Index::open(dir.clone()).unwrap();
    let metas = live.load_metas().unwrap();
    assert_eq!(metas.segments.len(), 1);
    let postings = metas.segments[0].relative_path(SegmentComponent::Postings);
    dir.open_read(&postings).unwrap();
    drop(live);
    fs::remove_file(admission.path().join(&postings)).unwrap();
    assert!(matches!(
        dir.open_read(&postings),
        Err(OpenReadError::FileDoesNotExist(_))
    ));

    let paused = PauseBeforeSwap {
        dirs: &offline.dirs,
        scope,
    };
    let rows = RowScope::new(address.namespace(), address.space());
    let foreign_refused = offline.with_records(address, |_, own_keys| {
        offline.with_records(foreign.address(), |txn, _| {
            RebuildSnapshot::new(own_keys.identity(), rows, txn, own_keys).map(|_| ())
        })
    });
    assert!(matches!(
        foreign_refused,
        Err(RebuildError::WrongGeneration)
    ));
    let error = offline
        .with_records(address, |txn, keys| {
            let snapshot = RebuildSnapshot::new(keys.identity(), rows, txn, keys).unwrap();
            rebuild_scope(&paused, &snapshot, scope)
        })
        .expect_err("replacement must stop before the swap");
    assert!(matches!(error,
        RebuildError::Directory(LexicalOpenError::Key {
            space, scope: refused, source: LexicalCipherError::Unavailable
        }) if space == address && refused == scope
    ));

    let staged = admission.rebuild();
    assert_sealed_metadata(&staged);
    let index = Index::open(EncryptedDirectory::open(staged.clone()).unwrap()).unwrap();
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    let (term, id) = owner.expected(scope);
    assert_eq!(
        search(&index, scope, term),
        [id],
        "committed {scope:?} replacement"
    );
    drop(index);
    assert_sealed_postings(&staged);
    let staged_meta = fs::read(staged.path().join(META)).unwrap();

    let backup = move_to_backup(admission.path());
    assert!(backup.join(&postings).symlink_metadata().is_err());
    assert_no_plaintext(&snapshot(&offline.derived(address)));
    drop(SpaceLexical::open(offline.dirs.as_ref(), address).unwrap());
    assert!(!backup.exists());
    assert!(!staged.path().exists());
    assert_eq!(fs::read(admission.path().join(META)).unwrap(), staged_meta);
    assert_owner_search(offline.dirs.as_ref(), owner, foreign);
}

struct AbortAtomicWrite {
    inner: Arc<dyn LexicalCipher>,
    root: PathBuf,
}

impl LexicalCipher for AbortAtomicWrite {
    fn identity(&self) -> LexicalGenerationIdentity {
        self.inner.identity()
    }

    fn scope(&self) -> LexicalScope {
        self.inner.scope()
    }

    fn new_file_id(&self) -> Result<[u8; 16], LexicalCipherError> {
        self.inner.new_file_id()
    }

    fn seal(
        &self,
        record: &LexicalFileRecord<'_>,
        bytes: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        if matches!(record.kind(), LexicalRecordKind::Eof { .. }) {
            let tree = snapshot(&self.root);
            let staged: Vec<_> = tree
                .iter()
                .filter_map(|(path, bytes)| {
                    let name = path.file_name()?.to_str()?;
                    (name.starts_with(".sealed-") && name.ends_with(".tmp"))
                        .then_some(bytes.as_ref()?)
                })
                .collect();
            assert_eq!(staged.len(), 1, "a single atomic staging file");
            assert!(
                staged[0].len() > CHUNK_BYTES,
                "staging contains a written chunk"
            );
            assert_no_plaintext(&tree);
            return Err(LexicalCipherError::SealFailed);
        }
        self.inner.seal(record, bytes)
    }

    fn open(
        &self,
        record: &LexicalFileRecord<'_>,
        bytes: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        self.inner.open(record, bytes)
    }
}

fn assert_atomic_abort(offline: &OfflineIndexes, owner: &Owner, scope: LexicalScope) {
    let address = owner.address();
    let live = offline.admit(address, scope);
    let probe = Path::new(PROBE);
    let directory = EncryptedDirectory::open(live.clone()).unwrap();
    directory
        .atomic_write(probe, b"committed before interruption")
        .unwrap();
    let before = snapshot(&offline.derived(address));
    let cipher = AbortAtomicWrite {
        inner: offline
            .resolver
            .cipher(address, live.identity(), scope)
            .unwrap(),
        root: live.path().to_owned(),
    };
    let interrupted = KeyedLexicalDirectory::new(
        live.path().to_owned(),
        address,
        live.identity(),
        scope,
        Arc::new(cipher),
    )
    .unwrap();
    let error = EncryptedDirectory::open(interrupted)
        .unwrap()
        .atomic_write(probe, &probe_payload(owner.expected(scope).0))
        .unwrap_err();
    assert_eq!(
        error.get_ref().and_then(|source| source.downcast_ref()),
        Some(&LexicalCipherError::SealFailed)
    );
    assert!(
        before == snapshot(&offline.derived(address)),
        "atomic abort changed published files"
    );
    assert_eq!(
        directory.atomic_read(probe).unwrap(),
        b"committed before interruption"
    );
    directory.delete(probe).unwrap();
}

fn probe_payload(sentinel: &str) -> Vec<u8> {
    let mut bytes = vec![0; 2 * CHUNK_BYTES + 97];
    blake3::Hasher::new()
        .update(sentinel.as_bytes())
        .finalize_xof()
        .fill(&mut bytes);
    bytes[..sentinel.len()].copy_from_slice(sentinel.as_bytes());
    let start = CHUNK_BYTES - 11;
    bytes[start..start + sentinel.len()].copy_from_slice(sentinel.as_bytes());
    bytes
}

#[tokio::test(flavor = "current_thread")]
async fn derived_index_files_contain_no_plaintext() {
    let data = TempDir::new().unwrap();
    let owners = committed_fixture(data.path()).await;
    {
        let offline = OfflineIndexes::open(data.path());
        for (owner, foreign) in [(&owners[0], &owners[1]), (&owners[1], &owners[0])] {
            assert_owner_search(offline.dirs.as_ref(), owner, foreign);
            for scope in SCOPES {
                let live = offline.admit(owner.address(), scope);
                assert_sealed_metadata(&live);
                assert_sealed_postings(&live);
                assert_atomic_abort(&offline, owner, scope);
            }
            assert_no_plaintext(&snapshot(&offline.derived(owner.address())));
            for scope in SCOPES {
                stage_rebuild(&offline, owner, foreign, scope);
            }
        }
    }

    let server = start_with_real_keystore(data.path()).await;
    let rebuilt = server.handles[0]
        .rebuild_index(RebuildTarget::TantivyMemory)
        .await
        .unwrap();
    assert_eq!(rebuilt.entries, 4, "both scopes rebuilt in both spaces");
    server.stop().await;
    let offline = OfflineIndexes::open(data.path());
    for (owner, foreign) in [(&owners[0], &owners[1]), (&owners[1], &owners[0])] {
        assert_owner_search(offline.dirs.as_ref(), owner, foreign);
        assert_no_plaintext(&snapshot(&offline.derived(owner.address())));
    }
}

#[derive(Debug)]
struct SubstituteKey {
    resolver: Arc<GenerationLexical>,
    target: LexicalScope,
    substitute: Option<SpaceAddress>,
}

impl ShardLexicalKeys for SubstituteKey {
    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError> {
        self.resolver.generation(space)
    }

    fn cipher(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<Arc<dyn LexicalCipher>, LexicalOpenError> {
        if scope != self.target {
            return self.resolver.cipher(space, identity, scope);
        }
        let foreign = self.substitute.ok_or_else(|| unavailable(space, scope))?;
        let identity = self
            .resolver
            .generation(foreign)?
            .expect("foreign generation");
        self.resolver.cipher(foreign, identity, scope)
    }
}

fn assert_no_mutation(roots: &[PathBuf; 2], attempt: impl FnOnce()) {
    let before = roots.each_ref().map(|root| snapshot(root));
    attempt();
    for (root, expected) in roots.iter().zip(before) {
        assert!(
            snapshot(root) == expected,
            "rejected attempt changed {root:?}"
        );
    }
}

fn assert_index_refused(
    dirs: &dyn LexicalDirs,
    address: SpaceAddress,
    scope: LexicalScope,
    error_check: impl FnOnce(&LexicalOpenError) -> bool,
) {
    let Err(error) = SpaceLexical::open(dirs, address) else {
        panic!("the index must refuse to open");
    };
    assert!(
        matches!(&error,
            LexicalOpenError::Key { space, scope: refused, .. }
            | LexicalOpenError::Open { space, scope: refused, .. }
            if *space == address && *refused == scope
        ) && error_check(&error),
        "wrong refusal: {error:?}"
    );
}

fn replace_file_during(path: &Path, bytes: &[u8], check: impl FnOnce()) {
    let original = fs::read(path).unwrap();
    fs::write(path, bytes).unwrap();
    check();
    fs::write(path, original).unwrap();
}

fn check_index_refusals(
    offline: &OfflineIndexes,
    owner: &Owner,
    foreign: &Owner,
    scope: LexicalScope,
    roots: &[PathBuf; 2],
) {
    let address = owner.address();
    let live = offline.admit(address, scope);
    let foreign_live = offline.admit(foreign.address(), scope);
    let live_meta = live.path().join(META);
    let authenticated = fs::read(&live_meta).unwrap();

    let backups = SCOPES.map(|scope| copy_to_backup(offline.admit(address, scope).path()));
    let backup = backup_path(live.path());
    for (substitute, expected) in [
        (None, LexicalCipherError::Unavailable),
        (Some(foreign.address()), LexicalCipherError::ScopeMismatch),
    ] {
        let dirs = ShardLexicalDirs::new(
            ShardLexicalLayout::new(offline.stores.catalog().clone()),
            Arc::new(SubstituteKey {
                resolver: offline.resolver.clone(),
                target: scope,
                substitute,
            }),
        );
        assert_no_mutation(roots, || {
            assert_index_refused(
                &dirs,
                address,
                scope,
                |error| matches!(error, LexicalOpenError::Key { source, .. } if *source == expected),
            );
        });
    }

    let foreign_meta = fs::read(foreign_live.path().join(META)).unwrap();
    replace_file_during(&backup.join(META), &foreign_meta, || {
        assert_no_mutation(roots, || {
            assert_index_refused(
                offline.dirs.as_ref(),
                address,
                scope,
                LexicalOpenError::is_authentication_failure,
            );
            let error = offline
                .with_records(address, |txn, keys| {
                    let rows = RowScope::new(address.namespace(), address.space());
                    let source = RebuildSnapshot::new(keys.identity(), rows, txn, keys).unwrap();
                    rebuild_scope(offline.dirs.as_ref(), &source, scope)
                })
                .expect_err("a rebuild cannot discard an unauthenticated candidate");
            assert!(
                matches!(error, RebuildError::Directory(error) if error.is_authentication_failure())
            );
        });
    });
    let mut altered = authenticated.clone();
    *altered.last_mut().unwrap() ^= 0x80;
    replace_file_during(&live_meta, &altered, || {
        assert_no_mutation(roots, || {
            assert_index_refused(
                offline.dirs.as_ref(),
                address,
                scope,
                LexicalOpenError::is_authentication_failure,
            );
        });
    });
    replace_file_during(
        &live_meta,
        &authenticated[..authenticated.len() - 1],
        || {
            assert_no_mutation(roots, || {
                assert_index_refused(offline.dirs.as_ref(), address, scope, |error| {
                    matches!(error,
                        LexicalOpenError::Open { source: tantivy::TantivyError::OpenReadError(OpenReadError::IoError { io_error, .. }), .. }
                        if io_error.kind() == io::ErrorKind::InvalidData
                    )
                });
            });
        },
    );
    for backup in backups {
        fs::remove_dir_all(backup).unwrap();
    }
    assert_owner_search(offline.dirs.as_ref(), owner, foreign);
}

fn assert_auth_error(error: &io::Error) {
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(
        error.get_ref().and_then(|source| source.downcast_ref()),
        Some(&LexicalCipherError::AuthenticationFailed),
    );
}

fn assert_bound_reads(
    offline: &OfflineIndexes,
    owner: &Owner,
    scope: LexicalScope,
    roots: &[PathBuf; 2],
) {
    let address = owner.address();
    let live = offline.admit(address, scope);
    let dir = EncryptedDirectory::open(live.clone()).unwrap();
    let name = Path::new(PROBE);
    let physical = live.path().join(name);
    let payload = probe_payload(owner.expected(scope).0);
    {
        let mut writer = dir.open_write(name).unwrap();
        writer.write_all(&payload).unwrap();
        writer.terminate().unwrap();
    }
    let file = dir.get_file_handle(name).unwrap();
    let range = CHUNK_BYTES - 17..CHUNK_BYTES + 41;
    assert_eq!(
        file.read_bytes(range.clone()).unwrap().as_slice(),
        &payload[range]
    );
    drop(file);
    let sealed = fs::read(&physical).unwrap();

    let renamed = Path::new("renamed-probe");
    fs::rename(&physical, live.path().join(renamed)).unwrap();
    assert_no_mutation(roots, || match dir.get_file_handle(renamed) {
        Err(OpenReadError::IoError { io_error, .. }) => assert_auth_error(&io_error),
        other => panic!("a renamed file must fail filename authentication: {other:?}"),
    });
    fs::rename(live.path().join(renamed), &physical).unwrap();

    let other_scope = match scope {
        LexicalScope::MemoryText => LexicalScope::StatementText,
        LexicalScope::StatementText => LexicalScope::MemoryText,
    };
    let other = offline.admit(address, other_scope);
    let misplaced = other.path().join(name);
    assert!(!misplaced.exists());
    fs::rename(&physical, &misplaced).unwrap();
    assert_no_mutation(roots, || {
        let dir = EncryptedDirectory::open(other.clone()).unwrap();
        match dir.get_file_handle(name) {
            Err(OpenReadError::IoError { io_error, .. }) => assert_auth_error(&io_error),
            other => panic!("a moved file must fail scope authentication: {other:?}"),
        }
    });
    fs::rename(misplaced, &physical).unwrap();

    let overhead = offline
        .resolver
        .cipher(address, live.identity(), scope)
        .unwrap()
        .sealed_overhead();
    let header = 2 + 16 + overhead;
    let record = CHUNK_BYTES + overhead;
    let mut swapped = sealed.clone();
    let (first, second) = swapped[header..header + 2 * record].split_at_mut(record);
    first.swap_with_slice(second);
    replace_file_during(&physical, &swapped, || {
        assert_no_mutation(roots, || {
            let file = dir
                .get_file_handle(name)
                .expect("header and footer are still valid");
            assert_auth_error(&file.read_bytes(0..1).unwrap_err());
        });
    });

    dir.atomic_write(name, &payload).unwrap();
    let mut rewritten = fs::read(&physical).unwrap();
    assert_ne!(
        &rewritten[2..18],
        &sealed[2..18],
        "rewrites need distinct file IDs"
    );
    rewritten[header..header + record].copy_from_slice(&sealed[header..header + record]);
    replace_file_during(&physical, &rewritten, || {
        assert_no_mutation(roots, || {
            let file = dir
                .get_file_handle(name)
                .expect("the new file's framing is intact");
            assert_auth_error(&file.read_bytes(0..1).unwrap_err());
        });
    });
    dir.delete(name).unwrap();

    let mut unfinished = dir.open_write(name).unwrap();
    unfinished.write_all(&payload).unwrap();
    unfinished.flush().unwrap();
    drop(unfinished);
    assert_no_mutation(roots, || {
        assert!(
            matches!(
                dir.get_file_handle(name),
                Err(OpenReadError::IoError { io_error, .. }) if io_error.kind() == io::ErrorKind::InvalidData
            ),
            "an unterminated stream must fail closed"
        );
    });
    assert_no_plaintext(&snapshot(live.path()));
    dir.delete(name).unwrap();
}

fn interrupt_swap(live: &KeyedLexicalDirectory) -> Vec<u8> {
    let staged = live.rebuild();
    fs::create_dir(staged.path()).unwrap();
    let schema = match live.scope() {
        LexicalScope::MemoryText => memory_text_schema(),
        LexicalScope::StatementText => statements_schema(),
    };
    let fresh = create_fresh(staged.clone(), schema).unwrap();
    assert!(fresh.load_metas().unwrap().payload.is_none());
    drop(fresh);
    assert_sealed_metadata(&staged);
    let backup = move_to_backup(live.path());
    fs::read(backup.join(META)).unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn derived_indexes_require_the_owning_space_key() {
    let data = TempDir::new().unwrap();
    let owners = committed_fixture(data.path()).await;
    let (roots, original) = {
        let offline = OfflineIndexes::open(data.path());
        let roots = owners
            .each_ref()
            .map(|owner| offline.derived(owner.address()));
        let mut original = Vec::new();
        for (owner, foreign) in [(&owners[0], &owners[1]), (&owners[1], &owners[0])] {
            assert_owner_search(offline.dirs.as_ref(), owner, foreign);
            for scope in SCOPES {
                check_index_refusals(&offline, owner, foreign, scope, &roots);
                assert_bound_reads(&offline, owner, scope, &roots);
                assert_atomic_abort(&offline, owner, scope);
            }
        }
        for owner in &owners {
            for scope in SCOPES {
                let live = offline.admit(owner.address(), scope);
                let meta = interrupt_swap(&live);
                original.push((
                    live.path().to_owned(),
                    live.rebuild().path().to_owned(),
                    meta,
                ));
            }
            assert_no_plaintext(&snapshot(&offline.derived(owner.address())));
            assert_no_mutation(&roots, || {
                assert!(
                    SpaceLexical::open_existing(offline.dirs.as_ref(), owner.address())
                        .unwrap()
                        .is_none(),
                    "a read-only open cannot publish a swap candidate"
                );
            });
        }
        (roots, original)
    };
    start_with_real_keystore(data.path()).await.stop().await;

    {
        let offline = OfflineIndexes::open(data.path());
        for (live, staged, meta) in original {
            assert_eq!(
                fs::read(live.join(META)).unwrap(),
                meta,
                "restart published the backup"
            );
            assert!(!backup_path(&live).exists());
            assert!(!staged.exists());
        }
        assert_owner_search(offline.dirs.as_ref(), &owners[0], &owners[1]);
        assert_owner_search(offline.dirs.as_ref(), &owners[1], &owners[0]);
    }

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    let target = owners[0].input;
    let response = client
        .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
            act_as: target.space.act_as(target.subject),
        }))
        .await
        .1;
    assert!(matches!(response, ResponseBody::SpaceDelete(deleted) if deleted.existed));
    assert!(
        !roots[0].exists(),
        "authorized retirement erases both derived scopes"
    );
    drop(client);
    server.stop().await;
    let offline = OfflineIndexes::open(data.path());
    assert_owner_search(offline.dirs.as_ref(), &owners[1], &owners[0]);
}
