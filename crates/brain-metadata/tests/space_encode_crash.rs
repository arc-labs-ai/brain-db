#![cfg(target_os = "linux")]

use std::{
    fs,
    io::{self, Read, Write},
    num::{NonZeroU64, NonZeroUsize},
    os::unix::{
        net::{UnixListener, UnixStream},
        process::ExitStatusExt,
    },
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use brain_core::{
    nodes::{CreatedAt, SourceContext, SourceContextParts},
    time::{TimePoint, TimePrecision},
    MemoryId, MemoryKind, NamespaceId, RequestId, SessionId, SpaceId, TrustTier, VECTOR_DIM,
};
use brain_crypto::{GenerationKeystore, KeyRing, LogSigner, LogVerifier, MemoryReplica};
use brain_metadata::{
    extraction_queue_drain,
    memory_frames::read_generation_memory_frame,
    read_space_encode_receipt,
    recovery::memory::{seal_encode_payloads, seal_encode_source_context},
    tables::{
        entity_mention::{InMemoryEntityKeys, KEY_LEN},
        fingerprint::{content_hash, FingerprintEntry, DEDUP_MAC_KEYS_TABLE, FINGERPRINTS_TABLE},
        memory::{MemoryMetadata, MEMORIES_TABLE},
        memory_payload::MemoryPayload,
        next_lsn::NEXT_LSN_TABLE,
        vector_pointer::{memory_vector_pointer_get, VectorPointer},
    },
    ContentHitRequest, GenerationKeyState, GenerationRootKeys, MetadataDb, PublishedSpaceRecords,
    RecordsEvidence, ReservePlacement, RowScope, SpaceEncodeReceipt, SpaceEncodeReceiptError,
    SpacePlacement, SpacePlacements, SpacePublicationContinuation, SpaceRecordsError,
    StagedGeneration, StagedSpaceRegistration, TextReader,
};
use brain_storage::{
    recovery::MetadataSinkError,
    wal::{EncodePayload, Lsn, SpaceEncodePayload, Wal, WalReader, WalRecord, WalRecordKind},
    NamespaceCatalog, NamespacePaths, NewSpaceStage, SpaceGenerationPaths, SpaceIdentity,
};
use redb::{ReadableDatabase, ReadableTable, ReadableTableMetadata};
use uuid::Uuid;

const CHILD_ROOT: &str = "BRAIN_TEST_SPACE_ENCODE_CRASH_ROOT";
const SHARD: [u8; 16] = [0xA7; 16];
const LOCAL: NamespaceId = NamespaceId(7);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const CHILD_HOLD_TIMEOUT: Duration = Duration::from_secs(45);
const POLL_INTERVAL: Duration = Duration::from_millis(5);
const SOCKET: &str = "append.sock";
const SIBLING: &str = "sibling.encode";
const INTERRUPTED: &str = "interrupted.encode";
const CONTINUE: u8 = 1;
const SIGKILL: i32 = 9;

struct CrashChild(Child);

impl CrashChild {
    fn spawn(root: &Path, child_test: &str) -> Self {
        Self(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    child_test,
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD_ROOT, root)
                .spawn()
                .unwrap(),
        )
    }

    fn connect(&mut self, listener: &UnixListener) -> UnixStream {
        let limit = Instant::now() + HANDSHAKE_TIMEOUT;
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT)).unwrap();
                    stream.set_write_timeout(Some(HANDSHAKE_TIMEOUT)).unwrap();
                    return stream;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
                Err(err) => panic!("accept owned crash child: {err}"),
            }
            assert!(
                self.0.try_wait().unwrap().is_none(),
                "crash child exited before connecting",
            );
            assert!(Instant::now() < limit, "crash child did not connect");
            thread::sleep(POLL_INTERVAL);
        }
    }

    fn kill_and_reap(&mut self) -> ExitStatus {
        self.0.kill().unwrap();
        let limit = Instant::now() + HANDSHAKE_TIMEOUT;
        loop {
            if let Some(status) = self.0.try_wait().unwrap() {
                return status;
            }
            assert!(Instant::now() < limit, "killed crash child was not reaped");
            thread::sleep(POLL_INTERVAL);
        }
    }
}

impl Drop for CrashChild {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

fn read_ack(stream: &mut UnixStream) -> Lsn {
    let mut bytes = [0; 8];
    stream.read_exact(&mut bytes).expect("durable child ACK");
    Lsn(u64::from_le_bytes(bytes))
}

fn wal_record(root: &Path, input: &str) -> WalRecord {
    let payload = fs::read(root.join(input)).unwrap();
    SpaceEncodePayload::decode(&payload).unwrap().wal_record()
}

#[test]
#[ignore = "run only as the owned crash-fixture child"]
fn append_child() {
    let root = PathBuf::from(std::env::var_os(CHILD_ROOT).expect("owned fixture path"));
    let mut stream = UnixStream::connect(root.join(SOCKET)).unwrap();
    stream.set_read_timeout(Some(CHILD_HOLD_TIMEOUT)).unwrap();
    stream.set_write_timeout(Some(CHILD_HOLD_TIMEOUT)).unwrap();

    glommio::LocalExecutorBuilder::default()
        .name("crash-fixture-append")
        .spawn(move || async move {
            let wal = Wal::create(root.join("wal"), SHARD).await.unwrap();
            let sibling_lsn = wal.append(wal_record(&root, SIBLING)).await.unwrap();
            stream.write_all(&sibling_lsn.raw().to_le_bytes()).unwrap();
            let mut command = [0];
            stream.read_exact(&mut command).expect("sibling committed");
            assert_eq!(command, [CONTINUE]);

            let lsn = wal.append(wal_record(&root, INTERRUPTED)).await.unwrap();
            stream.write_all(&lsn.raw().to_le_bytes()).unwrap();
            // Parking at the append boundary keeps the WAL open until SIGKILL.
            let outcome = stream.read_exact(&mut command);
            panic!("append child left the crash boundary: {outcome:?}");
        })
        .unwrap()
        .join()
        .unwrap();
}

fn append_then_stop(
    root: &Path,
    sibling: &SpaceEncodePayload,
    interrupted: &SpaceEncodePayload,
    sibling_durable: impl FnOnce(Lsn),
) -> (Lsn, SpaceEncodePayload) {
    let sibling_bytes = sibling.encode_to_bytes();
    let interrupted_bytes = interrupted.encode_to_bytes();
    fs::write(root.join(SIBLING), &sibling_bytes).unwrap();
    fs::write(root.join(INTERRUPTED), &interrupted_bytes).unwrap();
    let listener = UnixListener::bind(root.join(SOCKET)).unwrap();
    listener.set_nonblocking(true).unwrap();

    let mut child = CrashChild::spawn(root, "append_child");
    let mut stream = child.connect(&listener);
    let sibling_lsn = read_ack(&mut stream);
    assert_eq!(sibling_lsn, Lsn(1));
    sibling_durable(sibling_lsn);
    stream.write_all(&[CONTINUE]).unwrap();
    let interrupted_lsn = read_ack(&mut stream);
    assert_eq!(interrupted_lsn, Lsn(2));
    assert_eq!(child.kill_and_reap().signal(), Some(SIGKILL));
    let recovered = reopen_wal(root, sibling, interrupted);
    assert_eq!(interrupted_lsn, recovered.0);
    recovered
}

fn reopen_wal(
    root: &Path,
    sibling: &SpaceEncodePayload,
    interrupted: &SpaceEncodePayload,
) -> (Lsn, SpaceEncodePayload) {
    let mut reader = WalReader::open(root.join("wal"), SHARD).unwrap();
    let first = reader.next().unwrap().unwrap();
    assert_eq!(first.lsn, Lsn(1));
    assert_eq!(first.kind, WalRecordKind::SpaceEncode);
    assert_eq!(first.payload, sibling.encode_to_bytes());
    let second = reader.next().unwrap().unwrap();
    assert_eq!(second.lsn, Lsn(2));
    assert_eq!(second.kind, WalRecordKind::SpaceEncode);
    assert_eq!(second.payload, interrupted.encode_to_bytes());
    assert!(reader.next().is_none());
    let recovered = SpaceEncodePayload::decode(&second.payload).unwrap();
    assert_eq!(&recovered, interrupted);
    (second.lsn, recovered)
}

fn fixture_payload(
    owner: &OwnedSpace,
    text: &str,
    vector: &[f32],
    with_fingerprint: bool,
) -> SpaceEncodePayload {
    let identity = owner.paths.identity();
    let keys = owner.payload_keys();
    // Both generation-local rows use the same packed ID and native request ID.
    let memory_id = MemoryId::pack(LOCAL.raw(), 0, 1);
    let scope = RowScope::new(LOCAL, identity.space());
    let sealed = seal_encode_payloads(Some(&keys), scope, memory_id, None, text, vector).unwrap();
    let source_context = SourceContext::new(
        SourceContextParts {
            created_at: Some(source_created_at()),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .expect("the fixture source context is valid");
    let sealed_source_context =
        seal_encode_source_context(Some(&keys), scope, memory_id, None, Some(&source_context))
            .expect("the fixture source context seals under the space key");
    let mut write_key = blake3::Hasher::new();
    write_key.update(identity.space().0.as_bytes());
    write_key.update(NATIVE_REQUEST.0.as_bytes());
    let writer_id =
        RequestId::from(<[u8; 16]>::try_from(&write_key.finalize().as_bytes()[..16]).unwrap());

    // Canonical fixture input uses the native request digest's field order.
    let model = [0x63; 16];
    let session = SessionId(3);
    let salience = 0.5f32;
    let mut digest = blake3::Hasher::new();
    digest.update(b"encode:");
    digest.update(text.as_bytes());
    digest.update(b"\0");
    digest.update(&session.raw().to_le_bytes());
    digest.update(b"\0\x00\0");
    digest.update(&salience.to_le_bytes());
    digest.update(b"\0");
    digest.update(&model);
    digest.update(b"\0");
    digest.update(&0u32.to_le_bytes());

    SpaceEncodePayload::new(
        identity,
        NATIVE_REQUEST,
        EncodePayload {
            sealed_source_context,
            memory_id,
            request_id: writer_id,
            space_id: identity.space(),
            namespace_id: LOCAL,
            session_id: session,
            kind: MemoryKind::Episodic,
            salience_initial: salience,
            embedding_model_fp: model,
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: Vec::new(),
            request_hash: *digest.finalize().as_bytes(),
            response_payload: Vec::new(),
            content_hash: with_fingerprint.then(|| content_hash(text)),
            created_at_unix_nanos: 111,
            subject: None,
            tier: TrustTier::Observed as u8,
        },
    )
    .unwrap()
}

const NATIVE_REQUEST: RequestId = RequestId(Uuid::from_bytes([0x82; 16]));
const MEMORY: MemoryId = MemoryId::pack(LOCAL.raw(), 0, 1);
const SOURCE_TIME: TimePoint = TimePoint::Instant(77);

fn source_created_at() -> CreatedAt {
    CreatedAt::new(SOURCE_TIME, TimePrecision::Nanos, None).unwrap()
}

fn cache() -> NonZeroUsize {
    NonZeroUsize::new(1024 * 1024).unwrap()
}

fn pending_limit() -> NonZeroU64 {
    NonZeroU64::new(4).unwrap()
}

struct Fixture {
    catalog: Arc<NamespaceCatalog>,
    namespace: NamespacePaths,
    control: MetadataDb,
    custody: GenerationKeystore<Arc<MemoryReplica>>,
    ring: KeyRing,
}

struct OwnedSpace {
    paths: SpaceGenerationPaths,
    fixture_key: u8,
}

impl OwnedSpace {
    fn payload_keys(&self) -> InMemoryEntityKeys {
        InMemoryEntityKeys::new([self.fixture_key; KEY_LEN])
    }
}

impl Fixture {
    fn new(root: &Path, verifier: LogVerifier) -> Self {
        let fixture = Self::load(root, |path| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            GenerationKeystore::create(path, Arc::new(MemoryReplica::new()), verifier).unwrap()
        });
        fixture.placements().initialize().unwrap();
        fixture
    }

    fn reopen(root: &Path, verifier: LogVerifier) -> Self {
        Self::load(root, |path| {
            GenerationKeystore::open_existing(path, Arc::new(MemoryReplica::new()), verifier)
                .unwrap()
        })
    }

    fn load(
        root: &Path,
        open_custody: impl FnOnce(&Path) -> GenerationKeystore<Arc<MemoryReplica>>,
    ) -> Self {
        let catalog =
            NamespaceCatalog::reconcile(root, &[(LOCAL.raw(), "crash-fixture".into())]).unwrap();
        let namespace = catalog.lookup(LOCAL).unwrap();
        let custody = open_custody(&namespace.root().join("fixture-generation-custody"));
        let control = MetadataDb::open(namespace.metadata_db()).unwrap();
        let ring = KeyRing::new(1, &[7; brain_crypto::KEK_LEN]).unwrap();
        Self {
            catalog,
            namespace,
            control,
            custody,
            ring,
        }
    }

    fn placements(&self) -> SpacePlacements<'_> {
        SpacePlacements::new(self.control.db(), self.namespace.uuid(), pending_limit()).unwrap()
    }

    fn publish(&mut self, number: u8) -> OwnedSpace {
        let identity = SpaceIdentity::new(
            self.namespace.uuid(),
            SpaceId::from([number; 16]),
            Uuid::from_bytes([number + 1; 16]),
        )
        .unwrap();
        let paths = SpaceGenerationPaths::new(self.catalog.shard_root(), &self.namespace, identity)
            .unwrap();
        let request = StagedSpaceRegistration::new(
            identity.namespace(),
            identity.space(),
            [number; 16],
            u64::from(number),
            format!("space-{number}"),
            None,
        )
        .unwrap();
        let intent = request.reservation(identity).unwrap();
        let ReservePlacement::Reserved(reserved) = self.placements().reserve(intent).unwrap()
        else {
            panic!("fresh space placement");
        };
        let snapshot = GenerationRootKeys::new(identity, &mut self.custody, &self.ring)
            .unwrap()
            .mint_root()
            .unwrap();
        let (stage, records) = NewSpaceStage::create(&paths).unwrap().into_parts().unwrap();
        let file = records.file_identity();
        let evidence = RecordsEvidence::new(*snapshot.binding().as_bytes(), file).unwrap();
        let attested = self
            .placements()
            .attest_initializing(reserved.intent(), evidence)
            .unwrap();
        request
            .initialize(
                StagedGeneration::new(&paths, records, snapshot, attested).unwrap(),
                LOCAL,
                &self.catalog,
                cache(),
                &self.placements(),
            )
            .unwrap();
        drop(stage.sync_and_pin().unwrap());
        SpacePublicationContinuation::new(
            &self.control,
            &self.catalog,
            LOCAL,
            &mut self.custody,
            &self.ring,
            cache(),
            pending_limit(),
        )
        .unwrap()
        .complete_pending(intent)
        .unwrap();
        OwnedSpace {
            paths,
            fixture_key: number,
        }
    }

    fn published(&self, number: u8) -> OwnedSpace {
        let placement = self
            .placements()
            .lookup(SpaceId::from([number; 16]))
            .unwrap()
            .unwrap();
        let paths = SpaceGenerationPaths::new(
            self.catalog.shard_root(),
            &self.namespace,
            placement.intent().identity(),
        )
        .unwrap();
        OwnedSpace {
            paths,
            fixture_key: number,
        }
    }

    fn pin(&mut self, owner: &OwnedSpace) -> (PublishedSpaceRecords, SpacePlacement) {
        let identity = owner.paths.identity();
        let placement = self.placements().lookup(identity.space()).unwrap().unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(identity, &mut self.custody, &self.ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("owned generation key must still be live");
        };
        let pin = PublishedSpaceRecords::pin(&owner.paths, placement, snapshot).unwrap();
        (pin, placement)
    }

    fn open(&mut self, owner: &OwnedSpace) -> OpenedSpace {
        let (pin, placement) = self.pin(owner);
        let (db, pin) = pin.open_clean_pinned(cache()).unwrap();
        OpenedSpace::with_keys(db, pin, placement, owner)
    }
}

struct OpenedSpace {
    db: MetadataDb,
    pin: PublishedSpaceRecords,
    placement: SpacePlacement,
}

#[derive(Debug, PartialEq)]
struct DurableMemory {
    receipt: SpaceEncodeReceipt,
    row: MemoryMetadata,
    memory_count: u64,
    text: Vec<u8>,
    vector: [f32; VECTOR_DIM],
    pointer: VectorPointer,
    frame_files: Vec<(std::ffi::OsString, [u8; 32])>,
    fingerprints: Vec<([u8; 64], FingerprintEntry)>,
    macs: Vec<([u8; 32], MemoryPayload)>,
    extraction_queue: Vec<(MemoryId, u64)>,
    next_lsn: u64,
}

impl OpenedSpace {
    fn with_keys(
        mut db: MetadataDb,
        pin: PublishedSpaceRecords,
        placement: SpacePlacement,
        owner: &OwnedSpace,
    ) -> Self {
        db.set_entity_keys(Arc::new(owner.payload_keys()));
        Self { db, pin, placement }
    }

    fn commit(&self, lsn: Lsn, payload: &SpaceEncodePayload) -> SpaceEncodeReceipt {
        self.pin
            .commit_space_encode(&self.db, LOCAL, self.placement, lsn, payload)
            .unwrap()
    }

    fn assert_empty(&self) {
        let txn = self.db.db().begin_read().unwrap();
        match txn.open_table(MEMORIES_TABLE) {
            Ok(rows) => assert!(rows.get(MEMORY.to_be_bytes()).unwrap().is_none()),
            Err(redb::TableError::TableDoesNotExist(_)) => {}
            Err(err) => panic!("read owned memory table: {err}"),
        }
        assert!(
            read_space_encode_receipt(&txn, self.pin.identity(), LOCAL, NATIVE_REQUEST)
                .unwrap()
                .is_none()
        );
    }

    fn snapshot(&self, owner: &OwnedSpace) -> DurableMemory {
        let identity = owner.paths.identity();
        let txn = self.db.db().begin_read().unwrap();
        let receipt = read_space_encode_receipt(&txn, identity, LOCAL, NATIVE_REQUEST)
            .unwrap()
            .unwrap();
        let memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let memory_count = memories.len().unwrap();
        let row = memories.get(MEMORY.to_be_bytes()).unwrap().unwrap().value();
        let keys = self.db.subject_keys(RowScope::new(LOCAL, identity.space()));
        let text = TextReader::open(
            &txn,
            keys.as_deref().map(|keys| keys as _),
            RowScope::new(LOCAL, identity.space()),
        )
        .unwrap()
        .get_of_row(&row)
        .unwrap()
        .unwrap()
        .to_vec();
        let vector = read_generation_memory_frame(
            self.pin.generation(),
            &txn,
            LOCAL,
            &row,
            &*keys.clone().unwrap(),
        )
        .unwrap()
        .unwrap();
        let pointer = memory_vector_pointer_get(&txn, MEMORY).unwrap().unwrap();
        let mut frame_files = fs::read_dir(owner.paths.vectors())
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name(),
                    *blake3::hash(&fs::read(entry.path()).unwrap()).as_bytes(),
                )
            })
            .collect::<Vec<_>>();
        frame_files.sort_unstable();
        let fingerprints = txn
            .open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, value) = entry.unwrap();
                (key.value(), value.value())
            })
            .collect();
        let macs = txn
            .open_table(DEDUP_MAC_KEYS_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, value) = entry.unwrap();
                (key.value(), value.value())
            })
            .collect();
        let extraction_queue = extraction_queue_drain(&txn, 10).unwrap();
        let next_lsn = txn
            .open_table(NEXT_LSN_TABLE)
            .unwrap()
            .get(())
            .unwrap()
            .unwrap()
            .value();
        DurableMemory {
            receipt,
            row,
            memory_count,
            text,
            vector,
            pointer,
            frame_files,
            fingerprints,
            macs,
            extraction_queue,
            next_lsn,
        }
    }
}

fn expected_memory(
    snapshot: &DurableMemory,
    owner: &OwnedSpace,
    payload: &SpaceEncodePayload,
    receipt: SpaceEncodeReceipt,
    lsn: Lsn,
    text: &str,
    vector: &[f32; VECTOR_DIM],
) {
    let identity = owner.paths.identity();
    let body = payload.body_for(identity, LOCAL).unwrap();
    assert_eq!(snapshot.receipt, receipt);
    assert_eq!(receipt.identity(), identity);
    assert_eq!(receipt.namespace(), LOCAL);
    assert_eq!(receipt.request_id(), NATIVE_REQUEST);
    assert_eq!(receipt.request_digest(), &body.request_hash);
    assert_eq!(receipt.ingested_at(), body.created_at_unix_nanos);
    assert_eq!(receipt.memory_id(), MEMORY);
    assert_eq!(receipt.lsn(), lsn);
    assert_eq!(snapshot.row.memory_id_bytes, MEMORY.to_be_bytes());
    assert_eq!(snapshot.row.namespace_id, LOCAL.raw());
    assert_eq!(snapshot.row.encoded_at_lsn, lsn.raw());
    assert_eq!(
        snapshot.row.space_id_bytes,
        <[u8; 16]>::from(identity.space())
    );
    assert_eq!(snapshot.row.ingested_at, body.created_at_unix_nanos);
    assert_eq!(
        snapshot.row.sealed_source_context(),
        body.sealed_source_context.as_slice()
    );
    let source = snapshot
        .row
        .open_source_context(Some(&owner.payload_keys()), text)
        .expect("the durable source context opens under the space key")
        .expect("commit preserves the source context");
    assert_eq!(source.created_at(), Some(&source_created_at()));
    assert_eq!(snapshot.text, text.as_bytes());
    assert_eq!(&snapshot.vector, vector);
    assert!(!snapshot.frame_files.is_empty());
}

#[test]
fn durable_space_encode_survives_kill_before_commit() {
    let root = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(root.path(), LogSigner::generate().unwrap().verifier());
    let sibling = fixture.publish(4);
    let interrupted = fixture.publish(7);
    let sibling_text = "the sibling committed before the interruption";
    let interrupted_text = "the interrupted append survives the killed writer";
    let mut sibling_vector = [0.0; VECTOR_DIM];
    sibling_vector[0] = 1.0;
    let mut interrupted_vector = [0.0; VECTOR_DIM];
    interrupted_vector[1] = 1.0;
    let sibling_payload = fixture_payload(&sibling, sibling_text, &sibling_vector, false);
    let interrupted_payload =
        fixture_payload(&interrupted, interrupted_text, &interrupted_vector, false);
    fixture.open(&interrupted).assert_empty();

    let sibling_db = fixture.open(&sibling);
    let mut sibling_before_kill = None;
    let (lsn, recovered) =
        append_then_stop(root.path(), &sibling_payload, &interrupted_payload, |lsn| {
            let receipt = sibling_db.commit(lsn, &sibling_payload);
            let state = sibling_db.snapshot(&sibling);
            expected_memory(
                &state,
                &sibling,
                &sibling_payload,
                receipt,
                lsn,
                sibling_text,
                &sibling_vector,
            );
            sibling_before_kill = Some(state);
        });
    drop(sibling_db);
    let sibling_before_kill = sibling_before_kill.unwrap();
    assert_eq!(recovered.native_request_id(), NATIVE_REQUEST);
    assert_ne!(
        recovered
            .body_for(interrupted.paths.identity(), LOCAL)
            .unwrap()
            .request_id,
        recovered.native_request_id()
    );

    let sibling_db = fixture.open(&sibling);
    assert!(matches!(
        sibling_db.pin.commit_space_encode(
            &sibling_db.db,
            LOCAL,
            sibling_db.placement,
            lsn,
            &recovered
        ),
        Err(MetadataSinkError::ScopeMismatch(_))
    ));
    assert_eq!(sibling_db.snapshot(&sibling), sibling_before_kill);
    drop(sibling_db);

    let owner = fixture.open(&interrupted);
    owner.assert_empty();
    let receipt = owner.commit(lsn, &recovered);
    let recovered_state = owner.snapshot(&interrupted);
    expected_memory(
        &recovered_state,
        &interrupted,
        &recovered,
        receipt,
        lsn,
        interrupted_text,
        &interrupted_vector,
    );
    assert_eq!(
        fixture.open(&sibling).snapshot(&sibling),
        sibling_before_kill
    );
    drop(owner);

    let owner = fixture.open(&interrupted);
    let (replay_lsn, recovered) = reopen_wal(root.path(), &sibling_payload, &interrupted_payload);
    assert_eq!(replay_lsn, lsn);
    assert_eq!(owner.snapshot(&interrupted), recovered_state);
    assert_eq!(owner.commit(lsn, &recovered), receipt);
    assert_eq!(owner.snapshot(&interrupted), recovered_state);
    assert_eq!(
        fixture.open(&sibling).snapshot(&sibling),
        sibling_before_kill
    );
}

const HIT_SOCKET: &str = "hit.sock";
const HIT_VERIFIER: &str = "fixture-verifier";
const HIT_TARGET: u8 = 7;
const HIT_TEXT: &str = "content bound before the receipt owner is killed";
const HIT_REQUEST: RequestId = RequestId(Uuid::from_bytes([0x83; 16]));
const HIT_SESSION: SessionId = SessionId(9);

fn hit_request(owner: &OwnedSpace, text: &str) -> ContentHitRequest {
    ContentHitRequest::new(
        owner.paths.identity(),
        LOCAL,
        HIT_REQUEST,
        *blake3::hash(text.as_bytes()).as_bytes(),
        content_hash(text),
        HIT_SESSION,
        None,
    )
    .unwrap()
}

fn bind_hit(
    opened: &OpenedSpace,
    request: &ContentHitRequest,
    schema: bool,
) -> Result<Option<SpaceEncodeReceipt>, SpaceEncodeReceiptError> {
    opened
        .pin
        .commit_content_hit_with_keys(
            &opened.db,
            LOCAL,
            opened.placement,
            request,
            schema,
            opened
                .db
                .subject_keys(RowScope::new(
                    LOCAL,
                    opened.placement.intent().identity().space(),
                ))
                .as_deref()
                .map(|keys| keys as _),
        )
        .map(|hit| hit.map(|hit| *hit.receipt()))
}

#[test]
#[ignore = "run only as the owned crash-fixture child"]
fn bind_content_hit_child() {
    let root = PathBuf::from(std::env::var_os(CHILD_ROOT).expect("owned fixture path"));
    let mut stream = UnixStream::connect(root.join(HIT_SOCKET)).unwrap();
    stream.set_read_timeout(Some(CHILD_HOLD_TIMEOUT)).unwrap();
    stream.set_write_timeout(Some(CHILD_HOLD_TIMEOUT)).unwrap();
    let verifier = LogVerifier::from_bytes(&fs::read(root.join(HIT_VERIFIER)).unwrap()).unwrap();
    let mut fixture = Fixture::reopen(&root, verifier);
    let target = fixture.published(HIT_TARGET);
    let opened = fixture.open(&target);
    drop(fixture);

    let receipt = bind_hit(&opened, &hit_request(&target, HIT_TEXT), true)
        .unwrap()
        .unwrap();
    assert!(receipt.was_deduplicated());
    stream
        .write_all(&receipt.source_lsn().raw().to_le_bytes())
        .unwrap();
    let outcome = stream.read_exact(&mut [0]);
    drop(opened);
    panic!("content-hit child left the crash boundary: {outcome:?}");
}

fn seed_wal(root: &Path, sibling: &SpaceEncodePayload, target: &SpaceEncodePayload) {
    let wal_path = root.join("wal");
    let records = vec![sibling.wal_record(), target.wal_record()];
    glommio::LocalExecutorBuilder::default()
        .name("crash-fixture-seed")
        .spawn(move || async move {
            let wal = Wal::create(wal_path, SHARD).await.unwrap();
            assert_eq!(wal.append_many(records).await.unwrap(), [Lsn(1), Lsn(2)]);
        })
        .unwrap()
        .join()
        .unwrap();
}

fn stored_hit(opened: &OpenedSpace) -> SpaceEncodeReceipt {
    let txn = opened.db.read_txn().unwrap();
    read_space_encode_receipt(&txn, opened.pin.identity(), LOCAL, HIT_REQUEST)
        .unwrap()
        .unwrap()
}

#[test]
fn content_hit_crash_survives_kill_and_reopen() {
    let root = tempfile::tempdir().unwrap();
    let verifier = LogSigner::generate().unwrap().verifier();
    fs::write(root.path().join(HIT_VERIFIER), verifier.as_bytes()).unwrap();
    let mut fixture = Fixture::new(root.path(), verifier);
    let sibling = fixture.publish(4);
    let target = fixture.publish(HIT_TARGET);
    let sibling_text = "a sibling retains its independent content-hit receipt";
    let mut sibling_vector = [0.0; VECTOR_DIM];
    sibling_vector[0] = 1.0;
    let mut target_vector = [0.0; VECTOR_DIM];
    target_vector[1] = 1.0;
    let sibling_payload = fixture_payload(&sibling, sibling_text, &sibling_vector, true);
    let target_payload = fixture_payload(&target, HIT_TEXT, &target_vector, true);
    seed_wal(root.path(), &sibling_payload, &target_payload);

    let sibling_request = hit_request(&sibling, sibling_text);
    let sibling_db = fixture.open(&sibling);
    sibling_db.commit(Lsn(1), &sibling_payload);
    let sibling_before = sibling_db.snapshot(&sibling);
    let sibling_receipt = bind_hit(&sibling_db, &sibling_request, false)
        .unwrap()
        .unwrap();
    assert_eq!(sibling_db.snapshot(&sibling), sibling_before);
    drop(sibling_db);

    let target_db = fixture.open(&target);
    target_db.commit(Lsn(2), &target_payload);
    let target_before = target_db.snapshot(&target);
    assert_eq!(target_before.memory_count, 1);
    assert_eq!(target_before.fingerprints.len(), 1);
    assert_eq!(target_before.extraction_queue.len(), 1);
    drop(target_db);
    drop(fixture);

    let listener = UnixListener::bind(root.path().join(HIT_SOCKET)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut child = CrashChild::spawn(root.path(), "bind_content_hit_child");
    let mut stream = child.connect(&listener);
    assert_eq!(read_ack(&mut stream), Lsn(2));
    assert_eq!(child.kill_and_reap().signal(), Some(SIGKILL));

    let mut fixture = Fixture::reopen(root.path(), verifier);
    let (pin, _) = fixture.pin(&target);
    assert!(matches!(
        pin.open_clean_pinned(cache()),
        Err(SpaceRecordsError::RepairRequired)
    ));
    let (pin, placement) = fixture.pin(&target);
    let (db, pin) = pin.open_for_replay(cache()).unwrap();
    let recovered = OpenedSpace::with_keys(db, pin, placement, &target);
    let receipt = stored_hit(&recovered);
    assert_eq!(receipt.identity(), target.paths.identity());
    assert_eq!(receipt.request_id(), sibling_receipt.request_id());
    assert_eq!(receipt.memory_id(), sibling_receipt.memory_id());
    assert_eq!(receipt.namespace(), sibling_receipt.namespace());
    assert_eq!(
        receipt.request_digest(),
        blake3::hash(HIT_TEXT.as_bytes()).as_bytes()
    );
    assert_eq!(receipt.source_lsn(), Lsn(2));
    assert_eq!(sibling_receipt.source_lsn(), Lsn(1));
    assert_eq!(receipt.lsn(), Lsn::ZERO);
    assert_eq!(receipt.session_id(), HIT_SESSION);
    // A content hit reports when the memory it matched was ingested.
    assert_eq!(receipt.ingested_at(), target_before.receipt.ingested_at());
    assert_eq!(
        receipt.embedding_model_fp(),
        target_before.receipt.embedding_model_fp()
    );
    assert!(receipt.was_deduplicated());
    assert!(receipt.has_active_schema());
    assert!(receipt.queued_stages().next().is_none());
    assert_eq!(recovered.snapshot(&target), target_before);
    reopen_wal(root.path(), &sibling_payload, &target_payload);

    let txn = recovered.db.write_txn().unwrap();
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(
            MEMORY.to_be_bytes(),
            target_before.row.with_encoded_at_lsn(20),
        )
        .unwrap();
    txn.commit().unwrap();
    drop(recovered);

    let request = hit_request(&target, HIT_TEXT);
    let reopened = fixture.open(&target);
    assert_eq!(bind_hit(&reopened, &request, false).unwrap(), Some(receipt));
    let txn = reopened.db.write_txn().unwrap();
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .remove(MEMORY.to_be_bytes())
        .unwrap();
    txn.commit().unwrap();
    drop(reopened);

    let reopened = fixture.open(&target);
    let conflict = hit_request(&target, "same request with different content");
    assert!(matches!(
        bind_hit(&reopened, &conflict, false),
        Err(SpaceEncodeReceiptError::Conflict)
    ));
    assert_eq!(bind_hit(&reopened, &request, false).unwrap(), Some(receipt));
    assert_eq!(stored_hit(&reopened), receipt);
    let sibling_db = fixture.open(&sibling);
    assert_eq!(sibling_db.snapshot(&sibling), sibling_before);
    assert_eq!(stored_hit(&sibling_db), sibling_receipt);
    assert_eq!(
        bind_hit(&sibling_db, &sibling_request, true).unwrap(),
        Some(sibling_receipt)
    );
    reopen_wal(root.path(), &sibling_payload, &target_payload);
}
