//! Admin erasure and holds against the shard's namespace stores, key trees
//! and space generations.

use std::future::Future;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::{NamespaceId, RequestId, SpaceId};
use brain_metadata::erasure_receipt::{
    ReceiptDraft, ReceiptLog, SignedReceipt, ERASURE_RECEIPTS_FILE,
};
use brain_metadata::legal_hold::{
    legal_hold_release, legal_hold_set, legal_holds_in_space, HoldScope, LegalHold, LegalHoldError,
};
use brain_metadata::namespace::{namespace_lookup_by_name, namespace_row};
use brain_metadata::{MetadataDb, PlacementState, RowScope, SpacePlacements, SubjectId};
use brain_ops::OpError;
use parking_lot::Mutex;

use super::handlers::erasure::{EraseError, SubjectEraser};
use crate::erasure_access::{DestructionSigner as _, ShardNamespaceStores as _};
use crate::shard::keys::KeystoreKeySources;
use crate::shard::{DispatchError, ShardHandle, SpaceSubjectEraseOutcome};

/// Placements read per registry page while enumerating a namespace's spaces.
const PLACEMENT_PAGE_ROWS: NonZeroUsize = match NonZeroUsize::new(256) {
    Some(rows) => rows,
    None => panic!("a placement page holds at least one row"),
};

pub struct StoreSubjectEraser {
    shards: Arc<Vec<ShardHandle>>,
    keys: Option<Arc<KeystoreKeySources>>,
    /// Serialises receipt appends. A chain is opened for one append and
    /// closed after it, so no namespace's chain stays open between erasures.
    receipt_appends: Mutex<()>,
}

struct NamespaceStore {
    shard: ShardHandle,
    id: NamespaceId,
    db: Arc<MetadataDb>,
    receipt_path: PathBuf,
    /// The namespace's own directory. Its key material is addressed by this,
    /// not by the tenant's name, so an erasure reaches the same key tree
    /// before and after a rename.
    paths: brain_storage::NamespacePaths,
}

fn failed(stage: &'static str, error: impl std::fmt::Display) -> EraseError {
    EraseError::Failed {
        stage,
        detail: error.to_string(),
    }
}

impl StoreSubjectEraser {
    pub fn new(shards: Arc<Vec<ShardHandle>>, keys: Option<Arc<KeystoreKeySources>>) -> Self {
        Self {
            shards,
            keys,
            receipt_appends: Mutex::new(()),
        }
    }

    fn namespace(&self, name: &str) -> Result<NamespaceStore, EraseError> {
        for shard in self.shards.iter() {
            let Some(stores) = shard.namespace_stores() else {
                continue;
            };
            let rtxn = stores
                .shared()
                .read_txn()
                .map_err(|e| failed("namespace registry", e))?;
            let Some(id) = namespace_lookup_by_name(&rtxn, name)
                .map_err(|e| failed("namespace registry", e))?
            else {
                continue;
            };
            namespace_row(&rtxn, id)
                .map_err(|e| failed("namespace registry", e))?
                .ok_or(EraseError::UnknownNamespace)?;
            let db = stores.get(id).map_err(|e| failed("namespace store", e))?;
            let paths = stores
                .namespace_paths(id)
                .map_err(|e| failed("namespace store", e))?;
            let receipt_path = paths.root().join(ERASURE_RECEIPTS_FILE);
            return Ok(NamespaceStore {
                shard: shard.clone(),
                id,
                db,
                receipt_path,
                paths,
            });
        }
        Err(EraseError::UnknownNamespace)
    }

    /// Every space of the namespace whose placement is `Active`. A space
    /// being created holds no subject rows yet, and a retiring space is being
    /// erased whole.
    fn list_active_spaces(&self, store: &NamespaceStore) -> Result<Vec<SpaceId>, EraseError> {
        let placements = SpacePlacements::new(store.db.db(), store.paths.uuid(), NonZeroU64::MIN)
            .map_err(|e| failed("space placements", e))?;
        let mut spaces = Vec::new();
        let mut after = None;
        loop {
            let (page, next) = placements
                .placement_page(after, PLACEMENT_PAGE_ROWS)
                .map_err(|e| failed("space placements", e))?
                .into_parts();
            spaces.extend(
                page.into_iter()
                    .filter(|placement| matches!(placement.state(), PlacementState::Active(_)))
                    .map(|placement| placement.intent().identity().space()),
            );
            match next {
                Some(space) => after = Some(space),
                None => return Ok(spaces),
            }
        }
    }

    fn keys(&self) -> Result<&Arc<KeystoreKeySources>, EraseError> {
        self.keys
            .as_ref()
            .ok_or_else(|| failed("keystore", "no key material configured"))
    }
}

impl SubjectEraser for StoreSubjectEraser {
    fn active_spaces(&self, namespace: &str) -> Result<Vec<[u8; 16]>, EraseError> {
        let store = self.namespace(namespace)?;
        Ok(self
            .list_active_spaces(&store)?
            .into_iter()
            .map(<[u8; 16]>::from)
            .collect())
    }

    fn spaces_holding(
        &self,
        namespace: &str,
        _subject: SubjectId,
        space: Option<[u8; 16]>,
    ) -> Result<Vec<[u8; 16]>, EraseError> {
        // Any active placement may hold subject rows.
        let Some(space) = space else {
            return self.active_spaces(namespace);
        };
        let store = self.namespace(namespace)?;
        let placements = SpacePlacements::new(store.db.db(), store.paths.uuid(), NonZeroU64::MIN)
            .map_err(|e| failed("space placements", e))?;
        let placement = placements
            .lookup(SpaceId::from(space))
            .map_err(|e| failed("space placements", e))?;
        if placement.is_some_and(|placement| matches!(placement.state(), PlacementState::Active(_)))
        {
            Ok(vec![space])
        } else {
            Ok(Vec::new())
        }
    }

    fn holds_covering(
        &self,
        namespace: &str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Result<Vec<LegalHold>, EraseError> {
        let mut holds = self.holds_in_space(namespace, space)?;
        holds.retain(|hold| match hold.covers {
            HoldScope::Space => true,
            HoldScope::Subject(held) => held == subject,
        });
        Ok(holds)
    }

    fn erase_in_space<'a>(
        &'a self,
        namespace: &'a str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Pin<Box<dyn Future<Output = Result<SpaceSubjectEraseOutcome, EraseError>> + Send + 'a>>
    {
        Box::pin(async move {
            let store = self.namespace(namespace)?;
            // The space owner hard-forgets the subject's sources and their assertions together.
            let refused = match store
                .shard
                .erase_space_subject(store.id, SpaceId::from(space), subject, RequestId::new())
                .await
            {
                Ok(outcome) => return Ok(outcome),
                Err(DispatchError::Op(OpError::Conflict(detail))) => detail,
                Err(error) => return Err(failed("space erasure", error)),
            };
            // The space's lane refuses a held subject whole; the hold it
            // found is named from the namespace's hold table.
            self.holds_covering(namespace, space, subject)?
                .into_iter()
                .next()
                .map_or_else(
                    || Err(failed("space erasure", refused)),
                    |hold| Err(EraseError::Held(hold)),
                )
        })
    }

    fn emit_receipt(
        &self,
        namespace: &str,
        draft: ReceiptDraft,
    ) -> Result<SignedReceipt, EraseError> {
        let store = self.namespace(namespace)?;
        if draft.namespace != namespace {
            return Err(failed("receipt", "draft names another namespace"));
        }
        let signer = self.keys()?.signer().map_err(|e| failed("signer", e))?;
        // One append at a time keeps the receipt's predecessor and sequence
        // bound to the chain head that the append extends. The chain is
        // closed when `log` drops, before the guard releases.
        let _append = self.receipt_appends.lock();
        let log = ReceiptLog::open(&store.receipt_path).map_err(|e| failed("receipt open", e))?;
        log.append(draft, &signer)
            .map_err(|e| failed("receipt append", e))
    }

    fn hold_set(
        &self,
        namespace: &str,
        space: [u8; 16],
        covers: HoldScope,
        set_by: &str,
        reason: &str,
        at_unix_ms: u64,
    ) -> Result<bool, EraseError> {
        let store = self.namespace(namespace)?;
        let wtxn = store
            .db
            .write_txn()
            .map_err(|e| failed("hold transaction", e))?;
        let placed = legal_hold_set(
            &wtxn,
            store.paths.uuid(),
            RowScope::from_bytes(store.id.raw(), space),
            covers,
            set_by,
            reason,
            at_unix_ms,
        )
        .map_err(|e| match e {
            LegalHoldError::SpaceRetiring => EraseError::SpaceRetiring,
            other => failed("hold set", other),
        })?;
        wtxn.commit().map_err(|e| failed("hold commit", e))?;
        Ok(placed)
    }

    fn hold_release(
        &self,
        namespace: &str,
        space: [u8; 16],
        covers: HoldScope,
    ) -> Result<bool, EraseError> {
        let store = self.namespace(namespace)?;
        let wtxn = store
            .db
            .write_txn()
            .map_err(|e| failed("hold transaction", e))?;
        let released =
            legal_hold_release(&wtxn, RowScope::from_bytes(store.id.raw(), space), covers)
                .map_err(|e| failed("hold release", e))?;
        wtxn.commit().map_err(|e| failed("hold commit", e))?;
        Ok(released)
    }

    fn holds_in_space(
        &self,
        namespace: &str,
        space: [u8; 16],
    ) -> Result<Vec<LegalHold>, EraseError> {
        let store = self.namespace(namespace)?;
        let rtxn = store
            .db
            .read_txn()
            .map_err(|e| failed("hold transaction", e))?;
        // An unreadable hold table refuses the erasure rather than proceeding
        // without knowing whether the subject's data must be preserved.
        legal_holds_in_space(&rtxn, RowScope::from_bytes(store.id.raw(), space))
            .map_err(|e| failed("hold read", e))
    }
}

#[cfg(test)]
pub mod tests {
    use std::time::Duration;

    use brain_core::{MemoryId, SpaceId, VECTOR_DIM};
    use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedFuture};

    use brain_metadata::begin_space_retirement;
    use brain_ops::{DispatchOutcome, RequestCaller};
    use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
    use brain_protocol::envelope::response::ResponseBody;
    use brain_protocol::WaitMode;
    use tokio::time::timeout;
    use tracing::Instrument as _;

    use super::*;
    use crate::config::KeystoreConfig;
    use crate::shard::{keys, spawn_shard, ShardJoiner, ShardSpawnConfig, SpaceSubjectErasure};

    pub const NAMESPACE: &str = "erasure-worker-test";
    const DEADLINE: Duration = Duration::from_secs(5);
    const AT_UNIX_MS: u64 = 1_700_000_000_000;

    struct FixedDispatcher;

    fn vector() -> [f32; VECTOR_DIM] {
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = 1.0;
        vector
    }

    impl Dispatcher for FixedDispatcher {
        fn embed<'a>(&'a self, _: &'a str) -> EmbedFuture<'a> {
            Box::pin(async { Ok(vector()) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![vector(); texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0x42; 16]
        }
    }

    pub struct Fixture {
        _dir: tempfile::TempDir,
        shard: ShardHandle,
        joiner: ShardJoiner,
        eraser: StoreSubjectEraser,
    }

    impl Fixture {
        pub fn spawn() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let keystore = KeystoreConfig {
                dir: Some(dir.path().join("keystore")),
                replica_dir: Some(dir.path().join("destruction-log")),
                signing_seed: None,
            };
            let sources = Arc::new(keys::open(&keystore, dir.path(), None).unwrap());
            let config = ShardSpawnConfig::new(dir.path().join("shard"), Arc::new(FixedDispatcher))
                .with_key_sources(sources.clone())
                .with_generation_custody(Some(sources.clone()));
            let (shard, joiner) = spawn_shard(0, config).unwrap();
            let eraser = StoreSubjectEraser::new(Arc::new(vec![shard.clone()]), Some(sources));
            Self {
                _dir: dir,
                shard,
                joiner,
                eraser,
            }
        }

        pub async fn join(self) {
            let Self {
                _dir,
                shard,
                joiner,
                eraser,
            } = self;
            drop(eraser);
            drop(shard);
            tokio::task::spawn_blocking(move || joiner.join())
                .in_current_span()
                .await
                .expect("blocking join")
                .expect("shard joins cleanly");
        }

        pub async fn erase(&self, space: [u8; 16], subject: SubjectId) -> SpaceSubjectErasure {
            match timeout(
                DEADLINE,
                self.eraser.erase_in_space(NAMESPACE, space, subject),
            )
            .await
            .expect("erasure completes")
            .expect("erasure succeeds")
            {
                SpaceSubjectEraseOutcome::Erased(erasure) => erasure,
                SpaceSubjectEraseOutcome::NotFound => panic!("the space is held"),
            }
        }

        pub fn eraser(&self) -> &StoreSubjectEraser {
            &self.eraser
        }

        pub async fn create(&self, space: &str) -> [u8; 16] {
            create_space(&self.shard, space).await
        }

        pub async fn seed(&self, space: &str, subject: SubjectId) {
            encode(&self.shard, space, subject).await;
        }

        pub fn receipt_path(&self) -> PathBuf {
            self.eraser.namespace(NAMESPACE).unwrap().receipt_path
        }

        pub fn first_receipt(&self) -> SignedReceipt {
            ReceiptLog::open(self.receipt_path())
                .unwrap()
                .get(1)
                .unwrap()
                .unwrap()
        }

        pub fn erasure_records(&self) -> Vec<brain_storage::wal::WalRecord> {
            use brain_storage::wal::{WalReader, WalRecordKind};
            WalReader::open(self.shard.wal_dir(), self.shard.shard_uuid())
                .unwrap()
                .map(Result::unwrap)
                .filter(|record| record.kind == WalRecordKind::SpaceSubjectErase)
                .collect()
        }

        fn hold(&self, space: [u8; 16], covers: HoldScope) -> Result<bool, EraseError> {
            self.eraser.hold_set(
                NAMESPACE,
                space,
                covers,
                "operator",
                "test hold",
                AT_UNIX_MS,
            )
        }
    }

    async fn dispatch(
        shard: &ShardHandle,
        request: RequestBody,
        caller: RequestCaller,
    ) -> ResponseBody {
        let outcome = timeout(
            DEADLINE,
            shard.dispatch_op(request, caller, tracing::Span::current()),
        )
        .await
        .expect("shard dispatch completes")
        .expect("shard dispatch succeeds");
        let DispatchOutcome::Single(body) = outcome else {
            panic!("expected a single response");
        };
        body
    }

    fn caller(name: &str, subject: SubjectId) -> RequestCaller {
        let mut caller = RequestCaller::for_tests();
        caller.user_id = subject.to_bytes();
        caller.namespace = NAMESPACE.into();
        caller.space_id = SpaceId::derive_from_string(NAMESPACE, name);
        caller.space_string = name.into();
        caller
    }

    async fn create_space(shard: &ShardHandle, name: &str) -> [u8; 16] {
        let caller = caller(name, SubjectId::from_bytes([0x01; 16]));
        let space = caller.space_id;
        let created = dispatch(
            shard,
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            }),
            caller,
        )
        .await;
        assert!(matches!(created, ResponseBody::SpaceCreate(_)));
        space.into()
    }

    async fn encode(shard: &ShardHandle, name: &str, subject: SubjectId) -> MemoryId {
        let response = dispatch(
            shard,
            RequestBody::Encode(EncodeRequest {
                source_context: None,
                text: format!("Memory in {name}"),
                session_id: 1,
                txn_id: None,
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: true,
            }),
            caller(name, subject),
        )
        .await;
        let ResponseBody::Encode(encoded) = response else {
            panic!("expected ENCODE acknowledgement");
        };
        MemoryId::from_raw(encoded.memory_id)
    }

    fn receipt_draft(subject: SubjectId, space: [u8; 16]) -> ReceiptDraft {
        ReceiptDraft {
            kind: brain_metadata::erasure_receipt::ReceiptKind::Phase1,
            namespace: NAMESPACE.into(),
            subjects: vec![brain_metadata::erasure_receipt::ReceiptSubject::new(
                space,
                subject.to_bytes(),
            )],
            destroyed_key_ids: vec![],
            destruction_seqs: vec![],
            counts: brain_metadata::erasure_receipt::ErasureCounts::default(),
            issued_at_unix_ms: 1_700_000_000_000,
            phase2_deadline_unix_ms: 1_700_000_000_001,
            endpoints: vec![],
            endpoints_stated: true,
        }
    }

    /// An appended receipt leaves its chain closed, so the receipt handles a
    /// process holds stay at most one however many namespaces have erased; a
    /// chain held open elsewhere refuses the append at "receipt open" and the
    /// next append, once it is free, extends the same chain.
    #[tokio::test]
    async fn a_receipt_append_leaves_the_chain_closed() {
        let fixture = Fixture::spawn();
        let subject = SubjectId::from_bytes([0x2b; 16]);
        let space = create_space(&fixture.shard, "receipts").await;
        encode(&fixture.shard, "receipts", subject).await;

        {
            let eraser = &fixture.eraser;
            let path = eraser.namespace(NAMESPACE).unwrap().receipt_path;

            let first = eraser
                .emit_receipt(NAMESPACE, receipt_draft(subject, space))
                .unwrap();
            assert_eq!(first.receipt.seq, 1);
            let reopened = ReceiptLog::open(&path).expect("the append closed the chain");
            assert_eq!(reopened.head().unwrap().0, 1);

            let refused = eraser.emit_receipt(NAMESPACE, receipt_draft(subject, space));
            assert!(
                matches!(
                    refused,
                    Err(EraseError::Failed {
                        stage: "receipt open",
                        ..
                    })
                ),
                "a chain held elsewhere refuses the append: {refused:?}"
            );
            drop(reopened);

            let second = eraser
                .emit_receipt(NAMESPACE, receipt_draft(subject, space))
                .unwrap();
            assert_eq!(second.receipt.seq, 2);
            assert_eq!(second.receipt.prev, first.receipt.hash());
            assert_eq!(ReceiptLog::open(&path).unwrap().head().unwrap().0, 2);
        }

        fixture.join().await;
    }

    #[tokio::test]
    async fn a_hold_on_a_retiring_space_is_refused_as_space_retiring() {
        let fixture = Fixture::spawn();
        let subject = SubjectId::from_bytes([0x2b; 16]);
        let space = create_space(&fixture.shard, "retiring").await;
        encode(&fixture.shard, "retiring", subject).await;

        {
            let store = fixture.eraser.namespace(NAMESPACE).unwrap();
            let placement =
                SpacePlacements::new(store.db.db(), store.paths.uuid(), NonZeroU64::MIN)
                    .unwrap()
                    .lookup(SpaceId::from(space))
                    .unwrap()
                    .expect("the created space is placed");
            begin_space_retirement(
                store.db.db(),
                placement.intent().identity(),
                store.id,
                [0xD1; 16],
            )
            .unwrap();

            for covers in [HoldScope::Space, HoldScope::Subject(subject)] {
                let refused = fixture.hold(space, covers);
                assert!(matches!(refused, Err(EraseError::SpaceRetiring)));
            }
            assert!(fixture
                .eraser
                .holds_in_space(NAMESPACE, space)
                .unwrap()
                .is_empty());
            assert!(
                fixture
                    .eraser
                    .spaces_holding(NAMESPACE, subject, None)
                    .unwrap()
                    .is_empty(),
                "a retiring space is not erased again"
            );
        }

        fixture.join().await;
    }

    #[tokio::test]
    async fn subject_erasure_reaches_every_active_generation_and_honours_holds() {
        let fixture = Fixture::spawn();
        let subject = SubjectId::from_bytes([0x2a; 16]);
        let bystander = SubjectId::from_bytes([0x3c; 16]);
        let first = create_space(&fixture.shard, "first").await;
        let second = create_space(&fixture.shard, "second").await;
        encode(&fixture.shard, "first", subject).await;
        encode(&fixture.shard, "first", bystander).await;
        encode(&fixture.shard, "second", subject).await;

        let mut spaces = fixture
            .eraser
            .spaces_holding(NAMESPACE, subject, None)
            .unwrap();
        spaces.sort_unstable();
        let mut expected = vec![first, second];
        expected.sort_unstable();
        assert_eq!(spaces, expected, "every active placement is enumerated");

        assert!(fixture.hold(first, HoldScope::Subject(subject)).unwrap());
        let held = timeout(
            DEADLINE,
            fixture.eraser.erase_in_space(NAMESPACE, first, subject),
        )
        .await
        .unwrap();
        let Err(EraseError::Held(hold)) = held else {
            panic!("a held subject is refused, got {held:?}");
        };
        assert_eq!(hold.covers, HoldScope::Subject(subject));
        assert!(fixture
            .eraser
            .hold_release(NAMESPACE, first, HoldScope::Subject(subject))
            .unwrap());

        let erased = fixture.erase(first, subject).await;
        assert!(erased.key_was_live(), "the refused erasure changed nothing");
        assert_eq!(erased.memories(), 1);
        assert!(erased.data_key().seq() > 0);
        assert!(erased.counts().keys_destroyed >= 1);

        let erased = fixture.erase(second, subject).await;
        assert!(erased.key_was_live());
        assert_eq!(erased.memories(), 1);

        let repeat = fixture.erase(first, subject).await;
        assert!(!repeat.key_was_live());
        assert_eq!(repeat.memories(), 0);
        assert_eq!(repeat.counts().keys_destroyed, 0);

        let other = fixture.erase(first, bystander).await;
        assert!(other.key_was_live(), "another subject's key is untouched");
        assert_eq!(other.memories(), 1);

        fixture.join().await;
    }
}
