//! Admin erasure and holds against the shard's namespace stores and key trees.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::NamespaceId;
use brain_metadata::entity::erasure::{
    subject_erase_phase1, subject_erase_phase1_live_store, Phase1Error,
};
use brain_metadata::erasure_receipt::{
    ReceiptDraft, ReceiptLog, SignedReceipt, ERASURE_RECEIPTS_FILE,
};
use brain_metadata::legal_hold::{
    legal_hold_release, legal_hold_set, legal_holds_in_space, HoldScope, LegalHold,
};
use brain_metadata::namespace::{namespace_lookup_by_name, namespace_row};
use brain_metadata::{LiveStoreReport, MetadataDb, Phase1Report, RowScope, SubjectId};
use parking_lot::Mutex;

use super::handlers::erasure::{EraseError, SubjectEraser};
use crate::shard::keys::KeystoreKeySources;
use crate::shard::ShardHandle;

pub(crate) struct StoreSubjectEraser {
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
    pub(crate) fn new(
        shards: Arc<Vec<ShardHandle>>,
        keys: Option<Arc<KeystoreKeySources>>,
    ) -> Self {
        Self {
            shards,
            keys,
            receipt_appends: Mutex::new(()),
        }
    }

    fn namespace(&self, name: &str) -> Result<NamespaceStore, EraseError> {
        for shard in self.shards.iter() {
            let Some(stores) = &shard.namespace_stores else {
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

    fn keys(&self) -> Result<&Arc<KeystoreKeySources>, EraseError> {
        self.keys
            .as_ref()
            .ok_or_else(|| failed("keystore", "no key material configured"))
    }
}

impl SubjectEraser for StoreSubjectEraser {
    fn spaces_holding(
        &self,
        namespace: &str,
        _subject: SubjectId,
    ) -> Result<Vec<[u8; 16]>, EraseError> {
        let store = self.namespace(namespace)?;
        let rtxn = store
            .db
            .read_txn()
            .map_err(|e| failed("space registry", e))?;
        // Over-enumerates every registered space: no query tests subject membership
        // across all row types. Extra spaces cost hold consults and live-store
        // sweeps, and a hold in an unrelated space can refuse the erasure.
        brain_metadata::registry::space_list(&rtxn, store.id.raw(), 0)
            .map(|spaces| spaces.into_iter().map(|entry| entry.space_id).collect())
            .map_err(|e| failed("space registry", e))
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

    fn phase1<'a>(
        &'a self,
        namespace: &'a str,
        space: [u8; 16],
        subject: SubjectId,
        at_unix_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<Phase1Report, EraseError>> + Send + 'a>> {
        Box::pin(async move {
            let store = self.namespace(namespace)?;
            let sources = Arc::clone(self.keys()?);
            let shard = store.shard.clone();
            shard
                .hype_cleanup()
                .run(move || {
                    let keys = sources
                        .erasure_keys(&store.paths)
                        .map_err(|e| failed("keystore", e))?;
                    let signer = sources.signer().map_err(|e| failed("signer", e))?;
                    // The key half is namespace-scoped: the first successful call destroys
                    // the subject's key for every space in the namespace.
                    let report = subject_erase_phase1(
                        &store.db,
                        keys.as_ref(),
                        &signer,
                        RowScope::from_bytes(store.id.raw(), space),
                        subject,
                        at_unix_ms,
                    )
                    .map_err(|error| match error {
                        Phase1Error::LegalHold(hold) => EraseError::Held(hold),
                        other => failed("phase 1", other),
                    })?;
                    store.shard.evict_erased_subject_indexes(
                        store.id.raw(),
                        space,
                        &report.live_store,
                    );
                    Ok(report)
                })
                .await
                .map_err(|error| failed("HyPE cleanup worker", error))?
        })
    }

    fn phase1_live_store<'a>(
        &'a self,
        namespace: &'a str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Pin<Box<dyn Future<Output = Result<LiveStoreReport, EraseError>> + Send + 'a>> {
        Box::pin(async move {
            let store = self.namespace(namespace)?;
            let sources = Arc::clone(self.keys()?);
            let shard = store.shard.clone();
            shard
                .hype_cleanup()
                .run(move || {
                    let keys = sources
                        .erasure_keys(&store.paths)
                        .map_err(|e| failed("keystore", e))?;
                    let wtxn = store
                        .db
                        .write_txn()
                        .map_err(|e| failed("live-store transaction", e))?;
                    let report = subject_erase_phase1_live_store(
                        &wtxn,
                        store.db.aids(),
                        &*keys,
                        RowScope::from_bytes(store.id.raw(), space),
                        subject,
                    )
                    .map_err(|e| failed("live-store sweep", e))?;
                    wtxn.commit().map_err(|e| failed("live-store commit", e))?;
                    store
                        .shard
                        .evict_erased_subject_indexes(store.id.raw(), space, &report);
                    Ok(report)
                })
                .await
                .map_err(|error| failed("HyPE cleanup worker", error))?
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
            RowScope::from_bytes(store.id.raw(), space),
            covers,
            set_by,
            reason,
            at_unix_ms,
        )
        .map_err(|e| failed("hold set", e))?;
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
mod tests {
    use std::future::poll_fn;
    use std::task::Poll;
    use std::time::Duration;

    use brain_core::{MemoryId, SpaceId, VECTOR_DIM};
    use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedFuture};
    use brain_metadata::{hype_has_vectors, hype_vector_put};
    use brain_ops::{DispatchOutcome, RequestCaller};
    use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
    use brain_protocol::envelope::response::ResponseBody;
    use brain_protocol::WaitMode;
    use tokio::time::timeout;
    use tracing::Instrument as _;

    use super::*;
    use crate::config::KeystoreConfig;
    use crate::shard::{keys, spawn_shard, ShardSpawnConfig};

    const NAMESPACE: &str = "erasure-worker-test";
    const DEADLINE: Duration = Duration::from_secs(5);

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

    async fn encode_in_space(
        shard: &ShardHandle,
        name: &str,
        subject: SubjectId,
    ) -> ([u8; 16], MemoryId) {
        let space = SpaceId::derive_from_string(NAMESPACE, name);
        let mut caller = RequestCaller::for_tests();
        caller.user_id = subject.to_bytes();
        caller.namespace = NAMESPACE.into();
        caller.space_id = space;
        caller.space_string = name.into();

        let created = dispatch(
            shard,
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                request_id: *uuid::Uuid::now_v7().as_bytes(),
                act_as: None,
            }),
            caller.clone(),
        )
        .await;
        assert!(matches!(created, ResponseBody::SpaceCreate(_)));

        let response = dispatch(
            shard,
            RequestBody::Encode(EncodeRequest {
                text: format!("Memory in {name}"),
                session_id: 1,
                request_id: *uuid::Uuid::now_v7().as_bytes(),
                txn_id: None,
                occurred_at_unix_nanos: None,
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: true,
            }),
            caller,
        )
        .await;
        let ResponseBody::Encode(encoded) = response else {
            panic!("expected ENCODE acknowledgement");
        };
        (space.into(), MemoryId::from_raw(encoded.memory_id))
    }

    async fn assert_pending<F: Future + ?Sized>(mut future: Pin<&mut F>) {
        assert!(
            poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx).is_pending())).await,
            "erasure must wait while the worker permit is held"
        );
    }

    fn receipt_draft(subject: SubjectId, space: [u8; 16]) -> ReceiptDraft {
        ReceiptDraft {
            kind: brain_metadata::erasure_receipt::ReceiptKind::Phase1,
            namespace: NAMESPACE.into(),
            subject_bytes: subject.to_bytes(),
            spaces: vec![space],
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
        let subject = SubjectId::from_bytes([0x2b; 16]);
        let (space, _memory) = encode_in_space(&shard, "receipts", subject).await;

        {
            let eraser = StoreSubjectEraser::new(Arc::new(vec![shard.clone()]), Some(sources));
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

        drop(shard);
        tokio::task::spawn_blocking(move || joiner.join())
            .in_current_span()
            .await
            .expect("blocking join")
            .expect("shard joins cleanly");
    }

    #[tokio::test]
    async fn subject_erasure_phase1_and_live_sweep_wait_for_hype_worker() {
        let dir = tempfile::tempdir().unwrap();
        let keystore = KeystoreConfig {
            dir: Some(dir.path().join("keystore")),
            replica_dir: Some(dir.path().join("destruction-log")),
            signing_seed: None,
        };
        let sources = Arc::new(keys::open(&keystore, dir.path(), None).unwrap());
        let config = ShardSpawnConfig::new(dir.path().join("shard"), Arc::new(FixedDispatcher))
            .with_key_sources(sources.clone());
        let (shard, joiner) = spawn_shard(0, config).unwrap();
        let subject = SubjectId::from_bytes([0x2a; 16]);
        let (first_space, first_memory) = encode_in_space(&shard, "first", subject).await;
        let (second_space, second_memory) = encode_in_space(&shard, "second", subject).await;

        {
            let eraser = StoreSubjectEraser::new(Arc::new(vec![shard.clone()]), Some(sources));
            let store = eraser.namespace(NAMESPACE).unwrap();
            let aids = store.db.aids().unwrap();
            let write = aids.write_txn().unwrap();
            for memory in [first_memory, second_memory] {
                hype_vector_put(&write, memory, 0, &vector()).unwrap();
            }
            write.commit().unwrap();
            let has_aid = |memory| hype_has_vectors(&aids.read_txn().unwrap(), memory).unwrap();

            assert!(eraser
                .hold_set(
                    NAMESPACE,
                    first_space,
                    HoldScope::Subject(subject),
                    "operator",
                    "test hold",
                    1_700_000_000_000,
                )
                .unwrap());
            let held = timeout(
                DEADLINE,
                eraser.phase1(NAMESPACE, first_space, subject, 1_700_000_000_000),
            )
            .await
            .unwrap();
            assert!(matches!(held, Err(EraseError::Held(_))));
            assert!(has_aid(first_memory));
            assert!(eraser
                .hold_release(NAMESPACE, first_space, HoldScope::Subject(subject))
                .unwrap());

            let fence = timeout(DEADLINE, shard.hype_cleanup().restore_fence())
                .await
                .unwrap();
            let mut phase1 = eraser.phase1(NAMESPACE, first_space, subject, 1_700_000_000_000);
            assert_pending(phase1.as_mut()).await;
            assert!(has_aid(first_memory));
            assert!(has_aid(second_memory));
            drop(fence);

            let report = timeout(DEADLINE, phase1).await.unwrap().unwrap();
            assert!(report.destruction.data_key.key_was_live);
            assert_eq!(report.live_store.aids_dropped, 1);
            assert!(!has_aid(first_memory));
            assert!(has_aid(second_memory));

            let fence = timeout(DEADLINE, shard.hype_cleanup().restore_fence())
                .await
                .unwrap();
            let mut sweep = eraser.phase1_live_store(NAMESPACE, second_space, subject);
            assert_pending(sweep.as_mut()).await;
            assert!(has_aid(second_memory));
            drop(fence);

            let report = timeout(DEADLINE, sweep).await.unwrap().unwrap();
            assert_eq!(report.aids_dropped, 1);
            assert!(!has_aid(second_memory));
        }

        drop(shard);
        tokio::task::spawn_blocking(move || joiner.join())
            .in_current_span()
            .await
            .expect("blocking join")
            .expect("shard joins cleanly");
    }
}
