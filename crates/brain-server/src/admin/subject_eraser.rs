//! Admin erasure and holds against the shard's namespace stores and key trees.

use std::collections::HashMap;
use std::path::PathBuf;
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
    receipts: Mutex<HashMap<PathBuf, ReceiptLog>>,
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
            receipts: Mutex::new(HashMap::new()),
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

    fn keys(&self) -> Result<&KeystoreKeySources, EraseError> {
        self.keys
            .as_deref()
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

    fn phase1(
        &self,
        namespace: &str,
        space: [u8; 16],
        subject: SubjectId,
        at_unix_ms: u64,
    ) -> Result<Phase1Report, EraseError> {
        let store = self.namespace(namespace)?;
        let sources = self.keys()?;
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
        store
            .shard
            .evict_erased_subject_indexes(store.id.raw(), space, &report.live_store);
        Ok(report)
    }

    fn phase1_live_store(
        &self,
        namespace: &str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Result<LiveStoreReport, EraseError> {
        let store = self.namespace(namespace)?;
        let keys = self
            .keys()?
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
        // bound to the chain head that the append extends.
        let mut receipts = self.receipts.lock();
        if !receipts.contains_key(&store.receipt_path) {
            let log =
                ReceiptLog::open(&store.receipt_path).map_err(|e| failed("receipt open", e))?;
            receipts.insert(store.receipt_path.clone(), log);
        }
        let log = receipts
            .get(&store.receipt_path)
            .ok_or_else(|| failed("receipt", "namespace receipt chain is not open"))?;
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
