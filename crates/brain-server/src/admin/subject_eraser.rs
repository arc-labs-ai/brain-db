//! Admin erasure and holds against the shard's namespace stores and key trees.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use brain_core::NamespaceId;
use brain_metadata::entity::erasure::{
    subject_erase_phase1_in, subject_erase_phase1_live_store, Phase1Error,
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
    shard: brain_core::ShardId,
    id: NamespaceId,
    /// The namespace's `ns.meta`: its space registry and legal holds.
    db: Arc<MetadataDb>,
    /// Resolves the store of each space the erasure sweeps.
    stores: brain_planner::executor::context::NamespaceStores,
    receipt_path: PathBuf,
}

/// Keep the per-space phase 2 marker eviction reads (§8c) in step with a
/// receipt: a phase 1 receipt pins every space it reached, and its phase 2
/// completion releases them.
fn mark_phase2(
    wtxn: &redb::WriteTransaction,
    namespace_id: u32,
    receipt: &brain_metadata::erasure_receipt::ErasureReceipt,
) -> Result<(), brain_metadata::tables::residency::ResidencyError> {
    use brain_metadata::erasure_receipt::ReceiptKind;
    use brain_metadata::tables::residency::{phase2_pending_complete, phase2_pending_note};
    match receipt.kind {
        ReceiptKind::Phase1 => {
            for space in &receipt.spaces {
                phase2_pending_note(wtxn, namespace_id, *space, receipt.seq)?;
            }
        }
        ReceiptKind::Phase2Completion { completes_seq } => {
            phase2_pending_complete(wtxn, namespace_id, completes_seq)?;
        }
    }
    Ok(())
}

/// A namespace's receipt chain, opened once and shared: the chain is a redb
/// file, which refuses a second open in one process.
fn cached_log<'a>(
    receipts: &'a mut HashMap<PathBuf, ReceiptLog>,
    path: &PathBuf,
) -> Result<&'a ReceiptLog, EraseError> {
    if !receipts.contains_key(path) {
        let log = ReceiptLog::open(path).map_err(|e| failed("receipt open", e))?;
        receipts.insert(path.clone(), log);
    }
    receipts
        .get(path)
        .ok_or_else(|| failed("receipt", "namespace receipt chain is not open"))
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
            let db = stores
                .namespace(id)
                .map_err(|e| failed("namespace store", e))?;
            let root = db
                .path()
                .parent()
                .ok_or_else(|| failed("namespace store", "missing namespace directory"))?;
            let receipt_path = root.join(ERASURE_RECEIPTS_FILE);
            return Ok(NamespaceStore {
                shard: shard.shard_id(),
                id,
                db,
                stores: stores.clone(),
                receipt_path,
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
    fn phase2_target(
        &self,
        namespace: &str,
        completes_seq: u64,
    ) -> Result<super::handlers::erasure::Phase2Target, EraseError> {
        use brain_metadata::erasure_receipt::ReceiptKind;
        let store = self.namespace(namespace)?;
        let shard_index = self
            .shards
            .iter()
            .position(|shard| shard.shard_id() == store.shard)
            .ok_or_else(|| failed("phase 2", "the namespace's shard is not running"))?;
        let mut receipts = self.receipts.lock();
        let log = cached_log(&mut receipts, &store.receipt_path)?;
        let phase1 = log
            .get(completes_seq)
            .map_err(|e| failed("receipt read", e))?
            .ok_or_else(|| failed("phase 2", format!("no receipt {completes_seq}")))?
            .receipt;
        if !matches!(phase1.kind, ReceiptKind::Phase1) {
            return Err(failed(
                "phase 2",
                format!("receipt {completes_seq} is not a phase 1"),
            ));
        }
        let completed = log
            .completion_of(completes_seq)
            .map_err(|e| failed("receipt read", e))?;
        Ok(super::handlers::erasure::Phase2Target {
            shard_index,
            namespace_id: store.id,
            phase1,
            completed,
        })
    }

    fn phase2_outstanding(&self, limit: usize) -> Result<Vec<(String, u64)>, EraseError> {
        use brain_metadata::erasure_receipt::ReceiptKind;
        // (issued_at, namespace, seq) of every phase 1 with no completion.
        let mut found: Vec<(u64, String, u64)> = Vec::new();
        let mut receipts = self.receipts.lock();
        for shard in self.shards.iter() {
            let Some(stores) = &shard.namespace_stores else {
                continue;
            };
            for (id, meta) in stores.sweep_namespaces() {
                let Some(dir) = meta.path().parent() else {
                    continue;
                };
                let path = dir.join(ERASURE_RECEIPTS_FILE);
                // A namespace that never erased has no chain; opening one
                // would create it.
                if !path.exists() {
                    continue;
                }
                let name = {
                    let rtxn = stores
                        .shared()
                        .read_txn()
                        .map_err(|e| failed("namespace registry", e))?;
                    match namespace_row(&rtxn, id).map_err(|e| failed("namespace registry", e))? {
                        Some(row) => row.name,
                        None => continue,
                    }
                };
                let log = cached_log(&mut receipts, &path)?;
                let (head, _) = log.head().map_err(|e| failed("receipt read", e))?;
                for seq in 0..=head {
                    let Some(signed) = log.get(seq).map_err(|e| failed("receipt read", e))? else {
                        continue;
                    };
                    if !matches!(signed.receipt.kind, ReceiptKind::Phase1) {
                        continue;
                    }
                    if log
                        .completion_of(seq)
                        .map_err(|e| failed("receipt read", e))?
                        .is_none()
                    {
                        found.push((signed.receipt.issued_at_unix_ms, name.clone(), seq));
                    }
                }
            }
        }
        found.sort();
        Ok(found
            .into_iter()
            .take(limit)
            .map(|(_, name, seq)| (name, seq))
            .collect())
    }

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
            .erasure_keys(store.shard, store.id)
            .map_err(|e| failed("keystore", e))?;
        let signer = sources.signer().map_err(|e| failed("signer", e))?;
        // The key half is namespace-scoped: the first successful call destroys
        // the subject's key for every space in the namespace.
        let space_db = match store.stores.space(store.id, space) {
            Ok(db) => db,
            // An Offloaded space's rows are in the archive store (§8c), and
            // its payloads there are ciphertext under the data key destroyed
            // here — destroying it reaches the archive without a rewrite
            // (§11a). There is no live store to sweep; the archive's
            // plaintext scope columns are the receipt's registered
            // not-reached class for the Offloaded archive.
            Err(brain_metadata::MetadataDbError::Offloaded(_)) => {
                let scope = RowScope::from_bytes(store.id.raw(), space);
                let rtxn = store.db.read_txn().map_err(|e| failed("hold read", e))?;
                if let Some(hold) =
                    brain_metadata::legal_hold::legal_holds_covering(&rtxn, scope, subject)
                        .map_err(|e| failed("hold read", e))?
                        .into_iter()
                        .next()
                {
                    return Err(EraseError::Held(hold));
                }
                let destruction = keys
                    .destroy_subject(&signer, subject, at_unix_ms)
                    .map_err(|e| failed("phase 1 key destruction", e))?;
                return Ok(Phase1Report {
                    destruction,
                    live_store: LiveStoreReport::default(),
                });
            }
            Err(e) => return Err(failed("space store", e)),
        };
        subject_erase_phase1_in(
            &store.db,
            &space_db,
            keys.as_ref(),
            &signer,
            RowScope::from_bytes(store.id.raw(), space),
            subject,
            at_unix_ms,
        )
        .map_err(|error| match error {
            Phase1Error::LegalHold(hold) => EraseError::Held(hold),
            other => failed("phase 1", other),
        })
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
            .erasure_keys(store.shard, store.id)
            .map_err(|e| failed("keystore", e))?;
        let space_db = match store.stores.space(store.id, space) {
            Ok(db) => db,
            // Nothing live to sweep: the rows are archived (see `phase1`).
            Err(brain_metadata::MetadataDbError::Offloaded(_)) => {
                return Ok(LiveStoreReport::default())
            }
            Err(e) => return Err(failed("space store", e)),
        };
        let wtxn = space_db
            .write_txn()
            .map_err(|e| failed("live-store transaction", e))?;
        let report = subject_erase_phase1_live_store(
            &wtxn,
            space_db.aids(),
            &*keys,
            RowScope::from_bytes(store.id.raw(), space),
            subject,
        )
        .map_err(|e| failed("live-store sweep", e))?;
        wtxn.commit().map_err(|e| failed("live-store commit", e))?;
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
        let log = cached_log(&mut receipts, &store.receipt_path)?;
        let signed = log
            .append(draft, &signer)
            .map_err(|e| failed("receipt append", e))?;
        // The per-space phase 2 marker eviction reads (§8c): a phase 1 pins
        // every space it reached until its completion is appended.
        let wtxn = store
            .db
            .write_txn()
            .map_err(|e| failed("phase 2 marker transaction", e))?;
        mark_phase2(&wtxn, store.id.raw(), &signed.receipt)
            .map_err(|e| failed("phase 2 marker", e))?;
        wtxn.commit()
            .map_err(|e| failed("phase 2 marker commit", e))?;
        Ok(signed)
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
    use super::*;
    use brain_metadata::erasure_receipt::{ErasureCounts, ErasureReceipt, ReceiptKind};
    use brain_metadata::tables::residency::phase2_pending_get;

    fn receipt(seq: u64, kind: ReceiptKind, spaces: Vec<[u8; 16]>) -> ErasureReceipt {
        ErasureReceipt {
            seq,
            prev: [0; 32],
            kind,
            namespace: "acme".into(),
            subject_bytes: [9; 16],
            spaces,
            destroyed_key_ids: Vec::new(),
            destruction_seqs: Vec::new(),
            counts: ErasureCounts::default(),
            issued_at_unix_ms: 0,
            phase2_deadline_unix_ms: 0,
            not_reached_count: 0,
            not_reached_digest: [0; 32],
            endpoints: Vec::new(),
            endpoints_stated: false,
            verifier: [0; 32],
        }
    }

    /// A phase 1 receipt pins every space it reached against eviction, and
    /// its phase 2 completion releases exactly those spaces (§8c).
    #[test]
    fn a_phase1_receipt_pins_its_spaces_until_its_completion() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("ns.meta")).unwrap();
        let (a, b, other) = ([1; 16], [2; 16], [3; 16]);

        let wtxn = db.write_txn().unwrap();
        mark_phase2(&wtxn, 1, &receipt(7, ReceiptKind::Phase1, vec![a, b])).unwrap();
        mark_phase2(&wtxn, 1, &receipt(8, ReceiptKind::Phase1, vec![other])).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(phase2_pending_get(&rtxn, 1, a).unwrap(), Some(7));
        assert_eq!(phase2_pending_get(&rtxn, 1, b).unwrap(), Some(7));
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        let completion = ReceiptKind::Phase2Completion { completes_seq: 7 };
        mark_phase2(&wtxn, 1, &receipt(9, completion, Vec::new())).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(phase2_pending_get(&rtxn, 1, a).unwrap(), None);
        assert_eq!(phase2_pending_get(&rtxn, 1, b).unwrap(), None);
        assert_eq!(
            phase2_pending_get(&rtxn, 1, other).unwrap(),
            Some(8),
            "another erasure's pin is untouched"
        );
    }
}
