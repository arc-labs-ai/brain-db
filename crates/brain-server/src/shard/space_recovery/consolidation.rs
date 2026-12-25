//! Replay of `SpaceConsolidation` records.
//!
//! A step replays against the generation as replay has rebuilt it at the
//! record's LSN, so it decides the outcome the live lane decided: its memory
//! is written only while its sources are fresh, and its sources and settled
//! memories leave the consolidation queue whatever the outcome. A step at or
//! below the generation's last applied consolidation LSN writes nothing.
//!
//! A step whose memory belongs to a subject custody cites as erased in the
//! generation applies without its memory, as an ENCODE of that subject is
//! skipped; its memories still leave the queue, and the subject's erasure
//! record sweeps the rest.

use brain_core::SubjectId;
use brain_metadata::{
    consolidation_applied_through, LexicalIndexing, SpaceConsolidation, SubjectDataKeys,
};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::ProcessLexicalAnalyzer;
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::SpaceConsolidationPayload;
use brain_storage::wal::Lsn;

use super::{scope, unavailable, unproven, ReplayGeneration, SpaceRecovery};

impl SpaceRecovery {
    /// Replays one consolidation record into the generation that owns it.
    /// The record's local namespace owns it; a body that does not decode is
    /// corruption.
    pub fn apply_consolidation(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceConsolidationPayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        let erased = owner.apply_consolidation(lsn, record)?;
        drop(owner);
        self.count_erased(record.identity(), erased);
        Ok(())
    }
}

impl ReplayGeneration {
    /// Applies the step at its LSN; answers 1 when its memory is left out
    /// because its subject's key is erased, else 0. Under a pending repair
    /// the generation must already have applied a step at or after this LSN,
    /// and nothing is written.
    fn apply_consolidation(
        &mut self,
        lsn: Lsn,
        record: &SpaceConsolidationPayload,
    ) -> Result<u64, MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
        }
        let identity = self.pin.identity();
        if record.identity() != identity || record.local_namespace() != self.namespace {
            return Err(scope(
                "consolidation belongs to another exact generation or namespace",
            ));
        }
        let step = SpaceConsolidation::from_record(record).map_err(|invalid| {
            MetadataSinkError::Corruption(format!(
                "space consolidation at lsn {} refused by generation {}: {invalid}",
                lsn.raw(),
                identity.generation()
            ))
        })?;
        if self.verify_through.is_some() {
            let txn = self.db.read_txn().map_err(unavailable)?;
            let applied = consolidation_applied_through(&txn).map_err(unavailable)?;
            return match applied {
                Some(applied) if applied.raw() >= lsn.raw() => Ok(0),
                _ => Err(unproven("consolidation", identity, lsn)),
            };
        }
        let (keys, erased) = match step.memory() {
            Some(memory) => {
                let body = memory.body_for(identity, self.namespace).map_err(scope)?;
                let keys = self.payload_keys(lsn, body.subject.map(SubjectId::from_bytes))?;
                let erased = u64::from(keys.is_none());
                (keys, erased)
            }
            None => (None, 0),
        };
        let txn = match &keys {
            Some(keys) => self.generation_write_txn(lsn, keys)?,
            None => self.db.statement_write_txn().map_err(unavailable)?,
        };
        let analyzer = ProcessLexicalAnalyzer::shared();
        let lexical = keys
            .as_ref()
            .map(|keys| LexicalIndexing::new(analyzer.as_ref(), keys));
        self.pin.commit_space_consolidation(
            &self.db,
            txn,
            self.namespace,
            self.placement,
            lsn,
            &step,
            keys.as_ref().map(|keys| keys as &dyn SubjectDataKeys),
            lexical.as_ref(),
        )?;
        Ok(erased)
    }
}
