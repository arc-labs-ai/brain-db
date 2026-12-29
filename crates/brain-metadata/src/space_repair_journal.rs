//! Durable exact-generation repair intents in the shard metadata store, at
//! most one per space slot.
//!
//! An intent names one generation of one space and is keyed by that space's
//! local namespace and space id, so spaces repair independently. Erasing a
//! space erases its intent with it: the generation it would repair no longer
//! exists.

use std::num::NonZeroUsize;
use std::ops::Range;

use brain_core::{NamespaceId, SpaceId};
use brain_storage::{wal::Lsn, GenerationFileIdentity, NamespaceUuid, ShardPaths, SpaceIdentity};
use redb::{Durability, ReadableTable, ReadableTableMetadata, TableDefinition, WriteTransaction};
use uuid::Uuid;

use crate::{MetadataDb, PlacementState, RecordsEvidence, SpacePlacement};

/// `local namespace (u32 BE) ‖ space id` of the slot an intent repairs.
const PENDING_REPAIRS: TableDefinition<[u8; KEY_LENGTH], &[u8]> =
    TableDefinition::new("__space_repair_intents");
const KEY_LENGTH: usize = 20;
const TAG: [u8; 4] = *b"BSRP";
const SHARD: Range<usize> = 4..20;
const LOCAL_NAMESPACE: Range<usize> = 20..24;
const NAMESPACE: Range<usize> = 24..40;
const SPACE: Range<usize> = 40..56;
const GENERATION: Range<usize> = 56..72;
const BINDING: Range<usize> = 72..88;
const RECORDS_FILE: Range<usize> = 88..104;
const RESOLVED_THROUGH: Range<usize> = 104..112;
const ATTEMPT: Range<usize> = 112..128;
const ROW_LENGTH: usize = ATTEMPT.end;

#[derive(Debug, thiserror::Error)]
pub enum SpaceRepairJournalError {
    #[error("repair intents belong to the shard metadata store")]
    WrongStore,
    #[error("repair intents require a nonzero shard UUID")]
    InvalidShard,
    #[error("repair intent requires an active generation in a user namespace")]
    InvalidTarget,
    #[error("stored space repair intent is malformed")]
    MalformedIntent,
    #[error("space repair intent belongs to another shard")]
    WrongShard,
    /// The slot already holds an unresolved intent for another exact
    /// generation, or the shard holds as many intents as it keeps spaces
    /// resident. Retryable once a repair completes.
    #[error("the space or the shard has no room for another repair intent")]
    Occupied,
    #[error("space repair intent changed before completion")]
    IntentChanged,
    #[error("space repair transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("space repair durability: {0}")]
    Durability(#[from] redb::SetDurabilityError),
    #[error("space repair table: {0}")]
    Table(#[from] redb::TableError),
    #[error("space repair storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("space repair journal commit requires reconciliation: {0}")]
    Commit(#[from] redb::CommitError),
}

/// Persisted control evidence for one Active file. Opening the file requires
/// the caller's separate descriptor pin and live custody proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceRepairTarget {
    namespace: NamespaceId,
    identity: SpaceIdentity,
    evidence: RecordsEvidence,
}

impl SpaceRepairTarget {
    pub fn from_active(
        namespace: NamespaceId,
        placement: SpacePlacement,
    ) -> Result<Self, SpaceRepairJournalError> {
        let PlacementState::Active(evidence) = placement.state() else {
            return Err(SpaceRepairJournalError::InvalidTarget);
        };
        if namespace.is_system() {
            return Err(SpaceRepairJournalError::InvalidTarget);
        }
        Ok(Self {
            namespace,
            identity: placement.intent().identity(),
            evidence,
        })
    }

    pub fn namespace(self) -> NamespaceId {
        self.namespace
    }

    pub fn identity(self) -> SpaceIdentity {
        self.identity
    }

    fn key(self) -> [u8; KEY_LENGTH] {
        slot_key(self.namespace.raw(), self.identity.space().into())
    }
}

fn slot_key(namespace_id: u32, space_id: [u8; 16]) -> [u8; KEY_LENGTH] {
    let mut key = [0; KEY_LENGTH];
    key[..4].copy_from_slice(&namespace_id.to_be_bytes());
    key[4..].copy_from_slice(&space_id);
    key
}

/// An immutable repair attempt. A retry must retain its original WAL bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceRepairIntent {
    shard: [u8; 16],
    target: SpaceRepairTarget,
    resolved_through: Lsn,
    attempt: Uuid,
}

impl SpaceRepairIntent {
    pub fn target(self) -> SpaceRepairTarget {
        self.target
    }

    pub fn resolved_through(self) -> Lsn {
        self.resolved_through
    }

    fn encode(self) -> [u8; ROW_LENGTH] {
        let mut row = [0; ROW_LENGTH];
        row[..4].copy_from_slice(&TAG);
        row[SHARD].copy_from_slice(&self.shard);
        row[LOCAL_NAMESPACE].copy_from_slice(&self.target.namespace.raw().to_be_bytes());
        row[NAMESPACE].copy_from_slice(self.target.identity.namespace().as_bytes());
        row[SPACE].copy_from_slice(self.target.identity.space().0.as_bytes());
        row[GENERATION].copy_from_slice(self.target.identity.generation().as_bytes());
        row[BINDING].copy_from_slice(&self.target.evidence.key_binding());
        row[RECORDS_FILE].copy_from_slice(&self.target.evidence.file().as_bytes());
        row[RESOLVED_THROUGH].copy_from_slice(&self.resolved_through.raw().to_be_bytes());
        row[ATTEMPT].copy_from_slice(self.attempt.as_bytes());
        row
    }

    /// Decodes the row stored under `key`; a row naming another slot than
    /// its key is malformed.
    fn decode_at(key: [u8; KEY_LENGTH], row: &[u8]) -> Result<Self, SpaceRepairJournalError> {
        let intent = Self::decode(row)?;
        if intent.target.key() != key {
            return Err(SpaceRepairJournalError::MalformedIntent);
        }
        Ok(intent)
    }

    fn decode(row: &[u8]) -> Result<Self, SpaceRepairJournalError> {
        use SpaceRepairJournalError::MalformedIntent;
        let row: &[u8; ROW_LENGTH] = row.try_into().map_err(|_| MalformedIntent)?;
        if row[..4] != TAG {
            return Err(MalformedIntent);
        }
        let shard = field(row, SHARD);
        let namespace = NamespaceId::from(u32::from_be_bytes(field(row, LOCAL_NAMESPACE)));
        let attempt = Uuid::from_bytes(field(row, ATTEMPT));
        if shard == [0; 16] || namespace.is_system() || attempt.is_nil() {
            return Err(MalformedIntent);
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(field(row, NAMESPACE)),
            SpaceId::from(field(row, SPACE)),
            Uuid::from_bytes(field(row, GENERATION)),
        )
        .map_err(|_| MalformedIntent)?;
        let file =
            GenerationFileIdentity::new(field(row, RECORDS_FILE)).map_err(|_| MalformedIntent)?;
        let evidence =
            RecordsEvidence::new(field(row, BINDING), file).map_err(|_| MalformedIntent)?;
        Ok(Self {
            shard,
            target: SpaceRepairTarget {
                namespace,
                identity,
                evidence,
            },
            resolved_through: Lsn(u64::from_be_bytes(field(row, RESOLVED_THROUGH))),
            attempt,
        })
    }
}

fn field<const N: usize>(row: &[u8; ROW_LENGTH], range: Range<usize>) -> [u8; N] {
    row[range]
        .try_into()
        .expect("fixed repair intent field width")
}

/// Creates the repair intent table, so a read transaction finds it on a store
/// no repair has reached yet.
pub fn materialize_space_repair_intent(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(PENDING_REPAIRS)?;
    Ok(())
}

/// Removes the pending repair intent of the space `(namespace_id, space_id)`,
/// in the shard store transaction that erases the space; answers whether one
/// was removed. Every other space's intent remains, and a malformed intent is
/// refused rather than removed.
pub fn purge_space_repair_intent(
    txn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<bool, SpaceRepairJournalError> {
    let key = slot_key(namespace_id, space_id);
    let mut table = txn.open_table(PENDING_REPAIRS)?;
    let present = match table.get(key)? {
        Some(stored) => {
            SpaceRepairIntent::decode_at(key, stored.value())?;
            true
        }
        None => false,
    };
    if present {
        table.remove(key)?;
    }
    Ok(present)
}

/// The shard's repair intents, one slot each, backing the registry's repair
/// admission. It admits at most `capacity` unresolved intents: as many as the
/// shard keeps spaces resident.
pub struct SpaceRepairJournal<'db> {
    db: &'db MetadataDb,
    shard: [u8; 16],
    capacity: NonZeroUsize,
}

impl<'db> SpaceRepairJournal<'db> {
    pub fn new(
        db: &'db MetadataDb,
        paths: &ShardPaths,
        shard: [u8; 16],
        capacity: NonZeroUsize,
    ) -> Result<Self, SpaceRepairJournalError> {
        if db.path() != paths.metadata_db() {
            return Err(SpaceRepairJournalError::WrongStore);
        }
        if shard == [0; 16] {
            return Err(SpaceRepairJournalError::InvalidShard);
        }
        Ok(Self {
            db,
            shard,
            capacity,
        })
    }

    /// Every unresolved intent in slot order. Their number is bounded by the
    /// capacity of the journal that began them.
    pub fn pending_all(&self) -> Result<Vec<SpaceRepairIntent>, SpaceRepairJournalError> {
        let txn = self.db.read_txn()?;
        let table = txn.open_table(PENDING_REPAIRS)?;
        let mut intents = Vec::with_capacity(usize::try_from(table.len()?).unwrap_or(0));
        for row in table.iter()? {
            let (key, stored) = row?;
            intents.push(self.decode(key.value(), stored.value())?);
        }
        Ok(intents)
    }

    /// The unresolved intent of `target`'s slot, which may name another exact
    /// generation than `target`.
    pub fn pending_for(
        &self,
        target: SpaceRepairTarget,
    ) -> Result<Option<SpaceRepairIntent>, SpaceRepairJournalError> {
        let txn = self.db.read_txn()?;
        let table = txn.open_table(PENDING_REPAIRS)?;
        let key = target.key();
        let stored = table.get(key)?;
        stored
            .map(|stored| self.decode(key, stored.value()))
            .transpose()
    }

    /// Seal the original bound before attempting a writable repair. A retry
    /// of the same target answers its original intent.
    pub fn begin(
        &self,
        target: SpaceRepairTarget,
        resolved_through: Lsn,
    ) -> Result<SpaceRepairIntent, SpaceRepairJournalError> {
        let key = target.key();
        let mut txn = self.db.write_txn()?;
        txn.set_durability(Durability::Immediate)?;
        let intent = {
            let mut table = txn.open_table(PENDING_REPAIRS)?;
            if let Some(stored) = table.get(key)? {
                let pending = self.decode(key, stored.value())?;
                return if pending.target == target {
                    Ok(pending)
                } else {
                    Err(SpaceRepairJournalError::Occupied)
                };
            }
            if table.len()? >= u64::try_from(self.capacity.get()).unwrap_or(u64::MAX) {
                return Err(SpaceRepairJournalError::Occupied);
            }
            let intent = SpaceRepairIntent {
                shard: self.shard,
                target,
                resolved_through,
                attempt: Uuid::now_v7(),
            };
            table.insert(key, intent.encode().as_slice())?;
            intent
        };
        txn.commit()?;
        Ok(intent)
    }

    /// Clear precisely the attempt whose engine and WAL bound the owner
    /// verified. Every other slot's intent remains.
    pub fn complete(&self, verified: SpaceRepairIntent) -> Result<(), SpaceRepairJournalError> {
        self.require_shard(verified)?;
        let key = verified.target.key();
        let mut txn = self.db.write_txn()?;
        txn.set_durability(Durability::Immediate)?;
        {
            let mut table = txn.open_table(PENDING_REPAIRS)?;
            let pending = table
                .get(key)?
                .map(|stored| self.decode(key, stored.value()))
                .transpose()?;
            if pending != Some(verified) {
                return Err(SpaceRepairJournalError::IntentChanged);
            }
            table.remove(key)?;
        }
        txn.commit()?;
        Ok(())
    }

    fn decode(
        &self,
        key: [u8; KEY_LENGTH],
        bytes: &[u8],
    ) -> Result<SpaceRepairIntent, SpaceRepairJournalError> {
        let intent = SpaceRepairIntent::decode_at(key, bytes)?;
        self.require_shard(intent)?;
        Ok(intent)
    }

    fn require_shard(&self, intent: SpaceRepairIntent) -> Result<(), SpaceRepairJournalError> {
        if intent.shard != self.shard {
            return Err(SpaceRepairJournalError::WrongShard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Barrier;

    use super::*;
    use crate::{CreatePlacement, ReservePlacement, SpacePlacements};

    const SHARD_ID: [u8; 16] = [4; 16];
    const NAMESPACE_ID: NamespaceId = NamespaceId(7);
    const CAPACITY: NonZeroUsize = NonZeroUsize::new(8).unwrap();

    fn fixture() -> (tempfile::TempDir, ShardPaths, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let paths = ShardPaths::at(dir.path());
        let db = MetadataDb::open(paths.metadata_db()).unwrap();
        (dir, paths, db)
    }

    fn journal<'db>(db: &'db MetadataDb, paths: &ShardPaths) -> SpaceRepairJournal<'db> {
        SpaceRepairJournal::new(db, paths, SHARD_ID, CAPACITY).unwrap()
    }

    fn active(number: u8) -> SpacePlacement {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("placement.redb")).unwrap();
        let namespace = NamespaceUuid::from_bytes([1; 16]);
        let placements = SpacePlacements::new(db.db(), namespace, NonZeroU64::MIN).unwrap();
        placements.initialize().unwrap();
        let identity = SpaceIdentity::new(
            namespace,
            SpaceId::from([number; 16]),
            Uuid::from_bytes([number + 1; 16]),
        )
        .unwrap();
        let intent = CreatePlacement::new(identity, [number; 16], [number; 32], 1);
        let ReservePlacement::Reserved(_) = placements.reserve(intent).unwrap() else {
            panic!("new fixture placement");
        };
        let evidence = RecordsEvidence::new(
            [number; 16],
            GenerationFileIdentity::new([number; 16]).unwrap(),
        )
        .unwrap();
        let initializing = placements.attest_initializing(intent, evidence).unwrap();
        let prepared = placements.prepare(initializing.intent(), evidence).unwrap();
        placements.activate(prepared).unwrap()
    }

    fn target(number: u8) -> SpaceRepairTarget {
        SpaceRepairTarget::from_active(NAMESPACE_ID, active(number)).unwrap()
    }

    /// Another exact generation file of `target`'s slot.
    fn other_file(target: SpaceRepairTarget) -> SpaceRepairTarget {
        SpaceRepairTarget {
            evidence: RecordsEvidence::new(
                target.evidence.key_binding(),
                GenerationFileIdentity::new([0xf2; 16]).unwrap(),
            )
            .unwrap(),
            ..target
        }
    }

    fn stored_row(db: &MetadataDb, key: [u8; KEY_LENGTH]) -> Option<Vec<u8>> {
        let txn = db.read_txn().unwrap();
        let table = txn.open_table(PENDING_REPAIRS).unwrap();
        let row = table.get(key).unwrap();
        row.map(|row| row.value().to_vec())
    }

    fn store_row(db: &MetadataDb, key: [u8; KEY_LENGTH], row: &[u8]) {
        let txn = db.write_txn().unwrap();
        txn.open_table(PENDING_REPAIRS)
            .unwrap()
            .insert(key, row)
            .unwrap();
        txn.commit().unwrap();
    }

    #[test]
    fn space_repair_journal_reopens_original_bound_and_refuses_other_owners_of_its_slot() {
        let (_dir, paths, db) = fixture();
        let repair_target = target(2);
        let original = journal(&db, &paths).begin(repair_target, Lsn(12)).unwrap();
        drop(db);

        let db = MetadataDb::open(paths.metadata_db()).unwrap();
        let journal = journal(&db, &paths);
        assert_eq!(journal.pending_for(repair_target).unwrap(), Some(original));
        assert_eq!(journal.pending_all().unwrap(), vec![original]);
        for ceiling in [Lsn::ZERO, Lsn(100)] {
            assert_eq!(journal.begin(repair_target, ceiling).unwrap(), original);
        }
        assert_eq!(original.target().namespace(), NAMESPACE_ID);
        assert_eq!(original.target().identity(), repair_target.identity());
        assert_eq!(original.resolved_through(), Lsn(12));
        let foreign_binding = SpaceRepairTarget {
            evidence: RecordsEvidence::new(
                [9; 16],
                GenerationFileIdentity::new([0xf2; 16]).unwrap(),
            )
            .unwrap(),
            ..repair_target
        };
        let other_generation =
            SpaceRepairTarget::from_active(NAMESPACE_ID, active_generation(2, 9)).unwrap();
        for other in [other_file(repair_target), foreign_binding, other_generation] {
            assert_eq!(journal.pending_for(other).unwrap(), Some(original));
            assert!(matches!(
                journal.begin(other, Lsn(100)),
                Err(SpaceRepairJournalError::Occupied)
            ));
        }
        assert_eq!(journal.pending_all().unwrap(), vec![original]);
    }

    /// The same space with another generation uuid.
    fn active_generation(number: u8, generation: u8) -> SpacePlacement {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("placement.redb")).unwrap();
        let namespace = NamespaceUuid::from_bytes([1; 16]);
        let placements = SpacePlacements::new(db.db(), namespace, NonZeroU64::MIN).unwrap();
        placements.initialize().unwrap();
        let identity = SpaceIdentity::new(
            namespace,
            SpaceId::from([number; 16]),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap();
        let intent = CreatePlacement::new(identity, [number; 16], [number; 32], 1);
        let ReservePlacement::Reserved(_) = placements.reserve(intent).unwrap() else {
            panic!("new fixture placement");
        };
        let evidence = RecordsEvidence::new(
            [number; 16],
            GenerationFileIdentity::new([number; 16]).unwrap(),
        )
        .unwrap();
        let initializing = placements.attest_initializing(intent, evidence).unwrap();
        let prepared = placements.prepare(initializing.intent(), evidence).unwrap();
        placements.activate(prepared).unwrap()
    }

    #[test]
    fn space_repair_journal_keys_intents_by_namespace_and_space() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        let first = journal.begin(target(2), Lsn(4)).unwrap();
        let second = journal.begin(target(3), Lsn(9)).unwrap();
        let foreign_namespace = SpaceRepairTarget::from_active(NamespaceId(8), active(2)).unwrap();
        assert_eq!(journal.pending_for(foreign_namespace).unwrap(), None);
        let third = journal.begin(foreign_namespace, Lsn(1)).unwrap();
        assert_eq!(journal.pending_all().unwrap(), vec![first, second, third]);
        assert_eq!(journal.pending_for(target(3)).unwrap(), Some(second));

        journal.complete(second).unwrap();
        assert_eq!(journal.pending_all().unwrap(), vec![first, third]);
        assert_eq!(journal.pending_for(target(3)).unwrap(), None);
        assert_eq!(journal.pending_for(target(2)).unwrap(), Some(first));
    }

    #[test]
    fn space_repair_journal_admits_at_most_its_capacity() {
        let (_dir, paths, db) = fixture();
        let journal = SpaceRepairJournal::new(&db, &paths, SHARD_ID, NonZeroUsize::MIN).unwrap();
        let first = journal.begin(target(2), Lsn(4)).unwrap();
        assert!(matches!(
            journal.begin(target(3), Lsn(4)),
            Err(SpaceRepairJournalError::Occupied)
        ));
        assert_eq!(journal.begin(target(2), Lsn(9)).unwrap(), first);
        journal.complete(first).unwrap();
        let second = journal.begin(target(3), Lsn(4)).unwrap();
        assert_eq!(journal.pending_all().unwrap(), vec![second]);
    }

    #[test]
    fn space_repair_journal_completion_cannot_clear_a_new_attempt() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        let repair_target = target(2);
        let first = journal.begin(repair_target, Lsn::ZERO).unwrap();
        journal.complete(first).unwrap();
        assert!(matches!(
            journal.complete(first),
            Err(SpaceRepairJournalError::IntentChanged)
        ));
        assert_eq!(journal.pending_for(repair_target).unwrap(), None);

        let second = journal.begin(repair_target, Lsn::ZERO).unwrap();
        assert_ne!(first, second);
        assert!(matches!(
            journal.complete(first),
            Err(SpaceRepairJournalError::IntentChanged)
        ));
        assert_eq!(journal.pending_for(repair_target).unwrap(), Some(second));
        journal.complete(second).unwrap();
        drop(db);
        let db = MetadataDb::open(paths.metadata_db()).unwrap();
        let reopened = SpaceRepairJournal::new(&db, &paths, SHARD_ID, CAPACITY).unwrap();
        assert_eq!(reopened.pending_all().unwrap(), vec![]);
    }

    #[test]
    fn space_repair_journal_refuses_foreign_or_malformed_state() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        assert_eq!(journal.pending_all().unwrap(), vec![]);
        let wrong_paths = ShardPaths::at(paths.metadata_db().with_extension("foreign"));
        assert!(matches!(
            SpaceRepairJournal::new(&db, &wrong_paths, SHARD_ID, CAPACITY),
            Err(SpaceRepairJournalError::WrongStore)
        ));
        assert!(matches!(
            SpaceRepairJournal::new(&db, &paths, [0; 16], CAPACITY),
            Err(SpaceRepairJournalError::InvalidShard)
        ));
        let repair_target = target(2);
        let original = journal.begin(repair_target, Lsn(3)).unwrap();
        let wrong_shard = SpaceRepairJournal::new(&db, &paths, [5; 16], CAPACITY).unwrap();
        assert!(matches!(
            wrong_shard.pending_all(),
            Err(SpaceRepairJournalError::WrongShard)
        ));
        assert!(matches!(
            wrong_shard.pending_for(repair_target),
            Err(SpaceRepairJournalError::WrongShard)
        ));
        assert!(matches!(
            wrong_shard.complete(original),
            Err(SpaceRepairJournalError::WrongShard)
        ));

        let mut malformed = original.encode();
        malformed[RECORDS_FILE].fill(0);
        store_row(&db, repair_target.key(), &malformed);
        assert!(matches!(
            journal.pending_all(),
            Err(SpaceRepairJournalError::MalformedIntent)
        ));
        assert!(matches!(
            journal.pending_for(repair_target),
            Err(SpaceRepairJournalError::MalformedIntent)
        ));
        assert!(matches!(
            journal.begin(repair_target, Lsn(10)),
            Err(SpaceRepairJournalError::MalformedIntent)
        ));
        assert!(matches!(
            journal.complete(original),
            Err(SpaceRepairJournalError::MalformedIntent)
        ));
        assert_eq!(
            stored_row(&db, repair_target.key()).as_deref(),
            Some(malformed.as_slice())
        );
    }

    #[test]
    fn space_repair_journal_refuses_an_intent_stored_under_another_slot() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        let original = journal.begin(target(2), Lsn(3)).unwrap();
        let elsewhere = target(3).key();
        store_row(&db, elsewhere, &original.encode());
        assert!(matches!(
            journal.pending_all(),
            Err(SpaceRepairJournalError::MalformedIntent)
        ));
        assert!(matches!(
            journal.pending_for(target(3)),
            Err(SpaceRepairJournalError::MalformedIntent)
        ));
        assert_eq!(journal.pending_for(target(2)).unwrap(), Some(original));
    }

    fn purge(db: &MetadataDb, namespace: NamespaceId, space: SpaceId) -> bool {
        let txn = db.write_txn().unwrap();
        let removed = purge_space_repair_intent(&txn, namespace.raw(), space.into()).unwrap();
        txn.commit().unwrap();
        removed
    }

    #[test]
    fn space_repair_journal_purge_removes_only_the_erased_spaces_intent() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        let repair_target = target(2);
        let space = repair_target.identity().space();
        assert!(!purge(&db, NAMESPACE_ID, space), "an empty journal");

        let original = journal.begin(repair_target, Lsn(5)).unwrap();
        let other = journal.begin(target(3), Lsn(6)).unwrap();
        assert!(!purge(&db, NamespaceId(8), space));
        assert_eq!(journal.pending_all().unwrap(), vec![original, other]);

        assert!(purge(&db, NAMESPACE_ID, space));
        assert_eq!(journal.pending_all().unwrap(), vec![other]);
        assert!(!purge(&db, NAMESPACE_ID, space));
        let next = journal.begin(repair_target, Lsn(7)).unwrap();
        assert_eq!(journal.pending_all().unwrap(), vec![next, other]);
    }

    #[test]
    fn space_repair_journal_purge_refuses_a_malformed_intent() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        let repair_target = target(2);
        let mut malformed = journal.begin(repair_target, Lsn(5)).unwrap().encode();
        malformed[..4].fill(0);
        let txn = db.write_txn().unwrap();
        txn.open_table(PENDING_REPAIRS)
            .unwrap()
            .insert(repair_target.key(), malformed.as_slice())
            .unwrap();
        assert!(matches!(
            purge_space_repair_intent(
                &txn,
                NAMESPACE_ID.raw(),
                repair_target.identity().space().into()
            ),
            Err(SpaceRepairJournalError::MalformedIntent)
        ));
    }

    #[test]
    fn space_repair_journal_serializes_competing_targets_in_one_slot() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        let one = target(2);
        let two = other_file(one);
        let barrier = Barrier::new(2);
        let (first, second) = std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                barrier.wait();
                journal.begin(one, Lsn(2))
            });
            let second = scope.spawn(|| {
                barrier.wait();
                journal.begin(two, Lsn(7))
            });
            (first.join().unwrap(), second.join().unwrap())
        });
        let winner = match (first, second) {
            (Ok(intent), Err(SpaceRepairJournalError::Occupied))
            | (Err(SpaceRepairJournalError::Occupied), Ok(intent)) => intent,
            other => panic!("expected one repair owner: {other:?}"),
        };
        assert_eq!(journal.pending_all().unwrap(), vec![winner]);
    }

    #[test]
    fn space_repair_journal_repairs_two_slots_concurrently() {
        let (_dir, paths, db) = fixture();
        let journal = journal(&db, &paths);
        let (one, two) = (target(2), target(3));
        let barrier = Barrier::new(2);
        // Every thread reaches every barrier, so a refused step fails the
        // test instead of stranding the other thread.
        let repair = |target: SpaceRepairTarget, through: Lsn| {
            barrier.wait();
            let intent = journal.begin(target, through);
            barrier.wait();
            let both = journal.pending_all();
            barrier.wait();
            let completed = intent.as_ref().ok().map(|intent| journal.complete(*intent));
            (intent, both, completed)
        };
        let (first, second) = std::thread::scope(|scope| {
            let first = scope.spawn(|| repair(one, Lsn(2)));
            let second = scope.spawn(|| repair(two, Lsn(7)));
            (first.join().unwrap(), second.join().unwrap())
        });
        let (first, seen_by_first, first_completed) = first;
        let (second, seen_by_second, second_completed) = second;
        let (first, second) = (first.unwrap(), second.unwrap());
        let (seen_by_first, seen_by_second) = (seen_by_first.unwrap(), seen_by_second.unwrap());
        first_completed.expect("first began").unwrap();
        second_completed.expect("second began").unwrap();
        assert_eq!(first.target(), one);
        assert_eq!(second.target(), two);
        assert_eq!(seen_by_first, vec![first, second]);
        assert_eq!(seen_by_second, vec![first, second]);
        assert_eq!(journal.pending_all().unwrap(), vec![]);
    }
}
