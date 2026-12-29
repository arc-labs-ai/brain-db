//! Namespace control rows holding the registry row of each space generation
//! that is not resident.
//!
//! A space generation's records change only while it is resident. Its open
//! removes the summary before the records can take a write, and its close
//! records the summary once nothing shares the records any more, so a
//! summary that names the space's active generation equals that
//! generation's registry row. A generation with no summary — resident, or
//! last stopped without a close — is read from its own records.
//!
//! A summary holds the generation's oldest retained history stamp and
//! oldest tombstone instant. Maintenance can leave a closed generation
//! closed until it has work due.
//!
//! A summary is keyed like its space's placement and removed in the same
//! transaction as that placement.

use brain_storage::SpaceIdentity;

use crate::cascade::ForgetGrace;
use crate::tables::memory::restore_deadline;
use crate::HistoryRetention;
use redb::{
    Database, Durability, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction,
};

type Key = [u8; 32];

const SUMMARIES: TableDefinition<'static, &'static Key, &'static [u8]> =
    TableDefinition::new("space_summaries");
/// generation (16) | created (8) | last active (8) | memories (8) | sessions (4)
/// | holds history (1) | oldest history stamp (8) | holds tombstone (1) | oldest tombstone (8)
const FIXED_LEN: usize = 62;

/// The registry row a SPACE_LIST row shows for one space generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpaceSummary {
    space: String,
    created_at_unix_nanos: u64,
    last_active_unix_nanos: u64,
    memory_count: u64,
    session_count: u32,
    oldest_history_stamp: Option<u64>,
    oldest_tombstone: Option<u64>,
}

impl SpaceSummary {
    #[must_use]
    pub fn new(
        space: String,
        created_at_unix_nanos: u64,
        last_active_unix_nanos: u64,
        memory_count: u64,
        session_count: u32,
        oldest_history_stamp: Option<u64>,
        oldest_tombstone: Option<u64>,
    ) -> Self {
        Self {
            space,
            created_at_unix_nanos,
            last_active_unix_nanos,
            memory_count,
            session_count,
            oldest_history_stamp,
            oldest_tombstone,
        }
    }

    /// Whether the generation retains a history entry past its age limit at
    /// `now`: the only state in which history expiry has work in it.
    #[must_use]
    pub fn holds_expired_history(&self, retention: HistoryRetention, now: u64) -> bool {
        self.oldest_history_stamp
            .is_some_and(|stamp| retention.has_expired(stamp, now))
    }

    /// Whether the oldest tombstone has reached its restore deadline.
    #[must_use]
    pub fn holds_reclaimable(&self, grace: ForgetGrace, now: u64) -> bool {
        self.oldest_tombstone
            .is_some_and(|stamp| now >= restore_deadline(stamp, grace.as_nanos()))
    }

    /// The space string the registry holds; empty for a key-bound space
    /// first seen without one.
    #[must_use]
    pub fn space(&self) -> &str {
        &self.space
    }

    #[must_use]
    pub fn into_space(self) -> String {
        self.space
    }

    #[must_use]
    pub fn created_at_unix_nanos(&self) -> u64 {
        self.created_at_unix_nanos
    }

    #[must_use]
    pub fn last_active_unix_nanos(&self) -> u64 {
        self.last_active_unix_nanos
    }

    #[must_use]
    pub fn memory_count(&self) -> u64 {
        self.memory_count
    }

    #[must_use]
    pub fn session_count(&self) -> u32 {
        self.session_count
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceSummaryError {
    #[error("stored space summary is malformed")]
    Corrupt,
    #[error("space summary transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("space summary table: {0}")]
    Table(#[from] redb::TableError),
    #[error("space summary storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("space summary durability: {0}")]
    Durability(#[from] redb::SetDurabilityError),
    #[error("space summary commit: {0}")]
    Commit(#[from] redb::CommitError),
}

/// The space summaries of one namespace control database.
pub struct SpaceSummaries<'db> {
    db: &'db Database,
}

impl<'db> SpaceSummaries<'db> {
    #[must_use]
    pub fn new(db: &'db Database) -> Self {
        Self { db }
    }

    /// The summary of each generation in `identities`, in order, from one
    /// snapshot: `None` where the generation has none.
    pub fn read(
        &self,
        identities: &[SpaceIdentity],
    ) -> Result<Vec<Option<SpaceSummary>>, SpaceSummaryError> {
        let txn = self.db.begin_read()?;
        let summaries = match txn.open_table(SUMMARIES) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => {
                return Ok(vec![None; identities.len()]);
            }
            Err(error) => return Err(error.into()),
        };
        identities
            .iter()
            .map(|identity| {
                summaries
                    .get(&key(*identity))?
                    .map(|value| decode(*identity, value.value()))
                    .transpose()
                    .map(Option::flatten)
            })
            .collect()
    }

    /// Record the summary of each closed generation in one durable commit.
    pub fn record(
        &self,
        summaries: &[(SpaceIdentity, SpaceSummary)],
    ) -> Result<(), SpaceSummaryError> {
        if summaries.is_empty() {
            return Ok(());
        }
        let mut txn = self.db.begin_write()?;
        txn.set_durability(Durability::Immediate)?;
        {
            let mut table = txn.open_table(SUMMARIES)?;
            for (identity, summary) in summaries {
                table.insert(&key(*identity), encode(*identity, summary).as_slice())?;
            }
        }
        txn.commit()?;
        Ok(())
    }

    /// Remove the summary of `identity`'s space before its generation can
    /// take a write; durable before it returns. Commits nothing when the
    /// space has no summary.
    pub fn invalidate(&self, identity: SpaceIdentity) -> Result<(), SpaceSummaryError> {
        let present = {
            let txn = self.db.begin_read()?;
            match txn.open_table(SUMMARIES) {
                Ok(table) => table.get(&key(identity))?.is_some(),
                Err(redb::TableError::TableDoesNotExist(_)) => false,
                Err(error) => return Err(error.into()),
            }
        };
        if !present {
            return Ok(());
        }
        let mut txn = self.db.begin_write()?;
        txn.set_durability(Durability::Immediate)?;
        remove(&txn, identity)?;
        txn.commit()?;
        Ok(())
    }
}

/// Remove the summary of `identity`'s space inside the caller's transaction,
/// whichever generation it names.
pub fn remove(txn: &WriteTransaction, identity: SpaceIdentity) -> Result<(), SpaceSummaryError> {
    txn.open_table(SUMMARIES)?.remove(&key(identity))?;
    Ok(())
}

fn key(identity: SpaceIdentity) -> Key {
    let mut key = [0; 32];
    key[..16].copy_from_slice(identity.namespace().as_bytes());
    key[16..].copy_from_slice(identity.space().0.as_bytes());
    key
}

fn encode(identity: SpaceIdentity, summary: &SpaceSummary) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FIXED_LEN + summary.space.len());
    bytes.extend(identity.generation().as_bytes());
    bytes.extend(summary.created_at_unix_nanos.to_be_bytes());
    bytes.extend(summary.last_active_unix_nanos.to_be_bytes());
    bytes.extend(summary.memory_count.to_be_bytes());
    bytes.extend(summary.session_count.to_be_bytes());
    bytes.push(u8::from(summary.oldest_history_stamp.is_some()));
    bytes.extend(summary.oldest_history_stamp.unwrap_or(0).to_be_bytes());
    bytes.push(u8::from(summary.oldest_tombstone.is_some()));
    bytes.extend(summary.oldest_tombstone.unwrap_or(0).to_be_bytes());
    bytes.extend(summary.space.as_bytes());
    bytes
}

/// The summary `bytes` hold when they name `identity`'s generation; `None`
/// when they name another generation of the space.
fn decode(
    identity: SpaceIdentity,
    bytes: &[u8],
) -> Result<Option<SpaceSummary>, SpaceSummaryError> {
    if bytes.len() < FIXED_LEN {
        return Err(SpaceSummaryError::Corrupt);
    }
    if &bytes[..16] != identity.generation().as_bytes() {
        return Ok(None);
    }
    let u64_at = |offset: usize| {
        let mut field = [0; 8];
        field.copy_from_slice(&bytes[offset..offset + 8]);
        u64::from_be_bytes(field)
    };
    let mut sessions = [0; 4];
    sessions.copy_from_slice(&bytes[40..44]);
    let oldest_history_stamp = match bytes[44] {
        0 => None,
        1 => Some(u64_at(45)),
        _ => return Err(SpaceSummaryError::Corrupt),
    };
    let oldest_tombstone = match bytes[53] {
        0 => None,
        1 => Some(u64_at(54)),
        _ => return Err(SpaceSummaryError::Corrupt),
    };
    let space = std::str::from_utf8(&bytes[FIXED_LEN..])
        .map_err(|_| SpaceSummaryError::Corrupt)?
        .to_owned();
    Ok(Some(SpaceSummary {
        space,
        created_at_unix_nanos: u64_at(16),
        last_active_unix_nanos: u64_at(24),
        memory_count: u64_at(32),
        session_count: u32::from_be_bytes(sessions),
        oldest_history_stamp,
        oldest_tombstone,
    }))
}

#[cfg(test)]
mod tests {
    use brain_core::SpaceId;
    use brain_storage::NamespaceUuid;

    use super::*;

    fn identity(space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([9; 16]),
            SpaceId::from([space; 16]),
            uuid::Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn summary(space: &str, memories: u64) -> SpaceSummary {
        SpaceSummary::new(space.into(), 10, 20, memories, 3, Some(memories), None)
    }

    fn database() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("control.redb")).unwrap();
        (dir, db)
    }

    #[test]
    fn a_recorded_summary_reads_back_for_its_generation_only() {
        let (_dir, db) = database();
        let summaries = SpaceSummaries::new(&db);
        assert_eq!(summaries.read(&[identity(1, 1)]).unwrap(), [None]);

        summaries
            .record(&[
                (identity(1, 1), summary("one", 5)),
                (identity(2, 1), summary("", 0)),
            ])
            .unwrap();
        assert_eq!(
            summaries
                .read(&[
                    identity(1, 1),
                    identity(1, 2),
                    identity(2, 1),
                    identity(3, 1)
                ])
                .unwrap(),
            [Some(summary("one", 5)), None, Some(summary("", 0)), None],
            "another generation of a space, and a space never closed, have none"
        );
    }

    #[test]
    fn an_open_invalidates_the_summary_and_a_placement_removal_drops_it() {
        let (_dir, db) = database();
        let summaries = SpaceSummaries::new(&db);
        summaries.invalidate(identity(1, 1)).unwrap();
        summaries
            .record(&[
                (identity(1, 1), summary("one", 5)),
                (identity(2, 1), summary("two", 7)),
            ])
            .unwrap();

        summaries.invalidate(identity(1, 1)).unwrap();
        let txn = db.begin_write().unwrap();
        remove(&txn, identity(2, 9)).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            summaries.read(&[identity(1, 1), identity(2, 1)]).unwrap(),
            [None, None]
        );
    }

    #[test]
    fn a_summary_holds_expired_history_only_once_its_oldest_entry_is_due() {
        let (_dir, db) = database();
        let summaries = SpaceSummaries::new(&db);
        let none = SpaceSummary::new("empty".into(), 1, 2, 0, 0, None, None);
        let held = SpaceSummary::new("held".into(), 1, 2, 4, 0, Some(30), None);
        summaries
            .record(&[
                (identity(1, 1), none.clone()),
                (identity(2, 1), held.clone()),
            ])
            .unwrap();
        assert_eq!(
            summaries.read(&[identity(1, 1), identity(2, 1)]).unwrap(),
            [Some(none.clone()), Some(held.clone())]
        );

        let retention = HistoryRetention::new(
            std::num::NonZeroU32::MIN,
            std::num::NonZeroU64::new(10).unwrap(),
        );
        assert!(!none.holds_expired_history(retention, u64::MAX));
        assert!(!held.holds_expired_history(retention, 40));
        assert!(held.holds_expired_history(retention, 41));
    }

    #[test]
    fn tombstone_instants_round_trip() {
        let identity = identity(1, 1);
        for tombstone in [None, Some(0), Some(30)] {
            let summary = SpaceSummary::new("held".into(), 1, 2, 4, 0, Some(20), tombstone);
            assert_eq!(
                decode(identity, &encode(identity, &summary)).unwrap(),
                Some(summary)
            );
        }
    }

    #[test]
    fn a_summary_holds_reclaimable_tombstones_at_the_deadline() {
        let none = SpaceSummary::new("empty".into(), 1, 2, 0, 0, None, None);
        let held = SpaceSummary::new("held".into(), 1, 2, 4, 0, None, Some(30));
        let grace = ForgetGrace::new(std::time::Duration::from_nanos(10)).unwrap();
        assert!(!none.holds_reclaimable(grace, u64::MAX));
        assert!(!held.holds_reclaimable(grace, 39));
        assert!(held.holds_reclaimable(grace, 40));
    }

    #[test]
    fn a_malformed_summary_is_refused() {
        let (_dir, db) = database();
        let txn = db.begin_write().unwrap();
        txn.open_table(SUMMARIES)
            .unwrap()
            .insert(&key(identity(1, 1)), [1u8; 16].as_slice())
            .unwrap();
        txn.commit().unwrap();
        assert!(matches!(
            SpaceSummaries::new(&db).read(&[identity(1, 1)]),
            Err(SpaceSummaryError::Corrupt)
        ));
    }
}
