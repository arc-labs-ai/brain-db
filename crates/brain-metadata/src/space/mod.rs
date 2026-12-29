//! Typed activity-state operations over the space registry.
//!
//! A space is the isolation unit inside a namespace and the unit that goes
//! cold: its activity state records whether it serves reads and writes and
//! whether it is resident. The state changes only along the transitions the
//! space state machine permits.
//!
//! [`purge`] is the other end of a space's life: it erases everything the
//! space owns.

pub mod purge;

use redb::{ReadableTable, WriteTransaction};

use crate::tables::space::{space_key, SpaceActivity, SPACES_TABLE};

#[derive(thiserror::Error, Debug)]
pub enum SpaceOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    /// Refuses an operation that names a space with no registry row.
    #[error("unknown space: namespace {namespace_id}, space {space_id:x?}")]
    UnknownSpace {
        namespace_id: u32,
        space_id: [u8; 16],
    },

    /// Refuses an activity change that skips the required serving or residency
    /// state.
    #[error("space activity transition refused: {current:?} -> {next:?}")]
    ActivityTransitionRefused {
        current: SpaceActivity,
        next: SpaceActivity,
    },
}

/// Changes a space's activity state only along the transitions permitted by the
/// space state machine, preserving the rest of the registry row.
///
/// Refuses a space with no registry row, and refuses transitions that would
/// offload a serving space or make an offloaded space serve directly.
pub fn space_set_activity(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    next: SpaceActivity,
) -> Result<(), SpaceOpError> {
    let key = space_key(namespace_id, space_id);
    let existing = {
        let table = wtxn.open_table(SPACES_TABLE)?;
        let hit = table.get(&key)?;
        hit.map(|value| value.value())
    };
    let mut row = existing.ok_or(SpaceOpError::UnknownSpace {
        namespace_id,
        space_id,
    })?;
    if !row.activity.can_transition_to(next) {
        return Err(SpaceOpError::ActivityTransitionRefused {
            current: row.activity,
            next,
        });
    }
    row.activity = next;
    let mut table = wtxn.open_table(SPACES_TABLE)?;
    table.insert(&key, &row)?;
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use crate::tables::space::SpaceMetadata;
    use redb::ReadableDatabase;

    fn seed_space(db: &redb::Database, namespace_id: u32, space_id: [u8; 16]) -> SpaceMetadata {
        let row = SpaceMetadata::new(1, "u:1".into(), None);
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(SPACES_TABLE).unwrap();
            table
                .insert(&space_key(namespace_id, space_id), &row)
                .unwrap();
        }
        wtxn.commit().unwrap();
        row
    }

    #[test]
    fn activity_round_trips_through_redb() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let namespace_id = 1;
        let space_id = [0x11; 16];
        let seeded = seed_space(&db, namespace_id, space_id);

        let wtxn = db.begin_write().unwrap();
        space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Inactive).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACES_TABLE).unwrap();
        let got = table
            .get(&space_key(namespace_id, space_id))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(got.activity, SpaceActivity::Inactive);
        assert_eq!(got.space_string, seeded.space_string);
        assert_eq!(got.created_at_unix_nanos, seeded.created_at_unix_nanos);
        assert_eq!(got.memory_count, seeded.memory_count);
        assert_eq!(got.session_count, seeded.session_count);
        assert_eq!(got.metadata, seeded.metadata);

        let wtxn = db.begin_write().unwrap();
        space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Offloaded).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACES_TABLE).unwrap();
        let got = table
            .get(&space_key(namespace_id, space_id))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(got.activity, SpaceActivity::Offloaded);

        let wtxn = db.begin_write().unwrap();
        space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Inactive).unwrap();
        space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Active).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACES_TABLE).unwrap();
        let got = table
            .get(&space_key(namespace_id, space_id))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(got.activity, SpaceActivity::Active);
    }

    #[test]
    fn refuses_active_to_offloaded() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let namespace_id = 1;
        let space_id = [0x12; 16];
        seed_space(&db, namespace_id, space_id);

        let wtxn = db.begin_write().unwrap();
        let error = space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Offloaded)
            .unwrap_err();
        assert!(matches!(
            error,
            SpaceOpError::ActivityTransitionRefused {
                current: SpaceActivity::Active,
                next: SpaceActivity::Offloaded,
            }
        ));
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACES_TABLE).unwrap();
        assert_eq!(
            table
                .get(&space_key(namespace_id, space_id))
                .unwrap()
                .unwrap()
                .value()
                .activity,
            SpaceActivity::Active
        );
    }

    #[test]
    fn refuses_offloaded_to_active() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let namespace_id = 1;
        let space_id = [0x13; 16];
        seed_space(&db, namespace_id, space_id);

        let wtxn = db.begin_write().unwrap();
        space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Inactive).unwrap();
        space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Offloaded).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let error =
            space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Active).unwrap_err();
        assert!(matches!(
            error,
            SpaceOpError::ActivityTransitionRefused {
                current: SpaceActivity::Offloaded,
                next: SpaceActivity::Active,
            }
        ));
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACES_TABLE).unwrap();
        assert_eq!(
            table
                .get(&space_key(namespace_id, space_id))
                .unwrap()
                .unwrap()
                .value()
                .activity,
            SpaceActivity::Offloaded
        );
    }

    #[test]
    fn refuses_unknown_space() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let namespace_id = 9;
        let space_id = [0x14; 16];
        let wtxn = db.begin_write().unwrap();
        let error =
            space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Inactive).unwrap_err();
        match error {
            SpaceOpError::UnknownSpace {
                namespace_id: reported_namespace,
                space_id: reported_space,
            } => {
                assert_eq!(reported_namespace, namespace_id);
                assert_eq!(reported_space, space_id);
            }
            other => panic!("expected UnknownSpace, got {other:?}"),
        }
        wtxn.commit().unwrap();
    }
}
