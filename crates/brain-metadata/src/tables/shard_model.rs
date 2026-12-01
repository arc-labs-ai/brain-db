//! Store-wide embedding-model identity, independent of the vector arena.
//!
//! Callers read and apply a bind decision in the same redb write transaction.
//! The binding must be durable before accepting vectors for that model. An
//! absent binding means no vectors have ever been written; a populated store
//! must establish its model before it can be served as unbound.

use redb::{ReadableTable, Table};

/// The embedding model a store's vectors were written with.
///
/// Write-once per store. A second bind to a different fingerprint is refused,
/// because all vectors in a store must occupy the same model's vector space.
/// A second bind to the same fingerprint succeeds unchanged across restarts.
/// The singleton row uses the unit key `()`.
pub const SHARD_MODEL_TABLE: redb::TableDefinition<'static, (), [u8; 16]> =
    redb::TableDefinition::new("shard_model");

/// What a store says about its bound model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundModel {
    /// Bound to this fingerprint.
    Bound([u8; 16]),
    /// Never bound: a store that has never been written to.
    Unbound,
}

/// A refusal to bind a store to an offered embedding model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ModelBindError {
    #[error("store is bound to another embedding model")]
    AlreadyBoundToAnother { bound: [u8; 16], offered: [u8; 16] },
    #[error("the all-zero fingerprint names no model and cannot be bound")]
    NoModel,
}

/// The all-zero fingerprint, which names no model. Refused by [`decide_bind`]
/// so a store cannot be bound to nothing and then rebound to anything.
pub const NO_MODEL: [u8; 16] = [0u8; 16];

/// Read the store's binding from a table opened in the caller's transaction.
///
/// A bind must read and persist its decision in the same write transaction.
pub fn read_binding(
    table: &impl ReadableTable<(), [u8; 16]>,
) -> Result<BoundModel, redb::StorageError> {
    Ok(table
        .get(())?
        .map_or(BoundModel::Unbound, |row| BoundModel::Bound(row.value())))
}

/// Persist the fingerprint returned by [`decide_bind`] in its transaction.
///
/// The caller must commit before accepting vectors or seeding model gates.
pub fn persist_binding(
    table: &mut Table<'_, (), [u8; 16]>,
    fingerprint: [u8; 16],
) -> Result<(), redb::StorageError> {
    table.insert((), fingerprint)?;
    Ok(())
}

/// Decide a bind without touching a transaction.
///
/// Returns the fingerprint to persist for a first bind, or `None` when the
/// store already holds the offered model. An all-zero offer is always refused.
pub fn decide_bind(
    current: BoundModel,
    offered: [u8; 16],
) -> Result<Option<[u8; 16]>, ModelBindError> {
    if offered == NO_MODEL {
        return Err(ModelBindError::NoModel);
    }

    match current {
        BoundModel::Unbound => Ok(Some(offered)),
        BoundModel::Bound(bound) if bound == offered => Ok(None),
        BoundModel::Bound(bound) => Err(ModelBindError::AlreadyBoundToAnother { bound, offered }),
    }
}

/// Whether a cue or a write carrying `offered` may be served by this store.
///
/// An unbound store admits any fingerprint because it holds no vectors. A
/// bound store admits only its own model and always refuses an all-zero offer.
#[must_use]
pub fn admits(current: BoundModel, offered: [u8; 16]) -> bool {
    match current {
        BoundModel::Unbound => true,
        BoundModel::Bound(bound) => offered != NO_MODEL && bound == offered,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::ReadableDatabase;

    const MODEL_A: [u8; 16] = [0xA1; 16];
    const MODEL_B: [u8; 16] = [0xB2; 16];

    #[test]
    fn committed_binding_survives_reopen_and_refuses_rebinding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        {
            let db = redb::Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut table = wtxn.open_table(SHARD_MODEL_TABLE).unwrap();
                let current = read_binding(&table).unwrap();
                assert_eq!(current, BoundModel::Unbound);
                let fp = decide_bind(current, MODEL_A).unwrap().unwrap();
                persist_binding(&mut table, fp).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let db = redb::Database::create(&path).unwrap();
        let wtxn = db.begin_write().unwrap();
        {
            let table = wtxn.open_table(SHARD_MODEL_TABLE).unwrap();
            let current = read_binding(&table).unwrap();
            assert_eq!(current, BoundModel::Bound(MODEL_A));
            assert_eq!(decide_bind(current, MODEL_A), Ok(None));
            assert_eq!(
                decide_bind(current, MODEL_B),
                Err(ModelBindError::AlreadyBoundToAnother {
                    bound: MODEL_A,
                    offered: MODEL_B,
                }),
            );
        }
        wtxn.abort().unwrap();
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SHARD_MODEL_TABLE).unwrap();
        assert_eq!(read_binding(&table).unwrap(), BoundModel::Bound(MODEL_A));
    }

    #[test]
    fn aborted_binding_leaves_the_store_unbound() {
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("metadata.redb")).unwrap();
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(SHARD_MODEL_TABLE).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(SHARD_MODEL_TABLE).unwrap();
            let fp = decide_bind(read_binding(&table).unwrap(), MODEL_A)
                .unwrap()
                .unwrap();
            persist_binding(&mut table, fp).unwrap();
        }
        wtxn.abort().unwrap();

        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SHARD_MODEL_TABLE).unwrap();
        assert_eq!(read_binding(&table).unwrap(), BoundModel::Unbound);
    }

    #[test]
    fn first_bind_returns_the_fingerprint_to_persist() {
        assert_eq!(decide_bind(BoundModel::Unbound, MODEL_A), Ok(Some(MODEL_A)));
    }

    #[test]
    fn restart_with_the_same_model_requires_no_write() {
        assert_eq!(decide_bind(BoundModel::Bound(MODEL_A), MODEL_A), Ok(None));
    }

    #[test]
    fn cross_model_bind_reports_both_fingerprints() {
        assert_eq!(
            decide_bind(BoundModel::Bound(MODEL_A), MODEL_B),
            Err(ModelBindError::AlreadyBoundToAnother {
                bound: MODEL_A,
                offered: MODEL_B,
            })
        );
    }

    #[test]
    fn no_model_cannot_be_bound_in_any_state() {
        for current in [
            BoundModel::Unbound,
            BoundModel::Bound(MODEL_A),
            BoundModel::Bound(NO_MODEL),
        ] {
            assert_eq!(decide_bind(current, NO_MODEL), Err(ModelBindError::NoModel));
        }
    }

    #[test]
    fn an_unbound_store_admits_any_fingerprint() {
        for offered in [MODEL_A, MODEL_B, NO_MODEL] {
            assert!(admits(BoundModel::Unbound, offered));
        }
    }

    #[test]
    fn a_bound_store_admits_only_its_own_model() {
        assert!(admits(BoundModel::Bound(MODEL_A), MODEL_A));
        assert!(!admits(BoundModel::Bound(MODEL_A), MODEL_B));
    }

    #[test]
    fn a_bound_store_refuses_a_caller_without_a_model() {
        assert!(!admits(BoundModel::Bound(MODEL_A), NO_MODEL));
        assert!(!admits(BoundModel::Bound(NO_MODEL), NO_MODEL));
    }
}
