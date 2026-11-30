//! A space's resident vector pools: HyPE questions, statement embeddings,
//! statement question-bridge questions and entity embeddings.
//!
//! Each pool is a [`PointPool`] holding one space's points and nothing else
//! (§2: everything a space owns lives with the space). It is loaded from the
//! space's own durable vectors on first use and hangs off the space's open
//! store, so it is dropped when the store closes — an evicted or deleted
//! space frees its pools with its handle, and the next use reloads them.
//!
//! Writers keep a loaded pool current through [`update_if_loaded`]; a pool
//! nobody has loaded needs nothing, because its load reads the durable rows
//! the writer has already written.

use brain_core::{MemoryId, Slot, StatementId, VECTOR_DIM};
use brain_index::point_pool::PointPool;
use brain_index::IndexParams;
use parking_lot::RwLock;
use redb::ReadableTable;

use super::context::NamespaceStores;
use brain_metadata::MetadataDb;

/// Which of a space's pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    /// HyPE question vectors; owner = memory id, tag 0.
    Hype,
    /// Statement embeddings; owner = statement id, tag 0.
    Statement,
    /// Statement question-bridge vectors; owner = statement id, tag = slot.
    StatementQuestion,
    /// Entity embeddings; owner = entity id, tag 0.
    Entity,
}

const LANES: [Lane; 4] = [
    Lane::Hype,
    Lane::Statement,
    Lane::StatementQuestion,
    Lane::Entity,
];

/// The four pools of one space, each `None` until first use.
#[derive(Default)]
pub struct SpacePools {
    hype: RwLock<Option<PointPool>>,
    statement: RwLock<Option<PointPool>>,
    statement_question: RwLock<Option<PointPool>>,
    entity: RwLock<Option<PointPool>>,
}

impl SpacePools {
    fn slot(&self, lane: Lane) -> &RwLock<Option<PointPool>> {
        match lane {
            Lane::Hype => &self.hype,
            Lane::Statement => &self.statement,
            Lane::StatementQuestion => &self.statement_question,
            Lane::Entity => &self.entity,
        }
    }

    /// Bytes these pools hold resident.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        LANES
            .iter()
            .map(|lane| {
                self.slot(*lane)
                    .read()
                    .as_ref()
                    .map_or(0, PointPool::resident_bytes)
            })
            .sum()
    }
}

fn pools_of(store: &MetadataDb) -> Option<std::sync::Arc<SpacePools>> {
    store.resident(SpacePools::default)
}

/// Read `lane`'s pool of the space `store` holds, loading it from the
/// space's durable vectors on first use.
pub fn with_pool<R>(store: &MetadataDb, lane: Lane, read: impl FnOnce(&PointPool) -> R) -> R {
    let Some(pools) = pools_of(store) else {
        return read(&PointPool::new());
    };
    let slot = pools.slot(lane);
    {
        let guard = slot.read();
        if let Some(pool) = guard.as_ref() {
            return read(pool);
        }
    }
    let mut guard = slot.write();
    if guard.is_none() {
        *guard = Some(load(store, lane));
    }
    read(guard.as_ref().expect("just loaded"))
}

/// Change `lane`'s pool of the space `store` holds, when it is loaded. A
/// pool nobody has loaded is left alone: its load reads the durable rows.
pub fn update_if_loaded(store: &MetadataDb, lane: Lane, change: impl FnOnce(&mut PointPool)) {
    let Some(pools) = store.resident_if_made::<SpacePools>() else {
        return;
    };
    let mut guard = pools.slot(lane).write();
    if let Some(pool) = guard.as_mut() {
        change(pool);
    }
}

/// Drop every loaded pool of the space `store` holds, so the next use
/// reloads it from the durable rows: what an erasure's phase 2 does to the
/// derived structures, which may still carry an erased subject's points.
pub fn release(store: &MetadataDb) {
    let Some(pools) = store.resident_if_made::<SpacePools>() else {
        return;
    };
    for lane in LANES {
        *pools.slot(lane).write() = None;
    }
}

/// Fold up to `budget` points into the graphs of every loaded pool above
/// the exact tier, across the spaces whose stores are open. Returns how many
/// were folded; `0` means nothing is left to do.
pub fn warm_pools(stores: &NamespaceStores, budget: usize, params: IndexParams) -> usize {
    let mut done = 0;
    for store in stores.open_space_stores() {
        let Some(pools) = store.resident_if_made::<SpacePools>() else {
            continue;
        };
        for lane in LANES {
            if done >= budget {
                return done;
            }
            let mut guard = pools.slot(lane).write();
            if let Some(pool) = guard.as_mut() {
                done += pool.warm(budget - done, params);
            }
        }
    }
    done
}

/// Read one lane's durable vectors into a fresh pool. A read failure leaves
/// the pool short, never wrong: these vectors are derived (§4a), and every
/// hit is validated against its row by the caller.
fn load(store: &MetadataDb, lane: Lane) -> PointPool {
    let mut pool = PointPool::new();
    let loaded = match lane {
        Lane::Entity => load_entity(store, &mut pool),
        _ => load_aids(store, lane, &mut pool),
    };
    if let Err(error) = loaded {
        tracing::warn!(
            target: "brain_planner::pools",
            ?lane,
            %error,
            "a space's vector pool loaded short; its lane answers from what loaded",
        );
    }
    pool
}

fn load_aids(store: &MetadataDb, lane: Lane, pool: &mut PointPool) -> Result<(), String> {
    let Some(aids) = store.aids() else {
        return Ok(());
    };
    let read = aids.read_txn().map_err(|e| e.to_string())?;
    match lane {
        Lane::Hype => {
            for (memory, vector) in
                brain_metadata::hype_iter_all_vectors(&read).map_err(|e| e.to_string())?
            {
                pool.insert(memory.to_be_bytes(), 0, &vector);
            }
        }
        Lane::Statement => {
            for (statement, vector) in
                brain_metadata::statement_vectors_iter(&read).map_err(|e| e.to_string())?
            {
                pool.insert(statement.to_bytes(), 0, &vector);
            }
        }
        Lane::StatementQuestion => {
            for (statement, slot, vector) in
                brain_metadata::statement_question_iter_all(&read).map_err(|e| e.to_string())?
            {
                pool.insert(statement.to_bytes(), slot.as_u8(), &vector);
            }
        }
        Lane::Entity => {}
    }
    Ok(())
}

fn load_entity(store: &MetadataDb, pool: &mut PointPool) -> Result<(), String> {
    let rtxn = store.read_txn().map_err(|e| e.to_string())?;
    let table = match rtxn.open_table(brain_metadata::tables::entity::ENTITY_VECTORS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(()),
        Err(e) => return Err(e.to_string()),
    };
    for entry in table.iter().map_err(|e| e.to_string())? {
        let (key, value) = entry.map_err(|e| e.to_string())?;
        let mut vector = [0f32; VECTOR_DIM];
        for (v, chunk) in vector.iter_mut().zip(value.value().as_chunks::<4>().0) {
            *v = f32::from_le_bytes(*chunk);
        }
        pool.insert(key.value(), 0, &vector);
    }
    Ok(())
}

/// A memory id as a pool owner.
#[must_use]
pub fn memory_owner(id: MemoryId) -> [u8; 16] {
    id.to_be_bytes()
}

/// A pool owner as a memory id.
#[must_use]
pub fn owner_memory(owner: &[u8; 16]) -> MemoryId {
    MemoryId::from_raw(u128::from_be_bytes(*owner))
}

/// A pool owner as a statement id.
#[must_use]
pub fn owner_statement(owner: &[u8; 16]) -> StatementId {
    StatementId::from_bytes(*owner)
}

/// A pool tag as a slot; an unknown byte reads as the object slot, as the
/// durable row's own decoder does.
#[must_use]
pub fn tag_slot(tag: u8) -> Slot {
    Slot::from_u8(tag).unwrap_or(Slot::Object)
}

/// Retire a statement from its space's derived vectors: drop its embedding
/// and its question-bridge rows from `aids.cache`, then from the loaded
/// pools. Called wherever a statement stops being answerable — tombstone,
/// supersede, retraction, a FORGET cascade. Returns the aid rows removed.
///
/// # Errors
/// The aid cache's write failed. The pools are retired regardless, and the
/// read path validates every hit against the statement's row, so a stale aid
/// row is never served.
pub fn retire_statement(store: &MetadataDb, statement: StatementId) -> Result<usize, String> {
    let owner = statement.to_bytes();
    update_if_loaded(store, Lane::Statement, |pool| {
        pool.remove_owner(&owner);
    });
    update_if_loaded(store, Lane::StatementQuestion, |pool| {
        pool.remove_owner(&owner);
    });
    let Some(aids) = store.aids() else {
        return Ok(0);
    };
    let wtxn = aids.write_txn().map_err(|e| e.to_string())?;
    let mut removed =
        brain_metadata::statement_question_delete(&wtxn, statement).map_err(|e| e.to_string())?;
    removed += usize::from(
        brain_metadata::statement_vector_delete(&wtxn, statement).map_err(|e| e.to_string())?,
    );
    wtxn.commit().map_err(|e| e.to_string())?;
    Ok(removed)
}
