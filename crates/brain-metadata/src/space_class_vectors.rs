//! Class vectors: one embedding per distinct class a space's entities are
//! tagged with.
//!
//! A class is the normalised common noun an entity is tagged with
//! ([`crate::tables::entity_class`]). The first tag of a class in a space
//! queues its normalised text in [`CLASS_EMBED_QUEUE`], in the transaction
//! that writes the tag. The statement-vector worker drains the queue off the
//! write path, embeds the texts in its batched provider call and stores each
//! vector in [`CLASS_VECTORS`] under the same key, removing the queue row in
//! the same transaction. A class with a stored vector or a queue row is never
//! queued again, so a space holds at most one vector and one queue row per
//! class. Both tables are keyed by `(namespace_id, space, class)` and are
//! purged with the space.
//!
//! A stored row is the provider model fingerprint (16 bytes) followed by the
//! vector's `VECTOR_DIM` lanes as little-endian `f32`.

use brain_core::{EntityTypeId, VECTOR_DIM};
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, StorageError, TableDefinition,
    TableError, WriteTransaction,
};

use crate::tables::entity_type::{OpenClassName, ENTITY_TYPES_TABLE};
use crate::tables::scope::RowScope;

/// `(namespace_id, space, normalised class text)`.
pub type ClassKey<'a> = (u32, [u8; 16], &'a str);

/// Bytes in a stored class vector row: model fingerprint, then the lanes.
pub const CLASS_VECTOR_ROW_LEN: usize = 16 + VECTOR_DIM * 4;

/// Classes waiting for their embedding.
pub const CLASS_EMBED_QUEUE: TableDefinition<'static, ClassKey<'static>, ()> =
    TableDefinition::new("__space_class_embed_queue");

/// Stored class embeddings.
pub const CLASS_VECTORS: TableDefinition<'static, ClassKey<'static>, [u8; CLASS_VECTOR_ROW_LEN]> =
    TableDefinition::new("__space_class_vectors");

pub fn materialize_space_class_vector_tables(txn: &WriteTransaction) -> Result<(), TableError> {
    txn.open_table(CLASS_EMBED_QUEUE)?;
    txn.open_table(CLASS_VECTORS)?;
    Ok(())
}

fn storage(error: TableError) -> StorageError {
    match error {
        TableError::Storage(error) => error,
        other => StorageError::Corrupted(format!("class vector table: {other}")),
    }
}

/// One class's stored embedding and the model fingerprint that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassVector {
    model: [u8; 16],
    vector: Box<[f32; VECTOR_DIM]>,
}

impl ClassVector {
    pub fn model(&self) -> [u8; 16] {
        self.model
    }

    pub fn vector(&self) -> &[f32; VECTOR_DIM] {
        &self.vector
    }

    fn encode(model: [u8; 16], vector: &[f32; VECTOR_DIM]) -> Box<[u8; CLASS_VECTOR_ROW_LEN]> {
        let mut row = Box::new([0u8; CLASS_VECTOR_ROW_LEN]);
        row[..16].copy_from_slice(&model);
        for (lane, bytes) in vector.iter().zip(row[16..].chunks_exact_mut(4)) {
            bytes.copy_from_slice(&lane.to_le_bytes());
        }
        row
    }

    fn decode(row: &[u8; CLASS_VECTOR_ROW_LEN]) -> Self {
        let mut model = [0u8; 16];
        model.copy_from_slice(&row[..16]);
        let mut vector = Box::new([0f32; VECTOR_DIM]);
        for (lane, bytes) in vector.iter_mut().zip(row[16..].chunks_exact(4)) {
            *lane = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        Self { model, vector }
    }
}

/// The stored class vectors of one space, read on the caller's snapshot.
pub struct ClassVectors {
    vectors: Option<redb::ReadOnlyTable<ClassKey<'static>, [u8; CLASS_VECTOR_ROW_LEN]>>,
    scope: RowScope,
}

impl ClassVectors {
    /// Opens the space's class vectors on `txn`. A store that never held a
    /// class vector reads as empty.
    pub fn open(txn: &ReadTransaction, scope: RowScope) -> Result<Self, StorageError> {
        let vectors = match txn.open_table(CLASS_VECTORS) {
            Ok(table) => Some(table),
            Err(TableError::TableDoesNotExist(_)) => None,
            Err(error) => return Err(storage(error)),
        };
        Ok(Self { vectors, scope })
    }

    /// The stored vector of `class`, normalised as classes are interned.
    /// `None` when the class has no stored vector yet or cannot name a class.
    pub fn get(&self, class: &str) -> Result<Option<ClassVector>, StorageError> {
        let Some(vectors) = &self.vectors else {
            return Ok(None);
        };
        let Ok(name) = OpenClassName::parse(class) else {
            return Ok(None);
        };
        let key = (
            self.scope.namespace_id,
            self.scope.space_id_bytes,
            name.as_str(),
        );
        Ok(vectors
            .get(key)?
            .map(|row| ClassVector::decode(&row.value())))
    }

    /// [`Self::get`] for each of `classes`, index-aligned with it.
    pub fn get_many(&self, classes: &[&str]) -> Result<Vec<Option<ClassVector>>, StorageError> {
        classes.iter().map(|class| self.get(class)).collect()
    }
}

/// Queues `class` for its embedding in `scope` unless a vector is stored or a
/// row is already queued. Returns whether a row was queued.
pub fn class_embed_enqueue(
    txn: &WriteTransaction,
    scope: RowScope,
    class: &OpenClassName,
) -> Result<bool, StorageError> {
    let key = (scope.namespace_id, scope.space_id_bytes, class.as_str());
    if txn
        .open_table(CLASS_VECTORS)
        .map_err(storage)?
        .get(key)?
        .is_some()
    {
        return Ok(false);
    }
    let mut queue = txn.open_table(CLASS_EMBED_QUEUE).map_err(storage)?;
    if queue.get(key)?.is_some() {
        return Ok(false);
    }
    queue.insert(key, ())?;
    Ok(true)
}

/// Queues the class type `class` names, by its registered name. A type whose
/// name cannot name a class, or that is not registered, queues nothing.
pub fn class_embed_enqueue_type(
    txn: &WriteTransaction,
    scope: RowScope,
    class: EntityTypeId,
) -> Result<bool, StorageError> {
    let name = {
        let types = txn.open_table(ENTITY_TYPES_TABLE).map_err(storage)?;
        let Some(row) = types.get(&class.raw())? else {
            return Ok(false);
        };
        row.value().name
    };
    match OpenClassName::parse(&name) {
        Ok(name) => class_embed_enqueue(txn, scope, &name),
        Err(_) => Ok(false),
    }
}

/// Up to `limit` queued class texts of `scope`, in key order.
pub fn class_embed_queue(
    txn: &ReadTransaction,
    scope: RowScope,
    limit: usize,
) -> Result<Vec<Box<str>>, StorageError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let queue = match txn.open_table(CLASS_EMBED_QUEUE) {
        Ok(queue) => queue,
        Err(TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(storage(error)),
    };
    let mut classes = Vec::new();
    for row in queue.range((scope.namespace_id, scope.space_id_bytes, "")..)? {
        let (key, _) = row?;
        let (namespace, space, class) = key.value();
        if (namespace, space) != (scope.namespace_id, scope.space_id_bytes) {
            break;
        }
        classes.push(Box::from(class));
        if classes.len() == limit {
            break;
        }
    }
    Ok(classes)
}

/// Rows queued for class embedding in this store.
pub fn class_embed_queue_len(txn: &ReadTransaction) -> Result<u64, StorageError> {
    match txn.open_table(CLASS_EMBED_QUEUE) {
        Ok(queue) => queue.len(),
        Err(TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(storage(error)),
    }
}

/// Class vectors stored for `scope`.
pub fn class_vector_count(txn: &ReadTransaction, scope: RowScope) -> Result<u64, StorageError> {
    let vectors = match txn.open_table(CLASS_VECTORS) {
        Ok(vectors) => vectors,
        Err(TableError::TableDoesNotExist(_)) => return Ok(0),
        Err(error) => return Err(storage(error)),
    };
    let mut count = 0;
    for row in vectors.range((scope.namespace_id, scope.space_id_bytes, "")..)? {
        let (namespace, space, _) = row?.0.value();
        if (namespace, space) != (scope.namespace_id, scope.space_id_bytes) {
            break;
        }
        count += 1;
    }
    Ok(count)
}

/// One class's embedding from the provider.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedClassVector {
    class: Box<str>,
    vector: Box<[f32; VECTOR_DIM]>,
}

impl EmbeddedClassVector {
    pub fn new(class: Box<str>, vector: Box<[f32; VECTOR_DIM]>) -> Self {
        Self { class, vector }
    }
}

/// What storing a batch of class vectors did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassVectorsStored {
    /// Vectors stored, each replacing its queue row.
    pub stored: usize,
    /// Rows no longer queued when the batch arrived (purged or already
    /// stored); nothing was written for them.
    pub absent: usize,
    /// Queued rows dropped because the provider returned a vector with a
    /// non-finite lane; the class is queued again by its next first tag.
    pub refused: usize,
}

/// Stores each embedded class still queued in `scope` under `model`, removing
/// its queue row, and commits `txn`.
pub fn store_class_vectors(
    txn: WriteTransaction,
    scope: RowScope,
    model: [u8; 16],
    classes: &[EmbeddedClassVector],
) -> Result<ClassVectorsStored, StorageError> {
    let mut outcome = ClassVectorsStored::default();
    {
        let mut queue = txn.open_table(CLASS_EMBED_QUEUE).map_err(storage)?;
        let mut vectors = txn.open_table(CLASS_VECTORS).map_err(storage)?;
        for embedded in classes {
            let Ok(name) = OpenClassName::parse(&embedded.class) else {
                outcome.absent += 1;
                continue;
            };
            let key = (scope.namespace_id, scope.space_id_bytes, name.as_str());
            if queue.remove(key)?.is_none() {
                outcome.absent += 1;
                continue;
            }
            if embedded.vector.iter().any(|lane| !lane.is_finite()) {
                outcome.refused += 1;
                continue;
            }
            let row = ClassVector::encode(model, &embedded.vector);
            vectors.insert(key, &*row)?;
            outcome.stored += 1;
        }
    }
    txn.commit().map_err(|error| match error {
        redb::CommitError::Storage(error) => error,
        other => StorageError::Corrupted(format!("class vector commit: {other}")),
    })?;
    Ok(outcome)
}

/// Erases every class vector and queued class of `scope`; returns the number
/// of vectors erased.
pub fn purge_class_vectors(txn: &WriteTransaction, scope: RowScope) -> Result<u64, StorageError> {
    let mut erased = 0;
    {
        let mut vectors = txn.open_table(CLASS_VECTORS).map_err(storage)?;
        for row in vectors.extract_if(
            (scope.namespace_id, scope.space_id_bytes, "")..,
            |key, _| (key.0, key.1) == (scope.namespace_id, scope.space_id_bytes),
        )? {
            row?;
            erased += 1;
        }
    }
    let mut queue = txn.open_table(CLASS_EMBED_QUEUE).map_err(storage)?;
    for row in queue.extract_if(
        (scope.namespace_id, scope.space_id_bytes, "")..,
        |key, _| (key.0, key.1) == (scope.namespace_id, scope.space_id_bytes),
    )? {
        row?;
    }
    Ok(erased)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use redb::{Database, ReadableDatabase};

    use super::*;
    use crate::tables::entity_class::ClassTagWriter;
    use crate::tables::entity_type::intern_open_class_type;

    const CLINIC: RowScope = RowScope {
        namespace_id: 3,
        space_id_bytes: [0xC1; 16],
    };
    const DATACENTER: RowScope = RowScope {
        namespace_id: 3,
        space_id_bytes: [0xD2; 16],
    };
    const T0: u64 = 1_700_000_000_000_000_000;

    fn store() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        (dir, db)
    }

    fn vector(seed: f32) -> Box<[f32; VECTOR_DIM]> {
        let mut vector = Box::new([0f32; VECTOR_DIM]);
        for (index, lane) in vector.iter_mut().enumerate() {
            *lane = seed + index as f32 / VECTOR_DIM as f32;
        }
        vector
    }

    /// Tags `entity` with `class` the way a fact application does: interns
    /// the class and writes the tag in one transaction.
    fn tag(db: &Database, scope: RowScope, entity: u8, class: &str) -> bool {
        let txn = db.begin_write().unwrap();
        let class =
            intern_open_class_type(&txn, scope, &OpenClassName::parse(class).unwrap(), T0).unwrap();
        let fresh = ClassTagWriter::open(&txn)
            .unwrap()
            .tag(scope, brain_core::EntityId::from_bytes([entity; 16]), class)
            .unwrap();
        txn.commit().unwrap();
        fresh
    }

    fn queued(db: &Database, scope: RowScope) -> Vec<Box<str>> {
        class_embed_queue(&db.begin_read().unwrap(), scope, 64).unwrap()
    }

    fn embed_all(db: &Database, scope: RowScope, model: [u8; 16]) -> ClassVectorsStored {
        let classes: Vec<_> = queued(db, scope)
            .into_iter()
            .enumerate()
            .map(|(index, class)| EmbeddedClassVector::new(class, vector(index as f32)))
            .collect();
        store_class_vectors(db.begin_write().unwrap(), scope, model, &classes).unwrap()
    }

    #[test]
    fn each_distinct_class_is_queued_once_however_many_entities_carry_it() {
        let (_dir, db) = store();
        assert!(tag(&db, CLINIC, 1, "Prescription"));
        assert!(tag(&db, CLINIC, 2, "prescription"));
        assert!(tag(&db, CLINIC, 3, "  lab   result "));
        assert!(tag(&db, DATACENTER, 4, "rack"));
        assert!(tag(&db, DATACENTER, 5, "Rack"));
        assert!(tag(&db, DATACENTER, 6, "load balancer"));

        assert_eq!(
            queued(&db, CLINIC),
            vec![Box::from("lab result"), Box::from("prescription")]
        );
        assert_eq!(
            queued(&db, DATACENTER),
            vec![Box::from("load balancer"), Box::from("rack")]
        );
        assert_eq!(class_embed_queue_len(&db.begin_read().unwrap()).unwrap(), 4);
    }

    #[test]
    fn a_stored_class_reads_back_and_is_never_queued_again() {
        let (_dir, db) = store();
        tag(&db, CLINIC, 1, "prescription");
        tag(&db, DATACENTER, 2, "rack");
        let model = [7; 16];
        assert_eq!(embed_all(&db, CLINIC, model).stored, 1);
        assert_eq!(embed_all(&db, DATACENTER, model).stored, 1);
        assert!(queued(&db, CLINIC).is_empty());
        assert_eq!(class_embed_queue_len(&db.begin_read().unwrap()).unwrap(), 0);

        let read = db.begin_read().unwrap();
        let clinic = ClassVectors::open(&read, CLINIC).unwrap();
        let stored = clinic.get(" Prescription ").unwrap().unwrap();
        assert_eq!(stored.model(), model);
        assert_eq!(stored.vector(), &*vector(0.0));
        assert!(
            clinic.get("rack").unwrap().is_none(),
            "another space's class"
        );
        let datacenter = ClassVectors::open(&read, DATACENTER).unwrap();
        let many = datacenter.get_many(&["RACK", "router", "", "a:b"]).unwrap();
        assert_eq!(many.len(), 4);
        assert!(many[0].is_some());
        assert!(many[1..].iter().all(Option::is_none));
        drop(read);

        tag(&db, CLINIC, 9, "Prescription");
        tag(&db, DATACENTER, 9, "rack");
        assert!(queued(&db, CLINIC).is_empty());
        assert!(queued(&db, DATACENTER).is_empty());
    }

    #[test]
    fn a_class_no_longer_queued_is_not_stored_and_a_non_finite_vector_is_refused() {
        let (_dir, db) = store();
        tag(&db, CLINIC, 1, "prescription");
        tag(&db, DATACENTER, 2, "rack");
        let mut broken = vector(0.0);
        broken[3] = f32::NAN;
        let outcome = store_class_vectors(
            db.begin_write().unwrap(),
            DATACENTER,
            [1; 16],
            &[
                EmbeddedClassVector::new("rack".into(), broken),
                EmbeddedClassVector::new("never queued".into(), vector(1.0)),
                EmbeddedClassVector::new("".into(), vector(1.0)),
            ],
        )
        .unwrap();
        assert_eq!(
            outcome,
            ClassVectorsStored {
                stored: 0,
                absent: 2,
                refused: 1
            }
        );
        let read = db.begin_read().unwrap();
        assert_eq!(class_vector_count(&read, DATACENTER).unwrap(), 0);
        assert_eq!(queued(&db, CLINIC), vec![Box::from("prescription")]);
        assert_eq!(
            store_class_vectors(db.begin_write().unwrap(), CLINIC, [1; 16], &[]).unwrap(),
            ClassVectorsStored::default()
        );
    }

    #[test]
    fn purging_a_space_removes_its_class_vectors_and_queue_only() {
        let (_dir, db) = store();
        tag(&db, CLINIC, 1, "prescription");
        tag(&db, CLINIC, 2, "ward");
        tag(&db, DATACENTER, 3, "rack");
        embed_all(&db, CLINIC, [2; 16]);
        tag(&db, CLINIC, 4, "lab result");
        embed_all(&db, DATACENTER, [2; 16]);
        tag(&db, DATACENTER, 5, "switch");

        let txn = db.begin_write().unwrap();
        assert_eq!(purge_class_vectors(&txn, CLINIC).unwrap(), 2);
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        assert_eq!(class_vector_count(&read, CLINIC).unwrap(), 0);
        assert!(queued(&db, CLINIC).is_empty());
        assert_eq!(class_vector_count(&read, DATACENTER).unwrap(), 1);
        assert_eq!(queued(&db, DATACENTER), vec![Box::from("switch")]);
        assert!(ClassVectors::open(&read, CLINIC)
            .unwrap()
            .get("ward")
            .unwrap()
            .is_none());
    }

    #[test]
    fn an_unregistered_type_queues_nothing_and_an_empty_store_reads_empty() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("empty.redb")).unwrap();
        let read = db.begin_read().unwrap();
        assert!(ClassVectors::open(&read, CLINIC)
            .unwrap()
            .get("prescription")
            .unwrap()
            .is_none());
        assert_eq!(class_embed_queue_len(&read).unwrap(), 0);
        drop(read);
        let txn = db.begin_write().unwrap();
        assert!(!class_embed_enqueue_type(&txn, CLINIC, EntityTypeId::from(999_999)).unwrap());
        txn.commit().unwrap();
    }
}
