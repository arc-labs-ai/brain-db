//! Where a row operation reads the schema it is checked against.
//!
//! A space's own store holds rows and no schema (architecture §2): predicates,
//! relation types and entity types live in the namespace's `ns.meta`. A row
//! operation — creating a statement, a relation, an entity — reads the
//! definition its row must satisfy (a predicate's cardinality, a relation
//! type's symmetry and endpoint types), and it is handed only the space's
//! write transaction.
//!
//! The caller that holds the store says where its schema lives by entering it
//! for the duration of the apply: the writer around its phases, the replay
//! sink around each record. A store that holds its own schema tables (one file
//! holding every table) is read directly and needs nothing entered.
//!
//! ponytail: an implicit per-thread source keeps the schema reads out of ~260
//! call signatures; pass the schema transaction explicitly if a second
//! implicit reader is ever needed. Every apply is synchronous on its shard's
//! thread, so the scope a caller enters cannot leak into another write.

use std::cell::RefCell;
use std::sync::Arc;

use redb::{
    AccessGuard, Key, ReadOnlyTable, ReadableDatabase as _, ReadableTable, Table, TableDefinition,
    TableHandle as _, Value, WriteTransaction,
};

use crate::MetadataDb;

thread_local! {
    static SOURCES: RefCell<Vec<(u64, Arc<MetadataDb>)>> = const { RefCell::new(Vec::new()) };
    static NEXT_TOKEN: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

/// Holds an entered schema source until dropped. Each guard removes its own
/// entry, so guards dropped out of order never remove one another's.
#[must_use = "the schema source is entered only while this guard lives"]
pub struct SchemaScope {
    token: Option<u64>,
}

impl Drop for SchemaScope {
    fn drop(&mut self) {
        if let Some(token) = self.token {
            SOURCES.with(|s| s.borrow_mut().retain(|(t, _)| *t != token));
        }
    }
}

/// Read schema from `meta`, a namespace's `ns.meta`, until the guard drops.
/// `None` — a store holding its own schema — enters nothing.
pub fn enter(meta: Option<Arc<MetadataDb>>) -> SchemaScope {
    match meta {
        Some(meta) => {
            let token = NEXT_TOKEN.with(|n| {
                let t = n.get();
                n.set(t + 1);
                t
            });
            SOURCES.with(|s| s.borrow_mut().push((token, meta)));
            SchemaScope { token: Some(token) }
        }
        None => SchemaScope { token: None },
    }
}

fn current() -> Option<Arc<MetadataDb>> {
    SOURCES.with(|s| s.borrow().last().map(|(_, m)| Arc::clone(m)))
}

/// A write transaction on a store, with its namespace's `ns.meta` entered as
/// the schema source for as long as it lives (see the module doc). Derefs to
/// the redb transaction, so it is used exactly as one.
pub struct StoreWriteTxn {
    txn: WriteTransaction,
    _schema: SchemaScope,
}

impl StoreWriteTxn {
    pub(crate) fn new(txn: WriteTransaction, meta: Option<Arc<MetadataDb>>) -> Self {
        Self {
            txn,
            _schema: enter(meta),
        }
    }

    /// Commit the transaction.
    ///
    /// # Errors
    /// As [`WriteTransaction::commit`].
    pub fn commit(self) -> Result<(), redb::CommitError> {
        self.txn.commit()
    }

    /// Abort the transaction.
    ///
    /// # Errors
    /// As [`WriteTransaction::abort`].
    pub fn abort(self) -> Result<(), redb::StorageError> {
        self.txn.abort()
    }

    /// The redb transaction, for an API that takes it by value.
    #[must_use]
    pub fn into_inner(self) -> WriteTransaction {
        self.txn
    }
}

impl std::ops::Deref for StoreWriteTxn {
    type Target = WriteTransaction;
    fn deref(&self) -> &WriteTransaction {
        &self.txn
    }
}

impl std::ops::DerefMut for StoreWriteTxn {
    fn deref_mut(&mut self) -> &mut WriteTransaction {
        &mut self.txn
    }
}

/// A schema table as a row operation sees it: the write transaction's own
/// copy when its store holds one, then the entered `ns.meta`. A definition is
/// looked for in that order, so a store holding part of the schema still sees
/// the rest of it.
pub struct SchemaTable<'txn, K: Key + 'static, V: Value + 'static> {
    local: Option<Table<'txn, K, V>>,
    namespace: Option<ReadOnlyTable<K, V>>,
}

impl<K: Key + 'static, V: Value + 'static> SchemaTable<'_, K, V> {
    pub fn get<'a>(
        &self,
        key: impl std::borrow::Borrow<K::SelfType<'a>> + Clone,
    ) -> Result<Option<AccessGuard<'_, V>>, redb::StorageError> {
        if let Some(local) = &self.local {
            if let Some(found) = local.get(key.clone())? {
                return Ok(Some(found));
            }
        }
        match &self.namespace {
            Some(namespace) => namespace.get(key),
            None => Ok(None),
        }
    }

    /// Every row: the write transaction's own copy, then the namespace's.
    pub fn iter(&self) -> Result<SchemaRows<'_, K, V>, redb::StorageError> {
        let mut parts = Vec::new();
        if let Some(local) = &self.local {
            parts.push(local.iter()?);
        }
        if let Some(namespace) = &self.namespace {
            parts.push(namespace.iter()?);
        }
        Ok(Box::new(parts.into_iter().flatten()))
    }

    /// The rows in `range`: the write transaction's own copy, then the
    /// namespace's.
    pub fn range<'a, KR>(
        &self,
        range: impl std::ops::RangeBounds<KR> + Clone + 'a,
    ) -> Result<SchemaRows<'_, K, V>, redb::StorageError>
    where
        KR: std::borrow::Borrow<K::SelfType<'a>> + 'a,
    {
        let mut parts = Vec::new();
        if let Some(local) = &self.local {
            parts.push(local.range(range.clone())?);
        }
        if let Some(namespace) = &self.namespace {
            parts.push(namespace.range(range)?);
        }
        Ok(Box::new(parts.into_iter().flatten()))
    }
}

/// The rows a schema scan yields.
pub type SchemaRows<'t, K, V> = Box<
    dyn Iterator<Item = Result<(AccessGuard<'t, K>, AccessGuard<'t, V>), redb::StorageError>> + 't,
>;

/// Open schema table `def` for a row operation running in `wtxn`.
///
/// With no namespace store entered, `wtxn`'s store holds its own schema and
/// the table is opened there. With one entered (a space store), the space's
/// file is never given a schema table: the entered `ns.meta` is read.
///
/// # Errors
/// A redb failure, or `TableDoesNotExist` when neither store holds it.
pub fn open<'txn, K: Key + 'static, V: Value + 'static>(
    wtxn: &'txn WriteTransaction,
    def: TableDefinition<'static, K, V>,
) -> Result<SchemaTable<'txn, K, V>, redb::TableError> {
    let Some(meta) = current() else {
        // Nothing entered: this store holds its own schema, and its table is
        // opened — created on first use — as any other.
        return Ok(SchemaTable {
            local: Some(wtxn.open_table(def)?),
            namespace: None,
        });
    };
    let holds_local = wtxn
        .list_tables()
        .map_err(redb::TableError::Storage)?
        .any(|t| t.name() == def.name());
    let local = if holds_local {
        Some(wtxn.open_table(def)?)
    } else {
        None
    };
    let namespace = match Some(meta) {
        Some(meta) => {
            let rtxn = meta.db_ref().begin_read().map_err(|e| {
                redb::TableError::Storage(redb::StorageError::Corrupted(e.to_string()))
            })?;
            match rtxn.open_table(def) {
                Ok(table) => Some(table),
                Err(redb::TableError::TableDoesNotExist(_)) => None,
                Err(e) => return Err(e),
            }
        }
        None => None,
    };
    if local.is_none() && namespace.is_none() {
        return Err(redb::TableError::TableDoesNotExist(def.name().to_owned()));
    }
    Ok(SchemaTable { local, namespace })
}

/// Run `f` with `meta`, a namespace's `ns.meta`, as the schema source for
/// reads that start from a space store's transaction. Closure-scoped on
/// purpose: a read path is async, and a source held across an `.await` would
/// be seen by whichever task the executor ran next.
pub fn with<R>(meta: Option<Arc<MetadataDb>>, f: impl FnOnce() -> R) -> R {
    let _scope = enter(meta);
    f()
}

/// Open schema table `def` for a read in `rtxn`: from `rtxn`'s own store when
/// it holds the schema, else from the entered `ns.meta`.
///
/// # Errors
/// `TableDoesNotExist` when neither holds it.
pub fn open_read<K: Key + 'static, V: Value + 'static>(
    rtxn: &redb::ReadTransaction,
    def: TableDefinition<'static, K, V>,
) -> Result<ReadOnlyTable<K, V>, redb::TableError> {
    match rtxn.open_table(def) {
        Err(redb::TableError::TableDoesNotExist(name)) => {
            let Some(meta) = current() else {
                return Err(redb::TableError::TableDoesNotExist(name));
            };
            let schema = meta.db_ref().begin_read().map_err(|e| {
                redb::TableError::Storage(redb::StorageError::Corrupted(e.to_string()))
            })?;
            schema.open_table(def)
        }
        other => other,
    }
}
