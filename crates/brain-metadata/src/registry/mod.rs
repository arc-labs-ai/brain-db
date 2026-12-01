//! Space & session registry operations.
//!
//! Session rows are derived view state: every row is reconstructable
//! from the memory/graph data it summarizes, and recovery replays the write
//! records cleanly. A space's `memory_count` counts its live memory rows;
//! `tombstone_count` counts tombstoned rows awaiting reclamation. Their sum
//! is the number of rows a scan must walk. These helpers are the
//! single write/read surface both the apply layer (live + recovery) and the
//! wire handlers call.
//!
//! - A space/session row is created two ways: **implicitly** on first write
//!   ([`touch_on_write`], zero-ceremony) and **explicitly** via the CRUD
//!   helpers ([`space_create`] / [`session_create`], idempotent provision).
//! - Isolation is the table key's leading `(namespace_id, space_id)` prefix —
//!   a range scan for one scope can never traverse another's rows.
//!
//! ## A space comes into being with its key
//!
//! Both creation paths mint the space's key in the same step as the row
//! ([`keys::SpaceKeys`]). Nothing in a space works before that key
//! exists: no name tag is computable, and no subject data key can wrap
//! because there is nothing to wrap it under. A space whose key cannot
//! be minted is therefore **not provisioned at all** — the create and
//! the first write are refused, rather than writing a registry row for a
//! space the entity graph will refuse to serve. The rendering between a
//! row's `(namespace_id, space_id)` and the keystore's two strings is
//! [`keys::keystore_names`], decided here because this is where spaces
//! are provisioned.
//!
//! A purge destroys the key **before** it releases anything
//! ([`space_delete_registry`]): a purge that only unlinked rows would
//! leave every backup of them decryptable.

pub mod keys;

use brain_core::NamespaceId;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::llm_credential::LlmCredentialDb;
use crate::namespace::{namespace_name_wtxn, NamespaceOpError};
use crate::space::purge::{space_purge, SpacePurgeError, SpacePurgeReport};
use crate::tables::scope::{DeclScope, RowScope};
use crate::tables::session::{
    session_key, session_scope_key, session_scope_range_bounds, SessionMetadata, SESSIONS_TABLE,
    SESSION_BY_SCOPE_TABLE,
};
use crate::tables::space::{space_key, space_range_bounds, SpaceMetadata, SPACES_TABLE};
use keys::{keystore_names, SpaceKeyError, SpaceKeys};

/// Failure operating the space/session registry.
#[derive(thiserror::Error, Debug)]
pub enum RegistryError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    /// The space's key could not be minted, so the space is not
    /// provisioned. A refusal, not a default: see the module docs.
    #[error("space key: {0}")]
    SpaceKey(#[from] SpaceKeyError),
}

/// One space in a [`space_list`] page.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceListEntry {
    pub space_id: [u8; 16],
    pub meta: SpaceMetadata,
}

/// One session in a [`session_list`] page.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionListEntry {
    pub session_id: u64,
    pub meta: SessionMetadata,
}

// ---------------------------------------------------------------------------
// Implicit create/update on write.
// ---------------------------------------------------------------------------

/// Upsert the space + session registry rows for a memory write, IN THE SAME
/// wtxn as the memory. Creates rows on first sight (stamping `created_at`),
/// otherwise advances `last_active`. Called by both the live apply path and
/// WAL recovery so the registry survives a crash.
///
/// `memory_is_new` means the write brings this memory's row into being, so
/// the denormalized counts rise with it. False when the row is already stored —
/// a record replaying on a later boot names a memory the space already counts.
///
/// A write that brings a space into being mints that space's key. A
/// write into a space whose key cannot be minted is **refused**, so no
/// memory lands in a space the entity graph cannot serve.
///
/// The owning space's row is written before the session's, so a refused
/// write leaves no session row either: a session is never addressable
/// without the space that owns it.
#[allow(clippy::too_many_arguments)]
pub fn touch_on_write(
    wtxn: &WriteTransaction,
    space_keys: &dyn SpaceKeys,
    namespace_id: u32,
    space_id: [u8; 16],
    space_string: &str,
    session_id: u64,
    at_unix_nanos: u64,
    memory_is_new: bool,
) -> Result<(), RegistryError> {
    ensure_space_row(
        wtxn,
        space_keys,
        namespace_id,
        space_id,
        space_string,
        at_unix_nanos,
    )?;
    let session_created = touch_session_row(
        wtxn,
        namespace_id,
        space_id,
        session_id,
        at_unix_nanos,
        memory_is_new,
    )?;
    bump_space_counts(wtxn, namespace_id, space_id, session_created, memory_is_new)?;
    Ok(())
}

/// Mint the key of a space that has just come into being.
///
/// Called on the `created` branch of both creation paths, and on no
/// other: a space that already has a row already has its key, and a
/// second key for a live space would orphan every payload in it.
fn mint_space_key(
    space_keys: &dyn SpaceKeys,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(), RegistryError> {
    let (namespace, space) = keystore_names(RowScope::from_bytes(namespace_id, space_id));
    space_keys.mint_space_key(&namespace, &space)?;
    Ok(())
}

fn touch_session_row(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
    at: u64,
    memory_is_new: bool,
) -> Result<bool, RegistryError> {
    let key = session_key(namespace_id, space_id, session_id);
    let mut sessions = wtxn.open_table(SESSIONS_TABLE)?;
    let mut scope = wtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
    let existing = {
        let g = sessions.get(&key)?;
        g.map(|v| v.value())
    };
    match existing {
        Some(mut m) => {
            if at > m.last_active_unix_nanos {
                let old =
                    session_scope_key(namespace_id, space_id, m.last_active_unix_nanos, session_id);
                scope.remove(&old)?;
                m.last_active_unix_nanos = at;
                scope.insert(
                    &session_scope_key(namespace_id, space_id, at, session_id),
                    &(),
                )?;
            }
            if memory_is_new {
                m.memory_count = m.memory_count.saturating_add(1);
            }
            sessions.insert(&key, &m)?;
            Ok(false)
        }
        None => {
            let mut m = SessionMetadata::new(at, None);
            m.memory_count = u32::from(memory_is_new);
            sessions.insert(&key, &m)?;
            scope.insert(
                &session_scope_key(namespace_id, space_id, at, session_id),
                &(),
            )?;
            Ok(true)
        }
    }
}

/// Bring the owning space's registry row into being, or advance it, BEFORE
/// any row that belongs to it is written.
///
/// A write that brings a space into being mints that space's key here, and a
/// mint the keystore refuses refuses the write. This runs first so that a
/// refusal leaves nothing addressable in a space that has no row: a session
/// or memory row committed alongside a refused mint would belong to a space
/// that does not exist.
fn ensure_space_row(
    wtxn: &WriteTransaction,
    space_keys: &dyn SpaceKeys,
    namespace_id: u32,
    space_id: [u8; 16],
    space_string: &str,
    at: u64,
) -> Result<(), RegistryError> {
    let key = space_key(namespace_id, space_id);
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let existing = {
        let g = spaces.get(&key)?;
        g.map(|v| v.value())
    };
    match existing {
        Some(mut m) => {
            m.last_active_unix_nanos = m.last_active_unix_nanos.max(at);
            // Back-fill the human string on a row first created without one
            // (e.g. an implicit touch that preceded any string-bearing write).
            if m.space_string.is_empty() && !space_string.is_empty() {
                m.space_string = space_string.to_string();
            }
            spaces.insert(&key, &m)?;
        }
        None => {
            // The implicit space: this write is what brings it into
            // being, so this is where its key is minted. Minted before
            // the row is written, so a refusal leaves no registry row
            // for a space with no key.
            mint_space_key(space_keys, namespace_id, space_id)?;
            let m = SpaceMetadata::new(at, space_string.to_string(), None);
            spaces.insert(&key, &m)?;
        }
    }
    Ok(())
}

/// Raise the owning space's denormalized counts once the rows they count
/// have landed in this transaction.
///
/// The row is present because [`ensure_space_row`] ran first; an absent row
/// leaves the counts alone rather than minting a space here, because a space
/// row written after its children is the ordering this split exists to
/// prevent.
fn bump_space_counts(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_created: bool,
    memory_is_new: bool,
) -> Result<(), RegistryError> {
    if !session_created && !memory_is_new {
        return Ok(());
    }
    let key = space_key(namespace_id, space_id);
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let existing = {
        let g = spaces.get(&key)?;
        g.map(|v| v.value())
    };
    let Some(mut m) = existing else {
        return Ok(());
    };
    if memory_is_new {
        m.memory_count = m.memory_count.saturating_add(1);
    }
    if session_created {
        m.session_count = m.session_count.saturating_add(1);
    }
    spaces.insert(&key, &m)?;
    Ok(())
}

/// A memory this space holds became a tombstone.
/// Call only when the memory's ACTIVE bit changes from set to clear.
/// An absent space stays absent, and the live count cannot underflow.
pub fn tombstone_space_memory(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(), RegistryError> {
    let key = space_key(namespace_id, space_id);
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let existing = {
        let g = spaces.get(&key)?;
        g.map(|v| v.value())
    };
    let Some(mut m) = existing else {
        return Ok(());
    };
    m.memory_count = m.memory_count.saturating_sub(1);
    m.tombstone_count = m.tombstone_count.saturating_add(1);
    spaces.insert(&key, &m)?;
    Ok(())
}

/// A tombstoned memory this space holds became live again.
/// Call only when the memory's ACTIVE bit changes from clear to set.
/// An absent space stays absent, and the tombstone count cannot underflow.
pub fn restore_space_memory(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(), RegistryError> {
    let key = space_key(namespace_id, space_id);
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let existing = {
        let g = spaces.get(&key)?;
        g.map(|v| v.value())
    };
    let Some(mut m) = existing else {
        return Ok(());
    };
    m.memory_count = m.memory_count.saturating_add(1);
    m.tombstone_count = m.tombstone_count.saturating_sub(1);
    spaces.insert(&key, &m)?;
    Ok(())
}

/// Decrement the owning space's tombstone count after reclamation removes a row.
/// An absent space stays absent, and a count already at zero stays at zero.
pub(crate) fn drop_space_tombstone(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(), RegistryError> {
    let key = space_key(namespace_id, space_id);
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let existing = {
        let g = spaces.get(&key)?;
        g.map(|v| v.value())
    };
    let Some(mut m) = existing else {
        return Ok(());
    };
    m.tombstone_count = m.tombstone_count.saturating_sub(1);
    spaces.insert(&key, &m)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Space CRUD.
// ---------------------------------------------------------------------------

/// Explicit space provision. Idempotent: a create for an existing
/// `(namespace, space)` returns the existing row (not a conflict). Returns
/// `(row, created)`.
///
/// A space that is created here gets its key here. A create whose key
/// cannot be minted is refused and writes no row: there is no such thing
/// as a provisioned space without a key.
pub fn space_create(
    wtxn: &WriteTransaction,
    space_keys: &dyn SpaceKeys,
    namespace_id: u32,
    space_id: [u8; 16],
    space_string: String,
    at_unix_nanos: u64,
    metadata: Option<Vec<u8>>,
) -> Result<(SpaceMetadata, bool), RegistryError> {
    let key = space_key(namespace_id, space_id);
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let existing = {
        let g = spaces.get(&key)?;
        g.map(|v| v.value())
    };
    if let Some(m) = existing {
        return Ok((m, false));
    }
    mint_space_key(space_keys, namespace_id, space_id)?;
    let m = SpaceMetadata::new(at_unix_nanos, space_string, metadata);
    spaces.insert(&key, &m)?;
    Ok((m, true))
}

/// Read one space registry row.
pub fn space_get(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<Option<SpaceMetadata>, RegistryError> {
    let t = rtxn.open_table(SPACES_TABLE)?;
    Ok(t.get(&space_key(namespace_id, space_id))?
        .map(|g| g.value()))
}

/// List a namespace's spaces via a single range scan over the namespace
/// prefix. `limit == 0` means "no cap".
pub fn space_list(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    limit: usize,
) -> Result<Vec<SpaceListEntry>, RegistryError> {
    let t = rtxn.open_table(SPACES_TABLE)?;
    let (start, end) = space_range_bounds(namespace_id);
    let mut out = Vec::new();
    for entry in t.range(start..=end)? {
        let (k, v) = entry?;
        let key = k.value();
        let mut space_id = [0u8; 16];
        space_id.copy_from_slice(&key[4..20]);
        out.push(SpaceListEntry {
            space_id,
            meta: v.value(),
        });
        if limit != 0 && out.len() >= limit {
            break;
        }
    }
    Ok(out)
}

/// Physically erase every row owned by `(namespace, space)`.
///
/// An absent space row still has its declarations erased, without touching
/// its key. A present row is removed together with its memories, graph,
/// declarations, indexes, vectors, audit rows, sessions, and registry data.
///
/// `credentials` belongs to the named namespace. Its space overrides commit
/// their erasure before the metadata transaction releases the space's rows.
/// A present space whose namespace name cannot be resolved is refused before
/// its key or credentials are touched.
///
/// [`space_purge`] destroys the space key **before** it releases
/// anything, and refuses the whole purge if it cannot: see its docs for
/// why the ordering is the guarantee.
pub fn space_delete_registry(
    wtxn: &WriteTransaction,
    aids: Option<&crate::AidsCache>,
    space_keys: &dyn SpaceKeys,
    credentials: Option<&mut LlmCredentialDb>,
    namespace_id: u32,
    space_id: [u8; 16],
    now_unix_ms: u64,
) -> Result<SpacePurgeReport, SpacePurgeError> {
    let absent = {
        let spaces = wtxn.open_table(SPACES_TABLE)?;
        let row = spaces.get(&space_key(namespace_id, space_id))?;
        row.is_none()
    };
    if absent {
        return space_purge(
            wtxn,
            aids,
            space_keys,
            None,
            namespace_id,
            DeclScope::space("", space_id),
            now_unix_ms,
        );
    }
    // The namespace NAME is required by one thing only: erasing the space's
    // provider overrides, which are keyed by name in their own file. A caller
    // that supplies no credential store needs no name, and a tenant store
    // does not hold its own namespace's name — so resolving it
    // unconditionally refuses a delete that has nothing to look a name up
    // for.
    let id = NamespaceId::from(namespace_id);
    let namespace = match credentials {
        Some(_) => {
            Some(namespace_name_wtxn(wtxn, id)?.ok_or(NamespaceOpError::UnknownNamespace { id })?)
        }
        None => None,
    };
    let scope = DeclScope::space(namespace.as_deref().unwrap_or(""), space_id);
    space_purge(
        wtxn,
        aids,
        space_keys,
        credentials,
        namespace_id,
        scope,
        now_unix_ms,
    )
}

// ---------------------------------------------------------------------------
// Session CRUD.
// ---------------------------------------------------------------------------

/// Explicit session provision. Idempotent: a create for an existing
/// `(namespace, space, session_id)` returns the existing row. Ensures the
/// owning space registry row exists (creating it on first sight). Returns
/// `(row, created)`.
///
/// The owning space row is written before the session row, so a create whose
/// space cannot be provisioned writes no session: a session is never
/// addressable without the space that owns it.
#[allow(clippy::too_many_arguments)]
pub fn session_create(
    wtxn: &WriteTransaction,
    space_keys: &dyn SpaceKeys,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
    at_unix_nanos: u64,
    title: Option<String>,
) -> Result<(SessionMetadata, bool), RegistryError> {
    let key = session_key(namespace_id, space_id, session_id);
    {
        let sessions = wtxn.open_table(SESSIONS_TABLE)?;
        let existing = {
            let g = sessions.get(&key)?;
            g.map(|v| v.value())
        };
        if let Some(m) = existing {
            return Ok((m, false));
        }
    }
    // Create the owning space row on first sight, before the session row, so
    // a session never becomes addressable without its parent. A session
    // create carries no space string of its own; the owning space's string is
    // set by its own create / first string-bearing write.
    ensure_space_row(wtxn, space_keys, namespace_id, space_id, "", at_unix_nanos)?;
    let m = SessionMetadata::new(at_unix_nanos, title);
    {
        let mut sessions = wtxn.open_table(SESSIONS_TABLE)?;
        sessions.insert(&key, &m)?;
        let mut scope = wtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
        scope.insert(
            &session_scope_key(namespace_id, space_id, at_unix_nanos, session_id),
            &(),
        )?;
    }
    // Keep the owning space's session_count coherent.
    bump_space_counts(wtxn, namespace_id, space_id, true, false)?;
    Ok((m, true))
}

/// Read one session registry row.
pub fn session_get(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
) -> Result<Option<SessionMetadata>, RegistryError> {
    let t = rtxn.open_table(SESSIONS_TABLE)?;
    Ok(t.get(&session_key(namespace_id, space_id, session_id))?
        .map(|g| g.value()))
}

/// List one `(namespace, space)`'s sessions newest-first via a reverse range
/// scan over the scope index. `limit == 0` means "no cap".
pub fn session_list(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    limit: usize,
) -> Result<Vec<SessionListEntry>, RegistryError> {
    let scope = rtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
    let sessions = rtxn.open_table(SESSIONS_TABLE)?;
    let (start, end) = session_scope_range_bounds(namespace_id, space_id);
    let mut out = Vec::new();
    for entry in scope.range(start..=end)?.rev() {
        let (k, _) = entry?;
        let session_id = u64::from_be_bytes(
            k.value()[28..36]
                .try_into()
                .expect("invariant: 8-byte session_id slice from a fixed-width key"),
        );
        if let Some(g) = sessions.get(&session_key(namespace_id, space_id, session_id))? {
            out.push(SessionListEntry {
                session_id,
                meta: g.value(),
            });
        }
        if limit != 0 && out.len() >= limit {
            break;
        }
    }
    Ok(out)
}

/// Remove one session's registry row + scope-index row and decrement the
/// owning space's session_count. Returns whether the session existed. The
/// memory/graph cascade is the handler's job.
pub fn session_delete_registry(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
) -> Result<bool, RegistryError> {
    let key = session_key(namespace_id, space_id, session_id);
    let existing: Option<SessionMetadata> = {
        let sessions = wtxn.open_table(SESSIONS_TABLE)?;
        let g = sessions.get(&key)?;
        g.map(|x| x.value())
    };
    let Some(m) = existing else {
        return Ok(false);
    };
    {
        let mut sessions = wtxn.open_table(SESSIONS_TABLE)?;
        sessions.remove(&key)?;
        let mut scope = wtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
        scope.remove(&session_scope_key(
            namespace_id,
            space_id,
            m.last_active_unix_nanos,
            session_id,
        ))?;
    }
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let skey = space_key(namespace_id, space_id);
    let cur = {
        let g = spaces.get(&skey)?;
        g.map(|v| v.value())
    };
    if let Some(mut sm) = cur {
        sm.session_count = sm.session_count.saturating_sub(1);
        spaces.insert(&skey, &sm)?;
    }
    Ok(true)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::registry::keys::{InMemorySpaceKeys, RefuseSpaceKeys};
    use crate::MetadataDb;

    fn db() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("m.redb")).unwrap();
        (dir, db)
    }

    fn credentials(
        directory: &tempfile::TempDir,
        db: &MetadataDb,
        namespace_id: u32,
    ) -> LlmCredentialDb {
        let namespace = crate::tables::namespace::NamespaceDefinition::new(
            NamespaceId::from(namespace_id),
            format!("ns{namespace_id}"),
            1,
        );
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(crate::tables::namespace::NAMESPACES_TABLE)
            .unwrap()
            .insert(&namespace_id, &namespace)
            .unwrap();
        wtxn.open_table(crate::tables::namespace::NAMESPACE_BY_NAME_TABLE)
            .unwrap()
            .insert(namespace.name.as_str(), &namespace_id)
            .unwrap();
        wtxn.commit().unwrap();
        LlmCredentialDb::open(directory.path().join("llm_credentials.redb")).unwrap()
    }

    /// The keystore names this `(namespace_id, space_id)` pair.
    fn names(namespace_id: u32, space_id: [u8; 16]) -> (String, String) {
        keystore_names(RowScope::from_bytes(namespace_id, space_id))
    }

    #[test]
    fn implicit_touch_creates_then_bumps() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.write_txn().unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 0, 100, true).unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 0, 200, true).unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 5, 300, true).unwrap();
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        let s = space_get(&r, 3, space).unwrap().unwrap();
        assert_eq!(
            s.space_string, "u:1",
            "implicit touch records the human string"
        );
        assert_eq!(s.created_at_unix_nanos, 100);
        assert_eq!(s.last_active_unix_nanos, 300);
        assert_eq!(s.memory_count, 3);
        assert_eq!(s.session_count, 2, "default + session 5");
        let sessions = session_list(&r, 3, space, 0).unwrap();
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].session_id, 5, "newest-first");
    }

    #[test]
    fn reclaimed_tombstone_decrements_only_its_space_count_and_saturates() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.write_txn().unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 0, 100, true).unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 0, 200, true).unwrap();
        touch_on_write(&w, &keys, 4, space, "u:1", 0, 300, true).unwrap();
        touch_on_write(&w, &keys, 3, [0x22; 16], "u:2", 0, 300, true).unwrap();
        tombstone_space_memory(&w, 3, space).unwrap();
        drop_space_tombstone(&w, 3, space).unwrap();
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        let s = space_get(&r, 3, space).unwrap().unwrap();
        assert_eq!(s.memory_count, 1);
        assert_eq!(s.tombstone_count, 0);
        assert_eq!(s.rows_scanned(), 1);
        assert_eq!(s.session_count, 1);
        assert_eq!(s.created_at_unix_nanos, 100);
        assert_eq!(s.last_active_unix_nanos, 200);
        assert_eq!(space_get(&r, 4, space).unwrap().unwrap().memory_count, 1);
        assert_eq!(
            space_get(&r, 3, [0x22; 16]).unwrap().unwrap().memory_count,
            1
        );
        drop(r);

        let w = db.write_txn().unwrap();
        for _ in 0..3 {
            drop_space_tombstone(&w, 3, space).unwrap();
        }
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        let s = space_get(&r, 3, space).unwrap().unwrap();
        assert_eq!(s.memory_count, 1);
        assert_eq!(s.tombstone_count, 0);
    }

    #[test]
    fn memory_count_transitions_do_not_provision_an_absent_space() {
        let (_d, db) = db();
        let space = [0x11; 16];
        let w = db.write_txn().unwrap();
        tombstone_space_memory(&w, 3, space).unwrap();
        restore_space_memory(&w, 3, space).unwrap();
        drop_space_tombstone(&w, 3, space).unwrap();
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert!(space_get(&r, 3, space).unwrap().is_none());
    }

    #[test]
    fn create_is_idempotent_then_delete() {
        let (directory, db) = db();
        let mut credentials = credentials(&directory, &db, 1);
        let keys = InMemorySpaceKeys::new();
        let space = [0x22; 16];
        let w = db.write_txn().unwrap();
        let (_m, created) = space_create(&w, &keys, 1, space, "u:22".into(), 10, None).unwrap();
        assert!(created);
        let (_m, created2) = space_create(&w, &keys, 1, space, "u:22".into(), 20, None).unwrap();
        assert!(!created2, "second create returns existing");
        session_create(&w, &keys, 1, space, 7, 30, Some("t".into())).unwrap();
        w.commit().unwrap();

        let w = db.write_txn().unwrap();
        assert!(
            space_delete_registry(
                &w,
                None,
                &keys,
                Some(&mut credentials),
                1,
                space,
                1_700_000_000_000,
            )
            .unwrap()
            .existed
        );
        w.commit().unwrap();
        let r = db.read_txn().unwrap();
        assert!(space_get(&r, 1, space).unwrap().is_none());
        assert!(session_list(&r, 1, space, 0).unwrap().is_empty());
    }

    #[test]
    fn registry_error_keeps_redb_storage_kind() {
        let error = RegistryError::from(redb::StorageError::Corrupted("page".into()));
        assert!(matches!(
            error,
            RegistryError::Storage(inner) if matches!(inner, redb::StorageError::Corrupted(_))
        ));
    }

    // -----------------------------------------------------------------
    // The space key is minted with the space.
    // -----------------------------------------------------------------

    #[test]
    fn an_explicitly_created_space_and_an_implicit_one_both_get_a_space_key() {
        // Both paths bring a space into being, so both mint. A space
        // with no key computes no name tag and wraps no subject data
        // key, so one that skipped the mint would be a space whose
        // entity graph refuses every call.
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let explicit = [0xE1; 16];
        let implicit = [0x1A; 16];

        let w = db.write_txn().unwrap();
        space_create(&w, &keys, 4, explicit, "u:explicit".into(), 10, None).unwrap();
        touch_on_write(&w, &keys, 4, implicit, "u:implicit", 0, 20, true).unwrap();
        w.commit().unwrap();

        let (ns, explicit_name) = names(4, explicit);
        let (_, implicit_name) = names(4, implicit);
        assert!(
            keys.holds_space_key(&ns, &explicit_name),
            "an explicit provision mints the space key"
        );
        assert!(
            keys.holds_space_key(&ns, &implicit_name),
            "an implicit space on first write mints it too"
        );
        assert_eq!(keys.minted().len(), 2, "one key per space, and no more");
    }

    #[test]
    fn a_session_create_that_brings_a_space_into_being_mints_its_key() {
        // A session create creates the owning space row on first sight,
        // so it is a third door into the same room.
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x5E; 16];
        let w = db.write_txn().unwrap();
        session_create(&w, &keys, 5, space, 9, 30, None).unwrap();
        w.commit().unwrap();

        let (ns, space_name) = names(5, space);
        assert!(keys.holds_space_key(&ns, &space_name));
    }

    #[test]
    fn a_second_create_of_one_space_does_not_mint_a_second_key() {
        // A second key for a live space would orphan every payload
        // written under the first.
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x77; 16];
        let w = db.write_txn().unwrap();
        space_create(&w, &keys, 6, space, "u:77".into(), 10, None).unwrap();
        space_create(&w, &keys, 6, space, "u:77".into(), 20, None).unwrap();
        touch_on_write(&w, &keys, 6, space, "u:77", 0, 30, true).unwrap();
        w.commit().unwrap();
        assert_eq!(keys.minted().len(), 1);
    }

    #[test]
    fn a_write_into_a_space_with_no_space_key_is_refused_not_defaulted() {
        // With no key material there is nothing to mint from, so the
        // space is not provisioned and no row is written. A registry row
        // for a keyless space would be a space whose every later entity
        // write fails for a reason nobody connected to its creation.
        let (_d, db) = db();
        let refuse = RefuseSpaceKeys;
        let space = [0x9F; 16];

        let w = db.write_txn().unwrap();
        let explicit = space_create(&w, &refuse, 7, space, "u:9f".into(), 10, None);
        assert!(
            matches!(
                explicit,
                Err(RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial))
            ),
            "an explicit provision with no key material is refused: {explicit:?}"
        );
        let implicit = touch_on_write(&w, &refuse, 7, space, "u:9f", 0, 20, true);
        assert!(
            matches!(
                implicit,
                Err(RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial))
            ),
            "a first write with no key material is refused: {implicit:?}"
        );
        let session = session_create(&w, &refuse, 7, space, 1, 30, None);
        assert!(matches!(
            session,
            Err(RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial))
        ));
        drop(w);

        let r = db.read_txn().unwrap();
        assert!(
            space_get(&r, 7, space).unwrap().is_none(),
            "a refused provision leaves no registry row behind"
        );
    }

    #[test]
    fn a_refused_space_leaves_no_session_row_behind() {
        // A session row is addressable on its own key, so one committed
        // alongside a refused space mint is a session in a space that does
        // not exist. The space row is written first, which is what makes the
        // refusal take the session with it — including for a caller that
        // commits the transaction anyway, as WAL replay does when it files a
        // refusal and advances the LSN.
        let (_d, db) = db();
        let refuse = RefuseSpaceKeys;
        let space = [0xA1; 16];

        let w = db.write_txn().unwrap();
        assert!(matches!(
            session_create(&w, &refuse, 11, space, 5, 10, None),
            Err(RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial))
        ));
        assert!(matches!(
            touch_on_write(&w, &refuse, 11, space, "u:a1", 6, 20, true),
            Err(RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial))
        ));
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert!(
            space_get(&r, 11, space).unwrap().is_none(),
            "a refused provision leaves no space row behind"
        );
        assert!(
            session_get(&r, 11, space, 5).unwrap().is_none(),
            "a refused session create committed its session row"
        );
        assert!(
            session_get(&r, 11, space, 6).unwrap().is_none(),
            "a refused first write committed its session row"
        );
        assert!(
            session_list(&r, 11, space, 0).unwrap().is_empty(),
            "a refused write left a row in the session scope index"
        );
    }

    #[test]
    fn a_metadata_db_with_no_keystore_attached_refuses_every_mint() {
        // The fail-closed default: a store nobody handed a keystore to
        // provisions no space at all, rather than provisioning one that
        // the entity graph will later refuse to serve.
        let (_d, db) = db();
        let w = db.write_txn().unwrap();
        assert!(matches!(
            space_create(&w, db.space_keys(), 8, [1; 16], "u:1".into(), 10, None),
            Err(RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial))
        ));
    }

    // -----------------------------------------------------------------
    // Purge order.
    // -----------------------------------------------------------------

    #[test]
    fn a_purge_destroys_the_space_key_before_it_releases_anything() {
        // The order is the guarantee: a purge that unlinked rows first
        // would leave every backup of them decryptable, which would be
        // strictly weaker on backups than the key destruction a purge is
        // offered as an alternative to. The probe asserts the row is
        // still there at the moment the key dies.
        use std::sync::atomic::{AtomicBool, Ordering};

        struct ProbeOrder<'a> {
            inner: InMemorySpaceKeys,
            db: &'a MetadataDb,
            namespace_id: u32,
            space_id: [u8; 16],
            row_present_at_destruction: AtomicBool,
        }

        impl SpaceKeys for ProbeOrder<'_> {
            fn mint_space_key(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
                self.inner.mint_space_key(namespace, space)
            }

            fn holds_space_key(&self, namespace: &str, space: &str) -> bool {
                self.inner.holds_space_key(namespace, space)
            }

            fn destroy_space_key(
                &self,
                namespace: &str,
                space: &str,
                now_unix_ms: u64,
            ) -> Result<(), SpaceKeyError> {
                // Read through a fresh snapshot: the purge has not
                // committed, so a committed read still sees the row the
                // purge is about to release.
                let r = self.db.read_txn().unwrap();
                let present = space_get(&r, self.namespace_id, self.space_id)
                    .unwrap()
                    .is_some();
                self.row_present_at_destruction
                    .store(present, Ordering::SeqCst);
                self.inner.destroy_space_key(namespace, space, now_unix_ms)
            }
        }

        let (directory, db) = db();
        let mut credentials = credentials(&directory, &db, 9);
        let space = [0xAA; 16];
        let probe = ProbeOrder {
            inner: InMemorySpaceKeys::new(),
            db: &db,
            namespace_id: 9,
            space_id: space,
            row_present_at_destruction: AtomicBool::new(false),
        };

        let w = db.write_txn().unwrap();
        space_create(&w, &probe, 9, space, "u:aa".into(), 10, None).unwrap();
        w.commit().unwrap();
        let (ns, space_name) = names(9, space);
        assert!(probe.holds_space_key(&ns, &space_name));

        let w = db.write_txn().unwrap();
        assert!(
            space_delete_registry(
                &w,
                None,
                &probe,
                Some(&mut credentials),
                9,
                space,
                1_700_000_000_000,
            )
            .unwrap()
            .existed
        );
        w.commit().unwrap();

        assert!(
            probe.row_present_at_destruction.load(Ordering::SeqCst),
            "the space key must die while the space's rows are still there"
        );
        assert!(
            !probe.holds_space_key(&ns, &space_name),
            "and it is gone afterwards, so no tag is computable and no payload readable"
        );
        assert!(
            probe.inner.is_destroyed(&ns, &space_name),
            "a purged space's key is destroyed, not merely dropped"
        );
        let r = db.read_txn().unwrap();
        assert!(space_get(&r, 9, space).unwrap().is_none());
    }

    #[test]
    fn a_purge_whose_key_destruction_fails_releases_nothing() {
        // A purge the engine cannot prove is a purge it must not
        // perform: the rows stand, so a retry can still make the
        // guarantee rather than unlinking rows whose backups decrypt.
        let (directory, db) = db();
        let mut credentials = credentials(&directory, &db, 10);
        let keys = InMemorySpaceKeys::new();
        let space = [0xBB; 16];
        let w = db.write_txn().unwrap();
        space_create(&w, &keys, 10, space, "u:bb".into(), 10, None).unwrap();
        w.commit().unwrap();

        let w = db.write_txn().unwrap();
        let out = space_delete_registry(
            &w,
            None,
            &RefuseSpaceKeys,
            Some(&mut credentials),
            10,
            space,
            1,
        );
        assert!(
            matches!(
                out,
                Err(SpacePurgeError::SpaceKey(SpaceKeyError::NoKeyMaterial))
            ),
            "{out:?}"
        );
        drop(w);

        let r = db.read_txn().unwrap();
        assert!(
            space_get(&r, 10, space).unwrap().is_some(),
            "the space is still there, so the purge can be retried"
        );
    }

    #[test]
    fn purging_a_space_that_was_never_provisioned_destroys_no_key() {
        // An absent space row is an idempotent no-op, and a no-op must
        // not append a destruction record for a key that never existed.
        let (directory, db) = db();
        let mut credentials = credentials(&directory, &db, 11);
        let keys = InMemorySpaceKeys::new();
        let space = [0xCC; 16];
        let w = db.write_txn().unwrap();
        assert!(
            !space_delete_registry(&w, None, &keys, Some(&mut credentials), 11, space, 1)
                .unwrap()
                .existed
        );
        w.commit().unwrap();

        let (ns, space_name) = names(11, space);
        assert!(!keys.is_destroyed(&ns, &space_name));
    }
}
