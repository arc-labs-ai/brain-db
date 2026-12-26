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
//!   helpers ([`space_create`] and [`create_generation_session`]).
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

use crate::StatementWriteTransaction;
use std::num::NonZeroU64;
use std::ops::Bound;

use crate::space_stats::{record_resident_cardinality, ResidentCardinality};
use brain_core::NamespaceId;
use redb::{ReadTransaction, ReadableTable, ReadableTableMetadata, WriteTransaction};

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

impl RegistryError {
    /// Whether a destruction tombstone prevents provisioning the space.
    #[must_use]
    pub fn space_key_destroyed(&self) -> bool {
        matches!(
            self,
            Self::SpaceKey(SpaceKeyError::Keystore(
                brain_crypto::KeystoreError::SpaceKeyDestroyed { .. }
            ))
        )
    }
}

/// An upper bound on the live memory count in one scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeBound {
    Empty,
    AtMost(NonZeroU64),
}

/// Bound the live memory count at this snapshot. An empty session filter
/// covers the whole space. Each named session contributes at most once.
/// Sessionless memories have no per-session count, so a filter naming
/// [`SessionId::NONE`](brain_core::SessionId::NONE) is bounded by the space.
pub fn scope_bound(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    sessions: &[u64],
) -> Result<ScopeBound, RegistryError> {
    let Some(space_count) = space_get(rtxn, namespace_id, space_id)?
        .and_then(|space| NonZeroU64::new(space.memory_count))
    else {
        return Ok(ScopeBound::Empty);
    };
    if sessions.is_empty() {
        return Ok(ScopeBound::AtMost(space_count));
    }

    let mut sum = 0u64;
    let table = rtxn.open_table(SESSIONS_TABLE)?;
    for (i, &session_id) in sessions.iter().enumerate() {
        if sessions[..i].contains(&session_id) {
            continue;
        }
        if session_id == brain_core::SessionId::NONE.raw() {
            return Ok(ScopeBound::AtMost(space_count));
        }
        if let Some(row) = table.get(&session_key(namespace_id, space_id, session_id))? {
            let count = row.value().memory_count;
            // A saturated session counter is bounded by the whole space.
            if count == u32::MAX {
                return Ok(ScopeBound::AtMost(space_count));
            }
            sum = sum.saturating_add(u64::from(count));
            if sum >= space_count.get() {
                return Ok(ScopeBound::AtMost(space_count));
            }
        }
    }
    Ok(NonZeroU64::new(sum).map_or(ScopeBound::Empty, ScopeBound::AtMost))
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
/// WAL recovery so the registry survives a crash. A sessionless write
/// ([`SessionId::NONE`](brain_core::SessionId::NONE)) touches no session row.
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

/// Upsert `session_id`'s row; `true` when this call created it. No session
/// has no row.
fn touch_session_row(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
    at: u64,
    memory_is_new: bool,
) -> Result<bool, RegistryError> {
    if session_id == brain_core::SessionId::NONE.raw() {
        return Ok(false);
    }
    let key = session_key(namespace_id, space_id, session_id);
    let mut sessions = wtxn.open_table(SESSIONS_TABLE)?;
    let mut scope = wtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
    if let Some(mut row) = sessions.get_mut(&key)? {
        let mut m = row.value();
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
        row.insert(&m)?;
        return Ok(false);
    }
    let mut m = SessionMetadata::new(at, None);
    m.memory_count = u32::from(memory_is_new);
    sessions.insert(&key, &m)?;
    record_resident_cardinality(
        wtxn,
        RowScope::from_bytes(namespace_id, space_id),
        ResidentCardinality::Sessions(sessions.len()?),
    )?;
    scope.insert(
        &session_scope_key(namespace_id, space_id, at, session_id),
        &(),
    )?;
    Ok(true)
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
    if let Some(mut row) = spaces.get_mut(&key)? {
        let mut m = row.value();
        m.last_active_unix_nanos = m.last_active_unix_nanos.max(at);
        // Back-fill the human string on a row first created without one
        // (e.g. an implicit touch that preceded any string-bearing write).
        if m.space_string.is_empty() && !space_string.is_empty() {
            m.space_string = space_string.to_string();
        }
        row.insert(&m)?;
        return Ok(());
    }
    // The implicit space: this write is what brings it into being, so this
    // is where its key is minted. Minted before the row is written, so a
    // refusal leaves no registry row for a space with no key.
    mint_space_key(space_keys, namespace_id, space_id)?;
    let m = SpaceMetadata::new(at, space_string.to_string(), None);
    spaces.insert(&key, &m)?;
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
    let Some(mut row) = spaces.get_mut(&key)? else {
        return Ok(());
    };
    let mut m = row.value();
    if memory_is_new {
        m.memory_count = m.memory_count.saturating_add(1);
    }
    if session_created {
        m.session_count = m.session_count.saturating_add(1);
    }
    row.insert(&m)?;
    Ok(())
}

/// Decrement the session's live count when a memory loses its ACTIVE bit.
pub fn tombstone_session_memory(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
) -> Result<(), RegistryError> {
    let key = session_key(namespace_id, space_id, session_id);
    let mut sessions = wtxn.open_table(SESSIONS_TABLE)?;
    if let Some(mut guard) = sessions.get_mut(&key)? {
        let mut row = guard.value();
        // A saturated count stays saturated until a complete recount.
        if row.memory_count != u32::MAX {
            row.memory_count = row.memory_count.saturating_sub(1);
            guard.insert(&row)?;
        }
    }
    Ok(())
}

/// A session that holds a live memory has a row. A restore into a deleted
/// session recreates it, stamped with the memory's `created_at`.
pub fn restore_session_memory(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
    memory_created_at_unix_nanos: u64,
) -> Result<(), RegistryError> {
    let created = touch_session_row(
        wtxn,
        namespace_id,
        space_id,
        session_id,
        memory_created_at_unix_nanos,
        true,
    )?;
    bump_space_counts(wtxn, namespace_id, space_id, created, false)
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
    let Some(mut row) = spaces.get_mut(&key)? else {
        return Ok(());
    };
    let mut m = row.value();
    m.memory_count = m.memory_count.saturating_sub(1);
    m.tombstone_count = m.tombstone_count.saturating_add(1);
    row.insert(&m)?;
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
    let Some(mut row) = spaces.get_mut(&key)? else {
        return Ok(());
    };
    let mut m = row.value();
    m.memory_count = m.memory_count.saturating_add(1);
    m.tombstone_count = m.tombstone_count.saturating_sub(1);
    row.insert(&m)?;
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
    let row = t
        .get(&space_key(namespace_id, space_id))?
        .map(|g| g.value());
    Ok(row)
}

/// One page of a namespace's spaces, in space id order.
#[derive(Debug, Default, PartialEq)]
pub struct SpacePage {
    spaces: Vec<SpaceListEntry>,
    next: Option<[u8; 16]>,
}

impl SpacePage {
    /// The listed spaces, and the space id to resume after when more follow.
    #[must_use]
    pub fn into_parts(self) -> (Vec<SpaceListEntry>, Option<[u8; 16]>) {
        (self.spaces, self.next)
    }
}

/// The page of `namespace_id`'s spaces whose ids follow `after`, at most
/// `limit` of them, read by one range scan over the namespace prefix. The
/// page carries the id of its last space when another space follows it; a
/// `limit` of 0 answers an empty page.
pub fn space_list(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    after: Option<[u8; 16]>,
    limit: usize,
) -> Result<SpacePage, RegistryError> {
    let t = rtxn.open_table(SPACES_TABLE)?;
    let (start, end) = space_range_bounds(namespace_id);
    let lower = after.map_or(Bound::Included(start), |space| {
        Bound::Excluded(space_key(namespace_id, space))
    });
    let mut page = SpacePage::default();
    for entry in t.range((lower, Bound::Included(end)))? {
        let (k, v) = entry?;
        let mut space_id = [0u8; 16];
        space_id.copy_from_slice(&k.value()[4..20]);
        if page.spaces.len() == limit {
            page.next = page.spaces.last().map(|last| last.space_id);
            break;
        }
        page.spaces.push(SpaceListEntry {
            space_id,
            meta: v.value(),
        });
    }
    Ok(page)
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
    wtxn: &StatementWriteTransaction,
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

/// Insert an explicit session into the already opened generation.
pub fn create_generation_session(
    txn: &WriteTransaction,
    scope: RowScope,
    session_id: u64,
    at: u64,
    title: Option<String>,
) -> Result<SessionMetadata, RegistryError> {
    let namespace = scope.namespace().raw();
    let space = <[u8; 16]>::from(scope.space());
    let key = session_key(namespace, space, session_id);
    let mut sessions = txn.open_table(SESSIONS_TABLE)?;
    if let Some(existing) = sessions.get(&key)? {
        return Ok(existing.value());
    }
    let row = SessionMetadata::new(at, title);
    sessions.insert(&key, &row)?;
    record_resident_cardinality(txn, scope, ResidentCardinality::Sessions(sessions.len()?))?;
    txn.open_table(SESSION_BY_SCOPE_TABLE)?
        .insert(&session_scope_key(namespace, space, at, session_id), &())?;
    bump_space_counts(txn, namespace, space, true, false)?;
    Ok(row)
}

mod session_receipt;
pub use session_receipt::{
    read_session_create_receipt, read_session_delete_receipt, session_delete_incarnation,
    SessionCreateReceipt, SessionDeleteError, SessionDeleteReceipt,
};
#[cfg(target_os = "linux")]
pub use session_receipt::{record_session_create, record_session_delete};

/// Read the authoritative session row by its exact namespace, space, and id.
///
/// # Errors
/// Returns an error if the registry table or row cannot be read.
pub fn session_get(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
) -> Result<Option<SessionMetadata>, RegistryError> {
    let t = rtxn.open_table(SESSIONS_TABLE)?;
    let row = t
        .get(&session_key(namespace_id, space_id, session_id))?
        .map(|g| g.value());
    Ok(row)
}

/// A position in one space's session scope index: a session page resumes
/// strictly below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionCursor {
    last_active_unix_nanos: u64,
    session_id: u64,
}

impl SessionCursor {
    /// Bytes in a cursor on the wire: `last_active` then `session_id`, each
    /// a big-endian `u64`.
    pub const LEN: usize = 16;

    #[must_use]
    pub fn new(last_active_unix_nanos: u64, session_id: u64) -> Self {
        Self {
            last_active_unix_nanos,
            session_id,
        }
    }

    /// The cursor `bytes` carries, or `None` for anything but [`Self::LEN`]
    /// bytes.
    #[must_use]
    pub fn from_wire(bytes: &[u8]) -> Option<Self> {
        let bytes: [u8; Self::LEN] = bytes.try_into().ok()?;
        let (last_active, session) = bytes.split_at(8);
        Some(Self::new(
            u64::from_be_bytes(last_active.try_into().ok()?),
            u64::from_be_bytes(session.try_into().ok()?),
        ))
    }

    /// The cursor as the wire carries it.
    #[must_use]
    pub fn to_wire(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::LEN);
        bytes.extend_from_slice(&self.last_active_unix_nanos.to_be_bytes());
        bytes.extend_from_slice(&self.session_id.to_be_bytes());
        bytes
    }

    fn of_scope_key(key: &[u8; 36]) -> Self {
        let mut last_active = [0u8; 8];
        last_active.copy_from_slice(&key[20..28]);
        let mut session = [0u8; 8];
        session.copy_from_slice(&key[28..36]);
        Self::new(u64::from_be_bytes(last_active), u64::from_be_bytes(session))
    }
}

/// One page of a space's sessions, most recently active first.
#[derive(Debug, Default, PartialEq)]
pub struct SessionPage {
    sessions: Vec<SessionListEntry>,
    next: Option<SessionCursor>,
    visited: usize,
}

impl SessionPage {
    /// The listed sessions, and the cursor to resume after when more follow.
    #[must_use]
    pub fn into_parts(self) -> (Vec<SessionListEntry>, Option<SessionCursor>) {
        (self.sessions, self.next)
    }

    /// Scope-index entries the page read, its look-ahead included.
    #[must_use]
    pub fn entries_visited(&self) -> usize {
        self.visited
    }
}

/// The page of one `(namespace, space)`'s sessions strictly below `after`
/// in scope-index order (`last_active` descending, then session id
/// descending), read by one reverse range scan over that scope's index. The
/// page visits at most `limit` index entries plus one look-ahead, and
/// carries the position of the last entry it listed when the look-ahead
/// finds another. A `limit` of 0 answers an empty page.
pub fn session_list(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    after: Option<SessionCursor>,
    limit: usize,
) -> Result<SessionPage, RegistryError> {
    let scope = rtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
    let sessions = rtxn.open_table(SESSIONS_TABLE)?;
    let (start, end) = session_scope_range_bounds(namespace_id, space_id);
    let upper = after.map_or(Bound::Included(end), |cursor| {
        Bound::Excluded(session_scope_key(
            namespace_id,
            space_id,
            cursor.last_active_unix_nanos,
            cursor.session_id,
        ))
    });
    let mut page = SessionPage::default();
    let mut last = None;
    for entry in scope.range((Bound::Included(start), upper))?.rev() {
        let (k, _) = entry?;
        page.visited += 1;
        if page.visited > limit {
            page.next = last;
            break;
        }
        let position = SessionCursor::of_scope_key(&k.value());
        last = Some(position);
        if let Some(g) = sessions.get(&session_key(namespace_id, space_id, position.session_id))? {
            page.sessions.push(SessionListEntry {
                session_id: position.session_id,
                meta: g.value(),
            });
        }
    }
    Ok(page)
}

/// Remove a drained generation session and its LIST index entry.
pub fn remove_drained_session(
    txn: &WriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
) -> Result<bool, SessionDeleteError> {
    if !crate::space_session_index::session_memories_first_n(txn, session, 1)?.is_empty() {
        return Err(SessionDeleteError::ActiveMemories);
    }
    let session_id = session.raw();
    let namespace = scope.namespace().raw();
    let space = <[u8; 16]>::from(scope.space());
    let last_active = {
        let sessions = txn.open_table(SESSIONS_TABLE)?;
        let value = sessions
            .get(session_key(namespace, space, session_id))?
            .map(|row| row.value().last_active_unix_nanos);
        value
    };
    if let Some(last_active) = last_active {
        remove_session_row(txn, namespace, space, session_id, last_active)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn remove_session_row(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
    last_active: u64,
) -> Result<(), RegistryError> {
    let key = session_key(namespace_id, space_id, session_id);
    {
        let mut sessions = wtxn.open_table(SESSIONS_TABLE)?;
        sessions.remove(&key)?;
        record_resident_cardinality(
            wtxn,
            RowScope::from_bytes(namespace_id, space_id),
            ResidentCardinality::Sessions(sessions.len()?),
        )?;
        let mut scope = wtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
        scope.remove(&session_scope_key(
            namespace_id,
            space_id,
            last_active,
            session_id,
        ))?;
    }
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let skey = space_key(namespace_id, space_id);
    if let Some(mut row) = spaces.get_mut(&skey)? {
        let mut sm = row.value();
        sm.session_count = sm.session_count.saturating_sub(1);
        row.insert(&sm)?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::reclaim_counts::{drop_session_memory, drop_space_memory};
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

    /// Every session `(namespace_id, space_id)` lists, in listing order.
    fn all_sessions(
        r: &ReadTransaction,
        namespace_id: u32,
        space: [u8; 16],
    ) -> Vec<SessionListEntry> {
        session_list(r, namespace_id, space, None, usize::MAX)
            .unwrap()
            .into_parts()
            .0
    }

    /// Seeds `count` sessions in `(3, space)`, session `n` last active at
    /// `n / 2` so pairs tie on `last_active`.
    fn seed_sessions(db: &MetadataDb, space: [u8; 16], count: u64) {
        let keys = InMemorySpaceKeys::new();
        let w = db.write_txn().unwrap();
        space_create(&w, &keys, 3, space, String::new(), 1, None).unwrap();
        for session in 1..=count {
            create_generation_session(
                &w,
                RowScope::from_bytes(3, space),
                session,
                session / 2,
                None,
            )
            .unwrap();
        }
        w.commit().unwrap();
    }

    /// Session ids of every page from the first, `limit` at a time, with
    /// each page's length.
    fn session_pages(r: &ReadTransaction, space: [u8; 16], limit: usize) -> (Vec<u64>, Vec<usize>) {
        let (mut ids, mut lengths, mut after) = (Vec::new(), Vec::new(), None);
        loop {
            let (rows, next) = session_list(r, 3, space, after, limit)
                .unwrap()
                .into_parts();
            lengths.push(rows.len());
            ids.extend(rows.iter().map(|row| row.session_id));
            match next {
                Some(cursor) => after = Some(SessionCursor::from_wire(&cursor.to_wire()).unwrap()),
                None => return (ids, lengths),
            }
        }
    }

    #[test]
    fn session_pages_cross_their_boundaries_without_gaps_or_duplicates() {
        let (_d, db) = db();
        let space = [0x11; 16];
        seed_sessions(&db, space, 7);
        seed_sessions(&db, [0x12; 16], 2);
        let r = db.read_txn().unwrap();

        let (ids, lengths) = session_pages(&r, space, 3);
        assert_eq!(
            lengths,
            [3, 3, 1],
            "the last page is short and ends the listing"
        );
        assert_eq!(
            ids,
            [7, 6, 5, 4, 3, 2, 1],
            "last_active descending, a tie by session id descending"
        );
        assert_eq!(
            ids,
            all_sessions(&r, 3, space)
                .iter()
                .map(|row| row.session_id)
                .collect::<Vec<_>>()
        );
        let (exact, lengths) = session_pages(&r, space, 7);
        assert_eq!(
            (exact, lengths),
            (ids, vec![7]),
            "an exact fit carries no cursor"
        );
        let (rows, next) = session_list(&r, 3, space, None, 0).unwrap().into_parts();
        assert!(rows.is_empty() && next.is_none());
    }

    #[test]
    fn a_session_page_visits_its_limit_and_one_more_at_any_size() {
        for count in [10, 1000] {
            let (_d, db) = db();
            let space = [0x11; 16];
            seed_sessions(&db, space, count);
            let r = db.read_txn().unwrap();
            let first = session_list(&r, 3, space, None, 3).unwrap();
            assert_eq!(first.entries_visited(), 4, "{count} sessions held");
            let (_, next) = first.into_parts();
            let middle = session_list(&r, 3, space, next, 3).unwrap();
            assert_eq!(middle.entries_visited(), 4, "{count} sessions held");
        }
    }

    #[test]
    fn a_session_cursor_is_sixteen_big_endian_bytes() {
        let cursor = SessionCursor::new(0x0102, 0x0304);
        let wire = cursor.to_wire();
        assert_eq!(wire.len(), SessionCursor::LEN);
        assert_eq!(&wire[..8], &0x0102_u64.to_be_bytes());
        assert_eq!(SessionCursor::from_wire(&wire), Some(cursor));
        for length in [0, 15, 17, 32] {
            assert_eq!(
                SessionCursor::from_wire(&vec![0; length]),
                None,
                "{length} bytes"
            );
        }
    }

    #[test]
    fn space_pages_cross_their_boundaries_without_gaps_or_duplicates() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let w = db.write_txn().unwrap();
        for byte in 1..=7u8 {
            space_create(&w, &keys, 3, [byte; 16], String::new(), 1, None).unwrap();
        }
        space_create(&w, &keys, 4, [9; 16], String::new(), 1, None).unwrap();
        w.commit().unwrap();
        let r = db.read_txn().unwrap();

        let (mut ids, mut lengths, mut after) = (Vec::new(), Vec::new(), None);
        loop {
            let (rows, next) = space_list(&r, 3, after, 3).unwrap().into_parts();
            lengths.push(rows.len());
            ids.extend(rows.iter().map(|row| row.space_id[0]));
            match next {
                Some(space) => after = Some(space),
                None => break,
            }
        }
        assert_eq!(lengths, [3, 3, 1]);
        assert_eq!(
            ids,
            [1, 2, 3, 4, 5, 6, 7],
            "another namespace's space is never listed"
        );
        let (rows, next) = space_list(&r, 3, None, 7).unwrap().into_parts();
        assert_eq!(
            (rows.len(), next),
            (7, None),
            "an exact fit carries no cursor"
        );
    }

    #[test]
    fn implicit_touch_creates_then_bumps() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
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
        assert_eq!(
            s.session_count, 1,
            "session 5; a sessionless write is no session"
        );
        let sessions = all_sessions(&r, 3, space);
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].session_id, 5);
        assert!(session_get(&r, 3, space, 0).unwrap().is_none());
        assert_eq!(
            r.open_table(SESSIONS_TABLE).unwrap().len().unwrap(),
            1,
            "the census counts session rows"
        );
    }

    #[test]
    fn restoring_a_sessionless_memory_writes_no_session_row() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 0, 100, true).unwrap();
        tombstone_space_memory(&w, 3, space).unwrap();
        tombstone_session_memory(&w, 3, space, 0).unwrap();
        restore_space_memory(&w, 3, space).unwrap();
        restore_session_memory(&w, 3, space, 0, 100).unwrap();
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert!(session_get(&r, 3, space, 0).unwrap().is_none());
        assert!(all_sessions(&r, 3, space).is_empty());
        assert_eq!(space_get(&r, 3, space).unwrap().unwrap().session_count, 0);
        assert_eq!(
            scope_bound(&r, 3, space, &[0]).unwrap(),
            ScopeBound::AtMost(NonZeroU64::new(1).unwrap()),
        );
    }

    #[test]
    fn scope_bound_absent_space_is_empty() {
        let (_d, db) = db();
        let r = db.read_txn().unwrap();
        assert_eq!(
            scope_bound(&r, 3, [0x11; 16], &[]).unwrap(),
            ScopeBound::Empty
        );
        assert_eq!(
            scope_bound(&r, 3, [0x11; 16], &[7]).unwrap(),
            ScopeBound::Empty
        );
    }

    #[test]
    fn scope_bound_unknown_session_is_empty() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        for session in [0, 7] {
            touch_on_write(&w, &keys, 3, space, "u:1", session, 100, true).unwrap();
        }
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert_eq!(scope_bound(&r, 3, space, &[99]).unwrap(), ScopeBound::Empty);
    }

    #[test]
    fn scope_bound_all_forgotten_space_is_empty() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        for session in [0, 7, 7] {
            touch_on_write(&w, &keys, 3, space, "u:1", session, 100, true).unwrap();
        }
        w.commit().unwrap();

        let w = db.statement_write_txn().unwrap();
        for session in [0, 7, 7] {
            tombstone_space_memory(&w, 3, space).unwrap();
            tombstone_session_memory(&w, 3, space, session).unwrap();
        }
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert_eq!(scope_bound(&r, 3, space, &[]).unwrap(), ScopeBound::Empty);
    }

    #[test]
    fn scope_bound_all_forgotten_session_is_empty() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        for session in [7, 7, 8] {
            touch_on_write(&w, &keys, 3, space, "u:1", session, 100, true).unwrap();
        }
        w.commit().unwrap();

        let w = db.statement_write_txn().unwrap();
        for _ in 0..2 {
            tombstone_space_memory(&w, 3, space).unwrap();
            tombstone_session_memory(&w, 3, space, 7).unwrap();
        }
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert_eq!(scope_bound(&r, 3, space, &[7]).unwrap(), ScopeBound::Empty);
        assert_eq!(
            scope_bound(&r, 3, space, &[]).unwrap(),
            ScopeBound::AtMost(NonZeroU64::new(1).unwrap())
        );
    }

    #[test]
    fn scope_bound_combines_distinct_sessions_and_caps_at_space_count() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        for session in [0, 7, 7, 8] {
            touch_on_write(&w, &keys, 3, space, "u:1", session, 100, true).unwrap();
        }
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        for (filter, expected) in [
            (&[][..], 4),
            (&[7, 7, 99][..], 2),
            (&[7, 8][..], 3),
            (&[0][..], 4),
            (&[8, 0][..], 4),
        ] {
            assert_eq!(
                scope_bound(&r, 3, space, filter).unwrap(),
                ScopeBound::AtMost(NonZeroU64::new(expected).unwrap()),
            );
        }
        drop(r);

        let w = db.statement_write_txn().unwrap();
        {
            let mut sessions = w.open_table(SESSIONS_TABLE).unwrap();
            let key = session_key(3, space, 7);
            let mut row = sessions.get(&key).unwrap().unwrap().value();
            row.memory_count = 99;
            sessions.insert(&key, &row).unwrap();
        }
        w.commit().unwrap();
        let r = db.read_txn().unwrap();
        assert_eq!(
            scope_bound(&r, 3, space, &[7]).unwrap(),
            scope_bound(&r, 3, space, &[]).unwrap()
        );
    }

    #[test]
    fn session_count_tracks_forget_restore_reclaim() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        for session in [7, 7, 7, 8] {
            touch_on_write(&w, &keys, 3, space, "u:1", session, 100, true).unwrap();
        }
        w.commit().unwrap();

        let check = |session_live| {
            let r = db.read_txn().unwrap();
            assert_eq!(
                session_get(&r, 3, space, 7).unwrap().unwrap().memory_count,
                session_live
            );
            assert_eq!(
                scope_bound(&r, 3, space, &[7]).unwrap(),
                NonZeroU64::new(u64::from(session_live))
                    .map_or(ScopeBound::Empty, ScopeBound::AtMost),
            );
        };
        check(3);

        let w = db.statement_write_txn().unwrap();
        for _ in 0..3 {
            tombstone_space_memory(&w, 3, space).unwrap();
            tombstone_session_memory(&w, 3, space, 7).unwrap();
        }
        w.commit().unwrap();
        check(0);

        let w = db.statement_write_txn().unwrap();
        tombstone_space_memory(&w, 3, space).unwrap();
        tombstone_session_memory(&w, 3, space, 8).unwrap();
        w.commit().unwrap();
        let r = db.read_txn().unwrap();
        assert_eq!(scope_bound(&r, 3, space, &[]).unwrap(), ScopeBound::Empty);
        drop(r);

        let w = db.statement_write_txn().unwrap();
        restore_space_memory(&w, 3, space).unwrap();
        restore_session_memory(&w, 3, space, 7, 1).unwrap();
        w.commit().unwrap();
        check(1);

        let w = db.statement_write_txn().unwrap();
        drop_space_memory(&w, 3, space, false).unwrap();
        drop_session_memory(&w, 3, space, 7, false).unwrap();
        w.commit().unwrap();
        check(1);
    }

    #[test]
    fn restore_after_session_delete_recreates_the_row() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        for at in [100, 200] {
            touch_on_write(&w, &keys, 3, space, "u:1", 7, at, true).unwrap();
        }
        for _ in 0..2 {
            tombstone_space_memory(&w, 3, space).unwrap();
            tombstone_session_memory(&w, 3, space, 7).unwrap();
        }
        assert!(remove_drained_session(
            &w,
            RowScope::from_bytes(3, space),
            brain_core::SessionId(7)
        )
        .unwrap());
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert!(session_get(&r, 3, space, 7).unwrap().is_none());
        assert_eq!(space_get(&r, 3, space).unwrap().unwrap().session_count, 0);

        let w = db.statement_write_txn().unwrap();
        restore_space_memory(&w, 3, space).unwrap();
        restore_session_memory(&w, 3, space, 7, 100).unwrap();
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        let session = session_get(&r, 3, space, 7).unwrap().unwrap();
        assert_eq!(session.memory_count, 1);
        assert_eq!(session.created_at_unix_nanos, 100);
        let listed = all_sessions(&r, 3, space);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].session_id, 7);
        assert_eq!(listed[0].meta, session);
        assert_eq!(
            scope_bound(&r, 3, space, &[7]).unwrap(),
            ScopeBound::AtMost(NonZeroU64::new(1).unwrap()),
        );
        assert_eq!(space_get(&r, 3, space).unwrap().unwrap().session_count, 1);
    }

    #[test]
    fn session_delete_keeps_a_row_with_live_memories() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 7, 100, true).unwrap();
        let scope = RowScope::from_bytes(3, space);
        let memory = brain_core::MemoryId::pack(3, 1, 1);
        crate::test_support::write_memory(&w, scope, memory).unwrap();
        {
            let mut rows = w.open_table(crate::tables::memory::MEMORIES_TABLE).unwrap();
            let mut slot = rows.get_mut(memory.to_be_bytes()).unwrap().unwrap();
            let mut row = slot.value();
            row.session_id = 7;
            slot.insert(&row).unwrap();
        }
        crate::space_session_index::refile_session_memory(&w, memory).unwrap();
        assert!(matches!(
            remove_drained_session(&w, scope, brain_core::SessionId(7)),
            Err(SessionDeleteError::ActiveMemories)
        ));
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        assert_eq!(
            session_get(&r, 3, space, 7).unwrap().unwrap().memory_count,
            1
        );
        assert_eq!(
            scope_bound(&r, 3, space, &[7]).unwrap(),
            ScopeBound::AtMost(NonZeroU64::new(1).unwrap()),
        );
    }

    proptest::proptest! {
        #[test]
        fn scope_bound_never_below_live(
            steps in proptest::collection::vec((0usize..9, 0u8..5), 1..50),
            filter in proptest::collection::vec(0u64..4, 0..6),
        ) {
            #[derive(Clone, Copy)]
            enum RowState { Absent, Live, Tombstoned }

            let (_d, db) = db();
            let keys = InMemorySpaceKeys::new();
            let space = [0x11; 16];
            let mut rows = [RowState::Absent; 9];
            let mut created_at = [0; 9];
            for (step, (slot, operation)) in steps.into_iter().enumerate() {
                let session = (slot % 3) as u64;
                let w = db.statement_write_txn().unwrap();
                rows[slot] = match (rows[slot], operation) {
                    (RowState::Absent, 0) => {
                        touch_on_write(&w, &keys, 3, space, "u:1", session, step as u64, true)
                            .unwrap();
                        created_at[slot] = step as u64;
                        RowState::Live
                    }
                    (RowState::Live, 1) => {
                        tombstone_space_memory(&w, 3, space).unwrap();
                        tombstone_session_memory(&w, 3, space, session).unwrap();
                        RowState::Tombstoned
                    }
                    (RowState::Tombstoned, 2) => {
                        restore_space_memory(&w, 3, space).unwrap();
                        restore_session_memory(&w, 3, space, session, created_at[slot]).unwrap();
                        RowState::Live
                    }
                    (RowState::Tombstoned, 3) => {
                        drop_space_memory(&w, 3, space, false).unwrap();
                        drop_session_memory(&w, 3, space, session, false).unwrap();
                        RowState::Absent
                    }
                    (state, _) => state,
                };
                if operation == 4 {
                    for state in rows.iter_mut().skip(session as usize).step_by(3) {
                        if matches!(state, RowState::Live) {
                            tombstone_space_memory(&w, 3, space).unwrap();
                            tombstone_session_memory(&w, 3, space, session).unwrap();
                            *state = RowState::Tombstoned;
                        }
                    }
                    remove_drained_session(&w, RowScope::from_bytes(3, space), brain_core::SessionId(session)).unwrap();
                }
                w.commit().unwrap();

                let r = db.read_txn().unwrap();
                for filter in [&[][..], &[0], &[1], &[2], filter.as_slice()] {
                    // Sessionless rows have no per-session count: a filter
                    // naming no session is bounded by the whole space.
                    let whole_space = filter.is_empty() || filter.contains(&0);
                    let live = rows.iter().enumerate().filter(|(slot, state)| {
                        matches!(state, RowState::Live)
                            && (whole_space || filter.contains(&((*slot % 3) as u64)))
                    }).count() as u64;
                    let bound = scope_bound(&r, 3, space, filter).unwrap();
                    proptest::prop_assert_eq!(
                        bound,
                        NonZeroU64::new(live).map_or(ScopeBound::Empty, ScopeBound::AtMost),
                    );
                }
            }
        }
    }

    #[test]
    fn reclaimed_tombstone_decrements_only_its_space_count_and_saturates() {
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x11; 16];
        let w = db.statement_write_txn().unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 0, 100, true).unwrap();
        touch_on_write(&w, &keys, 3, space, "u:1", 0, 200, true).unwrap();
        touch_on_write(&w, &keys, 4, space, "u:1", 0, 300, true).unwrap();
        touch_on_write(&w, &keys, 3, [0x22; 16], "u:2", 0, 300, true).unwrap();
        tombstone_space_memory(&w, 3, space).unwrap();
        drop_space_memory(&w, 3, space, false).unwrap();
        w.commit().unwrap();

        let r = db.read_txn().unwrap();
        let s = space_get(&r, 3, space).unwrap().unwrap();
        assert_eq!(s.memory_count, 1);
        assert_eq!(s.tombstone_count, 0);
        assert_eq!(s.rows_scanned(), 1);
        assert_eq!(s.session_count, 0);
        assert_eq!(s.created_at_unix_nanos, 100);
        assert_eq!(s.last_active_unix_nanos, 200);
        assert_eq!(space_get(&r, 4, space).unwrap().unwrap().memory_count, 1);
        assert_eq!(
            space_get(&r, 3, [0x22; 16]).unwrap().unwrap().memory_count,
            1
        );
        drop(r);

        let w = db.statement_write_txn().unwrap();
        for _ in 0..3 {
            drop_space_memory(&w, 3, space, false).unwrap();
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
        let w = db.statement_write_txn().unwrap();
        tombstone_space_memory(&w, 3, space).unwrap();
        restore_space_memory(&w, 3, space).unwrap();
        drop_space_memory(&w, 3, space, false).unwrap();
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
        let w = db.statement_write_txn().unwrap();
        let (_m, created) = space_create(&w, &keys, 1, space, "u:22".into(), 10, None).unwrap();
        assert!(created);
        let (_m, created2) = space_create(&w, &keys, 1, space, "u:22".into(), 20, None).unwrap();
        assert!(!created2, "second create returns existing");
        create_generation_session(&w, RowScope::from_bytes(1, space), 7, 30, Some("t".into()))
            .unwrap();
        w.commit().unwrap();

        let w = db.statement_write_txn().unwrap();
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
        assert!(all_sessions(&r, 1, space).is_empty());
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

        let w = db.statement_write_txn().unwrap();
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
    fn a_second_create_of_one_space_does_not_mint_a_second_key() {
        // A second key for a live space would orphan every payload
        // written under the first.
        let (_d, db) = db();
        let keys = InMemorySpaceKeys::new();
        let space = [0x77; 16];
        let w = db.statement_write_txn().unwrap();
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

        let w = db.statement_write_txn().unwrap();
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

        let w = db.statement_write_txn().unwrap();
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
            session_get(&r, 11, space, 6).unwrap().is_none(),
            "a refused first write committed its session row"
        );
        assert!(
            all_sessions(&r, 11, space).is_empty(),
            "a refused write left a row in the session scope index"
        );
    }

    #[test]
    fn a_metadata_db_with_no_keystore_attached_refuses_every_mint() {
        // The fail-closed default: a store nobody handed a keystore to
        // provisions no space at all, rather than provisioning one that
        // the entity graph will later refuse to serve.
        let (_d, db) = db();
        let w = db.statement_write_txn().unwrap();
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

            fn space_key_retired(
                &self,
                namespace: &str,
                space: &str,
            ) -> Result<bool, SpaceKeyError> {
                self.inner.space_key_retired(namespace, space)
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

        let w = db.statement_write_txn().unwrap();
        space_create(&w, &probe, 9, space, "u:aa".into(), 10, None).unwrap();
        w.commit().unwrap();
        let (ns, space_name) = names(9, space);
        assert!(probe.holds_space_key(&ns, &space_name));

        let w = db.statement_write_txn().unwrap();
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
        let w = db.statement_write_txn().unwrap();
        space_create(&w, &keys, 10, space, "u:bb".into(), 10, None).unwrap();
        w.commit().unwrap();

        let w = db.statement_write_txn().unwrap();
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
        let w = db.statement_write_txn().unwrap();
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
