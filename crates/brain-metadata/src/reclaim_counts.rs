//! The registry counts a reclaimed memory row stops contributing to.

use redb::WriteTransaction;

use crate::registry::{tombstone_session_memory, RegistryError};
use crate::tables::space::{space_key, SPACES_TABLE};

/// Remove a dropped row's contribution to the session's live count.
pub fn drop_session_memory(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    session_id: u64,
    was_active: bool,
) -> Result<(), RegistryError> {
    if was_active {
        tombstone_session_memory(wtxn, namespace_id, space_id, session_id)?;
    }
    Ok(())
}

/// Decrement the owning space's live or tombstone count after reclamation removes a row.
/// An absent space stays absent, and a count already at zero stays at zero.
pub fn drop_space_memory(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    was_active: bool,
) -> Result<(), RegistryError> {
    let key = space_key(namespace_id, space_id);
    let mut spaces = wtxn.open_table(SPACES_TABLE)?;
    let Some(mut row) = spaces.get_mut(&key)? else {
        return Ok(());
    };
    let mut m = row.value();
    if was_active {
        m.memory_count = m.memory_count.saturating_sub(1);
    } else {
        m.tombstone_count = m.tombstone_count.saturating_sub(1);
    }
    row.insert(&m)?;
    Ok(())
}
