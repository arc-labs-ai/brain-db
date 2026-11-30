//! Apply functions for the space/session registry phases.
//!
//! Each mutates the registry tables under the write's `(namespace, space)`
//! scope by delegating to the idempotent `brain_metadata::registry` helpers —
//! the same helpers WAL recovery replays, so live apply and replay converge.

use redb::WriteTransaction;

use super::ApplyError;
use crate::write::{Phase, PhaseAck, Write};

fn scope_bytes(write: &Write) -> (u32, [u8; 16]) {
    (write.namespace.raw(), write.space_id.into())
}

/// Apply [`Phase::SpaceCreate`].
pub fn apply_space_create(
    wtxn: &WriteTransaction,
    space_keys: &dyn brain_metadata::registry::keys::SpaceKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::SpaceCreate {
        created_at_unix_nanos,
        space_string,
        metadata,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected SpaceCreate"));
    };
    let (ns, space) = scope_bytes(write);
    let (_, created) = brain_metadata::space_create(
        wtxn,
        space_keys,
        ns,
        space,
        space_string.clone(),
        *created_at_unix_nanos,
        metadata.clone(),
    )
    .map_err(|e| ApplyError::Metadata(format!("space_create: {e}")))?;
    Ok(PhaseAck::SpaceCreated { created })
}

/// Apply [`Phase::SpaceDelete`] — physically erases the caller's complete
/// space-owned metadata graph and registry rows.
/// `space_keys` is the store's own key source. `space_purge` destroys the
/// space key before it releases a single row, so a purge handed anything but
/// the real keystore would release the directory while the key that decrypts
/// every backup of it lived on — strictly weaker than the key destruction a
/// purge is offered as an alternative to. The instant is the write's own,
/// because the destruction is a record in the signed destruction log and a
/// zero would file a real destruction at the epoch.
///
/// `aids` is the store's retrieval-aid cache (§2's `aids.cache`). The purge
/// drops it first, before anything is released: the aid vectors are plaintext
/// and the space key is already gone by then, so an aid left behind would be
/// readable content under a destroyed key. `None` is a cold cache and there
/// is nothing to reach.
pub fn apply_space_delete(
    wtxn: &WriteTransaction,
    ns_txn: &super::NamespaceTxn<'_>,
    aids: Option<&brain_metadata::AidsCache>,
    space_keys: &dyn brain_metadata::registry::keys::SpaceKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::SpaceDelete { at_unix_nanos } = phase else {
        return Err(ApplyError::PhaseMisShape("expected SpaceDelete"));
    };
    let (ns, space) = scope_bytes(write);
    // ponytail: the registry half commits in `ns.meta` before the rows half
    // commits here, so a crash between them leaves rows no registry row
    // names; Step 5's delete-by-directory (`.trash`) removes that window.
    let report = ns_txn.write(|registry| {
        brain_metadata::space_purge_in(
            wtxn,
            registry,
            aids,
            space_keys,
            ns,
            space,
            at_unix_nanos / 1_000_000,
        )
        .map_err(|e| ApplyError::Metadata(format!("space_delete: {e}")))
    })?;
    Ok(PhaseAck::SpaceDeleted {
        existed: report.existed,
        memories_purged: report.memories,
    })
}

/// Apply [`Phase::SessionCreate`].
pub fn apply_session_create(
    wtxn: &WriteTransaction,
    ns_txn: &super::NamespaceTxn<'_>,
    space_keys: &dyn brain_metadata::registry::keys::SpaceKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::SessionCreate {
        session_id,
        title,
        created_at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected SessionCreate"));
    };
    let (ns, space) = scope_bytes(write);
    let (_, created) = ns_txn.write(|registry| {
        brain_metadata::session_create_in(
            wtxn,
            registry,
            space_keys,
            ns,
            space,
            session_id.raw(),
            *created_at_unix_nanos,
            title.clone(),
        )
        .map_err(|e| ApplyError::Metadata(format!("session_create: {e}")))
    })?;
    Ok(PhaseAck::SessionCreated { created })
}

/// Apply [`Phase::SessionDelete`] — removes the registry row. The memory
/// cascade is the handler's job.
pub fn apply_session_delete(
    wtxn: &WriteTransaction,
    ns_txn: &super::NamespaceTxn<'_>,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::SessionDelete { session_id, .. } = phase else {
        return Err(ApplyError::PhaseMisShape("expected SessionDelete"));
    };
    let (ns, space) = scope_bytes(write);
    let existed = ns_txn.write(|registry| {
        brain_metadata::session_delete_registry_in(wtxn, registry, ns, space, session_id.raw())
            .map_err(|e| ApplyError::Metadata(format!("session_delete: {e}")))
    })?;
    Ok(PhaseAck::SessionDeleted { existed })
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::apply::dispatch;
    use crate::write::{PhaseAck, Write, WriteId};
    use brain_core::{NamespaceId, SessionId, SpaceId};
    use brain_metadata::MetadataDb;

    fn write_for(phase: Phase, space: SpaceId, ns: NamespaceId) -> Write {
        Write::single(WriteId::new(), space, phase).with_namespace(ns)
    }

    fn apply(db: &MetadataDb, phase: Phase, space: SpaceId, ns: NamespaceId) -> PhaseAck {
        let w = write_for(phase.clone(), space, ns);
        let wtxn = db.write_txn().unwrap();
        let ack = dispatch(
            &wtxn,
            db,
            &crate::apply::NamespaceTxn::same(&wtxn),
            &phase,
            &w,
        )
        .unwrap();
        wtxn.commit().unwrap();
        ack
    }

    /// Full create → list → delete round-trip through the Phase/apply layer
    /// for both the space and session registries.
    #[test]
    fn space_and_session_create_list_delete_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        // A keyless store mints no space key, so `space_create` refuses and
        // the round trip never reaches the rows under test.
        let mut db = MetadataDb::open(dir.path().join("m.redb")).unwrap();
        db.set_space_keys(std::sync::Arc::new(
            brain_metadata::registry::keys::InMemorySpaceKeys::new(),
        ));
        db.set_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
        let db = db;
        let ns = NamespaceId::from(3);
        let space = SpaceId::from([0x9A; 16]);

        // SPACE_CREATE (idempotent).
        assert!(matches!(
            apply(
                &db,
                Phase::SpaceCreate {
                    created_at_unix_nanos: 100,
                    space_string: "u:9a".into(),
                    metadata: None
                },
                space,
                ns
            ),
            PhaseAck::SpaceCreated { created: true }
        ));
        assert!(matches!(
            apply(
                &db,
                Phase::SpaceCreate {
                    created_at_unix_nanos: 200,
                    space_string: "u:9a".into(),
                    metadata: None
                },
                space,
                ns
            ),
            PhaseAck::SpaceCreated { created: false }
        ));
        // SPACE_LIST sees exactly this namespace's space.
        {
            let r = db.read_txn().unwrap();
            let spaces = brain_metadata::space_list(&r, ns.raw(), 0).unwrap();
            assert_eq!(spaces.len(), 1);
            assert_eq!(spaces[0].space_id, <[u8; 16]>::from(space));
        }

        // SESSION_CREATE + SESSION_LIST.
        apply(
            &db,
            Phase::SessionCreate {
                session_id: SessionId(7),
                title: Some("alpha".into()),
                created_at_unix_nanos: 300,
            },
            space,
            ns,
        );
        {
            let r = db.read_txn().unwrap();
            let sessions = brain_metadata::session_list(&r, ns.raw(), space.into(), 0).unwrap();
            assert_eq!(sessions.len(), 1);
            assert_eq!(sessions[0].session_id, 7);
        }

        // SESSION_DELETE removes the registry row.
        assert!(matches!(
            apply(
                &db,
                Phase::SessionDelete {
                    session_id: SessionId(7),
                    hard: false,
                    at_unix_nanos: 400
                },
                space,
                ns
            ),
            PhaseAck::SessionDeleted { existed: true }
        ));
        {
            let r = db.read_txn().unwrap();
            assert!(brain_metadata::session_list(&r, ns.raw(), space.into(), 0)
                .unwrap()
                .is_empty());
        }

        // SPACE_DELETE removes the space registry row.
        assert!(matches!(
            apply(&db, Phase::SpaceDelete { at_unix_nanos: 500 }, space, ns),
            PhaseAck::SpaceDeleted { existed: true, .. }
        ));
        {
            let r = db.read_txn().unwrap();
            assert!(brain_metadata::space_list(&r, ns.raw(), 0)
                .unwrap()
                .is_empty());
        }
    }
}
