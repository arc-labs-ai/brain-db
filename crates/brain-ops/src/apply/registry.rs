//! Apply functions for the space/session registry phases.
//!
//! Each mutates the registry tables under the write's `(namespace, space)`
//! scope by delegating to the idempotent `brain_metadata::registry` helpers —
//! the same helpers WAL recovery replays, so live apply and replay converge.

use brain_metadata::{RegistryError, SpacePurgeError};
use brain_planner::executor::writer::WriteRefusal;
use redb::WriteTransaction;

use super::ApplyError;
use crate::write::{Phase, PhaseAck, Write};

fn registry_err(op: &'static str, e: RegistryError) -> ApplyError {
    match e {
        RegistryError::SpaceKey(_) if e.space_key_destroyed() => ApplyError::Refused(
            WriteRefusal::StateConflict("space name was deleted and cannot be re-created".into()),
        ),
        RegistryError::Storage(_) | RegistryError::Table(_) | RegistryError::SpaceKey(_) => {
            metadata_fault(op, e)
        }
    }
}

fn metadata_fault(op: &'static str, e: impl std::fmt::Display) -> ApplyError {
    ApplyError::Metadata(format!("{op}: {e}"))
}

fn space_purge_err(e: SpacePurgeError) -> ApplyError {
    match e {
        SpacePurgeError::SpaceKey(cause) => registry_err("space_delete", cause.into()),
        SpacePurgeError::Credentials(_)
        | SpacePurgeError::Residency(_)
        | SpacePurgeError::Storage(_)
        | SpacePurgeError::Table(_)
        | SpacePurgeError::Stats(_)
        | SpacePurgeError::VectorPointer(_)
        | SpacePurgeError::Hype(_)
        | SpacePurgeError::StatementQuestion(_)
        | SpacePurgeError::Aids(_)
        | SpacePurgeError::Namespace(_)
        | SpacePurgeError::MergeProposal(_) => metadata_fault("space_delete", e),
    }
}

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
    .map_err(|e| registry_err("space_create", e))?;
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
    aids: Option<&brain_metadata::AidsCache>,
    space_keys: &dyn brain_metadata::registry::keys::SpaceKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::SpaceDelete { at_unix_nanos } = phase else {
        return Err(ApplyError::PhaseMisShape("expected SpaceDelete"));
    };
    let (ns, space) = scope_bytes(write);
    let report = brain_metadata::space_delete_registry(
        wtxn,
        aids,
        space_keys,
        // The apply path holds a shared handle to the credential store, not
        // the exclusive one an erase needs, so this purge reaches no provider
        // override. The space's own overrides stay readable until a caller
        // holding that store removes them.
        None,
        ns,
        space,
        at_unix_nanos / 1_000_000,
    )
    .map_err(space_purge_err)?;
    if !report.credentials_purged {
        tracing::warn!(
            target: "brain_ops::apply",
            namespace_id = ns,
            "space delete erased no provider override: the apply path reaches no credential store",
        );
    }
    Ok(PhaseAck::SpaceDeleted {
        existed: report.existed,
        memories_purged: report.memories,
    })
}

/// Apply [`Phase::SessionCreate`].
pub fn apply_session_create(
    wtxn: &WriteTransaction,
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
    let (_, created) = brain_metadata::session_create(
        wtxn,
        space_keys,
        ns,
        space,
        session_id.raw(),
        *created_at_unix_nanos,
        title.clone(),
    )
    .map_err(|e| registry_err("session_create", e))?;
    Ok(PhaseAck::SessionCreated { created })
}

/// Apply [`Phase::SessionDelete`] — removes the registry row. The memory
/// cascade is the handler's job.
pub fn apply_session_delete(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::SessionDelete { session_id, .. } = phase else {
        return Err(ApplyError::PhaseMisShape("expected SessionDelete"));
    };
    let (ns, space) = scope_bytes(write);
    let existed = brain_metadata::session_delete_registry(wtxn, ns, space, session_id.raw())
        .map_err(|e| registry_err("session_delete", e))?;
    Ok(PhaseAck::SessionDeleted { existed })
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::apply::dispatch;
    use crate::write::{PhaseAck, Write, WriteId};
    use brain_core::{NamespaceId, SessionId, SpaceId};
    use brain_crypto::{KeyId, KeystoreError};
    use brain_metadata::{MetadataDb, SpaceKeyError};

    #[test]
    fn destroyed_space_key_is_a_state_conflict_without_key_details() {
        let error = registry_err(
            "space_create",
            SpaceKeyError::Keystore(KeystoreError::SpaceKeyDestroyed {
                key_id: KeyId::space_key("3", "deleted"),
                seq: 17,
            })
            .into(),
        );
        assert!(matches!(
            error,
            ApplyError::Refused(WriteRefusal::StateConflict(_))
        ));
        assert_eq!(
            error.to_string(),
            "space name was deleted and cannot be re-created"
        );
    }

    #[test]
    fn missing_key_material_remains_a_metadata_error() {
        let cause = SpaceKeyError::NoKeyMaterial;
        let expected = format!("session_create: space key: {cause}");
        assert!(matches!(
            registry_err("session_create", cause.into()),
            ApplyError::Metadata(detail) if detail == expected
        ));
    }

    #[test]
    fn registry_storage_fault_remains_a_metadata_error() {
        let cause = RegistryError::from(redb::StorageError::Corrupted("bad registry page".into()));
        let expected = format!("session_delete: {cause}");
        assert!(matches!(
            registry_err("session_delete", cause),
            ApplyError::Metadata(detail) if detail == expected
        ));
    }

    fn write_for(phase: Phase, space: SpaceId, ns: NamespaceId) -> Write {
        Write::single(WriteId::new(), space, phase).with_namespace(ns)
    }

    fn apply(db: &MetadataDb, phase: Phase, space: SpaceId, ns: NamespaceId) -> PhaseAck {
        let w = write_for(phase.clone(), space, ns);
        let wtxn = db.write_txn().unwrap();
        let ack = dispatch(&wtxn, db, &phase, &w).unwrap();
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
