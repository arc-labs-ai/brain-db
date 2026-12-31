use brain_core::{
    EntityId, MemoryId, Statement, StatementId, StatementObject, StatementValue, SubjectRef,
};
use brain_metadata::entity::ops::{
    entity_get, entity_identity_get, entity_mention_views, entity_mentions_for_session,
    rendered_name_from, MentionResidency,
};
use brain_metadata::statement::statement_get;
use brain_metadata::tables::statement::{OpenStatementRows, STATEMENTS_BY_EVIDENCE_TABLE};
use brain_metadata::{EntityKeys, RowScope};
use redb::ReadableTable;

use crate::plan::common::SessionScope;

use super::reasoning_read::{read_error, ReasoningContext};
use super::ExecError;

pub fn statement_allowed(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    id: StatementId,
    sessions: Option<&SessionScope>,
) -> bool {
    let Some(sessions) = sessions else {
        return true;
    };
    let Ok(table) = rtxn.open_statement_rows() else {
        return false;
    };
    let Ok(Some(row)) = table.get(id.to_bytes()) else {
        return false;
    };
    let row = row.value();
    row.namespace_id == scope.namespace_id
        && row.space_id_bytes == scope.space_id_bytes
        && sessions.contains(row.session_id.into())
}

/// Visit admitted, non-tombstoned statements in evidence index order.
pub fn visit_statements_for_memory(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    sessions: Option<&SessionScope>,
    visit: impl FnMut(Statement),
) {
    if let Err(error) = visit_statements_checked(rtxn, scope, memory, sessions, None, visit) {
        tracing::debug!(%error, "statement evidence unavailable");
    }
}

pub fn visit_statements_checked(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    sessions: Option<&SessionScope>,
    ctx: Option<&dyn ReasoningContext>,
    mut visit: impl FnMut(Statement),
) -> Result<(), ExecError> {
    let table = match rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(()),
        Err(error) => return Err(read_error(error)),
    };
    let mid = memory.to_be_bytes();
    let lo = (scope.namespace_id, scope.space_id_bytes, mid, [0u8; 16]);
    let hi = (scope.namespace_id, scope.space_id_bytes, mid, [0xFFu8; 16]);
    for entry in table.range(lo..=hi).map_err(read_error)? {
        if let Some(ctx) = ctx {
            ctx.admit_edge()?;
        }
        let (key, _) = entry.map_err(read_error)?;
        let (_, _, _, sid) = key.value();
        if let Some(stmt) = statement_get(rtxn, StatementId::from_bytes(sid)).map_err(read_error)? {
            if !stmt.tombstoned && statement_allowed(rtxn, scope, stmt.id, sessions) {
                visit(stmt);
            }
        }
    }
    Ok(())
}

fn render_entity(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
    sessions: Option<&SessionScope>,
) -> Option<String> {
    let Some(sessions) = sessions else {
        return entity_get(rtxn, keys, id)
            .ok()
            .flatten()
            .and_then(|entity| entity.canonical_name);
    };
    let identity = entity_identity_get(rtxn, id).ok()??;
    let mut mentions = Vec::new();
    if sessions.0.is_empty() {
        mentions = entity_mention_views(rtxn, keys, id).ok()?;
    } else {
        for session in &sessions.0 {
            mentions.extend(
                entity_mentions_for_session(rtxn, keys, identity.scope(), id, *session).ok()?,
            );
        }
    }
    rendered_name_from(identity.scope(), keys, &mentions, MentionResidency::Live)
        .map(|name| name.canonical_name)
}

pub fn render_subject(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    subject: &SubjectRef,
    sessions: Option<&SessionScope>,
) -> Option<String> {
    match subject {
        SubjectRef::Entity(id) => render_entity(rtxn, keys, *id, sessions),
        SubjectRef::Memory(_) | SubjectRef::Pending(_) | SubjectRef::Literal(_) => None,
    }
}

pub fn render_object(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    object: &StatementObject,
    sessions: Option<&SessionScope>,
) -> Option<String> {
    match object {
        StatementObject::Entity(id) => render_entity(rtxn, keys, *id, sessions),
        StatementObject::Value(value) => Some(render_value(value)),
        StatementObject::Memory(mid) => Some(format!("memory:{:x?}", mid.to_be_bytes())),
        StatementObject::Statement(sid) => Some(format!("statement:{:x?}", sid.to_bytes())),
    }
}

fn render_value(value: &StatementValue) -> String {
    match value {
        StatementValue::Text(s) => s.clone(),
        StatementValue::Integer(n) => n.to_string(),
        StatementValue::Float(f) => f.to_string(),
        StatementValue::Bool(b) => b.to_string(),
        StatementValue::UnixNanos(t) => t.to_string(),
        StatementValue::Blob(b) => format!("<{} bytes>", b.len()),
        StatementValue::Time(time) => time.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::common::SessionScope;

    use brain_core::{EntityId, MemoryId, NamespaceId, SessionId, SpaceId};
    use brain_metadata::entity::ops::{entity_mention_record, entity_put, MentionWrite};
    use brain_metadata::entity::types::entity_type_intern;
    use brain_metadata::tables::entity_mention::fixture_entity_keys;
    use brain_metadata::{MetadataDb, TypeScope};
    use std::sync::Arc;

    #[test]
    fn evidence_mentions_require_a_live_citation_in_the_requested_session() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .expect("metadata")
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::from([7; 16]));
        let keys = db.entity_keys(scope).expect("entity keys");
        let keys = &*keys;
        let entity = EntityId::new();
        let wtxn = db.write_txn().expect("write txn");
        let entity_type = entity_type_intern(
            &wtxn,
            TypeScope::base(NamespaceId::SYSTEM.raw()),
            "fixture:Person",
            Vec::new(),
            0,
        )
        .expect("entity type");
        entity_put(
            &wtxn,
            keys,
            scope,
            entity,
            entity_type,
            &MentionWrite::named(
                brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                SessionId(7),
                MemoryId::from_raw(701),
                1,
                "Acme",
            ),
        )
        .expect("first spelling");
        entity_mention_record(
            &wtxn,
            keys,
            entity,
            &MentionWrite::named(
                brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                SessionId(8),
                MemoryId::from_raw(801),
                2,
                "Acme Corporation",
            ),
        )
        .expect("second session spelling");
        wtxn.commit().expect("commit");

        let rtxn = db.read_txn().expect("read txn");
        let keys = db.entity_keys(scope).expect("entity keys");
        let keys = &*keys;
        assert_eq!(
            render_subject(
                &rtxn,
                keys,
                &SubjectRef::Entity(entity),
                Some(&SessionScope(vec![SessionId(7)])),
            )
            .as_deref(),
            Some("Acme")
        );
        assert_eq!(
            render_subject(
                &rtxn,
                keys,
                &SubjectRef::Entity(entity),
                Some(&SessionScope(vec![SessionId(8)])),
            )
            .as_deref(),
            Some("Acme Corporation")
        );
        assert!(render_subject(
            &rtxn,
            keys,
            &SubjectRef::Entity(entity),
            Some(&SessionScope(vec![SessionId(99)])),
        )
        .is_none());
    }
}
