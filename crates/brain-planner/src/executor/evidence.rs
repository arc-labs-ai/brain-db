use brain_core::{
    EntityId, MemoryId, Statement, StatementId, StatementObject, StatementValue, SubjectRef,
};
use brain_metadata::entity::ops::{
    entity_get, entity_identity_get, entity_mentions, rendered_name_from, MentionResidency,
};
use brain_metadata::statement::statement_get;
use brain_metadata::tables::statement::{STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_TABLE};
use brain_metadata::{EntityKeys, RowScope};
use redb::ReadableTable;

use crate::plan::common::SessionScope;

pub fn statement_allowed(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    id: StatementId,
    sessions: Option<&SessionScope>,
) -> bool {
    let Some(sessions) = sessions else {
        return true;
    };
    let Ok(table) = rtxn.open_table(STATEMENTS_TABLE) else {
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
    mut visit: impl FnMut(Statement),
) {
    let Ok(table) = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) else {
        return;
    };
    let mid = memory.to_be_bytes();
    let lo = (scope.namespace_id, scope.space_id_bytes, mid, [0u8; 16]);
    let hi = (scope.namespace_id, scope.space_id_bytes, mid, [0xFFu8; 16]);
    let Ok(range) = table.range(lo..=hi) else {
        return;
    };
    for entry in range {
        let Ok((key, _)) = entry else { continue };
        let (_, _, _, sid) = key.value();
        if let Ok(Some(stmt)) = statement_get(rtxn, StatementId::from_bytes(sid)) {
            if !stmt.tombstoned && statement_allowed(rtxn, scope, stmt.id, sessions) {
                visit(stmt);
            }
        }
    }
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
    let mentions: Vec<_> = entity_mentions(rtxn, id)
        .ok()?
        .into_iter()
        .filter(|mention| sessions.contains(mention.session_id.into()))
        .collect();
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
        SubjectRef::Memory(_) | SubjectRef::Pending(_) => None,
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
    }
}
