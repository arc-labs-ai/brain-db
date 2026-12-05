//! Canonical Statement HNSW embedding text.
//!
//! This is the single definition of the Statement HNSW's embed input: both the
//! embed worker and the snapshot source digest render through it, so a snapshot
//! is validated against the same text that produced its vectors.

use brain_core::{Statement, StatementObject, StatementValue, SubjectRef};

use crate::entity::ops::entity_get;
use crate::schema::predicate::predicate_get;
use crate::tables::entity_mention::EntityKeys;

/// Render `(subject, predicate, object)` to the canonical embed text
/// per `crates/brain-index/src/statement_hnsw.rs` module docs.
///
/// `Err(reason)` indicates the statement is structurally fine but
/// cannot produce a useful embedding (subject entity missing,
/// predicate gone, etc.). Caller drops the queue row in that case.
///
/// The entity names come from the mentions the keys can open. An entity
/// whose contributors have been erased is unnamed, and this text renders
/// it as an empty string: the embedding keeps the predicate and the other
/// side, and no spelling the engine cannot read is invented for it.
pub fn render_embed_text(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    s: &Statement,
) -> Result<String, &'static str> {
    let SubjectRef::Entity(subject_id) = s.subject else {
        return Err("subject is pending");
    };
    let subject_entity = entity_get(rtxn, keys, subject_id)
        .map_err(|_| "subject lookup failed")?
        .ok_or("subject entity missing")?;

    let predicate = predicate_get(rtxn, s.predicate)
        .map_err(|_| "predicate lookup failed")?
        .ok_or("predicate missing")?;
    // The qname's namespace prefix carries no semantic signal for an
    // embedding model — "brain:" or "user_ns:" are bookkeeping. Use
    // only the predicate name.
    let predicate_text = predicate.name.as_str();

    let object_text = match &s.object {
        StatementObject::Entity(eid) => {
            let entity = entity_get(rtxn, keys, *eid)
                .map_err(|_| "object entity lookup failed")?
                .ok_or("object entity missing")?;
            unnamed_as_empty(entity.canonical_name)
        }
        StatementObject::Value(v) => render_statement_value(v),
        StatementObject::Memory(m) => format!("memory:{}", m.raw()),
        StatementObject::Statement(s) => format!("statement:{}", uuid_hex(&s.to_bytes())),
    };

    Ok(format!(
        "{} {} {}",
        unnamed_as_empty(subject_entity.canonical_name),
        predicate_text,
        object_text
    ))
}

/// This text's placeholder for an unnamed entity: nothing.
fn unnamed_as_empty(name: Option<String>) -> String {
    name.unwrap_or_default()
}

/// Render a statement value to the canonical text used by Statement HNSW
/// embedding inputs and bridge questions.
pub fn render_statement_value(v: &StatementValue) -> String {
    match v {
        StatementValue::Text(s) => s.clone(),
        StatementValue::Integer(n) => n.to_string(),
        StatementValue::Float(f) => f.to_string(),
        StatementValue::Bool(b) => b.to_string(),
        StatementValue::UnixNanos(ns) => ns.to_string(),
        // Opaque bytes have no human-readable form; embed as a short
        // hash-shaped tag so the corpus carries *something*. A
        // Blob-valued statement is unusual; recall over them goes
        // through structured filters, not text similarity.
        StatementValue::Blob(b) => format!("blob:{}", b.len()),
    }
}

fn uuid_hex(bytes: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}
