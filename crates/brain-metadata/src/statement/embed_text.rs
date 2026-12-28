//! Canonical Statement HNSW embedding text.
//!
//! This is the single definition of the Statement HNSW's embed input: both the
//! embed worker and the snapshot source digest render through it, so a snapshot
//! is validated against the same text that produced its vectors.

use std::borrow::Cow;

use brain_core::{
    nodes::Assertion, time::Span, ClaimModality, LiteralSubject, Statement, StatementObject,
    StatementValue, SubjectRef,
};

use crate::entity::ops::entity_get;
use crate::schema::predicate::{predicate_get, predicate_surface};
use crate::tables::entity_mention::EntityKeys;

/// Maximum UTF-8 bytes in statement embedding input.
pub const EMBED_TEXT_MAX_BYTES: usize = 8 * 1024;

/// Return the longest UTF-8 prefix within the remaining embedding byte budget.
pub fn bound_embed_text(text: &str, remaining: usize) -> &str {
    &text[..text.floor_char_boundary(remaining.min(EMBED_TEXT_MAX_BYTES))]
}

/// A standalone assertion uses its restated text for retrieval and its source span for proof.
pub fn assertion_text(assertion: &Assertion, remaining: usize) -> Option<(&str, Span)> {
    (!assertion.nested()).then(|| {
        (
            bound_embed_text(assertion.text().trim(), remaining),
            assertion.span(),
        )
    })
}

/// Render `(subject, predicate, object)` to the canonical embed text
/// per `crates/brain-index/src/statement_hnsw.rs` module docs.
/// The byte budget is filled by the subject and predicate before the object.
///
/// A claim whose modality is not actual opens with its modality's label, and
/// with who asserted it when the claim names an asserter
/// (`recommended by <asserter>: <subject> <predicate> <object>`), so a modal
/// claim never embeds as the fact it names. An actual claim renders the
/// triple alone. A claim row stores no asserter entity, so a stored claim
/// opens with its label alone.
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
    let predicate = predicate_get(rtxn, s.predicate)
        .map_err(|_| "predicate lookup failed")?
        .ok_or("predicate missing")?;
    let subject_text = match s.subject {
        SubjectRef::Entity(subject_id) => Cow::Owned(unnamed_as_empty(
            entity_get(rtxn, keys, subject_id)
                .map_err(|_| "subject lookup failed")?
                .ok_or("subject entity missing")?
                .canonical_name,
        )),
        SubjectRef::Literal(_) => Cow::Borrowed(
            s.literal_subject
                .as_ref()
                .map(LiteralSubject::words)
                .ok_or("literal subject missing")?,
        ),
        SubjectRef::Memory(_) | SubjectRef::Pending(_) => {
            return memory_question_text(s, &predicate);
        }
    };
    // The embedding reads the predicate's readable name: no qname namespace
    // and no open-sense digest.
    let predicate_text = predicate_surface(&predicate.name);

    let object_text = match &s.object {
        StatementObject::Entity(eid) => {
            let entity = entity_get(rtxn, keys, *eid)
                .map_err(|_| "object entity lookup failed")?
                .ok_or("object entity missing")?;
            Cow::Owned(unnamed_as_empty(entity.canonical_name))
        }
        StatementObject::Value(StatementValue::Text(text)) => Cow::Borrowed(text.as_str()),
        StatementObject::Value(v) => Cow::Owned(render_statement_value(v)),
        StatementObject::Memory(m) => Cow::Owned(format!("memory:{}", m.raw())),
        StatementObject::Statement(s) => {
            Cow::Owned(format!("statement:{}", uuid_hex(&s.to_bytes())))
        }
    };

    let frame = claim_frame(s.modality, None);
    let parts = [
        frame.as_deref().unwrap_or(""),
        subject_text.as_ref(),
        " ",
        predicate_text,
        " ",
        object_text.as_ref(),
    ];
    let len = parts.iter().map(|part| part.len()).sum::<usize>();
    let mut text = String::with_capacity(len.min(EMBED_TEXT_MAX_BYTES));
    for part in parts {
        let remaining = EMBED_TEXT_MAX_BYTES - text.len();
        let prefix = bound_embed_text(part, remaining);
        text.push_str(prefix);
        if prefix.len() < part.len() {
            break;
        }
    }
    Ok(text)
}

/// The label a claim modality is stored under; `None` for an actual claim.
fn modality_label(modality: ClaimModality) -> Option<&'static str> {
    Some(match modality {
        ClaimModality::Actual => return None,
        ClaimModality::Intended => "intended",
        ClaimModality::Scheduled => "scheduled",
        ClaimModality::Required => "required",
        ClaimModality::Permitted => "permitted",
        ClaimModality::Possible => "possible",
        ClaimModality::Expected => "expected",
        ClaimModality::Desired => "desired",
        ClaimModality::Counterfactual => "counterfactual",
        ClaimModality::Recommended => "recommended",
    })
}

/// The words a claim's embedding text opens with: `<label>: ` for a
/// non-actual claim, `<label> by <asserter>: ` when the asserter's name is
/// known and not blank; `None` for an actual claim.
pub fn claim_frame(modality: ClaimModality, asserter: Option<&str>) -> Option<String> {
    let label = modality_label(modality)?;
    Some(
        match asserter.map(str::trim).filter(|name| !name.is_empty()) {
            Some(asserter) => format!("{label} by {asserter}: "),
            None => format!("{label}: "),
        },
    )
}

/// A question a memory subject states embeds as its text; no other memory
/// or pending subject has an embedding text.
fn memory_question_text(
    s: &Statement,
    predicate: &brain_core::Predicate,
) -> Result<String, &'static str> {
    if matches!(s.subject, SubjectRef::Memory(_))
        && predicate.namespace == crate::system_schema::SYSTEM_SCHEMA_NAMESPACE
        && predicate.name == crate::QUESTION_PREDICATE
    {
        if let StatementObject::Value(StatementValue::Text(text)) = &s.object {
            return Ok(bound_embed_text(text, EMBED_TEXT_MAX_BYTES).to_owned());
        }
    }
    Err("statement has no embedding text")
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
        StatementValue::Time(time) => time.to_string(),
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

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::entity::ops::entity_put_named;
    use crate::schema::predicate::predicate_intern_or_get;
    use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use crate::{DeclScope, RowScope};
    use brain_core::{
        Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
        SessionId, StatementId, StatementKind, TrustTier, WriterChannel,
    };

    const PREFIX: &str = "Ada likes ";
    const T0: u64 = 1_700_000_000_000_000_000;

    fn render_value(value: String) -> String {
        render_claim(value, ClaimModality::Actual)
    }

    fn render_claim(value: String, modality: ClaimModality) -> String {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("md.redb"),
            NamespaceId::SYSTEM.raw(),
        );
        let keys = fixture_entity_keys();
        let subject = EntityId::new();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &keys,
            scope,
            &Entity::new_active(
                subject,
                EntityType::PERSON_ID,
                "Ada".into(),
                "ada".into(),
                T0,
            ),
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        let predicate =
            predicate_intern_or_get(&wtxn, DeclScope::base("test"), "likes", 0, T0).unwrap();
        wtxn.commit().unwrap();

        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Preference,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value)),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        );
        let statement = Statement {
            modality,
            ..statement
        };
        render_embed_text(&db.read_txn().unwrap(), &keys, &statement).unwrap()
    }

    #[test]
    fn shared_bound_preserves_utf8_prefix() {
        for bytes in [16 * 1024, 40 * 1024] {
            let prefix = "x".repeat(EMBED_TEXT_MAX_BYTES - 1);
            let input = format!("{prefix}🙂{}", "x".repeat(bytes - prefix.len() - 4));
            assert_eq!(bound_embed_text(&input, usize::MAX), prefix);
            assert_eq!(bound_embed_text("a🙂b", 4), "a");
            assert_eq!(bound_embed_text("a🙂", 5), "a🙂");
        }
    }

    #[test]
    fn truncates_large_object_at_utf8_boundary() {
        let expected = format!(
            "{PREFIX}{}",
            "🙂".repeat((EMBED_TEXT_MAX_BYTES - PREFIX.len()) / 4)
        );
        for bytes in [16 * 1024, 64 * 1024] {
            let rendered = render_value("🙂".repeat(bytes / 4));
            assert_eq!(rendered, expected);
            assert!(rendered.len() <= EMBED_TEXT_MAX_BYTES);
        }
    }

    #[test]
    fn preserves_text_at_the_byte_limit() {
        let value = "x".repeat(EMBED_TEXT_MAX_BYTES - PREFIX.len());
        assert_eq!(render_value(value.clone()), format!("{PREFIX}{value}"));
    }

    #[test]
    fn preserves_short_statement_text() {
        assert_eq!(render_value("tea".into()), "Ada likes tea");
    }

    #[test]
    fn an_actual_claim_embeds_as_its_triple_alone() {
        assert_eq!(claim_frame(ClaimModality::Actual, Some("Dr. Okafor")), None);
        assert_eq!(
            render_claim("tea".into(), ClaimModality::Actual),
            "Ada likes tea"
        );
    }

    #[test]
    fn a_modal_claim_embeds_with_its_modality_label() {
        assert_eq!(
            render_claim("tea".into(), ClaimModality::Recommended),
            "recommended: Ada likes tea"
        );
        assert_eq!(
            render_claim("a failover drill".into(), ClaimModality::Intended),
            "intended: Ada likes a failover drill"
        );
    }

    #[test]
    fn a_known_asserter_is_named_in_the_claim_frame() {
        // Clinical: a clinician advises a treatment.
        assert_eq!(
            claim_frame(ClaimModality::Recommended, Some("Dr. Okafor")).as_deref(),
            Some("recommended by Dr. Okafor: ")
        );
        // Operations: an on-call engineer plans a change.
        assert_eq!(
            claim_frame(ClaimModality::Intended, Some(" the on-call engineer ")).as_deref(),
            Some("intended by the on-call engineer: ")
        );
        // Legal: a duty with no named asserter, and a blank one.
        assert_eq!(
            claim_frame(ClaimModality::Required, None).as_deref(),
            Some("required: ")
        );
        assert_eq!(
            claim_frame(ClaimModality::Required, Some("  ")).as_deref(),
            Some("required: ")
        );
    }

    #[test]
    fn a_modal_frame_still_fits_the_byte_budget() {
        let rendered = render_claim("🙂".repeat(16 * 1024 / 4), ClaimModality::Recommended);
        assert!(rendered.starts_with("recommended: Ada likes "));
        assert!(rendered.len() <= EMBED_TEXT_MAX_BYTES);
    }
}
