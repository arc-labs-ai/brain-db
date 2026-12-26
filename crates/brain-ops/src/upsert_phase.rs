//! What an upsert phase writes, decoded once for both of its consumers: the
//! live apply, which persists it inside the write's transaction, and the WAL
//! mapping, which records it for replay. Both read every field from here, so a
//! replayed row equals the row the live write stored.

use brain_core::{EntityId, EvidenceRef, MemoryId, Statement};
use brain_metadata::entity::ops::MentionWrite;
use brain_metadata::tables::entity_mention::{AttributeIntent, MentionPayload};
use smallvec::SmallVec;

use crate::write::{EvidenceRefPhase, Phase};

/// The memory a directly-asserted mention cites: none.
///
/// A wire `ENTITY_CREATE` / `ENTITY_UPDATE` / `ENTITY_RENAME` is a subject
/// asserting a name, not a memory mentioning one. A `FORGET` enumerates
/// mentions by memory id, so it never archives these — a name asserted
/// directly survives forgetting any memory. An **erasure** still reaches
/// them, because a mention is reached through its subject's data key and
/// never through the memory it cites.
pub const NO_CITING_MEMORY: MemoryId = MemoryId::from_raw(0);

/// Build the mention a [`Phase::UpsertEntity`] records for a new entity, or return `None`
/// for another phase. Nonempty attribute bytes set the initial value. An empty blob leaves
/// attributes unchanged. Live apply and `EntityCreate` WAL replay use the same intent.
pub fn mention_from_upsert_phase(phase: &Phase) -> Option<(EntityId, MentionWrite)> {
    let Phase::UpsertEntity {
        id,
        ty: _,
        subject,
        session,
        canonical,
        attributes,
        created_at_unix_nanos,
    } = phase
    else {
        return None;
    };
    let bytes = attributes.as_bytes();
    let payload = if bytes.is_empty() {
        MentionPayload::named(canonical.clone())
    } else {
        MentionPayload::new(canonical.clone(), AttributeIntent::Set(bytes.to_vec()))
    };
    Some((
        *id,
        MentionWrite {
            subject: *subject,
            session: *session,
            memory_id: NO_CITING_MEMORY,
            recorded_at_unix_nanos: *created_at_unix_nanos,
            payload,
        },
    ))
}

/// Build the [`Statement`] a [`Phase::UpsertStatement`] describes, given
/// the resolved predicate. Shared by the apply path (which interns the
/// predicate inside its wtxn, then persists) and the WAL-mapping path
/// (which passes the phase's placeholder predicate and carries the intern
/// hint for recovery to re-resolve) — so both agree on every
/// non-predicate field. Returns `None` for any other phase shape.
pub fn statement_from_upsert_phase(
    phase: &Phase,
    predicate: brain_core::PredicateId,
) -> Option<Statement> {
    let Phase::UpsertStatement {
        id,
        kind,
        subject,
        object,
        polarity,
        tier,
        writer,
        asserted_by,
        confidence,
        evidence,
        valid_from_unix_nanos,
        valid_to_unix_nanos,
        extractor,
        extracted_at_unix_nanos,
        schema_version,
        ..
    } = phase
    else {
        return None;
    };
    let evidence_ref = build_evidence_ref(evidence);
    let mut s = Statement::new_root(
        *id,
        *kind,
        *subject,
        predicate,
        object.clone(),
        *polarity,
        *tier,
        *writer,
        *confidence,
        evidence_ref,
        *extractor,
        *extracted_at_unix_nanos,
        *schema_version,
    );
    s.valid_from_unix_nanos = *valid_from_unix_nanos;
    s.valid_to_unix_nanos = *valid_to_unix_nanos;
    s.asserted_by = *asserted_by;
    Some(s)
}

fn build_evidence_ref(phase_ref: &EvidenceRefPhase) -> EvidenceRef {
    match phase_ref {
        EvidenceRefPhase::Inline(entries) => {
            let mut sv: SmallVec<[brain_core::EvidenceEntry; brain_core::INLINE_EVIDENCE_CAP]> =
                SmallVec::new();
            for &e in entries {
                if sv.len() == brain_core::INLINE_EVIDENCE_CAP {
                    break;
                }
                sv.push(e);
            }
            EvidenceRef::inline(sv)
        }
        // The entries ride the phase so the WAL record can carry them; the
        // row itself is allocated before this apply, so what the statement
        // stores is the citation.
        EvidenceRefPhase::Overflow { id, .. } => EvidenceRef::Overflow(*id),
    }
}
