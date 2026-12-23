//! The frame's sets, fitted to what the response payload has left.
//!
//! Each set the executor read is built whole: every member it lists, each
//! with every occurrence earliest first. The frame then carries as much of
//! them as fits one response payload beside everything else it holds
//! ([`Sets::fitted`]): the protocol's payload bound less the recall envelope
//! reserve and the encoded frame. What does not fit is counted in the totals
//! and marked `budget`.
//!
//! A member's evidence is the rank of a page hit whose memory tells it, when
//! there is one, else the quote of its first occurrence. A member the
//! deadline left unquoted ends its set's listing as `deadline`.

use brain_core::{EntityId, MemoryId, StatementObject};
use brain_metadata::sets::{ListedMember, MemberRole, SetReading};
use brain_planner::executor::claim_text::{claim_modality, ClaimLabels};
use brain_planner::executor::{RecallEvidence, RecalledSet};
use brain_protocol::ops::memory::{
    encoded_len, EvidenceBoundError, HitClaim, MemberEvidenceWire, MemberRoleWire,
    RecallResponseFrame, RecallTraceEvidencePart, SetMemberWire, SetOccurrenceWire,
    SetOccurrencesWire, SetReadingKindWire, SetReadingWire, SetSpanWire, SetTruncationWire,
    SetView, Sets,
};

use super::{claim_kind, claim_sources, claim_value, currency, entity_ref, relation};
use crate::handlers::recall::RECALL_ENVELOPE_RESERVE_BYTES;

/// The sets `frame` can carry, or the part a fault left out: sets the
/// executor could not read are omitted whole. `frame` holds every other part
/// of the response, so the sets get exactly what its payload has left.
pub fn frame_sets(
    evidence: &RecallEvidence,
    frame: &RecallResponseFrame,
) -> (Sets, Vec<RecallTraceEvidencePart>) {
    let mut omitted = Vec::new();
    if evidence.omitted().claims {
        omitted.push(RecallTraceEvidencePart::Claims);
    }
    if evidence.omitted().sets {
        omitted.push(RecallTraceEvidencePart::Sets);
        return (Sets::default(), omitted);
    }
    // The frame as sent adds the sets and, when traced, the omitted parts.
    let omissions = if frame.trace.is_some() {
        encoded_len(&[
            RecallTraceEvidencePart::Claims,
            RecallTraceEvidencePart::Sets,
        ])
    } else {
        0
    };
    let budget = brain_protocol::MAX_PAYLOAD_BYTES
        .saturating_sub(RECALL_ENVELOPE_RESERVE_BYTES)
        .saturating_sub(encoded_len(frame))
        .saturating_sub(omissions);
    match views(evidence, &frame.memories) {
        Ok(views) => (Sets::fitted(views, budget), omitted),
        Err(error) => {
            tracing::warn!(error = %error, "recall sets refused by the wire shape; sets omitted");
            omitted.push(RecallTraceEvidencePart::Sets);
            (Sets::default(), omitted)
        }
    }
}

/// Every set the executor read whose spans are labelled, whole.
fn views(
    evidence: &RecallEvidence,
    memories: &[brain_protocol::ops::memory::MemoryResult],
) -> Result<Vec<SetView>, EvidenceBoundError> {
    let labels = evidence.labels();
    let mut views = Vec::with_capacity(evidence.sets().sets().len());
    for set in evidence.sets().sets() {
        let Some(spans) = spans(set, labels) else {
            continue;
        };
        views.push(view(set, spans, evidence, memories)?);
    }
    Ok(views)
}

/// Every span of `set` with its readings labelled and the holder's
/// occurrence counts under it; `None` when a reading's relation or class has
/// no label.
fn spans(set: &RecalledSet, labels: &ClaimLabels) -> Option<Vec<SetSpanWire>> {
    set.spans()
        .iter()
        .enumerate()
        .map(|(index, span)| {
            Some(SetSpanWire {
                readings: span
                    .readings()
                    .iter()
                    .map(|reading| reading_wire(reading, labels))
                    .collect::<Option<_>>()?,
                relaxed: set.relaxed().contains(&index),
                occurrences: set
                    .occurrence_counts()
                    .get(index)
                    .copied()
                    .flatten()
                    .map(|counts| SetOccurrencesWire {
                        occurrences: counts.occurrences,
                        open_ended: counts.open_ended,
                        possibly_restated: counts.possibly_restated,
                    }),
            })
        })
        .collect()
}

fn reading_wire(reading: &SetReading, labels: &ClaimLabels) -> Option<SetReadingWire> {
    Some(match reading {
        SetReading::Relation(senses) => SetReadingWire {
            label: labels.relation(*senses.senses().first()?)?.label.clone(),
            kind: SetReadingKindWire::Relation,
        },
        SetReading::RelationOf(senses) => SetReadingWire {
            label: labels.relation(*senses.senses().first()?)?.label.clone(),
            kind: SetReadingKindWire::RelationOf,
        },
        SetReading::Class(class) => SetReadingWire {
            label: labels.class(*class)?.to_owned(),
            kind: SetReadingKindWire::Class,
        },
        SetReading::Holds(holds) => SetReadingWire {
            label: labels.relation(holds.id())?.label.clone(),
            kind: SetReadingKindWire::Holds,
        },
    })
}

/// `set` with every member whose relation is labelled, each with every
/// occurrence; a member the deadline left unquoted ends the listing.
fn view(
    set: &RecalledSet,
    spans: Vec<SetSpanWire>,
    evidence: &RecallEvidence,
    memories: &[brain_protocol::ops::memory::MemoryResult],
) -> Result<SetView, EvidenceBoundError> {
    let labels = evidence.labels();
    let unlabelled = set
        .members()
        .iter()
        .filter(|member| relation(member.predicate, labels).is_none())
        .count();
    let total = set
        .total()
        .saturating_sub(u32::try_from(unlabelled).unwrap_or(u32::MAX));
    let mut truncation = set.stopped().then_some(SetTruncationWire::Deadline);
    let mut members = Vec::with_capacity(set.members().len() - unlabelled);
    for member in set.members() {
        let Some(claim) = member_claim(member, set.holder(), labels) else {
            continue;
        };
        let Some(evidence_wire) = member_evidence(member, evidence, memories) else {
            truncation = Some(SetTruncationWire::Deadline);
            break;
        };
        members.push(member_wire(member, claim, evidence_wire, labels)?);
    }
    SetView::new(
        entity_ref(set.holder(), labels),
        spans,
        members,
        total,
        truncation,
    )
}

fn member_wire(
    member: &ListedMember,
    claim: HitClaim,
    evidence: MemberEvidenceWire,
    labels: &ClaimLabels,
) -> Result<SetMemberWire, EvidenceBoundError> {
    let occurrences: Vec<SetOccurrenceWire> = member
        .occurrences
        .iter()
        .map(|occurrence| SetOccurrenceWire {
            memory_id: occurrence.memory.raw(),
            session_ordinal: labels.ordinal(occurrence.memory),
            at_unix_nanos: occurrence.at_unix_nanos,
        })
        .collect();
    let total = u32::try_from(occurrences.len()).unwrap_or(u32::MAX);
    let role = match member.role {
        MemberRole::Object => MemberRoleWire::Object,
        MemberRole::Subject => MemberRoleWire::Subject,
    };
    SetMemberWire::new(claim, role, occurrences, total, evidence)
}

/// The rank of a page hit whose memory tells `member`, else the quote of its
/// first occurrence; `None` when the deadline left that quote unread.
fn member_evidence(
    member: &ListedMember,
    evidence: &RecallEvidence,
    memories: &[brain_protocol::ops::memory::MemoryResult],
) -> Option<MemberEvidenceWire> {
    let on_page = memories.iter().position(|hit| {
        member
            .occurrences
            .iter()
            .any(|occurrence| occurrence.memory.raw() == hit.memory_id)
    });
    if let Some(rank) = on_page {
        return Some(MemberEvidenceWire::Hit {
            rank: u32::try_from(rank).unwrap_or(u32::MAX),
        });
    }
    let first = member.occurrences.first()?.memory;
    Some(MemberEvidenceWire::Quote {
        memory_id: first.raw(),
        text: evidence.sets().quote(first)?.clone(),
    })
}

/// A set member as a claim: of `holder` when the member is what the holder
/// has, of the member when the holder is what it has. Affirming, as every
/// member is, and sourced by the memories of its occurrences.
fn member_claim(member: &ListedMember, holder: EntityId, labels: &ClaimLabels) -> Option<HitClaim> {
    let (claim_holder, value) = match member.role {
        MemberRole::Object => (holder, member.value.clone()),
        MemberRole::Subject => (member.value.as_entity()?, StatementObject::Entity(holder)),
    };
    let holder_ref = entity_ref(claim_holder, labels);
    let sources: Vec<MemoryId> = member
        .occurrences
        .iter()
        .map(|occurrence| occurrence.memory)
        .collect();
    Some(HitClaim {
        subject_text: holder_ref.name.clone().unwrap_or_default(),
        holder: Some(holder_ref),
        relation: relation(member.predicate, labels)?,
        value: claim_value(&value, "", labels),
        polarity: brain_core::nodes::Polarity::Positive,
        modality: claim_modality(member.modality),
        kind: claim_kind(member.kind),
        event_at_unix_nanos: member.event_at_unix_nanos,
        currency: currency(member.currency),
        sources: claim_sources(u32::try_from(sources.len()).ok()?, &sources, labels)?,
    })
}
