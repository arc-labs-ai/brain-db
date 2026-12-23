//! A recall's structured evidence on the wire: the claims each hit carries and
//! the frame's facets, built from what the executor read over the recall's
//! pinned snapshot.
//!
//! A claim is attributed to its holder entity and states its relation, value,
//! qualification, currency and the memories the reader may see citing it. A
//! matched statement the executor could not describe is not sent, and neither
//! is a facet member whose relation was not labelled. Every list keeps the wire
//! caps: [`brain_protocol::ops::memory::MAX_HIT_CLAIMS`] per hit, [`MAX_FACETS`] per frame, and the facet and
//! occurrence caps [`FacetView`] and [`Facets`] enforce.
//!
//! The graph walk's paths go beside them: each path from its anchor, every
//! edge with its claim's relation, direction, ends and the admitted memories
//! that cite it with their quotes. A path whose relation was not labelled, or
//! that does not fit the wire's bounds, is not sent.

use brain_core::{EntityId, MemoryId, StatementKind, StatementObject, StatementValue};
use brain_metadata::facet::{FacetKey, FacetMember, MemberCurrency};
use brain_metadata::{StepEnd, StepFar};
use brain_planner::executor::claim_text::{
    claim_modality, claim_object_display, ClaimLabels, MatchedStatement, RelationClass, StatedClaim,
};
use brain_planner::executor::{
    RecallEvidence, RecalledFacet, RecalledWalk, WalkCompletion, WalkPath, WalkStop,
};
use brain_protocol::ops::memory::{
    Capped, ClaimCurrencyWire, ClaimKindWire, ClaimRelationWire, ClaimSourceWire, ClaimSources,
    ClaimValueWire, EntityRefWire, EvidenceBoundError, FacetKeyKindWire, FacetKeyWire,
    FacetMemberWire, FacetOccurrenceWire, FacetOccurrencesWire, FacetView, Facets, HitClaim,
    HitClaims, PathAnchorWire, PathCompletionWire, PathDirectionWire, PathEdgeWire, PathMemoryWire,
    PathStopWire, PathView, Paths, PropertyCardinalityWire, RecallTraceEvidencePart,
    RecallTraceWalk, RecallTraceWalkDepth, RecallTraceWalkPath, RecallTraceWalkRefusals,
    RecallTraceWalkStop, RelationClassWire, MAX_FACETS, MAX_PATHS,
};

/// The claims of one hit: each matched statement the executor described, in
/// match order, at most [`brain_protocol::ops::memory::MAX_HIT_CLAIMS`].
pub fn hit_claims(evidence: &RecallEvidence, matched: Vec<MatchedStatement>) -> HitClaims {
    HitClaims::first_of(matched.into_iter().filter_map(|statement| {
        let claim = evidence.claim(statement.statement)?;
        stated_claim(claim, statement.subject, &statement.text, evidence.labels())
    }))
}

/// The frame's facets, or the part a fault left out: facets the executor could
/// not read, or read but could not fit the wire's bounds, are omitted whole.
pub fn frame_facets(evidence: &RecallEvidence) -> (Facets, Vec<RecallTraceEvidencePart>) {
    let mut omitted = Vec::new();
    if evidence.omitted().claims {
        omitted.push(RecallTraceEvidencePart::Claims);
    }
    let facets = if evidence.omitted().facets {
        omitted.push(RecallTraceEvidencePart::Facets);
        Facets::default()
    } else {
        match facet_views(evidence) {
            Ok(facets) => facets,
            Err(error) => {
                tracing::warn!(error = %error, "recall facets exceed the wire bounds; facets omitted");
                omitted.push(RecallTraceEvidencePart::Facets);
                Facets::default()
            }
        }
    };
    (facets, omitted)
}

/// The frame's graph paths, complete before partial and by descending score,
/// the walk's trace, and whether the walk stopped at the request deadline.
/// A recall that walked no chain sends none.
pub fn frame_paths(evidence: &RecallEvidence) -> (Paths, Option<RecallTraceWalk>, bool) {
    let Some(walk) = evidence.walk() else {
        return (Paths::default(), None, false);
    };
    let mut views = Capped::<PathView, MAX_PATHS>::default();
    let mut sent = Vec::new();
    for (at, path) in walk.report().paths().iter().enumerate() {
        match path_view(path, walk, evidence) {
            Some(Ok(view)) => {
                if views.try_push(view).is_err() {
                    break;
                }
                sent.push(at);
            }
            Some(Err(error)) => {
                tracing::warn!(error = %error, "recall path exceeds the wire bounds; path omitted");
            }
            None => {}
        }
    }
    let paths = Paths::new(views).unwrap_or_else(|error| {
        tracing::warn!(error = %error, "recall paths out of order; paths omitted");
        Paths::default()
    });
    let report = walk.report();
    let answer = report.paths().iter().position(WalkPath::is_complete);
    let refused = report.refused();
    let trace = RecallTraceWalk {
        depths: report
            .depths()
            .iter()
            .map(|depth| RecallTraceWalkDepth {
                rows_allowed: depth.rows_allowed,
                rows_read: depth.rows_read,
                states_expanded: depth.states_expanded,
                pruned: depth.pruned,
                truncated: depth.truncated,
            })
            .collect(),
        refused: RecallTraceWalkRefusals {
            superseded: refused.superseded,
            denied: refused.denied,
            modality: refused.modality,
            unbound: refused.unbound,
            not_admitted: refused.not_admitted,
            out_of_window: report.out_of_window(),
        },
        cycles_skipped: report.cycles_skipped(),
        witness_rejects: report.witness_rejects(),
        stop: report.stop().map(|(reason, depth)| RecallTraceWalkStop {
            reason: path_stop(reason),
            depth,
        }),
        reads: report.reads(),
        elapsed_us: micros(report.elapsed()),
        slowest_read_us: micros(report.slowest_read()),
        paths: sent
            .iter()
            .map(|&at| {
                let path = &report.paths()[at];
                let reserved = if answer == Some(at) {
                    u8::try_from(walk.on_page()).unwrap_or(u8::MAX)
                } else {
                    0
                };
                RecallTraceWalkPath {
                    complete: path.is_complete(),
                    reserved,
                }
            })
            .collect(),
    };
    let deadline = matches!(report.stop(), Some((WalkStop::Deadline, _)));
    (paths, Some(trace), deadline)
}

fn micros(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
}

const fn path_stop(stop: WalkStop) -> PathStopWire {
    match stop {
        WalkStop::Deadline => PathStopWire::Deadline,
        WalkStop::Rows => PathStopWire::Rows,
        WalkStop::NoEdge => PathStopWire::NoEdge,
        WalkStop::KindMismatch => PathStopWire::KindMismatch,
    }
}

/// One path on the wire; `None` when an edge's relation or claim was not
/// described.
fn path_view(
    path: &WalkPath,
    walk: &RecalledWalk,
    evidence: &RecallEvidence,
) -> Option<Result<PathView, EvidenceBoundError>> {
    let labels = evidence.labels();
    let mut edges = Capped::default();
    for edge in path.edges() {
        let claim = evidence.claim(edge.statement())?;
        let to = match edge.to() {
            StepFar::Entity(entity) => claim_value(&StatementObject::Entity(*entity), "", labels),
            StepFar::Value(_) => claim_value(&claim.value, "", labels),
        };
        let wire = PathEdgeWire {
            statement: edge.statement().to_bytes(),
            relation: relation(edge.predicate(), labels)?,
            direction: match edge.end() {
                StepEnd::Subject => PathDirectionWire::Forward,
                StepEnd::Object => PathDirectionWire::Backward,
            },
            from: entity_ref(edge.from(), labels),
            to,
            memories: Capped::first_of(edge.evidence().iter().map(|memory| PathMemoryWire {
                memory_id: memory.raw(),
                quote: walk.quote(*memory).cloned(),
            })),
        };
        if edges.try_push(wire).is_err() {
            return Some(Err(EvidenceBoundError::PathShape));
        }
    }
    let completion = match path.completion() {
        WalkCompletion::Complete => PathCompletionWire::Complete,
        WalkCompletion::Partial { reached, of, stop } => PathCompletionWire::Partial {
            reached,
            of,
            stop: path_stop(stop),
        },
    };
    let anchor = path.anchor();
    Some(PathView::new(
        PathAnchorWire {
            entity: entity_ref(anchor.entity(), labels),
            operand: u8::try_from(anchor.operand()).unwrap_or(u8::MAX),
            ambiguous: anchor.is_ambiguous(),
        },
        edges,
        completion,
        path.score() as f32,
        u8::try_from(path.truncated_steps()).unwrap_or(u8::MAX),
    ))
}

fn facet_views(evidence: &RecallEvidence) -> Result<Facets, EvidenceBoundError> {
    let mut views = Capped::<FacetView, MAX_FACETS>::default();
    for facet in evidence.facets().facets() {
        let Some(key) = facet_key(facet.key(), evidence.labels()) else {
            continue;
        };
        if views.try_push(facet_view(facet, key, evidence)?).is_err() {
            break;
        }
    }
    Facets::new(views)
}

fn facet_view(
    facet: &RecalledFacet,
    key: FacetKeyWire,
    evidence: &RecallEvidence,
) -> Result<FacetView, EvidenceBoundError> {
    let labels = evidence.labels();
    let holder = entity_ref(facet.holder(), labels);
    let mut members = Capped::default();
    let mut unlisted = 0u32;
    for member in facet.members() {
        let listed = member_claim(member, facet.holder(), labels).map(|claim| FacetMemberWire {
            claim,
            occurrences: Capped::first_of(member.occurrences.iter().filter_map(|occurrence| {
                Some(FacetOccurrenceWire {
                    memory_id: occurrence.memory.raw(),
                    session_ordinal: labels.ordinal(occurrence.memory),
                    at_unix_nanos: occurrence.at_unix_nanos,
                    quote: evidence.facets().quote(occurrence.memory)?.clone(),
                })
            })),
        });
        if !listed.is_some_and(|listed| members.try_push(listed).is_ok()) {
            unlisted += 1;
        }
    }
    let total = facet
        .total()
        .saturating_sub(if facet.truncated() { 0 } else { unlisted });
    let view = FacetView::new(holder, key, members, total, facet.truncated())?;
    Ok(match facet.occurrence_counts() {
        Some(counts) => view.with_occurrences(FacetOccurrencesWire {
            occurrences: counts.occurrences,
            open_ended: counts.open_ended,
            possibly_restated: counts.possibly_restated,
        }),
        None => view,
    })
}

fn facet_key(key: &FacetKey, labels: &ClaimLabels) -> Option<FacetKeyWire> {
    Some(match key {
        FacetKey::Relation(senses) => FacetKeyWire {
            label: labels.relation(*senses.senses().first()?)?.label.clone(),
            kind: FacetKeyKindWire::Relation,
        },
        FacetKey::Class(class) => FacetKeyWire {
            label: labels.class(*class)?.to_owned(),
            kind: FacetKeyKindWire::Class,
        },
        FacetKey::Holds(holds) => FacetKeyWire {
            label: labels.relation(holds.id())?.label.clone(),
            kind: FacetKeyKindWire::Holds,
        },
    })
}

/// A facet member as a claim of `holder`: affirming, as every member is, and
/// sourced by the memories of its listed occurrences.
fn member_claim(member: &FacetMember, holder: EntityId, labels: &ClaimLabels) -> Option<HitClaim> {
    let holder_ref = entity_ref(holder, labels);
    let sources: Vec<MemoryId> = member
        .occurrences
        .iter()
        .map(|occurrence| occurrence.memory)
        .collect();
    Some(HitClaim {
        subject_text: holder_ref.name.clone().unwrap_or_default(),
        holder: Some(holder_ref),
        relation: relation(member.predicate, labels)?,
        value: claim_value(&member.value, "", labels),
        polarity: brain_core::nodes::Polarity::Positive,
        modality: claim_modality(member.modality),
        kind: claim_kind(member.kind),
        event_at_unix_nanos: member.event_at_unix_nanos,
        currency: currency(member.currency),
        sources: claim_sources(u32::try_from(sources.len()).ok()?, &sources, labels)?,
    })
}

fn stated_claim(
    claim: &StatedClaim,
    subject_text: String,
    rendered: &str,
    labels: &ClaimLabels,
) -> Option<HitClaim> {
    Some(HitClaim {
        holder: claim.holder.map(|holder| entity_ref(holder, labels)),
        subject_text,
        relation: relation(claim.predicate, labels)?,
        value: claim_value(&claim.value, rendered, labels),
        polarity: brain_protocol::ops::statement::polarity_to_wire(claim.polarity),
        modality: claim_modality(claim.modality),
        kind: claim_kind(claim.kind),
        event_at_unix_nanos: claim.event_at_unix_nanos,
        currency: currency(claim.currency),
        sources: claim_sources(claim.source_count, &claim.sources, labels)?,
    })
}

fn entity_ref(id: EntityId, labels: &ClaimLabels) -> EntityRefWire {
    let label = labels.entity(id);
    EntityRefWire {
        id: id.to_bytes(),
        name: label.and_then(|label| label.name.clone()),
        kind: label.and_then(|label| label.kind.clone()),
    }
}

fn relation(predicate: brain_core::PredicateId, labels: &ClaimLabels) -> Option<ClaimRelationWire> {
    let relation = labels.relation(predicate)?;
    Some(ClaimRelationWire {
        label: relation.label.clone(),
        class: match relation.class {
            RelationClass::Holding => RelationClassWire::Holding,
            RelationClass::Property(brain_core::nodes::PropertyValues::One) => {
                RelationClassWire::Property(PropertyCardinalityWire::One)
            }
            RelationClass::Property(brain_core::nodes::PropertyValues::Many) => {
                RelationClassWire::Property(PropertyCardinalityWire::Many)
            }
            RelationClass::Sense => RelationClassWire::Sense,
            RelationClass::Declared => RelationClassWire::Declared,
        },
    })
}

/// The value a claim states. A value naming another memory or statement is
/// sent as `rendered`, the claim's text.
fn claim_value(value: &StatementObject, rendered: &str, labels: &ClaimLabels) -> ClaimValueWire {
    match value {
        StatementObject::Entity(id) => ClaimValueWire::Entity {
            entity: entity_ref(*id, labels),
            classes: Capped::first_of(
                labels
                    .entity(*id)
                    .map(|label| label.classes.clone())
                    .unwrap_or_default(),
            ),
        },
        StatementObject::Value(StatementValue::Integer(amount)) => ClaimValueWire::Quantity {
            value: amount.to_string(),
            high: None,
            unit: None,
        },
        StatementObject::Value(StatementValue::Float(amount)) => ClaimValueWire::Quantity {
            value: amount.to_string(),
            high: None,
            unit: None,
        },
        StatementObject::Value(StatementValue::Time(stated)) => ClaimValueWire::Time {
            stated: stated.clone(),
        },
        StatementObject::Value(_) => ClaimValueWire::Literal {
            text: claim_object_display(value).0,
        },
        StatementObject::Memory(_) | StatementObject::Statement(_) => ClaimValueWire::Literal {
            text: rendered.to_owned(),
        },
    }
}

fn claim_kind(kind: StatementKind) -> ClaimKindWire {
    if kind == StatementKind::Event {
        ClaimKindWire::Event
    } else {
        ClaimKindWire::State
    }
}

const fn currency(currency: MemberCurrency) -> ClaimCurrencyWire {
    match currency {
        MemberCurrency::Current => ClaimCurrencyWire::Current,
        MemberCurrency::Ended => ClaimCurrencyWire::Ended,
        MemberCurrency::Superseded => ClaimCurrencyWire::Superseded,
        MemberCurrency::Contested => ClaimCurrencyWire::Contested,
    }
}

fn claim_sources(count: u32, sources: &[MemoryId], labels: &ClaimLabels) -> Option<ClaimSources> {
    ClaimSources::new(
        count,
        Capped::first_of(sources.iter().map(|memory| ClaimSourceWire {
            memory_id: memory.raw(),
            session_ordinal: labels.ordinal(*memory),
        })),
    )
    .ok()
}
