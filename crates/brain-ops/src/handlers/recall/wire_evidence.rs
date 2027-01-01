//! A recall's structured evidence on the wire: the claims each hit carries and
//! the frame's sets, built from what the executor read over the recall's
//! pinned snapshot.
//!
//! A claim is attributed to its holder entity and states its relation, value,
//! qualification, currency and the memories the reader may see citing it. A
//! matched statement the executor could not describe is not sent, and neither
//! is a set member whose relation was not labelled. A hit keeps
//! [`brain_protocol::ops::memory::MAX_HIT_CLAIMS`] claims; the sets fill the
//! response's set budget ([`sets`]).
//!
//! Discovery walks and checked paths go beside them: each path from its anchor, every
//! edge with its claim's relation, direction, ends and the admitted memories
//! that cite it with their quotes. A path whose relation was not labelled, or
//! that does not fit the wire's bounds, is not sent.

mod completeness;
mod sets;

pub use completeness::EvidenceCompleteness;

use crate::handlers::recall::RECALL_ENVELOPE_RESERVE_BYTES;
use brain_core::{EntityId, MemoryId, StatementKind, StatementObject, StatementValue};
use brain_metadata::query_access::{ReadBudget, ScopedRead};
use brain_metadata::sets::MemberCurrency;
use brain_metadata::{StepEnd, StepFar, VersionRow};
use brain_planner::executor::claim_text::{
    claim_modality, claim_object_display, ClaimLabels, MatchedStatement, RelationClass, StatedClaim,
};
use brain_planner::executor::{
    CheckedAnswer, CheckedAnswerIncomplete, CheckedAnswerValue, ExactRecallMetrics, RecallEvidence,
    RecalledWalk, ResidentRecallRead, WalkCompletion, WalkPath, WalkStop,
};
use brain_planner::query::{
    AnswerAtom, IdentityType, PulledRow, QueryFault, ReadDomain, ReadGrant, ReadOutcome, Scalar,
    Witness, WorkBudget,
};
use brain_planner::resolution::CellReading;
use brain_protocol::envelope::response::{RecallResponseFrame, RecallTraceStatementSource};
use brain_protocol::ops::memory::{
    encoded_len, Capped, CheckedAnswerWire, CheckedRowWire, CheckedSourcesWire, CheckedStopWire,
    CheckedValueWire, ClaimCurrencyWire, ClaimKindWire, ClaimRelationWire, ClaimSourceWire,
    ClaimSources, ClaimValueWire, EntityRefWire, EvidenceBoundError, HitClaim, HitClaims,
    PathAnchorWire, PathCompletionWire, PathDirectionWire, PathEdgeEvidenceWire, PathEdgeWire,
    PathMemoryWire, PathStopWire, PathView, Paths, PropertyCardinalityWire, RankedItemKindWire,
    RecallTraceDropReason, RecallTraceDroppedId, RecallTraceGap, RecallTraceWalk,
    RecallTraceWalkDepth, RecallTraceWalkPath, RecallTraceWalkRefusals, RecallTraceWalkStop,
    RelationClassWire, MAX_CHECKED_SOURCES, MAX_PATHS,
};

/// Project optional evidence from rows supplied by the required read. The consumer
/// selects the rows to display, and the proof can be visited without requesting text.
pub fn project_required_evidence<'a>(
    outcome: &mut ReadOutcome,
    read: &ResidentRecallRead<'_>,
    rows: impl IntoIterator<Item = &'a PulledRow>,
    include_text: bool,
    display: &mut WorkBudget,
    mut emit: impl FnMut(&PulledRow, Witness, Option<&str>),
) -> Result<(), QueryFault> {
    let pin = read.scoped();
    let scope = outcome.domain().scope();
    if pin.scope().space() != scope.identity().space()
        || pin
            .generation()
            .is_some_and(|owner| owner != scope.identity())
        || outcome.domain() != ReadDomain::scoped(scope, pin)
    {
        return Err(QueryFault::ScopeMismatch);
    }
    for row in rows {
        if !display.sample_work(1) {
            outcome.mark_proof_display_truncated();
            break;
        }
        if row.row().scope() != scope {
            return Err(QueryFault::ScopeMismatch);
        }
        let mut quote_omitted = false;
        let witnesses_omitted = row.visit_display_proof(display, |witness, budget| {
            if !include_text || witness.source().is_none() {
                emit(row, witness, None);
                return;
            }
            let quote = with_source_quote(pin, witness, budget, |quote| {
                emit(row, witness, Some(quote));
            });
            if quote.is_none() {
                quote_omitted = true;
                emit(row, witness, None);
            }
        });
        if witnesses_omitted || quote_omitted {
            outcome.mark_proof_display_truncated();
        }
    }
    Ok(())
}

fn with_source_quote<T>(
    pin: &ScopedRead<'_>,
    witness: Witness,
    budget: &mut WorkBudget,
    project: impl FnOnce(&str) -> T,
) -> Option<T> {
    let source = witness.source()?;
    let memory = MemoryId::from_be_bytes(source.id);
    let mut grant = ReadGrant::new(budget).ok()?;
    let (version, row) = pin.required_source(memory, &mut grant).ok()??;
    if version.row() != VersionRow::Memory(memory)
        || version.recorded_from() != source.recorded_from
    {
        return None;
    }
    grant.lookup().ok()?;
    grant.retain_bytes(row.text_size as usize).ok()?;
    let reader = pin.source_text_reader().ok()?;
    let bytes = reader.get_of_row(&row).ok()??;
    let text = std::str::from_utf8(&bytes).ok()?;
    let quote = match witness.span() {
        Some(span) => text.get(span.start() as usize..span.end() as usize)?,
        None => text,
    };
    Some(project(quote))
}

/// Attach paths and their public trace; return whether the walk reached its deadline.
pub fn attach_paths(frame: &mut RecallResponseFrame, evidence: &RecallEvidence) -> bool {
    if let Some(path) = evidence.checked_path() {
        let labels = evidence.labels();
        let edges = path.edges().iter().map(|edge| {
            checked_path_edge(
                evidence.claim(edge.statement())?,
                edge.from(),
                edge.to_entity(),
                edge.end(),
                edge.memory(),
                labels,
            )
        });
        let paths = checked_recall_path(edges).unwrap_or_default();
        if let Some(trace) = &mut frame.trace {
            trace.walk = None;
        }
        fit_checked_paths(
            frame,
            paths,
            brain_protocol::MAX_PAYLOAD_BYTES.saturating_sub(RECALL_ENVELOPE_RESERVE_BYTES),
        );
        return false;
    }
    let (paths, walk, deadline) = frame_paths(evidence, frame.trace.is_some());
    frame.paths = paths;
    if let Some(trace) = &mut frame.trace {
        trace.walk = walk;
    }
    deadline
}

fn fit_checked_paths(frame: &mut RecallResponseFrame, paths: Paths, payload_limit: usize) {
    frame.paths = paths;
    let missing_source = frame.paths.iter().flat_map(PathView::edges).any(|edge| {
        edge.memories.iter().any(|source| {
            !frame
                .memories
                .iter()
                .any(|memory| memory.memory_id == source.memory_id)
        })
    });
    if missing_source || (!frame.paths.is_empty() && encoded_len(frame) > payload_limit) {
        frame.paths = Paths::default();
    }
}

/// Publish the checked result while its proof sources still fit in the frame.
pub fn attach_checked_answer(
    frame: &mut RecallResponseFrame,
    answer: &CheckedAnswer,
    labels: &ClaimLabels,
) {
    let projected = project_checked_answer(answer, labels)
        .unwrap_or_else(|reason| CheckedAnswerWire::Incomplete { reason });
    fit_checked_answer(
        frame,
        projected,
        brain_protocol::MAX_PAYLOAD_BYTES.saturating_sub(RECALL_ENVELOPE_RESERVE_BYTES),
    );
}

fn fit_checked_answer(
    frame: &mut RecallResponseFrame,
    answer: CheckedAnswerWire,
    payload_limit: usize,
) {
    let missing = |memory_id| {
        !frame
            .memories
            .iter()
            .any(|memory| memory.memory_id == memory_id)
    };
    let missing_source = match &answer {
        CheckedAnswerWire::Value { row } => row.sources.iter().copied().any(missing),
        CheckedAnswerWire::List { rows } => rows
            .iter()
            .flat_map(|row| row.sources.iter().copied())
            .any(missing),
        CheckedAnswerWire::Count { sources, .. } => sources.iter().copied().any(missing),
        _ => false,
    };
    let complete = !matches!(
        answer,
        CheckedAnswerWire::Incomplete { .. } | CheckedAnswerWire::Ambiguous
    );
    frame.checked_answer = Some(Box::new(answer));
    let failure = if missing_source {
        Some(CheckedStopWire::SourceUnavailable)
    } else if complete && encoded_len(frame) > payload_limit {
        Some(CheckedStopWire::PageBudget)
    } else {
        None
    };
    if let Some(reason) = failure {
        frame.checked_answer = Some(Box::new(CheckedAnswerWire::Incomplete { reason }));
    }
}

fn project_checked_answer(
    answer: &CheckedAnswer,
    labels: &ClaimLabels,
) -> Result<CheckedAnswerWire, CheckedStopWire> {
    let projected = match answer {
        CheckedAnswer::Value(row) => CheckedAnswerWire::Value {
            row: checked_row(row, labels)?,
        },
        CheckedAnswer::List(rows) if rows.is_empty() => CheckedAnswerWire::Absent,
        CheckedAnswer::List(rows) => {
            let rows = rows
                .iter()
                .map(|row| checked_row(row, labels))
                .collect::<Result<Vec<_>, _>>()?;
            let sources = rows
                .iter()
                .flat_map(|row| row.sources.iter().copied())
                .collect::<std::collections::BTreeSet<_>>();
            if sources.len() > MAX_CHECKED_SOURCES {
                return Err(CheckedStopWire::PageBudget);
            }
            CheckedAnswerWire::List {
                rows: Capped::new(rows).map_err(|_| CheckedStopWire::PageBudget)?,
            }
        }
        CheckedAnswer::Count(count) => CheckedAnswerWire::Count {
            count: count.value(),
            sources: checked_sources(count.sources())?,
        },
        CheckedAnswer::Absent => CheckedAnswerWire::Absent,
        CheckedAnswer::Ambiguous => CheckedAnswerWire::Ambiguous,
        CheckedAnswer::Incomplete(reason) => CheckedAnswerWire::Incomplete {
            reason: checked_stop(*reason),
        },
    };
    Ok(projected)
}

fn checked_sources(sources: &[MemoryId]) -> Result<CheckedSourcesWire, CheckedStopWire> {
    Capped::new(sources.iter().map(|source| source.raw()).collect())
        .map_err(|_| CheckedStopWire::PageBudget)
}

fn checked_row(
    row: &CheckedAnswerValue,
    labels: &ClaimLabels,
) -> Result<CheckedRowWire, CheckedStopWire> {
    let value = match row.value() {
        AnswerAtom::Scalar(Scalar::Bool(value))
        | AnswerAtom::Object(StatementObject::Value(StatementValue::Bool(value))) => {
            CheckedValueWire::Boolean { value: *value }
        }
        AnswerAtom::Scalar(Scalar::Identity(IdentityType::Entity, id)) => CheckedValueWire::Claim {
            value: claim_value(
                &StatementObject::Entity(EntityId::from_bytes(*id)),
                "",
                labels,
            ),
        },
        AnswerAtom::Object(
            value @ (StatementObject::Entity(_)
            | StatementObject::Value(StatementValue::Text(_) | StatementValue::Time(_))),
        ) => CheckedValueWire::Claim {
            value: claim_value(value, "", labels),
        },
        AnswerAtom::Object(value) => CheckedValueWire::Statement {
            value: brain_protocol::ops::statement::statement_object_to_wire(value),
        },
        _ => return Err(CheckedStopWire::UnsupportedProjection),
    };
    Ok(CheckedRowWire {
        value,
        sources: checked_sources(row.sources())?,
    })
}

fn checked_stop(reason: CheckedAnswerIncomplete) -> CheckedStopWire {
    match reason {
        CheckedAnswerIncomplete::Unbound => CheckedStopWire::Unbound,
        CheckedAnswerIncomplete::BindingBudget => CheckedStopWire::BindingBudget,
        CheckedAnswerIncomplete::Unavailable => CheckedStopWire::Unavailable,
        CheckedAnswerIncomplete::Deadline => CheckedStopWire::Deadline,
        CheckedAnswerIncomplete::RowBudget => CheckedStopWire::RowBudget,
        CheckedAnswerIncomplete::WorkBudget => CheckedStopWire::WorkBudget,
        CheckedAnswerIncomplete::FrontierBudget => CheckedStopWire::FrontierBudget,
        CheckedAnswerIncomplete::PageBudget => CheckedStopWire::PageBudget,
        CheckedAnswerIncomplete::SourceUnavailable => CheckedStopWire::SourceUnavailable,
        CheckedAnswerIncomplete::UnsupportedProjection => CheckedStopWire::UnsupportedProjection,
        CheckedAnswerIncomplete::PremiseUnproven => CheckedStopWire::PremiseUnproven,
        CheckedAnswerIncomplete::Execution => CheckedStopWire::Execution,
    }
}

fn checked_path_edge(
    claim: &StatedClaim,
    from: EntityId,
    to: Option<EntityId>,
    end: StepEnd,
    source: MemoryId,
    labels: &ClaimLabels,
) -> Option<PathEdgeWire> {
    labels.entity(from)?;
    let to = match to {
        Some(to) => {
            labels.entity(to)?;
            claim_value(&StatementObject::Entity(to), "", labels)
        }
        None if end == StepEnd::Subject && matches!(claim.value, StatementObject::Value(_)) => {
            claim_value(&claim.value, "", labels)
        }
        None => return None,
    };
    Some(PathEdgeWire {
        evidence: PathEdgeEvidenceWire::Claim {
            statement_id: claim.statement.to_bytes(),
        },
        relation: relation(claim.predicate, labels)?,
        direction: path_direction(end),
        from: entity_ref(from, labels),
        to,
        memories: Capped::first_of([PathMemoryWire {
            memory_id: source.raw(),
            quote: None,
        }]),
    })
}

fn checked_recall_path(edges: impl IntoIterator<Item = Option<PathEdgeWire>>) -> Option<Paths> {
    let mut bounded = Capped::default();
    for edge in edges {
        bounded.try_push(edge?).ok()?;
    }
    let anchor = PathAnchorWire {
        entity: bounded.first()?.from.clone(),
        operand: 0,
        ambiguous: false,
    };
    let path = PathView::new(anchor, bounded, PathCompletionWire::Complete, 0.0, 0).ok()?;
    Paths::new(Capped::first_of([path])).ok()
}

/// Sets share the bytes left by all other public evidence and degradation fields.
/// A set that is not whole — listed short of the members and occurrences it
/// counts (as read, or cut to fit the payload), or holding an open member of
/// unknown identity — is a gap: a traced frame names its holder as a
/// `SetIncomplete` gap, once per holder. Returns whether there is one
/// ([`EvidenceCompleteness::with_gaps`]).
#[must_use]
pub fn attach_sets(frame: &mut RecallResponseFrame, evidence: &RecallEvidence) -> bool {
    let fit = sets::attach_frame_sets(evidence, frame);
    let open = evidence
        .sets()
        .sets()
        .iter()
        .filter(|set| set.has_open_member())
        .map(|set| set.holder().to_bytes());
    let mut incomplete: Vec<[u8; 16]> = Vec::new();
    for holder in fit.short_holders().iter().copied().chain(open) {
        if !incomplete.contains(&holder) {
            incomplete.push(holder);
        }
    }
    if incomplete.is_empty() {
        return false;
    }
    if let Some(trace) = &mut frame.trace {
        trace
            .resolution
            .gaps
            .extend(incomplete.into_iter().map(|holder| RecallTraceGap {
                item: RecallTraceDroppedId {
                    kind: RankedItemKindWire::Entity,
                    id: u128::from_be_bytes(holder),
                },
                reason: Some(RecallTraceDropReason::SetIncomplete),
            }));
    }
    true
}

/// Fills each returned claim's evidence from the memories the cell cites.
/// Appends claim source pairs after lane pairs up to the trace bound, keeping the first occurrence.
pub fn attach_claim_evidence(frame: &mut RecallResponseFrame, reading: &CellReading) {
    let mut sourced = frame
        .trace
        .as_mut()
        .map(|trace| &mut trace.assembly.statement_sourced);
    for view in &mut frame.claims {
        let Some(cell_claim) = reading
            .claims
            .iter()
            .chain(&reading.contesting)
            .find(|claim| claim.statement.id.to_bytes() == view.statement_id)
        else {
            continue;
        };
        view.evidence = cell_claim.cites.iter().map(|id| id.raw()).collect();
        let Some(sourced) = sourced.as_deref_mut() else {
            continue;
        };
        if sourced.len() >= ExactRecallMetrics::STATEMENT_TRACE_LIMIT {
            continue;
        }
        let surfaced = view.evidence.iter().find_map(|cited| {
            frame
                .memories
                .iter()
                .position(|memory| memory.memory_id == *cited)
        });
        if let Some(rank) = surfaced {
            let memory = &frame.memories[rank];
            if !sourced.iter().any(|pair| {
                pair.memory_id == memory.memory_id && pair.statement_id == view.statement_id
            }) {
                sourced.push(RecallTraceStatementSource {
                    memory_id: memory.memory_id,
                    statement_id: view.statement_id,
                    fused_rank: u32::try_from(rank).unwrap_or(u32::MAX),
                    fused_score: memory.fused_score,
                });
            }
        }
    }
}

/// The claims of one hit: each matched statement the executor described, in
/// match order, at most [`brain_protocol::ops::memory::MAX_HIT_CLAIMS`].
pub fn hit_claims(evidence: &RecallEvidence, matched: Vec<MatchedStatement>) -> HitClaims {
    HitClaims::first_of(matched.into_iter().filter_map(|statement| {
        let claim = evidence.claim(statement.statement)?;
        stated_claim(claim, statement.subject, &statement.text, evidence.labels())
    }))
}

/// The frame's graph paths, complete before partial and by descending score,
/// the walk's trace, and whether the walk stopped at the request deadline.
/// The trace describes only paths encoded into the response.
fn frame_paths(
    evidence: &RecallEvidence,
    trace_requested: bool,
) -> (Paths, Option<RecallTraceWalk>, bool) {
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
                if trace_requested {
                    sent.push(at);
                }
            }
            Some(Err(error)) => {
                tracing::warn!(error = %error, "recall path exceeds the wire bounds; path omitted");
            }
            None => {}
        }
    }
    let paths = Paths::new(views).unwrap_or_else(|error| {
        tracing::warn!(error = %error, "recall paths out of order; paths omitted");
        sent.clear();
        Paths::default()
    });
    let report = walk.report();
    let deadline = matches!(report.stop(), Some((WalkStop::Deadline, _)));
    if !trace_requested {
        return (paths, None, deadline);
    }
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

const fn path_direction(end: StepEnd) -> PathDirectionWire {
    match end {
        StepEnd::Subject => PathDirectionWire::Forward,
        StepEnd::Object => PathDirectionWire::Backward,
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
    use brain_planner::executor::PathEvidence;
    use brain_protocol::ops::memory::AssertionPathEdgeWire;

    for edge in path.edges() {
        let witness = match edge.stored() {
            PathEvidence::Claim(id) => PathEdgeEvidenceWire::Claim {
                statement_id: id.to_bytes(),
            },
            PathEvidence::Relation(edge) => {
                let (from_role, to_role) = edge.roles();
                PathEdgeEvidenceWire::AssertionRelation(Box::new(AssertionPathEdgeWire {
                    relation_id: edge.id().to_bytes(),
                    from_role: from_role.clone(),
                    to_role: to_role.clone(),
                    time: edge.time(),
                }))
            }
        };
        let to = match edge.to() {
            StepFar::Entity(entity) => claim_value(&StatementObject::Entity(*entity), "", labels),
            StepFar::Value(_) => claim_value(&evidence.claim(edge.statement()?)?.value, "", labels),
        };
        let wire = PathEdgeWire {
            evidence: witness,
            relation: relation(edge.predicate(), labels)?,
            direction: path_direction(edge.end()),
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
        assertion_times: (!claim.assertion_times.is_empty())
            .then(|| Capped::first_of(claim.assertion_times.iter().copied())),
        currency: currency(claim.currency),
        sources: claim_sources(claim.source_count, claim.sources.iter().copied(), labels)?,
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

fn claim_sources(
    count: u32,
    sources: impl IntoIterator<Item = MemoryId>,
    labels: &ClaimLabels,
) -> Option<ClaimSources> {
    ClaimSources::new(
        count,
        Capped::first_of(sources.into_iter().map(|memory| ClaimSourceWire {
            memory_id: memory.raw(),
            session_ordinal: labels.ordinal(memory),
        })),
    )
    .ok()
}

#[cfg(test)]
mod tests {
    use brain_core::{ClaimModality, Polarity, PredicateId, StatementId};
    use brain_planner::executor::claim_text::{EntityLabel, RelationLabel};
    use brain_protocol::ops::memory::{
        ExchangeMember, MemoryLifecycleWire, MemoryPipelineWire, MemoryResult, MAX_PATH_EDGES,
    };
    use brain_protocol::ops::space_state::{Known, UnknownReason};
    use brain_protocol::MemoryKindWire;

    use super::*;

    fn delivered_memory(id: MemoryId) -> MemoryResult {
        MemoryResult {
            speaker: None,
            memory_id: id.raw(),
            text: String::new(),
            attachments: Vec::new(),
            claims: HitClaims::default(),
            matched_question: None,
            exchange: vec![ExchangeMember {
                memory_id: id.raw(),
                text: String::new(),
                speaker: None,
                attachments: Vec::new(),
                created_at: None,
                ingested_at: 0,
                promoted_assertion: None,
                matched: true,
            }],
            similarity_score: 0.0,
            confidence: 0.0,
            salience_now: 0.0,
            kind: MemoryKindWire::Episodic,
            space_id: [1; 16],
            session_id: 0,
            session_ordinal: None,
            lifecycle: MemoryLifecycleWire::Current,
            counts: Known::Unknown {
                reason: UnknownReason::Unavailable,
            },
            pipeline: MemoryPipelineWire::Settled,
            ingested_at: 0,
            edges: None,
            contributing_retrievers: Vec::new(),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            lsn: 0,
            flags: 1,
            consolidated_at_unix_nanos: None,
            created_at: None,
            promoted_assertion: None,
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        }
    }

    #[test]
    fn checked_recall_frame_withholds_a_value_without_its_sources_or_budget() {
        let source = MemoryId::from_be_bytes([0xaf; 16]);
        let answer = crate::resolution::resolve_passages(&[], Some(10), 0, &[]).unwrap();
        let mut frame = crate::handlers::recall::recall_frame(Vec::new(), &answer, None, None);
        let checked = CheckedAnswerWire::Count {
            count: 2,
            sources: Capped::new(vec![source.raw()]).unwrap(),
        };
        fit_checked_answer(&mut frame, checked.clone(), usize::MAX);
        assert_eq!(
            frame.checked_answer.as_deref(),
            Some(&CheckedAnswerWire::Incomplete {
                reason: CheckedStopWire::SourceUnavailable,
            })
        );
        frame.memories.push(delivered_memory(source));
        fit_checked_answer(&mut frame, checked.clone(), usize::MAX);
        assert_eq!(frame.checked_answer.as_deref(), Some(&checked));
        let limit = encoded_len(&frame);
        fit_checked_answer(&mut frame, checked, limit - 1);
        assert_eq!(
            frame.checked_answer.as_deref(),
            Some(&CheckedAnswerWire::Incomplete {
                reason: CheckedStopWire::PageBudget,
            })
        );
        assert!(!EvidenceCompleteness::resolved(false)
            .with_checked_answer(&frame)
            .is_complete());
    }

    #[test]
    fn checked_recall_path_requires_a_complete_fitted_view() {
        let anchor = EntityId::from_bytes([1; 16]);
        let holder = EntityId::from_bytes([2; 16]);
        let first_source = MemoryId::pack(1, 3, 1);
        let final_source = MemoryId::pack(1, 4, 1);
        let predicate = PredicateId::from(5);
        let mut labels = ClaimLabels::default();
        labels.entities.insert(
            anchor,
            EntityLabel {
                name: Some("x".into()),
                ..EntityLabel::default()
            },
        );
        labels.entities.insert(
            holder,
            EntityLabel {
                name: Some("y".into()),
                ..EntityLabel::default()
            },
        );
        labels.relations.insert(
            predicate,
            RelationLabel {
                label: "p".into(),
                class: RelationClass::Declared,
            },
        );
        let first = StatedClaim {
            statement: StatementId::from([6; 16]),
            holder: Some(holder),
            predicate,
            value: StatementObject::Entity(anchor),
            kind: StatementKind::Fact,
            polarity: Polarity::Affirmed,
            modality: ClaimModality::Actual,
            stated_by: None,
            event_at_unix_nanos: None,
            assertion_times: Vec::new(),
            currency: MemberCurrency::Current,
            source_count: 1,
            sources: vec![first_source],
        };
        let last = StatedClaim {
            statement: StatementId::from([7; 16]),
            value: StatementObject::Value(StatementValue::Integer(12)),
            sources: vec![final_source],
            ..first.clone()
        };
        let first_edge = checked_path_edge(
            &first,
            anchor,
            Some(holder),
            StepEnd::Object,
            first_source,
            &labels,
        )
        .unwrap();
        let last_edge =
            checked_path_edge(&last, holder, None, StepEnd::Subject, final_source, &labels)
                .unwrap();
        let paths =
            checked_recall_path([Some(first_edge.clone()), Some(last_edge.clone())]).unwrap();
        let [path] = &paths[..] else {
            panic!("expected one complete path");
        };
        assert_eq!(path.anchor().entity.id, anchor.to_bytes());
        assert_eq!(path.completion(), PathCompletionWire::Complete);
        assert_eq!(path.score(), 0.0);
        assert_eq!(path.edges()[0].direction, PathDirectionWire::Backward);
        assert_eq!(path.edges()[1].direction, PathDirectionWire::Forward);
        assert_eq!(
            path.answer(),
            Some(&ClaimValueWire::Quantity {
                value: "12".into(),
                high: None,
                unit: None
            })
        );
        for (edge, source) in path.edges().iter().zip([first_source, final_source]) {
            assert_eq!(
                &edge.memories[..],
                &[PathMemoryWire {
                    memory_id: source.raw(),
                    quote: None
                }]
            );
        }

        assert!(checked_recall_path(std::iter::repeat_n(
            Some(first_edge.clone()),
            MAX_PATH_EDGES + 1
        ))
        .is_none());
        labels.relations.remove(&predicate);
        let unlabelled =
            checked_path_edge(&last, holder, None, StepEnd::Subject, final_source, &labels);
        assert!(checked_recall_path([Some(first_edge), unlabelled]).is_none());

        let answer = crate::resolution::resolve_passages(&[], Some(10), 0, &[]).unwrap();
        let mut frame = crate::handlers::recall::recall_frame(
            vec![delivered_memory(first_source)],
            &answer,
            None,
            None,
        );
        fit_checked_paths(&mut frame, paths.clone(), usize::MAX);
        assert!(
            frame.paths.is_empty(),
            "an undelivered source withholds the whole path"
        );
        frame.memories.push(delivered_memory(final_source));
        fit_checked_paths(&mut frame, paths.clone(), usize::MAX);
        assert_eq!(frame.paths, paths);

        let limit = encoded_len(&frame);
        fit_checked_paths(&mut frame, paths.clone(), limit - 1);
        assert!(frame.paths.is_empty());
        fit_checked_paths(&mut frame, paths.clone(), limit);
        assert_eq!(frame.paths, paths);
    }
}
