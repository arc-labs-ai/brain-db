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
//! The graph walk's paths go beside them: each path from its anchor, every
//! edge with its claim's relation, direction, ends and the admitted memories
//! that cite it with their quotes. A path whose relation was not labelled, or
//! that does not fit the wire's bounds, is not sent.

mod sets;

use brain_core::{EntityId, MemoryId, StatementKind, StatementObject, StatementValue};
use brain_metadata::query_access::{ReadBudget, ScopedRead};
use brain_metadata::sets::MemberCurrency;
use brain_metadata::{StepEnd, StepFar, VersionRow};
use brain_planner::executor::claim_text::{
    claim_modality, claim_object_display, ClaimLabels, MatchedStatement, RelationClass, StatedClaim,
};
use brain_planner::executor::{
    ExactRecallMetrics, RecallEvidence, RecalledWalk, ResidentRecallRead, WalkCompletion, WalkPath,
    WalkStop,
};
use brain_planner::query::{
    PulledRow, QueryFault, ReadDomain, ReadGrant, ReadOutcome, Witness, WorkBudget,
};
use brain_planner::resolution::CellReading;
use brain_protocol::envelope::response::{RecallResponseFrame, RecallTraceStatementSource};
use brain_protocol::ops::memory::{
    Capped, ClaimCurrencyWire, ClaimKindWire, ClaimRelationWire, ClaimSourceWire, ClaimSources,
    ClaimValueWire, EntityRefWire, EvidenceBoundError, HitClaim, HitClaims, PathAnchorWire,
    PathCompletionWire, PathDirectionWire, PathEdgeWire, PathMemoryWire, PathStopWire, PathView,
    Paths, PropertyCardinalityWire, RecallTraceWalk, RecallTraceWalkDepth, RecallTraceWalkPath,
    RecallTraceWalkRefusals, RecallTraceWalkStop, RelationClassWire, MAX_PATHS,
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
    let (paths, walk, deadline) = frame_paths(evidence, frame.trace.is_some());
    frame.paths = paths;
    if let Some(trace) = &mut frame.trace {
        trace.walk = walk;
    }
    deadline
}

/// Sets share the bytes left by all other public evidence and degradation fields.
pub fn attach_sets(frame: &mut RecallResponseFrame, evidence: &RecallEvidence) {
    let (sets, omitted) = sets::frame_sets(evidence, frame);
    frame.sets = sets;
    if let Some(trace) = &mut frame.trace {
        trace.diagnostics.omitted_evidence = omitted;
    }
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
    use brain_protocol::ops::memory::{AssertionPathEdgeWire, PathEdgeEvidenceWire};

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
