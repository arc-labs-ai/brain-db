use std::collections::HashMap;

use brain_core::nodes::assertion::AssertionTime;
use brain_core::nodes::assertion_derivation::{
    AdmissionReason, CandidateOutcome, ComposedAssertions, DetectedSpans, ProposedTime,
    ProposedTimeUse, VerifiedCitation,
};
use brain_core::nodes::source_context::SourceContext;
use brain_core::time::{
    resolve_in_calendar, AnchorFailure, EventTime, Hemisphere, RelativeAnchor, RelativeTimeAnchor,
    SourceTime, Span, TimeExpression, UnknownTimeReason, ZoneOffset,
};
use smallvec::SmallVec;

type TimeOutcome = Result<AssertionTime, AdmissionReason>;
type Dependencies = SmallVec<[usize; 3]>;

pub struct ValidatedCandidateGraph<'a> {
    composed: &'a ComposedAssertions,
    times: Vec<Result<CandidateTimes<'a>, AdmissionReason>>,
    order: Vec<usize>,
}

impl<'a> ValidatedCandidateGraph<'a> {
    pub fn new(composed: &'a ComposedAssertions, text: &str, findings: &DetectedSpans) -> Self {
        let rows = composed.as_slice();
        let by_ordinal: HashMap<_, _> = rows
            .iter()
            .enumerate()
            .map(|(index, row)| (row.ordinal, index))
            .collect();
        let mut times: Vec<_> = rows
            .iter()
            .map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => {
                    CandidateTimes::new(candidate.times(), text, findings, &by_ordinal)
                }
                CandidateOutcome::Rejected(reason) => {
                    Err(AdmissionReason::ComposeRejected(*reason))
                }
            })
            .collect();
        let edges: Vec<_> = times
            .iter()
            .map(|candidate| {
                candidate
                    .as_ref()
                    .ok()
                    .into_iter()
                    .flat_map(CandidateTimes::dependencies)
                    .collect()
            })
            .collect();
        let order = dependency_order(&edges);
        refuse_cycles(&edges, &order, &mut times);
        Self {
            composed,
            times,
            order,
        }
    }

    pub fn resolve_times(
        self,
        source: Option<&SourceContext>,
        mut check_admission: impl FnMut(u32, &AssertionTime) -> Result<(), AdmissionReason>,
    ) -> Vec<(u32, TimeOutcome)> {
        let rows = self.composed.as_slice();
        let calendar = Calendar {
            said_at: source.and_then(SourceContext::said_at),
            hemisphere: source
                .and_then(SourceContext::locale)
                .and_then(|locale| locale.region())
                .and_then(Hemisphere::from_region),
        };
        let mut events = vec![None; rows.len()];
        let mut outcomes = vec![None; rows.len()];
        for index in self.order {
            let outcome = self.times[index].as_ref().map_err(|reason| *reason);
            outcomes[index] = Some(outcome.and_then(|times| {
                let event = times
                    .event
                    .as_ref()
                    .map(|time| time.resolve(&calendar, &events))
                    .unwrap_or_else(|| {
                        ResolvedEvent::from(EventTime::Unknown(UnknownTimeReason::NoExpression))
                    });
                let validity = times
                    .validity
                    .as_ref()
                    .map(|time| time.resolve(&calendar, &events).time);
                let time = AssertionTime::new(event.time, validity)
                    .map_err(|_| AdmissionReason::InvalidAssertion)?;
                check_admission(rows[index].ordinal, &time)?;
                events[index] = Some(event);
                Ok(time)
            }));
        }
        rows.iter()
            .zip(outcomes)
            .filter_map(|(row, outcome)| match row.outcome {
                CandidateOutcome::Decoded(_) => {
                    Some((row.ordinal, outcome.expect("every candidate was visited")))
                }
                CandidateOutcome::Rejected(_) => None,
            })
            .collect()
    }
}

#[derive(Default)]
struct CandidateTimes<'a> {
    event: Option<CheckedTime<'a>>,
    validity: Option<CheckedTime<'a>>,
}

impl<'a> CandidateTimes<'a> {
    fn new(
        proposed: &'a [ProposedTime],
        text: &str,
        findings: &DetectedSpans,
        by_ordinal: &HashMap<u32, usize>,
    ) -> Result<Self, AdmissionReason> {
        let mut times = Self::default();
        for proposal in proposed {
            let time = CheckedTime::new(proposal, text, findings, by_ordinal)?;
            let axis = match proposal {
                ProposedTime::Expression {
                    use_as: ProposedTimeUse::ValidFrom | ProposedTimeUse::ValidUntil,
                    ..
                }
                | ProposedTime::BetweenAssertions { .. } => &mut times.validity,
                _ => &mut times.event,
            };
            if axis.replace(time).is_some() {
                return Err(AdmissionReason::InvalidAssertion);
            }
        }
        Ok(times)
    }

    fn dependencies(&self) -> impl Iterator<Item = usize> + '_ {
        self.event
            .iter()
            .chain(&self.validity)
            .flat_map(CheckedTime::dependencies)
            .flatten()
    }
}

enum CheckedTime<'a> {
    Expression {
        expression: &'a TimeExpression,
        use_as: ProposedTimeUse,
        local: Option<LocalReference>,
    },
    Between {
        start: LocalReference,
        end: LocalReference,
        quote: Span,
    },
    After {
        anchor: LocalReference,
        quote: Span,
    },
    ObservedAsOf,
    Unanchored,
}

impl<'a> CheckedTime<'a> {
    fn new(
        proposal: &'a ProposedTime,
        text: &str,
        findings: &DetectedSpans,
        by_ordinal: &HashMap<u32, usize>,
    ) -> Result<Self, AdmissionReason> {
        let quote = proposal
            .verify_quote(findings, text)
            .map_err(|_| AdmissionReason::InvalidCitation)?;
        let required_quote = || {
            quote
                .map(VerifiedCitation::span)
                .ok_or(AdmissionReason::InvalidCitation)
        };
        let reference = |ordinal| {
            let index = *by_ordinal
                .get(&ordinal)
                .ok_or(AdmissionReason::InvalidReference)?;
            Ok(LocalReference { ordinal, index })
        };
        Ok(match proposal {
            ProposedTime::Expression {
                expression, use_as, ..
            } => Self::Expression {
                expression,
                use_as: *use_as,
                local: match expression.relative_anchor() {
                    Some(RelativeAnchor::Assertion(ordinal)) => Some(reference(ordinal)?),
                    _ => None,
                },
            },
            ProposedTime::BetweenAssertions { start, end, .. } => Self::Between {
                start: reference(*start)?,
                end: reference(*end)?,
                quote: required_quote()?,
            },
            ProposedTime::AfterAssertion { anchor, .. } => Self::After {
                anchor: reference(*anchor)?,
                quote: required_quote()?,
            },
            ProposedTime::ObservedAsOf => Self::ObservedAsOf,
            ProposedTime::Unanchored { .. } => Self::Unanchored,
        })
    }

    fn dependencies(&self) -> [Option<usize>; 2] {
        match self {
            Self::Expression { local, .. } => [local.map(|reference| reference.index), None],
            Self::Between { start, end, .. } => [Some(start.index), Some(end.index)],
            Self::After { anchor, .. } => [Some(anchor.index), None],
            Self::ObservedAsOf | Self::Unanchored => [None, None],
        }
    }

    fn resolve(&self, calendar: &Calendar<'_>, events: &[Option<ResolvedEvent>]) -> ResolvedEvent {
        match *self {
            Self::Expression {
                expression,
                use_as,
                local,
            } => {
                let relative = local.and_then(|reference| reference.anchor(events));
                let time = resolve_in_calendar(
                    expression,
                    calendar.said_at,
                    relative.map(|(anchor, _)| anchor),
                    calendar.hemisphere,
                );
                let zone = match expression.relative_anchor() {
                    Some(RelativeAnchor::SaidAt) => calendar.said_at.and_then(|time| time.zone()),
                    Some(RelativeAnchor::Assertion(_)) => relative.and_then(|(_, zone)| zone),
                    None => None,
                };
                let time = match use_as {
                    ProposedTimeUse::Event => time,
                    ProposedTimeUse::ValidFrom => time.valid_from(),
                    ProposedTimeUse::ValidUntil => time.valid_until(),
                };
                ResolvedEvent { time, zone }
            }
            Self::Between { start, end, quote } => {
                let time = match (start.anchor(events), end.anchor(events)) {
                    (Some((start, _)), Some((end, _))) => start.between(end, quote),
                    _ => missing_anchor(),
                };
                time.into()
            }
            Self::After { anchor, quote } => match anchor.anchor(events) {
                Some((anchor, zone)) => ResolvedEvent {
                    time: anchor.after(quote),
                    zone,
                },
                None => missing_anchor().into(),
            },
            Self::ObservedAsOf => EventTime::observed_as_of(calendar.said_at).into(),
            Self::Unanchored => missing_anchor().into(),
        }
    }
}

fn missing_anchor() -> EventTime {
    EventTime::Unknown(UnknownTimeReason::MissingAnchor(AnchorFailure::Absent))
}

struct Calendar<'a> {
    said_at: Option<&'a SourceTime>,
    hemisphere: Option<Hemisphere>,
}

#[derive(Clone, Copy)]
struct LocalReference {
    ordinal: u32,
    index: usize,
}

impl LocalReference {
    fn anchor(
        self,
        events: &[Option<ResolvedEvent>],
    ) -> Option<(RelativeTimeAnchor, Option<ZoneOffset>)> {
        let ResolvedEvent { time, zone } = events[self.index]?;
        Some((
            RelativeTimeAnchor::new(self.ordinal, time, zone).ok()?,
            zone,
        ))
    }
}

#[derive(Clone, Copy)]
struct ResolvedEvent {
    time: EventTime,
    zone: Option<ZoneOffset>,
}

impl From<EventTime> for ResolvedEvent {
    fn from(time: EventTime) -> Self {
        Self { time, zone: None }
    }
}

fn dependency_order(edges: &[Dependencies]) -> Vec<usize> {
    let mut visited = vec![false; edges.len()];
    let mut order = Vec::with_capacity(edges.len());
    let mut stack = Vec::new();
    for root in 0..edges.len() {
        if std::mem::replace(&mut visited[root], true) {
            continue;
        }
        stack.push((root, 0));
        while let Some((node, next)) = stack.last_mut() {
            if let Some(&dependency) = edges[*node].get(*next) {
                *next += 1;
                if !std::mem::replace(&mut visited[dependency], true) {
                    stack.push((dependency, 0));
                }
            } else {
                order.push(*node);
                stack.pop();
            }
        }
    }
    order
}

/// A rejected cycle leaves its dependents eligible with missing anchors.
fn refuse_cycles(
    edges: &[Dependencies],
    order: &[usize],
    times: &mut [Result<CandidateTimes<'_>, AdmissionReason>],
) {
    let mut dependents = vec![Vec::new(); edges.len()];
    for (index, dependencies) in edges.iter().enumerate() {
        for &dependency in dependencies {
            dependents[dependency].push(index);
        }
    }
    let mut visited = vec![false; edges.len()];
    let mut stack = Vec::new();
    let mut component = Vec::new();
    for &root in order.iter().rev() {
        if std::mem::replace(&mut visited[root], true) {
            continue;
        }
        component.clear();
        stack.push(root);
        while let Some(node) = stack.pop() {
            component.push(node);
            for &dependent in &dependents[node] {
                if !std::mem::replace(&mut visited[dependent], true) {
                    stack.push(dependent);
                }
            }
        }
        if component.len() > 1 || edges[root].contains(&root) {
            for &node in &component {
                times[node] = Err(AdmissionReason::CyclicReference);
            }
        }
    }
}
