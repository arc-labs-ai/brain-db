use std::collections::HashMap;

use brain_core::nodes::assertion_derivation::{
    AdmissionReason, AssertionId, ContentHolder, DerivationError, DerivationKey, FactLinkKind,
    PropositionLink, SchemaGenerationId, MAX_DERIVATION_CANDIDATES,
};
use brain_core::nodes::{
    Assertion, AssertionTimeBounds, AttributionAgent, AttributionBasis, CitedValue, Quantity,
    QuantityUnit, QuantityValue, ReferenceLabel, Role, StructuralSlot, Value,
};

type Dependencies = Vec<(usize, AdmissionReason)>;
type TimeOutcome = Result<Option<AssertionTimeBounds>, ReferenceFault>;

#[derive(Clone, Copy)]
pub struct ReferenceFault {
    reason: AdmissionReason,
    target: AssertionId,
}

impl ReferenceFault {
    pub const fn reason(self) -> AdmissionReason {
        self.reason
    }

    pub const fn target(self) -> AssertionId {
        self.target
    }
}

pub struct ValidatedCandidateGraph<'a> {
    key: DerivationKey,
    rows: Vec<&'a Assertion>,
    by_id: HashMap<u32, usize>,
    edges: Vec<Dependencies>,
    checks: Vec<Result<(), ReferenceFault>>,
    order: Vec<usize>,
}

impl<'a> ValidatedCandidateGraph<'a> {
    pub fn new(
        key: DerivationKey,
        schema: SchemaGenerationId,
        rows: impl ExactSizeIterator<Item = &'a Assertion>,
    ) -> Result<Self, DerivationError> {
        Self::build(key, schema, rows, ReferenceChecks::Sealed)
    }

    pub fn for_admission(
        key: DerivationKey,
        schema: SchemaGenerationId,
        rows: impl ExactSizeIterator<Item = &'a Assertion>,
    ) -> Result<Self, DerivationError> {
        Self::build(key, schema, rows, ReferenceChecks::Required)
    }

    fn build(
        key: DerivationKey,
        schema: SchemaGenerationId,
        rows: impl ExactSizeIterator<Item = &'a Assertion>,
        policy: ReferenceChecks,
    ) -> Result<Self, DerivationError> {
        let count = rows.len();
        if count > MAX_DERIVATION_CANDIDATES {
            return Err(DerivationError::Limit {
                rows: "assertion dependencies",
                count,
                limit: MAX_DERIVATION_CANDIDATES,
            });
        }
        let rows: Vec<_> = rows.collect();
        let mut by_id = HashMap::with_capacity(count);
        for (index, row) in rows.iter().enumerate() {
            if row.id() == 0 || row.schema_generation() != schema {
                return Err(DerivationError::AssertionMembership(row.id()));
            }
            if by_id.insert(row.id(), index).is_some() {
                return Err(DerivationError::DuplicateOrdinal(row.id()));
            }
        }
        let quantities: Vec<Vec<_>> = if policy == ReferenceChecks::Sealed {
            rows.iter()
                .map(|row| row_quantities(row).collect())
                .collect()
        } else {
            Vec::new()
        };
        let mut edges = vec![Dependencies::new(); count];
        let mut checks = Vec::with_capacity(count);
        for (index, row) in rows.iter().enumerate() {
            let mut dependency = |id: AssertionId, missing| {
                let fault = |reason| ReferenceFault { reason, target: id };
                if id.memory_id() != key.memory_id() {
                    return Err(fault(AdmissionReason::OutOfScopeReference));
                }
                if id.generation() != key.generation() {
                    return Err(fault(AdmissionReason::StaleReference));
                }
                let target = *by_id.get(&id.ordinal()).ok_or_else(|| fault(missing))?;
                if target == index {
                    return Err(fault(AdmissionReason::CyclicReference));
                }
                edges[index].push((target, missing));
                Ok(target)
            };
            checks.push(check_references(row, &quantities, policy, &mut dependency));
            edges[index].sort_by_key(|&(index, _)| index);
            edges[index].dedup_by_key(|(index, _)| *index);
        }
        let order = dependency_order(&edges);
        refuse_cycles(key, &rows, &edges, &order, &mut checks);
        Ok(Self {
            key,
            rows,
            by_id,
            edges,
            checks,
            order,
        })
    }

    pub fn resolve_times(self) -> Vec<(u32, TimeOutcome)> {
        let mut outcomes = vec![Ok(None); self.rows.len()];
        for index in self.order {
            outcomes[index] = self.checks[index].and_then(|()| {
                if let Some(&(dependency, reason)) = self.edges[index]
                    .iter()
                    .find(|&&(dependency, _)| outcomes[dependency].is_err())
                {
                    return Err(ReferenceFault {
                        reason,
                        target: self.key.assertion_id(self.rows[dependency].id()),
                    });
                }
                Ok(self.rows[index].time().map(|time| {
                    time.resolve(|id| outcomes[*self.by_id.get(&id.ordinal())?].ok()?)
                }))
            });
        }
        self.rows
            .into_iter()
            .zip(outcomes)
            .map(|(row, result)| (row.id(), result))
            .collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReferenceChecks {
    Required,
    Sealed,
}

fn slotted_fillers(row: &Assertion) -> impl Iterator<Item = (StructuralSlot, &CitedValue)> {
    row.roles()
        .iter()
        .map(|role| (role.slot(), role.filler()))
        .chain(
            row.circumstances()
                .iter()
                .map(|circumstance| (circumstance.slot(), circumstance.filler())),
        )
}

/// The propositions `row` embeds, each linked with the child `child` finds by its ordinal; a
/// child outside the set links nothing.
pub fn proposition_links<'a>(
    parent: u32,
    row: &'a Assertion,
    child: impl Fn(u32) -> Option<&'a Assertion> + 'a,
) -> impl Iterator<Item = PropositionLink> + 'a {
    let stance = (parent, row.polarity(), row.modality());
    slotted_fillers(row).filter_map(move |(slot, filler)| match filler.value {
        Value::Assertion(target) if slot.embeds_proposition() => {
            let ordinal = target.ordinal();
            let content = child(ordinal)?;
            Some(PropositionLink::framed(
                stance,
                content_holder(row, content),
                slot,
                (ordinal, content.modality()),
            ))
        }
        _ => None,
    })
}

/// Who holds the content `frame` embeds, as the composer labels the frame and the content:
/// an agent when the frame's subject refers to anyone (an entity, the speaker, a name or a
/// pro-form), or when either attribution names a holder other than the source's creator or
/// presents the claim as reported or inferred; otherwise the source itself.
///
/// - Clinical note "It turned out Maria's biopsy was benign" → the source.
/// - Email "Mia says the gate failed" → Mia, an agent.
fn content_holder(frame: &Assertion, content: &Assertion) -> ContentHolder {
    let names_agent = frame.roles().iter().any(|role| match role {
        Role::Subject(filler) => {
            matches!(filler.value, Value::Entity { .. })
                || filler
                    .reference
                    .is_some_and(|reference| reference.label() != ReferenceLabel::Described)
        }
        _ => false,
    });
    let attributed = frame
        .attribution()
        .iter()
        .chain(content.attribution())
        .any(|step| {
            !matches!(
                step.agent,
                AttributionAgent::Creator | AttributionAgent::SegmentCreator
            ) || matches!(
                step.basis,
                AttributionBasis::Reported | AttributionBasis::Inferred
            )
        });
    if names_agent || attributed {
        ContentHolder::Agent
    } else {
        ContentHolder::Source
    }
}

pub fn validate_source(row: &Assertion, text: &str) -> Result<(), AdmissionReason> {
    let invalid = AdmissionReason::InvalidCitation;
    row.span().slice(text).map_err(|_| invalid)?;
    if let Some(predicate) = row.predicate() {
        predicate.validate_for_text(text).map_err(|_| invalid)?;
    }
    for step in row.attribution() {
        if let Some(span) = step.span {
            span.slice(text).map_err(|_| invalid)?;
        }
    }
    for (_, filler) in slotted_fillers(row) {
        filler.validate_for_text(text).map_err(|_| invalid)?;
        if let Value::Time(time) = &filler.value {
            time.validate_for_text(text).map_err(|_| invalid)?;
        }
    }
    Ok(())
}

fn check_references(
    row: &Assertion,
    quantities: &[Vec<&Quantity>],
    policy: ReferenceChecks,
    dependency: &mut impl FnMut(AssertionId, AdmissionReason) -> Result<usize, ReferenceFault>,
) -> Result<(), ReferenceFault> {
    if policy == ReferenceChecks::Sealed {
        for link in row.links() {
            dependency(link.target, AdmissionReason::InvalidLink)?;
        }
    }
    for (slot, filler) in slotted_fillers(row) {
        match &filler.value {
            Value::Assertion(id)
                if policy == ReferenceChecks::Sealed || !slot.embeds_proposition() =>
            {
                dependency(*id, AdmissionReason::InvalidReference)?;
            }
            Value::Time(time) => {
                if let Some(anchor) = time.anchor() {
                    dependency(anchor.target(), AdmissionReason::InvalidTimeAnchor)?;
                }
            }
            Value::Quantity(quantity) if policy == ReferenceChecks::Sealed => {
                if let Some(reference) = quantity.subset_of() {
                    let reason = AdmissionReason::InvalidQuantityReference;
                    let fault = ReferenceFault {
                        reason,
                        target: reference.assertion,
                    };
                    let total = quantities[dependency(reference.assertion, reason)?]
                        .get(usize::from(reference.ordinal))
                        .ok_or(fault)?;
                    check_subset(quantity, total)
                        .map_err(|reason| ReferenceFault { reason, ..fault })?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn row_quantities(row: &Assertion) -> impl Iterator<Item = &Quantity> {
    slotted_fillers(row).filter_map(|(_, filler)| match &filler.value {
        Value::Quantity(quantity) => Some(quantity.as_ref()),
        _ => None,
    })
}

/// Fact links are optional. Required dependencies determine admission before link targets are checked.
pub fn invalid_fact_links<'a>(
    key: DerivationKey,
    rows: impl Iterator<Item = &'a Assertion>,
) -> Vec<(u32, FactLinkKind, AssertionId)> {
    let rows: Vec<_> = rows.collect();
    let by_id: HashMap<_, _> = rows
        .iter()
        .enumerate()
        .map(|(index, row)| (key.assertion_id(row.id()), index))
        .collect();
    let mut invalid = Vec::new();
    let mut optional = Vec::new();
    let mut edges = vec![Dependencies::new(); rows.len()];
    for (index, row) in rows.iter().enumerate() {
        let mut add = |id, subset: Option<(&Quantity, u16)>, kind| {
            let target = by_id.get(&id).copied().filter(|target| *target != index);
            let target = target.filter(|&target| {
                subset.is_none_or(|(quantity, ordinal)| {
                    row_quantities(rows[target])
                        .nth(usize::from(ordinal))
                        .is_some_and(|total| check_subset(quantity, total).is_ok())
                })
            });
            if let Some(target) = target {
                edges[index].push((target, AdmissionReason::InvalidReference));
                if let Some(kind) = kind {
                    optional.push((index, target, kind, id));
                }
            } else if let Some(kind) = kind {
                invalid.push((row.id(), kind, id));
            }
        };
        for link in row.links() {
            add(link.target, None, Some(FactLinkKind::Ordinary));
        }
        for (slot, filler) in slotted_fillers(row) {
            match &filler.value {
                Value::Assertion(id) => add(
                    *id,
                    None,
                    slot.embeds_proposition()
                        .then_some(FactLinkKind::Proposition),
                ),
                Value::Quantity(quantity) => {
                    if let Some(reference) = quantity.subset_of() {
                        add(
                            reference.assertion,
                            Some((quantity, reference.ordinal)),
                            Some(FactLinkKind::QuantitySubset),
                        );
                    }
                }
                Value::Time(time) => {
                    if let Some(anchor) = time.anchor() {
                        add(anchor.target(), None, None);
                    }
                }
                _ => {}
            }
        }
    }
    let order = dependency_order(&edges);
    let components = components(&edges, &order);
    invalid.extend(optional.into_iter().filter_map(|(from, to, kind, id)| {
        (components[from] == components[to]).then_some((rows[from].id(), kind, id))
    }));
    invalid.sort_unstable();
    invalid.dedup();
    invalid
}

fn check_subset(subset: &Quantity, total: &Quantity) -> Result<(), AdmissionReason> {
    let compatible_units =
        |left: &QuantityUnit, right: &QuantityUnit| match (&left.code, &right.code) {
            (Some(left), Some(right)) => left == right,
            _ => left.text == right.text,
        };
    if subset.property() != total.property()
        || !compatible_units(subset.unit(), total.unit())
        || QuantityValue::compare_decimals(
            quantity_upper(subset.value()),
            quantity_upper(total.value()),
        )
        .map_or(true, |order| order.is_gt())
    {
        return Err(AdmissionReason::InvalidQuantityReference);
    }
    Ok(())
}

fn quantity_upper(value: &QuantityValue) -> &str {
    match value {
        QuantityValue::Value(value) => value,
        QuantityValue::Range { high, .. } => high,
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
            if let Some(&(dependency, _)) = edges[*node].get(*next) {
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

fn refuse_cycles(
    key: DerivationKey,
    rows: &[&Assertion],
    edges: &[Dependencies],
    order: &[usize],
    checks: &mut [Result<(), ReferenceFault>],
) {
    let components = components(edges, order);
    for (node, dependencies) in edges.iter().enumerate() {
        if let Some(&(target, _)) = dependencies
            .iter()
            .find(|&&(target, _)| components[target] == components[node])
        {
            checks[node] = Err(ReferenceFault {
                reason: AdmissionReason::CyclicReference,
                target: key.assertion_id(rows[target].id()),
            });
        }
    }
}

fn components(edges: &[Dependencies], order: &[usize]) -> Vec<usize> {
    let mut dependents = vec![Vec::new(); edges.len()];
    for (index, dependencies) in edges.iter().enumerate() {
        for &(dependency, _) in dependencies {
            dependents[dependency].push(index);
        }
    }
    let mut visited = vec![false; edges.len()];
    let mut stack = Vec::new();
    let mut component_roots = vec![usize::MAX; edges.len()];
    for &root in order.iter().rev() {
        if std::mem::replace(&mut visited[root], true) {
            continue;
        }
        stack.push(root);
        while let Some(node) = stack.pop() {
            component_roots[node] = root;
            for &dependent in &dependents[node] {
                if !std::mem::replace(&mut visited[dependent], true) {
                    stack.push(dependent);
                }
            }
        }
    }
    component_roots
}
