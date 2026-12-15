use std::collections::HashMap;

use brain_core::nodes::assertion_derivation::{
    AdmissionReason, AssertionId, DerivationError, DerivationKey, SchemaGenerationId,
    MAX_DERIVATION_CANDIDATES,
};
use brain_core::nodes::{
    Assertion, AssertionTimeBounds, CitedValue, Quantity, QuantityUnit, QuantityValue, Value,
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
        let quantities: Vec<Vec<_>> = rows
            .iter()
            .map(|row| {
                values(row)
                    .filter_map(|value| match value {
                        Value::Quantity(quantity) => Some(quantity.as_ref()),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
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
            checks.push(check_references(row, &quantities, &mut dependency));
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

fn values(row: &Assertion) -> impl Iterator<Item = &Value> {
    fillers(row).map(|filler| &filler.value)
}

fn fillers(row: &Assertion) -> impl Iterator<Item = &CitedValue> {
    row.roles().iter().map(|role| role.filler()).chain(
        row.circumstances()
            .iter()
            .map(|circumstance| circumstance.filler()),
    )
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
    for filler in fillers(row) {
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
    dependency: &mut impl FnMut(AssertionId, AdmissionReason) -> Result<usize, ReferenceFault>,
) -> Result<(), ReferenceFault> {
    for link in row.links() {
        dependency(link.target, AdmissionReason::InvalidLink)?;
    }
    for value in values(row) {
        match value {
            Value::Assertion(id) => {
                dependency(*id, AdmissionReason::InvalidReference)?;
            }
            Value::Time(time) => {
                if let Some(anchor) = time.anchor() {
                    dependency(anchor.target(), AdmissionReason::InvalidTimeAnchor)?;
                }
            }
            Value::Quantity(quantity) => {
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
            Value::Entity { .. } | Value::Literal(_) => {}
        }
    }
    Ok(())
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
    let mut dependents = vec![Vec::new(); edges.len()];
    for (index, dependencies) in edges.iter().enumerate() {
        for &(dependency, _) in dependencies {
            dependents[dependency].push(index);
        }
    }
    let mut visited = vec![false; edges.len()];
    let mut stack = Vec::new();
    let mut component = Vec::new();
    let mut component_roots = vec![usize::MAX; edges.len()];
    for &root in order.iter().rev() {
        if std::mem::replace(&mut visited[root], true) {
            continue;
        }
        component.clear();
        stack.push(root);
        while let Some(node) = stack.pop() {
            component.push(node);
            component_roots[node] = root;
            for &dependent in &dependents[node] {
                if !std::mem::replace(&mut visited[dependent], true) {
                    stack.push(dependent);
                }
            }
        }
        if component.len() > 1 {
            for &node in &component {
                let target = edges[node]
                    .iter()
                    .find(|&&(target, _)| component_roots[target] == root)
                    .expect("cycle member has an edge within its component")
                    .0;
                checks[node] = Err(ReferenceFault {
                    reason: AdmissionReason::CyclicReference,
                    target: key.assertion_id(rows[target].id()),
                });
            }
        }
    }
}
