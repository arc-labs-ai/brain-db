//! Required reads contain checked row plans for one interpretation.

use std::collections::BTreeSet;

use crate::query::{
    CandidateCoverage, EvidenceProjection, Expr, Field, IdentityType, JoinKey, JoinKind,
    OccurrenceTimePredicate, Operand, PathSemantics, Projection, RelationOccurrence, RowOperator,
    RowPlan, RowPlanError, RowStream, Scalar, ScalarType, Var,
};

use super::{equal, filter, unvisited};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequiredProjection {
    Claims,
    Path,
    Set,
    Aggregate,
    Event,
}

#[derive(Debug, Eq, PartialEq)]
pub struct RequiredIntent {
    projection: RequiredProjection,
    alternatives: Box<[RowPlan]>,
}

#[derive(Debug, thiserror::Error)]
pub enum IntentError {
    #[error(transparent)]
    Rows(#[from] RowPlanError),
    #[error("a required interpretation needs at least one alternative")]
    Empty,
    #[error(
        "required alternatives must produce the same shape, in the same scope, with exact coverage"
    )]
    AlternativeContract,
    #[error("a declared operand must read exactly one relation occurrence")]
    OperandOccurrence,
    #[error("relation occurrence {0:?} is repeated in the ordered path")]
    RepeatedOccurrence(RelationOccurrence),
}

impl RequiredIntent {
    /// Each alternative is a declared disjunct of the same interpretation.
    pub fn new(
        projection: RequiredProjection,
        alternatives: Vec<RowPlan>,
    ) -> Result<Self, IntentError> {
        let first = alternatives.first().ok_or(IntentError::Empty)?.contract();
        if alternatives.iter().any(|alternative| {
            let candidate = alternative.contract();
            candidate.scope() != first.scope()
                || candidate.shape() != first.shape()
                || !Self::is_required(alternative)
        }) {
            return Err(IntentError::AlternativeContract);
        }
        Ok(Self {
            projection,
            alternatives: alternatives.into_boxed_slice(),
        })
    }

    pub fn one(projection: RequiredProjection, plan: RowPlan) -> Result<Self, RowPlanError> {
        if !Self::is_required(&plan) {
            return Err(RowPlanError::IncompleteSetInput);
        }
        Ok(Self {
            projection,
            alternatives: Box::new([plan]),
        })
    }

    fn is_required(plan: &RowPlan) -> bool {
        let contract = plan.contract();
        contract.stream() == &RowStream::Projected
            && contract.coverage() == CandidateCoverage::Exact
            && !contract.is_display_limited()
            && !contract.occurrences().is_empty()
    }

    pub fn projection(&self) -> RequiredProjection {
        self.projection
    }

    pub fn alternatives(&self) -> &[RowPlan] {
        &self.alternatives
    }

    pub fn into_alternatives(self) -> Box<[RowPlan]> {
        self.alternatives
    }
}

/// The source and constraints of a single, explicitly identified relation occurrence.
pub struct DeclaredOccurrence {
    rows: RowPlan,
    id: RelationOccurrence,
}

impl DeclaredOccurrence {
    pub fn new(rows: RowPlan) -> Result<Self, IntentError> {
        let &[id] = rows.contract().occurrences() else {
            return Err(IntentError::OperandOccurrence);
        };
        if !matches!(
            rows.operator(),
            RowOperator::Scan(_) | RowOperator::Seek { .. }
        ) {
            return Err(IntentError::OperandOccurrence);
        }
        Ok(Self { rows, id })
    }

    pub fn constrain(mut self, predicate: Expr) -> Result<Self, RowPlanError> {
        self.rows = filter(self.rows.contract().scope(), predicate, self.rows)?;
        Ok(self)
    }

    /// Equality binds a declared endpoint, predicate, class, literal, polarity, or modality.
    pub fn bind(self, field: Var, value: Scalar) -> Result<Self, RowPlanError> {
        self.constrain(equal(field, value))
    }

    pub fn time(
        self,
        field: Var,
        predicate: OccurrenceTimePredicate,
    ) -> Result<Self, RowPlanError> {
        self.constrain(Expr::OccurrenceTime(predicate, field))
    }

    pub fn into_rows(self) -> RowPlan {
        self.rows
    }

    pub fn orient(self, entry: Var, exit: Var) -> Result<DeclaredHop, RowPlanError> {
        let shape = self.rows.contract().shape();
        let identity = ScalarType::Identity(IdentityType::Entity);
        identity.require(shape.field(entry)?.scalar_type())?;
        let exit_field = shape.field(exit)?;
        if entry == exit {
            return Err(RowPlanError::InvalidExpansion);
        }
        Ok(DeclaredHop {
            operand: self,
            entry,
            exit,
            exit_field,
        })
    }
}

/// Ordered path operands carry their own explicit entry and exit roles.
pub struct DeclaredHop {
    operand: DeclaredOccurrence,
    entry: Var,
    exit: Var,
    exit_field: Field,
}

impl DeclaredHop {
    pub fn path(
        first: Self,
        rest: impl IntoIterator<Item = Self>,
        semantics: PathSemantics,
        values: Vec<Var>,
    ) -> Result<RowPlan, IntentError> {
        let scope = first.operand.rows.contract().scope();
        let mut seen = BTreeSet::from([first.operand.id]);
        let mut occurrences = vec![first.operand.id];
        let mut visited = vec![first.entry];
        let identity = ScalarType::Identity(IdentityType::Entity);
        let mut endpoint = first.exit;
        let mut endpoint_type = first.exit_field.scalar_type();
        let first_check = first.path_check(semantics, &visited);
        let mut rows = first.operand.rows;
        if let Some(check) = first_check {
            rows = filter(scope, check, rows)?;
        }
        visited.push(endpoint);
        for hop in rest {
            identity
                .require(endpoint_type)
                .map_err(RowPlanError::from)?;
            if !seen.insert(hop.operand.id) {
                return Err(IntentError::RepeatedOccurrence(hop.operand.id));
            }
            occurrences.push(hop.operand.id);
            rows = RowPlan::new(
                scope,
                RowOperator::Join {
                    kind: JoinKind::Inner,
                    keys: Box::new([JoinKey {
                        left: endpoint,
                        right: hop.entry,
                    }]),
                    residual: hop.path_check(semantics, &visited),
                },
                vec![rows, hop.operand.rows],
            )?;
            endpoint = hop.exit;
            endpoint_type = hop.exit_field.scalar_type();
            visited.push(endpoint);
        }
        Ok(RowPlan::new(
            scope,
            RowOperator::Project(Projection {
                values: values.into_boxed_slice(),
                premise: Box::new([]),
                evidence: EvidenceProjection::Occurrences(occurrences.into_boxed_slice()),
            }),
            vec![rows],
        )?)
    }

    fn path_check(&self, semantics: PathSemantics, visited: &[Var]) -> Option<Expr> {
        if semantics != PathSemantics::Simple
            || self.exit_field.scalar_type() != ScalarType::Identity(IdentityType::Entity)
        {
            return None;
        }
        let fresh = unvisited(self.exit, visited);
        if self.exit_field.nullable() {
            Some(Expr::Or(Box::new([
                Expr::IsNull(Operand::Field(self.exit)),
                fresh,
            ])))
        } else {
            Some(fresh)
        }
    }
}
