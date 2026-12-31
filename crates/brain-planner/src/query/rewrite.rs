use super::{Filter, LogicalPlan, NonZeroUsize, RowPredicateSummary, MAX_LOGICAL_K};

impl LogicalPlan {
    /// Normalize filters and size ranked probes from their nearest enclosing limit.
    /// A pushed filter on a probe restricts the rows eligible for its top-k.
    #[must_use]
    pub fn rewrite(self, fusion_window: NonZeroUsize) -> Self {
        Rewriter { fusion_window }.plan(self, None)
    }
}

struct Rewriter {
    fusion_window: NonZeroUsize,
}

impl Rewriter {
    fn plan(&self, plan: LogicalPlan, lane_k: Option<NonZeroUsize>) -> LogicalPlan {
        use LogicalPlan::*;

        match plan {
            Filter(node) => {
                if node.predicate == RowPredicateSummary::Contradictory {
                    return Empty(super::Empty {
                        scope: node.input.scope(),
                    });
                }
                Self::filter(self.plan(*node.input, lane_k), node.predicate)
            }
            Fuse(mut node) => {
                node.inputs = node
                    .inputs
                    .into_vec()
                    .into_iter()
                    .map(|input| self.plan(input, lane_k))
                    .collect();
                if node.inputs.iter().all(|input| matches!(input, Empty(_))) {
                    return Empty(super::Empty { scope: node.scope });
                }
                Fuse(node)
            }
            AnnTopK(mut node) => {
                node.k = lane_k.unwrap_or(node.k);
                AnnTopK(node)
            }
            LexicalTopK(mut node) => {
                node.k = lane_k.unwrap_or(node.k);
                LexicalTopK(node)
            }
            Limit(super::Limit { input, limit }) => {
                let width = limit
                    .saturating_mul(self.fusion_window)
                    .min(NonZeroUsize::new(MAX_LOGICAL_K).expect("positive candidate cap"));
                self.unary(*input, Some(width), |input| {
                    Limit(super::Limit { input, limit })
                })
            }
            Hydrate(super::Hydrate {
                input,
                include_edges,
            }) => self.unary(*input, lane_k, |input| {
                Hydrate(super::Hydrate {
                    input,
                    include_edges,
                })
            }),
            GraphExpand(super::GraphExpand {
                input,
                depth,
                fanout,
            }) => self.unary(*input, lane_k, |input| {
                GraphExpand(super::GraphExpand {
                    input,
                    depth,
                    fanout,
                })
            }),
            Rerank(super::Rerank { input, k }) => {
                self.unary(*input, lane_k, |input| Rerank(super::Rerank { input, k }))
            }
            Diversify(super::Diversify { input, k }) => self.unary(*input, lane_k, |input| {
                Diversify(super::Diversify { input, k })
            }),
            Empty(_) | ScopeScan(_) | ClaimLookup(_) | TxnOverlay(_) | Rows(_) => plan,
        }
    }

    fn unary(
        &self,
        input: LogicalPlan,
        lane_k: Option<NonZeroUsize>,
        wrap: impl FnOnce(Box<LogicalPlan>) -> LogicalPlan,
    ) -> LogicalPlan {
        match self.plan(input, lane_k) {
            empty @ LogicalPlan::Empty(_) => empty,
            input => wrap(Box::new(input)),
        }
    }

    fn filter(input: LogicalPlan, predicate: RowPredicateSummary) -> LogicalPlan {
        if predicate == RowPredicateSummary::Unfiltered {
            return input;
        }

        match input {
            LogicalPlan::Empty(_) => input,
            LogicalPlan::Filter(ref node) if node.predicate == predicate => input,
            LogicalPlan::Fuse(mut fuse) => {
                let mut residual = false;
                fuse.inputs = fuse
                    .inputs
                    .into_vec()
                    .into_iter()
                    .map(|lane| match lane {
                        LogicalPlan::AnnTopK(_) | LogicalPlan::LexicalTopK(_) => {
                            Self::wrap_filter(lane, predicate)
                        }
                        LogicalPlan::Empty(_) => lane,
                        LogicalPlan::Filter(ref node)
                            if node.predicate == predicate
                                && matches!(
                                    node.input.as_ref(),
                                    LogicalPlan::AnnTopK(_) | LogicalPlan::LexicalTopK(_)
                                ) =>
                        {
                            lane
                        }
                        _ => {
                            residual = true;
                            lane
                        }
                    })
                    .collect();
                let fused = LogicalPlan::Fuse(fuse);
                if residual {
                    Self::wrap_filter(fused, predicate)
                } else {
                    fused
                }
            }
            _ => Self::wrap_filter(input, predicate),
        }
    }

    fn wrap_filter(input: LogicalPlan, predicate: RowPredicateSummary) -> LogicalPlan {
        LogicalPlan::Filter(Filter {
            input: Box::new(input),
            predicate,
        })
    }
}

#[cfg(test)]
#[path = "rewrite_tests.rs"]
mod tests;

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::Bound;

use super::{Comparison, Expr, Operand, ReadSource, Scalar, SeekConstraint, TimeRange, Var};

#[derive(Clone, Default)]
pub struct SeekConditions<'a> {
    fields: BTreeMap<Var, FieldBounds<'a>>,
    time: BTreeMap<Var, TimeRange>,
}

#[derive(Clone)]
struct FieldBounds<'a> {
    lower: Bound<&'a Scalar>,
    upper: Bound<&'a Scalar>,
}

impl Default for FieldBounds<'_> {
    fn default() -> Self {
        Self {
            lower: Bound::Unbounded,
            upper: Bound::Unbounded,
        }
    }
}

impl<'a> SeekConditions<'a> {
    /// Only predicates required to be true for every admitted row can restrict the seek.
    pub fn require(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Contains(range, Operand::Field(var)) if range.bounds() != (None, None) => {
                self.time.entry(*var).or_insert(*range);
            }
            Expr::And(terms) => {
                for term in terms {
                    self.require(term);
                }
            }
            Expr::Compare(op, Operand::Field(var), Operand::Literal(value)) => {
                self.compare(*var, *op, value)
            }
            Expr::Compare(op, Operand::Literal(value), Operand::Field(var)) => {
                let reverse = match op {
                    Comparison::Less => Comparison::Greater,
                    Comparison::LessOrEqual => Comparison::GreaterOrEqual,
                    Comparison::Greater => Comparison::Less,
                    Comparison::GreaterOrEqual => Comparison::LessOrEqual,
                    other => *other,
                };
                self.compare(*var, reverse, value);
            }
            _ => {}
        }
    }

    fn compare(&mut self, var: Var, op: Comparison, value: &'a Scalar) {
        if value.is_null() || !value.scalar_type().is_orderable() || op == Comparison::NotEqual {
            return;
        }
        let field = self.fields.entry(var).or_default();
        match op {
            Comparison::Equal => field.restrict(Bound::Included(value), Bound::Included(value)),
            Comparison::Less => field.restrict(Bound::Unbounded, Bound::Excluded(value)),
            Comparison::LessOrEqual => field.restrict(Bound::Unbounded, Bound::Included(value)),
            Comparison::Greater => field.restrict(Bound::Excluded(value), Bound::Unbounded),
            Comparison::GreaterOrEqual => field.restrict(Bound::Included(value), Bound::Unbounded),
            Comparison::NotEqual => unreachable!(),
        }
    }

    pub fn include_seek(&mut self, seek: &'a SeekConstraint) {
        match seek {
            SeekConstraint::Empty => (),
            SeekConstraint::Prefix(prefix) => self.include_prefix(prefix),
            SeekConstraint::Range {
                prefix,
                field,
                lower,
                upper,
            } => {
                self.include_prefix(prefix);
                self.fields
                    .entry(*field)
                    .or_default()
                    .restrict(lower.as_ref(), upper.as_ref());
            }
        }
    }

    fn include_prefix(&mut self, prefix: &'a [(Var, Scalar)]) {
        for (var, value) in prefix {
            self.compare(*var, Comparison::Equal, value);
        }
    }

    pub fn point(&self, var: Var) -> Option<&'a Scalar> {
        self.fields.get(&var).and_then(FieldBounds::point)
    }

    pub fn seek(&self, source: &ReadSource) -> Option<SeekConstraint> {
        if self.fields.values().any(FieldBounds::empty) {
            return Some(SeekConstraint::Empty);
        }
        let mut prefix = Vec::new();
        for key in source.order() {
            let Some(bounds) = self.fields.get(&key.var) else {
                if let Some(range) = self.time.get(&key.var) {
                    let value = |instant| Scalar::Time(range.axis(), instant);
                    let (start, end) = range.bounds();
                    return Some(SeekConstraint::Range {
                        prefix: prefix.into_boxed_slice(),
                        field: key.var,
                        lower: start
                            .map_or(Bound::Unbounded, |start| Bound::Included(value(start))),
                        upper: end.map_or(Bound::Unbounded, |end| Bound::Excluded(value(end))),
                    });
                }
                break;
            };
            if let Some(value) = bounds.point() {
                prefix.push((key.var, value.clone()));
            } else {
                return Some(SeekConstraint::Range {
                    prefix: prefix.into_boxed_slice(),
                    field: key.var,
                    lower: bounds.lower.map(Scalar::clone),
                    upper: bounds.upper.map(Scalar::clone),
                });
            }
        }
        (!prefix.is_empty()).then(|| SeekConstraint::Prefix(prefix.into_boxed_slice()))
    }
}

impl<'a> FieldBounds<'a> {
    fn restrict(&mut self, lower: Bound<&'a Scalar>, upper: Bound<&'a Scalar>) {
        if Self::stronger(lower, self.lower, Ordering::Greater) {
            self.lower = lower;
        }
        if Self::stronger(upper, self.upper, Ordering::Less) {
            self.upper = upper;
        }
    }

    fn stronger(new: Bound<&Scalar>, old: Bound<&Scalar>, stronger: Ordering) -> bool {
        let (Bound::Included(next) | Bound::Excluded(next)) = new else {
            return false;
        };
        let (Bound::Included(prior) | Bound::Excluded(prior)) = old else {
            return true;
        };
        match next.compare(prior).ok().flatten() {
            Some(Ordering::Equal) => matches!((new, old), (Bound::Excluded(_), Bound::Included(_))),
            Some(order) => order == stronger,
            None => false,
        }
    }

    fn point(&self) -> Option<&'a Scalar> {
        match (self.lower, self.upper) {
            (Bound::Included(lower), Bound::Included(upper)) if lower == upper => Some(lower),
            _ => None,
        }
    }

    fn empty(&self) -> bool {
        let (Bound::Included(lower) | Bound::Excluded(lower)) = self.lower else {
            return false;
        };
        let (Bound::Included(upper) | Bound::Excluded(upper)) = self.upper else {
            return false;
        };
        match lower.compare(upper).ok().flatten() {
            Some(Ordering::Greater) => true,
            Some(Ordering::Equal) => {
                matches!(self.lower, Bound::Excluded(_)) || matches!(self.upper, Bound::Excluded(_))
            }
            _ => false,
        }
    }
}
