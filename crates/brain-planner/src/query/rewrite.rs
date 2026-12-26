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
