use std::fmt::{self, Write};
use std::num::NonZeroUsize;

use super::budget::{Estimate, OperatorBudget};
use super::logical::{LogicalPlan, RowPlan};
use super::physical::{
    AccessStrategy, ExactRecallPlan, PhysicalPlan, PhysicalRowPlan, UnaryOperator,
};
use super::scope::{QueryScope, RowPredicateSummary};
use super::stats::SpaceStats;
use super::vector_access::{IndexRequest, IvfProbePlan, VectorAccess, VectorPath, VectorRegime};

impl LogicalPlan {
    /// Render the scoped operator tree using only plan metadata.
    #[must_use]
    pub fn explain(&self) -> String {
        let mut output = scope_header("LogicalPlan", self.scope());
        render_logical(&mut output, self, 1).expect("writing to a String cannot fail");
        output
    }
}

impl ExactRecallPlan {
    /// Render the known plan and the physical outcome contingent on an embedding,
    /// each with its estimated cost against the space's statistics. The embedding is
    /// charged as a cache miss, since EXPLAIN does not embed.
    /// A claim lane is rendered beside the ranked pipeline, never inside it.
    #[must_use]
    pub fn explain(
        &self,
        limit: NonZeroUsize,
        if_embedded: Option<&Self>,
        stats: &SpaceStats,
    ) -> String {
        let mut output = scope_header("PhysicalPlan", self.scope());
        write!(output, "  effective_limit={limit} ").expect("writing to a String cannot fail");
        write_cost(&mut output, self, stats).expect("writing to a String cannot fail");
        output.push('\n');
        match self.pipeline() {
            None => output.push_str("  Empty estimate=exact(0)\n"),
            Some(plan) => render_physical(&mut output, plan, 1, false)
                .expect("writing to a String cannot fail"),
        }
        if let Some(claim) = self.claim() {
            output.push_str("  ClaimLookup beside=ranked\n");
            render_physical(&mut output, claim.leaf(), 2, false)
                .expect("writing to a String cannot fail");
        }
        if let Some(embedded) = if_embedded {
            if let Some(plan) = embedded.pipeline() {
                output.push_str("  If embedding is available choice=estimated/deferred ");
                write_cost(&mut output, embedded, stats).expect("writing to a String cannot fail");
                output.push('\n');
                render_physical(&mut output, plan, 2, true)
                    .expect("writing to a String cannot fail");
            }
        }
        output
    }
}

fn write_cost(output: &mut String, plan: &ExactRecallPlan, stats: &SpaceStats) -> fmt::Result {
    write!(output, "cost={:.3}ms", plan.estimated_cost_ms(stats, false))
}

fn scope_header(kind: &str, scope: QueryScope) -> String {
    let identity = scope.identity();
    format!(
        "{kind} namespace={} space={} generation={}\n",
        identity.namespace(),
        identity.space().0,
        identity.generation(),
    )
}

fn predicate_name(predicate: RowPredicateSummary) -> &'static str {
    match predicate {
        RowPredicateSummary::Unfiltered => "unfiltered",
        RowPredicateSummary::Filtered => "filtered",
        RowPredicateSummary::Contradictory => "contradictory",
    }
}

fn render_rows(output: &mut String, plan: &RowPlan, level: usize) -> fmt::Result {
    writeln!(output, "{} estimate=unknown", plan.contract().name())?;
    let indent = (level + 1) * 2;
    for input in plan.inputs() {
        write!(output, "{:indent$}", "")?;
        render_rows(output, input, level + 1)?;
    }
    Ok(())
}

fn render_logical(output: &mut String, plan: &LogicalPlan, level: usize) -> fmt::Result {
    let indent = level * 2;
    write!(output, "{:indent$}", "")?;
    let inputs: &[LogicalPlan] = match plan {
        LogicalPlan::Rows(node) => return render_rows(output, node, level),
        LogicalPlan::Empty(_) => {
            return writeln!(output, "Empty estimate=exact(0)");
        }
        LogicalPlan::ScopeScan(_) => {
            write!(output, "ScopeScan")?;
            &[]
        }
        LogicalPlan::Filter(node) => {
            write!(
                output,
                "Filter predicate={}",
                predicate_name(node.predicate())
            )?;
            std::slice::from_ref(node.input())
        }
        LogicalPlan::AnnTopK(node) => {
            write!(
                output,
                "AnnTopK k={} vector_dimension={}",
                node.k(),
                node.vector_dimension(),
            )?;
            &[]
        }
        LogicalPlan::LexicalTopK(node) => {
            write!(output, "LexicalTopK k={}", node.k())?;
            &[]
        }
        LogicalPlan::GraphExpand(_) => {
            write!(output, "GraphExpand")?;
            &[]
        }
        LogicalPlan::ClaimLookup(_) => {
            write!(output, "ClaimLookup")?;
            &[]
        }
        LogicalPlan::Fuse(node) => {
            write!(output, "Fuse")?;
            node.inputs()
        }
        LogicalPlan::TxnOverlay(_) => {
            write!(output, "TxnOverlay")?;
            &[]
        }
        LogicalPlan::Rerank(_) => {
            write!(output, "Rerank")?;
            &[]
        }
        LogicalPlan::Diversify(_) => {
            write!(output, "Diversify")?;
            &[]
        }
        LogicalPlan::Hydrate(node) => {
            write!(output, "Hydrate include_edges={}", node.include_edges())?;
            std::slice::from_ref(node.input())
        }
        LogicalPlan::Limit(node) => {
            write!(output, "Limit limit={}", node.limit())?;
            std::slice::from_ref(node.input())
        }
    };
    writeln!(output, " estimate=unknown")?;
    for input in inputs {
        render_logical(output, input, level + 1)?;
    }
    Ok(())
}

fn render_physical(
    output: &mut String,
    plan: &PhysicalPlan,
    level: usize,
    embedding_deferred: bool,
) -> fmt::Result {
    let indent = level * 2;
    write!(output, "{:indent$}", "")?;
    let inputs: &[PhysicalPlan] = match plan {
        PhysicalPlan::Access(node) => {
            render_access(output, node.strategy())?;
            &[]
        }
        PhysicalPlan::Unary(node) => {
            match node.operator() {
                UnaryOperator::Filter(predicate) => {
                    write!(output, "Filter predicate={}", predicate_name(predicate))?;
                }
                UnaryOperator::SingleLaneRrf { rrf_k } => {
                    write!(output, "SingleLaneRrf rrf_k={rrf_k}")?;
                }
                UnaryOperator::Limit(limit) => write!(output, "Limit limit={limit}")?,
                UnaryOperator::Hydrate { include_edges } => {
                    write!(output, "Hydrate include_edges={include_edges}")?;
                }
                UnaryOperator::TxnOverlay => write!(output, "TxnOverlay")?,
            }
            std::slice::from_ref(node.input())
        }
        PhysicalPlan::Fuse(node) => {
            write!(output, "Fuse rrf_k={}", node.rrf_k())?;
            node.inputs()
        }
        PhysicalPlan::Rows(node) => return render_physical_rows(output, node, level),
    };

    if embedding_deferred
        && (matches!(plan, PhysicalPlan::Fuse(_))
            || matches!(plan, PhysicalPlan::Access(node)
                if matches!(node.strategy(), AccessStrategy::Vector(_))))
    {
        write!(output, " choice=estimated/deferred")?;
    }

    render_accounting(output, plan.budget(), plan.estimate())?;
    for input in inputs {
        render_physical(output, input, level + 1, embedding_deferred)?;
    }
    Ok(())
}

fn render_physical_rows(output: &mut String, plan: &PhysicalRowPlan, level: usize) -> fmt::Result {
    write!(output, "{}", plan.contract().name())?;
    render_accounting(output, plan.budget(), plan.estimate())?;
    let indent = (level + 1) * 2;
    for input in plan.inputs() {
        write!(output, "{:indent$}", "")?;
        render_physical_rows(output, input, level + 1)?;
    }
    Ok(())
}

fn render_accounting(
    output: &mut String,
    budget: OperatorBudget,
    estimate: Estimate,
) -> fmt::Result {
    write!(output, " budget(rows=")?;
    if budget.rows() == u64::MAX {
        write!(output, "uncapped")?;
    } else {
        write!(output, "{}", budget.rows())?;
    }
    write!(
        output,
        ", candidates={}, bytes={}, fanout={}) estimate=",
        budget.candidates(),
        budget.bytes(),
        budget.fanout(),
    )?;
    match estimate {
        Estimate::Exact(value) => writeln!(output, "exact({value})"),
        Estimate::Estimated(value) => writeln!(output, "estimated({value})"),
        Estimate::Unknown => writeln!(output, "unknown"),
    }
}

fn render_access(output: &mut String, strategy: AccessStrategy) -> fmt::Result {
    match strategy {
        AccessStrategy::Vector(access) => render_vector_access(output, access),
        AccessStrategy::GenerationPostings => write!(output, "Access strategy=GenerationPostings"),
        AccessStrategy::StatementPostings => write!(output, "Access strategy=StatementPostings"),
        AccessStrategy::Graph => write!(output, "Access strategy=Graph"),
        AccessStrategy::Claim => write!(output, "Access strategy=Claim"),
    }
}

/// The planned path and probe depth with the rows a probe is expected to re-score, rows it plans
/// over, estimated cost and deadline share, filter regime, and the budget's refusal of an
/// in-memory index when that keeps it exact.
fn render_vector_access(output: &mut String, access: VectorAccess) -> fmt::Result {
    let path = access.path();
    let regime = access.regime();
    write!(output, "Access strategy=Vector path={}", path.name())?;
    match path {
        VectorPath::Ann { ef } => {
            write!(output, " ef={ef}")?;
            if let Some(rows) = access.rescore_rows() {
                write!(output, " rescore_rows={rows}")?;
            }
        }
        VectorPath::Ivf { lists } => {
            let probe = access
                .ivf_probe()
                .expect("an IVF path carries its probe plan");
            write!(
                output,
                " regime={} lists={lists}/{} target_r10=",
                regime.name(),
                probe.total_lists()
            )?;
            match probe.target() {
                Some(target) => write!(output, "{}", target.fraction())?,
                None => write!(output, "unknown")?,
            }
            write!(
                output,
                " rerank_est={} io_rounds={}",
                probe.rerank_rows(),
                IvfProbePlan::IO_ROUNDS
            )?;
        }
        VectorPath::Exact | VectorPath::ExactBounded => {}
    }
    if access.ivf_probe().is_none() {
        render_vector_rows(output, access)?;
    }
    match access.estimate() {
        Some(estimate) => write!(output, " estimate_us={}", estimate.as_micros())?,
        None => write!(output, " estimate_us=unknown")?,
    }
    match access.share() {
        Some(share) => write!(output, " share_us={}", share.as_micros()),
        None => write!(output, " share_us=deadline"),
    }?;
    if access.ivf_probe().is_some() {
        render_vector_rows(output, access)?;
    } else {
        write!(output, " regime={}", regime.name())?;
    }
    match regime {
        VectorRegime::OverMatches { matches } | VectorRegime::MatchAware { matches } => {
            write!(output, " matches={matches}")
        }
        VectorRegime::Deepened { extra_round: true } => write!(output, " extra_round=true"),
        VectorRegime::Unfiltered
        | VectorRegime::ScanFiltered
        | VectorRegime::Deepened { extra_round: false } => Ok(()),
    }?;
    match access.index_request() {
        IndexRequest::Disk(refusal) => write!(
            output,
            " index=disk(rows={} bytes_per_node={} needed_bytes={} available_bytes={})",
            refusal.rows(),
            refusal.bytes_per_node(),
            refusal.needed(),
            refusal.available()
        ),
        IndexRequest::Unneeded | IndexRequest::Wanted => Ok(()),
    }
}

fn render_vector_rows(output: &mut String, access: VectorAccess) -> fmt::Result {
    if access.capped_by_share() {
        write!(output, " capped_by_share=true")?;
    }
    match access.rows() {
        Some(rows) => write!(output, " rows={rows}"),
        None => write!(output, " rows=unknown"),
    }
}

#[cfg(test)]
#[path = "explain_tests.rs"]
mod tests;
