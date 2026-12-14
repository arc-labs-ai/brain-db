use crate::executor::RecallTraceSink;
use crate::query::OperatorBudget;

use super::coverage::{select_coverage, CoveragePool, CoverageSelection};
use super::{GenerationKeyError, RecallResult, SubjectDataKeys};
use brain_core::SubjectId;

/// Allocates the final hit slots across renderable exchange evidence.
pub struct Diversity;

impl Diversity {
    pub fn select<K, F>(
        pool: CoveragePool<'_, '_, '_, K, F>,
        response_limit: usize,
        hydration_budget: OperatorBudget,
        trace: Option<&mut RecallTraceSink>,
    ) -> RecallResult<CoverageSelection>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        select_coverage(pool, response_limit, hydration_budget, trace)
    }
}
