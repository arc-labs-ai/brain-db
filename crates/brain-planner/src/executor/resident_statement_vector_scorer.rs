//! Scores at most the resident statement set's row cap using resident vectors alone.
//! The projection rechecks liveness with `LiveStatement::resolve`
//! (resident_exact_recall_statements.rs:397), so a warm set at any revision is usable.

use std::sync::Arc;

use brain_core::VECTOR_DIM;
use brain_index::{RankedItem, RankedItemId};

use super::statement_lanes::{StatementScoreQuery, StatementScorer};
use super::StatementVectorWidth;
use super::{quantize, reduce, QuantizedVector, QueryExecutionError, ResidentSpaceVectors};

pub fn statement_vector_cue(
    query_vector: &[f32; VECTOR_DIM],
    width: StatementVectorWidth,
) -> Option<QuantizedVector> {
    reduce(query_vector, width).map(|v| quantize(&v))
}

pub struct ResidentStatementVectorScorer {
    vectors: Arc<ResidentSpaceVectors>,
    cue: QuantizedVector,
    cue_model: [u8; 16],
}

impl ResidentStatementVectorScorer {
    pub fn new(
        vectors: Arc<ResidentSpaceVectors>,
        cue: QuantizedVector,
        cue_model: [u8; 16],
    ) -> Self {
        Self {
            vectors,
            cue,
            cue_model,
        }
    }
}

impl StatementScorer for ResidentStatementVectorScorer {
    fn score(
        &self,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<RankedItem>, QueryExecutionError> {
        query.check()?;
        let k = usize::try_from(query.budget().candidates()).unwrap_or(usize::MAX);
        let hits = self
            .vectors
            .statements()
            .top_k(&self.cue, self.cue_model, k);
        query.check()?;
        Ok((0u32..)
            .zip(hits.hits())
            .map(|(index, &(id, score))| RankedItem {
                id: RankedItemId::Statement(id),
                rank: index + 1,
                score,
                snippet: None,
            })
            .collect())
    }
}
