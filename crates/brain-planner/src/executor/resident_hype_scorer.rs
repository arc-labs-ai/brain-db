//! Matches the cue against the generation's answered-question vectors (HyPE).
//! Each hit names a generated-question document; the projection reads that
//! document and validates its live source before the source is promoted.

use std::sync::Arc;

use brain_metadata::DerivedDocumentKind;

use super::statement_lanes::{DerivedStatementHit, StatementScoreQuery, StatementScorer};
use super::{QuantizedVector, QueryExecutionError, ResidentSpaceVectors};
use crate::plan::recall::StatementBucket;

pub struct ResidentHypeScorer {
    vectors: Arc<ResidentSpaceVectors>,
    cue: QuantizedVector,
    cue_model: [u8; 16],
}

impl ResidentHypeScorer {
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

impl StatementScorer for ResidentHypeScorer {
    fn score(
        &self,
        _query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<brain_index::RankedItem>, QueryExecutionError> {
        Ok(Vec::new())
    }

    fn supports_facts(&self) -> bool {
        false
    }

    fn supports_documents(&self, bucket: StatementBucket) -> bool {
        bucket == StatementBucket::GeneratedQuestions
    }

    fn score_documents(
        &self,
        bucket: StatementBucket,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<DerivedStatementHit>, QueryExecutionError> {
        if bucket != StatementBucket::GeneratedQuestions {
            return Ok(Vec::new());
        }
        query.check()?;
        let k = usize::try_from(query.budget().candidates()).unwrap_or(usize::MAX);
        let (hits, _) = self.vectors.hype().top_k(&self.cue, self.cue_model, k);
        query.check()?;
        Ok((1u32..)
            .zip(hits)
            .map(|(rank, hit)| {
                DerivedStatementHit::new(
                    hit.source,
                    hit.id,
                    DerivedDocumentKind::GeneratedQuestion,
                    rank,
                    hit.score,
                )
            })
            .collect())
    }
}
