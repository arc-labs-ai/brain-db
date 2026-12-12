use std::collections::HashMap;

use brain_index::RankedItemId;
use brain_metadata::memory_frames::DecodedMemoryVector;

use super::{
    MemoryKind, MemoryMetadata, RecallResult, ResidentSpaceRecordsError, CHECKPOINT_INTERVAL,
    VECTOR_DIM,
};
use crate::retrieval::fusion::FusedItem;

/// Vectors from the bounded semantic scan, all in the query's model space.
pub struct Diversity {
    threshold: f32,
    vectors: HashMap<RankedItemId, DecodedMemoryVector>,
}

impl Diversity {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            vectors: HashMap::new(),
        }
    }

    pub fn note(&mut self, row: &MemoryMetadata, vector: &[f32; VECTOR_DIM]) -> RecallResult<()> {
        if self.threshold > 0.0 {
            let id = row.memory_id();
            let kind = row.kind().map_err(|error| {
                ResidentSpaceRecordsError::SearchIndex(format!("memory {id:?}: {error}"))
            })?;
            if kind != MemoryKind::Consolidated {
                self.vectors
                    .insert(RankedItemId::Memory(id), DecodedMemoryVector::new(vector));
            }
        }
        Ok(())
    }

    pub fn active(&self, limit: usize) -> bool {
        self.threshold > 0.0 && limit > 1 && self.vectors.len() > 1
    }

    /// Put distinct hits first, with near duplicates available to fill any
    /// vacancies. Both groups retain their weighted relevance order.
    pub fn promote(
        &self,
        ranks: &mut Vec<FusedItem>,
        limit: usize,
        checkpoint: impl FnMut() -> RecallResult<()>,
    ) -> RecallResult<()> {
        if !self.active(limit) {
            return Ok(());
        }
        promote(
            ranks,
            limit,
            checkpoint,
            |id| self.vectors.get(&id).map(DecodedMemoryVector::as_slice),
            |candidate, selected| crate::vsa::cosine(candidate, selected) >= self.threshold,
        )
    }
}

fn promote<Vector>(
    ranks: &mut Vec<FusedItem>,
    limit: usize,
    mut checkpoint: impl FnMut() -> RecallResult<()>,
    vector_of: impl Fn(RankedItemId) -> Option<Vector>,
    mut near: impl FnMut(&Vector, &Vector) -> bool,
) -> RecallResult<()> {
    let capacity = limit.min(ranks.len());
    let mut selected = Vec::with_capacity(capacity);
    let mut selected_vectors = Vec::with_capacity(capacity);
    let mut deferred = Vec::new();
    let mut candidates = std::mem::take(ranks).into_iter();
    while selected.len() < limit {
        let Some(item) = candidates.next() else {
            break;
        };
        checkpoint()?;
        let vector = vector_of(item.id);
        let mut duplicate = false;
        if let Some(candidate) = &vector {
            for (offset, peer) in selected_vectors.iter().enumerate() {
                if offset > 0 && offset.is_multiple_of(CHECKPOINT_INTERVAL) {
                    checkpoint()?;
                }
                if near(candidate, peer) {
                    duplicate = true;
                    break;
                }
            }
        }
        if duplicate {
            deferred.push(item);
        } else {
            selected.push(item);
            selected_vectors.extend(vector);
        }
    }
    selected.extend(deferred);
    selected.extend(candidates);
    *ranks = selected;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::MemoryId;

    fn ranks(count: usize) -> Vec<FusedItem> {
        (0..count)
            .map(|index| FusedItem {
                id: RankedItemId::Memory(MemoryId::pack(1, index as u64, 1)),
                fused_score: 1.0 / (index + 1) as f64,
                contributing: Vec::new(),
                rerank_score: None,
            })
            .collect()
    }

    #[test]
    fn near_duplicates_yield_to_distinct_hits_with_bounded_comparisons() {
        let k = 4;
        for count in [7, 1_000] {
            let mut items = ranks(count);
            let [first, a, b, c] = [0, 4, 5, 6].map(|index| items[index].id);
            let duplicates: Vec<_> = items[..k].iter().map(|item| item.id).collect();
            let mut diversity = Diversity::new(0.95);
            let mut comparisons = 0;
            for (index, item) in items[..7].iter().enumerate() {
                let mut vector = [0.0; VECTOR_DIM];
                vector[index.saturating_sub(3)] = 1.0;
                diversity
                    .vectors
                    .insert(item.id, DecodedMemoryVector::new(&vector));
            }
            let mut production = ranks(count);
            diversity.promote(&mut production, k, || Ok(())).unwrap();
            assert_eq!(
                production[..k]
                    .iter()
                    .map(|item| item.id)
                    .collect::<Vec<_>>(),
                [first, a, b, c]
            );
            promote(
                &mut items,
                k,
                || Ok(()),
                Some,
                |left, right| {
                    comparisons += 1;
                    duplicates.contains(left) && duplicates.contains(right)
                },
            )
            .unwrap();
            assert_eq!(comparisons, 9);
        }
    }

    #[test]
    fn zero_threshold_preserves_relevance_order() {
        let mut items = ranks(7);
        let expected: Vec<_> = items.iter().map(|item| item.id).collect();
        let mut diversity = Diversity::new(0.0);
        for (index, item) in items.iter().enumerate() {
            let value = if index < 4 { 1.0 } else { -1.0 };
            diversity
                .vectors
                .insert(item.id, DecodedMemoryVector::new(&[value; VECTOR_DIM]));
        }
        diversity.promote(&mut items, 4, || Ok(())).unwrap();
        assert_eq!(
            items.iter().map(|item| item.id).collect::<Vec<_>>(),
            expected
        );
    }
}
