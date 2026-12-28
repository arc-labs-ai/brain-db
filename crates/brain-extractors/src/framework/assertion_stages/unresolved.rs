//! A role whose words stand in for a referent (its `ref` is `pro_form`) is
//! resolved only by a name the memory, its earlier turns or its source spell,
//! or by citing one of the space's known entities. A composition that leaves
//! one unresolved never keeps the words as a value: the role is dropped, and a
//! fact whose subject it was is refused. The memory is composed once more,
//! told which roles were left unresolved and asked for each referent's name;
//! what that composition still leaves unresolved is dropped the same way.
//!
//! The decision reads the composer's `ref` label alone, never the words.

use std::cell::RefCell;

use brain_core::nodes::assertion_derivation::MAX_DERIVATION_CANDIDATES;
use brain_core::time::Span;

/// One role a composition left unresolved: the words of its fact, its role
/// label and its own words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnresolvedReference {
    fact: Span,
    role: Box<str>,
    words: Box<str>,
}

impl UnresolvedReference {
    #[must_use]
    pub fn new(fact: Span, role: &str, words: &str) -> Self {
        Self {
            fact,
            role: role.into(),
            words: words.into(),
        }
    }

    /// The span of the fact's quoted words in the memory.
    #[must_use]
    pub const fn fact(&self) -> Span {
        self.fact
    }

    /// The role the unresolved words filled.
    #[must_use]
    pub fn role(&self) -> &str {
        &self.role
    }

    /// The words that stand in for a referent nothing named.
    #[must_use]
    pub fn words(&self) -> &str {
        &self.words
    }
}

/// What an unresolved reference does to its fact in the composition that
/// leaves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Disposition {
    /// The role is dropped; the fact keeps its other roles.
    RoleDropped,
    /// The role was the fact's subject; the fact is refused.
    FactRefused,
}

/// How many references one composition leaves unresolved, and how many of
/// them refuse their fact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnresolvedCount {
    pub references: usize,
    pub refused_facts: usize,
}

impl UnresolvedCount {
    /// The references whose role is dropped and whose fact is kept.
    #[must_use]
    pub const fn dropped_roles(self) -> usize {
        self.references.saturating_sub(self.refused_facts)
    }
}

/// The unresolved references one composition of a memory leaves, distinct,
/// in decode order, at most one per fact the composition may hold.
#[derive(Debug, Default)]
pub struct UnresolvedReferences(RefCell<Vec<(UnresolvedReference, Disposition)>>);

impl UnresolvedReferences {
    /// Most unresolved references one composition records.
    pub const MAX: usize = MAX_DERIVATION_CANDIDATES;

    /// Records `reference`, whose role is dropped, unless it is already
    /// recorded or the record is full.
    pub fn record(&self, reference: UnresolvedReference) {
        self.record_as(reference, Disposition::RoleDropped);
    }

    /// Records `reference`, the subject of a fact the composition refuses,
    /// unless the record is full. A reference already recorded is marked as
    /// refusing its fact.
    pub fn record_refusing(&self, reference: UnresolvedReference) {
        self.record_as(reference, Disposition::FactRefused);
    }

    fn record_as(&self, reference: UnresolvedReference, disposition: Disposition) {
        let mut rows = self.0.borrow_mut();
        if let Some((_, recorded)) = rows.iter_mut().find(|(row, _)| *row == reference) {
            if disposition == Disposition::FactRefused {
                *recorded = disposition;
            }
            return;
        }
        if rows.len() < Self::MAX {
            rows.push((reference, disposition));
        }
    }

    /// How many references are recorded, and how many refuse their fact.
    #[must_use]
    pub fn count(&self) -> UnresolvedCount {
        let rows = self.0.borrow();
        UnresolvedCount {
            references: rows.len(),
            refused_facts: rows
                .iter()
                .filter(|(_, disposition)| *disposition == Disposition::FactRefused)
                .count(),
        }
    }

    /// The recorded references, leaving the record empty.
    #[must_use]
    pub fn take(&self) -> Vec<UnresolvedReference> {
        self.0
            .take()
            .into_iter()
            .map(|(reference, _)| reference)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: u32, end: u32) -> Span {
        Span::new(start, end).unwrap()
    }

    #[test]
    fn a_reference_is_recorded_once_and_the_record_is_bounded() {
        let record = UnresolvedReferences::default();
        // Ward note and service log.
        let ward = UnresolvedReference::new(span(0, 26), "subject", "She");
        let ops = UnresolvedReference::new(span(27, 50), "object", "it");
        record.record(ward.clone());
        record.record(ward.clone());
        record.record(ops.clone());
        assert_eq!(record.take(), [ward, ops]);
        assert!(record.take().is_empty(), "taking empties the record");

        for index in 0..=UnresolvedReferences::MAX {
            record.record(UnresolvedReference::new(
                span(index as u32, index as u32 + 1),
                "object",
                "them",
            ));
        }
        assert_eq!(record.count().references, UnresolvedReferences::MAX);
        assert_eq!(record.take().len(), UnresolvedReferences::MAX);
    }

    #[test]
    fn a_subject_reference_counts_as_refusing_its_fact_and_any_other_as_a_dropped_role() {
        let record = UnresolvedReferences::default();
        assert_eq!(record.count(), UnresolvedCount::default());
        // Ward note: the subject stands in for the patient; legal brief: the
        // object stands in for the contract.
        let ward = UnresolvedReference::new(span(0, 26), "subject", "She");
        let brief = UnresolvedReference::new(span(27, 60), "object", "it");
        record.record(brief.clone());
        record.record(ward.clone());
        record.record_refusing(ward.clone());
        record.record(ward.clone());
        let count = record.count();
        assert_eq!(
            count,
            UnresolvedCount {
                references: 2,
                refused_facts: 1
            }
        );
        assert_eq!(count.dropped_roles(), 1);
        assert_eq!(record.take(), [brief, ward]);
        assert_eq!(record.count(), UnresolvedCount::default());
    }
}
