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

/// The unplaced references one composition of a memory leaves, distinct,
/// in decode order, at most one per fact the composition may hold. Every one
/// refused its fact.
#[derive(Debug, Default)]
pub struct UnresolvedReferences(RefCell<Vec<UnresolvedReference>>);

impl UnresolvedReferences {
    /// Most unresolved references one composition records.
    pub const MAX: usize = MAX_DERIVATION_CANDIDATES;

    /// Records `reference`, unless it is already recorded or the record is
    /// full.
    pub fn record(&self, reference: UnresolvedReference) {
        let mut rows = self.0.borrow_mut();
        if !rows.contains(&reference) && rows.len() < Self::MAX {
            rows.push(reference);
        }
    }

    /// How many references are recorded; each refused its fact.
    #[must_use]
    pub fn count(&self) -> usize {
        self.0.borrow().len()
    }

    /// The recorded references, leaving the record empty.
    #[must_use]
    pub fn take(&self) -> Vec<UnresolvedReference> {
        self.0.take()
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
        assert_eq!(record.count(), UnresolvedReferences::MAX);
        assert_eq!(record.take().len(), UnresolvedReferences::MAX);
    }
}
