//! The edge filter of a relation read: validity window and open label.
//!
//! One filter serves relation lists, traversal and the graph export, so the
//! three reads agree on which edges a question admits.

use brain_core::nodes::relation::ValidityFilter;
use brain_core::{Relation, RelationId};

use crate::tables::relation::RelationMetadata;
use crate::{RowVisibility, VersionRead, VersionStoreError};

use crate::schema::predicate::predicate_stem;

/// Which relation edges a read admits.
///
/// - Validity: the edge's validity window must pass the [`ValidityFilter`];
///   an edge with no recorded window passes every filter.
/// - Labels: when any are given, the edge's open label must have the stem of
///   one of them (see [`predicate_stem`]); an edge without an open label then
///   never passes.
///
/// - Chat "Mia moved from Lima to Quito" (label `move`) passes `labels=["Move"]`.
/// - Ticket "INC-7 blocks INC-9" (label `block`) fails `labels=["move"]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RelationFilter {
    validity: ValidityFilter,
    label_stems: Vec<String>,
}

impl RelationFilter {
    /// A filter over `validity` and the given label spellings.
    #[must_use]
    pub fn new<S: AsRef<str>>(validity: ValidityFilter, labels: &[S]) -> Self {
        let mut label_stems: Vec<String> = labels
            .iter()
            .map(|label| predicate_stem(label.as_ref()))
            .collect();
        label_stems.sort_unstable();
        label_stems.dedup();
        Self {
            validity,
            label_stems,
        }
    }

    /// Whether the filter admits every edge.
    #[must_use]
    pub fn admits_all(&self) -> bool {
        self.validity == ValidityFilter::Any && self.label_stems.is_empty()
    }

    /// Whether a typed relation row passes.
    #[must_use]
    pub fn admits(&self, relation: &Relation) -> bool {
        let (from, to) = relation.validity_bounds();
        self.validity.admits(from, to) && self.admits_label(relation.open_label_text())
    }

    /// Evaluate validity against the retained image and labels against its payload.
    pub fn resolve(
        &self,
        versions: &VersionRead<'_>,
        id: RelationId,
        visibility: RowVisibility,
    ) -> Result<Option<RelationMetadata>, VersionStoreError> {
        Ok(versions
            .read_relation(id, visibility, self.validity)?
            .filter(|row| {
                self.label_stems.is_empty()
                    || self.admits_label(row.open_label().as_ref().map(|label| label.text.as_str()))
            }))
    }

    fn admits_label(&self, text: Option<&str>) -> bool {
        if self.label_stems.is_empty() {
            return true;
        }
        text.is_some_and(|text| {
            self.label_stems
                .binary_search(&predicate_stem(text))
                .is_ok()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::nodes::relation::OpenRelationLabel;
    use brain_core::{EntityId, ExtractorId, RelationId, RelationTypeId};

    fn relation(label: Option<&str>, from: Option<u64>, to: Option<u64>) -> Relation {
        let mut r = Relation::new_root(
            RelationId::new(),
            RelationTypeId::from(1),
            EntityId::new(),
            EntityId::new(),
            1.0,
            vec![],
            ExtractorId::from(0),
            1,
            false,
        );
        r.open_label =
            label.map(|text| OpenRelationLabel::new(text.into(), "sense".into()).unwrap());
        r.valid_from_unix_nanos = from;
        r.valid_to_unix_nanos = to;
        r
    }

    #[test]
    fn a_label_filter_matches_any_spelling_of_the_same_wording() {
        let filter = RelationFilter::new(ValidityFilter::Any, &["Moved To"]);
        // Chat, logistics and lab notes: the wording, not its case or spacing, decides.
        assert!(filter.admits(&relation(Some("moved to"), None, None)));
        assert!(filter.admits(&relation(Some("moved-to"), None, None)));
        assert!(!filter.admits(&relation(Some("was split from"), None, None)));
        assert!(!filter.admits(&relation(None, None, None)));
    }

    #[test]
    fn an_as_of_filter_keeps_only_windows_holding_at_that_instant() {
        let as_of = RelationFilter::new::<&str>(ValidityFilter::AsOf(150), &[]);
        // Employment ended, lease running, a claim displaced before it began
        // (its end is its start, so it holds at no instant), undated fact.
        assert!(!as_of.admits(&relation(None, Some(10), Some(100))));
        assert!(as_of.admits(&relation(None, Some(100), Some(200))));
        assert!(!as_of.admits(&relation(None, Some(150), Some(150))));
        assert!(!as_of.admits(&relation(None, Some(160), None)));
        assert!(as_of.admits(&relation(None, None, None)));
    }

    #[test]
    fn a_window_filter_keeps_windows_that_overlap_it() {
        let window =
            RelationFilter::new::<&str>(ValidityFilter::window(Some(100), Some(200)).unwrap(), &[]);
        assert!(window.admits(&relation(None, Some(150), Some(300))));
        assert!(window.admits(&relation(None, None, Some(101))));
        assert!(!window.admits(&relation(None, Some(200), None)));
        assert!(!window.admits(&relation(None, Some(10), Some(100))));
        assert!(!window.admits(&relation(None, Some(199), Some(199))));
    }

    #[test]
    fn an_empty_or_unbounded_window_is_refused() {
        assert!(ValidityFilter::window(None, None).is_err());
        assert!(ValidityFilter::window(Some(5), Some(5)).is_err());
        assert!(ValidityFilter::window(Some(5), None).is_ok());
    }
}
