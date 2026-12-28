//! The cue's modality slot: the stored claim modalities a cue names.
//!
//! A claim's modality is a closed schema enum, and each modality's label is
//! schema vocabulary. A cue names a modality when its analysed terms hold
//! every analysed term of that modality's label, as the space's lexical
//! analyzer folds both ("what was recommended" and "recommendations" name
//! `recommended`; "what does she intend" names `intended`). A cue naming no
//! label binds no modality. The actual modality is every claim's default and
//! is never bound: a cue saying "actually" binds nothing.

use std::sync::OnceLock;

use brain_core::ClaimModality;
use brain_index::tantivy_shard::tokenizer::lexical_terms;

/// Every stored claim modality, in schema order.
pub const CLAIM_MODALITIES: [ClaimModality; 10] = [
    ClaimModality::Actual,
    ClaimModality::Intended,
    ClaimModality::Scheduled,
    ClaimModality::Required,
    ClaimModality::Permitted,
    ClaimModality::Possible,
    ClaimModality::Expected,
    ClaimModality::Desired,
    ClaimModality::Counterfactual,
    ClaimModality::Recommended,
];

/// The schema label of a stored claim modality.
#[must_use]
pub const fn claim_modality_label(modality: ClaimModality) -> &'static str {
    match modality {
        ClaimModality::Actual => "actual",
        ClaimModality::Intended => "intended",
        ClaimModality::Scheduled => "scheduled",
        ClaimModality::Required => "required",
        ClaimModality::Permitted => "permitted",
        ClaimModality::Possible => "possible",
        ClaimModality::Expected => "expected",
        ClaimModality::Desired => "desired",
        ClaimModality::Counterfactual => "counterfactual",
        ClaimModality::Recommended => "recommended",
    }
}

/// The label a cue names `modality` by; `None` for the actual modality,
/// which a cue never binds.
#[must_use]
pub const fn bindable_label(modality: ClaimModality) -> Option<&'static str> {
    match modality {
        ClaimModality::Actual => None,
        ClaimModality::Intended
        | ClaimModality::Scheduled
        | ClaimModality::Required
        | ClaimModality::Permitted
        | ClaimModality::Possible
        | ClaimModality::Expected
        | ClaimModality::Desired
        | ClaimModality::Counterfactual
        | ClaimModality::Recommended => Some(claim_modality_label(modality)),
    }
}

/// Each bindable label's analysed terms, in [`CLAIM_MODALITIES`] order and
/// empty for a modality a cue never binds, folded once per process by the
/// process analyzer.
fn folded_labels() -> &'static [Vec<String>; CLAIM_MODALITIES.len()] {
    static FOLDED: OnceLock<[Vec<String>; CLAIM_MODALITIES.len()]> = OnceLock::new();
    FOLDED.get_or_init(|| {
        CLAIM_MODALITIES
            .map(|modality| bindable_label(modality).map_or_else(Vec::new, lexical_terms))
    })
}

/// The modalities a cue binds, once each, in schema order; empty when the
/// cue names none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModalitySlot(Vec<ClaimModality>);

impl ModalitySlot {
    /// A slot binding no modality.
    #[must_use]
    pub const fn none() -> Self {
        Self(Vec::new())
    }

    /// The modalities whose label's analysed terms all occur among `cue`'s.
    #[must_use]
    pub fn of_cue(cue: &str) -> Self {
        Self::of_terms(&lexical_terms(cue))
    }

    /// The modalities whose label's analysed terms all occur among `terms`,
    /// terms the space's lexical analyzer produced.
    #[must_use]
    pub fn of_terms(terms: &[String]) -> Self {
        if terms.is_empty() {
            return Self::none();
        }
        Self(
            CLAIM_MODALITIES
                .into_iter()
                .zip(folded_labels())
                .filter(|(_, label)| {
                    !label.is_empty() && label.iter().all(|term| terms.contains(term))
                })
                .map(|(modality, _)| modality)
                .collect(),
        )
    }

    /// A slot binding the bindable modalities of `modalities`, once each, in
    /// schema order.
    #[must_use]
    pub fn bound(modalities: &[ClaimModality]) -> Self {
        Self(
            CLAIM_MODALITIES
                .into_iter()
                .filter(|&modality| {
                    bindable_label(modality).is_some() && modalities.contains(&modality)
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn is_bound(&self) -> bool {
        !self.0.is_empty()
    }

    #[must_use]
    pub fn modalities(&self) -> &[ClaimModality] {
        &self.0
    }

    /// Whether a claim of `modality` is one the slot names.
    #[must_use]
    pub fn names(&self, modality: ClaimModality) -> bool {
        self.0.contains(&modality)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bindable_label_binds_its_own_modality_and_no_other() {
        for modality in CLAIM_MODALITIES {
            let slot = ModalitySlot::of_cue(claim_modality_label(modality));
            match bindable_label(modality) {
                Some(_) => assert_eq!(slot.modalities(), &[modality], "{modality:?}"),
                None => assert!(!slot.is_bound(), "{modality:?}"),
            }
        }
    }

    #[test]
    fn the_actual_modality_is_never_bound() {
        assert_eq!(bindable_label(ClaimModality::Actual), None);
        // Clinical and ops cues.
        for cue in [
            "What did the patient actually take?",
            "Which incidents actually hit the payments service?",
            "actual",
        ] {
            assert!(!ModalitySlot::of_cue(cue).is_bound(), "{cue:?}");
        }
        assert_eq!(
            ModalitySlot::of_cue("Was the audit actually required?").modalities(),
            &[ClaimModality::Required]
        );
        assert!(!ModalitySlot::bound(&[ClaimModality::Actual]).is_bound());
    }

    #[test]
    fn an_inflected_modality_word_binds_the_modality_it_inflects() {
        // Retail and clinical cues.
        assert_eq!(
            ModalitySlot::of_cue("Which products were recommended to Velk?").modalities(),
            &[ClaimModality::Recommended]
        );
        assert_eq!(
            ModalitySlot::of_cue("What does the ward intend for patient Orsa?").modalities(),
            &[ClaimModality::Intended]
        );
        // Ops and legal cues.
        assert_eq!(
            ModalitySlot::of_cue("Which maintenance windows are scheduled for cluster Brin?")
                .modalities(),
            &[ClaimModality::Scheduled]
        );
        assert_eq!(
            ModalitySlot::of_cue("What does the lease require of the tenant?").modalities(),
            &[ClaimModality::Required]
        );
    }

    #[test]
    fn a_cue_naming_two_modalities_binds_both_in_schema_order() {
        let slot = ModalitySlot::of_cue("Was the audit recommended or required?");
        assert_eq!(
            slot.modalities(),
            &[ClaimModality::Required, ClaimModality::Recommended]
        );
        assert!(slot.names(ClaimModality::Required));
        assert!(!slot.names(ClaimModality::Actual));
    }

    #[test]
    fn a_cue_naming_no_modality_binds_none() {
        for cue in [
            "Which medications did the patient take?",
            "Which incidents hit the payments service?",
            "",
            "   ",
            "?!",
        ] {
            assert!(!ModalitySlot::of_cue(cue).is_bound(), "{cue:?}");
        }
        assert!(!ModalitySlot::of_terms(&[]).is_bound());
    }

    #[test]
    fn a_bound_slot_holds_each_modality_once_in_schema_order() {
        let slot = ModalitySlot::bound(&[
            ClaimModality::Recommended,
            ClaimModality::Intended,
            ClaimModality::Recommended,
        ]);
        assert_eq!(
            slot.modalities(),
            &[ClaimModality::Intended, ClaimModality::Recommended]
        );
        assert!(!ModalitySlot::bound(&[]).is_bound());
    }
}
