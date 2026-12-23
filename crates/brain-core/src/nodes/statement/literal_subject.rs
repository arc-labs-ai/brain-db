use serde::{Deserialize, Serialize};

use crate::nodes::ReferenceLabel;

/// The identity of the words a literal subject is named by, within its space:
/// every statement the same words name shares one, so the statements a later
/// binding of those words names are one index range.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub struct LiteralId([u8; 16]);

impl LiteralId {
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.0
    }
}

/// The subject of a statement no entity is bound to: the words the source
/// names it by, and the label its reference record gives them.
///
/// - Clinical note "The patient's daughter called the ward", nobody named →
///   words "The patient's daughter", label `described`.
/// - Chat "he called the clinic", no antecedent → words "he", label `pro_form`.
///
/// A literal subject is evidence of what was said. It never supports a claim,
/// a premise or a facet and is never a graph step.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct LiteralSubject {
    words: Box<str>,
    /// The position of the label in [`ReferenceLabel::ALL`].
    label: Option<u8>,
}

impl LiteralSubject {
    /// Words with their reference label, when the composer labelled them.
    /// Refuses blank words.
    #[must_use]
    pub fn new(words: &str, label: Option<ReferenceLabel>) -> Option<Self> {
        let words = words.trim();
        if words.is_empty() {
            return None;
        }
        Some(Self {
            words: words.into(),
            label: label.and_then(|label| {
                ReferenceLabel::ALL
                    .iter()
                    .position(|known| *known == label)
                    .and_then(|at| u8::try_from(at).ok())
            }),
        })
    }

    #[must_use]
    pub fn words(&self) -> &str {
        &self.words
    }

    #[must_use]
    pub fn label(&self) -> Option<ReferenceLabel> {
        self.label
            .and_then(|at| ReferenceLabel::ALL.get(usize::from(at)).copied())
    }

    /// Whether a later binding of the same words to an entity names this
    /// subject: words labelled a name or a description identify their
    /// referent by what they say; a pro-form, a word for an agent of the
    /// utterance, or words no label vouches for may name a different referent
    /// in each context.
    #[must_use]
    pub fn identifies_by_words(&self) -> bool {
        matches!(
            self.label(),
            Some(ReferenceLabel::Named | ReferenceLabel::Described)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::LiteralSubject;
    use crate::nodes::ReferenceLabel;

    #[test]
    fn only_a_name_or_a_description_identifies_its_referent_by_its_words() {
        let described =
            LiteralSubject::new(" the patient's daughter ", Some(ReferenceLabel::Described))
                .unwrap();
        assert_eq!(described.words(), "the patient's daughter");
        assert_eq!(described.label(), Some(ReferenceLabel::Described));
        assert!(described.identifies_by_words());
        assert!(LiteralSubject::new("Dr. Kim", Some(ReferenceLabel::Named))
            .unwrap()
            .identifies_by_words());
        assert!(!LiteralSubject::new("the reviewer", None)
            .unwrap()
            .identifies_by_words());
        for label in [ReferenceLabel::ProForm, ReferenceLabel::Speaker] {
            assert!(!LiteralSubject::new("he", Some(label))
                .unwrap()
                .identifies_by_words());
        }
        assert!(LiteralSubject::new("  ", None).is_none());
    }
}
