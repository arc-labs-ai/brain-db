//! The case and number fold of a common-noun entity name.
//!
//! Two descriptions of one referent that differ only by case or grammatical
//! number ("turtle" and "Turtles", "the invoice" and "invoices") name one
//! entity of their kind. Each whitespace word of the name is case-folded,
//! and a word of letters only is reduced to its stem by the Snowball stemmer
//! of the space's lexical language, the one the lexical index stems with; a
//! word holding a digit or a joining mark keeps its folded spelling
//! ("payments-api", "T-12"). Two names fold alike when their words agree one
//! for one, so a name keeps every word that distinguishes it: "second draft"
//! and "draft" fold apart. Proper names are never folded: they match by
//! their case fold alone.
//!
//! - Chat "my turtles" and later "the turtle" → one `turtle` thing.
//! - Ops note "the failing builds" and later "the failing build" → one thing.
//! - Contract "the second draft" and "the draft" → two things.

use std::sync::LazyLock;

use brain_core::{EntityId, EntityKind, EntityTypeId};
use redb::WriteTransaction;
use rust_stemmers::{Algorithm, Stemmer};

use crate::entity::ops::{
    entity_get_inside_wtxn, entity_identity_get_inside_wtxn, normalize_name, EntityOpError,
};
use crate::entity::trigram::{bounded_candidates_wtxn, TrigramBounds};
use crate::tables::entity_mention::EntityKeys;
use crate::tables::scope::RowScope;

/// The stemming language of `[retrieval] lexical_language`, resolved once;
/// `None` when it names no Snowball language, which folds case alone.
static LANGUAGE: LazyLock<Option<Algorithm>> =
    LazyLock::new(|| language(&brain_core::RetrievalTuning::active().lexical_language));

/// The Snowball algorithm a language name selects (`"english"` → English);
/// `None` for `"none"` and any name that is no Snowball language.
fn language(name: &str) -> Option<Algorithm> {
    let name = name.trim().to_lowercase();
    let mut letters = name.chars();
    let first = letters.next()?;
    let variant: String = first.to_uppercase().chain(letters).collect();
    serde_json::from_value(serde_json::Value::String(variant)).ok()
}

/// A name under the case and number fold: its words, each case-folded and,
/// when it is letters only, stemmed.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FoldedName(Vec<String>);

impl FoldedName {
    /// The fold of `spelling` under the space's lexical language; `None` for
    /// a spelling with no word.
    #[must_use]
    pub fn of(spelling: &str) -> Option<Self> {
        Self::with(spelling, (*LANGUAGE).map(Stemmer::create).as_ref())
    }

    fn with(spelling: &str, stemmer: Option<&Stemmer>) -> Option<Self> {
        let normalized = normalize_name(spelling);
        let words: Vec<String> = normalized
            .split(' ')
            .map(|word| word.trim_matches(|ch: char| !ch.is_alphanumeric()))
            .filter(|word| !word.is_empty())
            .map(|word| match stemmer {
                Some(stemmer) if word.chars().all(char::is_alphabetic) => {
                    stemmer.stem(word).into_owned()
                }
                _ => word.to_owned(),
            })
            .collect();
        (!words.is_empty()).then_some(Self(words))
    }

    /// The preimage of the fold's index tag: the folded words behind a mark
    /// no normalised spelling begins with, so it never equals a name's tag.
    #[must_use]
    pub fn preimage(&self) -> String {
        format!("\u{1e}{}", self.0.join(" "))
    }

    /// Whether `words`, a folded text, holds this name as consecutive words.
    #[must_use]
    pub fn occurs_in(&self, words: &[String]) -> bool {
        words
            .windows(self.0.len())
            .any(|window| window == self.0.as_slice())
    }
}

/// The folded words of `text`, as [`FoldedName::of`] folds a name; empty for
/// a text with no word.
#[must_use]
pub fn folded_words(text: &str) -> Vec<String> {
    FoldedName::of(text)
        .map(|folded| folded.0)
        .unwrap_or_default()
}

/// The one live entity of `entity_type` and `kind` in `scope` whose name or
/// alias folds like `folded` (the fold of `spelling`), read from the bounded
/// trigram candidates of `spelling`; `None` when none does, when several do,
/// or when more entities qualified than the candidate cap reads.
///
/// # Errors
/// Storage and key errors from the transaction.
pub fn entity_folded_alike(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_type: EntityTypeId,
    kind: &EntityKind,
    spelling: &str,
    folded: &FoldedName,
) -> Result<Option<EntityId>, EntityOpError> {
    let found = bounded_candidates_wtxn(
        txn,
        scope,
        entity_type,
        &normalize_name(spelling),
        TrigramBounds::DEFAULT,
    )?;
    let mut alike = None;
    for &(id, _) in found.candidates() {
        let Some(row) = entity_identity_get_inside_wtxn(txn, id)? else {
            continue;
        };
        if row.scope() != scope
            || row.entity_type() != entity_type
            || row.is_tombstoned()
            || row.merged_into().is_some()
            || row.kind.as_deref() != Some(kind.as_str())
        {
            continue;
        }
        let Some(entity) = entity_get_inside_wtxn(txn, keys, id)? else {
            continue;
        };
        let folds_alike = entity
            .canonical_name
            .iter()
            .chain(&entity.aliases)
            .any(|name| FoldedName::of(name).as_ref() == Some(folded));
        if !folds_alike {
            continue;
        }
        if alike.is_some_and(|other| other != id) {
            return Ok(None);
        }
        alike = Some(id);
    }
    Ok(alike.filter(|_| !found.truncated()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn english(spelling: &str) -> Option<FoldedName> {
        FoldedName::with(spelling, Some(&Stemmer::create(Algorithm::English)))
    }

    #[test]
    fn names_differing_only_by_case_or_number_fold_alike_in_each_domain() {
        for (one, other) in [
            ("turtle", "Turtles"),
            ("failing build", "failing builds"),
            ("Invoice", "invoices"),
            ("blood panel", "Blood Panels"),
            ("berry", "berries"),
        ] {
            assert_eq!(english(one), english(other), "{one} / {other}");
        }
    }

    #[test]
    fn a_distinguishing_word_keeps_names_apart() {
        for (one, other) in [
            ("second draft", "draft"),
            ("draft", "final draft"),
            ("night nurse", "nurse"),
            ("primary database", "replica database"),
        ] {
            assert_ne!(english(one), english(other), "{one} / {other}");
        }
    }

    #[test]
    fn a_word_with_digits_or_joining_marks_keeps_its_folded_spelling() {
        assert_eq!(english("Pump P-7s").unwrap().0[1], "p-7s");
        assert_eq!(english("payments-api").unwrap().0, ["payments-api"]);
        assert_ne!(english("payments-api"), english("payment-api"));
    }

    #[test]
    fn no_language_folds_case_alone_and_a_blank_name_folds_to_nothing() {
        assert_eq!(
            FoldedName::with("Turtles", None),
            FoldedName::with("turtles", None)
        );
        assert_ne!(
            FoldedName::with("turtle", None),
            FoldedName::with("turtles", None)
        );
        assert!(english("  ").is_none());
        assert!(english("--").is_none());
        assert_eq!(language("english"), Some(Algorithm::English));
        assert_eq!(language(" French "), Some(Algorithm::French));
        assert_eq!(language("none"), None);
        assert_eq!(language("klingon"), None);
        assert_eq!(language(""), None);
    }

    #[test]
    fn a_folded_name_occurs_in_a_text_only_as_consecutive_words() {
        let text = english("Two failing builds blocked the release").unwrap();
        assert!(english("failing build").unwrap().occurs_in(&text.0));
        assert!(!english("build failing").unwrap().occurs_in(&text.0));
        assert!(!english("release notes").unwrap().occurs_in(&text.0));
        let ward = english("Moved from ward 4 to ward 5.").unwrap();
        assert!(english("Ward 4").unwrap().occurs_in(&ward.0));
        assert!(!english("ward 6").unwrap().occurs_in(&ward.0));
    }
}
