//! The entity a part of a name designates.
//!
//! A person is referred to by a part of their name ("Margaret" for
//! "Margaret Okonkwo", "Okonkwo" too), an organization by the leading words
//! of its name ("Brightline" for "Brightline Logistics"), and anything by an
//! identifier its name holds ("T-12" for "Sensor T-12"). A spelling
//! no entity holds as a name or alias designates the one live entity of its
//! space, type and kind whose name or alias holds the spelling's words that
//! way, with more words of its own. Several such entities leave the spelling
//! ambiguous: none is chosen, and each is a candidate. Other kinds are not
//! referred to by plain words of their names ("Victoria" is not "Victoria
//! Station"), so such a spelling of another kind designates nothing here.
//!
//! The search reads a bounded trigram candidate set of the spelling
//! ([`TrigramBounds::DEFAULT`]), so its work does not grow with the space.

use brain_core::{EntityId, EntityKind, EntityTypeId};
use redb::WriteTransaction;

use super::ops::{
    entity_get_inside_wtxn, entity_identity_get_inside_wtxn, normalize_name, EntityOpError,
};
use super::trigram::{bounded_candidates_wtxn, TrigramBounds};
use crate::tables::scope::RowScope;
use crate::EntityKeys;

/// What a part of a name designates in a space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartialName {
    /// The one entity whose name holds the spelling.
    One(EntityId),
    /// Several entities hold it: the spelling designates none of them.
    Several(Vec<EntityId>),
    /// No entity holds it, or the kind is not referred to by name parts.
    None,
}

/// How a kind is referred to by part of its name.
#[derive(Clone, Copy)]
enum Part {
    /// Any of the name's words, in order (a person's first or last name).
    Words,
    /// The name's leading words (an organization's short name).
    Leading,
}

/// The entity of `entity_type` and `kind` in `scope` that `spelling`, a
/// spelling no entity holds as a name or alias, designates as a part of its
/// name, as the module documentation describes.
pub fn entity_named_in_part(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_type: EntityTypeId,
    kind: &EntityKind,
    spelling: &str,
) -> Result<PartialName, EntityOpError> {
    let part = if kind.is_person() || is_identifier(spelling) {
        Part::Words
    } else if kind.is_organization() {
        Part::Leading
    } else {
        return Ok(PartialName::None);
    };
    let wanted = name_words(spelling);
    if wanted.is_empty() {
        return Ok(PartialName::None);
    }
    let found = bounded_candidates_wtxn(
        txn,
        scope,
        entity_type,
        &normalize_name(spelling),
        TrigramBounds::DEFAULT,
    )?;
    let mut holders = Vec::new();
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
        let holds = entity
            .canonical_name
            .iter()
            .chain(&entity.aliases)
            .any(|name| holds_part(&name_words(name), &wanted, part));
        if holds && !holders.contains(&id) {
            holders.push(id);
        }
    }
    Ok(match holders.as_slice() {
        [] => PartialName::None,
        [only] if !found.truncated() => PartialName::One(*only),
        _ => PartialName::Several(holders),
    })
}

/// Whether `wanted` is a part of the name `words`, with fewer words.
fn holds_part(words: &[String], wanted: &[String], part: Part) -> bool {
    if wanted.len() >= words.len() {
        return false;
    }
    match part {
        Part::Leading => words.starts_with(wanted),
        Part::Words => {
            let mut words = words.iter();
            wanted
                .iter()
                .all(|word| words.any(|candidate| candidate == word))
        }
    }
}

/// Whether a word of `spelling` mixes letters and digits ("T-12", "INC-2041").
fn is_identifier(spelling: &str) -> bool {
    spelling
        .split_whitespace()
        .any(|word| word.chars().any(char::is_alphabetic) && word.chars().any(char::is_numeric))
}

/// The lowercased runs of letters and digits of `text`: the words a part of
/// a name is compared by.
pub fn name_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    for character in normalize_name(text).chars() {
        if character.is_alphanumeric() {
            word.push(character);
        } else if !word.is_empty() {
            out.push(std::mem::take(&mut word));
        }
    }
    if !word.is_empty() {
        out.push(word);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str) -> Vec<String> {
        name_words(text)
    }

    #[test]
    fn a_first_or_last_name_is_a_part_of_a_persons_name() {
        let name = w("Margaret Okonkwo");
        assert!(holds_part(&name, &w("Margaret"), Part::Words));
        assert!(holds_part(&name, &w("Okonkwo"), Part::Words));
        assert!(!holds_part(&name, &w("Margaret Okonkwo"), Part::Words));
        assert!(!holds_part(&name, &w("Marg"), Part::Words));
    }

    #[test]
    fn a_word_mixing_letters_and_digits_is_an_identifier() {
        assert!(is_identifier("T-12"));
        assert!(is_identifier("pump P7"));
        assert!(!is_identifier("bay"));
        assert!(!is_identifier("12"));
    }

    #[test]
    fn only_the_leading_words_are_an_organizations_short_name() {
        let name = w("Brightline Logistics");
        assert!(holds_part(&name, &w("Brightline"), Part::Leading));
        assert!(!holds_part(&name, &w("Logistics"), Part::Leading));
    }
}
