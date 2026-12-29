//! The relations a space already records for the referents a memory names.
//!
//! One relation told in different words must land under one predicate, or a
//! read by relation sees only the facts filed under the words it was asked
//! with. Before composing a memory, the owner reads the open relations the
//! space's claims already use for every entity the memory names or declares
//! as an actor, and offers them to the composer; a fact that states one of
//! them cites it, and the fact is filed under that relation's base form and
//! definition whatever words the memory used.
//!
//! - Chat, earlier "I'm allergic to most reptiles" (`allergy trigger`,
//!   "substance or animal that causes an allergic reaction"); later "I'm
//!   allergic to cockroaches as well" cites it instead of coining `allergen`.
//! - Clinical note, earlier "patient takes metformin" (`take`, "use a
//!   medication regularly"); later "she is on lisinopril too" cites it.
//! - Ticket log, earlier "build 41 is blocked by the cert rotation"
//!   (`block`, "prevent from proceeding"); later "the outage held up the
//!   release" cites it.

/// One open relation the space records: its base form and the definition
/// that distinguishes its sense.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KnownRelation {
    base_form: Box<str>,
    definition: Box<str>,
}

impl KnownRelation {
    /// Longest definition offered beside a known relation, in bytes.
    pub const MAX_DEFINITION_BYTES: usize = 160;

    /// A relation of `base_form` in the sense `definition`; `None` when
    /// either is blank. The definition is cut at a character boundary to
    /// [`Self::MAX_DEFINITION_BYTES`] for the offer only: a citation files
    /// the fact under the full definition the space records.
    #[must_use]
    pub fn new(base_form: &str, definition: &str) -> Option<Self> {
        let base_form = base_form.trim();
        let definition = definition.trim();
        if base_form.is_empty() || definition.is_empty() {
            return None;
        }
        Some(Self {
            base_form: base_form.into(),
            definition: definition.into(),
        })
    }

    #[must_use]
    pub fn base_form(&self) -> &str {
        &self.base_form
    }

    #[must_use]
    pub fn definition(&self) -> &str {
        &self.definition
    }

    /// The definition as offered: at most [`Self::MAX_DEFINITION_BYTES`].
    #[must_use]
    pub fn offered_definition(&self) -> &str {
        let mut end = self.definition.len().min(Self::MAX_DEFINITION_BYTES);
        while !self.definition.is_char_boundary(end) {
            end -= 1;
        }
        &self.definition[..end]
    }
}

/// The known relations offered to one memory's composition, in offer order;
/// a composer cites one by its position. Bounded by [`KnownRelations::MAX`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KnownRelations(Vec<KnownRelation>);

static NONE: KnownRelations = KnownRelations(Vec::new());

impl KnownRelations {
    /// Most known relations offered to one memory.
    pub const MAX: usize = 96;

    /// The first [`Self::MAX`] distinct relations of `rows`.
    #[must_use]
    pub fn new(rows: impl IntoIterator<Item = KnownRelation>) -> Self {
        let mut kept: Vec<KnownRelation> = Vec::new();
        for row in rows {
            if kept.len() == Self::MAX {
                break;
            }
            if !kept.contains(&row) {
                kept.push(row);
            }
        }
        Self(kept)
    }

    /// No known relations.
    #[must_use]
    pub fn none() -> &'static Self {
        &NONE
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn as_slice(&self) -> &[KnownRelation] {
        &self.0
    }

    /// The known relation a composer cites by `key` (`r1` is the first).
    #[must_use]
    pub fn cited(&self, key: &str) -> Option<&KnownRelation> {
        let index: usize = key.trim().strip_prefix('r')?.parse().ok()?;
        self.0.get(index.checked_sub(1)?)
    }

    /// The key a composer cites the known relation at `index` by.
    #[must_use]
    pub fn key(index: usize) -> String {
        format!("r{}", index + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relation(base: &str, definition: &str) -> KnownRelation {
        KnownRelation::new(base, definition).expect("relation")
    }

    #[test]
    fn a_cited_key_names_the_offered_relation_in_each_domain() {
        let known = KnownRelations::new([
            relation(
                "allergy trigger",
                "substance that causes an allergic reaction",
            ),
            relation("take", "use a medication regularly"),
            relation("block", "prevent from proceeding"),
        ]);
        assert_eq!(known.cited("r1").unwrap().base_form(), "allergy trigger");
        assert_eq!(
            known.cited(" r2 ").unwrap().definition(),
            "use a medication regularly"
        );
        assert_eq!(known.cited("r3").unwrap().base_form(), "block");
    }

    #[test]
    fn a_key_naming_no_offered_relation_cites_nothing() {
        let known = KnownRelations::new([relation("take", "use a medication regularly")]);
        for key in ["r0", "r2", "p1", "1", "r", "rx", ""] {
            assert!(known.cited(key).is_none(), "{key}");
        }
    }

    #[test]
    fn keys_round_trip_through_their_positions() {
        let known = KnownRelations::new([relation("a", "x"), relation("b", "y")]);
        for index in 0..known.as_slice().len() {
            assert_eq!(
                known.cited(&KnownRelations::key(index)),
                known.as_slice().get(index)
            );
        }
    }

    #[test]
    fn repeated_relations_are_offered_once_and_the_offer_is_bounded() {
        let rows = (0..KnownRelations::MAX + 10)
            .map(|index| {
                relation(
                    &format!("verb {}", index % (KnownRelations::MAX + 5)),
                    "sense",
                )
            })
            .chain([relation("verb 0", "sense")]);
        let known = KnownRelations::new(rows);
        assert_eq!(known.as_slice().len(), KnownRelations::MAX);
        assert!(KnownRelation::new(" ", "sense").is_none());
        assert!(KnownRelation::new("verb", "").is_none());
    }

    #[test]
    fn a_long_definition_is_offered_cut_at_a_character_boundary() {
        let long = "é".repeat(KnownRelation::MAX_DEFINITION_BYTES);
        let known = relation("hold", &long);
        assert!(known.offered_definition().len() <= KnownRelation::MAX_DEFINITION_BYTES);
        assert!(long.starts_with(known.offered_definition()));
        assert_eq!(known.definition(), long);
    }
}
