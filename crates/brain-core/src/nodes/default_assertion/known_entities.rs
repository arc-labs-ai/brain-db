//! The entities a space already records that a memory may name.
//!
//! One referent told by different spellings must land on one entity, or a
//! read by entity sees only the facts filed under the spelling it was asked
//! with. Before composing a memory, the owner reads the space's entities that
//! the memory or its preceding turns mention, by name or alias, then the
//! space's most-mentioned entities, and offers them to the composer; a role
//! that names one of them cites it, and the role binds that entity whatever
//! spelling the memory used.
//!
//! - Chat, earlier "Joanna Reyes joined" (`Joanna Reyes`, person, also
//!   `Jo`); later "Jo said hi" cites it instead of coining `Jo`.
//! - Ops log, earlier "payments-api leaked connections" (`payments-api`,
//!   thing); later "the payments service restarted" cites it.
//! - Legal filing, earlier "Northwind Holdings filed" (`Northwind Holdings`,
//!   organization, also `Northwind`); later "Northwind appealed" cites it.

/// One entity the space records: its canonical name, its kind, and the other
/// names it is recorded under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KnownEntity {
    name: Box<str>,
    kind: Box<str>,
    also_called: Vec<Box<str>>,
}

impl KnownEntity {
    /// Most other names offered beside one known entity.
    pub const MAX_ALSO_CALLED: usize = 8;

    /// The entity named `name` of `kind`, also called `also_called`. Blank
    /// aliases, aliases repeating the name and repeated aliases are dropped,
    /// and at most [`Self::MAX_ALSO_CALLED`] are kept, in the order given.
    #[must_use]
    pub fn new(
        name: impl Into<Box<str>>,
        kind: impl Into<Box<str>>,
        also_called: Vec<Box<str>>,
    ) -> Self {
        let name: Box<str> = name.into().trim().into();
        let kind: Box<str> = kind.into().trim().into();
        let mut kept: Vec<Box<str>> = Vec::new();
        for alias in also_called {
            if kept.len() == Self::MAX_ALSO_CALLED {
                break;
            }
            let alias = alias.trim();
            if alias.is_empty() || alias == &*name || kept.iter().any(|known| &**known == alias) {
                continue;
            }
            kept.push(alias.into());
        }
        Self {
            name,
            kind,
            also_called: kept,
        }
    }

    /// The canonical name the space records.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The entity's kind: one of the space's name kinds.
    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// The other names the space records for the entity, at most
    /// [`Self::MAX_ALSO_CALLED`].
    #[must_use]
    pub fn also_called(&self) -> &[Box<str>] {
        &self.also_called
    }
}

/// The known entities offered to one memory's composition, in offer order; a
/// composer cites one by its key. Distinct by (name, kind) and bounded by
/// [`KnownEntities::MAX`]; an entity with a blank name is never offered.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KnownEntities(Vec<KnownEntity>);

static NONE: KnownEntities = KnownEntities(Vec::new());

impl KnownEntities {
    /// Most known entities offered to one memory.
    pub const MAX: usize = 64;

    /// The first [`Self::MAX`] entities of `entities` distinct by (name, kind).
    #[must_use]
    pub fn new(entities: Vec<KnownEntity>) -> Self {
        let mut kept: Vec<KnownEntity> = Vec::new();
        for entity in entities {
            if kept.len() == Self::MAX {
                break;
            }
            if entity.name.is_empty()
                || kept
                    .iter()
                    .any(|known| known.name == entity.name && known.kind == entity.kind)
            {
                continue;
            }
            kept.push(entity);
        }
        Self(kept)
    }

    /// No known entities.
    #[must_use]
    pub fn none() -> &'static Self {
        &NONE
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &KnownEntity> {
        self.0.iter()
    }

    /// The key a composer cites the known entity at `index` by (`e1` is the
    /// first).
    #[must_use]
    pub fn key(index: usize) -> String {
        format!("e{}", index + 1)
    }

    /// The known entity a composer cites by `key`.
    #[must_use]
    pub fn cited(&self, key: &str) -> Option<&KnownEntity> {
        let index: usize = key.trim().strip_prefix('e')?.parse().ok()?;
        self.0.get(index.checked_sub(1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(name: &str, kind: &str, also: &[&str]) -> KnownEntity {
        KnownEntity::new(
            name,
            kind,
            also.iter().map(|alias| (*alias).into()).collect(),
        )
    }

    #[test]
    fn a_cited_key_names_the_offered_entity_in_each_domain() {
        let known = KnownEntities::new(vec![
            entity("Joanna Reyes", "person", &["Jo"]),
            entity("payments-api", "thing", &[]),
            entity("Northwind Holdings", "organization", &["Northwind"]),
            entity("Ward 4", "place", &[]),
        ]);
        assert_eq!(known.cited("e1").unwrap().name(), "Joanna Reyes");
        assert_eq!(known.cited(" e2 ").unwrap().kind(), "thing");
        let filer = known.cited("e3").unwrap();
        assert_eq!(filer.also_called(), [Box::<str>::from("Northwind")]);
        assert_eq!(known.cited("e4").unwrap().name(), "Ward 4");
        assert_eq!(known.len(), 4);
    }

    #[test]
    fn a_key_naming_no_offered_entity_cites_nothing() {
        let known = KnownEntities::new(vec![entity("Dr. Patel", "person", &[])]);
        for key in ["e0", "e2", "r1", "1", "e", "ex", "", "e-1"] {
            assert!(known.cited(key).is_none(), "{key}");
        }
    }

    #[test]
    fn keys_round_trip_through_their_positions() {
        let known = KnownEntities::new(vec![
            entity("defendant", "person", &[]),
            entity("primary database", "thing", &[]),
        ]);
        for (index, offered) in known.iter().enumerate() {
            assert_eq!(known.cited(&KnownEntities::key(index)), Some(offered));
        }
        assert_eq!(KnownEntities::key(0), "e1");
        assert_eq!(KnownEntities::key(9), "e10");
    }

    #[test]
    fn repeated_entities_are_offered_once_and_the_offer_is_bounded() {
        let rows: Vec<KnownEntity> = (0..KnownEntities::MAX + 10)
            .map(|index| entity(&format!("sensor {index}"), "thing", &[]))
            .chain([entity("sensor 0", "thing", &["S0"])])
            .collect();
        let known = KnownEntities::new(rows);
        assert_eq!(known.len(), KnownEntities::MAX);
        assert_eq!(
            known
                .iter()
                .filter(|known| known.name() == "sensor 0")
                .count(),
            1
        );
        assert!(known.cited("e1").unwrap().also_called().is_empty());
    }

    #[test]
    fn one_name_of_two_kinds_is_offered_as_two_entities() {
        let known = KnownEntities::new(vec![
            entity("Jordan", "person", &[]),
            entity("Jordan", "place", &[]),
            entity("Jordan", "person", &[]),
        ]);
        let kinds: Vec<_> = known.iter().map(KnownEntity::kind).collect();
        assert_eq!(kinds, ["person", "place"]);
    }

    #[test]
    fn aliases_are_distinct_bounded_and_never_repeat_the_name() {
        let many: Vec<String> = (0..KnownEntity::MAX_ALSO_CALLED + 4)
            .map(|index| format!("alias {index}"))
            .collect();
        let mut also: Vec<&str> = vec!["Acme Corp", " ", "Acme", "Acme"];
        also.extend(many.iter().map(String::as_str));
        let known = entity("Acme Corp", "organization", &also);
        assert_eq!(known.also_called().len(), KnownEntity::MAX_ALSO_CALLED);
        assert_eq!(&*known.also_called()[0], "Acme");
        assert!(known
            .also_called()
            .iter()
            .all(|alias| &**alias != "Acme Corp"));
    }

    #[test]
    fn no_known_entities_is_empty_and_cites_nothing() {
        let none = KnownEntities::none();
        assert!(none.is_empty());
        assert_eq!(none.len(), 0);
        assert!(none.cited("e1").is_none());
        assert_eq!(*none, KnownEntities::default());
        assert!(KnownEntities::new(vec![entity("  ", "person", &[])]).is_empty());
    }
}
