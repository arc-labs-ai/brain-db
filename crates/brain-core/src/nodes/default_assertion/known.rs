//! The single-valued properties a space already records for the referents a
//! memory names.
//!
//! A memory that updates a fact must land in the same (subject, property)
//! cell as the fact it updates, or the earlier value is never superseded.
//! Before composing a memory, the owner reads the cells of every space entity
//! whose name the memory spells and offers them to the composer; a fact that
//! states a new value of one of them cites it, and the fact then takes that
//! cell's holder as its subject and that cell's property name, whatever words
//! the memory used for either.
//!
//! - Chat, earlier "the team standup moves to 10:00" (holder `team standup`,
//!   property `start time`); later "Our team standup is at 9:30" cites it and
//!   is filed under `start time`, not `scheduled time`.
//! - Contract, earlier "the contract renews at $48,000 per year" (holder
//!   `contract`, property `annual price`); later "the renewal drops to
//!   $45,000" cites it and binds its subject to `contract`.
//! - Clinical note, earlier "Patient's blood pressure 150/95" (holder
//!   `patient`, property `blood pressure`); later "BP now 130/85" cites it.

use super::property::{PropertyValues, StateProperty};
use crate::nodes::EntityKind;

/// One single-valued property the space records for an entity: the
/// holder's name as offered, the other names it goes by here (the name the
/// space records, the memory's word for it), the property's name, and the
/// value currently recorded — a value's text, or the recorded name and kind
/// of an entity value.
///
/// - Chat "Priya moved to Amsterdam" → holder `Priya` (recorded `Priya
///   Raman`), property `place of residence`, value `Berlin`, kind `place`.
/// - Contract note "Acme Corp cut the price" → holder `Acme Corp`, property
///   `annual price`, value `$48,000 per year`, no kind.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KnownProperty {
    holder: Box<str>,
    holder_names: Vec<Box<str>>,
    property: StateProperty,
    value: Option<Box<str>>,
    value_kind: Option<EntityKind>,
    restated: bool,
}

/// `value` trimmed and cut at a character boundary to
/// [`KnownProperty::MAX_VALUE_BYTES`]; `None` when blank.
fn bounded_value(value: &str) -> Option<Box<str>> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    let mut end = value.len().min(KnownProperty::MAX_VALUE_BYTES);
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    Some(value[..end].into())
}

impl KnownProperty {
    /// Longest value text offered beside a known property, in bytes.
    pub const MAX_VALUE_BYTES: usize = 128;

    /// A known property of `holder`; `None` when the holder is blank or the
    /// property name cannot name a property. A longer value is cut at a
    /// character boundary.
    #[must_use]
    pub fn new(holder: &str, property: &str, value: Option<&str>) -> Option<Self> {
        let holder = holder.trim();
        if holder.is_empty() {
            return None;
        }
        let property = StateProperty::new(property, PropertyValues::One).ok()?;
        Some(Self {
            holder: holder.into(),
            holder_names: Vec::new(),
            property,
            value: value.and_then(bounded_value),
            value_kind: None,
            restated: false,
        })
    }

    /// Most other names a holder is matched by.
    pub const MAX_HOLDER_NAMES: usize = 4;

    /// The cell with another name its holder goes by here: the name the
    /// space records, or a word of the memory naming the holder. A blank
    /// name, one already held, or one past [`Self::MAX_HOLDER_NAMES`] adds
    /// nothing.
    #[must_use]
    pub fn with_holder_name(mut self, name: &str) -> Self {
        let name = name.trim();
        let held = self
            .holder_names()
            .any(|known| known.eq_ignore_ascii_case(name));
        if !name.is_empty() && !held && self.holder_names.len() < Self::MAX_HOLDER_NAMES {
            self.holder_names.push(name.into());
        }
        self
    }

    /// The cell holding `value`, a value that is not an entity.
    #[must_use]
    pub fn with_value(mut self, value: &str) -> Self {
        self.value = bounded_value(value);
        self.value_kind = None;
        self
    }

    /// The cell holding an entity: its recorded name is the value, and its
    /// kind, when the space knows one, is the value's kind.
    #[must_use]
    pub fn with_entity_value(mut self, name: &str, kind: Option<EntityKind>) -> Self {
        self.value = bounded_value(name);
        self.value_kind = self.value.is_some().then_some(kind).flatten();
        self
    }

    /// The holder's name, as the memory spells it.
    #[must_use]
    pub fn holder(&self) -> &str {
        &self.holder
    }

    /// Every name the holder goes by here: the offered spelling first, then
    /// each other name it was given.
    pub fn holder_names(&self) -> impl Iterator<Item = &str> {
        std::iter::once(&*self.holder).chain(self.holder_names.iter().map(|name| &**name))
    }

    /// The single-valued property a fact citing this cell states.
    #[must_use]
    pub const fn property(&self) -> &StateProperty {
        &self.property
    }

    /// The value the space currently records: a value's text, or an entity
    /// value's recorded name. `None` when the cell's current claim denies
    /// its value or holds something with no name.
    #[must_use]
    pub fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }

    /// The kind of the entity the cell holds; `None` for a value that is not
    /// an entity, or an entity of no known kind.
    #[must_use]
    pub const fn value_kind(&self) -> Option<&EntityKind> {
        self.value_kind.as_ref()
    }

    /// Whether an earlier composition of this memory stated or denied this
    /// cell's value for its holder without citing the cell.
    #[must_use]
    pub const fn is_restated(&self) -> bool {
        self.restated
    }
}

/// The known properties offered to one memory's composition, in offer order;
/// a composer cites one by its position. Bounded by [`KnownProperties::MAX`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KnownProperties(Vec<KnownProperty>);

static NONE: KnownProperties = KnownProperties(Vec::new());

impl KnownProperties {
    /// Most known properties offered to one memory.
    pub const MAX: usize = 32;

    /// The first [`Self::MAX`] distinct `(holder, property)` cells of `rows`.
    #[must_use]
    pub fn new(rows: impl IntoIterator<Item = KnownProperty>) -> Self {
        let mut kept: Vec<KnownProperty> = Vec::new();
        for row in rows {
            if kept.len() == Self::MAX {
                break;
            }
            let repeated = kept.iter().any(|known| {
                known.property == row.property && known.holder.eq_ignore_ascii_case(&row.holder)
            });
            if !repeated {
                kept.push(row);
            }
        }
        Self(kept)
    }

    /// No known properties.
    #[must_use]
    pub fn none() -> &'static Self {
        &NONE
    }

    /// The same cells, each marked restated when `restated` holds for it.
    #[must_use]
    pub fn restating(mut self, restated: impl Fn(&KnownProperty) -> bool) -> Self {
        for cell in &mut self.0 {
            cell.restated = restated(cell);
        }
        self
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn as_slice(&self) -> &[KnownProperty] {
        &self.0
    }

    /// The known property a composer cites by `key` (`p1` is the first).
    #[must_use]
    pub fn cited(&self, key: &str) -> Option<&KnownProperty> {
        let index: usize = key.trim().strip_prefix('p')?.parse().ok()?;
        self.0.get(index.checked_sub(1)?)
    }

    /// The key a composer cites the known property at `index` by.
    #[must_use]
    pub fn key(index: usize) -> String {
        format!("p{}", index + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cited_key_names_the_offered_cell_in_each_domain() {
        let known = KnownProperties::new([
            KnownProperty::new("team standup", "Start  Time", Some("T10:00")).unwrap(),
            KnownProperty::new("contract", "annual price", Some("$48,000 per year")).unwrap(),
            KnownProperty::new("patient", "blood pressure", None).unwrap(),
        ]);
        assert_eq!(known.cited("p1").unwrap().property().name(), "start time");
        assert_eq!(known.cited(" p2 ").unwrap().holder(), "contract");
        assert_eq!(known.cited("p3").unwrap().value(), None);
        assert_eq!(known.cited("p0"), None);
        assert_eq!(known.cited("p4"), None);
        assert_eq!(known.cited("start time"), None);
        assert_eq!(KnownProperties::key(1), "p2");
    }

    #[test]
    fn known_properties_are_distinct_cells_and_bounded() {
        let rows = (0..KnownProperties::MAX + 5)
            .map(|index| KnownProperty::new(&format!("sensor {index}"), "reading", None).unwrap());
        assert_eq!(
            KnownProperties::new(rows).as_slice().len(),
            KnownProperties::MAX
        );
        let repeated = KnownProperties::new([
            KnownProperty::new("Tenant", "notice period", Some("60 days")).unwrap(),
            KnownProperty::new("tenant", "Notice Period", Some("30 days")).unwrap(),
        ]);
        assert_eq!(repeated.as_slice().len(), 1);
        assert!(KnownProperty::new(" ", "reading", None).is_none());
        let long = "é".repeat(KnownProperty::MAX_VALUE_BYTES);
        let cut = KnownProperty::new("pump", "pressure", Some(&long)).unwrap();
        assert!(cut.value().unwrap().len() <= KnownProperty::MAX_VALUE_BYTES);
    }

    #[test]
    fn an_entity_value_carries_its_kind_and_the_holder_its_other_names() {
        let cell = KnownProperty::new("Priya", "place of residence", None)
            .unwrap()
            .with_holder_name("Priya Raman")
            .with_holder_name("PRIYA")
            .with_holder_name(" ")
            .with_entity_value("Berlin", EntityKind::new("place"));
        assert_eq!(cell.value(), Some("Berlin"));
        assert_eq!(cell.value_kind().map(EntityKind::as_str), Some("place"));
        assert_eq!(
            cell.holder_names().collect::<Vec<_>>(),
            ["Priya", "Priya Raman"]
        );
        let literal = cell.clone().with_value("$12 a month");
        assert_eq!(literal.value(), Some("$12 a month"));
        assert_eq!(literal.value_kind(), None, "a literal value has no kind");
        let nameless = cell.with_entity_value(" ", EntityKind::new("place"));
        assert_eq!((nameless.value(), nameless.value_kind()), (None, None));
        let mut many = KnownProperty::new("pump", "pressure", None).unwrap();
        for index in 0..KnownProperty::MAX_HOLDER_NAMES + 3 {
            many = many.with_holder_name(&format!("pump {index}"));
        }
        assert_eq!(
            many.holder_names().count(),
            KnownProperty::MAX_HOLDER_NAMES + 1
        );
    }

    #[test]
    fn restating_marks_only_the_cells_it_names() {
        let known = KnownProperties::new([
            KnownProperty::new("Priya", "employer", Some("Halcyon")).unwrap(),
            KnownProperty::new("Priya", "place of residence", Some("Berlin")).unwrap(),
        ])
        .restating(|cell| cell.property().name() == "place of residence");
        let marked: Vec<bool> = known
            .as_slice()
            .iter()
            .map(KnownProperty::is_restated)
            .collect();
        assert_eq!(marked, [false, true]);
    }
}
