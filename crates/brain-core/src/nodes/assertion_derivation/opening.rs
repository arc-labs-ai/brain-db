//! The referents composition hands to admission without placing them under
//! an individual it can name: a referent it only describes, and a referent
//! it keeps open because nothing placed it.
//!
//! Identity comes from a name, never from a description. A described
//! referent is one individual identified by no name: admission binds it to
//! the one referent the space already holds under that description, else
//! holds it open under the description. An open referent is a referring role
//! composition could not place after asking the memory about it once more:
//! its fact is kept, and the referent waits under the name or the
//! description the role gave, or under no key at all when the role gave
//! neither, so it is kept as its words and never becomes an entity of its
//! own.
//!
//! A malformed role — a blank, uncited or forbidden name or description — is
//! refused, never opened.

use crate::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use crate::nodes::{ReferenceLabel, StructuralSlot};
use crate::time::Span;

use super::{ComposeReason, DetectionLabelId, FactFieldPath, PlacementFailure, RefusedWords};

/// Which words identify a referent that composition described or kept open.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReferentKeyKind {
    /// What the referent is called.
    Name,
    /// What kind of thing the referent is or which role it holds.
    Description,
}

impl ReferentKeyKind {
    pub const ALL: [Self; 2] = [Self::Name, Self::Description];
}

/// The words an open referent waits under: a name never matches a
/// description, since the kind is part of the key. Each word is trimmed,
/// nonblank, free of control characters and at most
/// [`MAX_SLOT_SPAN_BYTES`] bytes.
///
/// - Lab note "Neria Lopez, the study nurse, logged it", Neria Lopez unplaced
///   → `Name { "Neria Lopez", description "study nurse" }`.
/// - Ops log "the standby generator tripped", unplaced →
///   `Description("standby generator")`.
/// - Court record "the presiding judge recused", unplaced →
///   `Description("presiding judge")`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReferentKey {
    /// A name the role calls its referent by, and the description it gives
    /// beside the name, which identifies nothing.
    Name {
        name: Box<str>,
        description: Option<Box<str>>,
    },
    /// Only a description of the referent.
    Description(Box<str>),
}

impl ReferentKey {
    /// The key of a referent called `name`, described as `description`.
    ///
    /// # Errors
    ///
    /// [`ComposeReason::MalformedCandidate`] for blank words or control
    /// characters, [`ComposeReason::LimitExceeded`] for overlong words.
    pub fn named(name: &str, description: Option<&str>) -> Result<Self, ComposeReason> {
        Ok(Self::Name {
            name: key_words(name)?,
            description: description.map(key_words).transpose()?,
        })
    }

    /// The key of a referent only described as `description`.
    ///
    /// # Errors
    ///
    /// As [`Self::named`].
    pub fn described(description: &str) -> Result<Self, ComposeReason> {
        key_words(description).map(Self::Description)
    }

    #[must_use]
    pub const fn kind(&self) -> ReferentKeyKind {
        match self {
            Self::Name { .. } => ReferentKeyKind::Name,
            Self::Description(_) => ReferentKeyKind::Description,
        }
    }

    /// The words of the key: the name, or the description.
    #[must_use]
    pub fn words(&self) -> &str {
        match self {
            Self::Name { name, .. } => name,
            Self::Description(description) => description,
        }
    }

    /// The description the role gives its referent: the one beside a name,
    /// or a description key's own words.
    #[must_use]
    pub fn description(&self) -> Option<&str> {
        match self {
            Self::Name { description, .. } => description.as_deref(),
            Self::Description(description) => Some(description),
        }
    }
}

/// One individual a referring role only describes, placed by composition:
/// the role's words in the memory text, its reference label, the
/// description and the referent label for the kind the composer gave.
///
/// A pro-form whose antecedent the memory, its preceding turns or its source
/// only describe is described by the antecedent's description.
///
/// - Court record "The defendant appealed", described, particular →
///   `span("The defendant"), described, "defendant"`.
/// - Clinical note "she was discharged", she → the antecedent described as
///   "attending nurse" in an earlier turn → `span("she"), pro_form,
///   "attending nurse"`.
/// - Retail ticket "the returned blender was refunded" →
///   `span("the returned blender"), described, "returned blender"`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DescribedReferent {
    span: Span,
    label: ReferenceLabel,
    description: Box<str>,
    kind: Option<DetectionLabelId>,
}

impl DescribedReferent {
    /// # Errors
    ///
    /// As [`ReferentKey::named`] for the description.
    pub fn new(
        span: Span,
        label: ReferenceLabel,
        description: &str,
        kind: Option<DetectionLabelId>,
    ) -> Result<Self, ComposeReason> {
        Ok(Self {
            span,
            label,
            description: key_words(description)?,
            kind,
        })
    }

    /// The role's words in the memory text.
    #[must_use]
    pub const fn span(&self) -> Span {
        self.span
    }

    #[must_use]
    pub const fn label(&self) -> ReferenceLabel {
        self.label
    }

    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// The referent label for the kind the composer gave, when one matches.
    #[must_use]
    pub const fn kind(&self) -> Option<DetectionLabelId> {
        self.kind
    }
}

/// A referring role composition kept open: its words, where the memory text
/// cites them, its reference label, the key its referent waits under and
/// the referent label for the kind the composer gave. A role without a key
/// is kept as its words, marked open, and never becomes an entity.
///
/// - Lab note "Neria Lopez, the study nurse, logged it", Neria Lopez named
///   but declared generic → words `Neria Lopez`, named, key
///   `Name { "Neria Lopez", "study nurse" }`.
/// - Ops log "the standby generator tripped", no identity declared → words
///   `the standby generator`, described, key `Description("standby generator")`.
/// - Chat "They are so cute", no turn naming them → words `They`, pro_form,
///   no key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenReferent {
    words: Box<str>,
    span: Option<Span>,
    label: ReferenceLabel,
    key: Option<ReferentKey>,
    kind: Option<DetectionLabelId>,
}

impl OpenReferent {
    /// # Errors
    ///
    /// As [`ReferentKey::named`] for the role's words.
    pub fn new(
        words: &str,
        span: Option<Span>,
        label: ReferenceLabel,
        key: Option<ReferentKey>,
        kind: Option<DetectionLabelId>,
    ) -> Result<Self, ComposeReason> {
        Ok(Self {
            words: key_words(words)?,
            span,
            label,
            key,
            kind,
        })
    }

    /// The role's own words, quoted or given as its value.
    #[must_use]
    pub fn words(&self) -> &str {
        &self.words
    }

    /// The role's words in the memory text; `None` for a value the memory
    /// does not cite.
    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        self.span
    }

    #[must_use]
    pub const fn label(&self) -> ReferenceLabel {
        self.label
    }

    /// The key the referent waits under; `None` when the role is kept as
    /// its words.
    #[must_use]
    pub const fn key(&self) -> Option<&ReferentKey> {
        self.key.as_ref()
    }

    /// The referent label for the kind the composer gave, when one matches.
    #[must_use]
    pub const fn kind(&self) -> Option<DetectionLabelId> {
        self.kind
    }
}

/// The compose receipt's record of one referring role kept open: where the
/// role stands, its slot and reference label, the kind of key its referent
/// waits under (none when it is kept as its words), the key's words or else
/// the role's words, and why placement could not place it.
///
/// - Ops log "the standby generator tripped", no identity declared →
///   `roles[0]`, subject, described, description key, `standby generator`,
///   no_identity.
/// - Chat "They are so cute", no turn naming them → `roles[0]`, subject,
///   pro_form, no key, `They`, no_referent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoleOpening {
    path: FactFieldPath,
    slot: StructuralSlot,
    label: ReferenceLabel,
    key: Option<ReferentKeyKind>,
    words: Option<RefusedWords>,
    cause: PlacementFailure,
}

impl RoleOpening {
    /// The record of `referent`, kept open at `path` in `slot` because
    /// placement failed with `cause`.
    #[must_use]
    pub fn of(
        path: FactFieldPath,
        slot: StructuralSlot,
        referent: &OpenReferent,
        cause: PlacementFailure,
    ) -> Self {
        let words = referent.key().map_or(referent.words(), ReferentKey::words);
        Self {
            path,
            slot,
            label: referent.label(),
            key: referent.key().map(ReferentKey::kind),
            words: RefusedWords::new(words),
            cause,
        }
    }

    /// The record exactly as a receipt stored it.
    #[must_use]
    pub const fn new(
        path: FactFieldPath,
        slot: StructuralSlot,
        label: ReferenceLabel,
        key: Option<ReferentKeyKind>,
        words: Option<RefusedWords>,
        cause: PlacementFailure,
    ) -> Self {
        Self {
            path,
            slot,
            label,
            key,
            words,
            cause,
        }
    }

    #[must_use]
    pub const fn path(&self) -> FactFieldPath {
        self.path
    }

    #[must_use]
    pub const fn slot(&self) -> StructuralSlot {
        self.slot
    }

    #[must_use]
    pub const fn label(&self) -> ReferenceLabel {
        self.label
    }

    /// The kind of key the referent waits under; `None` when the role is
    /// kept as its words.
    #[must_use]
    pub const fn key(&self) -> Option<ReferentKeyKind> {
        self.key
    }

    /// The key's words, else the role's own words.
    #[must_use]
    pub const fn words(&self) -> Option<&RefusedWords> {
        self.words.as_ref()
    }

    #[must_use]
    pub const fn cause(&self) -> PlacementFailure {
        self.cause
    }
}

/// One opened role of a decoded compose row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenedRole {
    pub ordinal: u32,
    pub opening: RoleOpening,
}

/// `words` trimmed; blank words or control characters are malformed, words
/// over [`MAX_SLOT_SPAN_BYTES`] exceed the limit.
fn key_words(words: &str) -> Result<Box<str>, ComposeReason> {
    let words = words.trim();
    if words.is_empty() || words.chars().any(char::is_control) {
        return Err(ComposeReason::MalformedCandidate);
    }
    if words.len() > MAX_SLOT_SPAN_BYTES {
        return Err(ComposeReason::LimitExceeded);
    }
    Ok(words.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: u32, end: u32) -> Span {
        Span::new(start, end).unwrap()
    }

    #[test]
    fn a_name_key_never_equals_a_description_key_with_the_same_words() {
        for words in ["Corvel", "trustee", "db-7"] {
            let name = ReferentKey::named(words, None).unwrap();
            let description = ReferentKey::described(words).unwrap();
            assert_ne!(name, description, "{words}");
            assert_eq!(name.kind(), ReferentKeyKind::Name);
            assert_eq!(description.kind(), ReferentKeyKind::Description);
            assert_eq!(name.words(), description.words());
        }
    }

    #[test]
    fn a_name_key_carries_its_description_and_a_description_key_is_its_own() {
        let name = ReferentKey::named(" Imre Hal ", Some(" attending physician")).unwrap();
        assert_eq!(name.words(), "Imre Hal");
        assert_eq!(name.description(), Some("attending physician"));
        let bare = ReferentKey::named("R-2207", None).unwrap();
        assert_eq!(bare.description(), None);
        let described = ReferentKey::described("presiding judge").unwrap();
        assert_eq!(described.description(), Some("presiding judge"));
    }

    #[test]
    fn key_words_refuse_blank_control_and_overlong_words() {
        for blank in ["", "  "] {
            assert_eq!(
                ReferentKey::described(blank),
                Err(ComposeReason::MalformedCandidate)
            );
            assert_eq!(
                ReferentKey::named("Ilse Varga", Some(blank)),
                Err(ComposeReason::MalformedCandidate)
            );
        }
        assert_eq!(
            ReferentKey::named("pump\nP-7", None),
            Err(ComposeReason::MalformedCandidate)
        );
        assert_eq!(
            ReferentKey::described(&"w".repeat(MAX_SLOT_SPAN_BYTES + 1)),
            Err(ComposeReason::LimitExceeded)
        );
        assert!(ReferentKey::described(&"w".repeat(MAX_SLOT_SPAN_BYTES)).is_ok());
        assert_eq!(
            OpenReferent::new(" ", None, ReferenceLabel::ProForm, None, None),
            Err(ComposeReason::MalformedCandidate)
        );
    }

    #[test]
    fn an_opening_records_the_key_words_else_the_role_words() {
        let path: FactFieldPath = "facts[0].roles[1]".parse().unwrap();
        let keyed = OpenReferent::new(
            "the standby generator",
            Some(span(0, 21)),
            ReferenceLabel::Described,
            Some(ReferentKey::described("standby generator").unwrap()),
            None,
        )
        .unwrap();
        let opening = RoleOpening::of(
            path,
            StructuralSlot::Subject,
            &keyed,
            PlacementFailure::NoIdentity,
        );
        assert_eq!(opening.key(), Some(ReferentKeyKind::Description));
        assert_eq!(opening.words().unwrap().as_str(), "standby generator");
        assert_eq!(opening.label(), ReferenceLabel::Described);
        assert_eq!(opening.cause(), PlacementFailure::NoIdentity);
        let unkeyed = OpenReferent::new(
            "They",
            Some(span(0, 4)),
            ReferenceLabel::ProForm,
            None,
            None,
        )
        .unwrap();
        let opening = RoleOpening::of(
            path,
            StructuralSlot::Subject,
            &unkeyed,
            PlacementFailure::NoReferent,
        );
        assert_eq!(opening.key(), None);
        assert_eq!(opening.words().unwrap().as_str(), "They");
        assert_eq!(opening.path(), path);
    }
}
