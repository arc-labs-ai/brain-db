use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use super::{ComposeReason, COMPOSE_ORDINAL_STRIDE, MAX_DERIVATION_CANDIDATES, MAX_REFUSED_WORDS};
use crate::nodes::{ReferenceLabel, StructuralSlot};

macro_rules! fields {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
        pub enum FactField { $($variant),+ }

        impl FactField {
            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $($name => Some(Self::$variant),)+
                    _ => None,
                }
            }

            const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }

            /// The bytes of the longest field name.
            const LONGEST_NAME: usize = {
                let names = [$($name),+];
                let mut longest = 0;
                let mut index = 0;
                while index < names.len() {
                    if names[index].len() > longest {
                        longest = names[index].len();
                    }
                    index += 1;
                }
                longest
            };
        }
    };
}

fields! {
    Id => "id", Quote => "quote", Predicate => "predicate", BaseForm => "base_form",
    Definition => "definition", Roles => "roles", Role => "role",
    Circumstances => "circumstances", Kind => "kind", Polarity => "polarity",
    Modality => "modality", Recurrence => "recurrence", Time => "time",
    Value => "value", Precision => "precision", Anchor => "anchor",
    Source => "source", Who => "who", RelayedBy => "relayed_by", Basis => "basis",
    Links => "links", Relation => "relation", Target => "target",
    Property => "property", Name => "name", Values => "values", Known => "known", Symmetric => "symmetric",
    ValueTime => "value_time", Ref => "ref", SpeechAct => "speech_act", Rule => "rule",
    Holder => "holder", Holding => "holding", Class => "class", Text => "text",
    Quantity => "quantity", Flag => "flag", Approximate => "approximate",
    Identity => "identity", Members => "members", Description => "description",
    SameAs => "same_as",
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FactPathSegment {
    Field(FactField),
    Index(u16),
}

/// The longest rendered [`FactFieldPath`], in bytes: `facts[` and a fact
/// index, then up to three segments, each a field name after a dot or an
/// index in brackets.
pub const MAX_FACT_PATH_BYTES: usize = {
    const INDEX_DIGITS: usize = 5; // u16::MAX
    let field = 1 + FactField::LONGEST_NAME;
    let index = 2 + INDEX_DIGITS;
    "facts[]".len() + INDEX_DIGITS + 3 * if field > index { field } else { index }
};

/// A bounded location in one compose response, indexed from zero.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FactFieldPath {
    fact: u16,
    segments: [Option<FactPathSegment>; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
#[error("invalid compose fact field path")]
pub struct InvalidFactFieldPath;

impl FactFieldPath {
    pub fn depth(self) -> usize {
        self.segments.iter().flatten().count()
    }

    /// Whether this path is `field` of one of its fact's roles
    /// (`facts[i].roles[j].<field>`).
    ///
    /// - `facts[0].roles[1].known` with `Known` → `true`.
    /// - `facts[0].predicate.known` with `Known` → `false`.
    #[must_use]
    pub fn is_role_field(self, field: FactField) -> bool {
        matches!(
            self.segments,
            [
                Some(FactPathSegment::Field(FactField::Roles)),
                Some(FactPathSegment::Index(_)),
                Some(FactPathSegment::Field(named)),
            ] if named == field
        )
    }

    pub fn child(self, segment: FactPathSegment) -> Result<Self, InvalidFactFieldPath> {
        let count = self.depth();
        let mut segments = [segment; 3];
        for (index, parent) in self.segments.iter().flatten().enumerate() {
            segments[index] = *parent;
        }
        Self::new(
            u32::from(self.fact),
            segments.get(..=count).ok_or(InvalidFactFieldPath)?,
        )
    }

    /// The location `segments` in the fact a merged compose ordinal names,
    /// addressed within its own window's response.
    ///
    /// - Ordinal 3 of the first window → `facts[2]`.
    /// - Ordinal 513, the follow-up's first fact after one window → `facts[0]`.
    pub fn of_ordinal(
        ordinal: u32,
        segments: &[FactPathSegment],
    ) -> Result<Self, InvalidFactFieldPath> {
        let fact = ordinal.checked_sub(1).ok_or(InvalidFactFieldPath)?;
        Self::new(fact % COMPOSE_ORDINAL_STRIDE, segments)
    }

    pub fn new(fact: u32, segments: &[FactPathSegment]) -> Result<Self, InvalidFactFieldPath> {
        use FactField::{
            Anchor, Approximate, BaseForm, Basis, Circumstances, Class, Definition, Description,
            Flag, Holder, Holding, Id, Identity, Kind, Known, Links, Members, Modality, Name,
            Polarity, Precision, Predicate, Property, Quantity, Quote, Recurrence, Ref, Relation,
            RelayedBy, Role, Roles, Rule, SameAs, Source, SpeechAct, Symmetric, Target, Text, Time,
            Value, ValueTime, Values, Who,
        };
        use FactPathSegment::{Field, Index};
        let valid = matches!(
            segments,
            [] | [Field(
                Id | Quote
                    | Predicate
                    | Roles
                    | Circumstances
                    | Polarity
                    | Modality
                    | Recurrence
                    | Property
                    | Time
                    | Source
                    | Basis
                    | Links
                    | ValueTime
                    | SpeechAct
                    | Holding
            )] | [
                Field(Predicate),
                Field(BaseForm | Definition | Text | Symmetric | Known)
            ] | [Field(Property), Field(Name | Values | Known)]
                | [
                    Field(Time),
                    Field(Value | Precision | Anchor | Quote | Rule | Approximate)
                ]
                | [
                    Field(ValueTime),
                    Field(Value | Precision | Quote | Rule | Approximate)
                ]
                | [Field(Source), Field(Who | RelayedBy)]
                | [Field(Roles | Circumstances | Links), Index(_)]
                | [
                    Field(Roles),
                    Index(_),
                    Field(
                        Role | Quote
                            | Value
                            | Name
                            | Description
                            | Kind
                            | Ref
                            | Holder
                            | Class
                            | Quantity
                            | Flag
                            | Known
                            | Identity
                            | Members
                            | SameAs
                    )
                ]
                | [
                    Field(Circumstances),
                    Index(_),
                    Field(Kind | Quote | Value | Quantity)
                ]
                | [Field(Links), Index(_), Field(Relation | Target)]
        );
        if !valid || fact as usize >= MAX_DERIVATION_CANDIDATES {
            return Err(InvalidFactFieldPath);
        }
        let mut path = Self {
            fact: fact as u16,
            segments: [None; 3],
        };
        for (slot, segment) in path.segments.iter_mut().zip(segments) {
            *slot = Some(*segment);
        }
        Ok(path)
    }
}

impl fmt::Display for FactFieldPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "facts[{}]", self.fact)?;
        for segment in self.segments.iter().flatten() {
            match segment {
                FactPathSegment::Field(field) => write!(f, ".{}", field.name())?,
                FactPathSegment::Index(index) => write!(f, "[{index}]")?,
            }
        }
        Ok(())
    }
}

impl FromStr for FactFieldPath {
    type Err = InvalidFactFieldPath;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (fact, mut tail) = text
            .strip_prefix("facts[")
            .and_then(|text| text.split_once(']'))
            .ok_or(InvalidFactFieldPath)?;
        let fact = path_index(fact)?;
        let mut segments = [FactPathSegment::Index(0); 3];
        let mut count = 0;
        while !tail.is_empty() {
            let segment = segments.get_mut(count).ok_or(InvalidFactFieldPath)?;
            if let Some(field) = tail.strip_prefix('.') {
                let end = field.find(['.', '[']).unwrap_or(field.len());
                *segment = FactPathSegment::Field(
                    FactField::from_name(&field[..end]).ok_or(InvalidFactFieldPath)?,
                );
                tail = &field[end..];
            } else {
                let (index, rest) = tail
                    .strip_prefix('[')
                    .and_then(|text| text.split_once(']'))
                    .ok_or(InvalidFactFieldPath)?;
                *segment = FactPathSegment::Index(path_index(index)?);
                tail = rest;
            }
            count += 1;
        }
        Self::new(u32::from(fact), &segments[..count])
    }
}

fn path_index(text: &str) -> Result<u16, InvalidFactFieldPath> {
    if (text.len() > 1 && text.starts_with('0')) || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(InvalidFactFieldPath);
    }
    text.parse().map_err(|_| InvalidFactFieldPath)
}

impl Serialize for FactFieldPath {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for FactFieldPath {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// The fact a refusal withheld, as its words: the relation's base form and
/// the cited words of the subject no reference resolved. It names no one:
/// it shows only that the memory said something of that relation about a
/// subject nobody is known to be.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RefusedFact {
    relation: Box<str>,
    subject: Box<str>,
}

impl RefusedFact {
    /// The record of a fact of `relation` about `subject`; `None` when either
    /// is blank or longer than [`MAX_REFUSED_WORDS`].
    pub fn new(relation: &str, subject: &str) -> Option<Self> {
        let relation = relation.trim();
        let subject = subject.trim();
        let kept = |words: &str| !words.is_empty() && words.len() <= MAX_REFUSED_WORDS;
        (kept(relation) && kept(subject)).then(|| Self {
            relation: relation.into(),
            subject: subject.into(),
        })
    }

    /// The base form of the refused fact's relation.
    pub fn relation(&self) -> &str {
        &self.relation
    }

    /// The words the refused fact's subject was cited by.
    pub fn subject(&self) -> &str {
        &self.subject
    }
}

/// Words a refusal or an opening record keeps: trimmed, nonblank and at most
/// [`MAX_REFUSED_WORDS`] bytes, cut at a character boundary when longer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RefusedWords(Box<str>);

impl RefusedWords {
    /// The kept form of `words`; `None` when they are blank.
    ///
    /// - Clinical note " She " → `She`.
    /// - A 300-byte description → its first [`MAX_REFUSED_WORDS`] bytes or fewer, ending on a
    ///   whole character and without trailing space.
    pub fn new(words: &str) -> Option<Self> {
        let mut kept = words.trim();
        if kept.len() > MAX_REFUSED_WORDS {
            let mut end = MAX_REFUSED_WORDS;
            while !kept.is_char_boundary(end) {
                end -= 1;
            }
            kept = kept[..end].trim_end();
        }
        (!kept.is_empty()).then(|| Self(kept.into()))
    }

    /// `words` exactly as a refusal record kept them; `None` when they are
    /// not already in kept form.
    pub fn exact(words: &str) -> Option<Self> {
        Self::new(words).filter(|kept| kept.as_str() == words)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Why placement could not place a referring role under an individual, so
/// composition kept it open.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PlacementFailure {
    /// The words name an agent of the utterance the source context does not
    /// declare, or the composer labels them as two different agents.
    NoAgent,
    /// Nothing stated identifies the role and it declares no identity.
    NoIdentity,
    /// The declared identity contradicts what the role states.
    Contradicted,
    /// A known or particular referent has neither an offered entity, a name
    /// nor a description; a pro-form's antecedent name or description must
    /// be spelled in the memory, its preceding turns or its source.
    NoReferent,
    /// A plural referent has a member that is no declared agent and no
    /// offered entity, or has no member at all.
    NoMembers,
}

impl PlacementFailure {
    pub const ALL: [Self; 5] = [
        Self::NoAgent,
        Self::NoIdentity,
        Self::Contradicted,
        Self::NoReferent,
        Self::NoMembers,
    ];
}

/// Why a referring role cannot designate its referent: the composer's
/// designation is refused only when nothing it gives can be canonicalized,
/// so the role's fact is refused rather than kept open.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DesignationFailure {
    /// The role designates an individual and has no cited words to
    /// designate it by: neither the name or description its label requires
    /// nor its own words are spelled where they may be cited from (a
    /// description in the memory text; a name, or a pro-form's description
    /// of its antecedent, in the memory, its preceding turns or its source).
    Uncited,
}

impl DesignationFailure {
    pub const ALL: [Self; 1] = [Self::Uncited];

    /// The reason as a stable log value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uncited => "uncited",
        }
    }
}

/// Why a fact's reference to another fact names none.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum LinkFailure {
    /// The target names no fact of the compose window.
    NoWindowFact,
    /// The target names no prior fact the follow-up compose carried.
    NoPriorFact,
}

impl LinkFailure {
    pub const ALL: [Self; 2] = [Self::NoWindowFact, Self::NoPriorFact];
}

/// The typed cause of an unresolved-reference refusal.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RefusalCause {
    Designation(DesignationFailure),
    Link(LinkFailure),
}

/// The referring role a designation refusal refused: its fact's relation,
/// its structural slot, its reference label, its spelled words and why its
/// name or description cannot designate its referent.
///
/// - Clinical note "Ilse Varga, the trustee, objected", named with no name →
///   relation `object`, slot subject, label named, words `Ilse Varga`, cause
///   named_without_name.
/// - Ops log "pump P-7 lost pressure", described and named `P-7` → slot
///   subject, label described, words `pump P-7`, cause described_with_name.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RefusedRole {
    relation: Option<RefusedWords>,
    slot: StructuralSlot,
    label: ReferenceLabel,
    words: Option<RefusedWords>,
    cause: DesignationFailure,
}

impl RefusedRole {
    pub const fn new(
        relation: Option<RefusedWords>,
        slot: StructuralSlot,
        label: ReferenceLabel,
        words: Option<RefusedWords>,
        cause: DesignationFailure,
    ) -> Self {
        Self {
            relation,
            slot,
            label,
            words,
            cause,
        }
    }

    /// The base form of the refused fact's relation, when the composer gave
    /// one.
    pub const fn relation(&self) -> Option<&RefusedWords> {
        self.relation.as_ref()
    }

    pub const fn slot(&self) -> StructuralSlot {
        self.slot
    }

    pub const fn label(&self) -> ReferenceLabel {
        self.label
    }

    /// The role's spelled words, when it had any.
    pub const fn words(&self) -> Option<&RefusedWords> {
        self.words.as_ref()
    }

    pub const fn cause(&self) -> DesignationFailure {
        self.cause
    }
}

/// The fact link a refusal found naming no fact: its fact's relation and why.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RefusedLink {
    relation: Option<RefusedWords>,
    cause: LinkFailure,
}

impl RefusedLink {
    pub const fn new(relation: Option<RefusedWords>, cause: LinkFailure) -> Self {
        Self { relation, cause }
    }

    /// The base form of the refused fact's relation, when the composer gave
    /// one.
    pub const fn relation(&self) -> Option<&RefusedWords> {
        self.relation.as_ref()
    }

    pub const fn cause(&self) -> LinkFailure {
        self.cause
    }
}

/// What an unresolved-reference refusal refused. Every
/// [`ComposeReason::InvalidReference`] refusal carries exactly one, and no
/// other refusal carries any.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RefusalDetail {
    /// A referring role whose name or description cannot designate its
    /// referent.
    Role(RefusedRole),
    /// A fact link naming no fact.
    Link(RefusedLink),
}

impl RefusalDetail {
    pub const fn cause(&self) -> RefusalCause {
        match self {
            Self::Role(role) => RefusalCause::Designation(role.cause),
            Self::Link(link) => RefusalCause::Link(link.cause),
        }
    }

    /// The base form of the refused fact's relation, when the composer gave
    /// one.
    pub const fn relation(&self) -> Option<&RefusedWords> {
        match self {
            Self::Role(role) => role.relation(),
            Self::Link(link) => link.relation(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[error("{reason} at {path}")]
pub struct ComposeRefusal {
    reason: ComposeReason,
    path: FactFieldPath,
    fact: Option<RefusedFact>,
    detail: Option<RefusalDetail>,
}

impl ComposeRefusal {
    pub const fn new(reason: ComposeReason, path: FactFieldPath) -> Self {
        let reason = match reason {
            ComposeReason::MalformedTimeAt(_) => ComposeReason::MalformedTime,
            reason => reason,
        };
        Self {
            reason,
            path,
            fact: None,
            detail: None,
        }
    }

    /// The unresolved-reference refusal at `path`, recording what it refused.
    pub const fn unresolved(path: FactFieldPath, detail: RefusalDetail) -> Self {
        Self {
            reason: ComposeReason::InvalidReference,
            path,
            fact: None,
            detail: Some(detail),
        }
    }

    /// This refusal recording the fact it withheld.
    #[must_use]
    pub fn withholding(mut self, fact: RefusedFact) -> Self {
        self.fact = Some(fact);
        self
    }

    /// This refusal as a receipt keeps it past its listed refusals: its
    /// reason, path and detail without any words, and no withheld fact.
    ///
    /// - Ward note "she was moved", `she` refused undesignated → reason
    ///   invalid_reference at `facts[3].roles[0]`, role subject, pro_form,
    ///   undesignated; no relation, no words.
    #[must_use]
    pub fn without_words(self) -> Self {
        Self {
            fact: None,
            detail: self.detail.map(|detail| match detail {
                RefusalDetail::Role(role) => RefusalDetail::Role(RefusedRole {
                    relation: None,
                    words: None,
                    ..role
                }),
                RefusalDetail::Link(link) => RefusalDetail::Link(RefusedLink {
                    relation: None,
                    ..link
                }),
            }),
            ..self
        }
    }

    /// Whether this refusal keeps any words: a withheld fact, or a detail
    /// relation or words.
    #[must_use]
    pub fn has_words(&self) -> bool {
        self.fact.is_some()
            || match &self.detail {
                Some(RefusalDetail::Role(role)) => role.relation.is_some() || role.words.is_some(),
                Some(RefusalDetail::Link(link)) => link.relation.is_some(),
                None => false,
            }
    }

    /// What this refusal refused: present exactly when its reason is
    /// [`ComposeReason::InvalidReference`] and it was made by
    /// [`Self::unresolved`].
    pub const fn detail(&self) -> Option<&RefusalDetail> {
        self.detail.as_ref()
    }

    /// Whether this refusal's detail agrees with its reason: an
    /// unresolved-reference refusal carries a detail and no other refusal
    /// does.
    pub const fn is_recorded(&self) -> bool {
        matches!(self.reason, ComposeReason::InvalidReference) == self.detail.is_some()
    }

    pub const fn reason(&self) -> ComposeReason {
        self.reason
    }

    pub const fn path(&self) -> FactFieldPath {
        self.path
    }

    /// The fact this refusal withheld, when its subject was refused.
    pub const fn fact(&self) -> Option<&RefusedFact> {
        self.fact.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_rendered_path_is_longer_than_the_path_bound() {
        let longest = "facts[511].circumstances[65535].quantity";
        let path: FactFieldPath = longest.parse().unwrap();
        assert_eq!(path.to_string(), longest);
        assert!(longest.len() <= MAX_FACT_PATH_BYTES);
        assert!(MAX_FACT_PATH_BYTES <= usize::from(u8::MAX));
    }

    #[test]
    fn holder_class_and_holding_paths_round_trip() {
        for text in [
            "facts[0].holding",
            "facts[2].roles[1].holder",
            "facts[2].roles[1].class",
        ] {
            let path: FactFieldPath = text.parse().unwrap();
            assert_eq!(path.to_string(), text);
        }
    }

    #[test]
    fn identity_members_and_description_have_paths_only_on_roles() {
        for text in [
            "facts[0].roles[1].identity",
            "facts[3].roles[0].members",
            "facts[2].roles[1].description",
        ] {
            let path: FactFieldPath = text.parse().unwrap();
            assert_eq!(path.to_string(), text);
        }
        for text in [
            "facts[0].identity",
            "facts[0].members",
            "facts[0].circumstances[0].identity",
            "facts[0].property.identity",
            "facts[0].roles[0].holder.members",
            "facts[0].description",
            "facts[0].circumstances[0].description",
            "facts[0].predicate.description",
        ] {
            assert_eq!(text.parse::<FactFieldPath>(), Err(InvalidFactFieldPath));
        }
    }

    #[test]
    fn a_role_field_is_told_apart_from_the_same_field_of_a_predicate_or_property() {
        let path = |text: &str| text.parse::<FactFieldPath>().unwrap();
        assert!(path("facts[0].roles[1].known").is_role_field(FactField::Known));
        assert!(path("facts[2].roles[0].identity").is_role_field(FactField::Identity));
        assert!(!path("facts[0].roles[1].known").is_role_field(FactField::Name));
        assert!(!path("facts[0].predicate.known").is_role_field(FactField::Known));
        assert!(!path("facts[0].property.known").is_role_field(FactField::Known));
        assert!(!path("facts[0].roles[1]").is_role_field(FactField::Known));
        assert!(!path("facts[0]").is_role_field(FactField::Known));
    }

    #[test]
    fn holder_and_class_belong_only_to_roles() {
        for text in [
            "facts[0].holder",
            "facts[0].class",
            "facts[0].circumstances[0].holder",
            "facts[0].roles[0].holding",
            "facts[0].roles[0].holder.quote",
        ] {
            assert_eq!(text.parse::<FactFieldPath>(), Err(InvalidFactFieldPath));
        }
    }

    #[test]
    fn typed_amounts_flags_and_rough_times_have_paths_only_where_the_schema_puts_them() {
        for text in [
            "facts[1].roles[0].quantity",
            "facts[1].roles[0].flag",
            "facts[1].circumstances[2].quantity",
            "facts[0].time.approximate",
            "facts[0].value_time.approximate",
        ] {
            let path: FactFieldPath = text.parse().unwrap();
            assert_eq!(path.to_string(), text);
        }
        for text in [
            "facts[0].quantity",
            "facts[0].circumstances[0].flag",
            "facts[0].roles[0].approximate",
            "facts[0].roles[0].quantity.value",
        ] {
            assert_eq!(text.parse::<FactFieldPath>(), Err(InvalidFactFieldPath));
        }
    }

    #[test]
    fn refused_words_are_trimmed_kept_whole_and_cut_on_a_character_boundary() {
        assert_eq!(RefusedWords::new("  She ").unwrap().as_str(), "She");
        assert!(RefusedWords::new(" \t ").is_none());
        assert!(RefusedWords::exact(" She").is_none());
        assert_eq!(
            RefusedWords::exact("la cliente").unwrap().as_str(),
            "la cliente"
        );
        // One byte short of the cap, then a two-byte letter: the letter
        // would end one byte past the cap.
        let short = MAX_REFUSED_WORDS - 1;
        let long = format!("{}é tail", "a".repeat(short));
        let kept = RefusedWords::new(&long).unwrap();
        assert_eq!(kept.as_str(), "a".repeat(short));
        assert!(RefusedWords::exact(&long).is_none());
        // A cut landing on a space keeps no trailing space.
        let spaced = format!("{} {}", "b".repeat(short), "c".repeat(10));
        assert_eq!(
            RefusedWords::new(&spaced).unwrap().as_str(),
            "b".repeat(short)
        );
        let full = "d".repeat(MAX_REFUSED_WORDS);
        assert_eq!(RefusedWords::exact(&full).unwrap().as_str(), full);
    }

    #[test]
    fn only_an_unresolved_reference_carries_a_refusal_detail() {
        let path: FactFieldPath = "facts[0].roles[1]".parse().unwrap();
        let detail = RefusalDetail::Role(RefusedRole::new(
            RefusedWords::new("file"),
            StructuralSlot::Object,
            ReferenceLabel::Described,
            RefusedWords::new("the motion"),
            DesignationFailure::Uncited,
        ));
        let unresolved = ComposeRefusal::unresolved(path, detail.clone());
        assert_eq!(unresolved.reason(), ComposeReason::InvalidReference);
        assert_eq!(unresolved.detail(), Some(&detail));
        assert_eq!(
            detail.cause(),
            RefusalCause::Designation(DesignationFailure::Uncited)
        );
        assert!(unresolved.is_recorded());
        assert!(unresolved.fact().is_none());
        assert!(!ComposeRefusal::new(ComposeReason::InvalidReference, path).is_recorded());
        assert!(ComposeRefusal::new(ComposeReason::QuoteNotFound, path).is_recorded());
        let link = RefusalDetail::Link(RefusedLink::new(None, LinkFailure::NoPriorFact));
        assert_eq!(link.cause(), RefusalCause::Link(LinkFailure::NoPriorFact));
        assert!(link.relation().is_none());
    }
}
