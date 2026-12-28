use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use super::{ComposeReason, COMPOSE_ORDINAL_STRIDE, MAX_DERIVATION_CANDIDATES};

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
    Identity => "identity", Members => "members",
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FactPathSegment {
    Field(FactField),
    Index(u16),
}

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
            Anchor, Approximate, BaseForm, Basis, Circumstances, Class, Definition, Flag, Holder,
            Holding, Id, Identity, Kind, Known, Links, Members, Modality, Name, Polarity,
            Precision, Predicate, Property, Quantity, Quote, Recurrence, Ref, Relation, RelayedBy,
            Role, Roles, Rule, Source, SpeechAct, Symmetric, Target, Text, Time, Value, ValueTime,
            Values, Who,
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
                            | Kind
                            | Ref
                            | Holder
                            | Class
                            | Quantity
                            | Flag
                            | Known
                            | Identity
                            | Members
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

/// The longest relation label or subject words a refusal record keeps, in
/// bytes.
pub const MAX_REFUSED_WORDS: usize = 255;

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

#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[error("{reason} at {path}")]
pub struct ComposeRefusal {
    reason: ComposeReason,
    path: FactFieldPath,
    fact: Option<RefusedFact>,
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
        }
    }

    /// This refusal recording the fact it withheld.
    #[must_use]
    pub fn withholding(mut self, fact: RefusedFact) -> Self {
        self.fact = Some(fact);
        self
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
    fn identity_and_members_have_paths_only_on_roles() {
        for text in ["facts[0].roles[1].identity", "facts[3].roles[0].members"] {
            let path: FactFieldPath = text.parse().unwrap();
            assert_eq!(path.to_string(), text);
        }
        for text in [
            "facts[0].identity",
            "facts[0].members",
            "facts[0].circumstances[0].identity",
            "facts[0].property.identity",
            "facts[0].roles[0].holder.members",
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
}
