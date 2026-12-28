use crate::time::Span;

use super::ValueError;

/// What a role's words refer to, as the composer labels them.
///
/// - Chat "I moved" by Velk → `label=speaker`.
/// - Clinical note "She started metformin" → `label=pro_form`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReferenceLabel {
    /// Whoever produced the content or the segment holding the words.
    Speaker,
    /// The one particular listener the content speaks to.
    Addressee,
    /// Whoever reads or follows the content.
    Reader,
    /// A group the speaker belongs to and speaks for.
    SpeakerGroup,
    /// A story's or document's own first-person narrator.
    Narrator,
    /// A proper name.
    Named,
    /// Words standing in for a referent named elsewhere.
    ProForm,
    /// Any other description of a referent.
    Described,
}

impl ReferenceLabel {
    pub const ALL: [Self; 8] = [
        Self::Speaker,
        Self::Addressee,
        Self::Reader,
        Self::SpeakerGroup,
        Self::Narrator,
        Self::Named,
        Self::ProForm,
        Self::Described,
    ];

    /// Whether the words refer to an agent of the utterance rather than to a
    /// referent the memory mentions.
    #[must_use]
    pub const fn is_deictic(self) -> bool {
        !matches!(self, Self::Named | Self::ProForm | Self::Described)
    }
}

/// How many individuals a description of a referent denotes, judged by
/// meaning in any language.
///
/// - Court record "The defendant appealed" → `One`.
/// - Ops log "some engineers restarted it" → `Several`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReferentNumber {
    /// One particular individual.
    One,
    /// Several individuals.
    Several,
}

/// How the composer marks a description's determination: whether it denotes
/// one individual or several, and whether it refers definitely to a
/// particular one or mentions one indefinitely or generically. Either part
/// is absent when the composer does not state it.
///
/// - Court record "The defendant" → `number=one, definite=true`.
/// - Clinical note "a nurse" → `number=one, definite=false`.
/// - Chat "my colleagues" → `number=several`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Determination {
    pub number: Option<ReferentNumber>,
    pub definite: Option<bool>,
}

impl Determination {
    /// A determination the composer does not state.
    pub const UNSTATED: Self = Self {
        number: None,
        definite: None,
    };

    /// Whether the description denotes no particular individual: several
    /// individuals, or one mentioned indefinitely or generically.
    #[must_use]
    pub const fn is_general(self) -> bool {
        matches!(self.number, Some(ReferentNumber::Several)) || matches!(self.definite, Some(false))
    }

    /// The determination two records of the same words agree on: a part one
    /// states and the other leaves unstated is stated, and a part they state
    /// differently is unstated.
    #[must_use]
    pub fn agreed(self, other: Self) -> Self {
        fn agree<T: PartialEq>(left: Option<T>, right: Option<T>) -> Option<T> {
            match (left, right) {
                (Some(left), Some(right)) => (left == right).then_some(left),
                (left, right) => left.or(right),
            }
        }
        Self {
            number: agree(self.number, other.number),
            definite: agree(self.definite, other.definite),
        }
    }

    /// Whether the description refers definitely to one particular
    /// individual.
    #[must_use]
    pub const fn is_particular(self) -> bool {
        matches!(self.number, Some(ReferentNumber::One)) && matches!(self.definite, Some(true))
    }
}

/// The agent of the utterance its source context declares.
///
/// - Chat "I moved" by Velk → `agent=creator`.
/// - Chat "you won" by Velk to Jivara → `agent=audience`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DeclaredAgent {
    /// The memory's creator.
    Creator,
    /// The creator of the segment holding the words.
    SegmentCreator,
    /// The one agent the content addresses.
    Audience,
    /// The declared group the content addresses as its reader.
    AudienceGroup,
    /// The organization the creator speaks for.
    Organization,
    /// The declared source of the content.
    Source,
}

impl DeclaredAgent {
    pub const ALL: [Self; 6] = [
        Self::Creator,
        Self::SegmentCreator,
        Self::Audience,
        Self::AudienceGroup,
        Self::Organization,
        Self::Source,
    ];
}

/// A rule of Brain's identity layer that bound a role's words to a referent
/// the composer did not name by them. The binding is revisable: every role it
/// decided carries the rule, so splitting the words off again finds them.
///
/// - Chat by Velk to Jivara "Ji, you won!" → "Ji" bound to Jivara by `short_form`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum IdentityRule {
    /// A one-word person name that begins a word of the name of exactly one
    /// individual the source declares or an earlier turn's speaker names.
    ShortForm,
}

impl IdentityRule {
    pub const ALL: [Self; 1] = [Self::ShortForm];
}

/// What decided the referent a role's words denote.
///
/// - Chat "I moved" by Velk → `declared(creator)`.
/// - Code review "it leaks connections", it → payments-api → `composer`.
/// - Chat by Velk to Jivara "Ji, you won!" → `identity(short_form)`.
/// - Chat "he called", nothing names him → `unresolved`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReferenceResolution {
    /// The source context declares the agent the deictic words denote.
    Declared(DeclaredAgent),
    /// The composer named the referent and the filler is bound to an entity.
    Composer,
    /// An identity rule bound the words to an entity the composer named
    /// otherwise.
    Identity(IdentityRule),
    /// No referent is bound: the filler is the cited words themselves.
    Unresolved,
}

/// A role's reference record: the words it cites, what the composer labelled
/// them, and how the referent was decided. A deictic label is resolved only by
/// the declared source context; any other label only by the composer.
///
/// - Chat "I moved" by Velk → `span=0..1, label=speaker, resolution=declared(creator)`.
/// - Spanish chat "él ganó", él → Javier → `span=0..3, label=pro_form, resolution=composer`.
/// - Chat "he called", no antecedent → `span=0..2, label=pro_form, resolution=unresolved`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RoleReference {
    span: Option<Span>,
    label: ReferenceLabel,
    resolution: ReferenceResolution,
}

impl RoleReference {
    /// Refuses a declared resolution of a non-deictic label, and a composer or
    /// identity resolution of a deictic one.
    pub const fn new(
        span: Option<Span>,
        label: ReferenceLabel,
        resolution: ReferenceResolution,
    ) -> Result<Self, ValueError> {
        let consistent = match resolution {
            ReferenceResolution::Declared(_) => label.is_deictic(),
            ReferenceResolution::Composer | ReferenceResolution::Identity(_) => !label.is_deictic(),
            ReferenceResolution::Unresolved => true,
        };
        if !consistent {
            return Err(ValueError::ReferenceResolution);
        }
        Ok(Self {
            span,
            label,
            resolution,
        })
    }

    /// The cited words, absent when the composer cites none (an implied subject).
    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        self.span
    }

    #[must_use]
    pub const fn label(&self) -> ReferenceLabel {
        self.label
    }

    #[must_use]
    pub const fn resolution(&self) -> ReferenceResolution {
        self.resolution
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deictic_label_is_resolved_only_by_the_declared_source_context() {
        for label in ReferenceLabel::ALL {
            let declared = RoleReference::new(
                None,
                label,
                ReferenceResolution::Declared(DeclaredAgent::Creator),
            );
            let composer = RoleReference::new(None, label, ReferenceResolution::Composer);
            let short_form = RoleReference::new(
                None,
                label,
                ReferenceResolution::Identity(IdentityRule::ShortForm),
            );
            assert_eq!(declared.is_ok(), label.is_deictic(), "{label:?}");
            assert_eq!(composer.is_ok(), !label.is_deictic(), "{label:?}");
            assert_eq!(short_form.is_ok(), !label.is_deictic(), "{label:?}");
            assert!(RoleReference::new(None, label, ReferenceResolution::Unresolved).is_ok());
        }
    }

    #[test]
    fn a_determination_is_particular_only_for_one_definite_individual_and_general_for_several_or_indefinite(
    ) {
        let of = |number, definite| Determination { number, definite };
        // Court record "The defendant", clinical "the attending surgeon".
        assert!(of(Some(ReferentNumber::One), Some(true)).is_particular());
        assert!(!of(Some(ReferentNumber::One), Some(true)).is_general());
        // Clinical "a nurse", retail "a customer".
        assert!(of(Some(ReferentNumber::One), Some(false)).is_general());
        // Ops "some engineers", chat "my colleagues".
        assert!(of(Some(ReferentNumber::Several), None).is_general());
        assert!(of(Some(ReferentNumber::Several), Some(true)).is_general());
        assert!(!of(Some(ReferentNumber::Several), Some(true)).is_particular());
        // Unstated or partly stated marks neither.
        for partial in [
            Determination::UNSTATED,
            of(Some(ReferentNumber::One), None),
            of(None, Some(true)),
        ] {
            assert!(!partial.is_general(), "{partial:?}");
            assert!(!partial.is_particular(), "{partial:?}");
        }
        assert_eq!(Determination::default(), Determination::UNSTATED);
    }

    #[test]
    fn two_records_of_the_same_words_agree_on_what_either_states_and_drop_what_they_dispute() {
        let of = |number, definite| Determination { number, definite };
        let one = Some(ReferentNumber::One);
        let several = Some(ReferentNumber::Several);
        // Legal role "the defendant" and its unlabelled holder record.
        assert_eq!(
            of(one, Some(true)).agreed(Determination::UNSTATED),
            of(one, Some(true))
        );
        assert_eq!(
            Determination::UNSTATED.agreed(of(one, Some(true))),
            of(one, Some(true))
        );
        // Ops "the engineers" marked several by one role and one by another.
        assert_eq!(
            of(one, Some(true)).agreed(of(several, Some(true))),
            of(None, Some(true))
        );
        assert_eq!(
            of(several, Some(false)).agreed(of(several, Some(true))),
            of(several, None)
        );
        assert_eq!(
            Determination::UNSTATED.agreed(Determination::UNSTATED),
            Determination::UNSTATED
        );
    }
}
