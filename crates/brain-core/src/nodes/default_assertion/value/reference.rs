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

/// What a referring role's referent is, as the composer declares it. Every
/// role of a stored fact that refers carries exactly one; a role the composer
/// cannot place under one of them is never stored.
///
/// - Chat "I moved" by Velk; ops ticket "it leaks", it → known payments-api →
///   `Known`.
/// - Chat "we hiked" by Velk with Jivara; clinical note "both of them were
///   discharged", them → two known patients → `Members`.
/// - Court record "the defendant's car"; clinical note "Dr. Patel's nurse" →
///   `Particular`.
/// - Retail chat "customers love this blend"; clinical note "a nurse checked
///   the drip" → `Generic`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RoleIdentity {
    /// One individual the space already knows: an entity offered to the
    /// composer, a declared agent of the utterance, or one the composer names
    /// that the space holds.
    Known,
    /// Several individuals, stored as the set of their members, whatever
    /// words name the group: each member is a known individual or a declared
    /// agent, and a group the speaker speaks for always counts the speaker.
    Members,
    /// One particular individual new to the space: a definite or held
    /// description, kept as one entity per holder and folded description.
    Particular,
    /// No individual is meant: a kind, a generic or an indefinite mention.
    /// Its words are stored as a generic value, never as an entity.
    Generic,
}

impl RoleIdentity {
    pub const ALL: [Self; 4] = [Self::Known, Self::Members, Self::Particular, Self::Generic];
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
/// - Retail chat "customers love this blend" → `generic`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReferenceResolution {
    /// The source context declares the agent the deictic words denote.
    Declared(DeclaredAgent),
    /// The composer named the referent and the filler is bound to an entity.
    Composer,
    /// An identity rule bound the words to an entity the composer named
    /// otherwise.
    Identity(IdentityRule),
    /// The composer declares that no individual is meant: the filler is the
    /// cited words themselves, a kind or generic mention.
    Generic,
}

/// A role's reference record: the words it cites, what the composer labelled
/// them, and how the referent was decided. A deictic label is resolved only by
/// the declared source context; any other label only by the composer.
///
/// - Chat "I moved" by Velk → `span=0..1, label=speaker, resolution=declared(creator)`.
/// - Spanish chat "él ganó", él → Javier → `span=0..3, label=pro_form, resolution=composer`.
/// - Retail chat "customers love it" → `span=0..9, label=described, resolution=generic`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RoleReference {
    span: Option<Span>,
    label: ReferenceLabel,
    resolution: ReferenceResolution,
}

impl RoleReference {
    /// Refuses a declared resolution of a non-deictic label, and a composer,
    /// identity or generic resolution of a deictic one: words naming an agent
    /// of the utterance always denote that agent.
    pub const fn new(
        span: Option<Span>,
        label: ReferenceLabel,
        resolution: ReferenceResolution,
    ) -> Result<Self, ValueError> {
        let consistent = match resolution {
            ReferenceResolution::Declared(_) => label.is_deictic(),
            ReferenceResolution::Composer
            | ReferenceResolution::Identity(_)
            | ReferenceResolution::Generic => !label.is_deictic(),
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
            let generic = RoleReference::new(None, label, ReferenceResolution::Generic);
            assert_eq!(generic.is_ok(), !label.is_deictic(), "{label:?}");
        }
    }
}
