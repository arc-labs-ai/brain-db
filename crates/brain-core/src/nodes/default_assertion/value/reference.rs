use crate::time::Span;

use super::ValueError;

/// What a role's words refer to, as the composer labels them.
///
/// - Chat "I moved" by Nate → `label=speaker`.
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

/// The agent of the utterance its source context declares.
///
/// - Chat "I moved" by Nate → `agent=creator`.
/// - Chat "you won" by Nate to Joanna → `agent=audience`.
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
/// - Chat by Nate to Joanna "Jo, you won!" → "Jo" bound to Joanna by `short_form`.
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
/// - Chat "I moved" by Nate → `declared(creator)`.
/// - Code review "it leaks connections", it → payments-api → `composer`.
/// - Chat by Nate to Joanna "Jo, you won!" → `identity(short_form)`.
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
/// - Chat "I moved" by Nate → `span=0..1, label=speaker, resolution=declared(creator)`.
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
}
