//! A role's or a holder's reference label and its resolution from the
//! memory's metadata.
//!
//! The composer labels what a role's words, or a holder's possessive words,
//! refer to from a closed set; Brain decides who that is from the source
//! context alone. A reference to an agent of the utterance never creates an
//! entity: it binds the declared source agent; otherwise the role is unplaced
//! (see the placement gate) and a holder is left out. "my ferrets"
//! holds by the speaker exactly as "I" acts as the speaker. A reference to
//! the speaker's group binds the declared organization, else the speaker's
//! own group (see the placement gate), and "our cell" holds by that group
//! exactly as "we" acts as it. Every labelled
//! role stores its reference record: its words, the label and how the
//! referent was decided.

use brain_core::nodes::assertion_derivation::{
    CandidateEntity, CandidateEntityRef, CandidateReference, CandidateSourceRole,
};
use brain_core::nodes::{
    AssertionEntityType, EntityTypeResolution, ReferenceLabel, RoleIdentity, SourceContext,
    SourceKind,
};
use brain_core::time::Span;
use serde::Deserialize;

/// What a role's words refer to, as the composer labels them.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
    /// Whoever produced the content or the segment holding the words.
    Speaker,
    /// The one particular listener the content speaks to.
    Addressee,
    /// Whoever reads or follows the content.
    Reader,
    /// A group the speaker belongs to and speaks for, never the speaker
    /// alone; it may carry the memory's description of the group.
    SpeakerGroup,
    /// A story's or document's own first-person narrator.
    Narrator,
    /// A proper name: the role carries the name, and may carry a
    /// description of what the named referent is.
    Named,
    /// Words that stand in for a referent named elsewhere, in the memory or
    /// in the turns of its session before it; the role's name is that
    /// referent's name, or its description is that referent's description
    /// when nothing names it.
    ProForm,
    /// Any other description: the role carries the description and never a
    /// name; a generic one may carry none.
    Described,
}

/// Who a reference denotes once the source context is read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resolution {
    /// The words name or describe a referent; grounding resolves them.
    Mentioned,
    /// The words denote this declared agent of the utterance.
    Agent(CandidateSourceRole),
    /// The words denote an agent of the utterance the source context does not
    /// declare; the role is left out.
    Unresolved,
}

impl Reference {
    /// Whether the words refer to an agent of the utterance rather than to a
    /// referent the memory mentions.
    #[must_use]
    pub const fn is_deictic(self) -> bool {
        !matches!(self, Self::Named | Self::ProForm | Self::Described)
    }

    /// The stored label for this wire label.
    #[must_use]
    pub const fn label(self) -> ReferenceLabel {
        match self {
            Self::Speaker => ReferenceLabel::Speaker,
            Self::Addressee => ReferenceLabel::Addressee,
            Self::Reader => ReferenceLabel::Reader,
            Self::SpeakerGroup => ReferenceLabel::SpeakerGroup,
            Self::Narrator => ReferenceLabel::Narrator,
            Self::Named => ReferenceLabel::Named,
            Self::ProForm => ReferenceLabel::ProForm,
            Self::Described => ReferenceLabel::Described,
        }
    }

    /// The reference record of a role whose `words` carry this label, bound
    /// to the declared `agent` when the source context resolves one, with
    /// the identity the gate placed the role under.
    ///
    /// - Chat "I moved" by Velk → `record(span("I"), Some(Creator), Known)`.
    /// - Clinical note "she started metformin", she → known patient →
    ///   `record(span("she"), None, Known)`.
    #[must_use]
    pub const fn record(
        self,
        words: Option<Span>,
        agent: Option<CandidateSourceRole>,
        identity: RoleIdentity,
    ) -> CandidateReference {
        CandidateReference {
            span: words,
            label: self.label(),
            agent,
            identity,
        }
    }

    /// Who the words of a fact at `fact` denote under `source`.
    ///
    /// - Chat "I moved" by Velk → `Agent(Creator)`.
    /// - Email "Fwd: I signed" with segment creator Ana over the fact → `Agent(SegmentCreator)`.
    /// - Chat "you won" by Velk, participants `[Jivara, Velk]` → `Agent(Audience)`.
    /// - Manual "You must reset the valve", no audience group → `Unresolved`.
    /// - Story "I walked home", `source_kind=narrative` → `Unresolved`.
    #[must_use]
    pub fn resolve(self, source: Option<&SourceContext>, fact: Span) -> Resolution {
        if !self.is_deictic() {
            return Resolution::Mentioned;
        }
        let Some(source) = source else {
            return Resolution::Unresolved;
        };
        let utterance = source.utterance();
        let role = match self {
            Self::Speaker => speaker(source, fact),
            Self::Narrator => (utterance.source_kind() != Some(SourceKind::Narrative))
                .then(|| speaker(source, fact))
                .flatten(),
            Self::Addressee => source
                .addressee(fact)
                .map(|_| CandidateSourceRole::Audience),
            Self::Reader => utterance
                .audience_group()
                .map(|_| CandidateSourceRole::AudienceGroup),
            Self::SpeakerGroup => utterance
                .organization()
                .map(|_| CandidateSourceRole::Organization),
            Self::Named | Self::ProForm | Self::Described => return Resolution::Mentioned,
        };
        role.map_or(Resolution::Unresolved, Resolution::Agent)
    }
}

/// The entity a reference to `agent` of the utterance binds: the declared
/// source agent itself, proposed with the open type admission binds to the
/// entity its source identity names.
#[must_use]
pub fn agent_entity(agent: CandidateSourceRole) -> CandidateEntity {
    let source_agent = AssertionEntityType::new(
        "source agent".into(),
        "agent identified in the memory envelope".into(),
        EntityTypeResolution::Open,
    )
    .ok();
    CandidateEntity::new(CandidateEntityRef::Source(agent), source_agent, false)
}

/// The source role that holds the speaker of `fact`: the creator of the
/// segments covering it, else the memory's creator.
fn speaker(source: &SourceContext, fact: Span) -> Option<CandidateSourceRole> {
    let speaker = source.speaker(fact)?;
    let segment = source
        .segments()
        .iter()
        .any(|segment| segment.creator() == Some(speaker) && covers(segment.span(), fact));
    Some(if segment {
        CandidateSourceRole::SegmentCreator
    } else {
        CandidateSourceRole::Creator
    })
}

fn covers(outer: Span, inner: Span) -> bool {
    outer.start() <= inner.start() && inner.end() <= outer.end()
}

#[cfg(test)]
#[path = "reference_tests.rs"]
mod reference_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_holders_agent_reference_binds_the_declared_source_agent_itself() {
        for agent in [
            CandidateSourceRole::Creator,
            CandidateSourceRole::SegmentCreator,
            CandidateSourceRole::Audience,
        ] {
            let entity = agent_entity(agent);
            assert_eq!(entity.reference, CandidateEntityRef::Source(agent));
            assert!(!entity.unnamed);
            let kind = entity.proposed_type.expect("a source agent is typed");
            assert_eq!(kind.base_form(), "source agent");
            assert_eq!(kind.resolution(), EntityTypeResolution::Open);
        }
    }
}
