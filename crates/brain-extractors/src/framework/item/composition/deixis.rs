//! A role's or a holder's reference label and its resolution from the
//! memory's metadata.
//!
//! The composer labels what a role's words, or a holder's possessive words,
//! refer to from a closed set; Brain decides who that is from the source
//! context alone. A reference to an agent of the utterance never creates an
//! entity: it binds the declared source agent, or the role or holder is left
//! out. "my turtles" holds by the speaker exactly as "I" acts as the speaker.

use brain_core::nodes::assertion_derivation::{
    CandidateEntity, CandidateEntityRef, CandidateSourceRole,
};
use brain_core::nodes::{AssertionEntityType, EntityTypeResolution, SourceContext, SourceKind};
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
    /// A group the speaker belongs to and speaks for.
    SpeakerGroup,
    /// A story's or document's own first-person narrator.
    Narrator,
    /// A proper name.
    Named,
    /// Words that stand in for a referent named elsewhere, in the memory or
    /// in the turns of its session before it; the role's name is that
    /// referent's name.
    ProForm,
    /// Any other description.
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

    /// Who the words of a fact at `fact` denote under `source`.
    ///
    /// - Chat "I moved" by Nate → `Agent(Creator)`.
    /// - Email "Fwd: I signed" with segment creator Ana over the fact → `Agent(SegmentCreator)`.
    /// - Chat "you won" by Nate, participants `[Joanna, Nate]` → `Agent(Audience)`.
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
