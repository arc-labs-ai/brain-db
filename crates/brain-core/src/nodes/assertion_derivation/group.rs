//! The group a speaker speaks for, as composition hands it to admission.
//!
//! Words with which a speaker refers to a group it belongs to and speaks for
//! ("we", "us", "our" and their equivalents in any language) denote that
//! group, never the speaker alone. Composition places them under the
//! organization the source declares, else under an offered entity the
//! composer cites as that group, else under a [`GroupReferent`]: the
//! speaker's group, described by the memory's own words when the composer
//! cites some, with every member the memory identifies and the speaker
//! always first.
//!
//! Admission binds or creates one group entity anchored to the speaker and
//! keyed by (speaker, description or none). The members say who belongs to
//! the group; they never identify it.

use crate::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use crate::nodes::ReferenceLabel;
use crate::nodes::MAX_PARTICIPANTS;
use crate::time::Span;

use super::{CandidateSourceRole, ComposeReason};

/// Most members one group referent lists, the speaker included: the most
/// participants one utterance may declare, since a group a speaker speaks
/// for is drawn from the people of one utterance.
pub const MAX_GROUP_MEMBERS: usize = MAX_PARTICIPANTS;

/// One member of the speaker's group.
///
/// - Chat "we hiked" by Velk to Jivara, the listener included →
///   `[Speaker, Agent(Audience)]`.
/// - Ops log "Priya and I rolled it back", Priya offered →
///   `[Speaker, Known(Priya)]`.
/// - Clinical note "Dana and I covered the ward", Dana not offered but
///   spelled in the memory → `[Speaker, Named("Dana")]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GroupMember {
    /// The speaker of the words: the group's anchor, always its first member.
    Speaker,
    /// Another declared agent of the utterance, such as the addressee.
    Agent(CandidateSourceRole),
    /// An entity offered to the composer, by the canonical name the space
    /// records it under.
    Known(Box<str>),
    /// A member the memory, its preceding turns or its source name, by that
    /// name.
    Named(Box<str>),
}

impl GroupMember {
    /// A member called `name`: trimmed, nonblank, free of control
    /// characters and at most [`MAX_SLOT_SPAN_BYTES`] bytes.
    ///
    /// # Errors
    ///
    /// [`ComposeReason::MalformedCandidate`] for blank words or control
    /// characters, [`ComposeReason::LimitExceeded`] for an overlong name.
    pub fn named(name: &str) -> Result<Self, ComposeReason> {
        group_words(name).map(Self::Named)
    }

    /// The offered entity recorded under the canonical name `name`, held to
    /// the same words as [`Self::named`].
    ///
    /// # Errors
    ///
    /// As [`Self::named`].
    pub fn known(name: &str) -> Result<Self, ComposeReason> {
        group_words(name).map(Self::Known)
    }
}

/// The speaker's group: the words that refer to it, their reference label,
/// the source role holding the speaker, the description the composer cites
/// for it and its members, the speaker first.
///
/// - Chat "T told us" by Velk, no member listed → `us`, speaker group,
///   creator, no description, `[Speaker]`.
/// - Clinical handover "our ward is short-staffed" by a nurse, description
///   `ward` → `our`, speaker group, creator, `ward`, `[Speaker]`.
/// - Retail chat "our store team restocked it" by Ama to Kofi, the listener
///   included → `our`, speaker group, creator, `store team`,
///   `[Speaker, Agent(Audience)]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GroupReferent {
    span: Option<Span>,
    label: ReferenceLabel,
    speaker: CandidateSourceRole,
    description: Option<Box<str>>,
    members: Vec<GroupMember>,
}

impl GroupReferent {
    /// The group of the speaker held by `speaker`, referred to by the words
    /// at `span` (none for a group the verb implies), described as
    /// `description`, with `others` beside the speaker. The speaker is
    /// always the first member; a member listed twice, or the speaker listed
    /// again by any name, counts once.
    ///
    /// # Errors
    ///
    /// [`ComposeReason::MalformedCandidate`] for a label other than the
    /// speaker group, a speaker held by no speaker role (only the creator or
    /// a segment creator speaks), or a description that is blank or holds
    /// control characters; [`ComposeReason::LimitExceeded`] for an overlong
    /// description or more than [`MAX_GROUP_MEMBERS`] members.
    pub fn new(
        span: Option<Span>,
        label: ReferenceLabel,
        speaker: CandidateSourceRole,
        description: Option<&str>,
        others: impl IntoIterator<Item = GroupMember>,
    ) -> Result<Self, ComposeReason> {
        let speaks = matches!(
            speaker,
            CandidateSourceRole::Creator | CandidateSourceRole::SegmentCreator
        );
        if label != ReferenceLabel::SpeakerGroup || !speaks {
            return Err(ComposeReason::MalformedCandidate);
        }
        let description = description.map(group_words).transpose()?;
        let mut members = vec![GroupMember::Speaker];
        for member in others {
            let speaker_again = match &member {
                GroupMember::Speaker => true,
                GroupMember::Agent(role) => *role == speaker,
                GroupMember::Known(_) | GroupMember::Named(_) => false,
            };
            if speaker_again || members.contains(&member) {
                continue;
            }
            if members.len() == MAX_GROUP_MEMBERS {
                return Err(ComposeReason::LimitExceeded);
            }
            members.push(member);
        }
        Ok(Self {
            span,
            label,
            speaker,
            description,
            members,
        })
    }

    /// The words that refer to the group in the memory text; `None` for a
    /// group the verb implies without writing it.
    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        self.span
    }

    #[must_use]
    pub const fn label(&self) -> ReferenceLabel {
        self.label
    }

    /// The source role holding the speaker the group is anchored to.
    #[must_use]
    pub const fn speaker(&self) -> CandidateSourceRole {
        self.speaker
    }

    /// The memory's own words describing the group, cited by the composer;
    /// `None` when the memory does not describe it.
    #[must_use]
    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    /// Every member, the speaker first, each once.
    #[must_use]
    pub fn members(&self) -> &[GroupMember] {
        &self.members
    }
}

/// `words` trimmed; blank words or control characters are malformed, words
/// over [`MAX_SLOT_SPAN_BYTES`] exceed the limit.
fn group_words(words: &str) -> Result<Box<str>, ComposeReason> {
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
    fn a_group_always_counts_its_speaker_first_and_once_in_each_domain() {
        // Chat "T told us" with no member; ops "Priya and I" with Priya
        // offered and the speaker listed again; clinical "our ward" with
        // the listener included twice.
        for (words, description, others, expected) in [
            ("us", None, vec![], vec![GroupMember::Speaker]),
            (
                "we",
                None,
                vec![
                    GroupMember::known("Priya").unwrap(),
                    GroupMember::Speaker,
                    GroupMember::Agent(CandidateSourceRole::Creator),
                ],
                vec![GroupMember::Speaker, GroupMember::known("Priya").unwrap()],
            ),
            (
                "our",
                Some(" ward "),
                vec![
                    GroupMember::Agent(CandidateSourceRole::Audience),
                    GroupMember::Agent(CandidateSourceRole::Audience),
                ],
                vec![
                    GroupMember::Speaker,
                    GroupMember::Agent(CandidateSourceRole::Audience),
                ],
            ),
        ] {
            let group = GroupReferent::new(
                Some(span(0, words.len() as u32)),
                ReferenceLabel::SpeakerGroup,
                CandidateSourceRole::Creator,
                description,
                others,
            )
            .unwrap();
            assert_eq!(group.members(), expected.as_slice(), "{words}");
            assert_eq!(group.description(), description.map(str::trim), "{words}");
            assert_eq!(group.speaker(), CandidateSourceRole::Creator);
            assert_eq!(group.label(), ReferenceLabel::SpeakerGroup);
        }
    }

    #[test]
    fn a_segment_speaker_anchors_its_own_group_and_the_memory_creator_is_another_member() {
        let group = GroupReferent::new(
            None,
            ReferenceLabel::SpeakerGroup,
            CandidateSourceRole::SegmentCreator,
            None,
            [GroupMember::Agent(CandidateSourceRole::Creator)],
        )
        .unwrap();
        assert_eq!(
            group.members(),
            [
                GroupMember::Speaker,
                GroupMember::Agent(CandidateSourceRole::Creator)
            ]
        );
        assert_eq!(group.span(), None);
    }

    #[test]
    fn a_group_refuses_another_label_a_non_speaking_anchor_and_malformed_words() {
        let group = |label, speaker, description: Option<&str>| {
            GroupReferent::new(None, label, speaker, description, [])
        };
        for label in [
            ReferenceLabel::Speaker,
            ReferenceLabel::Described,
            ReferenceLabel::ProForm,
        ] {
            assert_eq!(
                group(label, CandidateSourceRole::Creator, None),
                Err(ComposeReason::MalformedCandidate)
            );
        }
        for anchor in [
            CandidateSourceRole::Audience,
            CandidateSourceRole::Organization,
            CandidateSourceRole::AudienceGroup,
            CandidateSourceRole::Source,
        ] {
            assert_eq!(
                group(ReferenceLabel::SpeakerGroup, anchor, None),
                Err(ComposeReason::MalformedCandidate)
            );
        }
        for blank in ["", "  ", "store\nteam"] {
            assert_eq!(
                group(
                    ReferenceLabel::SpeakerGroup,
                    CandidateSourceRole::Creator,
                    Some(blank)
                ),
                Err(ComposeReason::MalformedCandidate)
            );
        }
        assert_eq!(
            group(
                ReferenceLabel::SpeakerGroup,
                CandidateSourceRole::Creator,
                Some(&"w".repeat(MAX_SLOT_SPAN_BYTES + 1))
            ),
            Err(ComposeReason::LimitExceeded)
        );
        assert_eq!(
            GroupMember::named(" "),
            Err(ComposeReason::MalformedCandidate)
        );
        assert_eq!(
            GroupMember::named(" Dana "),
            Ok(GroupMember::Named("Dana".into()))
        );
    }

    #[test]
    fn a_group_lists_at_most_its_bounded_members() {
        let others = (0..MAX_GROUP_MEMBERS)
            .map(|index| GroupMember::named(&format!("member {index}")).unwrap());
        assert_eq!(
            GroupReferent::new(
                None,
                ReferenceLabel::SpeakerGroup,
                CandidateSourceRole::Creator,
                None,
                others,
            ),
            Err(ComposeReason::LimitExceeded)
        );
        let fitting = (1..MAX_GROUP_MEMBERS)
            .map(|index| GroupMember::named(&format!("member {index}")).unwrap());
        let group = GroupReferent::new(
            None,
            ReferenceLabel::SpeakerGroup,
            CandidateSourceRole::Creator,
            None,
            fitting,
        )
        .unwrap();
        assert_eq!(group.members().len(), MAX_GROUP_MEMBERS);
    }
}
