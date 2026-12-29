//! Who stated a fact: the entity a claim is stated by, read from the fact's own
//! attribution and the memory's declared voices, never from its words.
//!
//! - The first attribution step naming an entity states the fact ("Per Ravi,
//!   the failover is planned" → Ravi).
//! - Content a subject reports of itself is stated by its teller.
//! - Otherwise the fact's voice states it: the memory's creator, the speaker of
//!   the fact's words, or the addressee, as the first attribution step says,
//!   and the speaker of the fact's words when it carries no attribution. A
//!   voice is an entity only when this memory binds that voice to exactly one
//!   entity; a literal holder, a source record and an unbound voice state no
//!   entity.

use brain_core::nodes::{Assertion, Attribution, AttributionAgent, SourceContext};
use brain_core::EntityId;

use crate::space_assertion::subject_entity;
use crate::space_derivation::assertion_projection::{MentionCitation, MentionEffect};

/// A voice of the memory a fact may be stated in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Voice {
    /// The memory's creator.
    Creator,
    /// Whoever speaks the fact's words: their segment's one creator, else the
    /// memory's creator.
    Speaker,
    /// The one agent the fact's words address.
    Addressee,
}

/// The entities one memory binds to its declared voices, each with the
/// spelling the source context declares for it. Bounded by the memory's
/// mentions.
#[derive(Debug, Default)]
pub struct StatingParties {
    voices: Vec<(EntityId, Box<str>)>,
}

impl StatingParties {
    /// The voice bindings among a memory's mentions: every mention citing the
    /// creator, the primary audience or a declared participant.
    pub fn new<'a, 'b: 'a>(mentions: impl IntoIterator<Item = &'a MentionEffect<'b>>) -> Self {
        let mut parties = Self::default();
        parties.bind(mentions);
        parties
    }

    /// Adds the voice bindings among further mentions of the same memory.
    pub fn bind<'a, 'b: 'a>(&mut self, mentions: impl IntoIterator<Item = &'a MentionEffect<'b>>) {
        let voices = &mut self.voices;
        for mention in mentions {
            if !matches!(
                mention.provenance,
                MentionCitation::Creator
                    | MentionCitation::PrimaryAudience
                    | MentionCitation::Participant
            ) {
                continue;
            }
            let spelling = mention.text.as_ref();
            if !voices
                .iter()
                .any(|(entity, known)| *entity == mention.entity && known.as_ref() == spelling)
            {
                voices.push((mention.entity, spelling.into()));
            }
        }
    }

    /// The entity that stated `assertion`, whose teller is `teller` when the
    /// assertion is content a subject reports of itself.
    pub fn of_assertion(
        &self,
        assertion: &Assertion,
        teller: Option<&Assertion>,
        context: Option<&SourceContext>,
    ) -> Option<EntityId> {
        let span = assertion.span();
        self.resolve(
            assertion.attribution(),
            teller.and_then(subject_entity),
            |voice| {
                let context = context?;
                let identity = match voice {
                    Voice::Creator => context.creator(),
                    Voice::Speaker => context.speaker(span),
                    Voice::Addressee => context.addressee(span),
                }?;
                Some(identity.name())
            },
        )
    }

    fn resolve<'c>(
        &self,
        steps: &[Attribution],
        teller: Option<EntityId>,
        voice: impl Fn(Voice) -> Option<&'c str>,
    ) -> Option<EntityId> {
        if let Some(named) = steps.iter().find_map(|step| match step.agent {
            AttributionAgent::Entity(id) => Some(id),
            _ => None,
        }) {
            return Some(named);
        }
        if teller.is_some() {
            return teller;
        }
        let stated_in = match steps.first().map(|step| &step.agent) {
            None => Voice::Speaker,
            Some(AttributionAgent::Creator) => Voice::Creator,
            Some(AttributionAgent::SegmentCreator) => Voice::Speaker,
            Some(AttributionAgent::Audience) => Voice::Addressee,
            Some(_) => return None,
        };
        self.bound(voice(stated_in)?)
    }

    /// The one entity this memory binds to the voice spelled `name`; `None`
    /// when it binds none or several.
    fn bound(&self, name: &str) -> Option<EntityId> {
        let mut bound = self
            .voices
            .iter()
            .filter(|(_, spelling)| spelling.as_ref() == name)
            .map(|(entity, _)| *entity);
        let first = bound.next()?;
        bound.all(|other| other == first).then_some(first)
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use brain_core::nodes::AttributionBasis;

    use super::*;

    fn voice_mention(
        entity: EntityId,
        name: &'static str,
        provenance: MentionCitation,
    ) -> MentionEffect<'static> {
        MentionEffect {
            entity,
            role: None,
            provenance,
            text: Cow::Borrowed(name),
            creation: None,
            kind: None,
            confirms: false,
            source_agent: false,
        }
    }

    fn step(agent: AttributionAgent) -> Attribution {
        Attribution {
            agent,
            basis: AttributionBasis::Stated,
            span: None,
        }
    }

    /// A clinical chat by a clinician to a patient, and an ops incident
    /// channel message by an on-call engineer to a lead.
    fn domains() -> [(EntityId, &'static str, EntityId, &'static str); 2] {
        [
            (EntityId::new(), "Dr. Okafor", EntityId::new(), "Lena"),
            (EntityId::new(), "Ravi", EntityId::new(), "Mbali"),
        ]
    }

    fn voices<'n>(speaker: &'n str, addressee: &'n str) -> impl Fn(Voice) -> Option<&'n str> {
        move |voice| match voice {
            Voice::Creator | Voice::Speaker => Some(speaker),
            Voice::Addressee => Some(addressee),
        }
    }

    #[test]
    fn a_fact_with_no_attribution_is_stated_by_the_speaker_the_memory_binds() {
        for (speaker, speaker_name, listener, listener_name) in domains() {
            let mentions = [
                voice_mention(speaker, speaker_name, MentionCitation::Participant),
                voice_mention(listener, listener_name, MentionCitation::PrimaryAudience),
            ];
            let parties = StatingParties::new(&mentions);
            let voice = voices(speaker_name, listener_name);
            assert_eq!(parties.resolve(&[], None, &voice), Some(speaker));
            assert_eq!(
                parties.resolve(&[step(AttributionAgent::Creator)], None, &voice),
                Some(speaker)
            );
            assert_eq!(
                parties.resolve(&[step(AttributionAgent::SegmentCreator)], None, &voice),
                Some(speaker)
            );
            assert_eq!(
                parties.resolve(&[step(AttributionAgent::Audience)], None, &voice),
                Some(listener)
            );
        }
    }

    #[test]
    fn a_named_attribution_agent_states_the_fact_over_the_speaker_and_the_teller() {
        for (speaker, speaker_name, listener, listener_name) in domains() {
            let reporter = EntityId::new();
            let mentions = [voice_mention(
                speaker,
                speaker_name,
                MentionCitation::Creator,
            )];
            let parties = StatingParties::new(&mentions);
            let voice = voices(speaker_name, listener_name);
            let steps = [
                step(AttributionAgent::Creator),
                step(AttributionAgent::Entity(reporter)),
            ];
            assert_eq!(
                parties.resolve(&steps, Some(listener), &voice),
                Some(reporter)
            );
            assert_eq!(parties.resolve(&[], Some(listener), &voice), Some(listener));
        }
    }

    #[test]
    fn an_unbound_literal_or_record_voice_states_no_entity() {
        for (speaker, speaker_name, listener, listener_name) in domains() {
            // No mention binds the speaker.
            let parties = StatingParties::default();
            let voice = voices(speaker_name, listener_name);
            assert_eq!(parties.resolve(&[], None, &voice), None);
            // A declared speaker, but the fact is held by a literal or a record.
            let mentions = [voice_mention(
                speaker,
                speaker_name,
                MentionCitation::Creator,
            )];
            let parties = StatingParties::new(&mentions);
            assert_eq!(
                parties.resolve(
                    &[step(AttributionAgent::Literal("a caller".into()))],
                    None,
                    &voice
                ),
                None
            );
            assert_eq!(
                parties.resolve(&[step(AttributionAgent::Source)], None, &voice),
                None
            );
            // No source context: no voice to bind.
            assert_eq!(parties.resolve(&[], None, |_| None), None);
            // A mention citing the words of the text is not a voice binding.
            let cited = [voice_mention(
                listener,
                speaker_name,
                MentionCitation::Span(brain_core::time::Span::new(0, 1).unwrap()),
            )];
            assert_eq!(StatingParties::new(&cited).resolve(&[], None, &voice), None);
        }
    }

    #[test]
    fn a_voice_spelling_two_entities_bind_states_no_entity() {
        for (speaker, speaker_name, listener, listener_name) in domains() {
            let mentions = [
                voice_mention(speaker, speaker_name, MentionCitation::Creator),
                voice_mention(listener, speaker_name, MentionCitation::Participant),
                // The same binding twice is still one entity.
                voice_mention(listener, listener_name, MentionCitation::Participant),
                voice_mention(listener, listener_name, MentionCitation::PrimaryAudience),
            ];
            let parties = StatingParties::new(&mentions);
            let voice = voices(speaker_name, listener_name);
            assert_eq!(parties.resolve(&[], None, &voice), None);
            assert_eq!(
                parties.resolve(&[step(AttributionAgent::Audience)], None, &voice),
                Some(listener)
            );
        }
    }
}
