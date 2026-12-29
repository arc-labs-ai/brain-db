use crate::nodes::source_context::SourceIdentity;

use super::SourceContextError;

/// The most participants one utterance may declare.
pub const MAX_PARTICIPANTS: usize = 64;

/// What kind of content a memory is, as the writer declares it.
///
/// - Chat "I moved to Lyon" → `conversation_turn`.
/// - System prompt "You answer in French" → `instructions`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SourceKind {
    /// One speaker's turn in a conversation.
    ConversationTurn,
    /// An authored document such as a report, article or manual.
    Document,
    /// An email message.
    Email,
    /// A short note kept by its author.
    Note,
    /// A machine or operator log line.
    Log,
    /// The output a tool returned to an agent.
    ToolOutput,
    /// Instructions given to an agent, such as a system prompt; never facts about a user.
    Instructions,
    /// A story told by a narrator who is not necessarily the author.
    Narrative,
    /// A filled-in form.
    Form,
}

impl SourceKind {
    pub const ALL: [Self; 9] = [
        Self::ConversationTurn,
        Self::Document,
        Self::Email,
        Self::Note,
        Self::Log,
        Self::ToolOutput,
        Self::Instructions,
        Self::Narrative,
        Self::Form,
    ];

    /// The wire and prompt name of the kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConversationTurn => "conversation_turn",
            Self::Document => "document",
            Self::Email => "email",
            Self::Note => "note",
            Self::Log => "log",
            Self::ToolOutput => "tool_output",
            Self::Instructions => "instructions",
            Self::Narrative => "narrative",
            Self::Form => "form",
        }
    }

    /// The kind named `name`, if any.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == name)
    }
}

/// What kind of agent produced a memory.
///
/// - Chat turn by a customer → `person`.
/// - Thermostat reading → `device`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum AgentKind {
    Person,
    /// A software agent acting for someone, such as an assistant.
    Agent,
    Service,
    Tool,
    Device,
}

impl AgentKind {
    pub const ALL: [Self; 5] = [
        Self::Person,
        Self::Agent,
        Self::Service,
        Self::Tool,
        Self::Device,
    ];

    /// The wire and prompt name of the kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Person => "person",
            Self::Agent => "agent",
            Self::Service => "service",
            Self::Tool => "tool",
            Self::Device => "device",
        }
    }

    /// The kind named `name`, if any.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == name)
    }
}

/// Who takes part in an utterance beyond its creator and audience.
///
/// - Chat turn by Velk in a two-person chat → `participants=[Jivara, Velk]`.
/// - Policy "We require badges" by Acme HR → `organization=Acme, audience_group=employees`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Utterance {
    source_kind: Option<SourceKind>,
    creator_kind: Option<AgentKind>,
    participants: Vec<SourceIdentity>,
    audience_group: Option<SourceIdentity>,
    on_behalf_of: Option<SourceIdentity>,
    organization: Option<SourceIdentity>,
}

/// The fields of an [`Utterance`] presented for validation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UtteranceParts {
    pub source_kind: Option<SourceKind>,
    pub creator_kind: Option<AgentKind>,
    /// Everyone taking part, the creator included or not; duplicates collapse.
    pub participants: Vec<SourceIdentity>,
    /// A declared group the content addresses as its reader ("all employees").
    pub audience_group: Option<SourceIdentity>,
    /// The principal an agent acts for.
    pub on_behalf_of: Option<SourceIdentity>,
    /// The organization the creator speaks for.
    pub organization: Option<SourceIdentity>,
}

/// The utterance of a context that declares nothing beyond its base fields.
pub static UNDECLARED: Utterance = Utterance {
    source_kind: None,
    creator_kind: None,
    participants: Vec::new(),
    audience_group: None,
    on_behalf_of: None,
    organization: None,
};

impl Utterance {
    /// Refuses more than [`MAX_PARTICIPANTS`] distinct participants.
    pub fn new(parts: UtteranceParts) -> Result<Self, SourceContextError> {
        let mut participants: Vec<SourceIdentity> = Vec::with_capacity(parts.participants.len());
        for participant in parts.participants {
            if !participants.contains(&participant) {
                participants.push(participant);
            }
        }
        if participants.len() > MAX_PARTICIPANTS {
            return Err(SourceContextError::TooManyParticipants);
        }
        Ok(Self {
            source_kind: parts.source_kind,
            creator_kind: parts.creator_kind,
            participants,
            audience_group: parts.audience_group,
            on_behalf_of: parts.on_behalf_of,
            organization: parts.organization,
        })
    }

    /// Whether the writer declared nothing beyond the base source context.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    #[must_use]
    pub const fn source_kind(&self) -> Option<SourceKind> {
        self.source_kind
    }

    #[must_use]
    pub const fn creator_kind(&self) -> Option<AgentKind> {
        self.creator_kind
    }

    #[must_use]
    pub fn participants(&self) -> &[SourceIdentity] {
        &self.participants
    }

    #[must_use]
    pub const fn audience_group(&self) -> Option<&SourceIdentity> {
        self.audience_group.as_ref()
    }

    #[must_use]
    pub const fn on_behalf_of(&self) -> Option<&SourceIdentity> {
        self.on_behalf_of.as_ref()
    }

    #[must_use]
    pub const fn organization(&self) -> Option<&SourceIdentity> {
        self.organization.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use crate::nodes::source_context::SourceIdentity;
    use crate::nodes::{
        Attachment, AudienceMember, SegmentSource, SourceContext, SourceContextError,
        SourceContextParts,
    };
    use crate::time::Span;

    use super::{AgentKind, Utterance, UtteranceParts, MAX_PARTICIPANTS};

    fn agent(name: &str) -> SourceIdentity {
        SourceIdentity::new(name.into()).unwrap()
    }

    fn turn(
        text: &str,
        creator: Option<&str>,
        primary: &[&str],
        participants: &[&str],
    ) -> SourceContext {
        SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: creator.map(agent),
                submitter: None,
                audience: primary
                    .iter()
                    .map(|name| AudienceMember {
                        agent: agent(name),
                        primary: true,
                    })
                    .collect(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap()
        .with_utterance(
            Utterance::new(UtteranceParts {
                participants: participants.iter().map(|name| agent(name)).collect(),
                ..UtteranceParts::default()
            })
            .unwrap(),
        )
    }

    fn whole(text: &str) -> Span {
        Span::new(0, text.len() as u32).unwrap()
    }

    #[test]
    fn the_addressee_of_a_two_person_chat_is_the_other_participant() {
        let text = "You won";
        let chat = turn(text, Some("Velk"), &[], &["Jivara", "Velk"]);
        assert_eq!(
            chat.addressee(whole(text)).map(SourceIdentity::name),
            Some("Jivara")
        );
    }

    #[test]
    fn a_declared_primary_audience_member_is_the_addressee() {
        let text = "You won";
        let chat = turn(text, Some("Velk"), &["Li"], &["Jivara", "Velk", "Li"]);
        assert_eq!(
            chat.addressee(whole(text)).map(SourceIdentity::name),
            Some("Li")
        );
    }

    #[test]
    fn a_group_chat_names_no_single_addressee() {
        let text = "You won";
        let chat = turn(text, Some("Velk"), &[], &["Jivara", "Velk", "Li"]);
        assert_eq!(chat.addressee(whole(text)), None);
    }

    #[test]
    fn forwarded_words_are_spoken_by_their_segment_creator() {
        let text = "Fwd: I signed";
        let quoted = Span::new(5, text.len() as u32).unwrap();
        let mail = SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: Some(agent("Omar")),
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: vec![SegmentSource::new(quoted, None, Some(agent("Ana")))],
            },
            text,
        )
        .unwrap();
        assert_eq!(mail.speaker(quoted).map(SourceIdentity::name), Some("Ana"));
        assert_eq!(
            mail.speaker(Span::new(0, 4).unwrap())
                .map(SourceIdentity::name),
            Some("Omar")
        );
    }

    #[test]
    fn the_meaning_text_pairs_the_speaker_name_and_leaves_an_anonymous_text_alone() {
        let said = turn("I made pasta", Some("Jivara"), &[], &[]);
        assert_eq!(said.meaning_text("I made pasta"), "Jivara: I made pasta");
        let anonymous = turn("Flow 2 L/s", None, &[], &[]);
        assert_eq!(anonymous.meaning_text("Flow 2 L/s"), "Flow 2 L/s");
    }

    #[test]
    fn the_meaning_text_carries_each_described_attachment_and_skips_a_blank_one() {
        let attachment = |text: &str| Attachment {
            text: text.into(),
            media_type: "image/jpeg".into(),
        };
        let text = "Check it out!";
        let shared = SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: Some(agent("Velk")),
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: vec![
                    attachment(" man with purple hair "),
                    attachment("   "),
                    attachment("a tabby cat"),
                ],
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap();
        assert_eq!(
            shared.meaning_text(text),
            "Velk: Check it out!\nman with purple hair\na tabby cat"
        );
        assert_eq!(
            shared.described_attachments().collect::<Vec<_>>(),
            ["man with purple hair", "a tabby cat"]
        );
        let unsaid = turn(text, None, &[], &[]);
        assert_eq!(unsaid.described_attachments().count(), 0);
        assert!(matches!(
            unsaid.meaning_text(text),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn declared_actors_are_the_creator_with_its_kind_then_every_other_individual_once() {
        let text = "I signed up";
        let chat = SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: Some(agent("Veyrana")),
                submitter: Some(agent("chat bridge")),
                audience: vec![AudienceMember {
                    agent: agent("Coravine"),
                    primary: true,
                }],
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap()
        .with_utterance(
            Utterance::new(UtteranceParts {
                creator_kind: Some(AgentKind::Person),
                participants: vec![agent("Coravine"), agent("Veyrana"), agent("Li")],
                organization: Some(agent("Acme")),
                audience_group: Some(agent("everyone")),
                ..UtteranceParts::default()
            })
            .unwrap(),
        );
        let actors: Vec<_> = chat
            .declared_actors()
            .into_iter()
            .map(|(identity, kind)| (identity.name(), kind))
            .collect();
        assert_eq!(
            actors,
            [
                ("Veyrana", Some(AgentKind::Person)),
                ("Coravine", None),
                ("Li", None),
            ]
        );
        assert!(turn("Flow 2 L/s", None, &[], &[])
            .declared_actors()
            .is_empty());
    }

    #[test]
    fn a_source_exposes_the_declared_creator_kind_and_an_undeclared_one_stays_unknown() {
        // A customer's chat turn, a thermostat reading and a deploy bot's log
        // line each declare their creator's kind; the same memories without a
        // declaration leave it unknown.
        for (text, creator, kind) in [
            ("I want a refund", "Ama", AgentKind::Person),
            ("Flow 2 L/s", "thermostat-3", AgentKind::Device),
            ("deploy 41 finished", "deploy-bot", AgentKind::Service),
        ] {
            let declared = turn(text, Some(creator), &[], &[]).with_utterance(
                Utterance::new(UtteranceParts {
                    creator_kind: Some(kind),
                    ..UtteranceParts::default()
                })
                .unwrap(),
            );
            assert_eq!(declared.creator_kind(), Some(kind), "{text}");
            assert_eq!(
                turn(text, Some(creator), &[], &[]).creator_kind(),
                None,
                "{text}"
            );
        }
    }

    #[test]
    fn participants_collapse_repeats_and_are_bounded() {
        let repeated = Utterance::new(UtteranceParts {
            participants: vec![agent("Ana"), agent("Ana"), agent("Li")],
            ..UtteranceParts::default()
        })
        .unwrap();
        assert_eq!(repeated.participants().len(), 2);
        let crowd = Utterance::new(UtteranceParts {
            participants: (0..=MAX_PARTICIPANTS)
                .map(|index| agent(&format!("agent {index}")))
                .collect(),
            ..UtteranceParts::default()
        });
        assert_eq!(crowd, Err(SourceContextError::TooManyParticipants));
    }
}
