//! The identity gate between composition and identity resolution.
//!
//! Every role whose words the composer labels as referring is placed under
//! exactly one declared identity before the fact is kept:
//!
//! - an individual the space knows: a declared agent of the utterance, an
//!   entity offered to the composer, or one the composer names;
//! - a set of such individuals: any plural referent, whatever words name it;
//! - the group the speaker belongs to and speaks for: the organization the
//!   source declares, else an offered entity the composer cites as that
//!   group, else the speaker's own group, described by the memory's words
//!   when cited and listing every member the memory identifies; never the
//!   speaker alone;
//! - one new particular individual the composer names;
//! - one individual the composer only describes, identified by no name;
//! - no individual at all: a generic or kind-level mention, kept as words.
//!
//! Identity comes from a name, never from a description: a named role is
//! keyed by its name and carries its description as a property, and a role
//! with only a description is placed as described, never as a named
//! individual whose name is the description's words.
//!
//! A role's identity is read from what the composition already states: a
//! proper name or a cited offered entity each denote one individual, so such
//! a role needs no declaration. A declaration is demanded only where the
//! stated label leaves the identity open (a pro-form, a description, a
//! plural), and a declaration contradicting what is stated leaves the role
//! unplaced.
//!
//! A role the composer leaves unplaced is never dropped on its own and never
//! refuses its fact: the memory is asked about it once more, and a role still
//! unplaced is kept open under the name or the description it gives, or kept
//! as its words when it gives neither ([`open`]). Only a malformed
//! designation refuses its fact.

mod designation;

use brain_core::nodes::assertion_derivation::{CandidateSourceRole, MAX_GROUP_MEMBERS};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{KnownEntities, KnownEntity, RoleIdentity, SourceContext};
use brain_core::time::Span;
use serde::de::value::{Error as DeError, StrDeserializer};
use serde::Deserialize;

use super::deixis::{Reference, Resolution};

pub use designation::{group_description, Designation, Form, Mention, Spelling, WireDesignation};

/// The identity the composer declares for a referring role.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WireIdentity {
    Known,
    Members,
    Particular,
    Generic,
}

impl WireIdentity {
    pub const fn identity(self) -> RoleIdentity {
        match self {
            Self::Known => RoleIdentity::Known,
            Self::Members => RoleIdentity::Members,
            Self::Particular => RoleIdentity::Particular,
            Self::Generic => RoleIdentity::Generic,
        }
    }
}

/// One member of a plural referent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Member<'a> {
    /// An agent of the utterance the source context declares.
    Agent(CandidateSourceRole),
    /// An entity offered to the composer.
    Known(&'a KnownEntity),
}

/// A member of the speaker's group besides the speaker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Companion<'a> {
    /// Another agent of the utterance the source context declares.
    Agent(CandidateSourceRole),
    /// An entity offered to the composer.
    Known(&'a KnownEntity),
    /// A member the composer lists by a name the memory, its preceding turns
    /// or its source spell.
    Named(&'a str),
}

/// Where the gate places a referring role.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Placement<'a> {
    /// The one agent of the utterance its words denote.
    Agent(CandidateSourceRole),
    /// The one offered entity the composer cites.
    Known(&'a KnownEntity),
    /// A referent the composer names: one the space knows by that name, or a
    /// new particular individual, identified by the name alone. Its
    /// description, when given, says what kind of thing it is and
    /// identifies nothing.
    Named {
        identity: RoleIdentity,
        description: Option<&'a str>,
    },
    /// One individual the composer only describes: the role's own
    /// description, or the description of the referent a pro-form stands
    /// for when that referent has no name. The description identifies no
    /// individual: it is never the name of an entity of its own.
    Described {
        identity: RoleIdentity,
        description: &'a str,
    },
    /// The members of a plural referent, first the one the role itself
    /// keeps.
    Members(Vec<Member<'a>>),
    /// The group the speaker belongs to and speaks for, when the source
    /// declares no organization and the composer cites no offered entity as
    /// that group: anchored to the source role holding the speaker,
    /// described by the memory's own words when the composer cites some,
    /// with every other member the memory identifies, each once.
    SpeakerGroup {
        speaker: CandidateSourceRole,
        description: Option<&'a str>,
        members: Vec<Companion<'a>>,
    },
    /// No individual: the words stay a generic value.
    Generic,
}

impl Placement<'_> {
    /// The identity a placed role declares.
    pub const fn identity(&self) -> RoleIdentity {
        match self {
            Self::Agent(_) | Self::Known(_) => RoleIdentity::Known,
            Self::Named { identity, .. } | Self::Described { identity, .. } => *identity,
            Self::Members(_) | Self::SpeakerGroup { .. } => RoleIdentity::Members,
            Self::Generic => RoleIdentity::Generic,
        }
    }
}

/// Why a referring role could not be placed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Unplaced {
    /// Words naming an agent of the utterance that the source context does
    /// not declare, or that the composer labels as two different agents.
    NoAgent,
    /// A role nothing stated identifies, with no declared identity.
    NoIdentity,
    /// A declared identity contradicting what the role states: a name or a
    /// cited offered entity declared generic or plural.
    Contradicted,
    /// A known or particular referent with neither an offered entity, a name
    /// nor a description: a pro-form's antecedent name or description must
    /// be spelled in the memory, its preceding turns or its source, and be
    /// other words than the pro-form's own.
    NoReferent,
    /// A plural referent with a member that is no declared agent and no
    /// offered entity, or with no member at all.
    NoMembers,
}

/// What the composer says about one referring role.
pub struct RoleClaim<'a> {
    /// The role's reference label, declared identity, name and description.
    pub designation: Designation<'a>,
    /// Whether the role quotes the memory's words rather than giving a value.
    pub quoted: bool,
    /// The key of the offered entity the composer cites.
    pub known: Option<&'a str>,
    /// The composer's members of a plural referent: offered entity keys, or
    /// the agents `speaker` and `addressee`; a speaker group's members may
    /// also be names the memory, its preceding turns or its source spell.
    pub members: &'a [Box<str>],
    /// Whether the composer labels these words as two different agents.
    pub conflicting: bool,
}

/// What the gate reads besides the claim: the source context, the offered
/// entities, and whether words other than a pro-form's own are spelled where
/// the pro-form may take its antecedent's name or description from.
pub struct PlacementContext<'a, 'c> {
    pub source: Option<&'c SourceContext>,
    pub known: &'a KnownEntities,
    pub fact: Span,
    pub names_antecedent: &'c dyn Fn(&str) -> bool,
}

/// The one decision of the gate: where `claim` is placed, or why it cannot
/// be.
///
/// - Chat "I moved" by Velk → `Agent(Creator)`.
/// - Chat "we hiked" by Velk to Jivara, members `["addressee"]` →
///   `SpeakerGroup { Creator, None, [Agent(Audience)] }`.
/// - Policy "we require badges" by HR, organization Acme declared →
///   `Agent(Organization)`.
/// - Ticket "it leaks", known `e2` (payments-api) → `Known(payments-api)`.
/// - Court record "the defendant", particular, description `defendant` →
///   `Described { Particular, defendant }`.
/// - Lab note "Neria Lopez", named, no declared identity →
///   `Named { Particular, None }`.
/// - Ops log "the Aria drone", named `Aria`, description `drone` →
///   `Named { Particular, Some(drone) }`: one referent, never a second one
///   identified by `drone`.
/// - Clinical note "she was discharged", pro_form, known, the antecedent
///   only described as `attending nurse` in an earlier turn →
///   `Described { Known, attending nurse }`.
/// - Retail chat "customers love it", generic → `Generic`.
/// - Clinical note "she was discharged", pro_form, known, no key and no
///   spelled name or description → `Err(NoReferent)`.
pub fn place<'a>(
    claim: &RoleClaim<'a>,
    context: &PlacementContext<'a, '_>,
) -> Result<Placement<'a>, Unplaced> {
    let mention = match claim.designation.form() {
        Form::Agent(reference) => return place_agent(reference, claim, context),
        Form::Group { description } => {
            if claim.conflicting {
                return Err(Unplaced::NoAgent);
            }
            let group = GroupClaim {
                description,
                known: claim.known.filter(|_| claim.quoted),
                members: claim.members,
            };
            return place_group(&group, context).map(|placed| match placed {
                GroupPlacement::Organization(organization) => Placement::Agent(organization),
                GroupPlacement::Known(entity) => Placement::Known(entity),
                GroupPlacement::Own {
                    speaker,
                    description,
                    members,
                } => Placement::SpeakerGroup {
                    speaker,
                    description,
                    members,
                },
            });
        }
        Form::Mention(mention) => mention,
    };
    let cited = claim
        .known
        .filter(|_| claim.quoted)
        .and_then(|key| context.known.cited(key));
    let identity = match (
        claim.designation.identity(),
        stated(mention, cited.is_some()),
    ) {
        (None, Some(stated)) => stated,
        (None, None) => return Err(Unplaced::NoIdentity),
        (Some(WireIdentity::Generic | WireIdentity::Members), Some(_)) => {
            return Err(Unplaced::Contradicted)
        }
        (Some(declared), _) => declared,
    };
    match identity {
        WireIdentity::Generic => Ok(Placement::Generic),
        WireIdentity::Members => {
            let members = members(claim.members, context)?;
            if members.is_empty() {
                return Err(Unplaced::NoMembers);
            }
            Ok(Placement::Members(members))
        }
        identity @ (WireIdentity::Known | WireIdentity::Particular) => {
            if let Some(entity) = cited.filter(|_| identity == WireIdentity::Known) {
                return Ok(Placement::Known(entity));
            }
            let identity = identity.identity();
            match mention {
                Mention::Named { description, .. } => Ok(Placement::Named {
                    identity,
                    description,
                }),
                Mention::Described { description } => Ok(Placement::Described {
                    identity,
                    description,
                }),
                Mention::ProForm {
                    antecedent,
                    description,
                } => {
                    let description =
                        description.filter(|description| (context.names_antecedent)(description));
                    if antecedent.is_some_and(|name| (context.names_antecedent)(name)) {
                        return Ok(Placement::Named {
                            identity,
                            description,
                        });
                    }
                    description
                        .map(|description| Placement::Described {
                            identity,
                            description,
                        })
                        .ok_or(Unplaced::NoReferent)
                }
                // A kind-level description denotes no individual.
                Mention::Kind => Err(Unplaced::NoReferent),
            }
        }
    }
}

/// The identity a non-deictic role already states, if it fixes one: a cited
/// offered entity is that known individual; a proper name is one particular
/// individual. A pro-form, a description and a plural state none: only
/// their declaration says which individual is meant.
fn stated(mention: Mention<'_>, cited: bool) -> Option<WireIdentity> {
    if cited {
        return Some(WireIdentity::Known);
    }
    matches!(mention, Mention::Named { .. }).then_some(WireIdentity::Particular)
}

/// A deictic role: the agent its label names.
fn place_agent<'a>(
    reference: Reference,
    claim: &RoleClaim<'a>,
    context: &PlacementContext<'a, '_>,
) -> Result<Placement<'a>, Unplaced> {
    if claim.conflicting {
        return Err(Unplaced::NoAgent);
    }
    declared(reference, context).map(Placement::Agent)
}

/// The declared agent of the utterance `reference` denotes.
fn declared(
    reference: Reference,
    context: &PlacementContext<'_, '_>,
) -> Result<CandidateSourceRole, Unplaced> {
    match reference.resolve(context.source, context.fact) {
        Resolution::Agent(agent) => Ok(agent),
        Resolution::Unresolved | Resolution::Mentioned => Err(Unplaced::NoAgent),
    }
}

/// What the composer says about words referring to the speaker's group, as
/// a role's or a holder's words.
pub struct GroupClaim<'a> {
    /// The memory text's own words describing the group, already cited.
    pub description: Option<&'a str>,
    /// The key of the offered entity the composer cites as the group, from
    /// quoted words only.
    pub known: Option<&'a str>,
    /// The composer's other members: offered entity keys, `speaker`,
    /// `addressee`, or names the memory, its preceding turns or its source
    /// spell.
    pub members: &'a [Box<str>],
}

/// Where words referring to the speaker's group are placed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GroupPlacement<'a> {
    /// The organization the source declares the creator speaks for.
    Organization(CandidateSourceRole),
    /// The offered entity the composer cites as the group.
    Known(&'a KnownEntity),
    /// The speaker's own group: anchored to the source role holding the
    /// speaker, described by the memory's words when cited, with every
    /// other member the memory identifies, each once.
    Own {
        speaker: CandidateSourceRole,
        description: Option<&'a str>,
        members: Vec<Companion<'a>>,
    },
}

/// Where words referring to the speaker's group are placed: the
/// organization the source declares, else the offered entity the composer
/// cites as the group, else the speaker's own group. The group is never the
/// speaker alone: a cited entity that is the speaker itself is ignored, and
/// a listed member nothing identifies, or the speaker listed again, is left
/// out without unplacing the group.
///
/// - Policy "we require badges" by HR, organization Acme → `Organization(Organization)`.
/// - Chat "T told us" by Velk, nothing listed → `Own { Creator, None, [] }`.
/// - Clinical handover "our ward is short" by a nurse, description `ward`,
///   listener listed → `Own { Creator, Some(ward), [Agent(Audience)] }`.
/// - Ops log "we shipped it" by oncall, `e1` (Corvel Labs) cited →
///   `Known(Corvel Labs)`.
/// - Story "we walked home", `source_kind=narrative` → `Err(NoAgent)`, as
///   for a memory that declares no creator.
pub fn place_group<'a>(
    claim: &GroupClaim<'a>,
    context: &PlacementContext<'a, '_>,
) -> Result<GroupPlacement<'a>, Unplaced> {
    if let Ok(organization) = declared(Reference::SpeakerGroup, context) {
        return Ok(GroupPlacement::Organization(organization));
    }
    // A story's group is its narrator's, never its author's: a narrative
    // declares no speaker to anchor it to.
    let speaker = declared(Reference::Narrator, context)?;
    let speaker_name = context
        .source
        .and_then(|source| source.speaker(context.fact))
        .map(SourceIdentity::name);
    let is_speaker = |name: &str| speaker_name.is_some_and(|speaker| same_name(speaker, name));
    let cited = claim
        .known
        .and_then(|key| context.known.cited(key))
        .filter(|entity| !is_speaker(entity.name()));
    if let Some(entity) = cited {
        return Ok(GroupPlacement::Known(entity));
    }
    let mut members: Vec<Companion<'a>> = Vec::new();
    for listed in claim.members {
        if members.len() + 1 == MAX_GROUP_MEMBERS {
            break;
        }
        let key = listed.trim();
        let member = match member_agent(key) {
            Some(Reference::Speaker) => None,
            Some(reference) => declared(reference, context)
                .ok()
                .filter(|agent| *agent != speaker)
                .map(Companion::Agent),
            None => match context.known.cited(key) {
                Some(entity) => (!is_speaker(entity.name())).then_some(Companion::Known(entity)),
                None => (!key.is_empty() && !is_speaker(key) && (context.names_antecedent)(key))
                    .then_some(Companion::Named(key)),
            },
        };
        if let Some(member) = member.filter(|member| !members.contains(member)) {
            members.push(member);
        }
    }
    Ok(GroupPlacement::Own {
        speaker,
        description: claim.description,
        members,
    })
}

/// The agent of the utterance a member key lists: the composer lists the
/// speaker and the addressee by their reference labels, and every other key
/// is an offered entity key or a name.
fn member_agent(key: &str) -> Option<Reference> {
    Reference::deserialize(StrDeserializer::<DeError>::new(key))
        .ok()
        .filter(|reference| matches!(reference, Reference::Speaker | Reference::Addressee))
}

/// Whether two spellings name the same agent, ignoring surrounding
/// whitespace and letter case.
fn same_name(left: &str, right: &str) -> bool {
    left.trim().to_lowercase() == right.trim().to_lowercase()
}

/// What an unplaced role's referent waits under once the memory was asked
/// about it once more.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Opening<'a> {
    /// The name the role calls its referent by, and the description it gives
    /// beside it.
    Name {
        name: &'a str,
        description: Option<&'a str>,
    },
    /// Only the description the role gives its referent.
    Description(&'a str),
    /// Nothing that identifies one individual: the role is kept as its
    /// words.
    Words,
}

/// Where the referent of a role the gate left `unplaced` waits: under the
/// name the role gives, else under its description, else nowhere. A plural
/// referent, an agent of the utterance, a kind-level description and a
/// pro-form with no antecedent spelled other than its own words identify no
/// one individual, so each is kept as its words.
///
/// - Lab note "Neria Lopez" named, declared generic → `Name { Neria Lopez }`.
/// - Ops log "the standby generator", described, no identity →
///   `Description(standby generator)`.
/// - Chat "They are so cute", no turn naming them → `Words`.
/// - Anonymous note "I paid the rent", no declared creator → `Words`.
/// - Ops log "both replicas lagged", members not offered → `Words`.
pub fn open<'a>(
    claim: &RoleClaim<'a>,
    context: &PlacementContext<'_, '_>,
    unplaced: Unplaced,
) -> Opening<'a> {
    if unplaced == Unplaced::NoMembers
        || claim.designation.identity() == Some(WireIdentity::Members)
    {
        return Opening::Words;
    }
    let spelled = |words: &&str| (context.names_antecedent)(words);
    match claim.designation.form() {
        Form::Agent(_) | Form::Group { .. } | Form::Mention(Mention::Kind) => Opening::Words,
        Form::Mention(Mention::Named { name, description }) => Opening::Name { name, description },
        Form::Mention(Mention::Described { description }) => Opening::Description(description),
        Form::Mention(Mention::ProForm {
            antecedent,
            description,
        }) => {
            let description = description.filter(spelled);
            match (antecedent.filter(spelled), description) {
                (Some(name), description) => Opening::Name { name, description },
                (None, Some(description)) => Opening::Description(description),
                (None, None) => Opening::Words,
            }
        }
    }
}

/// Each member the composer lists, in order and once.
fn members<'a>(
    listed: &[Box<str>],
    context: &PlacementContext<'a, '_>,
) -> Result<Vec<Member<'a>>, Unplaced> {
    let mut placed = Vec::with_capacity(listed.len());
    for key in listed {
        let key = key.trim();
        let member = match member_agent(key) {
            Some(reference) => reference,
            None => {
                let entity = context.known.cited(key).ok_or(Unplaced::NoMembers)?;
                let member = Member::Known(entity);
                if !placed.contains(&member) {
                    placed.push(member);
                }
                continue;
            }
        };
        let Resolution::Agent(agent) = member.resolve(context.source, context.fact) else {
            return Err(Unplaced::NoMembers);
        };
        if !placed.contains(&Member::Agent(agent)) {
            placed.push(Member::Agent(agent));
        }
    }
    Ok(placed)
}

#[cfg(test)]
#[path = "placement_tests.rs"]
mod tests;
