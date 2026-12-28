//! The identity gate between composition and identity resolution.
//!
//! Every role whose words the composer labels as referring is placed under
//! exactly one declared identity before the fact is kept:
//!
//! - an individual the space knows: a declared agent of the utterance, an
//!   entity offered to the composer, or one the composer names;
//! - a set of such individuals: any plural referent, whatever words name it;
//!   a group the speaker speaks for always counts the speaker;
//! - one new particular individual the composer names;
//! - no individual at all: a generic or kind-level mention, kept as words.
//!
//! A role's identity is read from what the composition already states: a
//! proper name, a name literal given a kind, or a cited offered entity each
//! denote one individual, so such a role needs no declaration. A declaration
//! is demanded only where the stated label leaves the identity open (a
//! pro-form, a description, a plural), and a declaration contradicting what
//! is stated refuses the role.
//!
//! A role the composer leaves unplaced is never stored as its words and never
//! dropped on its own: the memory is asked about it once more, and a fact
//! still holding an unplaced role is refused.

use brain_core::nodes::assertion_derivation::CandidateSourceRole;
use brain_core::nodes::{KnownEntities, KnownEntity, RoleIdentity, SourceContext};
use brain_core::time::Span;
use serde::Deserialize;

use super::deixis::{Reference, Resolution};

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

/// Where the gate places a referring role.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Placement<'a> {
    /// The one agent of the utterance its words denote.
    Agent(CandidateSourceRole),
    /// The one offered entity the composer cites.
    Known(&'a KnownEntity),
    /// A referent the composer names: one the space knows by that name, or a
    /// new particular individual.
    Named(RoleIdentity),
    /// The members of a plural referent, first the one the role itself
    /// keeps.
    Members(Vec<Member<'a>>),
    /// No individual: the words stay a generic value.
    Generic,
}

impl Placement<'_> {
    /// The identity a placed role declares.
    pub const fn identity(&self) -> RoleIdentity {
        match self {
            Self::Agent(_) | Self::Known(_) => RoleIdentity::Known,
            Self::Named(identity) => *identity,
            Self::Members(_) => RoleIdentity::Members,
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
    /// A known or particular referent with neither an offered entity nor a
    /// name: a pro-form's name must be spelled in the memory, its preceding
    /// turns or its source.
    NoReferent,
    /// A plural referent with a member that is no declared agent and no
    /// offered entity, or with no member at all.
    NoMembers,
}

/// What the composer says about one referring role.
pub struct RoleClaim<'a> {
    pub reference: Reference,
    pub identity: Option<WireIdentity>,
    /// Whether the role quotes the memory's words rather than giving a value.
    pub quoted: bool,
    /// The composer's name for the referent, trimmed and nonblank.
    pub name: Option<&'a str>,
    /// The role's own words, quoted or given as its value.
    pub words: &'a str,
    /// Whether the composer gives the named referent a kind.
    pub kinded: bool,
    /// The key of the offered entity the composer cites.
    pub known: Option<&'a str>,
    /// The composer's members of a plural referent: offered entity keys, or
    /// the agents `speaker` and `addressee`.
    pub members: &'a [Box<str>],
    /// Whether the composer labels these words as two different agents.
    pub conflicting: bool,
}

/// What the gate reads besides the claim: the source context, the offered
/// entities, and whether a name is spelled where a pro-form may take it from.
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
///   `Members([Agent(Creator), Agent(Audience)])`.
/// - Ticket "it leaks", known `e2` (payments-api) → `Known(payments-api)`.
/// - Court record "the defendant", particular, name `defendant` →
///   `Named(Particular)`.
/// - Lab note "Neria Lopez", named, no declared identity →
///   `Named(Particular)`.
/// - Retail chat "customers love it", generic → `Generic`.
/// - Clinical note "she was discharged", pro_form, known, no key and no
///   spelled name → `Err(NoReferent)`.
pub fn place<'a>(
    claim: &RoleClaim<'_>,
    context: &PlacementContext<'a, '_>,
) -> Result<Placement<'a>, Unplaced> {
    if claim.reference.is_deictic() {
        return place_agent(claim, context);
    }
    let cited = claim
        .known
        .filter(|_| claim.quoted)
        .and_then(|key| context.known.cited(key));
    let identity = match (claim.identity, stated(claim, cited.is_some())) {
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
            let name = claim.name.ok_or(Unplaced::NoReferent)?;
            if claim.reference == Reference::ProForm && !(context.names_antecedent)(name) {
                return Err(Unplaced::NoReferent);
            }
            Ok(Placement::Named(identity.identity()))
        }
    }
}

/// The identity a non-deictic role already states, if it fixes one: a cited
/// offered entity is that known individual; a proper name, or a name given a
/// kind and spelled as the role's own words, is one particular individual.
/// A pro-form, a description and a plural state none: whatever name the
/// composer gives them, only its declaration says which individual is meant.
fn stated(claim: &RoleClaim<'_>, cited: bool) -> Option<WireIdentity> {
    if cited {
        return Some(WireIdentity::Known);
    }
    let name = claim.name?;
    let name_literal =
        claim.reference != Reference::ProForm && claim.kinded && name == claim.words.trim();
    (claim.reference == Reference::Named || name_literal).then_some(WireIdentity::Particular)
}

/// A deictic role: the agent its label names. A group the speaker speaks
/// for is the declared organization when the source declares one, else the
/// speaker with every member the composer adds.
fn place_agent<'a>(
    claim: &RoleClaim<'_>,
    context: &PlacementContext<'a, '_>,
) -> Result<Placement<'a>, Unplaced> {
    if claim.conflicting {
        return Err(Unplaced::NoAgent);
    }
    let agent = |reference: Reference| match reference.resolve(context.source, context.fact) {
        Resolution::Agent(agent) => Ok(agent),
        Resolution::Unresolved | Resolution::Mentioned => Err(Unplaced::NoAgent),
    };
    if claim.reference != Reference::SpeakerGroup {
        return agent(claim.reference).map(Placement::Agent);
    }
    if let Ok(organization) = agent(Reference::SpeakerGroup) {
        return Ok(Placement::Agent(organization));
    }
    let speaker = Member::Agent(agent(Reference::Speaker)?);
    let mut group = vec![speaker];
    for member in members(claim.members, context)? {
        if !group.contains(&member) {
            group.push(member);
        }
    }
    Ok(Placement::Members(group))
}

/// Each member the composer lists, in order and once.
fn members<'a>(
    listed: &[Box<str>],
    context: &PlacementContext<'a, '_>,
) -> Result<Vec<Member<'a>>, Unplaced> {
    let mut placed = Vec::with_capacity(listed.len());
    for key in listed {
        let member = match key.trim() {
            // protocol-token: compose member keys for agents of the utterance
            "speaker" => Reference::Speaker,
            "addressee" => Reference::Addressee,
            key => {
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
