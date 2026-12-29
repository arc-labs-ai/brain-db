//! What a referring role says its referent is called and what kind of thing
//! it is, canonicalized before the role reaches the placement gate.
//!
//! A role's name and its description are separate claims: the name is what
//! the referent is called (a proper name, a nickname, a codename, an
//! identifier, initials) and is the only text that can identify it; the
//! description is what kind of thing or which role it is, and identifies
//! nothing on its own.
//!
//! The composer is an untrusted producer. Its designation is canonicalized
//! whenever the canonical form follows from the input alone, and refused
//! only when the role has no cited words to designate by. A given field the
//! canonical form does not keep (blank, spelled nowhere it may be cited
//! from, or one the role's label does not carry) is dropped and noted; a
//! field the label requires and the composer omits is supplied from the
//! role's own cited words. Canonicalizing a canonical designation changes
//! nothing.
//!
//! Every reference label fixes which of the two the role keeps and where
//! they are cited from:
//!
//! - an agent of the utterance (speaker, addressee, reader, narrator) is
//!   decided by its label alone and keeps neither;
//! - a speaker group keeps no name, and keeps a description the memory text
//!   spells as what kind of group it is ("team", "family", "ward");
//! - a proper name keeps its name, else is named by its own words, and may
//!   keep a description, each spelled in the memory, its preceding turns or
//!   its source; with neither a name nor words to cite it is designated by
//!   its description alone;
//! - a description keeps no name and keeps its description, else is
//!   described by its own words, the memory text's own words; a description
//!   declared generic means no individual and needs none;
//! - a pro-form designates by the referent it stands for: that referent's
//!   name, or its description when it has no name, either of which may be
//!   spelled in the memory, its preceding turns or its source.

use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use brain_core::nodes::assertion_derivation::DesignationFailure;

use super::super::deixis::Reference;
use super::WireIdentity;

/// Where words a role gives are spelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Spelling {
    /// In the memory text.
    Memory,
    /// Only in the memory's preceding turns or the names of its source
    /// agents.
    Context,
    /// Nowhere a role may cite them from.
    Nowhere,
}

/// What a non-deictic role's words designate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mention<'a> {
    /// A proper name: the referent is identified by its name; its
    /// description, when given, says what kind of thing it is.
    Named {
        name: &'a str,
        description: Option<&'a str>,
    },
    /// A description of one or several individuals, the memory text's own
    /// words, which identifies none of them.
    Described { description: &'a str },
    /// A description declared generic: a kind, a generic or an indefinite
    /// mention, which means no individual.
    Kind,
    /// Words standing in for a referent named or described elsewhere,
    /// designated by that referent's name or description when the composer
    /// gives one.
    ProForm {
        antecedent: Option<&'a str>,
        description: Option<&'a str>,
    },
}

/// How a role's words designate its referent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Form<'a> {
    /// An agent of the utterance, which the source context resolves.
    Agent(Reference),
    /// A group the speaker belongs to and speaks for, described by the
    /// memory's own words when the composer cites some.
    Group { description: Option<&'a str> },
    /// A referent the memory mentions.
    Mention(Mention<'a>),
}

/// A referring role's reference label, declared identity, name and
/// description, every combination of which a placement can act on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Designation<'a> {
    identity: Option<WireIdentity>,
    form: Form<'a>,
    ignored: bool,
}

/// What the composer gives for one referring role, before validation.
#[derive(Clone, Copy, Debug)]
pub struct WireDesignation<'a> {
    pub reference: Reference,
    /// The role's own words, as quoted or given as its value.
    pub words: &'a str,
    pub identity: Option<WireIdentity>,
    pub name: Option<&'a str>,
    pub description: Option<&'a str>,
}

impl<'a> Designation<'a> {
    /// Canonicalizes what the composer gives for one role. `spell` says
    /// where words are spelled: in the memory text, only in its preceding
    /// turns or its source agents' names, or nowhere.
    ///
    /// - Ops log "the solid-state cell for the Aria drone", role quoting
    ///   "the Aria drone", named, name `Aria`, description `drone` →
    ///   `Named { Aria, Some(drone) }`.
    /// - Chat turn "Imre signed it" after a turn naming "Dr. Imre Hal", named
    ///   `Imre Hal` → `Named { Imre Hal, None }`.
    /// - Clinical note "the attending physician signed", described,
    ///   description `attending physician` → `Described`.
    /// - Retail chat "customers love it", described, generic, no description
    ///   → `Kind`.
    /// - Legal filing "Ilse Varga, the trustee", role quoting `Ilse Varga`,
    ///   named, no name, description `trustee` → `Named { Ilse Varga,
    ///   Some(trustee) }`, named by its own words.
    /// - Warehouse log "the north dock flooded", role quoting "the north
    ///   dock", described, name `Dock 4`, description `north dock` →
    ///   `Described { north dock }`, the name dropped and noted.
    /// - Chat "I moved", speaker, name `Velk` → `Agent(Speaker)`, the name
    ///   dropped and noted.
    /// - Clinical handover "our ward is short-staffed", speaker group,
    ///   description `ward` → `Group { Some(ward) }`.
    /// - Chat "Priya called", role quoting `Priya`, named `Priya Raman`
    ///   spelled nowhere → `Named { Priya, None }`, the name dropped and
    ///   noted.
    ///
    /// # Errors
    ///
    /// [`DesignationFailure::Uncited`] when the role designates an
    /// individual and has no cited words to designate it by: neither the
    /// field its label requires nor its own words are spelled where they may
    /// be cited from.
    pub fn decode(
        wire: WireDesignation<'a>,
        spell: &dyn Fn(&str) -> Spelling,
    ) -> Result<Self, DesignationFailure> {
        // Words kept only when non-blank and spelled where they may be cited
        // from: the memory text alone for a role's own description, also the
        // preceding turns or the source for a name or for the description of
        // a referent a pro-form stands for.
        let usable = |field: Option<&'a str>, beyond_memory: bool| {
            field.map(str::trim).filter(|words| {
                !words.is_empty()
                    && match spell(words) {
                        Spelling::Memory => true,
                        Spelling::Context => beyond_memory,
                        Spelling::Nowhere => false,
                    }
            })
        };
        let own = |beyond_memory: bool| usable(Some(wire.words), beyond_memory);
        // A description, the memory text's own words, else the role's own
        // words; a kind designates no individual and needs neither.
        let describe = || {
            let given = usable(wire.description, false);
            if wire.identity == Some(WireIdentity::Generic) {
                return Ok((Form::Mention(Mention::Kind), None, given));
            }
            let description = given
                .or_else(|| own(false))
                .ok_or(DesignationFailure::Uncited)?;
            Ok((
                Form::Mention(Mention::Described { description }),
                None,
                given,
            ))
        };
        // Each form, with the given name and description it keeps.
        let (form, kept_name, kept_description) = match wire.reference {
            Reference::Speaker | Reference::Addressee | Reference::Reader | Reference::Narrator => {
                (Form::Agent(wire.reference), None, None)
            }
            Reference::SpeakerGroup => {
                let description = group_description(wire.description, spell);
                (Form::Group { description }, None, description)
            }
            Reference::Named => {
                let given = usable(wire.name, true);
                match given.or_else(|| own(true)) {
                    Some(name) => {
                        let description = usable(wire.description, true);
                        (
                            Form::Mention(Mention::Named { name, description }),
                            given,
                            description,
                        )
                    }
                    // A referent with no name to cite is designated as a
                    // description.
                    None => describe()?,
                }
            }
            Reference::Described => describe()?,
            Reference::ProForm => {
                // The antecedent may be spelled outside the memory text; the
                // gate checks where.
                let antecedent = wire.name.map(str::trim).filter(|name| !name.is_empty());
                let description = usable(wire.description, true);
                (
                    Form::Mention(Mention::ProForm {
                        antecedent,
                        description,
                    }),
                    antecedent,
                    description,
                )
            }
        };
        Ok(Self {
            identity: wire.identity,
            form,
            ignored: (wire.name.is_some() && kept_name.is_none())
                || (wire.description.is_some() && kept_description.is_none()),
        })
    }

    /// The identity the composer declares, if any.
    #[must_use]
    pub const fn identity(&self) -> Option<WireIdentity> {
        self.identity
    }

    /// How the role's words designate its referent.
    #[must_use]
    pub const fn form(&self) -> Form<'a> {
        self.form
    }

    /// Whether canonicalization dropped a name or a description the
    /// composer gave: a blank one, one spelled nowhere it may be cited from,
    /// or one the role's label does not keep.
    #[must_use]
    pub const fn ignored(&self) -> bool {
        self.ignored
    }
}

/// The description of a speaker group the composer gives, trimmed, when the
/// memory text itself spells it and it fits a stored description. Any other
/// description, blank, uncited, overlong or holding control characters, is a
/// harmless extra and is ignored, never refusing the words.
///
/// - Clinical handover "our ward is short", ` ward ` → `Some(ward)`.
/// - Chat "T told us", `friends` → `None`.
pub fn group_description<'a>(
    given: Option<&'a str>,
    spell: &dyn Fn(&str) -> Spelling,
) -> Option<&'a str> {
    given.map(str::trim).filter(|words| {
        !words.is_empty()
            && words.len() <= MAX_SLOT_SPAN_BYTES
            && !words.chars().any(char::is_control)
            && spell(words) == Spelling::Memory
    })
}

#[cfg(test)]
#[path = "designation_tests.rs"]
mod tests;
