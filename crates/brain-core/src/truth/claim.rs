//! What a claim records about its own truth status: provenance, polarity,
//! the channel that wrote it, and which stored state it is in.
//!
//! These are the fields a statement carries and the resolution ladder reads.
//! The ladder itself is in [`super::ladder`].

use serde::{Deserialize, Serialize};

use crate::nodes::statement::SubjectRef;

/// Provenance of a claim, ordered. A higher tier wins outright among claims
/// competing for one value: the values of a single-valued cell, or one object
/// named twice in any cell. Claims naming different objects of a multi-valued
/// cell coexist whatever their tiers.
///
/// A writer may lower its own tier, never raise it, so the ceiling is computed
/// from the credential rather than accepted from the caller. A derived claim
/// takes the minimum over its evidence, which is what stops a poisoned input
/// laundering itself upward through extraction, consolidation or abstraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TrustTier {
    /// The application marked the content as third-party.
    Reported = 0,
    /// Captured from an interaction. A delegated write is observed by
    /// construction: a channel that recorded what was said has not vouched for
    /// it.
    Observed = 1,
    /// A first-party key asserted it explicitly.
    Asserted = 2,
    /// Written into the namespace knowledge base by a curator.
    Curated = 3,
}

impl TrustTier {
    /// The tier a write actually gets: a writer may lower its declaration,
    /// never raise it above what its credential allows.
    #[must_use]
    pub fn computed(ceiling: Self, declared: Self) -> Self {
        if declared < ceiling {
            declared
        } else {
            ceiling
        }
    }

    /// The tier of a claim derived from evidence: the minimum over every piece,
    /// so trust never rises through a derivation.
    #[must_use]
    pub fn derived<I: IntoIterator<Item = Self>>(evidence: I) -> Option<Self> {
        evidence.into_iter().min()
    }
}

/// Whether a claim affirms its object or denies it.
///
/// Stored, never inferred from the text: deriving "not" from a word list fails
/// on the first paraphrase. The same `(subject, predicate, object)` asserted
/// with opposite polarity is a contradiction whatever the predicate's
/// cardinality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Polarity {
    Affirmed,
    Denied,
}

impl Polarity {
    #[must_use]
    pub const fn is_denied(self) -> bool {
        matches!(self, Self::Denied)
    }
}

/// Whether a claim states what holds, what an agent has committed to bring
/// about, or only a modal account of it: what is possible, expected, wanted,
/// advised or counterfactual. A fact the source asks about files no claim.
///
/// - "I integrated the login module" → `Actual`.
/// - "I'm trying to integrate the login module" → `Intended`.
/// - Clinical note "Consider starting metformin" → `Recommended`.
///
/// An actual claim and a commitment never decide each other: an intent does
/// not affirm the act, and a denial of the act does not deny the intent. A
/// modal claim decides nothing: it is evidence of what was said, never support
/// for the fact it names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClaimModality {
    Actual,
    Intended,
    Scheduled,
    Required,
    Permitted,
    Possible,
    Expected,
    Desired,
    Counterfactual,
    Recommended,
}

impl ClaimModality {
    /// The modality of a claim filed from a fact of `modality`; `None` for a
    /// fact the source asks about, which files no claim.
    #[must_use]
    pub const fn of(modality: crate::nodes::Modality) -> Option<Self> {
        use crate::nodes::Modality;
        Some(match modality {
            Modality::Actual => Self::Actual,
            Modality::Intended => Self::Intended,
            Modality::Scheduled => Self::Scheduled,
            Modality::Required => Self::Required,
            Modality::Permitted => Self::Permitted,
            Modality::Possible => Self::Possible,
            Modality::Expected => Self::Expected,
            Modality::Desired => Self::Desired,
            Modality::Counterfactual => Self::Counterfactual,
            Modality::Recommended => Self::Recommended,
            Modality::Asked => return None,
        })
    }

    /// Whether the source asserts the claim: what holds or a commitment. Only
    /// an asserted claim supports a fact, a premise or a facet member; a modal
    /// one is evidence of what was said.
    #[must_use]
    pub const fn is_asserted(self) -> bool {
        matches!(
            self,
            Self::Actual | Self::Intended | Self::Scheduled | Self::Required | Self::Permitted
        )
    }

    /// Whether the claim states what holds rather than a commitment.
    #[must_use]
    pub const fn is_actual(self) -> bool {
        matches!(self, Self::Actual)
    }

    /// Whether the claim states what an agent means to bring about and has
    /// not: an intent or an arrangement. A duty or a permission is a norm in
    /// force, not a pending act.
    #[must_use]
    pub const fn is_pending(self) -> bool {
        matches!(self, Self::Intended | Self::Scheduled)
    }
}

/// The channel a claim was written through.
///
/// `acts_as` names the subject a delegated write was made on behalf of. A claim
/// written through a subject's own channel is never defeated silently by a tier
/// comparison: the party holding ground truth can always force a visible
/// contest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WriterChannel {
    /// Stable identifier of the full writer, including any delegated subject.
    pub key_id: u64,
    /// The writing credential without its delegated subject.
    pub source_group_id: u64,
    /// The subject this channel is delegated for, when the write was delegated.
    pub acts_as: Option<SubjectRef>,
}

impl WriterChannel {
    #[must_use]
    pub const fn first_party(key_id: u64) -> Self {
        Self {
            key_id,
            source_group_id: key_id,
            acts_as: None,
        }
    }

    #[must_use]
    pub const fn delegated(source_group_id: u64, key_id: u64, subject: SubjectRef) -> Self {
        Self {
            key_id,
            source_group_id,
            acts_as: Some(subject),
        }
    }

    /// Whether this channel is the given subject's own delegated channel.
    #[must_use]
    pub fn is_own_channel_for(&self, subject: &SubjectRef) -> bool {
        self.acts_as.as_ref() == Some(subject)
    }

    /// The full writer identity used to distinguish an update from a contest.
    #[must_use]
    pub const fn identity(&self) -> WriterIdentity {
        WriterIdentity(self.key_id)
    }

    /// The credential whose agreement counts once for each cited memory.
    #[must_use]
    pub const fn source_group(&self) -> SourceGroup {
        SourceGroup(self.source_group_id)
    }
}

/// The full writer of a claim: the writing credential and the subject it acts for.
///
/// The resolution ladder uses this identity to distinguish one writer
/// correcting itself from a contest between writers. Two end users under one
/// service principal are different writers. Independent corroboration is
/// measured by [`SourceGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WriterIdentity(u64);

impl WriterIdentity {
    /// Rebuild an identity from a stored or transported key id.
    ///
    /// The decode path, for a row or a WAL record that persisted the value a
    /// channel yielded. A live write takes its identity from its channel
    /// ([`WriterChannel::identity`]) and never assembles one from a number.
    #[must_use]
    pub const fn from_key_id(key_id: u64) -> Self {
        Self(key_id)
    }

    /// The stable key id, for storage and transport only.
    #[must_use]
    pub const fn key_id(self) -> u64 {
        self.0
    }
}

/// The unit of independent corroboration: the writing credential without the
/// subject it acts for. One credential cannot present itself as many sources
/// by varying its delegated subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceGroup(u64);

impl SourceGroup {
    /// Rebuild a source group from a stored or transported group id.
    /// Live writes take their group from [`WriterChannel::source_group`].
    #[must_use]
    pub const fn from_group_id(group_id: u64) -> Self {
        Self(group_id)
    }

    /// The stable group id, for storage and transport only.
    #[must_use]
    pub const fn group_id(self) -> u64 {
        self.0
    }
}

/// The one stored state a claim is in.
///
/// Time eligibility is **not** a state and is never stored: a lapsed lease and
/// a future plan are both `Current` rows that a read declines to report,
/// computed from the validity window on every read. No worker reads
/// `valid_to` for expiry and none may be added — a stored eligibility column
/// would be a second answer to a question the read already answers, and a
/// missed job could then make a cell report a value that has lapsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Currency {
    /// Believed, and the only state a read reports a value from.
    Current,
    /// Another claim in the cell displaced it. Kept, because the record axis
    /// answers what was believed when.
    Superseded,
    /// The predicate's value is disputed and no claim in the cell is current.
    /// A read returns every contesting claim marked as such.
    Contested,
    /// A derived claim whose evidence set changed since it was derived — a
    /// member was forgotten or superseded — so it is not current and is pending
    /// re-derivation.
    Stale,
    /// A claim whose evidence is all gone. Not current, not deleted, revivable.
    /// Separate from `Stale` because a 49-of-50 abstraction is neither current
    /// nor unsupported.
    Unsupported,
    /// Withdrawn by an explicit operation naming it.
    Retracted,
    /// Declared never to have been true, rather than to have stopped being
    /// true. A world-time read excludes the interval instead of reporting it,
    /// and the supersession this claim caused is reverted — a claim it displaced
    /// was truncated by an interval that never existed.
    Voided,
}

impl Currency {
    /// Whether a read may report a value from this state. Only `Current` may,
    /// and a caller must still check the validity window.
    #[must_use]
    pub const fn reportable(self) -> bool {
        matches!(self, Self::Current)
    }

    /// Whether this state was reached because evidence changed, rather than
    /// because another claim or an operation displaced it.
    #[must_use]
    pub const fn is_evidence_state(self) -> bool {
        matches!(self, Self::Stale | Self::Unsupported)
    }

    /// Whether this state was reached by declaring the claim never true, rather
    /// than by it ceasing to be true. The two ends are different claims about
    /// the world and a read reports them differently.
    #[must_use]
    pub const fn is_void(self) -> bool {
        matches!(self, Self::Voided)
    }

    /// Resolve two states that could both apply to one claim.
    ///
    /// The evidence states lose: a claim that was already displaced stays
    /// displaced, because `Unsupported` exists to say that a claim which *was*
    /// current no longer has grounds.
    #[must_use]
    pub fn precedence(self, other: Self) -> Self {
        match (self.is_evidence_state(), other.is_evidence_state()) {
            (true, false) => other,
            (false, true) => self,
            _ => self,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::EntityId;

    fn subj(n: u8) -> SubjectRef {
        SubjectRef::Entity(EntityId::from_bytes([n; 16]))
    }

    /// A writer may lower its declared tier below its ceiling.
    #[test]
    fn a_writer_may_lower_its_own_tier() {
        assert_eq!(
            TrustTier::computed(TrustTier::Asserted, TrustTier::Reported),
            TrustTier::Reported
        );
    }

    /// Raising is the attack, so the ceiling is computed and not accepted.
    #[test]
    fn a_writer_cannot_raise_its_tier_above_its_ceiling() {
        assert_eq!(
            TrustTier::computed(TrustTier::Observed, TrustTier::Curated),
            TrustTier::Observed,
            "a declaration above the ceiling must be clamped, not honoured"
        );
    }

    /// A derived claim takes the minimum, so a poisoned input cannot launder
    /// itself upward through extraction, consolidation or abstraction.
    #[test]
    fn a_derived_claim_takes_the_minimum_of_its_evidence() {
        let t = TrustTier::derived([TrustTier::Curated, TrustTier::Reported, TrustTier::Asserted]);
        assert_eq!(t, Some(TrustTier::Reported));
    }

    #[test]
    fn a_derived_claim_with_no_evidence_has_no_tier() {
        assert_eq!(TrustTier::derived(std::iter::empty()), None);
    }

    /// Only `Current` may supply a value to a read.
    #[test]
    fn no_state_but_current_is_reportable() {
        for c in [
            Currency::Superseded,
            Currency::Contested,
            Currency::Stale,
            Currency::Unsupported,
            Currency::Retracted,
        ] {
            assert!(!c.reportable(), "{c:?} must not supply a value");
        }
        assert!(Currency::Current.reportable());
    }

    /// A claim already displaced stays displaced when its evidence then goes:
    /// `Unsupported` exists to say a claim that *was* current lost its grounds.
    #[test]
    fn an_evidence_state_loses_to_a_displacement() {
        assert_eq!(
            Currency::Superseded.precedence(Currency::Unsupported),
            Currency::Superseded
        );
        assert_eq!(
            Currency::Unsupported.precedence(Currency::Superseded),
            Currency::Superseded
        );
    }

    /// `Stale` and `Unsupported` are distinct: a 49-of-50 abstraction is
    /// neither current nor unsupported, and conflating them is what let a
    /// generated claim keep answering after a deletion.
    #[test]
    fn stale_and_unsupported_are_separate_states() {
        assert_ne!(Currency::Stale, Currency::Unsupported);
        assert!(Currency::Stale.is_evidence_state());
        assert!(Currency::Unsupported.is_evidence_state());
        assert!(!Currency::Superseded.is_evidence_state());
    }

    /// "Was never true" and "stopped being true" are different claims about the
    /// world, so they are different states — naming a void a retraction would
    /// make a read report an interval that never happened as one that ended.
    #[test]
    fn a_void_is_not_a_retraction() {
        assert_ne!(Currency::Voided, Currency::Retracted);
        assert!(Currency::Voided.is_void());
        assert!(!Currency::Retracted.is_void());
        assert!(!Currency::Voided.reportable());
        assert!(!Currency::Voided.is_evidence_state());
    }

    #[test]
    fn a_delegated_channel_is_own_only_for_its_own_subject() {
        let (a, b) = (subj(1), subj(2));
        let w = WriterChannel::delegated(7, 8, a);
        assert!(w.is_own_channel_for(&a));
        assert!(!w.is_own_channel_for(&b));
    }

    #[test]
    fn a_first_party_channel_is_its_own_source_group() {
        let w = WriterChannel::first_party(7);
        assert_eq!(w.identity().key_id(), w.source_group().group_id());
    }

    #[test]
    fn two_delegated_writers_share_the_credentials_source_group() {
        let alice = WriterChannel::delegated(7, 70, subj(1));
        let bob = WriterChannel::delegated(7, 71, subj(2));
        assert_ne!(alice.identity(), bob.identity());
        assert_eq!(alice.source_group(), bob.source_group());
    }

    #[test]
    fn a_first_party_channel_is_nobodys_own_channel() {
        let w = WriterChannel::first_party(7);
        assert!(!w.is_own_channel_for(&subj(1)));
    }
}
