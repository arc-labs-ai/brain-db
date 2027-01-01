//! Structured recall evidence: the claims a hit evidences and the sets a
//! frame aggregates per holder.
//!
//! A hit's lists are capped, and the decoder refuses a frame that exceeds a
//! cap. A set's members and occurrences are bounded by the response's byte
//! budget instead: a server lists them while they fit and marks the rest
//! truncated, and the decoder checks that each count covers what is listed.
//! The protocol's frame size bounds what any decoder buffers.

use std::fmt;
use std::marker::PhantomData;
use std::ops::Deref;

use brain_core::nodes::{Modality, Polarity};
use brain_core::StatedTime;
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::ops::assertion_read::{ModalityCodec, PolarityCodec};
use crate::{WireMemoryId, WireUuid};

/// Most claims one recalled memory carries.
pub const MAX_HIT_CLAIMS: usize = 6;
/// Most citing memories a claim lists; `ClaimSources::count` keeps the rest.
pub const MAX_LISTED_CLAIM_SOURCES: usize = 3;
/// Most entity classes an entity value carries.
pub const MAX_VALUE_CLASSES: usize = 2;
/// Longest occurrence quote, in UTF-8 bytes.
pub const MAX_OCCURRENCE_QUOTE_BYTES: usize = 160;

/// Why a recall evidence value was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EvidenceBoundError {
    #[error("{count} items exceed the cap of {limit}")]
    TooMany { limit: usize, count: usize },
    #[error("a {bytes}-byte quote exceeds {MAX_OCCURRENCE_QUOTE_BYTES} bytes")]
    QuoteTooLong { bytes: usize },
    #[error("{listed} listed sources do not match a count of {count}")]
    SourcesMismatch { count: u32, listed: usize },
    #[error("a set total of {total} disagrees with {members} members (truncated: {truncated})")]
    SetTotal {
        total: u32,
        members: usize,
        truncated: bool,
    },
    #[error("an occurrence total of {total} is below the {listed} occurrences listed")]
    OccurrenceTotal { total: u32, listed: usize },
    #[error("a set member's quote must come from one of its listed occurrences")]
    QuoteSource,
    #[error("a path's completion disagrees with its edges, answer, score or order")]
    PathShape,
}

/// A list of at most `N` items. Decoding refuses the `N + 1`th item without
/// buffering further.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capped<T, const N: usize>(Vec<T>);

impl<T, const N: usize> Capped<T, N> {
    /// The list, refused when it holds more than `N` items.
    pub fn new(items: Vec<T>) -> Result<Self, EvidenceBoundError> {
        if items.len() > N {
            return Err(EvidenceBoundError::TooMany {
                limit: N,
                count: items.len(),
            });
        }
        Ok(Self(items))
    }

    /// The first `N` items of `items`; the rest are dropped.
    pub fn first_of(items: impl IntoIterator<Item = T>) -> Self {
        Self(items.into_iter().take(N).collect())
    }

    /// Appends `item`, or hands it back when the list is full.
    pub fn try_push(&mut self, item: T) -> Result<(), T> {
        if self.0.len() == N {
            return Err(item);
        }
        self.0.push(item);
        Ok(())
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

impl<T, const N: usize> Default for Capped<T, N> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T, const N: usize> Deref for Capped<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a Capped<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<T, const N: usize> IntoIterator for Capped<T, N> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<T: Serialize, const N: usize> Serialize for Capped<T, N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(&self.0)
    }
}

impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for Capped<T, N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CappedVisitor<T, const N: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for CappedVisitor<T, N> {
            type Value = Capped<T, N>;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                write!(formatter, "a list of at most {N} items")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(N));
                while let Some(item) = seq.next_element()? {
                    if items.len() == N {
                        return Err(de::Error::invalid_length(N + 1, &self));
                    }
                    items.push(item);
                }
                Ok(Capped(items))
            }
        }

        deserializer.deserialize_seq(CappedVisitor::<T, N>(PhantomData))
    }
}

/// The claims one recalled memory carries.
pub type HitClaims = Capped<HitClaim, MAX_HIT_CLAIMS>;

/// An entity a claim or set names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityRefWire {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: WireUuid,
    /// The entity's canonical name; `None` when it is unnamed.
    pub name: Option<String>,
    /// The entity's open, coarse kind (`person`, `place`, `thing`, or a user
    /// label); `None` when no labelled evidence created it.
    pub kind: Option<String>,
}

/// One claim a recalled memory evidences, attributed to its holder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HitClaim {
    /// The entity the claim is about or that holds the value; `None` when the
    /// subject is not a resolved entity.
    pub holder: Option<EntityRefWire>,
    /// The subject as the citing memory spells it.
    pub subject_text: String,
    pub relation: ClaimRelationWire,
    pub value: ClaimValueWire,
    /// Whether the source affirms the claim or denies it.
    #[serde(with = "PolarityCodec")]
    pub polarity: Polarity,
    /// Whether the claim is actual or qualified (intended, possible, ...).
    #[serde(with = "ModalityCodec")]
    pub modality: Modality,
    pub kind: ClaimKindWire,
    /// Exact authored event time.
    pub event_at_unix_nanos: Option<u64>,
    /// Time and precision of the source assertions that support this claim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assertion_times:
        Option<Capped<crate::ops::statement::CitedAssertionTime, MAX_LISTED_CLAIM_SOURCES>>,
    pub currency: ClaimCurrencyWire,
    pub sources: ClaimSources,
}

/// The relation a claim states.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimRelationWire {
    /// The relation's display label.
    pub label: String,
    pub class: RelationClassWire,
}

/// What kind of relation a claim states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationClassWire {
    /// The holder has, owns or keeps the value.
    Holding,
    /// A property of the holder, with one value at a time or many.
    Property(PropertyCardinalityWire),
    /// A coined predicate sense.
    Sense,
    /// A predicate the space's schema declares.
    Declared,
}

/// How many current values a property holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropertyCardinalityWire {
    One,
    Many,
}

/// The value a claim states.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ClaimValueWire {
    /// A resolved entity and its classes (`dog`, `tournament`).
    Entity {
        entity: EntityRefWire,
        classes: Capped<String, MAX_VALUE_CLASSES>,
    },
    /// Text the claim states as written.
    Literal { text: String },
    /// An exact decimal amount, or the range `value..=high`, in `unit`.
    Quantity {
        value: String,
        high: Option<String>,
        unit: Option<String>,
    },
    /// A stated time in its ISO 8601 / EDTF form.
    Time { stated: StatedTime },
}

/// Whether a claim reports an event or a state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimKindWire {
    Event,
    State,
}

/// Whether a claim is in force when the recall runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimCurrencyWire {
    Current,
    /// Its validity window closed.
    Ended,
    /// A later claim in its cell displaced it.
    Superseded,
    /// Its cell is disputed and no claim in it is current.
    Contested,
}

/// One memory that cites a claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimSourceWire {
    pub memory_id: WireMemoryId,
    pub session_ordinal: Option<u64>,
}

/// How many memories cite a claim, with the first of them listed.
///
/// Lists exactly `min(count, MAX_LISTED_CLAIM_SOURCES)` sources.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "ClaimSourcesFields", into = "ClaimSourcesFields")]
pub struct ClaimSources {
    count: u32,
    first: Capped<ClaimSourceWire, MAX_LISTED_CLAIM_SOURCES>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClaimSourcesFields {
    count: u32,
    first: Capped<ClaimSourceWire, MAX_LISTED_CLAIM_SOURCES>,
}

impl ClaimSources {
    /// `count` citing memories, the first of which are `first`.
    pub fn new(
        count: u32,
        first: Capped<ClaimSourceWire, MAX_LISTED_CLAIM_SOURCES>,
    ) -> Result<Self, EvidenceBoundError> {
        let expected = usize::try_from(count).map_or(MAX_LISTED_CLAIM_SOURCES, |count| {
            count.min(MAX_LISTED_CLAIM_SOURCES)
        });
        if first.len() != expected {
            return Err(EvidenceBoundError::SourcesMismatch {
                count,
                listed: first.len(),
            });
        }
        Ok(Self { count, first })
    }

    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }

    #[must_use]
    pub fn first(&self) -> &[ClaimSourceWire] {
        &self.first
    }
}

impl TryFrom<ClaimSourcesFields> for ClaimSources {
    type Error = EvidenceBoundError;

    fn try_from(fields: ClaimSourcesFields) -> Result<Self, Self::Error> {
        Self::new(fields.count, fields.first)
    }
}

impl From<ClaimSources> for ClaimSourcesFields {
    fn from(sources: ClaimSources) -> Self {
        Self {
            count: sources.count,
            first: sources.first,
        }
    }
}

/// Why a set lists fewer members, or a member fewer occurrences, than it has.
/// A deadline outranks the budget: a set the deadline shortened says so
/// whatever the budget then cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetTruncationWire {
    /// The response's byte budget was spent; `total` is exact.
    Budget,
    /// The request deadline stopped the read; `total` is a lower bound.
    Deadline,
}

/// A set: the members one holder has under the spans its cue bound.
///
/// Members satisfy every span not marked `relaxed`. `total` counts every
/// member found; an untruncated set lists all of them, a truncated one lists
/// fewer and says why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SetViewFields", into = "SetViewFields")]
pub struct SetView {
    holder: EntityRefWire,
    spans: Vec<SetSpanWire>,
    members: Vec<SetMemberWire>,
    total: u32,
    truncation: Option<SetTruncationWire>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SetViewFields {
    holder: EntityRefWire,
    spans: Vec<SetSpanWire>,
    members: Vec<SetMemberWire>,
    total: u32,
    truncation: Option<SetTruncationWire>,
}

impl SetView {
    /// Whether this set lists every member it counts, each with every
    /// occurrence it counts.
    fn lists_every_occurrence(&self) -> bool {
        u32::try_from(self.members.len()).ok() == Some(self.total)
            && self
                .members
                .iter()
                .all(|member| member.occurrences.len() == member.occurrence_total as usize)
    }

    /// A set of `holder` under `spans`, refused when `total` disagrees with
    /// the members listed.
    pub fn new(
        holder: EntityRefWire,
        spans: Vec<SetSpanWire>,
        members: Vec<SetMemberWire>,
        total: u32,
        truncation: Option<SetTruncationWire>,
    ) -> Result<Self, EvidenceBoundError> {
        let listed = u32::try_from(members.len()).unwrap_or(u32::MAX);
        let consistent = if truncation.is_some() {
            total >= listed
        } else {
            total == listed
        };
        if !consistent {
            return Err(EvidenceBoundError::SetTotal {
                total,
                members: members.len(),
                truncated: truncation.is_some(),
            });
        }
        Ok(Self {
            holder,
            spans,
            members,
            total,
            truncation,
        })
    }

    #[must_use]
    pub fn holder(&self) -> &EntityRefWire {
        &self.holder
    }

    /// Every span the cue bound for the holder, in cue order.
    #[must_use]
    pub fn spans(&self) -> &[SetSpanWire] {
        &self.spans
    }

    #[must_use]
    pub fn members(&self) -> &[SetMemberWire] {
        &self.members
    }

    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    #[must_use]
    pub const fn truncation(&self) -> Option<SetTruncationWire> {
        self.truncation
    }
}

impl TryFrom<SetViewFields> for SetView {
    type Error = EvidenceBoundError;

    fn try_from(fields: SetViewFields) -> Result<Self, Self::Error> {
        Self::new(
            fields.holder,
            fields.spans,
            fields.members,
            fields.total,
            fields.truncation,
        )
    }
}

impl From<SetView> for SetViewFields {
    fn from(view: SetView) -> Self {
        Self {
            holder: view.holder,
            spans: view.spans,
            members: view.members,
            total: view.total,
            truncation: view.truncation,
        }
    }
}

/// One cue span of a set: the ways its words bound, and whether the read
/// dropped it because no set satisfies it beside the others.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetSpanWire {
    pub readings: Vec<SetReadingWire>,
    pub relaxed: bool,
    /// The holder's occurrences under the span's readings; omitted for
    /// holdings and facts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occurrences: Option<SetOccurrencesWire>,
}

/// What the holder's occurrences under a span count: present for events the
/// holder took part in, absent for holdings and facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetOccurrencesWire {
    /// Distinct occurrences, each counted once however often it was told.
    pub occurrences: u32,
    /// Repeating happenings told under the span ("every morning"): when any
    /// is listed, the number of occurrences is open-ended.
    pub open_ended: u32,
    /// Occurrences only their telling keeps apart from an earlier one: told
    /// in another conversation window with no overlapping stated day, so
    /// each is possibly a restatement.
    pub possibly_restated: u32,
}

/// One way a span's words bound.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetReadingWire {
    /// The relation, class or holds label read.
    pub label: String,
    pub kind: SetReadingKindWire,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetReadingKindWire {
    /// The holder's claims under a relation, the holder as subject.
    Relation,
    /// The claims under a relation whose object is the holder; the members
    /// are their subjects.
    RelationOf,
    /// The holder's values of one entity class.
    Class,
    /// Everything the holder holds.
    Holds,
}

/// Which end of its claim a member holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemberRoleWire {
    /// The member is the claim's object, what the holder has.
    Object,
    /// The member is the claim's subject; the holder is its object.
    Subject,
}

/// Where a member's words can be read: the page hit that already shows a
/// memory telling it, or a quote of the first memory telling it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum MemberEvidenceWire {
    /// The zero-based rank of the page hit whose memory tells the member.
    Hit { rank: u32 },
    /// A quote of a memory telling the member, one of its listed
    /// occurrences.
    Quote {
        memory_id: WireMemoryId,
        text: OccurrenceQuote,
    },
}

/// One member of a set and where it occurred.
///
/// `occurrence_total` counts every occurrence the reader may see; the
/// occurrences listed are the earliest of them, as many as fit the budget.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SetMemberFields", into = "SetMemberFields")]
pub struct SetMemberWire {
    claim: HitClaim,
    role: MemberRoleWire,
    occurrences: Vec<SetOccurrenceWire>,
    occurrence_total: u32,
    evidence: MemberEvidenceWire,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SetMemberFields {
    claim: HitClaim,
    role: MemberRoleWire,
    occurrences: Vec<SetOccurrenceWire>,
    occurrence_total: u32,
    evidence: MemberEvidenceWire,
}

impl SetMemberWire {
    /// A member, refused when `occurrence_total` is below the occurrences
    /// listed or its quote cites a memory none of them is.
    pub fn new(
        claim: HitClaim,
        role: MemberRoleWire,
        occurrences: Vec<SetOccurrenceWire>,
        occurrence_total: u32,
        evidence: MemberEvidenceWire,
    ) -> Result<Self, EvidenceBoundError> {
        if (occurrence_total as usize) < occurrences.len() {
            return Err(EvidenceBoundError::OccurrenceTotal {
                total: occurrence_total,
                listed: occurrences.len(),
            });
        }
        if let MemberEvidenceWire::Quote { memory_id, .. } = &evidence {
            if !occurrences.iter().any(|o| o.memory_id == *memory_id) {
                return Err(EvidenceBoundError::QuoteSource);
            }
        }
        Ok(Self {
            claim,
            role,
            occurrences,
            occurrence_total,
            evidence,
        })
    }

    #[must_use]
    pub fn claim(&self) -> &HitClaim {
        &self.claim
    }

    #[must_use]
    pub const fn role(&self) -> MemberRoleWire {
        self.role
    }

    #[must_use]
    pub fn occurrences(&self) -> &[SetOccurrenceWire] {
        &self.occurrences
    }

    #[must_use]
    pub const fn occurrence_total(&self) -> u32 {
        self.occurrence_total
    }

    #[must_use]
    pub fn evidence(&self) -> &MemberEvidenceWire {
        &self.evidence
    }
}

impl SetMemberWire {
    /// This member with the longest prefix of its occurrences whose encoding
    /// fits `bytes` and still lists the occurrence its quote cites; `None`
    /// when not even the shortest such prefix fits.
    fn trimmed_within(&self, bytes: usize) -> Option<Self> {
        let least = match &self.evidence {
            MemberEvidenceWire::Quote { memory_id, .. } => {
                self.occurrences
                    .iter()
                    .position(|o| o.memory_id == *memory_id)?
                    + 1
            }
            MemberEvidenceWire::Hit { .. } => 1,
        };
        let with = |count: usize| Self {
            occurrences: self.occurrences[..count].to_vec(),
            ..self.clone()
        };
        if least > self.occurrences.len() || encoded_len(&with(least)) > bytes {
            return None;
        }
        // Encoded size grows with the prefix, so the longest fitting prefix
        // is found by bisection.
        let (mut fits, mut over) = (least, self.occurrences.len());
        while over - fits > 1 {
            let mid = fits + (over - fits) / 2;
            if encoded_len(&with(mid)) <= bytes {
                fits = mid;
            } else {
                over = mid;
            }
        }
        Some(with(fits))
    }
}

/// Encoded bytes a fitting has left.
struct ByteBudget(usize);

impl ByteBudget {
    fn take(&mut self, bytes: usize) -> bool {
        match self.0.checked_sub(bytes) {
            Some(rest) => {
                self.0 = rest;
                true
            }
            None => false,
        }
    }
}

/// Bytes a value encodes to on the wire, counted without buffering it.
#[must_use]
pub fn encoded_len<T: Serialize>(value: &T) -> usize {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    // Encoding into a counter fails only on a value serde cannot encode,
    // which no wire type is; such a value counts as unbounded.
    match ciborium::into_writer(value, &mut counter) {
        Ok(()) => counter.0,
        Err(_) => usize::MAX,
    }
}

/// Bytes a CBOR array header of `len` items takes (RFC 8949 §3.1: the length
/// fits the initial byte below 24, else follows it in 1, 2, 4 or 8 bytes).
const fn array_header(len: usize) -> usize {
    match len {
        0..=23 => 1,
        24..=0xff => 2,
        0x100..=0xffff => 3,
        0x1_0000..=0xffff_ffff => 5,
        _ => 9,
    }
}

impl TryFrom<SetMemberFields> for SetMemberWire {
    type Error = EvidenceBoundError;

    fn try_from(fields: SetMemberFields) -> Result<Self, Self::Error> {
        Self::new(
            fields.claim,
            fields.role,
            fields.occurrences,
            fields.occurrence_total,
            fields.evidence,
        )
    }
}

impl From<SetMemberWire> for SetMemberFields {
    fn from(member: SetMemberWire) -> Self {
        Self {
            claim: member.claim,
            role: member.role,
            occurrences: member.occurrences,
            occurrence_total: member.occurrence_total,
            evidence: member.evidence,
        }
    }
}

/// One occurrence of a set member: a citing memory on one day, or one
/// undated citing memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetOccurrenceWire {
    pub memory_id: WireMemoryId,
    pub session_ordinal: Option<u64>,
    /// The claim's event time, else when the citing memory happened as its
    /// source says (a zone-less calendar time read as UTC); `None` when
    /// neither is known.
    pub at_unix_nanos: Option<u64>,
}

/// The cited text of an occurrence, at most
/// [`MAX_OCCURRENCE_QUOTE_BYTES`] UTF-8 bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct OccurrenceQuote(String);

impl OccurrenceQuote {
    /// The quote, refused when it is too long.
    pub fn new(text: String) -> Result<Self, EvidenceBoundError> {
        if text.len() > MAX_OCCURRENCE_QUOTE_BYTES {
            return Err(EvidenceBoundError::QuoteTooLong { bytes: text.len() });
        }
        Ok(Self(text))
    }

    /// The longest prefix of `text` that fits, cut on a character boundary.
    #[must_use]
    pub fn clipped(text: &str) -> Self {
        Self(text[..text.floor_char_boundary(MAX_OCCURRENCE_QUOTE_BYTES)].to_owned())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for OccurrenceQuote {
    type Error = EvidenceBoundError;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        Self::new(text)
    }
}

impl From<OccurrenceQuote> for String {
    fn from(quote: OccurrenceQuote) -> Self {
        quote.0
    }
}

/// The sets a fitted listing does not hold in full, named by holder in the
/// order they were given: a set the budget dropped, or one listed short of
/// the members and occurrences it counts. Empty when every set is whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct SetsFit {
    short: Vec<[u8; 16]>,
}

impl SetsFit {
    /// The fit of `listed`, fitted from sets held by `given`, in order; the
    /// listing keeps a prefix of the sets given.
    fn of(given: &[[u8; 16]], listed: &[SetView]) -> Self {
        let cut = listed
            .iter()
            .filter(|set| set.truncation.is_some() || !set.lists_every_occurrence())
            .map(|set| set.holder.id);
        let dropped = given.iter().skip(listed.len()).copied();
        Self {
            short: cut.chain(dropped).collect(),
        }
    }

    /// Whether every set given is listed in full.
    #[must_use]
    pub fn is_whole(&self) -> bool {
        self.short.is_empty()
    }

    /// The holders of the sets not listed in full.
    #[must_use]
    pub fn short_holders(&self) -> &[[u8; 16]] {
        &self.short
    }
}

/// The sets of one recall frame, in plan order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Sets(Vec<SetView>);

impl Sets {
    #[must_use]
    pub fn new(sets: Vec<SetView>) -> Self {
        Self(sets)
    }

    /// `sets` as listed within `budget` encoded bytes: whole when they fit.
    ///
    /// A frame omits empty sets from the wire, so the empty listing costs no
    /// bytes and fits every budget, 0 included; it is what a budget too small
    /// for any set's reservation yields.
    ///
    /// Otherwise every set's holder, spans, total and a truncation mark are
    /// reserved first, in order, so
    /// each set kept keeps its total; a set whose reservation does not fit,
    /// and every later one, is dropped. Members then fill in order, each with
    /// its occurrences in order, while the encoded value stays within
    /// `budget`. The first member that does not fit whole ends the filling:
    /// it is kept with the longest prefix of its occurrences that fits and
    /// still holds the occurrence its quote cites, if any, and every set it
    /// or a later set lists short of its total says `budget` unless the
    /// deadline already shortened it.
    #[must_use]
    pub fn fitted(sets: Vec<SetView>, budget: usize) -> Self {
        let whole = Self(sets);
        if whole.is_empty() || encoded_len(&whole) <= budget {
            return whole;
        }
        let sets = whole.0;
        let mut left = ByteBudget(budget);
        if !left.take(array_header(sets.len())) {
            return Self::default();
        }
        let mut kept = Vec::with_capacity(sets.len());
        for set in sets {
            let skeleton = SetView {
                members: Vec::new(),
                truncation: Some(set.truncation.map_or(SetTruncationWire::Budget, |cut| {
                    cut.max(SetTruncationWire::Budget)
                })),
                ..set.clone()
            };
            let reserved =
                encoded_len(&skeleton) - array_header(0) + array_header(set.members.len());
            if !left.take(reserved) {
                break;
            }
            kept.push(set);
        }
        let mut spent = false;
        for set in &mut kept {
            let members = std::mem::take(&mut set.members);
            let mut listed = Vec::with_capacity(members.len());
            for member in members {
                if spent {
                    break;
                }
                if left.take(encoded_len(&member)) {
                    listed.push(member);
                    continue;
                }
                spent = true;
                if let Some(trimmed) = member.trimmed_within(left.0) {
                    left.take(encoded_len(&trimmed));
                    listed.push(trimmed);
                }
            }
            set.members = listed;
            if !set.lists_every_occurrence() && set.truncation.is_none() {
                set.truncation = Some(SetTruncationWire::Budget);
            }
        }
        Self(kept)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl super::RecallResponseFrame {
    /// Lists `sets` in this frame ([`Sets::fitted`]) so the whole encoded
    /// frame, its `sets` field included, stays within `payload_limit` bytes.
    /// Every other field is already final; a frame they leave no room in
    /// carries no sets. Returns the sets the listing does not hold in full:
    /// a frame's evidence is complete only if there are none.
    pub fn fit_sets(&mut self, sets: Vec<SetView>, payload_limit: usize) -> SetsFit {
        let given: Vec<[u8; 16]> = sets.iter().map(|set| set.holder.id).collect();
        self.list_sets_within(sets, payload_limit);
        SetsFit::of(&given, &self.sets)
    }

    fn list_sets_within(&mut self, sets: Vec<SetView>, payload_limit: usize) {
        self.sets = Sets::default();
        let open = encoded_len(&*self);
        let budget = payload_limit.saturating_sub(open);
        self.sets = Sets::fitted(sets, budget);
        if self.sets.is_empty() {
            return;
        }
        let framed = encoded_len(&*self);
        if framed <= payload_limit {
            return;
        }
        // A listed `sets` field also costs its key and may widen the frame's
        // map header; that cost is the same for every non-empty listing, so
        // refitting within the budget less it fits the frame.
        let field = framed.saturating_sub(open + encoded_len(&self.sets));
        let fitted = std::mem::take(&mut self.sets);
        self.sets = Sets::fitted(fitted.0, budget.saturating_sub(field));
    }
}

impl Deref for Sets {
    type Target = [SetView];

    fn deref(&self) -> &[SetView] {
        &self.0
    }
}
