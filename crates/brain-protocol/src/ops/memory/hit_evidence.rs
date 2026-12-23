//! Structured recall evidence: the claims a hit evidences and the facets a
//! frame aggregates per holder.
//!
//! Every list here is capped, and the decoder refuses a frame that exceeds a
//! cap, so a reader sizes its buffers from these constants.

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
/// Most facets one recall frame carries.
pub const MAX_FACETS: usize = 6;
/// Most members one facet lists; `FacetView::total` keeps the scanned count.
pub const MAX_FACET_MEMBERS: usize = 32;
/// Most occurrences one facet member lists.
pub const MAX_MEMBER_OCCURRENCES: usize = 8;
/// Most occurrences across every facet of one frame.
pub const MAX_FRAME_OCCURRENCES: usize = 64;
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
    #[error("a facet total of {total} disagrees with {members} members (truncated: {truncated})")]
    FacetTotal {
        total: u32,
        members: usize,
        truncated: bool,
    },
    #[error("{count} occurrences exceed the frame cap of {MAX_FRAME_OCCURRENCES}")]
    FrameOccurrences { count: usize },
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

/// An entity a claim or facet names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityRefWire {
    #[serde(with = "serde_bytes")]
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
    /// Absolute event time when the claim states one.
    pub event_at_unix_nanos: Option<u64>,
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

/// A facet: the live members one holder has under one key.
///
/// `total` is the scanned member count. An untruncated facet lists every
/// member, so `total` equals the member count; a truncated one lists fewer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "FacetViewFields", into = "FacetViewFields")]
pub struct FacetView {
    holder: EntityRefWire,
    key: FacetKeyWire,
    members: Capped<FacetMemberWire, MAX_FACET_MEMBERS>,
    total: u32,
    truncated: bool,
    occurrences: Option<FacetOccurrencesWire>,
}

/// What the holder's occurrences under a facet's key count: present for
/// events the holder took part in, absent for holdings and facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacetOccurrencesWire {
    /// Distinct occurrences, each counted once however often it was told.
    pub occurrences: u32,
    /// Repeating happenings told under the key ("every morning"): when any
    /// is listed, the number of occurrences is open-ended.
    pub open_ended: u32,
    /// Occurrences only their telling keeps apart from an earlier one: told
    /// in another conversation window with no overlapping stated day, so
    /// each is possibly a restatement.
    pub possibly_restated: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FacetViewFields {
    holder: EntityRefWire,
    key: FacetKeyWire,
    members: Capped<FacetMemberWire, MAX_FACET_MEMBERS>,
    total: u32,
    truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    occurrences: Option<FacetOccurrencesWire>,
}

impl FacetView {
    /// A facet of `holder` under `key`, refused when `total` disagrees with
    /// the members listed.
    pub fn new(
        holder: EntityRefWire,
        key: FacetKeyWire,
        members: Capped<FacetMemberWire, MAX_FACET_MEMBERS>,
        total: u32,
        truncated: bool,
    ) -> Result<Self, EvidenceBoundError> {
        let listed = u32::try_from(members.len()).unwrap_or(u32::MAX);
        let consistent = if truncated {
            total >= listed
        } else {
            total == listed
        };
        if !consistent {
            return Err(EvidenceBoundError::FacetTotal {
                total,
                members: members.len(),
                truncated,
            });
        }
        Ok(Self {
            holder,
            key,
            members,
            total,
            truncated,
            occurrences: None,
        })
    }

    /// The facet with the holder's occurrence counts under its key.
    #[must_use]
    pub const fn with_occurrences(mut self, occurrences: FacetOccurrencesWire) -> Self {
        self.occurrences = Some(occurrences);
        self
    }

    #[must_use]
    pub const fn occurrences(&self) -> Option<FacetOccurrencesWire> {
        self.occurrences
    }

    #[must_use]
    pub fn holder(&self) -> &EntityRefWire {
        &self.holder
    }

    #[must_use]
    pub fn key(&self) -> &FacetKeyWire {
        &self.key
    }

    #[must_use]
    pub fn members(&self) -> &[FacetMemberWire] {
        &self.members
    }

    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    fn occurrence_count(&self) -> usize {
        self.members
            .iter()
            .map(|member| member.occurrences.len())
            .sum()
    }
}

impl TryFrom<FacetViewFields> for FacetView {
    type Error = EvidenceBoundError;

    fn try_from(fields: FacetViewFields) -> Result<Self, Self::Error> {
        Self::new(
            fields.holder,
            fields.key,
            fields.members,
            fields.total,
            fields.truncated,
        )
        .map(|view| match fields.occurrences {
            Some(occurrences) => view.with_occurrences(occurrences),
            None => view,
        })
    }
}

impl From<FacetView> for FacetViewFields {
    fn from(view: FacetView) -> Self {
        Self {
            holder: view.holder,
            key: view.key,
            members: view.members,
            total: view.total,
            truncated: view.truncated,
            occurrences: view.occurrences,
        }
    }
}

/// What a facet groups its members by.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacetKeyWire {
    /// The relation, class or holds label the facet was read under.
    pub label: String,
    pub kind: FacetKeyKindWire,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FacetKeyKindWire {
    /// One relation sense group.
    Relation,
    /// Values of one entity class.
    Class,
    /// Everything the holder holds.
    Holds,
}

/// One member of a facet and where it occurred.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacetMemberWire {
    pub claim: HitClaim,
    pub occurrences: Capped<FacetOccurrenceWire, MAX_MEMBER_OCCURRENCES>,
}

/// One occurrence of a facet member: a citing memory on one day, or one
/// undated citing memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacetOccurrenceWire {
    pub memory_id: WireMemoryId,
    pub session_ordinal: Option<u64>,
    /// The claim's event time, else when the citing memory happened as its
    /// source says (a zone-less calendar time read as UTC); `None` when
    /// neither is known.
    pub at_unix_nanos: Option<u64>,
    pub quote: OccurrenceQuote,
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

/// The facets of one recall frame: at most [`MAX_FACETS`], with at most
/// [`MAX_FRAME_OCCURRENCES`] occurrences across them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    try_from = "Capped<FacetView, MAX_FACETS>",
    into = "Capped<FacetView, MAX_FACETS>"
)]
pub struct Facets(Capped<FacetView, MAX_FACETS>);

impl Facets {
    /// The facets, refused over either cap.
    pub fn new(facets: Capped<FacetView, MAX_FACETS>) -> Result<Self, EvidenceBoundError> {
        let count = facets.iter().map(FacetView::occurrence_count).sum();
        if count > MAX_FRAME_OCCURRENCES {
            return Err(EvidenceBoundError::FrameOccurrences { count });
        }
        Ok(Self(facets))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Deref for Facets {
    type Target = [FacetView];

    fn deref(&self) -> &[FacetView] {
        &self.0
    }
}

impl TryFrom<Capped<FacetView, MAX_FACETS>> for Facets {
    type Error = EvidenceBoundError;

    fn try_from(facets: Capped<FacetView, MAX_FACETS>) -> Result<Self, Self::Error> {
        Self::new(facets)
    }
}

impl From<Facets> for Capped<FacetView, MAX_FACETS> {
    fn from(facets: Facets) -> Self {
        facets.0
    }
}
