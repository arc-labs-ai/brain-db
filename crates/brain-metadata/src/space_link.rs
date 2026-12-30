//! Generation-local derived memory edges: similarity (`SimilarTo`) and
//! temporal succession (`FollowedBy`), settled together for a batch of queued
//! memories as one record with an idempotency receipt.
//!
//! A record is planned against a snapshot and applied against the current
//! generation state. Apply writes an edge only when both endpoints are active
//! memories of the record's space with the same subject and every degree cap
//! still holds, so the rows a record leaves are a function of the state it is
//! applied to and the record alone.
//!
//! Succession is placed at apply, not planned: a record carries the temporal
//! policy, and apply places each source on its subject's event-time timeline
//! in the transaction that applies the record ([`succession`]). This stage is
//! the one writer of succession links.
//!
//! Every written `SimilarTo` edge queues both endpoints for consolidation in
//! the same transaction. A record also carries the arbitrary-pair cosines its
//! planning measured for each source, and apply folds them into the
//! generation's [`SimilarityPopulation::MemoryText`] calibration under the
//! source's embedding model.

use std::collections::{BTreeMap, HashSet};

use brain_core::similarity_calibration::{pair_draw, SimilarityPopulation, SAMPLE};
use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NamespaceId, NodeRef};
use brain_storage::{wal::Lsn, SpaceIdentity};
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, Table, TableDefinition, WriteTransaction,
};

use crate::space_derivation::{memory_obligation, memory_write_root};
use crate::space_history::{
    append_history, HistoryChange, HistoryEvent, HistoryLinkKey, HistoryRetention,
    HistoryStoreError,
};
use crate::space_settlement::{
    apply_transition, obligation_is_open, OperationKey, OperationKind, ProgressChange,
    SettlementError, Stage, Transition, WriteKey,
};
use crate::space_similarity::{observe_calibration, PairSample, SimilarityCalibrationError};
use crate::tables::edge::{
    derived_by, origin as edge_origin, range_bounds, reverse_index_key, zero_disambiguator,
    EdgeData, EdgeKey, EdgeOpError, ScopedEdgeError, ScopedEdgeWriter, EDGES_REVERSE_TABLE,
    EDGES_TABLE,
};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;

/// The most sources one record settles.
pub const MAX_LINK_SOURCES: usize = 32;
/// The most similarity peers one source names.
pub const MAX_SIMILAR_PER_SOURCE: usize = 8;
/// The most `SimilarTo` edges any memory holds; apply enforces it on both
/// endpoints.
pub const MAX_SIMILAR_TO_DEGREE: usize = 16;

mod consolidation;
mod succession;

pub use consolidation::{
    check_consolidation_sources, commit_space_consolidation, consolidation_applied_through,
    ConsolidationCommitted, ConsolidationSources, ConsolidationStep, MemoryWrite,
    SpaceConsolidation, SpaceConsolidationError, SpaceConsolidationInvalid,
    SpaceConsolidationOutcome, MAX_CONSOLIDATION_SETTLED, MAX_CONSOLIDATION_SOURCES,
    MIN_CONSOLIDATION_SOURCES,
};
pub use succession::{
    purge_succession, withdraw_from_succession, FollowedLink, FollowedOrdering, SuccessionMember,
    SuccessionWithdrawal, MEMORY_SUCCESSION_TABLE,
};

const QUEUE: TableDefinition<[u8; 16], u64> = TableDefinition::new("__space_link_queue");
const RECEIPTS: TableDefinition<[u8; 16], &[u8]> = TableDefinition::new("__space_link_receipts");
const CONSOLIDATION_QUEUE: TableDefinition<[u8; 16], u64> =
    TableDefinition::new("__space_consolidation_queue");
const RECEIPT_TAG: [u8; 4] = *b"BLNK";
const RECEIPT_LEN: usize = 4 + 48 + 4 + 16 + 32 + 8 + 2 + 4 + 4;
const DIGEST_DOMAIN: &[u8] = b"brain:space-link";
/// The LSN a check applies under. A check is rolled back, so its receipt never
/// persists.
const CHECK_LSN: Lsn = Lsn(1);

const OUTCOME_LINKED: u8 = 0;
const OUTCOME_EMPTY: u8 = 1;
const OUTCOME_SPACE_TOO_LARGE: u8 = 2;
const OUTCOME_NO_VECTOR: u8 = 3;
const OUTCOME_DISABLED: u8 = 4;

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum SpaceLinkInvalid {
    #[error("links require a user namespace")]
    SystemNamespace,
    #[error("link time must be nonzero")]
    ZeroTime,
    #[error("link batch id must be non-nil")]
    NilBatch,
    #[error("a link batch requires at least one source")]
    EmptyBatch,
    #[error("a link batch of {len} sources exceeds {MAX_LINK_SOURCES}")]
    TooManySources { len: usize },
    #[error("memory {:032x} is a source more than once", .0.raw())]
    DuplicateSource(MemoryId),
    #[error("link memory ids must be non-nil")]
    NilMemory,
    #[error("memory {:032x} belongs to another namespace", .0.raw())]
    ForeignMemory(MemoryId),
    #[error("memory {:032x} links to itself", .0.raw())]
    SelfEdge(MemoryId),
    #[error("peer {:032x} is named more than once", .0.raw())]
    DuplicatePeer(MemoryId),
    #[error("{len} similarity peers exceed {MAX_SIMILAR_PER_SOURCE}")]
    TooManySimilar { len: usize },
    #[error("a stage outcome is Linked exactly when it carries links")]
    OutcomeMismatch,
    #[error("a temporal stage is planned as Linked, Empty or Disabled")]
    TemporalOutcome,
    #[error("a record that places a source on the timeline carries the temporal policy")]
    TemporalWithoutPolicy,
    #[error("link weight must be finite and in (0, 1]")]
    Weight,
    #[error("auto-edge top_k must be in 1..={MAX_SIMILAR_PER_SOURCE}")]
    TopK,
    #[error("temporal window must be positive and fit in nanoseconds")]
    Window,
    #[error("temporal weight_min must be finite and in (0, 1)")]
    WeightMin,
    #[error("{len} arbitrary-pair cosines exceed the calibration sample")]
    TooManyPairs { len: usize },
    #[error("an arbitrary-pair cosine must be finite and in [-1, 1]")]
    PairCosine,
    #[error("link body encoding is invalid")]
    BodyEncoding,
}

/// Stored link data is corrupt, names another owner, or triggers a settlement ledger refusal.
#[derive(Debug, thiserror::Error)]
pub enum SpaceLinkCorruption {
    #[error("link batch was repeated with different content")]
    ConflictingRepeat,
    #[error("link batch belongs to another owner")]
    WrongOwner,
    #[error("link receipt encoding is invalid")]
    ReceiptEncoding,
    #[error("link settlement: {0}")]
    Settlement(#[source] SettlementError),
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceLinkError {
    #[error("invalid link batch: {0}")]
    Invalid(#[from] SpaceLinkInvalid),
    #[error("space link corruption: {0}")]
    Corruption(#[from] SpaceLinkCorruption),
    #[error("space link requires the actual WAL sequence number")]
    MissingLsn,
    #[error("edge operation: {0}")]
    Edge(#[from] EdgeOpError),
    #[error("scoped link counts: {0}")]
    Counts(#[from] ScopedEdgeError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("similarity calibration: {0}")]
    Calibration(#[from] SimilarityCalibrationError),
}

// ---------------------------------------------------------------------------
// Policy.
// ---------------------------------------------------------------------------

/// Similarity linking: the `top_k` nearest memories whose cosine the
/// generation's calibration judges related.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoEdgePolicy {
    top_k: usize,
}

impl AutoEdgePolicy {
    pub fn new(top_k: usize) -> Result<Self, SpaceLinkInvalid> {
        if !(1..=MAX_SIMILAR_PER_SOURCE).contains(&top_k) {
            return Err(SpaceLinkInvalid::TopK);
        }
        Ok(Self { top_k })
    }
    pub fn top_k(&self) -> usize {
        self.top_k
    }
}

/// Temporal linking: each memory is linked to its event-time neighbours of
/// the same subject (and session, unless linking across sessions) whose
/// instants lie within `window` of its own, weighted by linear decay from 1 at
/// no gap to `weight_min` at the window's end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuccessionPolicy {
    window_nanos: u64,
    weight_min: f32,
    cross_session: bool,
}

impl SuccessionPolicy {
    pub fn new(
        window_secs: u64,
        weight_min: f32,
        cross_session: bool,
    ) -> Result<Self, SpaceLinkInvalid> {
        let window_nanos = window_secs
            .checked_mul(1_000_000_000)
            .filter(|w| *w > 0)
            .ok_or(SpaceLinkInvalid::Window)?;
        Self::from_parts(window_nanos, weight_min, cross_session)
    }

    fn from_parts(
        window_nanos: u64,
        weight_min: f32,
        cross_session: bool,
    ) -> Result<Self, SpaceLinkInvalid> {
        if window_nanos == 0 {
            return Err(SpaceLinkInvalid::Window);
        }
        if !(weight_min.is_finite() && weight_min > 0.0 && weight_min < 1.0) {
            return Err(SpaceLinkInvalid::WeightMin);
        }
        Ok(Self {
            window_nanos,
            weight_min,
            cross_session,
        })
    }

    /// Window nanoseconds, `weight_min` bits, then `cross_session`, all
    /// big-endian.
    fn encode(&self) -> [u8; 13] {
        let mut out = [0u8; 13];
        out[..8].copy_from_slice(&self.window_nanos.to_be_bytes());
        out[8..12].copy_from_slice(&self.weight_min.to_bits().to_be_bytes());
        out[12] = u8::from(self.cross_session);
        out
    }

    /// The policy [`Self::encode`] wrote; `None` for any other bytes.
    fn decode(bytes: &[u8; 13]) -> Option<Self> {
        let window = u64::from_be_bytes(bytes[..8].try_into().expect("8 bytes"));
        let weight_min = f32::from_bits(u32::from_be_bytes(bytes[8..12].try_into().expect("4")));
        let cross_session = match bytes[12] {
            0 => false,
            1 => true,
            _ => return None,
        };
        Self::from_parts(window, weight_min, cross_session).ok()
    }
    pub fn window_nanos(&self) -> u64 {
        self.window_nanos
    }
    pub fn weight_min(&self) -> f32 {
        self.weight_min
    }
    pub fn cross_session(&self) -> bool {
        self.cross_session
    }

    /// The weight of a predecessor `gap_nanos` earlier, or `None` beyond the
    /// window. The result lies in `[weight_min, 1]`.
    pub fn weight_at(&self, gap_nanos: u64) -> Option<f32> {
        if gap_nanos > self.window_nanos {
            return None;
        }
        let fraction = gap_nanos as f64 / self.window_nanos as f64;
        let weight = 1.0 - (1.0 - f64::from(self.weight_min)) * fraction;
        Some((weight as f32).clamp(self.weight_min, 1.0))
    }
}

/// Both stages' settings. A disabled stage (`None`) settles every source
/// `Empty`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceLinkPolicy {
    auto: Option<AutoEdgePolicy>,
    temporal: Option<SuccessionPolicy>,
}

impl SpaceLinkPolicy {
    pub fn new(auto: Option<AutoEdgePolicy>, temporal: Option<SuccessionPolicy>) -> Self {
        Self { auto, temporal }
    }
    pub fn auto(&self) -> Option<&AutoEdgePolicy> {
        self.auto.as_ref()
    }
    pub fn temporal(&self) -> Option<&SuccessionPolicy> {
        self.temporal.as_ref()
    }
}

// ---------------------------------------------------------------------------
// Value types.
// ---------------------------------------------------------------------------

/// Why a stage produced no link for a source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkFailure {
    /// The space holds more memories than the similarity index admits.
    SpaceTooLarge,
    /// The source has no usable vector.
    NoVector,
    /// The stage is disabled; it reports as `Empty`.
    Disabled,
}

/// One stage's result for one source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkStageOutcome {
    Linked,
    Empty,
    Failed(LinkFailure),
}

impl LinkStageOutcome {
    fn to_byte(self) -> u8 {
        match self {
            Self::Linked => OUTCOME_LINKED,
            Self::Empty => OUTCOME_EMPTY,
            Self::Failed(LinkFailure::SpaceTooLarge) => OUTCOME_SPACE_TOO_LARGE,
            Self::Failed(LinkFailure::NoVector) => OUTCOME_NO_VECTOR,
            Self::Failed(LinkFailure::Disabled) => OUTCOME_DISABLED,
        }
    }

    fn from_byte(byte: u8) -> Option<Self> {
        Some(match byte {
            OUTCOME_LINKED => Self::Linked,
            OUTCOME_EMPTY => Self::Empty,
            OUTCOME_SPACE_TOO_LARGE => Self::Failed(LinkFailure::SpaceTooLarge),
            OUTCOME_NO_VECTOR => Self::Failed(LinkFailure::NoVector),
            OUTCOME_DISABLED => Self::Failed(LinkFailure::Disabled),
            _ => return None,
        })
    }

    /// `Linked` becomes `Empty` when apply wrote nothing.
    fn settle(self, written: u32) -> Self {
        match self {
            Self::Linked if written == 0 => Self::Empty,
            other => other,
        }
    }
}

fn require_weight(weight: f32) -> Result<f32, SpaceLinkInvalid> {
    if weight.is_finite() && weight > 0.0 && weight <= 1.0 {
        Ok(weight)
    } else {
        Err(SpaceLinkInvalid::Weight)
    }
}

fn require_memory(id: MemoryId) -> Result<MemoryId, SpaceLinkInvalid> {
    if id.is_null() {
        Err(SpaceLinkInvalid::NilMemory)
    } else {
        Ok(id)
    }
}

/// A similarity peer with its weight in `(0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarLink {
    peer: MemoryId,
    weight: f32,
}

impl SimilarLink {
    pub fn new(peer: MemoryId, weight: f32) -> Result<Self, SpaceLinkInvalid> {
        Ok(Self {
            peer: require_memory(peer)?,
            weight: require_weight(weight)?,
        })
    }
    pub fn peer(&self) -> MemoryId {
        self.peer
    }
    pub fn weight(&self) -> f32 {
        self.weight
    }
}

/// The planned links of one queued memory. The similarity outcome is
/// `Linked` exactly when it carries peers; peers are distinct and never the
/// source. The temporal outcome is `Linked` when apply places the source on
/// its subject's timeline, `Empty` when it does not, or disabled. `unrelated`
/// holds at most [`SAMPLE`] cosines between the source and stored memories
/// chosen by id, never by similarity.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceLinks {
    source: MemoryId,
    auto: LinkStageOutcome,
    similar: Vec<SimilarLink>,
    temporal: LinkStageOutcome,
    unrelated: Vec<f32>,
}

impl SourceLinks {
    pub fn new(
        source: MemoryId,
        auto: LinkStageOutcome,
        similar: Vec<SimilarLink>,
        temporal: LinkStageOutcome,
    ) -> Result<Self, SpaceLinkInvalid> {
        require_memory(source)?;
        if similar.len() > MAX_SIMILAR_PER_SOURCE {
            return Err(SpaceLinkInvalid::TooManySimilar { len: similar.len() });
        }
        if (auto == LinkStageOutcome::Linked) == similar.is_empty() {
            return Err(SpaceLinkInvalid::OutcomeMismatch);
        }
        if !matches!(
            temporal,
            LinkStageOutcome::Linked
                | LinkStageOutcome::Empty
                | LinkStageOutcome::Failed(LinkFailure::Disabled)
        ) {
            return Err(SpaceLinkInvalid::TemporalOutcome);
        }
        let mut seen = HashSet::with_capacity(similar.len());
        for link in &similar {
            if link.peer == source {
                return Err(SpaceLinkInvalid::SelfEdge(source));
            }
            if !seen.insert(link.peer) {
                return Err(SpaceLinkInvalid::DuplicatePeer(link.peer));
            }
        }
        Ok(Self {
            source,
            auto,
            similar,
            temporal,
            unrelated: Vec::new(),
        })
    }

    /// The same links carrying the arbitrary-pair cosines planning measured
    /// for the source.
    pub fn with_unrelated(mut self, unrelated: Vec<f32>) -> Result<Self, SpaceLinkInvalid> {
        if unrelated.len() > SAMPLE {
            return Err(SpaceLinkInvalid::TooManyPairs {
                len: unrelated.len(),
            });
        }
        if !unrelated
            .iter()
            .all(|cosine| cosine.is_finite() && (-1.0..=1.0).contains(cosine))
        {
            return Err(SpaceLinkInvalid::PairCosine);
        }
        self.unrelated = unrelated;
        Ok(self)
    }

    /// A source with nothing to link: both stages `Empty`.
    pub fn empty(source: MemoryId) -> Result<Self, SpaceLinkInvalid> {
        Self::new(
            source,
            LinkStageOutcome::Empty,
            Vec::new(),
            LinkStageOutcome::Empty,
        )
    }

    pub fn source(&self) -> MemoryId {
        self.source
    }
    pub fn auto(&self) -> LinkStageOutcome {
        self.auto
    }
    pub fn similar(&self) -> &[SimilarLink] {
        &self.similar
    }
    pub fn temporal(&self) -> LinkStageOutcome {
        self.temporal
    }
    pub fn unrelated(&self) -> &[f32] {
        &self.unrelated
    }

    fn memories(&self) -> impl Iterator<Item = MemoryId> + '_ {
        std::iter::once(self.source).chain(self.similar.iter().map(|l| l.peer))
    }
}

/// One record: 1..=[`MAX_LINK_SOURCES`] distinct sources of one space, every
/// memory in the record's user namespace, and the temporal policy apply
/// places sources on the timeline under. A source planned temporal `Linked`
/// requires the policy.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceLinkBatch {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
    temporal: Option<SuccessionPolicy>,
    sources: Vec<SourceLinks>,
}

impl SpaceLinkBatch {
    /// A record that places no source on the timeline.
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        sources: Vec<SourceLinks>,
    ) -> Result<Self, SpaceLinkInvalid> {
        Self::planned(
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            None,
            sources,
        )
    }

    /// A record whose sources planned temporal `Linked` are placed on the
    /// timeline under `temporal`.
    pub fn planned(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        temporal: Option<SuccessionPolicy>,
        sources: Vec<SourceLinks>,
    ) -> Result<Self, SpaceLinkInvalid> {
        if namespace.is_system() {
            return Err(SpaceLinkInvalid::SystemNamespace);
        }
        if batch == [0; 16] {
            return Err(SpaceLinkInvalid::NilBatch);
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceLinkInvalid::ZeroTime);
        }
        if sources.is_empty() {
            return Err(SpaceLinkInvalid::EmptyBatch);
        }
        if sources.len() > MAX_LINK_SOURCES {
            return Err(SpaceLinkInvalid::TooManySources { len: sources.len() });
        }
        let mut seen = HashSet::with_capacity(sources.len());
        for source in &sources {
            if !seen.insert(source.source) {
                return Err(SpaceLinkInvalid::DuplicateSource(source.source));
            }
            if let Some(foreign) = source.memories().find(|m| m.namespace() != namespace) {
                return Err(SpaceLinkInvalid::ForeignMemory(foreign));
            }
            if source.temporal == LinkStageOutcome::Linked && temporal.is_none() {
                return Err(SpaceLinkInvalid::TemporalWithoutPolicy);
            }
        }
        Ok(Self {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            temporal,
            sources,
        })
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    pub fn batch(&self) -> [u8; 16] {
        self.batch
    }
    pub fn derived_at_unix_nanos(&self) -> u64 {
        self.derived_at_unix_nanos
    }
    pub fn sources(&self) -> &[SourceLinks] {
        &self.sources
    }
    pub fn temporal(&self) -> Option<&SuccessionPolicy> {
        self.temporal.as_ref()
    }

    /// Whether applying this record can queue a memory for consolidation:
    /// some source plans a similarity peer.
    pub fn queues_consolidation(&self) -> bool {
        self.sources.iter().any(|source| !source.similar.is_empty())
    }

    /// The canonical plaintext body: the temporal policy (a presence byte,
    /// then its encoding), the source count, then each source with its
    /// outcomes, peers and arbitrary-pair cosines, big-endian, in record
    /// order.
    pub fn encode_body(&self) -> Vec<u8> {
        let per_source = 16 + 2 + MAX_SIMILAR_PER_SOURCE * 20 + 1 + 1 + SAMPLE * 4;
        let mut out = Vec::with_capacity(1 + 13 + 2 + self.sources.len() * per_source);
        match self.temporal {
            None => out.push(0),
            Some(policy) => {
                out.push(1);
                out.extend_from_slice(&policy.encode());
            }
        }
        out.extend_from_slice(&(self.sources.len() as u16).to_be_bytes());
        for source in &self.sources {
            out.extend_from_slice(&source.source.to_be_bytes());
            out.push(source.auto.to_byte());
            out.push(source.similar.len() as u8);
            for link in &source.similar {
                out.extend_from_slice(&link.peer.to_be_bytes());
                out.extend_from_slice(&link.weight.to_bits().to_be_bytes());
            }
            out.push(source.temporal.to_byte());
            out.push(source.unrelated.len() as u8);
            for cosine in &source.unrelated {
                out.extend_from_slice(&cosine.to_bits().to_be_bytes());
            }
        }
        out
    }

    /// Decodes a body written by [`Self::encode_body`]; any other byte string,
    /// including a non-canonical spelling of a valid batch, is refused.
    pub fn decode(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        body: &[u8],
    ) -> Result<Self, SpaceLinkInvalid> {
        let bad = || SpaceLinkInvalid::BodyEncoding;
        let mut r = Reader::new(body);
        let temporal = match r.u8().ok_or_else(bad)? {
            0 => None,
            1 => Some(SuccessionPolicy::decode(&r.array::<13>().ok_or_else(bad)?).ok_or_else(bad)?),
            _ => return Err(bad()),
        };
        let count = usize::from(r.u16().ok_or_else(bad)?);
        if count > MAX_LINK_SOURCES {
            return Err(SpaceLinkInvalid::TooManySources { len: count });
        }
        let mut sources = Vec::with_capacity(count);
        for _ in 0..count {
            let source = r.memory().ok_or_else(bad)?;
            let auto = LinkStageOutcome::from_byte(r.u8().ok_or_else(bad)?).ok_or_else(bad)?;
            let peers = usize::from(r.u8().ok_or_else(bad)?);
            if peers > MAX_SIMILAR_PER_SOURCE {
                return Err(SpaceLinkInvalid::TooManySimilar { len: peers });
            }
            let mut similar = Vec::with_capacity(peers);
            for _ in 0..peers {
                let peer = r.memory().ok_or_else(bad)?;
                similar.push(SimilarLink::new(peer, r.f32().ok_or_else(bad)?)?);
            }
            let planned = LinkStageOutcome::from_byte(r.u8().ok_or_else(bad)?).ok_or_else(bad)?;
            let pairs = usize::from(r.u8().ok_or_else(bad)?);
            if pairs > SAMPLE {
                return Err(SpaceLinkInvalid::TooManyPairs { len: pairs });
            }
            let mut unrelated = Vec::with_capacity(pairs);
            for _ in 0..pairs {
                unrelated.push(r.f32().ok_or_else(bad)?);
            }
            sources
                .push(SourceLinks::new(source, auto, similar, planned)?.with_unrelated(unrelated)?);
        }
        if !r.is_empty() {
            return Err(bad());
        }
        let decoded = Self::planned(
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            temporal,
            sources,
        )?;
        if decoded.encode_body() != body {
            return Err(bad());
        }
        Ok(decoded)
    }

    fn scope(&self) -> RowScope {
        RowScope::new(self.namespace, self.identity.space())
    }

    fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(DIGEST_DOMAIN);
        hasher.update(&identity_bytes(self.identity));
        hasher.update(&self.namespace.raw().to_be_bytes());
        hasher.update(&self.batch);
        hasher.update(&self.derived_at_unix_nanos.to_be_bytes());
        hasher.update(&self.encode_body());
        *hasher.finalize().as_bytes()
    }
}

/// What apply did for one source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceSettlement {
    source: MemoryId,
    auto: LinkStageOutcome,
    similar_written: u32,
    temporal: LinkStageOutcome,
    followed_written: u32,
    stale: bool,
}

impl SourceSettlement {
    pub fn source(&self) -> MemoryId {
        self.source
    }
    /// The planned similarity outcome; `Linked` only when an edge was written.
    pub fn auto(&self) -> LinkStageOutcome {
        self.auto
    }
    /// Similarity edges written for this source, each counted once although
    /// it is stored in both directions.
    pub fn similar_written(&self) -> u32 {
        self.similar_written
    }
    /// The planned temporal outcome; `Linked` only when a succession link
    /// was written.
    pub fn temporal(&self) -> LinkStageOutcome {
        self.temporal
    }
    /// Succession links written for this source: from its predecessor and to
    /// its successor, 0..=2.
    pub fn followed_written(&self) -> u32 {
        self.followed_written
    }
    /// True when the source was no longer active or no longer queued, so
    /// nothing was written for it.
    pub fn is_stale(&self) -> bool {
        self.stale
    }
}

/// Durable binding between a batch id and what its record applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceLinkReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    digest: [u8; 32],
    lsn: Lsn,
    sources: u16,
    similar: u32,
    followed: u32,
}

impl SpaceLinkReceipt {
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    pub fn batch(&self) -> [u8; 16] {
        self.batch
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
    pub fn sources(&self) -> u16 {
        self.sources
    }
    pub fn similar(&self) -> u32 {
        self.similar
    }
    pub fn followed(&self) -> u32 {
        self.followed
    }
}

/// `Applied` wrote the record; `ExactRepeat` found the same record already
/// applied and wrote nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceLinkOutcome {
    Applied(SpaceLinkReceipt),
    ExactRepeat(SpaceLinkReceipt),
}

impl SpaceLinkOutcome {
    pub fn receipt(&self) -> &SpaceLinkReceipt {
        match self {
            Self::Applied(r) | Self::ExactRepeat(r) => r,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpaceLinkApplied {
    outcome: SpaceLinkOutcome,
    settlements: Vec<SourceSettlement>,
    consolidation_queued: u32,
}

impl SpaceLinkApplied {
    pub fn outcome(&self) -> &SpaceLinkOutcome {
        &self.outcome
    }
    /// One settlement per source in record order; empty for an exact repeat.
    pub fn settlements(&self) -> &[SourceSettlement] {
        &self.settlements
    }
    pub fn into_settlements(self) -> Vec<SourceSettlement> {
        self.settlements
    }
    /// Memories this record newly queued for consolidation; zero for an
    /// exact repeat.
    pub fn consolidation_queued(&self) -> u32 {
        self.consolidation_queued
    }
}

// ---------------------------------------------------------------------------
// Queue.
// ---------------------------------------------------------------------------

/// Creates link and related-memory index tables for a fresh generation.
pub fn materialize_space_link_tables(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(QUEUE)?;
    wtxn.open_table(RECEIPTS)?;
    wtxn.open_table(CONSOLIDATION_QUEUE)?;
    crate::space_related::initialize_related(wtxn)?;
    crate::space_similarity::materialize_similarity_tables(wtxn)?;
    succession::materialize_succession_tables(wtxn)?;
    Ok(())
}

/// Queues `memory` for linking. Returns `true` only when the row is new; a
/// queued memory keeps its original instant.
pub fn link_queue_enqueue(
    txn: &WriteTransaction,
    memory: MemoryId,
    enqueued_at_unix_nanos: u64,
) -> Result<bool, SpaceLinkError> {
    let mut queue = txn.open_table(QUEUE)?;
    let key = memory.to_be_bytes();
    if queue.get(key)?.is_some() {
        return Ok(false);
    }
    queue.insert(key, enqueued_at_unix_nanos)?;
    Ok(true)
}

/// At most `limit` queued memories in memory-id order.
pub fn link_queue(txn: &ReadTransaction, limit: usize) -> Result<Vec<MemoryId>, SpaceLinkError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let queue = txn.open_table(QUEUE)?;
    let mut out = Vec::with_capacity(limit.min(MAX_LINK_SOURCES));
    for entry in queue.iter()? {
        let (key, _) = entry?;
        out.push(MemoryId::from_be_bytes(key.value()));
        if out.len() == limit {
            break;
        }
    }
    Ok(out)
}

/// How many memories wait for their links; a missing table holds none.
pub fn link_queue_len(txn: &ReadTransaction) -> Result<u64, SpaceLinkError> {
    queue_len(txn, QUEUE)
}

/// How many memories wait for consolidation, including those a running pass
/// holds until it commits; a missing table holds none.
pub fn consolidation_queue_len(txn: &ReadTransaction) -> Result<u64, SpaceLinkError> {
    queue_len(txn, CONSOLIDATION_QUEUE)
}

fn queue_len(
    txn: &ReadTransaction,
    table: TableDefinition<[u8; 16], u64>,
) -> Result<u64, SpaceLinkError> {
    match txn.open_table(table) {
        Ok(queue) => Ok(queue.len()?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(error.into()),
    }
}

/// At most `limit` memories queued for consolidation, in memory-id order,
/// each with the instant it was first queued.
pub fn consolidation_queue(
    txn: &ReadTransaction,
    limit: usize,
) -> Result<Vec<(MemoryId, u64)>, SpaceLinkError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let queue = txn.open_table(CONSOLIDATION_QUEUE)?;
    let mut out = Vec::with_capacity(limit.min(MAX_LINK_SOURCES));
    for entry in queue.iter()? {
        let (key, at) = entry?;
        out.push((MemoryId::from_be_bytes(key.value()), at.value()));
        if out.len() == limit {
            break;
        }
    }
    Ok(out)
}

/// Removes `memories` from the consolidation queue. Returns how many were
/// queued.
pub fn consolidation_queue_remove(
    txn: &WriteTransaction,
    memories: &[MemoryId],
) -> Result<usize, SpaceLinkError> {
    let mut queue = txn.open_table(CONSOLIDATION_QUEUE)?;
    let mut removed = 0usize;
    for memory in memories {
        if queue.remove(memory.to_be_bytes())?.is_some() {
            removed += 1;
        }
    }
    Ok(removed)
}

/// Queues `memory` for consolidation unless it is already queued, keeping the
/// original instant. Returns `true` only when the row is new.
fn consolidation_enqueue(
    queue: &mut Table<'_, [u8; 16], u64>,
    memory: MemoryId,
    at_unix_nanos: u64,
) -> Result<bool, SpaceLinkError> {
    let key = memory.to_be_bytes();
    if queue.get(key)?.is_some() {
        return Ok(false);
    }
    queue.insert(key, at_unix_nanos)?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// Apply.
// ---------------------------------------------------------------------------

/// The complete set of link changes for each endpoint at one WAL position.
#[derive(Default)]
pub struct LinkHistory(BTreeMap<MemoryId, Vec<HistoryEvent>>);

impl LinkHistory {
    pub fn record(
        &mut self,
        from: NodeRef,
        kind: EdgeKindRef,
        to: NodeRef,
        change: impl FnOnce(HistoryLinkKey) -> HistoryChange,
    ) {
        let (NodeRef::Memory(source), NodeRef::Memory(target)) = (from, to) else {
            return;
        };
        let link = HistoryLinkKey {
            source,
            target,
            kind,
        };
        Self::record_endpoints(link, change(link), |memory, event| {
            self.0.entry(memory).or_default().push(event);
        });
    }

    /// Records one logical change for each distinct memory endpoint.
    pub fn record_endpoints(
        link: HistoryLinkKey,
        change: HistoryChange,
        mut push: impl FnMut(MemoryId, HistoryEvent),
    ) {
        push(
            link.source,
            HistoryEvent {
                change: change.clone(),
                by_memory: Some(link.target),
                actor: None,
            },
        );
        if link.target != link.source {
            push(
                link.target,
                HistoryEvent {
                    change,
                    by_memory: Some(link.source),
                    actor: None,
                },
            );
        }
    }

    pub fn append(
        self,
        txn: &WriteTransaction,
        record_time: u64,
        lsn: u64,
        retention: HistoryRetention,
    ) -> Result<(), HistoryStoreError> {
        for (memory, events) in self.0 {
            append_history(txn, memory, record_time, lsn, &events, retention)?;
        }
        Ok(())
    }
}

/// Applies `batch` inside `db_txn` under a placeholder LSN. The caller rolls
/// `db_txn` back; the result shows what a commit would settle against the
/// same state.
pub fn check_space_link(
    db_txn: &WriteTransaction,
    batch: &SpaceLinkBatch,
) -> Result<SpaceLinkApplied, SpaceLinkError> {
    apply_space_link_batch(db_txn, batch, CHECK_LSN, None)
}

/// Applies the record, advances the generation's next LSN past `lsn`, and
/// commits `txn` as one atomic step. A refusal commits nothing.
pub fn commit_space_link(
    txn: WriteTransaction,
    batch: &SpaceLinkBatch,
    lsn: Lsn,
    retention: HistoryRetention,
) -> Result<SpaceLinkApplied, SpaceLinkError> {
    let applied = apply_space_link_in_txn(&txn, batch, lsn, retention)?;
    advance_next_lsn(&txn, lsn)?;
    txn.commit()?;
    Ok(applied)
}

/// Writes the record's surviving edges, places every active source planned
/// temporal `Linked` on its subject's event-time timeline under the record's
/// temporal policy (recording that policy as the one the space's succession
/// links follow), removes every source's queue row,
/// queues both endpoints of every written `SimilarTo` edge for consolidation
/// at the record's derivation instant, folds each active source's
/// arbitrary-pair cosines into the calibration of its embedding model, and
/// writes the receipt in `txn`. Sources and their peers
/// are processed in record order. Each source's AutoEdges and TemporalEdges
/// obligations settle only while open under that source's write root. A restored
/// source with closed obligations gets its edges without a settlement transition.
/// A refusal leaves the caller's transaction
/// unusable for commit: the caller drops it. Repeating a recorded batch with
/// the same content writes nothing; with different content it is corruption.
pub fn apply_space_link_in_txn(
    txn: &WriteTransaction,
    batch: &SpaceLinkBatch,
    lsn: Lsn,
    retention: HistoryRetention,
) -> Result<SpaceLinkApplied, SpaceLinkError> {
    apply_space_link_batch(txn, batch, lsn, Some(retention))
}

fn apply_space_link_batch(
    txn: &WriteTransaction,
    batch: &SpaceLinkBatch,
    lsn: Lsn,
    retention: Option<HistoryRetention>,
) -> Result<SpaceLinkApplied, SpaceLinkError> {
    if lsn.raw() == 0 {
        return Err(SpaceLinkError::MissingLsn);
    }
    let digest = batch.digest();
    let stored = {
        let receipts = txn.open_table(RECEIPTS)?;
        let stored = receipts
            .get(batch.batch)?
            .map(|v| decode_receipt(v.value(), batch.identity, batch.batch))
            .transpose()?;
        stored
    };
    if let Some(receipt) = stored {
        if receipt.namespace != batch.namespace {
            return Err(SpaceLinkCorruption::WrongOwner.into());
        }
        if receipt.digest == digest {
            return Ok(SpaceLinkApplied {
                outcome: SpaceLinkOutcome::ExactRepeat(receipt),
                settlements: Vec::new(),
                consolidation_queued: 0,
            });
        }
        return Err(SpaceLinkCorruption::ConflictingRepeat.into());
    }

    if let Some(policy) = &batch.temporal {
        succession::record_succession_policy(txn, policy)?;
    }
    let scope = batch.scope();
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let mut queue = txn.open_table(QUEUE)?;
    let writer = ScopedEdgeWriter::new(txn, scope, batch.identity)?;
    let mut consolidation = txn.open_table(CONSOLIDATION_QUEUE)?;
    let mut consolidation_queued = 0u32;
    let mut history = LinkHistory::default();
    let mut settlements = Vec::with_capacity(batch.sources.len());
    let (mut similar_total, mut followed_total) = (0u32, 0u32);
    for (member, planned) in (0u32..).zip(&batch.sources) {
        let queued = queue.remove(planned.source.to_be_bytes())?.is_some();
        let root = if retention.is_some() && queued {
            memory_write_root(txn, planned.source).map_err(link_settlement_error)?
        } else {
            None
        };
        let source = active_memory(&memories, scope, planned.source)?;
        let Some(source) = source.filter(|_| queued) else {
            if let Some(root) = root {
                settle_edge_obligations(
                    txn,
                    planned.source,
                    root,
                    OperationKey::new(lsn.raw(), OperationKind::MemoryLinks, member),
                    batch.derived_at_unix_nanos,
                    [None, None],
                )?;
            }
            settlements.push(SourceSettlement {
                source: planned.source,
                auto: LinkStageOutcome::Empty,
                similar_written: 0,
                temporal: LinkStageOutcome::Empty,
                followed_written: 0,
                stale: true,
            });
            continue;
        };
        let mut similar_written = 0u32;
        for similar in &planned.similar {
            let Some(peer) = active_memory(&memories, scope, similar.peer)? else {
                continue;
            };
            if peer.subject() != source.subject() {
                continue;
            }
            let blocked = {
                let edges = txn.open_table(EDGES_TABLE)?;
                edge_exists(&edges, planned.source, EdgeKind::SimilarTo, similar.peer)?
                    || at_cap(
                        &edges,
                        planned.source,
                        EdgeKind::SimilarTo,
                        MAX_SIMILAR_TO_DEGREE,
                    )?
                    || at_cap(
                        &edges,
                        similar.peer,
                        EdgeKind::SimilarTo,
                        MAX_SIMILAR_TO_DEGREE,
                    )?
            };
            if blocked {
                continue;
            }
            let data = EdgeData::new(
                similar.weight,
                edge_origin::AUTO_DERIVED,
                derived_by::SIMILARITY_WORKER,
                batch.derived_at_unix_nanos,
            );
            let kind = EdgeKindRef::Builtin(EdgeKind::SimilarTo);
            let before = writer.link_with_before(
                NodeRef::Memory(planned.source),
                kind,
                NodeRef::Memory(similar.peer),
                zero_disambiguator(),
                &data,
            )?;
            if retention.is_some() {
                history.record(
                    NodeRef::Memory(planned.source),
                    kind,
                    NodeRef::Memory(similar.peer),
                    |link| HistoryChange::Linked { link, before },
                );
            }
            similar_written += 1;
            for endpoint in [planned.source, similar.peer] {
                if consolidation_enqueue(&mut consolidation, endpoint, batch.derived_at_unix_nanos)?
                {
                    consolidation_queued += 1;
                }
            }
        }
        let pairs: Vec<PairSample> = (0u32..)
            .zip(&planned.unrelated)
            .map(|(index, cosine)| {
                PairSample::new(
                    *cosine,
                    pair_draw(planned.source.to_be_bytes(), batch.batch, index),
                )
            })
            .collect();
        observe_calibration(
            txn,
            source.embedding_model_fp,
            SimilarityPopulation::MemoryText,
            &pairs,
        )?;
        let followed_written = match (&batch.temporal, planned.temporal) {
            (Some(policy), LinkStageOutcome::Linked) => succession::splice(
                txn,
                &writer,
                &memories,
                scope,
                policy,
                &source,
                batch.derived_at_unix_nanos,
                retention.is_some().then_some(&mut history),
            )?,
            _ => 0,
        };
        if let Some(root) = root {
            settle_edge_obligations(
                txn,
                planned.source,
                root,
                OperationKey::new(lsn.raw(), OperationKind::MemoryLinks, member),
                batch.derived_at_unix_nanos,
                [
                    (planned.auto, similar_written),
                    (planned.temporal, followed_written),
                ]
                .map(|(outcome, count)| {
                    (outcome != LinkStageOutcome::Failed(LinkFailure::Disabled)).then_some(count)
                }),
            )?;
        }
        similar_total += similar_written;
        followed_total += followed_written;
        settlements.push(SourceSettlement {
            source: planned.source,
            auto: planned.auto.settle(similar_written),
            similar_written,
            temporal: planned.temporal.settle(followed_written),
            followed_written,
            stale: false,
        });
    }
    drop((memories, queue, consolidation));
    if let Some(retention) = retention {
        history
            .append(txn, batch.derived_at_unix_nanos, lsn.raw(), retention)
            .map_err(|error| match error {
                HistoryStoreError::Table(cause) => SpaceLinkError::Table(cause),
                HistoryStoreError::Storage(cause) => SpaceLinkError::Storage(cause),
                other => redb::StorageError::Corrupted(other.to_string()).into(),
            })?;
    }

    let receipt = SpaceLinkReceipt {
        identity: batch.identity,
        namespace: batch.namespace,
        batch: batch.batch,
        digest,
        lsn,
        sources: batch.sources.len() as u16,
        similar: similar_total,
        followed: followed_total,
    };
    txn.open_table(RECEIPTS)?
        .insert(batch.batch, encode_receipt(receipt).as_slice())?;
    Ok(SpaceLinkApplied {
        outcome: SpaceLinkOutcome::Applied(receipt),
        settlements,
        consolidation_queued,
    })
}

/// Settles each edge obligation only while it is open under the source's write root.
fn settle_edge_obligations(
    txn: &WriteTransaction,
    source: MemoryId,
    root: WriteKey,
    operation: OperationKey,
    at: u64,
    counts: [Option<u32>; 2],
) -> Result<(), SpaceLinkError> {
    for (step, (stage, count)) in [0, 2].into_iter().zip(
        [Stage::AutoEdges, Stage::TemporalEdges]
            .into_iter()
            .zip(counts),
    ) {
        let obligation = memory_obligation(root, source, stage);
        if !obligation_is_open(txn, root, obligation).map_err(link_settlement_error)? {
            continue;
        }
        let start = operation.step(step);
        let Some(count) = count else {
            apply_transition(
                txn,
                Transition::new(start, root, ProgressChange::Skip(obligation)).with_event_time(at),
            )
            .map_err(link_settlement_error)?;
            continue;
        };
        let complete = operation.step(step + 1);
        apply_transition(
            txn,
            Transition::new(start, root, ProgressChange::Start(obligation)).with_event_time(at),
        )
        .map_err(link_settlement_error)?;
        apply_transition(
            txn,
            Transition::new(
                complete,
                root,
                ProgressChange::Complete {
                    obligation,
                    count: u64::from(count),
                    extracted: None,
                    successors: Vec::new(),
                },
            )
            .with_event_time(at),
        )
        .map_err(link_settlement_error)?;
    }
    Ok(())
}

fn link_settlement_error(error: SettlementError) -> SpaceLinkError {
    match error {
        SettlementError::Table(error) => error.into(),
        SettlementError::Storage(error) => error.into(),
        other => SpaceLinkCorruption::Settlement(other).into(),
    }
}

/// Reads a link receipt only when its owner matches `identity`.
pub fn read_space_link_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    batch: [u8; 16],
) -> Result<Option<SpaceLinkReceipt>, SpaceLinkError> {
    txn.open_table(RECEIPTS)?
        .get(batch)?
        .map(|v| decode_receipt(v.value(), identity, batch))
        .transpose()
}

/// Moves the generation's next LSN past `lsn`; it never moves back.
fn advance_next_lsn(txn: &WriteTransaction, lsn: Lsn) -> Result<(), SpaceLinkError> {
    let mut table = txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?;
    let current = table.get(&())?.map_or(0, |value| value.value());
    table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    Ok(())
}

/// An active memory row of this scope, or `None` when it is absent, inactive
/// or owned by another scope.
fn active_memory(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    scope: RowScope,
    id: MemoryId,
) -> Result<Option<MemoryMetadata>, SpaceLinkError> {
    let row = memories.get(&id.to_be_bytes())?.map(|r| r.value());
    Ok(row.filter(|r| {
        r.namespace_id == scope.namespace_id
            && r.space_id_bytes == scope.space_id_bytes
            && r.is_active()
    }))
}

fn edge_exists(
    edges: &Table<'_, &[u8], EdgeData>,
    from: MemoryId,
    kind: EdgeKind,
    to: MemoryId,
) -> Result<bool, SpaceLinkError> {
    Ok(memory_edge(edges, from, kind, to)?.is_some())
}

/// The builtin `kind` edge from one memory to another, when it exists.
fn memory_edge(
    edges: &Table<'_, &[u8], EdgeData>,
    from: MemoryId,
    kind: EdgeKind,
    to: MemoryId,
) -> Result<Option<EdgeData>, SpaceLinkError> {
    let key = EdgeKey {
        from: NodeRef::Memory(from),
        kind: EdgeKindRef::Builtin(kind),
        to: NodeRef::Memory(to),
        disambiguator: zero_disambiguator(),
    };
    Ok(edges.get(key.encode().as_slice())?.map(|data| data.value()))
}

/// Whether `from` already holds `cap` outgoing `kind` edges. Reads at most
/// `cap` index entries.
fn at_cap(
    edges: &Table<'_, &[u8], EdgeData>,
    from: MemoryId,
    kind: EdgeKind,
    cap: usize,
) -> Result<bool, SpaceLinkError> {
    let (lo, hi) = range_bounds(NodeRef::Memory(from), Some(EdgeKindRef::Builtin(kind)));
    let mut held = 0usize;
    for entry in edges.range(lo.as_slice()..=hi.as_slice())?.take(cap) {
        entry?;
        held += 1;
    }
    Ok(held >= cap)
}

// ---------------------------------------------------------------------------
// Withdrawal.
// ---------------------------------------------------------------------------

/// What withdrawing a memory set from the derived graph removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DerivedUnlink {
    edges: usize,
    dequeued: usize,
}

impl DerivedUnlink {
    /// Derived edge rows removed from the forward index; a symmetric edge
    /// counts once per stored direction.
    #[must_use]
    pub fn edges(&self) -> usize {
        self.edges
    }
    /// Memories of the set that were waiting in the link queue.
    #[must_use]
    pub fn dequeued(&self) -> usize {
        self.dequeued
    }
}

/// Removes every derived memory-to-memory edge with an endpoint in
/// `memories`, from the forward and the reverse index, and withdraws each
/// memory from the link and consolidation queues so no later record links or
/// consolidates it. Each removed forward row decrements its endpoints' link
/// counts. Explicit edges and edges to entities stay. A repeat removes nothing.
/// The caller must abandon the transaction if this returns an error.
pub fn unlink_derived_memory_edges(
    txn: &WriteTransaction,
    writer: &ScopedEdgeWriter<'_>,
    memories: &[MemoryId],
) -> Result<DerivedUnlink, SpaceLinkError> {
    let mut edges = txn.open_table(EDGES_TABLE)?;
    let mut reverse = txn.open_table(EDGES_REVERSE_TABLE)?;
    let mut doomed: Vec<EdgeKey> = Vec::new();
    for memory in memories {
        let anchor = NodeRef::Memory(*memory);
        let (lo, hi) = range_bounds(anchor, None);
        for entry in edges.range(lo.as_slice()..=hi.as_slice())? {
            let (key, data) = entry?;
            let key = EdgeKey::decode(key.value()).map_err(EdgeOpError::from)?;
            if key.from == anchor && is_derived_memory_edge(&key, &data.value()) {
                doomed.push(key);
            }
        }
        for entry in reverse.range(lo.as_slice()..=hi.as_slice())? {
            let (key, data) = entry?;
            let key = EdgeKey::decode(key.value()).map_err(EdgeOpError::from)?;
            if key.from == anchor && is_derived_memory_edge(&key, &data.value()) {
                doomed.push(reverse_index_key(key));
            }
        }
    }
    let mut removed = DerivedUnlink::default();
    for forward in doomed {
        if edges.remove(forward.encode().as_slice())?.is_some() {
            writer.count_removed_row(forward)?;
            removed.edges += 1;
        }
        reverse.remove(reverse_index_key(forward).encode().as_slice())?;
    }
    let mut queue = txn.open_table(QUEUE)?;
    for memory in memories {
        if queue.remove(memory.to_be_bytes())?.is_some() {
            removed.dequeued += 1;
        }
    }
    drop(queue);
    consolidation_queue_remove(txn, memories)?;
    Ok(removed)
}

fn is_derived_memory_edge(key: &EdgeKey, data: &EdgeData) -> bool {
    matches!(
        (key.kind, key.to),
        (EdgeKindRef::Builtin(_), NodeRef::Memory(_))
    ) && data.origin == edge_origin::AUTO_DERIVED
}

// ---------------------------------------------------------------------------
// Receipts.
// ---------------------------------------------------------------------------

fn identity_bytes(identity: SpaceIdentity) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[..16].copy_from_slice(identity.namespace().as_bytes());
    out[16..32].copy_from_slice(identity.space().0.as_bytes());
    out[32..].copy_from_slice(identity.generation().as_bytes());
    out
}

fn encode_receipt(receipt: SpaceLinkReceipt) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECEIPT_LEN);
    bytes.extend_from_slice(&RECEIPT_TAG);
    bytes.extend_from_slice(&identity_bytes(receipt.identity));
    bytes.extend_from_slice(&receipt.namespace.raw().to_be_bytes());
    bytes.extend_from_slice(&receipt.batch);
    bytes.extend_from_slice(&receipt.digest);
    bytes.extend_from_slice(&receipt.lsn.raw().to_be_bytes());
    bytes.extend_from_slice(&receipt.sources.to_be_bytes());
    bytes.extend_from_slice(&receipt.similar.to_be_bytes());
    bytes.extend_from_slice(&receipt.followed.to_be_bytes());
    bytes
}

fn decode_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    batch: [u8; 16],
) -> Result<SpaceLinkReceipt, SpaceLinkError> {
    let corrupt = || SpaceLinkError::from(SpaceLinkCorruption::ReceiptEncoding);
    if bytes.len() != RECEIPT_LEN || bytes[..4] != RECEIPT_TAG {
        return Err(corrupt());
    }
    let mut r = Reader::new(&bytes[4..]);
    let mut id = || r.array::<16>().ok_or_else(corrupt);
    let owner = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(id()?),
        brain_core::SpaceId(uuid::Uuid::from_bytes(id()?)),
        uuid::Uuid::from_bytes(id()?),
    )
    .map_err(|_| corrupt())?;
    if owner != identity {
        return Err(SpaceLinkCorruption::WrongOwner.into());
    }
    let namespace = NamespaceId::from(r.u32().ok_or_else(corrupt)?);
    if r.array::<16>().ok_or_else(corrupt)? != batch {
        return Err(corrupt());
    }
    let digest = r.array::<32>().ok_or_else(corrupt)?;
    let lsn = Lsn(r.u64().ok_or_else(corrupt)?);
    let sources = r.u16().ok_or_else(corrupt)?;
    let similar = r.u32().ok_or_else(corrupt)?;
    let followed = r.u32().ok_or_else(corrupt)?;
    if lsn.raw() == 0 || sources == 0 || usize::from(sources) > MAX_LINK_SOURCES {
        return Err(corrupt());
    }
    Ok(SpaceLinkReceipt {
        identity: owner,
        namespace,
        batch,
        digest,
        lsn,
        sources,
        similar,
        followed,
    })
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }
    fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.bytes.split_first_chunk::<N>()?;
        self.bytes = rest;
        Some(*head)
    }
    fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|[b]| b)
    }
    fn u16(&mut self) -> Option<u16> {
        self.array().map(u16::from_be_bytes)
    }
    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_be_bytes)
    }
    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_be_bytes)
    }
    fn f32(&mut self) -> Option<f32> {
        self.u32().map(f32::from_bits)
    }
    fn memory(&mut self) -> Option<MemoryId> {
        self.array().map(MemoryId::from_be_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::entity_mention::SubjectId;
    use crate::tables::memory::{flags, MemorySubject};
    use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier};
    use brain_storage::NamespaceUuid;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const ALICE: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const BOB: SubjectId = SubjectId::from_bytes([0x23; 16]);
    const AT: u64 = 1_700_000_000_000_000_000;
    const DERIVED_AT: u64 = AT + 5_000;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap()
    }

    fn other_identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([9; 16]),
            uuid::Uuid::from_bytes([0x18; 16]),
        )
        .unwrap()
    }

    fn mem(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    struct Seed {
        slot: u64,
        subject: Option<SubjectId>,
        space: SpaceId,
        created_at: u64,
        active: bool,
        queued: bool,
    }

    fn seed(slot: u64) -> Seed {
        Seed {
            slot,
            subject: Some(ALICE),
            space: identity().space(),
            created_at: AT + slot,
            active: true,
            queued: true,
        }
    }

    fn put(db: &crate::MetadataDb, seeds: &[Seed]) {
        let txn = db.write_txn().unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for s in seeds {
                let mut row = MemoryMetadata::new_active(
                    mem(s.slot),
                    NAMESPACE,
                    s.space,
                    SessionId(4),
                    s.slot,
                    1,
                    s.subject.map(|x| MemorySubject::new(x).unwrap()),
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    s.created_at,
                );
                if !s.active {
                    row.flags &= !flags::ACTIVE;
                }
                memories.insert(&mem(s.slot).to_be_bytes(), row).unwrap();
            }
        }
        for s in seeds.iter().filter(|s| s.queued) {
            link_queue_enqueue(&txn, mem(s.slot), s.created_at).unwrap();
        }
        txn.commit().unwrap();
    }

    fn open(dir: &tempfile::TempDir, name: &str) -> crate::MetadataDb {
        crate::MetadataDb::open(dir.path().join(name)).unwrap()
    }

    fn fixture(seeds: &[Seed]) -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = open(&dir, "records.redb");
        put(&db, seeds);
        (dir, db)
    }

    fn similar(peers: &[(u64, f32)]) -> Vec<SimilarLink> {
        peers
            .iter()
            .map(|(slot, w)| SimilarLink::new(mem(*slot), *w).unwrap())
            .collect()
    }

    /// A source with `peers`, placed on its subject's timeline when `placed`.
    fn source(slot: u64, peers: &[(u64, f32)], placed: bool) -> SourceLinks {
        let auto = if peers.is_empty() {
            LinkStageOutcome::Empty
        } else {
            LinkStageOutcome::Linked
        };
        let temporal = if placed {
            LinkStageOutcome::Linked
        } else {
            LinkStageOutcome::Empty
        };
        SourceLinks::new(mem(slot), auto, similar(peers), temporal).unwrap()
    }

    /// Links across sessions within half an hour.
    fn policy() -> SuccessionPolicy {
        SuccessionPolicy::new(1800, 0.1, true).unwrap()
    }

    fn batch(id: u8, sources: Vec<SourceLinks>) -> SpaceLinkBatch {
        SpaceLinkBatch::planned(
            identity(),
            NAMESPACE,
            [id; 16],
            DERIVED_AT,
            Some(policy()),
            sources,
        )
        .unwrap()
    }

    /// The succession link the policy writes between memories whose seeds
    /// lie `gap` nanoseconds apart.
    fn succession(gap: u64) -> EdgeData {
        EdgeData::new(
            policy().weight_at(gap).unwrap(),
            edge_origin::AUTO_DERIVED,
            derived_by::TEMPORAL_LINKS,
            DERIVED_AT,
        )
    }

    fn commit(db: &crate::MetadataDb, b: &SpaceLinkBatch, lsn: u64) -> SpaceLinkApplied {
        commit_space_link(db.write_txn().unwrap(), b, Lsn(lsn), db.history_retention()).unwrap()
    }

    #[test]
    fn memories_history_apply_links_derived_batch() {
        use crate::space_history::HistorySnapshot;
        use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

        let retention = HistoryRetention::new(NonZeroU32::new(2).unwrap(), NonZeroU64::MAX);
        let seeds: Vec<_> = (1..=10).map(seed).collect();
        let (dir, db) = fixture(&seeds);
        let db = db.with_history_retention(retention);
        let batch = batch(1, vec![source(3, &[(1, 0.7), (2, 0.8), (4, 0.5)], false)]);
        let check = db.write_txn().unwrap();
        check_space_link(&check, &batch).unwrap();
        drop(check);
        commit(&db, &batch, 1);
        drop(db);

        let db = open(&dir, "records.redb").with_history_retention(retention);
        assert!(matches!(
            commit(&db, &batch, 1).outcome(),
            SpaceLinkOutcome::ExactRepeat(_)
        ));
        let read = db.read_txn().unwrap();
        let snapshot = HistorySnapshot::open(&read, db.history_retention(), DERIVED_AT).unwrap();
        for (slot, first, count) in [(1, 0, 1), (2, 0, 1), (3, 1, 2), (4, 0, 1), (5, 0, 0)] {
            let page = snapshot
                .page(mem(slot), None, NonZeroUsize::new(10).unwrap())
                .unwrap();
            assert_eq!(page.items.len(), count);
            assert_eq!(
                page.truncated_before.map(|position| position.parts()),
                (first > 0).then(|| (DERIVED_AT, 1, first - 1))
            );
            for (ordinal, entry) in (first..).zip(&page.items) {
                assert_eq!(entry.position.parts(), (DERIVED_AT, 1, ordinal));
                assert!(matches!(
                    entry.event.change,
                    HistoryChange::Linked { link, before: None }
                        if [link.source, link.target].contains(&mem(slot))
                ));
            }
        }
    }

    fn edge(db: &crate::MetadataDb, from: u64, kind: EdgeKind, to: u64) -> Option<EdgeData> {
        let key = EdgeKey {
            from: NodeRef::Memory(mem(from)),
            kind: EdgeKindRef::Builtin(kind),
            to: NodeRef::Memory(mem(to)),
            disambiguator: zero_disambiguator(),
        };
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(EDGES_TABLE).unwrap();
        let row = table
            .get(key.encode().as_slice())
            .unwrap()
            .map(|v| v.value());
        row
    }

    fn degree(db: &crate::MetadataDb, slot: u64, kind: EdgeKind) -> u64 {
        let rtxn = db.read_txn().unwrap();
        crate::tables::edge::list_memory_edges_from(&rtxn, mem(slot), Some(kind), 0)
            .unwrap()
            .total
    }

    fn rows(rtxn: &ReadTransaction, table: TableDefinition<&[u8], EdgeData>) -> usize {
        rtxn.open_table(table).unwrap().iter().unwrap().count()
    }

    fn queued(db: &crate::MetadataDb) -> Vec<MemoryId> {
        link_queue(&db.read_txn().unwrap(), usize::MAX).unwrap()
    }

    #[test]
    fn space_link_apply_writes_both_directions_and_settles_the_queue_in_one_txn() {
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3)]);
        let b = batch(
            0xB1,
            vec![source(1, &[], true), source(2, &[(1, 0.9)], true)],
        );
        let applied = commit(&db, &b, 40);

        let SpaceLinkOutcome::Applied(receipt) = *applied.outcome() else {
            panic!("expected Applied, got {:?}", applied.outcome());
        };
        assert_eq!(receipt.lsn(), Lsn(40));
        assert_eq!(
            (receipt.sources(), receipt.similar(), receipt.followed()),
            (2, 1, 1)
        );
        assert_eq!(
            applied.settlements(),
            &[
                SourceSettlement {
                    source: mem(1),
                    auto: LinkStageOutcome::Empty,
                    similar_written: 0,
                    temporal: LinkStageOutcome::Empty,
                    followed_written: 0,
                    stale: false,
                },
                SourceSettlement {
                    source: mem(2),
                    auto: LinkStageOutcome::Linked,
                    similar_written: 1,
                    temporal: LinkStageOutcome::Linked,
                    followed_written: 1,
                    stale: false,
                }
            ]
        );

        let rtxn = db.read_txn().unwrap();
        // SimilarTo stored both ways, each with its reverse row: four rows;
        // FollowedBy one forward and one reverse row.
        assert_eq!(rows(&rtxn, EDGES_TABLE), 3);
        assert_eq!(rows(&rtxn, EDGES_REVERSE_TABLE), 3);
        drop(rtxn);
        let similar = edge(&db, 2, EdgeKind::SimilarTo, 1).unwrap();
        assert_eq!(edge(&db, 1, EdgeKind::SimilarTo, 2).unwrap(), similar);
        assert_eq!(
            similar,
            EdgeData::new(
                0.9,
                edge_origin::AUTO_DERIVED,
                derived_by::SIMILARITY_WORKER,
                DERIVED_AT
            )
        );
        assert_eq!(
            edge(&db, 1, EdgeKind::FollowedBy, 2).unwrap(),
            succession(1)
        );
        assert!(edge(&db, 2, EdgeKind::FollowedBy, 1).is_none());
        assert_eq!(queued(&db), vec![mem(3)]);

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            read_space_link_receipt(&rtxn, identity(), [0xB1; 16]).unwrap(),
            Some(receipt)
        );
        assert_eq!(
            rtxn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
                .unwrap()
                .get(&())
                .unwrap()
                .unwrap()
                .value(),
            41
        );
        assert_eq!(
            read_space_link_receipt(&rtxn, identity(), [0xB2; 16]).unwrap(),
            None
        );
        assert!(matches!(
            read_space_link_receipt(&rtxn, other_identity(), [0xB1; 16]),
            Err(SpaceLinkError::Corruption(SpaceLinkCorruption::WrongOwner))
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_link_relink_after_restore() {
        use std::num::{NonZeroU64, NonZeroUsize};
        use std::sync::Arc;

        use crate::recovery::memory::seal_encode_payloads;
        use crate::space_settlement::{read_events, read_status, WriteEvent};
        use crate::{
            GenerationKeyState, GenerationRootKeys, PublishedSpaceRecords, SpacePlacements,
            SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
        };
        use brain_core::{RequestId, TxnId, VECTOR_DIM};
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_storage::wal::payload::{
            EncodePayload, ForgetMode, ForgetPayload, ForgetReason, RestorePayload,
            SpaceEncodePayload, SpaceLinkPayload, SpaceTransactionOperation,
            SpaceTransactionPayload,
        };
        use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};

        const CACHE: NonZeroUsize = NonZeroUsize::new(1024 * 1024).unwrap();
        let root = tempfile::tempdir().unwrap();
        let catalog =
            NamespaceCatalog::reconcile(root.path(), &[(NAMESPACE.raw(), "fixture".into())])
                .unwrap();
        let namespace_paths = catalog.lookup(NAMESPACE).unwrap();
        std::fs::create_dir_all(namespace_paths.root()).unwrap();
        let control = crate::MetadataDb::open(namespace_paths.metadata_db()).unwrap();
        let limit = NonZeroU64::MIN;
        SpacePlacements::new(control.db(), namespace_paths.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let active = {
            let mut continuation = SpacePublicationContinuation::new(
                &control,
                &catalog,
                NAMESPACE,
                &mut custody,
                &ring,
                CACHE,
                limit,
            )
            .unwrap();
            let registration = StagedSpaceRegistration::new(
                namespace_paths.uuid(),
                SpaceId::from([8; 16]),
                [4; 16],
                19,
                "fixture".into(),
                None,
            )
            .unwrap();
            let SpaceProvisionOutcome::Published(receipt) =
                continuation.provision_first(registration).unwrap()
            else {
                panic!("fresh fixture did not publish its generation");
            };
            continuation
                .active_after_publication(receipt)
                .unwrap()
                .placement()
        };
        let identity = active.intent().identity();
        let paths = SpaceGenerationPaths::new(root.path(), &namespace_paths, identity).unwrap();

        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(identity, &mut custody, &ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("expected a live generation key");
        };
        let (db, pin) = PublishedSpaceRecords::pin(&paths, active, snapshot)
            .unwrap()
            .open_clean_pinned(CACHE)
            .unwrap();
        let db = db.with_entity_keys(Arc::new(
            crate::tables::entity_mention::InMemoryEntityKeys::new([9; 32]),
        ));
        let space = identity.space();
        let encode = |slot, text| {
            let id = mem(slot);
            let sealed = seal_encode_payloads(
                db.subject_keys(RowScope::new(NAMESPACE, space))
                    .as_deref()
                    .map(|keys| keys as _),
                RowScope::new(NAMESPACE, space),
                id,
                None,
                text,
                &[0.25; VECTOR_DIM],
            )
            .unwrap();
            EncodePayload {
                sealed_source_context: Vec::new(),
                memory_id: id,
                request_id: RequestId::from([slot as u8; 16]),
                space_id: space,
                namespace_id: NAMESPACE,
                session_id: SessionId(3),
                kind: MemoryKind::Episodic,
                salience_initial: 0.3,
                embedding_model_fp: [0; 16],
                sealed_text: sealed.sealed_text,
                text_len: sealed.text_len,
                sealed_vector: sealed.sealed_vector,
                vector_dims: sealed.vector_dims,
                edges: Vec::new(),
                request_hash: [6; 32],
                response_payload: Vec::new(),
                content_hash: None,
                created_at_unix_nanos: AT + slot,
                subject: None,
                tier: 2,
            }
        };
        let transaction = |tag| TxnId(uuid::Uuid::from_bytes([tag; 16]));
        let encoded = SpaceTransactionPayload::new(
            identity,
            transaction(10),
            [(1, "first peer"), (2, "source"), (3, "second peer")]
                .into_iter()
                .chain((4..=10).map(|slot| (slot, "unlinked memory")))
                .map(|(slot, text)| {
                    SpaceEncodePayload::new(
                        identity,
                        RequestId::from([slot as u8; 16]),
                        encode(slot, text),
                    )
                    .unwrap()
                })
                .collect(),
        )
        .unwrap();
        pin.commit_space_transaction_with_keys(
            &db,
            NAMESPACE,
            active,
            Lsn(1),
            &encoded,
            &*db.subject_keys(RowScope::new(NAMESPACE, active.intent().identity().space()))
                .unwrap(),
        )
        .unwrap();

        let link = |tag, peer| {
            SpaceLinkBatch::new(
                identity,
                NAMESPACE,
                [tag; 16],
                DERIVED_AT,
                vec![source(2, &[(peer, 0.8)], false)],
            )
            .unwrap()
        };
        let tail =
            |db: &crate::MetadataDb| read_status(&db.read_txn().unwrap()).unwrap().event_tail();
        let before_first_link = tail(&db);
        let encode_root = {
            let txn = db.write_txn().unwrap();
            memory_write_root(&txn, mem(2)).unwrap().unwrap()
        };
        assert_eq!(encode_root.lsn(), 1);
        assert_eq!(
            commit(&db, &link(20, 1), 2).outcome().receipt().similar(),
            1
        );
        assert!(
            tail(&db) > before_first_link,
            "first link must advance settlement"
        );
        let (missed, events) = read_events(&db.read_txn().unwrap(), before_first_link, 16)
            .unwrap()
            .into_parts();
        assert!(missed.is_none());
        for stage in [Stage::AutoEdges, Stage::TemporalEdges] {
            let expected = memory_obligation(encode_root, mem(2), stage);
            assert!(events.iter().any(|item| {
                item.write() == encode_root
                    && matches!(item.event(), WriteEvent::Completed { obligation, .. } if obligation == expected)
            }), "{stage:?} must complete under the source's encode root");
        }
        let forget = SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id: mem(2),
                request_id: RequestId::from([30; 16]),
                space_id: space,
                namespace_id: NAMESPACE,
                mode: ForgetMode::Soft,
                reason: ForgetReason::ClientRequest,
            },
            [30; 32],
            DERIVED_AT + 1,
        )
        .unwrap();
        let restore = SpaceTransactionOperation::restore(
            RestorePayload {
                memory_id: mem(2),
                request_id: RequestId::from([40; 16]),
                space_id: space,
                namespace_id: NAMESPACE,
            },
            [40; 32],
            DERIVED_AT + 2,
        )
        .unwrap();
        for (lsn, operation) in [(3, forget), (4, restore)] {
            let record = SpaceTransactionPayload::new_group(
                identity,
                transaction(lsn as u8),
                DERIVED_AT + lsn,
                vec![operation],
            )
            .unwrap();
            pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(lsn), &record)
                .unwrap();
        }
        assert!(queued(&db).contains(&mem(2)));

        let before = tail(&db);
        let prefix = root.path().join("before-relink.redb");
        std::fs::copy(db.path(), &prefix).unwrap();
        let relink = link(21, 3);
        let live = commit(&db, &relink, 5);
        assert_eq!(live.outcome().receipt().similar(), 1);
        let notices = |db: &crate::MetadataDb| {
            let (missed, items) = read_events(&db.read_txn().unwrap(), before, 16)
                .unwrap()
                .into_parts();
            assert!(missed.is_none());
            items
        };
        let live_notices = notices(&db);
        assert_eq!(live_notices.len(), 2);
        for (offset, ((slot, at), notice)) in [(2, DERIVED_AT + 4), (3, DERIVED_AT)]
            .into_iter()
            .zip(&live_notices)
            .enumerate()
        {
            assert_eq!(notice.position(), before + offset as u64 + 1);
            assert_eq!(notice.write(), WriteKey::new(5, 0));
            assert_eq!(notice.at_unix_nanos(), Some(at));
            assert_eq!(
                notice.event(),
                WriteEvent::HistoryChanged {
                    memory_id: mem(slot).to_be_bytes(),
                    ordinal: 0,
                }
            );
        }
        assert_eq!(tail(&db), before + 2);
        pin.read_active_creation(&db, NAMESPACE, active).unwrap();

        let wal = SpaceLinkPayload::new(
            identity,
            NAMESPACE,
            [21; 16],
            DERIVED_AT,
            relink.encode_body(),
        )
        .unwrap()
        .encode();
        let record = SpaceLinkPayload::decode(&wal).unwrap();
        let replay = SpaceLinkBatch::decode(
            record.identity(),
            record.local_namespace(),
            record.batch(),
            record.derived_at_unix_nanos(),
            record.body(),
        )
        .unwrap();
        let recovered = crate::MetadataDb::open(prefix).unwrap();
        assert_eq!(commit(&recovered, &replay, 5), live);
        let live_edge = edge(&db, 2, EdgeKind::SimilarTo, 3).unwrap();
        for (from, to) in [(2, 3), (3, 2)] {
            assert_eq!(
                edge(&db, from, EdgeKind::SimilarTo, to).as_ref(),
                Some(&live_edge)
            );
            assert_eq!(
                edge(&recovered, from, EdgeKind::SimilarTo, to).as_ref(),
                Some(&live_edge)
            );
        }
        assert_eq!(notices(&recovered), live_notices);
        assert_eq!(tail(&recovered), before + 2);

        let live_positions = |db: &crate::MetadataDb, slot| {
            let read = db.read_txn().unwrap();
            let snapshot = crate::space_history::HistorySnapshot::open(
                &read,
                db.history_retention(),
                DERIVED_AT + 5,
            )
            .unwrap();
            snapshot
                .page(mem(slot), None, NonZeroUsize::new(10).unwrap())
                .unwrap()
                .items
                .into_iter()
                .filter(|entry| entry.position.parts().1 == 5)
                .map(|entry| (entry.position.parts(), entry.event))
                .collect::<Vec<_>>()
        };
        for (slot, peer, at) in [(2, 3, DERIVED_AT + 4), (3, 2, DERIVED_AT)] {
            let expected = vec![(
                (at, 5, 0),
                HistoryEvent {
                    change: HistoryChange::Linked {
                        link: HistoryLinkKey {
                            source: mem(2),
                            target: mem(3),
                            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                        },
                        before: None,
                    },
                    by_memory: Some(mem(peer)),
                    actor: None,
                },
            )];
            assert_eq!(live_positions(&db, slot), expected);
            assert_eq!(live_positions(&recovered, slot), expected);
        }
        let repeat = commit(&db, &replay, 5);
        assert!(matches!(
            repeat.outcome(),
            SpaceLinkOutcome::ExactRepeat(receipt) if receipt.lsn() == Lsn(5)
        ));
        assert_eq!(
            edge(&db, 2, EdgeKind::SimilarTo, 3).as_ref(),
            Some(&live_edge)
        );
        assert_eq!(notices(&db), live_notices);
        assert_eq!(tail(&db), before + 2);
        pin.read_active_creation(&db, NAMESPACE, active).unwrap();
    }

    #[test]
    fn memories_link_relink_after_restore_settlement_refusal_names_itself() {
        let error = link_settlement_error(SettlementError::Invalid("unknown obligation token"));
        assert!(matches!(
            error,
            SpaceLinkError::Corruption(SpaceLinkCorruption::Settlement(SettlementError::Invalid(
                "unknown obligation token"
            )))
        ));
        let message = error.to_string();
        assert!(message.contains("link settlement"));
        assert!(!message.contains("receipt encoding"));
    }

    #[test]
    fn space_link_exact_repeat_writes_nothing_and_a_conflicting_repeat_is_corruption() {
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3)]);
        let b = batch(0xB1, vec![source(2, &[(1, 0.9)], false)]);
        let first = commit(&db, &b, 40);
        // Re-queue the source: an exact repeat must still write nothing.
        put(&db, &[seed(2)]);
        let repeat = commit(&db, &b, 41);
        assert_eq!(
            repeat.outcome(),
            &SpaceLinkOutcome::ExactRepeat(*first.outcome().receipt())
        );
        assert!(repeat.settlements().is_empty());
        assert_eq!(queued(&db), vec![mem(1), mem(2), mem(3)]);

        let conflicting = batch(0xB1, vec![source(2, &[(3, 0.9)], false)]);
        let err = commit_space_link(
            db.write_txn().unwrap(),
            &conflicting,
            Lsn(42),
            db.history_retention(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            SpaceLinkError::Corruption(SpaceLinkCorruption::ConflictingRepeat)
        ));
        assert!(edge(&db, 2, EdgeKind::SimilarTo, 3).is_none());

        let foreign = SpaceLinkBatch::new(
            other_identity(),
            NAMESPACE,
            [0xB1; 16],
            DERIVED_AT,
            vec![source(2, &[(1, 0.9)], false)],
        )
        .unwrap();
        assert!(matches!(
            commit_space_link(
                db.write_txn().unwrap(),
                &foreign,
                Lsn(43),
                db.history_retention()
            )
            .unwrap_err(),
            SpaceLinkError::Corruption(SpaceLinkCorruption::WrongOwner)
        ));
        assert!(matches!(
            commit_space_link(db.write_txn().unwrap(), &b, Lsn(0), db.history_retention())
                .unwrap_err(),
            SpaceLinkError::MissingLsn
        ));
    }

    #[test]
    fn space_link_inactive_or_unqueued_source_is_stale_and_writes_no_edge() {
        let mut forgotten = seed(2);
        forgotten.active = false;
        let mut unqueued = seed(3);
        unqueued.queued = false;
        let (_dir, db) = fixture(&[seed(1), forgotten, unqueued, seed(4)]);
        let b = batch(
            0xB1,
            vec![
                source(2, &[(1, 0.9)], true),
                source(3, &[(1, 0.9)], true),
                source(5, &[(1, 0.9)], false),
            ],
        );
        let applied = commit(&db, &b, 40);
        let stale: Vec<_> = applied
            .settlements()
            .iter()
            .map(|s| {
                (
                    s.source(),
                    s.is_stale(),
                    s.auto(),
                    s.temporal(),
                    s.similar_written(),
                )
            })
            .collect();
        assert_eq!(
            stale,
            [2, 3, 5].map(|slot| (
                mem(slot),
                true,
                LinkStageOutcome::Empty,
                LinkStageOutcome::Empty,
                0
            ))
        );
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            rtxn.open_table(EDGES_TABLE)
                .map(|t| t.iter().unwrap().count())
                .unwrap_or(0),
            0
        );
        drop(rtxn);
        // The forgotten source's queue row is settled; the others stay.
        assert_eq!(queued(&db), vec![mem(1), mem(4)]);
    }

    #[test]
    fn space_link_drops_peers_of_another_subject_space_or_state() {
        let mut bob = seed(2);
        bob.subject = Some(BOB);
        let mut nobody = seed(3);
        nobody.subject = None;
        let mut forgotten = seed(4);
        forgotten.active = false;
        let mut sibling = seed(5);
        sibling.space = other_identity().space();
        let late = seed(9);
        let (_dir, db) = fixture(&[
            seed(1),
            bob,
            nobody,
            forgotten,
            sibling,
            seed(6),
            late,
            seed(8),
        ]);
        let b = batch(
            0xB1,
            vec![
                source(
                    8,
                    &[(2, 0.9), (3, 0.9), (4, 0.9), (5, 0.9), (7, 0.9), (6, 0.9)],
                    true,
                ),
                source(6, &[], true),
            ],
        );
        let applied = commit(&db, &b, 40);
        let s = applied.settlements();
        assert_eq!(s[0].similar_written(), 1);
        assert_eq!(s[0].auto(), LinkStageOutcome::Linked);
        // Placed first, 8 has no neighbour yet; 6, placed after it in the
        // record, comes before it in event time and links to it.
        assert_eq!(s[0].temporal(), LinkStageOutcome::Empty);
        assert_eq!(s[1].temporal(), LinkStageOutcome::Linked);
        assert_eq!(s[1].auto(), LinkStageOutcome::Empty);
        assert!(edge(&db, 8, EdgeKind::SimilarTo, 6).is_some());
        for peer in [2, 3, 4, 5, 7] {
            assert!(edge(&db, 8, EdgeKind::SimilarTo, peer).is_none(), "{peer}");
        }
        assert_eq!(
            edge(&db, 6, EdgeKind::FollowedBy, 8).unwrap(),
            succession(2)
        );
        // Memory 9 was never placed; Bob's memory is on another timeline.
        assert!(edge(&db, 8, EdgeKind::FollowedBy, 9).is_none());
        assert!(edge(&db, 2, EdgeKind::FollowedBy, 6).is_none());

        // A memory of no subject links only to memories of no subject.
        let mut nobody_too = seed(10);
        nobody_too.subject = None;
        put(&db, &[nobody_too]);
        let b = batch(
            0xB2,
            vec![
                source(3, &[], true),
                source(10, &[(3, 0.7), (1, 0.7)], true),
            ],
        );
        let applied = commit(&db, &b, 41);
        assert_eq!(applied.settlements()[1].similar_written(), 1);
        assert!(edge(&db, 10, EdgeKind::SimilarTo, 3).is_some());
        assert_eq!(
            edge(&db, 3, EdgeKind::FollowedBy, 10).unwrap(),
            succession(7)
        );
        assert!(edge(&db, 8, EdgeKind::FollowedBy, 10).is_none());
    }

    #[test]
    fn space_link_degree_caps_hold_on_both_endpoints_across_records() {
        const HUB: u64 = 1;
        let seeds: Vec<Seed> = (1..=25).map(seed).collect();
        let (_dir, db) = fixture(&seeds);
        // Sixteen records, one per source, each linking to the hub.
        for (i, slot) in (2..=17u64).enumerate() {
            let applied = commit(
                &db,
                &batch(0x10 + i as u8, vec![source(slot, &[(HUB, 0.9)], false)]),
                40 + i as u64,
            );
            assert_eq!(applied.settlements()[0].similar_written(), 1);
        }
        assert_eq!(degree(&db, HUB, EdgeKind::SimilarTo), 16);
        // The hub as peer: refused at the peer endpoint, the other peer kept.
        let applied = commit(
            &db,
            &batch(0x30, vec![source(18, &[(HUB, 0.9), (19, 0.9)], false)]),
            60,
        );
        assert_eq!(applied.settlements()[0].similar_written(), 1);
        assert!(edge(&db, 18, EdgeKind::SimilarTo, HUB).is_none());
        // The hub as source: refused at the source endpoint.
        let applied = commit(
            &db,
            &batch(0x31, vec![source(HUB, &[(20, 0.9)], false)]),
            61,
        );
        assert_eq!(applied.settlements()[0].similar_written(), 0);
        assert_eq!(applied.settlements()[0].auto(), LinkStageOutcome::Empty);
        assert!(edge(&db, 20, EdgeKind::SimilarTo, HUB).is_none());
        assert_eq!(degree(&db, HUB, EdgeKind::SimilarTo), 16);
        assert_eq!(degree(&db, 20, EdgeKind::SimilarTo), 0);
    }

    #[test]
    fn client_links_never_block_succession() {
        let seeds: Vec<Seed> = (1..=12)
            .map(|slot| Seed {
                queued: slot <= 2,
                ..seed(slot)
            })
            .collect();
        let (_dir, db) = fixture(&seeds);
        // However many FollowedBy edges a client gives the predecessor, its
        // timeline successor is still linked.
        for to in 3..=12 {
            explicit_link(&db, 1, to);
        }
        let sources = vec![source(1, &[], true), source(2, &[], true)];
        let applied = commit(&db, &batch(0x32, sources), 62);
        assert_eq!(
            edge(&db, 1, EdgeKind::FollowedBy, 2).unwrap(),
            succession(1)
        );
        assert_eq!(applied.outcome().receipt().followed(), 1);
        assert_eq!(degree(&db, 1, EdgeKind::FollowedBy), 11);
        for to in 3..=12 {
            assert!(
                edge(&db, 1, EdgeKind::FollowedBy, to).is_some(),
                "the client's link to {to} is left as written"
            );
        }
    }

    fn dump(db: &crate::MetadataDb) -> Vec<(String, Vec<u8>, Vec<u8>)> {
        let rtxn = db.read_txn().unwrap();
        let mut out = Vec::new();
        for (name, table) in [("edges", EDGES_TABLE), ("reverse", EDGES_REVERSE_TABLE)] {
            for entry in rtxn.open_table(table).unwrap().iter().unwrap() {
                let (k, v) = entry.unwrap();
                let v = v.value();
                let mut value = v.weight.to_bits().to_be_bytes().to_vec();
                value.extend([v.origin, v.derived_by]);
                value.extend(v.created_at_unix_nanos.to_be_bytes());
                out.push((name.into(), k.value().to_vec(), value));
            }
        }
        for entry in rtxn.open_table(QUEUE).unwrap().iter().unwrap() {
            let (k, v) = entry.unwrap();
            out.push((
                "queue".into(),
                k.value().to_vec(),
                v.value().to_be_bytes().to_vec(),
            ));
        }
        for entry in rtxn.open_table(RECEIPTS).unwrap().iter().unwrap() {
            let (k, v) = entry.unwrap();
            out.push(("receipt".into(), k.value().to_vec(), v.value().to_vec()));
        }
        let lsn = rtxn
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .get(&())
            .unwrap()
            .unwrap()
            .value();
        out.push(("next_lsn".into(), Vec::new(), lsn.to_be_bytes().to_vec()));
        out
    }

    #[test]
    fn space_link_apply_to_a_copy_of_the_db_leaves_identical_rows() {
        let dir = tempfile::tempdir().unwrap();
        let mut forgotten = seed(4);
        forgotten.active = false;
        {
            let db = open(&dir, "a.redb");
            put(
                &db,
                &[seed(1), seed(2), seed(3), forgotten, seed(5), seed(6)],
            );
        }
        std::fs::copy(dir.path().join("a.redb"), dir.path().join("b.redb")).unwrap();
        let records = [
            batch(
                0xC1,
                vec![
                    source(2, &[(1, 0.91), (3, 0.88)], true),
                    source(3, &[(1, 0.86), (2, 0.88)], true),
                ],
            ),
            batch(0xC2, vec![source(5, &[(4, 0.9), (6, 0.87)], true)]),
            batch(0xC3, vec![source(6, &[(5, 0.87)], true)]),
        ];
        let mut settled = Vec::new();
        for name in ["a.redb", "b.redb"] {
            let db = open(&dir, name);
            let mut results = Vec::new();
            for (i, record) in records.iter().enumerate() {
                results.push(commit(&db, record, 100 + i as u64));
            }
            // Replaying the whole sequence again is an exact repeat each time.
            for (i, record) in records.iter().enumerate() {
                let again = commit(&db, record, 200 + i as u64);
                assert!(matches!(again.outcome(), SpaceLinkOutcome::ExactRepeat(_)));
            }
            settled.push((results, dump(&db)));
        }
        let (a, b) = (&settled[0], &settled[1]);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert!(a.1.iter().any(|(t, _, _)| t == "edges"));
        // The pair 2-3 was linked by its first source; the second found it.
        assert_eq!(a.0[0].settlements()[1].similar_written(), 1);
    }

    #[test]
    fn space_link_check_matches_commit_and_persists_nothing() {
        let (_dir, db) = fixture(&[seed(1), seed(2)]);
        let b = batch(0xB1, vec![source(2, &[(1, 0.9)], true)]);
        let txn = db.write_txn().unwrap();
        let checked = check_space_link(&txn, &b).unwrap();
        drop(txn);
        assert!(edge(&db, 2, EdgeKind::SimilarTo, 1).is_none());
        assert_eq!(queued(&db), vec![mem(1), mem(2)]);
        let committed = commit(&db, &b, 40);
        assert_eq!(checked.settlements(), committed.settlements());
    }

    #[test]
    fn space_link_queue_keeps_the_first_instant_and_lists_bounded() {
        let (_dir, db) = fixture(&[]);
        assert!(queued(&db).is_empty());
        let txn = db.write_txn().unwrap();
        assert!(link_queue_enqueue(&txn, mem(3), 10).unwrap());
        assert!(!link_queue_enqueue(&txn, mem(3), 20).unwrap());
        assert!(link_queue_enqueue(&txn, mem(1), 30).unwrap());
        txn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            rtxn.open_table(QUEUE)
                .unwrap()
                .get(mem(3).to_be_bytes())
                .unwrap()
                .unwrap()
                .value(),
            10
        );
        assert_eq!(link_queue(&rtxn, 1).unwrap(), vec![mem(1)]);
        assert_eq!(link_queue(&rtxn, 8).unwrap(), vec![mem(1), mem(3)]);
        assert!(link_queue(&rtxn, 0).unwrap().is_empty());
    }

    #[test]
    fn space_link_body_round_trips_and_refuses_any_other_bytes() {
        let b = SpaceLinkBatch::planned(
            identity(),
            NAMESPACE,
            [0xB1; 16],
            DERIVED_AT,
            Some(policy()),
            vec![
                source(2, &[(1, 0.9), (3, 1.0)], true),
                SourceLinks::new(
                    mem(4),
                    LinkStageOutcome::Failed(LinkFailure::SpaceTooLarge),
                    Vec::new(),
                    LinkStageOutcome::Failed(LinkFailure::Disabled),
                )
                .unwrap(),
                SourceLinks::new(
                    mem(5),
                    LinkStageOutcome::Failed(LinkFailure::NoVector),
                    Vec::new(),
                    LinkStageOutcome::Empty,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let body = b.encode_body();
        let decode = |bytes: &[u8]| {
            SpaceLinkBatch::decode(identity(), NAMESPACE, [0xB1; 16], DERIVED_AT, bytes)
        };
        assert_eq!(decode(&body).unwrap(), b);

        let mut trailing = body.clone();
        trailing.push(0);
        assert_eq!(decode(&trailing), Err(SpaceLinkInvalid::BodyEncoding));
        assert_eq!(
            decode(&body[..body.len() - 1]),
            Err(SpaceLinkInvalid::BodyEncoding)
        );
        assert_eq!(decode(&[]), Err(SpaceLinkInvalid::BodyEncoding));
        // The policy presence byte and its 13-byte encoding lead the body.
        let header = 1 + 13;
        let mut outcome = body.clone();
        outcome[header + 2 + 16] = 9;
        assert_eq!(decode(&outcome), Err(SpaceLinkInvalid::BodyEncoding));
        let mut nan = body.clone();
        let weight_at = header + 2 + 16 + 2 + 16;
        nan[weight_at..weight_at + 4].copy_from_slice(&f32::NAN.to_bits().to_be_bytes());
        assert_eq!(decode(&nan), Err(SpaceLinkInvalid::Weight));
        let mut presence = body.clone();
        presence[0] = 2;
        assert_eq!(decode(&presence), Err(SpaceLinkInvalid::BodyEncoding));
        let mut weight_min = body.clone();
        weight_min[1 + 8..1 + 12].copy_from_slice(&2.0f32.to_bits().to_be_bytes());
        assert_eq!(decode(&weight_min), Err(SpaceLinkInvalid::BodyEncoding));
        let mut unplaced = body.clone();
        drop(unplaced.splice(..header, [0]));
        assert_eq!(
            decode(&unplaced),
            Err(SpaceLinkInvalid::TemporalWithoutPolicy)
        );
        assert_eq!(decode(&[0, 0, 0]), Err(SpaceLinkInvalid::EmptyBatch));
        assert_eq!(decode(&body).unwrap().temporal(), Some(&policy()));
        // The digest binds the header fields as well as the body.
        let other_time =
            SpaceLinkBatch::decode(identity(), NAMESPACE, [0xB1; 16], DERIVED_AT + 1, &body)
                .unwrap();
        assert_ne!(other_time.digest(), b.digest());
    }

    #[test]
    fn space_link_constructors_refuse_every_invalid_value() {
        use SpaceLinkInvalid as E;
        let ok = || vec![source(2, &[(1, 0.9)], false)];
        let new = |ns, id, at, sources| SpaceLinkBatch::new(identity(), ns, id, at, sources);
        assert_eq!(
            new(NamespaceId::SYSTEM, [1; 16], 1, ok()),
            Err(E::SystemNamespace)
        );
        assert_eq!(new(NAMESPACE, [0; 16], 1, ok()), Err(E::NilBatch));
        assert_eq!(new(NAMESPACE, [1; 16], 0, ok()), Err(E::ZeroTime));
        assert_eq!(new(NAMESPACE, [1; 16], 1, Vec::new()), Err(E::EmptyBatch));
        let many: Vec<SourceLinks> = (1..=33).map(|s| source(s, &[], false)).collect();
        assert_eq!(
            new(NAMESPACE, [1; 16], 1, many),
            Err(E::TooManySources { len: 33 })
        );
        assert_eq!(
            new(
                NAMESPACE,
                [1; 16],
                1,
                vec![source(2, &[], false), source(2, &[], false)]
            ),
            Err(E::DuplicateSource(mem(2)))
        );
        let foreign = MemoryId::pack(8, 1, 1);
        let with_foreign_peer = SourceLinks::new(
            mem(2),
            LinkStageOutcome::Linked,
            vec![SimilarLink::new(foreign, 0.9).unwrap()],
            LinkStageOutcome::Empty,
        )
        .unwrap();
        assert_eq!(
            new(NAMESPACE, [1; 16], 1, vec![with_foreign_peer]),
            Err(E::ForeignMemory(foreign))
        );
        assert_eq!(
            new(NAMESPACE, [1; 16], 1, vec![source(2, &[], true)]),
            Err(E::TemporalWithoutPolicy)
        );

        assert_eq!(
            SimilarLink::new(MemoryId::from_raw(0), 0.5),
            Err(E::NilMemory)
        );
        for w in [0.0, -0.0, -0.5, 1.01, f32::NAN, f32::INFINITY] {
            assert_eq!(SimilarLink::new(mem(1), w), Err(E::Weight), "{w}");
        }

        let src = |auto, peers: &[(u64, f32)], temporal| {
            SourceLinks::new(mem(2), auto, similar(peers), temporal)
        };
        use LinkStageOutcome::{Empty, Failed, Linked};
        assert_eq!(src(Linked, &[], Empty), Err(E::OutcomeMismatch));
        assert_eq!(src(Empty, &[(1, 0.9)], Empty), Err(E::OutcomeMismatch));
        assert!(src(Empty, &[], Linked).is_ok());
        for refused in [LinkFailure::SpaceTooLarge, LinkFailure::NoVector] {
            assert_eq!(src(Empty, &[], Failed(refused)), Err(E::TemporalOutcome));
        }
        assert_eq!(src(Linked, &[(2, 0.9)], Empty), Err(E::SelfEdge(mem(2))));
        assert_eq!(
            src(Linked, &[(1, 0.9), (1, 0.8)], Empty),
            Err(E::DuplicatePeer(mem(1)))
        );
        let nine: Vec<(u64, f32)> = (10..19).map(|s| (s, 0.9)).collect();
        assert_eq!(src(Linked, &nine, Empty), Err(E::TooManySimilar { len: 9 }));
        assert_eq!(SourceLinks::empty(MemoryId::from_raw(0)), Err(E::NilMemory));

        assert_eq!(AutoEdgePolicy::new(0), Err(E::TopK));
        assert_eq!(AutoEdgePolicy::new(9), Err(E::TopK));
        let auto = AutoEdgePolicy::new(MAX_SIMILAR_PER_SOURCE).unwrap();
        assert_eq!(auto.top_k(), 8);
        assert_eq!(SuccessionPolicy::new(0, 0.1, false), Err(E::Window));
        assert_eq!(SuccessionPolicy::new(u64::MAX, 0.1, false), Err(E::Window));
        for w in [0.0, 1.0, f32::NAN] {
            assert_eq!(SuccessionPolicy::new(1800, w, false), Err(E::WeightMin));
        }
        for cross_session in [false, true] {
            let policy = SuccessionPolicy::new(60, 0.2, cross_session).unwrap();
            assert_eq!(SuccessionPolicy::decode(&policy.encode()), Some(policy));
        }
        let mut bytes = policy().encode();
        bytes[12] = 2;
        assert_eq!(SuccessionPolicy::decode(&bytes), None);
        assert_eq!(SuccessionPolicy::decode(&[0; 13]), None);
        let pairs = || SourceLinks::empty(mem(1)).unwrap();
        assert_eq!(
            pairs().with_unrelated(vec![0.1; SAMPLE + 1]),
            Err(E::TooManyPairs { len: SAMPLE + 1 })
        );
        for cosine in [1.5, -1.5, f32::NAN] {
            assert_eq!(pairs().with_unrelated(vec![cosine]), Err(E::PairCosine));
        }
    }

    #[test]
    fn space_link_temporal_weight_decays_linearly_inside_the_window() {
        let policy = SuccessionPolicy::new(1800, 0.1, true).unwrap();
        let window = policy.window_nanos();
        assert_eq!(window, 1_800_000_000_000);
        assert_eq!(policy.weight_at(0), Some(1.0));
        assert_eq!(policy.weight_at(window), Some(0.1));
        let half = policy.weight_at(window / 2).unwrap();
        assert!((half - 0.55).abs() < 1e-6, "{half}");
        assert_eq!(policy.weight_at(window + 1), None);
        let both = SpaceLinkPolicy::new(None, Some(policy));
        assert!(both.auto().is_none());
        assert_eq!(both.temporal(), Some(&policy));
        assert!(policy.cross_session());
        // Every weight the policy yields lies in [weight_min, 1].
        for gap in [0, 1, window / 3, window] {
            let weight = policy.weight_at(gap).unwrap();
            assert!((policy.weight_min()..=1.0).contains(&weight), "{weight}");
        }
    }

    fn explicit_link(db: &crate::MetadataDb, from: u64, to: u64) {
        let txn = db.write_txn().unwrap();
        scoped_writer(&txn)
            .link(
                NodeRef::Memory(mem(from)),
                EdgeKindRef::Builtin(EdgeKind::FollowedBy),
                NodeRef::Memory(mem(to)),
                zero_disambiguator(),
                &crate::tables::edge::client_edge_data(0.5, edge_origin::EXPLICIT, AT),
            )
            .unwrap();
        txn.commit().unwrap();
    }

    fn scoped_writer(txn: &WriteTransaction) -> ScopedEdgeWriter<'_> {
        ScopedEdgeWriter::new(
            txn,
            RowScope::new(NAMESPACE, identity().space()),
            identity(),
        )
        .unwrap()
    }

    fn unlink(db: &crate::MetadataDb, memories: &[u64]) -> DerivedUnlink {
        let ids: Vec<MemoryId> = memories.iter().map(|slot| mem(*slot)).collect();
        let txn = db.write_txn().unwrap();
        let removed = unlink_derived_memory_edges(&txn, &scoped_writer(&txn), &ids).unwrap();
        txn.commit().unwrap();
        removed
    }

    fn link_counts(db: &crate::MetadataDb, slot: u64) -> (u64, u64) {
        let counts = crate::read_memory_counts(
            &db.read_txn().unwrap(),
            RowScope::new(NAMESPACE, identity().space()),
            identity(),
            identity(),
            mem(slot),
        )
        .unwrap();
        (counts.links_in(), counts.links_out())
    }

    /// The `ContinuedBy` edge assertion publication derives when `to` is the
    /// next memory of `from`'s thread.
    fn thread_link(db: &crate::MetadataDb, from: u64, to: u64) {
        let txn = db.write_txn().unwrap();
        scoped_writer(&txn)
            .link(
                NodeRef::Memory(mem(from)),
                EdgeKindRef::Builtin(EdgeKind::ContinuedBy),
                NodeRef::Memory(mem(to)),
                zero_disambiguator(),
                &thread(),
            )
            .unwrap();
        txn.commit().unwrap();
    }

    fn thread() -> EdgeData {
        EdgeData::new(
            1.0,
            edge_origin::AUTO_DERIVED,
            derived_by::ASSERTION_LINKS,
            AT,
        )
    }

    #[test]
    fn a_pair_that_continues_one_thread_also_gains_its_timeline_link_and_keeps_both() {
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3), seed(4)]);
        thread_link(&db, 1, 2);
        explicit_link(&db, 3, 4);
        commit(
            &db,
            &batch(0xB3, (1..=4).map(|slot| source(slot, &[], true)).collect()),
            40,
        );
        assert_eq!(
            edge(&db, 1, EdgeKind::FollowedBy, 2).unwrap(),
            succession(1)
        );
        assert_eq!(edge(&db, 1, EdgeKind::ContinuedBy, 2).unwrap(), thread());
        assert_eq!(
            edge(&db, 2, EdgeKind::FollowedBy, 3).unwrap(),
            succession(1)
        );
        assert_eq!(
            edge(&db, 3, EdgeKind::FollowedBy, 4).unwrap().origin,
            edge_origin::EXPLICIT,
            "a client's edge stays the client's"
        );
        assert_eq!(
            link_counts(&db, 1),
            (0, 2),
            "the thread link and the timeline link are two links"
        );
    }

    #[test]
    fn retiring_a_timeline_link_leaves_the_thread_link_of_the_same_pair() {
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3)]);
        thread_link(&db, 1, 3);
        commit(
            &db,
            &batch(0xB4, vec![source(1, &[], true), source(3, &[], true)]),
            40,
        );
        assert_eq!(
            edge(&db, 1, EdgeKind::FollowedBy, 3).unwrap(),
            succession(2)
        );
        commit(&db, &batch(0xB5, vec![source(2, &[], true)]), 41);
        assert!(
            edge(&db, 1, EdgeKind::FollowedBy, 3).is_none(),
            "memory 2 lies between them on the timeline"
        );
        assert_eq!(edge(&db, 1, EdgeKind::ContinuedBy, 3).unwrap(), thread());
        assert_eq!(
            edge(&db, 1, EdgeKind::FollowedBy, 2).unwrap(),
            succession(1)
        );
        assert_eq!(
            edge(&db, 2, EdgeKind::FollowedBy, 3).unwrap(),
            succession(1)
        );
    }

    #[test]
    fn thread_links_leave_a_predecessor_room_for_its_timeline_link() {
        let mut seeds = vec![seed(1), seed(2)];
        seeds.extend((4..=12).map(|slot| Seed {
            queued: false,
            ..seed(slot)
        }));
        let (_dir, db) = fixture(&seeds);
        for to in 4..=12 {
            thread_link(&db, 1, to);
        }
        commit(
            &db,
            &batch(0xB6, vec![source(1, &[], true), source(2, &[], true)]),
            40,
        );
        assert_eq!(
            edge(&db, 1, EdgeKind::FollowedBy, 2).unwrap(),
            succession(1)
        );
        assert_eq!(degree(&db, 1, EdgeKind::ContinuedBy), 9);
    }

    #[test]
    fn memories_count_links_derived_link_batch() {
        let (_dir, db) = fixture(&std::array::from_fn::<_, 10, _>(|i| seed(i as u64 + 1)));
        let record = batch(1, vec![source(1, &[], true), source(2, &[(1, 0.9)], true)]);
        let applied = commit(&db, &record, 40);
        assert_eq!(applied.outcome().receipt().similar(), 1);
        assert_eq!(applied.outcome().receipt().followed(), 1);
        assert_eq!(link_counts(&db, 1), (1, 2));
        assert_eq!(link_counts(&db, 2), (2, 1));

        assert!(matches!(
            commit(&db, &record, 41).outcome(),
            SpaceLinkOutcome::ExactRepeat(_)
        ));
        assert_eq!(link_counts(&db, 1), (1, 2));
        assert_eq!(link_counts(&db, 2), (2, 1));
    }

    #[test]
    fn memories_count_links_derived_unlink() {
        let (_dir, db) = fixture(&std::array::from_fn::<_, 10, _>(|i| seed(i as u64 + 1)));
        explicit_link(&db, 2, 3);
        let before = link_counts(&db, 2);
        assert_eq!(before, (0, 1));
        commit(
            &db,
            &batch(1, vec![source(1, &[], true), source(2, &[(1, 0.9)], true)]),
            40,
        );
        assert_eq!(link_counts(&db, 2), (2, 2));
        assert_eq!(unlink(&db, &[1]).edges(), 3);
        assert_eq!(link_counts(&db, 2), before);
        assert_eq!(unlink(&db, &[1]), DerivedUnlink::default());
        assert_eq!(link_counts(&db, 2), before);
    }

    #[test]
    fn memories_count_links_derived_erasure_repairs() {
        let (_dir, db) = fixture(&std::array::from_fn::<_, 10, _>(|i| seed(i as u64 + 1)));
        let record = batch(1, vec![source(1, &[], true), source(2, &[], true)]);
        commit(&db, &record, 40);
        let txn = db.write_txn().unwrap();
        crate::apply_memory_count_delta(
            &txn,
            record.scope(),
            identity(),
            mem(2),
            crate::MemoryCountDelta::new(0, 0, 0, -1, 0),
        )
        .unwrap();
        txn.commit().unwrap();

        let txn = db.write_txn().unwrap();
        let removed = unlink_derived_memory_edges(&txn, &scoped_writer(&txn), &[mem(1)]).unwrap();
        assert_eq!(removed.edges(), 1);
        txn.commit().unwrap();
        assert!(edge(&db, 1, EdgeKind::FollowedBy, 2).is_none());
        assert_eq!(
            crate::MemoryCounts::dirty_memories(&db.read_txn().unwrap(), record.scope(), 10)
                .unwrap(),
            [mem(2)]
        );
        assert_eq!(link_counts(&db, 1), (0, 0));
        assert_eq!(link_counts(&db, 2), (0, 0));
    }

    #[test]
    fn unlink_removes_every_derived_edge_of_the_set_in_both_indexes_and_dequeues_it() {
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3), seed(4), seed(5)]);
        commit(
            &db,
            &batch(
                0xC1,
                vec![source(1, &[], true), source(2, &[(1, 0.9)], true)],
            ),
            40,
        );
        commit(
            &db,
            &batch(
                0xC2,
                vec![source(3, &[], true), source(4, &[(3, 0.7)], true)],
            ),
            41,
        );
        explicit_link(&db, 1, 3);
        assert_eq!(queued(&db), vec![mem(5)]);

        let removed = unlink(&db, &[1, 5]);
        assert_eq!((removed.edges(), removed.dequeued()), (3, 1));
        assert!(edge(&db, 1, EdgeKind::SimilarTo, 2).is_none());
        assert!(edge(&db, 2, EdgeKind::SimilarTo, 1).is_none());
        assert!(edge(&db, 1, EdgeKind::FollowedBy, 2).is_none());
        assert_eq!(degree(&db, 2, EdgeKind::SimilarTo), 0);
        let rtxn = db.read_txn().unwrap();
        for anchor in [1, 2] {
            let incoming = crate::tables::edge::list_memory_edges_to(&rtxn, mem(anchor), None, 0)
                .unwrap()
                .rows;
            let derived: Vec<_> = incoming
                .iter()
                .filter(|(_, _, data)| data.origin == edge_origin::AUTO_DERIVED)
                .collect();
            assert!(derived.is_empty(), "reverse rows of {anchor}: {derived:?}");
        }
        drop(rtxn);

        // The explicit edge and the other memories' derived edges stay.
        assert_eq!(
            edge(&db, 1, EdgeKind::FollowedBy, 3).unwrap().origin,
            edge_origin::EXPLICIT
        );
        assert!(edge(&db, 4, EdgeKind::SimilarTo, 3).is_some());
        assert!(edge(&db, 3, EdgeKind::SimilarTo, 4).is_some());
        assert!(edge(&db, 2, EdgeKind::FollowedBy, 3).is_some());
        assert!(edge(&db, 3, EdgeKind::FollowedBy, 4).is_some());
        assert!(queued(&db).is_empty());

        // A repeat removes nothing.
        assert_eq!(unlink(&db, &[1, 5]), DerivedUnlink::default());
    }

    #[test]
    fn unlink_of_both_endpoints_counts_each_stored_row_once() {
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3)]);
        commit(
            &db,
            &batch(
                0xC3,
                vec![source(1, &[], true), source(2, &[(1, 0.9)], true)],
            ),
            40,
        );
        let removed = unlink(&db, &[1, 2, 3]);
        assert_eq!((removed.edges(), removed.dequeued()), (3, 1));
        let rtxn = db.read_txn().unwrap();
        assert_eq!(rows(&rtxn, EDGES_TABLE), 0);
        assert_eq!(rows(&rtxn, EDGES_REVERSE_TABLE), 0);
    }
    #[test]
    fn applying_a_record_folds_its_arbitrary_pair_cosines_into_the_calibration_once() {
        use crate::space_similarity::read_calibration;
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3)]);
        let cosines: Vec<f32> = (0..SAMPLE)
            .map(|i| i as f32 / SAMPLE as f32 - 0.5)
            .collect();
        let planned = source(2, &[], false)
            .with_unrelated(cosines.clone())
            .unwrap();
        let b = batch(0xE1, vec![planned]);
        let decoded = SpaceLinkBatch::decode(
            identity(),
            NAMESPACE,
            [0xE1; 16],
            DERIVED_AT,
            &b.encode_body(),
        )
        .unwrap();
        assert_eq!(decoded, b);

        commit(&db, &b, 50);
        commit(&db, &b, 51);
        let rtxn = db.read_txn().unwrap();
        let stored = read_calibration(&rtxn, [0; 16], SimilarityPopulation::MemoryText).unwrap();
        assert_eq!(stored.observed(), SAMPLE as u64);
        assert!(stored.related(1.0));
        assert!(!stored.related(*cosines.last().unwrap()));
    }

    fn consolidation_queued_rows(db: &crate::MetadataDb) -> Vec<(MemoryId, u64)> {
        consolidation_queue(&db.read_txn().unwrap(), usize::MAX).unwrap()
    }

    #[test]
    fn space_link_written_similar_edge_queues_both_endpoints_for_consolidation() {
        let bob = Seed {
            subject: Some(BOB),
            ..seed(5)
        };
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3), seed(4), bob, seed(6)]);
        let empty = batch(0xD0, vec![source(6, &[], false)]);
        assert!(!empty.queues_consolidation());
        assert_eq!(commit(&db, &empty, 39).consolidation_queued(), 0);
        assert!(consolidation_queued_rows(&db).is_empty());

        let b = batch(
            0xD1,
            vec![source(
                2,
                &[(1, 0.9), (3, 0.86), (4, 0.85), (5, 0.95)],
                false,
            )],
        );
        assert!(b.queues_consolidation());
        let applied = commit(&db, &b, 40);
        assert_eq!(applied.settlements()[0].similar_written(), 3);
        assert_eq!(applied.consolidation_queued(), 4);
        // Every written peer is queued; the other subject's peer is neither
        // linked nor queued.
        assert!(edge(&db, 2, EdgeKind::SimilarTo, 4).is_some());
        assert!(edge(&db, 2, EdgeKind::SimilarTo, 5).is_none());
        let all_four = vec![
            (mem(1), DERIVED_AT),
            (mem(2), DERIVED_AT),
            (mem(3), DERIVED_AT),
            (mem(4), DERIVED_AT),
        ];
        assert_eq!(consolidation_queued_rows(&db), all_four);

        // An exact repeat queues nothing.
        assert_eq!(commit(&db, &b, 41).consolidation_queued(), 0);

        // A later strong edge between queued memories keeps their instants.
        let later = SpaceLinkBatch::new(
            identity(),
            NAMESPACE,
            [0xD2; 16],
            DERIVED_AT + 9,
            vec![source(1, &[(3, 0.97)], false)],
        )
        .unwrap();
        let applied = commit(&db, &later, 42);
        assert_eq!(applied.settlements()[0].similar_written(), 1);
        assert_eq!(applied.consolidation_queued(), 0);
        assert_eq!(consolidation_queued_rows(&db), all_four);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            consolidation_queue(&rtxn, 1).unwrap(),
            vec![(mem(1), DERIVED_AT)]
        );
        assert!(consolidation_queue(&rtxn, 0).unwrap().is_empty());
    }

    #[test]
    fn space_link_consolidation_queue_settles_by_removal_and_by_unlink() {
        let (_dir, db) = fixture(&[seed(1), seed(2), seed(3), seed(4)]);
        commit(
            &db,
            &batch(
                0xD3,
                vec![source(2, &[(1, 0.9)], false), source(4, &[(3, 0.9)], false)],
            ),
            40,
        );
        assert_eq!(consolidation_queued_rows(&db).len(), 4);

        let txn = db.write_txn().unwrap();
        assert_eq!(
            consolidation_queue_remove(&txn, &[mem(3), mem(3), mem(9)]).unwrap(),
            1
        );
        txn.commit().unwrap();

        unlink(&db, &[1, 3]);
        assert_eq!(
            consolidation_queued_rows(&db),
            vec![(mem(2), DERIVED_AT), (mem(4), DERIVED_AT)]
        );
        assert_eq!(unlink(&db, &[1, 3]), DerivedUnlink::default());
    }
}
