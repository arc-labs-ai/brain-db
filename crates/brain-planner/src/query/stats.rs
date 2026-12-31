//! Per-space statistics the planner reads to choose access strategies and estimate rows.
//!
//! These are values only: the caller reads them from the space and passes them in, so
//! planning performs no storage read.

use std::collections::BTreeMap;

use brain_core::{EntityId, EntityTypeId, MemoryId, PredicateId, StatementId};
use brain_metadata::query_access::{ClaimEnd, EntityBinding, IndexKey, ReadWork, ScopedRead};
use brain_metadata::space_stats::{
    CountPopulation, IndexEstimate, ObservedPrefixCount, PhysicalPrefix, PrefixPublication,
    PrefixReader, PublishedCount,
};
use brain_metadata::RowScope;
use brain_storage::wal::Lsn;

use crate::config::PlannerConfig;
use crate::recall_limits::LEXICAL_CANDIDATES;

use super::budget::{Estimate, QueryBudget};
use super::vector_access::VectorAccessStats;
use super::{
    IdentityType, QueryScope, ReadSource, RelationOccurrence, RowPlanError, Scalar, ScalarType,
    SeekConstraint, Var,
};

/// Constraints on a single enrolled candidate stream.
#[derive(Clone, Copy)]
pub enum RowAccessBounds<'a> {
    Seek(Option<&'a SeekConstraint>),
    Lookup {
        fixed: &'a [(Var, Scalar)],
        keys: &'a [Var],
    },
}

/// The storage coordinates supplied by an adapter for one relation occurrence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowAccessKey {
    AssertionRelations,
    AssertionEndpoint {
        end: brain_metadata::relation::AssertionEdgeEnd,
        entity: Var,
        predicate: Option<Var>,
    },
    Claims,
    Claim(Var),
    Predicate(Var),
    /// The occurrence projects raw endpoints fixed by these values.
    RawEndpoint {
        end: ClaimEnd,
        entity: Var,
        predicate: Option<Var>,
    },
    Source(Var),
    Entities,
    Entity(Var),
    EntityInClass {
        class: Var,
        entity: Var,
    },
    EntityName {
        kind: Var,
        tag: Var,
    },
    EntityAlias {
        kind: Var,
        tag: Var,
    },
    SubjectName(Var),
}

impl RowAccessKey {
    fn fields(self) -> [Option<(Var, ScalarType)>; 2] {
        let identity = |var, kind| Some((var, ScalarType::Identity(kind)));
        let unsigned = |var| Some((var, ScalarType::Unsigned));
        let bytes = |var| Some((var, ScalarType::Bytes));
        match self {
            Self::Claims | Self::Entities | Self::AssertionRelations => [None, None],
            Self::Claim(var) => [identity(var, IdentityType::Claim), None],
            Self::Predicate(var) => [unsigned(var), None],
            Self::RawEndpoint {
                entity, predicate, ..
            }
            | Self::AssertionEndpoint {
                entity, predicate, ..
            } => [
                identity(entity, IdentityType::Entity),
                predicate.and_then(unsigned),
            ],
            Self::Source(var) => [identity(var, IdentityType::Memory), None],
            Self::Entity(var) => [identity(var, IdentityType::Entity), None],
            Self::EntityInClass { class, entity } => {
                [unsigned(class), identity(entity, IdentityType::Entity)]
            }
            Self::EntityName { kind, tag } | Self::EntityAlias { kind, tag } => {
                [unsigned(kind), bytes(tag)]
            }
            Self::SubjectName(tag) => [bytes(tag), None],
        }
    }

    fn resolve(self, bindings: &[(Var, Scalar)]) -> Option<IndexKey> {
        if self
            .fields()
            .into_iter()
            .flatten()
            .map(|(var, _)| var)
            .ne(bindings.iter().map(|(var, _)| *var))
        {
            return None;
        }
        self.bound_key(|var| {
            bindings
                .iter()
                .find(|(bound, _)| *bound == var)
                .map(|(_, value)| value)
        })
    }

    fn bound_key<'a>(self, value: impl Fn(Var) -> Option<&'a Scalar>) -> Option<IndexKey> {
        let fields = self.fields();
        let get = |position: usize| value(fields.get(position)?.as_ref()?.0);
        let id = |position, kind| match get(position)? {
            Scalar::Identity(actual, id) if *actual == kind => Some(*id),
            _ => None,
        };
        let unsigned = |position| match get(position)? {
            Scalar::Unsigned(value) => u32::try_from(*value).ok(),
            _ => None,
        };
        let tag = |position| match get(position)? {
            Scalar::Bytes(value) => value.as_ref().try_into().ok(),
            _ => None,
        };
        Some(match self {
            Self::Claims => IndexKey::Claims,
            Self::AssertionRelations => IndexKey::AssertionRelations,
            Self::AssertionEndpoint { end, predicate, .. } => IndexKey::AssertionEndpoint {
                end,
                entity: EntityId::from_bytes(id(0, IdentityType::Entity)?),
                predicate: match predicate {
                    Some(_) => Some(PredicateId::from(unsigned(1)?)),
                    None => None,
                },
            },
            Self::Claim(_) => IndexKey::Claim(StatementId::from_bytes(id(0, IdentityType::Claim)?)),
            Self::Predicate(_) => IndexKey::Predicate(PredicateId::from(unsigned(0)?)),
            Self::RawEndpoint { end, predicate, .. } => IndexKey::Endpoint {
                end,
                entity: EntityId::from_bytes(id(0, IdentityType::Entity)?),
                predicate: match predicate {
                    Some(_) => Some(PredicateId::from(unsigned(1)?)),
                    None => None,
                },
            },
            Self::Source(_) => {
                IndexKey::Source(MemoryId::from_be_bytes(id(0, IdentityType::Memory)?))
            }
            Self::Entities => IndexKey::Entities,
            Self::Entity(_) => IndexKey::Entity(EntityId::from_bytes(id(0, IdentityType::Entity)?)),
            Self::EntityInClass { .. } => {
                IndexKey::Entity(EntityId::from_bytes(id(1, IdentityType::Entity)?))
            }
            Self::EntityName { .. } => IndexKey::Binding(EntityBinding::Name(
                EntityTypeId::from(unsigned(0)?),
                tag(1)?,
            )),
            Self::EntityAlias { .. } => IndexKey::Binding(EntityBinding::Alias(
                EntityTypeId::from(unsigned(0)?),
                tag(1)?,
            )),
            Self::SubjectName(_) => IndexKey::Binding(EntityBinding::SubjectName(tag(0)?)),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowPhysicalRange {
    Empty,
    Key(IndexKey),
}

/// Adapter-declared paths and their covering domains, independent of statistics availability.
///
/// Each path covers its full logical occurrence within the declared key equality.
pub struct RowAccessCatalog<'pin> {
    scope: QueryScope,
    row_scope: RowScope,
    publication: PrefixPublication,
    reader: Option<&'pin PrefixReader<'pin>>,
    paths: BTreeMap<RelationOccurrence, OccurrencePaths>,
}

#[derive(Default)]
struct OccurrencePaths {
    logical_sources: Vec<ReadSource>,
    sources: Vec<ReadSource>,
    keys: Vec<RowAccessKey>,
}

impl<'pin> RowAccessCatalog<'pin> {
    pub fn new(
        scope: QueryScope,
        row_scope: RowScope,
        publication: PrefixPublication,
        reader: Option<&'pin PrefixReader<'pin>>,
    ) -> Result<Self, RowPlanError> {
        if row_scope.space() != scope.identity().space()
            || reader.is_some_and(|reader| reader.pin().scope() != row_scope)
        {
            return Err(RowPlanError::ScopeMismatch);
        }
        Ok(Self {
            scope,
            row_scope,
            publication,
            reader,
            paths: BTreeMap::new(),
        })
    }

    pub fn covers_pin(&self, scope: QueryScope, read: &ScopedRead<'_>) -> bool {
        let coordinates = read.coordinates();
        self.scope == scope
            && self.row_scope == coordinates.scope()
            && read
                .generation()
                .is_none_or(|generation| generation == scope.identity())
            && self.publication.selected == coordinates.record()
            && self.publication.applied == coordinates.applied()
            && self
                .reader
                .is_none_or(|reader| reader.pin().uses_transaction(read.transaction()))
    }

    /// Associate access alternatives with the logical source that owns them.
    pub fn enroll_logical_source(&mut self, source: &ReadSource) {
        let paths = self.paths.entry(source.occurrence()).or_default();
        if !paths.logical_sources.contains(source) {
            paths.logical_sources.push(source.clone());
        }
    }

    /// Enroll a single covering range. Canonical endpoints require a covering scan
    /// plus the logical residual whenever raw equality cannot cover their aliases.
    pub fn enroll(&mut self, source: ReadSource, key: RowAccessKey) -> Result<(), RowPlanError> {
        let expected = key.fields();
        if source
            .order()
            .iter()
            .map(|key| key.var)
            .ne(expected.into_iter().flatten().map(|(var, _)| var))
        {
            return Err(RowPlanError::SeekKey);
        }
        for (var, kind) in expected.into_iter().flatten() {
            if source.shape().field(var)?.scalar_type() != kind {
                return Err(RowPlanError::SeekKey);
            }
        }
        let paths = self.paths.entry(source.occurrence()).or_default();
        if let Some(existing) = paths.sources.iter().position(|entry| entry == &source) {
            return if paths.keys[existing] == key {
                Ok(())
            } else {
                Err(RowPlanError::SeekKey)
            };
        }
        paths.sources.push(source);
        paths.keys.push(key);
        Ok(())
    }

    fn path(&self, source: &ReadSource) -> Option<RowAccessKey> {
        let paths = self.paths.get(&source.occurrence())?;
        let index = paths.sources.iter().position(|read| read == source)?;
        Some(paths.keys[index])
    }

    pub fn rechecks<'a>(
        &self,
        source: &ReadSource,
        key: IndexKey,
        value: impl Fn(Var) -> Option<&'a Scalar>,
    ) -> bool {
        self.path(source).and_then(|path| path.bound_key(value)) == Some(key)
    }

    /// Resolve the same physical range for static seeks and runtime probes.
    pub fn resolve(
        &self,
        source: &ReadSource,
        constraint: Option<&SeekConstraint>,
        lookup: Option<&[(Var, Scalar)]>,
    ) -> Option<RowPhysicalRange> {
        let path = self.path(source)?;
        let bindings = match (constraint, lookup) {
            (None, Some(bindings)) => bindings,
            (None, None) => &[],
            (Some(SeekConstraint::Prefix(prefix)), None) => prefix,
            (Some(SeekConstraint::Empty), None) => return Some(RowPhysicalRange::Empty),
            _ => return None,
        };
        if path.fields().into_iter().flatten().ne(bindings
            .iter()
            .map(|(var, value)| (*var, value.scalar_type())))
        {
            return None;
        }
        Some(
            path.resolve(bindings)
                .map_or(RowPhysicalRange::Empty, RowPhysicalRange::Key),
        )
    }
}

/// The adapter's legal access and physical-work observations for one authorized pin.
pub trait RowStatistics {
    fn scope(&self) -> QueryScope;
    fn publication(&self) -> PrefixPublication;
    fn indexes(&self, source: &ReadSource) -> &[ReadSource];
    fn supports(&self, source: &ReadSource, bounds: RowAccessBounds<'_>) -> bool;
    /// The field counted by nonempty child runs, when it is expressed by this occurrence.
    fn next_key(&self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Option<Var>;
    fn prefix(
        &self,
        source: &ReadSource,
        seek: Option<&SeekConstraint>,
        grant: &mut dyn ReadWork,
    ) -> Option<ObservedPrefixCount>;
}

impl RowStatistics for RowAccessCatalog<'_> {
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn publication(&self) -> PrefixPublication {
        self.publication
    }

    fn indexes(&self, source: &ReadSource) -> &[ReadSource] {
        self.paths
            .get(&source.occurrence())
            .filter(|paths| {
                paths.logical_sources.is_empty() || paths.logical_sources.contains(source)
            })
            .map_or(&[], |paths| &paths.sources)
    }

    fn supports(&self, source: &ReadSource, bounds: RowAccessBounds<'_>) -> bool {
        match bounds {
            RowAccessBounds::Seek(seek) => self.resolve(source, seek, None).is_some(),
            RowAccessBounds::Lookup { fixed, keys } => {
                let Some(path) = self.path(source) else {
                    return false;
                };
                let fields = path.fields();
                let fields: &[Option<(Var, ScalarType)>] = &fields[..source.order().len()];
                let mut fixed = fixed.iter().peekable();
                let mut keys = keys.iter().peekable();
                for &(var, kind) in fields.iter().flatten() {
                    if fixed.peek().is_some_and(|(field, _)| *field == var) {
                        if fixed
                            .next()
                            .is_some_and(|(_, value)| value.scalar_type() != kind)
                        {
                            return false;
                        }
                    } else if keys.next() != Some(&var) {
                        return false;
                    }
                }
                fixed.next().is_none() && keys.next().is_none()
            }
        }
    }

    fn next_key(&self, _: &ReadSource, _: Option<&SeekConstraint>) -> Option<Var> {
        // Enrolled storage sources declare the bound fields of the range.
        None
    }

    fn prefix(
        &self,
        source: &ReadSource,
        seek: Option<&SeekConstraint>,
        grant: &mut dyn ReadWork,
    ) -> Option<ObservedPrefixCount> {
        let reader = self.reader?;
        let pin = reader.pin();
        if pin.publication() != self.publication {
            return None;
        }
        let RowPhysicalRange::Key(key) = self.resolve(source, seek, None)? else {
            return None;
        };
        let population = match key {
            IndexKey::Claim(_) | IndexKey::Entity(_) => CountPopulation::PointProbes,
            _ => CountPopulation::RetainedCandidates,
        };
        reader
            .observe(key, grant)
            .ok()?
            .count_for(pin, PhysicalPrefix::Storage(key), population)
    }
}

#[derive(Clone, Copy)]
pub struct PinnedRowStats<'a> {
    inventory: &'a dyn RowStatistics,
    current: bool,
}

impl<'a> PinnedRowStats<'a> {
    pub fn new(inventory: &'a dyn RowStatistics, requested: PrefixPublication) -> Self {
        Self {
            inventory,
            current: inventory.publication() == requested,
        }
    }

    pub fn scope(self) -> QueryScope {
        self.inventory.scope()
    }

    pub fn indexes(self, source: &ReadSource) -> &'a [ReadSource] {
        self.inventory.indexes(source)
    }

    pub fn supports(self, source: &ReadSource, bounds: RowAccessBounds<'_>) -> bool {
        self.inventory.supports(source, bounds)
    }

    pub fn next_key(self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Option<Var> {
        self.inventory.next_key(source, seek)
    }

    pub fn prefix(
        self,
        source: &ReadSource,
        seek: Option<&SeekConstraint>,
        grant: &mut dyn ReadWork,
    ) -> Option<ObservedPrefixCount> {
        self.current
            .then(|| self.inventory.prefix(source, seek, grant))
            .flatten()
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Cardinality {
    expected: Option<u64>,
    upper: Option<u64>,
}

impl Cardinality {
    pub const fn bounded(expected: u64, upper: u64) -> Self {
        Self {
            expected: Some(expected),
            upper: Some(upper),
        }
    }

    pub fn postings(count: Option<ObservedPrefixCount>) -> Self {
        match count {
            Some(ObservedPrefixCount::Exact(count)) => {
                Self::bounded(count.postings, count.postings)
            }
            Some(ObservedPrefixCount::Partial { lower, upper, .. }) => Self {
                expected: (lower.postings > 0).then_some(lower.postings),
                upper,
            },
            None => Self::default(),
        }
    }

    pub fn average(root: Option<ObservedPrefixCount>) -> Self {
        match root {
            Some(ObservedPrefixCount::Exact(root)) => {
                let average = root.postings.div_ceil(root.nonempty_children.max(1));
                Self::bounded(average, root.postings)
            }
            Some(ObservedPrefixCount::Partial { upper, .. }) => Self {
                expected: None,
                upper,
            },
            None => Self::default(),
        }
    }

    pub const fn expected(self) -> Option<u64> {
        self.expected
    }

    pub const fn upper(self) -> Option<u64> {
        self.upper
    }

    pub fn estimate(self) -> Estimate {
        self.expected.map_or(Estimate::Unknown, Estimate::Estimated)
    }

    pub fn plus(self, other: Self) -> Self {
        Self {
            expected: self
                .expected
                .zip(other.expected)
                .map(|(a, b)| a.saturating_add(b)),
            upper: self
                .upper
                .zip(other.upper)
                .and_then(|(a, b)| a.checked_add(b)),
        }
    }

    pub fn product(self, other: Self) -> Self {
        Self {
            expected: self
                .expected
                .zip(other.expected)
                .map(|(a, b)| a.saturating_mul(b)),
            upper: self
                .upper
                .zip(other.upper)
                .and_then(|(a, b)| a.checked_mul(b)),
        }
    }

    pub fn cap(self, rows: u64) -> Self {
        Self {
            expected: self.expected.map(|count| count.min(rows)),
            upper: Some(self.upper.map_or(rows, |count| count.min(rows))),
        }
    }
}

/// Whether the space's lexical postings can answer a cue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalState {
    Absent,
    Ready,
}

/// Where the space's vectors are read from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorResidency {
    /// Every vector scan decrypts the vectors from the space's files.
    OnDisk,
    /// `rows` vectors are held in memory, current through `applied_lsn`.
    Resident { rows: u64, applied_lsn: Lsn },
}

/// Row counts and sizes of one space at one applied LSN. A vector row is a memory row,
/// so the space never holds more vector rows than rows. The lexical posting estimate is
/// unknown unless the caller supplies it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceCounts {
    rows: u64,
    vector_rows: u64,
    edges: u64,
    claims: u64,
    lexical_postings_estimate: Option<PublishedCount<Lsn>>,
}

impl SpaceCounts {
    pub fn new(
        rows: u64,
        vector_rows: u64,
        edges: u64,
        claims: u64,
    ) -> Result<Self, SpaceStatsError> {
        if vector_rows > rows {
            return Err(SpaceStatsError::VectorRowsExceedRows { vector_rows, rows });
        }
        Ok(Self {
            rows,
            vector_rows,
            edges,
            claims,
            lexical_postings_estimate: None,
        })
    }

    /// The same counts with the posting entries the query's cue terms hold, the sum of
    /// their document frequencies. The sum bounds the distinct memories the cue
    /// matches from above.
    #[must_use]
    pub const fn with_lexical_postings_estimate(self, postings: PublishedCount<Lsn>) -> Self {
        Self {
            lexical_postings_estimate: Some(postings),
            ..self
        }
    }

    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }

    #[must_use]
    pub const fn vector_rows(self) -> u64 {
        self.vector_rows
    }

    #[must_use]
    pub const fn edges(self) -> u64 {
        self.edges
    }

    #[must_use]
    pub const fn claims(self) -> u64 {
        self.claims
    }

    #[must_use]
    pub const fn lexical_postings_estimate(self) -> Option<PublishedCount<Lsn>> {
        self.lexical_postings_estimate
    }
}

/// Statistics of one space generation, or none for a caller that has not read them.
/// With unknown statistics the planner chooses the same plan it chooses without
/// statistics and leaves every estimate unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceStats {
    observed: Option<ObservedSpace>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ObservedSpace {
    counts: SpaceCounts,
    lexical: LexicalState,
    vectors: VectorResidency,
    applied_lsn: Lsn,
    epoch: u64,
    vector_access: Option<VectorAccessStats>,
}

impl SpaceStats {
    #[must_use]
    pub const fn unknown() -> Self {
        Self { observed: None }
    }

    /// Statistics observed at `applied_lsn`. Resident vectors are never ahead of the
    /// space they were loaded from.
    pub fn observed(
        counts: SpaceCounts,
        lexical: LexicalState,
        vectors: VectorResidency,
        applied_lsn: Lsn,
        epoch: u64,
    ) -> Result<Self, SpaceStatsError> {
        if let VectorResidency::Resident {
            rows,
            applied_lsn: resident,
        } = vectors
        {
            if resident > applied_lsn {
                return Err(SpaceStatsError::ResidentAheadOfSpace {
                    resident: resident.0,
                    applied: applied_lsn.0,
                });
            }
            if resident == applied_lsn && rows > counts.vector_rows() {
                return Err(SpaceStatsError::VectorRowsExceedRows {
                    vector_rows: rows,
                    rows: counts.vector_rows(),
                });
            }
        }
        Ok(Self {
            observed: Some(ObservedSpace {
                counts,
                lexical,
                vectors,
                applied_lsn,
                epoch,
                vector_access: None,
            }),
        })
    }

    /// The same statistics with what the memory-vector lane's access path is chosen from.
    /// Unknown statistics stay unknown: a caller that has not observed the space plans
    /// without them.
    #[must_use]
    pub fn with_vector_access(self, access: VectorAccessStats) -> Self {
        Self {
            observed: self.observed.map(|observed| ObservedSpace {
                vector_access: Some(access),
                ..observed
            }),
        }
    }

    /// What the memory-vector lane's access path is chosen from, when the caller read it.
    #[must_use]
    pub fn vector_access(&self) -> Option<VectorAccessStats> {
        self.observed.and_then(|observed| observed.vector_access)
    }

    #[must_use]
    pub const fn is_known(&self) -> bool {
        self.observed.is_some()
    }

    #[must_use]
    pub fn counts(&self) -> Option<SpaceCounts> {
        self.observed.map(|observed| observed.counts)
    }

    #[must_use]
    pub fn rows(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::rows)
    }

    #[must_use]
    pub fn vector_rows(&self) -> Option<u64> {
        self.vector_estimate().current_rows()
    }

    /// The bound for scanning authoritative vector records when an accelerator
    /// lacks coverage for the records observation.
    #[must_use]
    pub fn vector_scan_rows(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::vector_rows)
    }

    /// The physical vector publication, with its coverage relative to the
    /// records observation. On-disk scans have a row-based upper bound.
    #[must_use]
    pub fn vector_estimate(&self) -> IndexEstimate<Lsn> {
        let Some(observed) = self.observed else {
            return IndexEstimate::Unknown;
        };
        self.vector_estimate_at(observed.applied_lsn)
    }

    #[must_use]
    pub fn vector_estimate_at(&self, requested: Lsn) -> IndexEstimate<Lsn> {
        let Some(observed) = self.observed else {
            return IndexEstimate::Unknown;
        };
        let count = match observed.vectors {
            VectorResidency::OnDisk => {
                PublishedCount::new(observed.counts.vector_rows(), observed.applied_lsn)
            }
            VectorResidency::Resident { rows, applied_lsn } => {
                PublishedCount::new(rows, applied_lsn)
            }
        };
        count.at(requested)
    }

    #[must_use]
    pub fn edges(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::edges)
    }

    #[must_use]
    pub fn claims(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::claims)
    }

    /// The cue's document-frequency bound with its own publication frontier.
    #[must_use]
    pub fn lexical_estimate(&self) -> IndexEstimate<Lsn> {
        let Some(observed) = self.observed else {
            return IndexEstimate::Unknown;
        };
        self.lexical_estimate_at(observed.applied_lsn)
    }

    #[must_use]
    pub fn lexical_estimate_at(&self, requested: Lsn) -> IndexEstimate<Lsn> {
        let Some(observed) = self
            .observed
            .filter(|space| space.lexical == LexicalState::Ready)
        else {
            return IndexEstimate::Unknown;
        };
        observed
            .counts
            .lexical_postings_estimate()
            .map_or(IndexEstimate::Unknown, |count| count.at(requested))
    }

    /// Sizing bound for a lexical lane. Without DF at the observed publication,
    /// charge up to the observed row count and the lane's candidate budget.
    #[must_use]
    pub fn lexical_postings(&self) -> Option<u64> {
        let observed = self.observed?;
        if observed.lexical != LexicalState::Ready {
            return None;
        }
        let counts = observed.counts;
        let postings = self
            .lexical_estimate()
            .current_rows()
            .map_or(counts.rows, |sum| sum.min(counts.rows));
        Some(postings.min(LEXICAL_CANDIDATES))
    }

    #[must_use]
    pub fn lexical(&self) -> Option<LexicalState> {
        self.observed.map(|observed| observed.lexical)
    }

    #[must_use]
    pub fn vectors(&self) -> Option<VectorResidency> {
        self.observed.map(|observed| observed.vectors)
    }

    #[must_use]
    pub fn applied_lsn(&self) -> Option<Lsn> {
        self.observed.map(|observed| observed.applied_lsn)
    }

    #[must_use]
    pub fn epoch(&self) -> Option<u64> {
        self.observed.map(|observed| observed.epoch)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpaceStatsError {
    #[error("space holds {vector_rows} vector rows but only {rows} rows")]
    VectorRowsExceedRows { vector_rows: u64, rows: u64 },
    #[error("resident vectors at lsn {resident} are ahead of the space at lsn {applied}")]
    ResidentAheadOfSpace { resident: u64, applied: u64 },
}

/// Everything planning one space operation reads, built by the caller.
#[derive(Clone, Copy, Debug)]
pub struct SpacePlanContext<'a> {
    config: &'a PlannerConfig,
    stats: SpaceStats,
    budget: QueryBudget,
}

impl<'a> SpacePlanContext<'a> {
    #[must_use]
    pub const fn new(config: &'a PlannerConfig, stats: SpaceStats, budget: QueryBudget) -> Self {
        Self {
            config,
            stats,
            budget,
        }
    }

    #[must_use]
    pub const fn config(&self) -> &'a PlannerConfig {
        self.config
    }

    #[must_use]
    pub const fn stats(&self) -> &SpaceStats {
        &self.stats
    }

    #[must_use]
    pub const fn budget(&self) -> QueryBudget {
        self.budget
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use super::*;
    use crate::query::{AnnState, OperatorBudget, VectorCosts};

    #[test]
    fn unknown_stats_report_nothing() {
        let stats = SpaceStats::unknown();
        assert!(!stats.is_known());
        assert_eq!(stats.counts(), None);
        assert_eq!(stats.vector_rows(), None);
        assert_eq!(stats.lexical(), None);
        assert_eq!(stats.vectors(), None);
        assert_eq!(stats.applied_lsn(), None);
        assert_eq!(stats.epoch(), None);
        assert_eq!(stats.lexical_postings(), None);
        assert_eq!(stats.vector_access(), None);
    }

    #[test]
    fn vector_access_stats_ride_only_on_observed_stats() {
        let access = VectorAccessStats::new(
            AnnState::Ready {
                nodes: 3,
                tombstoned: 1,
            },
            VectorCosts::new(Some(Duration::from_nanos(5)), None, None),
            Duration::from_millis(2),
            NonZeroUsize::MIN,
        );
        assert_eq!(
            SpaceStats::unknown()
                .with_vector_access(access)
                .vector_access(),
            None
        );
        let counts = SpaceCounts::new(3, 3, 0, 0).unwrap();
        let observed = SpaceStats::observed(
            counts,
            LexicalState::Ready,
            VectorResidency::OnDisk,
            Lsn(1),
            0,
        )
        .unwrap();
        assert_eq!(observed.vector_access(), None);
        let planned = observed.with_vector_access(access);
        assert_eq!(planned.vector_access(), Some(access));
        assert_eq!(planned.counts(), observed.counts());
        assert_eq!(planned.applied_lsn(), observed.applied_lsn());
    }

    #[test]
    fn estimates_preserve_the_index_publication_frontier() {
        let applied = Lsn(5);
        let counts = SpaceCounts::new(10, 8, 0, 0).unwrap();
        let zero_before = PublishedCount::new(0, Lsn(4));
        let zero_now = PublishedCount::new(0, applied);
        let zero_after = PublishedCount::new(0, Lsn(6));

        let observe = |counts, lexical, vectors| {
            SpaceStats::observed(counts, lexical, vectors, applied, 0).unwrap()
        };
        let stats = observe(
            counts.with_lexical_postings_estimate(zero_before),
            LexicalState::Ready,
            VectorResidency::Resident {
                rows: 0,
                applied_lsn: Lsn(4),
            },
        );
        assert_eq!(
            stats.lexical_estimate(),
            IndexEstimate::Lagging(zero_before)
        );
        assert_eq!(stats.vector_estimate(), IndexEstimate::Lagging(zero_before));
        assert_eq!(stats.lexical_postings(), Some(10));
        assert_eq!(stats.vector_rows(), None);
        assert_eq!(stats.vector_scan_rows(), Some(8));

        let stats = observe(
            counts.with_lexical_postings_estimate(zero_now),
            LexicalState::Ready,
            VectorResidency::Resident {
                rows: 0,
                applied_lsn: applied,
            },
        );
        assert_eq!(stats.lexical_estimate(), IndexEstimate::Current(zero_now));
        assert_eq!(stats.vector_estimate(), IndexEstimate::Current(zero_now));
        assert_eq!(stats.lexical_postings(), Some(0));
        assert_eq!(stats.vector_rows(), Some(0));

        let stats = observe(
            counts.with_lexical_postings_estimate(zero_after),
            LexicalState::Ready,
            VectorResidency::OnDisk,
        );
        assert_eq!(stats.lexical_estimate(), IndexEstimate::Ahead(zero_after));
        assert_eq!(stats.lexical_postings(), Some(10));
        assert_eq!(
            stats.vector_estimate(),
            IndexEstimate::Current(PublishedCount::new(8, applied))
        );
        assert_eq!(
            observe(counts, LexicalState::Ready, VectorResidency::OnDisk).lexical_estimate(),
            IndexEstimate::Unknown
        );
        assert_eq!(
            SpaceStats::unknown().vector_estimate(),
            IndexEstimate::Unknown
        );
    }

    #[test]
    fn lexical_postings_prefer_document_frequency_and_cap() {
        let stats = |counts, lexical| {
            SpaceStats::observed(counts, lexical, VectorResidency::OnDisk, Lsn(1), 0).unwrap()
        };
        let counts = SpaceCounts::new(1_000, 0, 0, 0).unwrap();
        assert_eq!(
            stats(counts, LexicalState::Ready).lexical_postings(),
            Some(1_000)
        );
        let with_df = counts.with_lexical_postings_estimate(PublishedCount::new(7, Lsn(1)));
        assert_eq!(
            stats(with_df, LexicalState::Ready).lexical_postings(),
            Some(7)
        );
        assert_eq!(
            stats(with_df, LexicalState::Absent).lexical_postings(),
            None
        );
        let over = counts
            .with_lexical_postings_estimate(PublishedCount::new(LEXICAL_CANDIDATES + 1, Lsn(1)));
        assert_eq!(
            stats(over, LexicalState::Ready).lexical_postings(),
            Some(1_000)
        );
        let large = SpaceCounts::new(LEXICAL_CANDIDATES * 2, 0, 0, 0).unwrap();
        let over = large
            .with_lexical_postings_estimate(PublishedCount::new(LEXICAL_CANDIDATES + 1, Lsn(1)));
        assert_eq!(
            stats(over, LexicalState::Ready).lexical_postings(),
            Some(LEXICAL_CANDIDATES)
        );
        let absent_terms = counts.with_lexical_postings_estimate(PublishedCount::new(0, Lsn(1)));
        assert_eq!(
            stats(absent_terms, LexicalState::Ready).lexical_postings(),
            Some(0)
        );
    }

    #[test]
    fn lexical_postings_union_bound_never_exceeds_rows() {
        let counts = SpaceCounts::new(3, 3, 0, 0).unwrap();
        let stats = |sum| {
            SpaceStats::observed(
                counts.with_lexical_postings_estimate(PublishedCount::new(sum, Lsn(1))),
                LexicalState::Ready,
                VectorResidency::OnDisk,
                Lsn(1),
                0,
            )
            .unwrap()
            .lexical_postings()
        };
        assert_eq!(stats(1), Some(1));
        assert_eq!(stats(3), Some(3));
        assert_eq!(stats(5), Some(3));
    }

    #[test]
    fn observed_stats_carry_every_count() {
        let counts = SpaceCounts::new(10, 7, 3, 2).unwrap();
        let vectors = VectorResidency::Resident {
            rows: 7,
            applied_lsn: Lsn(9),
        };
        let stats = SpaceStats::observed(counts, LexicalState::Ready, vectors, Lsn(9), 4).unwrap();
        assert!(stats.is_known());
        assert_eq!(stats.rows(), Some(10));
        assert_eq!(stats.vector_rows(), Some(7));
        assert_eq!(stats.edges(), Some(3));
        assert_eq!(stats.claims(), Some(2));
        assert_eq!(stats.lexical(), Some(LexicalState::Ready));
        assert_eq!(stats.vectors(), Some(vectors));
        assert_eq!(stats.applied_lsn(), Some(Lsn(9)));
        assert_eq!(stats.epoch(), Some(4));
    }

    #[test]
    fn vector_rows_never_exceed_rows() {
        assert_eq!(
            SpaceCounts::new(4, 5, 0, 0),
            Err(SpaceStatsError::VectorRowsExceedRows {
                vector_rows: 5,
                rows: 4,
            })
        );
        assert!(SpaceCounts::new(5, 5, 0, 0).is_ok());
    }

    #[test]
    fn resident_vectors_never_ahead_of_space() {
        let counts = SpaceCounts::new(1, 1, 0, 0).unwrap();
        let resident = |lsn| VectorResidency::Resident {
            rows: 1,
            applied_lsn: Lsn(lsn),
        };
        assert_eq!(
            SpaceStats::observed(counts, LexicalState::Absent, resident(6), Lsn(5), 0),
            Err(SpaceStatsError::ResidentAheadOfSpace {
                resident: 6,
                applied: 5,
            })
        );
        assert!(SpaceStats::observed(counts, LexicalState::Absent, resident(4), Lsn(5), 0).is_ok());
        assert!(SpaceStats::observed(
            counts,
            LexicalState::Absent,
            VectorResidency::OnDisk,
            Lsn(5),
            0
        )
        .is_ok());
    }

    #[test]
    fn plan_context_returns_its_inputs() {
        let config = PlannerConfig::default();
        let budget = QueryBudget::new(OperatorBudget::new(1, 2, 3, 4));
        let context = SpacePlanContext::new(&config, SpaceStats::unknown(), budget);
        assert!(std::ptr::eq(context.config(), &config));
        assert_eq!(context.stats(), &SpaceStats::unknown());
        assert_eq!(context.budget(), budget);
    }
}
