//! Declaration and recall lookups in a pinned generation.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    AdmissionReason, CandidateSourceRole, CitationRef, DetectedSpan, LabelGroupKind,
    VerifiedCitation,
};
use brain_core::nodes::statement::StatementValue;
use brain_core::time::Span;
use brain_core::{
    EntityId, EntityTypeId, NamespaceId, PredicateId, RelationTypeId, SessionId, SubjectId,
};
use brain_protocol::schema::SchemaItem;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition};

use crate::entity::duplicates::MAX_REFERENCE_HOLDERS;
use crate::entity::ops::{fold_name, EntityOpError};
use crate::entity::stated_aliases::{is_active_memory_of, stated_rows};
use crate::entity::subject_names::subject_name_tag_normalized;
use crate::graph_step::{ReadInstant, StepEnd, StepFar, StepRead};
use crate::query_access::{
    CursorItem, CursorStop, EntityBinding, IndexKey, ReadAdmission, ReadBudget, ReadWork,
    ScopedRead, ScopedReadError,
};
use crate::schema::declared::{ActiveVocabulary, DeclaredSchemaIds};
use crate::schema::predicate::{
    open_predicate_prefix, predicate_stem, predicate_surface, surface_label,
};
use crate::space_schema::{
    read_space_schema, ActiveSchemaSnapshot, PredicateDecl, RelationTypeDecl, SchemaSnapshotLimits,
    SpaceSchemaCorruption, SpaceSchemaError,
};
use crate::system_schema::{system_declarations, SYSTEM_SCHEMA_NAMESPACE};
use crate::tables::entity::{
    EntityStanding, ENTITIES_TABLE, ENTITY_DESCRIPTION_KEYS_TABLE, ENTITY_DESCRIPTION_WORDS_TABLE,
};
use crate::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::namespace::NAMESPACES_TABLE;
use crate::tables::predicate::{
    PredicateSurfaceKind, PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE, PREDICATE_SURFACES_TABLE,
};
use crate::tables::relation_type::{RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE};
use crate::tables::scope::{RowScope, TypeScope, SPACE_BASE};
use crate::{AdmissionInput, MetadataDb, RecordedSelection, SpaceRecordsError, VersionStoreError};

use super::{EntityKeys, MentionKeyError, MentionStorageError};

impl<'a> AdmissionInput<'a> {
    pub fn citation(&self, citation: CitationRef) -> Result<VerifiedCitation<'a>, AdmissionReason> {
        let verified = citation
            .verify(self.findings(), self.text())
            .map_err(|_| AdmissionReason::InvalidCitation)?;
        if verified.finding().is_some_and(|finding| {
            self.schema()
                .detection_labels()
                .get(finding.label)
                .is_none()
        }) {
            return Err(AdmissionReason::InvalidReference);
        }
        Ok(verified)
    }

    pub fn entity_finding(&self, citation: VerifiedCitation<'a>) -> Option<&'a DetectedSpan> {
        let finding = citation.finding()?;
        (self.schema().detection_labels().kind(finding.label) == Some(LabelGroupKind::Entity))
            .then_some(finding)
    }

    pub fn source_identity(&self, role: CandidateSourceRole, citation: Span) -> Option<&'a str> {
        let source = self.source_context()?;
        match role {
            CandidateSourceRole::Creator => Some(source.creator()?.name()),
            CandidateSourceRole::Audience => Some(source.addressee(citation)?.name()),
            CandidateSourceRole::Organization => Some(source.utterance().organization()?.name()),
            CandidateSourceRole::AudienceGroup => Some(source.utterance().audience_group()?.name()),
            CandidateSourceRole::Source => {
                let record = source.source()?;
                record.id.as_deref().or(record.title.as_deref())
            }
            CandidateSourceRole::SegmentCreator => {
                let mut creators = source.segments().iter().filter_map(|segment| {
                    let span = segment.span();
                    (span.start() <= citation.start() && citation.end() <= span.end())
                        .then(|| segment.creator())
                        .flatten()
                });
                let creator = creators.next()?;
                creators
                    .all(|other| other == creator)
                    .then_some(creator.name())
            }
        }
    }
}

/// Fewest letters a folded open-predicate range is read under; a shorter
/// fold is looked up as spelled.
const MIN_FOLDED_PREFIX_CHARS: usize = 2;

/// Shared allowance for bounded spans, row lookups, cursor steps, and candidates.
#[derive(Debug)]
pub struct InventoryBudget {
    max_span_bytes: usize,
    probes_left: usize,
    candidates_left: usize,
}

impl InventoryBudget {
    #[must_use]
    pub const fn new(max_span_bytes: usize, probes: usize, candidates: usize) -> Self {
        Self {
            max_span_bytes,
            probes_left: probes,
            candidates_left: candidates,
        }
    }

    #[must_use]
    pub const fn probes_left(&self) -> usize {
        self.probes_left
    }

    #[must_use]
    pub const fn candidates_left(&self) -> usize {
        self.candidates_left
    }

    /// Charge one row lookup or cursor step.
    ///
    /// # Errors
    /// [`InventoryLookupError::Exhausted`] once no probe is left.
    pub fn probe(&mut self) -> Result<(), InventoryLookupError> {
        self.probes_left = self
            .probes_left
            .checked_sub(1)
            .ok_or(InventoryLookupError::Exhausted)?;
        Ok(())
    }

    /// Charge `lookups` row lookups at once.
    ///
    /// # Errors
    /// [`InventoryLookupError::Exhausted`] when fewer are left.
    pub fn spend(&mut self, lookups: usize) -> Result<(), InventoryLookupError> {
        self.probes_left = self
            .probes_left
            .checked_sub(lookups)
            .ok_or(InventoryLookupError::Exhausted)?;
        Ok(())
    }

    fn next<I: Iterator>(&mut self, rows: &mut I) -> Result<Option<I::Item>, InventoryLookupError> {
        self.probe()?;
        Ok(rows.next())
    }

    fn admit<T: Ord>(&mut self, ids: &mut BTreeSet<T>, id: T) -> Result<(), InventoryLookupError> {
        if ids.contains(&id) {
            return Ok(());
        }
        self.candidates_left = self
            .candidates_left
            .checked_sub(1)
            .ok_or(InventoryLookupError::Exhausted)?;
        ids.insert(id);
        Ok(())
    }
}

impl ReadWork for InventoryBudget {
    fn charge_many(&mut self, units: usize) -> Result<(), ScopedReadError> {
        self.spend(units).map_err(|_| CursorStop::Work.into())
    }
}

impl ReadBudget for InventoryBudget {
    type Scratch = ();

    fn candidate(&mut self) -> Result<(), ScopedReadError> {
        // Physical visits are probes. Only distinct output keys use the candidate allowance.
        Ok(())
    }

    fn reserve_scratch(&mut self, _bytes: usize) -> Result<(), ScopedReadError> {
        Ok(())
    }

    fn retain_bytes(&mut self, _bytes: usize) -> Result<(), ScopedReadError> {
        Ok(())
    }
}

/// Exhausted lookups supply no candidate that the planner could treat as unique.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InventoryMatch<T> {
    Unknown,
    Unique(T),
    Ambiguous(Vec<T>),
    Exhausted,
}

/// The folding a cue's words and a class or relation label share before a
/// folded lookup compares them, such as the space's lexical analyzer, under
/// which an inflected spelling ("parties", "visited") and the label it
/// inflects ("party", "visit") fold alike.
pub trait LabelFold {
    /// Names the folding. Two folds with one name fold every label alike.
    fn analyzer(&self) -> &str;

    /// `label` folded. The label arrives lowercased, with `_` and `-` read
    /// as spaces; an empty result leaves the label as it is.
    fn fold(&self, label: &str) -> String;
}

/// Which end of a stored claim an entity holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LinkEnd {
    Subject,
    Object,
}

/// The class of an entity a claim holds: its entity type and, when labelled
/// evidence gave it one, its open kind (`person`, `drug`, `repository`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoredEntityClass {
    entity_type: EntityTypeId,
    kind: Option<Box<str>>,
}

impl StoredEntityClass {
    #[must_use]
    pub fn new(entity_type: EntityTypeId, kind: Option<&str>) -> Self {
        Self {
            entity_type,
            kind: kind.map(Into::into),
        }
    }

    #[must_use]
    pub const fn entity_type(&self) -> EntityTypeId {
        self.entity_type
    }

    #[must_use]
    pub fn kind(&self) -> Option<&str> {
        self.kind.as_deref()
    }
}

/// The kind of value a stored claim holds at one end: an entity of a class,
/// a time (a stated time or the time the event happened), an amount, or
/// other words.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StoredValue {
    Entity(StoredEntityClass),
    Time,
    Quantity,
    Literal,
}

impl StoredValue {
    /// The kind of a typed literal object.
    #[must_use]
    pub fn of(value: &StatementValue) -> Self {
        match value {
            StatementValue::Time(_) | StatementValue::UnixNanos(_) => Self::Time,
            StatementValue::Integer(_) | StatementValue::Float(_) => Self::Quantity,
            StatementValue::Text(_) | StatementValue::Bool(_) | StatementValue::Blob(_) => {
                Self::Literal
            }
        }
    }
}

/// Whether an object role is supported by one exact stored text.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum StatedText {
    #[default]
    Absent,
    Exact(Box<str>),
    Unresolved,
}

impl StatedText {
    fn record(&mut self, text: &str, max_bytes: usize) {
        match self {
            Self::Absent if text.len() <= max_bytes => *self = Self::Exact(text.into()),
            Self::Exact(previous) if previous.as_ref() == text => {}
            _ => *self = Self::Unresolved,
        }
    }
}

/// A relation sense the space links to an entity: at least one live claim
/// under `predicate` holds the entity at `end`, and the claims hold values
/// of `values` at the other end, each kind once, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelationLink {
    predicate: PredicateId,
    end: LinkEnd,
    values: Vec<StoredValue>,
    stated_text: StatedText,
}

impl RelationLink {
    #[must_use]
    pub fn new(predicate: PredicateId, end: LinkEnd, mut values: Vec<StoredValue>) -> Self {
        values.sort_unstable();
        values.dedup();
        Self {
            predicate,
            end,
            values,
            stated_text: StatedText::Absent,
        }
    }

    #[must_use]
    pub fn with_stated_text(mut self, text: StatedText) -> Self {
        self.stated_text = text;
        self
    }

    #[must_use]
    pub fn stated_text(&self) -> &StatedText {
        &self.stated_text
    }

    #[must_use]
    pub const fn predicate(&self) -> PredicateId {
        self.predicate
    }

    #[must_use]
    pub const fn end(&self) -> LinkEnd {
        self.end
    }

    #[must_use]
    pub fn values(&self) -> &[StoredValue] {
        &self.values
    }
}

/// The registry identity of an exact schema answer label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AnswerTypeCandidate {
    EntityType(EntityTypeId),
    Hierarchy(RelationTypeId),
}

#[derive(Debug, thiserror::Error)]
pub enum InventoryLookupError {
    #[error("recall inventory allowance exhausted")]
    Exhausted,
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Entity(#[from] EntityOpError),
    #[error(transparent)]
    Key(#[from] MentionKeyError),
    #[error(transparent)]
    Mention(#[from] MentionStorageError),
    #[error(transparent)]
    Schema(#[from] SpaceSchemaError),
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
    #[error(transparent)]
    Step(#[from] crate::graph_step::StepError),
    #[error(transparent)]
    Predicate(#[from] crate::schema::predicate::PredicateOpError),
    #[error(transparent)]
    Version(#[from] VersionStoreError),
    #[error(transparent)]
    Read(ScopedReadError),
}

impl From<ScopedReadError> for InventoryLookupError {
    fn from(error: ScopedReadError) -> Self {
        match error {
            ScopedReadError::Stopped(_) => Self::Exhausted,
            ScopedReadError::Version(error) => Self::Version(error),
            error => Self::Read(error),
        }
    }
}

impl ActiveVocabulary {
    /// Build the write-time vocabulary from the effective schema of this exact owner.
    pub fn read_exact(
        txn: &ReadTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
        limits: SchemaSnapshotLimits,
    ) -> Result<Self, InventoryLookupError> {
        if scope.space() != identity.space() {
            return Err(SpaceRecordsError::WrongGeneration.into());
        }
        let (epoch, stamp) = txn
            .open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?
            .get(())?
            .ok_or(SpaceRecordsError::SchemaGenerationMismatch)?
            .value();
        let stored = read_space_schema(txn, scope)?;
        let overlay = stored
            .as_ref()
            .map(|row| {
                let declarations = row.decls();
                let first = declarations
                    .entity_types()
                    .next()
                    .or_else(|| declarations.label_groups().next().map(|(name, _)| name))
                    .or_else(|| declarations.predicates().next().map(PredicateDecl::name))
                    .or_else(|| {
                        declarations
                            .relation_types()
                            .next()
                            .map(RelationTypeDecl::name)
                    });
                first
                    .map(|name| declarations.to_schema(name.namespace()))
                    .transpose()
            })
            .transpose()
            .map_err(SpaceSchemaError::from)?
            .flatten();
        let system = system_declarations().map_err(SpaceSchemaError::from)?;
        let baseline = system.baseline();
        let snapshot = match (epoch, overlay.as_ref()) {
            (0, None) => baseline.initial(identity),
            (_, overlay) => ActiveSchemaSnapshot::compose(
                identity,
                epoch,
                Arc::clone(baseline),
                overlay,
                limits,
            ),
        }
        .map_err(SpaceSchemaError::from)?;
        if snapshot.generation_id().as_bytes() != &stamp {
            return Err(SpaceRecordsError::SchemaGenerationMismatch.into());
        }

        let types = txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        let predicates = txn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
        let relations = txn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
        let mut type_ids = BTreeMap::new();
        let mut predicate_ids = BTreeMap::new();
        let mut relation_ids = BTreeMap::new();
        for declaration in snapshot.declarations() {
            let name = match declaration {
                SchemaItem::EntityType(definition) => &definition.name,
                SchemaItem::Predicate(definition) => &definition.name,
                SchemaItem::RelationType(definition) => &definition.name,
                _ => continue,
            };
            let (owner, local) = name.split_once(':').ok_or(SpaceSchemaError::from(
                SpaceSchemaCorruption::SchemaEncoding,
            ))?;
            let (namespace, space) = if owner == SYSTEM_SCHEMA_NAMESPACE {
                (NamespaceId::SYSTEM.raw(), SPACE_BASE)
            } else {
                (scope.namespace_id, scope.space_id_bytes)
            };
            let missing = || SpaceRecordsError::SchemaDeclarationMissing(name.clone());
            match declaration {
                SchemaItem::EntityType(_) => {
                    let id = types
                        .get((namespace, space, local))?
                        .ok_or_else(missing)?
                        .value();
                    type_ids.insert(name.clone(), EntityTypeId::from(id));
                }
                SchemaItem::Predicate(_) => {
                    let id = predicates
                        .get((space, name.as_str()))?
                        .ok_or_else(missing)?
                        .value();
                    predicate_ids.insert(name.clone(), PredicateId::from(id));
                }
                SchemaItem::RelationType(_) => {
                    let id = relations
                        .get((space, name.as_str()))?
                        .ok_or_else(missing)?
                        .value();
                    relation_ids.insert(name.clone(), RelationTypeId::from(id));
                }
                _ => {}
            }
        }
        let ids = DeclaredSchemaIds::new(type_ids, predicate_ids, relation_ids);
        Ok(Self::from_snapshot(&snapshot, &ids, limits.view).map_err(SpaceRecordsError::from)?)
    }
}

/// A recall inventory borrows the same snapshot, keys, and visibility as the caller.
pub struct ScopedRecallInventory<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
    keys: &'a dyn EntityKeys,
    admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
    admits_source: &'a dyn Fn(&MemoryMetadata) -> bool,
    relation_labels: OnceCell<RelationLabels>,
    folded_relations: OnceCell<FoldedLabels<PredicateId>>,
    folded_classes: OnceCell<FoldedLabels<AnswerTypeCandidate>>,
}

/// The schema-declared and system predicates a space admits, keyed by
/// their folded label without and with their owner. Read once per
/// inventory; its size is bounded by the declared schema, not by the
/// predicates writes coin.
#[derive(Default)]
struct RelationLabels {
    local: HashMap<String, Vec<PredicateId>>,
    qualified: HashMap<String, Vec<PredicateId>>,
    inverses: HashMap<PredicateId, PredicateId>,
}

impl RelationLabels {
    fn insert(&mut self, qname: &str, id: PredicateId) {
        let local = qname.split_once(':').map_or(qname, |(_, local)| local);
        for (labels, label) in [(&mut self.local, local), (&mut self.qualified, qname)] {
            let ids = labels.entry(schema_label(label)).or_default();
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }

    fn get(&self, query: &str) -> &[PredicateId] {
        let labels = if query.contains(':') {
            &self.qualified
        } else {
            &self.local
        };
        labels.get(query).map_or(&[], Vec::as_slice)
    }
}

/// Labels visible from the space — every entity type and hierarchy, or every
/// declared and system predicate — keyed by the unqualified label folded by
/// one [`LabelFold`]. Read once per inventory, that is once per pinned
/// generation, so a cue's spans cost a map probe each; its size is bounded by
/// the labels the space sees and the lookup allowance that reads them.
struct FoldedLabels<T> {
    analyzer: String,
    labels: HashMap<String, Vec<T>>,
}

impl<T: Copy + PartialEq> FoldedLabels<T> {
    fn new(fold: &dyn LabelFold) -> Self {
        Self {
            analyzer: fold.analyzer().to_owned(),
            labels: HashMap::new(),
        }
    }

    fn insert(&mut self, fold: &dyn LabelFold, label: &str, value: T) {
        let values = self.labels.entry(class_label(fold, label)).or_default();
        if !values.contains(&value) {
            values.push(value);
        }
    }

    fn get(&self, folded: &str) -> &[T] {
        self.labels.get(folded).map_or(&[], Vec::as_slice)
    }
}

impl<'a> ScopedRecallInventory<'a> {
    #[must_use]
    pub fn new(
        txn: &'a ReadTransaction,
        scope: RowScope,
        keys: &'a dyn EntityKeys,
        admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
        admits_source: &'a dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            txn,
            scope,
            keys,
            admits_mention,
            admits_source,
            relation_labels: OnceCell::new(),
            folded_relations: OnceCell::new(),
            folded_classes: OnceCell::new(),
        }
    }

    pub fn lookup_subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        self.lookup_subject_names(span, budget, None)
    }

    /// Resolve spellings and redirects at a recorded cutoff. Citation and key
    /// admission use the same pinned records as the retained binding.
    pub fn lookup_subjects_at_record(
        &self,
        span: &str,
        cutoff: u64,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        self.lookup_subject_names(span, budget, Some(cutoff))
    }

    fn lookup_subject_names(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
        cutoff: Option<u64>,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        let read = self.scoped_read(cutoff)?;
        self.lookup_subjects_on(&read, span, budget)
    }

    fn scoped_read(&self, cutoff: Option<u64>) -> Result<ScopedRead<'_>, ScopedReadError> {
        ScopedRead::open(
            self.txn,
            self.scope,
            cutoff,
            None,
            ReadAdmission::new(self.keys, self.admits_mention, self.admits_source),
        )
    }

    /// Resolve the spelling using the already-admitted read: the entities
    /// holding it as a name or confirmed alias, else the one entity a
    /// binding stated spelling names ([`Self::stated_subject`]), else the one
    /// entity holding it as a description ([`Self::described_subject`]).
    pub fn lookup_subjects_on(
        &self,
        read: &ScopedRead<'_>,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            budget.probe()?;
            let folded = fold_name(span);
            if let Some(tag) =
                subject_name_tag_normalized(self.keys, read.tag_generation()?, &folded)?
            {
                self.admit_binding(read, EntityBinding::SubjectName(tag), budget, matches)?;
                if matches.is_empty() {
                    if let Some(entity) = self.stated_subject(read, &folded, budget)? {
                        budget.admit(matches, entity)?;
                    } else if let Some(entity) = self.described_subject(read, &folded, budget)? {
                        budget.admit(matches, entity)?;
                    }
                }
            }
            Ok(())
        })
    }

    /// The one entity the stated spellings `folded` name at this pin
    /// ([`crate::entity::stated_aliases`]): each binding row recorded by the
    /// pin's recorded instant, stated by an active memory of the scope the
    /// read admits, counted by its canonical entity. Several such entities
    /// name none.
    fn stated_subject(
        &self,
        read: &ScopedRead<'_>,
        folded: &str,
        budget: &mut InventoryBudget,
    ) -> Result<Option<EntityId>, InventoryLookupError> {
        budget.probe()?;
        let Some(rows) = stated_rows(self.txn, self.keys, self.scope, folded)? else {
            return Ok(None);
        };
        if rows.is_empty() {
            return Ok(None);
        }
        let cutoff = match read.coordinates().recorded() {
            RecordedSelection::Current(_) => None,
            RecordedSelection::Through(cutoff) => Some(cutoff),
            RecordedSelection::ThroughStamp(stamp) => Some(stamp.recorded_at()),
        };
        let memories = self.txn.open_table(MEMORIES_TABLE)?;
        let mut holders = BTreeSet::new();
        for (entity, stated) in rows {
            if !stated.binds()
                || cutoff.is_some_and(|cutoff| stated.recorded_at_unix_nanos() > cutoff)
            {
                continue;
            }
            budget.probe()?;
            let Some(memory) = memories
                .get(&stated.memory().to_be_bytes())?
                .map(|row| row.value())
            else {
                continue;
            };
            if !is_active_memory_of(&memory, self.scope, stated.memory())
                || !(self.admits_source)(&memory)
            {
                continue;
            }
            if let Some(visible) = read.canonical_entity(entity, budget)? {
                holders.insert(visible.canonical().key().id());
            }
        }
        let mut holders = holders.into_iter();
        Ok(match (holders.next(), holders.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        })
    }

    /// The one entity the description `folded` names at this pin
    /// ([`crate::entity::descriptions`]): the single holder of the
    /// unscoped description; when no entity visible to the read holds it,
    /// the single holder of its words whatever anchor each description is
    /// scoped to ("build server" → the build server a speaker called "my
    /// build server"). Each holder visible to the read is counted by its
    /// canonical entity under [`single_holder`]. Several holders, or more
    /// rows than a lookup reads, name none.
    fn described_subject(
        &self,
        read: &ScopedRead<'_>,
        folded: &str,
        budget: &mut InventoryBudget,
    ) -> Result<Option<EntityId>, InventoryLookupError> {
        budget.probe()?;
        let Some(tag) = subject_name_tag_normalized(self.keys, read.tag_generation()?, folded)?
        else {
            return Ok(None);
        };
        let (ns, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let unscoped = match self.txn.open_table(ENTITY_DESCRIPTION_KEYS_TABLE) {
            Ok(table) => capped(
                table
                    .range((ns, space, tag, [0; 16])..=(ns, space, tag, [0xFF; 16]))?
                    .map(|row| row.map(|(key, _)| key.value().3)),
            )?,
            Err(redb::TableError::TableDoesNotExist(_)) => Some(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let Some(unscoped) = unscoped else {
            return Ok(None);
        };
        let holders = self.visible_holders(read, unscoped, budget)?;
        if !holders.is_empty() {
            return Ok(single_holder(&holders));
        }
        let anchored = match self.txn.open_table(ENTITY_DESCRIPTION_WORDS_TABLE) {
            Ok(table) => capped(
                table
                    .range(
                        (ns, space, tag, [0; 16], [0; 32])
                            ..=(ns, space, tag, [0xFF; 16], [0xFF; 32]),
                    )?
                    .map(|row| row.map(|(key, _)| key.value().3)),
            )?,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let Some(anchored) = anchored else {
            return Ok(None);
        };
        let holders = self.visible_holders(read, anchored, budget)?;
        Ok(single_holder(&holders))
    }

    /// Each of `described` visible to the read, as its canonical entity,
    /// with whether that entity is confirmed.
    fn visible_holders(
        &self,
        read: &ScopedRead<'_>,
        described: Vec<EntityId>,
        budget: &mut InventoryBudget,
    ) -> Result<BTreeMap<EntityId, bool>, InventoryLookupError> {
        let entities = self.txn.open_table(ENTITIES_TABLE)?;
        let mut holders = BTreeMap::new();
        for entity in described {
            budget.probe()?;
            let Some(visible) = read.canonical_entity(entity, budget)? else {
                continue;
            };
            let canonical = visible.canonical().key().id();
            if holders.contains_key(&canonical) {
                continue;
            }
            let confirmed = entities
                .get(&canonical.to_bytes())?
                .is_some_and(|row| row.value().standing() == EntityStanding::Confirmed);
            holders.insert(canonical, confirmed);
        }
        Ok(holders)
    }

    /// Return the distinct canonical IDs for a typed name or alias at this pin.
    pub fn lookup_binding_on(
        &self,
        read: &ScopedRead<'_>,
        binding: EntityBinding,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        let mut matches = BTreeSet::new();
        let result = self.admit_binding(read, binding, budget, &mut matches);
        inventory_match(result, matches)
    }

    fn admit_binding(
        &self,
        read: &ScopedRead<'_>,
        binding: EntityBinding,
        budget: &mut InventoryBudget,
        matches: &mut BTreeSet<EntityId>,
    ) -> Result<(), InventoryLookupError> {
        if read.scope() != self.scope || !std::ptr::eq(read.transaction(), self.txn) {
            return Err(ScopedReadError::WitnessMismatch.into());
        }
        let mut cursor = read.cursor(IndexKey::Binding(binding), budget)?;
        loop {
            match cursor.next(budget)? {
                CursorItem::Entity(entity) => {
                    budget.admit(matches, entity.canonical().key().id())?
                }
                CursorItem::Exhausted => return Ok(()),
                CursorItem::Refused(_) => {}
                CursorItem::Stopped(_) => return Err(InventoryLookupError::Exhausted),
                CursorItem::Claim(_) => unreachable!("entity bindings only yield entity rows"),
            }
        }
    }

    /// The predicates a cue span names as a relation: a schema-declared or
    /// system predicate whose label folds to the span, and an open predicate
    /// coined in this exact space whose readable stem or recorded wording
    /// the span spells. A proper property prefix can supply a sense when
    /// exact lookup finds none. Each span uses one map probe and key ranges
    /// limited to its own stem and spelling.
    pub fn lookup_predicates(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            let labels = self.relation_labels(budget)?;
            let query = schema_label(span);
            budget.probe()?;
            for id in labels.get(&query) {
                budget.admit(matches, *id)?;
            }
            if !query.contains(':') {
                self.lookup_open_predicates(&query, budget, matches)?;
                self.lookup_surface_matches(&query, budget, matches)?;
            }
            Ok(())
        })
    }

    /// Read one spelling range. Exact entries sort first and a prefix only
    /// supplies senses when no exact source identified a predicate.
    fn lookup_surface_matches(
        &self,
        query: &str,
        budget: &mut InventoryBudget,
        matches: &mut BTreeSet<PredicateId>,
    ) -> Result<(), InventoryLookupError> {
        let words = surface_label(query);
        let space = self.scope.space_id_bytes;
        let exact = PredicateSurfaceKind::Exact as u8;
        let last = if matches.is_empty() {
            PredicateSurfaceKind::PropertyPrefix as u8
        } else {
            exact
        };
        let surfaces = self.txn.open_table(PREDICATE_SURFACES_TABLE)?;
        budget.probe()?;
        let mut entries = surfaces
            .range((space, words.as_str(), exact, 0)..=(space, words.as_str(), last, u32::MAX))?;
        let mut first_kind = None;
        while let Some(entry) = budget.next(&mut entries)? {
            let (key, _) = entry?;
            let (_, _, kind, id) = key.value();
            if *first_kind.get_or_insert(kind) != kind {
                break;
            }
            budget.admit(matches, PredicateId::from(id))?;
        }
        Ok(())
    }

    /// The senses of `senses` the space links to `entity` at `at`, each with
    /// the kinds of value its claims hold at the other end: a live claim under
    /// the sense with `entity` as its subject (one key range of the cell
    /// index per sense), or with `entity` as its object (one `(entity,
    /// sense)` key range of the object index per sense). Liveness is
    /// [`StepRead::edges`]'s, the same a graph walk steps by.
    ///
    /// # Errors
    /// [`InventoryLookupError::Exhausted`] once the allowance runs out, and
    /// storage errors.
    pub fn lookup_relation_links(
        &self,
        senses: &[PredicateId],
        entity: EntityId,
        at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        let mut links: BTreeMap<(PredicateId, LinkEnd), BTreeSet<StoredValue>> = BTreeMap::new();
        if senses.is_empty() {
            return Ok(Vec::new());
        }
        let step = StepRead::new(
            self.txn,
            self.scope,
            at,
            crate::query_access::ReadAdmission::new(
                self.keys,
                self.admits_mention,
                self.admits_source,
            ),
        )?;
        let mut edges = Vec::new();
        for (end, link) in [
            (StepEnd::Subject, LinkEnd::Subject),
            (StepEnd::Object, LinkEnd::Object),
        ] {
            for sense in senses {
                budget.probe()?;
                edges.clear();
                let take = u32::try_from(budget.probes_left() / 2).unwrap_or(u32::MAX);
                let read = step.edges(entity, *sense, end, take, &mut edges)?;
                budget.spend(read.lookups as usize)?;
                if read.more {
                    return Err(InventoryLookupError::Exhausted);
                }
                if edges.is_empty() {
                    continue;
                }
                let values = links.entry((*sense, link)).or_default();
                for edge in &edges {
                    match edge.far() {
                        StepFar::Entity(far) => {
                            if let Some(class) = Self::entity_class(step.scoped(), *far, budget)? {
                                values.insert(StoredValue::Entity(class));
                            }
                        }
                        StepFar::Value(value) => {
                            values.insert(value.clone());
                        }
                    }
                    if end == StepEnd::Subject && edge.event_at_unix_nanos().is_some() {
                        values.insert(StoredValue::Time);
                    }
                }
            }
        }
        Ok(links
            .into_iter()
            .map(|((predicate, end), values)| {
                RelationLink::new(predicate, end, values.into_iter().collect())
            })
            .collect())
    }

    /// The entities `holder` holds under `brain:holds` by a claim live at
    /// `at` whose far end is an entity, each once: one range of the cell
    /// index. None when the store declares no `brain:holds`.
    pub fn lookup_holdings(
        &self,
        holder: EntityId,
        at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<EntityId>, InventoryLookupError> {
        budget.probe()?;
        let Some(holds) = crate::sets::HoldsPredicate::resolve(self.txn)? else {
            return Ok(Vec::new());
        };
        let step = StepRead::new(
            self.txn,
            self.scope,
            at,
            crate::query_access::ReadAdmission::new(
                self.keys,
                self.admits_mention,
                self.admits_source,
            ),
        )?;
        let mut edges = Vec::new();
        let take = u32::try_from(budget.probes_left()).unwrap_or(u32::MAX);
        let read = step.edges(holder, holds.id(), StepEnd::Subject, take, &mut edges)?;
        budget.spend(read.lookups as usize)?;
        if read.more {
            return Err(InventoryLookupError::Exhausted);
        }
        let mut held: Vec<EntityId> = Vec::new();
        for edge in &edges {
            if let StepFar::Entity(entity) = edge.far() {
                if !held.contains(entity) {
                    held.push(*entity);
                }
            }
        }
        Ok(held)
    }

    /// The class of the admitted canonical entity image at this pin.
    fn entity_class(
        read: &ScopedRead<'_>,
        id: EntityId,
        budget: &mut InventoryBudget,
    ) -> Result<Option<StoredEntityClass>, InventoryLookupError> {
        Ok(read.canonical_entity(id, budget)?.map(|entity| {
            let row = entity.row();
            let kind = row.kind();
            StoredEntityClass::new(row.entity_type(), kind.as_ref().map(|kind| kind.as_str()))
        }))
    }

    fn relation_labels(
        &self,
        budget: &mut InventoryBudget,
    ) -> Result<&RelationLabels, InventoryLookupError> {
        if let Some(labels) = self.relation_labels.get() {
            return Ok(labels);
        }
        let labels = self.read_relation_labels(budget)?;
        Ok(self.relation_labels.get_or_init(|| labels))
    }

    /// Every declared or system predicate label visible from the space. With
    /// a space schema, a label of the space's own owner counts only while the
    /// schema declares it; without one, a row declared by a schema upload
    /// under that exact name counts.
    fn read_relation_labels(
        &self,
        budget: &mut InventoryBudget,
    ) -> Result<RelationLabels, InventoryLookupError> {
        budget.probe()?;
        let active = read_space_schema(self.txn, self.scope)?;
        let predicates = self.txn.open_table(PREDICATES_TABLE)?;
        let mut labels = RelationLabels::default();
        self.visit_rungs(
            PREDICATES_BY_SCOPE_TABLE,
            Rungs::Declared,
            budget,
            |qname, raw, budget| {
                let system = qname
                    .split_once(':')
                    .is_some_and(|(ns, _)| ns == SYSTEM_SCHEMA_NAMESPACE);
                let declared = active
                    .as_ref()
                    .is_some_and(|schema| schema.decls().predicate(qname).is_some());
                if active.is_some() && !system && !declared {
                    return Ok(());
                }
                budget.probe()?;
                if let Some(entry) = predicates.get(raw)? {
                    let row = entry.value();
                    let declared_label = row.origin().is_schema_declared()
                        && qname.split_once(':')
                            == Some((row.namespace.as_str(), row.name.as_str()));
                    if row.id().raw() == raw && (declared || declared_label) {
                        labels.insert(qname, row.id());
                    }
                }
                Ok(())
            },
        )?;
        if let Some(active) = &active {
            for predicate in active.decls().predicates() {
                budget.probe()?;
                let Some(inverse) = &predicate.definition().inverse else {
                    continue;
                };
                // The schema validator has checked reciprocity and the reversed role map.
                let [id] = labels.get(&schema_label(predicate.name().as_str())) else {
                    continue;
                };
                if let [inverse] = labels.get(&schema_label(&inverse.predicate)) {
                    labels.inverses.insert(*id, *inverse);
                }
            }
        }
        Ok(labels)
    }

    /// The open predicates coined in this exact space whose readable stem is
    /// the stem of `query`: one key range under `brain:<stem>--`.
    fn lookup_open_predicates(
        &self,
        query: &str,
        budget: &mut InventoryBudget,
        matches: &mut BTreeSet<PredicateId>,
    ) -> Result<(), InventoryLookupError> {
        let stem = predicate_stem(query);
        let start = format!("{SYSTEM_SCHEMA_NAMESPACE}:{}", open_predicate_prefix(&stem));
        let end = format!("{start}\u{10FFFF}");
        let space = self.scope.space_id_bytes;
        let index = self.txn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
        let predicates = self.txn.open_table(PREDICATES_TABLE)?;
        budget.probe()?;
        let mut entries = index.range((space, start.as_str())..=(space, end.as_str()))?;
        while let Some(entry) = budget.next(&mut entries)? {
            let (key, id) = entry?;
            let (_, qname) = key.value();
            let Some((_, name)) = qname.split_once(':') else {
                continue;
            };
            if predicate_surface(name) != stem {
                continue;
            }
            budget.probe()?;
            let Some(row) = predicates.get(id.value())?.map(|row| row.value()) else {
                continue;
            };
            if row.id().raw() == id.value()
                && !row.origin().is_schema_declared()
                && row.namespace == SYSTEM_SCHEMA_NAMESPACE
                && row.name == name
            {
                budget.admit(matches, row.id())?;
            }
        }
        Ok(())
    }

    /// The predicates whose label folds, under `fold`, to what the span
    /// folds to: `visited` names `visit` and `signed up for` names
    /// `sign_up_for` when the analyzer folds them alike. Predicates whose
    /// folds differ never meet. A declared or system label is folded once per
    /// inventory. An open predicate coined in this exact space is read from
    /// one key range: a suffix-stripping fold keeps a word's spelling apart
    /// from its ending and, at most, its last kept letter (`studi` for
    /// `study`), so every stem that folds alike starts with the fold's first
    /// word without its last letter. A span with an owner names no predicate
    /// here; [`Self::lookup_predicates`] reads it as spelled.
    pub fn lookup_folded_predicates(
        &self,
        span: &str,
        fold: &dyn LabelFold,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            if span.contains(':') {
                return Ok(());
            }
            let query = class_label(fold, span);
            budget.probe()?;
            self.with_folded_relations(fold, budget, |labels, budget| {
                for id in labels.get(&query) {
                    budget.admit(matches, *id)?;
                }
                Ok(())
            })?;
            self.lookup_folded_open_predicates(&query, fold, budget, matches)
                .map(|_| ())
        })
    }

    /// The predicates a cue span names as a relation in any form: a
    /// declared or system label it spells or folds alike with under `fold`,
    /// an open predicate coined in this exact space whose stem it spells or
    /// folds alike with, and an open predicate whose sources wrote the span's
    /// words for it ("won" for `win`). A span with an owner names only the
    /// declared label it spells. An unqualified span costs map probes, a
    /// stem range, and an exact surface range. A property prefix range is
    /// read only when the other lookups found no sense.
    pub fn lookup_relations(
        &self,
        span: &str,
        fold: &dyn LabelFold,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            let query = schema_label(span);
            let labels = self.relation_labels(budget)?;
            budget.probe()?;
            for id in labels.get(&query) {
                budget.admit(matches, *id)?;
            }
            if query.contains(':') {
                return Ok(());
            }
            let folded = class_label(fold, span);
            self.with_folded_relations(fold, budget, |labels, budget| {
                for id in labels.get(&folded) {
                    budget.admit(matches, *id)?;
                }
                Ok(())
            })?;
            if !self.lookup_folded_open_predicates(&folded, fold, budget, matches)? {
                self.lookup_open_predicates(&query, budget, matches)?;
            }
            self.lookup_surface_matches(&query, budget, matches)
        })
    }

    /// Read a predicate signature enrolled by the scope's active schema.
    pub fn lookup_declared_predicate(
        &self,
        predicate: PredicateId,
        budget: &mut InventoryBudget,
    ) -> Result<Option<crate::tables::predicate::PredicateDefinition>, InventoryLookupError> {
        budget.probe()?;
        let table = self.txn.open_table(PREDICATES_TABLE)?;
        let Some(row) = table.get(predicate.raw())? else {
            return Ok(None);
        };
        let definition = row.value();
        let label = schema_label(&format!("{}:{}", definition.namespace, definition.name));
        budget.probe()?;
        Ok(self
            .relation_labels(budget)?
            .get(&label)
            .contains(&predicate)
            .then_some(definition))
    }

    /// Read the authorized inverse of a predicate from the pinned schema.
    pub fn lookup_declared_inverse(
        &self,
        predicate: PredicateId,
        budget: &mut InventoryBudget,
    ) -> Result<Option<PredicateId>, InventoryLookupError> {
        budget.probe()?;
        Ok(self
            .relation_labels(budget)?
            .inverses
            .get(&predicate)
            .copied())
    }

    /// Resolve roles from the declared predicate and an admitted entity's class.
    pub fn lookup_declared_ends(
        &self,
        predicate: PredicateId,
        entity: EntityId,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<LinkEnd>, InventoryLookupError> {
        let Some(definition) = self.lookup_declared_predicate(predicate, budget)? else {
            return Ok(Vec::new());
        };
        let read = self.scoped_read(None)?;
        let Some(entity) = read.canonical_entity(entity, budget)? else {
            return Ok(Vec::new());
        };
        let kind = entity.row().entity_type().raw();
        let subject =
            definition.subject_entity_type_id == 0 || definition.subject_entity_type_id == kind;
        let object_variant = definition.object_type_constraint_byte;
        let object = (object_variant
            == crate::schema::predicate::ObjectConstraint::ANY.object_type_byte
            || object_variant
                == crate::schema::predicate::ObjectConstraint::entity(0).object_type_byte)
            && (definition.object_entity_type_id == 0 || definition.object_entity_type_id == kind);
        Ok([(subject, LinkEnd::Subject), (object, LinkEnd::Object)]
            .into_iter()
            .filter_map(|(admitted, end)| admitted.then_some(end))
            .collect())
    }

    /// Run `visit` over the declared and system predicate labels folded by
    /// `fold`, read once per inventory for its analyzer.
    fn with_folded_relations(
        &self,
        fold: &dyn LabelFold,
        budget: &mut InventoryBudget,
        visit: impl FnOnce(
            &FoldedLabels<PredicateId>,
            &mut InventoryBudget,
        ) -> Result<(), InventoryLookupError>,
    ) -> Result<(), InventoryLookupError> {
        match self.folded_relations.get() {
            Some(labels) if labels.analyzer == fold.analyzer() => visit(labels, budget),
            Some(_) => {
                let labels = self.read_folded_relations(fold, budget)?;
                visit(&labels, budget)
            }
            None => {
                let labels = self.read_folded_relations(fold, budget)?;
                visit(self.folded_relations.get_or_init(|| labels), budget)
            }
        }
    }

    /// The declared and system predicate labels the space admits, each under
    /// its unqualified label folded by `fold`.
    fn read_folded_relations(
        &self,
        fold: &dyn LabelFold,
        budget: &mut InventoryBudget,
    ) -> Result<FoldedLabels<PredicateId>, InventoryLookupError> {
        let mut folded = FoldedLabels::new(fold);
        for (label, ids) in &self.relation_labels(budget)?.local {
            for id in ids {
                folded.insert(fold, label, *id);
            }
        }
        Ok(folded)
    }

    /// The open predicates coined in this exact space whose readable stem
    /// folds, under `fold`, to the folded `query`; `false` when the fold is
    /// too short to range on and nothing was read.
    fn lookup_folded_open_predicates(
        &self,
        query: &str,
        fold: &dyn LabelFold,
        budget: &mut InventoryBudget,
        matches: &mut BTreeSet<PredicateId>,
    ) -> Result<bool, InventoryLookupError> {
        let first = query.split(' ').next().unwrap_or_default();
        let mut kept = first.chars();
        kept.next_back();
        let prefix = kept.as_str();
        if prefix.chars().count() < MIN_FOLDED_PREFIX_CHARS
            || !prefix.chars().all(char::is_alphanumeric)
        {
            return Ok(false);
        }
        let start = format!("{SYSTEM_SCHEMA_NAMESPACE}:{prefix}");
        let end = format!("{start}\u{10FFFF}");
        let space = self.scope.space_id_bytes;
        let index = self.txn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
        let predicates = self.txn.open_table(PREDICATES_TABLE)?;
        budget.probe()?;
        let mut entries = index.range((space, start.as_str())..=(space, end.as_str()))?;
        while let Some(entry) = budget.next(&mut entries)? {
            let (key, id) = entry?;
            let (_, qname) = key.value();
            let Some((_, name)) = qname.split_once(':') else {
                continue;
            };
            let surface = predicate_surface(name);
            if surface == name || class_label(fold, surface) != query {
                continue;
            }
            budget.probe()?;
            let Some(row) = predicates.get(id.value())?.map(|row| row.value()) else {
                continue;
            };
            if row.id().raw() == id.value()
                && !row.origin().is_schema_declared()
                && row.namespace == SYSTEM_SCHEMA_NAMESPACE
                && row.name == name
            {
                budget.admit(matches, row.id())?;
            }
        }
        Ok(true)
    }

    pub fn lookup_answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            budget.probe()?;
            self.lookup_entity_types(span, budget, matches)?;
            let hierarchies = self.txn.open_table(RELATION_TYPES_TABLE)?;
            self.visit_labels(
                RELATION_TYPES_BY_SCOPE_TABLE,
                span,
                budget,
                |qname, raw, budget| {
                    budget.probe()?;
                    if let Some(entry) = hierarchies.get(raw)? {
                        let row = entry.value();
                        if row.id().raw() == raw
                            && row.is_hierarchy()
                            && qname.split_once(':')
                                == Some((row.namespace.as_str(), row.name.as_str()))
                        {
                            budget.admit(matches, AnswerTypeCandidate::Hierarchy(row.id()))?;
                        }
                    }
                    Ok(())
                },
            )
        })
    }

    /// The classes whose unqualified label folds, under `fold`, to what the
    /// span folds to: `parties` names the class `party` when the analyzer
    /// folds both alike. Classes whose folds differ never meet, and classes
    /// whose labels fold alike are all candidates. A span with an owner
    /// names no class here; [`Self::lookup_answer_types`] reads it as spelled.
    pub fn lookup_folded_answer_types(
        &self,
        span: &str,
        fold: &dyn LabelFold,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            if span.contains(':') {
                return Ok(());
            }
            let query = class_label(fold, span);
            budget.probe()?;
            let read;
            let labels = match self.folded_classes.get() {
                Some(labels) if labels.analyzer == fold.analyzer() => labels,
                Some(_) => {
                    read = self.read_folded_classes(fold, budget)?;
                    &read
                }
                None => {
                    let labels = self.read_folded_classes(fold, budget)?;
                    self.folded_classes.get_or_init(|| labels)
                }
            };
            for class in labels.get(&query) {
                budget.admit(matches, *class)?;
            }
            Ok(())
        })
    }

    /// Every entity type the space's type chain resolves, narrowest scope
    /// first so a narrower type shadows a wider one of the same name, and
    /// every hierarchy visible from the space, each under its folded label.
    fn read_folded_classes(
        &self,
        fold: &dyn LabelFold,
        budget: &mut InventoryBudget,
    ) -> Result<FoldedLabels<AnswerTypeCandidate>, InventoryLookupError> {
        let mut labels = FoldedLabels::new(fold);
        let scope = TypeScope::space(self.scope.namespace_id, self.scope.space_id_bytes);
        let index = self.txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        let types = self.txn.open_table(ENTITY_TYPES_TABLE)?;
        let mut shadowed = BTreeSet::new();
        for (ns, space) in scope.chain() {
            budget.probe()?;
            let mut entries = index.range((ns, space, "")..=(ns, space, "\u{10FFFF}"))?;
            while let Some(entry) = budget.next(&mut entries)? {
                let (key, id) = entry?;
                let (_, _, name) = key.value();
                if !shadowed.insert(name.to_owned()) {
                    continue;
                }
                budget.probe()?;
                if let Some(row) = types.get(id.value())?.map(|row| row.value()) {
                    if row.id().raw() == id.value() && row.namespace_id == ns && row.name == name {
                        labels.insert(fold, name, AnswerTypeCandidate::EntityType(row.id()));
                    }
                }
            }
        }
        let hierarchies = self.txn.open_table(RELATION_TYPES_TABLE)?;
        self.visit_rungs(
            RELATION_TYPES_BY_SCOPE_TABLE,
            Rungs::All,
            budget,
            |qname, raw, budget| {
                budget.probe()?;
                if let Some(entry) = hierarchies.get(raw)? {
                    let row = entry.value();
                    if row.id().raw() == raw
                        && row.is_hierarchy()
                        && qname.split_once(':')
                            == Some((row.namespace.as_str(), row.name.as_str()))
                    {
                        labels.insert(fold, &row.name, AnswerTypeCandidate::Hierarchy(row.id()));
                    }
                }
                Ok(())
            },
        )?;
        Ok(labels)
    }

    fn lookup_entity_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
        matches: &mut BTreeSet<AnswerTypeCandidate>,
    ) -> Result<(), InventoryLookupError> {
        let query = schema_label(span);
        let local = match query.split_once(':') {
            Some((ns, local)) if ns == SYSTEM_SCHEMA_NAMESPACE => local,
            Some((_, local)) => {
                budget.probe()?;
                let Some(schema) = read_space_schema(self.txn, self.scope)? else {
                    return Ok(());
                };
                let mut declarations = schema.decls().entity_types();
                loop {
                    let Some(decl) = budget.next(&mut declarations)? else {
                        return Ok(());
                    };
                    if schema_label(decl.as_str()) == query {
                        break local;
                    }
                }
            }
            None => &query,
        };
        let scope = TypeScope::space(self.scope.namespace_id, self.scope.space_id_bytes);
        let index = self.txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        let types = self.txn.open_table(ENTITY_TYPES_TABLE)?;
        let mut shadowed = BTreeSet::new();
        for (ns, space) in scope.chain() {
            budget.probe()?;
            let mut entries = index.range((ns, space, "")..=(ns, space, "\u{10FFFF}"))?;
            while let Some(entry) = budget.next(&mut entries)? {
                let (key, id) = entry?;
                let (_, _, name) = key.value();
                if schema_label(name) != local || !shadowed.insert(name.to_owned()) {
                    continue;
                }
                budget.probe()?;
                if let Some(row) = types.get(id.value())?.map(|row| row.value()) {
                    if row.id().raw() == id.value() && row.namespace_id == ns && row.name == name {
                        budget.admit(matches, AnswerTypeCandidate::EntityType(row.id()))?;
                    }
                }
            }
        }
        Ok(())
    }

    fn visit_labels(
        &self,
        table: TableDefinition<'static, ([u8; 16], &'static str), u32>,
        span: &str,
        budget: &mut InventoryBudget,
        mut visit: impl FnMut(&str, u32, &mut InventoryBudget) -> Result<(), InventoryLookupError>,
    ) -> Result<(), InventoryLookupError> {
        let query = schema_label(span);
        let qualified = query.contains(':');
        self.visit_rungs(table, Rungs::All, budget, |qname, raw, budget| {
            let label = if qualified {
                qname
            } else {
                qname.split_once(':').map_or(qname, |(_, local)| local)
            };
            if schema_label(label) == query {
                visit(qname, raw, budget)?;
            }
            Ok(())
        })
    }

    /// Visit each label visible from the space once, narrowest rung first:
    /// the space's own rows, then the namespace base under the system owner
    /// and the space's owner. A label a narrower rung holds shadows the same
    /// qualified name in a wider one.
    fn visit_rungs(
        &self,
        table: TableDefinition<'static, ([u8; 16], &'static str), u32>,
        rungs: Rungs,
        budget: &mut InventoryBudget,
        mut visit: impl FnMut(&str, u32, &mut InventoryBudget) -> Result<(), InventoryLookupError>,
    ) -> Result<(), InventoryLookupError> {
        let index = self.txn.open_table(table)?;
        budget.probe()?;
        let owner = self
            .txn
            .open_table(NAMESPACES_TABLE)?
            .get(self.scope.namespace_id)?
            .map(|row| row.value().name);
        let system = format!("{SYSTEM_SCHEMA_NAMESPACE}:");
        let owned = owner
            .as_deref()
            .filter(|name| *name != SYSTEM_SCHEMA_NAMESPACE)
            .map(|name| format!("{name}:"));
        let space = self.scope.space_id_bytes;
        let last = "\u{10FFFF}";
        let mut ranges: Vec<([u8; 16], String, String)> = Vec::with_capacity(4);
        if space != SPACE_BASE {
            match rungs {
                Rungs::All => ranges.push((space, String::new(), last.to_owned())),
                // In a space's own rows the system owner holds only the open
                // predicates writes coin there; a declared visit steps over them.
                Rungs::Declared => {
                    ranges.push((space, String::new(), system.clone()));
                    ranges.push((
                        space,
                        format!("{SYSTEM_SCHEMA_NAMESPACE};"),
                        last.to_owned(),
                    ));
                }
            }
        }
        for prefix in std::iter::once(&system).chain(owned.as_ref()) {
            ranges.push((SPACE_BASE, prefix.clone(), format!("{prefix}{last}")));
        }
        let mut shadowed = BTreeSet::new();
        for (rung, start, end) in &ranges {
            budget.probe()?;
            let mut entries = index.range((*rung, start.as_str())..=(*rung, end.as_str()))?;
            while let Some(entry) = budget.next(&mut entries)? {
                let (key, id) = entry?;
                let (_, qname) = key.value();
                if rungs == Rungs::Declared && is_open_name(qname) {
                    continue;
                }
                if shadowed.insert(qname.to_owned()) {
                    visit(qname, id.value(), budget)?;
                }
            }
        }
        Ok(())
    }
}

/// Which rows of a label index a visit reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rungs {
    /// Every row visible from the space.
    All,
    /// Only names a schema declares: the open predicates a write coins are
    /// looked up by their stem instead.
    Declared,
}

/// Whether `qname` is an open predicate name under the system owner.
fn is_open_name(qname: &str) -> bool {
    qname.split_once(':').is_some_and(|(owner, name)| {
        owner == SYSTEM_SCHEMA_NAMESPACE && predicate_surface(name) != name
    })
}

fn lookup<T: Ord>(
    span: &str,
    budget: &mut InventoryBudget,
    search: impl FnOnce(
        &str,
        &mut InventoryBudget,
        &mut BTreeSet<T>,
    ) -> Result<(), InventoryLookupError>,
) -> Result<InventoryMatch<T>, InventoryLookupError> {
    if span.len() > budget.max_span_bytes {
        return Ok(InventoryMatch::Exhausted);
    }
    let span = span.trim();
    if span.is_empty() {
        return Ok(InventoryMatch::Unknown);
    }
    let mut ids = BTreeSet::new();
    let result = search(span, budget, &mut ids);
    inventory_match(result, ids)
}

fn inventory_match<T>(
    result: Result<(), InventoryLookupError>,
    ids: BTreeSet<T>,
) -> Result<InventoryMatch<T>, InventoryLookupError> {
    match result {
        Ok(()) => Ok(match ids.len() {
            0 => InventoryMatch::Unknown,
            1 => InventoryMatch::Unique(ids.into_iter().next().expect("one candidate")),
            _ => InventoryMatch::Ambiguous(ids.into_iter().collect()),
        }),
        Err(InventoryLookupError::Exhausted) => Ok(InventoryMatch::Exhausted),
        Err(error) => Err(error),
    }
}

fn schema_label(label: &str) -> String {
    fold_name(&label.replace(['_', '-'], " "))
}

/// `label` as a folded class lookup compares it: the schema label, folded by
/// `fold` unless the fold leaves nothing.
fn class_label(fold: &dyn LabelFold, label: &str) -> String {
    let label = schema_label(label);
    let folded = fold_name(&fold.fold(&label));
    if folded.is_empty() {
        label
    } else {
        folded
    }
}

/// The described entities of a description lookup's rows, in key order;
/// `None` past [`MAX_REFERENCE_HOLDERS`] rows, which name no holder.
fn capped(
    rows: impl Iterator<Item = Result<[u8; 16], redb::StorageError>>,
) -> Result<Option<Vec<EntityId>>, InventoryLookupError> {
    let mut described = Vec::new();
    for entity in rows {
        if described.len() == MAX_REFERENCE_HOLDERS {
            return Ok(None);
        }
        described.push(EntityId::from_bytes(entity?));
    }
    Ok(Some(described))
}

/// The one entity a description names among its visible `holders`, each
/// with whether it is confirmed: the only holder, confirmed or open, else
/// the only confirmed holder, an open co-holder being an unresolved
/// reference.
fn single_holder(holders: &BTreeMap<EntityId, bool>) -> Option<EntityId> {
    fn only(mut ids: impl Iterator<Item = EntityId>) -> Option<EntityId> {
        match (ids.next(), ids.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        }
    }
    only(holders.keys().copied()).or_else(|| {
        only(
            holders
                .iter()
                .filter(|(_, confirmed)| **confirmed)
                .map(|(id, _)| *id),
        )
    })
}

#[path = "inventory_described.rs"]
mod described;
pub use described::CueStatement;

#[cfg(all(test, not(miri)))]
#[path = "inventory_tests.rs"]
mod tests;

#[cfg(all(test, not(miri)))]
#[path = "inventory_stated_alias_tests.rs"]
mod stated_alias_tests;

#[cfg(all(test, not(miri)))]
#[path = "inventory_description_key_tests.rs"]
mod description_key_tests;

#[cfg(all(test, not(miri)))]
#[path = "inventory_description_words_tests.rs"]
mod description_words_tests;
