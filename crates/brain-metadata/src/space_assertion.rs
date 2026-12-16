//! An exact-space records generation holds one active assertion set per memory.

use brain_core::nodes::assertion_derivation::{AssertionRowRef, AssertionSetRows, StageState};
use brain_core::nodes::relation::{
    GenericRelation, GenericRelationLabel, GenericRelationSlot, RelationQualification, RelationRole,
};
use brain_core::nodes::{
    Assertion, AssertionTimeError, CitedValue, PredicateResolution, Role, StructuralSlot, Value,
    ValueError,
};
use brain_core::time::{Span, SpanError};
use brain_core::{EntityId, MemoryId, NamespaceId, SubjectId};
use brain_crypto::SealedSecret;
use brain_storage::wal::payload::{
    decode_assertion_set_rows, encode_assertion_set_rows, AssertionSetCodecError,
    AssertionSetCodecLimits, MAX_DERIVATION_RECORD_BYTES,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableMultimapTable, ReadableTable, WriteTransaction};
use zeroize::Zeroizing;

use crate::relation::ops::SpaceRelation;
use crate::space_occurrence::OccurrenceProjection;
use crate::tables::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys};
use crate::tables::{scope::RowScope, SPACE_ASSERTION_SETS_TABLE};
use crate::{OwnerRefusal, SpaceDerivationError, StatementWriteTransaction};

use brain_core::nodes::assertion_derivation::AssertionId;
use brain_core::nodes::AssertionTimeBounds;
use brain_core::{RelationId, StatementId};
use redb::{MultimapTableDefinition, TableDefinition};

use crate::space_occurrence::EventPostingTime;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

const PURPOSE: &str = "brain:space-assertion-set";

#[derive(Debug, thiserror::Error)]
pub enum AssertionTableError {
    #[error("the assertion set does not belong to this namespace")]
    WrongScope,
    #[error("the assertion set requires its publication LSN")]
    MissingLsn,
    #[error("the stored assertion set belongs to a different memory")]
    WrongMemory,
    #[error("the stored assertion set exceeds the publication ceiling")]
    SetTooLarge,
    #[error("assertion set payload: {0}")]
    Codec(#[from] AssertionSetCodecError),
    #[error("assertion set seal encoding: {0}")]
    SealEncoding(#[from] rkyv::rancor::Error),
    #[error("assertion set key: {0}")]
    Key(#[from] MentionKeyError),
    #[error("assertion value citation: {0}")]
    Value(#[from] ValueError),
    #[error("assertion time citation: {0}")]
    Time(#[from] AssertionTimeError),
    #[error("assertion citation: {0}")]
    AssertionCitation(#[source] SpanError),
    #[error("detection receipt citation: {0}")]
    Finding(#[from] SpanError),
    #[error("assertion projection time: {0}")]
    Projection(#[source] Box<SpaceDerivationError>),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
}

impl AssertionTableError {
    fn projection(error: SpaceDerivationError) -> Self {
        Self::Projection(Box::new(error))
    }
}

pub struct SpaceAssertionTable<'a> {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    keys: &'a dyn SubjectDataKeys,
    limits: AssertionSetCodecLimits,
}

impl<'a> SpaceAssertionTable<'a> {
    pub fn for_generation(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        keys: &'a dyn SubjectDataKeys,
    ) -> Self {
        Self::new(
            identity,
            namespace,
            keys,
            crate::space_derivation::ASSERTION_LIMITS,
        )
    }

    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        keys: &'a dyn SubjectDataKeys,
        limits: AssertionSetCodecLimits,
    ) -> Self {
        Self {
            identity,
            namespace,
            keys,
            limits,
        }
    }

    pub fn read(
        &self,
        txn: &ReadTransaction,
        memory: MemoryId,
        subject: Option<SubjectId>,
        text: &str,
    ) -> Result<Option<(Lsn, AssertionSetRows)>, AssertionTableError> {
        let key = self.active_key(memory)?;
        match txn.open_table(SPACE_ASSERTION_SETS_TABLE) {
            Ok(table) => table
                .get(key)?
                .map(|stored| self.decode(memory, subject, text, stored.value()))
                .transpose(),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn read_in_txn(
        &self,
        txn: &WriteTransaction,
        memory: MemoryId,
        subject: Option<SubjectId>,
        text: &str,
    ) -> Result<Option<(Lsn, AssertionSetRows)>, AssertionTableError> {
        let key = self.active_key(memory)?;
        let table = txn.open_table(SPACE_ASSERTION_SETS_TABLE)?;
        let stored = table.get(key)?;
        stored
            .map(|stored| self.decode(memory, subject, text, stored.value()))
            .transpose()
    }

    /// File the set alongside its projections after the owner has guarded publication.
    pub fn put(
        &self,
        txn: &StatementWriteTransaction,
        rows: &AssertionSetRows,
        subject: Option<SubjectId>,
        lsn: Lsn,
    ) -> Result<(), SpaceDerivationError> {
        let memory = rows.key().memory_id();
        let key = self.active_key(memory)?;
        let aad = self.aad(memory, lsn)?;
        let plain = Zeroizing::new(encode_assertion_set_rows(rows, self.limits)?);
        let seal = match subject {
            Some(subject) => self.keys.seal_subject_payload(subject, &aad, &plain),
            None => self.keys.seal_space_payload(&aad, &plain),
        }
        .map_err(AssertionTableError::from)?;
        let sealed =
            rkyv::to_bytes::<rkyv::rancor::Error>(&seal).map_err(AssertionTableError::from)?;
        check_stored_size(&sealed)?;

        let scope = RowScope::new(self.namespace, self.identity.space());
        let relations = SpaceRelation::new(scope);
        let mut table = txn.open_table(SPACE_ASSERTION_SETS_TABLE)?;
        if table.get(key)?.is_some() {
            withdraw_entity_projections(txn, scope, memory)?;
        }
        for row in rows.rows().filter(|row| !row.assertion().nested()) {
            OccurrenceProjection::new(row.assertion()).publish(txn, scope, row.id())?;
            publish_generic_edges(txn, &relations, row)?;
        }
        table.insert(key, (lsn.raw(), sealed.as_slice()))?;
        Ok(())
    }

    pub fn remove(
        &self,
        txn: &StatementWriteTransaction,
        memory: MemoryId,
    ) -> Result<(), SpaceDerivationError> {
        let key = self.active_key(memory)?;
        let scope = RowScope::new(self.namespace, self.identity.space());
        withdraw_entity_projections(txn, scope, memory)?;
        AssertionProjection::remove_for_source(txn, memory)?;
        txn.open_table(SPACE_ASSERTION_SETS_TABLE)?.remove(key)?;
        Ok(())
    }

    fn active_key(&self, memory: MemoryId) -> Result<[u8; 16], AssertionTableError> {
        if self.namespace.is_system()
            || memory.namespace() != self.namespace
            || memory.reserved() != 0
        {
            return Err(AssertionTableError::WrongScope);
        }
        Ok(memory.to_be_bytes())
    }

    fn decode(
        &self,
        memory: MemoryId,
        subject: Option<SubjectId>,
        text: &str,
        (lsn, bytes): (u64, &[u8]),
    ) -> Result<(Lsn, AssertionSetRows), AssertionTableError> {
        check_stored_size(bytes)?;
        let lsn = Lsn(lsn);
        let aad = self.aad(memory, lsn)?;
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        aligned.extend_from_slice(bytes);
        let seal = rkyv::from_bytes::<SealedSecret, rkyv::rancor::Error>(&aligned)?;
        let plain = match subject {
            Some(subject) => self.keys.open_subject_payload(subject, &aad, &seal)?,
            None => self.keys.open_space_payload(&aad, &seal)?,
        };
        let rows = decode_assertion_set_rows(&plain, self.limits, text)?;
        if rows.key().memory_id() != memory {
            return Err(AssertionTableError::WrongMemory);
        }
        for assertion in rows.assertions() {
            validate_assertion_citations(assertion, text)?;
        }
        if let StageState::Completed(findings) = rows.receipt().detect() {
            for finding in findings.as_slice() {
                finding.span.slice(text)?;
            }
        }
        Ok((lsn, rows))
    }

    fn aad(&self, memory: MemoryId, lsn: Lsn) -> Result<RowAad, AssertionTableError> {
        if lsn == Lsn::ZERO {
            return Err(AssertionTableError::MissingLsn);
        }
        let row = format!(
            "{}/{}/{:032x}/{}",
            self.identity.space().0,
            self.identity.generation(),
            memory.raw(),
            lsn.raw()
        );
        Ok(RowAad::new(
            self.identity.namespace().to_string(),
            row,
            PURPOSE,
        ))
    }
}

fn withdraw_entity_projections(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<(), SpaceDerivationError> {
    OccurrenceProjection::withdraw(txn, scope, memory)?;
    SpaceRelation::new(scope).withdraw_generic_source(txn, memory)?;
    Ok(())
}

pub fn validate_assertion_citations(
    assertion: &Assertion,
    text: &str,
) -> Result<(), AssertionTableError> {
    let check_span = |span: Span| {
        span.slice(text)
            .map_err(AssertionTableError::AssertionCitation)
    };
    check_span(assertion.span())?;
    if let Some(predicate) = assertion.predicate() {
        predicate.validate_for_text(text)?;
    }
    for step in assertion.attribution() {
        if let Some(span) = step.span {
            check_span(span)?;
        }
    }
    for (_, filler) in fillers(assertion) {
        filler.validate_for_text(text)?;
        if let Value::Time(time) = &filler.value {
            time.validate_for_text(text)?;
        }
    }
    Ok(())
}

pub fn fillers(assertion: &Assertion) -> impl Iterator<Item = (StructuralSlot, &CitedValue)> {
    assertion
        .roles()
        .iter()
        .map(|role| (role.slot(), role.filler()))
        .chain(
            assertion
                .circumstances()
                .iter()
                .map(|circumstance| (circumstance.slot(), circumstance.filler())),
        )
}

pub fn entity(filler: &CitedValue) -> Option<EntityId> {
    match filler.value {
        Value::Entity { id, .. } => Some(id),
        _ => None,
    }
}

/// An entity an assertion links to its entity subject, and the role it fills.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntityLink {
    /// The position of the linking filler among the assertion's roles and
    /// circumstances, which keys the edges the link projects.
    pub ordinal: u32,
    pub role: RelationRole,
    pub entity: EntityId,
}

/// The entity subject of an assertion: its first entity `subject` filler.
pub fn subject_entity(assertion: &Assertion) -> Option<EntityId> {
    assertion.roles().iter().find_map(|role| match role {
        Role::Subject(filler) => entity(filler),
        _ => None,
    })
}

/// The qualifier label of a known entity merely named inside a fact's quote,
/// which fills no participant role of the fact.
pub const REFERENT_QUALIFIER: &str = "referent";

/// Every distinct (role, entity) pair the assertion links to `subject`, in
/// slot order: each entity filler of a participant slot (see
/// [`GenericRelationSlot`]), named by its qualifier label or bound schema
/// role. A [`REFERENT_QUALIFIER`] names an entity the quote only mentions: it
/// stays a mention and links nothing. The subject itself is never its own
/// link. This is the one rule for which roles link entities; generic edges and
/// typed projections both read it.
pub fn entity_links(
    assertion: &Assertion,
    subject: EntityId,
) -> Result<Vec<EntityLink>, ValueError> {
    let roles = assertion.roles().iter().map(|role| {
        let label = match role {
            Role::Qualifier { label, .. } => Some(label),
            _ => None,
        };
        (role.slot(), label, role.filler())
    });
    let circumstances = assertion
        .circumstances()
        .iter()
        .map(|circumstance| (circumstance.slot(), None, circumstance.filler()));
    let mut links: Vec<EntityLink> = Vec::new();
    for (ordinal, (slot, label, filler)) in roles.chain(circumstances).enumerate() {
        if label.is_some_and(|label| &**label == REFERENT_QUALIFIER) {
            continue;
        }
        let (Some(slot), Some(to)) = (
            GenericRelationSlot::from_structural_slot(slot),
            entity(filler),
        ) else {
            continue;
        };
        if to == subject {
            continue;
        }
        let name = label.or(filler.schema_role.as_ref()).cloned();
        let role = RelationRole::new(slot, name)?;
        if !links
            .iter()
            .any(|link| (&link.role, link.entity) == (&role, to))
        {
            links.push(EntityLink {
                ordinal: ordinal as u32,
                role,
                entity: to,
            });
        }
    }
    Ok(links)
}

/// An open assertion emits one generic edge per entity link of its entity subject.
fn publish_generic_edges(
    txn: &WriteTransaction,
    relations: &SpaceRelation,
    row: AssertionRowRef<'_>,
) -> Result<(), SpaceDerivationError> {
    let assertion = row.assertion();
    let Some(predicate) = assertion
        .predicate()
        .filter(|predicate| predicate.resolution() == PredicateResolution::Open)
    else {
        return Ok(());
    };
    let Some(from) = subject_entity(assertion) else {
        return Ok(());
    };

    let qualification = RelationQualification {
        polarity: assertion.polarity(),
        modality: assertion.modality(),
        recurrence: assertion.recurrence(),
    };
    let links = entity_links(assertion, from).map_err(|_| OwnerRefusal::EffectsMismatch)?;
    for link in links {
        let label = GenericRelationLabel::new(
            link.role,
            predicate.base_form().into(),
            predicate.definition().into(),
            predicate.lang().into(),
        )
        .map_err(|_| OwnerRefusal::EffectsMismatch)?;
        relations.publish_generic(
            txn,
            &GenericRelation {
                origin: row.id(),
                ordinal: link.ordinal,
                from,
                to: link.entity,
                label,
                qualification,
            },
        )?;
    }
    Ok(())
}

fn check_stored_size(bytes: &[u8]) -> Result<(), AssertionTableError> {
    if bytes.len() > MAX_DERIVATION_RECORD_BYTES {
        return Err(AssertionTableError::SetTooLarge);
    }
    Ok(())
}

type ProjectionKey = (u8, [u8; 16], [u8; 16], u32);
type ProjectionOrigin = (u8, [u8; 16], u32);
type ProjectionRows = ([u8; EventPostingTime::ENCODED_LEN], u64);

const TIMES: TableDefinition<ProjectionKey, ProjectionRows> =
    TableDefinition::new("__assertion_projection_times");
const TIMES_BY_SOURCE: MultimapTableDefinition<[u8; 16], ProjectionOrigin> =
    MultimapTableDefinition::new("__assertion_projection_times_by_source");

#[derive(Clone, Copy)]
pub enum AssertionProjection {
    Occurrence(AssertionId),
    Statement(StatementId),
    Document(StatementId),
    Relation(RelationId),
}

impl AssertionProjection {
    fn key(self) -> (u8, [u8; 16]) {
        match self {
            Self::Occurrence(id) => (0, u128::from(id.ordinal()).to_be_bytes()),
            Self::Statement(id) => (1, id.to_bytes()),
            Self::Document(id) => (2, id.to_bytes()),
            Self::Relation(id) => (3, id.to_bytes()),
        }
    }

    pub fn record(
        self,
        txn: &WriteTransaction,
        source: MemoryId,
        time: EventPostingTime,
        recorded_at: u64,
    ) -> Result<(), SpaceDerivationError> {
        let (kind, id) = self.key();
        let ordinal = time.assertion_id(source)?.ordinal();
        let source = source.to_be_bytes();
        txn.open_table(TIMES)?
            .insert((kind, id, source, ordinal), (*time.as_bytes(), recorded_at))?;
        txn.open_multimap_table(TIMES_BY_SOURCE)?
            .insert(source, (kind, id, ordinal))?;
        Ok(())
    }

    pub fn remove_for_source(
        txn: &WriteTransaction,
        source: MemoryId,
    ) -> Result<(), AssertionTableError> {
        let source = source.to_be_bytes();
        let mut origins = txn.open_multimap_table(TIMES_BY_SOURCE)?;
        let mut times = txn.open_table(TIMES)?;
        for entry in origins.remove_all(source)? {
            let (kind, id, ordinal) = entry?.value();
            times.remove((kind, id, source, ordinal))?;
        }
        Ok(())
    }

    /// The statement, document or relation a stored projection key names; an
    /// occurrence is the assertion itself, not one of its projections.
    fn from_key(kind: u8, id: [u8; 16]) -> Option<Self> {
        match kind {
            1 => Some(Self::Statement(StatementId::from_bytes(id))),
            2 => Some(Self::Document(StatementId::from_bytes(id))),
            3 => Some(Self::Relation(RelationId::from_bytes(id))),
            _ => None,
        }
    }

    /// The statements and relations the assertions of `source` project, each
    /// once, in key order. Bounded by the memory's assertion set.
    pub fn claims_of(
        txn: &WriteTransaction,
        source: MemoryId,
    ) -> Result<Vec<Self>, AssertionTableError> {
        let mut claims = Vec::new();
        for entry in txn
            .open_multimap_table(TIMES_BY_SOURCE)?
            .get(source.to_be_bytes())?
        {
            let (kind, id, _) = entry?.value();
            if matches!(kind, 1 | 3) {
                claims.push((kind, id));
            }
        }
        // A multimap yields a key's values in order, so repeats are adjacent.
        claims.dedup();
        Ok(claims
            .into_iter()
            .filter_map(|(kind, id)| Self::from_key(kind, id))
            .collect())
    }

    /// Each assertion that projected this, with the memory it was derived
    /// from, in source order.
    pub fn origins(
        self,
        txn: &WriteTransaction,
    ) -> Result<Vec<(MemoryId, AssertionId)>, AssertionTableError> {
        let (kind, id) = self.key();
        let table = txn.open_table(TIMES)?;
        let mut origins = Vec::new();
        for entry in table.range((kind, id, [0; 16], 0)..=(kind, id, [255; 16], u32::MAX))? {
            let (key, value) = entry?;
            let source = MemoryId::from_be_bytes(key.value().2);
            let time = EventPostingTime::from_bytes(value.value().0)
                .map_err(AssertionTableError::projection)?;
            let assertion = time
                .assertion_id(source)
                .map_err(AssertionTableError::projection)?;
            origins.push((source, assertion));
        }
        Ok(origins)
    }

    /// Removes the statement, document and relation projections of one
    /// assertion of `source` and returns them; the assertion's occurrence
    /// stays. Removing an assertion that projects nothing returns nothing.
    pub fn remove_for_assertion(
        txn: &WriteTransaction,
        source: MemoryId,
        ordinal: u32,
    ) -> Result<Vec<Self>, AssertionTableError> {
        let address = source.to_be_bytes();
        let mut origins = txn.open_multimap_table(TIMES_BY_SOURCE)?;
        let mut owned = Vec::new();
        for entry in origins.get(address)? {
            let (kind, id, at) = entry?.value();
            if at == ordinal && kind != 0 {
                owned.push((kind, id));
            }
        }
        let mut times = txn.open_table(TIMES)?;
        let mut removed = Vec::with_capacity(owned.len());
        for (kind, id) in owned {
            origins.remove(address, (kind, id, ordinal))?;
            times.remove((kind, id, address, ordinal))?;
            removed.extend(Self::from_key(kind, id));
        }
        Ok(removed)
    }

    /// Whether any assertion of `source` still projects this.
    pub fn projected_from(
        self,
        txn: &WriteTransaction,
        source: MemoryId,
    ) -> Result<bool, AssertionTableError> {
        let (kind, id) = self.key();
        let address = source.to_be_bytes();
        Ok(txn
            .open_table(TIMES)?
            .range((kind, id, address, 0)..=(kind, id, address, u32::MAX))?
            .next()
            .transpose()?
            .is_some())
    }

    pub fn time_for_source(
        self,
        txn: &ReadTransaction,
        source: MemoryId,
        matches: impl FnMut(Option<AssertionTimeBounds>) -> bool,
    ) -> Result<Option<(AssertionId, EventPostingTime)>, AssertionTableError> {
        self.read_time(txn, source, matches)
            .map(|time| time.map(|(id, time, _)| (id, time)))
    }

    fn read_time(
        self,
        txn: &ReadTransaction,
        source: MemoryId,
        mut matches: impl FnMut(Option<AssertionTimeBounds>) -> bool,
    ) -> Result<Option<(AssertionId, EventPostingTime, u64)>, AssertionTableError> {
        let (kind, id) = self.key();
        let table = match txn.open_table(TIMES) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let address = source.to_be_bytes();
        for entry in table.range((kind, id, address, 0)..=(kind, id, address, u32::MAX))? {
            let (_, entry) = entry?;
            let (time, recorded_at) = entry.value();
            let time =
                EventPostingTime::from_bytes(time).map_err(AssertionTableError::projection)?;
            let bounds = time
                .event_time()
                .map_err(AssertionTableError::projection)?
                .map(|time| time.bounds);
            if matches(bounds) {
                let id = time
                    .assertion_id(source)
                    .map_err(AssertionTableError::projection)?;
                return Ok(Some((id, time, recorded_at)));
            }
        }
        Ok(None)
    }

    pub fn any_live_time(
        self,
        txn: &ReadTransaction,
        mut matches: impl FnMut(AssertionTimeBounds) -> bool,
    ) -> Result<bool, AssertionTableError> {
        let (kind, id) = self.key();
        let table = match txn.open_table(TIMES) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let memories = txn.open_table(MEMORIES_TABLE)?;
        for entry in table.range((kind, id, [0; 16], 0)..=(kind, id, [255; 16], u32::MAX))? {
            let (key, value) = entry?;
            if !memories
                .get(key.value().2)?
                .is_some_and(|row| row.value().is_active())
            {
                continue;
            }
            let time = EventPostingTime::from_bytes(value.value().0)
                .map_err(AssertionTableError::projection)?;
            if time
                .event_time()
                .map_err(AssertionTableError::projection)?
                .is_some_and(|time| matches(time.bounds))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

pub type AssertionProjectionRow = (AssertionId, Assertion, Option<AssertionTimeBounds>);

impl SpaceAssertionTable<'_> {
    pub fn read_for_statement(
        &self,
        txn: &ReadTransaction,
        source: &MemoryMetadata,
        id: StatementId,
        text: &str,
    ) -> Result<Option<AssertionProjectionRow>, AssertionTableError> {
        self.read_projection(txn, source, AssertionProjection::Statement(id), text)
    }

    pub fn read_for_document(
        &self,
        txn: &ReadTransaction,
        source: &MemoryMetadata,
        id: StatementId,
        text: &str,
    ) -> Result<Option<AssertionProjectionRow>, AssertionTableError> {
        self.read_projection(txn, source, AssertionProjection::Document(id), text)
    }

    pub fn read_for_occurrence(
        &self,
        txn: &ReadTransaction,
        source: &MemoryMetadata,
        id: AssertionId,
        text: &str,
    ) -> Result<Option<(Assertion, EventPostingTime, u64)>, AssertionTableError> {
        if !self.live_source(source) || source.memory_id() != id.memory_id() {
            return Ok(None);
        }
        let Some((stored, time, at)) =
            AssertionProjection::Occurrence(id).read_time(txn, source.memory_id(), |_| true)?
        else {
            return Ok(None);
        };
        if stored != id {
            return Ok(None);
        }
        Ok(self
            .read_linked_assertion(txn, source, stored, text)?
            .map(|assertion| (assertion, time, at)))
    }

    fn read_projection(
        &self,
        txn: &ReadTransaction,
        source: &MemoryMetadata,
        projection: AssertionProjection,
        text: &str,
    ) -> Result<Option<AssertionProjectionRow>, AssertionTableError> {
        if !self.live_source(source) {
            return Ok(None);
        }
        let Some((id, time, _)) = projection.read_time(txn, source.memory_id(), |_| true)? else {
            return Ok(None);
        };
        let bounds = time
            .event_time()
            .map_err(AssertionTableError::projection)?
            .map(|time| time.bounds);
        Ok(self
            .read_linked_assertion(txn, source, id, text)?
            .map(|assertion| (id, assertion, bounds)))
    }

    fn live_source(&self, source: &MemoryMetadata) -> bool {
        source.is_active()
            && source.namespace() == self.namespace
            && source.space_id() == self.identity.space()
    }

    fn read_linked_assertion(
        &self,
        txn: &ReadTransaction,
        source: &MemoryMetadata,
        id: AssertionId,
        text: &str,
    ) -> Result<Option<Assertion>, AssertionTableError> {
        let Some((_, rows)) = self.read(txn, source.memory_id(), source.subject(), text)? else {
            return Ok(None);
        };
        if rows.key().generation() != id.generation()
            || rows.source_revision() != source.encoded_at_lsn
        {
            return Ok(None);
        }
        Ok(rows
            .assertions()
            .binary_search_by_key(&id.ordinal(), Assertion::id)
            .ok()
            .map(|index| rows.assertions()[index].clone()))
    }
}
