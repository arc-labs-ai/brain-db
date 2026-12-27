//! Source-linked exchanges in a single generation's records.

use brain_core::{MemoryId, SessionId, SubjectId};
#[cfg(target_os = "linux")]
use redb::ReadableTable;
use redb::{TableDefinition, WriteTransaction};

#[cfg(target_os = "linux")]
use crate::tables::memory::{MemoryVersion, MEMORIES_TABLE};
#[cfg(target_os = "linux")]
use crate::tables::session::append_session_turn;
use crate::tables::{memory::MemoryMetadata, scope::RowScope};

type Id = [u8; 16];
type Posting = (Id, Id);
const BY_MEMBER: TableDefinition<Posting, ()> = TableDefinition::new("__exchange_by_member");

/// An anchor and one or both of its immediate session neighbours.
/// All rows used to construct it come from the same generation transaction.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct Exchange {
    before: Option<Id>,
    anchor: Id,
    after: Option<Id>,
}

impl Exchange {
    #[cfg(target_os = "linux")]
    fn new(
        anchor: &MemoryMetadata,
        before: Option<&MemoryMetadata>,
        after: Option<&MemoryMetadata>,
    ) -> Option<Self> {
        let before = before
            .filter(|row| adjacent(anchor, row, Position::Before))
            .map(|row| row.memory_id_bytes);
        let after = after
            .filter(|row| adjacent(anchor, row, Position::After))
            .map(|row| row.memory_id_bytes);
        Self::with_neighbours(anchor.memory_id_bytes, before, after)
    }

    #[cfg(target_os = "linux")]
    fn with_neighbours(anchor: Id, before: Option<Id>, after: Option<Id>) -> Option<Self> {
        (before.is_some() || after.is_some()).then_some(Self {
            before,
            anchor,
            after,
        })
    }

    #[cfg(target_os = "linux")]
    fn excluding(self, forgotten: Id) -> Option<Self> {
        if self.anchor == forgotten {
            return None;
        }
        Self::with_neighbours(
            self.anchor,
            self.before.filter(|id| *id != forgotten),
            self.after.filter(|id| *id != forgotten),
        )
    }

    #[cfg(target_os = "linux")]
    fn members(self) -> impl Iterator<Item = Id> {
        [self.before, Some(self.anchor), self.after]
            .into_iter()
            .flatten()
    }

    pub fn neighbours(self) -> [Option<MemoryId>; 2] {
        [self.before, self.after].map(|id| id.map(MemoryId::from_be_bytes))
    }

    /// Resolve before and after in session order through the admitted reader.
    pub fn resolve_window<'a, E>(
        self,
        anchor: &'a MemoryMetadata,
        mut read: impl FnMut(MemoryId) -> Result<Option<MemoryMetadata>, E>,
    ) -> Result<Option<ExchangeWindow<'a>>, E> {
        if self.anchor != anchor.memory_id_bytes || !anchor.is_active() {
            return Ok(None);
        }
        let mut neighbours = [None, None];
        for (slot, (id, position)) in neighbours.iter_mut().zip(
            self.neighbours()
                .into_iter()
                .zip([Position::Before, Position::After]),
        ) {
            if let Some(id) = id {
                *slot = read(id)?
                    .filter(|row| row.memory_id() == id && adjacent(anchor, row, position));
            }
        }
        Ok(Some(ExchangeWindow { anchor, neighbours }))
    }
}

pub struct ExchangeWindow<'a> {
    anchor: &'a MemoryMetadata,
    neighbours: [Option<MemoryMetadata>; 2],
}

impl<'a> ExchangeWindow<'a> {
    pub fn into_ordered(
        self,
    ) -> (
        Option<MemoryMetadata>,
        &'a MemoryMetadata,
        Option<MemoryMetadata>,
    ) {
        let [before, after] = self.neighbours;
        (before, self.anchor, after)
    }
}

type ExchangeCoverageKey = (
    RowScope,
    SessionId,
    Option<SubjectId>,
    [Option<MemoryId>; 3],
);

impl MemoryMetadata {
    /// The renderable members in session order, scoped to their shared owner.
    pub fn exchange_coverage_key(
        &self,
        [before, after]: [Option<MemoryId>; 2],
    ) -> ExchangeCoverageKey {
        let mut ordered = [None; 3];
        for (slot, id) in ordered.iter_mut().zip(
            [before, Some(self.memory_id()), after]
                .into_iter()
                .flatten(),
        ) {
            *slot = Some(id);
        }
        (
            RowScope::from_bytes(self.namespace_id, self.space_id_bytes),
            self.session(),
            self.subject(),
            ordered,
        )
    }
}

#[derive(Clone, Copy)]
enum Position {
    Before,
    After,
}

fn adjacent(anchor: &MemoryMetadata, row: &MemoryMetadata, position: Position) -> bool {
    let Some(expected) = anchor.session_ordinal().and_then(|ordinal| match position {
        Position::Before => ordinal.checked_sub(1),
        Position::After => ordinal.checked_add(1),
    }) else {
        return false;
    };
    row.is_active()
        && row.namespace_id == anchor.namespace_id
        && row.space_id_bytes == anchor.space_id_bytes
        && row.session_id == anchor.session_id
        && row.subject() == anchor.subject()
        && row.session_ordinal() == Some(expected)
}

pub fn materialize_tables(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(BY_MEMBER)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn read_row(txn: &WriteTransaction, id: Id) -> Result<Option<MemoryMetadata>, redb::Error> {
    Ok(txn
        .open_table(MEMORIES_TABLE)?
        .get(id)?
        .map(|row| row.value()))
}

#[cfg(target_os = "linux")]
fn replace(
    txn: &WriteTransaction,
    mut anchor: MemoryMetadata,
    next: Option<Exchange>,
) -> Result<(), redb::Error> {
    let id = anchor.memory_id_bytes;
    let mut postings = txn.open_table(BY_MEMBER)?;
    if let Some(previous) = anchor.exchange() {
        for member in previous.members() {
            postings.remove((member, id))?;
        }
    }
    if let Some(next) = next {
        for member in next.members() {
            postings.insert((member, id), ())?;
        }
    }
    anchor.set_exchange(next);
    let mut rows = txn.open_table(MEMORIES_TABLE)?;
    MemoryVersion::write_head(txn, &mut rows, &anchor)?;
    Ok(())
}

#[cfg(target_os = "linux")]
pub fn append(
    txn: &WriteTransaction,
    id: MemoryId,
) -> Result<(), brain_storage::recovery::MetadataSinkError> {
    use crate::recovery::memory::exchange_storage_error;
    use brain_storage::recovery::MetadataSinkError;

    let mut row = read_row(txn, id.to_be_bytes())
        .map_err(exchange_storage_error)?
        .ok_or_else(|| MetadataSinkError::Corruption("exchange anchor row is missing".into()))?;
    if row.session_id == brain_core::SessionId::NONE.raw() {
        return Ok(());
    }
    let (ordinal, previous) = append_session_turn(txn, &row)?;
    row.set_session_ordinal(ordinal);
    let previous = match previous {
        Some(id) => read_row(txn, id).map_err(exchange_storage_error)?,
        None => None,
    };
    let exchange = Exchange::new(&row, previous.as_ref(), None);
    if let (Some(_), Some(previous)) = (exchange, previous) {
        let before = match previous.exchange().and_then(|exchange| exchange.before) {
            Some(id) => read_row(txn, id).map_err(exchange_storage_error)?,
            None => None,
        };
        let updated = Exchange::new(&previous, before.as_ref(), Some(&row));
        replace(txn, previous, updated).map_err(exchange_storage_error)?;
    }
    replace(txn, row, exchange).map_err(exchange_storage_error)
}

#[cfg(target_os = "linux")]
pub fn forget(
    txn: &WriteTransaction,
    id: MemoryId,
) -> Result<(), brain_storage::recovery::MetadataSinkError> {
    use crate::recovery::memory::exchange_storage_error as storage;
    use brain_storage::recovery::MetadataSinkError;

    let id = id.to_be_bytes();
    let mut anchors = [None; 3];
    {
        let postings = txn.open_table(BY_MEMBER).map_err(storage)?;
        let range = postings
            .range((id, [0; 16])..=(id, [255; 16]))
            .map_err(storage)?;
        for (index, posting) in range.enumerate() {
            let anchor = anchors.get_mut(index).ok_or_else(|| {
                MetadataSinkError::Corruption(
                    "exchange reverse posting fanout exceeds three".into(),
                )
            })?;
            *anchor = Some(posting.map_err(storage)?.0.value().1);
        }
    }
    for anchor in anchors.into_iter().flatten() {
        let row = read_row(txn, anchor).map_err(storage)?.ok_or_else(|| {
            MetadataSinkError::Corruption("exchange posting has no anchor row".into())
        })?;
        let exchange = row.exchange().ok_or_else(|| {
            MetadataSinkError::Corruption("exchange posting has no exchange".into())
        })?;
        replace(txn, row, exchange.excluding(id)).map_err(storage)?;
    }
    Ok(())
}
