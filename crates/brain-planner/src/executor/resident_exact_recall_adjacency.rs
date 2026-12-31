use brain_metadata::{
    event_postings, EventLookup, EventPostingCursor, EventPostingPage, EventPostingStart,
    EventProjection, OccurrencePage, OccurrenceProjection, RowScope, SpaceDerivationError,
};

/// A scoped event-index probe retains only its continuation between pulls.
pub struct EventAdjacency<'a> {
    txn: &'a redb::ReadTransaction,
    lookup: EventLookup,
    position: Position,
}

enum Position {
    First,
    Resume(EventPostingCursor),
    Exhausted,
}

impl<'a> EventAdjacency<'a> {
    pub fn new(txn: &'a redb::ReadTransaction, lookup: EventLookup) -> Self {
        Self {
            txn,
            lookup,
            position: Position::First,
        }
    }

    /// One posting and its witness lookup fit within two physical visits.
    pub const VISITS_PER_PULL: usize = 2;

    pub fn pull(&mut self) -> Result<Option<EventPostingPage>, SpaceDerivationError> {
        let start = match &self.position {
            Position::First => EventPostingStart::First,
            Position::Resume(resume) => EventPostingStart::Resume(resume),
            Position::Exhausted => return Ok(None),
        };
        let mut page = event_postings(
            self.txn,
            &self.lookup,
            EventProjection::Event,
            None,
            start,
            Self::VISITS_PER_PULL,
        )?;
        self.position = match (page.complete, page.resume.take()) {
            (false, Some(resume)) => Position::Resume(resume),
            _ => Position::Exhausted,
        };
        Ok(Some(page))
    }

    pub fn exhausted(&self) -> bool {
        matches!(self.position, Position::Exhausted)
    }
}

/// An indexed projection of occurrences for one admitted endpoint.
pub fn entity_occurrences(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    endpoint: brain_core::EntityId,
    peers: usize,
    visits: usize,
) -> Result<OccurrencePage, SpaceDerivationError> {
    OccurrenceProjection::lookup_bounded(txn, scope, endpoint, peers, visits)
}
