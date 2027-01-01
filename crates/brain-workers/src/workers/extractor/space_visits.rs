//! Which spaces a space phase visits next, and in what order.
//!
//! Each listing of hinted spaces is turned into a visit order here:
//!
//! - the page rotates to start after the space visited last, whether or not
//!   that space had work, so spaces that load nothing never hold the front
//!   while others wait;
//! - one space that tracks a member but was not hinted is added, the next
//!   after the one added last, so every tracked member's space is loaded by
//!   turns even when no hint names it;
//! - listings take [`ListingTurn`]s: on a revisit turn the tracked space goes
//!   first and the hint cursor stays, so the same hinted page is listed
//!   again; on a discovery turn it goes last and the cursor advances to the
//!   next hinted page. A listing that is empty always advances the cursor.
//!
//! A failed listing keeps the cursor it reached.

use brain_core::{NamespaceId, SpaceId};

use super::member_lifecycle::MemberLifecycle;
use crate::workers::space_derivation::SpaceDerivationTarget;

/// Where the owner's listing of hinted spaces continues.
pub type HintCursor = Option<(NamespaceId, Option<SpaceId>)>;

/// Whose spaces lead a listing's visit order.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ListingTurn {
    /// The unhinted tracked space leads; the hinted page is listed again.
    #[default]
    Revisit,
    /// The hinted page leads; the listing moves on to the next page.
    Discovery,
}

impl ListingTurn {
    fn next(self) -> Self {
        match self {
            Self::Revisit => Self::Discovery,
            Self::Discovery => Self::Revisit,
        }
    }
}

/// The visit order one listing produced.
pub struct VisitOrder {
    pub targets: Vec<SpaceDerivationTarget>,
    /// The unhinted tracked space the order includes.
    pub omitted: Option<SpaceDerivationTarget>,
}

#[derive(Default)]
pub struct SpaceVisits {
    cursor: HintCursor,
    turn: ListingTurn,
    last_visited: Option<SpaceDerivationTarget>,
    /// The unhinted tracked space added last.
    last_omitted: Option<SpaceDerivationTarget>,
}

impl SpaceVisits {
    /// Where the next listing starts.
    pub fn cursor(&self) -> HintCursor {
        self.cursor
    }

    /// The listing failed after reaching `cursor`.
    pub fn listing_failed(&mut self, cursor: HintCursor) {
        self.cursor = cursor;
    }

    /// The space phase loads `target`.
    pub fn visited(&mut self, target: SpaceDerivationTarget) {
        self.last_visited = Some(target);
    }

    /// Orders the hinted `targets` the listing returned, having reached
    /// `cursor`, adding the next unhinted space `members` track that `due`
    /// admits.
    pub fn order(
        &mut self,
        mut targets: Vec<SpaceDerivationTarget>,
        cursor: HintCursor,
        members: &MemberLifecycle,
        due: impl Fn(&SpaceDerivationTarget) -> bool,
    ) -> VisitOrder {
        if let Some(index) = targets
            .iter()
            .position(|target| Some(*target) == self.last_visited)
        {
            let next = (index + 1) % targets.len();
            targets.rotate_left(next);
        }
        let omitted = self
            .advance_omitted(members, |target| targets.contains(target))
            .filter(|target| due(target));
        let turn = self.turn;
        if let Some(target) = omitted {
            if turn == ListingTurn::Discovery && !targets.is_empty() {
                targets.push(target);
            } else {
                targets.insert(0, target);
            }
        }
        if turn == ListingTurn::Discovery || targets.is_empty() {
            self.cursor = cursor;
        }
        self.turn = turn.next();
        VisitOrder { targets, omitted }
    }

    /// The next unhinted space `members` track, after the one added last.
    fn advance_omitted(
        &mut self,
        members: &MemberLifecycle,
        is_hinted: impl FnMut(&SpaceDerivationTarget) -> bool,
    ) -> Option<SpaceDerivationTarget> {
        let next = members.tracked_space_after(self.last_omitted, is_hinted);
        self.last_omitted = next;
        next
    }
}

#[cfg(test)]
impl SpaceVisits {
    /// The next unhinted tracked space is the first after `target`.
    pub fn omitted_after(&mut self, target: SpaceDerivationTarget) {
        self.last_omitted = Some(target);
    }

    /// The next unhinted tracked space `members` track, as [`Self::order`]
    /// adds it.
    pub fn next_omitted(
        &mut self,
        members: &MemberLifecycle,
        is_hinted: impl FnMut(&SpaceDerivationTarget) -> bool,
    ) -> Option<SpaceDerivationTarget> {
        self.advance_omitted(members, is_hinted)
    }

    pub fn hint_cursor(&self) -> HintCursor {
        self.cursor
    }
}
