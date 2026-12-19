//! The writes one lane turn runs together, and which writes share the write
//! pipeline.
//!
//! A space's lane hands its driver every write queued behind the one it
//! starts that may share its turn. Those writes are staged in admission
//! order under one hold of the space's writer, their records are submitted
//! to the log in one batch, and they are applied in LSN order, which is
//! their admission order.
//!
//! Only native ENCODEs share a turn, and only when no two of them name the
//! same request or the same content: staging each one reads the space without
//! the effects of the writes staged ahead of it, so a request receipt or a
//! content binding one of them would find must not be pending in the same
//! turn.
//!
//! A write with turn facts also shares the pipeline with the writes still in
//! flight ahead of it, as long as it does not overlap any of them. A derived
//! commit (a derivation batch or a batch of memory vectors) reads only
//! memories whose ENCODEs were applied before it was asked for, so it never
//! overlaps an ENCODE: client writes keep flowing while it is in flight. Two
//! derived commits always overlap, so a derived commit stages only after the
//! one ahead of it applied. Every other write runs alone.

use brain_core::RequestId;
use brain_ops::OpError;

use super::registry::LaneWork;
use super::writes::SlotWrite;

/// What decides whether a write may share a lane turn or the pipeline with
/// the writes in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnFacts {
    /// A memory insert: the request it answers and, when it binds by content,
    /// the content it binds by.
    Insert {
        request_id: RequestId,
        content_hash: Option<[u8; 32]>,
    },
    /// A derived commit over memories already applied.
    Derived,
}

impl TurnFacts {
    pub fn insert(request_id: RequestId, content_hash: Option<[u8; 32]>) -> Self {
        Self::Insert {
            request_id,
            content_hash,
        }
    }

    /// Whether staging one of the two could read the other's pending
    /// effect.
    pub fn overlaps(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Insert {
                    request_id,
                    content_hash,
                },
                Self::Insert {
                    request_id: other_request,
                    content_hash: other_content,
                },
            ) => {
                request_id == other_request
                    || content_hash.is_some_and(|content| *other_content == Some(content))
            }
            (Self::Derived, Self::Derived) => true,
            (Self::Insert { .. }, Self::Derived) | (Self::Derived, Self::Insert { .. }) => false,
        }
    }

    fn is_insert(&self) -> bool {
        matches!(self, Self::Insert { .. })
    }
}

/// Writes that run in one lane turn, in admission order; never empty.
pub struct WriteGroup {
    writes: Vec<SlotWrite>,
    /// Each write's turn facts; `None` for a write that runs alone.
    facts: Vec<Option<TurnFacts>>,
}

impl WriteGroup {
    pub fn of(write: SlotWrite) -> Self {
        let facts = write.turn_facts();
        Self {
            writes: vec![write],
            facts: vec![facts],
        }
    }

    /// Whether `next`, queued right behind this group, may share its turn.
    pub fn admits(&self, next: &Self) -> bool {
        let [Some(candidate)] = next.facts.as_slice() else {
            return false;
        };
        candidate.is_insert()
            && self.facts.iter().all(|member| {
                member
                    .as_ref()
                    .is_some_and(|member| member.is_insert() && !member.overlaps(candidate))
            })
    }

    /// Every write's turn facts when each of them may share a turn; `None`
    /// when one of them runs alone.
    pub fn turn_facts(&self) -> Option<Vec<TurnFacts>> {
        self.facts.iter().copied().collect()
    }

    /// Take `next` into this group's turn, behind every write in it.
    pub fn absorb(&mut self, next: Self) {
        self.writes.extend(next.writes);
        self.facts.extend(next.facts);
    }

    /// Bytes the group's writes keep in memory until they are answered.
    pub fn admission_bytes(&self) -> u64 {
        self.writes.iter().map(SlotWrite::admission_bytes).sum()
    }

    pub fn into_writes(self) -> Vec<SlotWrite> {
        self.writes
    }

    /// Answer every write with `refusal`: backpressure is repeated as is,
    /// any other refusal reaches the writes behind the first as an internal
    /// error carrying its text.
    pub fn refuse(self, refusal: OpError) {
        let mut writes = self.writes.into_iter();
        let Some(first) = writes.next() else {
            return;
        };
        for write in writes {
            write.refuse(repeated(&refusal));
        }
        first.refuse(refusal);
    }

    /// Answer every write with a refusal `refusal` makes.
    pub fn refuse_each(self, refusal: impl Fn() -> OpError) {
        for write in self.writes {
            write.refuse(refusal());
        }
    }
}

fn repeated(refusal: &OpError) -> OpError {
    match refusal {
        OpError::SpaceWriteBackpressure {
            cause,
            retry_after_ms,
        } => OpError::SpaceWriteBackpressure {
            cause: *cause,
            retry_after_ms: *retry_after_ms,
        },
        other => OpError::Internal(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(byte: u8) -> RequestId {
        RequestId::from([byte; 16])
    }

    #[test]
    fn a_client_write_is_not_held_behind_a_derived_commit_in_flight() {
        let encode = TurnFacts::insert(request(1), Some([7; 32]));
        assert!(!encode.overlaps(&TurnFacts::Derived));
        assert!(!TurnFacts::Derived.overlaps(&encode));
    }

    #[test]
    fn two_derived_commits_are_never_in_flight_together() {
        assert!(TurnFacts::Derived.overlaps(&TurnFacts::Derived));
    }

    #[test]
    fn encodes_without_a_content_binding_share_the_pipeline_unless_they_repeat_a_request() {
        let first = TurnFacts::insert(request(1), None);
        let second = TurnFacts::insert(request(2), None);
        assert!(!first.overlaps(&second));
        assert!(first.overlaps(&TurnFacts::insert(request(1), None)));
        let bound = TurnFacts::insert(request(3), Some([9; 32]));
        assert!(bound.overlaps(&TurnFacts::insert(request(4), Some([9; 32]))));
        assert!(!bound.overlaps(&second));
    }
}
